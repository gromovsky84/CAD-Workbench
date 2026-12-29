# SPDX-License-Identifier: GPL-3.0-or-later
"""Move and align CAD objects using visible geometry."""

import math
from itertools import pairwise, product
from types import SimpleNamespace

import bpy
from bpy.props import BoolProperty, IntProperty
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Euler, Matrix, Vector

from . import BREP_KEY, FILLET_FACES_KEY, JUNCTIONS_KEY, SURFACE_KEY, hide_marker, millimeters_per_unit, rebuild_history
from . import cad_interaction, curves, exact_move, face_tools, sketch_editor, sketch_input, snapping, viewport


_move_gizmo = {}
_move_axes = {}   # area pointer -> axis (0, 1, 2) a running move is locked to with X / Y / Z
_move_frames = {}   # area pointer -> the axes (3x3) that running move goes along
_curve_shape = [None, None]   # the last curve geometry asked about and its `curve_shape`
_move_lines = {}   # area pointer -> (point, axis number, direction): the axis line a locked move or rotation shows
_rotations = {}   # area pointer -> what cad_feedback draws for a running rotation
_moving = {}   # area -> {session uid: world matrix before the move}


def locked_axis(context):
    """The axis a running move in this area is locked to, or None: the gizmo then shows only that arrow."""
    return _move_axes.get(context.area.as_pointer()) if context.area is not None else None


def own_axes(matrix):
    """The directions of an object's X, Y and Z in the world as the columns of a 3x3, or None for a flattened object."""
    columns = [column.normalized() for column in matrix.to_3x3().col]
    return Matrix(columns).transposed() if all(column.length_squared for column in columns) else None


def curve_shape(model):
    """("LINE", direction) of a straight curve, ("FLAT", normal) of one in a plane, in its own space, else None."""
    if _curve_shape[0] is model:
        return _curve_shape[1]
    points = [point for path in model.edges for point in path]
    shape = None
    if points:
        start = points[0]
        span = max((point - start for point in points), key=lambda offset: offset.length_squared)
        size = span.length
        cross = max((span.cross(point - start) for point in points), key=lambda offset: offset.length_squared)
        if size and cross.length <= 1e-4 * size * size:
            shape = "LINE", span / size
        elif size:
            normal = cross.normalized()
            if all(abs((point - start).dot(normal)) <= 1e-4 * size for point in points):
                shape = "FLAT", normal
    _curve_shape[:] = model, shape
    return shape


def local_axes(context, obj):
    """`own_axes` of an object, turned for a curve to the shape it has inside its object: Z is the normal of a flat
    curve's plane, X runs along a straight line. A line along one of the object's axes keeps them."""
    axes = own_axes(obj.matrix_world)
    if axes is None or not curves.is_profile(obj) or curves.CIRCLE_KEY in obj:   # a circle lies in its own XY
        return axes
    model = viewport.geometry(context, obj)
    kind, vector = model is not None and curve_shape(model) or (None, None)
    if kind is None:
        return axes
    if kind == "LINE":
        x = (obj.matrix_world.to_3x3() @ vector).normalized()
        if any(abs(x.dot(own)) > 1 - 1e-7 for own in axes.col):
            return axes
        if x.dot(max(axes.col, key=lambda own: abs(x.dot(own)))) < 0:
            x.negate()
        z = axes.col[2] if abs(x.dot(axes.col[2])) < .999 else axes.col[0]
        z = (z - x * z.dot(x)).normalized()
    else:
        if abs(vector.z) > 1 - 1e-7:
            return axes
        z = (obj.matrix_world.to_3x3().inverted_safe().transposed() @ vector).normalized()
        facing = z.dot(axes.col[2])
        if facing < -1e-4 or abs(facing) <= 1e-4 and max(z, key=abs) < 0:
            z.negate()
        x = axes.col[0] if abs(z.dot(axes.col[0])) < .999 else axes.col[1]
        x = (x - z * x.dot(z)).normalized()
    return Matrix((x, z.cross(x), z)).transposed()


def same_axes(a, b):
    return all((one - other).length < 1e-6 for one, other in zip(a.col, b.col))


def move_frames(context, obj):
    """The axes X / Y / Z stand for, as Transform Orientation in Blender's header says: [(axes, name), ...].

    The first frame is the chosen orientation; the second, for the same key pressed again, is Local after Global
    and Global after any other, as in Blender. Aligned with the world, both are the same and there is only one.
    """
    world, local = Matrix.Identity(3), local_axes(context, obj)
    slot = context.scene.transform_orientation_slots[0]
    if slot.type in {"LOCAL", "NORMAL"}:   # Normal is Local for whole objects
        chosen = local, "Local"
    elif slot.type == "CURSOR":
        chosen = own_axes(context.scene.cursor.matrix), "Cursor"
    elif slot.type == "VIEW" and context.region_data is not None:
        chosen = context.region_data.view_rotation.to_matrix(), "View"
    elif slot.type == "PARENT" and context.active_object is not None and context.active_object.parent is not None:
        chosen = own_axes(context.active_object.parent.matrix_world), "Parent"
    elif slot.custom_orientation is not None:
        chosen = own_axes(slot.custom_orientation.matrix), slot.custom_orientation.name
    else:
        chosen = world, "Global"
    if chosen[0] is None or same_axes(chosen[0], world):
        chosen = world, "Global"   # exact axes, without the rounding of an object's matrix
    other = (local, "Local") if chosen[1] == "Global" else (world, "Global")
    return [chosen] if other[0] is None or same_axes(chosen[0], other[0]) else [chosen, other]


def next_axis(axis, turn, pressed, frames):
    """Axis and frame number after X / Y / Z: the same key goes through the frames, then frees the move."""
    if axis != pressed:
        return pressed, 0
    return (axis, turn + 1) if turn + 1 < len(frames) else (None, 0)


def move_selection(context):
    return frozenset(obj.session_uid for obj in context.selected_objects), context.active_object.session_uid


def selected_sketch_curves(context):
    editing = sketch_editor.session(context)
    selected = context.selected_objects
    return (editing is not None and editing.anchor is not None and context.active_object in selected and bool(selected)
            and all(curves.is_profile(obj) and obj.cad_workbench_sketch_group == editing.anchor for obj in selected))


def pointer_position(context, event):
    return Vector((event.mouse_x - context.region.x, event.mouse_y - context.region.y))


def view_plane_offset(region, view, start, mouse, origin):
    """The world offset between two screen points, in the plane through `origin` that faces the view.

    Taken from the projection's scale, not as a difference of two region_2d_to_location_3d() points: those come
    from a point on the near clip plane, and far from the world origin or with a small Clip Start a pixel there
    is below float32 precision, so the offset came out as zero at some view angles.
    """
    depth = (view.perspective_matrix @ origin.to_4d()).w
    window, axes = view.window_matrix, view.view_matrix
    right = 2 * (mouse[0] - start[0]) * depth / (region.width * window[0][0])
    up = 2 * (mouse[1] - start[1]) * depth / (region.height * window[1][1])
    return axes[0].xyz * right + axes[1].xyz * up


def movement_pivot(context, obj):
    model = viewport.geometry(context, obj)
    if model is not None and model.bounds:
        return obj.matrix_world @ Vector(tuple((low + high) * .5 for low, high in model.bounds))
    return obj.matrix_world.translation.copy()


def move_gizmo_active(context):
    return (context.active_object is not None and context.area is not None
            and _move_gizmo.get(context.area.as_pointer()) == move_selection(context))


def auto_move_gizmo(context):
    """Smart gizmo: in CAD Select the Move CAD arrows show on their own for whole selected objects.

    A picked face, body edge or point hides them, so Push Face, Extrude, Fillet and point drags keep
    their own handles; a picked curve segment counts as the whole curve. An open History step keeps its own gizmo.
    """
    from . import cad_ui, history_ui

    if (not cad_interaction.face_tool_active(context) or history_ui.options_for(context) is not None
            or cad_ui.active_tool_label(context) not in {"CAD Select", "Move CAD", "Move Curve"}):
        return False
    selection = context.window_manager.cad_workbench_selection
    body = selection.body
    if not (selection.index and body is not None and body.select_get()):
        return True
    # A click on a curve picks one of its segments as an edge: that is the whole curve selected.
    return selection.picked_kind == "EDGE" and curves.is_profile(body)


def body_axis_projection(region, view, pivot, direction):
    """How far a move along `direction` by one pixel's world size goes on screen, and that size."""
    at = view.perspective_matrix @ pivot.to_4d()
    if at.w <= 0:
        return None, 0.0
    step = view_plane_offset(region, view, (0, 0), (1, 0), pivot).length
    along = view.window_matrix @ (view.view_matrix.to_3x3() @ direction).to_4d()
    along -= view.window_matrix.col[3]   # a direction, not a point: w = 0
    scale = step / (2 * at.w * at.w)
    return Vector(((along.x * at.w - at.x * along.w) * region.width * scale,
                   (along.y * at.w - at.y * along.w) * region.height * scale)), step


def screen_axis_distance(region, view, start, mouse, origin, direction):
    # Differentiate close to the anchor so the handle behaves consistently in perspective.
    step = max(view.view_distance, 1e-5) * 0.01
    base = location_3d_to_region_2d(region, view, origin)
    end = location_3d_to_region_2d(region, view, origin + direction * step)
    pixels = end - base if base is not None and end is not None else Vector((0, 0))
    if pixels.length_squared > 1e-6:
        return (mouse - start).dot(pixels) * step / pixels.length_squared
    up = view.view_rotation @ Vector((0, 1, 0))
    return view_plane_offset(region, view, start, mouse, origin).dot(up)


def snap_anchor(context, event, obj):
    selection = context.window_manager.cad_workbench_selection
    if selection.body == obj and selection.index and selection.kind in {"POINT", "EDGE"}:
        return obj.matrix_world @ Vector(selection.point), True
    other_objects = set(context.visible_objects) - {obj}
    active = {"VERTEX", "EDGE_MIDPOINT", "FACE"}
    if curves.is_profile(obj):
        active.add("EDGE")
    hit = snapping.spatial_hit(context, event, exact=True, exclude=other_objects, visible_only=True, active=active)
    if hit is not None:
        return hit[0], hit[1] != "Face"
    return obj.matrix_world.translation.copy(), False


class MoveGeometry:
    def __init__(self, context, selected):
        self.vertices, self.edges = [], []
        other_objects = set(context.visible_objects) - selected
        for obj, matrix, vertices, edges, _ in snapping.candidates(context, snapping.GEOMETRY_MODES, other_objects):
            matrix = matrix.copy()
            self.vertices.extend(matrix @ vertex for vertex in vertices)
            for index, local_path in edges:
                path = [matrix @ point for point in local_path]
                self.edges.append((obj, matrix, index, path, snapping.path_midpoint(path)))

    def nearest(self, context, reference, label, *, exact):
        def distance(point):
            return (point - reference).length_squared

        if label == "Vertex":
            return min(self.vertices, key=distance, default=None)
        if label == "Edge Midpoint":
            candidates = ((midpoint, obj, matrix, index) for obj, matrix, index, _, midpoint in self.edges)
        elif label == "Edge":
            candidates = ((a.lerp(b, viewport.segment_fraction(reference, a, b)), obj, matrix, index)
                          for obj, matrix, index, path, _ in self.edges for a, b in pairwise(path))
        else:
            return None
        match = min(candidates, key=lambda item: distance(item[0]), default=None)
        if match is None:
            return None
        point, obj, matrix, index = match
        if exact and index:
            try:
                point = snapping.exact_edge_world(context, obj, index, point, label == "Edge Midpoint", matrix=matrix)
            except curves.ERRORS:
                pass
        return point


def finish_transform(context, originals, moved):
    context.view_layer.update()
    changed = {obj for obj, matrix in originals.items() if obj.matrix_world != matrix}
    if changed:
        sketches = sketch_editor.MovedCurves(context, originals)
        try:
            rebuild_history(context, {}, moved=set(moved) | sketches.carried,
                            shift=(0, 0, 0) if sketches.numbered else None)
        except Exception as error:
            sketches.restore()
            if sketches.numbered and "Could not safely identify the original face" in str(error):
                raise ValueError("A body is extruded from this curve. Move the body, or all curves of the sketch "
                                 "together.") from error
            raise
        sketches.settle()
    return bool(changed)


def moving(area):
    """The bodies being moved in this viewport now: session uid -> world matrix before the move."""
    return _moving.get(area.as_pointer(), {})


def axis_line(context):
    """(world point, axis 0 / 1 / 2, direction) of the axis a running move or rotation is locked to, or None."""
    return _move_lines.get(context.area.as_pointer())


def show_axis_line(area, point=None, axis=None, direction=None):
    if point is None or axis is None:
        _move_lines.pop(area.as_pointer(), None)
    else:
        _move_lines[area.as_pointer()] = point.copy(), axis, direction.copy()


def rotation_cue(context):
    """The running rotation in this area: pivot (world), mouse (region), text, state."""
    return _rotations.get(context.area.as_pointer())


def rotation_pivots(context, objects):
    """The world point each object turns around, as Transform Pivot Point in Blender's header says, and the point the
    mouse turns around."""
    origins = {obj: obj.matrix_world.translation.copy() for obj in objects}
    center = sum(origins.values(), Vector()) / len(origins)
    mode = context.scene.tool_settings.transform_pivot_point
    if mode == "INDIVIDUAL_ORIGINS":
        return origins, center
    if mode == "CURSOR":
        center = context.scene.cursor.location.copy()
    elif mode == "ACTIVE_ELEMENT" and context.active_object is not None:
        center = context.active_object.matrix_world.translation.copy()
    elif mode == "BOUNDING_BOX_CENTER":
        corners = []
        for obj in objects:
            model = viewport.geometry(context, obj)
            if model is not None and model.bounds:
                corners.extend(obj.matrix_world @ Vector(corner) for corner in product(*model.bounds))
        if corners:
            center = Vector([(min(values) + max(values)) / 2 for values in zip(*corners)])
    return dict.fromkeys(objects, center), center


def to_parent(obj):
    """Turns a world offset into one of `obj.location`."""
    if obj.parent is None:
        return Matrix.Identity(3)
    if obj.parent_type == "OBJECT":
        return (obj.parent.matrix_world @ obj.matrix_parent_inverse).to_3x3().inverted_safe()
    return obj.matrix_basis.to_3x3() @ obj.matrix_world.to_3x3().inverted_safe()


PLACEMENT = "location", "rotation_euler", "rotation_quaternion", "rotation_axis_angle", "scale"


def own_placement(obj):
    return {name: tuple(getattr(obj, name)) for name in PLACEMENT}


def restore_placement(obj, placement):
    for name, value in placement.items():
        if tuple(getattr(obj, name)) != value:
            setattr(obj, name, value)


def turn_object(obj, base, turn, pivot, scale, offset=Vector()):
    """Place an object as its world matrix `base` turned around `pivot`, then moved by `offset`."""
    matrix = turn @ base
    matrix.translation = pivot + turn.to_3x3() @ (base.translation - pivot) + offset
    obj.matrix_world = matrix
    if max(abs(one - other) for one, other in zip(obj.scale, scale)) < 1e-4 * max(map(abs, scale)):
        obj.scale = scale   # the matrix gives it back rounded


class MoveModal(exact_move.ExactMove):
    def start_move(self, context, event, *, axis=None, drag=False, sketch_curves=False):
        self.start(context, drag=drag, sketch_curves=sketch_curves)
        self.begin_move(context, event, axis)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def start(self, context, *, drag=False, sketch_curves=False):
        from . import cad_ui

        self.area, self.workspace, self.scene = context.area, context.workspace, context.scene
        self.sketch_curves = sketch_curves
        self.move_label = "Move Curve" if sketch_curves else self.bl_label
        context.view_layer.update()
        selected = set(context.selected_objects)
        self.originals = {
            obj: obj.matrix_world.copy() for obj in selected
            if not any(obj in parent.children_recursive for parent in selected if parent != obj)
        }
        self.placements = {obj: own_placement(obj) for obj in self.originals}
        self.exclude = selected | {child for obj in selected for child in obj.children_recursive}
        _moving[self.area.as_pointer()] = {obj.session_uid: obj.matrix_world.copy() for obj in self.exclude}
        self.dragging_handle = drag
        cad_ui.set_active_tool(context, self.move_label)

    def begin_move(self, context, event, axis=None):
        """Move on with the mouse from where the objects stand now."""
        self.locations = {obj: (obj.location.copy(), to_parent(obj)) for obj in self.originals}
        self.pivot = movement_pivot(context, context.active_object)
        self.origin, locked = snap_anchor(context, event, context.active_object)
        self.geometry = None if locked else MoveGeometry(context, set(context.selected_objects))
        self.pointer = pointer_position(context, event)
        self.last_pointer = snapping.pointer_event(event)
        self._fine_drag = None
        self.axis, self.turn = axis, 0
        # All selected objects go along the active one's axes, so they stay as they are to each other.
        self.frames = move_frames(context, context.active_object)
        self.typed = ""
        self.area.header_text_set(self.move_header())

    def move_header(self):
        again = f" (twice: {self.frames[1][1]})" if len(self.frames) > 1 else ""
        return f"{self.move_label} · Hold Ctrl to snap · X / Y / Z to constrain{again}{self.numbers_hint()}"

    def numbers_hint(self):
        return "" if self.dragging_handle else " · N for numbers"

    def reposition(self, context, event, *, exact):
        axes, frame = self.frames[self.turn]
        _move_axes[self.area.as_pointer()] = self.axis
        _move_frames[self.area.as_pointer()] = axes
        region, view = context.region, context.region_data
        mouse = pointer_position(context, event)
        direction = None if self.axis is None else axes.col[self.axis].copy()
        show_axis_line(self.area, self.pivot, self.axis, direction)
        active = (snapping.ctrl_geometry_modes(context, event, fallback=("VERTEX", "EDGE_MIDPOINT", "EDGE", "FACE"))
                  if not self.typed else set())
        if self.sketch_curves and event.ctrl and not event.alt and not self.typed:
            active.update(("VERTEX", "EDGE_MIDPOINT"))
        if direction is None:
            free_offset = view_plane_offset(region, view, self.pointer, mouse, self.pivot)
        else:
            projected, step = body_axis_projection(region, view, self.pivot, direction)
            motion = mouse - self.pointer
            if projected is not None and projected.length > 0.05:
                distance = motion.dot(projected.normalized()) * step / max(0.35, projected.length)
            else:
                distance = motion.y * step
            free_offset = direction * distance
        target, label = None, ""
        if hit := snapping.spatial_hit(context, event, exact=exact, exclude=self.exclude, active=active,
                                       visible_only=True, curved_face=True):
            target, label, _, surface = hit
            if exact and label == "Face" and surface is not None:
                if precise := snapping.exact_surface(context, surface, target):
                    target = precise[0]
        elif direction is not None and active:
            if hit := snapping.axis_reference(context, self.origin, direction, mouse, active,
                                              exact=exact, exclude=self.exclude):
                target, label = hit
        snapping.show_axis_cue(context, target, label)
        anchor = self.origin
        if target is not None and self.geometry is not None:
            closest = self.geometry.nearest(context, target - free_offset, label, exact=exact)
            if closest is not None:
                anchor = closest
        if direction is None:
            offset = target - anchor if target is not None else free_offset
            self.area.header_text_set(self.move_header())
        else:
            scale = millimeters_per_unit(context.scene)
            if self.typed:
                try:
                    value = float(self.typed)
                    if math.isfinite(value):
                        distance = value / scale   # typed in millimetres, like every other dimension
                except ValueError:
                    pass
            elif target is not None:
                distance = (target - anchor).dot(direction)
            elif active & snapping.GRID_MODES:
                distance = snapping.step_value(context, distance * scale) / scale
            offset = direction * distance
            shown = f"{self.typed} mm" if self.typed else sketch_input.format_value(distance * scale)
            self.area.header_text_set(f"Move {frame} {'XYZ'[self.axis]} · {shown} · Hold Ctrl to snap"
                                      f"{self.numbers_hint()}")
        for obj, (location, inverse) in self.locations.items():
            moved = location + inverse @ offset
            if obj.location != moved:
                obj.location = moved
        self.area.tag_redraw()

    def bring(self, context, event):
        """Put the objects where the mouse has brought them, for the numbers to go on from there."""
        shift = pointer_position(context, self.last_pointer) - self.pointer
        if self.typed or self.last_pointer.ctrl or shift.length >= 20 * context.preferences.system.ui_scale:
            self.reposition(context, self.last_pointer, exact=True)
        else:   # the few pixels the hand has moved before N are not a move
            for obj, (location, _) in self.locations.items():
                obj.location = location

    def open_numbers(self, context, event=None):
        """Go on with the panel: X / Y / Z in mm from where the objects stood at the start, and for bodies degrees
        around X, then Y, then Z of the same axes through Transform Pivot Point."""
        if event is not None:
            self.bring(context, event)
        context.view_layer.update()
        obj = context.active_object if context.active_object in self.originals else next(iter(self.originals))
        reached, now = {one: own_placement(one) for one in self.originals}, obj.matrix_world.copy()
        self.stop_cues(context)
        for one, placement in self.placements.items():
            restore_placement(one, placement)
        context.view_layer.update()

        base, scale = self.originals[obj], millimeters_per_unit(context.scene)
        self.inverses = {one: to_parent(one) for one in self.originals}
        self.pivots, center = rotation_pivots(context, list(self.originals))
        frames, local = {"GLOBAL": (Matrix.Identity(3), range(3))}, local_axes(context, context.active_object)
        if local is not None and not same_axes(local, frames["GLOBAL"][0]):
            frames["LOCAL"] = local, range(3)
        frame = "LOCAL" if self.frames[self.turn][1] == "Local" and "LOCAL" in frames else "GLOBAL"
        axes = frames[frame][0]
        turn, angles = Matrix.Identity(3), None
        if not self.sketch_curves and all(cad_interaction.is_body(one) for one in self.originals):
            turn = (now.to_3x3() @ base.to_3x3().inverted_safe()).normalized()
            angles = [math.radians(round(math.degrees(angle), 4) + 0.0) for angle in (axes.inverted() @ turn @ axes).to_euler("XYZ")]
            if not any(angles):
                turn = Matrix.Identity(3)
        pivot = self.pivots[obj]
        offset = now.translation - (pivot + turn @ (base.translation - pivot) if angles and any(angles)
                                    else base.translation)
        size = scale * max(*map(abs, now.translation), *map(abs, base.translation), *map(abs, pivot))
        self.start_exact(context, self.move_label if angles is None else "Transform CAD", frames, frame, center,
                         [exact_move.rounded(value * scale, size) for value in axes.inverted() @ offset], angles)
        for one, placement in reached.items():
            restore_placement(one, placement)
        return {"RUNNING_MODAL"}

    def check(self, context):
        """Place the objects by the panel's numbers."""
        offset = Vector(self.exact_offset()) / millimeters_per_unit(context.scene)
        angles, turn = (self.rotate_x, self.rotate_y, self.rotate_z), None
        if self.exact_turns and any(angles):
            axes = self.exact_frames[self.exact_axes][0]
            turn = (axes @ Euler(angles, "XYZ").to_matrix() @ axes.inverted()).to_4x4()
        for obj, placement in self.placements.items():
            restore_placement(obj, placement)
            if turn is not None:
                turn_object(obj, self.originals[obj], turn, self.pivots[obj], placement["scale"], offset)
            elif offset.length_squared:
                obj.location = obj.location + self.inverses[obj] @ offset
        self.area.tag_redraw()
        return True

    def finish_exact(self, context):
        return self.confirm(context)

    def modal(self, context, event):
        if self.viewport_panel is not None:
            return self.exact_modal(context, event)
        if (context.area != self.area or context.workspace != self.workspace or context.scene != self.scene
                or event.type in {"ESC", "RIGHTMOUSE"}):
            self.cancel(context)
            return {"CANCELLED"}
        if context.region is None or context.region_data is None:
            return {"RUNNING_MODAL"}
        if event.type == "N" and event.value == "PRESS" and not self.dragging_handle:
            return self.open_numbers(context, event)
        confirm = ((event.type == "LEFTMOUSE" and event.value == ("RELEASE" if self.dragging_handle else "PRESS"))
                   or (event.type in {"RET", "NUMPAD_ENTER"} and event.value == "PRESS"))
        if event.value == "PRESS" and event.type in {"X", "Y", "Z"}:
            self.axis, self.turn = next_axis(self.axis, self.turn, "XYZ".index(event.type), self.frames)
            self.typed = ""
        elif event.type == "BACK_SPACE" and event.value == "PRESS":
            self.typed = self.typed[:-1]
        elif self.axis is not None and event.value == "PRESS" and event.unicode and event.unicode in "0123456789.,-":
            self.typed += event.unicode.replace(",", ".")
        elif not confirm and event.type not in {"MOUSEMOVE", "LEFT_CTRL", "RIGHT_CTRL", "LEFT_ALT", "RIGHT_ALT"}:
            return {"RUNNING_MODAL"}
        if event.type in {"MOUSEMOVE", "LEFT_CTRL", "RIGHT_CTRL", "LEFT_ALT", "RIGHT_ALT", "LEFTMOUSE"}:
            self.last_pointer = snapping.pointer_event(snapping.fine_event(self, event))
        self.reposition(context, self.last_pointer, exact=confirm)
        return self.confirm(context) if confirm else {"RUNNING_MODAL"}

    def confirm(self, context):
        try:
            if finish_transform(context, self.originals, self.exclude) and self.sketch_curves:
                curves.detach_moved_joints(context, self.exclude)
                sketch_editor.invalidate(context)
        except curves.ERRORS + (ReferenceError,) as error:
            self.cancel(context)
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.finish(context)
        return {"FINISHED"}

    def stop_cues(self, context):
        _move_axes.pop(self.area.as_pointer(), None)
        _move_frames.pop(self.area.as_pointer(), None)
        show_axis_line(self.area)
        snapping.show_axis_cue(context)

    def finish(self, context):
        from . import cad_ui

        self.stop_cues(context)
        _moving.pop(self.area.as_pointer(), None)
        self.area.header_text_set(None)
        cad_ui.set_active_tool(context)

    def cancel(self, context):
        for obj, placement in self.placements.items():
            restore_placement(obj, placement)
        context.view_layer.update()
        self.finish(context)


class CADWORKBENCH_OT_move_body(MoveModal, bpy.types.Operator):
    bl_idname = "cad_workbench.move_body"
    bl_label = "Move CAD"
    bl_description = ("Move selected CAD objects. Hold Ctrl to snap and use X, Y or Z to constrain the move to the axes of "
                      "Transform Orientation in the header. The same key again switches between Global and Local. "
                      "N opens a panel with exact numbers")
    bl_options = {"UNDO", "BLOCKING"}
    numbers: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})   # open the panel at once
    axis_handle: IntProperty(default=-1, min=-1, max=2, options={"HIDDEN", "SKIP_SAVE"})
    drag_handle: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        from . import surface_edit

        selected = context.selected_objects
        return (context.mode == "OBJECT" and context.region_data is not None
                and cad_interaction.in_workspace(context)
                and (sketch_editor.session(context) is None or selected_sketch_curves(context))
                and not bpy.ops.cad_workbench.move_curve_point.poll()
                and surface_edit.selected_vertex(context) is None
                and bool(selected) and all(cad_interaction.is_cad(obj) for obj in selected)
                and context.active_object in selected)

    def invoke(self, context, event):
        from . import history_ui, move_topology

        if not self.drag_handle and event.type == "G":
            if history_ui.primitive_chosen(context):
                # The primitive picked in History, not the body made from it.
                bpy.ops.cad_workbench.history_move("INVOKE_DEFAULT", grab=True)
                return {"CANCELLED"}
            if move_topology.takes_move_key(context):
                return {"PASS_THROUGH"}
        if not self.drag_handle:
            _move_gizmo.pop(context.area.as_pointer(), None)
        if self.numbers:
            if not exact_move.viewport_dialog.available(context):
                return {"CANCELLED"}
            self.start(context, sketch_curves=selected_sketch_curves(context))
            self.frames, self.turn = move_frames(context, context.active_object), 0
            context.window_manager.modal_handler_add(self)
            return self.open_numbers(context)
        return self.start_move(context, event, axis=None if self.axis_handle < 0 else self.axis_handle,
                               drag=self.drag_handle, sketch_curves=selected_sketch_curves(context))

    def move_header(self):
        header = super().move_header()
        return header if self.drag_handle else f"{header} · G for gizmo"

    def modal(self, context, event):
        if (self.viewport_panel is None and not self.drag_handle and event.type == "G" and event.value == "PRESS" and not event.is_repeat
                and context.area == self.area and context.workspace == self.workspace and context.scene == self.scene):
            self.cancel(context)
            _move_gizmo[self.area.as_pointer()] = move_selection(context)
            context.space_data.show_gizmo = True
            self.area.tag_redraw()
            return {"CANCELLED"}
        return super().modal(context, event)


class CADWORKBENCH_GT_move_arrow(bpy.types.Gizmo):
    bl_idname = "CADWORKBENCH_GT_move_arrow"

    # A thin shaft and a slim, pointed head (shaft radius, head radius, where they meet, tip).
    SHAFT, HEAD, START, NECK, TIP, SIDES = .011, .052, .32, 1.06, 1.32, 12

    def setup(self):
        points = []
        for index in range(self.SIDES):
            angle = index * math.tau / self.SIDES
            next_angle = (index + 1) * math.tau / self.SIDES
            a, b = (math.cos(angle), math.sin(angle)), (math.cos(next_angle), math.sin(next_angle))
            start_a, start_b = (*(v * self.SHAFT for v in a), self.START), (*(v * self.SHAFT for v in b), self.START)
            end_a, end_b = (*start_a[:2], self.NECK), (*start_b[:2], self.NECK)
            head_a, head_b = (*(v * self.HEAD for v in a), self.NECK), (*(v * self.HEAD for v in b), self.NECK)
            points.extend((start_a, start_b, end_a, end_a, start_b, end_b,
                           head_a, head_b, (0, 0, self.TIP), head_b, head_a, (0, 0, self.NECK)))
        self.shape = self.new_custom_shape("TRIS", points)

    def draw(self, context):
        self.draw_custom_shape(self.shape)

    def draw_select(self, context, select_id):
        self.draw_custom_shape(self.shape, select_id=select_id)


class CADWORKBENCH_GGT_move_body(bpy.types.GizmoGroup):
    bl_idname = "CADWORKBENCH_GGT_move_body"
    bl_label = "Move CAD"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_options = {"3D", "PERSISTENT"}

    @classmethod
    def poll(cls, context):
        from . import cad_ui

        key = context.area.as_pointer()
        if key not in _move_gizmo:
            return (CADWORKBENCH_OT_move_body.poll(context) and auto_move_gizmo(context)
                    and not cad_ui.menu_is_open(context))
        if (not CADWORKBENCH_OT_move_body.poll(context) or _move_gizmo[key] != move_selection(context)):
            _move_gizmo.pop(key, None)
            return False
        return (not cad_ui.menu_is_open(context)
                and cad_ui.active_tool_label(context) in {"", "CAD Select", "Move CAD", "Sketch", "Move Curve"})

    def setup(self, context):
        self.center = self.gizmos.new("GIZMO_GT_move_3d")
        self.center.properties.draw_style = "RING_2D"
        self.center.properties.draw_options = {"FILL_SELECT"}
        self.center.color = (0.82, 0.88, 0.95)
        self.center.color_highlight = (1.0, 1.0, 1.0)
        self.center.scale_basis = 0.2
        self.center.alpha = self.center.alpha_highlight = 1
        self.center.use_draw_modal = True
        props = self.center.target_set_operator(CADWORKBENCH_OT_move_body.bl_idname)
        props.drag_handle, props.axis_handle = True, -1
        self.arrows = []
        for axis, color in enumerate(((0.92, 0.28, 0.25), (0.40, 0.78, 0.37), (0.34, 0.58, 0.98))):
            arrow = self.gizmos.new(CADWORKBENCH_GT_move_arrow.bl_idname)
            arrow.color = color
            arrow.color_highlight = tuple(min(1.0, component + 0.2) for component in color)
            arrow.alpha = arrow.alpha_highlight = 1
            arrow.scale_basis = 0.79
            arrow.use_draw_modal = True
            props = arrow.target_set_operator(CADWORKBENCH_OT_move_body.bl_idname)
            props.drag_handle, props.axis_handle = True, axis
            self.arrows.append(arrow)

    def draw_prepare(self, context):
        obj = context.active_object
        origin = movement_pivot(context, obj)
        rotation = context.region_data.view_rotation
        matrix = rotation.to_matrix().to_4x4()
        matrix.translation = origin
        self.center.matrix_basis = matrix
        locked = locked_axis(context)
        self.center.hide = locked is not None
        axes = _move_frames.get(context.area.as_pointer()) or move_frames(context, obj)[0][0]
        for axis, arrow in enumerate(self.arrows):
            direction = axes.col[axis].copy()
            basis = direction.to_track_quat("Z", "Y").to_matrix().to_4x4()
            basis.translation = origin
            arrow.matrix_basis = basis
            projected, _ = body_axis_projection(context.region, context.region_data, origin, direction)
            arrow.hide = (projected is None or projected.length < 0.13
                          or (locked is not None and axis != locked))


class CADWORKBENCH_GGT_move_point(bpy.types.GizmoGroup):
    """Smart gizmo on a picked CAD curve point: arrows move it along X, Y or Z of Transform Orientation, the ring drags it freely.

    It runs Move Curve Point, so joined curves and the other selected points follow as with a drag.
    """
    bl_idname = "CADWORKBENCH_GGT_move_point"
    bl_label = "Move Curve Point"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_options = {"3D", "PERSISTENT"}

    @classmethod
    def poll(cls, context):
        from . import cad_ui

        label = cad_ui.active_tool_label(context)
        # While a point move is locked to X / Y / Z, the gizmo stays to show that axis alone.
        shown = label in {"CAD Select", "Sketch"} or (label == "Move Curve Point" and locked_axis(context) is not None)
        return (shown and not cad_ui.menu_is_open(context)
                and bpy.ops.cad_workbench.move_curve_point.poll()
                and curves.selected_point_world(context) is not None)

    def setup(self, context):
        self.center = self.gizmos.new("GIZMO_GT_move_3d")
        self.center.properties.draw_style = "RING_2D"
        self.center.properties.draw_options = {"FILL_SELECT"}
        self.center.color = (0.82, 0.88, 0.95)
        self.center.color_highlight = (1.0, 1.0, 1.0)
        self.center.scale_basis = 0.14
        self.center.alpha = self.center.alpha_highlight = 1
        props = self.center.target_set_operator("cad_workbench.move_curve_point")
        props.drag, props.keep_group = True, True
        self.arrows = []
        for axis, color in enumerate(((0.92, 0.28, 0.25), (0.40, 0.78, 0.37), (0.34, 0.58, 0.98))):
            arrow = self.gizmos.new(CADWORKBENCH_GT_move_arrow.bl_idname)
            arrow.color = color
            arrow.color_highlight = tuple(min(1.0, component + 0.2) for component in color)
            arrow.alpha = arrow.alpha_highlight = 1
            arrow.scale_basis = 0.6
            props = arrow.target_set_operator("cad_workbench.move_curve_point")
            props.drag, props.keep_group, props.axis_handle = True, True, "XYZ"[axis]
            self.arrows.append(arrow)

    def draw_prepare(self, context):
        origin = curves.selected_point_world(context)
        if origin is None:
            return
        normal = curves.point_move_plane(context, context.active_object)
        matrix = context.region_data.view_rotation.to_matrix().to_4x4()
        matrix.translation = origin
        self.center.matrix_basis = matrix
        locked = locked_axis(context)
        self.center.hide = locked is not None
        axes = _move_frames.get(context.area.as_pointer()) or move_frames(context, context.active_object)[0][0]
        for axis, arrow in enumerate(self.arrows):
            direction = axes.col[axis].copy()
            basis = direction.to_track_quat("Z", "Y").to_matrix().to_4x4()
            basis.translation = origin
            arrow.matrix_basis = basis
            projected, _ = body_axis_projection(context.region, context.region_data, origin, direction)
            # An axis that leaves the sketch plane would not move the point: no arrow for it.
            arrow.hide = (projected is None or projected.length < 0.13
                          or (normal is not None and abs(normal.dot(direction)) > 1e-5)
                          or (locked is not None and axis != locked))


def body_copy_poll(context):
    selected = context.selected_objects
    return (context.mode == "OBJECT" and context.region_data is not None
            and cad_interaction.in_workspace(context) and sketch_editor.session(context) is None
            and context.active_object in selected and all(cad_interaction.is_body(obj) for obj in selected))


def select_objects(context, objects, active):
    for obj in context.selected_objects:
        obj.select_set(False)
    for obj in objects:
        obj.select_set(True)
    context.view_layer.objects.active = active


def make_body_copies(context, sources):
    """Start a fresh CAD history from each selected body's current B-rep."""
    copies = {}
    try:
        for source in sources:
            obj = bpy.data.objects.new(source.name, None)
            copies[source] = obj
            hide_marker(obj)
            for collection in source.users_collection:
                collection.objects.link(obj)
            for key in (BREP_KEY, SURFACE_KEY, JUNCTIONS_KEY, FILLET_FACES_KEY):
                if key in source:
                    obj[key] = source[key]
            obj.matrix_world = source.matrix_world.copy()
            if context.space_data.local_view:
                obj.local_view_set(context.space_data, True)
        context.view_layer.update()
        return copies
    except Exception:
        for obj in copies.values():
            bpy.data.objects.remove(obj, do_unlink=True)
        raise


class RotateModal(MoveModal):
    """A move that R turns into a rotation and G back into a move. The angle, the pivot and the axis are shown in the
    viewport (cad_feedback.draw_rotation)."""
    rotation = None

    def move_header(self):
        return f"{super().move_header()} · R to rotate"

    def begin_rotation(self, context, event):
        """Turn the objects where the move has brought them."""
        shift = pointer_position(context, self.last_pointer) - self.pointer
        if self.axis is None and not self.last_pointer.ctrl and shift.length < 20 * context.preferences.system.ui_scale:
            # R right after Shift+D: the few pixels the hand has moved are not a move, the copy turns in place.
            for obj, (location, _) in self.locations.items():
                obj.location = location
        else:
            self.reposition(context, self.last_pointer, exact=True)
        context.view_layer.update()
        snapping.show_axis_cue(context)
        _move_axes.pop(self.area.as_pointer(), None)
        _move_frames.pop(self.area.as_pointer(), None)
        self.turn_here(context, event)

    def turn_here(self, context, event):
        pivots, center = rotation_pivots(context, list(self.originals))
        self.pointer = pointer_position(context, event)
        self.rotation = SimpleNamespace(
            bases={obj: obj.matrix_world.copy() for obj in self.originals}, pivots=pivots, center=center,
            placements={obj: own_placement(obj) for obj in self.originals},
            turned=0.0, bearing=None)   # turned: by the mouse so far, counterclockwise on screen
        self.frames = move_frames(context, context.active_object)
        self.axis, self.turn, self.typed = None, 0, ""
        self.follow_pointer(context, event)
        self.rotate(context, event)

    def follow_pointer(self, context, event):
        """Add the mouse's way around the pivot, so that whole turns count too. Shift makes it ten times finer."""
        state = self.rotation
        center = location_3d_to_region_2d(context.region, context.region_data, state.center)
        if center is None:
            return
        arm = pointer_position(context, event) - center
        if arm.length < 2:
            return   # on the pivot itself there is no direction
        bearing = math.atan2(arm.y, arm.x)
        if state.bearing is not None:
            step = (bearing - state.bearing + math.pi) % math.tau - math.pi
            state.turned += step * (snapping.FINE_FACTOR if event.shift else 1)
        state.bearing = bearing

    def rotate(self, context, event):
        state, view = self.rotation, context.region_data
        axes, frame = self.frames[self.turn]
        toward = view.view_rotation @ Vector((0, 0, 1))
        if self.axis is None:
            direction, name, side = toward, "View", 1
        else:
            direction, name = axes.col[self.axis].copy(), f"{frame} {'XYZ'[self.axis]}"
            if view.is_perspective:
                toward = view.view_matrix.inverted_safe().translation - state.center
            side = 1 if direction.dot(toward) >= 0 else -1   # the copy follows the mouse from either side of the axis
        try:
            angle, typed = math.radians(float(self.typed)), True
        except ValueError:
            angle, typed = state.turned * side, False
            if event.ctrl:
                settings = context.scene.tool_settings
                step = (settings.snap_angle_increment_3d_precision if event.shift else settings.snap_angle_increment_3d)
                if step > 0:
                    angle = round(angle / step) * step
        turn = Matrix.Rotation(angle, 4, direction)
        for obj, base in state.bases.items():
            if not angle:
                restore_placement(obj, state.placements[obj])   # exactly, without the rounding of a matrix
                continue
            turn_object(obj, base, turn, state.pivots[obj], state.placements[obj]["scale"])
        shown = f"{self.typed}°" if self.typed else sketch_input.format_value(math.degrees(angle), "°")
        show_axis_line(self.area, state.center, self.axis, direction)
        _rotations[self.area.as_pointer()] = SimpleNamespace(
            pivot=state.center, mouse=pointer_position(context, event), text=shown,
            state="typing" if self.typed else "snap" if event.ctrl and not typed else "live")
        self.area.header_text_set(f"Rotate {name} · {shown} · Type an angle · X / Y / Z for the axis · "
                                  "Hold Ctrl for steps · G to move · N for numbers")
        self.area.tag_redraw()

    def bring(self, context, event):
        if self.rotation is None:
            return super().bring(context, event)
        travel = (pointer_position(context, event) - self.pointer).length
        if not self.typed and not event.ctrl and travel < 20 * context.preferences.system.ui_scale:
            for obj, placement in self.rotation.placements.items():
                restore_placement(obj, placement)

    def stop_cues(self, context):
        _rotations.pop(self.area.as_pointer(), None)
        super().stop_cues(context)

    def modal(self, context, event):
        if self.viewport_panel is not None:
            return self.exact_modal(context, event)
        here = (context.area == self.area and context.workspace == self.workspace and context.scene == self.scene
                and context.region is not None and context.region_data is not None)
        pressed = event.value == "PRESS"
        if here and pressed and not event.is_repeat and not event.ctrl and not event.alt:
            if event.type == "N":
                return self.open_numbers(context, event)
            if event.type == "R" and self.rotation is None:
                self.begin_rotation(context, event)
                return {"RUNNING_MODAL"}
            if event.type == "G" and self.rotation is not None:
                self.rotation = None
                _rotations.pop(self.area.as_pointer(), None)
                show_axis_line(self.area)
                context.view_layer.update()
                self.begin_move(context, event)
                self.area.tag_redraw()
                return {"RUNNING_MODAL"}
        if self.rotation is None or not here or event.type in {"ESC", "RIGHTMOUSE"}:
            return super().modal(context, event)
        confirm = pressed and event.type in {"LEFTMOUSE", "RET", "NUMPAD_ENTER"}
        if pressed and event.type in {"X", "Y", "Z"}:
            self.axis, self.turn = next_axis(self.axis, self.turn, "XYZ".index(event.type), self.frames)
        elif pressed and event.type == "BACK_SPACE":
            self.typed = self.typed[:-1]
        elif pressed and event.unicode == "-":
            self.typed = self.typed[1:] if self.typed.startswith("-") else f"-{self.typed}"
        elif pressed and event.unicode and event.unicode in "0123456789.,":
            if event.unicode.isdigit() or "." not in self.typed:
                self.typed += event.unicode.replace(",", ".")
        elif event.type in {"MOUSEMOVE", "LEFTMOUSE"}:
            self.follow_pointer(context, event)
        elif not confirm and event.type not in {"LEFT_CTRL", "RIGHT_CTRL", "LEFT_SHIFT", "RIGHT_SHIFT"}:
            return {"RUNNING_MODAL"}
        self.rotate(context, event)
        return self.confirm(context) if confirm else {"RUNNING_MODAL"}


class CADWORKBENCH_OT_duplicate_body(RotateModal, bpy.types.Operator):
    bl_idname = "cad_workbench.duplicate_body"
    bl_label = "Duplicate CAD"
    bl_description = ("Duplicate the current CAD shape as an independent body and position it. "
                      "Press R to rotate the copy, G to move it again, N for exact numbers")
    bl_options = {"UNDO", "BLOCKING"}

    @classmethod
    def poll(cls, context):
        return body_copy_poll(context)

    def execute(self, context):
        self.sources = list(context.selected_objects)
        self.source_active = context.active_object
        self.copies = make_body_copies(context, self.sources)
        cad_interaction.clear_selection(context)
        select_objects(context, self.copies.values(), self.copies[self.source_active])
        return {"FINISHED"}

    def invoke(self, context, event):
        self.rotation = None
        self.execute(context)
        return self.start_move(context, event)

    def cancel(self, context):
        for obj in self.copies.values():
            bpy.data.objects.remove(obj, do_unlink=True)
        select_objects(context, self.sources, self.source_active)
        self.finish(context)


class CADWORKBENCH_OT_rotate_body(RotateModal, bpy.types.Operator):
    bl_idname = "cad_workbench.rotate_body"
    bl_label = "Rotate CAD"
    bl_description = ("Rotate the selected CAD bodies around Transform Pivot Point with the angle shown at the mouse. "
                      "X, Y or Z sets the axis, the same key again switches between Global and Local. Type an angle or "
                      "hold Ctrl for steps, N opens a panel with exact numbers")
    bl_options = {"UNDO", "BLOCKING"}

    @classmethod
    def poll(cls, context):
        return body_copy_poll(context)

    def invoke(self, context, event):
        self.start(context)
        _move_gizmo.pop(self.area.as_pointer(), None)
        self.turn_here(context, event)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}


class CADWORKBENCH_OT_copy_bodies(bpy.types.Operator):
    bl_idname = "cad_workbench.copy_bodies"
    bl_label = "Copy CAD Bodies"
    bl_description = "Copy the current CAD shapes as independent bodies to the Blender clipboard"

    @classmethod
    def poll(cls, context):
        return body_copy_poll(context) and bpy.ops.view3d.copybuffer.poll()

    def execute(self, context):
        sources, active = list(context.selected_objects), context.active_object
        copies = make_body_copies(context, sources)
        try:
            select_objects(context, copies.values(), copies[active])
            return bpy.ops.view3d.copybuffer()
        finally:
            for obj in copies.values():
                bpy.data.objects.remove(obj, do_unlink=True)
            select_objects(context, sources, active)


class CADWORKBENCH_OT_align_by_surface(bpy.types.Operator):
    bl_idname = "cad_workbench.align_by_surface"
    bl_label = "Align by Surface"
    bl_description = "Align the selected CAD face or body to another surface. Press M to toggle placement"
    bl_options = {"UNDO", "BLOCKING"}

    place: BoolProperty(name="Place on Surface", default=True, options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return (context.mode == "OBJECT" and context.region_data is not None
                and cad_interaction.in_workspace(context) and sketch_editor.session(context) is None
                and cad_interaction.is_body(obj) and obj.select_get() and len(context.selected_objects) == 1)

    def invoke(self, context, event):
        from . import cad_ui

        self.area, self.workspace, self.scene = context.area, context.workspace, context.scene
        self.obj = context.active_object
        self.initial = self.obj.matrix_world.copy()
        self.exclude = {self.obj, *self.obj.children_recursive}
        self.anchor = self.initial.translation.copy()
        source_normal = Vector((0, 0, 1))
        self.mate = False
        if match := face_tools.selected_face(context, planar=True):
            _, selection = match
            model = viewport.geometry(context, self.obj)
            self.anchor = self.initial @ Vector(selection.point)
            source_normal = model.face_normal(selection.index)
            self.mate = True
        self.normal = (self.initial.to_3x3().inverted_safe().transposed() @ source_normal).normalized()
        if not self.normal.length_squared:
            self.report({"ERROR"}, "The source has no surface normal.")
            return {"CANCELLED"}
        self.pointer = pointer_position(context, event)
        cad_ui.set_active_tool(context, self.bl_label)
        self.update_header()
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def update_header(self):
        mode = "Place on Surface" if self.place else "Rotate in Place"
        self.area.header_text_set(f"Align by Surface · Click a target face · M: {mode} · Esc to cancel")

    def preview(self, context, *, exact):
        visibility = snapping.SnapVisibility(context, self.exclude)
        hit = visibility.nearest_face(*visibility.ray(self.pointer), curved=True)
        if hit is None or not hit[2].length_squared:
            self.obj.matrix_world = self.initial
            snapping.show_axis_cue(context)
            self.area.tag_redraw()
            return False

        _, point, normal, _, surface, _ = hit
        if exact and surface is not None:
            if precise := snapping.exact_surface(context, surface, point):
                point, normal = precise
        rotation = self.normal.rotation_difference(-normal if self.mate else normal)
        matrix = rotation.to_matrix().to_4x4() @ self.initial
        pivot = point if self.place else self.anchor
        matrix.translation = pivot + rotation @ (self.initial.translation - self.anchor)
        self.obj.matrix_world = matrix
        snapping.show_axis_cue(context, point, "Face")
        self.area.tag_redraw()
        return True

    def modal(self, context, event):
        if (context.area != self.area or context.workspace != self.workspace or context.scene != self.scene
                or event.type in {"ESC", "RIGHTMOUSE"}):
            self.cancel(context)
            return {"CANCELLED"}
        if context.region is None or context.region_data is None:
            return {"RUNNING_MODAL"}
        confirm = event.value == "PRESS" and event.type in {"LEFTMOUSE", "RET", "NUMPAD_ENTER"}
        if event.type == "M" and event.value == "PRESS":
            self.place = not self.place
            self.update_header()
        elif event.type == "MOUSEMOVE" or (confirm and event.type == "LEFTMOUSE"):
            self.pointer = pointer_position(context, event)
        elif not confirm:
            return {"RUNNING_MODAL", "PASS_THROUGH"}
        if not self.preview(context, exact=confirm) or not confirm:
            return {"RUNNING_MODAL"}
        try:
            finish_transform(context, {self.obj: self.initial}, self.exclude)
        except curves.ERRORS + (ReferenceError,) as error:
            self.cancel(context)
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.finish(context)
        return {"FINISHED"}

    def finish(self, context):
        from . import cad_ui

        snapping.show_axis_cue(context)
        self.area.header_text_set(None)
        cad_ui.set_active_tool(context)

    def cancel(self, context):
        self.obj.matrix_world = self.initial
        context.view_layer.update()
        self.finish(context)


def register():
    bpy.utils.register_class(CADWORKBENCH_OT_move_body)
    bpy.utils.register_class(CADWORKBENCH_GT_move_arrow)
    bpy.utils.register_class(CADWORKBENCH_GGT_move_body)
    bpy.utils.register_class(CADWORKBENCH_GGT_move_point)
    bpy.utils.register_class(CADWORKBENCH_OT_duplicate_body)
    bpy.utils.register_class(CADWORKBENCH_OT_rotate_body)
    bpy.utils.register_class(CADWORKBENCH_OT_copy_bodies)
    bpy.utils.register_class(CADWORKBENCH_OT_align_by_surface)


def unregister():
    _move_lines.clear()
    _rotations.clear()
    _moving.clear()
    _move_gizmo.clear()
    _move_axes.clear()
    _move_frames.clear()
    _curve_shape[:] = None, None
    bpy.utils.unregister_class(CADWORKBENCH_OT_align_by_surface)
    bpy.utils.unregister_class(CADWORKBENCH_OT_copy_bodies)
    bpy.utils.unregister_class(CADWORKBENCH_OT_rotate_body)
    bpy.utils.unregister_class(CADWORKBENCH_OT_duplicate_body)
    bpy.utils.unregister_class(CADWORKBENCH_GGT_move_point)
    bpy.utils.unregister_class(CADWORKBENCH_GGT_move_body)
    bpy.utils.unregister_class(CADWORKBENCH_GT_move_arrow)
    bpy.utils.unregister_class(CADWORKBENCH_OT_move_body)
