# SPDX-License-Identifier: GPL-3.0-or-later
"""Interactively place and size CAD primitives."""

from math import ceil, copysign, floor, pi
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Quaternion, Vector

from . import cad_interaction, cad_ui, curves, millimeters_per_unit, sketch_editor, snapping


OBJECT_MODES = snapping.GEOMETRY_MODES | snapping.FACE_MODES
BOX_OPTIONS = (("C", "centered", "From Center"), ("S", "square", "Square Base"))
_placement_grids = {}
_box_draws = {}


class PlacementGrid:
    def __init__(self, overlay):
        self.overlay = overlay
        self.visibility = overlay.show_floor, overlay.show_ortho_grid
        overlay.show_floor = overlay.show_ortho_grid = False
        self.render = None

    def show(self, frame, step):
        self.frame, self.step = frame, step

    def draw(self, context):
        # The view determines which part of the lattice to draw. The snap point only moves the cue.
        view = context.region_data
        center = self.frame.inverted_safe() @ view.view_location
        stride = max(1, ceil(view.view_distance / (64 * self.step)))
        spacing = self.step * stride
        indices = (round(center[axis] / spacing) for axis in range(2))
        self.ranges = tuple((index - 80, index + 80) for index in indices)
        self.render = sketch_editor.draw_grid_lines(self.frame, spacing, self.ranges, self.render)

    def finish(self):
        try:
            self.overlay.show_floor, self.overlay.show_ortho_grid = self.visibility
        except ReferenceError:
            pass


def clear_grid(area_id):
    if (grid := _placement_grids.pop(area_id, None)) is not None:
        grid.finish()


def clear_sessions():
    for grid in _placement_grids.values():
        grid.finish()
    _placement_grids.clear()
    _box_draws.clear()


def active_box(context):
    session = _box_draws.get(context.area.as_pointer())
    if session is not None and session.workspace == context.workspace and session.scene == context.scene:
        return session
    return None


def draw_grid(context):
    grid = _placement_grids.get(context.area.as_pointer())
    if grid is not None and context.space_data.overlay.show_overlays:
        grid.draw(context)


def workplane(context):
    selected = sketch_editor.selected_workplane(context)
    if selected:
        return selected[1]
    scene = context.scene
    projection = scene.cad_workbench_sketch_projection if scene.is_property_set(sketch_editor.PROJECTION_KEY) else "XY"
    return sketch_editor.drawing_plane(context, projection)


def snap_modes(context, event):
    if event.alt or (event.ctrl and context.scene.tool_settings.use_snap):
        return set(), set()
    configured = snapping.modes(context, event)
    objects, grid = configured & OBJECT_MODES, configured & snapping.GRID_MODES
    return objects, grid


def show_grid(context, plane):
    """Show the snapping grid of `plane` in place of Blender's floor; returns its frame and step."""
    area_id = context.area.as_pointer()
    frame, step = snapping.sketch_grid(context, plane)
    if area_id not in _placement_grids:
        _placement_grids[area_id] = PlacementGrid(context.space_data.overlay)
    _placement_grids[area_id].show(frame, step)
    return frame, step


def grid_point(frame, step, world):
    """The grid node nearest to `world`."""
    local = frame.inverted_safe() @ world
    return frame @ Vector((round(local.x / step) * step, round(local.y / step) * step, 0))


def plane_point(context, event, frame, *, exact, project=False):
    object_modes, grid = snap_modes(context, event)
    if grid:
        grid_frame, step = show_grid(context, frame)
    else:
        clear_grid(context.area.as_pointer())
    if hit := snapping.spatial_hit(context, event, exact=exact, active=object_modes, visible_only=True,
                                    curved_face=not project, mesh_normal=not project):
        point, label, normal = hit[:3]
        surface, on_mesh = hit[3:] if not project else (None, False)
        if project:
            local = frame.inverted_safe() @ point
            point = frame @ Vector((local.x, local.y, 0))
        snapping.show_axis_cue(context, point, label)
        return point, normal, surface, on_mesh
    point = curves.plane_point(context, event, frame)
    if point is None:
        snapping.show_axis_cue(context)
        return None
    world = frame @ (Vector(point) / millimeters_per_unit(context.scene))
    if grid:
        world = grid_point(grid_frame, step, world)
        snapping.show_axis_cue(context, world, "Grid")
    else:
        snapping.show_axis_cue(context)
    return world, None, None, False


def placement_frame(context, event, frame, *, exact):
    hit = plane_point(context, event, frame, exact=exact)
    if hit is None:
        return None, None
    point, normal, surface, on_mesh = hit
    if exact and surface and (accurate := snapping.exact_surface(context, surface, point)):
        point, normal = accurate
        snapping.show_axis_cue(context, point, "Face")
    if not context.scene.cad_workbench_primitive_align_surface:
        normal = surface = None
    if on_mesh and normal is not None:
        frame = sketch_editor.mesh_plane(context, point, normal)
        frame.translation = point
        return frame, None
    frame = (normal.to_track_quat("Z", "Y").to_matrix().to_4x4()
             if normal is not None and normal.length_squared > 1e-12 else frame.copy())
    frame.translation = point
    return frame, surface


class PrimitiveDraw:
    def __init__(self, context, *, kind, centered, height):
        self.area = context.area
        self.area_id = self.area.as_pointer()
        self.workspace = context.workspace
        self.scene = context.scene
        self.centered = centered
        self.square = False
        self.kind = kind
        self.rectangular_footprint = kind in {"BOX", "TRIANGLE"}
        self.label = kind.title()
        self.scale = millimeters_per_unit(context.scene)
        self.default_height = height / self.scale
        self.workplane = workplane(context)
        self.plane = None
        self.anchor_plane = None
        self.footprint_point = None
        self.surface = None
        self.size = self.center = None
        self.radius = 0.0
        self.height_start = None
        self.option_pressed = None
        self.rebase_height = False
        if kind == "BOX":
            _box_draws[self.area_id] = self
        self.prompt_footprint()

    def close(self):
        if _box_draws.get(self.area_id) is self:
            del _box_draws[self.area_id]

    def prompt_footprint(self):
        instructions = {
            "BOX": "Pick the center and drag out the base" if self.centered else "Pick a corner and drag out the base",
            "CYLINDER": "Pick the base center and drag out the radius",
            "SPHERE": "Pick the center and drag out the radius",
            "CAPSULE": "Pick the bottom point and drag out the radius",
            "TRIANGLE": "Pick a corner and drag out the triangular base",
        }
        self.area.header_text_set(f"{self.label} · {instructions[self.kind]} · Alt places freely · Esc cancels")

    @staticmethod
    def pointer(context, event):
        return Vector((event.mouse_x - context.region.x, event.mouse_y - context.region.y))

    def footprint(self, context, event, *, exact):
        hit = plane_point(context, event, self.plane, exact=exact, project=True)
        if hit is None:
            return False
        point = hit[0]
        self.footprint_point = point
        anchor = self.plane.translation
        if self.rectangular_footprint:
            self.set_rectangular_footprint(point)
        else:
            self.base = anchor
            self.radius = (point - anchor).length
        extent = min(self.size.x, self.size.y) if self.rectangular_footprint else self.radius
        valid = extent * self.scale >= 0.001
        if valid and exact and self.kind == "BOX" and self.surface and not self.centered:
            self.seat_box(context)
        self.preview(context, 0)
        return valid

    def set_rectangular_footprint(self, point):
        x, y, _ = self.plane.inverted_safe() @ point
        self.reverse_triangle = self.kind == "TRIANGLE" and y < 0
        if self.square:
            side = max(abs(x), abs(y))
            x, y = copysign(side, x), copysign(side, y)
        modifier = 2 if self.centered else 1
        self.size = Vector((abs(x) * modifier, abs(y) * modifier, 0.0))
        self.base = self.plane.translation if self.centered else self.plane @ Vector((x / 2, y / 2, 0))

    def seat_box(self, context):
        # A flat base touches a rounded face at its center. The first click still sets the drawn footprint.
        if contact := snapping.exact_surface(context, self.surface, self.base):
            point, normal = contact
            initial_normal = self.plane.to_3x3().col[2]
            if initial_normal.dot(normal) > 0:
                turn = initial_normal.rotation_difference(normal)
                self.plane = (turn @ self.plane.to_quaternion()).to_matrix().to_4x4()
                self.plane.translation = self.base = point

    def preview(self, context, height):
        matrix = self.plane.copy()
        self.signed_extent = height
        self.height = abs(height) * (2 if self.centered else 1)
        self.orientation = matrix.to_quaternion()
        self.center = self.base.copy()
        if self.rectangular_footprint:
            if not self.centered:
                self.center += matrix.to_3x3().col[2] * (height / 2)
            self.size.z = self.height
            if self.reverse_triangle:
                self.orientation = self.orientation @ Quaternion((0, 0, 1), pi)
                matrix = self.orientation.to_matrix().to_4x4()
            matrix.translation = self.center
            cad_interaction.set_box_preview(context, matrix, self.size, triangle=self.kind == "TRIANGLE")
        else:
            if self.kind != "SPHERE" and height < 0:
                self.orientation = self.orientation @ Quaternion((1, 0, 0), pi)
            matrix = self.orientation.to_matrix().to_4x4()
            matrix.translation = self.base
            cad_interaction.set_round_preview(context, matrix, self.radius, self.height, kind=self.kind)

    def start_height(self, context, event):
        self.height_start = self.pointer(context, event)
        self.height_pointer = self.height_start
        self.height_extent = self.default_height / (2 if self.centered else 1)
        if self.kind == "CAPSULE":
            self.height_extent = max(self.default_height, 3 * self.radius)
        clear_grid(self.area.as_pointer())
        normal = self.plane.to_3x3().col[2]
        grid = snapping.modes(context, event) & snapping.GRID_MODES
        self.preview(context, self.snap_height(context, event, normal, self.height_extent, grid, exact=False))
        self.area.header_text_set(f"{self.label} · Move to set height · Click or Enter to create · Esc cancels")

    def snap_height(self, context, event, normal, extent, active, *, exact):
        minimum = 2 * self.radius if self.kind == "CAPSULE" else 0
        # Heights snap to vertices and edges only: the face under the pointer gives no height (the pointer is
        # beside the body, not on it), and its hit flipped the cue between Face and Grid at every move.
        points = active - snapping.FACE_MODES
        if points and (hit := snapping.spatial_hit(context, event, exact=exact, active=points, visible_only=True)):
            target, label, _ = hit
            distance = (target - self.base).dot(normal)
            if abs(distance) >= max(minimum, 0.001 / self.scale):
                snapping.show_axis_cue(context, target, label)
                return distance
        if not active.intersection(snapping.GRID_MODES):
            snapping.show_axis_cue(context)
            return copysign(max(abs(extent), minimum), extent)
        frame, step = snapping.sketch_grid(context, self.plane)
        start = 0
        if "GRID" in active:
            # Axis-aligned construction planes share the scene's lattice.
            axis = max(range(3), key=lambda i: abs(normal[i]))
            tilted = any(abs(normal[i]) >= 1e-6 for i in range(3) if i != axis)
            origin = frame.translation if tilted else Vector((0, 0, 0))
            start = (self.base - origin).dot(normal)
            label = "Grid"
        else:
            step /= 2 if self.centered else 1
            label = "Increment"
        snapped = round((start + extent) / step) * step - start
        if minimum and abs(snapped) < minimum:
            index = floor((start - minimum) / step) if extent < 0 else ceil((start + minimum) / step)
            snapped = index * step - start
        snapping.show_axis_cue(context, self.base + normal * snapped, label)
        return snapped

    def adjust_height(self, context, event, *, exact):
        self.height_pointer = self.pointer(context, event)
        if self.rebase_height:
            self.height_start = self.height_pointer
            self.rebase_height = False
        region, view = context.region, context.region_data
        normal = self.plane.to_3x3().col[2]
        def project(point):
            return location_3d_to_region_2d(region, view, point)

        origin = project(self.base)
        end = project(self.base + normal / self.scale)
        if origin is None or end is None:
            return
        delta = end - origin
        up = view.view_rotation @ Vector((0, 1, 0))
        if abs(normal.dot(view.view_rotation @ Vector((0, 0, 1)))) > 0.98 or delta.length_squared <= 1e-10:
            vertical = project(self.base + up / self.scale)
            if vertical is None or (vertical - origin).length_squared <= 1e-10:
                return
            delta = vertical - origin
        move = self.height_pointer - self.height_start
        extent = self.height_extent + (move.dot(delta) / delta.length_squared) / self.scale
        active = snapping.modes(context, event)
        if not active:
            objects, grid = snap_modes(context, event)
            active = (objects & {"VERTEX", "EDGE_MIDPOINT"}) | grid
        extent = self.snap_height(context, event, normal, extent, active, exact=exact)
        self.preview(context, extent)
        self.prompt_height()

    def prompt_height(self):
        self.area.header_text_set(f"{self.label} · Height {self.height * self.scale:.3f} mm · Click or Enter to create")

    def toggle_box_option(self, context, event, field, *, mouse=False):
        setting_height = self.height_start is not None
        height = copysign(self.height, self.signed_extent) if setting_height else 0.0
        setattr(self, field, not getattr(self, field))
        extent = height / (2 if self.centered else 1)
        if self.footprint_point is not None:
            self.plane = self.anchor_plane
            self.set_rectangular_footprint(self.footprint_point)
            if setting_height and self.surface and not self.centered:
                self.seat_box(context)
            grid = snapping.modes(context, event) & snapping.GRID_MODES
            if setting_height and grid:
                extent = self.snap_height(context, event, self.plane.to_3x3().col[2], extent, grid, exact=False)
            else:
                snapping.show_axis_cue(context)
            self.preview(context, extent)
        if setting_height:
            self.height_start = self.height_pointer
            self.height_extent = extent
            self.rebase_height |= mouse
            self.prompt_height()
        else:
            self.prompt_footprint()
        self.area.tag_redraw()

    def handle_box_controls(self, context, event, *, press, release):
        if self.kind != "BOX":
            return False
        if event.value == "PRESS" and not (event.ctrl or event.alt or event.shift or event.oskey):
            for key, field, _ in BOX_OPTIONS:
                if event.type == key:
                    if not event.is_repeat:
                        self.toggle_box_option(context, event, field)
                    return True
        if not cad_ui.dock_visible(context):
            return False
        pointer = self.pointer(context, event)
        field = next((field for _, field, _, bounds in cad_ui.box_controls(context)
                      if cad_ui.inside_box(pointer, bounds)), None)
        if press and field is not None:
            self.option_pressed = field
            return True
        if release and self.option_pressed is not None:
            if field == self.option_pressed:
                self.toggle_box_option(context, event, field, mouse=True)
            self.option_pressed = None
            return True
        return event.type == "MOUSEMOVE" and (field is not None or self.option_pressed is not None)

    def modal(self, context, event):
        if (context.area != self.area or context.workspace != self.workspace or context.scene != self.scene
                or (event.value == "PRESS" and event.type in {"ESC", "RIGHTMOUSE"})):
            return {"CANCELLED"}
        if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE"}:
            return {"PASS_THROUGH"}
        if context.region is None or context.region.type != "WINDOW" or context.region_data is None:
            return {"RUNNING_MODAL"}
        press = event.type == "LEFTMOUSE" and event.value == "PRESS"
        release = event.type == "LEFTMOUSE" and event.value == "RELEASE"
        if self.handle_box_controls(context, event, press=press, release=release):
            return {"RUNNING_MODAL"}
        enter = event.type in {"RET", "NUMPAD_ENTER"} and event.value == "PRESS"
        move = event.type in {"MOUSEMOVE", "LEFT_CTRL", "RIGHT_CTRL", "LEFT_ALT", "RIGHT_ALT"}
        if self.height_start is not None:
            if move or press:
                self.adjust_height(context, event, exact=press)
            if (press or enter) and self.height * self.scale >= 0.001:
                return {"FINISHED"}
        elif self.plane is None:
            if press or move:
                frame, surface = placement_frame(context, event, self.workplane, exact=press)
                self.area.tag_redraw()
                if press:
                    self.anchor_plane = self.plane = frame
                    self.surface = surface
        elif move or release or enter:
            valid = self.footprint(context, event, exact=release or enter)
            if release or enter:
                if valid:
                    if self.kind == "SPHERE":
                        return {"FINISHED"}
                    self.start_height(context, event)
                else:
                    self.plane = None
                    self.footprint_point = None
                    cad_interaction.set_box_preview(context)
                    self.prompt_footprint()
        return {"RUNNING_MODAL"}
