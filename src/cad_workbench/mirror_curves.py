# SPDX-License-Identifier: GPL-3.0-or-later
"""Mirror sketch curves about a plane: the copies are ordinary curves of their own, of the same kind and in the same
sketch, so a drawn line keeps its points, a circle its radius and a spline its control points."""

import json
from uuid import uuid4

import bpy
from bpy.props import EnumProperty, FloatProperty, FloatVectorProperty
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector
import numpy as np

from . import BREP_KEY, cad_interaction, creation_collection, curves, millimeters_per_unit, mirror, operation_preview
from . import run_engine, sketch_editor, snapping, viewport, viewport_dialog


AXES = tuple(mirror.KEY_PLANES)                                 # X, Y, Z
PLANE_AXES = {plane: AXES.index(key) for key, plane in mirror.KEY_PLANES.items()}
ALIGNED = 5e-7                 # float32 error of a rotation: a smaller tilt is none
COPY_COLOR = (.98, .82, .41, 1)


def sources(context):
    """The selected curves Mirror works on, or () when the active object is a CAD body (that is mirrored instead).
    Fills and sketch planes picked along with the curves do not count."""
    active = context.active_object
    if (sketch_editor.session(context) is None and active is not None and active.select_get()
            and active.get(BREP_KEY) and curves.REGION_KEY not in active and not curves.is_profile(active)):
        return ()
    return tuple(obj for obj in getattr(context, "selected_objects", ())
                 if curves.is_profile(obj) and curves.REGION_KEY not in obj and not obj.get(curves.JOIN_SOURCE_KEY)
                 and not obj.get(sketch_editor.SKETCH_GROUP))


def world_matrix(obj):
    return np.array(obj.matrix_world, dtype=np.float64)


def plane_axes(context, objects):
    """(the three directions X, Y and Z mirror along, whether they are the world's, the index of the one across the
    curves' common plane or None). Curves drawn on a slanted face use the axes of their sketch: about a world plane
    they would leave it."""
    world = [Vector(axis) for axis in np.identity(3)]
    editing = sketch_editor.session(context)
    planes = [anchor.matrix_world for anchor in (editing.anchor if editing is not None else None,
                                                 objects[0].cad_workbench_sketch_group) if anchor is not None]
    plane = next((matrix for matrix in (*planes, objects[0].matrix_world)
                  if all(sketch_editor.coplanar(context, obj, matrix) for obj in objects)), None)
    if plane is None:
        return world, True, None
    axes = [column.normalized() for column in plane.to_3x3().col]
    across = max(range(3), key=lambda index: abs(axes[2][index]))
    if abs(axes[2][across]) > .999999:
        return world, True, across
    return axes, False, 2


# ---------------------------------------------------------------- geometry

def reflection(normal, distance, units):
    """World matrix (scene units, float64) reflecting in the plane {p : p . normal = distance (mm)}."""
    matrix = np.identity(4)
    matrix[:3, :3] -= 2 * np.outer(normal, normal)
    matrix[:3, 3] = 2 * distance / units * normal
    return matrix


def is_spiral(obj):
    return curves.SPIRAL_KEY in obj and curves.TRIMMED_KEY not in obj


def copy_placement(obj, normal, across, units):
    """(matrix, turn, shift) of the mirrored copy: its object matrix, and the reflection `turn` (3x3) and `shift` (mm)
    that take the original's local points to the copy's. An object matrix cannot hold a reflection, so the points
    do. The copy keeps the original's orientation where it can, and always stays flat in its own XY plane."""
    world = world_matrix(obj)
    basis = world[:3, :3]
    lengths = np.linalg.norm(basis, axis=0)
    if lengths.min() < 1e-9:
        raise ValueError("The curve must have nonzero scale along its axes.")
    local = (basis / lengths).T @ normal
    axis = int(np.argmax(np.abs(local)))
    kind = (json.loads(obj[curves.SKETCH_KEY])["kind"]
            if curves.SKETCH_KEY in obj and curves.TRIMMED_KEY not in obj else "")
    keep = False
    if is_spiral(obj):
        flip = np.array((0.0, 1.0, 0.0))   # the start on local X stays; the winding turns round
    elif np.abs(np.delete(local, axis)).max() < ALIGNED:
        flip, keep = np.identity(3)[axis], True
    elif abs(local[2]) < ALIGNED and np.ptp(lengths) <= 1e-6 * lengths.max() and kind != "RECT":
        flip, keep = np.array((local[0], local[1], 0.0)), True
        flip /= np.linalg.norm(flip)
    else:   # a rectangle's sides run along its local axes, so the copy's object turns instead of its points
        flip = np.array((1.0, 0.0, 0.0))
    turn = np.identity(3) - 2 * np.outer(flip, flip)
    placed = across @ world
    placed[:3, :3] = basis if keep else placed[:3, :3] @ turn
    matrix = Matrix(placed.tolist())
    # Blender keeps the matrix in float32; what that rounds off goes into the points, except across the curve's plane.
    shift = (np.linalg.inv(np.array(matrix, dtype=np.float64)) @ across @ world)[:3, 3] * units
    shift[2] = 0.0
    return matrix, turn, flip, shift


def sketch_points(obj, units):
    """World positions (mm) of a sketch curve's points, else None."""
    if curves.TRIMMED_KEY in obj or curves.SKETCH_KEY not in obj:
        return None
    world = world_matrix(obj)
    points = np.array(json.loads(obj[curves.SKETCH_KEY])["points"], dtype=np.float64).reshape((-1, 3))
    return points @ world[:3, :3].T + world[:3, 3] * units


def meeting_distance(objects, normal, distance, units):
    """`distance` moved exactly onto a curve end that lies in the plane up to float32 rounding, so that the curve and
    its copy meet there. A gap left on purpose stays (engine.mirror_plane_shift does the same for bodies)."""
    best = None
    for obj in objects:
        if (points := sketch_points(obj, units)) is None:
            continue
        reach = max(1e-4, 1e-6 * np.abs(points).max())
        for gap in points[[0, -1]] @ normal - distance:
            if abs(gap) <= reach and (best is None or abs(gap) < abs(best)):
                best = gap
    return distance + (best or 0.0)


def lies_on_itself(context, obj, normal, distance, units):
    """The copy would coincide with the original: a circle centred on the plane, a symmetric outline, a curve that
    lies in the plane."""
    world = world_matrix(obj)
    if curves.TRIMMED_KEY not in obj and curves.CIRCLE_KEY in obj:
        axis = world[:3, 2] / max(np.linalg.norm(world[:3, 2]), 1e-12)
        center = world[:3, 3] * units
        tilt = abs(axis @ normal)
        return abs(center @ normal - distance) <= max(1e-3, 2e-6 * np.abs(center).max()) and (
            tilt < 1e-5 or tilt > 1 - 1e-9)
    points = sketch_points(obj, units)
    # Matching points do not make a matching curve where an end tangent bends it: look at the drawn curve then.
    if points is None or json.loads(obj[curves.SKETCH_KEY]).keys() & {"start_tangent", "end_tangent"}:
        if (model := viewport.geometry(context, obj)) is None:
            return False
        drawn = [point for edge in model.edges for point in edge]
        if not drawn:
            return False
        drawn = (np.array(drawn) @ world[:3, :3].T + world[:3, 3]) * units
        return np.abs(drawn @ normal - distance).max() <= max(1e-3, 2e-6 * np.abs(drawn).max())
    near = max(1e-3, 2e-6 * np.abs(points).max())
    reflected = points - 2 * np.outer(points @ normal - distance, normal)
    if json.loads(obj[curves.SKETCH_KEY])["closed"]:
        orders = [np.roll(way, step, axis=0) for way in (reflected, reflected[::-1]) for step in range(len(points))]
    else:
        orders = [reflected, reflected[::-1]]
    return any(np.abs(points - order).max() <= near for order in orders)


def mirrored_sketch(obj, turn, shift, normal, distance, units, tokens):
    """(the copy's sketch, indices of the points in the plane that the copy shares with the original)."""
    sketch = json.loads(obj[curves.SKETCH_KEY])
    world = sketch_points(obj, units)
    near = max(1e-3, 2e-6 * np.abs(world).max())
    inside = set(np.flatnonzero(np.abs(world @ normal - distance) <= near).tolist())
    points = np.array(sketch["points"], dtype=np.float64).reshape((-1, 3)) @ turn.T + shift
    copy = {**sketch, "points": points.tolist()}
    for key in ("start_tangent", "end_tangent", "start_tangent_off", "end_tangent_off"):
        if copy.get(key) is not None:
            copy[key] = (turn @ np.array(copy[key], dtype=np.float64)).tolist()
    # Points that move together in the original move together in the copy; a point in the plane belongs to both.
    joints = {}
    for index, token in sketch.get("joints", {}).items():
        joints[index] = token if int(index) in inside else tokens.setdefault(token, uuid4().hex)
    shared = [] if sketch["closed"] else [index for index in (0, len(points) - 1) if index in inside]
    copy.pop("joints", None)
    if joints:
        copy["joints"] = joints
    return copy, shared


def mirrored_data(data, turn, shift, units):
    """A Blender curve's data with its points reflected."""
    data = data.copy()

    def moved(point):
        return Vector((turn @ np.array(point[:3], dtype=np.float64) + shift / units).tolist())

    for spline in data.splines:
        for point in spline.bezier_points:
            left, right, middle = moved(point.handle_left), moved(point.handle_right), moved(point.co)
            point.co, point.handle_left, point.handle_right = middle, left, right
        for point in spline.points:
            point.co = (*moved(point.co), point.co[3])
    return data


# ---------------------------------------------------------------- making the copies

def make_copies(context, objects, normal, distance):
    """Add the mirrored curves; returns them. Curves that would land on themselves are left out."""
    units = millimeters_per_unit(context.scene)
    distance = meeting_distance(objects, normal, distance, units)
    across = reflection(normal, distance, units)
    tokens, made, shared = {}, [], []
    try:
        for obj in objects:
            if lies_on_itself(context, obj, normal, distance, units):
                continue
            matrix, turn, flip, shift = copy_placement(obj, normal, across, units)
            data = mirrored_data(obj.data, turn, shift, units) if obj.type == "CURVE" else None
            copy = bpy.data.objects.new(obj.name, data)
            made.append((obj, copy, matrix, None))
            if curves.TRIMMED_KEY in obj:
                result = run_engine(context, {"action": "MIRROR_WIRE", "profile": json.loads(obj[curves.TRIMMED_KEY]),
                                              "normal": flip.tolist(), "shift": shift.tolist()})
                copy[curves.TRIMMED_KEY] = json.dumps(result["profile"])
            elif curves.SPIRAL_KEY in obj:
                spiral = json.loads(obj[curves.SPIRAL_KEY])
                copy[curves.SPIRAL_KEY] = json.dumps({**spiral, "left_hand": not spiral.get("left_hand", False)})
            elif curves.CIRCLE_KEY in obj:
                copy[curves.CIRCLE_KEY] = obj[curves.CIRCLE_KEY]
            elif curves.SKETCH_KEY in obj:
                sketch, ends = mirrored_sketch(obj, turn, shift, normal, distance, units, tokens)
                copy[curves.SKETCH_KEY] = json.dumps(sketch)
                shared.extend((obj, copy, index) for index in ends)
            if data is None:
                copy.empty_display_size = 0.001
                made[-1] = obj, copy, matrix, curves.wire_preview(context, copy)
    except curves.ERRORS:
        for _, copy, _, _ in made:
            data = copy.data
            bpy.data.objects.remove(copy, do_unlink=True)
            if data is not None:
                bpy.data.curves.remove(data)
        raise
    if not made:
        return []
    for obj, copy, index in shared:
        link = [None] * len(json.loads(obj[curves.SKETCH_KEY])["points"])
        link[index] = obj, index
        curves.link_endpoints(copy, link)
    collection = creation_collection(context, "SKETCH")
    editing = sketch_editor.session(context)
    for obj, copy, matrix, _ in made:
        collection.objects.link(copy)
        if obj.parent is not None:
            copy.parent, copy.parent_type, copy.parent_bone = obj.parent, obj.parent_type, obj.parent_bone
            copy.matrix_parent_inverse = obj.matrix_parent_inverse
        copy.matrix_world = matrix
        if context.space_data is not None and getattr(context.space_data, "local_view", None):
            copy.local_view_set(context.space_data, True)
    context.view_layer.update()
    for obj, copy, _, model in made:
        anchor = editing.anchor if editing is not None else obj.cad_workbench_sketch_group
        spatial = editing is not None and editing.matches_projection("FREE")
        # A copy that left the sketch's plane must stay out of it: its regions could not be computed.
        if anchor is not None and (spatial or sketch_editor.coplanar(context, copy, anchor.matrix_world)):
            copy.cad_workbench_sketch_group = anchor
        if model is not None:
            viewport.remember(context, copy, model, curves.viewport_stamp(copy))
    return [copy for _, copy, _, _ in made]


def fill(context, copies):
    """Fill the contours the copies close, as Done Sketch would. An open sketch does that by itself."""
    if sketch_editor.session(context) is not None:
        sketch_editor.invalidate(context)
        return
    done = set()
    for copy in copies:
        group = copy.cad_workbench_sketch_group
        if group is None or group in done:
            continue
        # Regions a feature is built from stay as they are; a closed copy then fills in a sketch of its own.
        if (sketch_editor.sketch_region_used(context, group)
                and not curves.profile_payload(context, copy)["closed"]):
            continue
        sketch_editor.fill_curve(context, copy)
        done.add(copy.cad_workbench_sketch_group)


# ---------------------------------------------------------------- the tool

def draw_preview(operator):
    """The mirror plane and the reflected curves. Reflecting is cheap, so the preview needs no engine request."""
    context = bpy.context
    controls = getattr(operator, "controls", None)
    if controls is None or context.area != controls.area or not operator.outline:
        return
    normal, distance = operator.current_plane()
    if not normal.length:
        return
    units = controls.units
    if getattr(operator, "batch", None) is None:
        lines = [point for path in operator.outline for pair in zip(path, path[1:]) for point in pair]
        operator.shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
        operator.batch = batch_for_shader(operator.shader, "LINES", {"pos": [tuple(point) for point in lines]})
    mirror.draw_rectangle(mirror.plane_rectangle(operator.corners, normal * (distance / units), normal, operator.axes))
    if operator.preview.error:
        return
    across = Matrix(reflection(np.array(normal, dtype=np.float64), distance, units).tolist())
    blend = gpu.state.blend_get()
    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("NONE")
    try:
        with gpu.matrix.push_pop():
            gpu.matrix.multiply_matrix(across)
            viewport.draw_polyline(operator.shader, operator.batch, COPY_COLOR,
                                   2 * context.preferences.system.ui_scale)
    finally:
        gpu.state.blend_set(blend)


class CADWORKBENCH_OT_mirror_curves(viewport_dialog.ViewportDialog, bpy.types.Operator):
    bl_idname = "cad_workbench.mirror_curves"
    bl_label = "Mirror Curves"
    bl_description = ("Mirror the selected curves along X, Y or Z, or about a flat face (click one in the viewport). "
                      "The copies are curves of the same sketch with their own editable points")
    bl_options = {"UNDO"}

    plane: EnumProperty(items=[(plane, f"{key} · {plane}", "") for key, plane in mirror.KEY_PLANES.items()]
                        + [("CUSTOM", "Face", "The picked face's plane")], default="YZ", name="Plane")
    origin: FloatVectorProperty(name="Plane Origin (mm)", size=3, subtype="XYZ", precision=3)
    normal: FloatVectorProperty(name="Plane Normal", size=3, subtype="XYZ", precision=5, default=(1, 0, 0))
    distance: FloatProperty(name="Offset (mm)", precision=3, description="Move the plane along its normal")

    panel_title = "Mirror Curves · X / Y / Z or click a flat face"
    panel_numbers = {"distance": ("mm", 0.05, None, None, False)}
    preview = controls = None
    has_face = False
    world_axes = True
    names = outline = corners = axes = ()

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and cad_interaction.in_workspace(context) and bool(sources(context))

    def panel_rows(self):
        planes = [(f"{key} · {plane}" if self.world_axes else key, "plane", plane, 1)
                  for key, plane in mirror.KEY_PLANES.items()]
        if self.has_face:
            planes.append(("Face", "plane", "CUSTOM", 1))
        return [planes, [("Offset", "distance", "", 1)]]

    def prepare(self, context):
        objects = sources(context)
        self.names = tuple(obj.name for obj in objects)
        self.axes, self.world_axes, across = plane_axes(context, objects)
        if not self.properties.is_property_set("plane"):
            self.plane = "XZ" if across == 0 else "YZ"   # across the sketch, not the sketch's own plane
        if not self.properties.is_property_set("origin"):
            self.origin = context.scene.cursor.location * millimeters_per_unit(context.scene)
        return objects

    def current_plane(self):
        """(unit normal, distance in mm from the world's origin along it)."""
        normal = Vector(self.normal) if self.plane == "CUSTOM" else Vector(self.axes[PLANE_AXES[self.plane]])
        normal.normalize()
        return normal, Vector(self.origin).dot(normal) + self.distance

    def objects(self):
        found = [bpy.data.objects.get(name) for name in self.names]
        if None in found:
            raise ValueError("A source curve is missing.")
        return found

    def invoke(self, context, event):
        objects = self.prepare(context)
        if not operation_preview.available(context) or context.region_data is None:
            return (viewport_dialog.start(self, context, None)
                    or context.window_manager.invoke_props_dialog(self))
        try:
            self.outline = []
            for obj in objects:
                model = (viewport.geometry(context, obj) if obj.type != "CURVE" else
                         viewport.Geometry(curves.wire_preview(context, obj), millimeters_per_unit(context.scene)))
                if model is not None:
                    self.outline += [[obj.matrix_world @ Vector(point) for point in edge]
                                     for edge in model.edges if len(edge) > 1]
        except curves.ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        if not self.outline:
            self.report({"ERROR"}, "The selected curves could not be read.")
            return {"CANCELLED"}
        ranges = [[pick(point[axis] for path in self.outline for point in path) for pick in (min, max)]
                  for axis in range(3)]
        self.corners = [Vector((x, y, z)) for x in ranges[0] for y in ranges[1] for z in ranges[2]]
        from .offset_interaction import OffsetControls

        self.controls = OffsetControls(context, self, objects[0], None)
        self.controls.matrix = Matrix.Identity(4)   # the plane's handle is in world millimetres
        self.check(context)
        self.plane_handle = bpy.types.SpaceView3D.draw_handler_add(draw_preview, (self,), "WINDOW", "POST_VIEW")
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if self.controls is None:
            return viewport_dialog.forward(self, context, event) or {"CANCELLED"}
        if mirror.axis_key(self, context, event) or mirror.clicked_plane(self, context, event):
            return {"RUNNING_MODAL"}
        result = self.controls.modal(context, event)
        if result & {"FINISHED", "CANCELLED"}:   # not PASS_THROUGH: that is only the view being turned
            self.remove_drawing()
        return result

    def check(self, context):
        if self.controls is None or self.preview is None:
            return True
        normal, distance = self.current_plane()
        units = self.controls.units
        middle = sum(self.corners, Vector()) / len(self.corners) * units
        point = middle + normal * (distance - middle.dot(normal))
        self.controls.handle = {"point": list(point), "direction": list(normal), "value": self.distance}
        self.preview.error = ""
        try:
            exact = np.array(normal, dtype=np.float64)
            if all(lies_on_itself(context, obj, exact, distance, units) for obj in self.objects()):
                self.preview.error = "The mirrored curves would lie on the originals. Move the plane or pick another axis."
        except curves.ERRORS as error:
            self.preview.error = str(error)
        return True

    def snap_distance(self, context, event, value, ratio):
        normal, _ = self.current_plane()
        return mirror.snapped_offset(
            context, event, value, ratio, normal=normal, origin=Vector(self.origin), exclude=set(),
            points=[path[index] for path in self.outline for index in (0, -1)], scale=self.controls.scale)

    def remove_drawing(self):
        snapping.show_axis_cue(bpy.context)
        handle = getattr(self, "plane_handle", None)
        if handle is not None:
            bpy.types.SpaceView3D.draw_handler_remove(handle, "WINDOW")
            self.plane_handle = None

    def draw(self, context):
        self.layout.prop(self, "plane", expand=True)
        self.layout.prop(self, "origin")
        if self.plane == "CUSTOM":
            self.layout.prop(self, "normal")
        self.layout.prop(self, "distance")

    def cancel(self, context):
        self.remove_drawing()
        if self.controls is not None:
            self.controls.close(context)
        if self.preview is not None:
            self.preview.close()

    def execute(self, context):
        self.remove_drawing()
        if self.preview is not None:
            self.preview.close()
        if not self.names:   # called from a script
            self.prepare(context)
        try:
            objects = self.objects()
            context.view_layer.update()
            normal, distance = self.current_plane()
            if not normal.length:
                raise ValueError("The mirror plane has no direction.")
            copies = make_copies(context, objects, np.array(normal, dtype=np.float64), distance)
        except curves.ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        if not copies:
            self.report({"INFO"}, "The mirrored curves would lie on the originals, so nothing was added.")
            return {"CANCELLED"}
        try:
            fill(context, copies)
        except curves.ERRORS as error:
            self.report({"WARNING"}, f"Mirrored, but not filled: {error}")
        # Both halves stay selected: J joins them, and M again mirrors all of them along another axis.
        cad_interaction.clear_selection(context)
        for selected in context.selected_objects:
            selected.select_set(False)
        for obj in (*objects, *copies):
            obj.select_set(True)
        context.view_layer.objects.active = copies[0]
        if context.area is not None:
            context.area.tag_redraw()
        return {"FINISHED"}


def register():
    bpy.utils.register_class(CADWORKBENCH_OT_mirror_curves)


def unregister():
    bpy.utils.unregister_class(CADWORKBENCH_OT_mirror_curves)
