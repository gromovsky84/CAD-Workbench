# SPDX-License-Identifier: GPL-3.0-or-later
"""Parametric arrays along an exact curve or on a CAD face."""

import json
import subprocess

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty, StringProperty
from mathutils import Matrix, Vector

from . import (ACCEPTED_BOOLEAN_KEY, BREP_KEY, FILLET_FACES_KEY, JUNCTIONS_KEY, PREVIEW_HINTS_KEY, apply_solid, cad_matrix,
               hide_history_source, history_consumers, millimeters_per_unit, operands, placement, rebuild_history,
               origin_matrix, run_engine, show_history_source, solid_payload, store_geometry, with_origin)
from .curves import is_profile, profile_payload
from . import operation_preview, viewport
from . import viewport_dialog


ARRAY_KEY = "cad_workbench_array"
ARRAY_TYPES = (
    ("CURVE", "Curve Array", "Distribute copies by arc length along a curve"),
    ("SURFACE", "Surface Array", "Distribute copies over the selected CAD face"),
    ("RADIAL", "Radial Array", "Distribute copies around a center"),
    ("RECTANGULAR", "Rectangular Array", "Distribute copies in one, two or three directions"),
)
SPATIAL_ARRAYS = {"RADIAL", "RECTANGULAR"}
DISTRIBUTIONS = (("TOTAL", "Total", "Set the full span"), ("STEP", "Spacing", "Set the step between copies"))
PLACEMENTS = (("FREE", "Free", "Use a world axis"), ("SURFACE", "On Surface", "Use the selected face"))
ERRORS = (OSError, ValueError, subprocess.SubprocessError)
SURFACE_DEFAULTS = {"margin_u": 0.0, "margin_v": 0.0, "normal_offset": 0.0}
RECTANGULAR_DEFAULTS = {"layers": 1, "direction_w": (0, 0, 1), "distance_w": 100.0}   # arrays made before Direction 3
SURFACE_LABELS = {"face": "Face Select", "columns": "Copies Across Face (U)", "rows": "Copies Along Face (V)"}
_target_faces = {}
_handle_draws = set()
HANDLE_REACH = 20            # pixels around a stretch arrow that grab it
HANDLE_GAP = 26              # pixels between the last copy and its stretch arrow
HANDLE_AXES = (("columns", "direction_u", "distance_u", (1, .45, .40, 1)),
               ("rows", "direction_v", "distance_v", (.55, .85, .40, 1)),
               ("layers", "direction_w", "distance_w", (.40, .65, 1, 1)))


def nice_rate(rate):
    """The nearest 1, 2 or 5 x 10^n at or below rate (0.01 at least), so dragged values stay round."""
    from math import floor, log10

    if not rate > .01:
        return .01
    power = 10 ** floor(log10(rate))
    return next(step * power for step in (5, 2, 1) if step * power <= rate)


def is_instanced(obj):
    """An array made with Make Instances: its copies follow every new step built on the original, which stays
    a visible body of its own (like a Live Mirror)."""
    return obj is not None and ARRAY_KEY in obj and json.loads(obj[ARRAY_KEY]).get("instances", False)


def map_to_original(context, array, source, settings):
    """Face and edge numbers of a step picked on an instanced array, renumbered for its original. Every copy is
    the original moved, so its faces and edges come in the same order, copy after copy. None when the counts do
    not line up (the step then stays an edit of the copies alone)."""
    copies, original = viewport.geometry(context, array), viewport.geometry(context, source)
    if copies is None or original is None:
        return None
    faces, edges = len(original.types), len(original.edges)
    if not faces or not edges or len(copies.types) % faces or len(copies.edges) % edges \
            or len(copies.types) // faces != len(copies.edges) // edges:
        return None
    mapped = dict(settings)
    for key, count in (("face", faces), ("edge", edges)):
        if isinstance(mapped.get(key), int) and mapped[key] > 0:
            mapped[key] = (mapped[key] - 1) % count + 1
        if isinstance(mapped.get(key + "s"), list):
            mapped[key + "s"] = list(dict.fromkeys((index - 1) % count + 1 for index in mapped[key + "s"]))
    return mapped


def retarget_instance_edits(context):
    """Push Face, Fillet or Chamfer made on a copy of an instanced array moves to the original, so every copy
    gets it: the step is renumbered and rebuilt on the original, and the array follows it. Returns the steps
    that moved (to rebuild)."""
    from . import chamfers, direct_features, history_consumers

    consumers = history_consumers(context.scene)
    moved = set()
    for array in [obj for obj in context.scene.objects if is_instanced(obj)]:
        source = array.cad_workbench_operand_a
        if source is None:
            continue
        for step in list(consumers.get(array, ())):
            key = next((key for key in (direct_features.FEATURE_KEY, chamfers.CHAMFER_KEY) if key in step), None)
            if key is None or step.cad_workbench_operand_a != array:
                continue
            mapped = map_to_original(context, array, source, json.loads(step[key]))
            if mapped is None:
                continue
            step[key] = json.dumps(mapped)
            step.cad_workbench_operand_a = source
            step.parent = source
            step.matrix_parent_inverse.identity()
            step.matrix_basis.identity()
            show_history_source(context, array)
            hide_history_source(context, source)
            moved.add(step)
    return moved


def array_settings(obj):
    settings = json.loads(obj[ARRAY_KEY])
    defaults = {"SURFACE": SURFACE_DEFAULTS, "RECTANGULAR": RECTANGULAR_DEFAULTS}.get(settings["kind"], {})
    return {**defaults, **settings}


def move_pivot(array, offset):
    """The B-rep of the array's source is measured from a new origin now, `offset` (mm) in its old space. The copies
    are placed by the point the origin was at when the array was made: it is kept with the settings."""
    settings = json.loads(array[ARRAY_KEY])
    pivot = [float(a - b) for a, b in zip(settings.pop("source_pivot", (0.0, 0.0, 0.0)), offset)]
    if max(map(abs, pivot)) > 1e-6:
        settings["source_pivot"] = pivot
    array[ARRAY_KEY] = json.dumps(settings)


def target_face(area):
    return _target_faces.get(area.as_pointer())


def show_face(area, target=None, face=0):
    key = area.as_pointer()
    previous = _target_faces.get(key)
    if target is not None and face:
        value = target.session_uid, face
        if previous == value:
            return
        _target_faces[key] = value
    elif _target_faces.pop(key, None) is None:
        return
    area.tag_redraw()


def has_geometry(obj):
    return obj is not None and bool(obj.get(BREP_KEY))


def selected_inputs(context, kind):
    if context.mode != "OBJECT" or len(context.selected_objects) != 2:
        return None, None
    target = context.active_object
    if target is None or target not in context.selected_objects:
        return None, None
    source = next(obj for obj in context.selected_objects if obj != target)
    if not has_geometry(source) or not (is_profile(target) if kind == "CURVE" else has_geometry(target)):
        return None, None
    return source, target


def picked_face(context):
    """(body, face number) of the CAD face picked in the viewport, or (None, 0)."""
    selection = context.window_manager.cad_workbench_selection
    if has_geometry(selection.body) and selection.single_face:
        return selection.body, selection.face_indices[0]
    return None, 0


def spatial_inputs(context, kind):
    if context.mode != "OBJECT":
        return None, None
    selected = context.selected_objects
    if kind == "RADIAL":
        # A face picked on another body is the surface to put the copies on, whether that body is selected as an
        # object or only has the face picked on it (selecting the copy, then clicking a face, leaves it so).
        body, _ = picked_face(context)
        sources = [obj for obj in selected if obj != body and has_geometry(obj)]
        if body is not None and len(sources) == 1:
            return sources[0], body
    if len(selected) == 1 and has_geometry(selected[0]):
        return selected[0], None
    if kind == "RADIAL":
        return selected_inputs(context, "SURFACE")
    return None, None


def valid_inputs(source, target, settings):
    needs_target = settings["kind"] not in SPATIAL_ARRAYS or settings.get("placement") == "SURFACE"
    return source is not None and (target is not None or not needs_target)


def array_request(context, source, target, settings, pending=None, changed_profiles=None):
    if not has_geometry(source):
        raise ValueError("The array source CAD object is missing.")
    pending = pending or {}
    changed_profiles = changed_profiles or {}

    def geometry_payload(obj):
        return solid_payload(context, obj, pending[obj]["brep"] if obj in pending else None)

    if settings["kind"] == "CURVE":
        target_payload = {
            "profile": profile_payload(context, target, changed_profiles.get(target)),
            "matrix": cad_matrix(context, target),
        }
    elif settings["kind"] == "SURFACE" or settings.get("placement") == "SURFACE":
        if not has_geometry(target):
            raise ValueError("On Surface needs a face: select the copy, then click a face of the other CAD body.")
        target_payload = geometry_payload(target)
    else:
        target_payload = None
    source_payload = geometry_payload(source)
    if pivot := settings.get("source_pivot"):
        # The source as it was before its origin moved: same body, measured from the old origin.
        units = millimeters_per_unit(context.scene)
        moved = placement(source) @ Matrix.Translation(Vector([value / units for value in pivot]))
        source_payload.update(origin=pivot, matrix=cad_matrix(context, source, matrix=moved))
    return {
        "action": f"{settings['kind']}_ARRAY", "source": source_payload,
        "target": target_payload, "settings": settings,
    }


def build_array(context, source, target, settings, pending=None, changed_profiles=None):
    return run_engine(context, array_request(context, source, target, settings, pending, changed_profiles))


def rectangular_moves(settings):
    """The shifts (mm) of a Rectangular Array's copies, as engine.spatial_array places them, so a drag shows them
    without waiting for the engine. None for settings the engine refuses: its answer says why."""
    steps = []
    for count, direction, distance, _ in HANDLE_AXES:
        copies, vector = settings[count], Vector(settings[direction])
        if copies < 2:
            steps.append((1, Vector()))
            continue
        step = settings[distance] / (copies - 1) if settings["distribution"] == "TOTAL" else settings[distance]
        if vector.length < 1e-8 or abs(step) < 1e-6:
            return None
        steps.append((copies, vector.normalized() * step))
    (columns, first), (rows, second), (layers, third) = steps
    repeated = [step.normalized() for copies, step in steps if copies > 1]
    if columns * rows * layers > 200 or any(
            one.cross(other).length < 1e-6 for index, one in enumerate(repeated) for other in repeated[:index]) or (
            len(repeated) == 3 and abs(repeated[0].cross(repeated[1]).dot(repeated[2])) < 1e-6):
        return None
    moves = [first * i + second * j + third * k for k in range(layers) for j in range(rows) for i in range(columns)]
    if settings.get("instances"):
        moves = moves[1:]   # the original stays there itself
    return moves or None


class CADWORKBENCH_OT_array(viewport_dialog.ViewportDialog, bpy.types.Operator):
    bl_idname = "cad_workbench.array"
    bl_label = "CAD Array"
    bl_options = {"UNDO"}
    quiet_hover = True   # DialogPanel: the array draws its own hover (stretch arrows)

    kind: EnumProperty(items=ARRAY_TYPES)
    count: IntProperty(name="Copies", min=1, max=200, default=5)
    columns: IntProperty(name=SURFACE_LABELS["columns"], min=1, max=200, default=4,
                         description="Copies across the face in its U direction, around the curve on a cylinder")
    rows: IntProperty(name=SURFACE_LABELS["rows"], min=1, max=200, default=3,
                      description="Copies along the face in its V direction, along the axis on a cylinder")
    layers: IntProperty(name="Count 3", min=1, max=200, default=1, options={"SKIP_SAVE"})
    face: IntProperty(name=SURFACE_LABELS["face"], min=1, default=1,
                      description="Selected target face highlighted in the viewport")
    align: BoolProperty(name="Align Copies", default=True)
    margin_u: FloatProperty(name="U Margin (%)", min=0, max=49.9, precision=1)
    margin_v: FloatProperty(name="V Margin (%)", min=0, max=49.9, precision=1)
    normal_offset: FloatProperty(name="Normal Offset (mm)", precision=3)
    placement: EnumProperty(name="Placement", items=PLACEMENTS)
    center: FloatVectorProperty(name="Center (mm)", size=3, subtype="XYZ")
    radial_axis: EnumProperty(name="Axis", items=[(axis, axis, "") for axis in "XYZ"], default="Z")
    radial_radius: FloatProperty(name="Radius (mm)", min=0, description="Zero uses the distance from the center to the source")
    angle: FloatProperty(name="Angle (°)", min=-360, max=360, default=360)
    distribution: EnumProperty(name="Distribution", items=DISTRIBUTIONS)
    direction_u: FloatVectorProperty(name="Direction 1", size=3, default=(1, 0, 0))
    direction_v: FloatVectorProperty(name="Direction 2", size=3, default=(0, 1, 0))
    direction_w: FloatVectorProperty(name="Direction 3", size=3, default=(0, 0, 1))
    distance_u: FloatProperty(name="Distance 1 (mm)", default=100)
    distance_v: FloatProperty(name="Distance 2 (mm)", default=100)
    distance_w: FloatProperty(name="Distance 3 (mm)", default=100)
    # SKIP_SAVE: Blender starts a new array with the values of the last one, and copies that follow the original
    # must be asked for every time.
    instances: BoolProperty(name="Make Instances", default=False, options={"SKIP_SAVE"},
                            description="Keep the original as a body of its own; the copies follow every later "
                                        "edit made to it (Push Face, Fillet, Boolean...)")
    separate: BoolProperty(name="Separate Bodies", default=False, options={"SKIP_SAVE"},
                           description="Make every copy a body of its own instead of one array object; the array's "
                                       "settings are no longer in History")
    target: StringProperty(options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def invoke(self, context, event):
        obj = None
        if self.target:
            obj = bpy.data.objects.get(self.target)
            if obj is None or ARRAY_KEY not in obj:
                return {"CANCELLED"}
            for key, value in array_settings(obj).items():
                setattr(self, key, value)
        inputs = spatial_inputs if self.kind in SPATIAL_ARRAYS else selected_inputs
        self.source_object, self.target_object = operands(obj) if obj is not None else inputs(context, self.kind)
        if obj is None and self.kind == "RADIAL" and not self.properties.is_property_set("center"):
            self.center = context.scene.cursor.location * millimeters_per_unit(context.scene)
        if obj is None and self.kind == "RADIAL" and not self.properties.is_property_set("placement") and self.target_object:
            self.placement = "SURFACE"
        if self.source_object is None:
            self.report({"INFO"}, "Select a copy source and an active target.")
            return {"CANCELLED"}
        self.stretch = self.stretch_hover = None
        if operation_preview.available(context):
            self.preview = operation_preview.OperationPreview(
                context, replace=(obj,) if obj is not None else (), matrix=placement(obj) if obj is not None else None,
            )
            self.check(context)
        title = dict((key, label) for key, label, _ in ARRAY_TYPES)[self.kind]
        started = viewport_dialog.start(self, context, title)
        if started and self.kind == "RECTANGULAR":
            self.handle_area, self.handle_region = context.area, context.region
            self.handle_draw = bpy.types.SpaceView3D.draw_handler_add(self.draw_handles, (), "WINDOW", "POST_PIXEL")
            _handle_draws.add(self.handle_draw)
        return started or context.window_manager.invoke_props_dialog(self, title=title)

    # ----- stretch arrows (Rectangular): drag the array out along each direction in the viewport -----
    def stretch_handles(self, context):
        """(axis index, pixel, screen direction, millimetres per pixel) for each stretch arrow on screen. An arrow
        sits past the last copy along its direction, so it moves with the array while it is dragged."""
        from bpy_extras.view3d_utils import location_3d_to_region_2d
        from . import cad_move

        source, region, view = self.source_object, self.handle_region, context.region_data
        if source is None or view is None:
            return []
        units = millimeters_per_unit(context.scene)
        model = viewport.geometry(context, source)
        bounds = model.bounds if model is not None and model.bounds else ((0, 0),) * 3
        rotation = source.matrix_world.to_3x3()
        center = source.matrix_world @ Vector([(low + high) / 2 for low, high in bounds])
        handles = []
        for index, (count, direction, distance, _) in enumerate(HANDLE_AXES):
            axis = Vector(getattr(self, direction))
            if axis.length < 1e-9:
                continue
            axis.normalize()
            copies = getattr(self, count)
            value = getattr(self, distance)
            span = 0.0 if copies < 2 else value if self.distribution == "TOTAL" else value * (copies - 1)
            local = rotation.inverted_safe() @ axis
            half = sum(abs(component) * (high - low) / 2 for component, (low, high) in zip(local, bounds))
            tip = center + axis * (span / units + half)
            pixel = location_3d_to_region_2d(region, view, tip)
            if pixel is None:
                continue
            vector, step = cad_move.body_axis_projection(region, view, tip, axis)
            amount = vector.length if vector is not None else 0.0
            if amount < .15:
                continue   # the direction points at the viewer: nothing to drag along on screen
            screen = vector.normalized()
            base = location_3d_to_region_2d(region, view, center)
            handles.append((index, pixel + screen * HANDLE_GAP * self.handle_scale(context), screen,
                            step * units / amount, base, span))
        return handles

    def handle_scale(self, context):
        return max(1.0, context.preferences.system.ui_scale) * getattr(context.scene, "cad_workbench_panel_scale", 1.0)

    def handle_at(self, context, mouse):
        reach = HANDLE_REACH * self.handle_scale(context)
        near = [((mouse - handle[1]).length, handle) for handle in self.stretch_handles(context)]
        near = [item for item in near if item[0] <= reach]
        return min(near, key=lambda item: item[0])[1] if near else None

    def draw_handles(self):
        context = bpy.context
        if context.area != self.handle_area or context.region != self.handle_region:
            return
        import gpu
        from . import cad_ui
        from .offset_interaction import draw_double_arrow

        fill = gpu.shader.from_builtin("UNIFORM_COLOR")
        previous = gpu.state.blend_get()
        gpu.state.blend_set("ALPHA")
        try:
            from gpu_extras.batch import batch_for_shader

            scale = self.handle_scale(context)
            active = self.stretch[0] if self.stretch else self.stretch_hover
            for index, pixel, screen, _, base, span in self.stretch_handles(context):
                lit = index == active
                color = (1, .82, .41, 1) if lit else HANDLE_AXES[index][3]
                if base is not None:
                    # Guide line from the source through the copies to the arrow, like Plasticity's array axis.
                    # A thin quad rather than a wide line: line width is not supported on every GPU backend.
                    side = Vector((-screen.y, screen.x)) * (1.0 if lit else .6) * scale
                    quad = [base + side, base - side, pixel - side, base + side, pixel - side, pixel + side]
                    fill.bind()
                    fill.uniform_float("color", (*color[:3], .9 if lit else .55))
                    batch_for_shader(fill, "TRIS", {"pos": [tuple(point) for point in quad]}).draw(fill)
                draw_double_arrow(fill, pixel, screen, scale, color)
                if lit:
                    text = f"{span:.2f} mm"
                    cad_ui.draw_readout(fill, [(text, "live")], pixel.x + 11 * scale, pixel.y + 7 * scale, scale)
        finally:
            gpu.state.blend_set(previous)

    def remove_handles(self):
        callback = getattr(self, "handle_draw", None)
        if callback is not None and callback in _handle_draws:
            bpy.types.SpaceView3D.draw_handler_remove(callback, "WINDOW")
            _handle_draws.discard(callback)
            self.handle_area.tag_redraw()
        self.handle_draw = None

    def modal(self, context, event):
        if getattr(self, "handle_draw", None) is not None and self.viewport_panel is not None:
            if (result := self.stretch_modal(context, event)) is not None:
                return result
        return viewport_dialog.forward(self, context, event) or {"CANCELLED"}

    def stretch_modal(self, context, event):
        """Drag a stretch arrow; returns None to leave the event to the panel."""
        from . import cad_move, cad_ui, snapping

        if context.area != self.handle_area or context.region != self.handle_region or context.region_data is None:
            return None
        mouse = cad_move.pointer_position(context, event)
        if self.stretch is not None:
            if event.type == "MOUSEMOVE":
                index, start, screen, ratio, span = self.stretch
                moved = cad_move.pointer_position(context, snapping.fine_event(self, event, self.stretch))
                count, _, distance, _ = HANDLE_AXES[index]
                length = span + (moved - start).dot(screen) * ratio
                copies = getattr(self, count)
                value = length if self.distribution == "TOTAL" else length / max(1, copies - 1)
                setattr(self, distance, round(value, 3))
                self.check(context)
                self.handle_area.tag_redraw()
                return {"RUNNING_MODAL"}
            if event.type == "LEFTMOUSE" and event.value == "RELEASE":
                self.stretch = None
                self.handle_area.tag_redraw()
                return {"RUNNING_MODAL"}
            if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
                self.stretch = None   # the panel then cancels or accepts the whole array
            return None
        if event.type == "MOUSEMOVE":
            handle = self.handle_at(context, mouse)
            hover = handle[0] if handle is not None else None
            if hover != self.stretch_hover:
                self.stretch_hover = hover
                self.handle_area.tag_redraw()
            return None
        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            if cad_ui.inside_box(mouse, self.viewport_panel.layout(context)[0]):
                return None
            handle = self.handle_at(context, mouse)
            if handle is None:
                return None
            index, _, screen, ratio, *_ = handle
            count, _, distance, _ = HANDLE_AXES[index]
            if getattr(self, count) < 2:
                setattr(self, count, 2)   # stretching a single copy makes the second one
            copies = getattr(self, count)
            value = getattr(self, distance)
            span = value if self.distribution == "TOTAL" else value * (copies - 1)
            self.stretch = index, mouse, screen, ratio, span
            self.check(context)
            self.handle_area.tag_redraw()
            return {"RUNNING_MODAL"}
        return None

    def settings(self):
        settings = {"kind": self.kind, "align": self.align, "instances": self.instances}
        step = bpy.data.objects.get(self.target) if self.target else None
        if step is not None and ARRAY_KEY in step and (pivot := json.loads(step[ARRAY_KEY]).get("source_pivot")):
            settings["source_pivot"] = pivot
        if self.kind == "CURVE":
            settings["count"] = self.count
        elif self.kind == "SURFACE":
            settings.update(face=self.face, columns=self.columns, rows=self.rows,
                            margin_u=self.margin_u, margin_v=self.margin_v, normal_offset=self.normal_offset)
        elif self.kind == "RADIAL":
            settings.update(count=self.count, placement=self.placement, center=list(self.center), face=self.face,
                            radial_axis=self.radial_axis, radial_radius=self.radial_radius, angle=self.angle,
                            distribution=self.distribution)
        else:
            settings["distribution"] = self.distribution
            for count, direction, distance, _ in HANDLE_AXES:
                settings.update({count: getattr(self, count), direction: list(getattr(self, direction)),
                                 distance: getattr(self, distance)})
        return settings

    def queue_preview(self, context, preview, step, request):
        """Show the copies as the source's own mesh at their places, at once; the exact array follows when the
        settings rest. Building and meshing every copy took the engine 0.1 s and more for each pointer move."""
        from . import mirror

        source = self.source_object
        model = viewport.geometry(context, source)
        if model is None or not model.triangles or (step is not None and any(
                mirror.is_live(obj) for obj in mirror.copies_of(context.scene, step))):
            preview.queue(request)   # a Live mirror of the array reflects one whole mesh
            return
        units = millimeters_per_unit(context.scene)
        # An edited array is computed in its original's space and drawn with its own object's placement.
        into = placement(step) @ origin_matrix(step).inverted() if step is not None else Matrix.Identity(4)
        settings = request["settings"]
        count = settings.get("count") or settings["columns"] * settings["rows"] * settings.get("layers", 1)
        if getattr(self, "shared", (None,))[0] != (model, count):
            self.shared = (model, count), model.for_copies(min(count, 200))
        shared = self.shared[1]
        if self.kind == "RECTANGULAR":
            moves = rectangular_moves(settings)
            if moves is not None:
                own = placement(source)
                preview.show_copies(shared, [into @ Matrix.Translation(move / units) @ own for move in moves])
            elif preview.copied:
                preview.clear_model()   # the engine's answer says what is wrong
            preview.queue(request)
            return

        # The engine places the source by the origin it had when the array was made.
        from_pivot = Matrix.Translation(-Vector(settings.get("source_pivot", (0, 0, 0))) / units)

        def place(result):
            matrices = []
            for rows in result["placements"]:
                matrix = Matrix((*rows, (0, 0, 0, 1)))
                matrix.translation /= units
                matrices.append(into @ matrix @ from_pivot)
            preview.show_copies(shared, matrices)

        preview.queue(request, draft={**request, "placements_only": True}, place=place)

    def check(self, context):
        if preview := getattr(self, "preview", None):
            if self.kind == "SURFACE" or (self.kind == "RADIAL" and self.placement == "SURFACE"):
                model = viewport.geometry(context, self.target_object)
                face = self.face if model is not None and self.face <= len(model.types) else 0
                self.cylindrical_face = bool(face and model.types[face - 1] == "Cylinder")
                show_face(preview.area, self.target_object, face)
            else:
                show_face(preview.area)
            try:
                step = bpy.data.objects.get(self.target) if self.target else None
                self.queue_preview(context, preview, step, with_origin(step, array_request(
                    context, self.source_object, self.target_object, self.settings())))
            except ERRORS as error:
                preview.queue(None)
                preview.error = str(error)
        return True

    def drag_rates(self, context):
        """Normal Offset drags at a fixed rate in millimetres per pixel: about a thousandth of the target body's
        size, rounded to 1, 2 or 5 x 10^n. The panel's default rate grows with the value, so an offset sped up the
        further it got from zero."""
        model = viewport.geometry(context, getattr(self, "target_object", None))
        bounds = model.bounds if model is not None else ()
        size = Vector([high - low for low, high in bounds]).length * millimeters_per_unit(context.scene) if bounds else 0
        return {"normal_offset": nice_rate(size * .001)}

    def cancel(self, context):
        self.remove_handles()
        if preview := getattr(self, "preview", None):
            show_face(preview.area)
            preview.close()

    def draw(self, context):
        if self.kind == "CURVE":
            self.layout.prop(self, "count")
            self.layout.prop(self, "align", text="Align X to Path")
        elif self.kind == "SURFACE":
            self.layout.prop(self, "face")
            cylindrical = getattr(self, "cylindrical_face", False)
            self.layout.prop(self, "columns", text="Copies Around Curve (U)" if cylindrical else SURFACE_LABELS["columns"])
            self.layout.prop(self, "rows", text="Copies Along Axis (V)" if cylindrical else SURFACE_LABELS["rows"])
            row = self.layout.row(align=True)
            row.prop(self, "margin_u")
            row.prop(self, "margin_v")
            self.layout.prop(self, "normal_offset")
            self.layout.prop(self, "align", text="Align Z to Surface Normal")
        elif self.kind == "RADIAL":
            if getattr(self, "target_object", None) is not None:
                self.layout.prop(self, "placement", expand=True)
            if self.placement == "SURFACE":
                self.layout.prop(self, "face")
            else:
                self.layout.prop(self, "radial_axis", expand=True)
            self.layout.prop(self, "center")
            self.layout.prop(self, "radial_radius")
            self.layout.prop(self, "count")
            self.layout.prop(self, "distribution", expand=True)
            self.layout.prop(self, "angle", text="Total Angle (°)" if self.distribution == "TOTAL" else "Angular Step (°)")
            self.layout.prop(self, "align", text="Rotate Copies")
        else:
            self.layout.prop(self, "distribution", expand=True)
            for index, (count, direction, distance, _) in enumerate(HANDLE_AXES, 1):
                self.layout.prop(self, count, text=f"Count {index}")
                if getattr(self, count) > 1:
                    self.layout.prop(self, direction)
                    label = "Total Length" if self.distribution == "TOTAL" else "Step"
                    self.layout.prop(self, distance, text=f"{label} {index} (mm)")
        # Copies either follow the original or are bodies of their own.
        if not self.separate:
            self.layout.prop(self, "instances")
        if not self.instances:
            self.layout.prop(self, "separate")
        if (preview := getattr(self, "preview", None)) and preview.error:
            self.layout.label(text=preview.error, icon="ERROR")

    def execute(self, context):
        obj = bpy.data.objects.get(self.target) if self.target else None
        if self.target and (obj is None or ARRAY_KEY not in obj):
            return {"CANCELLED"}
        inputs = spatial_inputs if self.kind in SPATIAL_ARRAYS else selected_inputs
        source, target = operands(obj) if obj is not None else inputs(context, self.kind)
        settings = self.settings()
        if not valid_inputs(source, target, settings):
            self.report({"ERROR"}, "Select the CAD object to copy, then make the path or surface active.")
            return {"CANCELLED"}
        try:
            request = with_origin(obj, array_request(context, source, target, settings))
            preview = getattr(self, "preview", None)
            result = (preview.take(request) if preview is not None else None) or run_engine(context, request)
            if obj is None:
                name = "CAD " + dict((key, label) for key, label, _ in ARRAY_TYPES)[self.kind]
                obj = apply_solid(context, name, result, center=True)
                obj.cad_workbench_operand_a = source
                obj.cad_workbench_operand_b = target
                if self.kind in SPATIAL_ARRAYS and not self.instances:
                    hide_history_source(context, source)
            else:
                was_instanced = is_instanced(obj)
                rebuild_history(context, {obj: result})
                if self.kind in SPATIAL_ARRAYS and was_instanced != self.instances:
                    # The original is one of the bodies with instances, a consumed History step without them.
                    (show_history_source if self.instances else hide_history_source)(context, source)
            obj[ARRAY_KEY] = json.dumps(settings)
        except ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        finally:
            self.cancel(context)
        if self.separate and not self.instances:
            try:
                separate_bodies(context, obj)
            except ERRORS as error:
                self.report({"WARNING"}, f"The array was made, but not separated: {error}")
        return {"FINISHED"}


def separable(context, obj):
    """An array, or any visible body of several solids (an array with a Fillet on it, an imported assembly)."""
    from . import cad_interaction, curves

    if not cad_interaction.is_body(obj) or curves.REGION_KEY in obj or not obj.visible_get():
        return False
    return ARRAY_KEY in obj or ((model := viewport.geometry(context, obj)) is not None and model.solid_count > 1)


def separate_bodies(context, obj):
    """Replace `obj` with one plain body for each of its copies (or solids), at the same places. Its History goes,
    with the hidden steps that only fed it; visible originals stay. Returns the new bodies."""
    from . import cad_interaction, history_remove

    if not history_remove.local_object(context, obj):
        raise ValueError("A linked body cannot be separated.")
    if users := history_consumers(context.scene).get(obj):
        raise ValueError(f"{next(iter(users)).name} is built on this body. Separate that body or delete it first.")
    context.view_layer.update()
    units = millimeters_per_unit(context.scene)
    request = {"action": "SEPARATE", "brep": obj[BREP_KEY], "units": units, "copies": ARRAY_KEY in obj}
    for field, key in (("fillet_faces", FILLET_FACES_KEY), ("junction_edges", JUNCTIONS_KEY)):
        if key in obj:
            request[field] = json.loads(obj[key])
    pieces = run_engine(context, request)["pieces"]

    original = obj.cad_workbench_operand_a if ARRAY_KEY in obj else None
    name = (original or obj).name
    history_remove.accept_history(context, obj)
    children = [(child, placement(child).copy()) for child in obj.children]
    world = obj.matrix_world.copy()
    bodies = []
    for piece in pieces:
        body = bpy.data.objects.new(name, None)
        body.empty_display_size = obj.empty_display_size
        body.color = obj.color
        for collection in obj.users_collection:
            collection.objects.link(body)
        if obj.parent is not None:
            body.parent, body.parent_type, body.parent_bone = obj.parent, obj.parent_type, obj.parent_bone
            body.matrix_parent_inverse = obj.matrix_parent_inverse
        body.matrix_world = world @ Matrix.Translation(Vector([value / units for value in piece["offset"]]))
        store_geometry(body, piece)
        for key in (PREVIEW_HINTS_KEY, ACCEPTED_BOOLEAN_KEY):
            if key in obj:
                body[key] = obj[key]
        bodies.append(body)
    for child, matrix in children:
        child.parent = None
        child.matrix_world = matrix
    history_remove.delete_objects(context, [obj])
    context.view_layer.update()
    for start in range(0, len(bodies), 96):
        viewport.prefetch(context, bodies[start:start + 96])   # meshed side by side, not one by one at the redraw
    cad_interaction.clear_selection(context)
    for selected in context.selected_objects:
        selected.select_set(False)
    shown = [body for body in bodies if body.visible_get()]
    for body in shown:
        body.select_set(True)
    if shown:
        context.view_layer.objects.active = shown[0]
    return bodies


class CADWORKBENCH_OT_separate_bodies(bpy.types.Operator):
    bl_idname = "cad_workbench.separate_bodies"
    bl_label = "Separate Bodies"
    bl_description = ("Make every copy of the array a body of its own, to move and edit apart from the others. Also "
                      "for other bodies of several solids. The array's settings are no longer in History")
    bl_options = {"UNDO"}

    target: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and separable(context, context.active_object)

    def execute(self, context):
        obj = bpy.data.objects.get(self.target) if self.target else context.active_object
        if not separable(context, obj):
            return {"CANCELLED"}
        try:
            bodies = separate_bodies(context, obj)
        except ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.report({"INFO"}, f"{len(bodies)} separate bodies.")
        return {"FINISHED"}


class CADWORKBENCH_OT_pick_array_face(bpy.types.Operator):
    bl_idname = "cad_workbench.pick_array_face"
    bl_label = "Array on Surface"
    bl_description = "Select the CAD object to copy, make the target active, and pick a CAD face"

    @classmethod
    def poll(cls, context):
        return (
            context.area is not None and context.area.type == "VIEW_3D"
            and selected_inputs(context, "SURFACE")[0] is not None
        )

    def invoke(self, context, event):
        self.area = context.area
        self.workspace = context.workspace
        self.region = next(region for region in self.area.regions if region.type == "WINDOW")
        self.source, self.target = selected_inputs(context, "SURFACE")
        self.model = viewport.geometry(context, self.target)
        if self.model is None:
            return {"CANCELLED"}
        self.picked_face = 0
        self.area.header_text_set("Hover a face on the active target · Click to use it · Esc cancels")
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def cancel(self, context):
        show_face(self.area)
        self.area.header_text_set(None)

    def modal(self, context, event):
        if (context.area != self.area or context.workspace != self.workspace
                or selected_inputs(context, "SURFACE") != (self.source, self.target)
                or (event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS")):
            self.cancel(context)
            return {"CANCELLED"}
        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            if not self.picked_face:
                return {"RUNNING_MODAL"}
            self.cancel(context)
            with context.temp_override(region=self.region):
                result = bpy.ops.cad_workbench.array("INVOKE_DEFAULT", kind="SURFACE", face=self.picked_face)
            return {"FINISHED"} if "RUNNING_MODAL" in result else result
        picking = event.type == "LEFTMOUSE" and event.value == "PRESS"
        if not picking and event.type != "MOUSEMOVE":
            return {"PASS_THROUGH"}
        from . import cad_interaction

        region = self.region
        coord = (event.mouse_x - region.x, event.mouse_y - region.y)
        if not (0 <= coord[0] < region.width and 0 <= coord[1] < region.height):
            show_face(self.area)
            return {"RUNNING_MODAL"}
        with context.temp_override(region=region):
            clamp = cad_interaction.pick_clamp(context, [(self.target, self.model)])
            origin, ray = viewport.mouse_ray(region, context.region_data, coord, clamp=clamp)
        hit = viewport.ray_cast(self.target, self.model, origin, ray)
        face = hit[-1] if hit else 0
        if picking:
            self.picked_face = face
        show_face(self.area, self.target, self.picked_face or face)
        return {"RUNNING_MODAL"}


class CADWORKBENCH_OT_pick_radial_center(bpy.types.Operator):
    bl_idname = "cad_workbench.pick_radial_center"
    bl_label = "Radial Array"
    bl_description = "Pick the center of a free radial array or a point on a selected target face"

    @classmethod
    def poll(cls, context):
        return context.region_data is not None and spatial_inputs(context, "RADIAL")[0] is not None

    def invoke(self, context, event):
        from . import primitive_draw

        self.area, self.scene = context.area, context.scene
        self.source, self.target = spatial_inputs(context, "RADIAL")
        self.on_surface = self.target is not None
        self.plane = primitive_draw.workplane(context)
        self.update_header()
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def update_header(self):
        mode = "On Surface" if self.on_surface else "Free"
        shortcut = " · S switches placement" if self.target else ""
        self.area.header_text_set(f"Radial Array · {mode} · Pick center or Enter for cursor{shortcut}"
                                  + ("" if self.on_surface else " · Alt places freely"))

    def cancel(self, context):
        from . import primitive_draw, snapping

        show_face(self.area)
        primitive_draw.clear_grid(self.area.as_pointer())
        snapping.show_axis_cue(context)
        self.area.header_text_set(None)

    def modal(self, context, event):
        from . import cad_interaction, curves, primitive_draw, sketch_editor, snapping

        pressed = event.value == "PRESS"
        if (context.area != self.area or context.scene != self.scene
                or (pressed and event.type in {"ESC", "RIGHTMOUSE"})):
            self.cancel(context)
            return {"CANCELLED"}
        if self.target is not None and pressed and event.type == "S":
            self.on_surface = not self.on_surface
            self.update_header()
            show_face(self.area)
            primitive_draw.clear_grid(self.area.as_pointer())
            return {"RUNNING_MODAL"}
        if context.region_data is None:
            return {"PASS_THROUGH"}
        accept = pressed and event.type in {"LEFTMOUSE", "RET", "NUMPAD_ENTER"}
        if not accept and event.type != "MOUSEMOVE":
            return {"PASS_THROUGH"}
        scale = millimeters_per_unit(context.scene)
        face, point, label = 1, None, "Array Center"
        pixel = Vector((event.mouse_x - context.region.x, event.mouse_y - context.region.y))
        if self.on_surface:
            model = viewport.geometry(context, self.target)
            if model is not None:
                clamp = cad_interaction.pick_clamp(context, [(self.target, model)])
                ray = viewport.mouse_ray(context.region, context.region_data, pixel, clamp=clamp)
                hit = viewport.ray_cast(self.target, model, *ray)
                if hit:
                    face, point = hit[-1], self.target.matrix_world @ hit[2]
                    if (center := face_center_snap(context, self.target, model, face, pixel)) is not None:
                        point, label = center, "Face Center"
                show_face(self.area, self.target, face if point is not None else 0)
        else:
            # The copied object itself is never the center: its own corners and faces sat under the pointer.
            exclude = (self.source,) if self.source is not None else ()
            hit = snapping.spatial_hit(context, event, exact=accept, visible_only=True, exclude=exclude,
                                       active=snapping.GEOMETRY_MODES | {"FACE"}, curved_face=True)
            plane = self.plane
            if (circle := circle_center_snap(context, pixel, exclude, hit)) is not None:
                point, label = circle, "Circle Center"
            elif hit and hit[1] != "Face":
                point, label = hit[0], f"Array Center · {hit[1]}"
            elif (snapped := body_face_center(context, pixel, exclude)) is not None:
                point, label = snapped, "Face Center"
            elif hit:
                point, _, normal, surface = hit
                # On a flat face the grid lies in the face, measured from the world origin; a curved one has none.
                plane = (sketch_editor.face_plane(normal * normal.dot(point), normal)
                         if surface is None and normal is not None else None)
            elif (raw := curves.plane_point(context, event, self.plane)) is not None:
                point = self.plane @ (Vector(raw) / scale)
            if event.alt:
                primitive_draw.clear_grid(self.area.as_pointer())
            elif plane is not None:
                frame, step = primitive_draw.show_grid(context, plane)
                if point is not None and label == "Array Center":
                    point, label = primitive_draw.grid_point(frame, step, point), "Array Center · Grid"
        snapping.show_axis_cue(context, point, label)
        self.area.tag_redraw()   # the cue only moves when the view redraws
        if accept and event.type != "LEFTMOUSE":
            point = context.scene.cursor.location
        if not accept or point is None:
            return {"RUNNING_MODAL"}
        self.cancel(context)
        result = bpy.ops.cad_workbench.array("INVOKE_DEFAULT", kind="RADIAL", center=point * scale,
                                             placement="SURFACE" if self.on_surface else "FREE", face=face)
        return {"FINISHED"} if "RUNNING_MODAL" in result else result


FACE_CENTER_REACH = 18   # pixels: the pointer this close to a face's middle takes the middle


def face_center_snap(context, obj, model, face, pixel):
    """The middle of `face` (world space) when the pointer is near it on screen, else None."""
    from bpy_extras.view3d_utils import location_3d_to_region_2d

    anchor = model.region_anchor(face)
    if anchor is None:
        return None
    world = obj.matrix_world @ anchor
    screen = location_3d_to_region_2d(context.region, context.region_data, world)
    reach = FACE_CENTER_REACH * max(1.0, context.preferences.system.ui_scale)
    return world if screen is not None and (screen - pixel).length <= reach else None


def circle_center_snap(context, pixel, exclude, hit):
    """The visible center of a round edge or curve near the pointer, unless the snap `hit` on geometry is nearer."""
    from bpy_extras.view3d_utils import location_3d_to_region_2d

    from . import cad_interaction, snapping

    region, view = context.region, context.region_data
    reach = FACE_CENTER_REACH * max(1.0, context.preferences.system.ui_scale)
    if hit and hit[1] != "Face" and (screen := location_3d_to_region_2d(region, view, hit[0])) is not None:
        reach = min(reach, (screen - pixel).length)
    found = []
    for obj in context.visible_objects:
        if (obj in exclude or obj.hide_select or not cad_interaction.is_cad(obj)
                or not obj.visible_get(viewport=context.space_data)):
            continue
        model = viewport.geometry(context, obj)
        for center in model.circle_centers() if model is not None else ():
            world = obj.matrix_world @ center
            screen = location_3d_to_region_2d(region, view, world)
            if screen is not None and (gap := (screen - pixel).length) <= reach:
                found.append((gap, obj, world, screen))
    if not found:
        return None
    visibility = snapping.SnapVisibility(context, exclude)
    return next((world for _, obj, world, screen in sorted(found, key=lambda item: item[0])
                 if visibility.exposed(obj, world, screen)), None)


def body_face_center(context, pixel, exclude):
    """Face-middle snap on the nearest visible CAD body under the pointer."""
    from . import cad_interaction

    nearest = None
    for obj in context.visible_objects:
        if obj in exclude or not cad_interaction.is_body(obj):
            continue
        model = viewport.geometry(context, obj)
        if model is None:
            continue
        clamp = cad_interaction.pick_clamp(context, [(obj, model)])
        ray = viewport.mouse_ray(context.region, context.region_data, pixel, clamp=clamp)
        hit = viewport.ray_cast(obj, model, *ray)
        if hit and (nearest is None or hit[0] < nearest[0]):
            nearest = hit[0], obj, model, hit[-1]
    if nearest is None:
        return None
    _, obj, model, face = nearest
    return face_center_snap(context, obj, model, face, pixel)


def draw_tools(layout, context):
    column = layout.column(align=True)
    column.operator_context = "INVOKE_REGION_WIN"
    column.label(text="Arrays")
    row = column.row(align=True)
    row.enabled = selected_inputs(context, "CURVE")[0] is not None
    row.operator("cad_workbench.array", text="Array Along Curve").kind = "CURVE"
    column.operator("cad_workbench.pick_array_face")
    column.operator("cad_workbench.pick_radial_center")
    row = column.row()
    row.enabled = spatial_inputs(context, "RECTANGULAR")[0] is not None
    row.operator("cad_workbench.array", text="Rectangular Array").kind = "RECTANGULAR"


CLASSES = (CADWORKBENCH_OT_array, CADWORKBENCH_OT_separate_bodies, CADWORKBENCH_OT_pick_array_face, CADWORKBENCH_OT_pick_radial_center)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    _target_faces.clear()
    for callback in _handle_draws:
        bpy.types.SpaceView3D.draw_handler_remove(callback, "WINDOW")
    _handle_draws.clear()
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
