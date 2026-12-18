# SPDX-License-Identifier: GPL-3.0-or-later
"""Mirror a CAD solid or surface about a world plane or a picked flat face.

Three results, like Blender's Mirror modifier and Plasticity's Mirror:
- LIVE: a separate mirrored copy that follows the original. Every new step built on the original (Fillet,
  Push Face, a Boolean...) hands the copy over to the new step, so the copy always mirrors the latest body.
- COPY: a mirrored copy of the body as it is now (it still follows edits made to earlier History steps).
- MERGE: original and copy fused into one solid without a seam; the original is consumed. Apply Mirror turns
  a Live or Copy mirror into this.
"""

import json

import bpy
import gpu
from bpy.props import EnumProperty, FloatProperty, FloatVectorProperty, StringProperty
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector

from . import (HISTORY_HIDDEN_KEY, apply_solid, cad_interaction, curves, hide_history_source, history_consumers,
               history_inputs, history_upstream, millimeters_per_unit, operation_preview, rebuild_history,
               run_engine, show_history_source, solid_payload, viewport)
from . import viewport_dialog


MIRROR_KEY = "cad_workbench_mirror"
PLANES = ("XY", "XZ", "YZ")
MODES = (
    ("LIVE", "Live", "A mirrored copy that follows every new step built on the original"),
    ("COPY", "Copy", "A mirrored copy of the body as it is now"),
    ("MERGE", "Merge", "Fuse the original and its mirror into one solid without a seam"),
)
PLANE_COLOR = (.35, .62, 1.0)


def settings_of(obj):
    """Stored mirror settings; steps saved before Live Mirror are plain copies with no offset."""
    settings = json.loads(obj[MIRROR_KEY])
    settings.setdefault("mode", "COPY")
    settings.setdefault("offset", 0.0)
    return settings


def is_live(obj):
    return obj is not None and MIRROR_KEY in obj and settings_of(obj)["mode"] == "LIVE"


def mirror_request(context, source, settings, pending=None):
    if not cad_interaction.is_body(source):
        raise ValueError("The source CAD object is missing.")
    data = (pending or {}).get(source)
    request = {"action": "MIRROR", "source": solid_payload(context, source, data["brep"] if data else None),
               "plane": settings["plane"], "origin": list(settings["origin"]),
               "offset": settings.get("offset", 0.0), "mode": settings.get("mode", "COPY")}
    if settings["plane"] == "CUSTOM":
        request["normal"] = list(settings["normal"])
    return request


def build_mirror(context, source, settings, pending=None):
    return run_engine(context, mirror_request(context, source, settings, pending))


# ---------------------------------------------------------------- following the original

def consumes(step, node):
    """True when `step` continues `node` as the same body (a Fillet on it, a Union with it), not when `node` is
    only a tool for it (the cutter of a Cut, the tool of a Split) or `step` is another mirror's copy."""
    if MIRROR_KEY in step:
        return settings_of(step)["mode"] == "MERGE" and step.cad_workbench_operand_a == node
    from . import BOOLEAN_KEY, curve_cut

    if step.get(BOOLEAN_KEY) in {"CUT", "COMMON"} or curve_cut.CURVE_CUT_KEY in step:
        return step.cad_workbench_operand_a == node
    return node in history_inputs(step)


def live_tip(mirror, consumers):
    """The newest step that continues the mirror's original: walk down while the body is hidden because exactly
    one later step consumed it."""
    node, seen = mirror.cad_workbench_operand_a, set()
    while node is not None and node not in seen and node.get(HISTORY_HIDDEN_KEY):
        seen.add(node)
        following = [step for step in consumers.get(node, ())
                     if step != mirror and consumes(step, node) and mirror not in history_upstream(step)]
        if len(following) != 1:
            break
        node = following[0]
    return node


def follow_live(context):
    """Hand every Live mirror over to the newest step of its original; returns the mirrors that moved."""
    mirrors = [obj for obj in context.scene.objects if is_live(obj)]
    if not mirrors:
        return set()
    consumers = history_consumers(context.scene)
    moved = set()
    for mirror in mirrors:
        tip = live_tip(mirror, consumers)
        if tip is not None and tip != mirror.cad_workbench_operand_a:
            mirror.cad_workbench_operand_a = tip
            moved.add(mirror)
    return moved


def _follow_timer():
    """Runs right after an operator finished: the new step is complete (its keys set) by then."""
    try:
        context = bpy.context
        window = next((window for window in context.window_manager.windows if window.screen), None)
        override = {"window": window} if window is not None else {}
        with context.temp_override(**override):
            moved = follow_live(bpy.context)
            if moved:
                rebuild_history(bpy.context, {}, force=moved)
                for area in (window.screen.areas if window else ()):
                    if area.type == "VIEW_3D":
                        area.tag_redraw()
    except (*curves.ERRORS, ReferenceError, RuntimeError) as error:
        print(f"CAD Workbench: Live Mirror could not follow the original: {error}")
    return None


def schedule_follow(*_):
    if not bpy.app.timers.is_registered(_follow_timer):
        bpy.app.timers.register(_follow_timer, first_interval=0.05)


def on_consumed(context, obj):
    """Called when a step hides its source body (__init__.hide_history_source)."""
    if any(MIRROR_KEY in item for item in context.scene.objects):
        schedule_follow()


# ---------------------------------------------------------------- plane picking and drawing

def picked_face_plane(context):
    """(origin mm, world normal) of the flat face selected on the active body, or None."""
    selection = context.window_manager.cad_workbench_selection
    obj = context.active_object
    if obj is None or obj != selection.body or not selection.single_face:
        return None
    model = viewport.geometry(context, obj)
    if model is None or selection.index > len(model.types) or model.types[selection.index - 1] != "Plane":
        return None
    local_normal = Vector(selection.axis)
    on_face = model.region_anchor(selection.index)
    if not local_normal.length or on_face is None:
        return None
    local_normal.normalize()
    point = Vector(selection.point)
    point -= local_normal * (point - on_face).dot(local_normal)
    return world_plane(context, obj, point, local_normal)


def world_plane(context, obj, local_point, local_normal):
    normal = (obj.matrix_world.to_3x3().inverted_safe().transposed() @ local_normal).normalized()
    normal = Vector(tuple(0.0 if abs(value) < 1e-6 else value for value in normal)).normalized()
    origin = (obj.matrix_world @ local_point) * millimeters_per_unit(context.scene)
    return list(origin), list(normal)


def face_under_mouse(context, event, exclude=()):
    """(origin mm, world normal) of the flat CAD face under the pointer, or None."""
    coord = (event.mouse_region_x, event.mouse_region_y)
    hits = []
    for obj in cad_interaction.visible_cad_objects(context):
        if obj in exclude or not cad_interaction.is_body(obj):
            continue
        hit = cad_interaction.pick_surface(context, obj, context.region, context.region_data, coord)
        if hit is not None:
            hits.append(hit)
    if not hits:
        return None
    _, obj, point, normal, face = min(hits, key=lambda hit: hit[0])
    model = viewport.geometry(context, obj)
    if model is None or face > len(model.types) or model.types[face - 1] != "Plane":
        return None
    return world_plane(context, obj, point, Vector(normal).normalized())


def draw_plane(operator):
    """A translucent square on the mirror plane, sized to the source body."""
    context = bpy.context
    controls = getattr(operator, "controls", None)
    if controls is None or context.area != controls.area:
        return
    source = bpy.data.objects.get(operator.source_name)
    result = operator.preview.result if operator.preview is not None else None
    if source is None or not result or "mirror_plane" not in result:
        return
    bounds = cad_interaction.object_view_bounds(context, source)
    if bounds is None:
        return
    units = millimeters_per_unit(context.scene)
    (point, normal), offset = result["mirror_plane"], operator.distance - result["offset_handle"]["value"]
    normal = Vector(normal)
    point = Vector(point) / units + normal * offset / units
    centre, size = bounds
    centre -= normal * (centre - point).dot(normal)
    half = size * .45
    side = normal.orthogonal().normalized()
    other = normal.cross(side).normalized()
    corners = [centre + (side * a + other * b) * half for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    blend = gpu.state.blend_get()
    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("LESS_EQUAL")
    gpu.state.depth_mask_set(False)
    try:
        shader.bind()
        shader.uniform_float("color", (*PLANE_COLOR, .16))
        batch_for_shader(shader, "TRIS", {"pos": [tuple(p) for p in corners]},
                         indices=((0, 1, 2), (0, 2, 3))).draw(shader)
        shader.uniform_float("color", (*PLANE_COLOR, .75))
        batch_for_shader(shader, "LINES", {"pos": [tuple(corners[i % 4]) for n in range(4) for i in (n, n + 1)]}
                         ).draw(shader)
    finally:
        gpu.state.depth_mask_set(True)
        gpu.state.depth_test_set("NONE")
        gpu.state.blend_set(blend)


# ---------------------------------------------------------------- operators

class CADWORKBENCH_OT_mirror(viewport_dialog.ViewportDialog, bpy.types.Operator):
    bl_idname = "cad_workbench.mirror"
    bl_label = "Mirror"
    bl_description = ("Mirror a CAD body about a world plane or a flat face (click one in the viewport). "
                      "Live keeps the copy following the original; Merge fuses both halves into one solid")
    bl_options = {"UNDO"}

    target: StringProperty(options={"HIDDEN"})
    source: StringProperty(options={"HIDDEN"})
    plane: EnumProperty(items=[(plane, plane, "") for plane in PLANES] + [("CUSTOM", "Face", "The picked face's plane")],
                        default="YZ", name="Plane")
    origin: FloatVectorProperty(name="Plane Origin (mm)", size=3, subtype="XYZ", precision=3)
    normal: FloatVectorProperty(name="Plane Normal", size=3, subtype="XYZ", precision=5, default=(1, 0, 0))
    distance: FloatProperty(name="Offset (mm)", precision=3, description="Move the plane along its normal")
    mode: EnumProperty(name="Result", items=MODES, default="LIVE")

    panel_numbers = {"distance": ("mm", 0.05, None, None, False)}
    preview = controls = None
    source_name = ""
    has_face = False

    @property
    def panel_title(self):
        return "Mirror" if getattr(self, "has_face", False) else "Mirror · click a flat face for its plane"

    def panel_rows(self):
        planes = [(plane, "plane", plane, 1) for plane in PLANES]
        if self.has_face:
            planes.append(("Face", "plane", "CUSTOM", 1.2))
        return [planes, [("Offset", "distance", "", 1)],
                [("Live", "mode", "LIVE", 1), ("Copy", "mode", "COPY", 1), ("Merge", "mode", "MERGE", 1)]]

    def stored(self):
        obj = bpy.data.objects.get(self.target) if self.target else None
        if self.target and (obj is None or MIRROR_KEY not in obj):
            raise ValueError("The original Mirror step is missing.")
        return obj, (settings_of(obj) if obj is not None else None)

    def invoke(self, context, event):
        try:
            obj, settings = self.stored()
        except ValueError:
            return {"CANCELLED"}
        if obj is None:
            source = context.active_object
            if not cad_interaction.is_body(source):
                return {"CANCELLED"}
            self.source = source.name
            if (face := picked_face_plane(context)) is not None:
                self.plane, (self.origin, self.normal) = "CUSTOM", face
            else:
                self.origin = context.scene.cursor.location * millimeters_per_unit(context.scene)
        else:
            source = obj.cad_workbench_operand_a
            self.plane, self.origin, self.distance, self.mode = (settings["plane"], settings["origin"],
                                                                 settings["offset"], settings["mode"])
            if settings["plane"] == "CUSTOM":
                self.normal = settings["normal"]
        self.has_face = self.plane == "CUSTOM"
        if source is None:
            return {"CANCELLED"}
        self.source_name = source.name
        if operation_preview.available(context) and context.region_data is not None:
            from .offset_interaction import OffsetControls

            self.controls = OffsetControls(context, self, source, obj)
            # Engine results are in world millimetres: no object matrix.
            self.controls.matrix = Matrix.Identity(4)
            self.preview.matrix = Matrix.Identity(4)
            self.check(context)
            self.plane_handle = bpy.types.SpaceView3D.draw_handler_add(draw_plane, (self,), "WINDOW", "POST_VIEW")
            context.window_manager.modal_handler_add(self)
            return {"RUNNING_MODAL"}
        return (viewport_dialog.start(self, context, None)
                or context.window_manager.invoke_props_dialog(self))

    def modal(self, context, event):
        if self.controls is None:
            return viewport_dialog.forward(self, context, event) or {"CANCELLED"}
        if (event.type == "LEFTMOUSE" and event.value == "PRESS" and context.area == self.controls.area
                and context.region == self.controls.region and context.region_data is not None):
            from . import cad_move, cad_ui

            mouse = cad_move.pointer_position(context, event)
            panel, _ = self.controls.layout(context)
            handle = self.controls.projected_handle(context)
            near_handle = handle is not None and (mouse - handle[0]).length <= 20 * self.controls.scale
            if not cad_ui.inside_box(mouse, panel) and not near_handle:
                exclude = {bpy.data.objects.get(self.target)} if self.target else set()
                if (face := face_under_mouse(context, event, exclude)) is not None:
                    # Clicking a flat face puts the mirror plane on it (Plasticity-style).
                    self.origin, self.normal = face
                    self.plane, self.distance, self.has_face = "CUSTOM", 0.0, True
                    self.check(context)
                    context.area.tag_redraw()
                return {"RUNNING_MODAL"}
        result = self.controls.modal(context, event)
        if "RUNNING_MODAL" not in result:
            self.remove_plane()
        return result

    def remove_plane(self):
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
        self.layout.prop(self, "mode", expand=True)

    def settings(self, context, previous=None):
        """The panel's values; a call from a script or History (no panel) keeps every stored value it does not set,
        and a new mirror's plane goes through the 3D Cursor unless an origin is given."""
        def given(name):
            return self.controls is not None or self.properties.is_property_set(name)

        def value(name, key):
            return getattr(self, name) if previous is None or given(name) else previous[key]

        plane = value("plane", "plane")
        if previous is None and not given("origin"):
            origin = list(context.scene.cursor.location * millimeters_per_unit(context.scene))
        else:
            origin = list(value("origin", "origin"))
        settings = {"plane": plane, "origin": origin, "offset": value("distance", "offset"),
                    "mode": value("mode", "mode")}
        if plane == "CUSTOM":
            keep = previous is not None and previous["plane"] == "CUSTOM" and not given("normal")
            settings["normal"] = list(previous["normal"] if keep else self.normal)
        return settings

    def source_object(self, context, obj):
        if obj is not None:
            return obj.cad_workbench_operand_a
        return bpy.data.objects.get(self.source) if self.source else context.active_object

    def check(self, context):
        if self.preview is None:
            return True
        try:
            obj, previous = self.stored()
            source = self.source_object(context, obj)
            settings = self.settings(context, previous)
            # The preview stands in for the step being edited and, when merging, for the original as well.
            replace = (obj,) if obj is not None else ()
            if settings["mode"] == "MERGE":
                replace += (source,)
            self.preview.replace = frozenset(item.session_uid for item in replace if item is not None)
            self.preview.queue(mirror_request(context, source, settings))
        except curves.ERRORS as error:
            self.preview.queue(None)
            self.preview.error = str(error)
        return True

    def cancel(self, context):
        self.remove_plane()
        if self.controls is not None:
            self.controls.close(context)
        if self.preview is not None:
            self.preview.close()

    def execute(self, context):
        self.remove_plane()
        try:
            obj, previous = self.stored()
            if obj is not None and settings_of(obj)["mode"] == "LIVE":
                follow_live(context)
            source = self.source_object(context, obj)
            settings = self.settings(context, previous)
            request = mirror_request(context, source, settings)
            result = (self.preview.take(request, wait=True) if self.preview is not None else None) \
                or run_engine(context, request)
            if obj is None:
                obj = apply_solid(context, "CAD Mirror", result)
                obj.cad_workbench_operand_a = source
            else:
                rebuild_history(context, {obj: result})
            obj[MIRROR_KEY] = json.dumps(settings)
            if settings["mode"] == "MERGE":
                hide_history_source(context, source)
            elif previous is not None and previous["mode"] == "MERGE":
                show_history_source(context, source)
            cad_interaction.clear_selection(context)
        except curves.ERRORS as error:
            self.cancel(context)
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


class CADWORKBENCH_OT_mirror_apply(bpy.types.Operator):
    bl_idname = "cad_workbench.mirror_apply"
    bl_label = "Apply Mirror"
    bl_description = ("Fuse the original and its mirrored copy into one solid without a seam. "
                      "The copy stops following the original")
    bl_options = {"REGISTER", "UNDO"}

    target: StringProperty(options={"HIDDEN"})

    def execute(self, context):
        obj = bpy.data.objects.get(self.target) if self.target else context.active_object
        if obj is None or MIRROR_KEY not in obj:
            return {"CANCELLED"}
        settings = settings_of(obj)
        if settings["mode"] == "MERGE":
            return {"CANCELLED"}
        try:
            if settings["mode"] == "LIVE":
                follow_live(context)
            source = obj.cad_workbench_operand_a
            settings["mode"] = "MERGE"
            result = build_mirror(context, source, settings)
            rebuild_history(context, {obj: result})
            obj[MIRROR_KEY] = json.dumps(settings)
            hide_history_source(context, source)
        except curves.ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        if result.get("warning"):
            self.report({"WARNING"}, result["warning"])
        cad_interaction.select_body(context, obj)
        return {"FINISHED"}


def register():
    bpy.utils.register_class(CADWORKBENCH_OT_mirror)
    bpy.utils.register_class(CADWORKBENCH_OT_mirror_apply)
    for handlers in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post, bpy.app.handlers.load_post):
        if schedule_follow not in handlers:
            handlers.append(schedule_follow)


def unregister():
    for handlers in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post, bpy.app.handlers.load_post):
        if schedule_follow in handlers:
            handlers.remove(schedule_follow)
    if bpy.app.timers.is_registered(_follow_timer):
        bpy.app.timers.unregister(_follow_timer)
    bpy.utils.unregister_class(CADWORKBENCH_OT_mirror_apply)
    bpy.utils.unregister_class(CADWORKBENCH_OT_mirror)
