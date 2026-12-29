# SPDX-License-Identifier: GPL-3.0-or-later
"""Direct BRep operations with viewport handles and editable history."""

import json
import math
import subprocess
import time

import bpy
from bpy.props import BoolProperty, CollectionProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Vector

from . import (
    ACCEPTED_BOOLEAN_KEY, BOOLEAN_KEY, BREP_KEY, FILLET_FACES_KEY, JUNCTIONS_KEY, ORIGIN_KEY, PRIMITIVE_KEY, SURFACE_KEY, apply_solid,
    boolean_operands, drag_resolution, hide_history_source, kept_from_origin, millimeters_per_unit, rebuild_history,
    run_engine, run_engine_many, shifted_mesh, solid_payload, start_engine_request, step_frame,
)
from . import cad_interaction, chamfers, direct, edge_group, operation_preview, sketch_editor, viewport
from . import viewport_dialog


FEATURE_KEY = "cad_workbench_direct_feature"
FEATURES = {
    "FILLET": ("Fillet Edge", "Radius (mm)", "edge"),
    "PUSH_FACE": ("Push Face", "Distance (mm)", "face"),
    "CHAMFER": ("Chamfer Edge", "Distance (mm)", "edge"),
}
FILLET_PROFILES = (
    ("ROUND", "Round", "Constant circular radius across the selected edges"),
    ("VARIABLE", "Variable", "Change the circular radius along an edge or a smooth chain of edges, open or closed"),
    ("CONIC", "Conic", "Tangent conic cross-section with adjustable tension"),
    ("G2", "G2", "Curvature-continuous cross-section with adjustable tension"),
    ("CHORDAL", "Chordal", "Circular section sized by the chord between its two contact points"),
)
TENSION_PROFILES = {"CONIC", "G2"}
VARY_MODES = (
    ("ENDS", "End to End", "One radius at the start, another at the end, a smooth change between them. "
                           "On a closed contour the end is the point opposite the start"),
    ("JOINTS", "At Joints", "A radius of its own at every joint of the edges, a smooth change between them"),
)
MAX_JOINT_FIELDS = 16   # more joints than this are only set by the numbers in the viewport
SHEET_FILLET_PROFILES = {"ROUND", "VARIABLE"}
MERGE_FLUSH_TOOLTIP = "Join neighboring faces when the push makes their surfaces level within 0.005 mm"
ENGINE_RESTART_SECONDS = 0.8
ERRORS = (OSError, ValueError, subprocess.SubprocessError)
_review_previews = {}
_arrow_drag = None   # the running drag of the arrow: the arrow follows the dragged size


class CADWORKBENCH_PG_joint_radius(bpy.types.PropertyGroup):
    """The radius of a Variable fillet at one joint of its edges, as the open panel shows it."""

    radius: FloatProperty(name="Radius (mm)", description="Radius at this joint", default=1.0, min=0.001, precision=3)


class CADWORKBENCH_PG_fillet_options(bpy.types.PropertyGroup):
    profile: EnumProperty(name="Profile", items=FILLET_PROFILES)
    tension: FloatProperty(name="Tension", description="Change the shape between the two contact edges",
                           default=0.5, min=0.0, max=1.0, precision=2)
    end_radius: FloatProperty(name="End Radius (mm)", default=2.0, min=0.001, precision=3)
    clamp_size: BoolProperty(name="Clamp Size", description=chamfers.CLAMP_TOOLTIP)
    overdrive: BoolProperty(name="Overdrive", description=chamfers.OVERDRIVE_TOOLTIP)


def default_fillet_profile(obj, profile):
    if obj.get(SURFACE_KEY) and profile not in SHEET_FILLET_PROFILES:
        return "ROUND"
    return profile


def draw_fillet_options(layout, context, feature):
    if feature not in {"FILLET", "EDIT_FILLET"}:
        return
    panel = layout.box()
    panel.label(text="Fillet", icon="MOD_BEVEL")
    options = context.scene.cad_workbench_fillet_options
    panel.prop(options, "clamp_size")
    panel.prop(options, "overdrive")
    if feature == "FILLET":
        if edge_group.several_edges(context):
            panel.label(text="Round · Edge set")
        else:
            panel.prop(options, "profile")
            profile = default_fillet_profile(context.active_object, options.profile)
            if profile != options.profile:
                panel.label(text="Open sheets use Round or Variable", icon="INFO")
            if profile in TENSION_PROFILES:
                panel.prop(options, "tension", slider=True)
            if profile == "VARIABLE":
                panel.prop(options, "end_radius")
    button = panel.operator("cad_workbench.direct_feature", text="Fillet Settings", icon="PREFERENCES")
    button.kind = "FILLET"
    button.edit_selected = feature == "EDIT_FILLET"


def settings_for(obj):
    return json.loads(obj[FEATURE_KEY])


def saved_joints(settings):
    """`joint_data` of the operator for a saved Variable fillet, "" when it changes from end to end."""
    joints = {key: settings[key] for key in ("joint_shares", "joint_points") if settings.get(key)}
    return json.dumps(joints) if "joint_shares" in joints else ""


def origin_field(space, name="origin"):
    return {name: list(space)} if any(space) else {}


def union_context(context, source, pending, updated_settings):
    original = source
    earlier = []
    pushes = []
    seen = set()
    space = (0.0, 0.0, 0.0)   # the origin of `source` (mm) in the space of the step the loop is at
    while original is not None and FEATURE_KEY in original and original not in seen:
        seen.add(original)
        space = tuple(a + b for a, b in zip(space, original.get(ORIGIN_KEY, (0.0, 0.0, 0.0))))
        if pending.get(original, {}).get("removed_step"):
            original = original.cad_workbench_operand_a
            continue
        updated = updated_settings.get(original)
        settings = updated[1] if updated is not None else settings_for(original)
        previous = original.cad_workbench_operand_a
        if settings["kind"] not in {"FILLET", "PUSH_FACE"} or previous is None or BREP_KEY not in previous:
            return None
        if settings["kind"] == "PUSH_FACE":
            # An earlier push is replayed on the operand that owns its faces before this step.
            pushes.append({"source": pending.get(previous, {}).get("brep", previous[BREP_KEY]),
                           "faces": settings.get("faces") or [settings["face"]], "distance": settings["distance"],
                           **origin_field(space)})
        elif settings["distance"] > 0:
            if settings.get("profile", "ROUND") != "ROUND" or settings.get("trim_intersections"):
                return None
            earlier.append({**settings, "source": pending.get(previous, {}).get("brep", previous[BREP_KEY]),
                            **origin_field(space)})
        original = previous
    if original is None or pending.get(original, {}).get("boolean_kind", original.get(BOOLEAN_KEY)) != "FUSE":
        return None
    operands = boolean_operands(original)
    if any(obj is None or BREP_KEY not in obj for obj in operands):
        return None
    if any(not pending[obj]["solid"] if obj in pending else obj.get(SURFACE_KEY) for obj in operands):
        return None   # a Union with an open body: its operands are not solids to be fused again
    payload = []
    # The Union is kept from its own origin, and the edited step from its own: so are the operands.
    origin = [a + b for a, b in zip(space, original.get(ORIGIN_KEY, (0.0, 0.0, 0.0)))]
    for obj in operands:
        operand = solid_payload(context, obj, pending[obj]["brep"] if obj in pending else None)
        operand["matrix"] = [[*row[:3], row[3] - start] for row, start in zip(operand["matrix"], origin)]
        operand["cylinder"] = obj.get(PRIMITIVE_KEY) == "CYLINDER"
        payload.append(operand)
    data = {"operands": payload}
    if pushes:
        data["pushes"] = pushes[::-1]
    if earlier:
        data["base"] = pending.get(original, {}).get("brep", original[BREP_KEY])
        data["earlier"] = earlier[::-1]
        data.update(origin_field(space, "base_origin"))
    return data


def round_sizes(source):
    """The radii of the plain rounds made in the History of `source`, for the engine to rebuild them exactly."""
    sizes, seen, waiting = set(), set(), [source]
    while waiting:
        obj = waiting.pop()
        if obj is None or obj in seen:
            continue
        seen.add(obj)
        if FEATURE_KEY in obj:
            settings = settings_for(obj)
            if (settings["kind"] == "FILLET" and settings.get("profile", "ROUND") == "ROUND" and settings["distance"] > 0
                    and not settings.get("overdrive")):
                sizes.add(settings["distance"])
        waiting.extend((obj.cad_workbench_operand_a, obj.cad_workbench_operand_b))
    return sorted(sizes)


def feature_request(source, settings, pending=None):
    result = (pending or {}).get(source)
    kind = settings["kind"]
    if source is None or not source.get(BREP_KEY):
        raise ValueError("The CAD feature source is missing.")
    if kind == "PUSH_FACE" and (not result["solid"] if result is not None else source.get(SURFACE_KEY)):
        raise ValueError("Select a movable face of a solid CAD body.")
    parameter = FEATURES[kind][2]
    request = {"action": kind, "brep": result["brep"] if result is not None else source[BREP_KEY],
               parameter: settings[parameter], "distance": settings["distance"]}
    if kind in {"FILLET", "CHAMFER"} and settings.get("edges"):
        request["edges"] = settings["edges"]
    if kind == "PUSH_FACE":
        request["merge_flush"] = settings.get("merge_flush", True)
        if settings.get("faces"):
            request["faces"] = settings["faces"]
        if sizes := round_sizes(source):
            request["round_sizes"] = sizes
        junctions = result.get("junction_edges", ()) if result is not None else json.loads(source.get(JUNCTIONS_KEY, "[]"))
        if junctions:
            request["junction_edges"] = junctions
    if kind == "FILLET":
        request["profile"] = settings.get("profile", "ROUND")
        request["tension"] = settings.get("tension", 0.5)
        made_by = (result or {}).get("boolean_kind", source.get(BOOLEAN_KEY) or source.get(ACCEPTED_BOOLEAN_KEY))
        solid = result["solid"] if result is not None else not source.get(SURFACE_KEY)
        if request["profile"] == "ROUND" and made_by == "CUT" and solid:
            request["simplify_cut"] = True
        if request["profile"] == "VARIABLE":
            request["end_radius"] = settings["end_radius"]
            for key in ("joint_shares", "joint_points"):
                if settings.get(key):
                    request[key] = settings[key]
        if settings.get("trim_intersections"):
            request["trim_intersections"] = True
    if kind in {"FILLET", "CHAMFER"} and settings.get("overdrive") and request.get("profile", "ROUND") == "ROUND":
        request["overdrive"] = True
    return request


def modeling_request(context, source, settings, pending=None, *, updated_settings=None):
    request = feature_request(source, settings, pending)
    if request.get("profile") == "ROUND" or settings["kind"] == "PUSH_FACE":
        # Push Face on a fused body (with rounds) re-pushes the operand and fuses again, as History would.
        union = union_context(context, source, pending or {}, updated_settings or {})
        if union is not None:
            request["union"] = union
    return request


def build_feature(context, source, settings, pending=None, *, updated_settings=None, moving=False, clamp_size=False):
    request = modeling_request(context, source, settings, pending, updated_settings=updated_settings)
    if moving and request.get("profile") == "ROUND":
        request["trim_intersections"] = True
    if settings["kind"] == "FILLET" and settings["distance"] == 0:
        stored = (pending or {}).get(source)
        result = stored if stored is not None else run_engine(context, {"action": "PREVIEW", "brep": request["brep"]})
        solid = result.get("solid", bool(result.get("solid_count")))
        restored = {**result, "brep": request["brep"], "solid": solid, "fillet_faces": []}
        restored.pop("trimmed_fillet", None)
        if JUNCTIONS_KEY in source and "junction_edges" not in restored:
            restored["junction_edges"] = json.loads(source[JUNCTIONS_KEY])
        return restored
    return run_engine(context, chamfers.clamp_request(request, clamp_size))


def add_feature(context, source, settings, result):
    """A new step on `source`, which becomes its hidden History source."""
    if settings["kind"] == "CHAMFER":
        size = {key: value for key, value in settings.items() if key != "kind"}
        return chamfers.add_chamfer(context, source, size, result)
    obj = apply_solid(context, f"CAD {FEATURES[settings['kind']][0]}", result)
    obj.parent = source
    obj.cad_workbench_operand_a = source
    hide_history_source(context, source)
    obj[FEATURE_KEY] = json.dumps(settings)
    return obj


def detect_legacy_faces(context, obj):
    if FEATURE_KEY not in obj or FILLET_FACES_KEY in obj:
        return
    settings = settings_for(obj)
    if settings["kind"] != "FILLET":
        return
    model = viewport.geometry(context, obj)
    if model is None or model.fillet_faces is not None:
        return
    model.fillet_faces = set()
    try:
        result = kept_from_origin(context, obj, build_feature(context, obj.cad_workbench_operand_a, settings))
    except ERRORS:
        return
    if result["brep"] == obj[BREP_KEY]:
        model.fillet_faces = set(result["fillet_faces"])
    else:
        scale = millimeters_per_unit(context.scene)
        if (model.faces == result["face_indices"] and model.triangles == result["triangles"]
                and len(model.vertices) == len(result["vertices"])
                and all((point - Vector(sample) / scale).length < 1e-7
                        for point, sample in zip(model.vertices, result["vertices"]))):
            model.fillet_faces = set(result["fillet_faces"])
    if model.fillet_faces:
        obj[FILLET_FACES_KEY] = json.dumps(sorted(model.fillet_faces))


def selected_feature(context):
    obj = context.active_object
    if not cad_interaction.is_body(obj) or sketch_editor.session(context) is not None:
        return None
    selection = context.window_manager.cad_workbench_selection
    if selection.body != obj or not selection.index or not obj.select_get():
        return None
    model = viewport.geometry(context, obj)
    if model is None:
        return None
    if selection.edge_indices and model.fillet_edges.issuperset(selection.edge_indices):
        return "FILLET"
    if len(selection.face_indices) > 1:
        if (not obj.get(SURFACE_KEY) and model.solid_count
                and all(1 <= face <= len(model.types) for face in selection.face_indices)):
            return "PUSH_FACE"
        return None
    if selection.single_face:
        if model.fillet_faces and selection.index in model.fillet_faces and FEATURE_KEY in obj:
            return "EDIT_FILLET"
        if obj.get(SURFACE_KEY):
            return None
        if direct.selected_cylinder_face(context) is not None:
            return None
        if model.cylinder and model.cylinder["face"] == selection.index:
            return "PUSH_FACE"
        # Any face of a solid: curved faces move along their normals, and rounds next to the face are rebuilt.
        if model.solid_count and selection.index <= len(model.types):
            return "PUSH_FACE"
    return None


def push_offset(context, obj):
    """The size a Push Face on `obj` shows now (its arrow drag, else its open settings panel), so the arrow
    sits on the pushed face instead of inside the body."""
    drag = _arrow_drag
    try:
        if drag is not None and drag.kind == "PUSH_FACE" and drag.preview_source == obj:
            return drag.drag_size()
    except ReferenceError:
        pass
    for panel in viewport_dialog._open_panels:
        operator = panel.operator
        try:
            if (panel.area == context.area and isinstance(operator, CADWORKBENCH_OT_direct_feature)
                    and operator.kind == "PUSH_FACE" and not operator.drag and not operator.target
                    and getattr(operator, "dialog_object", None) == obj):
                return operator.distance
        except ReferenceError:
            continue
    return 0.0


def arrow_side(context, operator):
    """Which way the arrow of an open Fillet or Chamfer panel stands off the edge: 1 outward, -1 inward.

    A Fillet grows outward and a Chamfer inward, except on a concave edge (a shaft into a wall), where the fill
    grows outward. The side stays when the panel's Fillet | Chamfer switch is used, so the arrow does not jump."""
    side = getattr(operator, "arrow_side", 0)
    if not side:
        side = -1 if operator.kind == "CHAMFER" and not concave_selection(context) else 1
        operator.arrow_side = side
    return side


def edge_offset(context, obj, kind):
    """How far (mm) the Fillet / Chamfer arrow stands from its zero along its axis: the size shown now, from the
    running drag or the open panel. Zero is the sharp edge, or the applied size for a finished fillet."""
    try:
        if _arrow_drag is not None and _arrow_drag.kind == "FILLET" and _arrow_drag.preview_source == obj:
            return _arrow_drag.arrow_offset()
    except ReferenceError:
        pass
    for panel in viewport_dialog._open_panels:
        operator = panel.operator
        try:
            if (panel.area != context.area or not isinstance(operator, CADWORKBENCH_OT_direct_feature)
                    or operator.kind not in {"FILLET", "CHAMFER"} or operator.drag
                    or getattr(operator, "dialog_object", None) != obj):
                continue
            if kind == "EDIT_FILLET":
                if operator.target == obj.name:
                    return operator.distance - settings_for(obj)["distance"]
            elif not operator.target:
                return arrow_side(context, operator) * operator.distance
        except ReferenceError:
            continue
    return 0.0


def open_edge_panel(context):
    """The Fillet or Chamfer whose settings panel is open in this view for edges picked on a body (not a History
    step, whose edge numbers belong to its hidden source), as (operator, body), or None."""
    for panel in viewport_dialog._open_panels:
        operator = panel.operator
        try:
            if panel.area != context.area or getattr(operator, "target", ""):
                continue
            if isinstance(operator, CADWORKBENCH_OT_direct_feature):
                body = getattr(operator, "dialog_object", None)
                if operator.kind in {"FILLET", "CHAMFER"} and not operator.drag and body is not None:
                    return operator, body
            elif isinstance(operator, chamfers.CADWORKBENCH_OT_chamfer):
                if (body := getattr(operator, "source", None)) is not None:
                    return operator, body
        except ReferenceError:
            continue
    return None


def panel_edges(operator):
    if operator.edge_set:
        return tuple(json.loads(operator.edge_set))
    return (operator.edge if isinstance(operator, chamfers.CADWORKBENCH_OT_chamfer) else operator.element,)


def panel_groups(operator, body):
    """{body: edge numbers} an open Fillet or Chamfer panel works on."""
    return {body: sorted(panel_edges(operator)), **dict(edge_group.load(operator.peers))}


def set_panel_edges(context, operator, edges, peers):
    """Go on with other edges in an open Fillet or Chamfer panel, on `peers` {body: edges} too; its preview is
    built anew."""
    operator.peers = edge_group.dump(list(peers.items()))
    if isinstance(operator, chamfers.CADWORKBENCH_OT_chamfer):
        operator.edge = edges[0]
    else:
        operator.element = edges[0]
    operator.edge_set = json.dumps(list(edges)) if len(edges) > 1 else ""
    preview = getattr(operator, "preview" if isinstance(operator, chamfers.CADWORKBENCH_OT_chamfer) else "dialog_preview",
                      None)
    if preview is not None:
        preview.set_peers(peers)
    operator.check(context)


def concave_selection(context):
    """Whether the selected edge is concave where the arrow sits (see Geometry.edge_concave)."""
    obj = context.active_object
    selection = context.window_manager.cad_workbench_selection
    model = viewport.geometry(context, obj) if obj is not None else None
    try:
        return bool(model and selection.index and model.edge_concave(selection.index, Vector(selection.point)))
    except (IndexError, ValueError):
        return False


def handle_pose(context, kind, *, follow=True):
    obj = context.active_object
    selection = context.window_manager.cad_workbench_selection
    point = obj.matrix_world @ Vector(selection.point)
    axis = obj.matrix_world.to_3x3() @ Vector(selection.axis)
    rotation = context.region_data.view_rotation
    eye = rotation @ Vector((0, 0, 1))
    up = rotation @ Vector((0, 1, 0))
    if kind == "PUSH_FACE":
        scale = millimeters_per_unit(context.scene)
        offset = push_offset(context, obj) / scale if follow else 0.0
        cylinder = viewport.geometry(context, obj).cylinder
        if cylinder and cylinder["face"] == selection.index:
            base = Vector(cylinder["base"]) / scale
            direction = Vector(cylinder["axis"])
            local = Vector(selection.point)
            center = base + direction * (local - base).dot(direction)
            radius = cylinder["radius"] / scale
            radial = (local - center).normalized() * max(radius + offset, radius * 0.05)
            return direct.radial_handle(context, obj, center, direction, radial)
        if offset and axis.length_squared > 1e-12:
            # The face moves along its normal; world units follow the body's scale along it.
            point = obj.matrix_world @ (Vector(selection.point) + Vector(selection.axis).normalized() * offset)
    if kind == "FILLET":
        tangent = axis.normalized()
        model = viewport.geometry(context, obj)
        inverse_transpose = obj.matrix_world.to_3x3().inverted_safe().transposed()
        normals = model.blend_normal(selection.index, Vector(selection.point))
        axis = sum(((inverse_transpose @ normal).normalized() for normal in normals), Vector((0, 0, 0)))
        axis -= tangent * axis.dot(tangent)
        if axis.length_squared < 1e-8:
            axis = tangent.orthogonal()
        axis.normalize()
    elif kind == "EDIT_FILLET":
        # Point along the fillet face's normal under the handle; straight up only when it faces the camera.
        normal = axis.normalized() if axis.length_squared > 1e-12 else up
        axis = up if abs(normal.dot(eye)) > 0.998 else normal
    elif abs(axis.normalized().dot(eye)) > 0.998:
        # In a head-on view, dragging up increases the offset along the exact normal.
        axis = up * axis.length
    if follow and kind in {"FILLET", "EDIT_FILLET"} and (offset := edge_offset(context, obj, kind)):
        point = point + axis.normalized() * (offset / millimeters_per_unit(context.scene))
    return point, axis


class CADWORKBENCH_OT_direct_feature(bpy.types.Operator):
    bl_idname = "cad_workbench.direct_feature"
    bl_label = "CAD Direct Operation"
    bl_description = "Set the size of the selected CAD feature"
    bl_options = {"UNDO"}

    kind: EnumProperty(items=[(key, label, "") for key, (label, _, _) in FEATURES.items()])
    target: StringProperty(options={"HIDDEN"})
    source: StringProperty(options={"HIDDEN"})
    element: IntProperty(default=0, options={"HIDDEN"})
    edge_set: StringProperty(options={"HIDDEN"})
    face_set: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    peers: StringProperty(options={"HIDDEN", "SKIP_SAVE"})   # edges of further bodies (edge_group)
    distance: FloatProperty(default=1, precision=3)
    profile: EnumProperty(name="Profile", items=FILLET_PROFILES, options={"SKIP_SAVE"})
    tension: FloatProperty(name="Tension", description="Change the shape between the two contact edges",
                           default=0.5, min=0.0, max=1.0, precision=2, options={"SKIP_SAVE"})
    end_radius: FloatProperty(name="End Radius (mm)", default=2.0, min=0.001, precision=3, options={"SKIP_SAVE"})
    vary: EnumProperty(name="Radii", items=VARY_MODES, options={"SKIP_SAVE"})
    # {"joint_shares": radii at the joints as shares of `distance`, "joint_points": where these are (mm)}
    joint_data: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    joints: CollectionProperty(type=CADWORKBENCH_PG_joint_radius, options={"HIDDEN", "SKIP_SAVE"})
    clamp_size: BoolProperty(name="Clamp Size", description=chamfers.CLAMP_TOOLTIP, options={"SKIP_SAVE"})
    overdrive: BoolProperty(name="Overdrive", description=chamfers.OVERDRIVE_TOOLTIP, options={"SKIP_SAVE"})
    merge_flush: BoolProperty(name="Merge Flush Faces", default=True, description=MERGE_FLUSH_TOOLTIP,
                              options={"SKIP_SAVE"})
    drag: BoolProperty(options={"HIDDEN"})
    edit_selected: BoolProperty(options={"HIDDEN"})
    review: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def description(cls, context, properties):
        if properties.kind == "CHAMFER":
            return "Set an equal-distance chamfer on the selected edges"
        if properties.kind != "FILLET":
            return "Offset selected faces along their normals. Hold Ctrl to snap" if properties.drag else "Set the face offset"
        if not properties.drag:
            return "Set the fillet profile, size and tension with a preview"
        if properties.edit_selected:
            return "Drag to resize the fillet. Reduce it to zero to restore the original edge"
        return "Drag outward for Fillet or inward for Chamfer. Esc cancels"

    def dragging_chamfer(self):
        return self.kind == "FILLET" and self.drag and not self.edit_selected and not self.target and self.distance < 0

    def arrow_offset(self):
        """How far (mm) the dragged Fillet / Chamfer arrow stands from its zero (see edge_offset)."""
        amount = self.drag_size()
        if self.edit_selected:
            return amount - self.applied_distance
        return self.side * abs(amount) if self.pull < 0 else amount

    def released_side(self):
        """The side of the edge the drag leaves the arrow on."""
        return self.side if self.pull < 0 else -1 if self.distance < 0 else 1

    def drag_label(self):
        if self.dragging_chamfer():
            return "Chamfer Edge"
        return "Resize Fillet" if self.edit_selected else FEATURES[self.kind][0]

    def settings(self, amount=None):
        distance = self.distance if amount is None else amount
        settings = {"kind": self.kind, FEATURES[self.kind][2]: self.element, "distance": distance}
        if self.kind == "PUSH_FACE":
            if self.face_set:
                settings["faces"] = json.loads(self.face_set)
            if not self.merge_flush:
                settings["merge_flush"] = False
        if self.kind in {"FILLET", "CHAMFER"}:
            if self.edge_set:
                settings["edges"] = json.loads(self.edge_set)
            if self.overdrive and (self.kind == "CHAMFER" or self.profile == "ROUND" or self.dragging_chamfer()):
                settings["overdrive"] = True
            if self.dragging_chamfer():
                return {**settings, "kind": "CHAMFER", "distance": abs(distance)}
        if self.kind == "FILLET":
            if self.profile != "ROUND":
                settings["profile"] = self.profile
                if self.profile == "VARIABLE":
                    settings["end_radius"] = self.end_radius
                    if self.joint_mode() and self.joint_data:
                        settings.update(json.loads(self.joint_data))
                if self.profile in TENSION_PROFILES:
                    settings["tension"] = self.tension
            elif getattr(self, "trim_intersections", False):
                settings["trim_intersections"] = True
        return settings

    def invoke(self, context, event):
        from . import cad_ui

        if self.drag and cad_interaction.body_double_click(context, event, event.shift):
            return bpy.ops.cad_workbench.select_topology("INVOKE_DEFAULT", extend=event.shift, body_click=True)
        if self.drag and self.kind == "FILLET" and (event.shift or event.alt):
            return bpy.ops.cad_workbench.select_topology("INVOKE_DEFAULT", extend=event.shift, loop=event.alt)
        if not self.properties.is_property_set("clamp_size"):
            self.clamp_size = context.scene.cad_workbench_fillet_options.clamp_size
        if not self.properties.is_property_set("overdrive"):
            self.overdrive = context.scene.cad_workbench_fillet_options.overdrive
        self.held_panel = None
        self.side, self.pull = 1, 1   # see take_over_review
        self.peers = ""
        if self.kind in {"FILLET", "CHAMFER"} and not self.target and not self.edit_selected:
            edge_group.lead_with_original(context)
        handoff = self.take_over_review(context) if self.drag else None
        if self.edit_selected:
            if selected_feature(context) != "EDIT_FILLET":
                return {"CANCELLED"}
            self.target = context.active_object.name
        elif self.drag:
            self.target = ""
        if self.target:
            obj = bpy.data.objects.get(self.target)
            if obj is None or FEATURE_KEY not in obj:
                return {"CANCELLED"}
            settings = settings_for(obj)
            self.kind = settings["kind"]
            self.element = settings[FEATURES[self.kind][2]]
            if not self.review:
                self.distance = settings["distance"]
            self.edge_set = json.dumps(settings["edges"]) if settings.get("edges") else ""
            self.face_set = json.dumps(settings["faces"]) if settings.get("faces") else ""
            if not self.properties.is_property_set("merge_flush"):
                self.merge_flush = settings.get("merge_flush", True)
            self.profile = settings.get("profile", "ROUND")
            self.tension = settings.get("tension", 0.5)
            self.end_radius = settings.get("end_radius", 2.0)
            self.joint_data = saved_joints(settings)
            self.vary = "JOINTS" if self.joint_data else "ENDS"
            self.trim_intersections = settings.get("trim_intersections", False)
            self.overdrive = settings.get("overdrive", False)
        else:
            selected_kind = "FILLET" if self.kind == "CHAMFER" else self.kind
            if selected_feature(context) != selected_kind:
                self.report({"INFO"}, "Select an edge shared by two faces or a movable face of a solid.")
                return {"CANCELLED"}
            self.source = context.active_object.name
            selection = context.window_manager.cad_workbench_selection
            self.element = selection.index
            self.edge_set = json.dumps(selection.edge_indices) if len(selection.edge_indices) > 1 else ""
            self.face_set = json.dumps(selection.face_indices) if len(selection.face_indices) > 1 else ""
            if self.kind in {"FILLET", "CHAMFER"}:
                self.peers = edge_group.dump(edge_group.picked_peers(context, context.active_object))
            if not self.single_edges():
                self.profile = "ROUND"   # any set of edges starts Round; the panel offers the other profiles
            elif self.kind in {"FILLET", "CHAMFER"}:
                options = context.scene.cad_workbench_fillet_options
                if not self.properties.is_property_set("profile"):
                    self.profile = options.profile
                    for body in (context.active_object, *self.peer_bodies()):
                        self.profile = default_fillet_profile(body, self.profile)
                if not self.properties.is_property_set("tension"):
                    self.tension = options.tension
                if not self.properties.is_property_set("end_radius"):
                    self.end_radius = options.end_radius
        label = "Resize Fillet" if self.edit_selected else FEATURES[self.kind][0]
        if not self.drag:
            if operation_preview.available(context):
                self.dialog_object = obj if self.target else context.active_object
                self.dialog_source = self.dialog_object.cad_workbench_operand_a if self.target else self.dialog_object
                self.dialog_snapshot, self.dialog_result, self.dialog_error, self.arrow_side = _review_previews.get(
                    context.area.as_pointer(), (None, None, "", 0),
                ) if self.review else (None, None, "", 0)
                self.dialog_preview = operation_preview.OperationPreview(
                    context, replace=(self.dialog_object,), 
                    matrix=step_frame(obj) if self.target else self.dialog_object.matrix_world,
                    peers=self.peer_bodies(),
                )
                request = self.dialog_request(context)
                if self.dialog_result is not None:
                    self.dialog_preview.request = self.dialog_preview.completed = request
                    self.dialog_preview.result, self.dialog_preview.error = self.dialog_result, self.dialog_error
                    self.dialog_preview.show(self.dialog_result)
                else:
                    self.check(context)
            return (viewport_dialog.start(self, context, label)
                    or context.window_manager.invoke_props_dialog(self, title=label))

        point, axis = handle_pose(context, "EDIT_FILLET" if self.edit_selected else self.kind)
        if self.kind == "PUSH_FACE":
            face_point, _ = handle_pose(context, self.kind, follow=False)
        scale = millimeters_per_unit(context.scene)
        if self.kind == "FILLET":
            from . import cad_move

            # The arrow keeps under the pointer. An axis that points towards the camera is short on screen: there
            # the size changes at most about three times faster, and straight up when the axis is almost a dot.
            pixels, step = cad_move.body_axis_projection(context.region, context.region_data, point, axis.normalized())
            if pixels is None:
                self.release_panel(context)
                return {"CANCELLED"}
            direction = pixels.normalized() if pixels.length >= 0.1 else Vector((0, 1))
            self.screen_to_mm = direction * (step * scale / max(0.35, pixels.length))
        else:
            start = location_3d_to_region_2d(context.region, context.region_data, point)
            end = location_3d_to_region_2d(context.region, context.region_data, point + axis / scale)
            delta = end - start if end is not None and start is not None else Vector((0, 0))
            if delta.length_squared < 1e-6:
                self.release_panel(context)
                return {"CANCELLED"}
            self.screen_to_mm = delta / delta.length_squared
        self.mouse_start = Vector((event.mouse_x, event.mouse_y))
        self.applied_distance = self.distance   # for a finished fillet: the size its arrow's zero stands for
        self.start_distance = handoff if handoff is not None else self.distance if self.edit_selected else 0.0
        self.distance = self.start_distance
        self.typed = ""
        self.preview_amount = None
        self.preview_result = None
        self.last_attempt = self.start_distance
        self.preview_error = ""
        self.preview_status = None
        self.clamp_limits = {}
        self.clamp_asked = {}   # sign -> (the last size that was clamped, how many were)
        self.last_valid_sizes = {}
        self.job = None
        self.job_amount = None
        self.preview_source = context.active_object
        self.preview_peers = self.peer_bodies()
        self.model_source = self.preview_source.cad_workbench_operand_a if self.edit_selected else self.preview_source
        if self.model_source is None or BREP_KEY not in self.model_source:
            self.release_panel(context)
            return {"CANCELLED"}
        self.source_brep = self.model_source[BREP_KEY]
        self.snap_origin = self.snap_axis = None
        self.snap_pointer = None
        if self.kind == "PUSH_FACE" and viewport.geometry(context, self.model_source).types[self.element - 1] == "Plane":
            from . import snapping

            selection = context.window_manager.cad_workbench_selection
            self.snap_axis, self.snap_unit = snapping.face_snap_axis(
                self.model_source.matrix_world, Vector(selection.axis), scale,
            )
            self.snap_origin = face_point   # snapped sizes are measured from the face before the push
        self.awaiting_confirmation = False
        self.review_drag = False
        # Previews while dragging are meshed coarser; the released size gets the scene's mesh (refine_preview).
        self.drag_mesh = drag_resolution(context)
        interval = 1 / 60
        self.timer = context.window_manager.event_timer_add(interval, window=context.window)
        cad_ui.set_active_tool(context, label)
        context.area.header_text_set(f"{label}   {self.distance:.3f} mm")
        if self.held_panel is not None:
            # The settings panel stays on screen during the drag; only its preview gives way to the drag's.
            self.held_panel.operator.dialog_preview.queue(None)
        global _arrow_drag
        _arrow_drag = self
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def take_over_review(self, context):
        """A drag on the arrow while this body's settings panel is still open: go on from its size and options.
        The panel stays on screen (held) and takes the released size back; one it cannot take is closed.
        Returns the size the drag starts from, or None when no such panel is open."""
        target = context.active_object.name if self.edit_selected and context.active_object else ""
        for panel in list(viewport_dialog._open_panels):
            old = panel.operator
            try:
                if (panel.area != context.area or not isinstance(old, CADWORKBENCH_OT_direct_feature)
                        or old.drag or getattr(old, "dialog_object", None) != context.active_object):
                    continue
            except ReferenceError:
                continue
            if self.kind != "FILLET" and old.kind != self.kind:
                continue
            if old.target != target:
                # That panel edits something else: the drag starts from this arrow's own size.
                old.superseded = True
                panel.cancel(context)
                continue
            start = -old.distance if old.kind == "CHAMFER" and self.kind == "FILLET" else old.distance
            if self.kind == "FILLET" and not target:
                # The arrow stands at the panel's size, and pulling it further from the edge always means larger.
                # On its usual side (Fillet outward, Chamfer inward) a pull past the edge turns one into the other;
                # on the other side the size stops at zero.
                self.side = arrow_side(context, old)
                self.pull = 1 if self.side == (-1 if old.kind == "CHAMFER" else 1) else -1
            if self.kind == "FILLET" and old.kind == "FILLET":
                self.profile, self.tension, self.end_radius = old.profile, old.tension, old.end_radius
                self.vary, self.joint_data = old.vary, old.joint_data
            self.clamp_size, self.overdrive = old.clamp_size, old.overdrive
            if getattr(old, "dialog_preview", None) is not None:
                self.held_panel, self.held_distance = panel, old.distance
            else:
                old.superseded = True
                panel.cancel(context)
            return start
        return None

    def release_panel(self, context):
        """Give the held settings panel back its own preview after a cancelled drag."""
        panel, self.held_panel = getattr(self, "held_panel", None), None
        if panel is None:
            return
        try:
            if panel in viewport_dialog._open_panels:
                panel.operator.distance = self.held_distance
                panel.operator.check(context)
                from . import cad_ui

                cad_ui.set_active_tool(context, panel.title)
                panel.area.tag_redraw()
        except ReferenceError:
            pass

    def hand_back(self, context):
        """The drag ends in the settings panel that stayed open: it takes the released size and its preview."""
        panel = self.held_panel
        old = panel.operator
        settings, side = self.settings(), self.released_side()
        if settings["kind"] != old.kind and not old.can_switch_shape():
            return None
        result = self.preview_result if self.preview_amount == self.distance else None
        if result is not None:
            settings = chamfers.applied_size(settings, result)
        error = self.preview_error if self.last_attempt == self.distance else ""
        self.finish_drag(context)
        self.held_panel = None
        old.arrow_side = side
        old.kind = settings["kind"]
        old.distance = settings["distance"]
        old.dialog_snapshot = settings, self.source_brep
        old.dialog_result, old.dialog_error = result, error
        preview = old.dialog_preview
        old.peers = self.peers
        preview.set_peers(old.peer_bodies())
        request = old.dialog_request(context)
        if result is not None:
            preview.request = preview.completed = request
            preview.result, preview.error = result, error
            preview.show(result)
        else:
            preview.queue(request)
            preview.error = error
        old.check(context)
        from . import cad_ui

        cad_ui.set_active_tool(context, panel.title)
        panel.area.tag_redraw()
        return {"CANCELLED"}

    def peer_bodies(self):
        return [obj for obj, _ in edge_group.load(self.peers)]

    def joint_mode(self):
        """Whether the radii are set joint by joint: on one body, its chain of edges has the joints."""
        return self.kind == "FILLET" and self.profile == "VARIABLE" and self.vary == "JOINTS" and not self.peers

    def sync_joints(self, context):
        """Find the joints of the edges the open panel works on, and match its fields with `joint_data`. The common
        size in `distance` scales all radii; a field changes its own only."""
        if not self.joint_mode():
            return
        source = self.dialog_source
        place = source.get(BREP_KEY), self.element, self.edge_set
        if place != getattr(self, "joint_place", None):
            request = {"action": "FILLET_JOINTS", "brep": place[0], "edge": self.element}
            if self.edge_set:
                request["edges"] = json.loads(self.edge_set)
            saved = json.loads(self.joint_data) if self.joint_data else {}
            found = run_engine(context, {**request, **saved})
            points = [[round(value, 3) for value in point] for point in found["joints"]]
            shares, known = found["joint_shares"], getattr(self, "joint_points", None)
            if known is not None and sorted(known) != sorted(points):
                shares = [1.0] * len(points)   # other edges were picked: the old radii say nothing about them
            self.joint_place, self.joint_shares, self.joint_points = place, shares, points
            self.joints.clear()
            for _ in points:
                self.joints.add()
            self.joint_shown = None
        if self.joint_shown is not None and self.distance == self.joint_size:
            for index, joint in enumerate(self.joints):
                if joint.radius != self.joint_shown[index]:
                    self.joint_shares[index] = joint.radius / self.distance
        self.show_joint_radii()
        self.joint_data = json.dumps({"joint_shares": self.joint_shares, "joint_points": self.joint_points})

    def show_joint_radii(self):
        """The fields at the common size the panel has now."""
        if not self.joint_mode() or len(self.joints) != len(getattr(self, "joint_shares", ())) or self.distance <= 0:
            return
        for joint, share in zip(self.joints, self.joint_shares):
            joint.radius = share * self.distance
        self.joint_size, self.joint_shown = self.distance, [joint.radius for joint in self.joints]

    def viewport_badges(self, context):
        """The radii at the joints, dragged or typed in the viewport."""
        body = getattr(self, "dialog_object", None)
        if self.drag or not self.joint_mode() or body is None or body.hide_get():
            return []
        points = getattr(self, "joint_points", ())
        if len(points) != len(self.joints):
            return []
        matrix, scale = step_frame(body) if self.target else body.matrix_world, millimeters_per_unit(context.scene)
        return [(matrix @ (Vector(point) / scale), str(number), (joint, "radius"), None, None, (joint, "radius"))
                for number, (point, joint) in enumerate(zip(points, self.joints), 1)]

    def single_edges(self):
        return not self.edge_set and all(len(edges) == 1 for _, edges in edge_group.load(self.peers))

    def show_drag(self, context, result=None, original=None):
        """Preview a drag's result on the dragged body and its peers; without one, the bodies as they are."""
        scale = millimeters_per_unit(context.scene)
        if self.edit_selected and ORIGIN_KEY in self.preview_source:
            # Results come in the source's space, the edited step is drawn from its own origin.
            if result is None and original is not None:
                result = run_engine(context, viewport.preview_request(self.model_source))
            if result is not None:
                result = shifted_mesh(result, self.preview_source[ORIGIN_KEY])
        viewport.feature_preview(self.preview_source, viewport.Geometry(result, scale) if result else original)
        edge_group.show_peers(self.preview_peers, result, scale)

    def can_switch_shape(self):
        # A new edge feature can turn into the other kind; a History step keeps its kind.
        return self.kind in {"FILLET", "CHAMFER"} and not self.target and not self.drag

    def draw(self, context):
        size_label = FEATURES[self.kind][1]
        if self.kind == "PUSH_FACE" and self.face_set:
            viewport_dialog.note(self.layout, f"{len(json.loads(self.face_set))} faces selected", icon="FACESEL")
        if self.kind in {"FILLET", "CHAMFER"}:
            viewport_dialog.note(self.layout, edge_group.caption(self.edge_set, self.peers), icon="EDGESEL")
        if self.can_switch_shape():
            shape = self.layout.row(align=True)
            shape.prop_enum(self, "kind", "FILLET", text="Fillet")
            shape.prop_enum(self, "kind", "CHAMFER", text="Chamfer")
        if self.kind == "FILLET":
            self.layout.prop(self, "profile")
            if self.profile in TENSION_PROFILES:
                size_label = "Setback (mm)"
            elif self.profile == "CHORDAL":
                size_label = "Chord Width (mm)"
            elif self.profile == "VARIABLE":
                size_label = "All Radii (mm)" if self.joint_mode() else "Start Radius (mm)"
                if not self.peers:
                    self.layout.row(align=True).prop(self, "vary", expand=True)
        self.layout.prop(self, "distance", text=size_label)
        if self.kind == "PUSH_FACE":
            self.layout.prop(self, "merge_flush")
        if self.kind == "FILLET" and self.profile in TENSION_PROFILES:
            self.layout.prop(self, "tension", slider=True)
        if self.kind == "FILLET" and self.profile == "VARIABLE" and not self.joint_mode():
            self.layout.prop(self, "end_radius")
        elif self.joint_mode():
            if len(self.joints) > MAX_JOINT_FIELDS:
                viewport_dialog.note(self.layout, "Drag the numbers at the joints", icon="INFO")
            else:
                for index, joint in enumerate(self.joints):
                    if index % 2 == 0:
                        row = self.layout.row(align=True)
                    row.prop(joint, "radius", text=str(index + 1))
        preview = getattr(self, "dialog_preview", None)
        if (self.kind == "PUSH_FACE" and preview is not None
                and preview.request == preview.completed and preview.result is not None
                and "aligned_distance" in preview.result):
            self.layout.label(text=f"Merged at {preview.result['aligned_distance']:.3f} mm", icon="INFO")
        if self.kind in {"FILLET", "CHAMFER"}:
            self.layout.prop(self, "clamp_size")
            if self.kind == "CHAMFER" or self.profile == "ROUND":
                self.layout.prop(self, "overdrive")
            chamfers.draw_size_limit(self.layout, preview)
        if error := (preview.error if preview is not None else getattr(self, "dialog_error", "")):
            message = self.layout.row()
            message.alert = True
            message.label(text=error, icon="ERROR")

    def dialog_request(self, context):
        source = self.dialog_source
        if source is None or self.dialog_object.hide_get():
            return None
        if self.kind == "FILLET" and self.distance == 0 and self.target:
            return viewport.preview_request(source)
        if self.distance > 0 or (self.kind == "PUSH_FACE" and self.distance < 0):
            return self.feature_request(context, source, self.settings())
        return None

    def feature_request(self, context, source, settings, seed=0.0):
        request = modeling_request(context, source, settings)
        request = chamfers.clamp_request(request, self.clamp_size and settings["kind"] in {"FILLET", "CHAMFER"}, seed)
        return edge_group.grouped(request, source, [
            (obj, modeling_request(context, obj, edge_group.settings_on(settings, edges)))
            for obj, edges in edge_group.load(self.peers)])

    def check(self, context):
        if (panel := getattr(self, "viewport_panel", None)) is not None and self.kind in {"FILLET", "CHAMFER"}:
            panel.title = "Resize Fillet" if self.edit_selected else FEATURES[self.kind][0]
        if preview := getattr(self, "dialog_preview", None):
            try:
                self.sync_joints(context)
                preview.queue_quick(context, self.dialog_request(context))
            except ERRORS as error:
                preview.queue(None)
                preview.error = str(error)
        return True

    def clear_dialog_preview(self, context):
        if preview := getattr(self, "dialog_preview", None):
            preview.close()

    def drag_size(self):
        sign = -1 if self.distance < 0 else 1
        if self.clamp_size and sign in self.clamp_limits:
            asked, times = self.clamp_asked[sign]
            # One failed size is not the limit yet (Open CASCADE can fail at 1.8 mm and build 1.85): the engine tries
            # the next larger ones too (CLAMP_CHECKS there).
            if times > 2 or abs(self.distance) <= asked * 1.01:
                return sign * min(abs(self.distance), self.clamp_limits[sign]["applied_distance"])
        return self.distance

    def update_preview(self, context, *, queue=True):
        from . import cad_ui

        refreshed = False
        if self.job is not None and self.job.ready():
            self.job_seconds = time.monotonic() - self.job.started
            try:
                result = self.job.result()
                applied = result.get("applied_distance")
                self.preview_amount = math.copysign(applied, self.job_amount) if applied is not None else self.job_amount
                self.preview_result = result
                if applied is not None:
                    sign = -1 if self.job_amount < 0 else 1
                    self.last_valid_sizes[sign] = applied
                    if result.get("clamped"):
                        self.clamp_limits[sign] = result
                        self.clamp_asked[sign] = abs(self.job_amount), self.clamp_asked.get(sign, (0, 0))[1] + 1
                        self.last_attempt = self.preview_amount
                    elif sign in self.clamp_limits and applied > self.clamp_limits[sign]["applied_distance"]:
                        del self.clamp_limits[sign], self.clamp_asked[sign]
                # A result for an older size of the same sign is shown while the next one is computed: Push
                # Face used to wait for a result of the exact current size, so a moving drag showed nothing new.
                show_result = abs(self.distance) >= 0.001 and self.distance * self.job_amount > 0
                if show_result:
                    self.show_drag(context, result)
                self.preview_error = result.get("group_error", "")
            except ERRORS as error:
                self.preview_error = str(error)
                self.preview_result = self.preview_amount = None
                self.show_drag(context)
            refreshed = True
            self.job = None
        amount = self.drag_size()
        if abs(amount) < 0.001:
            if self.last_attempt is not None or refreshed or self.preview_status is None:
                original = viewport.geometry(context, self.model_source) if self.edit_selected else None
                self.show_drag(context, original=original)
                refreshed = True
            self.preview_result = self.preview_amount = self.last_attempt = None
            self.preview_error = ""
        elif queue and self.job is None and amount != self.last_attempt:
            try:
                sign = -1 if amount < 0 else 1
                if amount != self.distance:
                    self.preview_amount = self.last_attempt = amount
                    self.preview_result = self.clamp_limits[sign]
                    self.show_drag(context, self.preview_result)
                    self.preview_error = self.preview_result.get("group_error", "")
                    refreshed = True
                else:
                    seed = self.last_valid_sizes.get(sign, 0.0)
                    request = self.feature_request(context, self.model_source, self.settings(amount), seed)
                    self.job = start_engine_request(context, {**request, "draft_mesh": True},
                                                    resolution=self.drag_mesh)
                    if self.job is not None:
                        self.job_amount = self.last_attempt = amount
                        self.preview_error = ""
            except ERRORS as error:
                self.last_attempt, self.preview_error = amount, str(error)
        if (panel := getattr(self, "held_panel", None)) is not None:
            kind, shown = ("CHAMFER", abs(amount)) if self.dragging_chamfer() else (self.kind, amount)
            try:
                if panel.operator.kind == kind and panel.operator.distance != shown:
                    panel.operator.distance = shown   # the held panel shows the dragged size
                    panel.operator.show_joint_radii()
                    panel.area.tag_redraw()
            except ReferenceError:
                self.held_panel = None
        label = self.drag_label()
        detail = self.preview_error or ("Size limit" if amount != self.distance else "")
        status = f"{label}   {abs(amount):.3f} mm" if self.dragging_chamfer() else f"{label}   {amount:.3f} mm"
        if detail:
            status += f"   {detail}"
        if status != self.preview_status:
            self.preview_status = status
            cad_ui.set_active_tool(context, label)
            context.area.header_text_set(status)
        elif refreshed:
            context.area.tag_redraw()

    def measure_drag(self, context, event, *, exact=False):
        from . import snapping

        event = snapping.fine_event(self, event, self.mouse_start)
        mouse = Vector((event.mouse_x, event.mouse_y))
        delta = (mouse - self.mouse_start).dot(self.screen_to_mm)
        if self.pull < 0:
            size = max(0.001, abs(self.start_distance) + self.side * round(delta, 2))
            self.distance = math.copysign(size, self.start_distance)
        else:
            self.distance = self.start_distance + round(delta, 2)
        if self.kind == "FILLET" and snapping.modes(context, event) & snapping.GRID_MODES:
            self.distance = snapping.step_value(context, self.distance)
        if self.snap_origin is not None:
            if not exact:
                self.snap_pointer = snapping.pointer_event(event)
            self.distance = snapping.face_offset(context, event, self.snap_origin, self.snap_axis,
                                                 self.snap_unit, self.distance, exact=exact)

    def confirm_drag(self, context):
        if self.job is not None and not self.job.ready():
            elapsed = time.monotonic() - self.job.started
            if (self.job_amount != self.drag_size()
                    and elapsed < getattr(self, "job_seconds", 0.0) - ENGINE_RESTART_SECONDS):
                # The running preview is for an older size (a slow fillet on many edges) and would take
                # longer to finish than restarting the engine for the released size.
                self.job.cancel()
                self.job = None
        if self.job is not None and not self.job.ready():
            if time.monotonic() - self.job.started < 30:
                self.awaiting_confirmation = True
                return {"RUNNING_MODAL"}
            self.job.worker.close()
            self.job = None
        self.awaiting_confirmation = False
        if self.job is not None:
            self.update_preview(context, queue=False)
        if self.clamp_size and self.kind in {"FILLET", "CHAMFER"}:
            amount = self.drag_size()
            if abs(amount) >= 0.001 and amount != self.last_attempt:
                self.update_preview(context)
                if self.job is not None:
                    self.awaiting_confirmation = True
                    return {"RUNNING_MODAL"}
            self.distance = amount
            if self.preview_amount == amount:
                self.preview_amount = self.last_attempt = self.distance
        if not self.edit_selected and abs(self.distance) < 0.001:
            self.finish_drag(context)
            self.release_panel(context)
            return {"CANCELLED"}
        self.refine_preview(context)
        if self.review_drag:
            if self.held_panel is not None:
                if (handed := self.hand_back(context)) is not None:
                    return handed
                panel, self.held_panel = self.held_panel, None
                panel.operator.superseded = True
                panel.cancel(context)
            return self.open_review(context)
        try:
            if self.preview_error and self.last_attempt == self.distance:
                raise ValueError(self.preview_error)
            outcome = self.apply_feature(context)
        except ERRORS as error:
            self.preview_error = str(error)
            self.last_attempt = self.distance
            self.show_drag(context)
            context.area.header_text_set(f"{self.preview_error}  ·  Move or type a new size, Enter to apply")
            context.area.tag_redraw()
            self.report({"WARNING"}, self.preview_error)
            return {"RUNNING_MODAL"}
        self.finish_drag(context)
        if (panel := self.held_panel) is not None:
            # Enter applied the dragged size: the panel it was taken from has nothing left to apply.
            self.held_panel = None
            panel.operator.superseded = True
            panel.cancel(context)
        return outcome

    def refine_preview(self, context):
        """Mesh the released size's coarse drag result at the scene's Preview Quality (a PREVIEW of its B-rep,
        not a new build)."""
        result = self.preview_result
        if result is None or self.preview_amount != self.distance or "triangles" not in result:
            return   # drag meshes are coarser and skip relax_faces, even at Low
        try:
            request = {"action": "PREVIEW", "adaptive": self.kind in {"FILLET", "CHAMFER"}}
            if not result.get("peers"):
                self.preview_result = {**result, **run_engine(context, {**request, "brep": result["brep"]})}
            else:
                # Bodies that came out the same (an array's copies made real) are meshed once.
                breps = list(dict.fromkeys(item["brep"] for item in (result, *result["peers"]) if "brep" in item))
                meshes = dict(zip(breps, run_engine_many(context, [{**request, "brep": brep} for brep in breps])))

                def refined(item):
                    fine = meshes.get(item.get("brep"))
                    return {**item, **fine} if isinstance(fine, dict) else item

                self.preview_result = {**refined(result), "peers": list(map(refined, result["peers"]))}
        except ERRORS:
            return   # keep the coarse mesh; the B-rep is the same
        self.show_drag(context, self.preview_result)

    def open_review(self, context):
        settings = self.settings()
        result = self.preview_result if self.preview_amount == self.distance else None
        if result is not None:
            settings = chamfers.applied_size(settings, result)
        error = self.preview_error if self.last_attempt == self.distance else ""
        key = context.area.as_pointer()
        self.finish_drag(context)
        _review_previews[key] = (settings, self.source_brep), result, error, self.released_side()
        try:
            bpy.ops.cad_workbench.direct_feature(
                "INVOKE_DEFAULT", review=True, kind=settings["kind"], target=self.target,
                distance=settings["distance"], face_set=self.face_set, merge_flush=self.merge_flush,
                profile=self.profile, tension=self.tension,
                end_radius=settings.get("end_radius", self.end_radius), clamp_size=self.clamp_size,
                vary=self.vary, joint_data=self.joint_data,
                overdrive=self.overdrive,
            )
        finally:
            _review_previews.pop(key, None)
        return {"CANCELLED"}

    def finish_drag(self, context):
        from . import cad_ui, snapping

        global _arrow_drag
        if _arrow_drag is self:
            _arrow_drag = None
        snapping.show_axis_cue(context)
        if self.timer is not None:
            context.window_manager.event_timer_remove(self.timer)
            self.timer = None
        if self.job is not None:
            self.job.abandoned = True
            self.job = None
        edge_group.show_peers(self.preview_peers)
        try:
            viewport.feature_preview(self.preview_source)
        except ReferenceError:
            pass
        if context.area is not None:
            context.area.header_text_set(None)
            cad_ui.set_active_tool(context)

    def cancel(self, context):
        self.clear_dialog_preview(context)
        if self.drag and getattr(self, "timer", None) is not None:
            self.finish_drag(context)

    def modal(self, context, event):
        if getattr(self, "superseded", False):
            return {"CANCELLED"}   # its panel was handed to an arrow drag (take_over_review)
        if (panel_result := viewport_dialog.forward(self, context, event)) is not None:
            return panel_result
        if not cad_interaction.in_workspace(context) or event.type in {"ESC", "RIGHTMOUSE"}:
            self.finish_drag(context)
            self.release_panel(context)
            return {"CANCELLED"}
        if (event.type == "LEFTMOUSE" and event.value == "RELEASE") or (
            event.type in {"RET", "NUMPAD_ENTER"} and event.value == "PRESS"
        ):
            self.review_drag = event.type == "LEFTMOUSE"
            if self.kind == "FILLET":
                if event.type == "LEFTMOUSE" and not self.typed:
                    self.measure_drag(context, event)
                    if self.edit_selected:
                        self.distance = max(0.0, self.distance)
                return self.confirm_drag(context)
            pointer = event if event.type == "LEFTMOUSE" else self.snap_pointer
            if not self.typed and pointer is not None:
                self.measure_drag(context, pointer, exact=True)
            return self.confirm_drag(context)
        if event.type == "TIMER":
            if self.awaiting_confirmation:
                return self.confirm_drag(context)
            self.update_preview(context)
            return {"RUNNING_MODAL"}
        if self.awaiting_confirmation:
            return {"RUNNING_MODAL"}
        if not self.typed and (event.type == "MOUSEMOVE" or (
                self.snap_origin is not None and event.type in {"LEFT_ALT", "RIGHT_ALT", "LEFT_CTRL", "RIGHT_CTRL"})):
            self.measure_drag(context, event)
        elif event.value == "PRESS" and event.type == "BACK_SPACE":
            self.typed = self.typed[:-1]
        elif event.value == "PRESS" and event.unicode and event.unicode in "0123456789.,+-":
            self.typed += event.unicode.replace(",", ".")
        if self.typed:
            from . import snapping

            snapping.show_axis_cue(context)
            try:
                typed = float(self.typed)
                if math.isfinite(typed) and abs(typed) < 1e9:
                    # A typed size on a chamfer drag is the chamfer's distance.
                    self.distance = -abs(typed) if self.start_distance < 0 and typed and self.kind == "FILLET" else typed
            except ValueError:
                pass
        if self.kind == "FILLET" and self.edit_selected and self.distance < 0.001:
            self.distance = 0
        return {"RUNNING_MODAL"}

    def execute(self, context):
        try:
            if preview := getattr(self, "dialog_preview", None):
                request = self.dialog_request(context)
                self.dialog_result = preview.take(request, wait=True) if request and request["action"] != "PREVIEW" else None
                self.dialog_snapshot = self.settings(), self.dialog_source.get(BREP_KEY)
            return self.apply_feature(context)
        except ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        finally:
            self.clear_dialog_preview(context)

    def apply_feature(self, context):
        obj = bpy.data.objects.get(self.target) if self.target else None
        if self.target and (obj is None or FEATURE_KEY not in obj):
            return {"CANCELLED"}
        if obj is not None and self.kind == "PUSH_FACE":
            previous = settings_for(obj)
            if not self.properties.is_property_set("face_set") and previous.get("faces"):
                self.face_set = json.dumps(previous["faces"])
            if not self.properties.is_property_set("merge_flush"):
                self.merge_flush = previous.get("merge_flush", True)
        if obj is not None and self.kind == "FILLET":
            previous = settings_for(obj)
            self.trim_intersections = previous.get("trim_intersections", False)
            if not self.properties.is_property_set("overdrive"):
                self.overdrive = previous.get("overdrive", False)   # History edits pass only the size
            if not self.properties.is_property_set("profile"):
                self.profile = previous.get("profile", "ROUND")
            if not self.properties.is_property_set("tension"):
                self.tension = previous.get("tension", 0.5)
            if not self.properties.is_property_set("end_radius"):
                self.end_radius = previous.get("end_radius", 2.0)
            if not self.properties.is_property_set("joint_data"):
                self.joint_data = saved_joints(previous)
            if not self.properties.is_property_set("vary"):
                self.vary = "JOINTS" if self.joint_data else "ENDS"
            if not self.properties.is_property_set("edge_set") and previous.get("edges"):
                self.edge_set = json.dumps(previous["edges"])
        source = obj.cad_workbench_operand_a if obj is not None else bpy.data.objects.get(self.source or "")
        if source is None and not self.source and not self.target:
            source = context.active_object
        if self.kind == "FILLET" and self.distance == 0 and obj is None:
            return {"CANCELLED"}
        settings = self.settings()
        if (source and getattr(self, "dialog_snapshot", None) == (settings, source.get(BREP_KEY))
                and self.dialog_result is not None):
            result = self.dialog_result
        elif (getattr(self, "preview_amount", None) == self.distance and self.preview_result is not None
                and source and source.get(BREP_KEY) == self.source_brep):
            result = self.preview_result
        elif self.peers and obj is None:
            result = run_engine(context, self.feature_request(context, source, settings))
        else:
            result = build_feature(context, source, settings,
                                   clamp_size=self.clamp_size and settings["kind"] in {"FILLET", "CHAMFER"})
        edge_group.require(result)
        settings = chamfers.applied_size(settings, result)
        if "aligned_distance" in result:
            settings["distance"] = result["aligned_distance"]
        if obj is None:
            made = [add_feature(context, peer, edge_group.settings_on(settings, edges), answer)
                    for (peer, edges), answer in zip(edge_group.load(self.peers), result.get("peers", ()), strict=True)]
            add_feature(context, source, settings, result)   # last: it stays the active body
            edge_group.select_results(context, made)
        else:
            rebuild_history(context, {obj: result})
            obj[FEATURE_KEY] = json.dumps(settings)
        if settings["kind"] in {"FILLET", "CHAMFER"}:
            context.scene.cad_workbench_fillet_options.clamp_size = self.clamp_size
            context.scene.cad_workbench_fillet_options.overdrive = self.overdrive
        cad_interaction.clear_selection(context)
        return {"FINISHED"}


class CADWORKBENCH_GGT_direct_feature(bpy.types.GizmoGroup):
    bl_idname = "CADWORKBENCH_GGT_direct_feature"
    bl_label = "CAD Direct Modeling"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_options = {"3D", "PERSISTENT"}

    @classmethod
    def poll(cls, context):
        from . import cad_ui, move_topology

        return (cad_interaction.in_workspace(context) and not cad_ui.menu_is_open(context)
                and cad_ui.active_tool_label(context) not in {
                    "Extrude Face", "Split Face", "Edit Surface", "Move Vertex", "Offset Curve",
                    "Move Edges / Vertices", "Move Cutout",
                }
                and move_topology.cutout_pin(context) is None
                and selected_feature(context) is not None)

    def setup(self, context):
        self.arrow = self.gizmos.new("GIZMO_GT_arrow_3d")
        self.properties = self.arrow.target_set_operator(CADWORKBENCH_OT_direct_feature.bl_idname)
        self.properties.drag = True
        self.arrow.alpha = self.arrow.alpha_highlight = 1
        self.arrow.line_width = 2.0
        self.arrow.scale_basis = 0.85
        self.arrow.use_draw_modal = True
        direct.pin_arrow(self.arrow)

    def draw_prepare(self, context):
        from . import move_topology

        kind = selected_feature(context)
        self.arrow.hide = kind is None
        if kind is None:
            return
        fillet = kind in {"FILLET", "EDIT_FILLET"}
        self.properties.kind = "FILLET" if fillet else kind
        self.properties.edit_selected = kind == "EDIT_FILLET"
        if kind == "FILLET":
            options = context.scene.cad_workbench_fillet_options
            self.properties.profile = "ROUND" if edge_group.several_edges(context) else default_fillet_profile(context.active_object, options.profile)
            self.properties.tension = options.tension
            self.properties.end_radius = options.end_radius
        self.arrow.color = (0.94, 0.58, 0.21) if fillet else direct.FACE_HANDLE_COLOR
        self.arrow.color_highlight = (1.0, 0.88, 0.6) if fillet else direct.FACE_HANDLE_HIGHLIGHT
        self.arrow.line_width = 2.0 if fillet else 3.0
        point, axis = handle_pose(context, kind)
        matrix = axis.normalized().to_track_quat("Z", "Y").to_matrix().to_4x4()
        matrix.translation = point
        self.arrow.matrix_basis = matrix
        # Short beside the move arrows of a cutout, which stand in the middle of its rim.
        self.arrow.scale_basis = 0.5 if kind == "PUSH_FACE" and move_topology.cutout_rim(context) else 0.85


CLASSES = (CADWORKBENCH_PG_joint_radius, CADWORKBENCH_PG_fillet_options, CADWORKBENCH_OT_direct_feature, CADWORKBENCH_GGT_direct_feature)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.cad_workbench_fillet_options = PointerProperty(type=CADWORKBENCH_PG_fillet_options)


def unregister():
    del bpy.types.Scene.cad_workbench_fillet_options
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
