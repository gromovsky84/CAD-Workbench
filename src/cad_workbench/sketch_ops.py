# SPDX-License-Identifier: GPL-3.0-or-later
"""Open CASCADE trim, planar regions and extrusion from a selected region."""

import json
import math

import bpy
from bpy.props import BoolProperty, CollectionProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from mathutils import Vector

from . import (
    BREP_KEY, HISTORY_HIDDEN_KEY, SURFACE_KEY, apply_solid, creation_collection, hide_history_source,
    millimeters_per_unit, placement, rebuild_history, run_engine, show_history_source,
    start_engine_request, viewport,
)
from . import curves
from . import viewport_dialog


def relative_profile(context, obj, reference, overrides=None):
    if obj.parent == reference:
        return transformed_profile(context, obj, obj.matrix_parent_inverse @ obj.matrix_basis, overrides)
    if obj.parent is not None and obj.parent == reference.parent:
        obj_local = obj.matrix_parent_inverse @ obj.matrix_basis
        reference_local = reference.matrix_parent_inverse @ reference.matrix_basis
        return transformed_profile(context, obj, reference_local.inverted_safe() @ obj_local, overrides)
    return profile_in_plane(context, obj, placement(reference), overrides)


def flat_profile(item, level=0.02):
    """Snap a profile placed on its sketch plane up to float rounding (`level`, mm) exactly onto it (z = 0). A curve
    on a tilted face plane is stored a few nanometres off the plane, and OCCT rejects a face whose edges miss it."""
    m = item["matrix"]
    if max(abs(m[2][0]), abs(m[2][1]), abs(m[0][2]), abs(m[1][2])) > 1e-5 or abs(m[2][3]) > level:
        return item
    a, c, b, d = m[0][0], m[1][0], m[0][1], m[1][1]
    sx, sy = math.hypot(a, c), math.hypot(b, d)
    if sx < 1e-12 or sy < 1e-12:
        return item
    angle = math.atan2(c, a)
    flip = -1 if a * d - b * c < 0 else 1
    cos, sin = math.cos(angle), math.sin(angle)
    m = [[cos * sx, -sin * sy * flip, 0.0, m[0][3]],
         [sin * sx, cos * sy * flip, 0.0, m[1][3]],
         [0.0, 0.0, m[2][2] / abs(m[2][2]) if abs(m[2][2]) > 1e-12 else 1.0, 0.0]]
    return {**item, "matrix": m}


def regions_request(context, sources, reference, overrides=None, *, allow_empty=False):
    """The engine request for the areas the curves enclose in the plane of `reference`."""
    # Placements are float32: far from the scene's origin, curves drawn end to end miss each other, and the plane, by
    # a few steps of their largest coordinate.
    coordinates = [abs(value) for obj in (reference, *sources) for value in placement(obj).translation]
    far = max(coordinates) * millimeters_per_unit(context.scene)
    return {
        "action": "REGIONS", "allow_empty": allow_empty, "rounding": 1e-6 * far,
        "curves": [flat_profile(relative_profile(context, obj, reference, overrides), max(0.02, 2e-6 * far))
                   for obj in sources],
    }


def profile_in_plane(context, obj, matrix, overrides=None):
    return transformed_profile(context, obj, matrix.inverted_safe() @ placement(obj), overrides)


def transformed_profile(context, obj, transform, overrides=None):
    scale = millimeters_per_unit(context.scene)
    return {
        "profile": curves.profile_payload(context, obj, (overrides or {}).get(obj)),
        "matrix": [
            [transform[row][col] * (scale if col == 3 else 1) for col in range(4)]
            for row in range(3)
        ],
    }


REGION_EMPTY_KEY = "cad_workbench_region_empty"
FACE_NORMAL_KEY = "cad_workbench_extrude_face_normal"
FACE_JOIN_KEY = "cad_workbench_extrude_join"
FACE_SET_KEY = "cad_workbench_extrude_faces"
FACE_REGION_KEY = "cad_workbench_extrude_region"   # several faces: "REGION" (old: True) or "DIRECTION"
FACE_TAPER_KEY = "cad_workbench_extrude_taper"     # degrees, walls lean in (out when negative)
FACE_INSET_KEY = "cad_workbench_extrude_inset"     # mm, the foot pulled in from the outline
FACE_DELTAS_KEY = "cad_workbench_extrude_deltas"   # mm added to Distance per face, aligned with FACE_SET_KEY
EXTRUDE_MODES = (
    ("SEPARATE", "Separate", "Each face extrudes as its own block"),
    ("REGION", "Normals", "Adjacent faces extrude together, each along its own normal, with shared side walls "
                          "and mitred corners (Blender's Extrude Faces Along Normals)"),
    ("DIRECTION", "Direction", "All faces move as one block in one common direction (their mean normal): "
                               "straight, parallel side walls"),
)
EXTRUDE_BODIES = (
    ("NEW", "New Body", "The extrusion is a body of its own beside the one it starts from"),
    ("SAME", "Same Body", "The extrusion becomes part of the body or surface it starts from. "
                          "Dragged inward, it cuts a pocket into it"),
)
_trim_markers = {}


def trim_marker(context):
    return _trim_markers.get(context.area.as_pointer())


def build_regions(context, sources, overrides=None, reference=None, *, allow_empty=False):
    if not sources or any(obj is None for obj in sources):
        raise ValueError("One of the region's source curves is missing.")
    if reference is not None:
        from . import sketch_editor

        if reference.get(sketch_editor.SKETCH_GROUP):
            plane = placement(reference)
            sources = [obj for obj in sources if sketch_editor.coplanar(context, obj, plane)]
    else:
        reference = sources[0]
    sources = [obj for obj in sources if not obj.get(curves.TRIM_REMOVED_KEY)]
    return run_engine(context, regions_request(context, sources, reference, overrides, allow_empty=allow_empty))


def extrusion_base(source, *, along_normal=False, anchor=None):
    """The body an extrusion can become part of: the one its faces are on (a solid or an open surface), or the
    solid its sketch is drawn on."""
    if along_normal:
        return source if source is not None and source.get(BREP_KEY) else None
    from . import sketch_editor

    base = sketch_editor.sketch_host(anchor if anchor is not None else source.cad_workbench_operand_a)
    return base if base is not None and base.get(BREP_KEY) and not base.get(SURFACE_KEY) else None


def extrusion_join_target(feature):
    if feature.get(FACE_JOIN_KEY):
        return feature.cad_workbench_operand_b or feature.cad_workbench_operand_a
    return None


def extrusion_mode(feature):
    value = feature.get(FACE_REGION_KEY)
    return "DIRECTION" if value == "DIRECTION" else "REGION" if value else "SEPARATE"


def region_request(mode):
    """The engine's `region` value for an Extrude Region mode."""
    return "DIRECTION" if mode == "DIRECTION" else mode == "REGION"


def extrusion_extras(feature):
    """The second side, Taper, Inset and per-face extra lengths of a face or region extrusion step, as
    build/request keyword arguments."""
    sides = curves.extrusion_sides(feature)
    if not feature.get(FACE_NORMAL_KEY):
        return sides
    deltas = list(feature.get(FACE_DELTAS_KEY, ()))
    if len(deltas) != len(feature.get(FACE_SET_KEY, ())):
        deltas = []
    return {"taper": float(feature.get(FACE_TAPER_KEY, 0.0)), "inset": float(feature.get(FACE_INSET_KEY, 0.0)),
            "deltas": deltas, **sides}


def store_extras(obj, taper=0.0, inset=0.0, deltas=(), symmetric=False, back=0.0):
    curves.store_sides(obj, symmetric, back)
    if not obj.get(FACE_NORMAL_KEY):
        return
    obj[FACE_TAPER_KEY], obj[FACE_INSET_KEY] = float(taper), float(inset)
    if any(abs(value) > 1e-9 for value in deltas):
        obj[FACE_DELTAS_KEY] = [float(value) for value in deltas]
    elif FACE_DELTAS_KEY in obj:
        del obj[FACE_DELTAS_KEY]


def extrusion_body(feature):
    return "SAME" if extrusion_join_target(feature) is not None else "NEW"


def body_target(obj, body):
    """The body a face extrusion step is part of once `body` ("NEW" or "SAME") applies to it."""
    if body in (None, extrusion_body(obj)) or not obj.get(FACE_NORMAL_KEY):
        return extrusion_join_target(obj)
    if body == "NEW":
        return None
    source = extrusion_base(obj.cad_workbench_operand_a, along_normal=True)
    if source is None:
        raise ValueError("The body this extrusion starts from is missing.")
    if source.get(HISTORY_HIDDEN_KEY):
        raise ValueError("Same Body is not possible here: a later step already uses the body this starts from.")
    return source


def update_face_extrusion(context, obj, distance, mode, face=None, body=None, **extras):
    """Rebuild an existing face extrusion step with a new distance, mode, second side, Taper, Inset or face lengths
    (History settings, the panel left open after the drag). Extras not given keep their stored values.
    `body`: "NEW" or "SAME" (EXTRUDE_BODIES), None keeps what the step has."""
    before = extrusion_join_target(obj)
    target = body_target(obj, body)
    faces = obj.get(FACE_SET_KEY, ())
    along_normal = bool(obj.get(FACE_NORMAL_KEY))
    mode = mode if faces and along_normal else "SEPARATE"
    extras = {**extrusion_extras(obj), **extras}
    result = build_face_extrusion(context, obj.cad_workbench_operand_a,
                                  faces[0] if faces else face or obj[curves.FACE_EXTRUSION_KEY], distance,
                                  along_normal=along_normal, join_target=target, faces=faces,
                                  region=region_request(mode), **extras)
    rebuild_history(context, {obj: result})
    obj[curves.EXTRUSION_KEY] = distance
    if face and not faces:
        obj[curves.FACE_EXTRUSION_KEY] = face
    if faces and along_normal:
        obj[FACE_REGION_KEY] = "" if mode == "SEPARATE" else mode
    store_extras(obj, **extras)
    if target != before:
        # The body it starts from is used up by Same Body and stands on its own again with New Body.
        obj[FACE_JOIN_KEY] = target is not None
        if target is not None:
            hide_history_source(context, target)
        else:
            show_history_source(context, before)


def extrusion_topology(feature):
    if faces := feature.get(FACE_SET_KEY):
        return {"face": faces[0], "faces": list(faces)}
    return {"face": feature[curves.FACE_EXTRUSION_KEY]}


def face_extrusion_request(context, source, face, distance, pending=None, *, along_normal=False,
                           join_target=None, brep=None, faces=(), region=False, taper=0.0, inset=0.0, deltas=(),
                           symmetric=False, back=0.0):
    if source is None or not (brep or source.get(BREP_KEY)):
        raise ValueError("The source face is missing.")
    pending = pending or {}
    data = pending.get(source)
    request = {
        "action": "EXTRUDE_FACE", "brep": data["brep"] if data is not None else brep or source[BREP_KEY],
        "face": face, "distance": distance, "along_normal": along_normal,
    }
    if (length := curves.back_length(distance, symmetric, back)) > 0:
        request["back"] = length
    if faces:
        request["faces"] = list(faces)
        if region:
            request["region"] = region
        if along_normal and len(deltas) == len(faces) and any(abs(value) > 1e-9 for value in deltas):
            request["face_distances"] = [distance + value for value in deltas]
    if along_normal and (abs(taper) > 1e-9 or abs(inset) > 1e-9):
        request["taper"], request["inset"] = taper, inset
    if join_target is not None:
        request["join"] = True
        if join_target != source:
            base = pending.get(join_target)
            transform = placement(source).inverted_safe() @ placement(join_target)
            scale = millimeters_per_unit(context.scene)
            request["base"] = {
                "brep": base["brep"] if base is not None else join_target[BREP_KEY],
                "matrix": [[transform[row][col] * (scale if col == 3 else 1) for col in range(4)]
                           for row in range(3)],
            }
    return request


def build_face_extrusion(context, source, face, distance, pending=None, *, along_normal=False, join_target=None,
                         faces=(), region=False, **extras):
    return run_engine(context, face_extrusion_request(context, source, face, distance, pending,
                                                      along_normal=along_normal, join_target=join_target, faces=faces,
                                                      region=region, **extras))


class CADWORKBENCH_PG_region_source(bpy.types.PropertyGroup):
    curve: PointerProperty(type=bpy.types.Object)


def region_sources(obj):
    return tuple(item.curve for item in obj.cad_workbench_region_sources)


def add_regions(context, result, sources, reference=None):
    collection = creation_collection(context, "SKETCH", reveal=reference is None)
    obj = apply_solid(context, "CAD Regions", result, collection=collection)
    obj.parent = reference or sources[0]
    obj.cad_workbench_operand_a = reference
    obj[curves.REGION_KEY] = True
    for source in sources:
        obj.cad_workbench_region_sources.add().curve = source
    return obj


def add_face_extrusion(context, source, face, distance, result, *, sketch=False, along_normal=False, join_target=None,
                       faces=(), region=False, **extras):
    name = "CAD Face Extrusion" if along_normal else "CAD Sketch Extrusion" if sketch else "CAD Region Extrusion"
    obj = apply_solid(context, name, result)
    obj.parent = source
    obj.cad_workbench_operand_a = source
    obj[curves.FACE_EXTRUSION_KEY], obj[curves.EXTRUSION_KEY] = face, distance
    if len(faces) > 1:
        obj[FACE_SET_KEY] = list(faces)
        if region and along_normal:
            obj[FACE_REGION_KEY] = region if isinstance(region, str) else "REGION"
    if along_normal:
        obj[FACE_NORMAL_KEY] = True
    store_extras(obj, **extras)
    if join_target is not None:
        obj[FACE_JOIN_KEY] = True
        if join_target != source:
            obj.cad_workbench_operand_b = join_target
        hide_history_source(context, join_target)
    if sketch:
        hide_history_source(context, source)
    return obj


class CADWORKBENCH_OT_regions(bpy.types.Operator):
    bl_idname = "cad_workbench.regions"
    bl_label = "Create Regions"
    bl_description = "Find and fill bounded regions between selected coplanar CAD curves"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and any(curves.is_profile(obj) for obj in context.selected_objects)

    def execute(self, context):
        sources = [obj for obj in context.selected_objects if curves.is_profile(obj)]
        try:
            result = build_regions(context, sources)
        except curves.ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        add_regions(context, result, sources)
        return {"FINISHED"}


class CADWORKBENCH_OT_extrude_region(viewport_dialog.ViewportDialog, bpy.types.Operator):
    bl_idname = "cad_workbench.extrude_region"
    bl_label = "Extrude Region"
    bl_options = {"UNDO"}
    target: StringProperty(options={"HIDDEN"})
    face: IntProperty(name="Face", default=1, min=1)
    distance: FloatProperty(name="Distance (mm)", default=25)
    symmetric: curves.symmetric_property(options={"SKIP_SAVE"})
    back: curves.back_property(options={"SKIP_SAVE"})
    mode: EnumProperty(name="Mode", items=EXTRUDE_MODES, default="REGION")
    taper: FloatProperty(name="Taper (°)", description="Walls lean in by this angle (out when negative)",
                         soft_min=-60, soft_max=60, min=-89, max=89)
    inset: FloatProperty(name="Inset (mm)", description="Pull the extrusion's foot in from the outline")
    body: EnumProperty(name="Result", items=EXTRUDE_BODIES, default="NEW")

    def invoke(self, context, event):
        obj = bpy.data.objects.get(self.target)
        if self.target:
            if obj is None or curves.FACE_EXTRUSION_KEY not in obj:
                return {"CANCELLED"}
            self.face, self.distance = extrusion_topology(obj)["face"], obj[curves.EXTRUSION_KEY]
            self.mode, self.body = extrusion_mode(obj), extrusion_body(obj)
            extras = extrusion_extras(obj)
            self.taper, self.inset = extras.get("taper", 0.0), extras.get("inset", 0.0)
            self.symmetric, self.back = extras["symmetric"], extras["back"]
        elif not self.properties.is_property_set("face"):
            selection = context.window_manager.cad_workbench_selection
            if selection.body == context.active_object and selection.face_indices:
                if curves.REGION_KEY in context.active_object:
                    self.regions = selection.face_indices
                elif not selection.single_face:
                    self.report({"INFO"}, "Select a single CAD face to extrude.")
                    return {"CANCELLED"}
                self.face = selection.index
        title = ("Extrude Region" if obj and obj.get(FACE_SET_KEY) else "Extrude Face") if obj and obj.get(
            FACE_NORMAL_KEY) else self.bl_label
        return (viewport_dialog.start(self, context, title)
                or context.window_manager.invoke_props_dialog(self, title=title))

    def draw(self, context):
        obj = bpy.data.objects.get(self.target) if self.target else None
        if obj is not None and (faces := obj.get(FACE_SET_KEY)):
            viewport_dialog.note(self.layout, f"{len(faces)} faces selected", icon="FACESEL")
            if obj.get(FACE_NORMAL_KEY):
                self.layout.row(align=True).prop(self, "mode", expand=True)
        elif obj is None and len(regions := getattr(self, "regions", ())) > 1:
            viewport_dialog.note(self.layout, f"{len(regions)} regions selected", icon="FACESEL")
        else:
            self.layout.prop(self, "face")
        self.layout.prop(self, "distance")
        curves.draw_sides(self.layout, self)
        if obj is not None and obj.get(FACE_NORMAL_KEY):
            self.layout.prop(self, "taper")
            self.layout.prop(self, "inset")
            self.layout.row(align=True).prop(self, "body", expand=True)

    def execute(self, context):
        obj = bpy.data.objects.get(self.target) if self.target else None
        if self.target and (obj is None or curves.FACE_EXTRUSION_KEY not in obj):
            return {"CANCELLED"}
        source = obj.cad_workbench_operand_a if obj is not None else context.active_object
        try:
            if obj is None:
                sides = {"symmetric": self.symmetric, "back": self.back}
                regions = getattr(self, "regions", ())
                faces = regions if len(regions) > 1 else ()
                face = faces[0] if faces else self.face
                result = build_face_extrusion(context, source, face, self.distance, faces=faces, **sides)
                add_face_extrusion(context, source, face, self.distance, result, faces=faces, **sides)
            else:
                # History's Apply passes only what its panel shows: the rest stays as the step has it.
                fields = ("symmetric", "back", *(("taper", "inset", "body") if obj.get(FACE_NORMAL_KEY) else ()))
                extras = {key: getattr(self, key) for key in fields if self.properties.is_property_set(key)}
                mode = self.mode if self.properties.is_property_set("mode") else extrusion_mode(obj)
                update_face_extrusion(context, obj, self.distance, mode, face=self.face, **extras)
        except curves.ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


class CADWORKBENCH_OT_extrude_shortcut(bpy.types.Operator):
    bl_idname = "cad_workbench.extrude_shortcut"
    bl_label = "CAD Extrude"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        from . import face_tools, sketch_editor

        obj = context.active_object
        return sketch_editor.session(context) is not None or (
            obj is not None and (curves.is_profile(obj) or curves.REGION_KEY in obj)
        ) or face_tools.selected_face(context, multiple=True) is not None

    def invoke(self, context, event):
        from . import sketch_editor, sketch_extrusion

        editing = sketch_editor.session(context)
        if editing is not None:
            try:
                face = sketch_editor.extrusion_region(context, event, editing)
            except curves.ERRORS as error:
                self.report({"ERROR"}, str(error))
                return {"CANCELLED"}
            if face:
                status = bpy.ops.cad_workbench.drag_extrusion("INVOKE_DEFAULT", click_confirm=True)
                return {"CANCELLED"} if "CANCELLED" in status else {"FINISHED"}
        if curves.is_profile(context.active_object):
            bpy.ops.cad_workbench.extrude_curve("INVOKE_DEFAULT", True)
        elif context.active_object is not None and curves.REGION_KEY in context.active_object:
            if sketch_extrusion.target(context) is not None:
                status = bpy.ops.cad_workbench.drag_extrusion("INVOKE_DEFAULT", click_confirm=True)
                return {"CANCELLED"} if "CANCELLED" in status else {"FINISHED"}
            bpy.ops.cad_workbench.extrude_region("INVOKE_DEFAULT")
        elif bpy.ops.cad_workbench.drag_extrusion.poll():
            result = bpy.ops.cad_workbench.drag_extrusion("INVOKE_DEFAULT", solid_face=True)
            return {"CANCELLED"} if "CANCELLED" in result else {"FINISHED"}
        else:
            self.report({"INFO"}, "Select a filled sketch region or a curve.")
            return {"CANCELLED"}
        return {"FINISHED"}


class CADWORKBENCH_OT_trim_curve(bpy.types.Operator):
    bl_idname = "cad_workbench.trim_curve"
    bl_label = "Trim Curve"
    bl_description = "Trim successive sketch intervals up to their intersections. Esc ends the tool."

    shortcut: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and context.area is not None and context.area.type == "VIEW_3D"

    def invoke(self, context, event):
        from . import cad_ui

        if self.shortcut and not cad_ui.dock_visible(context):
            return {"PASS_THROUGH"}
        if cad_ui.active_tool_label(context) == "Trim":
            return {"CANCELLED"}
        self.area = context.area
        self.workspace = context.workspace
        self.changed = False
        self.job = self.job_key = self.probe_key = self.hover = self.cue_key = None
        self.timer = context.window_manager.event_timer_add(0.05, window=context.window)
        cad_ui.set_active_tool(context, "Trim")
        context.area.header_text_set("Click successive curve intervals to trim · Esc to finish")
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def cancel(self, context):
        from . import cad_ui

        if self.timer is not None:
            context.window_manager.event_timer_remove(self.timer)
            self.timer = None
        if self.job is not None:
            self.job.abandoned = True
            self.job = None
        _trim_markers.pop(self.area.as_pointer(), None)
        if context.area == self.area:
            context.area.header_text_set(None)
            cad_ui.set_active_tool(context)

    def modal(self, context, event):
        from . import cad_ui, sketch_editor

        if context.workspace != self.workspace or context.area != self.area or (
            event.type in {"ESC", "RIGHTMOUSE", "RET", "NUMPAD_ENTER"} and event.value == "PRESS"
        ):
            self.cancel(context)
            return {"FINISHED"} if self.changed else {"CANCELLED"}
        if event.type == "TIMER":
            self.update_cue(context)
            return {"PASS_THROUGH"}
        picking = event.type == "LEFTMOUSE" and event.value == "PRESS"
        if not picking and event.type != "MOUSEMOVE":
            return {"PASS_THROUGH"}
        region = next(region for region in context.area.regions if region.type == "WINDOW")
        coords = Vector((event.mouse_x - region.x, event.mouse_y - region.y))
        if not (0 <= coords.x < region.width and 0 <= coords.y < region.height):
            self.hover = None
            self.refresh_marker(coords)
            return {"PASS_THROUGH"}
        with context.temp_override(region=region):
            if cad_ui.dock_menu_at(context, coords):
                if not picking:
                    self.hover = None
                    self.refresh_marker(coords)
                    return {"PASS_THROUGH"}
                self.cancel(context)
                return {"FINISHED", "PASS_THROUGH"} if self.changed else {"CANCELLED", "PASS_THROUGH"}

        editing = sketch_editor.session(context)
        profiles = editing.planar_members(context) if editing is not None else [
            obj for obj in context.visible_objects if curves.is_profile(obj)
        ]
        with context.temp_override(region=region):
            candidates = []
            for obj in profiles:
                if obj.type != "EMPTY":
                    continue
                geometry = viewport.geometry(context, obj)
                hit = viewport.pick_wire(context, obj, geometry, coords, "EDGE") if geometry else None
                if hit is not None:
                    candidates.append((*hit, obj))
            if not candidates:
                self.hover = None
                self.refresh_marker(coords)
                return {"RUNNING_MODAL"} if picking else {"PASS_THROUGH"}
            _, edge, obj = min(candidates, key=lambda candidate: candidate[0])
            point = curves.plane_point(context, event, obj.matrix_world)
            if point is None:
                self.hover = None
                self.refresh_marker(coords)
                return {"RUNNING_MODAL"} if picking else {"PASS_THROUGH"}
            cutters = [other for other in profiles if other != obj]
            if not picking:
                key = obj.session_uid, edge, *(round(x / 4) for x in coords)
                self.hover = key, obj, edge, point, cutters, coords
                self.refresh_marker(coords)
                return {"PASS_THROUGH"}
            try:
                self.trim(context, obj, edge, point, cutters)
            except curves.ERRORS as error:
                self.report({"WARNING"}, str(error))
            else:
                self.changed = True
                if bpy.ops.ed.undo_push.poll():
                    bpy.ops.ed.undo_push(message="Trim CAD Curve")
        self.hover = self.probe_key = self.cue_key = None
        self.refresh_marker(coords)
        return {"RUNNING_MODAL"}

    def refresh_marker(self, coords):
        area = self.area.as_pointer()
        before = _trim_markers.get(area)
        if self.hover is not None and self.cue_key == self.hover[0]:
            _trim_markers[area] = coords
        else:
            _trim_markers.pop(area, None)
        if _trim_markers.get(area) != before:
            self.area.tag_redraw()

    def update_cue(self, context):
        if self.job is not None and self.job.ready():
            try:
                self.cue_key = self.job_key if self.job.result()["eligible"] else None
            except curves.ERRORS:
                self.cue_key = None
            self.job = None
            if self.hover is not None:
                self.refresh_marker(self.hover[-1])
        if self.job is not None or self.hover is None:
            return
        key, obj, edge, point, cutters, _ = self.hover
        if key == self.probe_key:
            return
        try:
            self.job = start_engine_request(context, trim_request(context, obj, edge, point, cutters, "TRIM_PICK"))
            if self.job is not None:
                self.job_key = self.probe_key = key
        except (ReferenceError, *curves.ERRORS):
            self.probe_key = key

    @staticmethod
    def trim(context, obj, edge, point, cutters):
        wires = run_engine(context, trim_request(context, obj, edge, point, cutters))["wires"]
        apply_curve_wires(context, obj, wires)


def apply_curve_wires(context, obj, wires):
    """Keep the first wire in `obj` and make a new curve object for each further one (Trim and Split)."""
    from . import sketch_editor

    before = obj.get(curves.TRIMMED_KEY)
    if wires:
        obj[curves.TRIMMED_KEY] = json.dumps(wires[0])
    else:
        obj[curves.TRIM_REMOVED_KEY] = True
    pieces = []
    for wire in wires[1:]:
        piece = bpy.data.objects.new("CAD Trimmed Curve", None)
        piece.empty_display_size = 0.001
        creation_collection(context, "SKETCH").objects.link(piece)
        piece.matrix_world = obj.matrix_world
        if obj.parent is not None:
            piece.parent = obj.parent
            piece.matrix_parent_inverse = obj.matrix_parent_inverse
            piece.matrix_basis = obj.matrix_basis
        piece[curves.TRIMMED_KEY] = json.dumps(wire)
        piece.cad_workbench_sketch_group = obj.cad_workbench_sketch_group
        pieces.append(piece)
    updated = {}
    if pieces:
        context.view_layer.update()
        for region in context.scene.objects:
            if curves.REGION_KEY in region and obj in region_sources(region):
                original_count = len(region.cad_workbench_region_sources)
                for piece in pieces:
                    region.cad_workbench_region_sources.add().curve = piece
                updated[region] = original_count
    try:
        rebuild_history(context, {}, changed_profiles={obj: None})
    except curves.ERRORS:
        if not wires:
            del obj[curves.TRIM_REMOVED_KEY]
        elif before is None:
            del obj[curves.TRIMMED_KEY]
        else:
            obj[curves.TRIMMED_KEY] = before
        for region, count in updated.items():
            for index in range(len(region.cad_workbench_region_sources) - 1, count - 1, -1):
                region.cad_workbench_region_sources.remove(index)
        for piece in pieces:
            bpy.data.objects.remove(piece, do_unlink=True)
        raise
    if wires:
        parts = [obj, *pieces]
        for piece in parts:
            curves.make_points_editable(context, piece, apart=parts)
        curves.select_curve(context, obj)
    else:
        obj.hide_set(True)
    sketch_editor.invalidate(context)
    if context.area is not None:
        context.area.tag_redraw()


_split_markers = {}


def split_hover(context, coords, profiles):
    """The curve and point under the pointer, as (obj, world point, curve-local mm point), or None."""
    from bpy_extras.view3d_utils import location_3d_to_region_2d

    candidates = []
    for obj in profiles:
        if obj.type != "EMPTY":
            continue
        geometry = viewport.geometry(context, obj)
        hit = viewport.pick_wire(context, obj, geometry, coords, "EDGE") if geometry else None
        if hit is not None:
            candidates.append((*hit, obj, geometry))
    if not candidates:
        return None
    _, edge, obj, geometry = min(candidates, key=lambda candidate: candidate[0])
    points = [obj.matrix_world @ point for point in geometry.edges[edge - 1]]
    best = None
    for start, end in zip(points, points[1:]):
        a = location_3d_to_region_2d(context.region, context.region_data, start)
        b = location_3d_to_region_2d(context.region, context.region_data, end)
        if a is None or b is None:
            continue
        span = b - a
        share = 0.0 if span.length_squared < 1e-12 else max(0.0, min(1.0, (coords - a).dot(span) / span.length_squared))
        distance = (a + span * share - coords).length
        if best is None or distance < best[0]:
            best = distance, start.lerp(end, share)
    if best is None:
        return None
    world = best[1]
    local = obj.matrix_world.inverted_safe() @ world * millimeters_per_unit(context.scene)
    return obj, world, list(local)


def draw_split_marker():
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    from . import cad_feedback

    context = bpy.context
    marker = _split_markers.get(context.area.as_pointer()) if context.area else None
    if marker is None or context.region_data is None:
        return
    point = location_3d_to_region_2d(context.region, context.region_data, marker)
    if point is None:
        return
    import gpu

    scale = max(1, context.preferences.system.ui_scale)
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    gpu.state.blend_set("ALPHA")
    cad_feedback.solid_pixels(shader, cad_feedback.ring_vertices(point, 7 * scale, 4.5 * scale), (0.99, 0.72, 0.29, 1))
    cad_feedback.solid_pixels(shader, cad_feedback.ring_vertices(point, 2.5 * scale, 0), (1, 1, 1, 1))
    import blf

    blf.size(0, 11 * scale)
    blf.color(0, 0.99, 0.82, 0.55, 1)
    blf.position(0, point.x + 12 * scale, point.y + 8 * scale, 0)
    blf.draw(0, "Split")
    gpu.state.blend_set("NONE")


def split_segment(sketch, point):
    """The segment of a sketch curve nearest `point` (local mm): a new point goes after point `index`."""
    profile = curves.sketch_payload(sketch["kind"], sketch["points"], sketch["closed"],
                                    start_tangent=sketch.get("start_tangent"),
                                    spline_type=sketch.get("spline_type", "FIT"),
                                    spline_degree=sketch.get("spline_degree"), end_tangent=sketch.get("end_tangent"))
    target = Vector(point)
    if sketch.get("spline_type") == "SMOOTH" and profile["kind"] == "BSPLINE":
        path = curves.control_spline_path(profile)   # 13 samples between two points
        samples = [path[start:start + 13] for start in range(0, len(path), 13)]
    elif profile["kind"] == "BSPLINE":
        # Control points: the new pole goes on the control-polygon edge nearest the pick.
        poles = [Vector(pole) for pole in sketch["points"]]
        edges = [(poles[index], poles[(index + 1) % len(poles)])
                 for index in range(len(poles) if sketch["closed"] else len(poles) - 1)]
        samples = [[a.lerp(b, step / 16) for step in range(17)] for a, b in edges]
    else:
        samples = []
        for segment in profile["segments"]:
            xyz = [Vector(item) for item in segment]
            if len(xyz) == 2:
                samples.append([xyz[0].lerp(xyz[1], step / 16) for step in range(17)])
            else:
                samples.append([(1 - t) ** 3 * xyz[0] + 3 * (1 - t) ** 2 * t * xyz[1] + 3 * (1 - t) * t ** 2 * xyz[2]
                                + t ** 3 * xyz[3] for t in (step / 32 for step in range(33))])
    distances = [min((sample - target).length for sample in segment) for segment in samples]
    return min(range(len(distances)), key=distances.__getitem__)


def add_split_point(context, obj, point):
    """Put a new point into the curve at `point` (local mm); the curve stays one smooth, editable curve."""
    sketch = json.loads(obj[curves.SKETCH_KEY])
    if sketch["kind"] == "RECT":
        corners = curves.rectangle_points(*sketch["points"]) if len(sketch["points"]) == 2 else sketch["points"][:4]
        sketch = {**sketch, "kind": "POLY", "closed": True, "points": [list(corner) for corner in corners]}
    points = sketch["points"]
    index = split_segment(sketch, point)
    if min((Vector(item) - Vector(point)).length for item in points) < 1e-3:
        raise ValueError("There is already a point here.")
    sketch = curves.insert_sketch_point(sketch, index)   # halfway to the next point, with its own knot if needed
    sketch["points"][index + 1] = list(point)
    curves.commit_points(context, {obj: (curves.SKETCH_KEY, json.dumps(sketch))})
    return index + 1


def splits_as_point(obj):
    return (curves.SKETCH_KEY in obj and curves.TRIMMED_KEY not in obj
            and json.loads(obj[curves.SKETCH_KEY])["kind"] in {"POLY", "BEZIER", "RECT"})


class CADWORKBENCH_OT_split_curve(bpy.types.Operator):
    bl_idname = "cad_workbench.split_curve"
    bl_label = "Split Curve"
    bl_description = ("Click anywhere on a curve to add an editable point there (the curve stays whole and smooth), "
                      "or cut it into pieces. Enter, right-click or Esc ends the tool")

    mode: bpy.props.EnumProperty(name="Mode", items=(
        ("POINT", "Add Point", "Add an editable point to the curve; it stays one smooth curve"),
        ("CUT", "Cut", "Cut the curve into separate pieces at each click"),
    ), default="POINT", options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and context.area is not None and context.area.type == "VIEW_3D"

    def invoke(self, context, event):
        from . import cad_ui

        if cad_ui.active_tool_label(context) == "Split":
            return {"CANCELLED"}
        self.area, self.workspace, self.changed = context.area, context.workspace, False
        self.handle = bpy.types.SpaceView3D.draw_handler_add(draw_split_marker, (), "WINDOW", "POST_PIXEL")
        cad_ui.set_active_tool(context, "Split")
        context.area.header_text_set("Click on a curve to split it there · Enter, right-click or Esc to finish")
        context.window_manager.modal_handler_add(self)
        self.viewport_panel = viewport_dialog.DialogPanel(context, self, "Split", passive=True, draw_method="draw_tool")
        return {"RUNNING_MODAL"}

    def draw_tool(self, context):
        self.layout.row(align=True).prop(self, "mode", expand=True)

    def check(self, context):
        return True

    def finish(self, context):
        from . import cad_ui

        if self.handle is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self.handle, "WINDOW")
            self.handle = None
        _split_markers.pop(self.area.as_pointer(), None)
        if (panel := getattr(self, "viewport_panel", None)) is not None:
            panel.close(context)
            self.viewport_panel = None
        self.area.tag_redraw()
        if context.area == self.area:
            context.area.header_text_set(None)
            cad_ui.set_active_tool(context)
        return {"FINISHED"} if self.changed else {"CANCELLED"}

    def cancel(self, context):
        self.finish(context)

    def modal(self, context, event):
        from . import cad_ui, sketch_editor

        if (panel_result := viewport_dialog.forward(self, context, event)) is not None:
            return panel_result
        if context.workspace != self.workspace or context.area != self.area or (
            event.type in {"ESC", "RIGHTMOUSE", "RET", "NUMPAD_ENTER"} and event.value == "PRESS"
        ):
            return self.finish(context)
        picking = event.type == "LEFTMOUSE" and event.value == "PRESS"
        if not picking and event.type != "MOUSEMOVE":
            return {"PASS_THROUGH"}
        region = next(region for region in context.area.regions if region.type == "WINDOW")
        coords = Vector((event.mouse_x - region.x, event.mouse_y - region.y))
        area = self.area.as_pointer()
        if not (0 <= coords.x < region.width and 0 <= coords.y < region.height):
            _split_markers.pop(area, None)
            self.area.tag_redraw()
            return {"PASS_THROUGH"}
        with context.temp_override(region=region):
            if cad_ui.dock_menu_at(context, coords):
                if picking:
                    return {*self.finish(context), "PASS_THROUGH"}
                _split_markers.pop(area, None)
                self.area.tag_redraw()
                return {"PASS_THROUGH"}
            editing = sketch_editor.session(context)
            profiles = editing.planar_members(context) if editing is not None else [
                obj for obj in context.visible_objects if curves.is_profile(obj)]
            hover = split_hover(context, coords, profiles)
        if hover is None:
            _split_markers.pop(area, None)
        else:
            _split_markers[area] = hover[1]
        self.area.tag_redraw()
        if not picking:
            return {"PASS_THROUGH"}
        if hover is None:
            return {"RUNNING_MODAL"}
        obj, _, local = hover
        try:
            if self.mode == "POINT" and splits_as_point(obj):
                add_split_point(context, obj, local)
                curves.select_curve(context, obj)
            else:
                wires = run_engine(context, {"action": "SPLIT_CURVE", "profile": curves.profile_payload(context, obj),
                                             "point": local})["wires"]
                apply_curve_wires(context, obj, wires)
        except curves.ERRORS as error:
            self.report({"WARNING"}, str(error))
        else:
            self.changed = True
            if bpy.ops.ed.undo_push.poll():
                bpy.ops.ed.undo_push(message="Split CAD Curve")
        return {"RUNNING_MODAL"}


def trim_request(context, obj, edge, point, cutters, action="TRIM"):
    return {"action": action, "profile": curves.profile_payload(context, obj), "edge": edge,
            "point": point, "cutters": [relative_profile(context, other, obj) for other in cutters]}


def draw_tools(layout, obj):
    column = layout.column(align=True)
    column.operator("cad_workbench.trim_curve")
    if obj is not None and curves.REGION_KEY in obj:
        column.operator("cad_workbench.extrude_region")


CLASSES = (
    CADWORKBENCH_PG_region_source, CADWORKBENCH_OT_regions, CADWORKBENCH_OT_extrude_region,
    CADWORKBENCH_OT_extrude_shortcut, CADWORKBENCH_OT_trim_curve, CADWORKBENCH_OT_split_curve,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Object.cad_workbench_region_sources = CollectionProperty(type=CADWORKBENCH_PG_region_source)


def unregister():
    _trim_markers.clear()
    del bpy.types.Object.cad_workbench_region_sources
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
