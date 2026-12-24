# SPDX-License-Identifier: GPL-3.0-or-later
"""Cut a CAD solid or surface with a curve projected along its sketch normal (split, cut, or imprint), or split it
with a plane (an Empty or a flat mesh), a CAD surface or another CAD body, like Split Body in Fusion 360."""

import json

import bpy
from bpy.props import BoolProperty, EnumProperty, StringProperty
from mathutils import Vector

from . import (BREP_KEY, SURFACE_KEY, apply_solid, cad_matrix, hide_history_source, millimeters_per_unit,
               placement, rebuild_history, run_engine)
from . import cad_interaction, curves, sketch_editor, sketch_ops
from . import viewport_dialog


CURVE_CUT_KEY = "cad_workbench_curve_cut"
MODES = (
    ("SPLIT", "Split Body", "Create separate solid bodies on both sides of the curve"),
    ("CUT", "Cut in Body", "Keep one body. Imprint an open curve or cut out a closed profile"),
    ("IMPRINT", "Imprint", "Draw the curve onto the faces it meets first and split them there. The body or "
                           "surface stays whole; the curve does not need to cross it"),
)
TOOL_MODES = (
    ("SPLIT", "Split Body", "Create separate pieces on each side of the tool (inside and outside of a tool body)"),
    ("CUT", "Cut in Body", "Keep one body. The tool's intersection becomes new edges on its faces"),
)
LABELS = {mode: label for mode, label, _ in MODES}
TOOL_NAMES = {"CURVE": "Curve", "PLANE": "Plane", "SURFACE": "Surface", "BODY": "Body"}


def is_flat_mesh(obj):
    """A mesh lying in its own XY plane (Blender's Plane primitive and the like) stands for that plane."""
    mesh = obj.data
    return bool(mesh.vertices) and all(abs(vertex.co.z) <= 1e-6 for vertex in mesh.vertices)


def tool_kind(obj):
    if curves.is_profile(obj):
        return "CURVE"
    if obj.get(BREP_KEY):
        return "SURFACE" if obj.get(SURFACE_KEY) else "BODY"
    if obj.type == "EMPTY" or (obj.type == "MESH" and is_flat_mesh(obj)):
        return "PLANE"
    return None


def selection(context, swap=False):
    """(body, tool): a CAD body or surface and a curve, plane, CAD surface or CAD body. With two CAD objects the
    active one is split by the other (`swap` turns that round)."""
    if context.mode != "OBJECT" or sketch_editor.session(context) is not None:
        return None
    objects = context.selected_objects
    if len(objects) != 2:
        return None
    cad = [obj for obj in objects if obj.get(BREP_KEY)]
    if len(cad) == 2:
        active = context.active_object
        if active not in cad:
            return None
        other = next(obj for obj in cad if obj != active)
        return (other, active) if swap else (active, other)
    if len(cad) != 1:
        return None
    body = cad[0]
    cutter = next(obj for obj in objects if obj != body)
    return (body, cutter) if tool_kind(cutter) is not None else None


def settings(obj):
    return json.loads(obj[CURVE_CUT_KEY])


def tool_request(context, body, cutter, config, pending=None):
    """The non-curve tool in the body's own coordinates (millimetres), as SPLIT_BODY takes it."""
    relative = placement(body).inverted_safe() @ placement(cutter)
    kind = tool_kind(cutter)
    if kind == "PLANE":
        scale = millimeters_per_unit(context.scene)
        normal = relative.to_3x3().inverted_safe().transposed() @ Vector((0.0, 0.0, 1.0))
        if normal.length < 1e-12:
            raise ValueError("The cutting plane object has a collapsed scale.")
        return {"kind": "PLANE", "plane": [list(relative.translation * scale), list(normal.normalized())]}
    if kind not in {"SURFACE", "BODY"}:
        raise ValueError("Use a curve, a plane (Empty or flat mesh), a CAD surface or a CAD body as the tool.")
    source = (pending or {}).get(cutter)
    brep = source.get("brep") if source is not None else cutter.get(BREP_KEY)
    if not brep:
        raise ValueError("The splitting tool no longer contains geometry.")
    return {"kind": "SHAPE", "brep": brep, "matrix": cad_matrix(context, cutter, matrix=relative),
            "extend": bool(config.get("extend")) and kind == "SURFACE"}


def build(context, body, cutter, config, pending=None, changed_profiles=None):
    if body is None or cutter is None:
        raise ValueError("The body or cutting tool is missing.")
    source = (pending or {}).get(body)
    brep = source.get("brep") if source is not None else body.get(BREP_KEY)
    if not brep:
        raise ValueError("The base no longer contains a solid to cut.")
    if tool_kind(cutter) != "CURVE":
        mode = config["mode"] if config["mode"] in {"SPLIT", "CUT"} else "SPLIT"
        request = {"action": "SPLIT_BODY", "brep": brep, "mode": mode,
                   "tool": tool_request(context, body, cutter, config, pending)}
        return run_engine(context, request)["pieces"]
    request = {
        "action": "CURVE_CUT", "brep": brep,
        "cutter": sketch_ops.relative_profile(context, cutter, body, changed_profiles),
        "mode": config["mode"],
    }
    return run_engine(context, request)["pieces"]


class CADWORKBENCH_OT_cut_by_curve(viewport_dialog.ViewportDialog, bpy.types.Operator):
    bl_idname = "cad_workbench.cut_by_curve"
    bl_label = "Cut / Split Body"
    bl_description = ("Cut or split a CAD body or surface with a curve, a plane (Empty or flat mesh), a CAD surface "
                      "or another CAD body")
    bl_options = {"UNDO"}

    mode: EnumProperty(name="Result", items=MODES, options={"SKIP_SAVE"})
    extend: BoolProperty(name="Extend Tool", default=True, options={"SKIP_SAVE"},
                         description="Grow the splitting surface past its edges so it crosses the whole body")
    swap: BoolProperty(name="Swap Body and Tool", default=False, options={"SKIP_SAVE"},
                       description="With two CAD objects selected, split the other one by the active one")

    @classmethod
    def poll(cls, context):
        if selection(context) is None:
            cls.poll_message_set("Select one CAD body or surface and a curve, plane (Empty or flat mesh), "
                                 "CAD surface or CAD body.")
            return False
        return True

    def invoke(self, context, event):
        self.inputs = selection(context, self.swap)
        if self.inputs is None:
            return {"CANCELLED"}
        self.pair = len([obj for obj in self.inputs if obj.get(BREP_KEY)]) == 2
        self.closed = False
        if tool_kind(self.inputs[1]) == "CURVE":
            try:
                self.closed = curves.profile_payload(context, self.inputs[1]).get("closed", False)
            except curves.ERRORS as error:
                self.report({"ERROR"}, str(error))
                return {"CANCELLED"}
        self.surface = bool(self.inputs[0].get(SURFACE_KEY))
        return (viewport_dialog.start(self, context, None)
                or context.window_manager.invoke_props_dialog(self, width=330))

    def check(self, context):
        if getattr(self, "pair", False):
            inputs = selection(context, self.swap)
            if inputs is not None:
                self.inputs = inputs
                self.surface = bool(inputs[0].get(SURFACE_KEY))
        return True

    def draw(self, context):
        body, cutter = self.inputs
        kind = tool_kind(cutter)
        viewport_dialog.note(self.layout, body.name, icon="OBJECT_DATA", role="Body")
        viewport_dialog.note(self.layout, cutter.name, icon="CURVE_DATA" if kind == "CURVE" else "MESH_PLANE",
                             role=TOOL_NAMES[kind])
        if getattr(self, "pair", False):
            self.layout.prop(self, "swap")
        if kind == "CURVE":
            self.layout.prop(self, "mode")
        else:   # Imprint projects a curve; a plane, surface or body only splits or imprints where it meets
            row = self.layout.row(align=True)
            for mode, label, _ in TOOL_MODES:
                row.prop_enum(self, "mode", mode, text=label)
        if kind == "SURFACE":
            self.layout.prop(self, "extend")
        surface = getattr(self, "surface", False)
        if kind != "CURVE":
            if self.mode == "SPLIT":
                viewport_dialog.note(self.layout, "Pieces inside and outside the tool body" if kind == "BODY"
                                     else "Separate pieces on each side of the tool")
            else:
                viewport_dialog.note(self.layout, "New edges where the tool meets the faces")
        elif self.mode == "SPLIT" and surface:
            viewport_dialog.note(self.layout, "Separate surface pieces on each side of the curve")
        elif self.mode == "CUT":
            viewport_dialog.note(self.layout, ("Cut a hole along the closed curve" if surface else "Cut out the closed contour")
                                 if self.closed else "Split the intersected faces")
        elif self.mode == "IMPRINT":
            viewport_dialog.note(self.layout, "New edges on the faces facing the curve")

    def execute(self, context):
        inputs = getattr(self, "inputs", None) or selection(context, self.swap)
        if inputs is None:
            return {"CANCELLED"}
        body, cutter = inputs
        kind = tool_kind(cutter)
        config = {"mode": self.mode if kind == "CURVE" or self.mode != "IMPRINT" else "SPLIT"}
        if kind == "SURFACE":
            config["extend"] = self.extend
        try:
            pieces = build(context, body, cutter, config)
        except (*curves.ERRORS, ReferenceError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}

        objects = []
        for index, result in enumerate(pieces):
            label = LABELS[config["mode"]]
            name = f"CAD {label} {index + 1}" if len(pieces) > 1 else f"CAD {label}"
            obj = apply_solid(context, name, result)
            obj.parent = obj.cad_workbench_operand_a = body
            obj.cad_workbench_operand_b = cutter
            obj[CURVE_CUT_KEY] = json.dumps({**config, "piece": index, "count": len(pieces)})
            objects.append(obj)
        hide_history_source(context, body)
        if kind == "CURVE":
            hide_history_source(context, cutter)   # a plane, surface or body tool stays, as in Fusion's Split Body
        cad_interaction.clear_selection(context)
        for obj in objects:
            obj.select_set(True)
        return {"FINISHED"}


class CADWORKBENCH_OT_update_cut_tool(bpy.types.Operator):
    bl_idname = "cad_workbench.update_cut_tool"
    bl_label = "Update from Tool"
    bl_description = "Recalculate this split after moving or changing its plane, surface or body tool"
    bl_options = {"UNDO", "INTERNAL"}

    target: StringProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        obj = bpy.data.objects.get(self.target)
        tool = obj.cad_workbench_operand_b if obj is not None and CURVE_CUT_KEY in obj else None
        if tool is None:
            return {"CANCELLED"}
        try:
            rebuild_history(context, {}, force=[obj])
        except (*curves.ERRORS, ReferenceError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


CLASSES = (CADWORKBENCH_OT_cut_by_curve, CADWORKBENCH_OT_update_cut_tool)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
