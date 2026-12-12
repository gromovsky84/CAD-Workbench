# SPDX-License-Identifier: GPL-3.0-or-later
"""Cut a CAD solid or surface with a curve projected along its sketch normal: split, cut, or imprint."""

import json

import bpy
from bpy.props import EnumProperty

from . import BREP_KEY, SURFACE_KEY, apply_solid, hide_history_source, run_engine
from . import cad_interaction, curves, sketch_editor, sketch_ops
from . import viewport_dialog


CURVE_CUT_KEY = "cad_workbench_curve_cut"
MODES = (
    ("SPLIT", "Split Body", "Create separate solid bodies on both sides of the curve"),
    ("CUT", "Cut in Body", "Keep one body. Imprint an open curve or cut out a closed profile"),
    ("IMPRINT", "Imprint", "Draw the curve onto the faces it meets first and split them there. The body or "
                           "surface stays whole; the curve does not need to cross it"),
)
LABELS = {mode: label for mode, label, _ in MODES}


def selection(context):
    if context.mode != "OBJECT" or sketch_editor.session(context) is not None:
        return None
    objects = context.selected_objects
    if len(objects) != 2:
        return None
    body = next((obj for obj in objects if obj.get(BREP_KEY)), None)
    cutter = next((obj for obj in objects if curves.is_profile(obj)), None)
    if body is not None and cutter is not None and body != cutter:
        return body, cutter
    return None


def settings(obj):
    return json.loads(obj[CURVE_CUT_KEY])


def build(context, body, cutter, config, pending=None, changed_profiles=None):
    if body is None or cutter is None:
        raise ValueError("The body or cutting curve is missing.")
    source = (pending or {}).get(body)
    brep = source.get("brep") if source is not None else body.get(BREP_KEY)
    if not brep:
        raise ValueError("The base no longer contains a solid to cut.")
    request = {
        "action": "CURVE_CUT", "brep": brep,
        "cutter": sketch_ops.relative_profile(context, cutter, body, changed_profiles),
        "mode": config["mode"],
    }
    return run_engine(context, request)["pieces"]


class CADWORKBENCH_OT_cut_by_curve(viewport_dialog.ViewportDialog, bpy.types.Operator):
    bl_idname = "cad_workbench.cut_by_curve"
    bl_label = "Cut by Curve"
    bl_description = "Cut a solid along a selected line or curve"
    bl_options = {"UNDO"}

    mode: EnumProperty(name="Result", items=MODES, options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        if selection(context) is None:
            cls.poll_message_set("Select one CAD body or surface and one curve.")
            return False
        return True

    def invoke(self, context, event):
        self.inputs = selection(context)
        if self.inputs is None:
            return {"CANCELLED"}
        try:
            self.closed = curves.profile_payload(context, self.inputs[1]).get("closed", False)
        except curves.ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.surface = bool(self.inputs[0].get(SURFACE_KEY))
        return (viewport_dialog.start(self, context, None)
                or context.window_manager.invoke_props_dialog(self, width=330))

    def draw(self, context):
        body, cutter = self.inputs
        viewport_dialog.note(self.layout, body.name, icon="OBJECT_DATA", role="Body")
        viewport_dialog.note(self.layout, cutter.name, icon="CURVE_DATA", role="Curve")
        self.layout.prop(self, "mode")
        surface = getattr(self, "surface", False)
        if self.mode == "SPLIT" and surface:
            viewport_dialog.note(self.layout, "Separate surface pieces on each side of the curve")
        elif self.mode == "CUT":
            viewport_dialog.note(self.layout, ("Cut a hole along the closed curve" if surface else "Cut out the closed contour")
                                 if self.closed else "Split the intersected faces")
        elif self.mode == "IMPRINT":
            viewport_dialog.note(self.layout, "New edges on the faces facing the curve")

    def execute(self, context):
        inputs = getattr(self, "inputs", None) or selection(context)
        if inputs is None:
            return {"CANCELLED"}
        body, cutter = inputs
        config = {"mode": self.mode}
        try:
            pieces = build(context, body, cutter, config)
        except (*curves.ERRORS, ReferenceError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}

        objects = []
        for index, result in enumerate(pieces):
            label = LABELS[self.mode]
            name = f"CAD {label} {index + 1}" if len(pieces) > 1 else f"CAD {label}"
            obj = apply_solid(context, name, result)
            obj.parent = obj.cad_workbench_operand_a = body
            obj.cad_workbench_operand_b = cutter
            obj[CURVE_CUT_KEY] = json.dumps({**config, "piece": index, "count": len(pieces)})
            objects.append(obj)
        hide_history_source(context, body)
        hide_history_source(context, cutter)
        cad_interaction.clear_selection(context)
        for obj in objects:
            obj.select_set(True)
        return {"FINISHED"}


def register():
    bpy.utils.register_class(CADWORKBENCH_OT_cut_by_curve)


def unregister():
    bpy.utils.unregister_class(CADWORKBENCH_OT_cut_by_curve)
