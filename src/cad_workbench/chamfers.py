# SPDX-License-Identifier: GPL-3.0-or-later
"""Equal-distance CAD chamfers with editable operation history."""

import json
import subprocess

import bpy
from bpy.props import BoolProperty, FloatProperty, IntProperty, StringProperty

from . import BREP_KEY, apply_solid, hide_history_source, rebuild_history, run_engine
from . import operation_preview
from . import viewport_dialog


CHAMFER_KEY = "cad_workbench_chamfer"
CLAMP_TOOLTIP = "Limit the size to a valid radius or distance for all selected edges"
OVERDRIVE_TOOLTIP = ("When the blend does not fit, roll it on the two faces of the edge extended and cut away "
                     "whatever lies under it: holes, cutouts and small neighbouring faces")


def clamp_request(request, enabled, seed=0.0):
    return {**request, "clamp_size": True, "clamp_seed": seed} if enabled else request


def applied_size(settings, result):
    if "applied_distance" not in result:
        return settings
    sizes = {"distance": result["applied_distance"]}
    if "applied_end_radius" in result:
        sizes["end_radius"] = result["applied_end_radius"]
    return {**settings, **sizes}


def draw_size_limit(layout, preview):
    if preview is not None and preview.completed == preview.request and preview.result and preview.result.get("clamped"):
        settings = applied_size({}, preview.result)
        text = f"Limited to {settings['distance']:.3f} mm"
        if "end_radius" in settings:
            text += f" / {settings['end_radius']:.3f} mm"
        viewport_dialog.note(layout, text, icon="INFO")


def edges_caption(edge_set):
    count = len(json.loads(edge_set)) if edge_set else 1
    return f"{count} edges selected" if count > 1 else "1 edge selected"


def settings_for(obj):
    return json.loads(obj[CHAMFER_KEY])


def chamfer_request(source, settings, pending=None):
    if source is None or not source.get(BREP_KEY):
        raise ValueError("The chamfer source body is missing.")
    result = (pending or {}).get(source)
    return {
        "action": "CHAMFER", "brep": result["brep"] if result is not None else source[BREP_KEY],
        **settings,
    }


def build_chamfer(context, source, settings, pending=None):
    return run_engine(context, chamfer_request(source, settings, pending))


def add_chamfer(context, source, settings, result):
    obj = apply_solid(context, "CAD Chamfer", result)
    obj.parent = obj.cad_workbench_operand_a = source
    hide_history_source(context, source)
    obj[CHAMFER_KEY] = json.dumps(settings)
    return obj


class CADWORKBENCH_OT_chamfer(viewport_dialog.ViewportDialog, bpy.types.Operator):
    bl_idname = "cad_workbench.chamfer"
    bl_label = "Chamfer Edge"
    bl_options = {"UNDO"}

    target: StringProperty(options={"HIDDEN"})
    edge: IntProperty(default=0, options={"HIDDEN"})
    edge_set: StringProperty(options={"HIDDEN"})
    distance: FloatProperty(name="Distance (mm)", default=1.0, min=0.001)
    clamp_size: BoolProperty(name="Clamp Size", description=CLAMP_TOOLTIP, options={"SKIP_SAVE"})
    overdrive: BoolProperty(name="Overdrive", description=OVERDRIVE_TOOLTIP, options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and context.active_object is not None

    def invoke(self, context, event):
        if not self.properties.is_property_set("clamp_size"):
            self.clamp_size = context.scene.cad_workbench_fillet_options.clamp_size
        if not self.properties.is_property_set("overdrive"):
            self.overdrive = context.scene.cad_workbench_fillet_options.overdrive
        obj = bpy.data.objects.get(self.target)
        if self.target:
            if obj is None or CHAMFER_KEY not in obj:
                return {"CANCELLED"}
            settings = settings_for(obj)
            self.edge, self.distance = settings["edge"], settings["distance"]
            self.overdrive = settings.get("overdrive", False)
            self.edge_set = json.dumps(settings["edges"]) if settings.get("edges") else ""
        else:
            selection = context.window_manager.cad_workbench_selection
            if selection.body != context.active_object or selection.picked_kind != "EDGE" or not selection.index:
                self.report({"INFO"}, "Select a CAD edge to chamfer.")
                return {"CANCELLED"}
            self.edge = selection.index
            self.edge_set = json.dumps(selection.edge_indices) if len(selection.edge_indices) > 1 else ""
        if operation_preview.available(context):
            displayed = obj if self.target else context.active_object
            self.source = displayed.cad_workbench_operand_a if self.target else displayed
            self.preview = operation_preview.OperationPreview(context, replace=(displayed,), matrix=displayed.matrix_world)
            self.check(context)
        return (viewport_dialog.start(self, context, None)
                or context.window_manager.invoke_props_dialog(self))

    def settings(self):
        settings = {"edge": self.edge, "distance": self.distance}
        if self.edge_set:
            settings["edges"] = json.loads(self.edge_set)
        if self.overdrive:
            settings["overdrive"] = True
        return settings

    def check(self, context):
        if preview := getattr(self, "preview", None):
            preview.queue(clamp_request(chamfer_request(self.source, self.settings()), self.clamp_size))
        return True

    def draw(self, context):
        viewport_dialog.note(self.layout, edges_caption(self.edge_set), icon="EDGESEL")
        self.layout.prop(self, "distance")
        self.layout.prop(self, "clamp_size")
        self.layout.prop(self, "overdrive")
        preview = getattr(self, "preview", None)
        draw_size_limit(self.layout, preview)
        if preview and preview.error:
            self.layout.label(text=preview.error, icon="ERROR")

    def cancel(self, context):
        if preview := getattr(self, "preview", None):
            preview.close()

    def execute(self, context):
        obj = bpy.data.objects.get(self.target) if self.target else None
        if self.target and (obj is None or CHAMFER_KEY not in obj):
            return {"CANCELLED"}
        source = obj.cad_workbench_operand_a if obj is not None else context.active_object
        if obj is not None and not self.properties.is_property_set("overdrive"):
            self.overdrive = settings_for(obj).get("overdrive", False)   # History edits pass only the size
        settings = self.settings()
        try:
            request = clamp_request(chamfer_request(source, settings), self.clamp_size)
            preview = getattr(self, "preview", None)
            result = (preview.take(request, wait=True) if preview is not None else None) or run_engine(context, request)
            settings = applied_size(settings, result)
            if obj is None:
                add_chamfer(context, source, settings, result)
            else:
                rebuild_history(context, {obj: result})
                obj[CHAMFER_KEY] = json.dumps(settings)
            context.scene.cad_workbench_fillet_options.clamp_size = self.clamp_size
            context.scene.cad_workbench_fillet_options.overdrive = self.overdrive
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        finally:
            self.cancel(context)
        return {"FINISHED"}


def register():
    bpy.utils.register_class(CADWORKBENCH_OT_chamfer)


def unregister():
    bpy.utils.unregister_class(CADWORKBENCH_OT_chamfer)
