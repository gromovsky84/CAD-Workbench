# SPDX-License-Identifier: GPL-3.0-or-later
"""Mirror a CAD solid or surface about a world plane."""

import json

import bpy
from bpy.props import EnumProperty, FloatVectorProperty, StringProperty

from . import apply_solid, cad_interaction, curves, millimeters_per_unit, rebuild_history, run_engine, solid_payload
from . import viewport_dialog


MIRROR_KEY = "cad_workbench_mirror"


def build_mirror(context, source, settings, pending=None):
    if not cad_interaction.is_body(source):
        raise ValueError("The source CAD object is missing.")
    data = (pending or {}).get(source)
    return run_engine(context, {
        "action": "MIRROR", "source": solid_payload(context, source, data["brep"] if data else None),
        **settings,
    })


class CADWORKBENCH_OT_mirror(viewport_dialog.ViewportDialog, bpy.types.Operator):
    bl_idname = "cad_workbench.mirror"
    bl_label = "Mirror"
    bl_description = "Create a mirrored CAD copy across an XY, XZ or YZ plane through the 3D Cursor"
    bl_options = {"UNDO"}

    target: StringProperty(options={"HIDDEN"})
    source: StringProperty(options={"HIDDEN"})
    plane: EnumProperty(items=[(plane, plane, "") for plane in ("XY", "XZ", "YZ")], default="YZ", name="Plane")
    origin: FloatVectorProperty(name="Plane Origin (mm)", size=3, subtype="XYZ", precision=3)

    def invoke(self, context, event):
        if self.target:
            obj = bpy.data.objects.get(self.target)
            if obj is None or MIRROR_KEY not in obj:
                return {"CANCELLED"}
            settings = json.loads(obj[MIRROR_KEY])
            self.plane, self.origin = settings["plane"], settings["origin"]
        else:
            obj = context.active_object
            if not cad_interaction.is_body(obj):
                return {"CANCELLED"}
            self.source = obj.name
            self.origin = context.scene.cursor.location * millimeters_per_unit(context.scene)
        return (viewport_dialog.start(self, context, None)
                or context.window_manager.invoke_props_dialog(self))

    def draw(self, context):
        self.layout.prop(self, "plane", expand=True)
        self.layout.prop(self, "origin")

    def execute(self, context):
        obj = bpy.data.objects.get(self.target) if self.target else None
        if self.target and (obj is None or MIRROR_KEY not in obj):
            return {"CANCELLED"}
        if obj is not None:
            previous = json.loads(obj[MIRROR_KEY])
            if not self.properties.is_property_set("plane"):
                self.plane = previous["plane"]
            if not self.properties.is_property_set("origin"):
                self.origin = previous["origin"]
        source = obj.cad_workbench_operand_a if obj else (
            bpy.data.objects.get(self.source) if self.source else context.active_object
        )
        origin = self.origin if self.properties.is_property_set("origin") else (
            context.scene.cursor.location * millimeters_per_unit(context.scene)
        )
        settings = {"plane": self.plane, "origin": list(origin)}
        try:
            result = build_mirror(context, source, settings)
            if obj is None:
                obj = apply_solid(context, "CAD Mirror", result)
                obj.cad_workbench_operand_a = source
            else:
                rebuild_history(context, {obj: result})
            obj[MIRROR_KEY] = json.dumps(settings)
            cad_interaction.clear_selection(context)
        except curves.ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


def register():
    bpy.utils.register_class(CADWORKBENCH_OT_mirror)


def unregister():
    bpy.utils.unregister_class(CADWORKBENCH_OT_mirror)
