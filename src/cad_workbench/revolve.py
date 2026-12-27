# SPDX-License-Identifier: GPL-3.0-or-later
"""Revolve a CAD profile about a local axis or another sketch line."""

import json

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, StringProperty
from mathutils import Vector

from . import apply_solid, cad_interaction, curves, millimeters_per_unit, operation_preview, placement, rebuild_history, run_engine
from . import step_frame, viewport_dialog


REVOLVE_KEY = "cad_workbench_revolve"
AXIS_SOURCES = (
    ("PROFILE", "Profile", "Use a local axis through the profile origin"),
    ("CURSOR", "3D Cursor", "Use a local axis through the 3D Cursor position"),
    ("LINE", "Line", "Use a selected straight profile as the axis"),
)


def available(context):
    obj = context.active_object
    return obj is not None and (curves.is_profile(obj) or REVOLVE_KEY in obj)


def line_points(context, obj, overrides=None):
    if not curves.is_profile(obj):
        return None
    profile = curves.profile_payload(context, obj, (overrides or {}).get(obj))
    segments = profile.get("segments", ())
    return segments[0] if not profile["closed"] and len(segments) == 1 and len(segments[0]) == 2 else None


def revolve_request(context, source, settings, axis_curve=None, overrides=None):
    if not curves.is_profile(source):
        raise ValueError("Select a CAD profile to revolve.")
    origin, direction = settings["origin"], curves.WORLD_AXES[settings["axis"]]
    if settings["axis_source"] == "LINE":
        points = line_points(context, axis_curve, overrides)
        if points is None or axis_curve == source:
            raise ValueError("Select a second, straight curve for the rotation axis.")
        origin, end = (curves.point_in_frame(point, placement(axis_curve), placement(source),
                                             millimeters_per_unit(context.scene)) for point in points)
        direction = Vector(end) - Vector(origin)
    return {
        "action": "REVOLVE",
        "profile": curves.profile_payload(context, source, (overrides or {}).get(source)),
        "origin": list(origin), "direction": list(direction),
        "angle": settings["angle"], "close_to_axis": settings["close_to_axis"],
    }


def build_revolve(context, obj, overrides=None):
    return run_engine(context, revolve_request(context, obj.cad_workbench_operand_a, json.loads(obj[REVOLVE_KEY]),
                                               obj.cad_workbench_operand_b, overrides))


class CADWORKBENCH_OT_revolve(viewport_dialog.ViewportDialog, bpy.types.Operator):
    bl_idname = "cad_workbench.revolve"
    bl_label = "Revolve"
    bl_description = "Revolve a curve into a CAD body or surface"
    bl_options = {"UNDO"}

    angle: FloatProperty(name="Angle (°)", default=360, min=-360, max=360)
    axis_source: EnumProperty(name="Axis From", items=AXIS_SOURCES, options={"SKIP_SAVE"})
    axis: EnumProperty(name="Profile Axis", items=[(name, name, "") for name in curves.WORLD_AXES], default="Y")
    origin: FloatVectorProperty(name="Axis Origin (mm)", size=3, subtype="XYZ", precision=3)
    close_to_axis: BoolProperty(name="Close to Axis", description="Close an open profile to the axis to create a solid")
    target: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    source: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    axis_curve: StringProperty(name="Axis Line", options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and cad_interaction.is_cad(context.active_object)

    def invoke(self, context, event):
        obj = bpy.data.objects.get(self.target) if self.target else context.active_object
        if obj is not None and REVOLVE_KEY in obj:
            self.target = obj.name
            for name, value in json.loads(obj[REVOLVE_KEY]).items():
                setattr(self, name, value)
            self.axis_curve = obj.cad_workbench_operand_b.name if obj.cad_workbench_operand_b else ""
            source = obj.cad_workbench_operand_a
        else:
            source = obj
            try:
                profiles = [peer for peer in context.selected_objects if peer != source and curves.is_profile(peer)]
                if len(profiles) == 1 and line_points(context, source) and not line_points(context, profiles[0]):
                    source, profiles = profiles[0], [source]
                if len(profiles) == 1 and line_points(context, profiles[0]):
                    self.axis_source, self.axis_curve = "LINE", profiles[0].name
            except curves.ERRORS as error:
                self.report({"ERROR"}, str(error))
                return {"CANCELLED"}
            self.origin = cursor_origin(context, source)
        if source is None or not curves.is_profile(source):
            return {"CANCELLED"}
        self.source = source.name
        if operation_preview.available(context):
            target = bpy.data.objects.get(self.target)
            self.preview = operation_preview.OperationPreview(
                context, replace=(target,) if target else (), matrix=step_frame(target) if target else source.matrix_world,
            )
            self.check(context)
        return (viewport_dialog.start(self, context, None)
                or context.window_manager.invoke_props_dialog(self, width=330))

    def settings(self, origin):
        return {
            "angle": self.angle, "axis": self.axis, "axis_source": self.axis_source,
            "origin": list(origin) if self.axis_source == "CURSOR" else [0, 0, 0],
            "close_to_axis": self.close_to_axis,
        }

    def check(self, context):
        if preview := getattr(self, "preview", None):
            try:
                request = revolve_request(context, bpy.data.objects.get(self.source), self.settings(self.origin),
                                          bpy.data.objects.get(self.axis_curve))
                preview.queue(request)
            except curves.ERRORS as error:
                preview.queue(None)
                preview.error = str(error)
        return True

    def draw(self, context):
        self.layout.prop(self, "axis_source")
        if self.axis_source == "LINE":
            self.layout.prop_search(self, "axis_curve", context.scene, "objects")
        else:
            self.layout.row(align=True).prop(self, "axis", expand=True)
            if self.axis_source == "CURSOR":
                self.layout.prop(self, "origin")
        self.layout.prop(self, "angle")
        self.layout.prop(self, "close_to_axis")
        if (preview := getattr(self, "preview", None)) and preview.error:
            self.layout.label(text=preview.error, icon="ERROR")

    def execute(self, context):
        target = bpy.data.objects.get(self.target) if self.target else None
        if self.target and (target is None or REVOLVE_KEY not in target):
            self.cancel(context)
            return {"CANCELLED"}
        if target is not None:
            for name, value in json.loads(target[REVOLVE_KEY]).items():
                if not self.properties.is_property_set(name):
                    setattr(self, name, value)
            if not self.properties.is_property_set("axis_curve") and target.cad_workbench_operand_b is not None:
                self.axis_curve = target.cad_workbench_operand_b.name
        source = target.cad_workbench_operand_a if target else (
            bpy.data.objects.get(self.source) if self.source else context.active_object
        )
        axis_curve = bpy.data.objects.get(self.axis_curve) if self.axis_source == "LINE" else None
        origin = self.origin if self.properties.is_property_set("origin") else cursor_origin(context, source)
        settings = self.settings(origin)
        try:
            request = revolve_request(context, source, settings, axis_curve)
            preview = getattr(self, "preview", None)
            result = (preview.take(request, wait=True) if preview is not None else None) or run_engine(context, request)
            if target is None:
                target = apply_solid(context, "CAD Revolve", result)
                target.parent = source
                target.cad_workbench_operand_a = source
                context.view_layer.update()
            else:
                rebuild_history(context, {target: result})
            target.cad_workbench_operand_b = axis_curve
            target[REVOLVE_KEY] = json.dumps(settings)
            cad_interaction.clear_selection(context)
        except curves.ERRORS as error:
            self.cancel(context)
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}

    def cancel(self, context):
        if preview := getattr(self, "preview", None):
            preview.close()


def cursor_origin(context, source):
    if source is None:
        return (0, 0, 0)
    return (source.matrix_world.inverted_safe() @ context.scene.cursor.location) * millimeters_per_unit(context.scene)


def register():
    bpy.utils.register_class(CADWORKBENCH_OT_revolve)


def unregister():
    bpy.utils.unregister_class(CADWORKBENCH_OT_revolve)
