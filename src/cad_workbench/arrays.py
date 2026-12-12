# SPDX-License-Identifier: GPL-3.0-or-later
"""Parametric arrays along an exact curve or on a CAD face."""

import json
import subprocess

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty, StringProperty
from mathutils import Vector

from . import BREP_KEY, apply_solid, cad_matrix, hide_history_source, millimeters_per_unit, operands, rebuild_history, run_engine, solid_payload
from .curves import is_profile, profile_payload
from . import operation_preview, viewport
from . import viewport_dialog


ARRAY_KEY = "cad_workbench_array"
ARRAY_TYPES = (
    ("CURVE", "Curve Array", "Distribute copies by arc length along a curve"),
    ("SURFACE", "Surface Array", "Distribute copies over the selected CAD face"),
    ("RADIAL", "Radial Array", "Distribute copies around a center"),
    ("RECTANGULAR", "Rectangular Array", "Distribute copies in one or two directions"),
)
SPATIAL_ARRAYS = {"RADIAL", "RECTANGULAR"}
DISTRIBUTIONS = (("TOTAL", "Total", "Set the full span"), ("STEP", "Spacing", "Set the step between copies"))
PLACEMENTS = (("FREE", "Free", "Use a world axis"), ("SURFACE", "On Surface", "Use the selected face"))
ERRORS = (OSError, ValueError, subprocess.SubprocessError)
SURFACE_DEFAULTS = {"margin_u": 0.0, "margin_v": 0.0, "normal_offset": 0.0}
SURFACE_LABELS = {"face": "Face Select", "columns": "Copies Across Face (U)", "rows": "Copies Along Face (V)"}
_target_faces = {}


def nice_rate(rate):
    """The nearest 1, 2 or 5 x 10^n at or below rate (0.01 at least), so dragged values stay round."""
    from math import floor, log10

    if not rate > .01:
        return .01
    power = 10 ** floor(log10(rate))
    return next(step * power for step in (5, 2, 1) if step * power <= rate)


def array_settings(obj):
    settings = json.loads(obj[ARRAY_KEY])
    return {**SURFACE_DEFAULTS, **settings} if settings["kind"] == "SURFACE" else settings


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


def spatial_inputs(context, kind):
    if context.mode != "OBJECT":
        return None, None
    selected = context.selected_objects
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
            raise ValueError("The array target CAD face is missing.")
        target_payload = geometry_payload(target)
    else:
        target_payload = None
    return {
        "action": f"{settings['kind']}_ARRAY", "source": geometry_payload(source),
        "target": target_payload, "settings": settings,
    }


def build_array(context, source, target, settings, pending=None, changed_profiles=None):
    return run_engine(context, array_request(context, source, target, settings, pending, changed_profiles))


class CADWORKBENCH_OT_array(viewport_dialog.ViewportDialog, bpy.types.Operator):
    bl_idname = "cad_workbench.array"
    bl_label = "CAD Array"
    bl_options = {"UNDO"}

    kind: EnumProperty(items=ARRAY_TYPES)
    count: IntProperty(name="Copies", min=1, max=200, default=5)
    columns: IntProperty(name=SURFACE_LABELS["columns"], min=1, max=200, default=4,
                         description="Copies across the face in its U direction, around the curve on a cylinder")
    rows: IntProperty(name=SURFACE_LABELS["rows"], min=1, max=200, default=3,
                      description="Copies along the face in its V direction, along the axis on a cylinder")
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
    distance_u: FloatProperty(name="Distance 1 (mm)", default=100)
    distance_v: FloatProperty(name="Distance 2 (mm)", default=100)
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
        if obj is None and self.kind == "RADIAL" and not self.is_property_set("center"):
            self.center = context.scene.cursor.location * millimeters_per_unit(context.scene)
        if obj is None and self.kind == "RADIAL" and not self.is_property_set("placement") and self.target_object:
            self.placement = "SURFACE"
        if self.source_object is None:
            self.report({"INFO"}, "Select a copy source and an active target.")
            return {"CANCELLED"}
        if operation_preview.available(context):
            self.preview = operation_preview.OperationPreview(
                context, replace=(obj,) if obj is not None else (), matrix=obj.matrix_world if obj is not None else None,
            )
            self.check(context)
        return (viewport_dialog.start(self, context, dict((key, label) for key, label, _ in ARRAY_TYPES)[self.kind])
                or context.window_manager.invoke_props_dialog(self, title=dict((key, label) for key, label, _ in ARRAY_TYPES)[self.kind]))

    def settings(self):
        settings = {"kind": self.kind, "align": self.align}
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
            settings.update(columns=self.columns, rows=self.rows, distribution=self.distribution,
                            direction_u=list(self.direction_u), direction_v=list(self.direction_v),
                            distance_u=self.distance_u, distance_v=self.distance_v)
        return settings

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
                preview.queue(array_request(context, self.source_object, self.target_object, self.settings()))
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
            for index, (count, direction, distance) in enumerate(
                    (("columns", "direction_u", "distance_u"), ("rows", "direction_v", "distance_v")), 1):
                self.layout.prop(self, count, text=f"Count {index}")
                if getattr(self, count) > 1:
                    self.layout.prop(self, direction)
                    label = "Total Length" if self.distribution == "TOTAL" else "Step"
                    self.layout.prop(self, distance, text=f"{label} {index} (mm)")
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
            request = array_request(context, source, target, settings)
            preview = getattr(self, "preview", None)
            result = (preview.take(request) if preview is not None else None) or run_engine(context, request)
            if obj is None:
                name = "CAD " + dict((key, label) for key, label, _ in ARRAY_TYPES)[self.kind]
                obj = apply_solid(context, name, result)
                obj.cad_workbench_operand_a = source
                obj.cad_workbench_operand_b = target
                if self.kind in SPATIAL_ARRAYS:
                    hide_history_source(context, source)
            else:
                rebuild_history(context, {obj: result})
            obj[ARRAY_KEY] = json.dumps(settings)
        except ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        finally:
            self.cancel(context)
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
        _, self.target = spatial_inputs(context, "RADIAL")
        self.on_surface = self.target is not None
        self.plane = primitive_draw.workplane(context)
        self.update_header()
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def update_header(self):
        mode = "On Surface" if self.on_surface else "Free"
        shortcut = " · S switches placement" if self.target else ""
        self.area.header_text_set(f"Radial Array · {mode} · Pick center or Enter for cursor{shortcut}")

    def cancel(self, context):
        from . import snapping

        show_face(self.area)
        snapping.show_axis_cue(context)
        self.area.header_text_set(None)

    def modal(self, context, event):
        from . import cad_interaction, curves, snapping

        pressed = event.value == "PRESS"
        if (context.area != self.area or context.scene != self.scene
                or (pressed and event.type in {"ESC", "RIGHTMOUSE"})):
            self.cancel(context)
            return {"CANCELLED"}
        if self.target is not None and pressed and event.type == "S":
            self.on_surface = not self.on_surface
            self.update_header()
            show_face(self.area)
            return {"RUNNING_MODAL"}
        if context.region_data is None:
            return {"PASS_THROUGH"}
        accept = pressed and event.type in {"LEFTMOUSE", "RET", "NUMPAD_ENTER"}
        if not accept and event.type != "MOUSEMOVE":
            return {"PASS_THROUGH"}
        scale = millimeters_per_unit(context.scene)
        face, point = 1, None
        if self.on_surface:
            model = viewport.geometry(context, self.target)
            pixel = (event.mouse_x - context.region.x, event.mouse_y - context.region.y)
            if model is not None:
                clamp = cad_interaction.pick_clamp(context, [(self.target, model)])
                ray = viewport.mouse_ray(context.region, context.region_data, pixel, clamp=clamp)
                hit = viewport.ray_cast(self.target, model, *ray)
                if hit:
                    face, point = hit[-1], self.target.matrix_world @ hit[2]
                show_face(self.area, self.target, face if point is not None else 0)
        else:
            hit = snapping.spatial_hit(context, event, exact=accept, visible_only=True,
                                       active=snapping.GEOMETRY_MODES | {"FACE"})
            if hit:
                point = hit[0]
            elif (raw := curves.plane_point(context, event, self.plane)) is not None:
                point = self.plane @ (Vector(raw) / scale)
        snapping.show_axis_cue(context, point, "Array Center")
        if accept and event.type != "LEFTMOUSE":
            point = context.scene.cursor.location
        if not accept or point is None:
            return {"RUNNING_MODAL"}
        self.cancel(context)
        result = bpy.ops.cad_workbench.array("INVOKE_DEFAULT", kind="RADIAL", center=point * scale,
                                             placement="SURFACE" if self.on_surface else "FREE", face=face)
        return {"FINISHED"} if "RUNNING_MODAL" in result else result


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


CLASSES = (CADWORKBENCH_OT_array, CADWORKBENCH_OT_pick_array_face, CADWORKBENCH_OT_pick_radial_center)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    _target_faces.clear()
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
