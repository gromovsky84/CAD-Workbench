# SPDX-License-Identifier: GPL-3.0-or-later
"""Cylinder face picking, direct manipulation, and editable operation history."""

import json
import math
import subprocess

import bpy
from bpy.props import EnumProperty, FloatProperty, FloatVectorProperty, IntProperty, PointerProperty, StringProperty
from bpy_extras import view3d_utils
from mathutils import Vector

from . import (
    DIMENSIONS_KEY,
    DIRECT_KEY,
    ORIGIN_KEY,
    PRIMITIVE_KEY,
    WORKSPACE_KEY,
    build_primitive,
    cylinder_dimensions,
    direct_steps,
    millimeters_per_unit,
    rebuild_history,
)
from . import viewport_dialog


FACE_KINDS = (
    ("TOP", "Top face", "Move the upper cap"),
    ("BOTTOM", "Bottom face", "Move the lower cap"),
    ("RADIUS", "Cylindrical face", "Change the cylinder radius"),
)
FACE_MODES = {kind: label for kind, label, _ in FACE_KINDS}
EDIT_LABELS = {
    "TOP": "Move top face",
    "BOTTOM": "Move bottom face",
    "RADIUS": "Change radius",
}
FACE_HANDLE_COLOR = (1.0, 0.79, 0.31)
FACE_HANDLE_HIGHLIGHT = (1.0, 0.95, 0.73)


_offset_drag = None   # the running drag of the cylinder's face arrow


def pin_arrow(arrow):
    """Leave the arrow's place to draw_prepare(). Blender's arrow gizmo adds the pointer's travel to it and never
    clears that after a drag, so the arrow stayed away from its size and jumped back when it was taken again."""
    arrow.target_set_handler("offset", get=lambda: 0.0, set=lambda value: None)


def active_cylinder(context):
    obj = context.active_object
    if (
        context.mode == "OBJECT"
        and obj is not None
        and obj.get(PRIMITIVE_KEY) == "CYLINDER"
    ):
        return obj
    return None


def selected_cylinder_face(context):
    obj = active_cylinder(context)
    face = context.window_manager.cad_workbench_face
    return face if obj is not None and obj.select_get() and face.object_name == obj.name else None


def own_cylinder(obj):
    """((radius, height), bottom) in mm, the bottom measured from the object's own origin."""
    dimensions, bottom = cylinder_dimensions(obj[DIMENSIONS_KEY], direct_steps(obj))
    return dimensions, bottom - (obj[ORIGIN_KEY][2] if ORIGIN_KEY in obj else 0.0)


def update_cylinder(context, obj, steps):
    result = build_primitive(context, "CYLINDER", obj[DIMENSIONS_KEY], steps)
    rebuild_history(context, {obj: result})
    obj[DIRECT_KEY] = json.dumps(steps)


def offset_axis(face):
    if face.kind == "RADIUS":
        return Vector((*face.radial[:2], 0.0))
    return Vector((0.0, 0.0, 1.0))


def handle_location(context, obj, face):
    dimensions, bottom = own_cylinder(obj)
    radius, height = dimensions
    scale = millimeters_per_unit(context.scene)
    if face.kind == "TOP":
        position = Vector((0, 0, bottom + height))
    elif face.kind == "BOTTOM":
        position = Vector((0, 0, bottom))
    else:
        position = offset_axis(face) * radius
        position.z = bottom + height * face.height_fraction
    return obj.matrix_world @ (position / scale)


def radial_handle(context, obj, center, cylinder_axis, radial):
    matrix = obj.matrix_world
    linear = matrix.to_3x3()
    view = context.region_data
    point = matrix @ (center + radial)
    eye = ((view.view_matrix.inverted().translation - point).normalized() if view.is_perspective
           else view.view_rotation @ Vector((0, 0, 1)))
    if (linear @ radial).normalized().dot(eye) > 0.88:
        # Keep a center click usable by putting the radial handle on the visible flank.
        tangent = cylinder_axis.cross(radial).normalized() * radial.length
        if (linear @ tangent).dot(view.view_rotation @ Vector((1, 0, 0))) < 0:
            tangent.negate()
        angle = math.radians(52)
        radial = radial * math.cos(angle) + tangent * math.sin(angle)
        point = matrix @ (center + radial)
    return point, linear @ radial.normalized()


def cylinder_handle_pose(context, obj, face):
    point = handle_location(context, obj, face)
    axis = offset_axis(face)
    if face.kind != "RADIUS":
        return point, obj.matrix_world.to_3x3() @ axis
    (radius, height), bottom = own_cylinder(obj)
    scale = millimeters_per_unit(context.scene)
    center = Vector((0, 0, (bottom + height * face.height_fraction) / scale))
    return radial_handle(context, obj, center, Vector((0, 0, 1)), axis * (radius / scale))


class CADWORKBENCH_PG_face(bpy.types.PropertyGroup):
    object_name: StringProperty(options={"SKIP_SAVE"})
    kind: EnumProperty(items=FACE_KINDS, options={"SKIP_SAVE"})
    radial: FloatVectorProperty(size=2, default=(1.0, 0.0), options={"SKIP_SAVE"})
    height_fraction: FloatProperty(default=0.5, options={"SKIP_SAVE"})


def set_cylinder_face(context, obj, point, normal, surface_type=None):
    face = context.window_manager.cad_workbench_face
    face.object_name = obj.name
    if surface_type == "Plane" or (surface_type is None and abs(normal.z) > 0.95):
        face.kind = "TOP" if normal.z > 0 else "BOTTOM"
    else:
        face.kind = "RADIUS"
        face.radial = Vector((point.x, point.y)).normalized()
        (_, height), bottom = own_cylinder(obj)
        fraction = (point.z * millimeters_per_unit(context.scene) - bottom) / height
        face.height_fraction = max(0.0, min(1.0, fraction))


class CADWORKBENCH_OT_pick_face(bpy.types.Operator):
    bl_idname = "cad_workbench.pick_face"
    bl_label = "Pick Cylinder Face"
    bl_description = "Click a cap or the curved face to place the CAD handle"

    @classmethod
    def poll(cls, context):
        return context.area and context.area.type == "VIEW_3D" and active_cylinder(context) is not None

    def invoke(self, context, event):
        context.area.header_text_set("Click a cylinder face. Esc cancels.")
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type in {"ESC", "RIGHTMOUSE"}:
            context.area.header_text_set(None)
            return {"CANCELLED"}
        if event.type != "LEFTMOUSE" or event.value != "PRESS":
            return {"RUNNING_MODAL"}

        obj = active_cylinder(context)
        if obj is None:
            context.area.header_text_set(None)
            return {"CANCELLED"}
        region = next(region for region in context.area.regions if region.type == "WINDOW")
        coord = (event.mouse_x - region.x, event.mouse_y - region.y)
        if not (0 <= coord[0] < region.width and 0 <= coord[1] < region.height):
            return {"RUNNING_MODAL"}
        region_3d = context.space_data.region_3d
        from . import viewport
        origin, ray = viewport.mouse_ray(region, region_3d, coord)
        hit = viewport.ray_cast(obj, viewport.geometry(context, obj), origin, ray)
        if hit is None:
            return {"RUNNING_MODAL"}

        _, _, point, normal, _ = hit
        set_cylinder_face(context, obj, point, normal)
        context.area.header_text_set(None)
        context.area.tag_redraw()
        return {"FINISHED"}


class CADWORKBENCH_OT_face_offset(bpy.types.Operator):
    bl_idname = "cad_workbench.face_offset"
    bl_label = "Offset CAD Face"
    bl_options = {"UNDO"}

    target: StringProperty(options={"HIDDEN"})
    index: IntProperty(default=-1, options={"HIDDEN"})
    kind: EnumProperty(items=FACE_KINDS, options={"HIDDEN"})
    distance: FloatProperty(name="Offset (mm)", default=0.0)
    diameter: FloatProperty(name="Diameter (mm)", min=0.0021, precision=3)
    drag: bpy.props.BoolProperty(options={"HIDDEN"})

    @classmethod
    def description(cls, context, properties):
        face = selected_cylinder_face(context)
        if properties.kind == "RADIUS" or (properties.drag and face and face.kind == "RADIUS"):
            return "Change the cylinder diameter while keeping its height"
        return "Offset the selected cylinder face"

    def invoke(self, context, event):
        from . import cad_interaction

        if self.drag and cad_interaction.body_double_click(context, event, event.shift):
            return bpy.ops.cad_workbench.select_topology("INVOKE_DEFAULT", extend=event.shift, body_click=True)
        face = context.window_manager.cad_workbench_face
        obj = bpy.data.objects.get(self.target) if self.target else active_cylinder(context)
        if obj is None or obj.get(PRIMITIVE_KEY) != "CYLINDER":
            return {"CANCELLED"}
        self.target = obj.name
        steps = direct_steps(obj)
        if self.index >= 0:
            if self.index >= len(steps):
                return {"CANCELLED"}
            self.kind, self.distance = steps[self.index]
        else:
            self.kind = face.kind
        if not self.drag:
            if self.kind == "RADIUS" and self.index < 0:
                self.diameter = 2 * cylinder_dimensions(obj[DIMENSIONS_KEY], steps)[0][0]
            return (viewport_dialog.start(self, context, None)
                    or context.window_manager.invoke_props_dialog(self))

        from . import cad_ui, snapping, viewport
        geometry = viewport.geometry(context, obj)
        if geometry is None:
            return {"CANCELLED"}
        self.vertices = geometry.vertices
        self.preview = True
        self.mouse_start = Vector((event.mouse_x, event.mouse_y))
        self.typed = ""
        point, world_axis = cylinder_handle_pose(context, obj, face)
        self.scale = millimeters_per_unit(context.scene)
        self.snap_origin = point
        self.snap_axis, self.snap_unit = snapping.face_snap_axis(obj.matrix_world, offset_axis(face), self.scale)
        self.snap_pointer = None
        (self.radius, self.height), self.bottom = own_cylinder(obj)
        test_distance = max(self.radius, self.height)
        end = point + world_axis * (test_distance / self.scale)
        first = view3d_utils.location_3d_to_region_2d(context.region, context.region_data, point)
        last = view3d_utils.location_3d_to_region_2d(context.region, context.region_data, end)
        if first is not None and last is not None and (last - first).length > 4:
            axis = last - first
            self.screen_to_mm = axis * (test_distance / axis.length_squared)
        else:
            self.screen_to_mm = Vector((0.0, test_distance / 100.0))
        cad_ui.set_active_tool(context, EDIT_LABELS[self.kind])
        self.distance = 0.0
        global _offset_drag
        _offset_drag = self
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def draw(self, context):
        if self.kind == "RADIUS" and self.index < 0:
            self.layout.prop(self, "diameter")
        else:
            self.layout.label(text=EDIT_LABELS[self.kind])
            self.layout.prop(self, "distance")

    def preview_offset(self, context):
        distance = self.distance
        from . import viewport
        coords = []
        for co in self.vertices:
            x, y, z = co
            if self.kind == "RADIUS":
                factor = max(self.radius + distance, 0.001) / self.radius
                x *= factor
                y *= factor
            else:
                limit = self.height - 0.001
                if self.kind == "TOP":
                    offset = max(distance, -limit) * (z * self.scale - self.bottom) / self.height
                else:
                    offset = min(distance, limit) * (1.0 - (z * self.scale - self.bottom) / self.height)
                z += offset / self.scale
            coords.append(Vector((x, y, z)))
        obj = bpy.data.objects.get(self.target)
        if obj is not None:
            viewport.deform(obj, coords)
        label = (f"Diameter   {2 * max(self.radius + distance, 0.001):.3f} mm" if self.kind == "RADIUS"
                 else f"{EDIT_LABELS[self.kind]}   {distance:.3f} mm")
        context.area.header_text_set(label)
        context.area.tag_redraw()

    def finish_preview(self, context):
        if not self.preview:
            return
        from . import cad_ui, snapping, viewport
        global _offset_drag
        _offset_drag = None
        snapping.show_axis_cue(context)
        context.area.header_text_set(None)
        cad_ui.set_active_tool(context)
        obj = bpy.data.objects.get(self.target)
        if obj is not None:
            viewport.deform(obj)
        self.preview = False

    def modal(self, context, event):
        if (panel_result := viewport_dialog.forward(self, context, event)) is not None:
            return panel_result
        if event.type in {"ESC", "RIGHTMOUSE"}:
            self.finish_preview(context)
            return {"CANCELLED"}
        if (event.type == "LEFTMOUSE" and event.value == "RELEASE") or (
            event.type in {"RET", "NUMPAD_ENTER"} and event.value == "PRESS"
        ):
            pointer = event if event.type == "LEFTMOUSE" else self.snap_pointer
            if not self.typed and pointer is not None:
                self.measure_drag(context, pointer, exact=True)
            self.finish_preview(context)
            return self.execute(context)

        if event.type == "MOUSEMOVE" or (self.kind != "RADIUS"
                and event.type in {"LEFT_ALT", "RIGHT_ALT", "LEFT_CTRL", "RIGHT_CTRL"}):
            if not self.typed:
                self.measure_drag(context, event)
        elif event.value == "PRESS" and event.type == "BACK_SPACE":
            self.typed = self.typed[:-1]
        elif event.value == "PRESS" and event.unicode and event.unicode in "0123456789.,+-":
            self.typed += event.unicode.replace(",", ".")
        else:
            return {"RUNNING_MODAL"}
        if self.typed:
            from . import snapping

            snapping.show_axis_cue(context)
            try:
                typed_distance = float(self.typed)
                if math.isfinite(typed_distance):
                    self.distance = typed_distance
            except ValueError:
                pass
        self.preview_offset(context)
        return {"RUNNING_MODAL"}

    def measure_drag(self, context, event, *, exact=False):
        from . import snapping

        event = snapping.fine_event(self, event, self.mouse_start)
        mouse = Vector((event.mouse_x, event.mouse_y))
        self.distance = (mouse - self.mouse_start).dot(self.screen_to_mm)
        if self.kind != "RADIUS":
            from . import snapping

            if not exact:
                self.snap_pointer = snapping.pointer_event(event)
            self.distance = snapping.face_offset(context, event, self.snap_origin, self.snap_axis,
                                                 self.snap_unit, self.distance, exact=exact)

    def cancel(self, context):
        if self.drag and hasattr(self, "preview"):
            self.finish_preview(context)

    def execute(self, context):
        obj = bpy.data.objects.get(self.target)
        if obj is None or obj.get(PRIMITIVE_KEY) != "CYLINDER":
            return {"CANCELLED"}
        steps = direct_steps(obj)
        if self.kind == "RADIUS" and self.index < 0 and not self.drag and self.properties.is_property_set("diameter"):
            self.distance = self.diameter / 2 - cylinder_dimensions(obj[DIMENSIONS_KEY], steps)[0][0]
        if self.index >= 0:
            if self.index >= len(steps):
                return {"CANCELLED"}
            steps[self.index] = (self.kind, self.distance)
        elif abs(self.distance) > 1e-6:
            steps.append((self.kind, self.distance))
        else:
            return {"CANCELLED"}
        try:
            update_cylinder(context, obj, steps)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


class CADWORKBENCH_GGT_face(bpy.types.GizmoGroup):
    bl_idname = "CADWORKBENCH_GGT_face"
    bl_label = "CAD Face Offset"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_options = {"3D", "PERSISTENT"}

    @classmethod
    def poll(cls, context):
        from . import cad_ui, move_topology

        return bool(context.workspace.get(WORKSPACE_KEY) and selected_cylinder_face(context)
                    and move_topology.cutout_pin(context) is None
                    and not cad_ui.menu_is_open(context)
                    and cad_ui.active_tool_label(context) not in {"Extrude Face", "Split Face", "Edit Surface", "Move Vertex",
                                                                     "Move Cutout"})

    def setup(self, context):
        arrow = self.gizmos.new("GIZMO_GT_arrow_3d")
        arrow.target_set_operator(CADWORKBENCH_OT_face_offset.bl_idname).drag = True
        arrow.color = FACE_HANDLE_COLOR
        arrow.color_highlight = FACE_HANDLE_HIGHLIGHT
        arrow.alpha = 1.0
        arrow.alpha_highlight = 1.0
        arrow.scale_basis = 0.85
        arrow.line_width = 3
        pin_arrow(arrow)
        self.arrow = arrow

    def draw_prepare(self, context):
        obj = active_cylinder(context)
        face = context.window_manager.cad_workbench_face
        point, axis = cylinder_handle_pose(context, obj, face)
        try:
            if _offset_drag is not None and _offset_drag.target == obj.name:
                point = point + axis * (_offset_drag.distance / millimeters_per_unit(context.scene))
        except ReferenceError:
            pass
        rotation = axis.normalized().to_track_quat("Z", "Y")
        matrix = rotation.to_matrix().to_4x4()
        matrix.translation = point
        self.arrow.matrix_basis = matrix


CLASSES = (
    CADWORKBENCH_PG_face,
    CADWORKBENCH_OT_pick_face,
    CADWORKBENCH_OT_face_offset,
    CADWORKBENCH_GGT_face,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.cad_workbench_face = PointerProperty(type=CADWORKBENCH_PG_face)


def unregister():
    del bpy.types.WindowManager.cad_workbench_face
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
