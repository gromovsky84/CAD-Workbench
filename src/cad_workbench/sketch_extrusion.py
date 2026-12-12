# SPDX-License-Identifier: GPL-3.0-or-later
"""Interactive extrusion for selected CAD faces and filled sketches."""

from itertools import pairwise
from math import isfinite, radians
from time import monotonic

import bpy
from bpy.props import BoolProperty
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Quaternion, Vector

from . import BREP_KEY, millimeters_per_unit, run_engine, start_engine_request
from . import cad_interaction, curves, face_tools, sketch_editor, sketch_ops, snapping, viewport


PREVIEW_IDLE = 0.10
_outlines = {}


def outline_lines(area):
    return _outlines.get(area.as_pointer(), ())


def outline_paths(model, faces, matrix, scale, along_normal):
    paths = []
    for face in faces:
        normal = model.face_normal(face) if along_normal else Vector((0, 0, 1))
        direction = (matrix.to_3x3() @ normal) / scale
        for edge in model.face_edges[face - 1]:
            if not 1 <= edge <= len(model.edges) or edge in model.seam_edges:
                continue
            path = [matrix @ point for point in model.edges[edge - 1]]
            if len(path) > 1:
                paths.append((path, direction))
    return paths


def solid_target(context):
    picked = face_tools.selected_face(context, multiple=True)
    if picked is None or curves.REGION_KEY in picked[0]:
        return None
    obj, selection = picked
    model = viewport.geometry(context, obj)
    center = model.region_anchor(selection.index)
    if center is None:
        return None
    if model.types[selection.index - 1] == "Plane":
        normal = Vector(selection.axis)
    else:
        # A curved face extrudes along its mean normal, the same one the engine uses.
        normal = model.extrusion_normal(selection.index)
        if normal is None:
            return None
    return obj, selection.index, obj.matrix_world @ center, normal


def target(context):
    if not cad_interaction.in_workspace(context) or context.mode != "OBJECT" or context.region_data is None:
        return None
    from . import cad_ui

    if cad_ui.menu_is_open(context) or cad_ui.active_tool_label(context) not in {"", "Sketch", "CAD Select", "Extrude Sketch"}:
        return None
    editing = sketch_editor.session(context)
    if editing is not None:
        obj, model, face = editing.anchor, editing.geometry, editing.selected
    else:
        obj = context.active_object
        if obj is None or curves.REGION_KEY not in obj or not obj.select_get() or obj.hide_get():
            return None
        model = viewport.geometry(context, obj)
        selection = context.window_manager.cad_workbench_selection
        if selection.body == obj and len(selection.face_indices) > 1:
            return None
        face = selection.index if selection.body == obj and selection.single_face else 0
    if obj is None or model is None or not obj.visible_get(viewport=context.space_data):
        return None
    if not face:
        faces = set(model.faces)
        if len(faces) != 1:
            return None
        face = faces.pop()
    point = model.region_anchor(face)
    return (obj, face, obj.matrix_world @ point, Vector((0, 0, 1))) if point is not None else None


def axes(context, obj, local_normal):
    normal = obj.matrix_world.to_3x3() @ local_normal
    view = context.region_data.view_rotation
    facing = normal.normalized().dot(view @ Vector((0, 0, 1)))
    head_on = abs(facing) > 0.98
    axis = view @ Vector((0, normal.length * (1 if facing > 0 else -1), 0)) if head_on else normal
    return axis, head_on


class CADWORKBENCH_OT_drag_extrusion(bpy.types.Operator):
    bl_idname = "cad_workbench.drag_extrusion"
    bl_label = "Extrude Face"
    bl_description = "Extrude selected faces along their normals. Hold Ctrl to snap"
    bl_options = {"UNDO", "INTERNAL"}
    solid_face: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})
    click_confirm: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})
    join: BoolProperty(name="Join", default=True, options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return cad_interaction.in_workspace(context) and context.region_data is not None and context.mode == "OBJECT"

    def invoke(self, context, event):
        from . import cad_ui

        picked = solid_target(context) if self.solid_face else target(context)
        if picked is None:
            return {"CANCELLED"}
        self.obj, self.face, point, local_normal = picked
        self.label = "Extrude Face" if self.solid_face else "Extrude Sketch"
        self.faces = (self.face,)
        selection = context.window_manager.cad_workbench_selection
        if self.solid_face:
            self.faces += tuple(face for face in selection.face_indices if face != self.face)
        self.editing = sketch_editor.session(context)
        self.region_data = context.region_data
        self.area = context.area
        self.revision = self.editing.revision if self.editing else None
        self.regions = self.editing.result if self.editing else None
        self.brep = self.regions["brep"] if self.editing else self.obj[BREP_KEY]
        self.base = sketch_ops.extrusion_base(self.obj, along_normal=self.solid_face,
                                             anchor=self.obj if self.editing else None)
        self.base_brep = self.base[BREP_KEY] if self.base is not None else None
        direction, head_on = axes(context, self.obj, local_normal)
        scale = millimeters_per_unit(context.scene)
        model = self.editing.geometry if self.editing else viewport.geometry(context, self.obj)
        self.paths = outline_paths(model, self.faces, self.obj.matrix_world, scale, self.solid_face)
        self.snap_origin = point
        self.snap_axis, self.snap_unit = snapping.face_snap_axis(self.obj.matrix_world, local_normal, scale)
        start = location_3d_to_region_2d(context.region, self.region_data, point)
        last = location_3d_to_region_2d(context.region, self.region_data, point + direction / scale)
        if start is None or last is None or (last - start).length_squared < 1e-8:
            return {"CANCELLED"}
        self.mm_per_pixel = (last - start) / (last - start).length_squared
        self.start_mouse = Vector((event.mouse_x, event.mouse_y))
        self.restore_rotation = self.region_data.view_rotation.copy() if head_on else None
        if head_on:
            self.region_data.view_rotation @= Quaternion((1, 0, 0), radians(28))
        self.distance = 0.0
        self.typed = ""
        self.job = self.preview = None
        self.requested = None
        self.job_parameters = None
        self.pointer = None
        self.changed_at = monotonic()
        self.timer = context.window_manager.event_timer_add(0.025, window=context.window)
        cad_ui.set_active_tool(context, self.label)
        self.update_header(context)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def parameters(self):
        return self.distance, self.base if self.join else None

    def request(self, context):
        distance, base = self.parameters()
        return sketch_ops.face_extrusion_request(context, self.obj, self.face, distance, brep=self.brep,
                                                 along_normal=self.solid_face, join_target=base,
                                                 faces=self.faces if len(self.faces) > 1 else ())

    def show_preview(self, geometry=None):
        base = self.parameters()[1]
        viewport.face_extrusion_preview(self.area, self.obj, geometry if self.solid_face or base else None,
                                        replace=base)
        if not self.solid_face:
            viewport.feature_preview(self.obj, None if base else geometry)

    def show_outline(self):
        key = self.area.as_pointer()
        if abs(self.distance) < 0.001 or not self.paths:
            _outlines.pop(key, None)
            return
        lines = []
        for path, direction in self.paths:
            shift = direction * self.distance
            lifted = [point + shift for point in path]
            lines.extend(point for pair in pairwise(lifted) for point in pair)
            lines.extend((path[0], lifted[0], path[-1], lifted[-1]))
        _outlines[key] = lines

    def update_header(self, context):
        mode = ""
        if self.base is not None:
            mode = "   ·   Join (J)" if self.join else "   ·   New Body (J)"
        count = f" · {len(self.faces)} faces" if len(self.faces) > 1 else ""
        context.area.header_text_set(f"{self.label}{count}   {self.distance:.2f} mm{mode}")

    def measure(self, context, event, *, exact=False):
        event = snapping.fine_event(self, event, self.start_mouse)
        mouse = Vector((event.mouse_x, event.mouse_y))
        distance = round((mouse - self.start_mouse).dot(self.mm_per_pixel), 2)
        self.distance = snapping.face_offset(context, event, self.snap_origin, self.snap_axis,
                                             self.snap_unit, distance, exact=exact)

    def update_preview(self, context):
        parameters = self.parameters()
        if self.job is not None and self.job.ready():
            try:
                result = self.job.result()
                if self.job_parameters == parameters:
                    self.preview = parameters, result
                    self.requested = parameters
                    self.show_preview(viewport.Geometry(result, millimeters_per_unit(context.scene)))
                    _outlines.pop(self.area.as_pointer(), None)
            except curves.ERRORS as error:
                if self.job_parameters == parameters:
                    self.requested = parameters
                    self.show_preview()
                    context.area.header_text_set(str(error))
            self.job = None
            context.area.tag_redraw()
        if abs(self.distance) < 0.001:
            self.show_preview()
            self.preview = self.requested = None
        elif self.job is None and self.requested != parameters and monotonic() - self.changed_at >= PREVIEW_IDLE:
            try:
                self.job = start_engine_request(context, self.request(context))
                if self.job is not None:
                    self.job_parameters = self.requested = parameters
            except curves.ERRORS as error:
                self.requested = parameters
                context.area.header_text_set(str(error))

    def cleanup(self, context, restore_view):
        from . import cad_ui

        snapping.show_axis_cue(context)
        if self.timer is not None:
            context.window_manager.event_timer_remove(self.timer)
            self.timer = None
        if self.job is not None:
            self.job.abandoned = True
            self.job = None
        _outlines.pop(self.area.as_pointer(), None)
        self.show_preview()
        if restore_view and self.restore_rotation is not None:
            self.region_data.view_rotation = self.restore_rotation
        if context.area == self.area:
            context.area.header_text_set(None)
            cad_ui.set_active_tool(context)

    def cancel(self, context):
        if hasattr(self, "timer"):
            self.cleanup(context, restore_view=True)

    def modal(self, context, event):
        if not cad_interaction.in_workspace(context) or context.area != self.area or (
            event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS"
        ):
            self.cleanup(context, restore_view=True)
            return {"CANCELLED"}
        confirm = "PRESS" if self.solid_face or self.click_confirm else "RELEASE"
        if (event.type == "LEFTMOUSE" and event.value == confirm) or (
            event.type in {"RET", "NUMPAD_ENTER"} and event.value == "PRESS"
        ):
            pointer = event if event.type == "LEFTMOUSE" else self.pointer
            if not self.typed and pointer is not None:
                self.measure(context, pointer, exact=True)
            return self.commit(context)
        if event.type == "TIMER":
            self.update_preview(context)
            return {"RUNNING_MODAL"}
        previous = self.parameters()
        if event.type == "J" and event.value == "PRESS" and self.base is not None:
            self.join = not self.join
        elif event.type in {"MOUSEMOVE", "LEFT_ALT", "RIGHT_ALT", "LEFT_CTRL", "RIGHT_CTRL"} and not self.typed:
            self.pointer = snapping.pointer_event(event)
            self.measure(context, self.pointer)
        elif event.value == "PRESS" and event.type == "BACK_SPACE":
            self.typed = self.typed[:-1]
        elif event.value == "PRESS" and event.unicode and event.unicode in "0123456789.,+-":
            self.typed += event.unicode.replace(",", ".")
        if self.typed:
            snapping.show_axis_cue(context)
            try:
                value = float(self.typed)
                if isfinite(value):
                    self.distance = value
            except ValueError:
                pass
        if self.parameters() != previous:
            self.changed_at = monotonic()
            self.preview = self.requested = None
            self.show_preview()
            self.show_outline()
        self.update_header(context)
        context.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def commit(self, context):
        if abs(self.distance) < 0.001:
            self.cleanup(context, restore_view=True)
            return {"CANCELLED"}
        try:
            if self.editing is None and self.obj.get(BREP_KEY) != self.brep:
                raise ValueError("The source face changed during extrusion.")
            if self.editing is not None and (sketch_editor.session(context) is not self.editing
                                             or self.editing.revision != self.revision):
                raise ValueError("The sketch changed during extrusion.")
            if self.job is not None and self.job.ready():
                self.update_preview(context)
            parameters = self.parameters()
            base = parameters[1]
            if base is not None and base.get(BREP_KEY) != self.base_brep:
                raise ValueError("The receiving body changed during extrusion.")
            result = (self.preview[1] if self.preview and self.preview[0] == parameters
                      else run_engine(context, self.request(context)))
            region = sketch_editor.save_regions(context, self.editing, self.regions) if self.editing else self.obj
        except curves.ERRORS as error:
            self.cleanup(context, restore_view=True)
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.cleanup(context, restore_view=False)
        sketch_ops.add_face_extrusion(context, region, self.face, self.distance, result,
                                     sketch=not self.solid_face, along_normal=self.solid_face, join_target=base,
                                     faces=self.faces)
        if self.solid_face:
            cad_interaction.clear_selection(context)
        if self.editing:
            sketch_editor.end(context)
        return {"FINISHED"}


class CADWORKBENCH_GGT_sketch_extrusion(bpy.types.GizmoGroup):
    bl_idname = "CADWORKBENCH_GGT_sketch_extrusion"
    bl_label = "CAD Extrude Sketch"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_options = {"3D", "PERSISTENT"}

    @classmethod
    def poll(cls, context):
        from . import cad_ui

        return target(context) is not None or (
            context.area is not None and cad_ui.active_tool_label(context) == "Extrude Face"
            and solid_target(context) is not None
        )

    def setup(self, context):
        self.arrow = self.gizmos.new("GIZMO_GT_arrow_3d")
        self.arrow.target_set_operator(CADWORKBENCH_OT_drag_extrusion.bl_idname)
        self.arrow.color = (0.20, 0.82, 0.68)
        self.arrow.color_highlight = (0.52, 1.0, 0.88)
        self.arrow.alpha = self.arrow.alpha_highlight = 1.0
        self.arrow.scale_basis = 0.85
        self.arrow.use_draw_modal = True

    def draw_prepare(self, context):
        from . import cad_ui

        solid = cad_ui.active_tool_label(context) == "Extrude Face"
        picked = solid_target(context) if solid else target(context)
        self.arrow.hide_select = solid
        self.arrow.hide = picked is None
        if picked is not None:
            obj, _, point, normal = picked
            direction, _ = axes(context, obj, normal)
            matrix = direction.normalized().to_track_quat("Z", "Y").to_matrix().to_4x4()
            matrix.translation = point
            self.arrow.matrix_basis = matrix


CLASSES = (CADWORKBENCH_OT_drag_extrusion, CADWORKBENCH_GGT_sketch_extrusion)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
