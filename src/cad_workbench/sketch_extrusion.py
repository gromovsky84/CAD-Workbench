# SPDX-License-Identifier: GPL-3.0-or-later
"""Interactive extrusion for selected CAD faces and filled sketches."""

from itertools import pairwise
from math import copysign, isfinite, radians
from textwrap import wrap
from time import monotonic

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Matrix, Quaternion, Vector

from . import BREP_KEY, SURFACE_KEY, millimeters_per_unit, run_engine, start_engine_request
from . import cad_interaction, curves, face_tools, sketch_editor, sketch_ops, snapping, viewport, viewport_dialog


PREVIEW_IDLE = 0.10
_outlines = {}
_after = {}          # area pointer -> Extrude Region operator still showing its panel after the drag
_arrow_groups = {}   # area pointer -> its face-length arrow gizmo group
# Last Extrude Region mode, kept for the next multi-face extrude, and the last New Body / Same Body choice on an
# open surface (a solid starts with Same Body every time).
_region = {"mode": "REGION", "surface_body": "NEW"}
MODE_ORDER = ("SEPARATE", "REGION", "DIRECTION")
# Events that leave the panel kept open after an extrude: looking around, modifiers.
KEEPS_PANEL = {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "TRACKPADPAN", "TRACKPADZOOM", "NDOF_MOTION",
               "LEFT_SHIFT", "RIGHT_SHIFT", "LEFT_CTRL", "RIGHT_CTRL", "LEFT_ALT", "RIGHT_ALT", "OSKEY"}


def outline_lines(area):
    return _outlines.get(area.as_pointer(), ())


def vector_area(model, faces):
    """Sum of the faces' normal x area (local): the direction a set of faces faces as a whole."""
    total = Vector((0, 0, 0))
    chosen = set(faces)
    for (i, j, k), index in zip(model.triangles, model.faces):
        if index in chosen:
            a, b, c = model.vertices[i], model.vertices[j], model.vertices[k]
            total += (b - a).cross(c - a)
    return total


def miter(normals):
    """Unit offset of a point shared by faces that each move one unit along their own normal (the engine's
    region_displacement): mitred where the faces meet at an angle."""
    unique = []
    for normal in normals:
        if all(normal.dot(other) < 1 - 1e-6 for other in unique):
            unique.append(normal)
    if len(unique) >= 3:
        gram = Matrix(((0, 0, 0), (0, 0, 0), (0, 0, 0)))
        for normal in unique:
            gram += Matrix([[normal[r] * normal[c] for c in range(3)] for r in range(3)])
        if abs(gram.determinant()) > 1e-9:
            return gram.inverted() @ sum(unique, Vector((0, 0, 0)))
        unique = list(min(((a, b) for n, a in enumerate(unique) for b in unique[n + 1:]),
                          key=lambda pair: pair[0].dot(pair[1])))
    if len(unique) == 2:
        a, b = unique
        return (a + b) / (1 + a.dot(b)) if a.dot(b) > -1 + 1e-6 else a
    return unique[0]


def point_normals(model, faces):
    """Per mesh point: the normal of each selected face that touches it (curved faces: the local normal)."""
    chosen, found = set(faces), {}
    for (i, j, k), index in zip(model.triangles, model.faces):
        if index in chosen:
            a, b, c = model.vertices[i], model.vertices[j], model.vertices[k]
            normal = (b - a).cross(c - a)
            for point in (a, b, c):
                entry = found.setdefault(tuple(round(value, 6) for value in point), {})
                entry[index] = entry.get(index, Vector((0, 0, 0))) + normal
    return {key: [normal.normalized() for normal in entry.values() if normal.length_squared > 1e-24]
            for key, entry in found.items()}


def outline_paths(model, faces, matrix, scale, along_normal, mode="SEPARATE"):
    """Preview lines before the engine's result arrives: each edge of the faces with an offset per point, so a
    region shows as one piece (mitred / moved in one direction) and Separate as single blocks."""
    paths, seen = [], set()
    to_world = matrix.to_3x3()
    shared = vector_area(model, faces).normalized() if along_normal and mode == "DIRECTION" else None
    region = point_normals(model, faces) if along_normal and mode == "REGION" else {}
    for face in faces:
        normal = model.face_normal(face) if along_normal else Vector((0, 0, 1))
        corners = region
        if along_normal and mode == "SEPARATE" and model.extrusion_normal(face) is None:
            corners = point_normals(model, (face,))   # a band round a cylinder: every point goes its own way
        for edge in model.face_edges[face - 1]:
            if not 1 <= edge <= len(model.edges) or edge in model.seam_edges:
                continue
            if mode != "SEPARATE":
                if edge in seen:
                    continue
                seen.add(edge)
            points = model.edges[edge - 1]
            if len(points) < 2:
                continue
            if shared is not None:
                offsets = [shared] * len(points)
            elif corners:
                offsets = [miter(corners.get(tuple(round(value, 6) for value in point)) or [normal])
                           for point in points]
            else:
                offsets = [normal] * len(points)
            paths.append(([matrix @ point for point in points], [(to_world @ offset) / scale for offset in offsets]))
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
        # A curved face extrudes along its mean normal, the same one the engine uses. One that wraps around (a
        # band of a cylinder) goes out along all its normals: the arrow shows the one at its anchor.
        normal = model.extrusion_normal(selection.index) or model.anchor_normal(selection.index)
        if normal is None:
            return None
    return obj, selection.index, obj.matrix_world @ center, normal


def target_faces(context, face):
    """All regions picked in the sketch, or on the fill of a finished one: `face`, the one with the arrow, first."""
    editing = sketch_editor.session(context)
    if editing is not None:
        picked = editing.faces
    else:
        selection = context.window_manager.cad_workbench_selection
        picked = selection.face_indices if selection.body == context.active_object else ()
    return face, *(other for other in picked if other != face)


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
        face = selection.index if selection.body == obj and selection.face_indices else 0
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
    bl_description = ("Extrude selected faces along their normals. With several faces (Extrude Region) R switches "
                      "Separate / Normals / Direction. J switches between a new body and a part of the same body. "
                      "Tab extrudes the same distance to both sides. Hold Ctrl to snap")
    bl_options = {"UNDO", "INTERNAL"}
    solid_face: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})
    click_confirm: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})
    body: EnumProperty(name="Result", items=sketch_ops.EXTRUDE_BODIES, default="SAME", options={"SKIP_SAVE"})
    mode: EnumProperty(name="Mode", items=sketch_ops.EXTRUDE_MODES, default="REGION", options={"SKIP_SAVE"})
    length: FloatProperty(name="Distance (mm)", options={"SKIP_SAVE"})
    symmetric: BoolProperty(name="Symmetric (Tab)", description="Extrude the same distance to both sides",
                            options={"SKIP_SAVE"})
    back: curves.back_property(options={"SKIP_SAVE"})
    taper: FloatProperty(name="Taper (° wall tilt)", description="Walls lean in by this angle (out when negative)",
                         soft_min=-60, soft_max=60, min=-89, max=89, options={"SKIP_SAVE"})
    inset: FloatProperty(name="Inset (mm, foot in)", description="Pull the extrusion's foot in from the outline",
                         options={"SKIP_SAVE"})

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
        self.faces = (self.face,) if self.solid_face else target_faces(context, self.face)
        selection = context.window_manager.cad_workbench_selection
        if self.solid_face:
            self.faces += tuple(face for face in selection.face_indices if face != self.face)
        self.multi = self.solid_face and len(self.faces) > 1
        self.mode = _region["mode"] if self.multi else "SEPARATE"
        self.title = "Extrude Region" if self.multi else self.label
        self.after = False
        self.deltas = [0.0] * len(self.faces)   # per-face extra length, set by the face arrows after the drag
        self.editing = sketch_editor.session(context)
        self.region_data = context.region_data
        self.area = context.area
        self.revision = self.editing.revision if self.editing else None
        self.regions = self.editing.result if self.editing else None
        self.brep = self.regions["brep"] if self.editing else self.obj[BREP_KEY]
        self.base = sketch_ops.extrusion_base(self.obj, along_normal=self.solid_face,
                                             anchor=self.obj if self.editing else None)
        self.surface = self.solid_face and bool(self.obj.get(SURFACE_KEY))
        if self.surface and not self.properties.is_property_set("body"):
            self.body = _region["surface_body"]
        self.problem = ""   # why the engine refused the current settings, shown in the panel
        self.base_brep = self.base[BREP_KEY] if self.base is not None else None
        scale = millimeters_per_unit(context.scene)
        model = self.editing.geometry if self.editing else viewport.geometry(context, self.obj)
        self.model = model
        if (self.multi and all(model.extrusion_normal(face) is not None for face in self.faces)
                and (mean := vector_area(model, self.faces)).length_squared > 1e-18):
            # Several faces drag along their common direction (the one Direction mode moves them along).
            local_normal = mean.normalized()
        direction, head_on = axes(context, self.obj, local_normal)
        self.paths = outline_paths(model, self.faces, self.obj.matrix_world, scale, self.solid_face, self.mode)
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
        self.viewport_panel = None
        if (self.solid_face or self.click_confirm) and viewport_dialog.available(context):
            # Mode, Distance, sides, Taper, Inset, Join, OK and Cancel beside the running drag (R, Tab and J switch
            # them too). Not while a sketch's arrow is held down: the pointer cannot reach the panel then.
            self.viewport_panel = viewport_dialog.DialogPanel(context, self, self.title, passive=True,
                                                              draw_method="draw_tool")
        return {"RUNNING_MODAL"}

    @property
    def join(self):
        return self.body == "SAME"

    def remember_choices(self):
        if self.multi:
            _region["mode"] = self.mode
        if self.surface:
            _region["surface_body"] = self.body

    def shape_limit(self):
        """Why Taper and Inset cannot apply to this selection ('' when they can): they tilt and pull in the
        straight walls of flat faces, so a rounded face, a curved outline or Direction mode has nothing to tilt."""
        if self.mode == "DIRECTION":
            return "Taper and Inset: use Separate or Normals mode"
        for face in self.faces:
            if self.model.types[face - 1] != "Plane":
                return "Taper and Inset need flat faces"
            for edge in self.model.face_edges[face - 1]:
                points = self.model.edges[edge - 1] if 1 <= edge <= len(self.model.edges) else ()
                if len(points) > 2:
                    start, end = points[0], points[-1]
                    line = end - start
                    if line.length_squared > 1e-12 and any(
                            (point - start).cross(line).length_squared > 1e-6 * line.length_squared ** 2
                            for point in points[1:-1]):
                        return "Taper and Inset need straight outline edges"
        return ""

    def draw_tool(self, context):
        if self.multi:
            self.layout.row(align=True).prop(self, "mode", expand=True)
        self.layout.prop(self, "length")
        curves.draw_sides(self.layout, self)
        if self.solid_face:
            if not (limit := self.shape_limit()):
                self.layout.prop(self, "taper")
                self.layout.prop(self, "inset")
                self.layout.note("Taper tilts the walls, Inset pulls the foot in")
            else:
                self.layout.note(limit)
        if self.base is not None:
            self.layout.row(align=True).prop(self, "body", expand=True)
        for line in wrap(self.problem, 44):
            self.layout.note(line)
        if self.after and self.multi and any(abs(value) > 1e-6 for value in self.deltas):
            self.layout.action("Reset Face Lengths", "reset_lengths")
        buttons = self.layout.row(align=True)
        buttons.action("OK", "panel_ok")
        buttons.action("Cancel", "panel_cancel")

    def panel_ok(self, context):
        if self.after:
            self.end_after(context)
            return {"FINISHED"}
        return self.commit(context)

    def panel_cancel(self, context):
        if not self.after:
            self.cleanup(context, restore_view=True)
            return {"CANCELLED"}
        from . import history_remove, show_history_source

        step = self.step
        try:
            sources = {step.cad_workbench_operand_a, step.cad_workbench_operand_b,
                       sketch_ops.extrusion_join_target(step)}
        except ReferenceError:
            sources = set()
        self.dirty = False
        self.end_after(context)
        try:
            history_remove.delete_objects(context, [step])
        except ReferenceError:
            pass
        for source in sources:
            if source is not None:
                show_history_source(context, source)
        return {"CANCELLED"}

    def reset_lengths(self, context):
        """Back to one common Distance for every face: forget what the face arrows set."""
        self.deltas = [0.0] * len(self.faces)
        self.dirty, self.changed_at = True, monotonic()
        self.area.tag_redraw()

    def check(self, context):
        """A click on the panel changed Mode or Result: forget the old preview and compute the new one."""
        self.remember_choices()
        self.changed_at = monotonic()
        if not self.after and abs(self.length - self.distance) > 0.005 and abs(self.length) >= 0.001:
            self.distance, self.typed = self.length, ""   # Distance typed into the panel
        if self.after:
            self.dirty = True   # applied to the step on the next idle timer tick
            return True
        self.paths = outline_paths(self.model, self.faces, self.obj.matrix_world,
                                   millimeters_per_unit(context.scene), self.solid_face, self.mode)
        self.preview = self.requested = None
        self.show_preview()
        self.show_outline()
        if context.area == self.area:
            self.update_header(context)
        return True

    def over_panel(self, context, event):
        panel = getattr(self, "viewport_panel", None)
        if panel is None or context.region != panel.region:
            return False
        from . import cad_move, cad_ui

        return cad_ui.inside_box(cad_move.pointer_position(context, event), panel.layout(context)[0])

    def parameters(self):
        return (self.distance, self.base if self.join else None,
                sketch_ops.region_request(self.mode) if self.multi else False, self.taper, self.inset,
                self.symmetric, self.back)

    def extras(self):
        sides = {"symmetric": self.symmetric, "back": self.back}
        if not self.solid_face:
            return sides
        return {"taper": self.taper, "inset": self.inset, "deltas": list(self.deltas) if self.multi else [], **sides}

    def request(self, context):
        distance, base, region, *_ = self.parameters()
        return sketch_ops.face_extrusion_request(context, self.obj, self.face, distance, brep=self.brep,
                                                 along_normal=self.solid_face, join_target=base,
                                                 faces=self.faces if len(self.faces) > 1 else (), region=region,
                                                 **self.extras())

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
        back = -copysign(curves.back_length(self.distance, self.symmetric, self.back), self.distance)
        for path, directions in self.paths:
            lifted = [point + direction * self.distance for point, direction in zip(path, directions)]
            foot = [point + direction * back for point, direction in zip(path, directions)] if back else path
            lines.extend(point for pair in pairwise(lifted) for point in pair)
            if back:
                lines.extend(point for pair in pairwise(foot) for point in pair)
            lines.extend((foot[0], lifted[0], foot[-1], lifted[-1]))
        _outlines[key] = lines

    def update_header(self, context):
        mode = ""
        if self.base is not None:
            mode = "   ·   Same Body (J)" if self.join else "   ·   New Body (J)"
        count = f" · {len(self.faces)} {'faces' if self.solid_face else 'regions'}" if len(self.faces) > 1 else ""
        if self.multi:
            names = {key: name for key, name, _ in sketch_ops.EXTRUDE_MODES}
            mode += f"   ·   {names[self.mode]} (R)"
        sides = "   ·   Both Sides (Tab)" if self.symmetric else "   ·   One Side (Tab)"
        if not self.symmetric and self.back >= 0.001:
            sides = f" + {self.back:.2f} mm{sides.replace('One Side', 'Two Sides')}"
        mode = sides + mode
        if not self.after:
            self.length = self.distance
        context.area.header_text_set(f"{self.title}{count}   {self.distance:.2f} mm{mode}")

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
                    self.problem = ""
                    self.show_preview(viewport.Geometry(result, millimeters_per_unit(context.scene)))
                    _outlines.pop(self.area.as_pointer(), None)
            except curves.ERRORS as error:
                if self.job_parameters == parameters:
                    self.requested = parameters
                    self.show_preview()
                    self.problem = str(error)
                    context.area.header_text_set(str(error))
            self.job = None
            context.area.tag_redraw()
        if abs(self.distance) < 0.001:
            self.show_preview()
            self.preview = self.requested = None
            self.problem = ""
        elif self.job is None and self.requested != parameters and monotonic() - self.changed_at >= PREVIEW_IDLE:
            try:
                self.job = start_engine_request(context, self.request(context))
                if self.job is not None:
                    self.job_parameters = self.requested = parameters
            except curves.ERRORS as error:
                self.requested = parameters
                self.problem = str(error)
                context.area.header_text_set(str(error))

    def cleanup(self, context, restore_view, keep_panel=False):
        from . import cad_ui

        snapping.show_axis_cue(context)
        if self.timer is not None:
            context.window_manager.event_timer_remove(self.timer)
            self.timer = None
        if self.job is not None:
            self.job.abandoned = True
            self.job = None
        _outlines.pop(self.area.as_pointer(), None)
        if (panel := getattr(self, "viewport_panel", None)) is not None and not keep_panel:
            panel.close(context)
            self.viewport_panel = None
        self.show_preview()
        if restore_view and self.restore_rotation is not None:
            self.region_data.view_rotation = self.restore_rotation
        if context.area == self.area:
            context.area.header_text_set(None)
            cad_ui.set_active_tool(context)

    def cancel(self, context):
        if getattr(self, "after", False):
            self.end_after(context)
        elif hasattr(self, "timer"):
            self.cleanup(context, restore_view=True)

    # ----- the panel kept open after the extrude (like Blender's Adjust Last Operation) -----
    def start_after(self, context, step):
        self.after, self.step, self.dirty, self.problem = True, step, False, ""
        self.length = self.distance
        scale = millimeters_per_unit(context.scene)
        # One arrow per face (several faces): drag it to give that face its own length.
        self.face_handles = []
        if self.multi:
            for face in self.faces:
                anchor = self.model.region_anchor(face)
                normal = self.model.extrusion_normal(face) or self.model.anchor_normal(face)
                if anchor is not None and normal is not None:
                    world = self.obj.matrix_world
                    self.face_handles.append((face, world @ anchor, (world.to_3x3() @ normal).normalized()))
        self.unit = scale
        _after[self.area.as_pointer()] = self
        self.timer = context.window_manager.event_timer_add(0.05, window=context.window)
        self.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def apply_after(self, context):
        self.dirty = False
        try:
            if abs(self.length) < 0.001:
                raise ValueError("Enter a nonzero extrusion distance.")
            sketch_ops.update_face_extrusion(context, self.step, self.length, self.mode, body=self.body, **self.extras())
            self.problem = ""
        except (*curves.ERRORS, ReferenceError) as error:
            self.problem = str(error)
            self.report({"WARNING"}, str(error))
            try:
                self.body = sketch_ops.extrusion_body(self.step)   # the step stays what it was
            except ReferenceError:
                pass
        self.area.tag_redraw()

    def face_length(self, face):
        return self.length + self.deltas[self.faces.index(face)]

    def set_face_length(self, face, value):
        self.deltas[self.faces.index(face)] = value - self.length
        self.dirty, self.changed_at = True, monotonic()
        self.area.tag_redraw()

    def end_after(self, context):
        _after.pop(self.area.as_pointer(), None)
        if self.dirty:
            self.apply_after(context)
        if self.timer is not None:
            context.window_manager.event_timer_remove(self.timer)
            self.timer = None
        if (panel := getattr(self, "viewport_panel", None)) is not None:
            panel.close(context)
            self.viewport_panel = None
        self.after = False

    def after_modal(self, context, event):
        if (panel_result := viewport_dialog.forward(self, context, event)) is not None:
            return panel_result
        try:
            gone = self.step.name not in bpy.data.objects
        except ReferenceError:
            gone = True
        if gone or context.area != self.area:
            self.end_after(context)
            return {"FINISHED", "PASS_THROUGH"}
        if event.type == "TIMER":
            if self.dirty and monotonic() - self.changed_at >= PREVIEW_IDLE * 2:
                self.apply_after(context)
            return {"PASS_THROUGH"}
        if event.type == "LEFTMOUSE" and any(arrow.is_highlight for arrow in self.face_arrows()):
            return {"PASS_THROUGH"}   # a face arrow takes the drag
        if event.type == "TAB" and event.value == "PRESS":
            self.symmetric = not self.symmetric
            self.check(context)
            self.area.tag_redraw()
            return {"RUNNING_MODAL"}
        if event.value == "PRESS" and event.type not in KEEPS_PANEL:
            # Anything else (a click on the model, a key, a menu): done adjusting, the event goes on to Blender.
            self.end_after(context)
            return {"FINISHED", "PASS_THROUGH"}
        return {"PASS_THROUGH"}

    def face_arrows(self):
        group = _arrow_groups.get(self.area.as_pointer())
        try:
            return list(group.arrows) if group is not None else []
        except ReferenceError:
            return []

    def modal(self, context, event):
        if self.after:
            return self.after_modal(context, event)
        if (panel_result := viewport_dialog.forward(self, context, event)) is not None:
            return panel_result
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
            self.body = "NEW" if self.join else "SAME"
            self.remember_choices()
        elif event.type == "TAB" and event.value == "PRESS":
            self.symmetric = not self.symmetric
        elif event.type == "R" and event.value == "PRESS" and self.multi:
            self.mode = MODE_ORDER[(MODE_ORDER.index(self.mode) + 1) % len(MODE_ORDER)]
            self.remember_choices()
            self.paths = outline_paths(self.model, self.faces, self.obj.matrix_world,
                                       millimeters_per_unit(context.scene), self.solid_face, self.mode)
        elif event.type == "MOUSEMOVE" and self.over_panel(context, event):
            pass   # on the way to the Mode buttons: keep the distance where it was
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
        keep = self.solid_face and getattr(self, "viewport_panel", None) is not None
        self.cleanup(context, restore_view=False, keep_panel=keep)
        step = sketch_ops.add_face_extrusion(context, region, self.face, self.distance, result,
                                            sketch=not self.solid_face, along_normal=self.solid_face,
                                            join_target=base, faces=self.faces,
                                            region=self.mode if self.multi and self.mode != "SEPARATE" else False,
                                            **self.extras())
        if self.solid_face:
            cad_interaction.clear_selection(context)
        if self.editing:
            sketch_editor.end(context)
        if keep:
            # The panel stays: Mode and Distance still rebuild the step until the next click elsewhere.
            return self.start_after(context, step)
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


class CADWORKBENCH_GGT_extrude_face_lengths(bpy.types.GizmoGroup):
    """After an Extrude Region: an arrow on each face, dragged to give that face its own length."""
    bl_idname = "CADWORKBENCH_GGT_extrude_face_lengths"
    bl_label = "CAD Extrude Region Face Lengths"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_options = {"3D", "PERSISTENT"}

    @classmethod
    def poll(cls, context):
        operator = _after.get(context.area.as_pointer()) if context.area is not None else None
        return operator is not None and bool(getattr(operator, "face_handles", ()))

    def setup(self, context):
        self.arrows, self.faces = [], ()
        _arrow_groups[context.area.as_pointer()] = self

    def refresh(self, context):
        operator = _after.get(context.area.as_pointer())
        if operator is None:
            return
        _arrow_groups[context.area.as_pointer()] = self
        handles = operator.face_handles
        if tuple(face for face, _, _ in handles) != self.faces:
            for arrow in self.arrows:
                self.gizmos.remove(arrow)
            self.arrows = []
            for face, point, normal in handles:
                arrow = self.gizmos.new("GIZMO_GT_arrow_3d")
                arrow.color = (0.95, 0.62, 0.22)
                arrow.color_highlight = (1.0, 0.82, 0.45)
                arrow.alpha = arrow.alpha_highlight = 1.0
                arrow.scale_basis = 0.7
                matrix = normal.to_track_quat("Z", "Y").to_matrix().to_4x4()
                matrix.translation = point
                arrow.matrix_basis = matrix

                def get(face=face, operator=operator):
                    return operator.face_length(face) / operator.unit

                def set(value, face=face, operator=operator):
                    operator.set_face_length(face, round(value * operator.unit, 2))

                arrow.target_set_handler("offset", get=get, set=set)
                self.arrows.append(arrow)
            self.faces = tuple(face for face, _, _ in handles)


CLASSES = (CADWORKBENCH_OT_drag_extrusion, CADWORKBENCH_GGT_sketch_extrusion, CADWORKBENCH_GGT_extrude_face_lengths)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
