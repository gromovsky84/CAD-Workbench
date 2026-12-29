# SPDX-License-Identifier: GPL-3.0-or-later
"""Edit B-rep faces through a U/V control net."""

from itertools import pairwise
import json

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty
from bpy_extras.view3d_utils import location_3d_to_region_2d
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from . import (BREP_KEY, ORIGIN_KEY, SURFACE_KEY, millimeters_per_unit, rebuild_history, run_engine,
               show_history_source, step_frame)
from . import (cad_interaction, cad_move, curves, face_tools, operation_preview, sketch_editor, snapping, viewport,
               viewport_dialog)


KEY = "cad_workbench_surface_edit"
REFIT_FIELDS = ("continuity", "flatness", "degree_u", "degree_v", "spans_u", "spans_v", "weight")
SPAN_STEPS = tuple(range(1, 65))
NAVIGATION_EVENTS = {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "TRACKPADPAN", "TRACKPADZOOM", "MOUSEROTATE",
                     "MOUSESMARTZOOM"}


def selected_face(context):
    if picked := face_tools.selected_face(context):
        return picked[0], picked[1].index
    obj = context.active_object
    if obj and obj.get(SURFACE_KEY) and obj.select_get():
        model = viewport.geometry(context, obj)
        if model is not None and len(model.types) == 1:
            return obj, 1
    return None


def request(brep, config, *, drag=False):
    payload = {"action": "EDIT_SURFACE", "brep": brep, **config}
    if drag:
        payload["drag"] = True   # leaves out the slow check that the body does not cut through itself
    return payload


def selected_vertex(context):
    obj = context.active_object
    selection = context.window_manager.cad_workbench_selection
    if (selection.kind == "POINT" and selection.index > 0 and selection.body == obj
            and cad_interaction.is_body(obj) and obj.select_get()):
        return obj, selection.index
    return None


def vertex_faces(context, obj, model, point):
    tolerance = 0.002 / millimeters_per_unit(context.scene)
    adjacent = {index for index, edge in enumerate(model.edges, 1) if edge
                and min((point - edge[0]).length, (point - edge[-1]).length) < tolerance}
    eye = context.region_data.view_rotation @ Vector((0, 0, 1))
    to_world = obj.matrix_world.to_3x3().inverted_safe().transposed()
    candidates = [(index, model.face_normal(index)) for index, edges in enumerate(model.face_edges, 1)
                  if adjacent.intersection(edges)]
    return [i for i, _ in sorted(candidates, key=lambda item: (to_world @ item[1]).normalized().dot(eye), reverse=True)]


class CADWORKBENCH_OT_edit_surface(bpy.types.Operator):
    bl_idname = "cad_workbench.edit_surface"
    bl_label = "Edit Surface"
    bl_description = "Drag the U/V control points of a selected CAD face"
    bl_options = {"UNDO"}

    target: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    vertex: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})
    drag_vertex: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})
    # Refit Face: rebuild the face as a new B-spline with this many spans and this degree in U and V.
    refit: BoolProperty(name="Refit", description="Rebuild the face with the U/V control net set below",
                        options={"SKIP_SAVE"})
    continuity: EnumProperty(
        name="Continuity",
        items=(("FREE", "Free", "Fit the surface alone; its edges may move slightly"),
               ("G0", "G0", "Keep the edge corners and positions"),
               ("G1", "G1", "Also keep the tangent across each edge"),
               ("G2", "G2", "Also keep the curvature across each edge")),
        default="G0", options={"SKIP_SAVE"})
    flatness: FloatProperty(name="Flatness", description="Smooth the refit toward a flatter, fairer surface; "
                            "0 follows the face as closely as the net allows", min=0, max=10, soft_max=1,
                            precision=2, options={"SKIP_SAVE"})
    degree_u: IntProperty(name="U", description="Degree in U", min=1, max=9, default=3, options={"SKIP_SAVE"})
    degree_v: IntProperty(name="V", description="Degree in V", min=1, max=9, default=3, options={"SKIP_SAVE"})
    spans_u: IntProperty(name="U", description="Spans in U (control points = degree + spans)", min=1, max=64,
                         soft_max=32, default=1, options={"SKIP_SAVE"})
    spans_v: IntProperty(name="V", description="Spans in V (control points = degree + spans)", min=1, max=64,
                         soft_max=32, default=1, options={"SKIP_SAVE"})
    weight: FloatProperty(name="Weight", description="Weight of the inner control points: above 1 pulls the "
                          "surface toward them, below 1 relaxes it", min=0.1, max=10, default=1, precision=2,
                          options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return (context.mode == "OBJECT" and operation_preview.available(context)
                and sketch_editor.session(context) is None)

    def invoke(self, context, event):
        from . import cad_ui

        self.scale = millimeters_per_unit(context.scene)
        self.offsets = {}
        self.output = context.scene.objects.get(self.target) if self.target else None
        self.selected, self.dragged, self.highlight = None, None, None
        self.picked, self.box, self.drag_starts = set(), None, {}
        self.latched = False
        vertex_position = None
        if self.vertex:
            picked = selected_vertex(context)
            if picked is None:
                return {"CANCELLED"}
            obj, index = picked
            model = viewport.geometry(context, obj)
            if model is None or index > len(model.points):
                return {"CANCELLED"}
            vertex_position = model.points[index - 1] * self.scale
            if KEY in obj:
                self.output = obj
                vertex_position += Vector(obj.get(ORIGIN_KEY, (0.0, 0.0, 0.0)))   # in the space of the control net
            else:
                self.source = obj
                faces = vertex_faces(context, obj, model, model.points[index - 1])
                if not faces:
                    return {"CANCELLED"}
                self.face = faces[0]
        saved_refit = None
        if self.output is not None and KEY in self.output:
            config = json.loads(self.output[KEY])
            self.source, self.face = self.output.cad_workbench_operand_a, config["face"]
            self.offsets = {(u, v): Vector(movement) for u, v, movement in config["offsets"]}
            saved_refit = config.get("refit")
        elif not self.vertex:
            if self.target or not (picked := selected_face(context)):
                self.report({"INFO"}, "Select one CAD face to edit its control points.")
                return {"CANCELLED"}
            self.source, self.face = picked
        if self.source is None:
            self.report({"ERROR"}, "The source face is missing.")
            return {"CANCELLED"}
        self.brep = self.source[BREP_KEY]
        self.dialog_error = ""
        try:
            info = run_engine(context, {"action": "SURFACE_CONTROL_NET", "brep": self.brep, "face": self.face})
            # The panel starts from the face's own net, so turning Refit on first gives the same points.
            self.degree_u, self.degree_v = info["degree"]
            self.spans_u, self.spans_v = (max(1, value) for value in info["spans"])
            if saved_refit:
                self.refit = True
                self.continuity = saved_refit.get("continuity", "G0")
                self.flatness = saved_refit.get("flatness", 0.0)
                self.degree_u, self.degree_v = saved_refit["degree"]
                self.spans_u, self.spans_v = saved_refit["spans"]
                self.weight = saved_refit.get("weight", 1.0)
                info = self.control_net(context)
        except curves.ERRORS as error:
            if not self.drag_vertex:
                self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.applied = self.refit, self.refit_fields()
        self.use_net(info)
        if self.output is not None and tuple(config["size"]) != self.size:
            self.report({"ERROR"}, "The source control net has changed.")
            return {"CANCELLED"}
        if vertex_position is not None:
            gaps = [((pole + self.offsets.get((u, v), Vector((0, 0, 0))) - vertex_position).length_squared, (u, v))
                    for u, row in enumerate(self.poles) for v, pole in enumerate(row) if self.movable(u, v)]
            gap, self.selected = min(gaps, default=(float("inf"), None))
            if gap > 0.002 ** 2:
                if not self.drag_vertex:
                    self.report({"INFO"}, "This vertex is fixed by the surrounding CAD faces.")
                return {"CANCELLED"}
            self.highlight = self.selected
        visible = self.output if self.output is not None else self.source
        self.matrix = step_frame(visible) if self.output is not None else visible.matrix_world.copy()
        self.inverse = self.matrix.inverted_safe()
        self.area, self.workspace, self.scene = context.area, context.workspace, context.scene
        self.preview = operation_preview.OperationPreview(context, replace=(visible,), matrix=self.matrix)
        self.handler = bpy.types.SpaceView3D.draw_handler_add(self.draw_net, (), "WINDOW", "POST_PIXEL")
        suffix = " · Neighbouring faces follow the edge points" if self.joined else ""
        title = "Move Vertex" if self.vertex else self.bl_label
        hint = ("X / Y / Z to constrain" if self.vertex else
                "Drag points · Shift-click or drag a box to select several · A all · G move")
        self.header = f"{title} · {hint} · Enter applies · Esc cancels{suffix}"
        self.update_header()
        cad_ui.set_active_tool(context, title)
        self.viewport_panel = None
        if not self.vertex and viewport_dialog.available(context):
            # Refit settings stay beside the net; clicks off the panel keep picking control points.
            self.viewport_panel = viewport_dialog.DialogPanel(context, self, "Edit Surface", passive=True,
                                                              draw_method="draw_panel", on_confirm=self.apply_edit)
        if self.vertex:
            self.begin_drag(self.selected, cad_move.pointer_position(context, event), latched=not self.drag_vertex)
        context.window_manager.modal_handler_add(self)
        self.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def draw_panel(self, context):
        layout = self.layout
        layout.prop(self, "refit")
        layout.label(text="Continuity")
        layout.row(align=True).prop(self, "continuity", expand=True)
        layout.prop(self, "flatness")
        layout.label(text="Degree")
        row = layout.row(align=True)
        row.prop(self, "degree_u")
        row.prop(self, "degree_v")
        layout.label(text="Spans")
        row = layout.row(align=True)
        row.prop(self, "spans_u")
        row.prop(self, "spans_v")
        layout.prop(self, "weight")
        if self.preview.error:
            layout.label(text=self.preview.error, icon="ERROR")

    def refit_fields(self):
        return tuple(getattr(self, name) for name in REFIT_FIELDS)

    def refit_settings(self):
        if not self.refit:
            return None
        return {"continuity": self.continuity, "flatness": round(self.flatness, 6),
                "degree": [self.degree_u, self.degree_v], "spans": [self.spans_u, self.spans_v],
                "weight": round(self.weight, 6)}

    def control_net(self, context):
        payload = {"action": "SURFACE_CONTROL_NET", "brep": self.brep, "face": self.face}
        if settings := self.refit_settings():
            payload["refit"] = settings
        return run_engine(context, payload)

    def use_net(self, info):
        poles = [[Vector(point) for point in row] for row in info["poles"]]
        size = len(poles), len(poles[0])
        if getattr(self, "size", size) != size:
            # The moved points belong to the old net; a new net starts from the refit face.
            self.offsets = {}
            self.selected = self.highlight = self.dragged = None
            self.picked, self.box = set(), None
        self.poles, self.size = poles, size
        self.joined = info["keep_boundary"]   # other faces share the net's sides and follow them
        self.fixed = {tuple(point) for point in info["fixed"]}   # the tip of a three-sided face
        self.deviation = info.get("deviation", 0.0)

    def check(self, context):
        """A change in the panel: any Refit setting turns Refit on, then the net and the preview follow."""
        fields = self.refit_fields()
        if self.refit == self.applied[0] and fields == self.applied[1]:
            return True
        if fields != self.applied[1]:
            self.refit = True
        self.applied = self.refit, fields
        try:
            info = self.control_net(context)
        except curves.ERRORS as error:
            self.dialog_error = str(error)
            self.area.tag_redraw()
            return True
        self.dialog_error = ""
        self.use_net(info)
        self.update_header()
        self.preview.queue(request(self.brep, self.config()))
        self.area.tag_redraw()
        return True

    def update_header(self):
        deviation = getattr(self, "deviation", 0.0)
        note = f" · Refit edges within {deviation:.2g} mm" if self.refit and deviation > 1e-7 else ""
        self.area.header_text_set(self.header + note)

    def viewport_badges(self, context):
        """Span steppers on the net's U and V sides: a click on the left half removes a span, on the right adds."""
        if self.vertex:
            return []
        badges = []
        for prop, label, line in (("spans_u", "U", [self.world_point(u, 0) for u in range(self.size[0])]),
                                  ("spans_v", "V", [self.world_point(0, v) for v in range(self.size[1])])):
            middle = (len(line) - 1) / 2
            low, high = line[int(middle)], line[min(int(middle) + 1, len(line) - 1)]
            point = low.lerp(high, middle - int(middle))
            badges.append((point, f"\u2212   {label} {getattr(self, prop)}   +", (self, prop), SPAN_STEPS))
        return badges

    def movable(self, u, v):
        return (u, v) not in self.fixed

    def world_point(self, u, v):
        point = self.poles[u][v]
        if movement := self.offsets.get((u, v)):
            point = point + movement
        return self.matrix @ (point / self.scale)

    def pick(self, context, mouse):
        points = []
        for u, row in enumerate(self.poles):
            for v, _ in enumerate(row):
                if self.movable(u, v):
                    at = location_3d_to_region_2d(context.region, context.region_data, self.world_point(u, v))
                    if at is not None:
                        points.append(((mouse - at).length_squared, (u, v)))
        distance, point = min(points, default=(float("inf"), None))
        return point if distance <= (11 * context.preferences.system.ui_scale) ** 2 else None

    def points_in_box(self, context, corner, other):
        low = Vector((min(corner.x, other.x), min(corner.y, other.y)))
        high = Vector((max(corner.x, other.x), max(corner.y, other.y)))
        found = set()
        for u in range(self.size[0]):
            for v in range(self.size[1]):
                if self.movable(u, v):
                    at = location_3d_to_region_2d(context.region, context.region_data, self.world_point(u, v))
                    if at is not None and low.x <= at.x <= high.x and low.y <= at.y <= high.y:
                        found.add((u, v))
        return found

    def draw_net(self):
        from . import cad_feedback

        context = bpy.context
        if context.area != self.area or context.region_data is None:
            return
        points = [[location_3d_to_region_2d(context.region, context.region_data, self.world_point(u, v))
                   for v in range(self.size[1])] for u in range(self.size[0])]
        shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
        for paths, color in ((points, (0.32, 0.79, 1.0, 0.9)), (zip(*points), (0.70, 0.56, 1.0, 0.9))):
            segments = [point for path in paths for a, b in pairwise(path) if a is not None and b is not None
                        for point in (a, b)]
            if segments:
                batch = batch_for_shader(shader, "LINES", {"pos": segments})
                viewport.draw_polyline(shader, batch, color, 1.25)
        if self.box is not None:
            (x0, y0), (x1, y1) = self.box[0], self.box[1]
            corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            outline = [point for a, b in zip(corners, corners[1:] + corners[:1]) for point in (a, b)]
            viewport.draw_polyline(shader, batch_for_shader(shader, "LINES", {"pos": outline}),
                                   (1.0, .68, .21, .9), 1.0)
        shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        groups, outlines = {}, []
        scale = context.preferences.system.ui_scale
        for u, row in enumerate(points):
            for v, point in enumerate(row):
                if point is None:
                    continue
                active = (u, v) == self.highlight or (u, v) in self.picked
                color = ((1.0, .68, .21, 1.0) if active else
                         (.82, .92, 1.0, 1.0) if self.movable(u, v) else (.38, .43, .49, 1.0))
                radius = (6.5 if active else 5.0) * scale
                outlines.extend(cad_feedback.ring_vertices(point, radius + 1.5 * scale, radius - scale))
                groups.setdefault(color, []).extend(cad_feedback.ring_vertices(point, radius, 0))
        cad_feedback.solid_pixels(shader, outlines, (.04, .065, .095, 1.0))
        for color, positions in groups.items():
            cad_feedback.solid_pixels(shader, positions, color)

    def config(self):
        config = {"face": self.face, "size": self.size,
                  "offsets": [(u, v, tuple(offset)) for (u, v), offset in self.offsets.items()
                              if offset.length_squared > 1e-14]}
        if settings := self.refit_settings():
            config["refit"] = settings
        return config

    def drag(self, context, mouse):
        u, v = self.dragged
        if self.axis is None:
            offset = cad_move.view_plane_offset(context.region, context.region_data, self.mouse, mouse, self.anchor)
        else:
            direction = Vector(tuple(float(index == self.axis) for index in range(3)))
            distance = cad_move.screen_axis_distance(context.region, context.region_data, self.mouse, mouse,
                                                      self.anchor, direction)
            offset = direction * distance
        position = (self.inverse @ (self.anchor + offset)) * self.scale
        zero = Vector((0, 0, 0))
        # Every selected point moves by the dragged point's displacement.
        delta = position - (self.poles[u][v] + (self.drag_starts.get((u, v)) or zero))
        for point, start in self.drag_starts.items():
            self.offsets[point] = (start or zero) + delta
        self.preview.queue(request(self.brep, self.config(), drag=self.joined))

    def begin_drag(self, point, mouse, *, latched=False):
        self.dragged = self.selected = point
        group = self.picked if point in self.picked else {point}
        self.drag_starts = {item: self.offsets.get(item) for item in group}
        self.mouse, self.anchor, self.axis = mouse, self.world_point(*point), None
        self.latched = latched
        self.moved = False

    def restore_drag(self):
        """Put the dragged points back where the drag started."""
        for point, start in self.drag_starts.items():
            self.offsets.pop(point, None)
            if start is not None:
                self.offsets[point] = start
        self.dragged = None

    def modal(self, context, event):
        if self.dragged is None and (handled := viewport_dialog.forward(self, context, event)) is not None:
            return handled
        if (context.area != self.area or context.workspace != self.workspace or context.scene != self.scene
                or event.type == "ESC" or (event.type == "RIGHTMOUSE" and self.vertex)):
            self.cancel(context)
            return {"CANCELLED"}
        if self.dragged is None and (event.type in NAVIGATION_EVENTS or event.type.startswith(("NDOF_", "NUMPAD_"))
                                     or (event.type == "LEFTMOUSE" and event.alt
                                         and context.preferences.inputs.use_mouse_emulate_3_button)):
            # The view orbits, pans and zooms as usual while the net is shown.
            return {"PASS_THROUGH"}
        if event.type == "RIGHTMOUSE" and event.value == "PRESS" and self.dragged is not None:
            # A right-click during a drag puts the points back, like Blender's grab.
            self.restore_drag()
            self.preview.queue(request(self.brep, self.config()))
            self.area.tag_redraw()
            return {"RUNNING_MODAL"}
        if event.type in {"RET", "NUMPAD_ENTER", "RIGHTMOUSE"} and event.value == "PRESS":
            # Enter or a right-click applies.
            return self.apply_edit(context)
        if context.region is None or context.region_data is None:
            return {"RUNNING_MODAL", "PASS_THROUGH"}
        mouse = cad_move.pointer_position(context, event)
        if self.dragged is not None:
            mouse = cad_move.pointer_position(context, snapping.fine_event(self, event, self.mouse))
            if event.type == "LEFTMOUSE" and event.value == ("PRESS" if self.latched else "RELEASE"):
                moved = self.moved or (mouse - self.mouse).length_squared > 9
                if moved:
                    self.drag(context, mouse)
                self.dragged = None
                if self.vertex:
                    if not moved:
                        self.cancel(context)
                        return {"CANCELLED"}
                    return self.apply_edit(context)
                if moved and self.joined:
                    self.preview.queue(request(self.brep, self.config()))   # the full check, ready for OK
            elif event.type in {"X", "Y", "Z"} and event.value == "PRESS":
                index = "XYZ".index(event.type)
                self.axis = None if self.axis == index else index
                self.drag(context, mouse)
            elif event.type == "MOUSEMOVE":
                if self.moved or (mouse - self.mouse).length_squared > 9:
                    self.moved = True
                    self.drag(context, mouse)
        elif self.box is not None:
            if event.type == "MOUSEMOVE":
                self.box[1] = mouse
            elif event.type == "LEFTMOUSE" and event.value == "RELEASE":
                start, _, mode = self.box
                self.box = None
                found = self.points_in_box(context, start, mouse) if (mouse - start).length_squared > 16 else set()
                self.picked = (self.picked | found if mode == "ADD" else self.picked - found if mode == "SUBTRACT"
                               else found)
                self.selected = next(iter(self.picked), None) if self.selected not in self.picked else self.selected
        elif event.type == "LEFTMOUSE" and event.value == "PRESS":
            point = self.pick(context, mouse)
            if point is not None and (event.shift or event.ctrl):
                # Shift toggles a point in the selection, Ctrl removes it.
                if point in self.picked or event.ctrl:
                    self.picked.discard(point)
                else:
                    self.picked.add(point)
                    self.selected = point
            elif point is not None:
                if point not in self.picked:
                    self.picked = {point}
                self.begin_drag(point, mouse)
            else:
                # A drag on empty space draws a selection box (Shift adds, Ctrl removes); a click clears.
                self.box = [mouse, mouse, "ADD" if event.shift else "SUBTRACT" if event.ctrl else "SET"]
        elif event.type == "A" and event.value == "PRESS" and not (event.ctrl or event.shift or event.oskey):
            self.picked = set() if event.alt else {(u, v) for u in range(self.size[0]) for v in range(self.size[1])
                                                   if self.movable(u, v)}
        elif event.type == "G" and event.value == "PRESS" and not event.is_repeat:
            point = (self.selected if self.selected in self.picked else next(iter(self.picked), None)
                     ) or self.highlight
            if point is not None:
                self.begin_drag(point, mouse, latched=True)
        elif event.type == "MOUSEMOVE":
            self.highlight = self.pick(context, mouse)
        else:
            return {"RUNNING_MODAL", "PASS_THROUGH"}
        self.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def apply_edit(self, context):
        config = self.config()
        if self.dialog_error:
            self.report({"ERROR"}, self.dialog_error)
            return {"RUNNING_MODAL"}
        if not config["offsets"] and "refit" not in config and self.output is None:
            self.cancel(context)
            return {"CANCELLED"}
        try:
            if self.source[BREP_KEY] != self.brep:
                raise ValueError("The source geometry changed. Open Edit Surface again.")
            payload = request(self.brep, config)
            if self.preview.completed == payload and self.preview.error:
                raise ValueError(self.preview.error)
            result = self.preview.result if self.preview.completed == payload else run_engine(context, payload)
            if self.output is None:
                face_tools.add_face_result(context, self.source, "CAD Edit Surface", result, KEY, config)
            else:
                rebuild_history(context, {self.output: result})
                self.output[KEY] = json.dumps(config)
        except curves.ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"RUNNING_MODAL"}
        self.cancel(context)
        return {"FINISHED"}

    def cancel(self, context):
        from . import cad_ui

        if self.handler is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self.handler, "WINDOW")
            self.handler = None
        if (panel := getattr(self, "viewport_panel", None)) is not None:
            panel.close(context)
        self.preview.close()
        self.area.header_text_set(None)
        cad_ui.set_active_tool(context)


class CADWORKBENCH_OT_move_vertex(bpy.types.Operator):
    bl_idname = "cad_workbench.move_vertex"
    bl_label = "Move CAD Vertex"
    bl_options = {"INTERNAL"}

    drag: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return (context.region_data is not None and CADWORKBENCH_OT_edit_surface.poll(context)
                and selected_vertex(context) is not None)

    def invoke(self, context, event):
        from . import move_topology, subd_body

        if move_topology.is_solid_body(context.active_object) or subd_body.moves_cage(context, context.active_object):
            # A solid's vertex moves itself; the faces around it follow (Move Edges / Vertices).
            result = bpy.ops.cad_workbench.move_topology("INVOKE_DEFAULT", drag_handle=self.drag)
            return {"FINISHED"} if result & {"RUNNING_MODAL", "FINISHED"} else {"CANCELLED"}
        found = sketch_point_for_vertex(context, *selected_vertex(context))
        if found is not None:
            # A body made from a sketch: move the sketch's point and let the history rebuild the body.
            curve, index = found
            show_history_source(context, curve)
            cad_interaction.store_curve_point_selection(context, {curve: {index}}, curve, index)
            if not bpy.ops.cad_workbench.move_curve_point.poll():
                self.report({"INFO"}, "Switch to point selection to move the sketch point.")
                return {"CANCELLED"}
            result = bpy.ops.cad_workbench.move_curve_point("INVOKE_DEFAULT", drag=self.drag)
            return {"FINISHED"} if result & {"RUNNING_MODAL", "FINISHED"} else {"CANCELLED"}
        try:
            result = bpy.ops.cad_workbench.edit_surface("INVOKE_DEFAULT", True, vertex=True, drag_vertex=self.drag)
        except RuntimeError:
            self.report({"WARNING"}, "This vertex can be dragged on a four-sided face, or on a body made from a "
                                     "sketch (it moves the sketch point).")
            return {"CANCELLED"}
        return {"FINISHED"} if "RUNNING_MODAL" in result else {"CANCELLED"}


def sketch_point_for_vertex(context, obj, index):
    """The sketch curve point a body vertex comes from, as (curve, 1-based point index), or None. Follows the
    body's history back to its sketch regions; an extruded vertex matches its point across the sketch plane."""
    from . import sketch_ops

    model = viewport.geometry(context, obj)
    if model is None or not 0 < index <= len(model.points):
        return None
    world = obj.matrix_world @ model.points[index - 1]
    units = millimeters_per_unit(context.scene)
    step, seen = obj, set()
    while step is not None and step not in seen:
        seen.add(step)
        if curves.REGION_KEY in step:
            best = None
            for curve in sketch_ops.region_sources(step):
                if curve is None or not curves.editable_points(curve) or curves.SKETCH_KEY not in curve:
                    continue
                local = curve.matrix_world.inverted_safe() @ world * units
                sketch = json.loads(curve[curves.SKETCH_KEY])
                bevelled = {int(key) for key in sketch.get("corners", {})}
                for position, point in enumerate(sketch["points"]):
                    if position in bevelled:
                        continue
                    gap = ((local.x - point[0]) ** 2 + (local.y - point[1]) ** 2) ** 0.5
                    if gap < 0.01 and (best is None or gap < best[0]):
                        best = gap, curve, position + 1
            return best[1:] if best else None
        step = step.cad_workbench_operand_a
    return None
