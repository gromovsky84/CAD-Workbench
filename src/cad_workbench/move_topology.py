# SPDX-License-Identifier: GPL-3.0-or-later
"""Move Edges / Move Vertices of a solid (Plasticity-style): the faces around them follow.

The engine (MOVE_TOPOLOGY) moves the picked edges and vertices by one offset and rebuilds every face that
touches them: translated, still flat, ruled between two sides or a Coons patch on the new boundary, then
sews the body back into a solid. The result is a History step that keeps the edge/vertex numbers and the
offset (millimetres, in the body's own frame).
"""

import json
import math

import bpy
from bpy.props import BoolProperty, FloatVectorProperty, IntProperty, StringProperty
from mathutils import Vector

from . import BREP_KEY, SURFACE_KEY, apply_solid, hide_history_source, millimeters_per_unit, rebuild_history
from . import run_engine
from . import cad_interaction, cad_move, curves, operation_preview, sketch_editor, snapping, viewport
from . import viewport_dialog


KEY = "cad_workbench_move_topology"
ERRORS = curves.ERRORS
_pinned = {}    # area pointer -> body session uid: the gizmo stays on that body's picked edges after G
_dragging = {}  # area pointer -> the running move operator, so the gizmo follows the drag


def settings_of(obj):
    return json.loads(obj[KEY])


def is_solid_body(obj):
    return (obj is not None and cad_interaction.is_body(obj) and not curves.is_profile(obj)
            and BREP_KEY in obj and not obj.get(SURFACE_KEY))


def picked_vertices(selection, obj):
    if selection.body != obj or selection.picked_kind != "POINT" or not selection.index:
        return ()
    groups = json.loads(selection.point_set) if selection.point_set else {}
    return tuple(groups.get(str(obj.session_uid), ())) or (selection.index,)


def selected_elements(context):
    """(body, edges, vertices) picked on the active solid, or None."""
    obj = context.active_object
    if (not is_solid_body(obj) or not obj.select_get() or sketch_editor.session(context) is not None
            or context.mode != "OBJECT"):
        return None
    selection = context.window_manager.cad_workbench_selection
    if selection.body != obj:
        return None
    model = viewport.geometry(context, obj)
    if model is None:
        return None
    edges = tuple(edge for edge in selection.edge_indices if 0 < edge <= len(model.edges) and model.edges[edge - 1])
    vertices = tuple(index for index in picked_vertices(selection, obj) if 0 < index <= len(model.points))
    if not edges and not vertices:
        return None
    return obj, edges, vertices


def element_pivot(context, obj, edges, vertices):
    """The world point the move starts from: the picked vertex, or the middle of the picked elements."""
    model = viewport.geometry(context, obj)
    points = [model.points[index - 1] for index in vertices]
    for edge in edges:
        line = model.edges[edge - 1]
        if line:
            points.append(line[len(line) // 2] if len(line) % 2 else (line[len(line) // 2 - 1] + line[len(line) // 2]) / 2)
    if not points:
        return obj.matrix_world.translation.copy()
    return obj.matrix_world @ (sum(points, Vector()) / len(points))


def local_offset(context, obj, world_offset):
    """A world move as millimetres in the body's own frame (the B-rep's coordinates)."""
    return list((obj.matrix_world.to_3x3().inverted_safe() @ world_offset) * millimeters_per_unit(context.scene))


def world_offset(context, obj, offset):
    return obj.matrix_world.to_3x3() @ Vector(offset) / millimeters_per_unit(context.scene)


def move_request(source_brep, settings, *, drag=False):
    request = {"action": "MOVE_TOPOLOGY", "brep": source_brep, "edges": settings.get("edges", []),
               "vertices": settings.get("vertices", []), "vertex_points": settings.get("vertex_points", []),
               "offset": settings["offset"]}
    if drag:
        request["drag"] = True
    return request


def build_move(context, source, settings, pending=None):
    """History rebuild of a Move Edges / Vertices step."""
    if source is None or not source.get(BREP_KEY):
        raise ValueError("The moved body is missing.")
    result = (pending or {}).get(source)
    brep = result["brep"] if result is not None else source[BREP_KEY]
    return run_engine(context, move_request(brep, settings))


def new_settings(context, obj, edges, vertices, offset):
    model = viewport.geometry(context, obj)
    scale = millimeters_per_unit(context.scene)
    settings = {"offset": [float(value) for value in offset]}
    if edges:
        settings["edge"], settings["edges"] = edges[0], list(edges)
    if vertices:
        settings["vertices"] = list(vertices)
        settings["vertex_points"] = [list(model.points[index - 1] * scale) for index in vertices]
    return settings


def step_label(settings):
    edges, vertices = len(settings.get("edges", ())), len(settings.get("vertices", ()))
    if edges and vertices:
        return "Move Edges + Vertices"
    if edges:
        return "Move Edge" if edges == 1 else "Move Edges"
    return "Move Vertex" if vertices == 1 else "Move Vertices"


def reselect(context, obj, result, *, edges_first):
    """Keep the moved edges or vertices picked on the new step, so the next move (or the gizmo) goes on."""
    cad_interaction.clear_selection(context)
    cad_interaction.select_body(context, obj)
    selection = context.window_manager.cad_workbench_selection
    model = viewport.geometry(context, obj)
    edges = [edge for edge in result.get("moved_edges", ()) if model is not None and 0 < edge <= len(model.edges)]
    vertices = [index for index in result.get("moved_vertices", ()) if model is not None and 0 < index <= len(model.points)]
    if edges and edges_first and model.edges[edges[0] - 1]:
        line = model.edges[edges[0] - 1]
        point = line[len(line) // 2]
        selection.body, selection.index, selection.kind = obj, edges[0], "EDGE"
        selection.point, selection.axis = point, model.edge_position(edges[0], point)[1]
        selection.edge_set = json.dumps(sorted(edges)) if len(edges) > 1 else ""
    elif vertices and not (edges_first and edges):
        selection.body, selection.index, selection.kind = obj, vertices[0], "POINT"
        if len(vertices) > 1:
            selection.point_set = json.dumps({str(obj.session_uid): vertices})


def commit(context, source, settings, result):
    step = apply_solid(context, f"CAD {step_label(settings)}", result)
    step.parent = source
    step.cad_workbench_operand_a = source
    step[KEY] = json.dumps(settings)
    hide_history_source(context, source)
    context.view_layer.update()
    reselect(context, step, result, edges_first=bool(settings.get("edges")))
    return step


class CADWORKBENCH_OT_move_topology(bpy.types.Operator):
    bl_idname = "cad_workbench.move_topology"
    bl_label = "Move Edges / Vertices"
    bl_description = ("Move the picked edges or vertices of a solid; the faces around them follow (planes stay "
                      "flat where they can). Hold Ctrl to snap, X / Y / Z to constrain, type a distance")
    bl_options = {"UNDO", "BLOCKING"}

    axis_handle: IntProperty(default=-1, min=-1, max=2, options={"HIDDEN", "SKIP_SAVE"})
    drag_handle: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})
    offset: FloatVectorProperty(name="Offset (mm)", size=3, subtype="XYZ", precision=3, options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return (context.region_data is not None and cad_interaction.in_workspace(context)
                and selected_elements(context) is not None)

    def execute(self, context):
        found = selected_elements(context)
        if found is None:
            return {"CANCELLED"}
        obj, edges, vertices = found
        settings = new_settings(context, obj, edges, vertices, self.offset)
        try:
            commit(context, obj, settings, run_engine(context, move_request(obj[BREP_KEY], settings)))
        except ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}

    def invoke(self, context, event):
        from . import cad_ui

        found = selected_elements(context)
        if found is None:
            return {"CANCELLED"}
        self.source, self.edges, self.vertices = found
        self.area, self.workspace, self.scene = context.area, context.workspace, context.scene
        self.pivot = element_pivot(context, self.source, self.edges, self.vertices)
        self.pointer = cad_move.pointer_position(context, event)
        self.last_pointer = snapping.pointer_event(event)
        self.axis = None if self.axis_handle < 0 else self.axis_handle
        self.typed = ""
        self.distance = 0.0
        self.world = Vector()
        self.settings = new_settings(context, self.source, self.edges, self.vertices, (0, 0, 0))
        self.preview = (operation_preview.OperationPreview(context, replace=(self.source,),
                                                           matrix=self.source.matrix_world)
                        if operation_preview.available(context) else None)
        if not self.drag_handle:
            _pinned.pop(self.area.as_pointer(), None)
        _dragging[self.area.as_pointer()] = self
        cad_ui.set_active_tool(context, self.bl_label)
        self.area.header_text_set(self.header())
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def header(self, error=""):
        offset = Vector(self.settings["offset"])
        text = (f"{step_label(self.settings)} · {offset.length:.4g} mm · Hold Ctrl to snap · X / Y / Z to constrain"
                + ("" if self.drag_handle else " · G for gizmo"))
        if self.axis is not None:
            text = f"{step_label(self.settings)} {'XYZ'[self.axis]} · {self.typed or format(self.distance, '.4g')} mm"
        return f"{text} · {error}" if error else text

    def reposition(self, context, event):
        region, view = context.region, context.region_data
        mouse = cad_move.pointer_position(context, event)
        direction = None if self.axis is None else Vector(tuple(float(i == self.axis) for i in range(3)))
        active = (snapping.ctrl_geometry_modes(context, event, fallback=("VERTEX", "EDGE_MIDPOINT", "EDGE", "FACE"))
                  if not self.typed else set())
        if active:
            # Vertices always count while Ctrl is held, whatever the scene's snap settings hold (Face or Grid
            # alone left nothing to line a vertex up with).
            active |= {"VERTEX", "EDGE_MIDPOINT"}
        if direction is None:
            free = cad_move.view_plane_offset(region, view, self.pointer, mouse, self.pivot)
        else:
            projected, step = cad_move.body_axis_projection(region, view, self.pivot, direction)
            motion = mouse - self.pointer
            if projected is not None and projected.length > 0.05:
                distance = motion.dot(projected.normalized()) * step / max(0.35, projected.length)
            else:
                distance = motion.y * step
            free = direction * distance
        target = None
        if active and (hit := snapping.spatial_hit(context, event, exact=False, active=active, visible_only=True,
                                                   curved_face=True)):
            target, label = hit[0], hit[1]
            snapping.show_axis_cue(context, target, label)
        elif active and direction is not None and (reference := snapping.axis_reference(
                context, self.pivot, direction, mouse, active, exact=False)) is not None:
            # On an axis: line up with a vertex (of this body too) whose position along the axis is under the
            # pointer, like Plasticity's axis inference.
            target, label = reference
            snapping.show_axis_cue(context, target, f"{label} · aligned {'XYZ'[self.axis]}")
        else:
            snapping.show_axis_cue(context)
        scale = millimeters_per_unit(context.scene)
        if direction is None:
            moved = target - self.pivot if target is not None else free
            self.distance = moved.length * scale
        else:
            if self.typed:
                try:
                    value = float(self.typed)
                    if math.isfinite(value):
                        distance = value / scale
                except ValueError:
                    pass
            elif target is not None:
                distance = (target - self.pivot).dot(direction)
            elif active & snapping.GRID_MODES:
                distance = snapping.step_value(context, distance * scale) / scale
            moved = direction * distance
            self.distance = distance * scale
        self.world = moved
        self.settings["offset"] = local_offset(context, self.source, moved)
        error = ""
        if self.preview is not None:
            if Vector(self.settings["offset"]).length < 1e-6:
                self.preview.queue(None)
            else:
                self.preview.queue(move_request(self.source[BREP_KEY], self.settings, drag=True))
            error = self.preview.error
        self.area.header_text_set(self.header(error))
        self.area.tag_redraw()

    def modal(self, context, event):
        if (context.area != self.area or context.workspace != self.workspace or context.scene != self.scene
                or event.type in {"ESC", "RIGHTMOUSE"}):
            self.cancel(context)
            return {"CANCELLED"}
        if context.region is None or context.region_data is None:
            return {"RUNNING_MODAL"}
        if (not self.drag_handle and event.type == "G" and event.value == "PRESS" and not event.is_repeat):
            # G again: leave the elements where they are and pin the move gizmo on them.
            self.cancel(context)
            _pinned[self.area.as_pointer()] = self.source.session_uid
            context.space_data.show_gizmo = True
            self.area.tag_redraw()
            return {"CANCELLED"}
        confirm = ((event.type == "LEFTMOUSE" and event.value == ("RELEASE" if self.drag_handle else "PRESS"))
                   or (event.type in {"RET", "NUMPAD_ENTER"} and event.value == "PRESS"))
        if event.value == "PRESS" and event.type in {"X", "Y", "Z"}:
            index = "XYZ".index(event.type)
            self.axis = None if self.axis == index else index
            self.typed = ""
        elif event.type == "BACK_SPACE" and event.value == "PRESS":
            self.typed = self.typed[:-1]
        elif self.axis is not None and event.value == "PRESS" and event.unicode and event.unicode in "0123456789.,-":
            self.typed += event.unicode.replace(",", ".")
        elif not confirm and event.type not in {"MOUSEMOVE", "LEFT_CTRL", "RIGHT_CTRL", "LEFT_ALT", "RIGHT_ALT"}:
            return {"RUNNING_MODAL"}
        if event.type in {"MOUSEMOVE", "LEFT_CTRL", "RIGHT_CTRL", "LEFT_ALT", "RIGHT_ALT", "LEFTMOUSE"}:
            self.last_pointer = snapping.pointer_event(snapping.fine_event(self, event))
        self.reposition(context, self.last_pointer)
        if confirm:
            return self.finish_move(context)
        return {"RUNNING_MODAL"}

    def finish_move(self, context):
        pinned = self.area.as_pointer() in _pinned
        settings = dict(self.settings)
        if Vector(settings["offset"]).length < 1e-6:
            self.cancel(context)   # a click without a move: nothing to do
            return {"CANCELLED"}
        request = move_request(self.source[BREP_KEY], settings)
        try:
            result = run_engine(context, request)
        except ERRORS as error:
            self.cancel(context)
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.close(context)
        step = commit(context, self.source, settings, result)
        if pinned:
            _pinned[self.area.as_pointer()] = step.session_uid
        return {"FINISHED"}

    def close(self, context):
        from . import cad_ui

        _dragging.pop(self.area.as_pointer(), None)
        if self.preview is not None:
            self.preview.close()
            self.preview = None
        snapping.show_axis_cue(context)
        self.area.header_text_set(None)
        cad_ui.set_active_tool(context)
        self.area.tag_redraw()

    def cancel(self, context):
        self.close(context)


class CADWORKBENCH_OT_move_topology_settings(viewport_dialog.ViewportDialog, bpy.types.Operator):
    bl_idname = "cad_workbench.move_topology_settings"
    bl_label = "Move Settings"
    bl_description = "Change the offset of a Move Edges / Vertices step"
    bl_options = {"UNDO"}

    target: StringProperty(options={"HIDDEN"})
    offset: FloatVectorProperty(name="Offset (mm)", size=3, subtype="XYZ", precision=3)
    preview = None

    def step(self):
        obj = bpy.data.objects.get(self.target)
        if obj is None or KEY not in obj:
            raise ValueError("The original Move step is missing.")
        return obj

    def invoke(self, context, event):
        try:
            obj = self.step()
        except ValueError:
            return {"CANCELLED"}
        if not self.properties.is_property_set("offset"):
            self.offset = settings_of(obj)["offset"]
        if operation_preview.available(context):
            self.preview = operation_preview.OperationPreview(context, replace=(obj,), matrix=obj.matrix_world)
            self.check(context)
        return (viewport_dialog.start(self, context, step_label(settings_of(obj)))
                or context.window_manager.invoke_props_dialog(self))

    def draw(self, context):
        obj = bpy.data.objects.get(self.target)
        if obj is not None and KEY in obj:
            settings = settings_of(obj)
            parts = []
            if settings.get("edges"):
                parts.append(f"{len(settings['edges'])} edge(s)")
            if settings.get("vertices"):
                parts.append(f"{len(settings['vertices'])} vertex(es)")
            viewport_dialog.note(self.layout, ", ".join(parts), role="Moves")
        self.layout.prop(self, "offset")
        if self.preview is not None and self.preview.error:
            self.layout.label(text=self.preview.error, icon="ERROR")

    def settings(self, obj):
        return {**settings_of(obj), "offset": [float(value) for value in self.offset]}

    def check(self, context):
        if self.preview is None:
            return True
        try:
            obj = self.step()
            source = obj.cad_workbench_operand_a
            self.preview.queue(move_request(source[BREP_KEY], self.settings(obj), drag=True))
        except (ValueError, TypeError, KeyError) as error:
            self.preview.queue(None)
            self.preview.error = str(error)
        return True

    def cancel(self, context):
        if self.preview is not None:
            self.preview.close()

    def execute(self, context):
        try:
            obj = self.step()
            settings = self.settings(obj)
            if self.preview is not None:
                self.preview.close()
            result = build_move(context, obj.cad_workbench_operand_a, settings)
            rebuild_history(context, {obj: result})
            obj[KEY] = json.dumps(settings)
        except ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


def gizmo_poll(context):
    from . import cad_ui, history_ui

    if (cad_ui.menu_is_open(context) or history_ui.options_for(context) is not None
            or cad_ui.active_tool_label(context) not in {"CAD Select", CADWORKBENCH_OT_move_topology.bl_label}):
        return None
    found = selected_elements(context)
    if found is None:
        return None
    obj, edges, vertices = found
    key = context.area.as_pointer()
    if key in _dragging:
        return found
    # Vertices show the arrows on their own; edges keep the Fillet arrow until G pins the move gizmo.
    if edges and _pinned.get(key) != obj.session_uid:
        return None
    return found


class CADWORKBENCH_GGT_move_topology(bpy.types.GizmoGroup):
    """Arrows on picked solid vertices (and on edges after G): X / Y / Z moves, the ring moves freely."""
    bl_idname = "CADWORKBENCH_GGT_move_topology"
    bl_label = "Move Edges / Vertices"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_options = {"3D", "PERSISTENT"}

    @classmethod
    def poll(cls, context):
        return cad_interaction.in_workspace(context) and gizmo_poll(context) is not None

    def setup(self, context):
        self.center = self.gizmos.new("GIZMO_GT_move_3d")
        self.center.properties.draw_style = "RING_2D"
        self.center.properties.draw_options = {"FILL_SELECT"}
        self.center.color = (0.82, 0.88, 0.95)
        self.center.color_highlight = (1.0, 1.0, 1.0)
        self.center.scale_basis = 0.14
        self.center.alpha = self.center.alpha_highlight = 1
        self.center.use_draw_modal = True
        props = self.center.target_set_operator(CADWORKBENCH_OT_move_topology.bl_idname)
        props.drag_handle, props.axis_handle = True, -1
        self.arrows = []
        for axis, color in enumerate(((0.92, 0.28, 0.25), (0.40, 0.78, 0.37), (0.34, 0.58, 0.98))):
            arrow = self.gizmos.new(cad_move.CADWORKBENCH_GT_move_arrow.bl_idname)
            arrow.color = color
            arrow.color_highlight = tuple(min(1.0, component + 0.2) for component in color)
            arrow.alpha = arrow.alpha_highlight = 1
            arrow.scale_basis = 0.6
            arrow.use_draw_modal = True
            props = arrow.target_set_operator(CADWORKBENCH_OT_move_topology.bl_idname)
            props.drag_handle, props.axis_handle = True, axis
            self.arrows.append((arrow, Vector(tuple(float(index == axis) for index in range(3)))))

    def draw_prepare(self, context):
        found = gizmo_poll(context)
        if found is None:
            return
        drag = _dragging.get(context.area.as_pointer())
        if drag is not None:
            try:
                origin = drag.pivot + drag.world
            except ReferenceError:
                _dragging.pop(context.area.as_pointer(), None)
                origin = element_pivot(context, *found)
        else:
            origin = element_pivot(context, *found)
        matrix = context.region_data.view_rotation.to_matrix().to_4x4()
        matrix.translation = origin
        self.center.matrix_basis = matrix
        for arrow, direction in self.arrows:
            basis = direction.to_track_quat("Z", "Y").to_matrix().to_4x4()
            basis.translation = origin
            arrow.matrix_basis = basis
            projected, _ = cad_move.body_axis_projection(context.region, context.region_data, origin, direction)
            arrow.hide = projected is None or projected.length < 0.13


CLASSES = (CADWORKBENCH_OT_move_topology, CADWORKBENCH_OT_move_topology_settings, CADWORKBENCH_GGT_move_topology)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    _pinned.clear()
    _dragging.clear()
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
