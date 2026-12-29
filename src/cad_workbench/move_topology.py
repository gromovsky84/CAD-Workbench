# SPDX-License-Identifier: GPL-3.0-or-later
"""Move Edges / Move Vertices of a solid (Plasticity-style): the faces around them follow. Move Cutout: a hole,
pocket or slot moves over the body and its old place is closed.

The engine (MOVE_TOPOLOGY) moves the picked edges and vertices by one offset and rebuilds every face that
touches them: translated, still flat, ruled between two sides or a Coons patch on the new boundary, then
sews the body back into a solid. The result is a History step that keeps the edge/vertex numbers and the
offset (millimetres, in the body's own frame). Move Cutout sends the picked faces instead: the engine finds
the rest of the cutout from them.
"""

import json
import math
import time

import bpy
from bpy.props import BoolProperty, FloatVectorProperty, IntProperty, StringProperty
from mathutils import Vector

from . import BREP_KEY, SURFACE_KEY, apply_solid, hide_history_source, millimeters_per_unit, rebuild_history
from . import WORKSPACE_KEY, run_engine, start_engine_request, step_frame
from . import cad_interaction, cad_move, curves, direct_features, operation_preview, sketch_editor, snapping, viewport
from . import viewport_dialog


KEY = "cad_workbench_move_topology"
ERRORS = curves.ERRORS
_pinned = {}    # area pointer -> body session uid: the gizmo stays on that body's picked edges after G
_cutout_pins = {}   # area pointer -> (body session uid, faces, rim centre in the body): the same for a cutout
_cutout = None  # (body session uid, its viewport model, faces, engine answer) of the last cutout looked up
_look = None    # (the same key, engine job) of the look-up that runs for the arrows of the picked face
LOOK_INTERVAL = 0.1   # seconds between checks for newly picked faces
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
    from . import subd_body

    obj = context.active_object
    if (not (is_solid_body(obj) or subd_body.moves_cage(context, obj)) or not obj.select_get() or sketch_editor.session(context) is not None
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


def picked_faces(context):
    """(body, faces) picked on the active solid, or None. Only the engine knows whether they are on a cutout."""
    from . import face_tools

    found = face_tools.selected_face(context, multiple=True)
    if found is None or not is_solid_body(found[0]):
        return None
    return found[0], tuple(found[1].face_indices)


def cutout_key(context, obj, faces):
    return obj.session_uid, viewport.geometry(context, obj), faces


def known_cutout(key):
    """The engine's answer for these faces if it was asked already, else None."""
    if _cutout is None or _cutout[0] != key[0] or _cutout[1] is not key[1] or _cutout[2] != key[2]:
        return None
    return _cutout[3]


def cutout_request(context, obj, faces, **settings):
    toward = obj.matrix_world.to_3x3().transposed() @ (context.region_data.view_rotation @ Vector((0, 0, 1)))
    return {"action": "FIND_CUTOUT", "brep": obj[BREP_KEY], "faces": list(faces),
            "toward": list(toward.normalized()), **settings}


def cutout_info(context, obj, faces):
    """The cutout these faces are on: {"faces", "pivot", "normal"} in the body's millimetres; no faces for none."""
    global _cutout
    key = cutout_key(context, obj, faces)
    info = known_cutout(key)
    if info is None or info.get("partial"):
        info = run_engine(context, cutout_request(context, obj, faces))
        _cutout = *key, info
    return info


def look_for_cutout(context):
    """Ask the engine in the background whether the picked faces are on a cutout, so its arrows can show at once.
    Returns whether an answer came in. A request of a tool goes first: it takes the engine over at any time."""
    global _cutout, _look
    if _look is not None:
        key, job = _look
        if job.worker.job is job and not job.ready():
            return False
        _look = None
        try:
            _cutout = *key, job.result()
            return True
        except ERRORS:
            if job.answered or time.monotonic() - job.started > 10:
                _cutout = *key, {"faces": []}   # refused or stuck: do not ask again and again
            return False
    if operation_preview.running(context) or _dragging:
        return False
    found = picked_faces(context)
    if found is None:
        return False
    key = cutout_key(context, *found)
    if known_cutout(key) is not None:
        return False
    job = start_engine_request(context, cutout_request(context, *found, glance=True))
    if job is not None:
        job.abandoned = True   # nobody waits for it: any other request may drop the answer, then it is asked again
        _look = key, job
    return False


def look_tick():
    manager = bpy.context.window_manager
    for window in manager.windows if manager is not None else ():
        workspace = window.workspace
        if not workspace or not workspace.get(WORKSPACE_KEY):
            continue
        areas = [area for area in window.screen.areas if area.type == "VIEW_3D"]
        for area in areas[:1]:
            region = next((region for region in area.regions if region.type == "WINDOW"), None)
            try:
                with bpy.context.temp_override(window=window, area=area, region=region):
                    if region is not None and bpy.context.region_data is not None and look_for_cutout(bpy.context):
                        for item in areas:
                            item.tag_redraw()
            except (*ERRORS, ReferenceError, AttributeError):
                pass   # the scene is being loaded or changed: the next tick looks again
    return LOOK_INTERVAL


def cutout_pin(context):
    """The world point the move arrows of the picked cutout stand at after G, or None."""
    pin = _cutout_pins.get(context.area.as_pointer()) if context.area is not None else None
    found = picked_faces(context) if pin is not None else None
    if found is None or (found[0].session_uid, found[1]) != pin[:2]:
        return None
    return found[0].matrix_world @ pin[2]


def cutout_rim(context):
    """(world point, world normal) of the rim of the cutout the picked faces are known to be on, or None."""
    found = picked_faces(context)
    if found is None:
        return None
    info = known_cutout(cutout_key(context, *found))
    if info is None or not info["faces"]:
        return None
    matrix = found[0].matrix_world
    normal = matrix.to_3x3().inverted_safe().transposed() @ Vector(info["normal"])
    return matrix @ (Vector(info["pivot"]) / millimeters_per_unit(context.scene)), normal.normalized()


def takes_move_key(context):
    """Whether G belongs to the picked edges, vertices or cutout and not to the whole body. Blender runs the add-on's
    operators on one key in the reverse of the order they were registered in, so Move CAD, which can always run,
    has to step aside itself."""
    if selected_elements(context) is not None:
        return True
    found = picked_faces(context)
    if found is None:
        return False
    try:
        info = cutout_info(context, *found)
    except ERRORS:
        return True   # Move Cutout reports what is wrong
    return bool(info["faces"] or info.get("reason"))


def local_offset(context, obj, world_offset):
    """A world move as millimetres in the body's own frame (the B-rep's coordinates)."""
    return list((obj.matrix_world.to_3x3().inverted_safe() @ world_offset) * millimeters_per_unit(context.scene))


def world_offset(context, obj, offset):
    return obj.matrix_world.to_3x3() @ Vector(offset) / millimeters_per_unit(context.scene)


def move_request(source_brep, settings, *, drag=False, source=None):
    """`source`: the moved body, whose History knows the exact radii of the rounds on a cutout's rim."""
    request = {"action": "MOVE_TOPOLOGY", "brep": source_brep, "edges": settings.get("edges", []),
               "vertices": settings.get("vertices", []), "vertex_points": settings.get("vertex_points", []),
               "offset": settings["offset"]}
    if settings.get("faces"):
        request["faces"] = settings["faces"]
        if sizes := direct_features.round_sizes(source):
            request["round_sizes"] = sizes
        if drag:
            request["draft_mesh"] = True   # the finished move is meshed in full
    if drag:
        request["drag"] = True
    return request


def build_move(context, source, settings, pending=None):
    """History rebuild of a Move Edges / Vertices or Move Cutout step."""
    if source is None or not source.get(BREP_KEY):
        raise ValueError("The moved body is missing.")
    result = (pending or {}).get(source)
    brep = result["brep"] if result is not None else source[BREP_KEY]
    return run_engine(context, move_request(brep, settings, source=source))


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
    if settings.get("faces"):
        return "Move Cutout"
    edges, vertices = len(settings.get("edges", ())), len(settings.get("vertices", ()))
    if edges and vertices:
        return "Move Edges + Vertices"
    if edges:
        return "Move Edge" if edges == 1 else "Move Edges"
    return "Move Vertex" if vertices == 1 else "Move Vertices"


def icon(obj):
    settings = settings_of(obj)
    return "FACESEL" if settings.get("faces") else "EDGESEL" if settings.get("edges") else "VERTEXSEL"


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


def reselect_faces(context, obj, faces):
    """Keep the faces of the moved cutout picked on the new step."""
    cad_interaction.clear_selection(context)
    cad_interaction.select_body(context, obj)
    model = viewport.geometry(context, obj)
    picked = False
    for face in faces if model is not None else ():
        if 1 <= face <= len(model.types) and (point := model.region_anchor(face)) is not None:
            cad_interaction.select_face(context, context.window_manager.cad_workbench_selection, obj, face, point,
                                        model.face_normal(face), picked)
            picked = True


def commit(context, source, settings, result):
    step = apply_solid(context, f"CAD {step_label(settings)}", result)
    step.parent = source
    step.cad_workbench_operand_a = source
    step[KEY] = json.dumps(settings)
    hide_history_source(context, source)
    context.view_layer.update()
    if settings.get("faces"):
        reselect_faces(context, step, result.get("moved_faces", ()))
    else:
        reselect(context, step, result, edges_first=bool(settings.get("edges")))
    return step


class MoveElements:
    """The drag shared by Move Edges / Vertices and Move Cutout. `elements()` says what is picked."""

    axis_handle: IntProperty(default=-1, min=-1, max=2, options={"HIDDEN", "SKIP_SAVE"})
    drag_handle: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})
    offset: FloatVectorProperty(name="Offset (mm)", size=3, subtype="XYZ", precision=3, options={"SKIP_SAVE"})

    normal = None   # a free move stays in the plane across this world direction

    def execute(self, context):
        obj, settings = self.elements(context, self.offset)
        if obj is None:
            return {"CANCELLED"}
        try:
            commit(context, obj, settings, run_engine(context, move_request(obj[BREP_KEY], settings,
                                                                             source=obj)))
        except ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}

    def invoke(self, context, event):
        from . import cad_ui

        self.source, self.settings = self.elements(context, (0, 0, 0))
        if self.source is None:
            return {"CANCELLED"}
        if (stopped := self.locate(context, event)) is not None:
            return stopped
        self.area, self.workspace, self.scene = context.area, context.workspace, context.scene
        self.pointer = cad_move.pointer_position(context, event)
        self.last_pointer = snapping.pointer_event(event)
        self.axis = None if self.axis_handle < 0 else self.axis_handle
        self.typed = ""
        self.distance = 0.0
        self.world = Vector()
        self.preview = (operation_preview.OperationPreview(context, replace=(self.source,),
                                                           matrix=self.source.matrix_world)
                        if operation_preview.available(context) else None)
        if not self.drag_handle:
            _pinned.pop(self.area.as_pointer(), None)
            _cutout_pins.pop(self.area.as_pointer(), None)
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
            if self.normal is not None:
                free = plane_offset(region, view, self.pointer, mouse, self.pivot, self.normal, free)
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
            if self.normal is not None:
                moved = moved - self.normal * moved.dot(self.normal)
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
                self.preview.queue(move_request(self.source[BREP_KEY], self.settings, drag=True,
                                                source=self.source))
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
            self.pin(self.source)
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
        pinned = self.pinned()
        settings = dict(self.settings)
        if Vector(settings["offset"]).length < 1e-6:
            self.cancel(context)   # a click without a move: nothing to do
            return {"CANCELLED"}
        request = move_request(self.source[BREP_KEY], settings, source=self.source)
        try:
            result = run_engine(context, request)
        except ERRORS as error:
            self.cancel(context)
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.close(context)
        step = commit(context, self.source, settings, result)
        if pinned:
            self.pin(step)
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


def plane_offset(region, view, start, mouse, origin, normal, free):
    """How far the plane through `origin` across `normal` runs along under the pointer. `free` is the offset in the
    plane that faces the view; it is flattened instead where the plane is seen nearly edge-on."""
    points = []
    for pixel in (start, mouse):
        eye, direction = viewport.mouse_ray(region, view, pixel)
        across = direction.normalized().dot(normal)
        if abs(across) < 0.12:
            return free - normal * free.dot(normal)
        distance = (origin - eye).dot(normal) / across
        if view.is_perspective and distance <= 0:
            return free - normal * free.dot(normal)   # past the horizon of the plane
        points.append(eye + direction.normalized() * distance)
    return points[1] - points[0]


class CADWORKBENCH_OT_move_topology(MoveElements, bpy.types.Operator):
    bl_idname = "cad_workbench.move_topology"
    bl_label = "Move Edges / Vertices"
    bl_description = ("Move the picked edges or vertices of a solid; the faces around them follow (planes stay "
                      "flat where they can). Hold Ctrl to snap, X / Y / Z to constrain, type a distance")
    bl_options = {"UNDO", "BLOCKING"}

    @classmethod
    def poll(cls, context):
        return (context.region_data is not None and cad_interaction.in_workspace(context)
                and selected_elements(context) is not None)

    def elements(self, context, offset):
        found = selected_elements(context)
        if found is None:
            return None, None
        return found[0], new_settings(context, *found, offset)

    cage_points = None   # for a body made from a mesh: the picked points; the mesh is moved instead

    def invoke(self, context, event):
        from . import subd_body

        found = selected_elements(context)
        if found is None or not subd_body.moves_cage(context, found[0]):
            return super().invoke(context, event)
        # Moving the vertex itself would bend only the faces around it and break the smooth surface.
        body, edges, vertices = found
        model = viewport.geometry(context, body)
        self.cage_points = [model.points[index - 1] for index in vertices] + [
            model.edges[edge - 1][end] for edge in edges for end in (0, -1)]
        self.source, self.area = body, context.area
        if not self.drag_handle:
            return self.move_cage(context)
        # A plain click only picks the vertex.
        self.start = event.mouse_x, event.mouse_y
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if self.cage_points is None:
            return super().modal(context, event)
        if event.type == "MOUSEMOVE":
            limit = 3 * context.preferences.system.ui_scale
            if max(abs(event.mouse_x - self.start[0]), abs(event.mouse_y - self.start[1])) < limit:
                return {"RUNNING_MODAL"}
            return self.move_cage(context)
        if (event.type in {"ESC", "RIGHTMOUSE"} or event.type == "LEFTMOUSE" and event.value == "RELEASE"
                or context.area != self.area):
            return {"CANCELLED"}
        return {"RUNNING_MODAL"}

    def move_cage(self, context):
        from . import subd_body

        try:
            subd_body.move_cage(context, self.source, self.cage_points, release=self.drag_handle,
                                axis=None if self.axis_handle < 0 else self.axis_handle)
        except (*ERRORS, RuntimeError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.report({"INFO"}, "Editing the mesh of the body. Tab goes back to the body")
        return {"FINISHED"}

    def locate(self, context, event):
        self.pivot = element_pivot(context, *selected_elements(context))

    def pin(self, body):
        _pinned[self.area.as_pointer()] = body.session_uid

    def pinned(self):
        return self.area.as_pointer() in _pinned


class CADWORKBENCH_OT_move_cutout(MoveElements, bpy.types.Operator):
    bl_idname = "cad_workbench.move_cutout"
    bl_label = "Move Cutout"
    bl_description = ("Move the hole, pocket or slot the picked face belongs to; its old place is closed. It slides "
                      "along the face it opens in; X / Y / Z constrain, Ctrl snaps, digits type a distance")
    bl_options = {"UNDO", "BLOCKING"}

    @classmethod
    def poll(cls, context):
        return (context.region_data is not None and cad_interaction.in_workspace(context)
                and picked_faces(context) is not None)

    def elements(self, context, offset):
        found = picked_faces(context)
        if found is None:
            return None, None
        obj, faces = found
        return obj, {"offset": [float(value) for value in offset], "face": faces[0], "faces": list(faces)}

    def locate(self, context, event):
        try:
            info = cutout_info(context, self.source, tuple(self.settings["faces"]))
        except ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        if not info["faces"]:
            if event.type == "G" and not info.get("reason"):
                return {"PASS_THROUGH"}   # not a cutout: G moves the whole body
            self.report({"WARNING"}, f"{info['reason']} To move the whole body, select it without a face."
                        if info.get("reason") else "The selected face is not part of a cutout.")
            return {"CANCELLED"}
        matrix, scale = self.source.matrix_world, millimeters_per_unit(context.scene)
        self.local_pivot = Vector(info["pivot"]) / scale
        self.pivot = matrix @ self.local_pivot
        self.normal = (matrix.to_3x3().inverted_safe().transposed() @ Vector(info["normal"])).normalized()
        return None

    def pin(self, body):
        found = picked_faces(bpy.context)
        if found is not None and found[0] == body:
            moved = body.matrix_world.to_3x3().inverted_safe() @ self.world if body != self.source else Vector()
            _cutout_pins[self.area.as_pointer()] = body.session_uid, found[1], self.local_pivot + moved

    def pinned(self):
        return self.area.as_pointer() in _cutout_pins


class CADWORKBENCH_OT_move_topology_settings(viewport_dialog.ViewportDialog, bpy.types.Operator):
    bl_idname = "cad_workbench.move_topology_settings"
    bl_label = "Move Settings"
    bl_description = "Change the offset of a Move Edges / Vertices or Move Cutout step"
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
            self.preview = operation_preview.OperationPreview(context, replace=(obj,), matrix=step_frame(obj))
            self.check(context)
        return (viewport_dialog.start(self, context, step_label(settings_of(obj)))
                or context.window_manager.invoke_props_dialog(self))

    def draw(self, context):
        obj = bpy.data.objects.get(self.target)
        if obj is not None and KEY in obj:
            settings = settings_of(obj)
            parts = []
            if settings.get("faces"):
                parts.append("The cutout and its rounds")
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
            self.preview.queue(move_request(source[BREP_KEY], self.settings(obj), drag=True, source=source))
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


class MoveArrows:
    """The arrows of both moves: X / Y / Z moves, the ring moves freely. `place()` says where they stand."""

    def setup(self, context):
        self.center = self.gizmos.new("GIZMO_GT_move_3d")
        self.center.properties.draw_style = "RING_2D"
        self.center.properties.draw_options = {"FILL_SELECT"}
        self.center.color = (0.82, 0.88, 0.95)
        self.center.color_highlight = (1.0, 1.0, 1.0)
        self.center.scale_basis = 0.14
        self.center.alpha = self.center.alpha_highlight = 1
        self.center.use_draw_modal = True
        props = self.center.target_set_operator(self.operator)
        props.drag_handle, props.axis_handle = True, -1
        self.arrows = []
        for axis, color in enumerate(((0.92, 0.28, 0.25), (0.40, 0.78, 0.37), (0.34, 0.58, 0.98))):
            arrow = self.gizmos.new(cad_move.CADWORKBENCH_GT_move_arrow.bl_idname)
            arrow.color = color
            arrow.color_highlight = tuple(min(1.0, component + 0.2) for component in color)
            arrow.alpha = arrow.alpha_highlight = 1
            arrow.scale_basis = 0.6
            arrow.use_draw_modal = True
            props = arrow.target_set_operator(self.operator)
            props.drag_handle, props.axis_handle = True, axis
            self.arrows.append((arrow, Vector(tuple(float(index == axis) for index in range(3)))))

    def draw_prepare(self, context):
        place = self.place(context)
        if place is None:
            return
        drag = _dragging.get(context.area.as_pointer())
        if drag is not None:
            try:
                origin = drag.pivot + drag.world
            except ReferenceError:
                _dragging.pop(context.area.as_pointer(), None)
                origin = place
        else:
            origin = place
        matrix = context.region_data.view_rotation.to_matrix().to_4x4()
        matrix.translation = origin
        self.center.matrix_basis = matrix
        across = self.across(context)
        for arrow, direction in self.arrows:
            basis = direction.to_track_quat("Z", "Y").to_matrix().to_4x4()
            basis.translation = origin
            arrow.matrix_basis = basis
            projected, _ = cad_move.body_axis_projection(context.region, context.region_data, origin, direction)
            arrow.hide = (projected is None or projected.length < 0.13
                          or across is not None and abs(direction.dot(across)) > 0.9)

    def across(self, context):
        """The world direction no arrow is shown along, or None."""
        return None


class CADWORKBENCH_GGT_move_topology(MoveArrows, bpy.types.GizmoGroup):
    """Arrows on picked solid vertices, and on edges after G."""
    bl_idname = "CADWORKBENCH_GGT_move_topology"
    bl_label = "Move Edges / Vertices"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_options = {"3D", "PERSISTENT"}
    operator = CADWORKBENCH_OT_move_topology.bl_idname

    @classmethod
    def poll(cls, context):
        return cad_interaction.in_workspace(context) and gizmo_poll(context) is not None

    def place(self, context):
        found = gizmo_poll(context)
        return element_pivot(context, *found) if found is not None else None


def cutout_gizmo_place(context):
    from . import cad_ui, history_ui

    if (cad_ui.menu_is_open(context) or history_ui.options_for(context) is not None
            or cad_ui.active_tool_label(context) not in {"CAD Select", CADWORKBENCH_OT_move_cutout.bl_label}):
        return None
    if (pinned := cutout_pin(context)) is not None:
        return pinned
    rim = cutout_rim(context)
    return rim[0] if rim is not None else None


class CADWORKBENCH_GGT_move_cutout(MoveArrows, bpy.types.GizmoGroup):
    """Arrows on a picked cutout: along the face it opens in, next to the arrow of Push Face; after G in depth too,
    and alone."""
    bl_idname = "CADWORKBENCH_GGT_move_cutout"
    bl_label = "Move Cutout"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_options = {"3D", "PERSISTENT"}
    operator = CADWORKBENCH_OT_move_cutout.bl_idname

    @classmethod
    def poll(cls, context):
        return cad_interaction.in_workspace(context) and cutout_gizmo_place(context) is not None

    def place(self, context):
        return cutout_gizmo_place(context)

    def across(self, context):
        rim = cutout_rim(context) if cutout_pin(context) is None else None
        return rim[1] if rim is not None else None


CLASSES = (CADWORKBENCH_OT_move_topology, CADWORKBENCH_OT_move_cutout, CADWORKBENCH_OT_move_topology_settings,
           CADWORKBENCH_GGT_move_topology, CADWORKBENCH_GGT_move_cutout)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    if not bpy.app.background:
        bpy.app.timers.register(look_tick, first_interval=LOOK_INTERVAL, persistent=True)


def unregister():
    global _cutout, _look
    if bpy.app.timers.is_registered(look_tick):
        bpy.app.timers.unregister(look_tick)
    _cutout = _look = None
    _pinned.clear()
    _cutout_pins.clear()
    _dragging.clear()
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
