# SPDX-License-Identifier: GPL-3.0-or-later
"""CAD workspace selection, viewport rendering and explicit mesh output."""

from collections import Counter
import json
from itertools import pairwise
from math import cos, degrees, radians, sin, tau
import subprocess
from time import monotonic
from types import SimpleNamespace

import bpy
from bpy_extras.view3d_utils import location_3d_to_region_2d
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty, PointerProperty, StringProperty
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from . import (
    BREP_KEY, FACE_ATTRIBUTE, FACE_TYPES_KEY, WORKSPACE_KEY, copy_materials,
    millimeters_per_unit, preview_mesh, preview_resolution, run_engine, viewport,
)
from . import curves, direct, sketch_editor


MODES = (
    ("AUTO", "Auto", "Select edges and faces. Double-click for a body, or Shift-double-click to add bodies"),
    ("POINT", "Vertices", "Select a CAD vertex or sketch point. Shift-click toggles curve points"),
    ("EDGE", "Edges", "Select an exact CAD edge"),
    ("FACE", "Surfaces", "Select an entire CAD face"),
    ("BODY", "Objects", "Select the whole CAD object"),
)
# Auto sits on ` (Ё on a Russian keyboard), next to 1. Blender reports the physical key, so the layout does not matter.
MODE_KEYS = {"AUTO": "ACCENT_GRAVE", "POINT": "ONE", "EDGE": "TWO", "FACE": "THREE", "BODY": "FOUR"}
MODE_KEY_LABELS = {"AUTO": "` / Ё", "POINT": "1", "EDGE": "2", "FACE": "3", "BODY": "4"}
MODE_ICONS = {"POINT": "VERTEXSEL", "EDGE": "EDGESEL", "FACE": "FACESEL", "BODY": "OBJECT_DATAMODE"}
GROUP_SELECTION_MODES = (
    ("SIMILAR_FACES", "Similar Faces", "Select faces with similar shape and size on this CAD body"),
    ("PARALLEL_FACES", "Parallel Faces", "Select planar faces parallel to the active face, including opposite sides"),
    ("SURFACE_TYPE", "Same Surface Type", "Select all faces of this surface type on the body"),
    ("FACE_BOUNDARIES", "Face Boundary Edges", "Select the boundary edges of the selected faces"),
    ("SIMILAR_EDGES", "Similar Edges", "Select edges like the selected ones: same curve, length, neighbouring surfaces and angle. With several edges picked, select the same group of edges on every copy"),
    ("REPEAT_CUTOUT_EDGES", "Repeat Cutout Edges", "Select the corresponding edges on matching inner contours of the same face"),
)
EDGE_GROUP_MODES = {"SIMILAR_EDGES", "REPEAT_CUTOUT_EDGES"}
ERRORS = (OSError, ValueError, subprocess.SubprocessError)
_draw_handle = None
_last_workspaces = {}
_primitive_previews = {}
_body_clicks = {}
_addon_keymaps = []
_curve_cycles = {}
_hidden_tool_gizmos = set()
_box_before = None
SMART_GIZMO_INTERVAL = 0.15


def body_double_click(context, event, extend):
    selection = context.window_manager.cad_workbench_selection
    if selection.mode != "AUTO" or sketch_editor.session(context) is not None or event.type != "LEFTMOUSE":
        return False
    if event.value == "DOUBLE_CLICK":
        return True
    previous = _body_clicks.get(context.area.as_pointer())
    if previous is None or event.value != "PRESS":
        return False
    last, location, was_extended = previous
    elapsed = monotonic() - last
    interval = getattr(context.preferences.inputs, "mouse_double_click_time", 350) / 1000
    return elapsed <= interval and was_extended == extend and (Vector((event.mouse_region_x, event.mouse_region_y)) - location).length <= 4


def in_workspace(context):
    return bool(context.workspace and context.workspace.get(WORKSPACE_KEY))


def remember_workspace(window, workspace):
    _last_workspaces[window.as_pointer()] = workspace.name


def previous_workspace(window):
    previous = bpy.data.workspaces.get(_last_workspaces.get(window.as_pointer(), "Layout"))
    if previous is not None and not previous.get(WORKSPACE_KEY):
        return previous
    return next((item for item in bpy.data.workspaces if not item.get(WORKSPACE_KEY)), None)


def is_body(obj):
    return obj is not None and bool(obj.get(BREP_KEY))


def is_cad(obj):
    return is_body(obj) or curves.is_profile(obj)


def select_body(context, obj, extend=False):
    if not extend:
        for selected in context.selected_objects:
            selected.select_set(False)
    selected = not (extend and obj.select_get())
    obj.select_set(selected)
    if selected:
        context.view_layer.objects.active = obj
    return selected


def point_mode(context):
    """Curve points are picked in Point mode, and in Auto mode while a sketch is open."""
    mode = context.window_manager.cad_workbench_selection.mode
    return mode == "POINT" or (mode == "AUTO" and sketch_editor.session(context) is not None)


def sketch_point_under(context, cursor):
    """The nearest editable sketch-curve point under the cursor, as (obj, 1-based index), or None."""
    choices = [
        (*candidate, obj) for obj in visible_cad_objects(context)
        if not obj.hide_select and curves.is_profile(obj) and curves.editable_points(obj)
        and (data := viewport.geometry(context, obj)) is not None
        and (candidate := viewport.pick_wire(context, obj, data, cursor, "POINT")) is not None
    ]
    if not choices:
        return None
    _, index, obj = min(choices, key=lambda choice: (round(choice[0], 2), choice[2] != context.active_object))
    return obj, index


def wire_point_under(context, cursor):
    """The nearest trimmed, joined or copied curve with a point under the cursor, or None."""
    choices = [
        (candidate[0], obj) for obj in visible_cad_objects(context)
        if not obj.hide_select and curves.TRIMMED_KEY in obj
        and (data := viewport.geometry(context, obj)) is not None
        and (candidate := viewport.pick_wire(context, obj, data, cursor, "POINT")) is not None
    ]
    return min(choices, key=lambda choice: choice[0])[1] if choices else None


def clear_selection(context):
    curves.clear_point_axis(context)
    selection = context.window_manager.cad_workbench_selection
    selection.body = None
    selection.index = 0
    selection.kind = ""
    selection.edge_set = ""
    selection.other_edges = ""
    selection.face_set = ""
    selection.point_set = ""
    context.window_manager.cad_workbench_face.object_name = ""


def store_curve_point_selection(context, groups, active=None, index=None):
    for obj in context.selected_objects:
        if obj not in groups:
            obj.select_set(False)
    clear_selection(context)
    if not groups:
        context.view_layer.objects.active = None
        return
    for obj in groups:
        obj.select_set(True)
    if active not in groups:
        active = next(iter(groups))
    if index not in groups[active]:
        index = min(groups[active])
    context.view_layer.objects.active = active
    selection = context.window_manager.cad_workbench_selection
    selection.body, selection.index, selection.kind = active, index, "POINT"
    selection.point_set = json.dumps({str(obj.session_uid): sorted(indices) for obj, indices in groups.items()})


def visible_cad_objects(context):
    editing = sketch_editor.session(context)
    if editing:
        return [obj for obj in editing.members(context) if obj.visible_get(viewport=context.space_data)]
    return scene_cad_objects(context)


def scene_cad_objects(context):
    return [
        obj for obj in context.visible_objects
        if is_cad(obj) and obj.visible_get(viewport=context.space_data)
    ]


def sketch_geometry_at(context, cursor, editing):
    objects = [(obj, model) for obj in scene_cad_objects(context)
               if (model := viewport.geometry(context, obj)) is not None]
    origin, ray = viewport.mouse_ray(context.region, context.region_data, cursor,
                                     clamp=pick_clamp(context, objects))
    if editing.visible(context) and viewport.ray_cast(editing.anchor, editing.geometry, origin, ray):
        return True
    return (any(viewport.ray_cast(obj, model, origin, ray)
                or viewport.pick_wire(context, obj, model, cursor, "EDGE")
                or viewport.pick_wire(context, obj, model, cursor, "POINT") for obj, model in objects)
            or context.scene.ray_cast(context.evaluated_depsgraph_get(), origin, ray)[0])


def pick_surface(context, obj, region, view, coord):
    origin, ray = viewport.mouse_ray(region, view, coord)
    return viewport.ray_cast(obj, viewport.geometry(context, obj), origin, ray)


def object_view_bounds(context, obj):
    data = viewport.geometry(context, obj)
    if data is None:
        return None
    positions = data.vertices or [point for edge in data.edges for point in edge]
    if not positions:
        return None
    low = Vector(tuple(min(point[axis] for point in positions) for axis in range(3)))
    high = Vector(tuple(max(point[axis] for point in positions) for axis in range(3)))
    center = obj.matrix_world @ ((low + high) / 2)
    diameter = (obj.matrix_world.to_3x3() @ (high - low)).length
    return center, max(0.001, 1.7 * diameter)


def reveal_first_primitive(context, obj):
    if not in_workspace(context) or context.area is None or context.area.type != "VIEW_3D":
        return
    view = context.region_data or context.space_data.region_3d
    if view is None or view.view_perspective == "CAMERA":
        return
    context.view_layer.update()
    if any(other != obj and is_body(other) for other in context.visible_objects):
        return
    bounds = object_view_bounds(context, obj)
    if bounds is not None and view.view_distance > 8 * bounds[1]:
        view.view_location, view.view_distance = bounds


class CADWORKBENCH_PG_selection(bpy.types.PropertyGroup):
    body: PointerProperty(type=bpy.types.Object, options={"SKIP_SAVE"})
    index: IntProperty(default=0, options={"SKIP_SAVE"})
    mode: EnumProperty(items=MODES, default="AUTO", options={"SKIP_SAVE"})
    kind: StringProperty(options={"SKIP_SAVE"})
    point: FloatVectorProperty(size=3, options={"SKIP_SAVE"})
    axis: FloatVectorProperty(size=3, options={"SKIP_SAVE"})
    edge_set: StringProperty(options={"SKIP_SAVE"})
    other_edges: StringProperty(options={"SKIP_SAVE"})
    face_set: StringProperty(options={"SKIP_SAVE"})
    point_set: StringProperty(options={"SKIP_SAVE"})

    @property
    def picked_kind(self):
        return self.kind or self.mode

    @property
    def points_by_curve(self):
        if self.picked_kind != "POINT" or self.body is None or not self.index:
            return {}
        if self.point_set:
            return {uid: tuple(indices) for uid, indices in json.loads(self.point_set).items()}
        if curves.editable_points(self.body):
            return {str(self.body.session_uid): (self.index,)}
        return {}


    def selected_points(self, obj):
        return self.points_by_curve.get(str(obj.session_uid), ())

    @property
    def edge_indices(self):
        if self.picked_kind != "EDGE" or not self.index:
            return ()
        return tuple(json.loads(self.edge_set)) if self.edge_set else (self.index,)

    @property
    def edges_by_body(self):
        groups = {uid: tuple(edges) for uid, edges in json.loads(self.other_edges).items()} if self.other_edges else {}
        if self.body and self.edge_indices:
            groups[str(self.body.session_uid)] = self.edge_indices
        return groups

    @property
    def face_indices(self):
        if self.picked_kind != "FACE" or not self.index:
            return ()
        return tuple(json.loads(self.face_set)) if self.face_set else (self.index,)

    @property
    def single_face(self):
        return len(self.face_indices) == 1


def select_edges(context, selection, obj, model, index, point, axis, extend, loop):
    groups = selection.edges_by_body if extend else {}
    uid = str(obj.session_uid)
    previous = {edge for edge in groups.pop(uid, ()) if 0 < edge <= len(model.edges) and model.edges[edge - 1]}
    picked = {index}
    if loop:
        # An open sheet border, then a cutout's contour, then a chain of tangent edges.
        picked = (model.boundary_loops.get(index) or model.inner_loops.get(index) or model.tangent_chain(index))
    indices = previous - picked if picked <= previous else previous | picked
    clear_selection(context)
    if not extend:
        select_body(context, obj)
    else:
        obj.select_set(True)
        context.view_layer.objects.active = obj
        retain_edge_groups(context, selection, groups)
    if indices:
        anchor = index if index in indices else min(indices)
        if anchor != index:
            point, axis = model.edge_position(anchor, point)
        selection.body, selection.index, selection.kind = obj, anchor, "EDGE"
        selection.point, selection.axis = point, axis
        selection.edge_set = json.dumps(sorted(indices)) if len(indices) > 1 else ""


def retain_edge_groups(context, selection, groups):
    kept = {str(obj.session_uid): groups[str(obj.session_uid)] for obj in context.selected_objects
            if str(obj.session_uid) in groups}
    selection.other_edges = json.dumps(kept) if kept else ""


def select_face(context, selection, obj, index, point, normal, extend):
    indices = set(selection.face_indices) if extend and selection.body == obj else set()
    indices.symmetric_difference_update({index})
    groups = selection.edges_by_body if extend else {}
    groups.pop(str(obj.session_uid), None)
    clear_selection(context)
    if extend:
        obj.select_set(True)
        context.view_layer.objects.active = obj
        retain_edge_groups(context, selection, groups)
    else:
        select_body(context, obj)
    if not indices:
        return
    model = viewport.geometry(context, obj)
    if index not in indices:
        index = min(indices)
        point = model.region_anchor(index)
        if point is None:
            return
        normal = model.face_normal(index)
    selection.body, selection.index, selection.kind = obj, index, "FACE"
    selection.point, selection.axis = point, normal
    if len(indices) > 1:
        selection.face_set = json.dumps(sorted(indices))
        return
    face_type = model.types[index - 1]
    if face_type != "Plane":
        from . import direct_features

        direct_features.detect_legacy_faces(context, obj)
    if direct.active_cylinder(context) is not None:
        direct.set_cylinder_face(context, obj, point, normal, face_type)


def solid_vertex_under(context, objects, cursor, clamp):
    """The vertex of a solid right under the cursor and not hidden behind a surface, as (obj, 1-based index).

    Auto mode picks it before edges and faces, like Plasticity: a corner can then be moved on its own."""
    from . import move_topology

    region, view = context.region, context.region_data
    limit = 6 * max(1, context.preferences.system.ui_scale)
    best = None
    for obj, data in objects:
        if not data.points or not move_topology.is_solid_body(obj):
            continue
        for index, point in enumerate(data.points, 1):
            world = obj.matrix_world @ point
            pixel = location_3d_to_region_2d(region, view, world)
            if pixel is None:
                continue
            distance = (pixel - cursor).length
            if distance <= limit and (best is None or distance < best[0]):
                best = distance, obj, index, world, pixel
    if best is None:
        return None
    _, obj, index, world, pixel = best
    return None if vertex_hidden(context, objects, world, pixel, clamp) else (obj, index)


def vertex_hidden(context, objects, world, pixel, clamp):
    origin, ray = viewport.mouse_ray(context.region, context.region_data, pixel, clamp=clamp)
    depth = (world - origin).length
    return any(hit is not None and hit[0] < depth * 0.998
               for hit in (viewport.ray_cast(other, data, origin, ray) for other, data in objects))


def pick_body_vertex(context, selection, obj, index, extend, previous=()):
    """Pick a solid's vertex; Shift adds it to (or takes it from) the vertices already picked on that body."""
    indices = set(previous) ^ {index} if extend else {index}
    clear_selection(context)
    if extend:
        obj.select_set(True)
        context.view_layer.objects.active = obj
    else:
        select_body(context, obj)
    if not indices:
        return
    anchor = index if index in indices else min(indices)
    selection.body, selection.index, selection.kind = obj, anchor, "POINT"
    if len(indices) > 1:
        selection.point_set = json.dumps({str(obj.session_uid): sorted(indices)})


def pick_clamp(context, objects):
    view = context.region_data
    if view.is_perspective or view.view_perspective == "CAMERA":
        return None
    towards_eye = view.view_rotation @ Vector((0, 0, 1))
    ahead = max(
        ((obj.matrix_world.translation - view.view_location).dot(towards_eye)
         + model.view_extent(obj, towards_eye) for obj, model in objects if model.vertices),
        default=0,
    )
    return max(2 * view.view_distance, ahead + view.view_distance)


def select_whole_curve(context, selection, obj, extend=False):
    """Auto mode picks a CAD curve as a whole (every segment); Edges mode still picks single segments."""
    if extend:
        selected = not obj.select_get()
        obj.select_set(selected)
        if selected:
            context.view_layer.objects.active = obj
        return
    clear_selection(context)
    select_body(context, obj)
    selection.body, selection.kind = obj, "BODY"


def curve_under_cursor(context, objects, cursor, mode):
    """The nearest CAD curve segment near the cursor, seen through bodies (curves are drawn through them)."""
    limit = (9 if mode == "AUTO" else 12) * max(1, context.preferences.system.ui_scale)
    candidates = [
        (d, index, point, axis, obj)
        for obj, data in objects if curves.is_profile(obj)
        for d, index, point, axis, _ in viewport.nearby_edges(context, obj, data, cursor, limit)
    ]
    best = min(candidates, key=lambda item: item[0], default=None)
    return None if best is None else (best[4], best[1], best[2], best[3])


def edge_visibility(context, objects, clamp):
    """(tolerance(obj), visible(candidate)): whether a point of an edge, given as (distance, edge number, local
    point, tangent, pixel, body), is not hidden behind a surface. In X-Ray and wireframe every edge is visible."""
    scale = max(1, context.preferences.system.ui_scale)
    through = wireframe_view(context) or transparent_view(context)
    models = dict(objects)
    deflection = preview_resolution(context)[0] / millimeters_per_unit(context.scene)
    view = context.region_data
    pull = viewport.edge_depth_pull(context.region, view.window_matrix, scale, view.is_perspective)

    def tolerance(obj):
        scale = max(column.length for column in obj.matrix_world.to_3x3().col)
        return max(1e-6, 2.5 * scale * (models[obj].deflection or deflection))

    def visible(candidate):
        if through:
            return True
        _, index, point, _, pixel, obj = candidate
        origin, direction = viewport.mouse_ray(context.region, view, pixel, clamp=clamp)
        edge_depth = ((obj.matrix_world @ point) - origin).dot(direction)
        epsilon = max(1e-6, edge_depth * 2e-6)
        drawn_depth = edge_depth * (1 - pull) if view.is_perspective else edge_depth - pull
        for other, data in objects:
            hit = viewport.ray_cast(other, data, origin, direction)
            depth = drawn_depth if other == obj else edge_depth
            if hit is None or hit[0] + epsilon >= depth:
                continue
            if other == obj and 0 < hit[4] <= len(data.face_edges) and index in data.face_edges[hit[4] - 1]:
                normal = (obj.matrix_world.to_3x3().inverted_safe().transposed() @ hit[3]).normalized()
                # Tessellation can cover a boundary at grazing incidence. Unrelated faces still occlude it.
                if edge_depth - hit[0] <= tolerance(obj) / max(0.16, abs(normal.dot(direction))):
                    continue
            return False
        return True

    return tolerance, visible


def nearest_visible_edge(context, objects, cursor, mode, clamp):
    from . import surfaces

    scale = max(1, context.preferences.system.ui_scale)
    limit = (9 if mode == "AUTO" else 12) * scale
    candidates = [
        (d, index, point, axis, pixel, obj)
        for obj, data in objects
        for d, index, point, axis, pixel in viewport.nearby_edges(context, obj, data, cursor, limit)
    ]
    candidates.sort(key=lambda item: item[0])
    if not candidates:
        return None
    through = wireframe_view(context) or transparent_view(context)
    tolerance, visible = edge_visibility(context, objects, clamp)
    best = next((candidate for candidate in candidates if visible(candidate)), None)
    if best is None:
        return None
    distance, index, point, axis, pixel, obj = best
    for candidate in candidates:
        gap, edge, position, tangent, projection, body = candidate
        if gap > distance + 3 * scale:
            break
        if body == obj or (projection - pixel).length > 3 * scale or not surfaces.is_loft(body):
            continue
        if obj not in surfaces.loft_inputs(body):
            continue
        _, direction = viewport.mouse_ray(context.region, context.region_data, pixel, clamp=clamp)
        depth = ((body.matrix_world @ position) - (obj.matrix_world @ point)).dot(direction)
        if abs(depth) <= tolerance(body) + tolerance(obj) and visible(candidate):
            return body, edge, position, tangent
    if not through:
        _, direction = viewport.mouse_ray(context.region, context.region_data, cursor, clamp=clamp)
        depth = (obj.matrix_world @ point).dot(direction)
        for candidate in candidates:
            gap, edge, position, tangent, projection, body = candidate
            if gap > distance + scale:
                break
            if candidate is best or (projection - pixel).length > scale:
                continue
            candidate_depth = (body.matrix_world @ position).dot(direction)
            if candidate_depth + 1e-6 < depth and visible(candidate):
                depth = candidate_depth
                obj, index, point, axis = body, edge, position, tangent
    return obj, index, point, axis


class CADWORKBENCH_OT_selection_mode(bpy.types.Operator):
    bl_idname = "cad_workbench.selection_mode"
    bl_label = "CAD Selection Mode"
    bl_options = {"INTERNAL"}
    mode: EnumProperty(items=MODES)

    @classmethod
    def poll(cls, context):
        return in_workspace(context) and context.mode == "OBJECT"

    @classmethod
    def description(cls, context, properties):
        return next(
            (f"{label} ({MODE_KEY_LABELS[mode]})\n{help_text}" for mode, label, help_text in MODES
             if mode == properties.mode),
            cls.bl_label,
        )

    def execute(self, context):
        clear_selection(context)
        context.window_manager.cad_workbench_selection.mode = self.mode
        if context.area is not None:
            restore_selection_tool(context)
            context.area.tag_redraw()
        return {"FINISHED"}


class CADWORKBENCH_OT_select_group(bpy.types.Operator):
    bl_idname = "cad_workbench.select_group"
    bl_label = "Select CAD Group"
    bl_options = {"INTERNAL"}

    mode: EnumProperty(items=GROUP_SELECTION_MODES)

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        selection = context.window_manager.cad_workbench_selection
        return (in_workspace(context) and context.mode == "OBJECT" and sketch_editor.session(context) is None
                and context.area is not None and is_body(obj) and obj.select_get() and selection.body == obj
                and bool(selection.edge_indices or selection.face_indices))

    @classmethod
    def description(cls, context, properties):
        return next((help_text for key, _, help_text in GROUP_SELECTION_MODES if key == properties.mode), cls.bl_label)

    def execute(self, context):
        obj = context.active_object
        selection = context.window_manager.cad_workbench_selection
        model = viewport.geometry(context, obj)
        if model is None:
            return {"CANCELLED"}
        index = selection.index
        try:
            if self.mode in EDGE_GROUP_MODES:
                if not selection.edge_indices or not 1 <= index <= len(model.edges):
                    raise ValueError("Select a CAD edge first.")
                request = {"action": "MATCH_TOPOLOGY", "brep": obj[BREP_KEY], "mode": self.mode, "index": index}
                request["edges"] = list(selection.edge_indices)
                edges = set(run_engine(context, request)["indices"]) - model.seam_edges
                if self.mode == "REPEAT_CUTOUT_EDGES" and edges.issubset(selection.edge_indices):
                    self.report({"INFO"}, "No other matching inner contours on this face.")
                selection.mode = "EDGE"
                selection.edge_set = json.dumps(sorted(edges)) if len(edges) > 1 else ""
            else:
                if not selection.face_indices or not 1 <= index <= len(model.types):
                    raise ValueError("Select a CAD face first.")
                self.select_from_face(context, obj, model, selection)
        except ERRORS as error:
            self.report({"INFO"}, str(error))
            return {"CANCELLED"}
        context.area.tag_redraw()
        return {"FINISHED"}

    def select_from_face(self, context, obj, model, selection):
        if self.mode == "FACE_BOUNDARIES":
            counts = Counter(edge for face in selection.face_indices if 0 < face <= len(model.face_edges)
                             for edge in model.face_edges[face - 1])
            edges = sorted(edge for edge, count in counts.items() if count == 1 and edge not in model.seam_edges
                           and 0 < edge <= len(model.edges) and len(model.edges[edge - 1]) >= 2)
            if not edges:
                raise ValueError("These faces have no selectable boundary edges.")
            index = edges[0]
            point, axis = model.edge_position(index, Vector(selection.point))
            clear_selection(context)
            selection.body, selection.index, selection.mode, selection.kind = obj, index, "EDGE", "EDGE"
            selection.point, selection.axis = point, axis
            selection.edge_set = json.dumps(edges) if len(edges) > 1 else ""
            return

        face = selection.index
        if self.mode == "SURFACE_TYPE":
            faces = [number for number, kind in enumerate(model.types, 1) if kind == model.types[face - 1]]
        else:
            faces = run_engine(context, {"action": "MATCH_TOPOLOGY", "brep": obj[BREP_KEY],
                                         "mode": self.mode, "index": face})["indices"]
        selection.mode = "FACE"
        selection.face_set = json.dumps(faces) if len(faces) > 1 else ""
        if len(faces) > 1:
            context.window_manager.cad_workbench_face.object_name = ""


def selection_snapshot(context):
    """What is picked now: a box with Shift or Ctrl starts from it, not from what the press on the way changed."""
    selection = context.window_manager.cad_workbench_selection
    body, kind = selection.body, selection.picked_kind if selection.index else ""
    objects = list(context.selected_objects)
    points = selection.points_by_curve
    if kind == "POINT" and body is not None and not points:
        points = {str(body.session_uid): (selection.index,)}
    return SimpleNamespace(body=body if body in objects else None, kind=kind, objects=objects,
                           edges=selection.edges_by_body, faces=selection.face_indices, points=points)


def box_owner(hits, enclosed, active):
    """The body a box means when only one can be picked on: one wholly in the box, then the active one, then the
    one with the most hits. Sketch regions come last."""
    return max(hits, key=lambda obj: (curves.REGION_KEY not in obj, obj in enclosed, obj == active, len(hits[obj])))


def pick_edge_groups(context, groups, owner):
    """Select the edges {body: numbers}, with the arrow of Fillet and the like on the owner's lowest one."""
    selection = context.window_manager.cad_workbench_selection
    clear_selection(context)
    for obj in context.selected_objects:
        if obj not in groups:
            obj.select_set(False)
    for obj in groups:
        obj.select_set(True)
    context.view_layer.objects.active = owner
    retain_edge_groups(context, selection, {str(obj.session_uid): sorted(edges) for obj, edges in groups.items()
                                            if obj != owner})
    edges = sorted(groups[owner])
    model = viewport.geometry(context, owner)
    line = model.edges[edges[0] - 1]
    middle = (len(line) - 1) // 2
    selection.body, selection.index, selection.kind = owner, edges[0], "EDGE"
    selection.point, selection.axis = model.edge_position(edges[0], (line[middle] + line[middle + 1]) / 2)
    selection.edge_set = json.dumps(edges) if len(edges) > 1 else ""


def pick_faces(context, obj, faces):
    selection = context.window_manager.cad_workbench_selection
    model = viewport.geometry(context, obj)
    faces = sorted(faces)
    point = model.region_anchor(faces[0])
    if point is None:
        return
    select_face(context, selection, obj, faces[0], point, model.face_normal(faces[0]), False)
    if len(faces) > 1:
        selection.face_set = json.dumps(faces)
        context.window_manager.cad_workbench_face.object_name = ""


class CADWORKBENCH_OT_select_curve_points_box(bpy.types.Operator):
    """Box selection in the current selection mode. Dragged left to right it takes what lies wholly inside the
    box, right to left also what it touches."""
    bl_idname = "cad_workbench.select_curve_points_box"
    bl_label = "Box Select"
    bl_options = {"INTERNAL", "BLOCKING"}
    toolbar: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})
    # Started by a press of the CAD Select tool: a box only once the mouse is dragged, else nothing.
    pending: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})
    handle = None

    @classmethod
    def poll(cls, context):
        return (context.mode == "OBJECT" and in_workspace(context) and context.region_data is not None
                and (point_mode(context) or sketch_editor.session(context) is None))

    def invoke(self, context, event):
        global _box_before
        if self.toolbar:
            tool = context.workspace.tools.from_space_view3d_mode(context.mode, create=False)
            if tool is None or tool.idname not in {"builtin.select_box", CADWORKBENCH_WST_face.bl_idname}:
                return {"PASS_THROUGH"}
        self.before, _box_before = _box_before or selection_snapshot(context), None
        self.area, self.region = context.area, context.region
        self.current = (event.mouse_x - self.region.x, event.mouse_y - self.region.y)
        self.start = ((event.mouse_prev_press_x - self.region.x, event.mouse_prev_press_y - self.region.y)
                      if self.toolbar else self.current if self.pending else None)
        self.extend, self.subtract = event.shift, event.ctrl
        if not self.pending:
            self.show()
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def show(self):
        self.handle = bpy.types.SpaceView3D.draw_handler_add(self.draw_box, (), "WINDOW", "POST_PIXEL")
        self.area.header_text_set("Box Select · Left to right: enclosed · Right to left: also touched · "
                                  "Shift adds · Ctrl subtracts")
        self.area.tag_redraw()

    def draw_box(self):
        if self.start is None or bpy.context.region != self.region:
            return
        from .cad_ui import draw_dock_lines

        x0, y0 = self.start
        x1, y1 = self.current
        color = (0.55, 0.92, 0.6) if x1 < x0 else (0.64, 0.84, 1)
        old_blend = gpu.state.blend_get()
        gpu.state.blend_set("ALPHA")
        fill = gpu.shader.from_builtin("UNIFORM_COLOR")
        fill.bind()
        fill.uniform_float("color", (*color, 0.08))
        batch_for_shader(fill, "TRIS", {"pos": ((x0, y0), (x1, y0), (x1, y1), (x0, y1))},
                         indices=((0, 1, 2), (0, 2, 3))).draw(fill)
        shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
        draw_dock_lines(shader, (((x0, y0), (x0, y1), (x1, y1), (x1, y0), (x0, y0)),), 0, 0, 1, (*color, 1))
        gpu.state.blend_set(old_blend)

    def cancel(self, context):
        if self.handle is None:
            return
        bpy.types.SpaceView3D.draw_handler_remove(self.handle, "WINDOW")
        self.handle = None
        self.area.header_text_set(None)
        self.area.tag_redraw()

    def modal(self, context, event):
        if self.pending:
            if event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"}:
                self.current = (event.mouse_x - self.region.x, event.mouse_y - self.region.y)
                inputs, scale = context.preferences.inputs, max(1, context.preferences.system.ui_scale)
                if (Vector(self.current) - Vector(self.start)).length < inputs.drag_threshold_mouse * scale:
                    return {"PASS_THROUGH"}
                self.pending = False
                self.show()
                return {"RUNNING_MODAL"}
            if event.type == "NONE" or event.type.startswith("TIMER"):
                return {"PASS_THROUGH"}
            return {"CANCELLED", "PASS_THROUGH"}   # released in place: it was a click
        if context.area != self.area or event.type in {"ESC", "RIGHTMOUSE"}:
            self.cancel(context)
            return {"CANCELLED"}
        self.current = (event.mouse_x - self.region.x, event.mouse_y - self.region.y)
        if event.type == "LEFTMOUSE" and event.value == "PRESS" and self.start is None:
            self.start = self.current
            self.extend |= event.shift
            self.subtract |= event.ctrl
        elif event.type == "LEFTMOUSE" and event.value == "RELEASE" and self.start is not None:
            try:
                self.select_box(context)
            finally:
                self.cancel(context)
            return {"FINISHED"}
        self.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def combine(self, old, hits):
        old, hits = set(old), set(hits)
        return old - hits if self.subtract else old | hits if self.extend else hits

    def select_box(self, context):
        from . import direct_features

        (x0, x1), (y0, y1) = (sorted(values) for values in zip(self.start, self.current))
        self.box, self.touching = (x0, y0, x1, y1), self.current[0] < self.start[0]
        if sketch_editor.session(context) is not None:
            self.store_curve_points(context, self.curve_point_hits(context))
            return
        self.objects = [(obj, model) for obj in visible_cad_objects(context) if not obj.hide_select
                        and (model := viewport.geometry(context, obj)) is not None]
        self.models = dict(self.objects)
        self.enclosed = {obj for obj, model in self.objects if viewport.body_in_box(context, obj, model, self.box)}
        self.clamp = pick_clamp(context, self.objects)
        self.through = wireframe_view(context) or transparent_view(context)
        mode = context.window_manager.cad_workbench_selection.mode
        if (panel := direct_features.open_edge_panel(context)) is not None:
            self.select_panel_edges(context, *panel)
        elif mode == "POINT":
            self.select_points(context)
        elif mode == "BODY":
            self.select_objects(context, [obj for obj in context.visible_objects if not obj.hide_select])
        elif mode == "FACE" or (mode == "AUTO" and self.before.kind == "FACE" and (self.extend or self.subtract)):
            self.select_faces(context)
        else:
            self.select_edges(context, mode)

    def curve_point_hits(self, context):
        groups = {}
        for obj in visible_cad_objects(context):
            if obj.hide_select or not curves.is_profile(obj):
                continue
            model = viewport.geometry(context, obj)
            if model is None:
                continue
            if not curves.editable_points(obj):
                # A trimmed or joined curve with a point in the box gets its editable points back first.
                pixels = [location_3d_to_region_2d(self.region, context.region_data, obj.matrix_world @ point)
                          for point in model.points]
                if (not any(pixel is not None and viewport.in_box(tuple(pixel), self.box) for pixel in pixels)
                        or not curves.make_points_editable(context, obj)):
                    continue
                model = viewport.geometry(context, obj)
            hits = set()
            for index, point in enumerate(model.points, 1):
                if index in model.bevelled and not obj.select_get():
                    continue
                pixel = location_3d_to_region_2d(self.region, context.region_data, obj.matrix_world @ point)
                if pixel is not None and viewport.in_box(tuple(pixel), self.box):
                    hits.add(index)
            groups[obj] = hits
        return groups

    def store_curve_points(self, context, groups):
        combined = {obj: self.combine(self.before.points.get(str(obj.session_uid), ()), hits)
                    for obj, hits in groups.items()}
        store_curve_point_selection(context, {obj: sorted(indices) for obj, indices in combined.items() if indices},
                                    context.active_object)

    def select_points(self, context):
        """Points of sketch curves, or vertices of one solid; with both in the box, the kind picked before."""
        from . import move_topology

        curve_hits = self.curve_point_hits(context)
        hits = {}
        for obj, model in self.objects:
            if not model.points or not move_topology.is_solid_body(obj):
                continue
            found = set()
            for index, point in enumerate(model.points, 1):
                world = obj.matrix_world @ point
                pixel = location_3d_to_region_2d(self.region, context.region_data, world)
                if (pixel is not None and viewport.in_box(tuple(pixel), self.box)
                        and (self.through or obj in self.enclosed
                             or not vertex_hidden(context, self.objects, world, pixel, self.clamp))):
                    found.add(index)
            if found:
                hits[obj] = found
        adding = self.extend or self.subtract
        last = self.before.body if adding and self.before.kind == "POINT" else None
        favourite = last or context.active_object
        if not hits or not move_topology.is_solid_body(favourite) and any(curve_hits.values()):
            if last is None or not move_topology.is_solid_body(last):
                self.store_curve_points(context, curve_hits)
            return
        if last is not None and not move_topology.is_solid_body(last):
            return
        owner = last or box_owner(hits, self.enclosed, context.active_object)
        old = self.before.points.get(str(owner.session_uid), ()) if last else ()
        indices = sorted(self.combine(old, hits.get(owner, ())))
        if not indices:
            clear_selection(context)
            return
        selection = context.window_manager.cad_workbench_selection
        pick_body_vertex(context, selection, owner, indices[0], False)
        if len(indices) > 1:
            selection.point_set = json.dumps({str(owner.session_uid): indices})

    def edge_hits(self, context, obj, visible):
        model = self.models[obj]
        found = viewport.edges_in_box(context, obj, model, self.box, self.touching)
        # A body wholly in the box gives all its edges, the ones at the back too.
        hits = {index for index, samples in found.items() if obj in self.enclosed
                or any(visible((0, index, point, None, pixel, obj)) for point, pixel in samples)}
        if not self.subtract and model.solid_count and (sharp := hits - model.smooth_edges):
            return sharp   # smooth joints cannot be rounded and would fail the Fillet of all the others
        return hits

    def select_edges(self, context, mode):
        """Edges of all bodies in the box. Curves only when it holds no body's edges: whole ones in Auto."""
        visible = edge_visibility(context, self.objects, self.clamp)[1]
        bodies = [obj for obj, _ in self.objects if not curves.is_profile(obj) and curves.REGION_KEY not in obj]
        hits = {obj: found for obj in bodies if (found := self.edge_hits(context, obj, visible))}
        if not hits:
            wires = [obj for obj, _ in self.objects if curves.is_profile(obj)]
            if mode == "AUTO":
                if any(self.object_hit(context, obj) for obj in wires):
                    self.select_objects(context, wires)
                    return
            else:
                hits = {obj: found for obj in wires if (found := self.edge_hits(context, obj, visible))}
        old = {}
        if self.extend or self.subtract:
            old = {obj: edges for obj in self.before.objects if (edges := self.before.edges.get(str(obj.session_uid)))}
            if not hits and not old:
                return
        groups = {obj: edges for obj in {**old, **hits}
                  if (edges := self.combine(old.get(obj, ()), hits.get(obj, ())))}
        if not groups:
            clear_selection(context)
            return
        owner = (self.before.body if old and self.before.body in groups
                 else box_owner(groups, self.enclosed, context.active_object))
        pick_edge_groups(context, groups, owner)

    def select_panel_edges(self, context, operator, body):
        """With a Fillet or Chamfer panel open, the box changes the edges it works on."""
        from . import direct_features

        if body not in self.models:
            return
        old = direct_features.panel_edges(operator)
        visible = edge_visibility(context, self.objects, self.clamp)[1]
        edges = sorted(self.combine(old, self.edge_hits(context, body, visible)) & self.models[body].fillet_edges)
        pick_edge_groups(context, {body: edges or old}, body)
        if edges and edges != sorted(old):
            direct_features.set_panel_edges(context, operator, edges)

    def select_faces(self, context):
        """Faces of one body, as Push Face, Extrude and the like take them."""
        hits = {}
        for obj, model in self.objects:
            found = viewport.faces_in_box(context, obj, model, self.box, self.touching)
            faces = {face for face, pixels in found.items() if self.through or obj in self.enclosed
                     or any(self.face_seen(context, obj, face, pixel) for pixel in pixels)}
            if faces:
                hits[obj] = faces
        adding = self.extend or self.subtract
        last = self.before.body if adding and self.before.kind == "FACE" else None
        if last is None and (not hits or self.subtract):
            if not adding:
                clear_selection(context)
            return
        owner = last or box_owner(hits, self.enclosed, context.active_object)
        faces = self.combine(self.before.faces if last else (), hits.get(owner, ()))
        if faces:
            pick_faces(context, owner, faces)
        else:
            clear_selection(context)

    def face_seen(self, context, obj, face, pixel):
        origin, ray = viewport.mouse_ray(context.region, context.region_data, pixel, clamp=self.clamp)
        hits = [hit for other, model in self.objects if (hit := viewport.ray_cast(other, model, origin, ray)) is not None]
        nearest = min(hits, key=lambda hit: hit[0], default=None)
        return nearest is not None and nearest[1] == obj and nearest[4] == face

    def object_hit(self, context, obj):
        model = self.models.get(obj)
        if model is None:
            # A mesh, light or empty of Blender's own, by its bounding box.
            pixels, ahead, _ = viewport.screen_points(context, obj, list(obj.bound_box) if obj.type != "EMPTY" else [(0, 0, 0)])
            inside = ahead & viewport.in_box(pixels, self.box)
            return bool(inside.any() if self.touching else inside.all())
        if obj in self.enclosed or not self.touching:
            return obj in self.enclosed
        return bool(viewport.edges_in_box(context, obj, model, self.box, True)
                    or viewport.faces_in_box(context, obj, model, self.box, True))

    def select_objects(self, context, choices):
        result = self.combine(self.before.objects, [obj for obj in choices if self.object_hit(context, obj)])
        clear_selection(context)
        for obj in context.selected_objects:
            if obj not in result:
                obj.select_set(False)
        for obj in result:
            obj.select_set(True)
        if not result:
            return
        active = context.active_object
        if active not in result:
            active = next(iter(sorted(result, key=lambda obj: (not is_cad(obj), obj.name))))
            context.view_layer.objects.active = active
        if is_cad(active):
            selection = context.window_manager.cad_workbench_selection
            selection.body, selection.kind = active, "BODY"


class CADWORKBENCH_OT_select_topology(bpy.types.Operator):
    bl_idname = "cad_workbench.select_topology"
    bl_label = "Select CAD Geometry"
    bl_options = {"INTERNAL"}
    extend: BoolProperty(default=False, options={"HIDDEN"})
    loop: BoolProperty(default=False, options={"HIDDEN"})
    body_click: BoolProperty(default=False, options={"HIDDEN", "SKIP_SAVE"})
    # Set by the 3D View click keymap: a click while Move, Rotate, Scale or another non-CAD tool is active.
    any_tool: BoolProperty(default=False, options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and in_workspace(context) and context.region_data is not None

    def invoke(self, context, event):
        global _box_before
        from . import cad_ui

        press = (event.type == "LEFTMOUSE" and event.value == "PRESS"
                 and not (self.any_tool or self.loop or self.body_click)
                 and cad_ui.dock_action(context, (event.mouse_region_x, event.mouse_region_y)) is None)
        before = selection_snapshot(context) if press else None
        running = len(context.window.modal_operators)
        result = self.pick(context, event)
        # Dragging on from the press draws a selection box, unless the press started a move of a point or corner.
        if (press and result == {"FINISHED"} and len(context.window.modal_operators) == running
                and bpy.ops.cad_workbench.select_curve_points_box.poll()):
            _box_before = before
            try:
                bpy.ops.cad_workbench.select_curve_points_box("INVOKE_DEFAULT", pending=True)
            finally:
                _box_before = None
        return result

    def pick(self, context, event):
        from . import cad_ui, history_ui

        if self.any_tool and (face_tool_active(context) or context.area is None
                              or getattr(context.region, "type", "") != "WINDOW"):
            return {"PASS_THROUGH"}   # the CAD Select tool's own keymap handles its clicks
        location = event.mouse_region_x, event.mouse_region_y
        if not self.extend and not self.loop and cad_ui.dock_action(context, location) is not None:
            bpy.ops.cad_workbench.dock_click("INVOKE_DEFAULT")
            return {"FINISHED"}
        if cad_ui.menu_is_open(context):
            bpy.ops.cad_workbench.close_dock()
        cursor = Vector(location)
        selection = context.window_manager.cad_workbench_selection
        mode = selection.mode
        from . import move_topology

        # Vertices already picked on a solid, for Shift-click (the pick below clears the selection first).
        body_vertices = ((selection.body, move_topology.picked_vertices(selection, selection.body))
                         if selection.body is not None and selection.body.select_get() else (None, ()))
        if self.loop and mode not in {"AUTO", "EDGE"}:
            return {"PASS_THROUGH"}
        editing = sketch_editor.session(context)
        whole = self.body_click or event.value == "DOUBLE_CLICK"
        key = context.area.as_pointer()
        if mode == "AUTO" and editing is None and not self.loop and event.type == "LEFTMOUSE":
            whole = whole or body_double_click(context, event, self.extend)
            if whole:
                _body_clicks.pop(key, None)
            elif event.value == "PRESS":
                _body_clicks[key] = monotonic(), cursor, self.extend
        else:
            _body_clicks.pop(key, None)
        if whole:
            if mode != "AUTO" or editing is not None:
                return {"PASS_THROUGH"}
            mode = "BODY"
        if not whole and not self.loop and point_mode(context) and sketch_point_under(context, cursor) is None:
            wire = wire_point_under(context, cursor)
            if wire is not None and not curves.make_points_editable(context, wire):
                self.report({"INFO"}, "The points of this curve cannot be moved. "
                                      "Rebuild Curve turns it into an editable spline.")
        if (mode == "AUTO" and editing is not None and not whole and not self.loop
                and sketch_point_under(context, cursor) is not None):
            mode = "POINT"   # a sketch curve point under the cursor wins over regions and edges
        kept_edges = selection.edges_by_body if self.extend and editing is not None else {}
        if editing is not None and mode in {"AUTO", "FACE"}:
            clear_selection(context)
            if kept_edges:
                retain_edge_groups(context, selection, kept_edges)
            if sketch_editor.select_region(context, event):
                return {"FINISHED"}
        objects = [
            (obj, data) for obj in visible_cad_objects(context) if not obj.hide_select
            and (data := viewport.geometry(context, obj)) is not None
        ]
        clamp = pick_clamp(context, objects)
        if mode == "AUTO" and editing is None and not self.loop and event.type == "LEFTMOUSE":
            vertex = solid_vertex_under(context, objects, cursor, clamp)
            if vertex is not None:
                obj, index = vertex
                previous = body_vertices[1] if body_vertices[0] == obj else ()
                pick_body_vertex(context, selection, obj, index, self.extend, previous)
                context.area.tag_redraw()
                if (not self.extend and event.value == "PRESS"
                        and bpy.ops.cad_workbench.move_topology.poll()):
                    # Press and drag moves the corner at once; a plain click only picks it.
                    bpy.ops.cad_workbench.move_topology("INVOKE_DEFAULT", drag_handle=True)
                return {"FINISHED"}
        if (editing is not None and self.extend and mode in {"AUTO", "POINT"} and not self.loop
                and sketch_point_under(context, cursor) is None):
            # In a sketch, shift-click a body's edge to use it with the sketch curves (as a Loft section).
            # The sketch only lists its own curves as pickable, so look at the scene's bodies here.
            bodies = [(obj, data) for obj in context.visible_objects if is_body(obj) and not obj.hide_select
                      and not curves.is_profile(obj) and curves.REGION_KEY not in obj and obj != editing.anchor
                      and (data := viewport.geometry(context, obj)) is not None]
            edge = nearest_visible_edge(context, bodies, cursor, "AUTO", clamp) if bodies else None
            if edge is not None:
                obj, index, point, axis = edge
                select_edges(context, selection, obj, viewport.geometry(context, obj), index, point, axis, True, False)
                context.area.tag_redraw()
                return {"FINISHED"}
        if mode in {"AUTO", "EDGE"} and editing is None and not (self.extend or self.loop):
            # Click cycle: the first click picks a curve under the cursor, even one lying on a face or behind
            # a body; a second click on the same spot picks the body's edge or face there instead.
            curve = curve_under_cursor(context, objects, cursor, mode)
            previous = _curve_cycles.pop(key, None)
            if curve is not None:
                obj = curve[0]
                again = (previous is not None and previous[0] == obj.session_uid
                         and (previous[1] - cursor).length <= 6 * max(1, context.preferences.system.ui_scale)
                         and selection.body == obj and selection.picked_kind in {"EDGE", "BODY"}
                         and obj.select_get())
                rest = [(other, data) for other, data in objects if not curves.is_profile(other)]
                if again:
                    ray_origin, ray_direction = viewport.mouse_ray(context.region, context.region_data, cursor,
                                                                   clamp=clamp)
                    again = (nearest_visible_edge(context, rest, cursor, mode, clamp) is not None
                             or any(viewport.ray_cast(other, data, ray_origin, ray_direction) is not None
                                    for other, data in rest))
                if again:
                    objects = rest
                else:
                    _, index, point, axis = curve
                    if mode == "AUTO":
                        select_whole_curve(context, selection, obj)
                    else:
                        select_edges(context, selection, obj, viewport.geometry(context, obj), index, point, axis,
                                     False, False)
                    _curve_cycles[key] = obj.session_uid, cursor.copy()
                    context.area.tag_redraw()
                    return {"FINISHED"}
        origin, ray = viewport.mouse_ray(context.region, context.region_data, cursor, clamp=clamp)
        hits = [hit for obj, data in objects if (hit := viewport.ray_cast(obj, data, origin, ray)) is not None]
        hit = min(hits, key=lambda value: value[0], default=None)
        if hit is not None and mode in {"AUTO", "FACE"}:
            depth = hit[0]
            hit = min(
                (candidate for candidate in hits if curves.REGION_KEY in candidate[1] and candidate[0] <= depth + 1e-6),
                key=lambda value: value[0], default=hit,
            )
        extend_section = (self.extend and not self.loop and editing is None
                          and is_body(selection.body) and selection.body.select_get()
                          and bool(selection.edge_indices or selection.face_indices))
        pick_edge = mode in {"AUTO", "EDGE"} and not (editing is not None and mode == "AUTO")
        if pick_edge or (mode == "FACE" and extend_section):
            edge = nearest_visible_edge(context, objects, cursor, mode, clamp)
            if edge is not None:
                obj, index, point, axis = edge
                if extend_section and curves.is_profile(obj):
                    obj.select_set(not obj.select_get())
                    context.area.tag_redraw()
                    return {"FINISHED"}
                if pick_edge and mode == "AUTO" and editing is None and not self.loop and curves.is_profile(obj):
                    select_whole_curve(context, selection, obj, self.extend)
                    context.area.tag_redraw()
                    return {"FINISHED"}
                if pick_edge:
                    select_edges(context, selection, obj, viewport.geometry(context, obj), index, point, axis,
                                 self.extend, self.loop)
                    context.area.tag_redraw()
                    return {"FINISHED"}
            if self.loop:
                return {"FINISHED"}
        if (hit is None and event.type == "LEFTMOUSE" and event.value == "PRESS"
                and not (self.extend or event.ctrl or event.alt or event.shift or event.oskey)
                and history_ui.options_for(context) is not None):
            on_wire = any(viewport.pick_wire(context, obj, model, cursor, "EDGE") for obj, model in objects)
            if not on_wire and not context.scene.ray_cast(context.evaluated_depsgraph_get(), origin, ray)[0]:
                history_ui.reset_options(context)
                clear_selection(context)
                context.area.tag_redraw()
                return {"FINISHED"}
        if mode == "EDGE" and editing is None:
            if not self.extend:
                clear_selection(context)
            context.area.tag_redraw()
            return {"FINISHED"}
        if hit is not None and mode in {"AUTO", "FACE"}:
            _, obj, point, normal, face_index = hit
            select_face(context, selection, obj, face_index, point, normal, self.extend)
            context.area.tag_redraw()
            return {"FINISHED"}
        groups = selection.edges_by_body if self.extend and (mode == "BODY" or editing is not None) else {}
        point_groups = selection.points_by_curve if mode == "POINT" else {}
        if not self.extend and mode == "POINT":
            picked = sketch_point_under(context, cursor)
            obj, index = picked if picked else (None, 0)
            if (obj is not None and index in point_groups.get(str(obj.session_uid), ())
                    and sum(map(len, point_groups.values())) > 1 and obj.select_get()
                    and bpy.ops.cad_workbench.move_curve_point.poll()):
                # Dragging one of several selected points moves them all; a plain click keeps only that one.
                context.view_layer.objects.active = obj
                selection.body, selection.index, selection.kind = obj, index, "POINT"
                bpy.ops.cad_workbench.move_curve_point("INVOKE_DEFAULT", drag=True, keep_group=True)
                return {"FINISHED"}
            point_groups = {}
        clear_selection(context)
        if mode == "POINT":
            choices = [
                (*candidate, obj) for obj, data in objects
                if (hit is None or obj == hit[1] or not is_body(obj))
                and (candidate := viewport.pick_wire(context, obj, data, cursor, mode)) is not None
            ]
            if choices:
                _, index, obj = min(choices, key=lambda choice: (
                    round(choice[0], 2), is_body(choice[2]), choice[2] != context.active_object,
                ))
                if move_topology.is_solid_body(obj):
                    previous = body_vertices[1] if body_vertices[0] == obj else ()
                    pick_body_vertex(context, selection, obj, index, self.extend, previous)
                    context.area.tag_redraw()
                    if not self.extend and bpy.ops.cad_workbench.move_topology.poll():
                        bpy.ops.cad_workbench.move_topology("INVOKE_DEFAULT", drag_handle=True)
                    return {"FINISHED"}
                if self.extend and curves.editable_points(obj):
                    selected_points = {
                        peer: set(point_groups[str(peer.session_uid)]) for peer in context.selected_objects
                        if str(peer.session_uid) in point_groups
                    }
                    indices = selected_points.get(obj, set()) ^ {index}
                    if indices:
                        selected_points[obj] = indices
                    else:
                        selected_points.pop(obj, None)
                    store_curve_point_selection(context, selected_points, obj, index)
                    context.area.tag_redraw()
                    return {"FINISHED"}
                if select_body(context, obj, self.extend):
                    selection.body, selection.index, selection.kind = obj, index, "POINT"
                context.area.tag_redraw()
                if not self.extend and bpy.ops.cad_workbench.move_curve_point.poll():
                    bpy.ops.cad_workbench.move_curve_point("INVOKE_DEFAULT", drag=True)
                elif not self.extend and bpy.ops.cad_workbench.move_vertex.poll():
                    bpy.ops.cad_workbench.move_vertex("INVOKE_DEFAULT", drag=True)
                return {"FINISHED"}
            if hit is not None:
                context.area.tag_redraw()
                return {"FINISHED"}
        elif hit is not None:
            obj = hit[1]
            additive = self.extend and whole
            if additive:
                obj.select_set(True)
                context.view_layer.objects.active = obj
            if (additive or select_body(context, obj, self.extend)) and mode == "BODY":
                selection.body, selection.kind = obj, "BODY"
            if groups:
                retain_edge_groups(context, selection, groups)
            context.area.tag_redraw()
            return {"FINISHED"}
        if mode == "BODY" or (editing is not None and mode in {"AUTO", "POINT"}):
            paths = [(candidate[0], obj) for obj, data in objects
                     if (candidate := viewport.pick_wire(context, obj, data, cursor, "EDGE")) is not None]
            if paths:
                _, obj = min(paths, key=lambda item: item[0])
                if self.extend and whole:
                    obj.select_set(True)
                    context.view_layer.objects.active = obj
                    selection.body, selection.kind = obj, "BODY"
                elif select_body(context, obj, self.extend):
                    selection.body, selection.kind = obj, "BODY"
                if groups:
                    retain_edge_groups(context, selection, groups)
                return {"FINISHED"}
        context.area.tag_redraw()
        if editing is not None:
            return {"FINISHED"}
        bpy.ops.view3d.select("EXEC_DEFAULT", location=location, toggle=self.extend, deselect_all=not self.extend)
        return {"FINISHED"}


class CADWORKBENCH_OT_mesh_edit_guard(bpy.types.Operator):
    bl_idname = "cad_workbench.mesh_edit_guard"
    bl_label = "CAD Editing"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and in_workspace(context) and is_cad(context.active_object)

    def execute(self, context):
        self.report({"INFO"}, "Use CAD selection modes: ` (Ё) for Auto, 1–4 for the rest. Move a sketch point with G.")
        return {"FINISHED"}


def apply_surface_normals(mesh, result):
    """Give a mesh copy the exact OCCT surface normals as custom normals, so curved faces shade like the
    CAD body at whatever density the copy was made; a corner without one keeps its face normal."""
    surface_normals = result.get("surface_normals")
    if not surface_normals:
        return
    per_face = [dict(face) for face in surface_normals]
    loop_normals = []
    for polygon, (face, triangle) in zip(mesh.polygons, zip(result["face_indices"], result["triangles"])):
        normals = per_face[face - 1] if 0 < face <= len(per_face) else {}
        fallback = tuple(polygon.normal)
        if not polygon.use_smooth:
            loop_normals.extend((fallback,) * len(triangle))
            continue
        for vertex in triangle:
            loop_normals.append(tuple(normals.get(vertex) or fallback))
    if len(loop_normals) == len(mesh.loops):
        mesh.normals_split_custom_set(loop_normals)


class CADWORKBENCH_OT_mesh_copy(bpy.types.Operator):
    bl_idname = "cad_workbench.mesh_copy"
    bl_label = "Create Mesh Copy"
    bl_description = "Create an editable Blender mesh from the current CAD body"
    bl_options = {"UNDO"}

    density: EnumProperty(name="Density", default="MEDIUM", items=(
        ("LOW", "Coarse", "Use fewer vertices and faces on curved surfaces"),
        ("MEDIUM", "Standard", "Use the standard mesh-copy density"),
        ("HIGH", "Fine", "Use more samples to follow curves and rounded faces"),
        ("CUSTOM", "Custom", "Set the curve tolerance and angular tolerance"),
    ))
    curve_tolerance: FloatProperty(
        name="Curve Tolerance (mm)", default=0.1, min=0.001, soft_max=10, precision=3,
        description="Allow a larger deviation from the CAD curves to create fewer segments",
    )
    angle_tolerance: FloatProperty(
        name="Angle Tolerance", default=0.25, min=radians(1), max=radians(90), subtype="ANGLE",
        description="Allow a larger angle between samples to create fewer segments on rounded faces",
    )

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and is_cad(context.active_object)

    def resolution(self, context):
        if self.density == "CUSTOM":
            return self.curve_tolerance, self.angle_tolerance
        return preview_resolution(context, quality=self.density)

    def invoke(self, context, event):
        if not self.properties.is_property_set("curve_tolerance"):
            self.curve_tolerance = preview_resolution(context, mesh_output=True)[0]
        return context.window_manager.invoke_props_dialog(self, width=360, confirm_text="Create Mesh")

    def draw(self, context):
        layout = self.layout
        layout.row(align=True).prop(self, "density", expand=True)
        body = is_body(context.active_object)
        if self.density == "CUSTOM":
            layout.prop(self, "curve_tolerance")
            if body:
                layout.prop(self, "angle_tolerance")
        else:
            linear, angular = self.resolution(context)
            row = layout.row()
            row.label(text=f"Curve Tolerance   {linear:.4g} mm")
            if body:
                row.label(text=f"Angle   {degrees(angular):.1f}°")

    def execute(self, context):
        source = context.active_object
        name = f"{source.name} Mesh"
        resolution = self.resolution(context)
        try:
            if is_body(source):
                request = {**viewport.preview_request(source), "action": "MESH_COPY"}
                result = run_engine(context, request, resolution=resolution)
                mesh = preview_mesh(context, name, result)
                apply_surface_normals(mesh, result)
                mesh.attributes.remove(mesh.attributes[FACE_ATTRIBUTE])
                del mesh[FACE_TYPES_KEY]
                if source.type == "MESH":
                    copy_materials(source.data, mesh)
            else:
                data = viewport.Geometry(curves.wire_preview(context, source, resolution=resolution),
                                         millimeters_per_unit(context.scene))
                vertices, segments = [], []
                for line in data.edges:
                    start = len(vertices)
                    vertices.extend(line)
                    segments.extend((index, index + 1) for index in range(start, len(vertices) - 1))
                mesh = bpy.data.meshes.new(name)
                mesh.from_pydata(vertices, segments, [])
                mesh.update()
        except ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        obj = bpy.data.objects.new(name, mesh)
        (context.collection or context.scene.collection).objects.link(obj)
        obj.matrix_world = source.matrix_world
        clear_selection(context)
        select_body(context, obj)
        return {"FINISHED"}


class CADWORKBENCH_OT_upgrade_previews(bpy.types.Operator):
    bl_idname = "cad_workbench.upgrade_previews"
    bl_label = "Upgrade Legacy CAD Bodies"
    bl_description = "Replace old scene mesh carriers with CAD-only bodies and retain the old mesh data"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and any(is_body(obj) and obj.type == "MESH" for obj in context.scene.objects)

    def execute(self, context):
        clear_selection(context)
        active = context.active_object
        for old in list(context.scene.objects):
            if not is_body(old) or old.type != "MESH" or old.library is not None:
                continue
            name = old.name
            new = bpy.data.objects.new(f"{name} CAD", None)
            new.empty_display_size = 0.001
            new.parent = old.parent
            new.matrix_world = old.matrix_world
            for key, value in old.items():
                new[key] = value.to_list() if hasattr(value, "to_list") else value
            new.cad_workbench_operand_a = old.cad_workbench_operand_a
            new.cad_workbench_operand_b = old.cad_workbench_operand_b
            for collection in tuple(old.users_collection):
                collection.objects.link(new)
            was_active, was_selected = old == active, old.select_get()
            hidden = old.hide_get()
            disabled = old.hide_viewport
            old.data.use_fake_user = True
            old.user_remap(new)
            bpy.data.objects.remove(old, do_unlink=True)
            new.name = name
            new.hide_set(hidden)
            new.hide_viewport = disabled
            if was_active:
                active = new
                context.view_layer.objects.active = new
            if was_selected:
                new.select_set(True)
        context.view_layer.update()
        return {"FINISHED"}


class CADWORKBENCH_OT_frame(bpy.types.Operator):
    bl_idname = "cad_workbench.frame"
    bl_label = "Frame CAD Object"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return in_workspace(context) and is_cad(context.active_object) and context.region_data is not None

    def execute(self, context):
        bounds = object_view_bounds(context, context.active_object)
        if bounds is None:
            return {"CANCELLED"}
        context.region_data.view_location, context.region_data.view_distance = bounds
        return {"FINISHED"}


class CADWORKBENCH_WST_face(bpy.types.WorkSpaceTool):
    bl_space_type = "VIEW_3D"
    bl_context_mode = "OBJECT"
    bl_idname = "cad_workbench.face_tool"
    bl_label = "CAD Select"
    bl_description = "Select CAD vertices, edges, surfaces or objects"
    bl_icon = "ops.generic.select"
    bl_keymap = (
        ("cad_workbench.select_topology", {"type": "LEFTMOUSE", "value": "DOUBLE_CLICK"}, None),
        ("cad_workbench.select_topology", {"type": "LEFTMOUSE", "value": "DOUBLE_CLICK", "shift": True},
         {"properties": [("extend", True)]}),
        ("cad_workbench.select_topology", {"type": "LEFTMOUSE", "value": "PRESS"}, None),
        ("cad_workbench.select_topology", {"type": "LEFTMOUSE", "value": "PRESS", "shift": True},
         {"properties": [("extend", True)]}),
        ("cad_workbench.select_topology", {"type": "LEFTMOUSE", "value": "PRESS", "alt": True},
         {"properties": [("loop", True)]}),
        ("cad_workbench.select_topology", {"type": "LEFTMOUSE", "value": "PRESS", "alt": True, "shift": True},
         {"properties": [("loop", True), ("extend", True)]}),
        ("cad_workbench.select_curve_points_box", {"type": "LEFTMOUSE", "value": "CLICK_DRAG", "ctrl": True},
         {"properties": [("toolbar", True)]}),
        ("cad_workbench.mesh_edit_guard", {"type": "TAB", "value": "PRESS"}, None),
        ("cad_workbench.move_curve_point", {"type": "G", "value": "PRESS"}, None),
        ("cad_workbench.scale_curve_points", {"type": "S", "value": "PRESS"}, None),
        ("cad_workbench.move_vertex", {"type": "G", "value": "PRESS"}, None),
        ("cad_workbench.move_topology", {"type": "G", "value": "PRESS"}, None),
        ("cad_workbench.move_body", {"type": "G", "value": "PRESS"}, None),
        *(("cad_workbench.point_axis", {"type": axis, "value": "PRESS"}, {"properties": [("axis", axis)]})
          for axis in curves.WORLD_AXES),
        ("cad_workbench.extrude_shortcut", {"type": "E", "value": "PRESS"}, None),
        ("cad_workbench.trim_curve", {"type": "T", "value": "PRESS"},
         {"properties": [("shortcut", True)]}),
        ("cad_workbench.close_dock", {"type": "ESC", "value": "PRESS"}, None),
        ("cad_workbench.finish_sketch", {"type": "ESC", "value": "PRESS"}, None),
        ("cad_workbench.frame", {"type": "NUMPAD_PERIOD", "value": "PRESS"}, None),
        *(
            ("cad_workbench.selection_mode", {"type": key, "value": "PRESS"}, {"properties": [("mode", mode)]})
            for mode, key in MODE_KEYS.items()
        ),
    )


def activate_workspace(window, workspace):
    attempts = 20

    def activate():
        nonlocal attempts
        manager = bpy.context.window_manager
        if manager is None or window not in tuple(manager.windows):
            return None
        if window.workspace != workspace:
            attempts -= 1
            return 0.05 if attempts else None
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                region = next((region for region in area.regions if region.type == "WINDOW"), None)
                if region is not None:
                    with bpy.context.temp_override(window=window, area=area, region=region):
                        if bpy.context.mode == "OBJECT":
                            bpy.ops.wm.tool_set_by_id(name=CADWORKBENCH_WST_face.bl_idname)
                break
        return None

    bpy.app.timers.register(activate, first_interval=0.05)


def face_tool_active(context):
    tool = context.workspace.tools.from_space_view3d_mode("OBJECT", create=False)
    return tool is not None and tool.idname == CADWORKBENCH_WST_face.bl_idname


def restore_selection_tool(context):
    if context.mode != "OBJECT" or not in_workspace(context) or face_tool_active(context):
        return
    region = next((region for region in context.area.regions if region.type == "WINDOW"), None)
    if region is not None:
        with context.temp_override(region=region):
            bpy.ops.wm.tool_set_by_id(name=CADWORKBENCH_WST_face.bl_idname)


def set_box_preview(context, matrix=None, dimensions=None, *, triangle=False):
    if matrix is None:
        _primitive_previews.pop(context.area.as_pointer(), None)
    elif triangle:
        base = [(-dimensions.x / 2, -dimensions.y / 2), (dimensions.x / 2, -dimensions.y / 2), (0, dimensions.y / 2)]
        corners = [matrix @ Vector((x, y, z)) for z in (-dimensions.z / 2, dimensions.z / 2) for x, y in base]
        edges = ((0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5))
        _primitive_previews[context.area.as_pointer()] = matrix.translation.copy(), [corners[i] for edge in edges for i in edge]
    else:
        corners = [matrix @ Vector((x * dimensions.x / 2, y * dimensions.y / 2, z * dimensions.z / 2))
                   for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
        lines = [corners[index] for corner in range(8) for bit in (1, 2, 4)
                 if not corner & bit for index in (corner, corner | bit)]
        _primitive_previews[context.area.as_pointer()] = matrix.translation.copy(), lines
    context.area.tag_redraw()


def set_round_preview(context, matrix, radius, height, *, kind):
    ring = [(radius * cos(tau * i / 48), radius * sin(tau * i / 48)) for i in range(48)]
    rings = [[(x, y, 0) for x, y in ring]]
    if kind == "CAPSULE" and height:
        half = tau / 4
        centers = (radius, height - radius)
        rings = [[(x, y, z) for x, y in ring] for z in dict.fromkeys(centers)]
        profile = []
        for center, start in zip(centers, (-half, 0)):
            angles = [start + i * half / 12 for i in range(13)]
            profile.extend((radius * cos(angle), center + radius * sin(angle)) for angle in angles)
        meridian = [*profile, *((-x, z) for x, z in reversed(profile))]
        rings.extend(([(x, 0, z) for x, z in meridian], [(0, x, z) for x, z in meridian]))
    elif kind == "SPHERE":
        rings.extend(([(x, 0, y) for x, y in ring], [(0, x, y) for x, y in ring]))
    elif height:
        rings.append([(x, y, height) for x, y in ring])
    lines = [point for circle in rings for segment in pairwise([circle[-1], *circle]) for point in segment]
    if kind == "CYLINDER" and height:
        lines.extend(point for i in range(0, len(ring), 12) for point in (rings[0][i], rings[1][i]))
    _primitive_previews[context.area.as_pointer()] = matrix.translation.copy(), [matrix @ Vector(point) for point in lines]
    context.area.tag_redraw()


def draw_viewport():
    from . import (arrays, history_highlight, history_ui, mirror, operation_preview, primitive_draw, sketch_extrusion,
                   sketch_ops, spiral, surfaces)

    context = bpy.context
    if not in_workspace(context):
        return
    selection = context.window_manager.cad_workbench_selection
    edge_groups = selection.edges_by_body
    point_groups = selection.points_by_curve
    editing = sketch_editor.session(context)
    wireframe = wireframe_view(context)
    transparent = transparent_view(context)
    show_edges = wireframe or context.scene.cad_workbench_show_edges
    show_mesh = context.scene.cad_workbench_show_mesh
    old_blend = gpu.state.blend_get()
    gpu.state.depth_test_set("LESS_EQUAL")
    gpu.state.depth_mask_set(True)
    try:
        anchor = editing.anchor if editing else None
        view = context.region_data
        drawables = []
        operation = operation_preview.visible(context)
        replaced = operation[2] if operation else ()
        extrusion = viewport.get_face_extrusion_preview(context.area)
        if extrusion and extrusion[2] is not None:
            replaced = (*replaced, extrusion[2])
        array_face = arrays.target_face(context.area)
        objects = scene_cad_objects(context)
        # Curves a Loft or Patch is built from lie on its edges: they get their own colour to stay visible.
        surface_curves = {
            source.session_uid for obj in objects if surfaces.SURFACE_FEATURE in obj
            for source in sketch_ops.region_sources(obj) if source is not None and curves.is_profile(source)
        }
        viewport.prefetch(context, [obj for obj in objects if obj.type == "EMPTY" and obj.session_uid not in replaced])
        reflections = mirror.live_previews(context, objects, replaced, operation, extrusion)
        resting = mirror.resting_copies(context, objects, replaced, reflections)
        operation = mirror.welded_operation(context, operation, objects, resting)
        for obj in objects:
            if (obj.type != "EMPTY" or obj.session_uid in replaced or curves.point_scale_preview(context, obj)
                    or spiral.previewing(context, obj)):
                continue
            if anchor is not None and (obj.cad_workbench_sketch_group == anchor or (
                curves.REGION_KEY in obj and obj.cad_workbench_operand_a == anchor
            )):
                continue
            if obj.session_uid in reflections:
                # A Live mirror of a body that is being changed shows the change at once.
                shown = SimpleNamespace(mode="BODY", index=0, edges=(), faces=(), points=())
                drawables.append((*reflections[obj.session_uid], shown, not editing and obj.select_get(), None))
                continue
            geometry = viewport.display_geometry(context, obj)
            if geometry is None:
                continue
            matrix = obj.matrix_world
            if obj.session_uid in resting:
                # A mirror copy that touches its original is drawn as the original's mesh, joined to it.
                matrix, geometry = resting[obj.session_uid]
            if view is not None and curves.REGION_KEY in obj and viewport.get_feature_preview(obj) is None:
                matrix = matrix.copy()
                matrix.translation += view.view_rotation @ Vector((0, 0, view.view_distance * 0.00001))
            selected = not editing and obj.select_get()
            # A Fillet/Chamfer/Push preview numbers its edges anew: the source's edge and point numbers
            # would light up unrelated edges of it (a cutout rim while dragging the fillet arrow).
            previewed = viewport.get_feature_preview(obj) is not None
            picked = selected and selection.body == obj and not previewed
            shown = SimpleNamespace(mode=selection.picked_kind if picked else selection.mode,
                                    index=selection.index if picked else 0,
                                    edges=selection.edge_indices if picked else (),
                                    faces=selection.face_indices if picked else ())
            if selected and not picked and not previewed and (edges := edge_groups.get(str(obj.session_uid))):
                shown.mode, shown.index, shown.edges = "EDGE", edges[0], edges
            shown.points = point_groups.get(str(obj.session_uid), ()) if selected and not previewed else ()
            shown.control_profile = obj if selected and point_mode(context) else None
            shown.surface_curve = obj.session_uid in surface_curves
            if array_face and obj.session_uid == array_face[0]:
                shown.mode, shown.index, shown.faces = "FACE", array_face[1], (array_face[1],)
            drawables.append((matrix, geometry, shown, selected, viewport.deformation(obj)))
        if operation:
            from . import move_topology

            matrix, geometry, _ = operation
            shown = SimpleNamespace(mode="BODY", index=0, edges=())
            if context.area.as_pointer() in move_topology._dragging:
                # Moving vertices or edges: the preview keeps the vertex / edge look of the body being edited,
                # not the orange outline of a whole selected object.
                kind = selection.picked_kind if selection.picked_kind in {"POINT", "EDGE"} else "POINT"
                shown = SimpleNamespace(mode=kind, index=0, edges=(), faces=(), points=(), control_profile=None,
                                        surface_curve=False)
            drawables.append((matrix, geometry, shown, True, None))
        if anchor is not None and (preview := viewport.get_feature_preview(anchor)) is not None:
            drawables.append((anchor.matrix_world, preview, SimpleNamespace(mode="BODY", index=0, edges=()), False, None))

        if extrusion:
            matrix, geometry, _ = extrusion
            drawables.append((matrix, geometry, SimpleNamespace(mode="BODY", index=0, edges=()), False, None))
        if transparent:
            gpu.state.blend_set("ALPHA")
            gpu.state.depth_mask_set(False)
            if view is not None:
                drawables.sort(key=lambda item: (view.view_matrix @ (item[0] @ item[1].pivot)).z)
        if not wireframe:
            for matrix, geometry, shown, selected, temporary in drawables:
                with gpu.matrix.push_pop():
                    gpu.matrix.multiply_matrix(matrix)
                    geometry.draw_fill(shown, selected, temporary, transparent=transparent,
                                       extrusion=bool(extrusion and extrusion[1] is geometry), matrix=matrix)
            # Blender's Solid-mode Cavity, so shading can be judged on CAD bodies as on meshes.
            if not transparent and (cavity := viewport.cavity_settings(context)) is not None:
                bodies = [(matrix, geometry, temporary) for matrix, geometry, _, _, temporary in drawables
                          if geometry.triangles]
                if bodies:
                    viewport.draw_cavity(context.region, bodies, cavity, context.preferences.system.ui_scale)
        # A selected body's outline follows only its outer silhouette (a screen-space mask), not the
        # contours of cutouts and pockets inside it.
        silhouette = [] if wireframe or transparent else [
            (matrix, geometry, temporary, temporary is None and geometry.whole_selected(shown, selected))
            for matrix, geometry, shown, selected, temporary in drawables if geometry.triangles
        ]
        if any(outlined for *_, outlined in silhouette):
            silhouette_mask = viewport.silhouette_mask(context.region, silhouette)
        else:
            silhouette_mask = None
        # Resolve occlusion against every solid before blending the shared edge polygons.
        gpu.state.depth_test_set("LESS_EQUAL")
        gpu.state.depth_mask_set(False)
        if wireframe or transparent:
            gpu.state.depth_test_set("NONE")
        gpu.state.blend_set("ALPHA")
        primitive_draw.draw_grid(context)
        scale = max(1.0, context.preferences.system.ui_scale)
        with gpu.matrix.push_pop_projection():
            projection = gpu.matrix.get_projection_matrix()
            # Pull the strokes forward by a few screen pixels in view-space depth.
            # A constant subpixel depth bias alone loses both halves of concave junctions.
            perspective = bool(view and view.is_perspective)
            pull = viewport.edge_depth_pull(context.region, projection, scale, perspective)
            if perspective:
                projection[2][3] /= 1 - pull
            else:
                projection[2][3] += projection[2][2] * pull
            projection[2] = projection[2] - projection[3] * 0.0000005
            gpu.matrix.load_projection_matrix(projection)
            # Sketch curves hidden by a body, or lying in a face, are drawn faintly through it first (as in
            # Plasticity), so a sketch on a face or inside a body can still be seen; the visible part goes on top.
            if (not wireframe and not transparent
                    and getattr(context.scene, "cad_workbench_show_hidden_curves", True)):
                gpu.state.depth_test_set("NONE")
                for matrix, geometry, shown, selected, temporary in drawables:
                    if temporary is None and not geometry.triangles:
                        with gpu.matrix.push_pop():
                            gpu.matrix.multiply_matrix(matrix)
                            geometry.draw_hidden_curve(geometry.whole_selected(shown, selected), scale,
                                                       surface_curve=getattr(shown, "surface_curve", False))
                gpu.state.depth_test_set("LESS_EQUAL")
            # Curves last: one lying on a surface's edge (a Loft's section) is drawn over that edge, not under it.
            for matrix, geometry, shown, selected, temporary in sorted(drawables, key=lambda item: not item[1].triangles):
                with gpu.matrix.push_pop():
                    gpu.matrix.multiply_matrix(matrix)
                    if (profile := getattr(shown, "control_profile", None)) is not None:
                        curves.draw_control_polygon(profile, geometry)
                    geometry.draw_details(shown, selected, temporary, scale, bool(view and view.is_perspective),
                                          wireframe=wireframe or transparent, show_edges=show_edges,
                                          outline=silhouette_mask is None)
                    if show_mesh and temporary is None and geometry.triangles:
                        geometry.draw_mesh_wire(scale)
            if not editing and not operation:
                options = history_ui.options_for(context)
                if (mark := history_highlight.active(context, options)) is not None:
                    mark.draw(context, options.root, scale, wireframe=wireframe or transparent)
        if silhouette_mask is not None:
            viewport.draw_silhouette_outline(silhouette_mask, viewport.BODY_OUTLINE, scale)
        if not editing and (placement := history_ui.placement_preview(context)) is not None:
            matrix, model, operand = placement
            key = "history_placement"
            points = None if key in model.batches else [point for index in range(1, len(model.edges) + 1)
                                                      if index not in model.seam_edges for point in model.line_vertices(index)]
            gpu.state.depth_test_set("NONE")
            with gpu.matrix.push_pop():
                gpu.matrix.multiply_matrix(matrix)
                if operand and model.triangles:
                    if not wireframe:
                        model.draw_surfaces(model.vertices, (0.28, 0.73, 1.0, 0.13), (), False, matrix=matrix)
                    model.draw_outline(scale, bool(view and view.is_perspective), (0.37, 0.78, 1.0, 0.8))
                if points or key in model.batches:
                    model.draw_lines(key, points, (0.37, 0.78, 1.0, 0.7), 1.8 * scale)
        if editing:
            gpu.state.depth_test_set("NONE")
            if anchor is not None:
                sketch_editor.draw_view(context, editing)
        if (preview := _primitive_previews.get(context.area.as_pointer())) is not None:
            center, lines = preview
            gpu.state.depth_test_set("NONE")
            shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
            batch = batch_for_shader(shader, "LINES", {"pos": lines})
            viewport.draw_polyline(shader, batch, (0.42, 0.78, 1.0, 0.8), 1.5 * scale)
            shader = gpu.shader.from_builtin("POINT_UNIFORM_COLOR")
            shader.bind()
            shader.uniform_float("color", (0.7, 0.88, 1.0, 1))
            gpu.state.point_size_set(7 * scale)
            batch_for_shader(shader, "POINTS", {"pos": [center]}).draw(shader)
        if lines := sketch_extrusion.outline_lines(context.area):
            gpu.state.depth_test_set("NONE")
            shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
            batch = batch_for_shader(shader, "LINES", {"pos": lines})
            viewport.draw_polyline(shader, batch, (0.60, 0.55, 1.0, 0.94), 1.7 * scale)
        curves.draw_sketch()
    finally:
        gpu.state.depth_mask_set(False)
        gpu.state.depth_test_set("NONE")
        gpu.state.point_size_set(1)
        gpu.state.blend_set(old_blend)


def draw_selection_modes(layout, context):
    row = layout.row(align=True)
    mode = context.window_manager.cad_workbench_selection.mode
    row.operator("cad_workbench.selection_mode", text="Auto", depress=mode == "AUTO").mode = "AUTO"
    for key, icon in MODE_ICONS.items():
        row.operator("cad_workbench.selection_mode", text="", icon=icon, depress=mode == key).mode = key


def wireframe_view(context):
    return context.space_data.shading.type == "WIREFRAME"


def transparent_view(context):
    shading = context.space_data.shading
    return shading.type == "SOLID" and shading.show_xray


def draw_legacy_upgrade(layout, context):
    if sketch_editor.session(context) is None and any(is_body(obj) and obj.type == "MESH" for obj in context.scene.objects):
        layout.operator("cad_workbench.upgrade_previews")


def draw_tools(layout, context, obj):
    selection = context.window_manager.cad_workbench_selection
    if selection.body == obj and selection.index:
        data = viewport.geometry(context, obj)
        if selection.picked_kind == "FACE" and data and selection.index <= len(data.types):
            count = len(selection.face_indices)
            caption = (f"{count} faces selected" if count > 1 else
                       f"Face {selection.index} · {data.types[selection.index - 1]}")
            layout.label(text=caption, icon="FACESEL")
        elif selection.picked_kind == "EDGE" and data:
            count = len(selection.edge_indices)
            caption = (f"{count} edges selected" if count > 1 else
                       "Union junction" if selection.index in data.junctions else f"Edge {selection.index}")
            layout.label(text=caption, icon="EDGESEL")


CLASSES = (
    CADWORKBENCH_PG_selection, CADWORKBENCH_OT_selection_mode, CADWORKBENCH_OT_select_group,
    CADWORKBENCH_OT_select_curve_points_box, CADWORKBENCH_OT_select_topology,
    CADWORKBENCH_OT_mesh_edit_guard, CADWORKBENCH_OT_mesh_copy, CADWORKBENCH_OT_upgrade_previews,
    CADWORKBENCH_OT_frame,
)


def tool_gizmo_wanted(window_manager):
    """Smart gizmo: Blender's Move/Rotate/Scale gizmo shows for a whole object or picked points only.

    A picked CAD face or edge belongs to Push Face, Extrude, Fillet and the like, whose own arrows
    the transform gizmo would cover.
    """
    selection = window_manager.cad_workbench_selection
    body = selection.body
    if body is None or not selection.index or selection.picked_kind not in {"FACE", "EDGE"}:
        return True
    try:
        return not body.select_get()
    except (ReferenceError, RuntimeError):
        return True


def smart_gizmo_tick():
    manager = bpy.context.window_manager
    if manager is None:
        return SMART_GIZMO_INTERVAL
    wanted = tool_gizmo_wanted(manager)
    for window in manager.windows:
        workspace = window.workspace
        cad = bool(workspace and workspace.get(WORKSPACE_KEY))
        for area in window.screen.areas:
            if area.type != "VIEW_3D":
                continue
            space = area.spaces.active
            key = space.as_pointer()
            if cad and not wanted:
                if space.show_gizmo_tool:
                    space.show_gizmo_tool = False
                    _hidden_tool_gizmos.add(key)
                    area.tag_redraw()
            elif key in _hidden_tool_gizmos:
                _hidden_tool_gizmos.discard(key)
                if not space.show_gizmo_tool:
                    space.show_gizmo_tool = True
                    area.tag_redraw()
    return SMART_GIZMO_INTERVAL


def restore_tool_gizmos():
    manager = bpy.context.window_manager
    if manager is not None and _hidden_tool_gizmos:
        for window in manager.windows:
            for area in window.screen.areas:
                if area.type == "VIEW_3D" and area.spaces.active.as_pointer() in _hidden_tool_gizmos:
                    area.spaces.active.show_gizmo_tool = True
    _hidden_tool_gizmos.clear()


def register_click_keymap():
    """Click-select CAD bodies, faces and edges while Move, Rotate, Scale or Transform is the active tool.

    Blender's own click select (3D View keymap) cannot hit CAD bodies, which are drawn by the add-on.
    Add-on items go to the head of the 3D View keymap, and only CLICK is taken, so gizmo and tool drags
    stay as they are. Outside the CAD workspace the operator's poll fails and the click passes on.
    """
    keyconfig = bpy.context.window_manager.keyconfigs.addon
    if keyconfig is None:
        return
    keymap = keyconfig.keymaps.new(name="3D View", space_type="VIEW_3D")
    for value, shift in (("CLICK", False), ("CLICK", True), ("DOUBLE_CLICK", False), ("DOUBLE_CLICK", True)):
        item = keymap.keymap_items.new(CADWORKBENCH_OT_select_topology.bl_idname, "LEFTMOUSE", value, shift=shift)
        item.properties.any_tool = True
        item.properties.extend = shift
        _addon_keymaps.append((keymap, item))
    # Ahead of Blender's View pie on the same key, whatever tool is active. Shift, Ctrl and Alt stay Blender's,
    # and outside the CAD workspace the poll fails, so the pie opens as usual.
    item = keymap.keymap_items.new(
        CADWORKBENCH_OT_selection_mode.bl_idname, MODE_KEYS["AUTO"], "PRESS", head=True,
    )
    item.properties.mode = "AUTO"
    _addon_keymaps.append((keymap, item))


def register():
    global _draw_handle
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.cad_workbench_selection = PointerProperty(type=CADWORKBENCH_PG_selection)
    if not bpy.app.background:
        bpy.utils.register_tool(CADWORKBENCH_WST_face, after={"builtin.select_box"}, separator=True)
        register_click_keymap()
        bpy.app.timers.register(smart_gizmo_tick, first_interval=SMART_GIZMO_INTERVAL, persistent=True)
        _draw_handle = bpy.types.SpaceView3D.draw_handler_add(draw_viewport, (), "WINDOW", "POST_VIEW")


def unregister():
    global _draw_handle
    for keymap, item in _addon_keymaps:
        try:
            keymap.keymap_items.remove(item)
        except (ReferenceError, RuntimeError):
            pass
    _addon_keymaps.clear()
    if bpy.app.timers.is_registered(smart_gizmo_tick):
        bpy.app.timers.unregister(smart_gizmo_tick)
    restore_tool_gizmos()
    if _draw_handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_draw_handle, "WINDOW")
        _draw_handle = None
        bpy.utils.unregister_tool(CADWORKBENCH_WST_face)
    viewport.reset()
    _last_workspaces.clear()
    _primitive_previews.clear()
    _body_clicks.clear()
    _curve_cycles.clear()
    del bpy.types.WindowManager.cad_workbench_selection
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
