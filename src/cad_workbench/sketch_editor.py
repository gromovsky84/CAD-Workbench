# SPDX-License-Identifier: GPL-3.0-or-later
"""Planar sketch sessions, live region previews and exact curve snapping."""

from itertools import pairwise
import json
from math import ceil, cos, floor, pi, radians
import time

import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, EnumProperty, FloatProperty, PointerProperty
from bpy_extras.view3d_utils import location_3d_to_region_2d
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector

from . import curves, sketch_ops, viewport
from . import (
    BREP_KEY, WORKSPACE_KEY, creation_collection, millimeters_per_unit, preview_resolution, rebuild_history,
    run_engine, start_engine_request,
)
from . import viewport_dialog


SKETCH_GROUP = "cad_workbench_sketch_group"
FACE_LOCK_KEY = "cad_workbench_sketch_face_lock"
PROJECTION_KEY = "cad_workbench_sketch_projection"
PROJECTIONS = (
    ("FREE", "Free View", "Keep the current view and draw on the floor or snap curve points in 3D"),
    ("XY", "Top", "Switch to the top view and draw on XY through the 3D Cursor"),
    ("XZ", "Front", "Switch to the front view and draw on XZ through the 3D Cursor"),
    ("YZ", "Right", "Switch to the right view and draw on YZ through the 3D Cursor"),
)
PROJECTION_SHORTCUTS = {"NUMPAD_7": "XY", "NUMPAD_1": "XZ", "NUMPAD_3": "YZ"}
AXIS_VIEWS = {"XY": "TOP", "XZ": "FRONT", "YZ": "RIGHT"}
_sessions = {}
_axis_views = {}


def session(context):
    if context.window is None or context.area is None:
        return None
    return _sessions.get((context.window.as_pointer(), context.area.as_pointer()))


def active_anchors():
    return {editing.anchor for editing in _sessions.values()}


def sketch_members(context, anchor):
    return [
        obj for obj in context.view_layer.objects
        if curves.is_profile(obj) and not obj.get(curves.JOIN_SOURCE_KEY)
        and obj.cad_workbench_sketch_group == anchor
    ] if anchor else []


def region_request(context, anchor, sources):
    return sketch_ops.regions_request(context, sources, anchor, allow_empty=True)


class SketchSession:
    def __init__(self, anchor, space, selection_mode, view_projection):
        self.anchor_name = anchor.name
        self.selection_mode = selection_mode
        self.overlay = space.overlay
        self.grid_visibility = None
        self.set_view_projection(view_projection)
        self.grid_render = None
        self.revision = 0
        self.computed = -1
        self.job = None
        self.job_revision = -1
        self.result = None
        self.geometry = None
        self.faces = ()
        self.error = ""
        self.stamp = None

    @property
    def selected(self):
        """The region picked last, 0 when there is none. `faces` holds all picked ones, in the order of the clicks."""
        return self.faces[-1] if self.faces else 0

    @selected.setter
    def selected(self, face):
        self.faces = (face,) if face else ()

    def set_view_projection(self, projection):
        self.view_projection = projection
        if projection in AXIS_VIEWS and self.grid_visibility is None:
            self.grid_visibility = self.overlay.show_floor, self.overlay.show_ortho_grid
            self.overlay.show_floor = self.overlay.show_ortho_grid = False
        elif projection == "FREE" and self.grid_visibility is not None:
            self.overlay.show_floor, self.overlay.show_ortho_grid = self.grid_visibility
            self.grid_visibility = None

    @property
    def anchor(self):
        return bpy.data.objects.get(self.anchor_name)

    def visible(self, context):
        anchor = self.anchor
        return anchor is not None and anchor.visible_get(viewport=context.space_data)

    def matches_projection(self, projection):
        anchor = self.anchor
        if anchor is None or anchor.get(PROJECTION_KEY) != projection:
            return False
        if projection != "FREE":
            return True
        plane = anchor.matrix_world
        return (sketch_host(anchor) is None and abs(plane.translation.z) < 1e-6
                and (plane.col[2].xyz - Vector((0, 0, 1))).length < 1e-6)

    def members(self, context):
        return sketch_members(context, self.anchor)

    def planar_members(self, context, sources=None):
        if sources is None:
            sources = self.members(context)
        anchor = self.anchor
        if anchor is None:
            return sources
        plane = anchor.matrix_world
        return [obj for obj in sources if coplanar(context, obj, plane)]

    def invalidate(self):
        self.revision += 1
        self.result = self.geometry = None
        self.selected = 0
        self.error = ""

    def region_request(self, context, sources):
        return region_request(context, self.anchor, self.planar_members(context, sources))

    def apply_regions(self, context, result):
        self.computed = self.revision
        self.result = None if result.get("empty") else result
        self.geometry = viewport.Geometry(result, millimeters_per_unit(context.scene)) if self.result else None

    def synchronize(self, context):
        sources = self.members(context)
        stamp = (
            millimeters_per_unit(context.scene), preview_resolution(context),
            tuple((obj.session_uid, tuple(map(tuple, obj.matrix_world)), curves.viewport_stamp(obj)) for obj in sources),
        )
        if stamp != self.stamp:
            self.stamp = stamp
            self.invalidate()
        return sources

    def refresh(self, context):
        sources = self.synchronize(context)
        if self.job is not None:
            ready = self.job.ready()
            if not ready and time.monotonic() - self.job.started < 30:
                return
            try:
                if self.job_revision == self.revision:
                    self.computed = self.revision
                    if not ready:
                        raise ValueError("The sketch region calculation timed out.")
                    self.apply_regions(context, self.job.result())
            except (OSError, ValueError) as error:
                self.error = str(error)
            finally:
                self.close()
                context.area.tag_redraw()
        if self.computed == self.revision:
            return
        if not sources:
            self.computed = self.revision
            return
        try:
            self.job = start_engine_request(context, self.region_request(context, sources))
            self.job_revision = self.revision
        except (OSError, ValueError) as error:
            self.error = str(error)
            self.computed = self.revision
            context.area.tag_redraw()

    def ensure_regions(self, context):
        sources = self.synchronize(context)
        if self.computed != self.revision:
            if self.job is not None and self.job_revision == self.revision:
                try:
                    result = self.job.wait()
                finally:
                    self.close()
            else:
                self.close()
                result = run_engine(context, self.region_request(context, sources)) if sources else {"empty": True}
            self.apply_regions(context, result)
        return self.result

    def close(self):
        if self.job is not None:
            self.job.abandoned = True
            self.job = None

    def finish(self):
        self.close()
        try:
            if self.grid_visibility is not None:
                self.overlay.show_floor, self.overlay.show_ortho_grid = self.grid_visibility
        except ReferenceError:
            pass


def invalidate(context):
    editing = session(context)
    if editing is not None:
        editing.invalidate()


def tick():
    manager = bpy.context.window_manager
    views = {
        (window.as_pointer(), area.as_pointer()): (window, area)
        for window in manager.windows for area in window.screen.areas
        if area.type == "VIEW_3D" and window.workspace.get(WORKSPACE_KEY)
    } if manager else {}
    for key, editing in list(_sessions.items()):
        if key not in views or editing.anchor is None:
            editing.finish()
            del _sessions[key]
            continue
        window, area = views[key]
        region = next((item for item in area.regions if item.type == "WINDOW"), None)
        if region is not None:
            with bpy.context.temp_override(window=window, area=area, region=region):
                editing.refresh(bpy.context)
    return 0.08 if _sessions else None


@persistent
def refresh_after_undo(_):
    for editing in _sessions.values():
        editing.invalidate()


@persistent
def clear_sessions(_=None):
    for editing in _sessions.values():
        editing.finish()
    _sessions.clear()
    _axis_views.clear()
    if bpy.app.timers.is_registered(tick):
        bpy.app.timers.unregister(tick)


def planar_matrix(matrix):
    plane = matrix.to_quaternion().to_matrix().to_4x4()
    plane.translation = matrix.translation
    return plane


def plane_orientation(projection):
    if projection == "XZ":
        return Matrix.Rotation(pi / 2, 4, "X")
    if projection == "YZ":
        return Matrix(((0, 0, 1, 0), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1)))
    return Matrix.Identity(4)


def drawing_plane(context, projection):
    matrix = plane_orientation(projection)
    if projection != "FREE":
        matrix.translation = context.scene.cursor.location
    return matrix


def face_plane(point, normal):
    plane = normal.to_track_quat("Z", "Y").to_matrix().to_4x4()
    plane.translation = point
    return plane


def tilted_sketch_normal(context, curve):
    """The normal of the free sketch, off the floor and on no body (one drawn on a mesh), that the curve or fill lies
    flat in; None for any other. A curve started at a point of it goes on in that plane."""
    if curves.REGION_KEY in curve:
        anchor = curve.cad_workbench_operand_a
    else:
        anchor = curve.cad_workbench_sketch_group if curves.is_profile(curve) else None
    if (anchor is None or anchor.get(PROJECTION_KEY) != "FREE" or anchor.get(FACE_LOCK_KEY)
            or sketch_host(anchor) is not None):
        return None
    plane = planar_matrix(anchor.matrix_world)
    if same_plane(context, plane, Matrix.Identity(4)) or not coplanar(context, curve, plane):
        return None
    return plane.col[2].xyz.normalized()


def mesh_plane(context, point, normal):
    """The sketch plane at a point of an ordinary mesh. A free sketch that lies there already gives its own plane, so
    curves drawn on one flat region join; X stays level, or along world X on a horizontal region."""
    scale = millimeters_per_unit(context.scene)
    reach = max(0.002 / scale, 1e-5 * max(map(abs, point)))
    for anchor in context.scene.objects:
        if (anchor.get(SKETCH_GROUP) and anchor.get(PROJECTION_KEY) == "FREE" and not anchor.get(FACE_LOCK_KEY)
                and sketch_host(anchor) is None and anchor.visible_get(viewport=context.space_data)):
            plane = planar_matrix(anchor.matrix_world)
            axis = plane.col[2].xyz
            offset = (point - plane.translation).dot(axis)
            if (axis - normal).length < 2e-4 and abs(offset) <= reach:
                plane.translation = point - axis * offset
                return plane
    if abs(normal.z) < cos(radians(1)):
        return face_plane(point, normal)
    # Nearly horizontal, "level" would turn round with the least tilt.
    across = normal.cross(Vector((1, 0, 0))).normalized()
    plane = Matrix((across.cross(normal), across, normal)).transposed().to_4x4()
    plane.translation = point
    return plane


def attach_to_face(anchor, host, plane):
    """Use a body's face as the sketch plane. The sketch only remembers the body; it is not parented to it,
    so curves drawn there stay independent objects."""
    anchor.parent = None
    anchor.matrix_world = plane
    anchor.cad_workbench_sketch_host = host


def sketch_host(anchor):
    """The body a sketch lies on (older files parented the sketch to it)."""
    if anchor is None:
        return None
    return anchor.cad_workbench_sketch_host or anchor.parent


def axis_projection(view):
    if view.view_perspective == "ORTHO":
        rotation = view.view_rotation
        return next((projection for projection in AXIS_VIEWS
                     if abs(plane_orientation(projection).to_quaternion().dot(rotation)) >= 0.999999), None)
    return None


def align_view(context, projection):
    context.scene.cad_workbench_sketch_projection = projection
    if (editing := session(context)) is not None:
        editing.set_view_projection(projection)
    axis = AXIS_VIEWS.get(projection)
    if axis is None:
        if view := context.space_data.region_3d:
            # Free View keeps the camera in place, even on an axis.
            _axis_views[view.as_pointer()] = axis_projection(view), 0
        return
    region = context.region
    if region is None or region.type != "WINDOW":
        region = next((item for item in context.area.regions if item.type == "WINDOW"), None)
    if region is not None:
        with context.temp_override(region=region):
            bpy.ops.view3d.view_axis(type=axis)
            view = context.region_data
            if view is not None:
                _axis_views[view.as_pointer()] = projection, time.monotonic() + context.preferences.view.smooth_view / 1000 + .12


def sync_axis_view(scene, area, view, editing):
    key = view.as_pointer()
    previous, until = _axis_views.get(key, (None, 0))
    aligned = axis_projection(view)
    if aligned != previous and time.monotonic() < until:
        return
    _axis_views[key] = aligned, 0
    if aligned == previous:
        return
    projection = aligned or "FREE"
    if editing is not None:
        # Native navigation can change the view without replacing an existing sketch plane.
        projection = projection if editing.matches_projection(projection) else "FREE"
        editing.set_view_projection(projection)
    scene.cad_workbench_sketch_projection = projection
    area.tag_redraw()


def watch_axis_views():
    live = set()
    context = bpy.context
    for window in context.window_manager.windows:
        if not window.workspace.get(WORKSPACE_KEY):
            continue
        for area in window.screen.areas:
            if area.type != "VIEW_3D" or area.spaces.active.region_3d is None:
                continue
            view = area.spaces.active.region_3d
            live.add(view.as_pointer())
            editing = _sessions.get((window.as_pointer(), area.as_pointer()))
            sync_axis_view(window.scene, area, view, editing)
    for key in _axis_views.keys() - live:
        del _axis_views[key]


def selected_workplane(context):
    selection = context.window_manager.cad_workbench_selection
    obj = context.active_object
    if (obj is None or obj != selection.body or not obj.get(BREP_KEY) or not obj.select_get()
            or not selection.single_face):
        return None
    model = viewport.geometry(context, obj)
    if model is None or selection.index > len(model.types) or model.types[selection.index - 1] != "Plane":
        return None
    local_normal = Vector(selection.axis).normalized()
    on_face = model.region_anchor(selection.index)
    if not local_normal.length or on_face is None:
        return None
    normal = obj.matrix_world.to_3x3().inverted_safe().transposed() @ local_normal
    point = Vector(selection.point)
    point -= local_normal * (point - on_face).dot(local_normal)
    return obj, face_plane(obj.matrix_world @ point, normal)


def coplanar(context, obj, plane, matrix=None):
    """`obj` lies in `plane`; `matrix` stands in for its own placement (where it was before a move)."""
    if curves.SPIRAL_KEY in obj and curves.TRIMMED_KEY not in obj:
        return False
    if matrix is None:
        matrix = obj.matrix_world
    scale = millimeters_per_unit(context.scene)
    if curves.SKETCH_KEY in obj and curves.TRIMMED_KEY not in obj and matrix == plane:
        return all(abs(point[2]) < 0.0001 for point in json.loads(obj[curves.SKETCH_KEY])["points"])
    relative = plane.inverted_safe() @ matrix
    # Blender keeps matrices in float32: a curve placed on a face metres from the origin lands a few
    # millionths of its coordinates off the plane, so the allowance grows with them.
    reach = max(map(abs, (*plane.translation, *matrix.translation))) * scale
    limit = max(0.0001, reach * 2e-6)
    if curves.SKETCH_KEY in obj and curves.TRIMMED_KEY not in obj:
        points = json.loads(obj[curves.SKETCH_KEY])["points"]
        return all(abs((relative @ (Vector(point) / scale)).z) * scale < limit for point in points)
    return (abs(relative.translation.z) * scale < limit
            and max(abs(relative[2][0]), abs(relative[2][1])) < 1e-5)


def project(context, point):
    region = next(item for item in context.area.regions if item.type == "WINDOW")
    return location_3d_to_region_2d(region, context.space_data.region_3d, point)


def cursor_position(context, event):
    region = next(item for item in context.area.regions if item.type == "WINDOW")
    return Vector((event.mouse_x - region.x, event.mouse_y - region.y))


def endpoint_snap_radius(context):
    return 22 * max(1.0, context.preferences.system.ui_scale)


def near_point(context, event, matrix, point):
    if event.alt:
        return False
    pixel = project(context, matrix @ (Vector(point) / millimeters_per_unit(context.scene)))
    return pixel is not None and (pixel - cursor_position(context, event)).length <= endpoint_snap_radius(context)


def snap_hit(context, event, matrix, point, *, exact=False, exclude=(), active=None):
    from . import snapping

    editing = session(context)
    if event.alt:
        return point, None, ""
    if active is None:
        active = curves.curve_snap_modes(context, event)
    precise = active & (snapping.GEOMETRY_MODES | snapping.GRID_MODES)
    infer_segments = not snapping.modes(context, event) and not (precise - {"VERTEX"})
    cursor = cursor_position(context, event)
    scale = millimeters_per_unit(context.scene)
    inverse = matrix.inverted_safe()
    endpoint_radius = endpoint_snap_radius(context)
    endpoints, dots, segments = [], [], []

    def append_dot(world, endpoint=None):
        if abs((inverse @ world).z) * scale > 0.001:
            return
        pixel = project(context, world)
        if pixel is not None and (distance := (pixel - cursor).length) <= (endpoint_radius if endpoint else 9):
            (endpoints if endpoint else dots).append((distance, world, endpoint))

    if editing is not None and editing.geometry is not None and not exclude:
        for position in editing.geometry.shown_points(False):
            append_dot(editing.anchor.matrix_world @ position)
    candidates = editing.members(context) if editing else [
        obj for obj in context.visible_objects if curves.is_profile(obj) and coplanar(context, obj, matrix)
    ]
    for obj in candidates:
        if obj in exclude or not obj.visible_get(viewport=context.space_data) or obj.hide_select:
            continue
        model = viewport.geometry(context, obj)
        if model is None:
            continue
        if curves.SKETCH_KEY in obj and curves.TRIMMED_KEY not in obj:
            definition = json.loads(obj[curves.SKETCH_KEY])
            if not definition["closed"]:
                for point_index in (0, len(definition["points"]) - 1):
                    position = Vector(definition["points"][point_index]) / scale
                    append_dot(obj.matrix_world @ position, (obj, point_index))
        for index, edge in enumerate(model.edges, 1):
            if not edge:
                continue
            line = [obj.matrix_world @ position for position in edge]
            append_dot(line[0])
            append_dot(line[-1])
            if not infer_segments or any(abs((inverse @ position).z) * scale > 0.001 for position in line):
                continue
            pixels = [project(context, position) for position in line]
            for (world_a, world_b), (a, b) in zip(pairwise(line), pairwise(pixels)):
                if a is None or b is None:
                    continue
                delta = b - a
                factor = max(0, min(1, (cursor - a).dot(delta) / delta.length_squared)) if delta.length_squared else 0
                distance = (cursor - a - factor * delta).length
                if distance <= 11:
                    segments.append((distance, obj, index, world_a.lerp(world_b, factor)))
    geometry_modes = precise & snapping.GEOMETRY_MODES
    geometry = (snapping.planar_hit(context, event, matrix, point, exact=exact, exclude=exclude, active=geometry_modes)
                if geometry_modes else (point, ""))
    if endpoints or dots:
        distance, world, endpoint = min(endpoints or dots, key=lambda item: item[0])
        target, label = geometry
        if label in {"Vertex", "Edge Midpoint"}:
            if (near := project(context, matrix @ (Vector(target) / scale))) is not None:
                if (near - cursor).length + .01 < distance:
                    return target, None, label
        if endpoint is not None:
            obj, index = endpoint
            coordinates = json.loads(obj[curves.SKETCH_KEY])["points"][index]
            return curves.point_in_plane(coordinates, obj.matrix_world, matrix, scale), endpoint, "Snap to endpoint"
        snapped = (inverse @ world) * scale
        return [snapped.x, snapped.y, 0], endpoint, "Snap to vertex"
    if geometry[1]:
        return geometry[0], None, geometry[1]
    if grid_modes := precise & snapping.GRID_MODES:
        target, label = snapping.planar_hit(context, event, matrix, point, exact=exact, exclude=exclude, active=grid_modes)
        return target, None, label
    if not segments:
        return point, None, ""
    _, obj, edge, world = min(segments, key=lambda item: item[0])
    approx = (inverse @ world) * scale
    if exact:
        try:
            result = run_engine(context, {
                "action": "SNAP_POINT", "curve": sketch_ops.profile_in_plane(context, obj, matrix),
                "edge": edge, "point": point,
            })["point"]
            return [result[0], result[1], 0], None, "On curve"
        except curves.ERRORS:
            return point, None, ""
    return [approx.x, approx.y, 0], None, "On curve"


def select_region(context, event, extend=False):
    """Pick the region under the pointer. `extend` (Shift) adds it to the picked ones or takes it off again, and
    keeps them all when there is no region there."""
    editing = session(context)
    if editing is None or not editing.visible(context):
        return False
    coord = cursor_position(context, event)
    origin, ray = viewport.mouse_ray(context.region, context.region_data, coord, clamp=4 * context.region_data.view_distance)
    hit = viewport.ray_cast(editing.anchor, editing.geometry, origin, ray)
    face = hit[-1] if hit else 0
    if not extend:
        editing.selected = face
    elif face in editing.faces:
        editing.faces = tuple(other for other in editing.faces if other != face)
    elif face:
        editing.faces += (face,)
    context.area.tag_redraw()
    return hit is not None


def pointer_region(context, event, editing):
    return (context.region is not None and context.region.type == "WINDOW" and editing.geometry is not None
            and select_region(context, event))


def curve_region(context, editing, curve):
    """The region enclosed by this curve alone, or the only one it borders; 0 when there is none or a choice."""
    model, wire = editing.geometry, viewport.geometry(context, curve)
    if model is None or wire is None:
        return 0
    matrix = editing.anchor.matrix_world.inverted_safe() @ curve.matrix_world
    paths = [[matrix @ point for point in edge] for edge in wire.edges if len(edge) > 1]
    points = [point for path in paths for point in path]
    if not points:
        return 0
    size = max(max(point[axis] for point in points) - min(point[axis] for point in points) for axis in range(3))
    limit = 2 * (model.deflection + wire.deflection) + size * 1e-4

    def follows(edge):
        line = model.edges[edge - 1]
        middle = line[len(line) // 2] if len(line) > 2 else line[0].lerp(line[-1], .5)
        return all(any((a.lerp(b, viewport.segment_fraction(point, a, b)) - point).length <= limit
                       for path in paths for a, b in pairwise(path)) for point in (line[0], middle, line[-1]))

    inside, beside = [], []
    for face, edges in enumerate(model.face_edges, 1):
        found = [follows(edge) for edge in edges if 1 <= edge <= len(model.edges) and len(model.edges[edge - 1]) > 1]
        if found and all(found):
            inside.append(face)
        elif any(found):
            beside.append(face)
    choice = inside or beside
    return choice[0] if len(choice) == 1 else 0


def extrusion_region(context, event, editing):
    curve = context.active_object
    if not (curves.is_profile(curve) and curve.select_get() and curve.cad_workbench_sketch_group == editing.anchor):
        curve = None
    picked = curve is not None and context.window_manager.cad_workbench_selection.body == curve
    editing.ensure_regions(context)
    if editing.selected and not picked:
        return editing.selected
    if curve is not None and not coplanar(context, curve, editing.anchor.matrix_world):
        # The selected curve stands off the sketch plane, so none of the sketch's regions is its own.
        if not picked and pointer_region(context, event, editing):
            return editing.selected
        editing.selected = 0
        if not coplanar(context, curve, curve.matrix_world):
            return 0
        settle_curves(context, [curve], curve.matrix_world)
        editing.ensure_regions(context)
        editing.selected = curve_region(context, editing, curve)
        return editing.selected
    if picked and (face := curve_region(context, editing, curve)):
        editing.selected = face
        return face
    result = editing.ensure_regions(context)
    if result is None:
        return 0
    if editing.selected:
        return editing.selected
    indices = set(result["face_indices"])
    if len(indices) == 1:
        editing.selected = indices.pop()
    elif context.region and context.region.type == "WINDOW":
        select_region(context, event)
    return editing.selected


def end(context):
    editing = session(context)
    if editing is None:
        return
    _sessions.pop((context.window.as_pointer(), context.area.as_pointer()))
    editing.finish()
    from . import cad_interaction

    cad_interaction.clear_selection(context)
    context.window_manager.cad_workbench_selection.mode = editing.selection_mode
    cad_interaction.restore_selection_tool(context)
    context.area.tag_redraw()


def save_regions(context, editing, result):
    return store_regions(context, editing.anchor, editing.planar_members(context), result)


def store_regions(context, anchor, sources, result):
    existing = next((obj for obj in context.scene.objects if curves.REGION_KEY in obj
                     and obj.cad_workbench_operand_a == anchor), None)
    if existing is None:
        return sketch_ops.add_regions(context, result, sources, anchor)
    if existing[BREP_KEY] != result["brep"] or sketch_ops.REGION_EMPTY_KEY in existing:
        rebuild_history(context, {existing: result})
    if sketch_ops.region_sources(existing) != tuple(sources):
        existing.cad_workbench_region_sources.clear()
        for curve in sources:
            existing.cad_workbench_region_sources.add().curve = curve
    return existing


def sketch_region_used(context, anchor):
    """The sketch's saved regions feed an extrusion or another feature."""
    from . import history_consumers

    consumers = history_consumers(context.scene)
    return any(curves.REGION_KEY in obj and obj.cad_workbench_operand_a == anchor and consumers.get(obj)
               for obj in context.scene.objects)


def show_regions(context, anchor, region):
    """Keep the fill of a visible sketch in view once the sketch is closed: show the Sketch collection when it is
    hidden, and regions left hidden after the feature that used them is gone. Regions a feature is built from
    stay hidden."""
    from . import show_history_source

    if (region.visible_get(viewport=context.space_data) or not anchor.visible_get(viewport=context.space_data)
            or sketch_region_used(context, anchor)):
        return
    show_history_source(context, region)
    context.view_layer.update()
    if region.visible_get(viewport=context.space_data):
        return
    if context.scene.cad_workbench_auto_collections:
        creation_collection(context, "SKETCH")
    elif region.name not in context.scene.collection.objects:
        context.scene.collection.objects.link(region)
    context.view_layer.update()


def new_sketch(context, plane):
    """An empty free sketch lying in `plane`, not on a body's face."""
    anchor = bpy.data.objects.new("CAD Sketch", None)
    anchor[SKETCH_GROUP] = True
    anchor[PROJECTION_KEY] = "FREE"
    anchor.empty_display_size = 0.001
    anchor.lock_location = anchor.lock_rotation = anchor.lock_scale = (True, True, True)
    creation_collection(context, "SKETCH").objects.link(anchor)
    anchor.matrix_world = planar_matrix(plane)
    context.view_layer.update()
    return anchor


def fill_curve(context, curve):
    """Fill a closed flat curve while no sketch is open, as Done Sketch would. It stays in its own sketch, unless
    that one lies in another plane or its regions already feed a feature (new ones would renumber them); then it
    goes to a free sketch on its plane. Returns the regions object, or None when nothing is enclosed."""
    anchor = curve.cad_workbench_sketch_group
    if anchor is None or not coplanar(context, curve, anchor.matrix_world) or sketch_region_used(context, anchor):
        anchor = plane_sketch(context, curve.matrix_world) or new_sketch(context, curve.matrix_world)
        curve.cad_workbench_sketch_group = anchor
    sources = [obj for obj in sketch_members(context, anchor) if coplanar(context, obj, anchor.matrix_world)]
    result = run_engine(context, region_request(context, anchor, sources))
    if result.get("empty"):
        return None
    region = store_regions(context, anchor, sources, result)
    show_regions(context, anchor, region)
    return region


def same_plane(context, plane, other):
    """`other` lies in `plane` within the float32 allowance of `coplanar`."""
    scale = millimeters_per_unit(context.scene)
    relative = plane.inverted_safe() @ other
    reach = max(map(abs, (*plane.translation, *other.translation))) * scale
    return (abs(relative.translation.z) * scale < max(0.0001, reach * 2e-6)
            and max(abs(relative[2][0]), abs(relative[2][1])) < 1e-5)


def switch_plane(context, plane, host=None):
    """Move the open free sketch to `plane`: an existing free sketch there (on the same body) or a new one.
    The sketch left behind saves its regions first, or is removed when it holds nothing."""
    editing = session(context)
    if editing is None or editing.anchor is None:
        return None
    old = editing.anchor
    plane = planar_matrix(plane)
    anchor = next((
        candidate for candidate in context.scene.objects
        if candidate.get(SKETCH_GROUP) and candidate is not old and candidate.get(PROJECTION_KEY) == "FREE"
        and not candidate.get(FACE_LOCK_KEY) and sketch_host(candidate) == host
        and candidate.visible_get(viewport=context.space_data) and same_plane(context, candidate.matrix_world, plane)
        and (host is not None or not sketch_region_used(context, candidate))   # see `plane_sketch`
    ), None)
    if editing.planar_members(context):
        try:
            result = editing.ensure_regions(context)
            if result is not None:
                save_regions(context, editing, result)
        except curves.ERRORS:
            pass
    elif not editing.members(context) and old.users == len(old.users_collection):
        bpy.data.objects.remove(old, do_unlink=True)
    if anchor is None:
        anchor = bpy.data.objects.new("CAD Sketch", None)
        anchor[SKETCH_GROUP] = True
        anchor[PROJECTION_KEY] = "FREE"
        anchor.empty_display_size = 0.001
        anchor.lock_location = anchor.lock_rotation = anchor.lock_scale = (True, True, True)
        creation_collection(context, "SKETCH").objects.link(anchor)
        if host is not None:
            attach_to_face(anchor, host, plane)
        else:
            anchor.matrix_world = plane
        context.view_layer.update()
    editing.anchor_name = anchor.name
    editing.close()
    editing.stamp = None
    editing.computed = -1
    editing.invalidate()
    return anchor


def plane_sketch(context, plane):
    """An existing free sketch (not on a body's face) lying in `plane`, or None. A sketch whose regions were
    already extruded or used by another feature is left alone: new curves there would renumber its regions.
    So is a hidden one: it shows no regions, and its hidden curves would mix with the new ones."""
    plane = planar_matrix(plane)
    objects = context.scene.objects
    regions = {obj.cad_workbench_operand_a: obj for obj in objects if curves.REGION_KEY in obj}
    used = {obj.cad_workbench_operand_a for obj in objects if obj.cad_workbench_operand_a is not None} | {
        obj.cad_workbench_operand_b for obj in objects if obj.cad_workbench_operand_b is not None}
    return next((
        candidate for candidate in objects
        if candidate.get(SKETCH_GROUP) and not candidate.get(FACE_LOCK_KEY) and sketch_host(candidate) is None
        and candidate.visible_get(viewport=context.space_data)
        and same_plane(context, candidate.matrix_world, plane)
        and (candidate not in regions or regions[candidate] not in used)
    ), None)


def settle_curves(context, moved, plane):
    """Give curves that left their sketch's plane a sketch of their own in `plane`, filled like any other. The open
    sketch goes on there, as it does for a circle drawn on another plane."""
    old = moved[0].cad_workbench_sketch_group
    editing = session(context)
    for obj in moved:
        obj.cad_workbench_sketch_group = None
    for region in context.scene.objects:
        if curves.REGION_KEY in region and region.cad_workbench_operand_a == old:
            items = region.cad_workbench_region_sources
            for index in reversed(range(len(items))):
                if items[index].curve in moved:
                    items.remove(index)
    if editing is not None and editing.anchor == old:
        anchor = switch_plane(context, plane)
        for obj in moved:
            obj.cad_workbench_sketch_group = anchor
        return
    anchor = plane_sketch(context, plane) or new_sketch(context, plane)
    for obj in moved:
        obj.cad_workbench_sketch_group = anchor
    sources = [obj for obj in sketch_members(context, anchor) if coplanar(context, obj, anchor.matrix_world)]
    try:
        result = run_engine(context, region_request(context, anchor, sources))
        if not result.get("empty"):
            show_regions(context, anchor, store_regions(context, anchor, sources, result))
    except curves.ERRORS as error:   # the curves are in place already: only the fill is missing
        print(f"CAD Workbench: the moved curves could not be filled: {error}")


class MovedCurves:
    """Keeps sketches whole when their curves are moved (`originals`: object -> world matrix before the move).

    Regions are found in the sketch's plane only, so a curve moved off it lost its fill, and Extrude took another
    region of the sketch. A sketch moved off with all its curves takes its plane along; curves that leave others
    behind get a sketch of their own (`settle`, once History is rebuilt).
    """

    def __init__(self, context, originals):
        self.context = context
        self.undo, self.carried, self.leaving = [], set(), []
        self.numbered = False   # regions stay where they are but may be numbered anew
        groups = {}
        for obj, before in originals.items():
            anchor = obj.cad_workbench_sketch_group if curves.is_profile(obj) else None
            if anchor is not None and anchor not in originals and obj.matrix_world != before:
                groups.setdefault(anchor, []).append(obj)
        within = False
        for anchor, moved in groups.items():
            for region in context.scene.objects:
                if curves.REGION_KEY in region and region.cad_workbench_operand_a == anchor and region in originals:
                    # The fill follows its curves: moved along with them as well, it would go twice as far.
                    self.place(region, originals[region])
            plane = anchor.matrix_world.copy()
            left = [obj for obj in moved if coplanar(context, obj, plane, originals[obj])
                    and not coplanar(context, obj, plane)]
            if not left:
                within = True
                continue
            shift = Matrix.Translation(left[0].matrix_world.translation - originals[left[0]].translation)
            if any(obj not in left and coplanar(context, obj, plane) for obj in sketch_members(context, anchor)):
                self.leaving.append((left, shift @ plane))
                continue
            children = set(anchor.children_recursive)
            self.carried |= children - set(originals)
            if sketch_host(anchor) is not None or anchor.get(FACE_LOCK_KEY):
                self.detach(anchor)
            self.place(anchor, shift @ plane)
        self.numbered = bool(self.leaving) and not within
        if self.undo:
            context.view_layer.update()

    def place(self, obj, matrix):
        parent, inverse, basis = obj.parent, obj.matrix_parent_inverse.copy(), obj.matrix_basis.copy()

        def undo():
            obj.parent = parent
            obj.matrix_parent_inverse, obj.matrix_basis = inverse, basis

        self.undo.append(undo)
        obj.matrix_world = matrix

    def detach(self, anchor):
        """Off its face, the sketch no longer belongs to that body."""
        host, parent, inverse = anchor.cad_workbench_sketch_host, anchor.parent, anchor.matrix_parent_inverse.copy()
        locked = anchor.get(FACE_LOCK_KEY)

        def undo():
            anchor.parent, anchor.cad_workbench_sketch_host = parent, host
            anchor.matrix_parent_inverse = inverse
            if locked is not None:
                anchor[FACE_LOCK_KEY] = locked

        self.undo.append(undo)
        anchor.parent = anchor.cad_workbench_sketch_host = None
        if locked is not None:
            del anchor[FACE_LOCK_KEY]

    def restore(self):
        for undo in reversed(self.undo):
            undo()
        self.undo.clear()

    def settle(self):
        for moved, plane in self.leaving:
            settle_curves(self.context, moved, plane)


def adopt_plane(context, obj, host=None):
    """A free circle or rectangle placed on a body's face (or any plane off the sketch plane) joins a sketch on
    that plane, so it fills and extrudes like one drawn on the floor."""
    editing = session(context)
    if editing is None or editing.anchor is None or coplanar(context, obj, editing.anchor.matrix_world):
        return None
    obj.cad_workbench_sketch_group = None
    anchor = switch_plane(context, obj.matrix_world, host)
    obj.cad_workbench_sketch_group = anchor
    return anchor


def leave_face_plane(context):
    """Lines, arcs and splines of a free sketch start from the floor: a circle drawn on a face may have left the
    sketch on that face's plane, where clicks in empty space would land far away on its extension."""
    editing = session(context)
    anchor = editing.anchor if editing is not None else None
    if (anchor is None or anchor.get(PROJECTION_KEY) != "FREE" or anchor.get(FACE_LOCK_KEY)
            or editing.matches_projection("FREE")):
        return
    switch_plane(context, Matrix.Identity(4))


class CADWORKBENCH_OT_edit_sketch(bpy.types.Operator):
    bl_idname = "cad_workbench.edit_sketch"
    bl_label = "Edit Sketch"
    bl_description = "Edit a planar sketch with automatic closed-region previews"
    bl_options = {"UNDO"}
    new_plane: BoolProperty(options={"HIDDEN"})
    automatic: BoolProperty(options={"HIDDEN"})
    on_face: BoolProperty(options={"HIDDEN"})
    picked = None   # (body or None, plane) of the face clicked for Sketch on Face

    @classmethod
    def poll(cls, context):
        return (context.mode == "OBJECT" and context.area is not None and context.area.type == "VIEW_3D"
                and context.workspace.get(WORKSPACE_KEY) and session(context) is None)

    def invoke(self, context, event):
        if not self.on_face or selected_workplane(context) is not None:
            return self.execute(context)
        self.picking = context.area
        self.release = False
        context.area.header_text_set("Sketch on Face · Click a face of a CAD body or a mesh · Esc cancels")
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if self.release:
            # Finish on the button's release, so the sketch does not receive it.
            if event.type != "LEFTMOUSE" or event.value != "RELEASE":
                return {"RUNNING_MODAL"}
            self.stop_picking(context)
            return self.execute(context)
        if context.area != self.picking or (event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS"):
            self.stop_picking(context)
            return {"CANCELLED"}
        click = event.type == "LEFTMOUSE" and event.value == "PRESS"
        if event.type == "MOUSEMOVE" or click:
            self.picked = self.face_under(context, event, exact=click)
            self.release = click and self.picked is not None
            return {"RUNNING_MODAL"}
        return {"PASS_THROUGH"}

    def cancel(self, context):
        self.stop_picking(context)

    def stop_picking(self, context):
        self.picking.header_text_set(None)
        curves.clear_sketch(context)
        self.picking.tag_redraw()

    @staticmethod
    def face_under(context, event, *, exact):
        """(body or None, plane) of the face under the pointer, shown as a square lying on it."""
        from . import snapping

        hit = None
        if context.region is not None and context.region.type == "WINDOW" and context.region_data is not None:
            hit = snapping.sketch_start_hit(context, event, set(), exact=exact, workplane="TANGENT")
        if hit is None:
            curves.sketch_display(context, [], "RECT", Matrix())
            return None
        host, point, normal, _, _ = hit
        plane = face_plane(point, normal) if host is not None else mesh_plane(context, point, normal)
        half = 40 * snapping.pixel_size(context.region, context.region_data, point) * millimeters_per_unit(context.scene)
        corners = [[x * half, y * half, 0] for x, y in ((-1, -1), (1, 1))]
        curves.sketch_display(context, corners, "RECT", plane, marker=[0, 0, 0], closed=True, marker_message="Face")
        return host, plane

    def execute(self, context):
        if not self.new_plane and (view := context.space_data.region_3d):
            sync_axis_view(context.scene, context.area, view, None)
        projection = context.scene.cad_workbench_sketch_projection
        workplane = (self.picked or selected_workplane(context)) if self.on_face else None
        if self.on_face and workplane is None:
            self.report({"INFO"}, "Select a planar CAD face or click a face to start a sketch.")
            return {"CANCELLED"}
        active = None if self.new_plane or workplane else context.active_object
        anchor = active if active is not None and active.get(SKETCH_GROUP) else (
            active.cad_workbench_sketch_group if active else None
        )
        if active is not None and anchor is None:
            region = active.cad_workbench_operand_a if curves.FACE_EXTRUSION_KEY in active else active
            if region is not None and curves.REGION_KEY in region:
                anchor = region.cad_workbench_operand_a
            elif curves.EXTRUSION_KEY in active and active.cad_workbench_operand_a:
                anchor = active.cad_workbench_operand_a.cad_workbench_sketch_group
        if (anchor is not None and self.automatic and anchor.get(PROJECTION_KEY) == "FREE"
                and not anchor.get(FACE_LOCK_KEY) and sketch_host(anchor) is None
                and sketch_region_used(context, anchor)):
            # Drawing on after an extrusion: in the extruded sketch the new contour's fill would stay hidden with
            # the regions the extrusion uses, and would renumber them. It starts another sketch instead.
            anchor = active = None
        if anchor is None:
            if workplane is not None:
                host, plane = workplane
                selected = []
            else:
                plane = planar_matrix(active.matrix_world) if curves.is_profile(active) else drawing_plane(context, projection)
                selected = [] if self.new_plane else [obj for obj in context.selected_objects if curves.is_profile(obj)]
            if self.automatic and workplane is None:
                selected = [
                    obj for obj in context.visible_objects if curves.is_profile(obj) and obj.type == "EMPTY"
                    and obj.cad_workbench_sketch_group is None and coplanar(context, obj, plane)
                ]
            if any(not coplanar(context, obj, plane) for obj in selected):
                self.report({"ERROR"}, "Select curves on one sketch plane.")
                return {"CANCELLED"}
            if any(obj.cad_workbench_sketch_group for obj in selected):
                self.report({"ERROR"}, "Select a curve from the sketch to reopen.")
                return {"CANCELLED"}
            if self.automatic and workplane is None and (anchor := plane_sketch(context, plane)) is not None:
                # Drawing again on a plane that already has a free sketch continues it: a line closing a spline
                # drawn earlier must land in the spline's sketch, or the two never make a region together.
                for obj in selected:
                    obj.cad_workbench_sketch_group = anchor
        if anchor is None:
            collection = creation_collection(context, "SKETCH")
            anchor = bpy.data.objects.new("CAD Sketch", None)
            anchor[SKETCH_GROUP] = True
            if not curves.is_profile(active) and (workplane is None or projection == "FREE"):
                anchor[PROJECTION_KEY] = projection
            anchor.empty_display_size = 0.001
            anchor.lock_location = anchor.lock_rotation = anchor.lock_scale = (True, True, True)
            collection.objects.link(anchor)
            if workplane is not None:
                anchor[FACE_LOCK_KEY] = True
                attach_to_face(anchor, host, plane)
            else:
                anchor.matrix_world = plane
            for obj in selected:
                obj.cad_workbench_sketch_group = anchor
            context.view_layer.update()
        selection = context.window_manager.cad_workbench_selection
        editing = SketchSession(anchor, context.space_data, selection.mode, projection)
        _sessions[context.window.as_pointer(), context.area.as_pointer()] = editing
        from . import cad_interaction

        cad_interaction.clear_selection(context)
        cad_interaction.restore_selection_tool(context)
        selection.mode = "POINT"
        if not bpy.app.timers.is_registered(tick):
            bpy.app.timers.register(tick, first_interval=0.01)
        context.area.tag_redraw()
        return {"FINISHED"}


class CADWORKBENCH_OT_sketch_projection(bpy.types.Operator):
    bl_idname = "cad_workbench.sketch_projection"
    bl_label = "Sketch Projection"
    bl_options = {"UNDO"}
    projection: EnumProperty(items=PROJECTIONS)

    @classmethod
    def poll(cls, context):
        return (context.mode == "OBJECT" and context.area is not None and context.area.type == "VIEW_3D"
                and context.workspace.get(WORKSPACE_KEY))

    def execute(self, context):
        editing = session(context)
        context.scene.cad_workbench_sketch_projection = self.projection
        if editing is not None and not editing.matches_projection(self.projection):
            if editing.members(context):
                bpy.ops.cad_workbench.finish_sketch()
            else:
                anchor = editing.anchor
                end(context)
                if anchor is not None and anchor.users == len(anchor.users_collection):
                    bpy.data.objects.remove(anchor, do_unlink=True)
            if bpy.ops.cad_workbench.edit_sketch(new_plane=True) != {"FINISHED"}:
                return {"CANCELLED"}
        align_view(context, self.projection)
        context.area.tag_redraw()
        return {"FINISHED"}


class CADWORKBENCH_OT_finish_sketch(bpy.types.Operator):
    bl_idname = "cad_workbench.finish_sketch"
    bl_label = "Done Sketch"
    bl_description = "Finish the sketch. You can also right-click empty space when no drawing tool is active"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return session(context) is not None

    def execute(self, context):
        from . import cad_interaction

        editing = session(context)
        region = None
        if editing is not None:
            try:
                result = editing.ensure_regions(context)
                if result is not None:
                    region = save_regions(context, editing, result)
                    show_regions(context, editing.anchor, region)
            except curves.ERRORS as error:
                self.report({"WARNING"}, str(error))
        end(context)
        if region is not None and region.visible_get(viewport=context.space_data):
            cad_interaction.select_body(context, region)
        return {"FINISHED"}


class CADWORKBENCH_OT_extrude_sketch_region(viewport_dialog.ViewportDialog, bpy.types.Operator):
    bl_idname = "cad_workbench.extrude_sketch_region"
    bl_label = "Extrude Sketch Region"
    bl_options = {"UNDO"}
    distance: FloatProperty(name="Distance (mm)", default=25, precision=3)
    symmetric: curves.symmetric_property(options={"SKIP_SAVE"})
    back: curves.back_property(options={"SKIP_SAVE"})
    join: BoolProperty(name="Join", description="Add the extrusion to the sketch's host body", options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return session(context) is not None

    def invoke(self, context, event):
        editing = session(context)
        try:
            face = extrusion_region(context, event, editing)
            if not face:
                self.report({"INFO"}, "Select a closed sketch region to extrude.")
                return {"CANCELLED"}
            self.region_selection = editing.faces, editing.revision
            if not self.properties.is_property_set("join"):
                self.join = sketch_ops.extrusion_base(editing.anchor, anchor=editing.anchor) is not None
        except curves.ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return (viewport_dialog.start(self, context, None)
                or context.window_manager.invoke_props_dialog(self))

    def draw(self, context):
        self.layout.prop(self, "distance")
        curves.draw_sides(self.layout, self)
        editing = session(context)
        if len(faces := getattr(self, "region_selection", ((), 0))[0]) > 1:
            viewport_dialog.note(self.layout, f"{len(faces)} regions selected", icon="FACESEL")
        if editing is not None and sketch_ops.extrusion_base(editing.anchor, anchor=editing.anchor) is not None:
            self.layout.prop(self, "join")

    def execute(self, context):
        editing = session(context)
        try:
            if editing is None:
                return {"CANCELLED"}
            regions = editing.ensure_regions(context)
            faces, revision = getattr(self, "region_selection", (editing.faces, editing.revision))
            if regions is None or not faces or revision != editing.revision:
                self.report({"INFO"}, "The sketch has changed. Select the current region and press E.")
                return {"CANCELLED"}
            base = sketch_ops.extrusion_base(editing.anchor, anchor=editing.anchor) if self.join else None
            sides = {"symmetric": self.symmetric, "back": self.back}
            result = run_engine(context, sketch_ops.face_extrusion_request(
                context, editing.anchor, faces[0], self.distance, brep=regions["brep"], join_target=base,
                faces=faces if len(faces) > 1 else (), **sides,
            ))
            region = save_regions(context, editing, regions)
        except curves.ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        sketch_ops.add_face_extrusion(context, region, faces[0], self.distance, result, sketch=True, join_target=base,
                                      faces=faces, **sides)
        end(context)
        return {"FINISHED"}


def draw_grid(context, editing):
    from . import snapping

    if not context.space_data.overlay.show_overlays:
        return
    frame, step = snapping.sketch_grid(context, editing.anchor.matrix_world)
    inverse = frame.inverted_safe()
    region, view = context.region, context.region_data
    center = inverse @ view.view_location
    corners = []
    for pixel in ((0, 0), (0, region.height), (region.width, 0), (region.width, region.height)):
        origin, direction = viewport.mouse_ray(region, view, pixel, clamp=view.view_distance)
        origin, direction = inverse @ origin, inverse.to_3x3() @ direction
        if abs(direction.z) > 1e-6:
            distance = -origin.z / direction.z
            if not view.is_perspective or distance > 0:
                corners.append(origin + direction * distance)
    if not corners:
        return
    bounds = [(max(min(point[axis] for point in corners), center[axis] - view.view_distance * 20),
               min(max(point[axis] for point in corners), center[axis] + view.view_distance * 20))
              for axis in range(2)]
    stride = max(1, ceil(max(end - start for start, end in bounds) / (step * 180)))
    step *= stride
    ranges = [(floor(start / step), ceil(end / step)) for start, end in bounds]
    if any(start >= end for start, end in ranges):
        return
    editing.grid_render = draw_grid_lines(frame, step, tuple(ranges), editing.grid_render)


def grid_opacity(fraction):
    edge = min(1.0, min(fraction, 1 - fraction) / 0.22)
    return edge * edge * (3 - 2 * edge)


def draw_grid_lines(frame, step, ranges, cached):
    key = step, ranges
    if cached is None or cached[0] != key:
        positions, colors = [], []
        # Sample the smooth fade at the ends of each line, with one span across its fully visible center.
        samples = (0.0, 0.055, 0.11, 0.165, 0.22, 0.78, 0.835, 0.89, 0.945, 1.0)
        for axis, (start, end) in enumerate(ranges):
            other_start, other_end = ranges[1 - axis]
            for index in range(start + 1, end):
                opacity = (0.32 if index % 5 == 0 else 0.18) * grid_opacity((index - start) / (end - start))
                for a, b in pairwise(samples):
                    for fraction in (a, b):
                        along = (other_start + fraction * (other_end - other_start)) * step
                        across = index * step
                        xy = (across, along) if axis == 0 else (along, across)
                        positions.append((*xy, 0))
                        colors.append((0.65, 0.71, 0.80, opacity * grid_opacity(fraction)))
        shader = gpu.shader.from_builtin("POLYLINE_SMOOTH_COLOR")
        batch = batch_for_shader(shader, "LINES", {"pos": positions, "color": colors}) if positions else None
        cached = key, shader, batch
    _, shader, batch = cached
    if batch is not None:
        with gpu.matrix.push_pop():
            gpu.matrix.multiply_matrix(frame)
            viewport.draw_polyline(shader, batch, None, 1)
    return cached


def draw_view(context, editing):
    from . import cad_interaction, spiral

    # A hidden sketch shows no grid or regions, but its curves have their own visibility: one drawn while the
    # Sketch collection is hidden goes to the scene's own collection and must still show.
    visible = editing.visible(context)
    if visible and editing.grid_visibility is not None:
        draw_grid(context, editing)
    selection = context.window_manager.cad_workbench_selection
    if visible and editing.geometry is not None:
        model = editing.geometry
        key = "sketch_regions", editing.faces
        if key not in model.batches:
            model.batches.clear()
            locations, colors = [], []
            for triangle, index in zip(model.triangles, model.faces):
                locations.extend(model.vertices[vertex] for vertex in triangle)
                color = (0.26, 0.69, 1.0, 0.64) if index in editing.faces else (0.15, 0.42, 0.79, 0.46)
                colors.extend([color] * 3)
            shader = gpu.shader.from_builtin("SMOOTH_COLOR")
            model.batches[key] = shader, batch_for_shader(shader, "TRIS", {"pos": locations, "color": colors})
        shader, batch = model.batches[key]
        with gpu.matrix.push_pop():
            gpu.matrix.multiply_matrix(editing.anchor.matrix_world)
            batch.draw(shader)
    for obj in editing.members(context):
        if (not obj.visible_get(viewport=context.space_data) or curves.point_scale_preview(context, obj)
                or spiral.previewing(context, obj)):
            continue
        model = viewport.geometry(context, obj)
        if model is None:
            continue
        with gpu.matrix.push_pop():
            gpu.matrix.multiply_matrix(obj.matrix_world)
            whole_selected = selection.kind == "BODY" and obj.select_get()
            for index in range(1, len(model.edges) + 1):
                lines = model.line_vertices(index)
                if lines:
                    active = whole_selected or (selection.body == obj and index in selection.edge_indices)
                    color = (1, 0.82, 0.26, 1) if active else (0.82, 0.89, 1, 1)
                    model.draw_lines(("sketch_edge", index), lines, color, 2 if active else 1.25)
            if model.points:
                if obj.select_get() and cad_interaction.point_mode(context):
                    curves.draw_control_polygon(obj, model)
                model.draw_points(("sketch_points", obj.select_get()), model.shown_points(obj.select_get()),
                                  (0.93, 0.96, 1, 1), 6)
                picked = selection.selected_points(obj)
                if not picked and selection.body == obj and selection.kind == "POINT" and selection.index:
                    picked = (selection.index,)   # a point that can be picked but not moved
                model.draw_selected_points(picked)


def draw_tools(layout, context):
    editing = session(context)
    layout.label(text="Views")
    row = layout.row(align=True)
    current = editing.view_projection if editing is not None else context.scene.cad_workbench_sketch_projection
    for key, name, _ in PROJECTIONS:
        row.operator("cad_workbench.sketch_projection", text=name, depress=current == key).projection = key
    # Blender's own snapping (Shift+Tab) and its elements, which every CAD tool reads; Ctrl still inverts it.
    tools = context.scene.tool_settings
    layout.prop(tools, "use_snap", text="Snapping", toggle=True, icon="SNAP_ON" if tools.use_snap else "SNAP_OFF")
    row = layout.row(align=True)
    row.active = tools.use_snap   # the elements keep their state; Snapping off turns all of them off
    elements = set(tools.snap_elements)
    for element, name in SNAP_ELEMENTS:
        on = element in elements or (element == "GRID" and "INCREMENT" in elements)
        row.operator("cad_workbench.snap_element", text=name, depress=on).element = element
    if editing is None:
        layout.operator("cad_workbench.edit_sketch", icon="CURVE_BEZCURVE")
        action = layout.row()
        action.operator_context = "INVOKE_REGION_WIN"   # the face is clicked in the viewport
        action.operator("cad_workbench.edit_sketch", text="Sketch on Face", icon="FACESEL").on_face = True
        return False
    if (host := sketch_host(editing.anchor)) is not None:
        layout.label(text=f"Sketch on {host.name}", icon="FACESEL")
    if bpy.ops.cad_workbench.move_curve_point.poll():
        action = layout.row()
        action.operator_context = "INVOKE_REGION_WIN"
        action.operator("cad_workbench.move_curve_point", text="Move Curve Point (G)", icon="EMPTY_ARROWS")
    layout.operator("cad_workbench.finish_sketch", icon="CHECKMARK")
    layout.operator("cad_workbench.extrude_sketch_region", text="Extrude (E)")
    if editing.error:
        layout.label(text=editing.error, icon="ERROR")
    return True


SNAP_ELEMENTS = (("GRID", "Grid"), ("VERTEX", "Vertex"), ("EDGE", "Edge"), ("EDGE_MIDPOINT", "Middle"),
                 ("FACE", "Face"))


class CADWORKBENCH_OT_snap_element(bpy.types.Operator):
    bl_idname = "cad_workbench.snap_element"
    bl_label = "Snap To"
    bl_description = "Turn snapping to this element on or off (Grid also covers Increment)"
    bl_options = {"INTERNAL"}

    element: bpy.props.EnumProperty(items=[(key, name, "") for key, name in SNAP_ELEMENTS])

    def execute(self, context):
        tools = context.scene.tool_settings
        elements = set(tools.snap_elements)
        group = {"GRID", "INCREMENT"} if self.element == "GRID" else {self.element}
        if elements & group:
            if elements - group:
                tools.snap_elements = elements - group
            else:
                tools.use_snap = False   # Blender keeps at least one element: the last one turns Snapping off
        else:
            tools.snap_elements = elements | {self.element}
            tools.use_snap = True
        for area in context.screen.areas if context.screen else ():
            area.tag_redraw()
        return {"FINISHED"}


CLASSES = (
    CADWORKBENCH_OT_edit_sketch, CADWORKBENCH_OT_sketch_projection,
    CADWORKBENCH_OT_finish_sketch, CADWORKBENCH_OT_extrude_sketch_region, CADWORKBENCH_OT_snap_element,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Object.cad_workbench_sketch_group = PointerProperty(type=bpy.types.Object)
    bpy.types.Scene.cad_workbench_sketch_projection = EnumProperty(
        name="Sketch Projection", items=PROJECTIONS, default="FREE",
    )
    bpy.app.handlers.undo_post.append(refresh_after_undo)
    bpy.app.handlers.redo_post.append(refresh_after_undo)
    bpy.app.handlers.load_pre.append(clear_sessions)


def unregister():
    clear_sessions()
    bpy.app.handlers.load_pre.remove(clear_sessions)
    bpy.app.handlers.redo_post.remove(refresh_after_undo)
    bpy.app.handlers.undo_post.remove(refresh_after_undo)
    del bpy.types.Object.cad_workbench_sketch_group
    del bpy.types.Scene.cad_workbench_sketch_projection
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
