# SPDX-License-Identifier: GPL-3.0-or-later
"""Use Blender's snap controls with planar CAD tools."""

from itertools import pairwise
from math import floor, log10
from types import SimpleNamespace

from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Matrix, Vector
import numpy as np

from . import BREP_KEY, cad_matrix, millimeters_per_unit, run_engine
from . import curves, mesh_snap, viewport


GEOMETRY_MODES = {"VERTEX", "EDGE", "EDGE_MIDPOINT"}
FACE_MODES = {"FACE", "FACE_NEAREST"}
GRID_MODES = {"INCREMENT", "GRID"}
# Lengths in meters that Blender's grid steps through while zooming in an axis view.
GRID_UNITS = {
    "METRIC": (1e-6, .001, .01, .1, 1.0, 10.0, 100.0, 1000.0),
    "IMPERIAL": (.0000254, .0254, .3048, .9144, 20.1168, 201.168, 1609.344),
}
# Of a dense mesh only the points nearest to the pointer are worth a visibility test; each test casts a ray.
MESH_HITS = 48
HIDDEN_TESTS = 600
MESH_LAG = .5   # pixels: where a curve's end lies on a vertex of a mesh, the curve is taken and the ends join
MESH_PLANE_PIXELS = 6   # around a point of a Blender mesh, to find the plane to draw in
_axis_cues = {}


def modes(context, event):
    tools = context.scene.tool_settings
    return set(tools.snap_elements) if tools.use_snap != event.ctrl and not event.alt else set()


def step_value(context, value):
    step = context.scene.cad_workbench_snap_step
    return round(value / step) * step


def grid_frame(plane):
    frame = plane.copy()
    normal = frame.to_3x3().col[2].normalized()
    axis = max(range(3), key=lambda i: abs(normal[i]))
    if all(abs(normal[i]) < 1e-6 for i in range(3) if i != axis):
        # Keep XY/XZ/YZ intersections stable as the cursor or face origin changes.
        axes = ((1, 2), (0, 2), (0, 1))[axis]
        basis = Matrix.Identity(3)
        frame = Matrix((basis[axes[0]], basis[axes[1]], normal)).transposed().to_4x4()
        frame.translation = normal * normal.dot(plane.translation)
    return frame


def sketch_grid(context, plane):
    """Return the frame and spacing shared by sketch drawing and snapping."""
    frame = grid_frame(plane)
    normal = frame.to_3x3().col[2]
    scale = millimeters_per_unit(context.scene)
    if context.scene.cad_workbench_sketch_grid == "FIXED":
        return frame, context.scene.cad_workbench_snap_step / scale

    region = context.region
    view = context.space_data.region_3d
    origin = view.view_location.copy()
    origin -= normal * normal.dot(origin - frame.translation)
    distance = max(view.view_distance, 1e-5)
    center = location_3d_to_region_2d(region, view, origin)
    axes = [location_3d_to_region_2d(region, view, origin + frame.to_3x3().col[i] * distance) for i in range(2)]
    pixels = max(((point - center).length for point in axes if point is not None and center is not None), default=0)
    pitch = 28.0 * max(1.0, context.preferences.system.ui_scale)
    desired = (pitch * distance / pixels if pixels > 1e-6 else distance / 10) * scale
    decade = 10 ** floor(log10(max(desired, 0.001)))
    step = next(multiplier * decade for multiplier in (1, 2, 5, 10) if multiplier * decade >= desired)
    return frame, step / scale


def blender_grid_step(context):
    """Spacing in world units of the lines Blender's own grid shows in a Top / Front / Right orthographic view.

    None when Blender draws no such grid here: another view, or its overlay is off (an axis-view sketch draws its own).
    """
    space, view, region = context.space_data, context.region_data, context.region
    overlay = space.overlay
    if (view.view_perspective != "ORTHO" or not overlay.show_overlays or not overlay.show_ortho_grid
            or not world_aligned(view.view_matrix.to_3x3())):
        return None
    units = context.scene.unit_settings
    if units.system == "NONE":
        steps = [overlay.grid_scale * overlay.grid_subdivisions ** power for power in range(-3, 5)]
    else:
        lengths = GRID_UNITS[units.system]
        steps = [overlay.grid_scale * length / units.scale_length for length in lengths]
    # Blender fades a level out as its lines close up; below about this spacing they can no longer be seen.
    closest = 16 * 2 / max(region.width * abs(view.window_matrix[0][0]), 1e-12)
    return next((step for step in steps if step >= closest), steps[-1])


def world_aligned(basis):
    return all(min(abs(value), abs(abs(value) - 1)) < 1e-5 for row in basis for value in row)


def visible_grid(context, plane):
    """The frame and spacing of the grid on screen: the sketch's own, else Blender's, else the adaptive one of `plane`."""
    from . import sketch_editor

    editing = sketch_editor.session(context)
    anchor = editing.anchor if editing is not None else None
    frame, step = sketch_grid(context, anchor.matrix_world if anchor is not None else plane)
    own = anchor is not None and editing.grid_visibility is not None
    if not own and context.scene.cad_workbench_sketch_grid != "FIXED":
        step = blender_grid_step(context) or step
    return frame, step


def axis_grid_distance(context, plane, origin, direction, distance):
    """`distance` from `origin` along `direction`, changed so that the end lies on a line of the visible grid."""
    frame, step = visible_grid(context, plane)
    basis = frame.to_3x3()
    start = origin.dot(direction) if world_aligned(basis) else None   # the lines of such a grid are world multiples
    if start is None:
        for axis in range(2):
            facing = basis.col[axis].normalized()
            if abs(facing.dot(direction)) > 1 - 1e-6:
                start = (origin - frame.translation).dot(direction)
                break
        else:
            start = 0.0   # the axis runs askew to the grid: whole steps from the start
    return round((start + distance) / step) * step - start


def view_grid_point(context, plane, world):
    """`world` moved to the nearest node of the visible grid as seen in an axis view; its depth stays."""
    _, step = visible_grid(context, plane)
    forward = context.region_data.view_rotation @ Vector((0, 0, 1))
    return Vector(tuple(value if abs(forward[axis]) > .5 else round(value / step) * step
                        for axis, value in enumerate(world)))


def path_midpoint(path):
    spans = [(a, b, (b - a).length) for a, b in pairwise(path)]
    remaining = sum(length for _, _, length in spans) / 2
    for start, end, length in spans:
        if length and length >= remaining:
            return start.lerp(end, remaining / length)
        remaining -= length
    return path[0]


def candidates(context, mode, exclude, *, meshes=True):
    """CAD bodies and curves to snap to and, with `meshes`, Blender meshes point by point: only for a few objects.
    Scene-wide searches take those from `mesh_candidates`."""
    depsgraph = None
    for obj in context.visible_objects:
        if obj in exclude or obj.hide_select or not obj.visible_get(viewport=context.space_data):
            continue
        if obj.get(BREP_KEY) or curves.is_profile(obj):
            model = viewport.geometry(context, obj)
            if model is None:
                continue
            path_edges = ((index, path) for index, path in enumerate(model.edges, 1)
                          if len(path) >= 2 and index not in model.seam_edges)
            vertices = model.points
            if curves.CIRCLE_KEY in obj:
                vertices = [*vertices, Vector((0, 0, 0))]
            yield obj, obj.matrix_world, vertices, path_edges, model
        elif meshes and obj.type == "MESH":
            if depsgraph is None:
                depsgraph = context.evaluated_depsgraph_get()
            mesh = obj.evaluated_get(depsgraph).data
            if mesh is None:
                continue
            vertices = (vertex.co for vertex in mesh.vertices) if "VERTEX" in mode else ()
            edges = ((0, [mesh.vertices[index].co for index in edge.vertices]) for edge in mesh.edges)
            yield obj, obj.matrix_world, vertices, edges, None


def mesh_candidates(context, exclude, mouse=None, reach=0):
    """(object, mesh_snap.MeshPoints) of the visible Blender meshes, `mouse` keeping those near it on screen."""
    found = [obj for obj in context.visible_objects
             if obj.type == "MESH" and obj not in exclude and not obj.hide_select and not obj.get(BREP_KEY)
             and not curves.is_profile(obj) and obj.visible_get(viewport=context.space_data)]
    if not found:
        return
    depsgraph = context.evaluated_depsgraph_get()
    evaluated = [obj.evaluated_get(depsgraph) for obj in found]
    near = (mesh_snap.boxes_near(context.region, context.region_data, *mesh_snap.boxes(evaluated), mouse, reach)
            if mouse is not None else [True] * len(found))
    for obj, result, close in zip(found, evaluated, near):
        if close and (points := mesh_snap.points_of(obj, result)) is not None:
            points.look(context.region, context.region_data, obj.matrix_world)
            yield obj, points


def midpoint_cache(model, matrix):
    if model is None:
        return {}
    if model.snap_midpoint_matrix != matrix:
        model.snap_midpoint_matrix = matrix.copy()
        model.snap_midpoints.clear()
    return model.snap_midpoints


def edge_midpoint(centers, matrix, index, path):
    if not index:
        return path_midpoint([matrix @ point for point in path])
    if index not in centers:
        centers[index] = path_midpoint([matrix @ point for point in path])
    return centers[index]


def pixel_size(region, view, world):
    """The size of a screen pixel at the world point."""
    size = 2 / (region.height * abs(view.window_matrix[1][1]))
    return size * abs((view.view_matrix @ world).z) if view.is_perspective else size


class SnapVisibility:
    def __init__(self, context, exclude=()):
        from . import cad_interaction

        self.region, self.view = context.region, context.region_data
        visible = [obj for obj in context.visible_objects
                   if obj not in exclude and not obj.hide_select and obj.visible_get(viewport=context.space_data)]
        self.models = {obj: model for obj in visible if obj.get(BREP_KEY)
                       and (model := viewport.geometry(context, obj)) is not None}
        self.clamp = cad_interaction.pick_clamp(context, self.models.items())
        depsgraph = context.evaluated_depsgraph_get()
        self.meshes = [obj.evaluated_get(depsgraph) for obj in visible if obj.type == "MESH" and not obj.get(BREP_KEY)]
        self.boxes = None
        self.through = cad_interaction.wireframe_view(context) or cad_interaction.transparent_view(context)

    def ray(self, pixel):
        return viewport.mouse_ray(self.region, self.view, pixel, clamp=self.clamp)

    def nearest_face(self, origin, direction, *, curved=False):
        """(distance, world point, normal, CAD body if the face is flat, its curved face with `curved`, evaluated
        Blender mesh) of the first face the ray meets."""
        faces = []
        for obj, model in self.models.items():
            hit = viewport.ray_cast(obj, model, origin, direction)
            if hit is None:
                continue
            planar = model.types[hit[4] - 1] == "Plane"
            normal = (obj.matrix_world.to_3x3().inverted_safe().transposed() @ hit[3]).normalized()
            surface = (obj, hit[4]) if curved and not planar else None
            faces.append((hit[0], obj.matrix_world @ hit[2], normal, obj if planar else None, surface, None))
        nearest = min((face[0] for face in faces), default=float("inf"))
        for entry, obj in self.meshes_along(origin, direction):
            if entry > nearest * (1 + 1e-5):
                break
            inverse = obj.matrix_world.inverted_safe()
            hit, point, local_normal, _ = obj.ray_cast(inverse @ origin, inverse.to_3x3() @ direction)
            if hit:
                world = obj.matrix_world @ point
                normal = (inverse.to_3x3().transposed() @ local_normal).normalized()
                nearest = min(nearest, (world - origin).length)
                faces.append(((world - origin).length, world, normal, None, None, obj))
        return min(faces, key=lambda item: item[0], default=None)

    def mesh_normal(self, mesh, world, normal, ray):
        """The normal of the evaluated mesh around `world`, turned to the viewer and steady on dense meshes."""
        if normal.dot(ray) > 0:
            normal = -normal
        return mesh_snap.surface_normal(mesh, world, normal, MESH_PLANE_PIXELS * pixel_size(self.region, self.view, world))

    def mesh_plane_normal(self, source, target, face, ray):
        """The normal of a Blender mesh at the snapped point `target` of `source`, or None if it is not on one."""
        if face is not None and face[5] is not None:
            _, world, normal, _, _, mesh = face
            normal = self.mesh_normal(mesh, world, normal, ray)
            on_mesh = mesh.original == source
            offset = abs((target - world).dot(normal))
            if offset <= 1e-3 * (target - world).length + 2e-6 * max(map(abs, target)):
                return normal
            if on_mesh or offset <= 2 * pixel_size(self.region, self.view, target):
                # A curved place: the surface turns between the pointer and the point it snapped to.
                return self.mesh_normal(mesh, target, normal, ray)
        mesh = next((mesh for mesh in self.meshes if mesh.original == source), None)
        pixel = location_3d_to_region_2d(self.region, self.view, target)
        if mesh is None or pixel is None:
            return None
        # A point on the outline with the pointer beside the mesh: take the polygon seen next to it.
        inverse = mesh.matrix_world.inverted_safe()
        found = []
        for x, y in ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)):
            origin, direction = self.ray((pixel[0] + 3 * x, pixel[1] + 3 * y))
            hit, point, normal, _ = mesh.ray_cast(inverse @ origin, inverse.to_3x3() @ direction)
            if hit:
                found.append(((mesh.matrix_world @ point - target).length,
                              (inverse.to_3x3().transposed() @ normal).normalized()))
        if not found:
            return None
        return self.mesh_normal(mesh, target, min(found, key=lambda item: item[0])[1], ray)

    def meshes_along(self, origin, direction):
        """(distance to the bounding box, object) of the meshes whose box the ray meets, nearest first: Blender
        builds a search tree for every mesh it casts at, which takes a while on dense ones."""
        if not self.meshes:
            return []
        if self.boxes is None:
            corners, matrices = mesh_snap.boxes(self.meshes)
            inverses = np.array([[tuple(row) for row in obj.matrix_world.inverted_safe()] for obj in self.meshes])
            low, high = corners.min(axis=1), corners.max(axis=1)
            margin = 1e-4 * (high - low).max(axis=1, keepdims=True) + 1e-6 * np.abs(corners).max(axis=(1, 2))[:, None]
            self.boxes = low - margin, high + margin, inverses
        low, high, inverses = self.boxes
        starts = inverses[:, :3, :3] @ np.array(origin) + inverses[:, :3, 3]
        rays = inverses[:, :3, :3] @ np.array(direction)
        rays = np.where(np.abs(rays) < 1e-12, 1e-12, rays)
        first, last = (low - starts) / rays, (high - starts) / rays
        enter = np.maximum(np.minimum(first, last).max(axis=1), 0)
        leave = np.maximum(first, last).min(axis=1)
        hit = np.flatnonzero(enter <= leave)
        entries = enter[hit] * direction.length
        return [(float(entries[i]), self.meshes[hit[i]]) for i in np.argsort(entries)]

    def exposed(self, obj, world, pixel):
        if self.through:
            return True
        origin, direction = self.ray(pixel)
        face = self.nearest_face(origin, direction)
        if face is None:
            return True
        model = self.models.get(obj)
        deflection = (model.deflection or 0) if model is not None else 0
        stretch = max(column.length for column in obj.matrix_world.to_3x3().col)
        # Single precision: far from the eye a mesh's own face comes out nearer than its vertex by more than 1e-6.
        rounding = 1e-6 if model is not None else max(1e-6, 1e-5 * face[0])
        return (world - origin).length <= face[0] + max(rounding, 2.5 * deflection * stretch)

    def first_exposed(self, hits):
        """The first of the sorted hits (object, world point, pixel, from a mesh) that nothing hides. After enough
        hidden mesh points the rest of the meshes' are given up: they lie inside or behind a dense model."""
        hidden = 0
        for number, (obj, world, pixel, mesh) in enumerate(hits):
            if mesh and hidden >= HIDDEN_TESTS:
                continue
            if self.exposed(obj, world, pixel):
                return number
            hidden += mesh
        return None


def exact_edge(context, obj, index, approximate, midpoint, plane, scale):
    return exact_edge_world(context, obj, index, plane @ (approximate / scale), midpoint)


def exact_edge_world(context, obj, index, point, midpoint, *, matrix=None):
    scale = millimeters_per_unit(context.scene)
    if matrix is None:
        matrix = obj.matrix_world
    local = matrix.inverted_safe() @ point
    request = {"action": "SNAP_POINT", "edge": index, "point": list(local * scale), "midpoint": midpoint}
    if midpoint:
        request["matrix"] = cad_matrix(context, obj, matrix=matrix)
    if obj.get(BREP_KEY):
        request["brep"] = obj[BREP_KEY]
    else:
        request["curve"] = {"profile": curves.profile_payload(context, obj),
                            "matrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]}
    result = Vector(run_engine(context, request)["point"]) / scale
    return result if midpoint else matrix @ result


def exact_surface(context, face, point):
    obj, index = face
    scale = millimeters_per_unit(context.scene)
    inverse = obj.matrix_world.inverted_safe()
    try:
        result = run_engine(context, {"action": "SNAP_SURFACE", "brep": obj[BREP_KEY], "face": index,
                                      "point": list((inverse @ point) * scale)})
    except curves.ERRORS:
        return None
    if result:
        return (obj.matrix_world @ (Vector(result["point"]) / scale),
                (inverse.to_3x3().transposed() @ Vector(result["normal"])).normalized())
    return None


def axis_cue(context):
    return _axis_cues.get(context.area.as_pointer())


def show_axis_cue(context, point=None, label=""):
    if context.area is None:
        return
    key = context.area.as_pointer()
    if point is None:
        _axis_cues.pop(key, None)
    else:
        _axis_cues[key] = point, label


def sketch_start_hit(context, event, active, *, exact, workplane):
    """(CAD body, world point, normal, label, object snapped to) for the first point of a curve. The normal is that of
    the plane to draw in: a flat CAD face's, with "TANGENT" a curved one's too, or a Blender mesh's (no body then)."""
    return spatial_hit(context, event, exact=exact, active=(active & GEOMETRY_MODES) | {"FACE"},
                       workplane=workplane, visible_only=True)


def boundary_plane(obj, model, point, edge, ray, tolerance):
    inverse = obj.matrix_world.inverted_safe()
    local = inverse @ point
    normal_matrix = inverse.to_3x3().transposed()
    edges = {edge} if edge else {
        i for i, path in enumerate(model.edges, 1) if path
        and min((path[0] - local).length, (path[-1] - local).length) <= tolerance
    }
    normals = (model.face_normal(face) for face, kind in enumerate(model.types, 1)
               if kind == "Plane" and edges.intersection(model.face_edges[face - 1]))
    facing = ((normal_matrix @ normal).normalized() for normal in normals)
    return max((normal for normal in facing if normal.dot(ray) < -1e-6),
               key=lambda normal: -normal.dot(ray), default=None)


def mesh_hits(hits, obj, points, mouse, reach, active, limit, accept, parallel):
    """Add the mesh's nearest vertices, edge midpoints and edge points to `hits`, up to `limit` of each."""
    matrix = obj.matrix_world
    for kind, label in (("VERTEX", "Vertex"), ("EDGE_MIDPOINT", "Edge Midpoint")):
        if kind not in active:
            continue
        indices, gaps = points.near_points(kind, mouse, reach)
        found = 0
        for gap, local in zip(gaps, points.positions(kind, indices)):
            world = matrix @ local
            if accept is None or accept(world):
                hits.append((0, float(gap) + MESH_LAG, world, obj, 0, label, None))
                found += 1
                if found == limit:
                    break
    if "EDGE" in active:
        indices, gaps, fractions = points.near_edges(mouse, reach)
        found = 0
        for gap, fraction, (first, last) in zip(gaps, fractions, points.edge_ends(indices)):
            first, last = matrix @ first, matrix @ last
            world = first.lerp(last, float(fraction))
            if not parallel(last - first) and (accept is None or accept(world)):
                hits.append((1, float(gap) + MESH_LAG, world, obj, 0, "Edge", None))
                found += 1
                if found == limit:
                    break


def axis_span(region, view, origin, direction, cursor, reach):
    """The stretch (start, end) of the line `origin` + t `direction` drawn within `reach` pixels of the cursor;
    None if it has none, or if the line runs nearly at the eye and every stretch of it is that near."""
    half = np.array((region.width / 2, region.height / 2))
    start = np.array(view.perspective_matrix @ origin.to_4d())
    step = np.array(view.perspective_matrix @ direction.to_4d()) - np.array(view.perspective_matrix.col[3])
    offset = np.array(cursor) - half
    # |pixel(t) - cursor| <= reach, multiplied by the clip weight: a quadratic in t.
    p, q = start[:2] * half - offset * start[3], step[:2] * half - offset * step[3]
    a, b, c = q @ q - (reach * step[3]) ** 2, 2 * (p @ q - reach ** 2 * start[3] * step[3]), p @ p - (reach * start[3]) ** 2
    square = b * b - 4 * a * c
    if a <= 0:
        return -np.inf, np.inf
    if square < 0:
        return None
    root = square ** .5
    return (-b - root) / (2 * a), (-b + root) / (2 * a)


def spatial_hit(context, event, *, exact=False, exclude=(), active=None, visible_only=False, workplane=None,
                curved_face=False, include_source=False, accept=None, along=None, mesh_normal=False):
    # `mesh_normal`: a Blender mesh gives its steady normal for its points and edges too; one more value, last,
    # tells that the normal is a mesh's.
    # `along`: a world direction the caller moves in; edges parallel to it fix no place on it and are skipped.
    if active is None:
        active = modes(context, event)
    if not active.intersection(GEOMETRY_MODES | FACE_MODES):
        return None
    region, view = context.region, context.region_data
    mouse = Vector((event.mouse_x - region.x, event.mouse_y - region.y))
    if not (0 <= mouse.x < region.width and 0 <= mouse.y < region.height):
        return None
    reach = 14 * max(1.0, context.preferences.system.ui_scale)
    hits = []
    surface = None

    def project(world):
        return location_3d_to_region_2d(region, view, world)

    def parallel(tangent):
        return along is not None and tangent.length > 0 and abs(tangent.normalized().dot(along)) > .9999

    def consider(world, obj, index, label, priority=0):
        if accept is not None and not accept(world):
            return
        pixel = project(world)
        if pixel is not None and (gap := (pixel - mouse).length) <= reach:
            hits.append((priority, gap, world, obj, index, label, None))

    if active & GEOMETRY_MODES:
        for obj, matrix, vertices, edges, model in candidates(context, active, exclude, meshes=False):
            if "VERTEX" in active:
                for vertex in vertices:
                    consider(matrix @ vertex, obj, 0, "Vertex")
            if not active.intersection({"EDGE", "EDGE_MIDPOINT"}):
                continue
            if obj.get(BREP_KEY) and "EDGE" in active:
                for _, index, point, tangent, _ in viewport.nearby_edges(context, obj, model, mouse, reach):
                    if not parallel(matrix.to_3x3() @ tangent):
                        consider(matrix @ point, obj, index, "Edge", 1)
            midpoint = "EDGE_MIDPOINT" in active
            free_edge = "EDGE" in active and not obj.get(BREP_KEY)
            if not midpoint and not free_edge:
                continue
            centers = midpoint_cache(model, matrix) if midpoint else {}
            for index, path in edges:
                if midpoint:
                    consider(edge_midpoint(centers, matrix, index, path), obj, index, "Edge Midpoint")
                if not free_edge:
                    continue
                world = [matrix @ point for point in path]
                pixels = [project(point) for point in world]
                for (a, b), (left, right) in zip(pairwise(world), pairwise(pixels)):
                    if left is not None and right is not None and not parallel(b - a):
                        consider(a.lerp(b, viewport.segment_fraction(mouse, left, right)), obj, index, "Edge", 1)
        limit = MESH_HITS if visible_only else 1
        for obj, points in mesh_candidates(context, exclude, mouse, reach):
            mesh_hits(hits, obj, points, mouse, reach, active, limit, accept, parallel)
    face = None
    if active & FACE_MODES or visible_only:
        visibility = SnapVisibility(context, exclude)
        if visible_only and hits and not visibility.through:
            ordered = sorted(hits, key=lambda item: item[:2])
            first = visibility.first_exposed((hit[3], hit[2], project(hit[2]), hit[3] not in visibility.models
                                              and not curves.is_profile(hit[3])) for hit in ordered)
            hits = [ordered[first]] if first is not None else []
        ray_origin, ray = visibility.ray(mouse)
        if active & FACE_MODES and (workplane or mesh_normal or not hits):
            face = visibility.nearest_face(ray_origin, ray, curved=curved_face or workplane == "TANGENT")
        if face is not None and not hits:
            _, world, normal, host, surface, mesh = face
            if workplane:
                if mesh is not None:
                    return None, world, visibility.mesh_normal(mesh, world, normal, ray), "Face", None
                if workplane == "TANGENT" and surface is not None:
                    if exact and (accurate := exact_surface(context, surface, world)) is not None:
                        world, normal = accurate
                    return surface[0], world, normal, "Face", None
                if host is not None or workplane in {"SPATIAL", "TANGENT"}:
                    return host, world, normal if host is not None else None, "Face", None
                return None
            if accept is None or accept(world):
                hits.append((2, 0, world, None, 0, "Face", normal))
    if hits:
        _, _, target, obj, index, label, normal = min(hits, key=lambda hit: hit[:2])
        if exact and index:
            try:
                target = exact_edge_world(context, obj, index, target, label == "Edge Midpoint")
            except curves.ERRORS:
                pass
        if workplane:
            tolerance = 0.001 / millimeters_per_unit(context.scene)
            if face is not None:
                _, world, normal, host, surface, _ = face
                if host == obj and abs((target - world).dot(normal)) <= tolerance:
                    return host, target, normal, label, obj
            model = visibility.models.get(obj)
            if model is not None:
                normal = boundary_plane(obj, model, target, index, ray, tolerance)
                if normal is not None:
                    return obj, target, normal, label, obj
            if workplane == "TANGENT" and face is not None and surface is not None and surface[0] == obj:
                if exact and (accurate := exact_surface(context, surface, target)) is not None:
                    return obj, target, accurate[1], label, obj
                return obj, target, face[2], label, obj
            if model is None:
                return None, target, visibility.mesh_plane_normal(obj, target, face, ray), label, obj
            return None, target, None, label, obj
        if mesh_normal:
            found = None
            if label == "Face" and obj is None:
                if face[5] is not None:
                    found = visibility.mesh_normal(face[5], target, normal, ray)
            elif obj not in visibility.models:
                found = visibility.mesh_plane_normal(obj, target, face, ray)
            surface = surface if label == "Face" and obj is None else None
            return target, label, found or normal, surface, found is not None
        if curved_face:
            return target, label, normal, surface
        if include_source:
            return target, label, normal, obj
        return target, label, normal
    return None


def axis_reference(context, origin, direction, cursor, active, *, exact, exclude=()):
    active = active & {"VERTEX", "EDGE_MIDPOINT"}
    if not active:
        return None
    region, view = context.region, context.region_data
    scale = max(1.0, context.preferences.system.ui_scale)
    reach = 11 * scale
    tolerance = 0.001 / millimeters_per_unit(context.scene)
    zero_pixel = location_3d_to_region_2d(region, view, origin)
    hits = []

    def consider(obj, world, label, index=0):
        foot = origin + direction * (world - origin).dot(direction)
        if (world - foot).length <= tolerance:
            return
        pixel = location_3d_to_region_2d(region, view, foot)
        if pixel is None or (pixel - zero_pixel).length < reach or (gap := (pixel - cursor).length) > reach:
            return
        reference = location_3d_to_region_2d(region, view, world)
        if reference is not None and 0 <= reference.x < region.width and 0 <= reference.y < region.height:
            hits.append((gap, (reference - cursor).length, obj, world, label, index, reference))

    if zero_pixel is None:
        return None
    for obj, matrix, vertices, edges, model in candidates(context, active, exclude, meshes=False):
        if "VERTEX" in active:
            for vertex in vertices:
                consider(obj, matrix @ vertex, "Vertex")
        if "EDGE_MIDPOINT" in active:
            centers = midpoint_cache(model, matrix)
            for index, path in edges:
                consider(obj, edge_midpoint(centers, matrix, index, path), "Edge Midpoint", index)
    if (span := axis_span(region, view, origin, direction, cursor, reach)) is not None:
        for obj, points in mesh_candidates(context, exclude):
            hits.extend(axis_mesh_hits(region, view, obj, points, origin, direction, cursor, active, span,
                                       zero_pixel, reach, tolerance))
    if not hits:
        return None
    visibility = SnapVisibility(context, exclude)
    hits.sort(key=lambda hit: hit[:2])
    first = visibility.first_exposed((hit[2], hit[3], hit[6], hit[2] not in visibility.models
                                      and not curves.is_profile(hit[2])) for hit in hits)
    if first is None:
        return None
    _, _, obj, world, label, index, _ = hits[first]
    if exact and index:
        try:
            world = exact_edge_world(context, obj, index, world, True)
        except curves.ERRORS:
            pass
    return world, label


def axis_mesh_hits(region, view, obj, points, origin, direction, cursor, active, span, zero_pixel, reach, tolerance):
    """The mesh's points in `axis_reference` form: those level with the axis near the cursor, on screen."""
    matrix = obj.matrix_world
    # t of a local point = local . (M^T direction) + (translation - origin) . direction
    slope = matrix.to_3x3().transposed() @ direction
    shift = (matrix.translation - origin).dot(direction)
    window = span[0] - shift, span[1] - shift
    ends = [slope.dot(Vector(corner)) for corner in obj.bound_box]
    if max(ends) < window[0] or min(ends) > window[1]:
        return []
    frame, base, axis = np.array(matrix), np.array(origin), np.array(direction)
    perspective, half = np.array(view.perspective_matrix), np.array((region.width / 2, region.height / 2))

    def pixels(world):
        clip = world @ perspective[:, :3].T + perspective[:, 3]
        return (1 + clip[:, :2] / np.where(clip[:, 3:] > 0, clip[:, 3:], np.nan)) * half

    hits = []
    for kind, label in (("VERTEX", "Vertex"), ("EDGE_MIDPOINT", "Edge Midpoint")):
        if kind not in active:
            continue
        local = points.level_with(kind, slope, window)
        world = local @ frame[:3, :3].T + frame[:3, 3]
        foot = base + ((world - base) @ axis)[:, None] * axis
        foot_pixels, references = pixels(foot), pixels(world)
        gaps = np.linalg.norm(foot_pixels - cursor, axis=1)
        distances = np.linalg.norm(references - cursor, axis=1)
        good = np.flatnonzero((np.linalg.norm(world - foot, axis=1) > tolerance) & (gaps <= reach)
                              & (np.linalg.norm(foot_pixels - zero_pixel, axis=1) >= reach)
                              & (references >= 0).all(axis=1) & (references < 2 * half).all(axis=1))
        for i in good[np.lexsort((distances[good], gaps[good]))][:MESH_HITS].tolist():
            hits.append((gaps[i], distances[i], obj, Vector(world[i]), label, 0, Vector(references[i])))
    return hits


def axis_hit(context, event, origin, direction, distance, *, plane, exact=False, exclude=(), active=None):
    if active is None:
        active = modes(context, event)
    # A face under the pointer or an edge along the axis would only follow the mouse and hold the point off the grid.
    grid = active & GRID_MODES
    if hit := spatial_hit(context, event, exact=exact, exclude=exclude, active=active - FACE_MODES if grid else active,
                          along=direction if grid else None):
        target, label, _ = hit
        show_axis_cue(context, target, label)
        return (target - origin).dot(direction)
    if grid:
        distance = axis_grid_distance(context, plane, origin, direction, distance)
        show_axis_cue(context, origin + distance * direction, "Grid")
        return distance
    show_axis_cue(context)
    return distance


def face_snap_axis(matrix, local_normal, units):
    transform = matrix.to_3x3()
    local = local_normal.normalized()
    axis = (transform.inverted_safe().transposed() @ local).normalized()
    return axis, (transform @ local).dot(axis) / units


def pointer_event(event):
    return SimpleNamespace(mouse_x=event.mouse_x, mouse_y=event.mouse_y, ctrl=event.ctrl, alt=event.alt,
                           fine=getattr(event, "fine", False))


FINE_FACTOR = .1


class _FineEvent:
    fine = True

    def __init__(self, event, x, y):
        self._event, self.mouse_x, self.mouse_y = event, x, y

    def __getattr__(self, name):
        return getattr(self._event, name)


def fine_event(owner, event, key=None):
    """Shift slows a manipulator drag: pointer motion while Shift is held counts a tenth, like the panel fields.
    Pressing or releasing Shift does not jump. `key` is an object that is new for each drag (identity compared)."""
    if getattr(event, "fine", False):
        return event
    raw = (event.mouse_x, event.mouse_y)
    state = getattr(owner, "_fine_drag", None)
    if state is None or state["key"] is not key:
        state = {"key": key, "anchor": None, "offset": (0.0, 0.0), "last": raw}
        owner._fine_drag = state
    if getattr(event, "shift", False):
        if state["anchor"] is None:
            state["anchor"] = raw, state["last"]
        (rx, ry), (ox, oy) = state["anchor"]
        out = (ox + (raw[0] - rx) * FINE_FACTOR, oy + (raw[1] - ry) * FINE_FACTOR)
    else:
        if state["anchor"] is not None:
            state["anchor"] = None
            state["offset"] = (state["last"][0] - raw[0], state["last"][1] - raw[1])
        out = (raw[0] + state["offset"][0], raw[1] + state["offset"][1])
    state["last"] = out
    return _FineEvent(event, out[0], out[1])


def ctrl_geometry_modes(context, event, *, fallback=("VERTEX", "EDGE_MIDPOINT", "FACE")):
    if not event.ctrl or event.alt:
        return set()
    active = set(context.scene.tool_settings.snap_elements)
    if not active.intersection(GEOMETRY_MODES | FACE_MODES):
        active.update(fallback)
    return active


def face_offset(context, event, origin, axis, unit, distance, *, exact=False):
    active = ctrl_geometry_modes(context, event)
    if unit > 1e-12:
        hit = spatial_hit(context, event, exact=exact, active=active, visible_only=True, curved_face=True,
                          accept=lambda point: abs((point - origin).dot(axis)) >= 0.001 * unit)
        if hit is not None:
            point, label, _, face = hit
            if exact and label == "Face" and face is not None:
                if (accurate := exact_surface(context, face, point)) is not None:
                    point = accurate[0]
            amount = (point - origin).dot(axis) / unit
            if abs(amount) >= 0.001:
                show_axis_cue(context, point, label)
                return amount
    show_axis_cue(context)
    return step_value(context, distance) if active & GRID_MODES else distance


def planar_hit(context, event, plane, point, *, exact=False, exclude=(), active=None):
    if active is None:
        active = modes(context, event)
    geometry_modes = active & GEOMETRY_MODES
    if geometry_modes:
        region = next(region for region in context.area.regions if region.type == "WINDOW")
        view = context.space_data.region_3d
        mouse = Vector((event.mouse_x - region.x, event.mouse_y - region.y))
        reach = 13.0 * max(1.0, context.preferences.system.ui_scale)
        scale = millimeters_per_unit(context.scene)
        inverse = plane.inverted_safe()
        best = None

        def project(world):
            return location_3d_to_region_2d(region, view, world)

        def consider(position, pixel, obj, index, label, rank):
            nonlocal best
            if pixel is not None and (distance := (pixel - mouse).length) <= reach:
                score = (rank, distance)
                if best is None or score < best[0]:
                    best = score, position, obj, index, label

        for obj, matrix, vertices, edges, _ in candidates(context, geometry_modes, exclude, meshes=False):
            to_plane = inverse @ matrix
            for vertex in vertices if "VERTEX" in geometry_modes else ():
                local = (to_plane @ vertex) * scale
                if abs(local.z) <= 0.001:
                    consider(local, project(matrix @ vertex), obj, 0, "Vertex", 0)
            if not geometry_modes.intersection({"EDGE", "EDGE_MIDPOINT"}):
                continue
            for index, path in edges:
                positions = [(to_plane @ vertex) * scale for vertex in path]
                if "EDGE_MIDPOINT" in geometry_modes:
                    center = path_midpoint(positions)
                    if abs(center.z) <= 0.001:
                        consider(center, project(plane @ (center / scale)), obj, index, "Edge Midpoint", 0)
                if "EDGE" in geometry_modes and all(abs(vertex.z) <= 0.001 for vertex in positions):
                    pixels = [project(matrix @ vertex) for vertex in path]
                    for (a, b), (start, end) in zip(pairwise(positions), pairwise(pixels)):
                        if start is not None and end is not None:
                            factor = viewport.segment_fraction(mouse, start, end)
                            consider(a.lerp(b, factor), start.lerp(end, factor), obj, index, "Edge", 1)
        for obj, points in mesh_candidates(context, exclude, mouse, reach):
            to_plane = inverse @ obj.matrix_world
            # Mesh coordinates are float32: metres from the origin a flat region is that much off its own plane.
            level = max(0.001, 4e-6 * scale * max(map(abs, (*plane.translation, *obj.matrix_world.translation))))
            for kind, label in (("VERTEX", "Vertex"), ("EDGE_MIDPOINT", "Edge Midpoint")):
                if kind not in geometry_modes:
                    continue
                indices, _ = points.near_points(kind, mouse, reach)
                for vertex in points.positions(kind, indices):
                    local = (to_plane @ vertex) * scale
                    if abs(local.z) <= level:
                        consider(local, project(obj.matrix_world @ vertex), obj, 0, label, 0)
                        break   # the nearest one comes first
            if "EDGE" in geometry_modes:
                indices, _, fractions = points.near_edges(mouse, reach)
                for fraction, ends in zip(fractions, points.edge_ends(indices)):
                    first, last = ((to_plane @ vertex) * scale for vertex in ends)
                    if abs(first.z) <= level and abs(last.z) <= level:
                        local = first.lerp(last, float(fraction))
                        consider(local, project(plane @ (local / scale)), obj, 0, "Edge", 1)
                        break
        if best is not None:
            _, local, obj, index, label = best
            if exact and index:
                try:
                    target = local if label == "Edge Midpoint" else Vector(point)
                    world = exact_edge(context, obj, index, target, label == "Edge Midpoint", plane, scale)
                    local = (inverse @ world) * scale
                except curves.ERRORS:
                    return point, ""
            return [local.x, local.y, 0], label
    if active & GRID_MODES:
        scale = millimeters_per_unit(context.scene)
        frame, step = visible_grid(context, plane)
        position = frame.inverted_safe() @ (plane @ (Vector(point) / scale))
        position.x = round(position.x / step) * step
        position.y = round(position.y / step) * step
        position.z = 0
        local = (plane.inverted_safe() @ (frame @ position)) * scale
        return [local.x, local.y, 0], "Grid"
    return point, ""
