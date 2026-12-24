# SPDX-License-Identifier: GPL-3.0-or-later
"""Use Blender's snap controls with planar CAD tools."""

from itertools import pairwise
from math import floor, log10
from types import SimpleNamespace

from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Matrix, Vector

from . import BREP_KEY, cad_matrix, millimeters_per_unit, run_engine
from . import curves, viewport


GEOMETRY_MODES = {"VERTEX", "EDGE", "EDGE_MIDPOINT"}
FACE_MODES = {"FACE", "FACE_NEAREST"}
GRID_MODES = {"INCREMENT", "GRID"}
# Lengths in meters that Blender's grid steps through while zooming in an axis view.
GRID_UNITS = {
    "METRIC": (1e-6, .001, .01, .1, 1.0, 10.0, 100.0, 1000.0),
    "IMPERIAL": (.0000254, .0254, .3048, .9144, 20.1168, 201.168, 1609.344),
}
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


def candidates(context, mode, exclude, project=None, mouse=None, reach=0):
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
        elif obj.type == "MESH":
            if mouse is not None:
                bound = [project(obj.matrix_world @ Vector(point)) for point in obj.bound_box]
                if all(pixel is not None for pixel in bound) and any(
                    not min(p[axis] for p in bound) - reach <= mouse[axis] <= max(p[axis] for p in bound) + reach
                    for axis in (0, 1)
                ):
                    continue
            if depsgraph is None:
                depsgraph = context.evaluated_depsgraph_get()
            mesh = obj.evaluated_get(depsgraph).data
            if mesh is None:
                continue
            vertices = (vertex.co for vertex in mesh.vertices) if "VERTEX" in mode else ()
            edges = ((0, [mesh.vertices[index].co for index in edge.vertices]) for edge in mesh.edges)
            yield obj, obj.matrix_world, vertices, edges, None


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
        self.through = cad_interaction.wireframe_view(context) or cad_interaction.transparent_view(context)

    def ray(self, pixel):
        return viewport.mouse_ray(self.region, self.view, pixel, clamp=self.clamp)

    def nearest_face(self, origin, direction, *, curved=False):
        faces = []
        for obj, model in self.models.items():
            hit = viewport.ray_cast(obj, model, origin, direction)
            if hit is None:
                continue
            planar = model.types[hit[4] - 1] == "Plane"
            normal = (obj.matrix_world.to_3x3().inverted_safe().transposed() @ hit[3]).normalized()
            surface = (obj, hit[4]) if curved and not planar else None
            faces.append((hit[0], obj.matrix_world @ hit[2], normal, obj if planar else None, surface))
        for obj in self.meshes:
            inverse = obj.matrix_world.inverted_safe()
            hit, point, local_normal, _ = obj.ray_cast(inverse @ origin, inverse.to_3x3() @ direction)
            if hit:
                world = obj.matrix_world @ point
                normal = (inverse.to_3x3().transposed() @ local_normal).normalized()
                faces.append(((world - origin).length, world, normal, None, None))
        return min(faces, key=lambda item: item[0], default=None)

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
        return (world - origin).length <= face[0] + max(1e-6, 2.5 * deflection * stretch)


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


def spatial_hit(context, event, *, exact=False, exclude=(), active=None, visible_only=False, workplane=None,
                curved_face=False, include_source=False, accept=None, along=None):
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
        for obj, matrix, vertices, edges, model in candidates(context, active, exclude, project, mouse, reach):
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
    face = None
    if active & FACE_MODES or visible_only:
        visibility = SnapVisibility(context, exclude)
        if visible_only and hits and not visibility.through:
            first = next((hit for hit in sorted(hits, key=lambda item: item[:2])
                          if visibility.exposed(hit[3], hit[2], project(hit[2]))), None)
            hits = [first] if first is not None else []
        if active & FACE_MODES and (workplane or not hits):
            ray_origin, ray = visibility.ray(mouse)
            face = visibility.nearest_face(ray_origin, ray, curved=curved_face or workplane == "TANGENT")
        if face is not None and not hits:
            _, world, normal, host, surface = face
            if workplane:
                if workplane == "TANGENT" and surface is not None:
                    if exact and (accurate := exact_surface(context, surface, world)) is not None:
                        world, normal = accurate
                    return surface[0], world, normal, "Face", None
                if host is not None or workplane in {"SPATIAL", "TANGENT"}:
                    return host, world, normal, "Face", None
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
                _, world, normal, host, surface = face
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
            return None, target, None, label, obj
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
    for obj, matrix, vertices, edges, model in candidates(context, active, exclude):
        if "VERTEX" in active:
            for vertex in vertices:
                consider(obj, matrix @ vertex, "Vertex")
        if "EDGE_MIDPOINT" in active:
            centers = midpoint_cache(model, matrix)
            for index, path in edges:
                consider(obj, edge_midpoint(centers, matrix, index, path), "Edge Midpoint", index)
    if not hits:
        return None
    visibility = SnapVisibility(context, exclude)
    for _, _, obj, world, label, index, pixel in sorted(hits, key=lambda hit: hit[:2]):
        if visibility.exposed(obj, world, pixel):
            if exact and index:
                try:
                    world = exact_edge_world(context, obj, index, world, True)
                except curves.ERRORS:
                    pass
            return world, label
    return None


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

        for obj, matrix, vertices, edges, _ in candidates(context, geometry_modes, exclude, project, mouse, reach):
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
