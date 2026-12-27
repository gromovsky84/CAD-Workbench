# SPDX-License-Identifier: GPL-3.0-or-later
"""Relax for Quad Topology: even out the lines of a finished quad mesh without changing its topology or the shape.

Every quad pulls its corners towards a square about as large as its neighbours, and after each step the vertices are
put back on the body: a vertex inside a CAD face slides over the surface, one on a CAD edge slides along that edge, and
the corners of the body stay where they are.
"""

from math import cos, radians, sqrt

from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
import numpy


STEPS = 80              # at full strength on up to a thousand vertices; larger meshes take more to even out as far
MOST_WORK = 1_500_000   # vertices moved in one run at most, so a dense mesh is relaxed less but not for minutes
CHUNK = 400             # vertices moved between two looks at the clock
PULL = 0.8              # share of the way to the squares taken in one step
SMOOTH = cos(radians(10))   # faces that meet at less than this angle count as one smooth surface
STRAIGHT = cos(radians(30))  # an edge line that turns more than this in one triangle has a corner there
SHARPEST = 0.25         # sine of the sharpest corner a quad may get, unless it had a sharper one already
FACING = 0.5            # cosine of the angle a quad may turn away from the surface


def ordered(a, b):
    return (a, b) if a < b else (b, a)


def sides(polygon):
    return zip(polygon, (*polygon[1:], polygon[0]))


def nearest_in(points, triangles):
    return BVHTree.FromPolygons(points, triangles, all_triangles=True).find_nearest


class Body:
    """The body's triangles as the surfaces and edge lines the vertices may slide on."""

    def __init__(self, mesh):
        self.points = [Vector(point) for point in mesh["vertices"]]
        self.triangles, self.owners = mesh["triangles"], mesh["face_indices"]
        self.normals = [dict(known) for known in mesh["surface_normals"]]
        self.borders = {}   # the triangle edges between two CAD faces, by the numbers of the faces
        first = {}
        for triangle, face in zip(self.triangles, self.owners):
            for a, b in sides(triangle):
                edge = ordered(a, b)
                other = first.setdefault(edge, face)
                if other != face:
                    self.borders.setdefault(ordered(face, other), []).append(edge)

    def turn(self, faces, edge):
        """The cosine of the largest angle between the two faces along a triangle edge."""
        one, two = (self.normals[face - 1] if 0 < face <= len(self.normals) else {} for face in faces)
        return min((sum(a * b for a, b in zip(one[vertex], two[vertex])) for vertex in edge
                    if vertex in one and vertex in two), default=-1.0)

    def smooth_borders(self):
        return {faces for faces, edges in self.borders.items()
                if all(self.turn(faces, edge) > SMOOTH for edge in edges)}

    def corners(self, lines):
        """The points where edge lines meet, end or turn sharply."""
        beside = {}
        for edges in lines.values():
            for a, b in edges:
                beside.setdefault(a, []).append(b)
                beside.setdefault(b, []).append(a)
        found = []
        for vertex, others in beside.items():
            if len(others) == 2:
                a, b = (self.points[other] - self.points[vertex] for other in others)
                if a.normalized().dot(b.normalized()) < -STRAIGHT:
                    continue
            found.append(self.points[vertex])
        return found


def joined(faces, borders):
    """{face: all the faces that hang together with it over `borders`}."""
    group = {face: {face} for face in faces}
    for a, b in borders:
        if a in group and b in group and group[a] is not group[b]:
            group[a] |= group[b]
            for face in group[b]:
                group[face] = group[a]
    frozen = {id(members): tuple(sorted(members)) for members in group.values()}
    return {face: frozen[id(members)] for face, members in group.items()}


def relax(mesh, answer, angle, strength, keep_smooth):
    """Generator that yields the share done and returns `answer` with relaxed vertices.

    `mesh`: the triangles the quads were laid on. `angle`: radians from which edges were followed, None for the borders
    of the CAD faces. `strength`: 0 to 1. `keep_smooth`: False lets the lines leave the borders between CAD faces that
    meet smoothly. The result also names, for the shading, the vertices off every edge line (`free`) and the CAD faces
    each polygon may now lie on (`regions`, by CAD face)."""
    body = Body(mesh)
    yield 0.0
    polygons = answer["polygons"]
    places = numpy.array(answer["vertices"], dtype=float)
    count = len(places)
    by_face = answer["polygon_faces"] is not None
    owners = answer["polygon_faces"] if by_face else [0] * len(polygons)
    if by_face:
        smooth = set() if keep_smooth else body.smooth_borders()
        regions = joined(set(body.owners), smooth)
        lines = {faces: edges for faces, edges in body.borders.items() if faces not in smooth}
    else:
        smooth, regions = set(), {0: (0,)}
        limit = cos(angle * 0.9)
        sharp = [edge for faces, edges in body.borders.items() for edge in edges if body.turn(faces, edge) < limit]
        lines = {None: sharp} if sharp else {}
    yield 0.01

    # What each vertex may slide on: an edge line, a surface, or nothing.
    of_region = {}
    for triangle, face in zip(body.triangles, body.owners):
        of_region.setdefault(regions[face] if by_face else (0,), []).append(triangle)
    surfaces = {region: nearest_in(body.points, triangles) for region, triangles in of_region.items()}
    yield 0.02
    curves = {faces: nearest_in(body.points, [(a, b, b) for a, b in edges]) for faces, edges in lines.items()}
    used, vertex_region = {}, [None] * count
    for polygon, owner in zip(polygons, owners):
        for vertex in polygon:
            vertex_region[vertex] = regions.get(owner)
        for a, b in sides(polygon):
            used.setdefault(ordered(a, b), []).append(owner)
    held = {}      # the edge lines through a vertex
    for edge, faces in used.items():
        between = ordered(*faces) if len(faces) == 2 else ()
        if len(faces) != 2 or (faces[0] != faces[1] and between not in smooth):
            for vertex in edge:
                held.setdefault(vertex, []).append(between)
    for pair in answer["sharp_edges"]:
        edge = ordered(*pair)
        faces = used.get(edge, ())
        if len(faces) == 2 and faces[0] == faces[1]:
            for vertex in edge:
                held.setdefault(vertex, []).append(None)
    edges = numpy.array(list(used))
    length = float(numpy.linalg.norm(places[edges[:, 0]] - places[edges[:, 1]], axis=1).mean())
    slides = [None] * count
    for vertex in range(count):
        if vertex not in held:
            slides[vertex] = surfaces.get(vertex_region[vertex])
        elif len(through := held[vertex]) == 2 and through[0] == through[1]:
            curve = curves.get(through[0])
            # A border the remesher let go of is not near its line: such a vertex stays.
            if curve is not None and curve(places[vertex])[3] < length * 0.25:
                slides[vertex] = curve
    if held:
        tree = KDTree(len(held))
        for vertex in held:
            tree.insert(places[vertex], vertex)
        tree.balance()
        for corner in body.corners(lines):
            _, vertex, distance = tree.find(corner)
            if distance < length * 0.5:
                slides[vertex] = None
    moving = [vertex for vertex in range(count) if slides[vertex] is not None]
    quads = numpy.array([polygon for polygon in polygons if len(polygon) == 4], dtype=int).reshape(-1, 4)
    result = {**answer, "free": {vertex for vertex in range(count) if vertex not in held},
              "regions": regions if by_face else None}
    if not moving or not len(quads):
        return result
    yield 0.03

    facing = numpy.zeros((count, 3))
    for vertex in range(count):
        if (surface := surfaces.get(vertex_region[vertex])) is not None:
            facing[vertex] = surface(places[vertex])[1]
        if vertex % CHUNK == 0:
            yield 0.04
    shares = numpy.maximum(numpy.bincount(quads.ravel(), minlength=count), 1)

    def quad_normals(points):
        normal = numpy.cross(points[:, 2] - points[:, 0], points[:, 3] - points[:, 1])
        return normal / (numpy.linalg.norm(normal, axis=1)[:, None] + 1e-30)

    def gathered(values):
        """The mean, at each vertex, of what the corners of its quads ask for."""
        return numpy.stack([numpy.bincount(quads.ravel(), values[..., axis].ravel(), count) for axis in range(3)],
                           axis=1) / shares[:, None]

    def shape(points):
        """(sine of each corner, how well each quad faces the surface)"""
        points = points[quads]
        after, before = numpy.roll(points, -1, 1) - points, numpy.roll(points, 1, 1) - points
        normal = quad_normals(points)[:, None]
        size = numpy.linalg.norm(after, axis=2) * numpy.linalg.norm(before, axis=2) + 1e-30
        return (numpy.cross(after, before) * normal).sum(2) / size, (normal * facing[quads]).sum(2).min(1)

    corners, turned = shape(places)
    sharpest, least = numpy.minimum(corners, SHARPEST) - 1e-6, numpy.minimum(turned, FACING) - 1e-6
    steps = min(STEPS * max(1.0, sqrt(count / 1000)), MOST_WORK / len(moving))
    steps = max(1, round(steps * strength))
    for step in range(steps):
        points = places[quads]
        center = points.mean(1)
        normal = quad_normals(points)
        # The square closest to the quad: the mean of its corners, each turned back to the first.
        arm = (points[:, 0] - points[:, 2] + numpy.cross(points[:, 1] - points[:, 3], normal)) / 4
        size = numpy.linalg.norm(arm, axis=1)
        around = numpy.bincount(quads.ravel(), numpy.repeat(size, 4), count) / shares
        arm *= (around[quads].mean(1) / numpy.maximum(size, 1e-30))[:, None]
        other = numpy.cross(normal, arm)
        wanted = gathered(numpy.stack((arm, other, -arm, -other), axis=1) + center[:, None])
        wanted = places + (wanted - places) * PULL
        moved = places.copy()
        for number, vertex in enumerate(moving):
            moved[vertex] = slides[vertex](wanted[vertex])[0]
            if number % CHUNK == CHUNK - 1:
                yield 0.05 + 0.9 * (step + number / len(moving)) / steps
        # A quad that would fold or turn over keeps its corners for this step.
        for _ in range(4):
            corners, turned = shape(moved)
            bad = (corners < sharpest).any(1) | (turned < least)
            if not bad.any():
                places = moved
                break
            back = numpy.unique(quads[bad])
            moved[back] = places[back]
        else:
            if (moved == places).all():
                break
            moved[numpy.unique(quads[bad])] = places[numpy.unique(quads[bad])]
            corners, turned = shape(moved)
            if ((corners < sharpest).any(1) | (turned < least)).any():
                break
            places = moved
        yield 0.05 + 0.9 * (step + 1) / steps

    # With every vertex on the surface the flat quads run below it wherever it bulges, so as in the remesher itself the
    # vertices are raised until as much of the mesh lies above the surface as below. Sharp edges stay exact.
    points = places[quads]
    center, normal = points.mean(1), quad_normals(points)
    rise = numpy.zeros(len(quads))
    region_of = [regions.get(owner) for polygon, owner in zip(polygons, owners) if len(polygon) == 4]
    for number, region in enumerate(region_of):
        if (surface := surfaces.get(region)) is not None:
            rise[number] = (numpy.array(surface(center[number])[0]) - center[number]).dot(normal[number])
        if number % CHUNK == 0:
            yield 0.96
    rise = numpy.clip(rise, -length / 4, length / 4) * (2 / 3)
    lift = gathered(numpy.repeat((normal * rise[:, None])[:, None], 4, axis=1))
    hard = {vertex for faces, segments in lines.items() if faces is None
            or not all(body.turn(faces, edge) > SMOOTH for edge in segments)
            for vertex in (v for v, through in held.items() if faces in through or None in through or () in through)}
    for vertex in moving:
        if vertex not in hard:
            places[vertex] += lift[vertex]
    result["vertices"] = [tuple(point) for point in places.tolist()]
    return result
