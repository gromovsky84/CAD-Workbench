# SPDX-License-Identifier: GPL-3.0-or-later
"""What the quad remesher is told about a CAD body besides its triangles: where the quads must be smaller for the
borders of the CAD faces to keep their shape, and which faces are too narrow for quads of their own.

Used by quad_remesh.py in the bundled Python, so it needs nothing but the standard library.
"""

from collections import defaultdict, namedtuple
from heapq import heapify, heappop, heappush
from math import acos, dist, inf, log, pi, sqrt


AROUND = 8          # quads a round border gets at least, where there is room to make them smaller
FINEST = 3.4        # how many times smaller than the largest quads those at a round border may be
LARGEST = 1.6       # the largest quads, in sizes of a mean one: what the others leave for the plain areas
GROWTH = 0.35       # by how much of the distance to a round border the quads may grow
NARROW = 0.1        # a face narrower than this share of a mean quad joins a neighbour
CORNER = pi / 5     # a border that turns more than this at a vertex has a corner there, and is not round

Sizes = namedtuple("Sizes", "vertices triangles faces density contrast")


def sides(triangle):
    a, b, c = triangle
    return (a, b), (b, c), (c, a)


def key(a, b):
    return (a, b) if a < b else (b, a)


def cross(a, b, c):
    x, y, z = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    u, v, w = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    return y * w - z * v, z * u - x * w, x * v - y * u


def surface_area(vertices, triangles):
    return sum(sqrt(sum(value * value for value in cross(*(vertices[index] for index in triangle)))) / 2
               for triangle in triangles)


def borders(triangles, faces):
    """(vertex, vertex, triangle, triangle) of the edges between two faces."""
    first, found = {}, []
    for number, triangle in enumerate(triangles):
        for a, b in sides(triangle):
            other = first.setdefault(key(a, b), number)
            if faces[other] != faces[number]:
                found.append((*key(a, b), other, number))
    return found


def join_narrow(vertices, triangles, faces, quad):
    """The face number of each triangle once the faces much narrower than a quad count as part of a neighbour. Two
    borders that close cannot both be followed, and trying spoils the quads around them."""
    normals, areas = [], defaultdict(float)
    for triangle, face in zip(triangles, faces):
        normal = cross(*(vertices[index] for index in triangle))
        length = sqrt(sum(value * value for value in normal))
        areas[face] += length / 2
        normals.append([value / length for value in normal] if length else (0.0, 0.0, 0.0))
    shared = defaultdict(lambda: defaultdict(float))    # face -> neighbour -> length of the border, and how alike
    leaning = defaultdict(float)                        # the two lie along it
    for a, b, one, two in borders(triangles, faces):
        length = dist(vertices[a], vertices[b])
        alike = length * sum(x * y for x, y in zip(normals[one], normals[two]))
        for face, other in ((faces[one], faces[two]), (faces[two], faces[one])):
            shared[face][other] += length
            leaning[face, other] += alike
    joined = {}
    for face, others in shared.items():
        if 2 * areas[face] < NARROW * quad * sum(others.values()):
            joined[face] = max(others, key=lambda other: others[other] * 1.2 + leaning[face, other])
    if not joined:
        return faces

    def end(face):
        seen = set()
        while face in joined and face not in seen:
            seen.add(face)
            face = joined[face]
        return face

    ends = {face: end(face) for face in joined}
    return [ends.get(face, face) for face in faces]


def divide(vertices, triangles, faces, size, largest, longest):
    """The same surface with no edge longer than `longest` where the quads are smaller than `largest`, so that their
    size can change inside a large flat face."""
    vertices, size, lengths = list(vertices), list(size), {}

    def length(a, b):
        side = key(a, b)
        if side not in lengths:
            lengths[side] = dist(vertices[a], vertices[b])
        return lengths[side]

    pieces = list(zip(triangles, faces))
    while True:
        # Each triangle asks to halve its longest edge; its neighbour across that edge is cut with it.
        middle = {}
        for triangle, _ in pieces:
            a, b = max(sides(triangle), key=lambda side: length(*side))
            smaller = min(size[a], size[b])
            if length(a, b) > longest and smaller < largest and key(a, b) not in middle:
                middle[key(a, b)] = len(vertices)
                size.append(min(largest, smaller + GROWTH * length(a, b) / 2))
                vertices.append(tuple((x + y) / 2 for x, y in zip(vertices[a], vertices[b])))
        if not middle:
            break
        following = []
        for (a, b, c), face in pieces:
            cuts = [middle.get(key(*side)) for side in ((a, b), (b, c), (c, a))]
            count = 3 - cuts.count(None)
            if count == 0:
                following.append(((a, b, c), face))
                continue
            while cuts[0] is None or (count == 2 and cuts[1] is None):
                a, b, c = b, c, a
                cuts = cuts[1:] + cuts[:1]
            ab, bc, ca = cuts
            if count == 1:
                parts = (a, ab, c), (ab, b, c)
            elif count == 2:
                parts = (ab, b, bc), (a, ab, c), (ab, bc, c)
            else:
                parts = (a, ab, ca), (ab, b, bc), (bc, c, ca), (ab, bc, ca)
            following.extend((part, face) for part in parts)
        pieces = following
    return vertices, [triangle for triangle, _ in pieces], [face for _, face in pieces], size


def round_sizes(vertices, triangles, faces):
    """vertex -> the quad size that gives the round border through it AROUND quads a turn."""
    along = defaultdict(list)
    for a, b, one, two in borders(triangles, faces):
        between = key(faces[one], faces[two])
        along[a, between].append(b)
        along[b, between].append(a)
    sizes = {}
    for (vertex, _), others in along.items():
        if len(others) != 2:
            continue
        here, (one, two) = vertices[vertex], (vertices[other] for other in others)
        before, after = dist(here, one), dist(here, two)
        if not before or not after:
            continue
        cosine = sum((x - m) * (y - m) for x, y, m in zip(one, two, here)) / (before * after)
        turn = pi - acos(max(-1.0, min(1.0, cosine)))
        if 1e-3 < turn < CORNER:
            sizes[vertex] = min(sizes.get(vertex, inf), pi * (before + after) / turn / AROUND)
    return sizes


def grow(vertices, triangles, size, largest):
    """Quads that grow evenly over the surface from the vertices where `size` is smaller than `largest`."""
    near = [set() for _ in vertices]
    for triangle in triangles:
        for a, b in sides(triangle):
            near[a].add(b)
            near[b].add(a)
    size = list(size)
    waiting = [(value, vertex) for vertex, value in enumerate(size) if value < largest]
    heapify(waiting)
    while waiting:
        value, vertex = heappop(waiting)
        if value > size[vertex]:
            continue
        here = vertices[vertex]
        for other in near[vertex]:
            grown = value + GROWTH * dist(here, vertices[other])
            if grown < size[other]:
                size[other] = grown
                heappush(waiting, (grown, other))
    return size


def sizes(vertices, triangles, faces, quads, adaptivity):
    """The body for about `quads` quads: its triangles, divided where the size changes, and how much smaller the quads
    should be at each vertex. `density` is 0 to 1; an edge is contrast ** (-density / 2) of the largest."""
    quad = sqrt(surface_area(vertices, triangles) / quads)
    faces = join_narrow(vertices, triangles, faces, quad)
    finest = FINEST ** min(1.0, 2 * adaptivity)     # with Adaptive Size at 0 the quads stay even
    largest = LARGEST * quad
    size = [largest] * len(vertices)
    for vertex, wanted in round_sizes(vertices, triangles, faces).items():
        size[vertex] = min(largest, max(wanted, largest / finest))
    smallest = min(size)
    if smallest > largest / 1.05:
        return Sizes(vertices, triangles, faces, None, 1.0)
    size = grow(vertices, triangles, size, largest)
    vertices, triangles, faces, size = divide(vertices, triangles, faces, size, largest, quad)
    size = grow(vertices, triangles, size, largest)
    full = log(largest / smallest)
    return Sizes(vertices, triangles, faces, [log(largest / value) / full for value in size], (largest / smallest) ** 2)
