# SPDX-License-Identifier: GPL-3.0-or-later
"""Symmetry for Quad Topology. The remesher keeps the quads on the positive side of a plane through the middle of the
body and mirrors them; here the body is checked first, and the mirrored quads get the CAD faces they really lie on.
"""

from collections import Counter

from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree


TOLERANCE = 0.002   # how far the two sides may differ, as a share of the body's size; their triangles always do a bit
CHUNK = 400
AXES = {"x": 0, "y": 1, "z": 2}


def middle(points, axis):
    values = [point[axis] for point in points]
    return (min(values) + max(values)) / 2


def mirrored(point, axis, center):
    point = Vector(point)
    point[axis] = 2 * center - point[axis]
    return point


def check(mesh, name):
    """Raise ValueError unless the body is the same on both sides: the remesher would replace one side by the other's
    image, and what differs would be lost."""
    axis = AXES[name]
    points, triangles = [Vector(point) for point in mesh["vertices"]], mesh["triangles"]
    center = middle(points, axis)
    tree = BVHTree.FromPolygons(points, triangles, all_triangles=True)
    size = Vector([max(values) - min(values) for values in zip(*points)]).length
    # The middles too: a hole's corners on one side can fall on a flat face of the other.
    middles = (sum((points[index] for index in triangle), Vector((0, 0, 0))) / 3 for triangle in triangles)
    farthest = max(tree.find_nearest(mirrored(point, axis, center))[3] for point in (*points, *middles))
    if farthest > size * TOLERANCE:
        raise ValueError(f"The body is not symmetric across {name.upper()}: its sides differ by {farthest:.4g} mm.")


def regroup(mesh, answer, name):
    """Generator that corrects answer["polygon_faces"] of the mirrored side: the remesher gives an image the CAD face
    of its original."""
    if answer["polygon_faces"] is None:
        return
    axis = AXES[name]
    center = middle(mesh["vertices"], axis)
    tree = BVHTree.FromPolygons([Vector(point) for point in mesh["vertices"]], mesh["triangles"], all_triangles=True)
    vertices = [Vector(point) for point in answer["vertices"]]
    found, votes = {}, {}
    for number, (polygon, face) in enumerate(zip(answer["polygons"], answer["polygon_faces"])):
        place = sum((vertices[vertex] for vertex in polygon), Vector((0, 0, 0))) / len(polygon)
        if place[axis] < center:
            found[number] = mesh["face_indices"][tree.find_nearest(place)[2]]
            votes.setdefault(face, Counter())[found[number]] += 1
        if number % CHUNK == 0:
            yield
    faces = list(answer["polygon_faces"])
    for number, nearest in found.items():
        # Beside an edge the nearest face can be the wrong one, so a face whose image is nearly all on one face goes
        # there as a whole.
        most, count = votes[faces[number]].most_common(1)[0]
        faces[number] = most if count >= 0.8 * votes[faces[number]].total() else nearest
    answer["polygon_faces"] = faces


def twins(answer, name, center):
    """The image of each vertex of a mirrored mesh, by number (itself for one on the plane)."""
    axis = AXES[name]
    tree = KDTree(len(answer["vertices"]))
    for number, point in enumerate(answer["vertices"]):
        tree.insert(point, number)
    tree.balance()
    return [tree.find(mirrored(point, axis, center))[1] for point in answer["vertices"]]


def restore(vertices, pairs, name, center):
    """Make relaxed vertices each other's exact image again."""
    axis = AXES[name]
    result = []
    for point, twin in zip(vertices, pairs):
        result.append(tuple((Vector(point) + mirrored(vertices[twin], axis, center)) / 2))
    return result
