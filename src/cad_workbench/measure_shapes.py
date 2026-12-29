# SPDX-License-Identifier: GPL-3.0-or-later
"""Exact sizes, distances and angles for the Measure tool.

Runs inside the CAD engine's Python (OCP, no numpy). Everything is taken from the B-rep, never from the viewport mesh.
One element gives its own sizes, two give the distance and the angle between them. Lengths are in millimetres."""

import math

from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepGProp import BRepGProp
from OCP.Bnd import Bnd_Box
from OCP.GCPnts import GCPnts_AbscissaPoint
from OCP.GProp import GProp_GProps
from OCP.GeomAbs import (GeomAbs_Circle, GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Line, GeomAbs_Plane, GeomAbs_Sphere,
                         GeomAbs_Torus)
from OCP.GeomAdaptor import GeomAdaptor_Surface
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED, TopAbs_SOLID, TopAbs_VERTEX
from OCP.gp import gp_Pnt, gp_Vec

PARALLEL = math.radians(0.001)   # directions closer than this are parallel; object matrices are only float32
SAMPLES = 24                     # points that tell a straight line or a circle stored as a spline
ROUNDNESS = 1e-3                 # how far off a circle, as a part of the arc's height
FAR_SHARE = 1e-6                 # float32 error of a placement, as a part of the coordinates


def sub(a, b):
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def add(a, b, factor=1.0):
    return a[0] + b[0] * factor, a[1] + b[1] * factor, a[2] + b[2] * factor


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


def size(a):
    return math.sqrt(dot(a, a))


def unit(a):
    length = size(a)
    return (a[0] / length, a[1] / length, a[2] / length) if length > 1e-12 else (0.0, 0.0, 0.0)


def xyz(point):
    return point.X(), point.Y(), point.Z()


def turn_between(a, b):
    """The angle between two directions, 0 to 180 degrees in radians; exact near 0 and 180 as well."""
    return math.atan2(size(cross(a, b)), dot(a, b))


def closeness(*points):
    """How near two points must be to count as one."""
    return 1e-4 + FAR_SHARE * max(abs(value) for point in points for value in point)


class Element:
    """One picked thing. `core` is what its position is measured from: ("point", p), ("line", p, direction) or
    ("plane", p, normal). `heading` is what an angle is measured from: ("line", direction) or
    ("plane", normal, whether the normal points out of the body)."""

    def __init__(self, kind, shape):
        self.kind, self.shape = kind, shape
        self.core = self.heading = None
        self.round = False      # its core is a center or an axis, not a part of it
        self.ends = ()
        self.rows, self.lines = [], []
        self.box = None


def circle_through(points):
    """(center, axis, radius) of the circle through sampled points of a curve, or None."""
    first, last = points[0], points[-1]
    closed = size(sub(first, last)) < 1e-6 * max(1.0, size(sub(points[len(points) // 2], first)))
    a, b, c = (points[0], points[len(points) // 3], points[2 * len(points) // 3]) if closed else (
        first, points[len(points) // 2], last)
    u, v = sub(b, a), sub(c, a)
    normal = cross(u, v)
    area = dot(normal, normal)
    if area < 1e-18 * max(dot(u, u), dot(v, v), 1e-12) ** 2 or area == 0:
        return None
    offset = add(tuple(x * dot(v, v) for x in cross(normal, u)), tuple(x * dot(u, u) for x in cross(v, normal)))
    center = add(a, offset, 1 / (2 * area))
    radius, axis = size(sub(a, center)), unit(normal)
    height = 2 * radius if closed else size(sub(points[len(points) // 2],
                                                tuple((x + y) / 2 for x, y in zip(first, last))))
    allowed = max(1e-6, ROUNDNESS * height)
    if any(abs(size(sub(point, center)) - radius) > allowed or abs(dot(sub(point, center), axis)) > allowed
           for point in points):
        return None
    return center, axis, radius


def measure_edge(edge):
    item = Element("EDGE", edge)
    if BRep_Tool.Degenerated_s(edge):
        raise ValueError("This edge has no length.")
    curve = BRepAdaptor_Curve(edge)
    first, last = curve.FirstParameter(), curve.LastParameter()
    length = GCPnts_AbscissaPoint.Length_s(curve)
    points = [xyz(curve.Value(first + (last - first) * step / SAMPLES)) for step in range(SAMPLES + 1)]
    middle = xyz(curve.Value(GCPnts_AbscissaPoint(curve, length / 2, first).Parameter()))
    start, end = points[0], points[-1]
    item.ends = (start, end)
    chord = size(sub(end, start))
    circle = None
    if curve.GetType() == GeomAbs_Line or chord > 0 and length - chord <= 1e-7 * length and all(
            size(cross(sub(point, start), sub(end, start))) <= 1e-6 * chord * chord for point in points):
        direction = unit(sub(end, start))
        item.core, item.heading = ("line", tuple((a + b) / 2 for a, b in zip(start, end)), direction), ("line", direction)
        item.lines.append({"kind": "length", "value": length, "a": start, "b": end})
    elif curve.GetType() == GeomAbs_Circle:
        found = curve.Circle()
        circle = xyz(found.Location()), xyz(found.Axis().Direction()), found.Radius()
    else:
        circle = circle_through(points)
    if circle is not None:
        center, axis, radius = circle
        item.core, item.heading, item.round = ("point", center), ("plane", axis, False), True
        item.rows += [("Radius", radius, "mm"), ("Diameter", 2 * radius, "mm")]
        item.lines.append({"kind": "radius", "value": radius, "a": center, "b": middle})
        if chord > 1e-6 * radius:
            item.rows.append(("Arc Angle", math.degrees(length / radius), "deg"))
    elif item.core is None:
        item.lines.append({"kind": "length", "value": length, "a": middle, "b": middle})
    item.rows.insert(0, ("Length", length, "mm"))
    return item


def measure_face(face, analytic_surface):
    item = Element("FACE", face)
    properties = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, properties, 1e-6)
    center = xyz(properties.CentreOfMass())
    item.rows.append(("Area", abs(properties.Mass()), "mm2"))
    surface = GeomAdaptor_Surface(analytic_surface(face))
    kind = surface.GetType()

    def middle():
        """A point of the face near its middle."""
        near = BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(gp_Pnt(*center)).Vertex(), face)
        return xyz(near.PointOnShape2(1)) if near.IsDone() and near.NbSolution() else center

    if kind == GeomAbs_Plane:
        own = BRepAdaptor_Surface(face)
        u0, u1, v0, v1 = (own.FirstUParameter(), own.LastUParameter(), own.FirstVParameter(), own.LastVParameter())
        point, along, across = gp_Pnt(), gp_Vec(), gp_Vec()
        own.D1((u0 + u1) / 2, (v0 + v1) / 2, point, along, across)
        normal = unit(cross(xyz(along), xyz(across)))
        if normal == (0.0, 0.0, 0.0):
            normal = xyz(surface.Plane().Axis().Direction())
        if face.Orientation() == TopAbs_REVERSED:
            normal = tuple(-value for value in normal)
        item.core, item.heading = ("plane", center, normal), ("plane", normal, True)
    elif kind in {GeomAbs_Cylinder, GeomAbs_Cone}:
        shape = surface.Cylinder() if kind == GeomAbs_Cylinder else surface.Cone()
        origin, direction = xyz(shape.Axis().Location()), xyz(shape.Axis().Direction())
        axis_point = add(origin, direction, dot(sub(center, origin), direction))
        item.core, item.heading, item.round = ("line", axis_point, direction), ("line", direction), True
        if kind == GeomAbs_Cylinder:
            radius = shape.Radius()
            item.rows += [("Radius", radius, "mm"), ("Diameter", 2 * radius, "mm")]
            rim = middle()
            foot = add(origin, direction, dot(sub(rim, origin), direction))
            item.lines.append({"kind": "radius", "value": radius, "a": foot, "b": rim})
        else:
            item.rows.append(("Cone Angle", 2 * math.degrees(abs(shape.SemiAngle())), "deg"))
    elif kind == GeomAbs_Sphere:
        ball = surface.Sphere()
        item.core, item.round = ("point", xyz(ball.Location())), True
        item.rows += [("Radius", ball.Radius(), "mm"), ("Diameter", 2 * ball.Radius(), "mm")]
        item.lines.append({"kind": "radius", "value": ball.Radius(), "a": xyz(ball.Location()), "b": middle()})
    elif kind == GeomAbs_Torus:
        ring = surface.Torus()
        rim, origin, direction = middle(), xyz(ring.Location()), xyz(ring.Axis().Direction())
        flat = sub(rim, origin)
        tube = add(origin, unit(add(flat, direction, -dot(flat, direction))), ring.MajorRadius())
        item.rows += [("Radius", ring.MinorRadius(), "mm"), ("Ring Radius", ring.MajorRadius(), "mm")]
        item.lines.append({"kind": "radius", "value": ring.MinorRadius(), "a": tube, "b": rim})
        item.heading = ("line", direction)
    return item


def measure_point(position):
    position = tuple(position)
    item = Element("POINT", BRepBuilderAPI_MakeVertex(gp_Pnt(*position)).Vertex())
    item.core, item.ends = ("point", position), (position,)
    item.rows += [(axis, value, "mm") for axis, value in zip("XYZ", position)]
    return item


def bounds_of(shape, subshapes, cast):
    """Opposite corners of the exact bounds, or None.

    Exact bounds of a whole body with hundreds of faces take seconds, so only the faces whose rough box (never too
    small) sticks out of what is known already are looked at closely."""
    known = [xyz(BRep_Tool.Pnt_s(cast("Vertex")(vertex))) for vertex in subshapes(shape, TopAbs_VERTEX)]
    parts = []
    for part in subshapes(shape, TopAbs_FACE) or subshapes(shape, TopAbs_EDGE):
        rough = Bnd_Box()
        BRepBndLib.Add_s(part, rough, False)
        if not rough.IsVoid():
            parts.append((xyz(rough.CornerMin()), xyz(rough.CornerMax()), part))

    def sticks_out(part):
        return max(max(low - rough_low, rough_high - high) for low, high, rough_low, rough_high in
                   zip(map(min, zip(*known)), map(max, zip(*known)), part[0], part[1])) if known else math.inf

    while parts:
        farthest = max(parts, key=sticks_out)
        if sticks_out(farthest) <= 1e-5:
            break
        parts.remove(farthest)
        exact = Bnd_Box()
        BRepBndLib.AddOptimal_s(farthest[2], exact, False, False)
        if not exact.IsVoid():
            known = [tuple(map(min, zip(*known, xyz(exact.CornerMin())))), tuple(map(max, zip(*known, xyz(exact.CornerMax()))))]
    return (tuple(map(min, zip(*known))), tuple(map(max, zip(*known)))) if known else None


def measure_body(shape, placed, matrix, subshapes, cast):
    """`shape` lies in the body's own space, `placed` in the world. The size is taken along the body's own axes, so a
    turned box keeps its length, width and height."""
    item = Element("BODY", placed)
    corners = bounds_of(shape, subshapes, cast)
    if corners is not None:
        item.box = corners
        for axis, low, high, column in zip("XYZ", *corners, zip(*matrix)):
            extent = (high - low) * size(column)
            if extent > 1e-6:
                item.rows.append((f"Size {axis}", extent, "mm"))
    properties = GProp_GProps()
    if subshapes(shape, TopAbs_FACE):
        BRepGProp.SurfaceProperties_s(placed, properties, 1e-5)
        area = abs(properties.Mass())
        if subshapes(shape, TopAbs_SOLID):
            BRepGProp.VolumeProperties_s(placed, properties, 1e-5, True)
            item.rows.append(("Volume", abs(properties.Mass()), "mm3"))
        item.rows.append(("Surface Area", area, "mm2"))
    else:
        parts = [measure_edge(cast("Edge")(edge)) for edge in subshapes(placed, TopAbs_EDGE)
                 if not BRep_Tool.Degenerated_s(cast("Edge")(edge))]
        if len(parts) == 1:   # a lone circle, arc or line measures as that edge
            only = parts[0]
            only.shape = placed
            only.rows += item.rows if only.core is None else []
            return only
        item.rows.insert(0, ("Length", sum(part.rows[0][1] for part in parts), "mm"))
    return item


def nearest(first, second):
    """(distance, point on the first, point on the second)."""
    search = BRepExtrema_DistShapeShape(first.shape, second.shape)
    if not search.IsDone() or not search.NbSolution():
        raise ValueError("The distance between these two could not be found.")
    distance = search.Value()
    if search.InnerSolution():
        return 0.0, None, None   # one lies inside the other
    pairs = [(xyz(search.PointOnShape1(number)), xyz(search.PointOnShape2(number)))
             for number in range(1, min(search.NbSolution(), 64) + 1)]
    if len(pairs) > 1:
        # Two parallel faces are equally near all over: measured in the middle, not at some corner.
        middle = tuple(tuple(sum(pair[side][axis] for pair in pairs) / len(pairs) for axis in range(3)) for side in (0, 1))
        if abs(size(sub(*middle)) - distance) < 1e-6 and all(
                BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(gp_Pnt(*point)).Vertex(), item.shape).Value() < 1e-6
                for point, item in zip(middle, (first, second))):
            return distance, *middle
    return distance, *pairs[0]


def core_distance(first, second):
    """The distance between two cores, endless lines and planes included, as (value, point, point); None where it has
    no meaning (planes that cross)."""
    if first is None or second is None:
        return None
    order = {"point": 0, "line": 1, "plane": 2}
    if order[first[0]] > order[second[0]]:
        found = core_distance(second, first)
        return None if found is None else (found[0], found[2], found[1])
    p, q = first[1], second[1]
    if second[0] == "point":
        foot, other = p, q
    elif first[0] == "point" or second[0] == "line" and size(cross(first[2], second[2])) < PARALLEL:
        way = second[2]
        along = dot(sub(p, q), way)
        foot, other = p, add(q, way, along) if second[0] == "line" else add(p, way, -along)
    elif second[0] == "line":   # crossing or skew lines: their common perpendicular
        a, b, gap = first[2], second[2], sub(q, p)
        normal = cross(a, b)
        scale = dot(normal, normal)
        foot = add(p, a, dot(cross(gap, b), normal) / scale)
        other = add(q, b, dot(cross(gap, a), normal) / scale)
    else:
        slope = abs(dot(first[2], second[2])) if first[0] == "line" else size(cross(first[2], second[2]))
        if slope >= PARALLEL:
            return None
        foot, other = p, add(p, second[2], -dot(sub(p, q), second[2]))
    return size(sub(foot, other)), foot, other


def angle_between(first, second, shared):
    """(degrees, arc or None). `shared` is the edge two faces of one body have in common, in the world."""
    a, b = first.heading, second.heading
    if a is None or b is None:
        return None
    if a[0] == b[0] == "line":
        for near, far in (first.ends, first.ends[::-1]) if len(first.ends) == 2 else ():
            for start, end in (second.ends, second.ends[::-1]) if len(second.ends) == 2 else ():
                if size(sub(near, start)) <= closeness(near, start):
                    turn = turn_between(sub(far, near), sub(end, start))
                    return math.degrees(turn), {"apex": near, "a": far, "b": end}
    turn = turn_between(a[1], b[1])
    if a[0] != b[0]:
        return math.degrees(abs(math.pi / 2 - turn)), None
    if min(turn, math.pi - turn) < PARALLEL:
        return 0.0, None
    if a[0] == "line" or not (a[2] and b[2]):
        return math.degrees(min(turn, math.pi - turn)), None
    # Two flat faces: the angle between the faces themselves, not between their normals.
    arc = None
    if shared is not None and shared.core is not None and shared.core[0] == "line":
        apex, along = shared.core[1:]
        legs = []
        for item in (first, second):
            leg = unit(cross(item.heading[1], along))
            reach = dot(sub(item.core[1], apex), leg)
            legs.append(add(apex, leg, reach if abs(reach) > 1e-6 else 1.0))
        arc = {"apex": apex, "a": legs[0], "b": legs[1]}
        return math.degrees(turn_between(sub(legs[0], apex), sub(legs[1], apex))), arc
    return math.degrees(math.pi - turn), arc


def totals(items):
    """Lengths, areas and volumes of more than two elements, added up."""
    sums = {}
    for item in items:
        for label, value, unit in item.rows:
            if label in {"Length", "Area", "Surface Area", "Volume"}:
                sums.setdefault(label, [0.0, unit])[0] += value
    return [("Selected", len(items), ""), *((f"Total {label}", value, unit) for label, (value, unit) in sums.items())]


def measure(request, make_shape, transform_shape, subshapes, cast, analytic_surface):
    """{"rows": [(label, value, unit)], "lines": [{"kind", "value", "a", "b"}], "arc", "box"}; `box` is in the space of
    a lone body, everything else in the world."""
    shapes, items, owners = {}, [], []
    for pick in request["items"]:
        if pick["kind"] == "POINT" and "point" in pick:
            items.append(measure_point(pick["point"]))
            owners.append(None)
            continue
        key = pick.get("brep") or repr(pick["profile"])
        shape = shapes.get(key)
        if shape is None:
            shape = shapes[key] = make_shape(pick)
        matrix = pick["matrix"]
        if pick["kind"] == "BODY":
            placed = transform_shape(shape, matrix)
            # The distance to a body needs only its shape.
            items.append(Element("BODY", placed) if len(request["items"]) == 2 and subshapes(shape, TopAbs_FACE)
                         else measure_body(shape, placed, matrix, subshapes, cast))
            owners.append(None)
            continue
        kind = {"POINT": TopAbs_VERTEX, "EDGE": TopAbs_EDGE, "FACE": TopAbs_FACE}[pick["kind"]]
        parts = subshapes(shape, kind)
        if not 1 <= pick["index"] <= len(parts):
            raise ValueError("The measured geometry is no longer there.")
        part = parts[pick["index"] - 1]
        placed = subshapes(transform_shape(part, matrix), kind)[0]
        owners.append((key, matrix, part))
        if pick["kind"] == "POINT":
            items.append(measure_point(xyz(BRep_Tool.Pnt_s(cast("Vertex")(placed)))))
        elif pick["kind"] == "EDGE":
            items.append(measure_edge(cast("Edge")(placed)))
        else:
            items.append(measure_face(cast("Face")(placed), analytic_surface))
    if len(items) == 1:
        item = items[0]
        return {"rows": item.rows, "lines": item.lines, "arc": None, "box": item.box}
    if len(items) > 2:
        return {"rows": totals(items), "lines": [], "arc": None, "box": None}
    first, second = items
    shared = None
    if first.kind == second.kind == "FACE" and owners[0][:2] == owners[1][:2]:
        others = subshapes(owners[1][2], TopAbs_EDGE)
        for edge in subshapes(owners[0][2], TopAbs_EDGE):
            if any(edge.IsSame(other) for other in others) and not BRep_Tool.Degenerated_s(cast("Edge")(edge)):
                shared = measure_edge(cast("Edge")(subshapes(transform_shape(edge, owners[0][1]), TopAbs_EDGE)[0]))
                break
    distance, a, b = nearest(first, second)
    rows, lines = [("Distance", distance, "mm")], []
    if a is not None and distance > 1e-6:
        lines.append({"kind": "distance", "value": distance, "a": a, "b": b})
    core = core_distance(first.core, second.core)
    centers = first.round or second.round
    main = lines[0] if lines else None
    if core is not None and core[0] > 1e-6 and abs(core[0] - distance) > 1e-6 and (
            centers or {first.core[0], second.core[0]} != {"line"} or turn_parallel(first.core, second.core)):
        label = "Center Distance" if centers else "Perpendicular"
        line = {"kind": "center" if centers else "perpendicular", "value": core[0], "a": core[1], "b": core[2]}
        lines.append(line)
        if centers:
            rows.insert(0, (label, core[0], "mm"))
            main = line
        else:
            rows.append((label, core[0], "mm"))
    if main is not None:
        steps = [abs(value) for value in sub(main["b"], main["a"])]
        if sum(step > 5e-4 for step in steps) > 1:
            rows[1:1] = [(f"Along {axis}", step, "mm") for axis, step in zip("XYZ", steps)]
    angle = angle_between(first, second, shared)
    if angle is not None:
        rows.append(("Angle", angle[0], "deg"))
    return {"rows": rows, "lines": lines, "arc": None if angle is None else angle[1], "box": None}


def turn_parallel(first, second):
    return size(cross(first[2], second[2])) < PARALLEL
