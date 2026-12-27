# SPDX-License-Identifier: GPL-3.0-or-later
"""The mesh of Create Mesh Copy laid in rows along the CAD faces: CAD Rows, and the quads and n-gons of Custom.

Loaded by engine.py. Every CAD edge is divided once and both of its faces use the same points, so the mesh is closed. A
face with four sides becomes a grid of quads whose opposite sides have equal numbers of segments, a cut ball gets rows
from the cut to a square patch opposite it, a whole ball six such patches, and a flat face becomes one polygon, or a
few where it has holes. Any other face gets the cells of a lattice along its surface, with triangles only where these
meet a slanted or round border. Single faces and edges can be given their own numbers of segments (`asked`).
"""

from collections import Counter
from math import acos, atan2, ceil, cos, log2, pi, sin, sqrt, tan
from random import Random

from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d, BRepAdaptor_Surface
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
from OCP.ElSLib import ElSLib
from OCP.GCPnts import GCPnts_AbscissaPoint
from OCP.Geom import Geom_Plane
from OCP.GeomAdaptor import GeomAdaptor_Surface
from OCP.GeomAbs import (
    GeomAbs_Circle, GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Ellipse, GeomAbs_Line, GeomAbs_Plane, GeomAbs_Sphere,
    GeomAbs_Torus,
)
from OCP.GeomLib import GeomLib_IsPlanarSurface
from OCP.ShapeAnalysis import ShapeAnalysis_Surface
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FORWARD, TopAbs_REVERSED, TopAbs_VERTEX, TopAbs_WIRE
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.gp import gp_Ax3, gp_Dir, gp_Pln, gp_Pnt, gp_Pnt2d, gp_Vec


CORNER = pi / 7          # sides of a face meet at least at this angle; flatter joints continue a side
STEEP = 0.3              # on a cut end of a cylinder: weight of the length along the cut against the angle around
LEAN = 0.1               # cosine between a triangle and the surface at its corners, below which it shades wrong
NARROW = 0.45            # lines of a lattice are not closer than this share of its step
MOST_TAPER = 1.6         # a flat face whose opposite sides differ by more gets no grid
MOST_OVAL = 1.5          # nor a long round one the rows of a disc
CLEAR = 0.4              # nor its points to the border of the face
SAG = 0.001              # at 32 segments a turn: distance of the mesh from the body as a share of the body's size
MOST_SEGMENTS = 4096     # on one CAD edge
MOST_POLYGONS = 1_500_000
MANY_HOLES = 12          # a flat face with more is divided along triangles instead of straight cuts
ROUND = (GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Sphere, GeomAbs_Torus)
NO_ROWS = "Rows cannot be laid on this body. Use Custom or Quad Topology."
NOT_CLOSED = "These segments do not give a closed mesh. Choose more of them or reset the face."


def add(a, b):
    return a[0] + b[0], a[1] + b[1], a[2] + b[2]


def sub(a, b):
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def mul(a, k):
    return a[0] * k, a[1] * k, a[2] * k


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


def length(a):
    return sqrt(dot(a, a))


def unit(a):
    return mul(a, 1 / (length(a) or 1))


def angle_between(a, b):
    return acos(max(-1.0, min(1.0, dot(a, b))))


def xyz(p):
    return p.X(), p.Y(), p.Z()


def pairs(loop):
    return zip(loop, (*loop[1:], loop[0]))


class Side:
    """A CAD edge as one face runs along it: `number` 0 is an edge shrunk to a pole."""

    def __init__(self, number, forward, trace):
        self.number, self.forward, self.trace = number, forward, trace
        ends = [self.at(trace.FirstParameter()), self.at(trace.LastParameter())]
        self.start, self.end = ends if forward else ends[::-1]

    def at(self, parameter):
        point = self.trace.Value(parameter)
        return point.X(), point.Y()


class FlatTrace:
    """A CAD edge in the coordinates of a plane it lies on."""

    def __init__(self, edge, plane):
        self.curve, self.plane = BRepAdaptor_Curve(edge), plane
        self.FirstParameter, self.LastParameter = self.curve.FirstParameter, self.curve.LastParameter

    def Value(self, parameter):
        return gp_Pnt2d(*ElSLib.Parameters_s(self.plane, self.curve.Value(parameter)))


class Edge:
    def __init__(self, shape, ends):
        self.curve = curve = BRepAdaptor_Curve(shape)
        self.ends = ends
        self.first, self.last = curve.FirstParameter(), curve.LastParameter()
        self.kind = curve.GetType()
        self.straight = self.kind == GeomAbs_Line
        self.simple = self.kind in (GeomAbs_Line, GeomAbs_Circle, GeomAbs_Ellipse)
        self.length = GCPnts_AbscissaPoint.Length_s(curve, 1e-4)
        self.turn, self.count, self.parameters, self.nodes = 0.0, 1, [], []
        if self.kind == GeomAbs_Circle:
            self.turn = self.last - self.first
        elif not self.straight:
            ways = [self.way(self.first + (self.last - self.first) * i / 64) for i in range(65)]
            self.turn = sum(angle_between(a, b) for a, b in zip(ways, ways[1:]))

    def way(self, parameter):
        point, along = gp_Pnt(), gp_Vec()
        self.curve.D1(parameter, point, along)
        return unit(xyz(along))

    def divide(self):
        n = self.count
        if n == 1 or self.simple:
            self.parameters = [self.first + (self.last - self.first) * i / n for i in range(n + 1)]
        else:
            inner = [GCPnts_AbscissaPoint(self.curve, self.length * i / n, self.first).Parameter() for i in range(1, n)]
            self.parameters = [self.first, *inner, self.last]


class Limits:
    """How far a mesh may stand off the body, in mm and radians: `tolerance` and `angle` along the CAD edges,
    `face_tolerance` and `face_angle` inside the faces. `min_width`, `max_width`: of the polygons, 0 for no limit.
    `convex`: flat faces are divided into convex polygons."""

    def __init__(self, tolerance, angle, face_tolerance, face_angle, min_width=0, max_width=0, convex=False):
        self.tolerance, self.angle = tolerance, angle
        self.face_tolerance, self.face_angle = face_tolerance, face_angle
        self.min_width, self.max_width, self.convex = min_width, max_width, convex

    def segments(self, edge):
        """How many segments a CAD edge needs."""
        count = 1
        if edge.turn > 1e-3:
            count = max(ceil(edge.turn / self.angle - 1e-2),
                        ceil(sqrt(edge.length * edge.turn / (8 * self.tolerance)) - 1e-2))
            if self.min_width:
                count = min(count, max(1, int(edge.length / self.min_width)))
        if edge.ends[0] == edge.ends[1]:
            count = max(count, 6)
        if self.max_width:
            count = max(count, ceil(edge.length / self.max_width - 1e-6))
        return count

    def step(self, bend):
        """The widest polygon, in mm, where a face bends by `bend` radians a mm."""
        step = max(min(sqrt(8 * self.face_tolerance / bend), self.face_angle / bend), self.min_width)
        return min(step, self.max_width) if self.max_width else step


class Rows:
    def __init__(self, shape, tools, join, *, turn=32, rows=3, max_length=0, limits=None, quads=False,
                 asked=(), sync=True):
        """`turn`: segments around a full circle; `rows`: the least number on a quarter turn, as across a fillet;
        `max_length`: of the segments of CAD edges, in mm. `limits`: Limits in place of `turn` and `rows`. `quads`:
        flat faces are divided into quads as well. `tools`: engine.py's shape_faces, shape_index and shape_cast.
        `join(vertices, triangles, flat)`: polygons from triangles. `asked`: ("FACE", face, u, v), the segments of a
        four-sided face along its first and second side, or the rows of another curved face across its two
        directions, 0 for as many as fit, and ("EDGE", edges, count), of a CAD edge or several in a line together;
        of two that disagree the later one holds. `sync`: a number is carried on through the whole strip of
        four-sided faces; else the faces beside it take up the difference with triangles."""
        self.limits, self.quads = limits, quads
        self.asked, self.sync, self.pinned = list(asked), sync, {}
        self.asked_faces = {item[1] for item in self.asked if item[0] == "FACE"}
        self.four = {}       # by CAD face: its four sides, also where it is not laid as a grid
        if limits:
            turn = max(4, ceil(2 * pi / limits.face_angle - 1e-6))
        self.turn, self.join, self.cast = turn, join, tools.shape_cast
        self.faces = list(tools.shape_faces(shape))
        self.edge_numbers = tools.shape_index(shape, TopAbs_EDGE)
        self.corners = tools.shape_index(shape, TopAbs_VERTEX)
        self.edges = {}
        for number in range(1, self.edge_numbers.Extent() + 1):
            edge = self.cast("Edge")(self.edge_numbers.FindKey(number))
            if not BRep_Tool.Degenerated_s(edge):
                ends = [self.corners.FindIndex(end) for end in (TopExp.FirstVertex_s(edge), TopExp.LastVertex_s(edge))]
                if 0 in ends:
                    raise ValueError(NO_ROWS)
                self.edges[number] = Edge(edge, ends)
        points = [xyz(edge.curve.Value(edge.first + (edge.last - edge.first) * k / 8))
                  for edge in self.edges.values() for k in range(9)]
        for face in self.faces:       # a whole ball has a single edge
            surface = BRepAdaptor_Surface(face)
            if surface.GetType() == GeomAbs_Sphere:
                middle, radius = xyz(surface.Sphere().Location()), surface.Sphere().Radius()
                points += [add(middle, (radius,) * 3), sub(middle, (radius,) * 3)]
        size = length([max(axis) - min(axis) for axis in zip(*points)]) if points else 0
        if not size:
            raise ValueError(NO_ROWS)
        self.sag = limits.face_tolerance if limits else size * SAG * (32 / turn) ** 2
        for edge in self.edges.values():
            if limits:
                edge.count = limits.segments(edge)
            elif edge.turn > 1e-3:
                radius = edge.length / edge.turn
                count = ceil(edge.length / sqrt(8 * radius * self.sag) - 1e-6)
                if radius < size / 2:
                    count = min(count, ceil(edge.turn / (2 * pi / turn) - 1e-6))
                edge.count = max(1, count, ceil(edge.turn / (pi / 2) * rows - 1e-2))
                if edge.ends[0] == edge.ends[1]:
                    edge.count = max(edge.count, 6)
            if max_length:
                edge.count = max(edge.count, ceil(edge.length / max_length - 1e-6))
        self.used = Counter()
        self.flats = {}      # by CAD face: the plane of a face that is flat though its surface is a free one
        for number, face in enumerate(self.faces, 1):
            if plane := self.flat(face, max(1e-5, size * 1e-7)):
                self.flats[number] = plane
        self.layout = [self.analyse(number, face) for number, face in enumerate(self.faces, 1)]
        self.start = [edge.count for edge in self.edges.values()], [[*item] for item in self.layout]
        self.least, self.joined, self.usual = {}, set(), None
        self.least_lines, self.usual_lines = {}, {}
        self.lay()
        while self.asked and self.mend():
            self.lay()
        self.check()

    def lay(self):
        """The whole mesh with the numbers asked for."""
        counts, layout = self.start
        for edge, count in zip(self.edges.values(), counts):
            edge.count = count
        self.layout = [[*item] for item in layout]
        self.asked_faces = {item[1] for item in self.asked if item[0] == "FACE"}
        self.pin()
        for attempt in range(6):
            self.balance()
            self.place()
            if not self.refine(last=attempt == 5):
                break

    def mend(self):
        """Numbers can be too coarse for the faces beside them: triangles there would turn away from the surface and
        shade wrong. Change what was asked for as little as that takes; True when the mesh must be laid again."""
        turned = self.turned()
        if turned and self.usual is None:
            asked, self.asked = self.asked, []
            self.lay()
            self.usual, self.asked = self.turned(), asked
            self.usual_lines = {face: self.line_counts(face) for face in self.lattices}
            self.lay()
        faces = [face for face, count in turned.items() if count > self.usual.get(face, 0)] if turned else []
        if not faces:
            return False
        beside = set(faces) & self.given_up
        if beside:              # the difference does not fit into this face: the number goes on through it
            self.joined |= beside
            return True
        usual = dict(zip(self.edges, self.start[0]))
        grew = False
        for number in {number for face in faces for number in self.around_face(self.faces[face - 1])}:
            count = self.pinned.get(number)
            if count is not None and count < usual[number]:
                more = min(usual[number], count + max(1, count // 4))
                for member in self.strip(number):
                    self.least[member] = max(self.least.get(member, 0), more)
                grew = True
        for face in faces:
            now, usual_lines = self.line_counts(face), self.usual_lines.get(face, (0, 0))
            for axis, count in enumerate(self.lines_asked(face)):
                if count and now[axis] < usual_lines[axis]:
                    least = self.least_lines.setdefault(face, [0, 0])
                    least[axis] = min(usual_lines[axis], now[axis] + max(1, now[axis] // 4))
                    grew = True
        if not grew:            # numbers that do not go together: the oldest one is let go
            self.asked.pop(0)
            self.least, self.joined, self.least_lines = {}, set(), {}
        return True

    def strip(self, number):
        """The CAD edges that have the same number of segments as this one."""
        found, waiting = {number}, [number]
        while waiting:
            for side in self.across.get(waiting.pop(), ()):
                if len(side) == 1 and side[0].number and side[0].number not in found:
                    found.add(side[0].number)
                    waiting.append(side[0].number)
        return found

    def turned(self):
        """How many triangles of each CAD face lean over, or turn away from the surface at one of their corners."""
        found, normals, analyses = Counter(), {}, {}

        def normal(face, vertex):
            if (face, vertex) not in normals:
                surface, place = self.layout[face - 1][1], self.at.get(face, {}).get(vertex)
                if place is None:
                    if face not in analyses:
                        analyses[face] = ShapeAnalysis_Surface(
                            Geom_Plane(self.flats[face]) if face in self.flats
                            else BRep_Tool.Surface_s(self.faces[face - 1]))
                    at = analyses[face].ValueOfUV(gp_Pnt(*self.vertices[vertex]), 1e-6)
                    place = at.X(), at.Y()
                point, along_u, along_v = gp_Pnt(), gp_Vec(), gp_Vec()
                surface.D1(*place, point, along_u, along_v)
                way = cross(xyz(along_u), xyz(along_v))
                size = length(way)
                sign = -1 if self.faces[face - 1].Orientation() == TopAbs_REVERSED else 1
                normals[face, vertex] = (mul(way, sign / size)
                                         if size > 1e-9 * length(xyz(along_u)) * length(xyz(along_v)) else None)
            return normals[face, vertex]

        for loop, face in zip(self.polygons, self.owners):
            for triangle in split_polygon(self.vertices, loop):
                a, b, c = (self.vertices[vertex] for vertex in triangle)
                facing = cross(sub(b, a), sub(c, a))
                size = length(facing)
                if size < 1e-12:
                    continue
                if any((way := normal(face, vertex)) is not None and dot(way, facing) < LEAN * size
                       for vertex in triangle):
                    found[face] += 1
        return found

    # ----- the faces -----
    def flat(self, face, tolerance):
        """The plane of a flat face on a free surface, facing as the surface does, or None."""
        surface = BRepAdaptor_Surface(face)
        if surface.GetType() in ROUND:
            return None
        found = GeomLib_IsPlanarSurface(BRep_Tool.Surface_s(face), tolerance)
        if not found.IsPlanar():
            return None
        frame, facing = found.Plan().Position(), (0.0, 0.0, 0.0)
        low, high = ((surface.FirstUParameter(), surface.FirstVParameter()),
                     (surface.LastUParameter(), surface.LastVParameter()))
        for u, v in ((0.5, 0.5), (0.3, 0.6), (0.7, 0.4)):     # a corner of the surface may have no directions
            point, along_u, along_v = gp_Pnt(), gp_Vec(), gp_Vec()
            surface.D1(low[0] + (high[0] - low[0]) * u, low[1] + (high[1] - low[1]) * v, point, along_u, along_v)
            facing = add(facing, unit(cross(xyz(along_u), xyz(along_v))))
        if length(facing) < 0.5:
            return None
        # Its lines run along the longest straight border.
        ways = [(edge.length, edge.way(edge.first)) for number in self.around_face(face)
                if (edge := self.edges.get(number)) and edge.straight]
        along = gp_Dir(*max(ways)[1]) if ways else frame.XDirection()
        return gp_Pln(gp_Ax3(frame.Location(), gp_Dir(*facing), along))

    def around_face(self, face):
        """The numbers of a face's edges."""
        explorer, found = TopExp_Explorer(face, TopAbs_EDGE), set()
        while explorer.More():
            found.add(self.edge_numbers.FindIndex(explorer.Current()))
            explorer.Next()
        return found

    def wires(self, face, plane=None):
        """The face's wires as lists of sides, the outer one first."""
        face = self.cast("Face")(face.Oriented(TopAbs_FORWARD))
        outer, found = BRepTools.OuterWire_s(face), []
        explorer = TopExp_Explorer(face, TopAbs_WIRE)
        while explorer.More():
            wire = self.cast("Wire")(explorer.Current())
            explorer.Next()
            walk, sides = BRepTools_WireExplorer(wire, face), []
            while walk.More():
                edge = walk.Current()
                walk.Next()
                number = 0 if BRep_Tool.Degenerated_s(edge) else self.edge_numbers.FindIndex(edge)
                if plane is None:
                    trace = BRepAdaptor_Curve2d(edge, face)
                elif number:
                    trace = FlatTrace(edge, plane)
                else:
                    continue      # a corner on a plane
                sides.append(Side(number, edge.Orientation() == TopAbs_FORWARD, trace))
            if sides:
                found.insert(0 if wire.IsSame(outer) else len(found), sides)
        self.used.update(side.number for sides in found for side in sides)
        return found

    def analyse(self, number, face):
        """[how the face is laid out, its surface, its sides or wires]"""
        plane = self.flats.get(number)
        surface = GeomAdaptor_Surface(Geom_Plane(plane)) if plane else BRepAdaptor_Surface(face)
        wires = self.wires(face, plane)
        if not wires:
            raise ValueError(NO_ROWS)
        if surface.GetType() == GeomAbs_Plane and not self.quads:
            if len(wires) == 1 and len(wires[0]) == 4 and (sides := self.four_sides(wires[0])):
                self.four[number] = sides
                if number in self.asked_faces:
                    return ["grid", surface, sides, wires]
            return ["plane", surface, wires]
        numbers = Counter(side.number for wire in wires for side in wire if side.number)
        if surface.GetType() == GeomAbs_Sphere and 2 in numbers.values():
            # The seam is not a border: the rows of a cut ball need not begin at its poles.
            rim = [side for wire in wires for side in wire if numbers[side.number] == 1]
            if rim and (columns := self.cap(surface, rim)):
                return ["cap", surface, (rim, wires), columns]
            if not rim and all(side.number == 0 or numbers[side.number] == 2 for side in wires[0]) and len(wires) == 1:
                return ["ball", surface, wires]
        if len(wires) == 1 and (sides := self.four_sides(wires[0])):
            self.four[number] = sides
            if number in self.asked_faces or not self.tapered(surface, sides):
                return ["grid", surface, sides, wires]
        if len(wires) == 1 and max(numbers.values(), default=2) == 1 and self.round(wires[0]):
            return ["disc", surface, wires]
        return ["fill", surface, wires]

    def tapered(self, surface, sides):
        """Whether this is a flat face with opposite sides of very different lengths: a grid would crowd its lines at
        the short one, and pass their number on to the faces beyond it."""
        if surface.GetType() != GeomAbs_Plane:
            return False
        spans = [sum(self.edges[side.number].length for side in part if side.number) for part in sides]
        return any(max(a, b) > MOST_TAPER * min(a, b) for a, b in zip(spans, spans[2:]))

    def four_sides(self, wire):
        if len(wire) == 4:
            return [[side] for side in wire]
        numbers = [side.number for side in wire]
        seams = [k for k, number in enumerate(numbers) if number and numbers.count(number) == 2]
        if len(seams) == 2:
            a, b = seams
            sides = [[wire[a]], wire[a + 1:b], [wire[b]], wire[b + 1:] + wire[:a]]
            return sides if all(sides) else None
        if len(wire) < 4:
            return None

        turns = sorted(((turn, k) for k, turn in enumerate(self.joints(wire))), reverse=True)
        if turns[3][0] < CORNER or turns[4][0] > CORNER:
            return None
        at = sorted(k for _, k in turns[:4])
        return [[wire[(a + j) % len(wire)] for j in range((b - a) % len(wire))] for a, b in zip(at, at[1:] + at[:1])]

    def joints(self, wire):
        """The angles at which each side of a wire meets the one before it."""
        def way(side, end):
            edge = self.edges[side.number]
            return mul(edge.way(edge.last if side.forward == end else edge.first), 1 if side.forward else -1)

        return [angle_between(way(before, True), way(side, False)) if before.number and side.number else pi / 2
                for before, side in zip((wire[-1], *wire), wire)]

    def round(self, wire):
        """Whether a border has no corners."""
        return all(side.number for side in wire) and max(self.joints(wire)) < CORNER

    # ----- the numbers of segments -----
    def around(self, radius):
        """Segments on a full circle of this radius inside a face."""
        if not self.limits:
            return self.turn
        return max(self.turn, ceil(2 * pi * radius / self.limits.step(1 / radius) - 1e-6))

    def total(self, sides):
        return sum(self.edges[side.number].count for side in sides if side.number)

    def pin(self):
        """Give the edges the numbers asked for. They stay as they are; the edges around them adapt."""
        self.pinned, self.given_up, self.loose = {}, set(), set()
        self.across = across = {}      # by CAD edge: the sides opposite to it on the faces its number goes through
        for face, (kind, _, sides, *_) in enumerate(self.layout, 1):
            if kind == "grid" and (self.sync or face in self.asked_faces or face in self.joined):
                for k in range(4):
                    if len(sides[k]) == 1 and sides[k][0].number:
                        across.setdefault(sides[k][0].number, []).append(sides[(k + 2) % 4])

        def hold(numbers, count):
            numbers = [number for number in dict.fromkeys(numbers) if number]
            free = [number for number in numbers if number not in self.pinned]
            if not free:
                return []
            ends = Counter(end for number in numbers for end in self.edges[number].ends)
            if all(times % 2 == 0 for times in ends.values()):
                count = max(count, 3)      # all the way round
            count = max(len(free), count - sum(self.pinned.get(number, 0) for number in numbers))
            least = {number: self.least.get(number, 1) for number in free}
            count = max(count, sum(least.values()))
            size = sum(self.edges[number].length for number in free)
            share = {number: max(least[number], int(count * self.edges[number].length / size)) for number in free}
            while (missing := count - sum(share.values())):
                if missing > 0:
                    share[max(free, key=lambda number: self.edges[number].length / share[number])] += 1
                else:
                    share[min((number for number in free if share[number] > least[number]),
                              key=lambda number: self.edges[number].length / share[number])] -= 1
            self.pinned.update(share)
            return free

        for what, number, *counts in reversed(self.asked):
            waiting = []
            if what == "EDGE":
                line = [number] if isinstance(number, int) else number
                waiting += hold([one for one in line if one in self.edges], counts[0])
            elif what == "FACE" and number in self.four:
                sides = self.four[number]
                for k, count in enumerate(counts):
                    if count:
                        for side in (sides[k], sides[k + 2]):
                            waiting += hold([part.number for part in side], count)
            elif what == "FACE" and self.has_lines(number):
                for edge, count in self.border_shares(number).items():
                    held = hold([edge], count)
                    self.loose.update(held)
                    waiting += held
            while waiting:
                edge = waiting.pop()
                for side in across.get(edge, ()):
                    waiting += hold([part.number for part in side], self.pinned[edge])
        for number, count in self.pinned.items():
            self.edges[number].count = count
        for kind, _, sides, *more in self.layout:      # a hole or rim of several edges is still a triangle at least
            for wire in (more[-1] if kind == "grid" else sides[1] if kind == "cap" else sides):
                held = [side.number for side in wire if side.number in self.pinned]
                if held and all(side.number for side in wire) and (missing := 3 - self.total(wire)) > 0:
                    longest = max(held, key=lambda number: self.edges[number].length)
                    self.edges[longest].count += missing
                    self.pinned[longest] = self.edges[longest].count

    def has_lines(self, face):
        """Whether this is a curved face without four sides, laid along the lines of a lattice."""
        if not 0 < face <= len(self.layout) or face in self.four:
            return False
        kind, surface, *_ = self.layout[face - 1]
        return kind == "fill" and surface.GetType() != GeomAbs_Plane

    def lines_asked(self, face):
        """The rows asked for on a face without four sides, in its two directions; 0 for as many as fit."""
        if not self.has_lines(face):
            return 0, 0
        asked = next((counts for what, number, *counts in reversed(self.asked) if (what, number) == ("FACE", face)),
                     (0, 0))
        return tuple(count and max(count, least)
                     for count, least in zip(asked, self.least_lines.get(face, (0, 0))))

    def line_counts(self, face):
        """The rows on a face without four sides in its two directions."""
        return [max(0, len(line) - 1) for line in self.lattices[face][1]] if face in self.lattices else [0, 0]

    def border_ways(self, face):
        """By CAD edge around a face without four sides: the direction it runs in, and how far it goes in that one.
        And how far the face reaches in both."""
        surface, wires = self.layout[face - 1][1:3]
        runs, found = {}, {}
        for side in (side for wire in wires for side in wire if side.number):
            edge = self.edges[side.number]
            runs[side.number] = [side.at(edge.first + (edge.last - edge.first) * k / 16) for k in range(17)]
        spans = [(min(places), max(places)) for places in zip(*(at for run in runs.values() for at in run))]
        point, along = gp_Pnt(), [gp_Vec(), gp_Vec()]
        surface.D1(*(sum(span) / 2 for span in spans), point, *along)
        for number, run in runs.items():
            ways = [sum(abs(b[axis] - a[axis]) for a, b in zip(run, run[1:])) for axis in (0, 1)]
            axis = int(ways[1] * along[1].Magnitude() > ways[0] * along[0].Magnitude())
            found[number] = axis, ways[axis]
        return found, [high - low for low, high in spans]

    def border_shares(self, face):
        """Segments for the CAD edges around a face without four sides, in step with the rows asked for on it."""
        asked, shares = self.lines_asked(face), {}
        ways, spans = self.border_ways(face)
        for number, (axis, way) in ways.items():
            if asked[axis] and spans[axis]:
                # A bent piece, as around a hole, keeps its shape.
                shares[number] = max(1, round(asked[axis] * way / spans[axis]),
                                     ceil(self.edges[number].turn / (pi / 3) - 1e-2))
        return shares

    def balance(self):
        """Opposite sides of each grid get equal numbers of segments, and the rim of a cut ball or of any
        round face an even number where that can be had, so a square patch fits into it. Numbers only grow."""
        for _ in range(8):
            self.match()
            rims = [item[3][0] if item[0] == "cap" else item[2][0] for item in self.layout
                    if item[0] in ("cap", "disc")]
            odd = [rim for rim in rims if self.total(rim) % 2]
            if not odd:
                return
            for order in odd:
                free = [self.edges[side.number] for side in order if side.number not in self.pinned]
                if free and self.total(order) % 2:
                    max(free, key=lambda e: e.length / e.count).count += 1
        self.match()

    def match(self):
        while True:
            self.give_up()
            opposite = [(item, k) for item in self.layout if item[0] == "grid" for k in (0, 1)
                        if all(side.number for side in (*item[2][k], *item[2][k + 2]))]
            for _ in range(3000):
                uneven = None
                for item, k in opposite:
                    if item[0] != "grid":
                        continue
                    a, b = item[2][k], item[2][k + 2]
                    while missing := self.total(a) - self.total(b):
                        less = [side for side in (b if missing > 0 else a) if side.number not in self.pinned]
                        if not less:
                            item[:] = ["fill", item[1], item[3]]
                            break
                        edge = max((self.edges[side.number] for side in less), key=lambda e: e.length / e.count)
                        edge.count += abs(missing) if len(less) == 1 else 1
                        uneven = item
                        if edge.count > MOST_SEGMENTS:
                            break
                    if uneven is item and max(self.total(a), self.total(b)) > MOST_SEGMENTS:
                        break
                else:
                    if uneven is None:
                        return
                    continue
                break
            # Sides that depend on each other in a circle: this face is filled instead.
            for number, edge in self.edges.items():
                if number not in self.pinned:
                    edge.count = min(edge.count, 64)
            uneven[:] = ["fill", uneven[1], uneven[3]]

    def give_up(self):
        """Fill the grids beside a number asked for that they cannot take, so it does not go on (`sync` off)."""
        if self.sync or not self.pinned:
            return
        for face, item in enumerate(self.layout, 1):
            if item[0] != "grid" or face in self.asked_faces or face in self.joined:
                continue
            for a, b in zip(item[2][:2], item[2][2:]):
                if (all(side.number for side in (*a, *b)) and self.total(a) != self.total(b)
                        and any(side.number in self.pinned for side in (*a, *b))):
                    item[:] = ["fill", item[1], item[3]]
                    self.given_up.add(face)
                    break

    # ----- the points -----
    def add(self, point):
        place = round(point[0], 7), round(point[1], 7), round(point[2], 7)
        if place not in self.places:
            self.places[place] = len(self.vertices)
            self.vertices.append(point)
        return self.places[place]

    def polygon(self, face, loop):
        found = []
        for vertex in loop:
            if not found or found[-1] != vertex:
                found.append(vertex)
        while len(found) > 1 and found[0] == found[-1]:
            found.pop()
        if len(found) >= 3:
            self.polygons.append(found[::-1] if self.reversed else found)
            self.owners.append(face)
            if len(self.polygons) > MOST_POLYGONS:
                raise ValueError("These rows give too many faces. Choose fewer segments or a longer Edge Max Length.")

    def place(self):
        self.vertices, self.places, self.polygons, self.owners = [], {}, [], []
        self.grids, self.unfilled, self.folded = {}, [], []
        self.at = {}    # by CAD face: the surface's own coordinates of its vertices, where they are known
        corners = [None, *(self.add(xyz(BRep_Tool.Pnt_s(self.cast("Vertex")(self.corners.FindKey(number)))))
                           for number in range(1, self.corners.Extent() + 1))]
        for edge in self.edges.values():
            edge.divide()
        self.even_columns()
        self.set_levels()
        for edge in self.edges.values():
            edge.nodes = [corners[edge.ends[0]], *(self.add(xyz(edge.curve.Value(at))) for at in edge.parameters[1:-1]),
                          corners[edge.ends[1]]]
        for face, (kind, surface, sides, *_) in enumerate(self.layout, 1):
            self.reversed = self.faces[face - 1].Orientation() == TopAbs_REVERSED
            getattr(self, f"lay_{kind}")(face, surface, sides)

    def even_columns(self):
        """On a cylinder or cone the columns are straight lines at even angles: the points on a cut end are spread by
        the angle around, and the round end across from it takes their angles. A blend beside the cut end carries the
        same points over to its other side."""
        self.taken = taken = set()
        grids = [(surface, sides) for kind, surface, sides, *_ in self.layout if kind == "grid"]
        round_ones = [item for item in grids if item[0].GetType() in (GeomAbs_Cylinder, GeomAbs_Cone)]
        for surface, sides in round_ones:
            for near in range(4):
                far = sides[(near + 2) % 4]
                if (len(sides[near]) == 1 and self.level(sides[near]) and not self.level(far)
                        and all(side.number for side in far)):
                    for side in far:
                        edge = self.edges[side.number]
                        if side.number not in taken and edge.count > 1 and not edge.simple:
                            self.spread(edge, side, surface, STEEP if self.total(sides[(near + 1) % 4]) < 2 else 1.0)
                            taken.add(side.number)
        waiting = list(taken)
        while waiting:
            number = waiting.pop()
            for surface, sides in grids:
                for k in range(4):
                    here, there = sides[k], sides[(k + 2) % 4]
                    if len(here) != 1 or len(there) != 1 or here[0].number != number:
                        continue
                    other = there[0].number
                    if other and other not in taken and self.carry(here[0], there[0]):
                        taken.add(other)
                        waiting.append(other)
        for surface, sides in round_ones:
            for near in range(4):
                far = sides[(near + 2) % 4]
                if (len(sides[near]) != 1 or not self.level(sides[near]) or self.level(far)
                        or not all(side.number for side in far)):
                    continue
                side = sides[near][0]
                edge = self.edges[side.number]
                if side.number in taken:
                    continue
                angles = [at[0] for at in self.traces(far)][::-1]
                start, end = side.start[0], side.end[0]
                if not side.forward:
                    angles, start, end = angles[::-1], end, start
                if (abs(angles[0] - start) < 1e-4 and abs(angles[-1] - end) < 1e-4
                        and all((b - a) * (end - start) > 0 for a, b in zip(angles, angles[1:]))):
                    share = (edge.last - edge.first) / (end - start)
                    edge.parameters = [edge.first, *(edge.first + share * (at - start) for at in angles[1:-1]),
                                       edge.last]
                    taken.add(side.number)

    @staticmethod
    def spread(edge, side, surface, steep):
        """Spread an edge's points by the angle around, with a share of the length so steep parts keep some."""
        line = [edge.first + (edge.last - edge.first) * k / 400 for k in range(401)]
        places = [side.at(at) for at in line]
        points = [xyz(surface.Value(*at)) for at in places]
        around = [abs(b[0] - a[0]) for a, b in zip(places, places[1:])]
        along = [length(sub(a, b)) for a, b in zip(points, points[1:])]
        if min(sum(around), sum(along)) < 1e-9:
            return
        run = [0.0]
        for a, b in zip(around, along):
            run.append(run[-1] + a / sum(around) + steep * b / sum(along))
        found, k = [edge.first], 0
        for i in range(1, edge.count):
            goal = run[-1] * i / edge.count
            while run[k + 1] < goal:
                k += 1
            found.append(line[k] + (line[k + 1] - line[k]) * (goal - run[k]) / (run[k + 1] - run[k]))
        edge.parameters = [*found, edge.last]

    def carry(self, here, there):
        """Give the opposite edge of a strip the places of this edge's points, when both run along the strip."""
        edge, other = self.edges[here.number], self.edges[there.number]
        axis = 0 if abs(here.end[0] - here.start[0]) > abs(here.end[1] - here.start[1]) else 1
        width = here.end[axis] - here.start[axis]
        if (edge.count != other.count or abs(there.end[axis] - here.start[axis]) > 1e-3 * abs(width)
                or abs(there.start[axis] - here.end[axis]) > 1e-3 * abs(width)):
            return False
        line = [other.first + (other.last - other.first) * k / 400 for k in range(401)]
        places = [there.at(at)[axis] for at in line]
        if places[-1] < places[0]:
            places, line = places[::-1], line[::-1]
        if any(b <= a for a, b in zip(places, places[1:])):
            return False
        found, k = [], 0
        for goal in sorted(here.at(at)[axis] for at in edge.parameters[1:-1]):
            while k < 399 and places[k + 1] < goal:
                k += 1
            found.append(line[k] + (line[k + 1] - line[k]) * (goal - places[k]) / (places[k + 1] - places[k]))
        found.sort()
        if not all(a < b for a, b in zip([other.first, *found], [*found, other.last])):
            return False
        other.parameters = [other.first, *found, other.last]
        return True

    def set_levels(self):
        """Choose the lines of the lattice on each face without four sides, and move the points of straight borders
        onto them where the face across needs no fixed points (a flat face, or another one filled this way)."""
        self.lattices = {}
        fixed = {side.number for kind, _, sides, *more in self.layout if kind not in ("plane", "fill")
                 for wire in (more[-1] if kind == "grid" else [sides[0]] if kind in ("cap", "disc") else sides)
                 for side in (wire if isinstance(wire, list) else [wire])}
        fixed |= self.taken | set(self.pinned) - self.loose
        filled = [(face, item) for face, item in enumerate(self.layout, 1) if item[0] in ("fill", "disc")]
        filled.sort(key=lambda one: not any(self.lines_asked(one[0])))       # these lead, the others follow
        for face, (_, surface, wires, *_) in filled:
            line = [at for wire in wires for at in self.traces(wire, self.turn)]
            steps = self.steps(surface, line)
            lines = [self.levels(wires, steps, axis, fixed, goal) for axis, goal in enumerate(self.lines_asked(face))]
            # Seen in cells of the lattice, so that these are about square there.
            steps = [(places[-1] - places[0]) / (len(places) - 1) if len(places) > 1 else step
                     for step, places in zip(steps, lines)]
            self.lattices[face] = steps, lines

    def levels(self, wires, steps, axis, fixed, goal=0):
        """The places of the lattice's lines along `axis`, in the surface's own coordinates. `goal`: the number of
        rows between them, 0 for as many as fit."""
        step, sides = steps[axis], [side for wire in wires for side in wire if side.number]
        along, bent, marks = [], [], []
        for side in sides:
            line = self.traces([side])
            places = [at[axis] for at in line]
            low, high = min(places), max(places)
            other = [at[1 - axis] for at in (*line, *(side.at(self.edges[side.number].first + share * (
                self.edges[side.number].last - self.edges[side.number].first)) for share in (0.25, 0.5, 0.75)))]
            if high - low > 0.05 * step and max(other) - min(other) < 0.01 * steps[1 - axis]:
                along.append((low, high, side, sorted(places)))
                marks += [(0, low), (0, high)]
            elif high - low > 0.05 * step:
                bent.append(places)
                marks += [(1, low), (1, high)]
        if not marks:
            return []
        # The border along a pole counts as well: on a ball with holes it is the only one that spans the face.
        marks += [(2, at[axis]) for wire in wires for side in wire if not side.number for at in (side.start, side.end)]
        if along:
            whole = sum(high - low for low, high, *_ in along)
            step = min(step, sum((high - low) ** 2 / self.edges[side.number].count for low, high, side, _ in along)
                       / whole)
        first, last = min(at for _, at in marks), max(at for _, at in marks)
        if goal:
            step = (last - first) / goal
        apart = step * (0.75 if goal else NARROW)
        chosen = [first, last]
        for _, at in sorted(marks):
            if all(abs(at - one) > apart for one in chosen) and (not goal or len(chosen) <= goal):
                chosen.append(at)
        chosen.sort()
        shared = []             # the rows asked for, spread over the gaps
        if goal:
            shared = [1] * (len(chosen) - 1)
            for _ in range(goal - len(shared)):
                widest = max(range(len(shared)), key=lambda k: (chosen[k + 1] - chosen[k]) / (shared[k] + 0.5))
                shared[widest] += 1
        loose = sorted({at for places in bent for at in places})
        found = [first]
        for number, (a, b) in enumerate(zip(chosen, chosen[1:])):
            gap, count = b - a, ceil((b - a) / step - 0.1)
            covers = [(high - low, side, places) for low, high, side, places in along
                      if min(high, b) - max(low, a) > 0.8 * gap]
            for size, side, _ in covers:
                count = max(count, ceil(self.edges[side.number].count * gap / size - 0.3))
            count = shared[number] if goal else max(1, count)
            stiff = max(((size, places) for size, side, places in covers if side.number in fixed), default=None)
            even = [a + gap * k / count for k in range(1, count)]
            if stiff:
                inner = [at for at in stiff[1] if a + 0.2 * gap / count < at < b - 0.2 * gap / count]
                if len(inner) + 1 > 1.7 * count or goal and len(inner) >= count:
                    inner = sorted({min(inner, key=lambda place: abs(place - at)) for at in even}) if even else []
                if not goal or len(inner) == len(even):
                    even = inner
            elif loose:
                near = [min(loose, key=lambda place: abs(place - at)) for at in even]
                near = [place if abs(place - at) < 0.3 * gap / count else at for place, at in zip(near, even)]
                even = near
            found += [*even, b]
        for low, high, side, _ in along:
            if side.number not in fixed:
                fixed.add(side.number)
                self.put(side, axis, [at for at in found if low + 0.2 * min(step, high - low) < at
                                      < high - 0.2 * min(step, high - low)])
        return found

    def put(self, side, axis, places):
        """Give a border new points, at these places along `axis`."""
        edge = self.edges[side.number]
        line = [edge.first + (edge.last - edge.first) * k / 400 for k in range(401)]
        run = [side.at(at)[axis] for at in line]
        if run[-1] < run[0]:
            run, line = run[::-1], line[::-1]
        if any(b <= a for a, b in zip(run, run[1:])):
            return
        found, k = [], 0
        for goal in sorted(places):
            while k < 399 and run[k + 1] < goal:
                k += 1
            found.append(line[k] + (line[k + 1] - line[k]) * (goal - run[k]) / (run[k + 1] - run[k]))
        edge.parameters = [edge.first, *sorted(found), edge.last]

    def traces(self, sides, segments=1):
        """The points along `sides` in the surface's own coordinates."""
        found = []
        for side in sides:
            if side.number:
                line = [side.at(at) for at in self.edges[side.number].parameters]
                line = line if side.forward else line[::-1]
            else:
                line = [tuple(a + (b - a) * k / segments for a, b in zip(side.start, side.end))
                        for k in range(segments + 1)]
            found += line[1:] if found else line
        return found

    def nodes(self, sides, segments=1):
        """The vertices along `sides`, None on a pole."""
        found = []
        for side in sides:
            nodes = self.edges[side.number].nodes if side.number else [None] * (segments + 1)
            nodes = nodes if side.forward else nodes[::-1]
            if not found:
                found = [*nodes]
                continue
            if found[-1] is None:
                found[-1] = nodes[0]
            found += nodes[1:]
        return found

    # ----- the layouts -----
    def lay_steps(self, face, surface, sides):
        """A cylinder or cone cut across at one end, in level rows of even height: rows end where they meet the cut
        and a triangle there takes up each step. False when the face is not like that."""
        if (surface.GetType() not in (GeomAbs_Cylinder, GeomAbs_Cone)
                or not all(part.number for side in sides for part in side)):
            return False
        near = next((k for k in range(4) if self.level(sides[k]) and not self.level(sides[(k + 2) % 4])), None)
        if near is None:
            return False
        start, right, end, left = (sides[(near + k) % 4] for k in range(4))
        lines = [(self.nodes(side), self.traces(side)) for side in (start, right, end, left)]
        lines[2:] = [(nodes[::-1], at[::-1]) for nodes, at in lines[2:]]
        (near_nodes, near_at), (right_nodes, right_at), (far_nodes, far_at), (left_nodes, left_at) = lines
        heights = [at[1] for at in left_at]
        rows, whole = len(heights) - 1, heights[-1] - heights[0]
        tolerance = 1e-3 * abs(whole)
        if (rows < 2 or any(abs(a[1] - b) > tolerance for a, b in zip(right_at, heights))
                or any(abs(a[0] - b[0]) > 1e-3 for a, b in zip(near_at, far_at))
                or any(abs(at[0] - line[0][0]) > 1e-3 for line in (left_at, right_at) for at in line)):
            return False
        reach = [(at[1] - heights[0]) / whole for at in far_at]
        if min(reach) <= 0 or min(reach) > 0.8 and max(reach) < 1.2:
            return False      # gently cut: rows of changing height look better than steps
        while (heights[-1] - heights[0]) / whole < max(reach):
            heights.append(heights[-1] + whole / rows)
        columns = [left_nodes]
        for i in range(1, len(near_at) - 1):
            around, last = near_at[i][0], reach[i] - 0.5 / rows
            columns.append([near_nodes[i], *(self.add(xyz(surface.Value(around, height))) for height in heights[1:]
                                             if (height - heights[0]) / whole < last), far_nodes[i]])
        columns.append(right_nodes)
        for a, b in zip(columns, columns[1:]):
            shared = min(len(a), len(b)) - 1
            for j in range(shared):
                self.polygon(face, (a[j], b[j], b[j + 1], a[j + 1]))
            for j in range(shared, len(a) - 1):
                self.polygon(face, (a[j], b[-1], a[j + 1]))
            for j in range(shared, len(b) - 1):
                self.polygon(face, (a[-1], b[j], b[j + 1]))
        return True

    def level(self, sides):
        """Whether these are a round end, straight across the cylinder or cone."""
        return all(side.number and abs(side.start[1] - side.end[1]) < 1e-3 * self.sag
                   and self.edges[side.number].kind == GeomAbs_Circle for side in sides)

    def lay_grid(self, face, surface, sides):
        if self.lay_steps(face, surface, sides):
            return
        # Sides shrunk to poles at both ends give no number.
        columns = max(self.total(sides[0]), self.total(sides[2])) or self.turn
        rows = max(self.total(sides[1]), self.total(sides[3])) or self.turn
        lines = [(self.nodes(side, count), self.traces(side, count))
                 for side, count in zip(sides, (columns, rows, columns, rows))]
        (low, low_at), (right, right_at) = lines[:2]
        (high, high_at), (left, left_at) = ((nodes[::-1], at[::-1]) for nodes, at in lines[2:])
        for line, first, last in ((low, left[0], right[0]), (high, left[-1], right[-1]),
                                  (left, low[0], high[0]), (right, low[-1], high[-1])):
            if None in line:
                pole = first if first is not None else last
                line[:] = [pole] * len(line)
        across = [(a + b) / 2 for a, b in zip(self.shares(surface, low_at), self.shares(surface, high_at))]
        along = [(a + b) / 2 for a, b in zip(self.shares(surface, left_at), self.shares(surface, right_at))]
        # Blended from all four sides; where that folds, straight from one side to the one across.
        def blended(i, j, k):
            x, y = across[i], along[j]
            return ((1 - y) * low_at[i][k] + y * high_at[i][k] + (1 - x) * left_at[j][k] + x * right_at[j][k]
                    - (1 - x) * (1 - y) * low_at[0][k] - x * (1 - y) * low_at[-1][k]
                    - (1 - x) * y * high_at[0][k] - x * y * high_at[-1][k])

        def crosswise(i, j, k):
            return (1 - across[i]) * left_at[j][k] + across[i] * right_at[j][k]

        def lengthwise(i, j, k):
            return (1 - along[j]) * low_at[i][k] + along[j] * high_at[i][k]

        best = None
        for inner in (blended, crosswise, lengthwise):
            tried = [[(high_at if j else low_at)[i] if j in (0, rows) else (right_at if i else left_at)[j]
                      if i in (0, columns) else (inner(i, j, 0), inner(i, j, 1)) for j in range(rows + 1)]
                     for i in range(columns + 1)]
            folds = folded(tried)
            if best is None or folds < best:
                best, places = folds, tried
            if not best:
                break
        if best:
            self.folded.append(face)
        grid = [[(high if j else low)[i] if j in (0, rows) else (right if i else left)[j] if i in (0, columns)
                 else self.add(xyz(surface.Value(*places[i][j]))) for j in range(rows + 1)] for i in range(columns + 1)]
        for a, b in zip(grid, grid[1:]):
            for j in range(rows):
                self.polygon(face, (a[j], b[j], b[j + 1], a[j + 1]))
        self.grids[face] = grid, places
        self.at[face] = {vertex: at for line, row in zip(grid, places) for vertex, at in zip(line, row)}

    @staticmethod
    def shares(surface, line):
        points = [xyz(surface.Value(*at)) for at in line]
        run = [0.0]
        for a, b in zip(points, points[1:]):
            run.append(run[-1] + length(sub(a, b)))
        if run[-1] < 1e-9:
            return [k / (len(line) - 1) for k in range(len(line))]
        return [done / run[-1] for done in run]

    def cap(self, surface, rim):
        """The way along the single rim of a cut ball, as sides, or None when rows from it to the pole would fold."""
        order, rest = [rim[0]], list(rim[1:])

        def end(side, last):
            return self.edges[side.number].ends[1 if side.forward == last else 0]

        while rest:
            following = next((side for side in rest if end(side, False) == end(order[-1], True)), None)
            if following is None:
                return None
            order.append(following)
            rest.remove(following)
        if end(order[-1], True) != end(order[0], False):
            return None
        sphere = surface.Sphere()
        middle, ways = xyz(sphere.Location()), []
        for side in order:
            edge = self.edges[side.number]
            line = [unit(sub(xyz(edge.curve.Value(edge.first + (edge.last - edge.first) * k / 16)), middle))
                    for k in range(17)]
            ways += (line if side.forward else line[::-1])[:-1]
        axis = (0.0, 0.0, 0.0)
        for a, b in pairs(ways):
            axis = add(axis, cross(a, b))
        if length(axis) < 1e-6:
            return None
        axis = unit(axis)
        # Seen along the axis the rim must go round once, always the same way.
        one = unit(cross(axis, (1.0, 0.0, 0.0) if abs(axis[0]) < 0.7 else (0.0, 1.0, 0.0)))
        two, turned = cross(axis, one), 0.0
        angles = [atan2(dot(way, two), dot(way, one)) for way in ways]
        for a, b in pairs(angles):
            step = (b - a + pi) % (2 * pi) - pi
            if step <= 1e-6:
                return None
            turned += step
        if abs(turned - 2 * pi) > 1e-3:
            return None
        return order, axis if sphere.Position().Direct() else mul(axis, -1)

    def lay_cap(self, face, surface, _):
        order, axis = self.layout[face - 1][3]
        middle, radius = xyz(surface.Sphere().Location()), surface.Sphere().Radius()
        loop = self.nodes(order)[:-1]
        ways = [unit(sub(self.vertices[vertex], middle)) for vertex in loop]
        reach = [angle_between(way, axis) for way in ways]
        if len(loop) % 2 == 0 and self.lay_patch(face, middle, radius, axis, loop, ways, reach):
            return
        rows = max(2, round(max(reach) / (2 * pi / self.around(radius))))
        columns = []
        for vertex, way, turn in zip(loop, ways, reach):
            column = [vertex]
            for k in range(1, rows):
                share = k / rows
                toward = add(mul(way, sin((1 - share) * turn)), mul(axis, sin(share * turn)))
                column.append(self.add(add(middle, mul(unit(toward), radius))))
            columns.append(column)
        pole = self.add(add(middle, mul(axis, radius)))
        for a, b in pairs(columns):
            for k in range(rows - 1):
                self.polygon(face, (a[k], b[k], b[k + 1], a[k + 1]))
            self.polygon(face, (a[-1], b[-1], pole))

    def lay_patch(self, face, middle, radius, axis, loop, ways, reach):
        """Rows from the rim of a cut ball to a square patch around the far pole; False when quads would fold."""
        across = len(loop) // 4
        down = len(loop) // 2 - across
        if across < 2:
            return False
        half = min(pi / 4, 0.55 * min(reach))
        one = unit(cross(axis, (1.0, 0.0, 0.0) if abs(axis[0]) < 0.7 else (0.0, 1.0, 0.0)))
        two = cross(axis, one)
        # The patch's points in rows, and the way around its border.
        flat = [[(tan(half * (2 * i / across - 1)), tan(half * (2 * j / down - 1))) for j in range(down + 1)]
                for i in range(across + 1)]
        around = ([(i, 0) for i in range(across)] + [(across, j) for j in range(down)]
                  + [(i, down) for i in range(across, 0, -1)] + [(0, j) for j in range(down, 0, -1)])
        rim = [atan2(dot(way, two), dot(way, one)) for way in ways]
        border = [atan2(flat[i][j][1], flat[i][j][0]) for i, j in around]
        if sum((b - a + pi) % (2 * pi) - pi for a, b in pairs(rim)) < 0:
            two, rim = mul(two, -1), [-angle for angle in rim]
        # Begin at the corner, and turn the patch, so that the lines twist least.
        best = None
        for shift in range(len(loop)):
            gaps = [rim[(k + shift) % len(loop)] - angle for k, angle in enumerate(border)]
            x, y = sum(map(cos, gaps)), sum(map(sin, gaps))
            if best is None or x * x + y * y > best[0]:
                best = x * x + y * y, shift, atan2(y, x)
        _, shift, turned = best
        loop, ways = loop[shift:] + loop[:shift], ways[shift:] + ways[:shift]
        one, two = (add(mul(one, cos(turned)), mul(two, sin(turned))),
                    add(mul(two, cos(turned)), mul(one, -sin(turned))))
        patch = [[unit(add(axis, add(mul(one, x), mul(two, y)))) for x, y in row] for row in flat]
        ends = [patch[i][j] for i, j in around]
        gaps = [angle_between(way, end) for way, end in zip(ways, ends)]
        rows = max(1, round(sum(gaps) / len(gaps) / (2 * pi / self.around(radius))))
        places = [ways]
        for k in range(1, rows):
            share = k / rows
            places.append([unit(add(mul(way, sin((1 - share) * gap)), mul(end, sin(share * gap))))
                           for way, end, gap in zip(ways, ends, gaps)])
        places.append(ends)
        cells = [(low[k], low[(k + 1) % len(loop)], high[(k + 1) % len(loop)], high[k])
                 for low, high in zip(places, places[1:]) for k in range(len(loop))]
        cells += [(patch[i][j], patch[i + 1][j], patch[i + 1][j + 1], patch[i][j + 1])
                  for i in range(across) for j in range(down)]
        # Every corner of every quad turns the same way as the rim.
        way = dot(cross(one, two), axis)
        if any(dot(cross(sub(b, a), sub(c, b)), b) * way <= 0
               for cell in cells for a, b, c in zip(cell, (*cell[1:], cell[0]), (*cell[2:], *cell[:2]))):
            return False
        numbers = dict(zip(ways, loop))

        def vertex(place):
            if place not in numbers:
                numbers[place] = self.add(add(middle, mul(place, radius)))
            return numbers[place]

        for cell in cells:
            self.polygon(face, [vertex(place) for place in cell])
        return True

    def lay_ball(self, face, surface, _):
        """A whole ball as the six sides of a cube blown up onto it."""
        sphere = surface.Sphere()
        middle, radius, count = xyz(sphere.Location()), sphere.Radius(), max(2, round(self.around(sphere.Radius()) / 4))
        frame = sphere.Position()
        x, y, z = (xyz(way) for way in (frame.XDirection(), frame.YDirection(), frame.Direction()))
        steps = [tan(pi / 4 * (2 * k / count - 1)) for k in range(count + 1)]
        for a, b, c in ((x, y, z), (y, z, x), (z, x, y)):
            for sign in (1, -1):
                grid = [[self.add(add(middle, mul(unit(add(mul(c, sign), add(mul(a, sign * p), mul(b, q)))), radius)))
                         for q in steps] for p in steps]
                for one, two in zip(grid, grid[1:]):
                    for k in range(count):
                        self.polygon(face, (one[k], two[k], two[k + 1], one[k + 1]))

    def lay_plane(self, face, surface, wires):
        loops = [(self.nodes(wire)[:-1], self.traces(wire)[:-1]) for wire in wires]
        convex = self.limits and self.limits.convex
        if len(loops) == 1 and not (convex and hollow(loops[0][1])):
            self.polygon(face, loops[0][0])
            return
        pieces = cut_holes(loops) if len(loops) <= MANY_HOLES + 1 and not convex else None
        if pieces is None:
            if (triangles := triangulate([at for _, at in loops])) is None:
                self.unfilled.append(face)
                return
            nodes = [vertex for line, _ in loops for vertex in line]
            pieces = self.join(self.vertices, [[nodes[i] for i in triangle] for triangle in triangles], True)
        for piece in pieces:
            self.polygon(face, piece)

    def lay_disc(self, face, surface, wires):
        """A face with a round border: rows from it to a square patch in the middle."""
        nodes, line = self.nodes(wires[0])[:-1], self.traces(wires[0])[:-1]
        across = len(line) // 4
        down = len(line) // 2 - across
        middle = [sum(axis) / len(line) for axis in zip(*line)]
        point, along_u, along_v = gp_Pnt(), gp_Vec(), gp_Vec()
        surface.D1(*middle, point, along_u, along_v)
        along_u, along_v = xyz(along_u), xyz(along_v)
        if len(line) % 2 or across < 2 or length(cross(along_u, along_v)) < 1e-6 * length(along_u) * length(along_v):
            return self.lay_fill(face, surface, wires)
        # Seen from above the middle, in mm.
        one = unit(along_u)
        two = unit(sub(along_v, mul(one, dot(along_v, one))))
        a, b, c = length(along_u), dot(along_v, one), dot(along_v, two)
        rim = [((u - middle[0]) * a + (v - middle[1]) * b, (v - middle[1]) * c) for u, v in line]
        reach = [sqrt(x * x + y * y) for x, y in rim]
        if self.limits and max(reach) > MOST_OVAL * min(reach):
            return self.lay_fill(face, surface, wires)
        half = 0.55 * min(reach)
        flat = [[(half * tan(0.6 * (2 * i / across - 1)) / tan(0.6) * (1.15 - 0.15 * (2 * j / down - 1) ** 2),
                  half * tan(0.6 * (2 * j / down - 1)) / tan(0.6) * (1.15 - 0.15 * (2 * i / across - 1) ** 2))
                 for j in range(down + 1)] for i in range(across + 1)]
        around = ([(i, 0) for i in range(across)] + [(across, j) for j in range(down)]
                  + [(i, down) for i in range(across, 0, -1)] + [(0, j) for j in range(down, 0, -1)])
        angles = [atan2(y, x) for x, y in rim]
        border = [atan2(flat[i][j][1], flat[i][j][0]) for i, j in around]
        turned = sum((b - a + pi) % (2 * pi) - pi for a, b in pairs(angles))
        if turned < 0:       # the surface is seen from below
            around = [around[0], *around[:0:-1]]
            border = [border[0], *border[:0:-1]]
        best = None
        for shift in range(len(line)):
            gaps = [angles[(k + shift) % len(line)] - angle for k, angle in enumerate(border)]
            x, y = sum(map(cos, gaps)), sum(map(sin, gaps))
            if best is None or x * x + y * y > best[0]:
                best = x * x + y * y, shift, atan2(y, x)
        _, shift, angle = best
        nodes, line, rim = (items[shift:] + items[:shift] for items in (nodes, line, rim))
        flat = [[(x * cos(angle) - y * sin(angle), x * sin(angle) + y * cos(angle)) for x, y in row] for row in flat]
        ends = [flat[i][j] for i, j in around]
        gaps = [sqrt((x - p) ** 2 + (y - q) ** 2) for (x, y), (p, q) in zip(rim, ends)]
        steps = [sqrt((x - p) ** 2 + (y - q) ** 2) for (x, y), (p, q) in pairs(rim)]
        rows = max(1, round(sum(gaps) / sum(steps)))
        places = [[(x + (p - x) * k / rows, y + (q - y) * k / rows) for (x, y), (p, q) in zip(rim, ends)]
                  for k in range(rows)] + [ends]
        cells = [(low[k], low[(k + 1) % len(line)], high[(k + 1) % len(line)], high[k])
                 for low, high in zip(places, places[1:]) for k in range(len(line))]
        patch = [(flat[i][j], flat[i + 1][j], flat[i + 1][j + 1], flat[i][j + 1])
                 for i in range(across) for j in range(down)]
        cells += [cell[::-1] for cell in patch] if turned < 0 else patch
        if any(turn_of(*corner) * turned <= 0 for cell in cells
               for corner in zip(cell, (*cell[1:], cell[0]), (*cell[2:], *cell[:2]))):
            return self.lay_fill(face, surface, wires)
        numbers, known = dict(zip(rim, nodes)), dict(zip(nodes, line))

        def vertex(place):
            if place not in numbers:
                v = place[1] / c
                at = middle[0] + (place[0] - v * b) / a, middle[1] + v
                numbers[place] = self.add(xyz(surface.Value(*at)))
                known[numbers[place]] = at
            return numbers[place]

        for cell in cells:
            self.polygon(face, [vertex(place) for place in cell])
        self.at[face] = known

    def lay_fill(self, face, surface, wires):
        """Points in rows inside the face, joined to its borders by triangles, and those paired into quads."""
        loops = [(self.nodes(wire, self.turn), self.traces(wire, self.turn)[:-1]) for wire in wires]
        for nodes, _ in loops:
            last = nodes.pop()
            if nodes[0] is None:
                nodes[0] = last      # a border that begins with a pole ends at it
            for _ in range(2):       # poles take the vertex beside them
                for k, vertex in enumerate(nodes):
                    if vertex is None:
                        nodes[k] = nodes[k - 1]
        steps, lines = self.lattices[face]
        scaled = [[(u / steps[0], v / steps[1]) for u, v in line] for _, line in loops]
        lines = [[at / step for at in line] for line, step in zip(lines, steps)]
        inner = points_inside(scaled, lines)
        if len(inner) > MOST_POLYGONS:
            raise ValueError("These rows give too many faces. Choose fewer segments.")
        if (triangles := triangulate(scaled, inner)) is None:
            self.unfilled.append(face)
            return
        nodes = [vertex for line, _ in loops for vertex in line]
        nodes += [self.add(xyz(surface.Value(u * steps[0], v * steps[1]))) for u, v in inner]
        self.at[face] = dict(zip(nodes, [*(at for _, line in loops for at in line),
                                         *((u * steps[0], v * steps[1]) for u, v in inner)]))
        cells, triangles = lattice_cells([at for line in scaled for at in line] + inner, lines, triangles)
        for cell in cells:
            self.polygon(face, [nodes[i] for i in cell])
        # By their place, not by vertex: a pole and the vertices of a seam have several places.
        triangles = [t for t in triangles if len({nodes[i] for i in t}) == 3]
        places = [at for _, line in loops for at in line] + [(u * steps[0], v * steps[1]) for u, v in inner]
        triangles = self.lie_down(surface, triangles, places, nodes)
        triangles = [[nodes[i] for i in triangle] for triangle in triangles]
        for piece in self.join(self.vertices, triangles, False):
            self.polygon(face, piece)

    def lie_down(self, surface, triangles, places, nodes):
        """A triangle between three points of a curved border can stand across the face: turn its edge to the triangle
        beside it. The corners are numbers of `places` and `nodes`, the vertices there."""
        owner = {pair: number for number, triangle in enumerate(triangles) for pair in pairs(triangle)}
        for number, triangle in enumerate(triangles):
            if not self.stands(surface, triangle, places, nodes):
                continue
            for a, b in pairs(triangle):
                other, beside = owner.get((b, a)), (b, a)
                if other is None:       # at a pole the triangle beside it can end at another of the pole's places
                    other, beside = next(((k, pair) for k, one in enumerate(triangles) for pair in pairs(one)
                                          if (nodes[pair[0]], nodes[pair[1]]) == (nodes[b], nodes[a])
                                          and (pair[0] == b) != (pair[1] == a)), (None, None))
                if other is None:
                    continue
                c = next(p for p in triangles[number] if p not in (a, b))
                d = next(p for p in triangles[other] if p not in beside)
                fresh = (c, a, d), (d, b, c)
                if nodes[c] == nodes[d] or any(turn_of(*(places[p] for p in one)) <= 0
                                               or self.stands(surface, one, places, nodes) for one in fresh):
                    continue
                for pair in (*pairs(triangles[number]), *pairs(triangles[other])):
                    owner.pop(pair, None)
                for at, one in zip((number, other), fresh):
                    triangles[at] = one
                    owner.update((pair, at) for pair in pairs(one))
                break
        return triangles

    def stands(self, surface, triangle, places, nodes):
        """Whether a triangle stands across the surface instead of lying along it."""
        a, b, c = (self.vertices[nodes[corner]] for corner in triangle)
        point, along_u, along_v = gp_Pnt(), gp_Vec(), gp_Vec()
        surface.D1(*(sum(axis) / 3 for axis in zip(*(places[corner] for corner in triangle))), point, along_u, along_v)
        facing = cross(sub(b, a), sub(c, a))
        ahead = cross(xyz(along_u), xyz(along_v))
        return dot(facing, ahead) < 0.3 * length(facing) * length(ahead)

    def steps(self, surface, line):
        """How far apart rows may be in the surface's two directions, in its own coordinates."""
        low, high = ([pick(axis) for axis in zip(*line)] for pick in (min, max))
        speeds, turns = [[], []], [[], []]
        for i in range(1, 8):
            for j in range(1, 8):
                at = [a + (b - a) * k / 8 for a, b, k in zip(low, high, (i, j))]
                for axis in (0, 1):
                    gap = (high[axis] - low[axis]) / 64
                    ways = []
                    for shift in (-gap, gap):
                        point, along = gp_Pnt(), [gp_Vec(), gp_Vec()]
                        surface.D1(at[0] + shift * (axis == 0), at[1] + shift * (axis == 1), point, *along)
                        ways.append(xyz(along[axis]))
                    speed = (length(ways[0]) + length(ways[1])) / 2
                    speeds[axis].append(speed)
                    if speed * gap > 1e-12:
                        turns[axis].append(angle_between(unit(ways[0]), unit(ways[1])) / (2 * gap * speed))
        found = []
        for axis in (0, 1):
            speed = max(speeds[axis]) or 1.0
            bend = max(turns[axis], default=0.0)
            # The same rule as for the edges: by the distance, but no more than `turn` segments on a full turn.
            step = 0.0
            if bend > 1e-12:
                step = (self.limits.step(bend) if self.limits
                        else max(sqrt(8 * self.sag / bend), 2 * pi / self.turn / bend))
            found.append([step, speed, (high[axis] - low[axis]) * speed])
        for one, other in (found, found[::-1]):
            longest = 3 * other[0] or max(one[2], other[2]) / 8
            if self.limits and self.limits.max_width:
                longest = min(longest, self.limits.max_width)
            one.append(min(one[0] or longest, longest, one[2] or longest))
        return [step / speed for _, speed, _, step in found]

    # ----- the result -----
    def refine(self, last):
        """More segments where a grid stands off its surface by more than the edges may, or where a border is so coarse
        that the face cannot be filled."""
        if self.unfilled:
            if last:
                raise ValueError(NO_ROWS)
            for face in self.unfilled:
                wires = self.layout[face - 1][2]
                for number in {side.number for wire in wires for side in wire if side.number} - set(self.pinned):
                    self.edges[number].count = min(MOST_SEGMENTS, self.edges[number].count * 2)
            return True
        if last:
            return False
        if self.folded:
            for face in self.folded:
                item = self.layout[face - 1]
                item[:] = ["fill", item[1], item[3]]
            return True
        wanted = {}
        for face, (grid, places) in self.grids.items():
            surface, sides = self.layout[face - 1][1:3]
            free = surface.GetType() not in ROUND
            worst = [0.0, 0.0, 0.0]     # across the columns, across the rows, in the middle of the quads
            columns, rows = len(grid) - 1, len(grid[0]) - 1

            def off(cells):
                count = len(cells)
                at = [sum(places[i][j][k] for i, j in cells) / count for k in (0, 1)]
                middle = mul((sum(self.vertices[grid[i][j]][0] for i, j in cells),
                              sum(self.vertices[grid[i][j]][1] for i, j in cells),
                              sum(self.vertices[grid[i][j]][2] for i, j in cells)), 1 / count)
                normal = gp_Vec(), gp_Vec()
                point = gp_Pnt()
                surface.D1(*at, point, *normal)
                return abs(dot(sub(middle, xyz(point)), unit(cross(xyz(normal[0]), xyz(normal[1])))))

            for i in range(columns + 1):
                for j in range(rows + 1):
                    if free and i < columns:
                        worst[0] = max(worst[0], off(((i, j), (i + 1, j))))
                    if free and j < rows:
                        worst[1] = max(worst[1], off(((i, j), (i, j + 1))))
                    if i < columns and j < rows:
                        a, b, c, d = (self.vertices[grid[p][q]] for p, q in ((i, j), (i+1, j), (i+1, j+1), (i, j+1)))
                        worst[2] = max(worst[2], abs(dot(sub(b, a), unit(cross(sub(c, a), sub(d, b))))))
            limit = 2 * self.sag
            for axis, count in ((0, columns), (1, rows)):
                bad = max(worst[axis], worst[2] / 2)
                if bad > limit:
                    share = min(4.0, max(1.25, sqrt(bad / limit)))
                    for side in (*sides[axis], *sides[axis + 2]):
                        if side.number and side.number not in self.pinned:
                            now = self.edges[side.number].count
                            wanted[side.number] = max(wanted.get(side.number, 0), min(ceil(now * share), self.turn * 4))
        grew = False
        for number, count in wanted.items():
            if count > self.edges[number].count:
                self.edges[number].count, grew = count, True
        return grew

    def check(self):
        """The mesh is closed wherever the body is."""
        border = set()
        for number, edge in self.edges.items():
            if self.used[number] != 2:
                border.update(frozenset(pair) for pair in zip(edge.nodes, edge.nodes[1:]))
        ways = Counter(pair for loop in self.polygons for pair in pairs(loop))
        for (a, b), count in ways.items():
            if (count != 1 or ways.get((b, a), 0) != 1) and frozenset((a, b)) not in border:
                raise ValueError(NOT_CLOSED if self.pinned else NO_ROWS)

    def handles(self):
        """What can be asked for on each CAD face. {"sides": the vertices along its four sides}, or where it has no
        four sides {"edges": [numbers, vertices] of each line of CAD edges that runs on without a corner}. A curved
        face of these has its rows as well: "lines": their numbers in the two directions, "borders": the vertices of
        the CAD edges that run in each of them.
        "at": the places for the numbers of the sides or edges, and "lines_at" for the two of the rows: on the CAD
        edges themselves, so that they stay where they are while the numbers change."""
        found = []
        for face, item in enumerate(self.layout, 1):
            if face in self.four:
                found.append({"sides": [[vertex for vertex in self.nodes(side) if vertex is not None]
                                        for side in self.four[face]],
                              "at": [self.middle(side) for side in self.four[face]]})
                continue
            wires = [item[2][0]] if item[0] == "cap" else [] if item[0] == "ball" else item[2]
            lines, seen = [], set()
            for line in (line for wire in wires for line in self.smooth_lines(wire)):
                line = [side for side in line if side.number not in seen]
                seen.update(side.number for side in line)
                if line:
                    lines.append(line)
            lines.sort(key=self.span, reverse=True)
            handle = {"edges": [[[side.number for side in line], self.nodes(line)] for line in lines],
                      "at": [self.middle(line) for line in lines]}
            if self.has_lines(face) and any(counts := self.line_counts(face)):
                borders = self.borders(face)
                handle.update(lines=counts, borders=[[self.nodes([side]) for side in sides] for sides in borders],
                              lines_at=[self.middle([max(sides, key=lambda side: self.span([side]))]) if sides else None
                                        for sides in borders])
            found.append(handle)
        return found

    def smooth_lines(self, wire):
        """The sides of a wire in lines that run on without a corner. The seam of a round face is a line of its own."""
        numbers = Counter(side.number for side in wire)
        joints = self.joints(wire)
        ends = [k for k, side in enumerate(wire) if not side.number or not wire[k - 1].number
                or joints[k] >= CORNER or max(numbers[side.number], numbers[wire[k - 1].number]) > 1]
        if not ends:
            return [wire]
        lines = [[wire[(a + k) % len(wire)] for k in range((b - a) % len(wire) or len(wire))]
                 for a, b in zip(ends, ends[1:] + ends[:1])]
        return [line for line in lines if line[0].number]

    def borders(self, face):
        """The CAD edges around a face, by the direction in which each one runs."""
        ways, found = self.border_ways(face)[0], ([], [])
        for side in {side.number: side for wire in self.layout[face - 1][2] for side in wire if side.number}.values():
            found[ways[side.number][0]].append(side)
        return found

    def span(self, sides):
        """The length of these sides together, on the CAD edges."""
        return sum(self.edges[side.number].length for side in sides if side.number)

    def middle(self, sides):
        """The point halfway along these sides, on the CAD edges; None on a pole."""
        way = self.span(sides) / 2
        for side in sides:
            if side.number:
                edge = self.edges[side.number]
                if way <= edge.length * (1 + 1e-9):
                    way = way if side.forward else edge.length - way
                    return xyz(edge.curve.Value(GCPnts_AbscissaPoint(edge.curve, way, edge.first).Parameter()))
                way -= edge.length
        return None

    def triangles(self):
        """The triangles of each polygon."""
        return [split_polygon(self.vertices, loop) for loop in self.polygons]


def split_polygon(vertices, loop):
    points = [vertices[vertex] for vertex in loop]
    normal = (0.0, 0.0, 0.0)
    for a, b in zip(points[1:], points[2:]):
        normal = add(normal, cross(sub(a, points[0]), sub(b, points[0])))
    normal = unit(normal)
    if len(loop) == 3:
        return [tuple(loop)]
    if len(loop) == 4:
        # Along the shorter diagonal, unless one of the two would stand across the other or turn over.
        def fits(cut):
            facing = [cross(sub(points[b], points[a]), sub(points[c], points[a])) for a, b, c in cut]
            return all(dot(one, normal) > 0.3 * length(one) for one in facing)
        cuts = [((0, 1, 2), (0, 2, 3)), ((0, 1, 3), (1, 2, 3))]
        if length(sub(points[1], points[3])) < length(sub(points[0], points[2])):
            cuts.reverse()
        cut = next(filter(fits, cuts), cuts[0])
        return [tuple(loop[i] for i in piece) for piece in cut]
    one = unit(cross(normal, (1.0, 0.0, 0.0) if abs(normal[0]) < 0.7 else (0.0, 1.0, 0.0)))
    two = cross(normal, one)
    flat = [(dot(sub(point, points[0]), one), dot(sub(point, points[0]), two)) for point in points]
    found = triangulate([flat])
    if found is None or len(found) != len(loop) - 2:
        found = clip_ears(flat)
    return [tuple(loop[i] for i in piece) for piece in found]


def hollow(line):
    """Whether a flat loop, given counterclockwise, has a corner that points inwards."""
    return any(turn_of(a, b, c) < -1e-6 * ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2 + (c[0] - b[0]) ** 2
                                           + (c[1] - b[1]) ** 2)
               for a, b, c in zip((line[-1], *line), line, (*line[1:], line[0])))


def folded(places):
    """How many corners of a grid's cells turn the wrong way."""
    turns = []
    for one, two in zip(places, places[1:]):
        for j in range(len(one) - 1):
            cell = one[j], two[j], two[j + 1], one[j + 1]
            turns += [turn_of(cell[k - 1], cell[k], cell[(k + 1) % 4]) for k in range(4)]
    least = 1e-6 * max(map(abs, turns), default=0)
    return min(sum(turn > least for turn in turns), sum(turn < -least for turn in turns))


def turn_of(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def clip_ears(points):
    """Triangles of a polygon given counterclockwise."""
    left, found = list(range(len(points))), []
    while len(left) > 3:
        best = None
        for k in range(len(left)):
            a, b, c = left[k - 1], left[k], left[(k + 1) % len(left)]
            area = turn_of(points[a], points[b], points[c])
            if area <= 0:
                continue
            if any(p not in (a, b, c) and turn_of(points[a], points[b], points[p]) >= 0
                   and turn_of(points[b], points[c], points[p]) >= 0
                   and turn_of(points[c], points[a], points[p]) >= 0 for p in left):
                continue
            around = sum((points[p][0] - points[q][0]) ** 2 + (points[p][1] - points[q][1]) ** 2
                         for p, q in ((a, b), (b, c), (c, a)))
            if best is None or area / around > best[0]:
                best = area / around, k
        k = best[1] if best else 0
        found.append((left[k - 1], left[k], left[(k + 1) % len(left)]))
        left.pop(k)
    return [*found, tuple(left)]


def triangulate(loops, inner=()):
    """Triangles between flat loops (the outer one first, holes the other way round) and points inside them, as numbers
    in the order given; None when the loops cross. Every point is used and none is added."""
    points = [at for loop in loops for at in loop] + list(inner)
    # Moved to the origin and to one size, so tolerances mean the same for every face.
    low, high = ([pick(axis) for axis in zip(*loops[0])] for pick in (min, max))
    scale = 1000 / (max(b - a for a, b in zip(low, high)) or 1)
    points = [((x - low[0]) * scale, (y - low[1]) * scale) for x, y in points]
    numbers = {}
    for number, (x, y) in enumerate(points):
        if numbers.setdefault((round(x, 5), round(y, 5)), number) != number:
            return None
    wires, start = [], 0
    for loop in loops:
        polygon = BRepBuilderAPI_MakePolygon()
        for x, y in points[start:start + len(loop)]:
            polygon.Add(gp_Pnt(x, y, 0))
        polygon.Close()
        if len(loop) < 3 or not polygon.IsDone():
            return None
        wires.append(polygon.Wire())
        start += len(loop)
    maker = BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), wires[0], True)
    for wire in wires[1:]:
        maker.Add(wire)
    if not maker.IsDone():
        return None
    face = maker.Face()
    BRepMesh_IncrementalMesh(face, 1000.0, False, 1.5, False)
    mesh = BRep_Tool.Triangulation_s(face, TopLoc_Location())
    if mesh is None:
        return None
    nodes = []
    for number in range(1, mesh.NbNodes() + 1):
        point = mesh.Node(number)
        nodes.append(numbers.get((round(point.X(), 5), round(point.Y(), 5))))
    found, area = [], 0.0
    for number in range(1, mesh.NbTriangles() + 1):
        triangle = [nodes[node - 1] for node in mesh.Triangle(number).Get()]
        if None in triangle:
            return None
        turn = turn_of(*(points[node] for node in triangle))
        area += abs(turn)
        found.append(tuple(triangle if turn >= 0 else triangle[::-1]))
    start, expected = 0, 0.0
    for loop in loops:
        line = points[start:start + len(loop)]
        expected += sum(a[0] * b[1] - b[0] * a[1] for a, b in pairs(line))
        start += len(loop)
    if len({node for triangle in found for node in triangle}) != start or abs(area - expected) > 1e-6 * abs(expected):
        return None
    return insert_points(points, found, start) if inner else found


def insert_points(points, triangles, first):
    """Put the points from number `first` on into the triangles, each time turning edges between two triangles so that
    these stay well shaped (Delaunay). The outer edges of the triangles stay."""
    items = {number: triangle for number, triangle in enumerate(triangles)}
    owner = {pair: number for number, triangle in items.items() for pair in pairs(triangle)}
    fresh = len(items)

    def put(*triangle):
        nonlocal fresh
        items[fresh] = triangle
        for pair in pairs(triangle):
            owner[pair] = fresh
        fresh += 1

    def drop(number):
        for pair in pairs(items.pop(number)):
            del owner[pair]

    def within(a, b, c, d):
        """Whether d lies in the circle around the triangle."""
        (ax, ay), (bx, by), (cx, cy) = ((points[p][0] - points[d][0], points[p][1] - points[d][1]) for p in (a, b, c))
        first, second, third = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
        value = (ax * (by * third - second * cy) - ay * (bx * third - second * cx) + first * (bx * cy - by * cx))
        return value > 1e-9 * (first + second + third) ** 2

    def settle(waiting):
        while waiting:
            a, b = waiting.pop()
            one, two = owner.get((a, b)), owner.get((b, a))
            if one is None or two is None:
                continue
            c = next(p for p in items[one] if p not in (a, b))
            d = next(p for p in items[two] if p not in (a, b))
            if (within(a, b, c, d) and turn_of(points[c], points[a], points[d]) > 0
                    and turn_of(points[d], points[b], points[c]) > 0):
                drop(one)
                drop(two)
                put(c, a, d)
                put(d, b, c)
                waiting += [(a, d), (d, b), (b, c), (c, a)]

    settle(list(owner))
    at = next(iter(items))
    # A few points spread over the face first, then ever more between them: the least turning of edges.
    order = Random(1)
    for number in sorted(range(first, len(points)), key=lambda number: (int(log2(max(order.random(), 1e-6))), number)):
        point = points[number]
        if at not in items:
            at = fresh - 1
        for _ in range(4 * len(items)):      # walk towards the point
            pair = min(pairs(items[at]), key=lambda pair: turn_of(points[pair[0]], points[pair[1]], point))
            if turn_of(points[pair[0]], points[pair[1]], point) >= 0 or pair[::-1] not in owner:
                break
            at = owner[pair[::-1]]
        if min(turn_of(points[a], points[b], point) for a, b in pairs(items[at])) < -1e-7:
            # The way was blocked by a hole.
            at = next((k for k, triangle in items.items()
                       if min(turn_of(points[a], points[b], point) for a, b in pairs(triangle)) >= -1e-7), None)
            if at is None:
                return None
        a, b, c = items[at]
        flat = next((pair for pair in ((a, b), (b, c), (c, a))
                     if turn_of(points[pair[0]], points[pair[1]], point) < 1e-7), None)
        if flat is None:
            drop(at)
            for pair in ((a, b), (b, c), (c, a)):
                put(*pair, number)
            waiting = [(a, b), (b, c), (c, a)]
        else:                                # on the edge between two triangles
            a, b = flat
            other = owner.get((b, a))
            if other is None:
                return None
            c = next(p for p in items[at] if p not in (a, b))
            d = next(p for p in items[other] if p not in (a, b))
            drop(at)
            drop(other)
            waiting = [(b, c), (c, a), (a, d), (d, b)]
            for pair in waiting:
                put(*pair, number)
        settle(waiting)
        at = fresh - 1
    return list(items.values())


def points_inside(loops, lines):
    """The crossings of the lattice's lines inside the loops, not too near to their borders."""
    if len(lines[0]) * len(lines[1]) > MOST_POLYGONS:
        raise ValueError("These rows give too many faces. Choose fewer segments.")
    walls = [pair for loop in loops for pair in pairs(loop)]
    found = []
    for y in lines[1]:
        crossings = sorted(a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
                           for a, b in walls if (a[1] > y) != (b[1] > y))
        near = [(a, b) for a, b in walls if min(a[1], b[1]) - CLEAR < y < max(a[1], b[1]) + CLEAR]
        for start, end in zip(crossings[::2], crossings[1::2]):
            for x in lines[0]:
                if start < x < end and all(apart((x, y), a, b) > CLEAR for a, b in near):
                    found.append((x, y))
    return found


def lattice_cells(points, lines, triangles):
    """(the lattice's cells made of two triangles, the other triangles)"""
    places = {(round(x, 5), round(y, 5)): number for number, (x, y) in enumerate(points)}
    left, cells = {frozenset(triangle): triangle for triangle in triangles}, []
    for x, right in zip(lines[0], lines[0][1:]):
        for y, top in zip(lines[1], lines[1][1:]):
            cell = [places.get((round(a, 5), round(b, 5))) for a, b in ((x, y), (right, y), (right, top), (x, top))]
            if None in cell:
                continue
            a, b, c, d = cell
            for halves in (((a, b, c), (a, c, d)), ((a, b, d), (b, c, d))):
                halves = [frozenset(half) for half in halves]
                if all(half in left for half in halves):
                    for half in halves:
                        del left[half]
                    cells.append(cell)
                    break
    return cells, [*left.values()]


def apart(point, a, b):
    """The distance of a point from the line between a and b."""
    x, y = b[0] - a[0], b[1] - a[1]
    along = ((point[0] - a[0]) * x + (point[1] - a[1]) * y) / ((x * x + y * y) or 1)
    along = max(0.0, min(1.0, along))
    return sqrt((point[0] - a[0] - along * x) ** 2 + (point[1] - a[1] - along * y) ** 2)


def cut_holes(loops):
    """A flat polygon with holes as polygons without: each hole is joined to the rest at two places, so the piece
    around it becomes two. Loops are (vertices, places in the plane), the outer one first; None when that fails."""
    where = {vertex: at for nodes, line in loops for vertex, at in zip(nodes, line)}
    if len(where) != sum(len(nodes) for nodes, _ in loops):
        return None
    walls = [pair for _, line in loops for pair in pairs(line)]
    border = len(walls)
    size = max(b - a for a, b in ((min(axis), max(axis)) for axis in zip(*loops[0][1])))
    near = size * size * 1e-9

    def crosses(a, b, c, d):
        if a in (c, d) or b in (c, d):
            shared, own = (a, b) if a in (c, d) else (b, a)
            other = d if shared == c else c
            ahead = (other[0] - shared[0]) * (own[0] - shared[0]) + (other[1] - shared[1]) * (own[1] - shared[1])
            return ahead > 0 and abs(turn_of(a, b, other)) <= near
        return (turn_of(a, b, c) * turn_of(a, b, d) <= 0) and (turn_of(c, d, a) * turn_of(c, d, b) <= 0)

    def inside(x, y, lines):
        hit = False
        for a, b in lines:
            if (a[1] > y) != (b[1] > y) and x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]:
                hit = not hit
        return hit

    def path(loop, first, last):
        at = loop.index(first)
        loop = loop[at:] + loop[:at]
        return loop[:loop.index(last) + 1]

    def cuts(hole, piece):
        """Two short straight cuts on opposite sides of the hole."""
        if not inside(*where[hole[0]], list(pairs([where[vertex] for vertex in piece]))):
            return None      # it may still see corners this piece shares with its own
        middle = [sum(where[vertex][k] for vertex in hole) / len(hole) for k in (0, 1)]
        near_first = sorted(((where[i][0] - where[j][0]) ** 2 + (where[i][1] - where[j][1]) ** 2, i, j)
                            for i in hole for j in piece)
        first = None
        for _, i, j in near_first:
            a, b = where[i], where[j]
            if first is not None:
                c = where[first[0]]
                if i == first[0] or j == first[1] or ((a[0] - middle[0]) * (c[0] - middle[0])
                                                      + (a[1] - middle[1]) * (c[1] - middle[1])) >= 0:
                    continue
            if any(crosses(a, b, c, d) for c, d in walls) or not inside(
                    (a[0] + b[0]) / 2, (a[1] + b[1]) / 2, walls[:border]):
                continue
            if first is not None:
                if crosses(a, b, where[first[0]], where[first[1]]):
                    continue
                return first, (i, j)
            first = i, j
        return None

    pieces, holes = [list(loops[0][0])], [list(nodes) for nodes, _ in loops[1:]]
    while holes:
        for hole in holes:
            found = next(((k, two) for k, piece in enumerate(pieces) if (two := cuts(hole, piece))), None)
            if found:
                break
        else:
            return None
        k, ((i, j), (m, n)) = found
        piece = pieces[k]
        # The piece and the hole run opposite ways, so both parts keep the direction of the face.
        pieces[k:k + 1] = [path(piece, j, n) + path(hole, m, i), path(piece, n, j) + path(hole, i, m)]
        walls += [(where[i], where[j]), (where[m], where[n])]
        holes.remove(hole)
    return pieces
