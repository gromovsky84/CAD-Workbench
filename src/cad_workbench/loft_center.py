# SPDX-License-Identifier: GPL-3.0-or-later
"""Loft along a center line: the sections travel along a curve that runs through them, and the sides bend with it.

Runs inside the CAD engine's Python (OCP, no numpy). Every section is described in a frame that rides on the center
line without twisting. Between two sections those local shapes blend, and the frame carries the blend along the line,
so a tube stays as thick in a bend as on the straight. Each smooth run between two corners becomes one face."""

import math

from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCP.BRepTools import BRepTools_WireExplorer
from OCP.GCPnts import GCPnts_AbscissaPoint
from OCP.Geom import Geom_BSplineCurve, Geom_BSplineSurface, Geom_TrimmedCurve
from OCP.GeomAdaptor import GeomAdaptor_Curve
from OCP.GeomConvert import GeomConvert, GeomConvert_CompCurveToBSplineCurve
from OCP.GeomFill import GeomFill_Profiler
from OCP.TopAbs import TopAbs_REVERSED
from OCP.collections import Array1_double, Array1_gp_Pnt, Array1_int, Array2_double, Array2_gp_Pnt
from OCP.gp import gp_Pnt, gp_Vec

CORNER_ANGLE = math.radians(2.0)   # curves meeting at more than this have a corner there
JOIN_TOLERANCE = 0.001             # mm between the ends of a contour's pieces
SPAN_STEPS = 256                   # frames computed between two sections, for every half turn of the line
MOST_STEPS = 4096
FIRST_ROWS = 8                     # rows of poles between two sections, doubled until the surface is close enough
CLOSENESS = 1e-6                   # how closely, as a part of the Loft's size
WORST = 1e-4                       # further off than this the Loft is refused
LOOP_SAMPLES = 360
SEAM_ANGLE = math.radians(0.02)    # a sharper seam on a round Loft would show in the shading


def sub(a, b):
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def add(a, b, factor=1.0):
    return a[0] + b[0] * factor, a[1] + b[1] * factor, a[2] + b[2] * factor


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


def length(a):
    return math.sqrt(dot(a, a))


def unit(a):
    size = length(a)
    return (a[0] / size, a[1] / size, a[2] / size) if size > 1e-12 else (0.0, 0.0, 0.0)


def xyz(point):
    return point.X(), point.Y(), point.Z()


# --- Contours

def wire_curves(wire):
    """The curves of a wire in order, each running along it."""
    curves, explorer = [], BRepTools_WireExplorer(wire)
    while explorer.More():
        edge = explorer.Current()
        if not BRep_Tool.Degenerated_s(edge):
            adaptor = BRepAdaptor_Curve(edge)
            curve = Geom_TrimmedCurve(BRep_Tool.Curve_s(edge, 0.0, 0.0), adaptor.FirstParameter(), adaptor.LastParameter())
            if edge.Orientation() == TopAbs_REVERSED:
                curve.Reverse()
            curves.append(curve)
        explorer.Next()
    if not curves:
        raise ValueError("A Loft section has no edges.")
    return curves


def joined(curves):
    """One B-spline through curves that continue each other."""
    if len(curves) == 1:
        return GeomConvert.CurveToBSplineCurve_s(curves[0])
    combined = GeomConvert_CompCurveToBSplineCurve(curves[0])
    for curve in curves[1:]:
        if not combined.Add(curve, JOIN_TOLERANCE, True):
            raise ValueError("A Loft curve has disconnected segments.")
    return combined.BSplineCurve()


def has_corner(before, after):
    spot, arrive, leave = gp_Pnt(), gp_Vec(), gp_Vec()
    before.D1(before.LastParameter(), spot, arrive)
    after.D1(after.FirstParameter(), spot, leave)
    if arrive.Magnitude() < 1e-12 or leave.Magnitude() < 1e-12:
        return True
    return arrive.Angle(leave) > CORNER_ANGLE


def smooth_runs(curves, closed):
    """The curves joined into one B-spline between every two corners, and whether a closed contour has no corner."""
    corners = [index for index in range(1, len(curves)) if has_corner(curves[index - 1], curves[index])]
    if closed:
        if has_corner(curves[-1], curves[0]):
            corners.insert(0, 0)
        if not corners:
            return [joined(curves)], True
        curves = curves[corners[0]:] + curves[:corners[0]]
        corners = [index - corners[0] for index in corners[1:]]
    limits = [0, *corners, len(curves)]
    return [joined(curves[a:b]) for a, b in zip(limits, limits[1:])], False


class Contour:
    """A section: B-spline runs between its corners, and places along it measured as a length from its start."""

    def __init__(self, wire):
        self.closed = wire.Closed()
        self.runs, self.smooth = smooth_runs(wire_curves(wire), self.closed)
        self.measure()

    def measure(self):
        self.adaptors = [GeomAdaptor_Curve(run) for run in self.runs]
        self.lengths = [GCPnts_AbscissaPoint.Length_s(adaptor) for adaptor in self.adaptors]
        if min(self.lengths) < 1e-9:
            raise ValueError("A Loft section has no length.")
        self.starts = [sum(self.lengths[:index]) for index in range(len(self.lengths) + 1)]
        self.total = self.starts[-1]
        # The places every other section must have a break at too.
        self.corners = [] if self.smooth else self.starts[:-1] if self.closed else self.starts[1:-1]

    def reverse(self):
        for run in self.runs:
            run.Reverse()
        self.runs.reverse()
        self.measure()

    def parameter(self, place):
        """(run, parameter) at a length along the contour."""
        index = max(0, min(len(self.runs) - 1, next((i for i, start in enumerate(self.starts) if start > place),
                                                    len(self.runs)) - 1))
        adaptor, along = self.adaptors[index], place - self.starts[index]
        if along <= 0:
            return index, adaptor.FirstParameter()
        if along >= self.lengths[index]:
            return index, adaptor.LastParameter()
        return index, GCPnts_AbscissaPoint(adaptor, along, adaptor.FirstParameter()).Parameter()

    def point(self, place):
        index, parameter = self.parameter(place % self.total if self.closed else place)
        return xyz(self.adaptors[index].Value(parameter))

    def samples(self):
        count = LOOP_SAMPLES if self.closed else LOOP_SAMPLES - 1
        places = [self.total * index / count for index in range(LOOP_SAMPLES)]
        points = []
        for adaptor, start, size in zip(self.adaptors, self.starts, self.lengths):
            parameter, reached = adaptor.FirstParameter(), 0.0
            for place in places[len(points):]:
                along = place - start
                if along > size * (1 + 1e-9):
                    break
                if along >= size * (1 - 1e-9):
                    parameter = adaptor.LastParameter()
                elif along > reached:
                    parameter = GCPnts_AbscissaPoint(adaptor, along - reached, parameter).Parameter()
                reached = along
                points.append(xyz(adaptor.Value(parameter)))
        return places[:len(points)], points

    def between(self, first, last):
        """The B-spline from one place to another; `last` may lie past the end of a closed contour."""
        slack, pieces = self.total * 1e-7, []
        for turn in (0, 1) if self.closed else (0,):
            for index, start in enumerate(self.starts[:-1]):
                a = max(first, start + turn * self.total)
                b = min(last, self.starts[index + 1] + turn * self.total)
                if b - a <= slack:
                    continue
                run, adaptor = self.runs[index], self.adaptors[index]
                low, high = adaptor.FirstParameter(), adaptor.LastParameter()
                begin, end = a - turn * self.total - start, b - turn * self.total - start
                u = low if begin <= slack else GCPnts_AbscissaPoint(adaptor, begin, low).Parameter()
                v = high if end >= self.lengths[index] - slack else GCPnts_AbscissaPoint(adaptor, end, low).Parameter()
                pieces.append(Geom_TrimmedCurve(run, u, v))
        return joined(pieces)


def polygon_normal(points):
    """Twice the area vector of a polygon."""
    total = (0.0, 0.0, 0.0)
    origin = points[0]
    for a, b in zip(points[1:], points[2:]):
        total = add(total, cross(sub(a, origin), sub(b, origin)))
    return total


# --- The center line

class CenterLine:
    def __init__(self, wire):
        if wire.Closed():
            raise ValueError("The Loft's center line must be an open curve.")
        runs, _ = smooth_runs(wire_curves(wire), False)
        if len(runs) > 1:
            raise ValueError("The Loft's center line has a corner. Round it or draw the line as a smooth curve.")
        self.adaptor = GeomAdaptor_Curve(runs[0])
        self.low, self.high = self.adaptor.FirstParameter(), self.adaptor.LastParameter()
        self.total = GCPnts_AbscissaPoint.Length_s(self.adaptor)
        if self.total < 1e-6:
            raise ValueError("The Loft's center line has no length.")
        count = 400
        self.places = [self.total * index / count for index in range(count + 1)]
        self.points = [xyz(point) for point, _ in self.walk(self.places)]

    def walk(self, places):
        """(point, unit tangent) at growing lengths along the line."""
        found, parameter, reached = [], self.low, 0.0
        for place in places:
            if place >= self.total * (1 - 1e-12):
                parameter = self.high
            elif place > reached:
                parameter = GCPnts_AbscissaPoint(self.adaptor, place - reached, parameter).Parameter()
            reached = place
            point, direction = gp_Pnt(), gp_Vec()
            self.adaptor.D1(parameter, point, direction)
            if direction.Magnitude() < 1e-12:   # a handle of no length at an end: look just beside it
                step = (self.high - self.low) * 1e-5
                a = self.adaptor.Value(max(self.low, parameter - step))
                direction = gp_Vec(a, self.adaptor.Value(min(self.high, parameter + step)))
            found.append((point, unit(xyz(direction))))
        return found

    def steps(self):
        """How many frames to compute between two sections: more on a line that winds."""
        directions = [unit(sub(b, a)) for a, b in zip(self.points, self.points[1:])]
        turn = sum(math.acos(max(-1.0, min(1.0, dot(a, b)))) for a, b in zip(directions, directions[1:]))
        steps = SPAN_STEPS
        while steps < MOST_STEPS and steps * math.pi < SPAN_STEPS * turn:
            steps *= 2
        return steps

    def refine(self, value, a, b):
        """The place between a and b where `value` (of a point) changes sign."""
        start = value(xyz(self.walk([a])[0][0]))
        for _ in range(50):
            middle = (a + b) / 2
            reached = value(xyz(self.walk([middle])[0][0]))
            if (reached < 0) == (start < 0):
                a = middle
            else:
                b = middle
        return (a + b) / 2

    def station(self, center, normal, size):
        """The place on the line where a section stands: where the line crosses its plane, else the nearest place."""
        if length(normal) > 0.5:
            def height(point):
                return dot(sub(point, center), normal)

            heights = [height(point) for point in self.points]
            slack = 1e-3 * size
            crossings = [index if abs(heights[index]) <= slack else None for index in (0, -1)]
            places = [self.places[index] for index in crossings if index is not None]
            places += [self.refine(height, self.places[index], self.places[index + 1])
                       for index in range(len(heights) - 1) if (heights[index] < 0) != (heights[index + 1] < 0)]
            if places:
                return min(places, key=lambda place: length(sub(xyz(self.walk([place])[0][0]), center)))
        gaps = [length(sub(point, center)) for point in self.points]
        index = min(range(len(gaps)), key=gaps.__getitem__)
        low, high = self.places[max(0, index - 1)], self.places[min(len(gaps) - 1, index + 1)]
        for _ in range(60):   # golden enough: thirds
            a, b = low + (high - low) / 3, high - (high - low) / 3
            near_a, near_b = (length(sub(xyz(self.walk([place])[0][0]), center)) for place in (a, b))
            low, high = (low, b) if near_a <= near_b else (a, high)
        return (low + high) / 2

    def frames(self, places):
        """(origin, x, y, tangent) at every place, turning no more than the line itself does (double reflection)."""
        walked = [(xyz(point), tangent) for point, tangent in self.walk(places)]
        tangent = walked[0][1]
        axis = min(range(3), key=lambda i: abs(tangent[i]))
        side = unit(cross(tangent, tuple(float(i == axis) for i in range(3))))
        frames = [(walked[0][0], side, cross(tangent, side), tangent)]
        for (a, before), (b, after) in zip(walked, walked[1:]):
            step = sub(b, a)
            square = dot(step, step)
            if square > 1e-24:
                turned = add(side, step, -2 * dot(step, side) / square)
                leaning = add(before, step, -2 * dot(step, before) / square)
                change = sub(after, leaning)
                if (square := dot(change, change)) > 1e-24:
                    turned = add(turned, change, -2 * dot(change, turned) / square)
                side = unit(add(turned, after, -dot(turned, after)))
            frames.append((b, side, cross(after, side), after))
        return frames


# --- Which corner of one section faces which corner of another

class Shape:
    """A section laid flat across the center line, its middle at zero and its size one."""

    def __init__(self, contour, frame):
        origin, x, y, tangent = frame
        self.contour = contour
        self.places, points = contour.samples()
        local = [tuple(dot(sub(point, origin), axis) for axis in (x, y, tangent)) for point in points]
        self.normal = unit(polygon_normal(local)) if contour.closed else (0.0, 0.0, 0.0)
        if self.normal[2] < 0 and contour.closed:   # every closed section runs the same way round
            contour.reverse()
            self.places, points = contour.samples()
            local = [tuple(dot(sub(point, origin), axis) for axis in (x, y, tangent)) for point in points]
            self.normal = unit(polygon_normal(local))
        self.frame = frame
        self.middle = tuple(sum(point[i] for point in local) / len(local) for i in range(3))
        self.size = max(math.sqrt(sum(dot(d, d) for d in (sub(p, self.middle) for p in local)) / len(local)), 1e-9)
        self.flat = [self.lay(point) for point in local]

    def lay(self, point):
        point = sub(point, self.middle)
        n = self.normal
        if length(n) > 0.5 and n[2] > -0.999:   # the smallest turn that takes the section's normal to the line
            v = n[1], -n[0], 0.0
            turned = cross(v, point)
            point = add(add(point, turned), cross(v, turned), 1 / (1 + n[2]))
        return point[0] / self.size, point[1] / self.size

    def at(self, place):
        origin, x, y, tangent = self.frame
        point = sub(self.contour.point(place), origin)
        return self.lay((dot(point, x), dot(point, y), dot(point, tangent)))


def gap(a, b):
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


def facing(reference, others):
    """For each of `others` (points in order) the number of its own `reference` point, in order: closest overall."""
    count, extra = len(others), len(reference) - len(others)
    best = [[math.inf] * (extra + 1) for _ in range(count)]
    came = [[0] * (extra + 1) for _ in range(count)]
    for j, point in enumerate(others):
        lowest, source = (0.0, 0) if j == 0 else (math.inf, 0)
        for skip in range(extra + 1):
            if j and best[j - 1][skip] < lowest:
                lowest, source = best[j - 1][skip], skip
            best[j][skip] = lowest + gap(point, reference[j + skip])
            came[j][skip] = source
    skip = min(range(extra + 1), key=best[-1].__getitem__)
    total, numbers = best[-1][skip], []
    for j in range(count - 1, -1, -1):
        numbers.append(j + skip)
        skip = came[j][skip]
    return total, numbers[::-1]


def angles(points):
    """The turn round the middle at each point, growing without jumps."""
    found = [math.atan2(points[0][1], points[0][0])]
    for x, y in points[1:]:
        step = (math.atan2(y, x) - found[-1] + math.pi) % (2 * math.pi) - math.pi
        found.append(found[-1] + step)
    return found


def filled(known, breaks):
    """Breaks with no corner of their own stand between the known ones as they do on the reference section.
    `known`: number of a break -> its place here; the numbers and places grow, the last closing the contour."""
    numbers = sorted(known)
    for a, b in zip(numbers, numbers[1:]):
        for number in range(a + 1, b):
            share = (breaks[number] - breaks[a]) / (breaks[b] - breaks[a])
            known[number] = known[a] + (known[b] - known[a]) * share
    return [known[number] for number in sorted(known)]


def matched_breaks(shapes, closed):
    """For every section the places it is split at, so that the pieces with one number face each other."""
    lead = max(shapes, key=lambda shape: len(shape.contour.corners))
    total = lead.contour.total
    if closed:
        breaks = lead.contour.corners or [0.0]
        cyclic = [*breaks, *(place + total for place in breaks), breaks[0] + 2 * total]
    else:
        breaks = [0.0, *lead.contour.corners, total]
    marks = [lead.at(place) for place in breaks]
    found = []
    for shape in shapes:
        contour = shape.contour
        if shape is lead:
            found.append([*breaks, breaks[0] + total] if closed else breaks)
        elif not closed:
            def matched():
                corners = [shape.at(place) for place in contour.corners]
                cost, numbers = facing(marks[1:-1], corners) if corners else (0.0, [])
                cost += gap(marks[0], shape.at(0.0)) + gap(marks[-1], shape.at(contour.total))
                return cost, numbers

            cost, numbers = matched()
            contour.reverse()
            if (turned := matched())[0] < cost:
                numbers = turned[1]
            else:
                contour.reverse()
            known = {0: 0.0, len(breaks) - 1: contour.total}
            known.update((number + 1, place) for number, place in zip(numbers, contour.corners))
            found.append(filled(known, breaks))
        elif contour.corners:
            corners = [shape.at(place) for place in contour.corners]
            _, first, numbers = min(facing_from(marks, corners, first) for first in range(len(marks)))
            known = {first + number: place for number, place in zip(numbers, contour.corners)}
            known[first + len(marks)] = contour.corners[0] + contour.total
            loop = filled(known, cyclic)[:-1]
            loop = loop[-first:] + loop[:-first] if first else loop   # from the lead's first break on
            loop = [place if place >= loop[0] else place + contour.total for place in loop]
            laps = math.floor(loop[0] / contour.total) * contour.total
            found.append([*(place - laps for place in loop), loop[0] - laps + contour.total])
        else:
            found.append(facing_angles(shape, marks, breaks, total))
    return found


def facing_from(marks, corners, first):
    """(cost, first, numbers counted from `first`) when the first corner faces the mark `first`."""
    cost, numbers = facing(marks[first + 1:] + marks[:first], corners[1:]) if len(corners) > 1 else (0.0, [])
    return cost + gap(corners[0], marks[first]), first, [0, *(number + 1 for number in numbers)]


def facing_angles(shape, marks, breaks, total):
    """Places on a contour without corners that lie in the same direction from the middle as the marks."""
    contour = shape.contour
    turns = angles(shape.flat)
    turns.append(turns[0] + 2 * math.pi)
    places = [*shape.places, contour.total]
    wanted = angles(marks)
    rising = all(b > a for a, b in zip(turns, turns[1:])) and turns[-2] - turns[0] > math.pi
    around = all(b > a for a, b in zip(wanted, wanted[1:])) and wanted[-1] - wanted[0] < 2 * math.pi

    def place_at(turn):
        laps = math.floor((turn - turns[0]) / (2 * math.pi))
        turn -= laps * 2 * math.pi
        index = max(0, min(len(places) - 2, next((i for i, t in enumerate(turns) if t > turn), len(turns)) - 1))
        share = (turn - turns[index]) / (turns[index + 1] - turns[index])
        return places[index] + (places[index + 1] - places[index]) * share + laps * contour.total

    if rising and around:
        found = [place_at(turn) for turn in wanted]
    else:   # a contour that doubles back round its middle: the nearest place, then equal shares of the length
        nearest = min(range(len(shape.flat)), key=lambda i: gap(shape.flat[i], marks[0]))
        found = [shape.places[nearest] + (place - breaks[0]) / total * contour.total for place in breaks]
    laps = math.floor(found[0] / contour.total) * contour.total
    found = [place - laps for place in found]
    return [*found, found[0] + contour.total]


# --- The surface

def same_poles(curves):
    """Curves brought to one degree and one set of knots: (degree, knots, multiplicities, poles and weights of each)."""
    profiler = GeomFill_Profiler()
    for curve in curves:
        knots = Array1_double(1, curve.NbKnots())
        low, high = curve.FirstParameter(), curve.LastParameter()
        for index in range(1, curve.NbKnots() + 1):
            knots.SetValue(index, (curve.Knot(index) - low) / (high - low))
        curve.SetKnots(knots)
        profiler.AddCurve(curve)
    profiler.Perform(1e-9)
    knots, multiplicities = Array1_double(1, profiler.NbKnots()), Array1_int(1, profiler.NbKnots())
    profiler.KnotsAndMults(knots, multiplicities)
    rows = []
    for index in range(1, len(curves) + 1):
        poles, weights = Array1_gp_Pnt(1, profiler.NbPoles()), Array1_double(1, profiler.NbPoles())
        profiler.Poles(index, poles)
        profiler.Weights(index, weights)
        rows.append([(xyz(poles.Value(k)), weights.Value(k)) for k in range(1, profiler.NbPoles() + 1)])
    return profiler.Degree(), knots, multiplicities, rows


def second_derivatives(places, values):
    """Of the natural cubic spline through the values."""
    count = len(places)
    result, upper, right = [0.0] * count, [0.0] * count, [0.0] * count
    for i in range(1, count - 1):
        a, b = places[i] - places[i - 1], places[i + 1] - places[i]
        slope = (values[i + 1] - values[i]) / b - (values[i] - values[i - 1]) / a
        pivot = 2 * (a + b) - a * upper[i - 1]
        upper[i] = b / pivot
        right[i] = (6 * slope - a * right[i - 1]) / pivot
    for i in range(count - 2, 0, -1):
        result[i] = right[i] - upper[i] * result[i + 1]
    return result


class Blend:
    """The poles of one run between the sections, each a smooth function of the place on the center line."""

    def __init__(self, stations, rows):
        self.stations = stations
        self.columns = []   # per pole: x, y, z, weight, each as (values, second derivatives)
        for pole in zip(*rows):
            values = [*zip(*(point for point, _ in pole)), tuple(weight for _, weight in pole)]
            self.columns.append([(line, second_derivatives(stations, line)) for line in values])

    def at(self, span, place):
        a, b = self.stations[span], self.stations[span + 1]
        size = b - a
        p, q = (b - place) / size, (place - a) / size
        c, d = (p ** 3 - p) * size * size / 6, (q ** 3 - q) * size * size / 6
        found = []
        for column in self.columns:
            x, y, z, weight = (p * v[span] + q * v[span + 1] + c * m[span] + d * m[span + 1] for v, m in column)
            least = min(column[3][0]) * 0.5
            found.append((x, y, z, max(weight, least)))
        return found


def carried(frame, poles):
    """Local poles set on the center line, as (w x, w y, w z, w)."""
    origin, x, y, tangent = frame
    rows = []
    for a, b, c, weight in poles:
        point = add(add(add(origin, x, a), y, b), tangent, c)
        rows.append((point[0] * weight, point[1] * weight, point[2] * weight, weight))
    return rows


def basis(knots, index, place):
    """The four cubic B-spline functions that are not zero on [knots[index], knots[index + 1]]."""
    values = [1.0]
    for degree in range(1, 4):
        following = [0.0] * (degree + 1)
        for k, value in enumerate(values):
            left, right = knots[index + 1 - degree + k], knots[index + 1 + k]
            share = (place - left) / (right - left)
            following[k] += value * (1 - share)
            following[k + 1] += value * share
        values = following
    return values


def spline_rows(places, rows, first, last):
    """Pole rows of the cubic spline through `rows` at `places` with the given derivatives at its ends."""
    count = len(places)
    knots = [places[0]] * 3 + list(places) + [places[-1]] * 3
    size = range(len(rows[0]) * 4)
    flat = [[value for pole in row for value in pole] for row in rows]
    first = [value for pole in first for value in pole]
    last = [value for pole in last for value in pole]
    start = [flat[0][k] + first[k] * (places[1] - places[0]) / 3 for k in size]
    end = [flat[-1][k] - last[k] * (places[-1] - places[-2]) / 3 for k in size]
    poles, uppers = [start], [0.0]
    for i in range(1, count - 1):
        a, b, c, _ = basis(knots, i + 3, places[i])
        pivot = b - a * uppers[-1]
        before = poles[-1]
        uppers.append(c / pivot)
        poles.append([(flat[i][k] - a * before[k]) / pivot for k in size])
    poles.append(end)
    for i in range(count - 2, 0, -1):
        after, upper = poles[i + 1], uppers[i]
        poles[i] = [value - upper * following for value, following in zip(poles[i], after)]
    return knots, [flat[0], *poles, flat[-1]]


def spline_value(knots, poles, span, place, pole):
    shares = basis(knots, span + 3, place)
    return [sum(share * poles[span + k][pole * 4 + i] for k, share in enumerate(shares)) for i in range(4)]


def run_surface(blend, frames, grid, spans, size):
    """The B-spline surface of one run: rows of poles along the center line, doubled until it is close enough."""
    steps = len(grid) - 1
    span_steps = steps // spans
    memory = {}

    def row(index):
        if index not in memory:
            span = min(index // span_steps, spans - 1)
            memory[index] = carried(frames[index], blend.at(span, grid[index]))
        return memory[index]

    def slope(end):
        """Derivative at an end of the grid, from five rows."""
        sign = 1 if end == 0 else -1
        step = abs(grid[end + sign] - grid[end])
        near = [row(end + sign * k) for k in range(5)]
        factors = (-25 / 12, 4, -3, 4 / 3, -1 / 4)
        return [tuple(sign * sum(f * r[pole][i] for f, r in zip(factors, near)) / step for i in range(4))
                for pole in range(len(near[0]))]

    first, last = slope(0), slope(steps)
    count = len(blend.columns)
    checked = sorted({round(k * (count - 1) / 11) for k in range(12)})
    rows = FIRST_ROWS
    while True:
        stride = span_steps // rows
        numbers = list(range(0, steps + 1, stride))
        knots, poles = spline_rows([grid[i] for i in numbers], [row(i) for i in numbers], first, last)
        error = 0.0
        for span, (a, b) in enumerate(zip(numbers, numbers[1:])):
            middle = (a + b) // 2
            true = row(middle)
            for pole in checked:
                x, y, z, w = spline_value(knots, poles, span, grid[middle], pole)
                error = max(error, max(abs(value / w - want / true[pole][3])
                                       for value, want in zip((x, y, z), true[pole])))
        if error <= CLOSENESS * size or stride < 4:
            if error > WORST * size:
                raise ValueError("The center line bends too sharply for a smooth Loft. Make the line smoother.")
            break
        rows *= 2
    return [grid[i] for i in numbers], poles


def make_surface(degree, knots, multiplicities, places, poles):
    width = len(poles[0]) // 4
    points, weights = Array2_gp_Pnt(1, width, 1, len(poles)), Array2_double(1, width, 1, len(poles))
    even = True
    for column, line in enumerate(poles, 1):
        for k in range(width):
            x, y, z, w = line[k * 4:k * 4 + 4]
            points.SetValue(k + 1, column, gp_Pnt(x / w, y / w, z / w))
            weights.SetValue(k + 1, column, w)
            even = even and abs(w - 1) < 1e-12
    along, repeats = Array1_double(1, len(places)), Array1_int(1, len(places))
    for index, place in enumerate(places, 1):
        along.SetValue(index, place - places[0])
        repeats.SetValue(index, 4 if index in (1, len(places)) else 1)
    if even:
        return Geom_BSplineSurface(points, knots, along, multiplicities, repeats, degree, 3)
    return Geom_BSplineSurface(points, weights, knots, along, multiplicities, repeats, degree, 3)


def crease(surface):
    """The angle between the two ends of a side that closes on itself, at its seam."""
    worst, last = 0.0, surface.VKnot(surface.NbVKnots())
    for k in range(33):
        normals = []
        for u in (0.0, 1.0):
            point, across, along = gp_Pnt(), gp_Vec(), gp_Vec()
            surface.D1(u, last * k / 32, point, across, along)
            normals.append(unit(cross(xyz(across), xyz(along))))
        worst = max(worst, length(cross(*normals)))
    return worst


def even_loops(contours, starts):
    """Smooth closed contours redrawn as cubic curves of even speed. Curves that pass their seam at different
    speeds on its two sides would leave a crease along the Loft there."""
    return [even_loop(contour, start) for contour, start in zip(contours, starts)]


def even_loop(contour, start):
    run, adaptor = contour.runs[0], contour.adaptors[0]
    low = adaptor.FirstParameter()

    def look(place):
        """The point at a part of the way round, and the speed there."""
        point, direction = gp_Pnt(), gp_Vec()
        adaptor.D1(contour.parameter((start + contour.total * place) % contour.total)[1], point, direction)
        return xyz(point), tuple(value * contour.total for value in unit(xyz(direction)))

    # The curvature may jump where the contour's own segments meet: a separate spline runs between such places.
    jumps = [GCPnts_AbscissaPoint.Length_s(adaptor, low, run.Knot(index)) for index in range(2, run.NbKnots())
             if run.Multiplicity(index) >= run.Degree() - 1]
    jumps = sorted(((place - start) / contour.total) % 1.0 for place in [0.0, *jumps])
    stops = [0.0]
    for place in [*jumps, 1.0]:
        if place - stops[-1] > 1e-6 and (place == 1.0 or 1.0 - place > 1e-6):
            stops.append(place)
    marks, repeats, points = [], [], [look(0.0)[0]]
    for a, b in zip(stops, stops[1:]):
        parts = max(2, math.ceil((b - a) * 32))
        places = [a + (b - a) * index / parts for index in range(parts)] + [b]
        for attempt in range(9):   # more points only where the contour turns tightly
            seen = [look(place % 1.0) for place in places]
            rows = [[(*point, 1.0)] for point, _ in seen]
            knots, poles = spline_rows(places, rows, [(*seen[0][1], 0.0)], [(*seen[-1][1], 0.0)])
            middles = [(c + d) / 2 for c, d in zip(places, places[1:])]
            missed = [middle for index, middle in enumerate(middles)
                      if length(sub(spline_value(knots, poles, index, middle, 0)[:3], look(middle)[0])) > JOIN_TOLERANCE / 2]
            if not missed or attempt == 8:
                break
            places = sorted([*places, *missed])
        marks += places[:-1]
        repeats += [2] + [1] * (len(places) - 2)
        points += [pole[:3] for pole in poles[1:-1]]   # the joints follow from the poles beside them
    points.append(points[0])
    marks.append(1.0)
    repeats[0] = 4
    repeats.append(4)
    array = Array1_gp_Pnt(1, len(points))
    for index, point in enumerate(points, 1):
        array.SetValue(index, gp_Pnt(*point))
    knots, multiplicities = Array1_double(1, len(marks)), Array1_int(1, len(marks))
    for index, (place, repeat) in enumerate(zip(marks, repeats), 1):
        knots.SetValue(index, place)
        multiplicities.SetValue(index, repeat)
    return Geom_BSplineCurve(array, knots, multiplicities, 3)


def folds(surface, frames, grid, spans):
    """True where the side runs backwards: the line bends more tightly than the section is wide on the inside."""
    point, across, along = gp_Pnt(), gp_Vec(), gp_Vec()
    stride = max(1, (len(grid) - 1) // spans // 32)
    for index in range(0, len(grid), stride):
        tangent = frames[index][3]
        for k in range(17):
            surface.D1(k / 16, grid[index] - grid[0], point, across, along)
            u, v = xyz(across), xyz(along)
            if dot(u, u) > 1e-18 and dot(u, u) * dot(v, tangent) - dot(u, tangent) * dot(v, u) < 0:
                return True
    return False


def side(runs, stations, own, frames, grid, size):
    """The surface through facing runs of the sections. `own`: the frame of each section."""
    degree, knots, multiplicities, rows = same_poles(runs)
    local = [[(tuple(dot(sub(point, origin), axis) for axis in (x, y, tangent)), weight) for point, weight in row]
             for row, (origin, x, y, tangent) in zip(rows, own)]
    return make_surface(degree, knots, multiplicities,
                        *run_surface(Blend(stations, local), frames, grid, len(stations) - 1, size))


def center_loft(wires, line, sew):
    """The faces of a Loft through `wires` (all closed or all open) bent along the wire `line`; `sew` joins them."""
    contours = [Contour(wire) for wire in wires]
    closed = contours[0].closed
    if any(contour.closed != closed for contour in contours):
        raise ValueError("Use either all open or all closed sections for the loft.")
    center = CenterLine(line)
    placed = []
    spread = []
    for contour in contours:
        _, points = contour.samples()
        spread += points
        middle = tuple(sum(point[i] for point in points) / len(points) for i in range(3))
        normal = polygon_normal(points)
        flat = not closed and length(normal) < 1e-3 * contour.total ** 2 / 4   # an open, nearly straight section has no plane
        placed.append((center.station(middle, (0.0, 0.0, 0.0) if flat else unit(normal), contour.total), contour))
    size = max(max(p[i] for p in spread) - min(p[i] for p in spread) for i in range(3))
    placed.sort(key=lambda item: item[0])
    stations = [station for station, _ in placed]
    if min(b - a for a, b in zip(stations, stations[1:])) < 1e-4 * size:
        raise ValueError("Two Loft sections stand at the same place on the center line. The line must run from the "
                         "first section to the last one.")
    steps = center.steps()
    grid = [a + (b - a) * step / steps for a, b in zip(stations, stations[1:]) for step in range(steps)]
    grid.append(stations[-1])
    frames = center.frames(grid)
    own = [frames[index * steps] for index in range(len(stations))]
    shapes = [Shape(contour, frame) for (_, contour), frame in zip(placed, own)]
    breaks = matched_breaks(shapes, closed)
    faces = []
    for number in range(len(breaks[0]) - 1):
        runs = [shape.contour.between(places[number], places[number + 1]) for shape, places in zip(shapes, breaks)]
        surface = side(runs, stations, own, frames, grid, size)
        if closed and len(breaks[0]) == 2 and crease(surface) > SEAM_ANGLE:
            runs = even_loops([shape.contour for shape in shapes], [places[0] for places in breaks])
            surface = side(runs, stations, own, frames, grid, size)
        if folds(surface, frames, grid, len(stations) - 1):
            raise ValueError("The center line bends more tightly than the sections are wide, so the surface would "
                             "fold over itself. Make the bend wider or the sections smaller.")
        face = BRepBuilderAPI_MakeFace(surface, 1e-6)
        if not face.IsDone():
            raise ValueError("Could not build a side of the Loft along its center line.")
        faces.append(face.Face())
    return sew(faces) if len(faces) > 1 else faces[0]
