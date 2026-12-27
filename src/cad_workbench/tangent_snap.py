# SPDX-License-Identifier: GPL-3.0-or-later
"""Points of a circle or an arc where the curve being drawn runs into it tangentially."""

from dataclasses import dataclass
from itertools import pairwise
from math import atan2, cos, sin, tau

from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Vector

from . import curves, millimeters_per_unit, snapping, viewport


SHOW_PIXELS = 60     # how near the pointer comes to a circle before its tangent points show
SNAP_PIXELS = 14
SAMPLES = 72
TAIL = 12            # placed points that still shape a spline's end; the influence of older ones has died out
LABEL = "Tangent Point"


@dataclass
class Round:
    """A circle or an arc in sketch-plane millimetres; `path` holds the points of an open arc."""
    center: Vector
    radius: float
    u: Vector
    v: Vector
    path: list | None = None

    def point(self, angle):
        return self.center + self.radius * self.radial(angle)

    def radial(self, angle):
        return self.u * cos(angle) + self.v * sin(angle)

    def along(self, angle):
        return self.v * cos(angle) - self.u * sin(angle)

    def holds(self, point):
        if self.path is None:
            return True
        for a, b in pairwise(self.path):
            chord = b - a
            if chord.length_squared == 0:
                continue
            nearest = a + chord * max(0, min(1, (point - a).dot(chord) / chord.length_squared))
            if (point - nearest).length <= chord.length_squared / (7 * self.radius) + 0.001:
                return True
        return False


def fit_round(points, tolerance=0.001):
    """The circle all `points` lie on, or None: a straight edge, a spline or an ellipse."""
    if len(points) < 5:
        return None
    third = len(points) // 3
    if (frame := curves.arc_frame((points[0], points[third], points[2 * third]))) is None:
        return None
    center, normal = frame
    normal.normalize()
    radius = (points[0] - center).length
    tolerance = max(tolerance, 4e-6 * max(radius, center.length))
    if any(abs((point - center).length - radius) > tolerance or abs((point - center).dot(normal)) > tolerance
           for point in points):
        return None
    u = (points[0] - center).normalized()
    closed = (points[0] - points[-1]).length <= tolerance
    return Round(center, radius, u, normal.cross(u), None if closed else points)


def arrival(points, end, kind, spline_type, tangent, leaving):
    """The direction the curve through `points` arrives at `end` in, or None."""
    if kind == "ARC":
        direction = curves.best_arc_tangent(points[-1], end, leaving, [])
        if direction is None:
            return None
        axis = (end - points[-1]).normalized()
        return (axis * (2 * axis.dot(direction)) - direction).normalized()
    profile = curves.sketch_payload(kind, [*points, end], False, start_tangent=tangent, spline_type=spline_type)
    last = profile["poles"] if profile["kind"] == "BSPLINE" else profile["segments"][-1]
    direction = Vector(last[-1]) - Vector(last[-2])
    return direction.normalized() if direction.length > 1e-9 else None


def stays_outside(points, end, kind, spline_type, tangent, leaving, circle):
    """Whether the last stretch of the curve touches the circle from outside instead of running through it."""
    if kind == "ARC":
        tangent = curves.best_arc_tangent(points[-1], end, leaving, [])
    drawn = curves.sketch_path([*points, end], kind, False, tangent, spline_type)
    base = points[-1]
    first = min(range(len(drawn)), key=lambda index: ((drawn[index] - base).length, -index))
    return all((point - circle.center).length >= circle.radius * (1 - 1e-4) for point in drawn[first:])


def touch_points(points, circle, kind, *, spline_type="FIT", tangent=None, leaving=()):
    """[(point, direction the curve arrives in)] on `circle` where the curve through `points`, carried on to it,
    touches it. `tangent` is the direction a spline starts in, `leaving` those a Tangent Arc may start in."""
    points = [Vector(point) for point in points]
    normal = circle.u.cross(circle.v)
    offset = points[-1] - circle.center
    if abs(offset.dot(normal)) > max(0.001, 4e-6 * offset.length) or offset.length <= circle.radius * (1 + 1e-6):
        return []
    if len(points) > TAIL:
        points, tangent = points[-TAIL:], None

    def lean(angle):
        direction = arrival(points, circle.point(angle), kind, spline_type, tangent, leaving)
        return None if direction is None else direction.dot(circle.radial(angle))

    # Start half a step off the line to the center, so that the picture stays symmetric for a straight line.
    start = atan2(offset.dot(circle.v), offset.dot(circle.u)) + tau / SAMPLES / 2
    angles = [start + tau * index / SAMPLES for index in range(SAMPLES + 1)]
    leans = [lean(angle) for angle in angles]
    found = []
    for (low, high), (before, after) in zip(pairwise(angles), pairwise(leans)):
        if before is None or after is None or (before < 0) == (after < 0):
            continue
        for _ in range(60):
            # A secant step, kept away from the ends of the bracket so that it always shrinks.
            share = max(.02, min(.98, before / (before - after)))
            angle = low + (high - low) * share
            if (value := lean(angle)) is None or abs(value) < 1e-10 or high - low < 1e-12:
                break
            if (value < 0) == (before < 0):
                low, before = angle, value
            else:
                high, after = angle, value
        if value is None or abs(value) > 1e-6:
            continue   # the direction jumps here, it does not turn
        end = circle.point(angle)
        direction = circle.along(angle)
        heading = arrival(points, end, kind, spline_type, tangent, leaving).dot(direction)
        if abs(heading) < .5 or not circle.holds(end):
            continue
        if stays_outside(points, end, kind, spline_type, tangent, leaving, circle):
            found.append((end, direction if heading > 0 else -direction))
    return found


def nearest_round(context, plane, mouse, reach, cache, *, spatial):
    """(key, object, edge number, Round) of the circle or arc nearest to the pointer in the drawing plane."""
    scale = millimeters_per_unit(context.scene)
    inverse = plane.inverted_safe()
    near = []
    for obj, matrix, _, _, model in snapping.candidates(context, set(), (), meshes=False):
        if model is not None:
            near.extend((hit[0], obj, hit[1], matrix, model)
                        for hit in viewport.nearby_edges(context, obj, model, mouse, reach))
    for _, obj, index, matrix, model in sorted(near, key=lambda item: item[0]):
        key = obj.name, index, matrix.copy().freeze(), plane.copy().freeze()
        if key not in cache:
            to_plane = inverse @ matrix
            points = [(to_plane @ point) * scale for point in model.edges[index - 1]]
            circle = None
            if spatial or all(abs(point.z) <= 0.001 for point in points):
                if not spatial:
                    points = [Vector((point.x, point.y, 0)) for point in points]
                circle = fit_round(points)
            cache[key] = circle
        if cache[key] is not None:
            return key, obj, index, cache[key]
    return None


def find(context, event, plane, points, cache, *, spatial, exact=False, **curve):
    """The tangent points to show, as world points, and the one the pointer is on: (point, direction, pixel gap)
    in the plane's millimetres, or None."""
    region, view = context.region, context.region_data
    if view is None or region is None or region.type != "WINDOW":
        return [], None
    mouse = Vector((event.mouse_x - region.x, event.mouse_y - region.y))
    ui_scale = max(1.0, context.preferences.system.ui_scale)
    hit = nearest_round(context, plane, mouse, SHOW_PIXELS * ui_scale, cache, spatial=spatial)
    if hit is None:
        return [], None
    round_key, obj, index, circle = hit
    key = (round_key, tuple(map(tuple, points)), *(repr(value) for value in curve.values()))
    if key not in cache:
        cache[key] = touch_points(points, circle, **curve)
    if not cache[key]:
        return [], None
    scale = millimeters_per_unit(context.scene)
    visibility = snapping.SnapVisibility(context) if spatial else None
    shown, best = [], None
    for point, direction in cache[key]:
        world = plane @ (point / scale)
        pixel = location_3d_to_region_2d(region, view, world)
        if pixel is None or (visibility is not None and not visibility.exposed(obj, world, pixel)):
            continue
        shown.append(world)
        gap = (pixel - mouse).length
        if gap <= SNAP_PIXELS * ui_scale and (best is None or gap < best[2]):
            best = point, direction, gap
    if best is not None and exact:
        try:
            # The circle was read from the display mesh; put the point on the exact edge.
            world = snapping.exact_edge_world(context, obj, index, plane @ (best[0] / scale), False)
        except curves.ERRORS:
            pass
        else:
            point = (plane.inverted_safe() @ world) * scale
            if not spatial:
                point.z = 0
            best = point, *best[1:]
    return shown, best
