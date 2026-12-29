# SPDX-License-Identifier: GPL-3.0-or-later
"""Editable Blender curve profiles backed by exact Open CASCADE geometry."""

from bisect import bisect_right
from dataclasses import dataclass, field
from itertools import pairwise
import json
from math import atan2, comb, copysign, cos, degrees, isfinite, pi, radians, sin, tan, tau
import subprocess
from uuid import uuid4

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector

from . import (BREP_KEY, apply_solid, creation_collection, hide_history_source, hide_marker, millimeters_per_unit, placement,
               rebuild_history, run_engine, show_history_source, step_frame)
from . import exact_move, sketch_input, viewport_dialog


CIRCLE_KEY = "cad_workbench_circle_radius"
SPIRAL_KEY = "cad_workbench_spiral"
SKETCH_KEY = "cad_workbench_sketch"
TRIMMED_KEY = "cad_workbench_trimmed_curve"
TRIM_REMOVED_KEY = "cad_workbench_trim_removed"
JOIN_SOURCE_KEY = "cad_workbench_join_source"
EXTRUSION_KEY = "cad_workbench_extrusion_mm"
EXTRUSION_AXIS_KEY = "cad_workbench_extrusion_axis"
EXTRUSION_SYMMETRIC_KEY = "cad_workbench_extrusion_symmetric"   # the second side mirrors Distance
EXTRUSION_BACK_KEY = "cad_workbench_extrusion_back_mm"          # length of the second side when it does not
REGION_KEY = "cad_workbench_region"
FACE_EXTRUSION_KEY = "cad_workbench_region_extrusion_face"
PROFILE_KINDS = (
    ("POLY", "Polyline", "A profile made from line segments"),
    ("BEZIER", "Bézier", "A profile with editable cubic Bézier handles"),
    ("CIRCLE", "Circle", "An exact analytic circle with an editable radius"),
    ("RECT", "Rectangle", "Place opposite corners of a rectangle"),
    ("ARC", "Arc", "Place the two endpoints, then pull the bend"),
)
ARC_MODES = (
    ("BEND", "3 Points", "Place the two endpoints, then pull the bend"),
    ("CENTER", "Center", "Place the center and the start, then lead the arc round the circle to its end"),
)
ERRORS = (OSError, ValueError, subprocess.SubprocessError)
_sketch_display = None
_input_display = None   # typed length/angle fields next to the point being placed
_series_display = []   # splines finished with Shift, waiting for the Spline Type panel
_point_move_preview = []
_point_scale_previews = {}
_point_axes = {}
_spline_drafts = {}
_fixed_wires = {}   # wires that are no plain sketch curve, by object: not asked about again
SPLINE_TYPES = (
    ("SMOOTH", "Fit Points", "Pass through the placed points with an even flow of curvature"),
    ("CONTROL", "Control Points", "Use the placed points as the poles of a B-spline"),
    ("FIT", "Fit Points (G1)", "Pass through the placed points with only the tangent shared there, the curvature "
                               "jumps: curves drawn in earlier versions"),
)
WORLD_AXES = {
    "X": Vector((1, 0, 0)), "Y": Vector((0, 1, 0)), "Z": Vector((0, 0, 1)),
}
EXTRUSION_AXES = (
    ("PROFILE", "Profile Z", "Follow the curve's local Z axis"),
    *((axis, axis, f"Follow world {axis}") for axis in WORLD_AXES),
)


def is_profile(obj):
    return obj is not None and not obj.get(TRIM_REMOVED_KEY) and (obj.type == "CURVE" or any(
        key in obj for key in (SKETCH_KEY, CIRCLE_KEY, SPIRAL_KEY, TRIMMED_KEY)
    ))


def editable_points(obj):
    return obj is not None and TRIMMED_KEY not in obj and (SKETCH_KEY in obj or CIRCLE_KEY in obj)

def profile_payload(context, obj, radius=None):
    if obj is not None and obj.get(TRIM_REMOVED_KEY):
        raise ValueError("A history operation still uses this curve.")
    if not is_profile(obj):
        raise ValueError("Select a Blender curve object.")
    if TRIMMED_KEY in obj:
        return json.loads(obj[TRIMMED_KEY])
    if SPIRAL_KEY in obj:
        return {"kind": "HELIX", "closed": False, **json.loads(obj[SPIRAL_KEY])}
    if radius is not None or CIRCLE_KEY in obj:
        return {
            "kind": "CIRCLE", "closed": True,
            "radius": obj[CIRCLE_KEY] if radius is None else radius,
        }
    if SKETCH_KEY in obj:
        sketch = json.loads(obj[SKETCH_KEY])
        return sketch_payload(sketch["kind"], sketch["points"], sketch["closed"],
                              start_tangent=sketch.get("start_tangent"), spline_type=sketch.get("spline_type", "FIT"),
                              spline_degree=sketch.get("spline_degree"), end_tangent=sketch.get("end_tangent"),
                              corners=sketch.get("corners"), spline_knots=sketch.get("spline_knots"))
    if len(obj.data.splines) != 1:
        raise ValueError("Use a curve object with one spline per profile.")
    spline = obj.data.splines[0]
    if spline.type not in {"POLY", "BEZIER"}:
        raise ValueError("Use a Poly or Bézier spline.")
    points = list(spline.bezier_points if spline.type == "BEZIER" else spline.points)
    if len(points) < 2:
        raise ValueError("A profile needs at least two points.")
    scale = millimeters_per_unit(context.scene)

    def point(co):
        return [value * scale for value in co[:3]]

    segments = []
    for first, second in pairwise(points + points[:1] if spline.use_cyclic_u else points):
        if spline.type == "POLY":
            segments.append([point(first.co), point(second.co)])
        else:
            segments.append([
                point(first.co), point(first.handle_right), point(second.handle_left),
                point(second.co),
            ])
    return {"kind": spline.type, "closed": spline.use_cyclic_u, "segments": segments}


def back_length(distance, symmetric=False, back=0.0):
    """How far an extrusion goes the other way from its profile (mm)."""
    return abs(distance) if symmetric else max(0.0, back)


def extrusion_sides(obj):
    """An extrusion step's second side, as build/request keyword arguments."""
    return {"symmetric": bool(obj.get(EXTRUSION_SYMMETRIC_KEY)), "back": float(obj.get(EXTRUSION_BACK_KEY, 0.0))}


def store_sides(obj, symmetric=False, back=0.0):
    for key, value in ((EXTRUSION_SYMMETRIC_KEY, bool(symmetric)), (EXTRUSION_BACK_KEY, float(back))):
        if value:
            obj[key] = value
        elif key in obj:
            del obj[key]


def symmetric_property(**options):
    return BoolProperty(name="Symmetric", description="Extrude the same distance to both sides of the profile", **options)


def back_property(**options):
    return FloatProperty(name="Second Side (mm)", min=0, precision=3,
                         description="How far the extrusion also goes the opposite way", **options)


def draw_sides(layout, data):
    layout.prop(data, "symmetric")
    if not data.symmetric:
        layout.prop(data, "back")


def extrusion_request(context, source, distance, radius=None, *, axis="PROFILE", symmetric=False, back=0.0):
    profile = profile_payload(context, source, radius)
    direction = (0, 0, 1)
    if axis in WORLD_AXES:
        try:
            direction = placement(source).to_3x3().inverted() @ WORLD_AXES[axis]
        except ValueError as error:
            raise ValueError("The source curve must have nonzero scale along its axes.") from error
    request = {
        "action": "EXTRUDE",
        "profile": profile,
        "distance": distance,
        "direction": list(direction),
    }
    if (length := back_length(distance, symmetric, back)) > 0:
        request["back"] = length
    return request


def build_extrusion(context, source, distance, radius=None, *, axis="PROFILE", **sides):
    return run_engine(context, extrusion_request(context, source, distance, radius, axis=axis, **sides))


def bevel_corner_points(before, corner, after, kind, size):
    """The two points where a bevel of `size` meets the legs at `corner`, and for a fillet the arc's middle."""
    leave, arrive = before - corner, after - corner
    if leave.length < 1e-9 or arrive.length < 1e-9:
        return None
    a, b = leave.normalized(), arrive.normalized()
    angle = a.angle(b)
    if angle < 1e-4 or abs(angle - pi) < 1e-4:
        return None
    reach = size if kind == "CHAMFER" else size / tan(angle / 2)
    reach = min(reach, leave.length * 0.999, arrive.length * 0.999)
    first, last = corner + a * reach, corner + b * reach
    if kind == "CHAMFER":
        return first, last
    radius = reach * tan(angle / 2)
    bisector = (a + b).normalized()
    middle = corner + bisector * (radius / sin(angle / 2) - radius)
    return first, middle, last


def bevel_segments(segments, closed, corners):
    """Round off (FILLET) or cut (CHAMFER) the corners of a polyline: `corners` maps a point index (as a string)
    to {"kind", "size"}. The points stay the editable corners; only the drawn segments change."""
    if not corners:
        return segments
    segments = [[Vector(point) for point in segment] for segment in segments]
    count = len(segments)
    inserted = {}
    for key, corner in corners.items():
        index = int(key)
        if not closed and not 0 < index < count:
            continue
        if closed and not 0 <= index < count:
            continue
        previous, following = segments[(index - 1) % count], segments[index % count]
        if len(previous) != 2 or len(following) != 2 or corner.get("size", 0) <= 0:
            continue
        made = bevel_corner_points(previous[0], following[0], following[1], corner.get("kind", "FILLET"),
                                   corner["size"])
        if made is None:
            continue
        previous[1], following[0] = made[0], made[-1]
        inserted[index] = list(made)
    result = []
    for index, segment in enumerate(segments):
        if index in inserted:
            result.append([list(point) for point in inserted[index]])
        result.append([list(point) for point in segment])
    if closed and 0 in inserted:
        result.append(result.pop(0))
    return result


def own_knots(knots, count, degree):
    """Whether a sketch's stored knots still belong to `count` control points of this degree."""
    return bool(knots) and len(knots) == count + degree + 1


def smooth_spline(points, closed, start_tangent=None, end_tangent=None):
    """The cubic B-spline through `points` that keeps its curvature continuous at them. Its parameter runs with
    the distance between the points, so unevenly placed points make no loops. A free end carries on the bend of
    the curve next to it. None where the points leave no such curve (they coincide)."""
    import numpy as np

    through = []
    for point in points:
        point = np.array(tuple(point), dtype=np.float64)
        if not through or np.linalg.norm(point - through[-1]) > 1e-6:
            through.append(point)
    if closed and len(through) > 1 and np.linalg.norm(through[0] - through[-1]) <= 1e-6:
        through.pop()
    through, count = np.array(through), len(through)
    if count < (3 if closed else 2):
        return None
    chords = np.roll(through, -1, axis=0) - through if closed else np.diff(through, axis=0)
    spans = np.linalg.norm(chords, axis=1)
    slopes = chords / spans[:, None]
    # Second derivatives at the points: equal first derivatives on both sides of each point.
    system, sides = np.zeros((count, count)), np.zeros((count, 3))
    for index in range(count) if closed else range(1, count - 1):
        system[index, index - 1] += spans[index - 1]
        system[index, index] += 2 * (spans[index - 1] + spans[index])
        system[index, (index + 1) % count] += spans[index]
        sides[index] = 6 * (slopes[index] - slopes[index - 1])
    if not closed:
        if start_tangent is not None:
            leave = np.array(tuple(start_tangent), dtype=np.float64)
            system[0, :2] = 2 * spans[0], spans[0]
            sides[0] = 6 * (slopes[0] - leave / np.linalg.norm(leave))
        else:
            system[0, :2] = 1, -1
        if end_tangent is not None:
            arrive = np.array(tuple(end_tangent), dtype=np.float64)
            system[-1, -2:] = spans[-1], 2 * spans[-1]
            sides[-1] = 6 * (arrive / np.linalg.norm(arrive) - slopes[-1])
        elif count == 2 and start_tangent is None:
            system[-1, -1] = 1   # a straight line
        else:
            system[-1, -2:] = -1, 1
    bends = np.linalg.solve(system, sides)
    after = np.roll(bends, -1, axis=0)[:len(spans)]
    bends = bends[:len(spans)]
    lengths = spans[:, None]
    leaving = through[:len(spans)] + lengths / 3 * (slopes - lengths * (2 * bends + after) / 6)
    arriving = np.roll(through, -1, axis=0)[:len(spans)] - lengths / 3 * (slopes + lengths * (bends + 2 * after) / 6)
    # The pole over a point lies on the line through the inner Bezier handles of the span after it.
    first = 0 if closed else 1
    before = np.roll(lengths, 1, axis=0)[first:]
    poles = leaving[first:] - (arriving - leaving)[first:] * before / lengths[first:]
    if closed:
        poles = np.concatenate((poles[-1:], poles, poles[:2]))
        steps = np.concatenate((spans[-3:], spans, spans[:3]))
        knots = np.concatenate(([0.0], np.cumsum(steps))) - spans[-3:].sum()
        multiplicities = [1] * len(knots)
    else:
        poles = np.concatenate((through[:1], leaving[:1], poles, arriving[-1:], through[-1:]))
        knots = np.concatenate(([0.0], np.cumsum(spans)))
        multiplicities = [4, *([1] * (count - 2)), 4]
    return {"kind": "BSPLINE", "closed": closed, "degree": 3, "knots": knots.tolist(),
            "multiplicities": multiplicities, "poles": poles.tolist()}


def sketch_payload(kind, points, closed, start_tangent=None, spline_type="FIT", spline_degree=None, end_tangent=None,
                   corners=None, spline_knots=None):
    """`start_tangent` is the direction the curve leaves its first point in, `end_tangent` the direction it
    arrives at its last point in (both set where an open spline joins another curve smoothly). `spline_knots`
    are the knots of an open control-point spline made by Rebuild Curve (with repeats); evenly spaced otherwise."""
    coordinates = [Vector(point) for point in points]
    if closed and len(coordinates) > 2 and (coordinates[0] - coordinates[-1]).length < 1e-6:
        coordinates.pop()
    count = len(coordinates)
    if kind == "ARC":
        if start_tangent is not None and count == 2:
            points = tangent_arc(*coordinates, Vector(start_tangent))
        return {"kind": kind, "closed": False, "segments": [points]}
    if count < (3 if closed else 2):
        raise ValueError("Use at least three points for a closed sketch, or two for an open sketch.")
    if kind == "BEZIER" and spline_type == "CONTROL":
        degree = min(spline_degree or 3, count - 1)
        if closed:
            coordinates.extend(coordinates[:degree])
            knots = list(range(len(coordinates) + degree + 1))
            multiplicities = [1] * len(knots)
        else:
            if own_knots(spline_knots, count, degree):
                knots = sorted(set(spline_knots))
                multiplicities = [spline_knots.count(value) for value in knots]
            else:
                knots = list(range(count - degree + 1))
                multiplicities = [degree + 1, *([1] * (len(knots) - 2)), degree + 1]
            if start_tangent is not None and degree > 1:
                length = (coordinates[1] - coordinates[0]).length
                coordinates[1] = coordinates[0] + length * Vector(start_tangent).normalized()
            if end_tangent is not None and degree > 1 and count > 2:
                arrive = Vector(end_tangent).normalized()
                length = (coordinates[-1] - coordinates[-2]).length
                coordinates[-2] = coordinates[-1] - length * arrive
                if start_tangent is not None and count == 3:
                    # One middle pole serves both ends: put it where the two tangent lines meet.
                    leave = Vector(start_tangent).normalized()
                    across = leave.cross(arrive)
                    if across.length_squared > 1e-12:
                        reach = (coordinates[2] - coordinates[0]).cross(arrive).dot(across) / across.length_squared
                        back = -(coordinates[2] - coordinates[0]).cross(leave).dot(across) / across.length_squared
                        if reach > 0 and back > 0:
                            coordinates[1] = coordinates[0] + leave * reach
        return {"kind": "BSPLINE", "closed": closed, "degree": degree, "knots": knots,
                "multiplicities": multiplicities, "poles": [list(point) for point in coordinates]}
    if kind == "BEZIER" and spline_type == "SMOOTH" and (
            (spline := smooth_spline(points, closed, start_tangent, end_tangent)) is not None):
        return spline
    segments = []
    for index in range(count if closed else count - 1):
        start, end = coordinates[index], coordinates[(index + 1) % count]
        if kind in {"POLY", "RECT"}:
            segments.append([list(start), list(end)])
        else:
            before = coordinates[(index - 1) % count] if closed or index else start
            after = coordinates[(index + 2) % count] if closed or index < count - 2 else end
            handle = (end - before) / 6
            if not index and not closed and start_tangent is not None:
                handle = Vector(start_tangent).normalized() * (end - start).length / 3
            arrival = (after - start) / 6
            if index == count - 2 and not closed and end_tangent is not None:
                arrival = Vector(end_tangent).normalized() * (end - start).length / 3
            segments.append([list(start), list(start + handle), list(end - arrival), list(end)])
    if kind in {"POLY", "RECT"} and corners:
        segments = bevel_segments(segments, closed, corners)
    return {"kind": kind, "closed": closed, "segments": segments}


def tangent_arc(start, end, tangent):
    direction = tangent.normalized()
    chord = end - start
    across = chord - direction * chord.dot(direction)
    if across.length <= 0.001:
        raise ValueError("Choose an arc end away from the tangent line.")
    center = start + across * (chord.length_squared / (2 * across.length_squared))
    radial = start - center
    reach = end - center
    sweep = atan2(reach.dot(direction), reach.dot(radial.normalized())) % tau
    middle = center + radial * cos(sweep / 2) + direction * (radial.length * sin(sweep / 2))
    return [list(start), list(middle), list(end)]


def center_arc_frame(center, start, point, normal=None):
    """Axes of the circle about `center` through `start`: the unit radius to the start, the direction a positive
    sweep leaves it in, and the normal. The plane goes through `point` too; `normal` keeps the side it had."""
    radial = (start - center).normalized()
    across = radial.cross(point - center)
    if across.length > 1e-3 * max((point - center).length, 1e-9):
        found = across.normalized()
        reference = normal
        if reference is None:
            axis = max(range(3), key=lambda index: abs(found[index]))
            reference = Vector([float(index == axis) for index in range(3)])
        normal = -found if found.dot(reference) < 0 else found
    elif normal is None:
        up = Vector((0, 0, 1))
        normal = up - radial * up.dot(radial)
        normal = normal.normalized() if normal.length > 1e-3 else radial.orthogonal().normalized()
    return radial, normal.cross(radial).normalized(), normal


def follow_sweep(angle, sweep, near_center):
    """The arc angle after the cursor moved to `angle` from the start: it grows past a half turn as the cursor goes
    round, and starts again from the short side when the cursor passes over the center."""
    if sweep is None or near_center:
        return angle
    sweep += (angle - sweep + pi) % tau - pi
    return sweep - copysign(tau, sweep) if abs(sweep) >= tau else sweep


def outward_direction(points, *, rounded=False):
    """The direction a path leaves its first point in when it is carried on past that point. `rounded` reads
    the first three points as a piece of an arc (exact for arcs, close for sampled splines)."""
    first = points[0]
    if rounded and len(points) >= 3 and (frame := arc_frame(points[:3])) is not None:
        center, normal = frame
        return -normal.normalized().cross(first - center).normalized()
    return next(((first - point).normalized() for point in points[1:] if (first - point).length > 1e-6), None)


def path_directions(paths, position, to_plane, scale, *, spatial):
    """Outward directions, in sketch-plane axes, of the paths (lists of points and whether they are rounded)
    that have an end at `position` (mm in the sketch plane)."""
    position = Vector(position)
    # Blender matrices are single precision: far from the origin a shared corner differs by more than a micron.
    tolerance = max(0.001, position.length * 2e-6, to_plane.translation.length * scale * 2e-6)
    found = []
    for path, rounded in paths:
        for points in (path, path[::-1]):
            if ((to_plane @ points[0]) * scale - position).length > tolerance:
                continue
            near = [(to_plane @ point) * scale for point in (points[:3] if rounded else points)]
            direction = outward_direction(near, rounded=rounded)
            if direction is None:
                continue
            if not spatial:
                if abs(direction.z) > 0.001:
                    continue
                direction = Vector((direction.x, direction.y, 0)).normalized()
            if all((direction - other).length > 1e-4 for other in found):
                found.append(direction)
    return found


def object_tangents(context, obj, model, position, plane, *, spatial):
    """The directions in which the edges of a curve or body that end at `position` would carry on."""
    scale = millimeters_per_unit(context.scene)
    paths = []
    if SKETCH_KEY in obj and TRIMMED_KEY not in obj:
        profile = profile_payload(context, obj)
        if profile["kind"] == "BSPLINE":
            segments = [] if profile["closed"] else [profile["poles"]]
        else:
            segments = profile["segments"]
        paths = [([Vector(point) / scale for point in segment], len(segment) == 3 and profile["kind"] != "BSPLINE")
                 for segment in segments]
    elif model is not None:
        paths = [([Vector(point) for point in edge], True) for index, edge in enumerate(model.edges, 1)
                 if len(edge) >= 2 and index not in model.seam_edges]
    return path_directions(paths, position, plane.inverted_safe() @ obj.matrix_world, scale, spatial=spatial)


def tangents_at(context, position, plane, *, spatial):
    """Every direction an arc may leave `position` in to run on smoothly from a curve that ends or turns a
    corner there (closed curves included). Edges of bodies count only where no curve does."""
    from . import snapping

    curves, bodies = [], []
    for obj, _, _, _, model in snapping.candidates(context, set(), (), meshes=False):
        if model is None:
            continue
        found = curves if is_profile(obj) else bodies
        for direction in object_tangents(context, obj, model, position, plane, spatial=spatial):
            if all((direction - other).length > 1e-4 for other in found):
                found.append(direction)
    return curves or bodies


def best_arc_tangent(start, end, leaving, arriving):
    """The direction an arc from `start` to `end` leaves in: smooth at the start, and at the end too when one of
    the choices allows it; otherwise the shortest arc. With nothing to follow at the start it is smooth at the
    end. `leaving` and `arriving` are the outward directions of the curves at the two points."""
    chord = Vector(end) - Vector(start)
    if chord.length <= 0.001:
        return None
    axis = chord.normalized()

    def mirrored(direction):
        # The tangents at the two ends of an arc make the same angle with its chord.
        return axis * (2 * axis.dot(direction)) - direction

    choices = [direction for direction in leaving or [mirrored(-other) for other in arriving]
               if chord.cross(direction).length > 0.001]
    if not choices:
        return None
    return min(choices, key=lambda direction: (
        not any((mirrored(direction) + other).length < 1e-3 for other in arriving), -axis.dot(direction)))


def curve_endpoint_direction(link, plane, *, spatial):
    if link is None:
        return None
    source, index = link
    sketch = json.loads(source[SKETCH_KEY])
    if sketch["closed"]:
        return None
    points = sketch["points"]
    at_start = index == 0
    profile = sketch_payload(sketch["kind"], points, False, start_tangent=sketch.get("start_tangent"),
                             spline_type=sketch.get("spline_type", "FIT"), spline_degree=sketch.get("spline_degree"),
                             end_tangent=sketch.get("end_tangent"), spline_knots=sketch.get("spline_knots"))
    if profile["kind"] == "ARC":
        if (frame := arc_frame(profile["segments"][0])) is None:
            return None
        center, normal = frame
        direction = normal.normalized().cross(Vector(points[index]) - center)
        if at_start:
            direction.negate()
    else:
        segment = profile["poles"] if profile["kind"] == "BSPLINE" else profile["segments"][0 if at_start else -1]
        endpoint, neighbor = (segment[:2] if at_start else segment[-1:-3:-1])
        direction = Vector(endpoint) - Vector(neighbor)
    direction = plane.to_3x3().inverted_safe() @ source.matrix_world.to_3x3() @ direction
    if not spatial:
        if abs(direction.z) > 0.001:
            return None
        direction.z = 0
    return direction.normalized() if direction.length > 0.001 else None


def viewport_stamp(obj):
    if TRIMMED_KEY in obj:
        return obj[TRIMMED_KEY]
    if CIRCLE_KEY in obj:
        return obj[CIRCLE_KEY]
    if SPIRAL_KEY in obj:
        return obj[SPIRAL_KEY]
    if SKETCH_KEY in obj:
        return obj[SKETCH_KEY]
    return repr([
        (spline.type, spline.use_cyclic_u, [
            (tuple(point.co), tuple(point.handle_left), tuple(point.handle_right))
            for point in spline.bezier_points
        ] if spline.type == "BEZIER" else [tuple(point.co) for point in spline.points])
        for spline in obj.data.splines
    ])


def wire_preview(context, obj, *, mesh_output=False, resolution=None):
    profile = profile_payload(context, obj)
    data = run_engine(context, {"action": "WIRE_PREVIEW", "profile": profile},
                      mesh_output=mesh_output, resolution=resolution)
    if TRIMMED_KEY in obj:
        return data
    if SKETCH_KEY in obj:
        sketch = json.loads(obj[SKETCH_KEY])
        data["points"] = sketch["points"]
        data["bevelled"] = [int(key) + 1 for key, corner in sketch.get("corners", {}).items() if corner.get("size", 0) > 0]
    elif CIRCLE_KEY in obj:
        data["points"] = [[obj[CIRCLE_KEY], 0, 0]]
    return data


def points_center(points):
    """Middle of the bounding box of `points` (mm), or None for no points."""
    if not points:
        return None
    return Vector([(min(point[axis] for point in points) + max(point[axis] for point in points)) / 2
                   for axis in range(3)])


def shifted_matrix(context, matrix, offset):
    """`matrix` with its origin moved to the local point `offset` (mm): the same frame, a new origin."""
    moved = matrix.copy()
    moved.translation = matrix @ (Vector(offset) / millimeters_per_unit(context.scene))
    return moved


def centered_sketch(context, matrix, sketch):
    """(matrix, sketch, offset) with the sketch's origin in the middle of its points and its points
    re-expressed from there. Their world positions do not change."""
    center = points_center(sketch["points"])
    if center is None or center.length < 1e-6:
        return matrix, sketch, Vector()
    points = [[value - shift for value, shift in zip(point, center)] for point in sketch["points"]]
    return shifted_matrix(context, matrix, center), {**sketch, "points": points}, center


def centered_wire(context, matrix, wire):
    """(matrix, wire, moved) for a WIRE profile moved to the middle of its bounds (see `center_wire` in the engine)."""
    result = run_engine(context, {"action": "CENTER_WIRE", "profile": wire})
    offset = Vector(result["offset"])
    if offset.length < 1e-6:
        return matrix, wire, False
    return shifted_matrix(context, matrix, offset), result["profile"], True


def create_profile(context, name, matrix, *, sketch=None, radius=None, spiral=None, wire=None, geometry=None):
    from . import sketch_editor, viewport

    # The origin goes to the middle of the curve's bounds, so its gizmo and pivot sit on it, not at the
    # sketch plane's origin. The world position of every point stays the same.
    if sketch is not None:
        matrix, sketch, _ = centered_sketch(context, matrix, sketch)
        profile = sketch_payload(**sketch)
    elif spiral is not None:
        profile = {"kind": "HELIX", "closed": False, **spiral}
    elif wire is not None:
        matrix, wire, moved = centered_wire(context, matrix, wire)
        if moved:
            geometry = None
        profile = wire
    else:
        profile = {"kind": "CIRCLE", "closed": True, "radius": radius}
    if geometry is None:
        geometry = run_engine(context, {"action": "WIRE_PREVIEW", "profile": profile})
    collection = creation_collection(context, "SKETCH")
    obj = bpy.data.objects.new(name, None)
    hide_marker(obj)
    collection.objects.link(obj)
    obj.matrix_world = matrix
    if sketch is not None:
        obj[SKETCH_KEY] = json.dumps(sketch)
        geometry["points"] = sketch["points"]
    elif spiral is not None:
        obj[SPIRAL_KEY] = json.dumps(spiral)
    elif wire is not None:
        obj[TRIMMED_KEY] = json.dumps(wire)
    else:
        obj[CIRCLE_KEY] = radius
        geometry["points"] = [[radius, 0, 0]]
    viewport.remember(context, obj, geometry, viewport_stamp(obj))
    select_curve(context, obj)
    editing = sketch_editor.session(context)
    if editing is not None:
        obj.cad_workbench_sketch_group = editing.anchor
        if editing.anchor.parent is not None:   # a sketch from an older file, parented to its body
            obj.parent = editing.anchor
            anchor = editing.anchor.matrix_world
            relative = anchor.inverted_safe() @ matrix
            if anchor.to_3x3() == matrix.to_3x3() and abs(relative.translation.z) * millimeters_per_unit(context.scene) <= 0.001:
                obj.location = (relative.translation.x, relative.translation.y, 0.0)
                obj.rotation_euler = (0, 0, 0)
            else:
                obj.matrix_basis = relative
        editing.invalidate()
    return obj


def link_endpoints(obj, connections, *, all_points=False):
    if not connections:
        return
    indices = range(len(connections)) if all_points else (0, len(connections) - 1)
    if not any(connections[index] is not None for index in indices):
        return
    sketch = json.loads(obj[SKETCH_KEY])
    joints = sketch.setdefault("joints", {})
    for index in indices:
        link = connections[index]
        if link is None:
            continue
        peer, peer_index = link
        definition = json.loads(peer[SKETCH_KEY])
        peer_joints = definition.setdefault("joints", {})
        token = peer_joints.setdefault(str(peer_index), uuid4().hex)
        joints[str(index)] = token
        peer[SKETCH_KEY] = json.dumps(definition)
    obj[SKETCH_KEY] = json.dumps(sketch)


def make_points_editable(context, obj, apart=()):
    """Give a trimmed, joined or copied curve its editable points back when it is exactly a polyline, an arc or a
    single spline: its shape and place stay the same. False when it is not (or its points are editable already).
    Ends that meet other curves of the sketch move with them, except those `apart` (pieces of one cut)."""
    from . import bridge, sketch_ops, viewport

    if (obj is None or obj.type != "EMPTY" or TRIMMED_KEY not in obj or obj.get(TRIM_REMOVED_KEY)
            or bridge.KEY in obj):   # a bridge curve follows the curves it connects
        return False
    wire = obj[TRIMMED_KEY]
    if _fixed_wires.get(obj.session_uid) == wire:
        return False
    before = {key: obj[key] for key in REBUILD_KEYS if key in obj}
    try:
        result = run_engine(context, {"action": "WIRE_SKETCH", "profile": json.loads(wire)})
        sketch = result["sketch"]
        # Fewer edges than before would renumber the faces and edges of the steps built from this curve.
        if sketch is None or (result.get("merged") and any(
                obj in (other.cad_workbench_operand_a, other.cad_workbench_operand_b)
                or obj in sketch_ops.region_sources(other) for other in context.scene.objects)):
            _fixed_wires[obj.session_uid] = wire
            return False
        for key in before:
            del obj[key]
        obj[SKETCH_KEY] = json.dumps(sketch)
        link_endpoints(obj, coincident_ends(context, obj, sketch, apart))
        model = wire_preview(context, obj)
    except ERRORS:
        for key in REBUILD_KEYS:
            if key in obj:
                del obj[key]
        for key, value in before.items():
            obj[key] = value
        _fixed_wires[obj.session_uid] = wire
        return False
    viewport.remember(context, obj, model, viewport_stamp(obj))
    return True


def coincident_ends(context, obj, sketch, apart=()):
    """For `link_endpoints`: the ends of other curves of the same sketch that meet the ends of this open one, so
    a contour stays closed when its corner is moved."""
    links = [None] * len(sketch["points"])
    group = obj.cad_workbench_sketch_group
    if sketch["closed"] or group is None:
        return links
    scale = millimeters_per_unit(context.scene)
    for index in (0, len(links) - 1):
        world = obj.matrix_world @ (Vector(sketch["points"][index]) / scale)
        for peer in context.scene.objects:
            if (peer != obj and peer not in apart and is_profile(peer) and not peer.get(JOIN_SOURCE_KEY)
                    and peer.cad_workbench_sketch_group == group
                    and (link := snapped_endpoint(context, peer, world, "Vertex")) is not None):
                links[index] = link
                break
    return links


def snapped_endpoint(context, obj, world, label):
    if label != "Vertex" or obj is None or SKETCH_KEY not in obj or TRIMMED_KEY in obj:
        return None
    sketch = json.loads(obj[SKETCH_KEY])
    if sketch["closed"]:
        return None
    scale = millimeters_per_unit(context.scene)
    for index in (0, len(sketch["points"]) - 1):
        position = obj.matrix_world @ (Vector(sketch["points"][index]) / scale)
        if (position - world).length * scale <= 0.001:
            return obj, index
    return None


def selected_point_world(context):
    """World position of the picked curve point that Move Curve Point would move, or None."""
    obj = context.active_object
    index = context.window_manager.cad_workbench_selection.index - 1
    if obj is None or index < 0 or not editable_points(obj):
        return None
    if CIRCLE_KEY in obj:
        local = Vector((obj[CIRCLE_KEY], 0, 0))
    else:
        points = json.loads(obj[SKETCH_KEY])["points"]
        if index >= len(points):
            return None
        local = Vector(points[index])
    return obj.matrix_world @ (local / millimeters_per_unit(context.scene))


def point_move_plane(context, obj):
    """The sketch-plane normal when this curve's points stay in their plane (as Move Curve Point keeps them), else None."""
    from . import sketch_editor, sketch_ops

    editing = sketch_editor.session(context)
    planar = (CIRCLE_KEY in obj
              or (editing is not None and (editing.anchor.get(sketch_editor.PROJECTION_KEY) != "FREE"
                                           or editing.anchor.get(sketch_editor.FACE_LOCK_KEY)))
              or (SKETCH_KEY in obj and json.loads(obj[SKETCH_KEY])["kind"] == "RECT")
              or any(obj in sketch_ops.region_sources(other) for other in context.scene.objects if REGION_KEY in other))
    if not planar:
        return None
    return (obj.matrix_world.inverted_safe().to_3x3().transposed() @ Vector((0, 0, 1))).normalized()


def linked_points(context, obj, index, sketch):
    token = sketch.get("joints", {}).get(str(index))
    if token is None:
        return {}
    result = {}
    for peer in context.scene.objects:
        if peer == obj or SKETCH_KEY not in peer or TRIMMED_KEY in peer:
            continue
        definition = json.loads(peer[SKETCH_KEY])
        indices = [
            int(key) for key, value in definition.get("joints", {}).items()
            if value == token and 0 <= int(key) < len(definition["points"])
        ]
        if indices:
            result[peer] = indices
    return result


def detach_moved_joints(context, moved):
    sketches = {obj: json.loads(obj[SKETCH_KEY]) for obj in moved if SKETCH_KEY in obj and TRIMMED_KEY not in obj}
    moved_indices = {obj: set(sketch.get("joints", {})) for obj, sketch in sketches.items()}
    for obj in separate_point_joints(context, sketches, moved_indices):
        obj[SKETCH_KEY] = json.dumps(sketches[obj])


def separate_point_joints(context, sketches, moved_indices):
    moving_tokens = {token for obj, sketch in sketches.items() for index, token in sketch.get("joints", {}).items()
                     if index in moved_indices[obj]}
    if not moving_tokens:
        return ()
    stationary = set()
    for obj in context.scene.objects:
        if SKETCH_KEY not in obj or TRIMMED_KEY in obj:
            continue
        sketch = sketches[obj] if obj in sketches else json.loads(obj[SKETCH_KEY])
        stationary.update(token for index, token in sketch.get("joints", {}).items()
                          if token in moving_tokens and index not in moved_indices.get(obj, ()))
    replacements = {token: uuid4().hex for token in stationary}
    changed = set()
    for obj, sketch in sketches.items():
        joints = sketch.get("joints", {})
        for index in joints.keys() & moved_indices[obj]:
            if joints[index] in replacements:
                joints[index] = replacements[joints[index]]
                changed.add(obj)
    return changed


def point_in_plane(coordinates, source, destination, scale):
    coordinates = point_in_frame(coordinates, source, destination, scale)
    coordinates[2] = 0
    return coordinates


def point_in_frame(coordinates, source, destination, scale):
    if source == destination:
        return list(coordinates)
    transform = destination.inverted_safe() @ source
    return [
        sum(transform[row][column] * coordinates[column] for column in range(3)) + transform[row][3] * scale
        for row in range(3)
    ]


def commit_point_move(context, obj, points, index, links):
    scale = millimeters_per_unit(context.scene)
    sketch = json.loads(obj[SKETCH_KEY])
    sketch["points"] = points
    updates = {obj: (SKETCH_KEY, json.dumps(sketch))}
    for peer, indices in links.items():
        local = point_in_frame(points[index], obj.matrix_world, peer.matrix_world, scale)
        definition = json.loads(peer[SKETCH_KEY])
        # Float32 placements lift the point a few 1e-5 mm off a flat curve's plane: the tilted arc then left the
        # contour without a fill.
        reach = max(map(abs, (*obj.matrix_world.translation, *peer.matrix_world.translation))) * scale
        if (abs(local[2]) < max(0.0001, reach * 2e-6)
                and all(abs(point[2]) < 1e-9 for point in definition["points"])):
            local[2] = 0.0
        for linked_index in indices:
            definition["points"][linked_index] = local[:]
        updates[peer] = SKETCH_KEY, json.dumps(definition)
    commit_points(context, updates)


def commit_points(context, updates):
    from . import history_consumers, sketch_editor, viewport

    before = {obj: (key, obj[key]) for obj, (key, _) in updates.items()}
    try:
        for obj, (key, value) in updates.items():
            obj[key] = value
        staged = {peer: wire_preview(context, peer) for peer in before}
        rebuild_history(context, {}, changed_profiles=dict.fromkeys(before))
    except ERRORS:
        for peer, (key, snapshot) in before.items():
            peer[key] = snapshot
        raise
    for peer in before:
        viewport.remember(context, peer, staged[peer], viewport_stamp(peer))
        anchor = peer.cad_workbench_sketch_group
        spatial_sketch = (anchor is not None and anchor.get(sketch_editor.PROJECTION_KEY) == "FREE"
                          and not anchor.get(sketch_editor.FACE_LOCK_KEY))
        if (not spatial_sketch and SKETCH_KEY in peer
                and any(abs(point[2]) > 1e-4 for point in json.loads(peer[SKETCH_KEY])["points"])):
            peer.cad_workbench_sketch_group = None
    # Points dragged away would leave the origin where the curve used to be. A hidden curve waits: Blender does not
    # update its matrix_world, which the curves joined to it are placed by.
    consumers = history_consumers(context.scene)
    for peer in before:
        if peer.visible_get(view_layer=context.view_layer) and can_recenter_curve(peer, consumers):
            recenter_curve(context, peer, staged[peer])


def plane_point(context, event, matrix):
    from . import viewport

    region = next(region for region in context.area.regions if region.type == "WINDOW")
    coord = event.mouse_x - region.x, event.mouse_y - region.y
    if not (0 <= coord[0] < region.width and 0 <= coord[1] < region.height):
        return None
    view = context.space_data.region_3d
    clamp = max(0.05, 2 * (view.view_distance + (matrix.translation - view.view_location).length))
    origin, direction = viewport.mouse_ray(region, view, coord, clamp=clamp)
    normal = matrix.to_3x3().inverted_safe().transposed() @ Vector((0, 0, 1))
    direction_factor = direction.dot(normal)
    if abs(direction_factor) < 1e-8:
        return None
    point = origin + direction * ((matrix.translation - origin).dot(normal) / direction_factor)
    local = matrix.inverted_safe() @ point
    local.z = 0
    return list(local * millimeters_per_unit(context.scene))


def adopt_mesh_plane(context, obj):
    """A flat curve begun on an ordinary mesh goes to the sketch on that plane; one led over a curved mesh stays in
    the open sketch."""
    from . import sketch_editor

    if sketch_editor.coplanar(context, obj, sketch_editor.planar_matrix(obj.matrix_world)):
        sketch_editor.adopt_plane(context, obj)


def rectangle_points(first, second):
    x0, y0, _ = first
    x1, y1, _ = second
    return [[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]]


def arc_frame(points):
    a, b, c = (Vector(point) for point in points)
    ab, ac = b - a, c - a
    normal = ab.cross(ac)
    if normal.length_squared < 1e-20:
        return None
    center = a + (ac.cross(normal) * ab.length_squared + normal.cross(ab) * ac.length_squared) / (2 * normal.length_squared)
    return center, normal


def arc_points(points):
    a, b, c = (Vector(point) for point in points)
    if (frame := arc_frame(points)) is None:
        return [a, b, c]
    center, normal = frame
    radius = (a - center).length
    u = (a - center).normalized()
    v = normal.normalized().cross(u)
    middle, end = (atan2((point - center).dot(v), (point - center).dot(u)) % tau for point in (b, c))
    sweep = end
    if middle > sweep:
        sweep -= tau
    return [center + radius * (u * cos(sweep * i / 32) + v * sin(sweep * i / 32))
            for i in range(33)]


def curve_snap_modes(context, event, *, free=False, face=False):
    from . import snapping

    # Exactly the elements switched on in the CAD panel (Ctrl inverts the Snapping switch, Alt turns it off):
    # snapping off, or an element off, means no snapping to it anywhere.
    return snapping.modes(context, event)


def spline_knots(profile):
    return [value for value, count in zip(profile["knots"], profile["multiplicities"]) for _ in range(count)]


def refine_control_sketch(sketch, levels):
    refined = {**sketch, "spline_type": "CONTROL"}
    for _ in range(levels):
        profile = sketch_payload("BEZIER", refined["points"], refined["closed"], refined.get("start_tangent"),
                                 "CONTROL", refined.get("spline_degree"), refined.get("end_tangent"),
                                 spline_knots=refined.get("spline_knots"))
        degree = profile["degree"]
        points = [Vector(point) for point in profile["poles"]]
        if refined["closed"]:
            poles = points[:-degree]
            # The B-spline refinement mask doubles the spans of a uniform periodic control polygon.
            mask = [comb(degree + 1, k) / 2**degree for k in range(degree + 2)]
            points = [
                sum((poles[((index + degree - k) // 2) % len(poles)] * weight
                     for k, weight in enumerate(mask) if (index + degree - k) % 2 == 0), Vector())
                for index in range(2 * len(poles))
            ]
        else:
            knots = spline_knots(profile)
            for a, b in pairwise(profile["knots"]):
                middle = (a + b) / 2
                span = bisect_right(knots, middle) - 1
                # Insert one knot by blending the neighboring poles in its support.
                inserted = [points[i - 1].lerp(points[i], (middle - knots[i]) / (knots[i + degree] - knots[i]))
                            for i in range(span - degree + 1, span + 1)]
                points = [*points[:span - degree + 1], *inserted, *points[span:]]
                knots.insert(span + 1, middle)
            if own_knots(refined.get("spline_knots"), len(profile["poles"]), degree):
                refined["spline_knots"] = knots
            last = str(len(refined["points"]) - 1)
            if last in refined.get("joints", {}):
                joints = refined["joints"].copy()
                joints[str(len(points) - 1)] = joints.pop(last)
                refined["joints"] = joints
        refined["points"] = [list(point) for point in points]
        refined["spline_degree"] = degree
    return refined


def control_spline_path(profile):
    degree = profile["degree"]
    poles = [Vector(pole) for pole in profile["poles"]]
    knots = spline_knots(profile)
    points = []
    for span in range(degree, len(poles)):
        if knots[span + 1] <= knots[span]:   # a repeated knot
            continue
        for index in range(13):
            parameter = knots[span] + (knots[span + 1] - knots[span]) * index / 12
            values = poles[span - degree:span + 1]
            for level in range(1, degree + 1):
                for item in range(degree, level - 1, -1):
                    left = span - degree + item
                    ratio = (parameter - knots[left]) / (knots[left + degree + 1 - level] - knots[left])
                    values[item] = values[item - 1].lerp(values[item], ratio)
            points.append(values[degree])
    return points


def draw_spline_types(layout, operator, name, current=None):
    """Buttons for the kinds of spline. The one of earlier versions is offered only on a curve that has it."""
    row = layout.row(align=True)
    for value, _, _ in SPLINE_TYPES:
        if value != "FIT" or "FIT" in (current, getattr(operator, name)):
            row.prop_enum(operator, name, value)


def sketch_path(points, kind, closed, tangent, spline_type="FIT", spline_degree=None, end_tangent=None, corners=None,
                spline_knots=None):
    drawn = []
    if kind == "CIRCLE" and len(points) == 2:
        center = Vector(points[0])
        radius = (Vector(points[1]) - center).length
        drawn = [center + radius * Vector((cos(tau * i / 64), sin(tau * i / 64), 0)) for i in range(65)]
    elif kind == "RECT" and len(points) == 2:
        corners = rectangle_points(*points) if len(points) == 2 else points[:4]
        drawn = [Vector(point) for point in [*corners, corners[0]]]
    elif kind == "ARC" and len(points) == 3:
        drawn = arc_points(points)
    elif kind == "ARC" and len(points) == 2 and tangent is not None:
        try:
            drawn = arc_points(tangent_arc(Vector(points[0]), Vector(points[1]), tangent))
        except ValueError:
            drawn = [Vector(point) for point in points]
    elif len(points) >= 2:
        if kind in {"CIRCLE", "ARC"}:
            kind = "POLY"
        profile = sketch_payload(kind, points, closed, start_tangent=tangent, spline_type=spline_type,
                                 spline_degree=spline_degree, end_tangent=end_tangent, corners=corners,
                                 spline_knots=spline_knots)
        if profile["kind"] == "BSPLINE":
            return control_spline_path(profile)
        for segment in profile["segments"]:
            xyz = [Vector(point) for point in segment]
            if len(xyz) == 2:
                drawn.extend(xyz)
            elif len(xyz) == 3:
                arc = arc_points(segment)
                drawn.extend(point for pair in zip(arc, arc[1:]) for point in pair)
            else:
                for step in range(17):
                    t = step / 16
                    rest = 1 - t
                    drawn.append(rest**3 * xyz[0] + 3 * rest**2 * t * xyz[1]
                                 + 3 * rest * t**2 * xyz[2] + t**3 * xyz[3])
    return drawn


def sketch_display(context, points, kind, matrix, marker=None, closed=False, marker_message="On curve", guide=None,
                   tangent=None, spline_type="FIT", spline_degree=None, end_tangent=None, spline_knots=None,
                   touches=()):
    global _sketch_display
    scale = millimeters_per_unit(context.scene)
    drawn = sketch_path(points, kind, closed, tangent, spline_type, spline_degree, end_tangent,
                        spline_knots=spline_knots)
    _sketch_display = (
        [matrix @ (point / scale) for point in drawn],
        [matrix @ (Vector(point) / scale) for point in points],
        None if marker is None else matrix @ (Vector(marker) / scale),
        marker_message, context.area.as_pointer(), guide, spline_type == "CONTROL", closed, touches,
    )
    context.area.tag_redraw()


def series_display(context, drafts):
    """Show the splines of a Shift series next to the one being drawn (or edited in the Spline Type panel)."""
    scale = millimeters_per_unit(context.scene)
    _series_display[:] = []
    for matrix, sketch in drafts:
        drawn = sketch_path(sketch["points"], "BEZIER", sketch["closed"], sketch.get("start_tangent"),
                            sketch.get("spline_type", "FIT"), sketch.get("spline_degree"), sketch.get("end_tangent"),
                            spline_knots=sketch.get("spline_knots"))
        _series_display.append(([matrix @ (point / scale) for point in drawn],
                                [matrix @ (Vector(point) / scale) for point in sketch["points"]],
                                sketch.get("spline_type") == "CONTROL", sketch["closed"]))
    context.area.tag_redraw()


def draw_sketch():
    for line, points, control, closed in _series_display:
        if control:
            draw_sketch_control_polygon(points, closed)
        draw_sketch_path(line, points)
    if _sketch_display is not None:
        line, points, _, _, _, _, control, closed, _ = _sketch_display
        if control:
            draw_sketch_control_polygon(points, closed)
        draw_sketch_path(line, points)
    for line, points in _point_move_preview:
        draw_sketch_path(line, points)
    for line, points, indices, control, closed in _point_scale_previews.get(bpy.context.area.as_pointer(), {}).values():
        if control:
            draw_sketch_control_polygon(points, closed)
        draw_sketch_path(line, [point for index, point in enumerate(points) if index not in indices],
                         point_color=(.93, .96, 1, 1), point_size=6)
        draw_sketch_path((), [points[index] for index in indices], point_color=(1, .48, .12, 1), point_size=12)


def point_scale_preview(context, obj):
    return obj.session_uid in _point_scale_previews.get(context.area.as_pointer(), {})


def draw_sketch_control_polygon(points, closed):
    if len(points) < 2:
        return
    from .viewport import draw_polyline

    segments = [point for pair in pairwise([*points, points[0]] if closed else points) for point in pair]
    shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    draw_polyline(shader, batch_for_shader(shader, "LINES", {"pos": segments}), (.55, .74, .85, .8), 1)


def draw_sketch_path(line, points, *, point_color=(0.25, 0.74, 1, 1), point_size=8):
    from .viewport import draw_polyline

    if line:
        shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
        segments = [point for segment in pairwise(line) if segment[0] != segment[1] for point in segment]
        if segments:
            batch = batch_for_shader(shader, "LINES", {"pos": segments})
            draw_polyline(shader, batch, (0.25, 0.74, 1, 1), 1.6)
    if points:
        shader = gpu.shader.from_builtin("POINT_UNIFORM_COLOR")
        shader.bind()
        shader.uniform_float("color", point_color)
        gpu.state.point_size_set(point_size)
        batch_for_shader(shader, "POINTS", {"pos": points}).draw(shader)


def pending_snap(context):
    if _sketch_display is not None:
        _, _, marker, message, area_id, *_ = _sketch_display
        if marker is not None and context.area.as_pointer() == area_id:
            return marker, message
    return None


def pending_guide(context):
    if _sketch_display is not None and _sketch_display[4] == context.area.as_pointer():
        return _sketch_display[5]
    return None


def pending_touches(context):
    """World points where the curve being drawn would touch the circle under the pointer."""
    if _sketch_display is not None and _sketch_display[4] == context.area.as_pointer():
        return _sketch_display[8]
    return ()


def pending_input(context):
    if _input_display is not None and _input_display[0] == context.area.as_pointer():
        return _input_display[1:]
    return None


def world_measure(frame, units, start, end, corner):
    """A sketch_input.Measure in the world from points (mm) in `frame`."""
    def world(point):
        return frame @ (Vector(point) / units)

    return sketch_input.Measure(world(start), world(end), None if corner is None else tuple(map(world, corner)))


def clear_sketch(context):
    from . import cad_ui

    global _sketch_display, _input_display
    _sketch_display = _input_display = None
    _series_display.clear()
    _point_move_preview.clear()
    context.area.header_text_set(None)
    cad_ui.set_active_tool(context)


class CADWORKBENCH_OT_curve(bpy.types.Operator):
    bl_idname = "cad_workbench.curve"
    bl_label = "CAD Curve"
    bl_options = {"UNDO"}

    kind: EnumProperty(items=PROFILE_KINDS)
    closed: BoolProperty(name="Closed Profile", default=True)
    single: BoolProperty(default=False, options={"HIDDEN"})
    tangent: BoolProperty(name="Tangent Arc", options={"SKIP_SAVE"})
    arc_mode: EnumProperty(name="Arc", items=ARC_MODES, options={"SKIP_SAVE"})
    spline_type: EnumProperty(name="Type", items=SPLINE_TYPES, options={"SKIP_SAVE"})
    tangent_snap: BoolProperty(name="Tangent (T)", default=True, options={"SKIP_SAVE"},
                               description="Start and end the spline along the curves it snaps to")
    size: FloatProperty(name="Size (mm)", default=80.0, min=0.001)
    radius: FloatProperty(name="Radius (mm)", default=30.0, min=0.001)
    target: StringProperty(options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def invoke(self, context, event):
        from . import sketch_editor
        from . import WORKSPACE_KEY

        obj = bpy.data.objects.get(self.target)
        if obj is not None and CIRCLE_KEY in obj:
            self.kind, self.radius = "CIRCLE", obj[CIRCLE_KEY]
            return (viewport_dialog.start(self, context, None)
                    or context.window_manager.invoke_props_dialog(self))
        editing = sketch_editor.session(context)
        if (
            editing is None and context.area is not None and context.area.type == "VIEW_3D"
            and context.workspace.get(WORKSPACE_KEY)
        ):
            if bpy.ops.cad_workbench.edit_sketch(automatic=True) != {"FINISHED"}:
                return {"CANCELLED"}
            editing = sketch_editor.session(context)
        if (self.kind == "CIRCLE" and editing is None) or context.area is None or context.area.type != "VIEW_3D":
            return self.execute(context)
        self.series = []   # splines finished with Shift+Enter / Shift+right-click: one Spline Type panel for all
        self.finish_more = False
        self.begin_drawing(context, editing)
        context.window_manager.modal_handler_add(self)
        if self.kind == "BEZIER" and not self.single and getattr(self, "viewport_panel", None) is None:
            # Spline settings stay at hand while drawing; clicks off the panel keep placing points.
            self.viewport_panel = viewport_dialog.DialogPanel(context, self, "Spline", passive=True,
                                                              draw_method="draw_drawing")
        elif self.kind == "ARC" and not self.tangent and getattr(self, "viewport_panel", None) is None:
            self.viewport_panel = viewport_dialog.DialogPanel(context, self, "Arc", passive=True,
                                                              draw_method="draw_drawing")
        return {"RUNNING_MODAL"}

    @property
    def centered(self):
        return self.kind == "ARC" and self.arc_mode == "CENTER" and not self.tangent_enabled

    def draw_drawing(self, context):
        if self.kind == "ARC":
            self.layout.row(align=True).prop(self, "arc_mode", expand=True)
            return
        draw_spline_types(self.layout, self, "spline_type")
        self.layout.prop(self, "tangent_snap")

    def check(self, context):
        if self.kind == "BEZIER" and getattr(self, "points", None) is not None:
            self.tangent_enabled = self.tangent_snap
            if self.points:
                sketch_display(context, self.ordered_points(self.points), self.kind, self.plane,
                               tangent=self.start_tangent(), spline_type=self.spline_type,
                               end_tangent=self.touch_direction() if self.tangent_enabled else None)
        elif self.kind == "ARC" and getattr(self, "points", None) is not None:
            # The other mode reads the points differently: only the first one stays.
            del self.points[1:], self.connections[1:]
            self.tangent_enabled = self.tangent = False
            self.arc_sweep = self.arc_track = self.arc_normal = self.axis_lock = self.guide = None
            self.typed.configure(self.input_fields())
            self.typed.reset()
            self.show_input(context, None)
            self.arc_prompt(context)
            sketch_display(context, self.points, self.kind, self.plane)
        return True

    def close_drawing_panel(self, context):
        if (panel := getattr(self, "viewport_panel", None)) is not None and panel.passive:
            panel.close(context)

    def begin_drawing(self, context, editing):
        from . import cad_ui, sketch_editor

        self.points = []
        self.connections = []
        self.tangent_cache = {}
        self.touch_cache = {}
        self.end_touch = None   # the last point placed on a tangent point of a circle, and the direction there
        # Center arc: its signed angle from the start, the one the cursor went round, and its plane's normal.
        self.arc_sweep = self.arc_track = self.arc_normal = None
        self.finish_on_release = None
        self.axis_lock = None
        self.tangent_enabled = (self.kind == "BEZIER" and self.tangent_snap) or (self.kind == "ARC" and self.tangent)
        self.guide = None
        self.typed = sketch_input.TypedInput()
        self.hint_references = None
        self.swallow_escape = False
        if editing is not None and self.kind not in {"RECT", "CIRCLE"}:
            sketch_editor.leave_face_plane(context)
        self.plane = editing.anchor.matrix_world.copy() if editing else context.scene.cursor.matrix.copy()
        self.initial_plane = self.plane.copy()
        self.start_anchor = None
        self.face_start = None
        self.shape_host = None
        self.mesh_start = None   # started on an ordinary mesh: (the empty sketch it could have moved there, or None)
        anchor = editing.anchor if editing else None
        self.free = anchor is not None and anchor.get(sketch_editor.PROJECTION_KEY) == "FREE"
        free_snap = self.free and not anchor.get(sketch_editor.FACE_LOCK_KEY)
        self.free_shape = free_snap and self.kind in {"RECT", "CIRCLE"}
        self.spatial = free_snap and not self.free_shape
        if free_snap and sketch_editor.sketch_host(anchor) is None and not editing.members(context):
            self.start_anchor = anchor
        prompt = {
            "CIRCLE": "Click the center, then a point on the circle",
            "RECT": "Click opposite corners",
            "ARC": "",
        }.get(self.kind, "Click points · Enter or RMB finishes open · C closes · Backspace removes"
              if not self.single else "Click the start and end of the line")
        if self.kind == "BEZIER" and not self.single:
            prompt += " · Shift+Enter / Shift+RMB starts another spline"
        if self.spatial:
            prompt += " · X/Y/Z lock the next point · Alt disables snapping"
        elif self.free_shape:
            prompt += " · Start on a surface or the sketch plane"
        elif self.start_anchor is not None:
            prompt += " · Start on the floor, a planar CAD face or a mesh · Alt uses the floor"
        if self.tangent_enabled:
            prompt += " · T toggles Tangent Snap"
        prompt += " · " + self.typing_prompt()
        if self.kind == "ARC":
            self.arc_prompt(context)
        else:
            context.area.header_text_set(f"{prompt} · Esc cancels")
        label = {"BEZIER": "Spline", "ARC": "Tangent Arc" if self.tangent_enabled else "Arc"}.get(self.kind)
        if self.single:
            label = "Line"
        if label is None:
            label = next(label for kind, label, _ in PROFILE_KINDS if kind == self.kind)
        cad_ui.set_active_tool(context, label)

    def arc_prompt(self, context):
        if self.tangent_enabled and (not self.points or self.start_tangent() is not None):
            step = "Pick the far endpoint" if self.points else "Start at a curve end (or anywhere for a 3-point arc)"
            label = "Tangent Arc"
        elif self.tangent_enabled and len(self.points) == 1:
            step, label = "Pick the second endpoint (on a curve end the arc is tangent there)", "Tangent Arc"
        elif self.centered:
            step = ("Pick the center", "Pick the start: it sets the radius",
                    "Lead the arc round to its end and click · F takes the other side")[len(self.points)]
            label = "Center Arc"
        else:
            step = ("Pick the first endpoint", "Pick the second endpoint", "Pull the bend and click")[len(self.points)]
            label = "Arc"
        toggle = " · T switches arc mode" if len(self.points) <= 1 and not self.centered else ""
        context.area.header_text_set(f"{label} · {step}{toggle} · {self.typing_prompt()} · Alt places freely · Esc cancels")

    def typing_prompt(self):
        if self.kind == "RECT":
            return "Type width, Tab height, Enter"
        if self.kind == "CIRCLE":
            return "Type the radius, Enter"
        hints = "" if self.kind == "ARC" or self.spatial else " · Shift snaps the angle"
        return f"Type a length, Tab angle, Enter{hints}"

    def input_fields(self):
        count = len(self.points)
        if not count:
            return ()
        if self.kind == "RECT":
            return "Width", "Height"
        if self.kind == "CIRCLE":
            return ("Radius",)
        if self.centered:
            return ("Angle",) if count == 2 else ("Radius",) if self.spatial else ("Radius", "Angle")
        if self.kind == "ARC" and count == 2 and self.start_tangent() is None:
            return ("Radius",)
        # The angle is to the segment before; for the first one it is from the X axis, counter-clockwise on a plane.
        return ("Length", "Corner") if self.spatial or self.corner_reference() is not None else ("Length", "Angle")

    def corner_reference(self):
        """The start of the segment that the next one makes an angle with, or None."""
        return self.points[-2] if self.kind == "POLY" and len(self.points) > 1 else None

    def angle_leg(self):
        """A point on the first leg of the shown angle: the segment before, or the X axis."""
        if (reference := self.corner_reference()) is not None:
            return reference
        x, y, z = self.points[-1]
        return [x + 1.0, y, z]

    def typed_point(self, point):
        values = self.typed.values()
        if self.kind == "RECT":
            return sketch_input.rectangle_corner(self.points[0], point, values.get("Width"), values.get("Height"))
        if self.kind == "CIRCLE":
            return sketch_input.circle_rim(self.points[0], point, values.get("Radius"))
        if self.centered:
            if len(self.points) == 2:
                return point   # the typed angle is applied by lead_arc
            values["Length"] = values.get("Radius")
        elif "Radius" in values:
            return sketch_input.arc_bend(self.points[0], self.points[1], point, values["Radius"])
        point = sketch_input.line_point(self.points[-1], point, values.get("Length"), values.get("Angle"),
                                        values.get("Corner"), self.angle_leg())
        if not self.spatial:
            point[2] = 0.0
        return point

    def show_input(self, context, point):
        global _input_display
        names = [item.name for item in self.typed.fields]
        if not names or point is None or not self.points:
            _input_display = None
            return
        base = self.points[0] if self.kind in {"RECT", "CIRCLE"} else self.points[-1]
        live = sketch_input.live_values(names, base, point)
        if "Corner" in names:
            live["Corner"] = sketch_input.corner_angle(self.angle_leg(), base, point)
        if self.centered:
            if len(self.points) == 2:
                live = {"Angle": degrees(abs(self.arc_sweep or 0))}
        elif names == ["Radius"] and self.kind == "ARC":
            radius = sketch_input.arc_radius(self.points[0], self.points[1], point)
            live = {} if radius is None else {"Radius": radius}
        units = millimeters_per_unit(context.scene)
        world = self.plane @ (Vector(point) / units)
        rows = self.typed.rows(live)
        corner = (base, self.angle_leg(), point)
        if self.kind in {"BEZIER", "ARC"} and not (self.centered and len(self.points) == 2):
            # The angle of a chord says nothing about a curve: no arc, and no value until Tab goes to it. The sweep of
            # a center arc is its own size and stays.
            rows = [row for row in rows if row[0] != "Angle" or row[2] != "live"]
            corner = None
        measure = world_measure(self.plane, units, base, point, corner) if "Length" in names else None
        _input_display = context.area.as_pointer(), world, rows, measure

    def hinted(self, context, event, result):
        """Horizontal / vertical / extension / perpendicular / parallel hints and point alignment for the next
        point of a line, spline or arc chord on the sketch plane; Shift snaps the angle in steps."""
        from . import curve_guides, sketch_editor

        point, _, label = result
        if (point is None or event.alt or not self.points or label not in {"", "Grid"} or self.free_shape
                or self.kind not in {"POLY", "BEZIER", "ARC"}
                or (self.kind == "ARC" and (len(self.points) != 1 or self.start_tangent() is not None))):
            return result
        units = millimeters_per_unit(context.scene)
        base = Vector(self.points[-1])
        pixels = [sketch_editor.project(context, self.plane @ ((base + offset) / units))
                  for offset in (Vector(), Vector((1, 0, 0)), Vector((0, 1, 0)))]
        if any(pixel is None for pixel in pixels):
            return result
        pixels_per_mm = ((pixels[1] - pixels[0]).length + (pixels[2] - pixels[0]).length) / 2
        if pixels_per_mm < 1e-9:
            return result
        segments = [Vector(b) - Vector(a) for a, b in pairwise(self.points)]
        start = None
        if len(self.points) == 1 and self.connections and self.connections[0] is not None:
            start = curve_endpoint_direction(self.connections[0], self.plane, spatial=False)
        reference = self.corner_reference() if event.shift else None
        hint = sketch_input.snap_corner(reference, base, point) if reference is not None else sketch_input.infer(
            base, point, pixels_per_mm, sketch_input.hint_directions(segments, start),
            [*self.points[:-1], *self.reference_points(context)],
            step=sketch_input.ANGLE_STEP if event.shift else None,
            ui_scale=max(1.0, context.preferences.system.ui_scale),
        )
        if hint is None:
            return result
        hit = self.plane @ (Vector(hint.point) / units)
        origin = hit if hint.direction is None else self.plane @ (base / units)
        reference = None if hint.reference is None else self.plane @ (Vector(hint.reference) / units)
        self.guide = curve_guides.Guide(hint.kind, origin, hit, reference)
        return hint.point, None, hint.label

    def reference_points(self, context):
        """Ends of the other curves of this sketch, for alignment hints (read once per drawing)."""
        from . import sketch_editor

        if self.hint_references is None:
            self.hint_references = []
            editing = sketch_editor.session(context)
            scale = millimeters_per_unit(context.scene)
            for obj in (editing.members(context) if editing is not None else ())[:200]:
                if SKETCH_KEY not in obj or TRIMMED_KEY in obj:
                    continue
                sketch = json.loads(obj[SKETCH_KEY])
                points = sketch["points"]
                if sketch["kind"] == "ARC" and len(points) == 3:
                    points = [points[0], points[2]]
                for coordinates in points:
                    local = point_in_frame(coordinates, obj.matrix_world, self.plane, scale)
                    if abs(local[2]) <= 0.001:
                        self.hint_references.append([local[0], local[1], 0.0])
        return self.hint_references

    def ordered_points(self, points):
        # Stored arcs and the geometry engine use start, point on arc, end.
        if self.centered and len(points) == 3:
            center, start, end = (Vector(point) for point in points)
            radial, along, _ = center_arc_frame(center, start, end, self.arc_normal)
            half = (self.arc_sweep or 0) / 2
            return [points[1], list(center + (start - center).length * (radial * cos(half) + along * sin(half))), points[2]]
        return [points[0], points[2], points[1]] if self.kind == "ARC" and len(points) == 3 else points

    def ordered_connections(self):
        if self.centered and len(self.connections) == 3:
            return [self.connections[1], None, self.connections[2]]   # nothing is joined to the center
        return self.ordered_points(self.connections)

    def lead_arc(self, point, typed=None, *, flip=False):
        """Take a Center arc round its circle to the cursor (or to the typed angle on the side it is on). Returns the
        end on the circle and whether `point` was on it already."""
        center, start, point = Vector(self.points[0]), Vector(self.points[1]), Vector(point)
        radius = (start - center).length
        offset = point - center
        if self.spatial:
            radial, along, self.arc_normal = center_arc_frame(center, start, point, self.arc_normal)
        else:
            self.arc_normal = Vector((0, 0, 1))
            radial = (start - center).normalized()
            along = self.arc_normal.cross(radial)
        if offset.length > 1e-6:
            angle = atan2(offset.dot(along), offset.dot(radial))
            self.arc_track = follow_sweep(angle, self.arc_track, offset.length < .3 * radius)
        if flip and self.arc_track:
            self.arc_track -= copysign(tau, self.arc_track)
        self.arc_sweep = sweep = self.arc_track or 0.0
        if typed is not None:
            self.arc_sweep = sweep = copysign(radians(abs(typed)) % tau, sweep)
        elif abs(offset.length - radius) <= max(0.001, radius * 2e-6):
            return list(point), True
        return list(center + radius * (radial * cos(sweep) + along * sin(sweep))), False

    def reset_face_start(self, context):
        self.shape_host = None
        if self.mesh_start is not None:
            self.start_anchor, = self.mesh_start
            self.mesh_start = None
        if self.face_start is not None:
            anchor, plane = self.face_start
            anchor.parent = anchor.cad_workbench_sketch_host = None
            anchor.matrix_world = plane
            context.view_layer.update()
            self.start_anchor, self.plane, self.face_start = anchor, plane, None
        else:
            self.plane = self.initial_plane.copy()

    def plane_on_floor(self):
        return abs(self.plane.translation.z) < 1e-7 and self.plane.col[2].xyz.normalized().z > 0.999999

    def on_floor(self):
        return (self.spatial and abs(self.plane.translation.z) < 1e-7
                and abs(self.plane.to_3x3()[2][2]) > 0.999999
                and all(abs(point[2]) <= 0.001 for point in self.points))

    def start_on_geometry(self, context, event, active, *, exact):
        from . import BREP_KEY, sketch_editor, snapping, viewport

        anchor = self.start_anchor
        if ((anchor is None and not self.free_shape and not self.spatial) or self.points or event.alt
                or context.region is None or context.region.type != "WINDOW"
                or not active.intersection(snapping.GEOMETRY_MODES | snapping.FACE_MODES)):
            return False
        workplane = "TANGENT" if self.free_shape else "SPATIAL" if self.spatial else "PLANAR"
        hit = snapping.sketch_start_hit(context, event, active, exact=exact, workplane=workplane)
        if hit is not None and hit[0] is not None and REGION_KEY in hit[0]:
            hit = None, *hit[1:]   # the fill of a sketch is no body: the curve goes on in that sketch's plane
        elif hit is not None and hit[0] is None and hit[2] is None and hit[4] is not None:
            hit = *hit[:2], sketch_editor.tilted_sketch_normal(context, hit[4]), *hit[3:]
        if hit is not None and self.spatial and anchor is None and (hit[0] is not None or hit[2] is None):
            return False   # in a sketch with curves, points on CAD bodies are placed in space
        on_mesh = hit is not None and hit[0] is None and hit[2] is not None
        if hit is None:
            if not self.free_shape or self.plane_on_floor():
                return False
            # Off any body, a free circle or rectangle goes back on the floor, even after one drawn on a face
            # moved the sketch there.
            floor = plane_point(context, event, Matrix.Identity(4))
            if floor is None:
                return False
            hit = None, Vector(floor) / millimeters_per_unit(context.scene), Vector((0, 0, 1)), "", None
        host, position, normal, label, source = hit
        align = normal is not None
        if not align and abs((self.plane.inverted_safe() @ position).z) * millimeters_per_unit(context.scene) <= 0.001:
            return False
        if on_mesh:
            plane = sketch_editor.mesh_plane(context, position, normal)
        else:
            plane = sketch_editor.face_plane(position, normal) if align else self.plane.copy()
            plane.translation = position
        origin = [0.0, 0.0, 0.0]
        link = snapped_endpoint(context, source, position, label)
        if self.kind == "ARC" and self.tangent_enabled and (source is None or not object_tangents(
                context, source, viewport.geometry(context, source) if is_profile(source) or source.get(BREP_KEY) else None,
                origin, plane, spatial=self.spatial)):
            return False
        if exact:
            self.shape_host = host
            if on_mesh:
                # The finished curve joins the sketch on this plane, or starts one there (`adopt_plane`).
                self.mesh_start = anchor,
                self.start_anchor = None
            elif anchor is not None:
                self.face_start = anchor, self.plane.copy()
                if host is not None:
                    sketch_editor.attach_to_face(anchor, host, plane)
                else:
                    anchor.matrix_world = plane
                context.view_layer.update()
                plane = anchor.matrix_world.copy()
                self.start_anchor = None
            self.plane = plane
            self.points.append(origin)
            self.connections.append(link)
            if self.kind == "ARC":
                self.arc_prompt(context)
        sketch_display(context, [origin], self.kind, plane, marker=origin, marker_message=label)
        return True

    def plane_reach(self, units):
        """How far (mm) off the drawing plane a snapped point still counts as in it. The coordinates of a mesh are
        float32: metres from the origin its flat regions are that much uneven."""
        if self.mesh_start is None:
            return 0.001
        return max(0.001, 1e-5 * units * max(map(abs, self.plane.translation)))

    def placement_point(self, context, event, active, *, exact):
        from . import curve_guides, sketch_editor, snapping

        self.guide = None
        if (self.spatial or self.free_shape) and context.region is not None and context.region.type == "WINDOW":
            units = millimeters_per_unit(context.scene)
            floor_only = bool(active & snapping.GRID_MODES) and self.axis_lock != "Z" and self.on_floor()
            # Grid alone keeps a floor drawing on the floor; with Vertex/Edge/Face on too, geometry above the
            # floor (a box's top corners) wins over the grid.
            floor_hits = floor_only and not active & (snapping.GEOMETRY_MODES | snapping.FACE_MODES)

            def on_floor(world):
                return abs(world.z) * units <= 0.001

            hit = snapping.spatial_hit(context, event, exact=exact, active=active, visible_only=True, include_source=True,
                                       accept=on_floor if floor_hits else None)
            if hit is not None and floor_hits and not on_floor(hit[0]):
                hit = None
            if self.spatial and self.points and not (self.centered and len(self.points) == 2):
                base = Vector(self.points[-1])
                if self.kind == "ARC" and len(self.points) == 2:
                    base = base.lerp(Vector(self.points[0]), 0.5)
                origin = self.plane @ (base / units)
                editing = sketch_editor.session(context)
                grid_plane = (editing.anchor.matrix_world if editing is not None and self.mesh_start is None
                              else self.plane)
                constrained = curve_guides.infer(context, event, grid_plane, origin, self.axis_lock, active, hit,
                                                 exact=exact, automatic_axes=("X", "Y") if floor_only else WORLD_AXES)
                if constrained is not None:
                    self.guide, label = constrained
                    point = (self.plane.inverted_safe() @ self.guide.point) * units
                    if abs(point.z) <= self.plane_reach(units):
                        point.z = 0
                    point = list(point)
                    link = None
                    if hit is not None and self.guide.reference is None:
                        link = snapped_endpoint(context, hit[3], hit[0], hit[1])
                    return point, link, label
            if hit is not None:
                world, label, _, source = hit
                local = (self.plane.inverted_safe() @ world) * units
                if self.free_shape or abs(local.z) <= self.plane_reach(units):
                    local.z = 0
                return list(local), snapped_endpoint(context, source, world, label), label
        raw = plane_point(context, event, self.plane)
        if raw is None:
            return None, None, ""
        return self.hinted(context, event, sketch_editor.snap_hit(context, event, self.plane, raw, exact=exact,
                                                                  active=active))

    def modal(self, context, event):
        if (panel_result := viewport_dialog.forward(self, context, event)) is not None:
            return panel_result
        result = self.drawing_modal(context, event)
        if result & {"FINISHED", "CANCELLED"}:
            self.close_drawing_panel(context)
        return result

    def drawing_modal(self, context, event):
        from . import curve_guides, sketch_editor, snapping, tangent_snap

        if (pending := getattr(self, "finish_on_release", None)) is not None:
            # Finish on the button's release: a dialog opened on the press (Spline Type) would
            # otherwise get that release and close at once.
            button, closed = pending
            if event.type == button and event.value == "RELEASE":
                self.finish_on_release = None
                if closed is None:
                    return self.finish_series(context)
                return self.finish_tool(context, closed, more=getattr(self, "finish_more", False))
            if event.type == "ESC":
                self.finish_on_release = None
            else:
                return {"RUNNING_MODAL"}
        typed_event = commit_typed = False
        if (typed := getattr(self, "typed", None)) is not None:
            typed.configure(self.input_fields())
            if event.type == "ESC" and getattr(self, "swallow_escape", False):
                # Esc first clears typed values; its release must not cancel the tool.
                if event.value == "RELEASE":
                    self.swallow_escape = False
                return {"RUNNING_MODAL"}
            if event.type == "ESC" and event.value == "PRESS" and typed.typing:
                typed.reset()
                self.swallow_escape = typed_event = True
            elif event.type in {"RET", "NUMPAD_ENTER"} and event.value == "PRESS" and typed.has_values():
                commit_typed = True
            elif typed.handle(event):
                typed_event = True
        if typed_event or commit_typed:
            pass
        elif event.type in {"ESC", "RIGHTMOUSE"}:
            if (event.type == "RIGHTMOUSE" and event.value == "PRESS" and self.kind in {"POLY", "BEZIER"}
                    and not self.single and len(self.points) >= 2):
                self.finish_on_release = "RIGHTMOUSE", False
                self.finish_more = event.shift and self.kind == "BEZIER"
                return {"RUNNING_MODAL"}
            if getattr(self, "series", None):
                if event.value != "PRESS":
                    return {"RUNNING_MODAL"}
                # Esc or right-click between splines of a Shift series: the series is done (a spline only begun
                # is dropped) and the Spline Type panel opens for all of it.
                self.reset_face_start(context)
                if event.type == "RIGHTMOUSE":
                    self.finish_on_release = "RIGHTMOUSE", None
                    return {"RUNNING_MODAL"}
                return self.finish_series(context)
            self.reset_face_start(context)
            clear_sketch(context)
            return {"CANCELLED"}
        can_toggle = self.kind == "BEZIER" or (self.kind == "ARC" and len(self.points) <= 1 and not self.centered)
        toggle = can_toggle and event.type == "T" and event.value == "PRESS" and not event.is_repeat
        if toggle:
            self.tangent_enabled = self.tangent_snap = not self.tangent_enabled
            if self.kind == "ARC":
                self.tangent = self.tangent_enabled
                self.arc_prompt(context)
        flip = (self.centered and len(self.points) == 2 and event.type == "F" and event.value == "PRESS"
                and not (event.is_repeat or typed_event))
        tangent = self.start_tangent()
        fixed_count = 2 if self.single or (self.kind == "ARC" and tangent is not None) else {
            "RECT": 2, "CIRCLE": 2, "ARC": 3,
        }.get(self.kind)
        if not commit_typed and event.value == "PRESS" and event.type in {"RET", "NUMPAD_ENTER", "C"}:
            if fixed_count:
                return {"RUNNING_MODAL"}
            closed = event.type == "C"
            if len(self.points) < (3 if closed else 2):
                return {"RUNNING_MODAL"}
            return self.finish_tool(context, closed, more=event.shift and self.kind == "BEZIER" and not self.single)
        projection = sketch_editor.PROJECTION_SHORTCUTS.get(event.type)
        if (projection and not typed_event and event.value == "PRESS"
                and not (event.ctrl or event.alt or event.shift or event.oskey)):
            editing = sketch_editor.session(context)
            if editing is not None:
                if editing.matches_projection(projection):
                    sketch_editor.align_view(context, projection)
                else:
                    self.reset_face_start(context)
                    if bpy.ops.cad_workbench.sketch_projection(projection=projection) != {"FINISHED"}:
                        clear_sketch(context)
                        return {"CANCELLED"}
                    self.begin_drawing(context, sketch_editor.session(context))
                    sketch_display(context, self.points, self.kind, self.plane)
                return {"RUNNING_MODAL"}
        if not (typed_event or commit_typed) and (
                event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE"} or event.type.startswith("NUMPAD_")):
            return {"PASS_THROUGH"}
        if event.type == "BACK_SPACE" and event.value == "PRESS" and not typed_event:
            if self.points:
                self.points.pop()
                self.connections.pop()
                self.axis_lock = self.arc_sweep = self.arc_track = self.arc_normal = None
                self.typed.reset()
                if not self.points:
                    self.reset_face_start(context)
            if self.kind == "ARC":
                self.arc_prompt(context)
            sketch_display(context, self.ordered_points(self.points), self.kind, self.plane, tangent=self.start_tangent(),
                           spline_type=self.spline_type)
        axis_key = (self.spatial and self.points and event.type in WORLD_AXES and event.value == "PRESS"
                    and not (event.alt or event.ctrl or event.shift or event.oskey))
        if axis_key and not event.is_repeat:
            self.axis_lock = None if self.axis_lock == event.type else event.type
        motion = (event.type in {"MOUSEMOVE", "LEFT_ALT", "RIGHT_ALT", "LEFT_CTRL", "RIGHT_CTRL",
                                 "LEFT_SHIFT", "RIGHT_SHIFT"}
                  or axis_key or toggle or flip or typed_event)
        if motion or commit_typed or (event.type == "LEFTMOUSE" and event.value == "PRESS"):
            is_click = event.type == "LEFTMOUSE" or commit_typed
            active = curve_snap_modes(context, event, free=self.free, face=self.spatial or self.free_shape)
            leading = self.centered and len(self.points) == 2
            if leading:
                active = active - snapping.GRID_MODES   # the end stays on the circle, not on the grid
            if self.start_on_geometry(context, event, active, exact=is_click):
                return {"RUNNING_MODAL"}
            point, link, snapped = self.placement_point(context, event, active, exact=is_click)
            touches, touch = self.tangent_points(context, event, active, point, snapped, exact=is_click)
            if touch is not None:
                point, link, snapped, self.guide = list(touch[0]), None, tangent_snap.LABEL, None
            if point is None:
                self.show_input(context, None)
                sketch_display(context, self.ordered_points(self.points), self.kind, self.plane, tangent=tangent,
                               spline_type=self.spline_type)
            else:
                typed_values = bool(self.points) and self.typed.has_values()
                if typed_values:
                    point, link = self.typed_point(point), None
                    values = self.typed.values()
                    if (values.get("Angle") is not None or values.get("Corner") is not None or self.guide is None):
                        self.guide, snapped = None, ""
                    else:
                        self.guide.point = self.plane @ (Vector(point) / millimeters_per_unit(context.scene))
                        self.guide.reference = None
                        snapped = snapped.split(" · ")[0]
                if leading:
                    # Only the direction of the cursor counts, unless it snapped to a point of the circle itself.
                    typed_angle = self.typed.values().get("Angle") if typed_values else None
                    point, on_circle = self.lead_arc(point, typed_angle, flip=flip)
                    if not on_circle:
                        link, snapped, self.guide = None, "", None
                closes = (
                    not typed_values and not self.axis_lock and not fixed_count and len(self.points) >= 3
                    and sketch_editor.near_point(context, event, self.plane, self.points[0])
                )
                if closes and is_click:
                    self.finish_on_release = "LEFTMOUSE", True
                    self.finish_more = event.shift and self.kind == "BEZIER" and not self.single
                    return {"RUNNING_MODAL"}
                if closes:
                    point, link, snapped = self.points[0], None, "Close loop"
                is_new = not self.points or (Vector(point) - Vector(self.points[-1])).length > 0.001
                if self.kind == "ARC" and self.tangent_enabled and len(self.points) == 1:
                    # While hovering, only a snapped point can sit on the end of another curve.
                    at_curve = is_click or any(word in snapped.lower() for word in ("vertex", "endpoint", "grid"))
                    tangent = self.start_tangent(point, at_curve=at_curve)
                    fixed_count = 3 if tangent is None else 2
                if is_click and is_new:
                    # Tangent Arc with neither point on a curve end has no tangent to follow: it is drawn as a
                    # three-point arc (start, end, bend) instead of refusing the click.
                    if tangent is not None and self.kind == "ARC":
                        chord = Vector(point) - Vector(self.points[0])
                        if chord.cross(tangent).length <= 0.001:
                            self.report({"INFO"}, "Choose an arc end away from the tangent line.")
                            return {"RUNNING_MODAL"}
                    elif self.kind == "ARC" and len(self.points) == 2 and not leading:
                        chord = (Vector(self.points[1]) - Vector(self.points[0])).normalized()
                        if (Vector(point) - Vector(self.points[0])).cross(chord).length <= 0.001:
                            self.report({"INFO"}, "Pull the bend away from the line between the endpoints.")
                            return {"RUNNING_MODAL"}
                    self.start_anchor = None
                    self.points.append(point)
                    self.connections.append(link)
                    self.end_touch = None if touch is None else (list(point), touch[1])
                    touches = ()
                    tangent = self.start_tangent()
                    self.axis_lock = None
                    self.guide = None
                    self.typed.configure(self.input_fields())
                    self.typed.reset()
                    if len(self.points) == fixed_count:
                        return self.finish_tool(context, self.kind == "RECT")
                    if self.kind == "ARC":
                        self.arc_prompt(context)
                shown = [*self.points, point] if motion and is_new and not closes else self.points
                if self.kind != "BEZIER" or not self.tangent_enabled or closes:
                    arriving = None
                elif shown is self.points:
                    arriving = self.touch_direction()
                else:
                    arriving = None if touch is None else touch[1]
                guide = self.guide
                follows_start = self.kind != "ARC" or bool(self.start_tangents())
                if (tangent is not None and follows_start and self.points and not closes
                        and context.region_data is not None):
                    units = millimeters_per_unit(context.scene)
                    start = self.plane @ (Vector(self.points[0]) / units)
                    length = max((Vector(point) - Vector(self.points[0])).length / units * .4,
                                 context.region_data.view_distance * .035)
                    direction = (self.plane.to_3x3() @ tangent).normalized()
                    guide = curve_guides.Guide("TANGENT", start, start + direction * length)
                if tangent is not None and self.points and not closes and not snapped:
                    snapped = "Tangent"
                sketch_display(context, self.ordered_points(shown), self.kind, self.plane,
                               marker=point if snapped else None, closed=closes, marker_message=snapped,
                               guide=None if closes else guide, tangent=tangent, spline_type=self.spline_type,
                               end_tangent=arriving, touches=() if closes else touches)
                self.show_input(context, None if closes else point)
        return {"RUNNING_MODAL"}

    def tangent_points(self, context, event, active, point, snapped, *, exact):
        """Where the line, spline or Tangent Arc being drawn would touch the circle under the pointer: the world
        points to show, and the one to snap to as (point, direction), or None."""
        from . import sketch_editor, tangent_snap

        if (point is None or not self.points or "EDGE" not in active or self.axis_lock or self.typed.has_values()
                or self.kind not in {"POLY", "BEZIER", "ARC"}):
            return (), None
        leaving = self.start_tangents() if self.kind == "ARC" else []
        if self.kind == "BEZIER" and not self.tangent_enabled or self.kind == "ARC" and (
                len(self.points) != 1 or not leaving):
            return (), None
        shown, hit = tangent_snap.find(
            context, event, self.plane, self.points, self.touch_cache, spatial=self.spatial, exact=exact, kind=self.kind,
            spline_type=self.spline_type, tangent=self.start_tangent() if self.kind == "BEZIER" else None, leaving=leaving)
        if hit is None:
            return shown, None
        if any(word in snapped.lower() for word in ("vertex", "endpoint", "midpoint")):
            # A point of another curve closer to the pointer wins.
            pixel = sketch_editor.project(context, self.plane @ (Vector(point) / millimeters_per_unit(context.scene)))
            if pixel is not None and (pixel - sketch_editor.cursor_position(context, event)).length <= hit[2]:
                return shown, None
        return shown, hit[:2]

    def touch_direction(self):
        """The direction the curve arrives in at its last placed point, if that is a tangent point of a circle."""
        if self.end_touch is not None and self.points and self.end_touch[0] == self.points[-1]:
            return self.end_touch[1]
        return None

    def point_tangents(self, point):
        key = tuple(round(value, 3) for value in point), self.plane.copy().freeze()
        if key not in self.tangent_cache:
            self.tangent_cache[key] = tangents_at(bpy.context, point, self.plane, spatial=self.spatial)
        return self.tangent_cache[key]

    def start_tangents(self):
        """The directions a Tangent Arc may leave its first point in: a corner offers one per side."""
        if self.kind != "ARC" or not self.tangent_enabled or not self.points:
            return []
        return self.point_tangents(self.points[0])

    def start_tangent(self, end=None, *, at_curve=True):
        """`end` is the point under the cursor (the last placed one otherwise)."""
        if self.kind == "ARC":
            if not self.tangent_enabled or not self.points:
                return None
            leaving = self.start_tangents()
            if end is None and len(self.points) > 1:
                end = self.points[1]
            if end is not None:
                arriving = self.point_tangents(end) if at_curve else []
                best = best_arc_tangent(self.points[0], end, leaving, arriving)
                if best is not None:
                    return best
            return leaving[0] if leaving else None
        if self.tangent_enabled and self.connections:
            return curve_endpoint_direction(self.connections[0], self.plane, spatial=self.spatial)
        return None

    def finish_series(self, context):
        """Open the Spline Type panel for the splines finished with Shift (the last one holds the others)."""
        series, self.series = self.series, []
        self.close_drawing_panel(context)
        draft = series.pop()
        draft.others = series
        return self.open_spline_type(draft)

    def open_spline_type(self, draft):
        key = uuid4().hex
        _spline_drafts[key] = draft
        result = bpy.ops.cad_workbench.spline_type("INVOKE_DEFAULT", True, draft_token=key)
        if result != {"RUNNING_MODAL"}:
            _spline_drafts.pop(key, None)
        return {"FINISHED"} if result == {"RUNNING_MODAL"} else result

    def finish_tool(self, context, closed, *, more=False):
        if self.kind == "BEZIER":
            sketch = {"kind": "BEZIER", "points": self.points, "closed": closed, "spline_type": self.spline_type}
            if not closed and len(self.connections) >= 2:
                # Both ends that land on the end of another curve can join it smoothly; the Spline Type panel
                # turns each one on or off (T while drawing sets the default).
                suffix = "" if self.tangent_enabled else "_off"
                start = curve_endpoint_direction(self.connections[0], self.plane, spatial=self.spatial)
                end = curve_endpoint_direction(self.connections[-1], self.plane, spatial=self.spatial)
                if start is not None:
                    sketch["start_tangent" + suffix] = list(start)
                if end is not None:
                    sketch["end_tangent" + suffix] = list(-end)   # arrive heading into the other curve
                elif (direction := self.touch_direction()) is not None:
                    sketch["end_tangent" + suffix] = list(direction)
            draft = SplineDraft(self.plane.copy(), sketch, connections=self.connections, face_start=self.face_start,
                                on_mesh=self.mesh_start is not None)
            series = getattr(self, "series", [])
            if more:
                # Shift: keep drawing; one Spline Type panel at the end applies to the whole series.
                series.append(draft)
                self.series = series
                series_display(context, [(item.matrix, item.sketch) for item in series])
                self.points, self.connections = [], []
                self.face_start, self.axis_lock, self.guide = None, None, None
                if self.mesh_start is not None:
                    self.reset_face_start(context)   # the next one may start elsewhere
                self.typed.configure(())
                self.show_input(context, None)
                sketch_display(context, [], self.kind, self.plane)
                return {"RUNNING_MODAL"}
            self.close_drawing_panel(context)
            if series:
                self.series = []
                draft.others = series
            return self.open_spline_type(draft)
        clear_sketch(context)
        name = next(label for kind, label, _ in PROFILE_KINDS if kind == self.kind)
        try:
            if self.kind == "CIRCLE":
                center, rim = map(Vector, self.points)
                matrix = self.plane.copy()
                matrix.translation = self.plane @ (center / millimeters_per_unit(context.scene))
                obj = create_profile(context, f"CAD {name}", matrix, radius=(rim - center).length)
            else:
                points = rectangle_points(*self.points) if self.kind == "RECT" else self.ordered_points(self.points)
                sketch = {"kind": self.kind, "points": points, "closed": closed}
                if not closed and (tangent := self.start_tangent()) is not None:
                    sketch["start_tangent"] = list(tangent)
                obj = create_profile(context, f"CAD {name}", self.plane, sketch=sketch)
                if self.kind != "RECT":
                    link_endpoints(obj, self.ordered_connections(), all_points=self.kind == "ARC")
            if self.free_shape:
                from . import sketch_editor

                # A circle or rectangle on a face away from the sketch plane gets its own sketch there.
                sketch_editor.adopt_plane(context, obj, self.shape_host)
            elif self.mesh_start is not None:
                adopt_mesh_plane(context, obj)
        except ERRORS as error:
            self.reset_face_start(context)
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}

    def draw(self, context):
        if self.kind == "CIRCLE":
            self.layout.prop(self, "radius")
        else:
            self.layout.prop(self, "size")
            self.layout.prop(self, "closed")

    def execute(self, context):
        from . import sketch_editor

        if self.target:
            obj = bpy.data.objects.get(self.target)
            if obj is None or CIRCLE_KEY not in obj:
                return {"CANCELLED"}
            try:
                rebuild_history(context, {}, changed_profiles={obj: self.radius})
            except ERRORS as error:
                self.report({"ERROR"}, str(error))
                return {"CANCELLED"}
            obj[CIRCLE_KEY] = self.radius
            sketch_editor.invalidate(context)
            if obj.type == "CURVE":
                for index, point in enumerate(obj.data.splines[0].bezier_points):
                    angle = index * tau / 4
                    length = self.radius / millimeters_per_unit(context.scene)
                    co = Vector((cos(angle), sin(angle), 0)) * length
                    direction = Vector((-sin(angle), cos(angle), 0)) * length * 0.5522847498307936
                    point.handle_left_type = point.handle_right_type = "FREE"
                    point.co, point.handle_left, point.handle_right = co, co - direction, co + direction
            return {"FINISHED"}

        label = next(label for kind, label, _ in PROFILE_KINDS if kind == self.kind)
        name = f"CAD {label}"
        try:
            if self.kind == "CIRCLE":
                create_profile(context, name, context.scene.cursor.matrix, radius=self.radius)
                return {"FINISHED"}
            coordinates = ((-0.5, -0.3), (0.5, -0.3), (0.5, 0.3), (-0.5, 0.3))
            if self.kind == "ARC" or not self.closed:
                coordinates = ((-0.5, 0.0), (0, 0.35), (0.5, 0.0))
            sketch = {"kind": self.kind, "closed": self.kind == "RECT" or self.closed and self.kind != "ARC",
                      "points": [[x * self.size, y * self.size, 0] for x, y in coordinates]}
            create_profile(context, name, context.scene.cursor.matrix, sketch=sketch)
        except ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


def is_editable_spline(obj):
    return editable_points(obj) and SKETCH_KEY in obj and json.loads(obj[SKETCH_KEY])["kind"] == "BEZIER"


def draw_control_polygon(obj, model):
    if len(model.points) < 2 or not is_editable_spline(obj):
        return
    definition = json.loads(obj[SKETCH_KEY])
    if definition.get("spline_type") == "CONTROL":
        points = model.points
        if definition["closed"]:
            points = [*points, points[0]]
        model.draw_lines("control_polygon", [point for pair in pairwise(points) for point in pair],
                         (.55, .74, .85, .8))


@dataclass
class SplineDraft:
    matrix: object
    sketch: dict
    obj: object = None
    connections: tuple = ()
    face_start: tuple | None = None
    on_mesh: bool = False
    others: list = field(default_factory=list)   # the rest of a Shift series: the panel applies to them too


class CADWORKBENCH_OT_spline_type(viewport_dialog.ViewportDialog, bpy.types.Operator):
    bl_idname = "cad_workbench.spline_type"
    bl_label = "Spline Type"
    bl_options = {"UNDO"}

    spline_type: EnumProperty(name="Type", items=SPLINE_TYPES, options={"SKIP_SAVE"})
    subdivisions: IntProperty(name="Subdivision Levels", min=0, max=4, default=0,
                              description="Double the number of spline spans at each level without changing the shape",
                              options={"SKIP_SAVE"})
    degree: IntProperty(name="Degree", min=1, max=7, default=3, options={"SKIP_SAVE"},
                        description="Degree of the B-spline through the control points")
    tangent_start: BoolProperty(name="Tangent Start", options={"SKIP_SAVE"},
                                description="Leave the first point along the curve it starts on")
    tangent_end: BoolProperty(name="Tangent End", options={"SKIP_SAVE"},
                              description="Arrive at the last point along the curve it ends on")
    draft_token: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    target: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and context.area is not None and context.area.type == "VIEW_3D"

    def invoke(self, context, event):
        draft = _spline_drafts.get(self.draft_token)
        if draft is None:
            obj = self.source(context)
            if not is_editable_spline(obj):
                return {"CANCELLED"}
            draft = SplineDraft(obj.matrix_world.copy(), json.loads(obj[SKETCH_KEY]), obj=obj)
            self.draft_token = uuid4().hex
            _spline_drafts[self.draft_token] = draft
        context.area.header_text_set(None)
        self.spline_type = draft.sketch.get("spline_type", "FIT")
        self.degree = draft.sketch.get("spline_degree") or 3
        self.tangent_start = "start_tangent" in draft.sketch
        self.tangent_end = "end_tangent" in draft.sketch
        self.check(context)
        return (viewport_dialog.start(self, context, None)
                or context.window_manager.invoke_props_dialog(self, width=330))

    def source(self, context):
        return bpy.data.objects.get(self.target) if self.target else context.active_object

    def draw(self, context):
        draft = _spline_drafts.get(self.draft_token)
        sketch = draft.sketch if draft is not None else {}
        draw_spline_types(self.layout, self, "spline_type", sketch.get("spline_type", "FIT") if sketch else None)
        ends = [name for name, key in (("tangent_start", "start_tangent"), ("tangent_end", "end_tangent"))
                if key in sketch or key + "_off" in sketch]
        if ends:
            row = self.layout.row(align=True)
            for name in ends:
                row.prop(self, name)
        if draft is not None and draft.others:
            viewport_dialog.note(self.layout, f"Applies to {len(draft.others) + 1} splines")
        if self.spline_type == "CONTROL":
            self.layout.prop(self, "degree")
            self.layout.prop(self, "subdivisions")
            if (draft := _spline_drafts.get(self.draft_token)) is not None:
                points = len(draft.sketch["points"])
                degree = 0 if draft.sketch["closed"] else min(self.degree, points - 1)
                count = (points - degree) * 2**self.subdivisions + degree
                viewport_dialog.note(self.layout, f"{count} control points")

    def check(self, context):
        from . import cad_ui

        draft = _spline_drafts.get(self.draft_token)
        if draft is None:
            return False
        sketch = self.result_sketch(draft)
        sketch_display(context, sketch["points"], "BEZIER", draft.matrix, closed=sketch["closed"],
                       tangent=sketch.get("start_tangent"), spline_type=self.spline_type,
                       spline_degree=sketch.get("spline_degree"), end_tangent=sketch.get("end_tangent"),
                       spline_knots=sketch.get("spline_knots"))
        series_display(context, [(other.matrix, self.result_sketch(other)) for other in draft.others])
        cad_ui.set_active_tool(context, "Spline Type")
        return True

    def cancel(self, context):
        draft = _spline_drafts.pop(self.draft_token, None)
        # The first spline of a series may have moved the sketch onto a face: undo that.
        for item in reversed([*draft.others, draft] if draft is not None else []):
            if item.face_start is not None:
                anchor, plane = item.face_start
                anchor.parent = anchor.cad_workbench_sketch_host = None
                anchor.matrix_world = plane
                context.view_layer.update()
        clear_sketch(context)

    def result_sketch(self, draft):
        sketch = dict(draft.sketch)
        for key, enabled in (("start_tangent", self.tangent_start), ("end_tangent", self.tangent_end)):
            direction = sketch.pop(key, None) or sketch.pop(key + "_off", None)
            if direction is not None:
                sketch[key if enabled else key + "_off"] = direction
        if self.spline_type == "CONTROL":
            return refine_control_sketch({**sketch, "spline_degree": self.degree}, self.subdivisions)
        return {**sketch, "spline_type": self.spline_type}

    def execute(self, context):
        from . import cad_interaction, sketch_editor

        draft = _spline_drafts.get(self.draft_token)
        if draft is None:
            obj = self.source(context)
            if not is_editable_spline(obj):
                return {"CANCELLED"}
            draft = SplineDraft(obj.matrix_world.copy(), json.loads(obj[SKETCH_KEY]), obj=obj)
        sketch = self.result_sketch(draft)
        try:
            if draft.obj is None:
                for item in [*draft.others, draft]:
                    made = self.result_sketch(item)
                    obj = create_profile(context, "CAD B-Spline" if self.spline_type == "CONTROL" else "CAD Bézier",
                                         item.matrix, sketch=made)
                    if not made["closed"] and item.connections:
                        ends = [item.connections[0], *([None] * (len(made["points"]) - 2)), item.connections[-1]]
                        link_endpoints(obj, ends)
                    if item.on_mesh:
                        adopt_mesh_plane(context, obj)
            else:
                commit_points(context, {draft.obj: (SKETCH_KEY, json.dumps(sketch))})
                if len(sketch["points"]) != len(draft.sketch["points"]):
                    cad_interaction.clear_selection(context)
        except ERRORS as error:
            self.cancel(context)
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        _spline_drafts.pop(self.draft_token, None)
        clear_sketch(context)
        sketch_editor.invalidate(context)
        return {"FINISHED"}


def sketch_point_count_limit(sketch):
    return 3 if sketch["closed"] else 2


def shift_joints(sketch, start, step, removed=None):
    """Renumber the joints and corner bevels after inserting (step 1) or removing (step -1) a point at `start`."""
    for name in ("joints", "corners"):
        shifted = {}
        for key, token in sketch.get(name, {}).items():
            index = int(key)
            if index == removed:
                continue
            shifted[str(index + step if index >= start else index)] = token
        if name in sketch or shifted:
            sketch[name] = shifted
    return sketch


def pole_station(knots, index, degree):
    """The parameter a control point pulls on most: the mean of the knots inside its reach."""
    return sum(knots[index + 1:index + degree + 1]) / degree


def insert_sketch_point(sketch, index):
    """A new point halfway between point `index` and the next one (the first one on a closed sketch)."""
    points = sketch["points"]
    following = index + 1
    if following >= len(points):
        if not sketch["closed"]:
            raise ValueError("Add points between two points of an open curve.")
        following = 0
    middle = [(a + b) / 2 for a, b in zip(points[index], points[following])]
    sketch = shift_joints(sketch, index + 1, 1)
    sketch["points"] = [*points[:index + 1], middle, *points[index + 1:]]
    degree = min(sketch.get("spline_degree") or 3, len(points) - 1)
    if own_knots(knots := sketch.get("spline_knots"), len(points), degree):
        # The new control point brings a knot of its own, in the middle of the knot span it sits in.
        station = (pole_station(knots, index, degree) + pole_station(knots, following, degree)) / 2
        span = min(bisect_right(knots, station), len(knots) - degree - 1)
        sketch["spline_knots"] = [*knots[:span], (knots[span - 1] + knots[span]) / 2, *knots[span:]]
    return sketch


def remove_sketch_point(sketch, index):
    if len(sketch["points"]) <= sketch_point_count_limit(sketch):
        raise ValueError("The curve needs at least " + ("three points." if sketch["closed"] else "two points."))
    count = len(sketch["points"])
    degree = min(sketch.get("spline_degree") or 3, count - 1)
    sketch = shift_joints(sketch, index, -1, removed=index)
    if own_knots(knots := sketch.get("spline_knots"), count, degree) and count > degree + 1:
        # The control point takes the inner knot nearest to it along.
        station = pole_station(knots, index, degree)
        nearest = min(range(degree + 1, count), key=lambda position: abs(knots[position] - station))
        sketch["spline_knots"] = [*knots[:nearest], *knots[nearest + 1:]]
    sketch["points"] = [point for position, point in enumerate(sketch["points"]) if position != index]
    if index == 0:
        sketch.pop("start_tangent", None)
        sketch.pop("start_tangent_off", None)
    if index == len(sketch["points"]):   # the old last point
        sketch.pop("end_tangent", None)
        sketch.pop("end_tangent_off", None)
    return sketch


_bevel_handles = set()


def bevel_targets(context):
    """Selected corner points of polylines and rectangles: {curve: [0-based point indices]}."""
    groups = context.window_manager.cad_workbench_selection.points_by_curve
    targets = {}
    for obj in context.selected_objects:
        ids = groups.get(str(obj.session_uid), ())
        if not ids or SKETCH_KEY not in obj or TRIMMED_KEY in obj:
            continue
        sketch = json.loads(obj[SKETCH_KEY])
        if sketch["kind"] not in {"POLY", "RECT"}:
            continue
        count = len(sketch["points"])
        corners = [index - 1 for index in ids
                   if 0 <= index - 1 < count and (sketch["closed"] or 0 < index - 1 < count - 1)]
        if corners:
            targets[obj] = corners
    return targets


class CADWORKBENCH_OT_bevel_corner(viewport_dialog.ViewportDialog, bpy.types.Operator):
    bl_idname = "cad_workbench.bevel_corner"
    bl_label = "Bevel Corner"
    bl_description = "Round off (Fillet) or cut (Chamfer) the selected corner points of polylines and rectangles"
    bl_options = {"UNDO"}

    mode: EnumProperty(name="Mode", items=(("FILLET", "Fillet", "Round the corner with an arc of this radius"),
                                           ("CHAMFER", "Chamfer", "Cut the corner this far along each side")),
                       default="FILLET", options={"SKIP_SAVE"})
    size: FloatProperty(name="Radius (mm)", default=5.0, min=0.0, precision=3, options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and bool(bevel_targets(context))

    def invoke(self, context, event):
        self.targets = bevel_targets(context)
        if not self.targets:
            self.report({"INFO"}, "Select corner points of a polyline or rectangle.")
            return {"CANCELLED"}
        self.originals = {obj: obj[SKETCH_KEY] for obj in self.targets}
        obj, indices = next(iter(self.targets.items()))
        sketch = json.loads(obj[SKETCH_KEY])
        existing = sketch.get("corners", {}).get(str(indices[0]))
        if existing:
            self.mode, self.size = existing["kind"], existing["size"]
        else:
            points = [Vector(point) for point in self.corner_points(sketch)]
            index = indices[0]
            legs = [(points[index] - points[(index + step) % len(points)]).length for step in (-1, 1)]
            self.size = round(max(min(legs) * 0.2, 0.001), 3)
        count = sum(map(len, self.targets.values()))
        title = "Bevel Corner" + (f" · {count} corners" if count > 1 else "")
        self.handle_drag = None
        self.handle_frame = self.corner_frame(obj, indices[0])
        started = viewport_dialog.start(self, context, title)
        if started is None:
            return context.window_manager.invoke_props_dialog(self)
        self.area = context.area
        for stale in list(_bevel_handles):
            bpy.types.SpaceView3D.draw_handler_remove(stale, "WINDOW")
            _bevel_handles.discard(stale)
        self.draw_handle = bpy.types.SpaceView3D.draw_handler_add(self.draw_manipulator, (), "WINDOW", "POST_PIXEL")
        self.preview_handle = bpy.types.SpaceView3D.draw_handler_add(self.draw_preview, (), "WINDOW", "POST_VIEW")
        _bevel_handles.update((self.draw_handle, self.preview_handle))
        self.check(context)
        return started

    def corner_frame(self, obj, index):
        """World corner point, inward bisector (unit) and the corner angle of the curve's point `index`."""
        sketch = json.loads(self.originals[obj])
        points = [Vector(point) for point in self.corner_points(sketch)]
        corner = points[index]
        legs = [points[(index + step) % len(points)] - corner for step in (-1, 1)]
        if min(leg.length for leg in legs) < 1e-9:
            return None
        a, b = (leg.normalized() for leg in legs)
        angle = a.angle(b)
        if angle < 1e-4 or abs(angle - pi) < 1e-4:
            return None
        units = millimeters_per_unit(bpy.context.scene)
        matrix = obj.matrix_world
        world = matrix @ (corner / units)
        inward = (matrix.to_3x3() @ (a + b).normalized()).normalized()
        return world, inward, angle, units

    def handle_offset(self):
        """Signed millimetres along the bisector: + toward the inside (the fillet arc's middle), - a chamfer."""
        if self.handle_frame is None:
            return 0.0
        angle = self.handle_frame[2]
        if self.mode == "CHAMFER":
            return -self.size
        return self.size * (1 / sin(angle / 2) - 1)

    def set_from_offset(self, offset):
        angle = self.handle_frame[2]
        if offset >= 0:
            self.mode, self.size = "FILLET", round(offset / (1 / sin(angle / 2) - 1), 3)
        else:
            self.mode, self.size = "CHAMFER", round(-offset, 3)

    def projected_handle(self, context):
        from bpy_extras.view3d_utils import location_3d_to_region_2d

        if self.handle_frame is None or context.region_data is None:
            return None
        world, inward, _, units = self.handle_frame
        point = world + inward * (self.handle_offset() / units)
        pixel = location_3d_to_region_2d(context.region, context.region_data, point)
        ahead = location_3d_to_region_2d(context.region, context.region_data, point + inward * (100 / units))
        if pixel is None or ahead is None or (ahead - pixel).length < 1e-3:
            return None
        return pixel, (ahead - pixel).normalized(), 100 / (ahead - pixel).length

    def draw_manipulator(self):
        from . import offset_interaction

        context = bpy.context
        if context.area != getattr(self, "area", None) or (handle := self.projected_handle(context)) is None:
            return
        pixel, direction, _ = handle
        scale = max(1, context.preferences.system.ui_scale)
        shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        gpu.state.blend_set("ALPHA")
        color = (1, .64, .26, 1) if self.handle_drag else (.98, .82, .41, 1)
        offset_interaction.draw_double_arrow(shader, pixel, direction, scale, color)
        gpu.state.blend_set("NONE")

    def remove_manipulator(self):
        removed = False
        for name in ("draw_handle", "preview_handle"):
            handle = getattr(self, name, None)
            if handle is not None:
                if handle in _bevel_handles:
                    bpy.types.SpaceView3D.draw_handler_remove(handle, "WINDOW")
                    _bevel_handles.discard(handle)
                setattr(self, name, None)
                removed = True
        if removed:
            self.area.tag_redraw()

    def modal(self, context, event):
        from . import cad_move, snapping

        if event.type == "LEFTMOUSE" and event.value == "PRESS" and context.region is not None:
            mouse = cad_move.pointer_position(context, event)
            handle = self.projected_handle(context)
            scale = max(1, context.preferences.system.ui_scale)
            if handle is not None and (mouse - handle[0]).length <= 20 * scale:
                self.handle_drag = (mouse, handle[1], handle[2], self.handle_offset())
                return {"RUNNING_MODAL"}
        if self.handle_drag is not None:
            if event.type == "LEFTMOUSE" and event.value == "RELEASE":
                self.handle_drag = None
                context.area.tag_redraw()
                return {"RUNNING_MODAL"}
            if event.type == "MOUSEMOVE":
                start, direction, ratio, offset = self.handle_drag
                event = snapping.fine_event(self, event, self.handle_drag)
                delta = (cad_move.pointer_position(context, event) - start).dot(direction) * ratio
                self.set_from_offset(offset + delta)
                self.check(context)
                context.area.tag_redraw()
                return {"RUNNING_MODAL"}
        result = viewport_dialog.forward(self, context, event) or {"CANCELLED"}
        if result & {"FINISHED", "CANCELLED"}:
            self.remove_manipulator()
        return result

    @staticmethod
    def corner_points(sketch):
        if sketch["kind"] == "RECT" and len(sketch["points"]) == 2:
            return rectangle_points(*sketch["points"])
        return sketch["points"]

    def draw(self, context):
        self.layout.row(align=True).prop(self, "mode", expand=True)
        self.layout.prop(self, "size", text="Radius (mm)" if self.mode == "FILLET" else "Distance (mm)")

    def updates(self):
        updates = {}
        for obj, indices in self.targets.items():
            sketch = json.loads(self.originals[obj])
            corners = dict(sketch.get("corners", {}))
            for index in indices:
                if self.size <= 0:
                    corners.pop(str(index), None)
                else:
                    corners[str(index)] = {"kind": self.mode, "size": self.size}
            sketch["corners"] = corners
            updates[obj] = (SKETCH_KEY, json.dumps(sketch))
        return updates

    def check(self, context):
        """Draw the bevelled outline as an overlay only: the curve, its regions and history change on OK."""
        lines = []
        units = millimeters_per_unit(context.scene)
        for obj, (_, value) in self.updates().items():
            sketch = json.loads(value)
            path = sketch_path(sketch["points"], sketch["kind"], sketch["closed"], None, corners=sketch.get("corners"))
            lines.append([obj.matrix_world @ (Vector(point) / units) for point in path])
        self.preview_lines = lines
        if context.area is not None:
            context.area.tag_redraw()
        return True

    def draw_preview(self):
        context = bpy.context
        if context.area != getattr(self, "area", None):
            return
        shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
        shader.bind()
        shader.uniform_float("viewportSize", (context.region.width, context.region.height))
        shader.uniform_float("lineWidth", 2.5 * max(1, context.preferences.system.ui_scale))
        shader.uniform_float("color", (1, .64, .26, 1))
        gpu.state.blend_set("ALPHA")
        gpu.state.depth_test_set("NONE")
        for line in getattr(self, "preview_lines", ()):
            if len(line) > 1:
                batch_for_shader(shader, "LINE_STRIP", {"pos": [tuple(point) for point in line]}).draw(shader)
        gpu.state.blend_set("NONE")

    def cancel(self, context):
        self.remove_manipulator()

    def execute(self, context):
        from . import sketch_editor

        self.remove_manipulator()
        if not getattr(self, "targets", None):
            self.targets = bevel_targets(context)
            self.originals = {obj: obj[SKETCH_KEY] for obj in self.targets}
        if not self.targets:
            return {"CANCELLED"}
        try:
            commit_points(context, self.updates())
        except ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        sketch_editor.invalidate(context)
        return {"FINISHED"}


class CADWORKBENCH_OT_sketch_point(viewport_dialog.ViewportDialog, bpy.types.Operator):
    bl_idname = "cad_workbench.sketch_point"
    bl_label = "Curve Point"
    bl_description = "Edit the coordinates of this curve point (local millimetres), or add or remove a point"
    bl_options = {"UNDO"}

    target: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    index: IntProperty(options={"HIDDEN", "SKIP_SAVE"})
    action: EnumProperty(items=(("EDIT", "Edit", ""), ("INSERT", "Insert", "Add a point after this one"),
                                ("REMOVE", "Remove", "Remove this point")), options={"HIDDEN", "SKIP_SAVE"})
    x: FloatProperty(name="X (mm)", precision=3, options={"SKIP_SAVE"})
    y: FloatProperty(name="Y (mm)", precision=3, options={"SKIP_SAVE"})
    z: FloatProperty(name="Z (mm)", precision=3, options={"SKIP_SAVE"})

    def curve(self):
        obj = bpy.data.objects.get(self.target)
        if obj is None or SKETCH_KEY not in obj or TRIMMED_KEY in obj:
            return None, None
        sketch = json.loads(obj[SKETCH_KEY])
        return (obj, sketch) if 0 <= self.index < len(sketch["points"]) else (None, None)

    def invoke(self, context, event):
        obj, sketch = self.curve()
        if obj is None:
            return {"CANCELLED"}
        if self.action != "EDIT":
            return self.execute(context)
        self.x, self.y, self.z = sketch["points"][self.index]
        self.check(context)
        return (viewport_dialog.start(self, context, f"{obj.name} · Point {self.index + 1}")
                or context.window_manager.invoke_props_dialog(self))

    def draw(self, context):
        for axis in "xyz":
            self.layout.prop(self, axis)

    def edited(self, sketch):
        points = [list(point) for point in sketch["points"]]
        points[self.index] = [self.x, self.y, self.z]
        return points

    def check(self, context):
        obj, sketch = self.curve()
        if obj is None or context.area is None:
            return False
        sketch_display(context, self.edited(sketch), sketch["kind"], obj.matrix_world, closed=sketch["closed"],
                       tangent=sketch.get("start_tangent"), spline_type=sketch.get("spline_type", "FIT"),
                       spline_degree=sketch.get("spline_degree"), end_tangent=sketch.get("end_tangent"),
                       spline_knots=sketch.get("spline_knots"))
        return True

    def cancel(self, context):
        clear_sketch(context)

    def execute(self, context):
        from . import sketch_editor

        obj, sketch = self.curve()
        if obj is None:
            return {"CANCELLED"}
        try:
            if self.action == "EDIT":
                commit_point_move(context, obj, self.edited(sketch), self.index,
                                  linked_points(context, obj, self.index, sketch))
            else:
                changed = (insert_sketch_point if self.action == "INSERT" else remove_sketch_point)(sketch, self.index)
                commit_points(context, {obj: (SKETCH_KEY, json.dumps(changed))})
                from . import cad_interaction

                cad_interaction.clear_selection(context)
        except ERRORS as error:
            self.cancel(context)
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        clear_sketch(context)
        sketch_editor.invalidate(context)
        return {"FINISHED"}


def select_curve(context, obj):
    show_history_source(context, obj)
    for selected in context.selected_objects:
        selected.select_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj


def can_recenter_curve(obj, consumers):
    """Whether the origin of the curve can move while every step built from it stays as it is. Left alone: curves
    computed in place from others (Bridge Curve), joined sources, fills computed in the curve's own space, and a
    profile revolved about its own origin."""
    from . import history_inputs, is_placed_step, offset_tools, revolve

    if (obj.type != "EMPTY" or obj.get(TRIM_REMOVED_KEY) or obj.get(JOIN_SOURCE_KEY) or history_inputs(obj)
            or not (SKETCH_KEY in obj or TRIMMED_KEY in obj) or obj.library is not None
            or obj.override_library is not None):
        return False
    for step in consumers.get(obj, ()):
        if REGION_KEY in step:
            if step.cad_workbench_operand_a in (None, obj):
                return False
        elif is_placed_step(step) or step.cad_workbench_operand_a != obj:
            continue   # it reads the curve's place in the world
        elif not step.get(BREP_KEY):
            return False
        elif revolve.REVOLVE_KEY in step:
            if json.loads(step[revolve.REVOLVE_KEY])["axis_source"] == "PROFILE":
                return False
        elif EXTRUSION_KEY not in step and offset_tools.KEY not in step:
            return False
    return True


def recenter_curve(context, obj, model=None):
    """Move a sketch or wire curve's origin to the middle of its bounds without moving the curve in the world:
    its points are re-expressed from the new origin, and its children and the steps built from it stay where they
    are. Returns True when the origin moved. Only for curves that `can_recenter_curve` allows. `model` is the
    curve's viewport data when it is known already."""
    import numpy as np

    from . import follow_source_origin, shifted_mesh, viewport

    units = millimeters_per_unit(context.scene)
    sketch = None
    if TRIMMED_KEY in obj:
        try:
            result = run_engine(context, {"action": "CENTER_WIRE", "profile": json.loads(obj[TRIMMED_KEY])})
        except ERRORS:
            return False
        center = Vector(result["offset"])
    else:
        sketch = json.loads(obj[SKETCH_KEY])
        center = points_center(sketch["points"])
    if center is None or center.length < 1e-4:
        return False
    before = obj.location.copy()
    turn = obj.matrix_basis.to_3x3()
    obj.location = before + turn @ (center / units)
    if sketch is not None:
        # Locations are float32: the points follow the step the origin really made, so that they stay exact and
        # the contour stays closed.
        step = [(new - old) * units for new, old in zip(obj.location, before)]
        try:
            offset = [float(value) for value in np.linalg.solve(np.array(turn, dtype=np.float64), step)]
        except np.linalg.LinAlgError:   # flattened by a zero scale
            obj.location = before
            return False
        if all(point[2] == 0 for point in sketch["points"]):
            offset[2] = 0.0   # a flat curve stays exactly flat
        sketch["points"] = [[value - shift for value, shift in zip(point, offset)] for point in sketch["points"]]
        obj[SKETCH_KEY] = json.dumps(sketch)
    else:
        offset = result["offset"]
        obj[TRIMMED_KEY] = json.dumps(result["profile"])
    back = Vector([-value / units for value in offset])
    for child in obj.children:
        child.location += child.matrix_parent_inverse.to_3x3().inverted_safe() @ back
    for step in context.scene.objects:
        if step != obj:
            follow_source_origin(step, obj, offset)
    selection = context.window_manager.cad_workbench_selection
    if selection.body == obj:   # the picked place is kept in the curve's own space
        selection.point = Vector(selection.point) + back
    context.view_layer.update()
    viewport.remember(context, obj, wire_preview(context, obj) if model is None else shifted_mesh(model, offset),
                      viewport_stamp(obj))
    return True


class CADWORKBENCH_OT_center_curve_origin(bpy.types.Operator):
    bl_idname = "cad_workbench.center_curve_origin"
    bl_label = "Center Origin"
    bl_description = ("Move the origin (pivot) of the selected curves and bodies to the middle of their bounds. They "
                      "stay where they are, and so do all their History steps and the bodies built from them")
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and any(
            obj.type == "EMPTY" and (SKETCH_KEY in obj or TRIMMED_KEY in obj or obj.get(BREP_KEY))
            for obj in context.selected_objects)

    def execute(self, context):
        from . import cad_interaction, can_center_body, center_body, history_consumers, sketch_editor

        consumers = history_consumers(context.scene)
        moved = skipped = bodies = 0
        for obj in list(context.selected_objects):
            if obj.type == "EMPTY" and obj.get(BREP_KEY):
                if not can_center_body(obj):
                    skipped += 1
                    continue
                try:
                    bodies += center_body(context, obj)
                except ERRORS as error:
                    self.report({"WARNING"}, f"{obj.name}: {error}")
                continue
            if obj.type != "EMPTY" or not (SKETCH_KEY in obj or TRIMMED_KEY in obj):
                continue
            if not can_recenter_curve(obj, consumers):
                skipped += 1
                continue
            if recenter_curve(context, obj):
                moved += 1
        sketch_editor.invalidate(context)
        if bodies:
            cad_interaction.clear_selection(context)   # picked points are kept in the body's own space
        if context.area is not None:
            context.area.tag_redraw()
        note = f" {skipped} left alone: a sketch's fill, a linked object, or a curve whose origin a CAD operation needs." if skipped else ""
        moved += bodies
        self.report({"INFO"}, f"Centered the origin of {moved} object{'s' if moved != 1 else ''}.{note}")
        return {"FINISHED"}


def join_sources(context):
    """The selected curves for Join Curves, or () when the selection holds anything else or fewer than two.
    Fills and sketch planes picked along with the curves (box select, select all) do not count."""
    from . import sketch_editor

    objects = [obj for obj in getattr(context, "selected_objects", ())
               if REGION_KEY not in obj and not obj.get(sketch_editor.SKETCH_GROUP)]
    return tuple(objects) if len(objects) > 1 and all(map(is_profile, objects)) else ()


class CADWORKBENCH_OT_join_curves(bpy.types.Operator):
    bl_idname = "cad_workbench.join_curves"
    bl_label = "Join Curves"
    bl_description = ("Connect open curves with matching endpoints into a single CAD profile (J). "
                      "A closed flat contour is filled at once")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        from . import cad_interaction

        return context.mode == "OBJECT" and cad_interaction.in_workspace(context) and bool(join_sources(context))

    def execute(self, context):
        from . import cad_interaction, sketch_editor, sketch_ops, viewport

        sources = join_sources(context)
        reference = context.active_object if context.active_object in sources else sources[0]
        context.view_layer.update()
        scale = millimeters_per_unit(context.scene)
        try:
            profiles = [sketch_ops.relative_profile(context, obj, reference) for obj in sources]
            if all(sketch_editor.coplanar(context, obj, reference.matrix_world) for obj in sources):
                profiles = [sketch_ops.flat_profile(item) for item in profiles]
            joined = run_engine(context, {
                "action": "JOIN_CURVES", "curves": profiles,
                "reach": max(abs(value) for obj in sources for value in obj.matrix_world.translation) * scale,
            })
            wire = {key: joined[key] for key in ("kind", "closed", "brep")}
            world = reference.matrix_world.copy()
            if joined["frame"] is not None:   # a closed contour in another plane than the reference curve's
                rows = joined["frame"]
                world = world @ Matrix([[*row[:3], row[3] / scale] for row in rows] + [[0.0, 0.0, 0.0, 1.0]])
            world, wire, moved = centered_wire(context, world, wire)
            moved = moved or joined["frame"] is not None
            model = run_engine(context, {"action": "WIRE_PREVIEW", "profile": wire})
        except ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        obj = bpy.data.objects.new("CAD Joined Curve", None)
        hide_marker(obj)
        creation_collection(context, "SKETCH").objects.link(obj)
        if moved:
            if reference.parent is not None:
                obj.parent = reference.parent
                obj.parent_type = reference.parent_type
                obj.parent_bone = reference.parent_bone
                obj.matrix_parent_inverse = reference.matrix_parent_inverse
            obj.matrix_world = world
        elif reference.parent is not None:
            obj.parent = reference.parent
            obj.parent_type = reference.parent_type
            obj.parent_bone = reference.parent_bone
            obj.matrix_parent_inverse = reference.matrix_parent_inverse
            obj.matrix_basis = reference.matrix_basis
        else:
            obj.matrix_world = reference.matrix_world
        obj[TRIMMED_KEY] = json.dumps(wire)
        group = reference.cad_workbench_sketch_group
        # A curve that leaves the sketch's plane must stay out of it: its regions could not be computed.
        if joined["flat"] and all(source.cad_workbench_sketch_group == group for source in sources):
            obj.cad_workbench_sketch_group = group
        for source in sources:
            obj.cad_workbench_region_sources.add().curve = source
            source.select_set(False)
            source[JOIN_SOURCE_KEY] = True
            hide_history_source(context, source)
        cad_interaction.clear_selection(context)
        select_curve(context, obj)
        context.view_layer.update()
        viewport.remember(context, obj, model, viewport_stamp(obj))
        if wire["closed"] and joined["flat"]:
            self.fill(context, obj)
        elif wire["closed"]:
            self.report({"INFO"}, "The joined contour is not flat, so it has no fill. Use Patch (F) to cover it.")
        sketch_editor.invalidate(context)
        if context.area is not None:
            context.area.tag_redraw()
        return {"FINISHED"}

    def fill(self, context, obj):
        from . import cad_interaction, sketch_editor

        editing = sketch_editor.session(context)
        anchor = editing.anchor if editing is not None else None
        if anchor is not None and sketch_editor.coplanar(context, obj, anchor.matrix_world):
            obj.cad_workbench_sketch_group = anchor   # the open sketch fills its closed contours by itself
            return
        try:
            region = sketch_editor.fill_curve(context, obj)
        except ERRORS as error:
            self.report({"WARNING"}, f"Joined, but not filled: {error}")
            return
        if editing is None and region is not None and region.visible_get(viewport=context.space_data):
            cad_interaction.select_body(context, region)


def is_open_sketch(obj):
    return (obj is not None and obj.type == "EMPTY" and SKETCH_KEY in obj and TRIMMED_KEY not in obj
            and not obj.get(TRIM_REMOVED_KEY) and not json.loads(obj[SKETCH_KEY])["closed"])


def wire_ends(context, obj):
    """The two free ends (world space) of an open curve without editable points (joined, trimmed, spiral), or ()."""
    from . import viewport

    model = viewport.geometry(context, obj)
    if model is None:
        return ()
    ends = [obj.matrix_world @ Vector(edge[index]) for edge in model.edges if len(edge) > 1 for index in (0, -1)]
    limit = ends_tolerance(context, ends)
    free = [point for index, point in enumerate(ends)
            if all((point - other).length > limit for position, other in enumerate(ends) if position != index)]
    return tuple(free) if len(free) == 2 else ()


def ends_tolerance(context, points):
    """How far apart (scene units) two ends may lie and still meet: float32 rounding grows with the coordinates."""
    scale = millimeters_per_unit(context.scene)
    reach = max((abs(value) for point in points for value in point), default=0.0) * scale
    return max(1e-4, 2e-6 * reach) / scale


def close_ends(context):
    """The two curve ends Close Curve joins, as ((curve, point index), (curve, point index)), or ().

    Either two picked end points, of one open curve or of two, or one whole open curve (all its points count too).
    The index is None on a curve without editable points: its ends come from `wire_ends`."""
    from . import sketch_editor

    objects = [obj for obj in getattr(context, "selected_objects", ())
               if REGION_KEY not in obj and not obj.get(sketch_editor.SKETCH_GROUP)]
    selection = context.window_manager.cad_workbench_selection
    groups = selection.points_by_curve
    picked = [(obj, index - 1) for obj in objects for index in groups.get(str(obj.session_uid), ())]
    if picked:
        if not all(is_open_sketch(obj) for obj, _ in picked):
            return ()
        last = {obj: len(json.loads(obj[SKETCH_KEY])["points"]) - 1 for obj, _ in picked}
        obj = picked[0][0]
        if len(last) == 1 and len(picked) == last[obj] + 1:   # every point of one curve
            return (obj, 0), (obj, last[obj])
        if len(picked) != 2 or any(index not in {0, last[obj]} for obj, index in picked):
            return ()
        if picked[0][0] != picked[1][0]:
            points = [end_position(context, *end) for end in picked]
            if (points[0] - points[1]).length <= ends_tolerance(context, points):
                return ()   # they meet already: Join Curves or Patch is what these two need
        return tuple(picked)
    if groups or len(objects) != 1:
        return ()
    obj = objects[0]
    if is_open_sketch(obj):
        return (obj, 0), (obj, len(json.loads(obj[SKETCH_KEY])["points"]) - 1)
    if obj.type != "EMPTY" or not is_profile(obj) or CIRCLE_KEY in obj and TRIMMED_KEY not in obj:
        return ()
    if TRIMMED_KEY in obj and json.loads(obj[TRIMMED_KEY]).get("closed"):
        return ()
    return ((obj, None), (obj, None)) if TRIMMED_KEY in obj or SPIRAL_KEY in obj else ()


def end_position(context, obj, index):
    point = Vector(json.loads(obj[SKETCH_KEY])["points"][index])
    return obj.matrix_world @ (point / millimeters_per_unit(context.scene))


def closed_sketch(sketch, tolerance=1e-4):
    """An open polyline or spline sketch made closed: a line, or the spline itself, runs from its last point to the
    first. Ends that already meet (within `tolerance` mm) become one point."""
    sketch = json.loads(json.dumps(sketch))
    points = sketch["points"]
    if len(points) > 2 and (Vector(points[0]) - Vector(points[-1])).length <= tolerance:
        points.pop()
        joints = sketch.get("joints", {})
        if (token := joints.pop(str(len(points)), None)) is not None:
            joints.setdefault("0", token)
    if len(points) < 3:
        raise ValueError("A curve needs at least three points to be closed.")
    # The tangents and the uneven knots of an open spline's ends mean nothing on a closed one.
    for key in ("start_tangent", "start_tangent_off", "end_tangent", "end_tangent_off", "spline_knots"):
        sketch.pop(key, None)
    sketch["closed"] = True
    return sketch


class CADWORKBENCH_OT_close_curve(bpy.types.Operator):
    bl_idname = "cad_workbench.close_curve"
    bl_label = "Close Curve"
    bl_description = ("Close the selected open curve, or connect two picked curve ends (F). A polyline gets a straight "
                      "side, a spline continues smoothly. A closed flat contour is filled at once")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        from . import cad_interaction

        return context.mode == "OBJECT" and cad_interaction.in_workspace(context) and bool(close_ends(context))

    def execute(self, context):
        from . import sketch_editor

        context.view_layer.update()
        (first, start), (second, end) = ends = close_ends(context)
        try:
            if (first == second and start is not None
                    and json.loads(first[SKETCH_KEY])["kind"] in {"POLY", "BEZIER"}):
                curve = self.close(context, first)
            else:
                curve = self.connect(context, ends)
        except ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        if sketch_editor.session(context) is None:
            self.fill(context, curve)
        sketch_editor.invalidate(context)   # an open sketch fills its closed contours by itself
        if context.area is not None:
            context.area.tag_redraw()
        return {"FINISHED"}

    def close(self, context, obj):
        from . import cad_interaction

        sketch = json.loads(obj[SKETCH_KEY])
        ends = [end_position(context, obj, index) for index in (0, -1)]
        closed = closed_sketch(sketch, ends_tolerance(context, ends) * millimeters_per_unit(context.scene))
        commit_points(context, {obj: (SKETCH_KEY, json.dumps(closed))})
        cad_interaction.clear_selection(context)
        select_curve(context, obj)
        return obj

    def connect(self, context, ends):
        """A straight line between ends that cannot be closed as one sketch: two curves, an arc, a joined curve."""
        from . import cad_interaction, sketch_editor

        sources = [obj for obj, _ in ends]
        if ends[0][1] is None:
            points = wire_ends(context, sources[0])
            if not points:
                raise ValueError("This curve has no two free ends to connect.")
        else:
            points = [end_position(context, *end) for end in ends]
        if (points[0] - points[1]).length <= ends_tolerance(context, points):
            raise ValueError("The ends of this curve already meet.")
        if sources[0] == sources[1] and ends[0][1] is not None and len(json.loads(sources[0][SKETCH_KEY])["points"]) < 3:
            raise ValueError("A curve needs at least three points to be closed.")
        editing = sketch_editor.session(context)
        group = sources[0].cad_workbench_sketch_group
        plane = next((matrix for matrix in (editing.anchor.matrix_world if editing is not None else None,
                                            group.matrix_world if group is not None else None,
                                            sources[0].matrix_world)
                      if matrix is not None and all(sketch_editor.coplanar(context, obj, matrix) for obj in sources)),
                     None)
        flat = plane is not None
        matrix = (plane if flat else sources[0].matrix_world).copy()
        inverse, scale = matrix.inverted_safe(), millimeters_per_unit(context.scene)
        local = [(inverse @ point) * scale for point in points]
        if flat:
            for point in local:
                point.z = 0
        line = create_profile(context, "CAD Line", matrix, sketch={
            "kind": "POLY", "points": [list(point) for point in local], "closed": False})
        if ends[0][1] is not None:
            link_endpoints(line, list(ends))
        if editing is None and flat and group is not None and all(
                obj.cad_workbench_sketch_group == group for obj in sources):
            line.cad_workbench_sketch_group = group
        cad_interaction.clear_selection(context)
        select_curve(context, line)
        return line

    def fill(self, context, obj):
        from . import cad_interaction, history_consumers, sketch_editor

        closed = profile_payload(context, obj)["closed"]
        group = obj.cad_workbench_sketch_group
        if not closed and group is None:
            return
        if not sketch_editor.coplanar(context, obj, group.matrix_world if group is not None else obj.matrix_world):
            if closed:
                self.report({"INFO"}, "The closed curve is not flat, so it has no fill. Use Patch (F) to cover it.")
            return
        # A curve a feature is built from (a pipe's path) needs no fill, and regions a feature uses stay as they are.
        if (any(REGION_KEY not in user for user in history_consumers(context.scene).get(obj, ()))
                or group is not None and sketch_editor.sketch_region_used(context, group)):
            return
        try:
            region = sketch_editor.fill_curve(context, obj)
        except ERRORS as error:
            self.report({"WARNING"}, f"Closed, but not filled: {error}")
            return
        if closed and region is not None and region.visible_get(viewport=context.space_data):
            cad_interaction.select_body(context, region)


def edge_copy_sources(context):
    """[(body, edge numbers, face numbers)] for every selected CAD body with picked edges or faces."""
    from . import BREP_KEY

    if context.mode != "OBJECT":
        return []
    picked = context.window_manager.cad_workbench_selection
    edge_groups = picked.edges_by_body
    sources = []
    for obj in context.selected_objects:
        if not obj.get(BREP_KEY) or is_profile(obj):
            continue
        edges = tuple(edge_groups.get(str(obj.session_uid), ()))
        faces = tuple(picked.face_indices) if picked.body == obj else ()
        if edges or faces:
            sources.append((obj, edges, faces))
    return sources


class CADWORKBENCH_OT_edges_to_curves(bpy.types.Operator):
    bl_idname = "cad_workbench.edges_to_curves"
    bl_label = "Edges to Curves"
    bl_description = ("Copy the selected body edges (or the outline of the selected faces) as new CAD curves. "
                      "Connected edges join into one curve; the body stays unchanged")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        from . import cad_interaction

        return cad_interaction.in_workspace(context) and bool(edge_copy_sources(context))

    def execute(self, context):
        from . import cad_interaction, sketch_editor, viewport

        sources = edge_copy_sources(context)
        if not sources:
            self.report({"INFO"}, "Select edges or faces of a CAD body.")
            return {"CANCELLED"}
        from . import BREP_KEY

        scale = millimeters_per_unit(context.scene)
        made = []
        try:
            for body, edges, faces in sources:
                result = run_engine(context, {"action": "DUPLICATE_CURVES", "brep": body[BREP_KEY],
                                              "edges": list(edges), "faces": list(faces)})
                for wire in result["wires"]:
                    frame = Matrix.Identity(4)
                    if wire["frame"] is not None:
                        rows = wire["frame"]
                        frame = Matrix([[*row[:3], row[3] / scale] for row in rows] + [[0.0, 0.0, 0.0, 1.0]])
                    # The curve's origin goes to the middle of its bounds, not to the body's or the plane's.
                    frame, profile, _ = centered_wire(context, frame, wire["profile"])
                    model = run_engine(context, {"action": "WIRE_PREVIEW", "profile": profile})
                    made.append((body, frame, profile, model))
        except ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        collection = creation_collection(context, "SKETCH")
        created = []
        for body, frame, profile, model in made:
            obj = bpy.data.objects.new("CAD Edge Curve", None)
            hide_marker(obj)
            collection.objects.link(obj)
            obj.matrix_world = body.matrix_world @ frame
            obj[TRIMMED_KEY] = json.dumps(profile)
            created.append((obj, model))
        cad_interaction.clear_selection(context)
        for selected in context.selected_objects:
            selected.select_set(False)
        context.view_layer.update()
        for obj, model in created:
            obj.select_set(True)
            viewport.remember(context, obj, model, viewport_stamp(obj))
        context.view_layer.objects.active = created[0][0]
        sketch_editor.invalidate(context)
        if context.area is not None:
            context.area.tag_redraw()
        self.report({"INFO"}, f"Created {len(created)} curve{'s' if len(created) != 1 else ''}.")
        return {"FINISHED"}


class CADWORKBENCH_OT_select_curve(bpy.types.Operator):
    bl_idname = "cad_workbench.select_curve"
    bl_label = "Select Source Curve"

    target: StringProperty(options={"HIDDEN"})

    def execute(self, context):
        obj = bpy.data.objects.get(self.target)
        if context.mode != "OBJECT" or not is_profile(obj) or obj.name not in context.view_layer.objects:
            return {"CANCELLED"}
        select_curve(context, obj)
        return {"FINISHED"}


class CADWORKBENCH_OT_extrude_curve(viewport_dialog.ViewportDialog, bpy.types.Operator):
    bl_idname = "cad_workbench.extrude_curve"
    bl_label = "Extrude Curve"
    bl_description = "Extrude a curve along its local Z axis or a world axis"
    bl_options = {"UNDO"}

    distance: FloatProperty(name="Distance (mm)", default=25.0, description="Use a negative distance to reverse direction")
    axis: EnumProperty(name="Direction", items=EXTRUSION_AXES, options={"SKIP_SAVE"})
    symmetric: symmetric_property(options={"SKIP_SAVE"})
    back: back_property(options={"SKIP_SAVE"})
    target: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    source: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def invoke(self, context, event):
        from . import operation_preview

        obj = bpy.data.objects.get(self.target) if self.target else None
        if self.target and (obj is None or EXTRUSION_KEY not in obj or FACE_EXTRUSION_KEY in obj):
            return {"CANCELLED"}
        curve = obj.cad_workbench_operand_a if obj is not None else context.active_object
        if context.mode != "OBJECT" or not is_profile(curve):
            self.report({"INFO"}, "Select a curve to extrude.")
            return {"CANCELLED"}
        self.source = curve.name
        if obj is not None:
            self.distance = obj[EXTRUSION_KEY]
            self.axis = obj.get(EXTRUSION_AXIS_KEY, "PROFILE")
            sides = extrusion_sides(obj)
            self.symmetric, self.back = sides["symmetric"], sides["back"]
        if operation_preview.available(context):
            self.preview = operation_preview.OperationPreview(
                context, replace=(obj,) if obj else (), matrix=step_frame(obj) if obj else curve.matrix_world,
            )
            self.check(context)
        return (viewport_dialog.start(self, context, None)
                or context.window_manager.invoke_props_dialog(self))

    def check(self, context):
        if preview := getattr(self, "preview", None):
            try:
                preview.queue(extrusion_request(context, bpy.data.objects.get(self.source), self.distance,
                                                axis=self.axis, symmetric=self.symmetric, back=self.back))
            except ERRORS as error:
                preview.queue(None)
                preview.error = str(error)
        return True

    def draw(self, context):
        self.layout.label(text="Direction")
        self.layout.row(align=True).prop(self, "axis", expand=True)
        self.layout.prop(self, "distance")
        draw_sides(self.layout, self)
        if (preview := getattr(self, "preview", None)) and preview.error:
            self.layout.label(text=preview.error, icon="ERROR")

    def cancel(self, context):
        if preview := getattr(self, "preview", None):
            preview.close()

    def execute(self, context):
        from . import sketch_editor

        obj = bpy.data.objects.get(self.target) if self.target else None
        if context.mode != "OBJECT" or (self.target and (obj is None or EXTRUSION_KEY not in obj or FACE_EXTRUSION_KEY in obj)):
            self.cancel(context)
            return {"CANCELLED"}
        curve = obj.cad_workbench_operand_a if obj is not None else (
            bpy.data.objects.get(self.source) if self.source else context.active_object
        )
        if obj is not None:
            if not self.properties.is_property_set("distance"):
                self.distance = obj[EXTRUSION_KEY]
            if not self.properties.is_property_set("axis"):
                self.axis = obj.get(EXTRUSION_AXIS_KEY, "PROFILE")
            for key, value in extrusion_sides(obj).items():
                if not self.properties.is_property_set(key):
                    setattr(self, key, value)
        try:
            request = extrusion_request(context, curve, self.distance, axis=self.axis,
                                        symmetric=self.symmetric, back=self.back)
            preview = getattr(self, "preview", None)
            result = (preview.take(request, wait=True) if preview is not None else None) or run_engine(context, request)
            if obj is None:
                obj = apply_solid(context, "CAD Extrusion", result)
                obj.parent = curve
                obj.cad_workbench_operand_a = curve
                context.view_layer.update()
            else:
                rebuild_history(context, {obj: result})
            obj[EXTRUSION_KEY] = self.distance
            obj[EXTRUSION_AXIS_KEY] = self.axis
            store_sides(obj, self.symmetric, self.back)
            if not self.target:
                sketch_editor.end(context)
        except ERRORS as error:
            self.cancel(context)
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


REBUILD_KEYS = (TRIMMED_KEY, SPIRAL_KEY, CIRCLE_KEY, SKETCH_KEY)


class CADWORKBENCH_OT_rebuild_points(viewport_dialog.ViewportDialog, bpy.types.Operator):
    bl_idname = "cad_workbench.rebuild_points"
    bl_label = "Rebuild Curve"
    bl_description = ("Rebuild the curve as an editable spline with a chosen number of points: points it passes "
                      "through or control points. Makes curves copied from edges, joined or trimmed editable")
    bl_options = {"UNDO"}

    point_type: EnumProperty(name="Points", items=SPLINE_TYPES, default="CONTROL")
    count: IntProperty(name="Point Count", default=10, min=2, soft_max=60, max=500)
    target: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return (context.mode == "OBJECT" and obj is not None and obj.type == "EMPTY"
                and is_profile(obj) and any(key in obj for key in REBUILD_KEYS))

    def source(self, context):
        return bpy.data.objects.get(self.target) if self.target else context.active_object

    def invoke(self, context, event):
        obj = context.active_object
        self.target = obj.name
        if SKETCH_KEY in obj:
            sketch = json.loads(obj[SKETCH_KEY])
            if sketch["kind"] == "BEZIER":
                self.point_type = "CONTROL" if sketch.get("spline_type") == "CONTROL" else "SMOOTH"
            self.count = max(2, len(sketch["points"]))
        # The curve itself is read once: the panel previews each Points / Point Count change on top of it and
        # only OK (Enter, right-click) replaces it.
        self.results = {}
        try:
            self.profile = profile_payload(context, obj)
        except ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        if viewport_dialog.available(context):
            self.check(context)
        return (viewport_dialog.start(self, context, None)
                or context.window_manager.invoke_props_dialog(self, width=300))

    def rebuilt(self, context):
        """Engine result for the current Points / Point Count, computed once per combination."""
        results = getattr(self, "results", None)
        if results is None:
            self.results = results = {}
        key = (self.point_type, self.count)
        if key not in results:
            profile = getattr(self, "profile", None) or profile_payload(context, self.source(context))
            results[key] = run_engine(context, {"action": "REBUILD_CURVE", "profile": profile,
                                                "count": self.count,
                                                "mode": "CONTROL" if self.point_type == "CONTROL" else "FIT"})
        return results[key]

    def result_sketch(self, result):
        sketch = {"kind": "BEZIER", "points": result["points"], "closed": result["closed"],
                  "spline_type": self.point_type}
        if self.point_type == "CONTROL":
            sketch["spline_degree"] = result["degree"]
            if "knots" in result:
                sketch["spline_knots"] = result["knots"]
        return sketch

    def check(self, context):
        global _sketch_display
        from . import cad_ui

        obj = self.source(context)
        if obj is None:
            return False
        try:
            result = self.rebuilt(context)
        except ERRORS as error:
            self.dialog_error = str(error)
            _sketch_display = None
            context.area.tag_redraw()
            return True
        self.dialog_error = ""
        sketch = self.result_sketch(result)
        sketch_display(context, sketch["points"], "BEZIER", obj.matrix_world, closed=sketch["closed"],
                       spline_type=self.point_type, spline_degree=sketch.get("spline_degree"),
                       spline_knots=sketch.get("spline_knots"))
        cad_ui.set_active_tool(context, self.bl_label)
        return True

    def draw(self, context):
        draw_spline_types(self.layout, self, "point_type")
        self.layout.prop(self, "count")
        result = getattr(self, "results", {}).get((self.point_type, self.count))
        if result is not None and "deviation" in result:
            viewport_dialog.note(self.layout, f"Deviation {result['deviation']:.3g} mm")

    def cancel(self, context):
        if context.area is not None:
            clear_sketch(context)

    def execute(self, context):
        from . import viewport

        obj = self.source(context)
        if obj is None or not any(key in obj for key in REBUILD_KEYS):
            self.cancel(context)
            return {"CANCELLED"}
        try:
            result = self.rebuilt(context)
        except ERRORS as error:
            self.cancel(context)
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.cancel(context)
        sketch = self.result_sketch(result)
        before = {key: obj[key] for key in REBUILD_KEYS if key in obj}
        try:
            for key in before:
                del obj[key]
            obj[SKETCH_KEY] = json.dumps(sketch)
            staged = wire_preview(context, obj)
            rebuild_history(context, {}, changed_profiles={obj: None})
        except ERRORS as error:
            for key in REBUILD_KEYS:
                if key in obj:
                    del obj[key]
            for key, value in before.items():
                obj[key] = value
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        viewport.remember(context, obj, staged, viewport_stamp(obj))
        if context.area is not None:
            context.area.tag_redraw()
        if "deviation" in result:
            self.report({"INFO"}, f"Rebuilt with {self.count} control points, deviation "
                                  f"{result['deviation']:.3g} mm")
        return {"FINISHED"}


class CADWORKBENCH_OT_rebuild_curve(bpy.types.Operator):
    bl_idname = "cad_workbench.rebuild_curve"
    bl_label = "Rebuild from Curve"
    bl_description = "Recalculate dependent CAD operations after editing the curve"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and is_profile(context.active_object)

    def execute(self, context):
        try:
            updated = rebuild_history(context, {}, changed_profiles={context.active_object: None})
        except ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Rebuilt {updated} CAD object(s)")
        return {"FINISHED"}


def clear_point_axis(context):
    if context.area is not None:
        _point_axes.pop(context.area.as_pointer(), None)


class CADWORKBENCH_OT_point_axis(bpy.types.Operator):
    bl_idname = "cad_workbench.point_axis"
    bl_label = "Set Curve Point Movement Axis"
    bl_options = {"INTERNAL"}

    axis: EnumProperty(items=[(axis, axis, "") for axis in WORLD_AXES], options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return CADWORKBENCH_OT_move_curve_point.poll(context)

    def execute(self, context):
        _point_axes[context.area.as_pointer()] = self.axis
        self.report({"INFO"}, f"{self.axis} selected. Press G to move the point.")
        return {"FINISHED"}


class CADWORKBENCH_OT_move_curve_point(exact_move.ExactMove, bpy.types.Operator):
    bl_idname = "cad_workbench.move_curve_point"
    bl_label = "Move Curve Point"
    bl_description = ("Move this CAD curve point. Press X, Y or Z to constrain movement to an axis of Transform Orientation, "
                      "then type an exact distance. For a line, type its length, press Tab and type its angle. "
                      "N opens a panel with exact X, Y and Z")
    bl_options = {"UNDO"}
    drag: BoolProperty(options={"HIDDEN"})
    keep_group: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})
    axis_handle: StringProperty(options={"HIDDEN", "SKIP_SAVE"})   # X, Y or Z: a gizmo arrow drag
    numbers: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})   # open the panel with X / Y / Z at once

    @classmethod
    def poll(cls, context):
        from . import cad_interaction

        if (context.mode != "OBJECT" or context.area is None or context.area.type != "VIEW_3D"
                or not cad_interaction.in_workspace(context)):
            return False
        obj = context.active_object
        selection = context.window_manager.cad_workbench_selection
        return (
            cad_interaction.point_mode(context) and selection.picked_kind == "POINT" and selection.body == obj
            and selection.index > 0
            and obj is not None and TRIMMED_KEY not in obj and (SKETCH_KEY in obj or CIRCLE_KEY in obj)
        )

    def invoke(self, context, event):
        from . import cad_move, cad_ui, sketch_editor, sketch_ops

        self.obj = context.active_object
        self.area, self.workspace, self.scene = context.area, context.workspace, context.scene
        self.index = context.window_manager.cad_workbench_selection.index - 1
        self.circle = CIRCLE_KEY in self.obj
        self.matrix = self.obj.matrix_world.copy()
        self.sketch = None if self.circle else json.loads(self.obj[SKETCH_KEY])
        self.links = {} if self.circle else linked_points(context, self.obj, self.index, self.sketch)
        groups = context.window_manager.cad_workbench_selection.points_by_curve
        self.group = {}
        if (not self.drag or self.keep_group) and sum(map(len, groups.values())) > 1:
            for obj in context.selected_objects:
                ids = groups.get(str(obj.session_uid), ())
                if ids and editable_points(obj):
                    self.group[obj] = {index - 1 for index in ids}
            for obj, indices in list(self.group.items()):
                if SKETCH_KEY in obj:
                    sketch = json.loads(obj[SKETCH_KEY])
                    for index in indices:
                        for peer, links in linked_points(context, obj, index, sketch).items():
                            self.group.setdefault(peer, set()).update(links)
        if self.sketch is not None and self.index >= len(self.sketch["points"]):
            return {"CANCELLED"}
        profile_points = (self.obj[CIRCLE_KEY], 0, 0) if self.circle else self.sketch["points"][self.index]
        self.original = Vector(profile_points)
        self.exact_original = [float(value) for value in profile_points]   # a Vector rounds to float32
        self.scale = millimeters_per_unit(context.scene)
        self.origin = self.matrix @ (self.original / self.scale)
        self.inverse = self.matrix.inverted_safe()
        self.frame = self.matrix.copy()
        self.frame.translation = self.matrix @ Vector((0, 0, self.original.z / self.scale))
        self.normal = (self.inverse.to_3x3().transposed() @ Vector((0, 0, 1))).normalized()
        profiles = {self.obj, *self.links, *self.group}
        editing = sketch_editor.session(context)
        fixed_sketch = editing is not None and (editing.anchor.get(sketch_editor.PROJECTION_KEY) != "FREE"
                                                 or editing.anchor.get(sketch_editor.FACE_LOCK_KEY))
        self.planar = (any(CIRCLE_KEY in obj for obj in profiles) or fixed_sketch
                       or any(SKETCH_KEY in obj and json.loads(obj[SKETCH_KEY])["kind"] == "RECT" for obj in profiles)
                       or any(profiles.intersection(sketch_ops.region_sources(obj))
                              for obj in context.scene.objects if REGION_KEY in obj))
        self.anchor_plane_point = plane_point(context, event, self.frame) if self.planar and not self.drag else None
        self.start_pixel = Vector((event.mouse_x, event.mouse_y))
        self.pointer = sketch_editor.cursor_position(context, event)
        self.dragged = False
        self.axis = self.axis_handle or (None if self.drag else _point_axes.pop(self.area.as_pointer(), None))
        self.frames, self.turn = cad_move.move_frames(context, self.obj), 0
        self.typed = sketch_input.TypedInput(numpad=True)
        self.measure = self.line_measure(editing)
        if self.numbers:
            if not viewport_dialog.available(context):
                return {"CANCELLED"}
            context.window_manager.modal_handler_add(self)
            return self.open_numbers(context, self.exact_original)
        self.show_prompt()
        cad_ui.set_active_tool(context, "Move Curve Point")
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def open_numbers(self, context, point):
        """Go on with the panel: X / Y / Z in mm from where the point stood, starting at `point`. A curve that stays
        in its plane gets only the axes in that plane."""
        from . import cad_move, snapping

        global _input_display

        _input_display = None
        cad_move._move_axes.pop(self.area.as_pointer(), None)
        cad_move._move_frames.pop(self.area.as_pointer(), None)
        cad_move.show_axis_line(self.area)
        snapping.show_axis_cue(context)
        world, local = Matrix.Identity(3), cad_move.local_axes(context, self.obj)
        frames = {"GLOBAL": world}
        if local is not None and not cad_move.same_axes(local, world):
            frames["LOCAL"] = local
        frames = {name: (axes, [axis for axis in range(3)
                                if not self.planar or abs(self.normal.dot(axes.col[axis])) <= 1e-5])
                  for name, axes in frames.items()}
        frames = {name: frame for name, frame in frames.items() if frame[1]} or {"GLOBAL": (world, range(3))}
        frame = "LOCAL" if self.frames[self.turn][1] == "Local" else "GLOBAL"
        if frame not in frames or len(frames[frame][1]) < 2:
            frame = max(frames, key=lambda name: len(frames[name][1]))
        offset = self.matrix.to_3x3() @ Vector([new - old for new, old in zip(point, self.exact_original)])
        self.start_exact(context, "Move Curve Points" if self.group else self.bl_label, frames, frame, self.origin,
                         [round(value, 6) + 0.0 for value in frames[frame][0].inverted() @ offset])
        self.exact_point = point
        self.show_point(context, point)
        return {"RUNNING_MODAL"}

    def check(self, context):
        """Show the point where the panel's numbers put it."""
        step = exact_move.turned(self.inverse.to_3x3(), self.exact_offset())
        point = [value + change for value, change in zip(self.exact_original, step)]
        if self.planar or abs(step[2]) <= 1e-6 * max(map(abs, step)):   # rounding must not lift it off a flat curve's plane
            point[2] = self.exact_original[2]
        self.exact_point = point
        self.show_point(context, point)
        return True

    def finish_exact(self, context):
        return self.commit(context, self.exact_point)

    def axis_direction(self):
        return self.frames[self.turn][0].col["XYZ".index(self.axis)].copy()

    def line_measure(self, editing):
        """What a line's length and angle are measured from, for the moved point of a polyline: the frame that angles
        are read in (the sketch's own, as while drawing), the neighbour the length starts at, the other end of the
        corner (None: the X axis) and whether that corner is at the moved point or at the neighbour."""
        if self.group or self.circle or self.sketch["kind"] != "POLY" or len(self.sketch["points"]) < 2:
            return None
        points, closed = self.sketch["points"], self.sketch["closed"]
        count = len(points)
        before = (self.index - 1) % count if closed or self.index else None
        after = (self.index + 1) % count if closed or self.index < count - 1 else None
        anchor = editing.anchor if editing is not None else None
        frame = (self.matrix if anchor is None else anchor.matrix_world).normalized()
        if before is not None and after is not None and before != after:
            base, other, at_point = before, after, True
        else:
            base = after if before is None else before
            other = base + (1 if before is None else -1)
            other, at_point = other if 0 <= other < count and other != self.index else None, False
        base, other = (None if index is None else point_in_frame(points[index], self.matrix, frame, self.scale)
                       for index in (base, other))
        return frame, base, other, at_point

    def angle_leg(self):
        """A point on the first leg of an angle at the measured line's fixed end."""
        _, base, other, _ = self.measure
        return [base[0] + 1.0, base[1], base[2]] if other is None else other

    def input_fields(self):
        if self.axis:
            leaves = self.planar and abs(self.normal.dot(self.axis_direction())) > 1e-5
            return () if leaves else (self.axis,)
        if self.group:
            return ()
        if self.circle:
            return ("Radius",)
        if self.sketch["kind"] == "RECT":
            return "Width", "Height"
        if self.measure is None:
            return ()
        return ("Length", "Angle") if self.measure[2] is None and self.planar else ("Length", "Corner")

    def in_curve_plane(self, point, snapped):
        """A flat curve stays flat when its line is given a length or an angle, though a free move follows the view:
        only a point snapped to geometry off the plane leaves it."""
        if snapped in {"", "Grid"} and all(abs(z - self.exact_original[2]) < 0.0001 for _, _, z in self.sketch["points"]):
            return [point[0], point[1], self.exact_original[2]]
        return point

    def typed_point(self, point, snapped=""):
        """The point with the typed values applied. `point` is where the pointer puts it, or None."""
        values = self.typed.values()
        if self.axis:
            step = self.inverse.to_3x3() @ self.axis_direction() * values[self.axis]
            point = [value + change for value, change in zip(self.exact_original, step)]
            if self.planar:
                point[2] = self.exact_original[2]
            return point
        if point is None:
            point = self.exact_original
        if self.circle:
            return sketch_input.circle_rim((0, 0, 0), point, values["Radius"])
        if self.sketch["kind"] == "RECT":
            opposite = self.sketch["points"][(self.index + 2) % 4]
            return sketch_input.rectangle_corner(opposite, point, values["Width"], values["Height"])
        frame, base, other, at_point = self.measure
        local = point_in_frame(self.in_curve_plane(point, snapped), self.matrix, frame, self.scale)
        length, corner = values["Length"], values.get("Corner")
        if corner is not None and at_point:
            local = sketch_input.corner_point(base, other, local, corner, length)
        else:
            local = sketch_input.line_point(base, local, length, values.get("Angle"), corner, self.angle_leg())
        return self.line_end(local)

    def line_end(self, local):
        """A point in the measured line's frame as a point of the curve."""
        point = point_in_frame(local, self.measure[0], self.matrix, self.scale)
        # Float32 placements must not lift the point off a flat curve's plane.
        if self.planar or abs(point[2] - self.exact_original[2]) < 0.0001:
            point[2] = self.exact_original[2]
        return point

    def show_input(self, context, point):
        """Show the length and angle on the moved line, or the distance, radius or size next to the point."""
        global _input_display

        _input_display = None
        names = [item.name for item in self.typed.fields]
        if not names or point is None:
            return
        measure, world = None, self.matrix @ (Vector(point) / self.scale)
        if self.axis:
            offset = self.matrix.to_3x3() @ Vector([new - old for new, old in zip(point, self.exact_original)])
            live = {self.axis: offset.dot(self.axis_direction())}
        elif self.circle:
            live = {"Radius": Vector(point).length}
        elif self.measure is None:
            live = sketch_input.live_values(names, self.sketch["points"][(self.index + 2) % 4], point)
        else:
            frame, base, other, at_point = self.measure
            local = point_in_frame(point, self.matrix, frame, self.scale)
            corner = (local, base, other) if at_point else (base, self.angle_leg(), local)
            live = sketch_input.live_values(names, base, local)
            if "Corner" in names:
                live["Corner"] = sketch_input.corner_angle(corner[1], corner[0], corner[2])
            measure = world_measure(frame, self.scale, base, local, corner)
        _input_display = context.area.as_pointer(), world, self.typed.rows(live), measure

    def show_prompt(self):
        from . import cad_move

        self.typed.configure(self.input_fields())
        axes, frame = self.frames[self.turn]
        cad_move._move_frames[self.area.as_pointer()] = axes
        # The point gizmo shows only the locked axis' arrow while X / Y / Z holds the move.
        cad_move._move_axes[self.area.as_pointer()] = "XYZ".index(self.axis) if self.axis else None
        blocked = self.axis and self.planar and abs(self.normal.dot(self.axis_direction())) > 1e-5
        if self.axis and not blocked:
            cad_move.show_axis_line(self.area, self.origin, "XYZ".index(self.axis), self.axis_direction())
        else:
            cad_move.show_axis_line(self.area)
        if blocked:
            message = f"{frame} {self.axis} leaves the sketch plane · Choose an in-plane axis"
        elif self.axis:
            message = f"Move curve point along {frame} {self.axis} · Type a distance · N for numbers · Click or Enter to confirm"
        elif self.drag:
            message = f"Move curve point{self.typing_prompt()} · Release to confirm"
        else:
            again = f" (twice: {self.frames[1][1]})" if len(self.frames) > 1 else ""
            message = f"Move curve point{self.typing_prompt()} · X / Y / Z to constrain{again} · N for numbers · Click or Enter to confirm"
        if self.group:
            message = message.replace("curve point", "curve points")
        self.area.header_text_set(f"{message} · Esc cancels")

    def typing_prompt(self):
        names = [sketch_input.LABELS.get(item.name, item.name).lower() for item in self.typed.fields]
        if not names:
            return ""
        shift = " · Shift snaps the angle" if "angle" in names else ""
        return f" · Type {', Tab '.join(names)}{shift}"

    def cancel(self, context):
        from . import cad_move, snapping

        cad_move._move_axes.pop(self.area.as_pointer(), None)
        cad_move._move_frames.pop(self.area.as_pointer(), None)
        cad_move.show_axis_line(self.area)
        if context.area == self.area:
            snapping.show_axis_cue(context)
            clear_sketch(context)

    def position(self, context, event, *, exact):
        from . import cad_move, sketch_editor, snapping

        region = context.region
        view = context.region_data
        mouse = sketch_editor.cursor_position(context, event)
        exclude = (self.obj, *self.links, *self.group)
        active = curve_snap_modes(context, event)
        snapping.show_axis_cue(context)
        if self.axis:
            direction = self.axis_direction()
            if self.planar and abs(self.normal.dot(direction)) > 1e-5:
                return None, ""
            distance = cad_move.screen_axis_distance(region, view, self.pointer, mouse, self.origin, direction)
            distance = snapping.axis_hit(context, event, self.origin, direction, distance, plane=self.frame,
                                         exact=exact, exclude=exclude, active=active)
            point = (self.inverse @ (self.origin + distance * direction)) * self.scale
            if self.planar:   # not even rounding takes it off the sketch plane
                point.z = self.original.z
            return list(point), ""
        # In a Top / Front / Right orthographic view a face behind the point must not hold it off the grid.
        grid = active & snapping.GRID_MODES
        flat_view = (grid and view.view_perspective == "ORTHO"
                     and snapping.world_aligned(view.view_matrix.to_3x3()))
        if not self.planar:
            if hit := snapping.spatial_hit(context, event, exact=exact, exclude=exclude, visible_only=True,
                                           active=active - snapping.FACE_MODES if flat_view else active):
                world, label, _ = hit
                snapping.show_axis_cue(context, world, label)
                return list((self.inverse @ world) * self.scale), label
            if not self.drag and not grid:
                world = self.origin + cad_move.view_plane_offset(region, view, self.pointer, mouse, self.origin)
                return list((self.inverse @ world) * self.scale), ""
        raw = plane_point(context, event, self.frame)
        if raw is None:
            if flat_view and not self.planar:   # the curve's plane is seen edge-on: move in the view's plane
                world = self.origin + cad_move.view_plane_offset(region, view, self.pointer, mouse, self.origin)
                world = snapping.view_grid_point(context, self.frame, world)
                snapping.show_axis_cue(context, world, "Grid")
                return list((self.inverse @ world) * self.scale), "Grid"
            return None, ""
        if self.anchor_plane_point is not None:
            raw = list(Vector(raw) - Vector(self.anchor_plane_point) + Vector((self.original.x, self.original.y, 0)))
        if self.circle:
            point, snapped = snapping.planar_hit(context, event, self.frame, raw, exact=exact,
                                                 exclude=exclude, active=active)
        elif self.planar or abs(self.original.z) < 1e-4:
            point, _, snapped = sketch_editor.snap_hit(context, event, self.frame, raw, exact=exact,
                                                     exclude=exclude, active=active)
        else:
            point, snapped = snapping.planar_hit(context, event, self.frame, raw, exact=exact,
                                                 exclude=exclude, active=active)
        if grid and snapped == "Edge":
            # On an edge that lies on a grid line the point stops at the grid's nodes instead of sliding along it.
            node, _ = snapping.planar_hit(context, event, self.frame, raw, active=grid)
            tolerance = max(.001, 2e-6 * max(map(abs, point)))
            if min(abs(node[0] - point[0]), abs(node[1] - point[1])) <= tolerance:
                point, snapped = node, "Grid"
        return [point[0], point[1], self.original.z], snapped

    def modal(self, context, event):
        from . import cad_move

        if self.viewport_panel is not None:
            return self.exact_modal(context, event)
        same_view = context.area == self.area and context.workspace == self.workspace and context.scene == self.scene
        clear_typed = same_view and event.type == "ESC" and event.value == "PRESS" and self.typed.typing
        if clear_typed:   # Esc first clears the typed values
            self.typed.reset()
        elif not same_view or (event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS"):
            self.cancel(context)
            return {"CANCELLED"}
        if context.region is None or context.region_data is None:
            return {"RUNNING_MODAL"}
        if event.type == "N" and event.value == "PRESS" and not self.drag:
            # The few pixels the hand has moved before N are not a move.
            moved = (Vector((event.mouse_x, event.mouse_y)) - self.start_pixel).length
            point = None
            if self.typed.has_values() or event.ctrl or moved >= 20 * context.preferences.system.ui_scale:
                point, _ = self.pointed(context, event, exact=True)
            return self.open_numbers(context, self.exact_original if point is None else point)
        axis_pressed = not self.drag and event.type in WORLD_AXES and event.value == "PRESS"
        if axis_pressed:
            self.axis, self.turn = cad_move.next_axis(self.axis, self.turn, event.type, self.frames)
            self.show_prompt()
        typed_event = not axis_pressed and self.typed.handle(event)
        confirm = ((event.type == "LEFTMOUSE" and event.value == ("RELEASE" if self.drag else "PRESS"))
                   or (event.type in {"RET", "NUMPAD_ENTER"} and event.value == "PRESS"))
        if (event.type not in {"MOUSEMOVE", "LEFT_CTRL", "RIGHT_CTRL", "LEFT_ALT", "RIGHT_ALT", "LEFT_SHIFT", "RIGHT_SHIFT"}
                and not (confirm or axis_pressed or typed_event or clear_typed)):
            return {"RUNNING_MODAL"}
        typed_values = self.typed.has_values()
        if self.drag and not self.dragged and not typed_values:
            distance = (Vector((event.mouse_x, event.mouse_y)) - self.start_pixel).length
            self.dragged = distance >= context.preferences.inputs.drag_threshold_mouse
            if not self.dragged:
                if confirm:
                    self.cancel(context)
                    if self.keep_group:   # a click on one of several selected points selects just that point
                        from . import cad_interaction

                        cad_interaction.store_curve_point_selection(context, {self.obj: {self.index + 1}},
                                                                    self.obj, self.index + 1)
                    return {"CANCELLED"}
                return {"RUNNING_MODAL"}
        point, snapped = self.pointed(context, event, exact=confirm)
        if point is None:
            self.show_input(context, None)
            if self.axis is not None:
                original = [(0, 0, 0), self.original] if self.circle else self.sketch["points"]
                sketch_display(context, original, "CIRCLE" if self.circle else self.sketch["kind"], self.matrix,
                               closed=not self.circle and self.sketch["closed"],
                               spline_type=self.sketch.get("spline_type", "FIT") if self.sketch else "FIT",
                               spline_degree=self.sketch.get("spline_degree") if self.sketch else None,
                               spline_knots=self.sketch.get("spline_knots") if self.sketch else None)
                self.show_prompt()
            elif confirm:
                self.cancel(context)
                return {"CANCELLED"}
            return {"RUNNING_MODAL"}
        if not confirm:
            self.show_input(context, point)
            self.show_point(context, point, snapped)
            return {"RUNNING_MODAL"}
        return self.commit(context, point)

    def pointed(self, context, event, *, exact):
        """Where the pointer and the typed values put the point, and what it is snapped to."""
        from . import snapping

        typed_values = self.typed.has_values()
        if self.axis and typed_values:
            snapping.show_axis_cue(context)
            return self.typed_point(None), ""
        point, snapped = self.position(context, event, exact=exact)
        if typed_values:
            snapping.show_axis_cue(context)
            return self.typed_point(point, snapped), ""
        if event.shift and point is not None and self.measure is not None and not self.axis:
            snapping.show_axis_cue(context)
            return self.snapped_angle(point, snapped)
        return point, snapped

    def show_point(self, context, point, snapped=""):
        if self.group:
            self.move_group(context, point, preview=True)
        elif self.circle:
            sketch_display(context, [(0, 0, 0), point], "CIRCLE", self.matrix,
                           marker=point if snapped else None, marker_message=snapped)
        else:
            sketch_display(context, self.moved_points(point), self.sketch["kind"], self.matrix,
                           marker=point if snapped else None, closed=self.sketch["closed"], marker_message=snapped,
                           tangent=self.sketch.get("start_tangent"), spline_type=self.sketch.get("spline_type", "FIT"),
                           spline_degree=self.sketch.get("spline_degree"), end_tangent=self.sketch.get("end_tangent"),
                           spline_knots=self.sketch.get("spline_knots"))

    def commit(self, context, point):
        from . import sketch_editor

        self.cancel(context)
        if (Vector(point) - self.original).length < 1e-6:
            return {"CANCELLED"}
        key = CIRCLE_KEY if self.circle else SKETCH_KEY
        before = self.obj[key]
        try:
            if self.group:
                self.move_group(context, point)
            elif self.circle:
                self.obj[key] = max(0.001, Vector(point).length)
                wire_preview(context, self.obj)
                rebuild_history(context, {}, changed_profiles={self.obj: None})
            else:
                commit_point_move(context, self.obj, self.moved_points(point), self.index, self.links)
        except ERRORS as error:
            self.obj[key] = before
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        sketch_editor.invalidate(context)
        return {"FINISHED"}

    def snapped_angle(self, point, snapped):
        """`point` moved so that the line's angle falls on a step (Shift)."""
        frame, base, other, at_point = self.measure
        local = point_in_frame(self.in_curve_plane(point, snapped), self.matrix, frame, self.scale)
        if at_point:
            angle = sketch_input.corner_angle(base, local, other)
            if angle is None:
                return point, ""
            angle = round(angle / sketch_input.ANGLE_STEP) * sketch_input.ANGLE_STEP
            return self.line_end(sketch_input.corner_point(base, other, local, angle)), f"{angle:g}°"
        hint = (sketch_input.snap_angle(base, local) if self.typed.fields[-1].name == "Angle"
                else sketch_input.snap_corner(self.angle_leg(), base, local))
        return (point, "") if hint is None else (self.line_end(hint.point), hint.label)

    def move_group(self, context, point, *, preview=False):
        world_offset = self.matrix.to_3x3() @ Vector([new - old for new, old in zip(point, self.exact_original)])
        updates = {}
        _point_move_preview.clear()
        for obj, indices in self.group.items():
            matrix = obj.matrix_world
            offset = matrix.to_3x3().inverted_safe() @ world_offset
            if CIRCLE_KEY in obj:
                offset.z = 0
                radius = max(.001, (Vector((obj[CIRCLE_KEY], 0, 0)) + offset).length)
                updates[obj] = CIRCLE_KEY, radius
                points, kind, closed, tangent = [(0, 0, 0), (radius, 0, 0)], "CIRCLE", False, None
            else:
                sketch = json.loads(obj[SKETCH_KEY])
                if sketch["kind"] == "RECT" or self.planar:
                    offset.z = 0
                positions = {i: [value + change for value, change in zip(sketch["points"][i], offset)] for i in indices
                             if 0 <= i < len(sketch["points"])}
                points = moved_sketch_points(sketch, positions)
                sketch["points"] = points
                updates[obj] = SKETCH_KEY, json.dumps(sketch)
                kind, closed, tangent = sketch["kind"], sketch["closed"], sketch.get("start_tangent")
            if preview:
                spline = sketch if kind == "BEZIER" else {}
                drawn = sketch_path(points, kind, closed, tangent, spline.get("spline_type", "FIT"), spline.get("spline_degree"),
                                    spline.get("end_tangent"), spline_knots=spline.get("spline_knots"))
                _point_move_preview.append((
                    [matrix @ (p / self.scale) for p in drawn],
                    [matrix @ (Vector(p) / self.scale) for p in points],
                ))
        if preview:
            self.area.tag_redraw()
        else:
            commit_points(context, updates)

    def moved_points(self, point):
        return moved_sketch_points(self.sketch, {self.index: point})


def moved_sketch_points(sketch, positions):
    points = [item[:] for item in sketch["points"]]
    for index, point in positions.items():
        points[index] = point
    if sketch["kind"] == "RECT":
        for index, point in positions.items():
            next_axis = index % 2
            points[(index + 1) % 4][1 - next_axis] = point[1 - next_axis]
            points[(index - 1) % 4][next_axis] = point[next_axis]
    return points


class CADWORKBENCH_OT_scale_curve_points(bpy.types.Operator):
    bl_idname = "cad_workbench.scale_curve_points"
    bl_label = "Scale Curve Points"
    bl_description = "Scale selected curve points around their center. Use X, Y or Z to constrain the world axis"
    bl_options = {"UNDO", "BLOCKING"}

    @classmethod
    def poll(cls, context):
        return CADWORKBENCH_OT_move_curve_point.poll(context)

    def invoke(self, context, event):
        from . import cad_move, cad_ui, sketch_editor, sketch_ops

        if context.region_data is None or context.region is None:
            return {"CANCELLED"}
        groups = context.window_manager.cad_workbench_selection.points_by_curve
        self.profiles = {}
        self.units = millimeters_per_unit(context.scene)
        for obj in context.selected_objects:
            indices = groups.get(str(obj.session_uid))
            if not indices or not editable_points(obj) or SKETCH_KEY not in obj:
                continue
            sketch = json.loads(obj[SKETCH_KEY])
            matrix = obj.matrix_world.copy()
            points = {i - 1: matrix @ (Vector(sketch["points"][i - 1]) / self.units)
                      for i in indices if 0 < i <= len(sketch["points"])}
            if points:
                self.profiles[obj] = sketch, matrix, matrix.to_3x3().inverted_safe(), points
        world = [point for _, _, _, points in self.profiles.values() for point in points.values()]
        if len(world) < 2:
            self.report({"INFO"}, "Select at least two editable curve points with Shift-click or Box Select.")
            return {"CANCELLED"}
        self.pivot = sum(world, Vector((0, 0, 0))) / len(world)
        self.fixed_planes = {obj for obj, (sketch, _, _, _) in self.profiles.items()
                             if sketch["kind"] == "RECT" or sketch_plane_locked(obj.cad_workbench_sketch_group)}
        for region in context.scene.objects:
            if REGION_KEY in region:
                self.fixed_planes.update(self.profiles.keys() & set(sketch_ops.region_sources(region)))
        self.area, self.scene, self.workspace = context.area, context.scene, context.workspace
        self.area_id = self.area.as_pointer()
        self.pointer = cad_move.pointer_position(context, event)
        self.axis, self.typed = None, ""
        clear_point_axis(context)
        cad_ui.set_active_tool(context, self.bl_label)
        self.preview(1.0)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def factor(self, context, event):
        from . import cad_move
        from bpy_extras.view3d_utils import location_3d_to_region_2d

        if self.typed:
            try:
                value = float(self.typed)
                if isfinite(value):
                    return value
            except ValueError:
                pass
        center = location_3d_to_region_2d(context.region, context.region_data, self.pivot)
        radial = self.pointer - center if center is not None else Vector((0, 0))
        direction = radial.normalized() if radial.length > 5 else Vector((1, 0))
        if self.axis:
            axis, _ = cad_move.body_axis_projection(context.region, context.region_data, self.pivot, WORLD_AXES[self.axis])
            direction = axis.normalized() if axis is not None and axis.length > .05 else Vector((0, 1))
        lever = radial.dot(direction)
        motion = cad_move.pointer_position(context, event) - self.pointer
        return 1 + motion.dot(direction) / copysign(max(abs(lever), 24.0), lever)

    def scaled_sketches(self, factor):
        sketches, moved_indices = {}, {}
        axis = WORLD_AXES[self.axis] if self.axis else None
        for obj, (sketch, _, inverse, world) in self.profiles.items():
            points = sketch["points"][:]
            moved = set()
            for index, point in world.items():
                radial = point - self.pivot
                delta = inverse @ (radial if axis is None else radial.dot(axis) * axis) * ((factor - 1) * self.units)
                if not all(isfinite(value) for value in delta):
                    raise ValueError("Enter a finite scale.")
                if delta.length < 1e-6:
                    continue
                if obj in self.fixed_planes and abs(delta.z) > 1e-4:
                    raise ValueError("Choose a scale that keeps the points on the sketch plane.")
                points[index] = list(Vector(points[index]) + delta)
                moved.add(str(index))
            if sketch["kind"] == "RECT" and any(
                abs(a[1 - index % 2] - b[1 - index % 2]) > 1e-4
                for index, (a, b) in enumerate(pairwise([*points, points[0]]))
            ):
                raise ValueError("Select matching corners to scale the rectangle without moving unselected points.")
            sketches[obj] = {**sketch, "points": points, "joints": sketch.get("joints", {}).copy()}
            moved_indices[obj] = moved
        return sketches, moved_indices

    def preview(self, factor):
        axis = f" {self.axis}" if self.axis else ""
        try:
            sketches, _ = self.scaled_sketches(factor)
        except ValueError as error:
            self.area.header_text_set(str(error))
            _point_scale_previews.pop(self.area_id, None)
        else:
            previews = {}
            for obj, sketch in sketches.items():
                _, matrix, _, indices = self.profiles[obj]
                points, kind, closed = sketch["points"], sketch["kind"], sketch["closed"]
                mode = sketch.get("spline_type", "FIT")
                line = sketch_path(points, kind, closed, sketch.get("start_tangent"), mode, sketch.get("spline_degree"),
                                   sketch.get("end_tangent"), spline_knots=sketch.get("spline_knots"))
                previews[obj.session_uid] = ([matrix @ (point / self.units) for point in line],
                                             [matrix @ (Vector(point) / self.units) for point in points],
                                             indices, mode == "CONTROL", closed)
            _point_scale_previews[self.area_id] = previews
            self.area.header_text_set(f"Scale Points{axis} · {factor:.5g}× · X / Y / Z constrains · Enter confirms · Esc cancels")
        self.area.tag_redraw()

    def modal(self, context, event):
        from . import sketch_editor

        if (context.area != self.area or context.workspace != self.workspace or context.scene != self.scene
                or (event.value == "PRESS" and event.type in {"ESC", "RIGHTMOUSE"})):
            self.cancel(context)
            return {"CANCELLED"}
        if context.region_data is None or context.region is None:
            return {"RUNNING_MODAL"}
        confirm = event.value == "PRESS" and event.type in {"LEFTMOUSE", "RET", "NUMPAD_ENTER"}
        if event.value == "PRESS" and event.type in WORLD_AXES:
            self.axis = None if self.axis == event.type else event.type
        elif event.value == "PRESS" and event.type == "BACK_SPACE":
            self.typed = self.typed[:-1]
        elif event.value == "PRESS" and event.unicode and event.unicode in "0123456789.,-":
            self.typed += event.unicode.replace(",", ".")
        elif not confirm and event.type != "MOUSEMOVE":
            return {"RUNNING_MODAL"}
        factor = self.factor(context, event)
        if not confirm:
            self.preview(factor)
            return {"RUNNING_MODAL"}
        try:
            sketches, moved = self.scaled_sketches(factor)
            if not any(moved.values()):
                self.cancel(context)
                return {"CANCELLED"}
            separate_point_joints(context, sketches, moved)
            commit_points(context, {obj: (SKETCH_KEY, json.dumps(sketches[obj])) for obj in moved if moved[obj]})
        except ERRORS as error:
            self.report({"ERROR"}, str(error))
            self.cancel(context)
            return {"CANCELLED"}
        self.cancel(context)
        sketch_editor.invalidate(context)
        return {"FINISHED"}

    def cancel(self, context):
        from . import cad_ui

        _point_scale_previews.pop(self.area_id, None)
        self.area.header_text_set(None)
        self.area.tag_redraw()
        if context.area == self.area:
            cad_ui.set_active_tool(context)


def sketch_plane_locked(anchor):
    from . import sketch_editor

    return anchor is not None and (anchor.get(sketch_editor.PROJECTION_KEY) != "FREE"
                                   or anchor.get(sketch_editor.FACE_LOCK_KEY))


def draw_tools(layout, obj):
    if is_profile(obj):
        column = layout.column(align=True)
        if CIRCLE_KEY in obj:
            edit = column.operator("cad_workbench.curve", text="Circle Radius")
            edit.kind = "CIRCLE"
            edit.target = obj.name
        if SPIRAL_KEY in obj and TRIMMED_KEY not in obj:
            column.operator("cad_workbench.spiral", text="Edit Spiral", icon="FORCE_VORTEX").target = obj.name
        column.operator("cad_workbench.extrude_curve")
        column.operator("cad_workbench.revolve", icon="MOD_SCREW")
        column.operator("cad_workbench.rebuild_curve")


CLASSES = (
    CADWORKBENCH_OT_curve,
    CADWORKBENCH_OT_spline_type,
    CADWORKBENCH_OT_sketch_point, CADWORKBENCH_OT_bevel_corner,
    CADWORKBENCH_OT_join_curves, CADWORKBENCH_OT_close_curve,
    CADWORKBENCH_OT_center_curve_origin,
    CADWORKBENCH_OT_edges_to_curves,
    CADWORKBENCH_OT_select_curve,
    CADWORKBENCH_OT_extrude_curve,
    CADWORKBENCH_OT_rebuild_curve,
    CADWORKBENCH_OT_rebuild_points,
    CADWORKBENCH_OT_point_axis,
    CADWORKBENCH_OT_move_curve_point,
    CADWORKBENCH_OT_scale_curve_points,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    _point_axes.clear()
    _spline_drafts.clear()
    _point_scale_previews.clear()
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
