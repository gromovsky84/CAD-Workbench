# SPDX-License-Identifier: GPL-3.0-or-later
"""Screen-space snap cues and persistent markers for joined sketch points."""

from collections import defaultdict
from itertools import pairwise
import json
from math import atan2, cos, pi, sin, tau

import bpy
from bpy_extras.view3d_utils import location_3d_to_region_2d
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector

from . import WORKSPACE_KEY, cad_move, cad_ui, curves, face_tools, millimeters_per_unit, sketch_editor, sketch_input, sketch_ops, snapping


_draw_handle = None
CONNECTED_COLOR = (0.28, 0.78, 1.0, 0.95)
SNAP_COLOR = (0.69, 1.0, 0.30, 1.0)
GUIDE_COLORS = {
    "X": (1.0, 0.38, 0.45, 1.0), "Y": (0.59, 0.86, 0.34, 1.0), "Z": (0.40, 0.68, 1.0, 1.0),
    "TANGENT": (0.81, 0.70, 1.0, 1.0),
    # Sketch-plane hints while drawing (sketch_input.py).
    "H": (1.0, 0.38, 0.45, 1.0), "V": (0.59, 0.86, 0.34, 1.0), "EXTENSION": (0.81, 0.70, 1.0, 1.0),
    "PERPENDICULAR": (1.0, 0.72, 0.29, 1.0), "PARALLEL": (1.0, 0.72, 0.29, 1.0), "ANGLE": (0.40, 0.84, 1.0, 1.0),
    "ALIGN": (0.75, 0.80, 0.86, 1.0),
}


def connection_points(context, editing):
    scale = millimeters_per_unit(context.scene)
    joints = defaultdict(list)
    seams = []
    for obj in editing.members(context):
        if not obj.visible_get(viewport=context.space_data) or curves.SKETCH_KEY not in obj or curves.TRIMMED_KEY in obj:
            continue
        sketch = json.loads(obj[curves.SKETCH_KEY])
        points = sketch["points"]
        if sketch["closed"] and sketch["kind"] in {"BEZIER", "POLY"} and points and "0" not in sketch.get("joints", {}):
            seams.append(obj.matrix_world @ (Vector(points[0]) / scale))
        for index, token in sketch.get("joints", {}).items():
            index = int(index)
            if 0 <= index < len(points):
                joints[token].append((obj, obj.matrix_world @ (Vector(points[index]) / scale)))
    # A remaining token after deletion describes no connection by itself.
    return seams + [uses[0][1] for uses in joints.values() if len({obj for obj, _ in uses}) > 1]


def ring_vertices(center, outer, inner):
    x, y = center
    vertices = []
    for index in range(24):
        a, b = tau * index / 24, tau * (index + 1) / 24
        c1, s1, c2, s2 = cos(a), sin(a), cos(b), sin(b)
        a0, a1 = (x + outer * c1, y + outer * s1), (x + inner * c1, y + inner * s1)
        b0, b1 = (x + outer * c2, y + outer * s2), (x + inner * c2, y + inner * s2)
        vertices.extend((a0, b0, b1, a0, b1, a1))
    return vertices


def solid_pixels(shader, vertices, color):
    if vertices:
        shader.bind()
        shader.uniform_float("color", color)
        batch_for_shader(shader, "TRIS", {"pos": vertices}).draw(shader)


def draw_curve_guide(shader, project, guide, scale):
    start, end = project(guide.origin), project(guide.point)
    if start is None or end is None:
        return
    line_shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    color = GUIDE_COLORS[guide.axis]
    cad_ui.draw_dock_lines(line_shader, ((start, end),), 0, 0, 1, color)
    if guide.reference is None or (target := project(guide.reference)) is None:
        return
    delta = target - end
    distance = delta.length
    if distance > 0:
        direction = delta / distance
        dash = max(1, round(6 * scale), round(distance / 320))
        segments = [(end + direction * start, end + direction * min(distance, start + dash))
                    for start in range(0, round(distance), dash * 2)]
        cad_ui.draw_dock_lines(line_shader, segments, 0, 0, 1, color)
        solid_pixels(shader, ring_vertices(target, 5 * scale, 3.5 * scale), color)


def draw_turned_readout(shader, row, middle, turn, scale):
    """The add-on's readout frame centred at `middle` and turned by `turn` radians, to lie along a line."""
    width, height = cad_ui.readout_size([row[0]], scale)
    with gpu.matrix.push_pop():
        gpu.matrix.translate((middle.x, middle.y))
        gpu.matrix.multiply_matrix(Matrix.Rotation(turn, 4, "Z"))
        cad_ui.draw_readout(shader, [row], -width / 2, -height / 2, scale)


def corner_arc(project, corner, scale):
    """Screen points of the arc between the legs of a corner and its center, or None when the corner does not
    show."""
    center, first, second = corner
    middle, ends = project(center), (project(first), project(second))
    angle = sketch_input.corner_angle(first, center, second)
    if middle is None or None in ends or angle is None or angle < .05:
        return None
    along, across = sketch_input.side_directions(center, first, second)
    count = max(2, round(angle / 4))
    turns = [angle / 180 * pi * step / count for step in range(count + 1)]
    directions = [Vector(along * cos(turn) + across * sin(turn)) for turn in turns]
    radius = (second - center).length / 2
    for _ in range(2):   # perspective: the second pass corrects the size of the first
        points = [project(center + direction * radius) for direction in directions]
        if None in points:
            return None
        size = max((point - middle).length for point in points)
        if size < 1e-3:
            return None
        radius *= max(24 * scale, min(110 * scale, (ends[1] - middle).length / 2)) / size
    points = [project(center + direction * radius) for direction in directions]
    return None if None in points else (middle, points)


def draw_measure(shader, context, project, rows, measure, scale):
    """The length along the measured segment and the angle at its arc. Returns the rows that found no room."""
    def fits(point):
        margin = 24 * scale
        return margin < point.x < context.region.width - margin and margin < point.y < context.region.height - margin

    lines = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    left = []
    several = len(rows) > 1
    arc = None if measure.corner is None else corner_arc(project, measure.corner, scale)
    for name, text, state in rows:
        label = f"{name}  {text}"
        width, height = cad_ui.readout_size([label], scale)
        if state == "active" and several:
            state = "next"   # its panel stands alone, the tint must still show
        if name == "Angle" and arc is not None:
            middle, points = arc
            top = points[len(points) // 2]
            outward = top - middle
            outward = outward.normalized() if outward.length > 1e-3 else Vector((0, 1))
            place = top + outward * (6 * scale + abs(outward.x) * width / 2 + abs(outward.y) * height / 2)
            if fits(place):
                draw_thin_lines(lines, [points, (middle, points[0])], scale, (*cad_ui.ui_color("text")[:3], .5))
                draw_turned_readout(shader, (label, state), place, 0.0, scale)
                continue
        elif name == "Length":
            start, end = project(measure.start), project(measure.end)
            if start is not None and end is not None and (end - start).length > 1 and fits((start + end) / 2):
                delta = end - start
                turn = atan2(delta.y, delta.x)
                turn += pi if turn <= -pi / 2 + 1e-4 else -pi if turn > pi / 2 + 1e-4 else 0
                across = Vector((-sin(turn), cos(turn)))
                if arc is not None and (arc[1][len(arc[1]) // 2] - arc[0]).dot(across) > 0:
                    across.negate()   # outside the corner, clear of its arc
                draw_turned_readout(shader, (label, state), (start + end) / 2 + across * (height / 2 + 6 * scale),
                                    turn, scale)
                continue
        left.append((name, text, state))
    return left


def draw_thin_lines(shader, paths, scale, color):
    points = [tuple(point) for path in paths for pair in pairwise(path) for point in pair]
    shader.bind()
    shader.uniform_float("color", color)
    shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
    shader.uniform_float("lineWidth", max(1.0, scale))
    batch_for_shader(shader, "LINES", {"pos": points}).draw(shader)


def draw_typed_input(shader, context, project, typed, scale):
    world, rows, measure = typed
    if rows and measure is not None:
        rows = draw_measure(shader, context, project, rows, measure, scale)
    if not rows or (pixel := project(world)) is None:
        return
    rows = [(f"{name}  {text}", state) for name, text, state in rows]
    width, height = cad_ui.readout_size([text for text, _ in rows], scale)
    x = max(0, min(pixel.x + 14 * scale, context.region.width - width))
    y = pixel.y - 16 * scale - height
    if y < 0:
        y = pixel.y + 30 * scale   # above the cursor, clear of the snap label
    cad_ui.draw_readout(shader, rows, x, y, scale)


def axis_ends(region, view, point, direction):
    """Region points where an endless line through `point` leaves the view, or None when it does not show.

    Cut in clip space, so a line that runs behind the camera ends at the border and one going away at its vanishing point.
    """
    start = tuple(view.perspective_matrix @ point.to_4d())
    along = tuple(view.perspective_matrix @ Vector((*direction, 0)))
    reach = 1e4 * max(view.view_distance, abs(start[3]), 1e-5)
    low, high = -reach, reach
    limits = [(start[3] - 1e-6 * abs(start[3]), along[3])]   # in front of the camera
    for side in (0, 1):
        for sign in (1, -1):
            limits.append((1.05 * start[3] + sign * start[side], 1.05 * along[3] + sign * along[side]))
    for value, slope in limits:   # value + slope * t >= 0
        if slope > 0:
            low = max(low, -value / slope)
        elif slope < 0:
            high = min(high, -value / slope)
        elif value < 0:
            return None
    if low >= high:
        return None
    ends = []
    for step in (low, high):
        x, y, _, w = (value + slope * step for value, slope in zip(start, along))
        if w <= 0:
            return None
        ends.append(Vector(((x / w + 1) * region.width / 2, (y / w + 1) * region.height / 2)))
    return ends


def draw_axis_line(context, line, scale):
    """The axis a move or rotation is locked to with X / Y / Z, across the whole view in the axis color."""
    point, axis, direction = line
    ends = axis_ends(context.region, context.region_data, point, direction)
    if ends is not None and (ends[1] - ends[0]).length > 1:
        # Not cad_ui.draw_dock_lines: its scale enlarges the points too, which moves a line given in region pixels.
        draw_thin_lines(gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR"), [ends], scale, GUIDE_COLORS["XYZ"[axis]])


def draw_rotation(shader, context, project, cue, scale):
    """A dashed line from the pivot a copy turns around to the mouse and the angle beside the mouse."""
    center = project(cue.pivot)
    if center is not None:
        lines = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
        delta = cue.mouse - center
        distance = delta.length
        if distance > 1:
            dash = max(4 * scale, distance / 320)
            along = delta / distance
            count = int(distance / (2 * dash)) + 1
            draw_thin_lines(lines, [(center + along * (2 * dash * index),
                                     center + along * min(distance, (2 * index + 1) * dash))
                                    for index in range(count)], scale, (*cad_ui.ui_color("text")[:3], .6))
        solid_pixels(shader, ring_vertices(center, 4 * scale, 0), (*cad_ui.ui_color("text")[:3], .9))
    width, height = cad_ui.readout_size([cue.text], scale)
    x = max(0, min(cue.mouse.x + 16 * scale, context.region.width - width))
    y = max(0, min(cue.mouse.y + 12 * scale, context.region.height - height))
    cad_ui.draw_readout(shader, [(cue.text, cue.state)], x, y, scale)


def draw_feedback():
    context = bpy.context
    if context.area is None or context.region_data is None or not context.workspace.get(WORKSPACE_KEY):
        return
    editing = sketch_editor.session(context)
    pending = snapping.axis_cue(context) or curves.pending_snap(context)
    guide = curves.pending_guide(context)
    typed = curves.pending_input(context)
    touches = curves.pending_touches(context)
    trim = sketch_ops.trim_marker(context)
    cut = face_tools.cut_line(context)
    rotation = cad_move.rotation_cue(context)
    axis_line = cad_move.axis_line(context)
    if axis_line is None and rotation is None and editing is None and pending is None and guide is None and trim is None and cut is None and typed is None and not touches:
        return

    def project(point):
        return location_3d_to_region_2d(context.region, context.region_data, point)

    scale = max(1, context.preferences.system.ui_scale)
    points = connection_points(context, editing) if editing else []
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    previous_blend = gpu.state.blend_get()
    gpu.state.blend_set("ALPHA")
    try:
        if axis_line is not None:
            draw_axis_line(context, axis_line, scale)
        if guide is not None:
            draw_curve_guide(shader, project, guide, scale)
        scissors = cut[1] if cut is not None else trim
        if scissors is not None:
            x = min(scissors.x + 11 * scale, context.region.width - 25 * scale)
            y = min(scissors.y + 10 * scale, context.region.height - 24 * scale)
            cad_ui.rounded_rect(shader, x - 3 * scale, y - 3 * scale, 22 * scale, 22 * scale, 5 * scale,
                                cad_ui.ui_color("background", 0.95))
            line_shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
            cad_ui.draw_dock_lines(line_shader, cad_ui.TRIM_GLYPH, x, y, scale, (0.55, 0.84, 1, 1))
        if cut is not None:
            start, end = cut
            color = (0.99, 0.72, 0.29, 1.0)
            if start is not None and end is not None:
                cad_ui.draw_dock_lines(line_shader, ((start, end),), 0, 0, 1, color)
            for endpoint in cut:
                if endpoint is not None:
                    solid_pixels(shader, ring_vertices(endpoint, 5 * scale, 3 * scale), color)
        marks = [
            vertex for point in points if (pixel := project(point)) is not None
            for vertex in ring_vertices(pixel, 6 * scale, 4 * scale)
        ]
        solid_pixels(shader, marks, CONNECTED_COLOR)
        solid_pixels(shader, [
            vertex for point in touches if (pixel := project(point)) is not None
            for outer, inner in ((6, 4.5), (2.2, 0)) for vertex in ring_vertices(pixel, outer * scale, inner * scale)
        ], GUIDE_COLORS["TANGENT"])
        if rotation is not None:
            draw_rotation(shader, context, project, rotation, scale)
        if typed is not None:
            draw_typed_input(shader, context, project, typed, scale)
        if pending is None or (pixel := project(pending[0])) is None:
            return
        solid_pixels(shader, ring_vertices(pixel, 9 * scale, 7.5 * scale), SNAP_COLOR)
        message = pending[1]
        width, height = cad_ui.readout_size([message], scale)
        x = max(0, min(pixel.x + 14 * scale, context.region.width - width))
        y = min(pixel.y + 6 * scale, context.region.height - height)
        cad_ui.draw_readout(shader, [(message, "snap")], x, y, scale)
    finally:
        gpu.state.blend_set(previous_blend)


def register():
    global _draw_handle
    if not bpy.app.background:
        _draw_handle = bpy.types.SpaceView3D.draw_handler_add(draw_feedback, (), "WINDOW", "POST_PIXEL")


def unregister():
    global _draw_handle
    if _draw_handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_draw_handle, "WINDOW")
        _draw_handle = None
