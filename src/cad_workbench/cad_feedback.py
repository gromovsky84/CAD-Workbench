# SPDX-License-Identifier: GPL-3.0-or-later
"""Screen-space snap cues and persistent markers for joined sketch points."""

from collections import defaultdict
import json
from math import cos, sin, tau

import blf
import bpy
from bpy_extras.view3d_utils import location_3d_to_region_2d
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from . import WORKSPACE_KEY, cad_ui, curves, face_tools, millimeters_per_unit, sketch_editor, sketch_ops, snapping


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
INPUT_COLORS = {   # text, background of the typed-value fields
    "active": ((1.0, 1.0, 1.0, 1.0), (0.13, 0.36, 0.62, 0.95)),
    "locked": (SNAP_COLOR, (0.04, 0.06, 0.08, 0.92)),
    "live": ((0.78, 0.82, 0.88, 1.0), (0.04, 0.06, 0.08, 0.85)),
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


def draw_typed_input(shader, context, project, typed, scale):
    world, rows = typed
    if not rows or (pixel := project(world)) is None:
        return
    blf.size(0, 12 * scale)
    texts = [f"{name}  {text}" for name, text, _ in rows]
    width = max(blf.dimensions(0, text)[0] for text in texts)
    height = blf.dimensions(0, "0|")[1]
    padding = 5 * scale
    step = height + 2 * padding + 2 * scale
    x = max(padding, min(pixel.x + 18 * scale, context.region.width - width - 2 * padding))
    top = pixel.y - 22 * scale - height
    if top - step * (len(rows) - 1) < padding:
        top = pixel.y + 30 * scale + step * (len(rows) - 1)
    for index, (text, (_, _, state)) in enumerate(zip(texts, rows)):
        y = top - step * index
        color, background = INPUT_COLORS[state]
        left, right, bottom, upper = x - padding, x + width + padding, y - padding, y + height + padding
        solid_pixels(shader, [(left, bottom), (right, bottom), (right, upper),
                              (left, bottom), (right, upper), (left, upper)], background)
        blf.color(0, *color)
        blf.position(0, x, y, 0)
        blf.draw(0, text)


def draw_feedback():
    context = bpy.context
    if context.area is None or context.region_data is None or not context.workspace.get(WORKSPACE_KEY):
        return
    editing = sketch_editor.session(context)
    pending = snapping.axis_cue(context) or curves.pending_snap(context)
    guide = curves.pending_guide(context)
    typed = curves.pending_input(context)
    trim = sketch_ops.trim_marker(context)
    cut = face_tools.cut_line(context)
    if editing is None and pending is None and guide is None and trim is None and cut is None and typed is None:
        return

    def project(point):
        return location_3d_to_region_2d(context.region, context.region_data, point)

    scale = max(1, context.preferences.system.ui_scale)
    points = connection_points(context, editing) if editing else []
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    previous_blend = gpu.state.blend_get()
    gpu.state.blend_set("ALPHA")
    try:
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
        if typed is not None:
            draw_typed_input(shader, context, project, typed, scale)
        if pending is None or (pixel := project(pending[0])) is None:
            return
        solid_pixels(shader, ring_vertices(pixel, 9 * scale, 7.5 * scale), SNAP_COLOR)
        message = pending[1]
        blf.size(0, 12 * scale)
        width, height = blf.dimensions(0, message)
        padding = 6 * scale
        x = min(pixel.x + 13 * scale, context.region.width - width - 2 * padding)
        y = min(pixel.y + 11 * scale, context.region.height - height - 2 * padding)
        left, right, bottom, top = x - padding, x + width + padding, y - padding, y + height + padding
        solid_pixels(shader, [(left, bottom), (right, bottom), (right, top),
                              (left, bottom), (right, top), (left, top)], (0.04, 0.06, 0.08, 0.90))
        blf.color(0, *SNAP_COLOR)
        blf.position(0, x, y, 0)
        blf.draw(0, message)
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
