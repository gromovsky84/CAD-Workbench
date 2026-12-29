# SPDX-License-Identifier: GPL-3.0-or-later
"""Sizes of a primitive while its settings panel is open: dimension lines beside the body, as on a drawing, whose
arrowheads are dragged in the viewport."""

from math import copysign
from typing import NamedTuple

import bpy
import gpu
from bpy_extras.view3d_utils import location_3d_to_region_2d
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from . import (BOX_CENTER_KEY, DIMENSIONS_KEY, PRIMITIVE_FIELDS, PRIMITIVE_KEY, cylinder_dimensions, direct_steps,
               millimeters_per_unit, origin_matrix, placement, viewport)


COLOR = (.48, .69, .96)
RIM = (.055, .073, .10)    # under the lines, so they read on a light body too
GAP = 34                   # pixels between the body and a dimension line
HEAD = 15                  # pixels: length of an arrowhead
HEAD_WIDTH = 6             # pixels: half its width
REACH = 14                 # pixels around an arrowhead that grab it
DRAG_START = 3             # pixels: a plain click on an arrowhead changes nothing
SMALLEST = 0.001           # millimetres, as in the panel fields
UI_REGIONS = {"UI", "TOOLS", "HEADER", "TOOL_HEADER", "ASSET_SHELF", "ASSET_SHELF_HEADER"}
X, Y, Z = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))
_draw_handles = set()


class Look(NamedTuple):
    """Unit directions of the view in the primitive's own space."""

    right: Vector
    up: Vector
    eye: Vector    # from the body towards the viewer


class Dimension(NamedTuple):
    """In the primitive's own space, in millimetres. The line runs from `start` to `end`, moved GAP pixels along `out`;
    thin extension lines tie its ends to the points it measures."""

    field: str
    axis: Vector
    start: Vector
    end: Vector
    out: Vector | None      # None: the line lies on the body (a radius)
    measured: tuple         # the points at the start and at the end
    fixed: tuple            # what stays in place while the start / the end is dragged; None: that end is not dragged


def clear_of(out, axis, eye):
    """How far a step along `out` moves a line along `axis` aside on screen, from 0 to 1."""
    out, axis = out - eye * out.dot(eye), axis - eye * axis.dot(eye)
    if axis.length > 1e-6:
        out = out - axis * (out.dot(axis) / axis.length_squared)
    return out.length


def dimension_lines(kind, dimensions, look, *, centered=False, steps=()):
    """The dimension lines of a primitive, on the sides of it that suit the view."""
    above = look.eye.z >= 0
    # Horizontal direction that runs along the screen: heights stand to the left of the body, radii go to the right.
    side = look.right - Z * look.right.z
    if side.length < .5:
        side = look.up - Z * look.up.z
    side.normalize()
    if kind in {"BOX", "TRIANGLE"}:
        length, width, height = dimensions
        low = Vector((-length / 2, -width / 2, -height / 2)) if centered else Vector()
        middle = low + Vector(dimensions) / 2
        level = low.z + (0 if above else height)   # the edge nearest to the viewer is on the outline there
        down = -Z if above else Z

        def corner(x, y, z=level):
            return Vector((middle.x + x * length / 2, middle.y + y * width / 2, z))

        def beside(axis, sign):
            return axis * sign if clear_of(axis, X if axis is Y else Y, look.eye) >= .35 else down

        # Towards the viewer; seen from straight above, towards the lower edge of the screen.
        near = look.eye - look.up * copysign(1, look.eye.z)
        near_x, near_y = copysign(1, near.x), copysign(1, near.y)
        ends = corner(-1, near_y), corner(1, near_y)
        measured = (corner(-1, -1), corner(1, -1)) if kind == "TRIANGLE" else ends
        lines = [Dimension("length", X, *ends, beside(Y, near_y), measured, (measured[1], measured[0]))]
        ends = corner(near_x, -1), corner(near_x, 1)
        measured = (ends[0], corner(0, 1)) if kind == "TRIANGLE" else ends
        lines.append(Dimension("width", Y, *ends, beside(X, near_x), measured, (measured[1], measured[0])))
        uprights = ((-1, -1), (1, -1), (0, 1)) if kind == "TRIANGLE" else ((-1, -1), (1, -1), (1, 1), (-1, 1))
        # The leftmost edge; of two in line, the nearer one.
        x, y = min(uprights, key=lambda place: corner(*place).dot(side - look.eye * 1e-3))
        ends = corner(x, y, low.z), corner(x, y, low.z + height)
        return [*lines, Dimension("height", Z, *ends, -side, ends, (ends[1], ends[0]))]
    if kind == "SPHERE":
        axis = (look.right * .87 + look.up * .5).normalized()
        ends = Vector(), axis * dimensions[0]
        return [Dimension("radius", axis, *ends, None, ends, (None, Vector()))]
    bottom = Vector()
    if kind == "CYLINDER":
        dimensions, start = cylinder_dimensions(dimensions, steps)
        bottom = Z * start
    radius, height = dimensions
    top = bottom + Z * height
    # Half way up a capsule: its side is straight there at any radius.
    center = (bottom + top) / 2 if kind == "CAPSULE" else top if above else bottom
    ends = center, center + side * radius
    away = -side * radius
    measured = (bottom, top) if kind == "CAPSULE" else (bottom + away, top + away)
    return [Dimension("radius", side, *ends, None, ends, (None, bottom)),
            Dimension("height", Z, bottom + away, top + away, -side, measured, (top, bottom))]


def limits(kind, field, dimensions):
    """The smallest and largest value of a dragged field; a capsule is at least as tall as its two rounds."""
    if kind == "CAPSULE":
        return (2 * dimensions[0], None) if field == "height" else (SMALLEST, dimensions[1] / 2)
    return SMALLEST, None


def size_text(field, value):
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return f"R {text}" if field == "radius" else text


class OnScreen(NamedTuple):
    """A dimension line in the view; pixels, unless said otherwise."""

    index: int
    line: Dimension
    ends: tuple
    world: tuple            # the ends in the world
    measured: tuple         # None where a point is behind the view
    along: Vector           # unit direction of the axis on screen

    def heads(self, scale):
        """(end, tip, direction) of the arrowheads. On a line too short for both they point at it from outside."""
        outside = (self.ends[1] - self.ends[0]).length < 2.6 * HEAD * scale
        return [(end, self.ends[end], self.along * ((1 if end else -1) * (-1 if outside else 1)))
                for end in (0, 1) if self.line.fixed[end] is not None]


class Drag(NamedTuple):
    index: int
    end: int              # 0: the start of the line, 1: its end
    look: Look            # as it was at the press: the lines keep their sides during the drag
    press: Vector
    grab: float           # pixels along the axis between the arrowhead and the pointer
    tip: Vector           # world
    direction: Vector     # world, unit, outwards
    stretch: float        # world length of one unit of the primitive's own space
    dimensions: tuple
    position: tuple


class SizeHandles:
    """`operator` is the primitive's settings operator: its fields, `check` and `set_position` do the changes."""

    def __init__(self, context, operator):
        self.operator = operator
        self.area, self.region = context.area, context.region
        self.hover = self.drag = None   # hover: (index of the line, its end)
        self.moved = False
        self.callback = bpy.types.SpaceView3D.draw_handler_add(self.draw, (), "WINDOW", "POST_PIXEL")
        _draw_handles.add(self.callback)

    def close(self, context):
        if self.callback in _draw_handles:
            bpy.types.SpaceView3D.draw_handler_remove(self.callback, "WINDOW")
            _draw_handles.discard(self.callback)
        if self.drag is not None:
            self.finish(context)

    # ----- geometry -----
    def body(self):
        obj = bpy.data.objects.get(self.operator.target)
        return obj if obj is not None and obj.get(PRIMITIVE_KEY) == self.operator.kind else None

    def look(self, context, obj):
        if self.drag is not None:
            return self.drag.look
        view, matrix = context.region_data, placement(obj)
        turn = matrix.to_3x3().normalized().inverted_safe()
        right, up, eye = (view.view_rotation @ axis for axis in (X, Y, Z))
        if view.is_perspective:
            low, high = (matrix @ Vector(point) for point in self.bounds(obj))
            eye = (view.view_matrix.inverted_safe().translation - (low + high) / 2).normalized()
        return Look(*((turn @ axis).normalized() for axis in (right, up, eye)))

    @staticmethod
    def bounds(obj):
        """Opposite corners of the body in its own space, in scene units."""
        model = viewport.geometry(bpy.context, obj)
        return tuple(zip(*model.bounds)) if model is not None and model.bounds else ((0, 0, 0),) * 2

    def lines(self, obj, look):
        try:
            return dimension_lines(obj[PRIMITIVE_KEY], tuple(obj[DIMENSIONS_KEY]), look,
                                   centered=bool(obj.get(BOX_CENTER_KEY)), steps=direct_steps(obj))
        except ValueError:
            return []

    def scale(self, context):
        from . import cad_ui

        return cad_ui.panel_scale(context)

    def on_screen(self, context):
        """The dimension lines that can be dragged from this view."""
        from . import cad_move

        obj, view = self.body(), context.region_data
        if obj is None or view is None or not obj.visible_get():
            return []
        units, scale = millimeters_per_unit(context.scene), self.scale(context)
        matrix = placement(obj) @ origin_matrix(obj).inverted_safe()
        turn = matrix.to_3x3()
        look = self.look(context, obj)

        def pixel(point):
            return location_3d_to_region_2d(self.region, view, point)

        shown = []
        for index, line in enumerate(self.lines(obj, look)):
            world = [matrix @ (point / units) for point in (line.start, line.end)]
            direction = turn @ line.axis
            if direction.length < 1e-9:
                continue
            pixels, step = cad_move.body_axis_projection(self.region, view, (world[0] + world[1]) / 2, direction.normalized())
            if pixels is None or pixels.length < .15:
                continue   # behind the view, or the axis points at the viewer
            if line.out is not None:
                gap = GAP * scale * step / max(clear_of(line.out, line.axis, look.eye), .35)
                world = [point + (turn @ line.out).normalized() * gap for point in world]
            ends = tuple(pixel(point) for point in world)
            if None in ends:
                continue
            measured = tuple(pixel(matrix @ (point / units)) for point in line.measured)
            span = ends[1] - ends[0]   # in perspective the moved line does not run quite parallel to the body's side
            along = (span if span.length > 4 and span.dot(pixels) > 0 else pixels).normalized()
            shown.append(OnScreen(index, line, ends, tuple(world), measured, along))
        return shown

    def at(self, context, mouse):
        """The arrowhead under the pointer: its line and end."""
        scale = self.scale(context)
        near = [((mouse - tip + way * (HEAD * scale / 2)).length, item, end)
                for item in self.on_screen(context) for end, tip, way in item.heads(scale)]
        distance, item, end = min(near, key=lambda entry: entry[0], default=(0, None, 0))
        return (item, end) if item is not None and distance <= REACH * scale else None

    def covered(self, context, event, mouse):
        """Whether a panel, menu or sidebar lies over the arrowheads under the pointer."""
        from . import cad_ui, viewport_dialog

        return (cad_ui.menu_is_open(context) or cad_ui.dock_action(context, mouse) is not None
                or any(cad_ui.inside_box(mouse, panel.layout(context)[0]) for panel in viewport_dialog.open_panels(context))
                or any(region.type in UI_REGIONS and region.width > 1 and region.height > 1
                       and region.x <= event.mouse_x < region.x + region.width
                       and region.y <= event.mouse_y < region.y + region.height for region in self.area.regions))

    # ----- drawing -----
    def draw(self):
        context = bpy.context
        if context.area != self.area or context.region != self.region:
            return
        from . import cad_ui

        items = self.on_screen(context)
        if not items:
            return
        scale = self.scale(context)
        active = (self.drag.index, self.drag.end) if self.drag is not None else self.hover
        fill = gpu.shader.from_builtin("UNIFORM_COLOR")
        strokes = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")

        def stroke(start, end, width, color):
            strokes.bind()
            strokes.uniform_float("color", color)
            strokes.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
            strokes.uniform_float("lineWidth", width * scale)
            batch_for_shader(strokes, "LINES", {"pos": [tuple(start), tuple(end)]}).draw(strokes)

        def arrowhead(tip, way, size, color):
            across, back = Vector((-way.y, way.x)) * (HEAD_WIDTH * size), tip - way * (HEAD * size)
            points = [tuple(point) for point in (tip, back + across, back - across)]
            for (start, end) in zip(points, (*points[1:], points[0])):
                stroke(start, end, 3, (*RIM, 1))
            fill.bind()
            fill.uniform_float("color", color)
            batch_for_shader(fill, "TRIS", {"pos": points}).draw(fill)

        previous = gpu.state.blend_get()
        gpu.state.blend_set("ALPHA")
        try:
            # The line in use comes last, over the others.
            for item in sorted(items, key=lambda item: active is not None and item.index == active[0]):
                lit = active is not None and item.index == active[0]
                color = cad_ui.ui_color("accent")[:3] if lit else COLOR
                start, end = item.ends
                if item.line.out is not None:
                    for point, tip in zip(item.measured, item.ends):
                        if point is not None and (tip - point).length > 1:
                            stroke(point, tip + (tip - point).normalized() * 6 * scale, 1, (*color, .6))
                heads = item.heads(scale)
                outside = heads[-1][2].dot(item.along) < 0
                # Under an arrowhead the line stops short of its tip; arrowheads from outside have short tails.
                spans = [(tip, tip - way * 1.8 * HEAD * scale) for _, tip, way in heads] if outside else []
                inset = item.along * (0 if outside else HEAD * scale * .6)
                spans.append((start + (inset if item.line.fixed[0] is not None else Vector((0, 0))), end - inset))
                for a, b in spans:
                    stroke(a, b, 4, (*RIM, .55))
                for a, b in spans:
                    stroke(a, b, 2, (*color, 1))
                if item.line.fixed[0] is None:   # the center a radius starts from
                    dot = 3 * scale
                    cad_ui.rounded_rect(fill, start.x - dot, start.y - dot, 2 * dot, 2 * dot, dot, (*color, 1))
                for which, tip, way in heads:
                    arrowhead(tip, way, scale * (1.3 if lit and which == active[1] else 1), (*color, 1))
                self.draw_value(cad_ui, fill, item, scale)
        finally:
            gpu.state.blend_set(previous)

    def value_text(self, field):
        return size_text(field, getattr(self.operator, field))

    def draw_value(self, cad_ui, fill, item, scale):
        """The value on the middle of its line, or beside the line where it would hide the arrowheads."""
        start, end = item.ends
        text = self.value_text(item.line.field)
        width, height = cad_ui.readout_size([text], scale)
        middle = (start + end) / 2
        across = Vector((-item.along.y, item.along.x))
        # How much of the line a box of this size covers at this slope.
        covers = min(width / max(abs(item.along.x), 1e-6), height / max(abs(item.along.y), 1e-6))
        if (end - start).length < covers + 2.6 * HEAD * scale:
            outwards = [tip - point for point, tip in zip(item.measured, item.ends) if point is not None]
            if item.line.out is not None and outwards and across.dot(outwards[0]) < 0 or item.line.out is None and across.y < 0:
                across = -across
            middle += across * ((abs(across.x) * width + abs(across.y) * height) / 2 + (HEAD_WIDTH + 4) * scale)
        cad_ui.draw_readout(fill, [(text, "live")], middle.x - width / 2, middle.y - height / 2, scale)

    # ----- events -----
    def modal(self, context, event):
        """Drag an arrowhead; returns None to leave the event to the panel."""
        from . import cad_move

        if context.area != self.area or context.region != self.region or context.region_data is None:
            return None
        mouse = cad_move.pointer_position(context, event)
        if self.drag is not None:
            return self.drag_modal(context, event, mouse)
        press = event.type == "LEFTMOUSE" and event.value == "PRESS"
        if event.type != "MOUSEMOVE" and not press:
            return None
        found = self.at(context, mouse)
        if found is not None and self.covered(context, event, mouse):
            found = None
        hover = (found[0].index, found[1]) if found is not None else None
        if hover != self.hover:
            self.hover = hover
            self.area.tag_redraw()
        if not press or found is None:
            return None
        self.start(context, *found, mouse)
        return {"RUNNING_MODAL"}

    def start(self, context, item, end, mouse):
        self.operator.viewport_panel.commit_typed(context)   # a number still being typed counts first
        obj = self.body()
        units = millimeters_per_unit(context.scene)
        direction = placement(obj).to_3x3() @ item.line.axis * (1 if end else -1)
        self.moved = False
        self.drag = Drag(item.index, end, self.look(context, obj), mouse,
                         (mouse - item.ends[end]).dot(item.along if end else -item.along), item.world[end],
                         direction.normalized(), direction.length, tuple(obj[DIMENSIONS_KEY]),
                         tuple(placement(obj).translation * units))

    def drag_modal(self, context, event, mouse):
        if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "TRACKPADPAN", "TRACKPADZOOM"}:
            return {"PASS_THROUGH"}
        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            # Only this drag is undone; the panel stays open.
            self.apply(context, self.drag.dimensions, self.drag.position)
            self.finish(context)
            return {"RUNNING_MODAL"}
        release = event.type == "LEFTMOUSE" and event.value == "RELEASE"
        if event.type == "MOUSEMOVE" and (mouse - self.drag.press).length > DRAG_START * self.scale(context):
            self.moved = True
        if self.moved and (release or event.type in {"MOUSEMOVE", "LEFT_CTRL", "RIGHT_CTRL", "LEFT_ALT", "RIGHT_ALT",
                                                     "LEFT_SHIFT", "RIGHT_SHIFT"}):
            self.resize(context, event, exact=release)
        if release:
            self.finish(context)
        return {"RUNNING_MODAL"}

    def finish(self, context):
        from . import snapping

        self.drag = None
        snapping.show_axis_cue(context)
        self.area.tag_redraw()

    def travel(self, context, mouse):
        """How far along the axis, in world units, the arrowhead goes to stay under the pointer; None if it cannot."""
        from . import cad_move

        drag, view = self.drag, context.region_data
        pixel = location_3d_to_region_2d(self.region, view, drag.tip)
        pixels, step = cad_move.body_axis_projection(self.region, view, drag.tip, drag.direction)
        if pixel is None or pixels is None or pixels.length < .02:
            return None
        rate = pixels.length / step   # pixels for one world unit at the arrowhead
        wanted = (mouse - pixel).dot(pixels.normalized()) - drag.grab
        # In perspective the rate changes along the axis; past the vanishing point there is nothing to reach.
        projection = view.perspective_matrix
        depth = (projection @ drag.tip.to_4d()).w
        turn = projection[3].xyz.dot(drag.direction) / depth
        return wanted / max(rate - wanted * turn, .1 * rate)

    def resize(self, context, event, *, exact):
        from . import snapping

        drag, operator, obj = self.drag, self.operator, self.body()
        if obj is None:
            return
        fine = snapping.fine_event(self, event, drag)
        distance = self.travel(context, Vector((fine.mouse_x - self.region.x, fine.mouse_y - self.region.y)))
        if distance is None:
            return
        distance = snapping.axis_hit(context, fine, drag.tip, drag.direction, distance,
                                     plane=placement(obj).normalized(), exact=exact, exclude={obj})
        centered, steps = bool(obj.get(BOX_CENTER_KEY)), direct_steps(obj)
        before = dimension_lines(operator.kind, drag.dimensions, drag.look, centered=centered, steps=steps)[drag.index]
        number = PRIMITIVE_FIELDS[operator.kind].index(before.field)
        low, high = limits(operator.kind, before.field, drag.dimensions)
        value = round(drag.dimensions[number] + distance * millimeters_per_unit(context.scene) / drag.stretch, 3)
        dimensions = list(drag.dimensions)
        dimensions[number] = max(value if high is None else min(value, high), low)
        try:
            after = dimension_lines(operator.kind, dimensions, drag.look, centered=centered, steps=steps)[drag.index]
        except ValueError:
            return   # a cylinder whose pushed faces leave no height
        # The body grows on the dragged side only: a box's center moves, its other side stays.
        shift = placement(obj).to_3x3() @ (before.fixed[drag.end] - after.fixed[drag.end])
        self.apply(context, dimensions, tuple(Vector(drag.position) + shift))

    def apply(self, context, dimensions, position):
        operator = self.operator
        for field, value in zip(PRIMITIVE_FIELDS[operator.kind], dimensions):
            setattr(operator, field, value)
        operator.set_position(position)
        operator.check(context)
        self.area.tag_redraw()


def clear():
    for callback in _draw_handles:
        bpy.types.SpaceView3D.draw_handler_remove(callback, "WINDOW")
    _draw_handles.clear()
