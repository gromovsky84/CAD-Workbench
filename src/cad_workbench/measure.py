# SPDX-License-Identifier: GPL-3.0-or-later
"""Measure: sizes, distances and angles read off the exact CAD geometry.

A click on a vertex, edge, face or (by a double click, or in Bodies mode) a whole body shows its own sizes, a second
click the distance and the angle to it, and Shift + click goes on to add up lengths, areas and volumes. Nothing in the
scene changes. The numbers come from the engine (measure_shapes.py), never from the viewport mesh."""

from math import atan2, cos, pi, sin
from types import SimpleNamespace
from typing import NamedTuple

import blf
import bpy
from bpy.props import BoolProperty
from bpy_extras.view3d_utils import location_3d_to_region_2d
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Vector
import numpy as np

from . import BREP_KEY, cad_matrix, millimeters_per_unit, origin_matrix, placement, primitive_handles, run_engine, viewport
from . import cad_interaction, curves

UNITS = {"mm": " mm", "deg": "°", "": ""}
HOVER = (0.62, 0.80, 1.0)
PANEL_WIDTH = 212
ROW = 19
GAP = 30     # pixels from the measured points to a center distance: it often lies on the same line as the distance
_handlers = set()
_keymap = None


def value_text(value, unit="mm"):
    """Three decimals at most; big areas and volumes in units that can be read."""
    if unit == "mm2":
        value, name = (value / 1e6, " m²") if value >= 1e6 else (value, " mm²")
    elif unit == "mm3":
        value, name = ((value / 1e9, " m³") if value >= 1e9 else (value / 1e3, " cm³") if value >= 1e6
                       else (value, " mm³"))
    else:
        name = UNITS[unit]
    text = f"{value:.3f}".rstrip("0").rstrip(".")
    return ("0" if text == "-0" else text) + name


class Pick(NamedTuple):
    """What was clicked, by the object's name: Undo replaces the objects themselves. `index` is 0 for a whole body."""

    name: str
    kind: str
    index: int = 0

    @property
    def body(self):
        obj = bpy.data.objects.get(self.name)
        return obj if cad_interaction.is_cad(obj) else None


def element_under(context, cursor, *, whole=False):
    """The vertex, edge, face or body under the pointer, as the selection mode (Auto, 1 to 4) wants it."""
    mode = "BODY" if whole else context.window_manager.cad_workbench_selection.mode
    # A sketch lists only its own curves; here the bodies around it can be measured too.
    objects = [(obj, data) for obj in cad_interaction.scene_cad_objects(context)
               if not obj.hide_select and (data := viewport.geometry(context, obj)) is not None]
    clamp = cad_interaction.pick_clamp(context, objects)
    if mode in {"AUTO", "POINT"}:
        found = vertex_under(context, objects, cursor, clamp, 6 if mode == "AUTO" else 12)
        if found is not None or mode == "POINT":
            return found
    if mode in {"AUTO", "EDGE"}:
        edge = (cad_interaction.nearest_visible_edge(context, objects, cursor, mode, clamp)
                or cad_interaction.curve_under_cursor(context, objects, cursor, mode))
        if edge is not None:
            return Pick(edge[0].name, "EDGE", edge[1])
        if mode == "EDGE":
            return None
    if mode == "BODY" and (curve := cad_interaction.curve_under_cursor(context, objects, cursor, mode)) is not None:
        return Pick(curve[0].name, "BODY")
    origin, ray = viewport.mouse_ray(context.region, context.region_data, cursor, clamp=clamp)
    hits = [hit for obj, data in objects if (hit := viewport.ray_cast(obj, data, origin, ray)) is not None]
    if not hits:
        return None
    hit = min(hits, key=lambda item: item[0])
    return Pick(hit[1].name, "BODY") if mode == "BODY" else Pick(hit[1].name, "FACE", hit[4])


def vertex_under(context, objects, cursor, clamp, reach):
    reach *= max(1, context.preferences.system.ui_scale)
    near = []
    for obj, data in objects:
        if not data.points:
            continue
        pixels, ahead, _ = viewport.screen_points(context, obj, data.points)
        gaps = np.linalg.norm(pixels - np.array(cursor), axis=1)
        near += [(gaps[number], number, obj, data) for number in np.flatnonzero(ahead & (gaps <= reach)).tolist()]
    for _, number, obj, data in sorted(near, key=lambda item: item[0]):
        world = obj.matrix_world @ data.points[number]
        pixel = location_3d_to_region_2d(context.region, context.region_data, world)
        # Curves are drawn through the bodies, so their points can be picked through them too.
        if curves.is_profile(obj) or pixel is not None and not cad_interaction.vertex_hidden(
                context, objects, world, pixel, clamp):
            return Pick(obj.name, "POINT", number + 1)
    return None


def picked_before(context):
    """What was selected when the tool started, when it can be measured at once: one or two elements or bodies."""
    from . import cursor_snap

    picks = [Pick(obj.name, kind, number) for obj, kind, numbers in cursor_snap.picked_elements(context)
             for number in numbers]
    if not picks:
        picks = [Pick(obj.name, "BODY") for obj in context.selected_objects if cad_interaction.is_cad(obj)]
    return picks if len(picks) <= 2 else []


def stamp(pick):
    """Changes when the measured body was moved or rebuilt while the tool is open."""
    obj = pick.body
    if obj is None:
        return None
    return obj.get(BREP_KEY) or curves.viewport_stamp(obj), tuple(map(tuple, placement(obj)))


def payload(context, pick):
    obj = pick.body
    if obj is None:
        raise ValueError("The measured object is no longer there.")
    if pick.kind == "POINT" and curves.is_profile(obj):
        # Points of a sketch curve are its control points, which the engine's wire does not have.
        points = viewport.geometry(context, obj).points
        if not 0 < pick.index <= len(points):
            raise ValueError("The measured point is no longer there.")
        return {"kind": "POINT", "point": list(placement(obj) @ points[pick.index - 1] * millimeters_per_unit(context.scene))}
    shape = {"brep": obj[BREP_KEY]} if obj.get(BREP_KEY) else {"profile": curves.profile_payload(context, obj)}
    return {**shape, "matrix": cad_matrix(context, obj), "kind": pick.kind, "index": pick.index}


class BodySizes(primitive_handles.SizeHandles):
    """The dimension lines of a drawn primitive, here round any body and only to be read."""

    def __init__(self, area, region, pick, box, units):
        self.area, self.region, self.pick, self.units = area, region, pick, units
        self.hover = self.drag = None
        self.low, high = map(Vector, box)
        self.extent = high - self.low
        self.operator = SimpleNamespace(**{
            field: size * column.length for field, size, column in
            zip(("length", "width", "height"), self.extent, placement(pick.body).to_3x3().col)})

    def body(self):
        return self.pick.body

    def value_text(self, field):
        return value_text(getattr(self.operator, field), "")

    def lines(self, obj, look):
        shift = self.low + origin_matrix(obj).translation * self.units   # on_screen takes the body's origin off again
        lines = primitive_handles.dimension_lines("BOX", tuple(self.extent), look)
        return [line._replace(start=line.start + shift, end=line.end + shift,
                              measured=tuple(point + shift for point in line.measured))
                for line in lines if getattr(self.operator, line.field) > 1e-6]


class CADWORKBENCH_OT_measure(bpy.types.Operator):
    bl_idname = "cad_workbench.measure"
    bl_label = "Measure"
    bl_description = ("Click a vertex, edge or face for its exact sizes, then another for the distance and angle "
                      "between them. Double-click measures a whole body. Shortcut: Shift+M")

    shortcut: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        from . import cad_ui

        return cad_ui.dock_visible(context) and context.region_data is not None

    def invoke(self, context, event):
        from . import cad_ui

        if self.shortcut and context.selected_objects and not any(map(cad_interaction.is_cad, context.selected_objects)):
            return {"PASS_THROUGH"}   # ordinary Blender objects keep Blender's Shift + M (Link to Collection)
        if cad_ui.active_tool_label(context) in {self.bl_label, "Trim"}:
            return {"CANCELLED"}
        if cad_ui.menu_is_open(context):
            bpy.ops.cad_workbench.close_dock()
        self.area, self.workspace = context.area, context.workspace
        self.region = next(region for region in self.area.regions if region.type == "WINDOW")
        self.picks, self.before, self.hover = [], [], None
        self.result = self.sizes = None
        self.error, self.stamps, self.batches = "", [], {}
        self.callbacks = [bpy.types.SpaceView3D.draw_handler_add(draw, (), "WINDOW", stage)
                          for draw, stage in ((self.draw_picks, "POST_VIEW"), (self.draw_values, "POST_PIXEL"))]
        _handlers.update(self.callbacks)
        cad_ui.set_active_tool(context, self.bl_label)
        self.area.header_text_set("Measure: click an element, then another · Shift+click adds up · Double-click: whole "
                                  "body · 1-4, `: selection mode · Ctrl+C copies · Esc ends")
        self.show(context, picked_before(context))
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def cancel(self, context):
        from . import cad_ui

        for callback in self.callbacks:
            if callback in _handlers:
                bpy.types.SpaceView3D.draw_handler_remove(callback, "WINDOW")
                _handlers.discard(callback)
        self.callbacks = []
        if context.area == self.area:
            self.area.header_text_set(None)
            cad_ui.set_active_tool(context)

    # ----- measuring -----
    def show(self, context, picks):
        """Measure these picks and show the result; none clears it."""
        self.picks, self.result, self.sizes, self.error = picks, None, None, ""
        self.stamps = [stamp(pick) for pick in picks]
        if picks:
            try:
                self.result = run_engine(context, {"action": "MEASURE", "items": [payload(context, pick) for pick in picks]})
                if len(picks) == 1 and self.result["box"]:
                    self.sizes = BodySizes(self.area, self.region, picks[0], self.result["box"],
                                           millimeters_per_unit(context.scene))
            except cad_interaction.ERRORS as error:
                self.error = str(error)
        self.area.tag_redraw()

    def refresh(self, context):
        """Undo, or a tool started by its key, can change what is measured."""
        stamps = [stamp(pick) for pick in self.picks]
        if stamps != self.stamps:
            self.show(context, [] if None in stamps else self.picks)

    def click(self, context, pick, add):
        if pick is None:
            picks = self.picks if add else []
        elif pick in self.picks:
            picks = [item for item in self.picks if item != pick]
        elif add or len(self.picks) == 1:
            picks = [*self.picks, pick]
        else:
            picks = [pick]
        self.show(context, picks)

    def report_text(self):
        return "\n".join(f"{label}\t{value_text(value, unit)}" for label, value, unit in self.result["rows"])

    # ----- events -----
    def modal(self, context, event):
        from . import cad_ui

        press = event.value == "PRESS"
        if (context.area != self.area or context.workspace != self.workspace or context.region_data is None
                or context.mode != "OBJECT"
                or press and (event.type in {"ESC", "RIGHTMOUSE", "RET", "NUMPAD_ENTER"}
                              or event.type == "M" and event.shift and not (event.ctrl or event.alt))):
            self.cancel(context)
            return {"FINISHED"}
        if event.type == "C" and event.ctrl and press and self.result is not None:
            context.window_manager.clipboard = self.report_text()
            self.report({"INFO"}, "Measurements copied")
            return {"RUNNING_MODAL"}
        if event.type not in {"MOUSEMOVE", "LEFTMOUSE"}:
            return {"PASS_THROUGH"}
        self.refresh(context)
        cursor = Vector((event.mouse_x - self.region.x, event.mouse_y - self.region.y))
        outside = not (0 <= cursor.x < self.region.width and 0 <= cursor.y < self.region.height) or any(
            region.type in primitive_handles.UI_REGIONS and region.width > 1 and region.height > 1
            and region.x <= event.mouse_x < region.x + region.width
            and region.y <= event.mouse_y < region.y + region.height for region in self.area.regions)
        with context.temp_override(region=self.region):
            button = None if outside else cad_ui.dock_menu_at(context, cursor)
            if button is not None and press and event.type == "LEFTMOUSE":
                self.cancel(context)   # its own button ends the tool, another one opens its menu
                return {"FINISHED"} if button == type(self).__name__ else {"FINISHED", "PASS_THROUGH"}
            over = outside or button is not None or cad_ui.inside_box(cursor, self.panel_box(context))
            if event.type == "MOUSEMOVE":
                hover = None if over else element_under(context, cursor)
                if hover != self.hover:
                    self.hover = hover
                    self.area.tag_redraw()
                return {"PASS_THROUGH"}
            if outside:
                return {"PASS_THROUGH"}
            if over:
                return {"RUNNING_MODAL"}
            if press:
                self.before = self.picks
                self.click(context, element_under(context, cursor), event.shift)
            elif event.value == "DOUBLE_CLICK":
                # The first click of the two has already picked the element: take it back and pick the body.
                self.picks = self.before
                self.click(context, element_under(context, cursor, whole=True), event.shift)
        return {"RUNNING_MODAL"}

    # ----- drawing -----
    def draw_picks(self):
        """The measured elements, seen through the bodies, and the one under the pointer."""
        context = bpy.context
        if context.area != self.area or context.region != self.region or context.region_data is None:
            return
        from . import cad_ui

        scale = max(1.0, context.preferences.system.ui_scale)
        fill = gpu.shader.from_builtin("UNIFORM_COLOR")
        strokes = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
        blend = gpu.state.blend_get()
        gpu.state.blend_set("ALPHA")
        gpu.state.depth_test_set("NONE")
        gpu.state.depth_mask_set(False)
        try:
            shown = [(pick, cad_ui.ui_color("accent")[:3]) for pick in self.picks]
            if self.hover is not None and self.hover not in self.picks:
                shown.append((self.hover, HOVER))
            for pick, color in shown:
                obj = pick.body
                model = viewport.geometry(context, obj) if obj is not None and obj.visible_get() else None
                if model is None or pick.kind == "POINT":
                    continue
                faces, lines = self.batch(pick, model, fill, strokes)
                with gpu.matrix.push_pop():
                    gpu.matrix.multiply_matrix(obj.matrix_world)
                    if faces is not None:
                        fill.bind()
                        fill.uniform_float("color", (*color, 0.12 if pick.kind == "BODY" else 0.32))
                        faces.draw(fill)
                    if lines is not None:
                        viewport.draw_polyline(strokes, lines, (*color, 1.0), 3 * scale)
        finally:
            gpu.state.blend_set(blend)

    def batch(self, pick, model, fill, strokes):
        kept = self.batches.get(pick)
        if kept is not None and kept[0] is model:
            return kept[1]
        faces = lines = None
        if pick.kind in {"FACE", "BODY"} and len(model.triangles):
            triangles = np.asarray(model.triangles, dtype=np.int32).reshape(-1, 3)
            if pick.kind == "FACE":
                triangles = triangles[np.asarray(model.faces) == pick.index]
            if len(triangles):
                used, order = np.unique(triangles, return_inverse=True)
                corners = np.array([model.vertices[number] for number in used.tolist()], dtype=np.float32)
                faces = batch_for_shader(fill, "TRIS", {"pos": corners}, indices=order.reshape(-1, 3).astype(np.int32))
        if pick.kind == "EDGE" or pick.kind == "BODY" and faces is None:
            paths = model.edges if pick.kind == "BODY" else model.edges[pick.index - 1:pick.index]
            ends = [tuple(point) for path in paths for pair in zip(path, path[1:]) for point in pair]
            if ends:
                lines = batch_for_shader(strokes, "LINES", {"pos": ends})
        if len(self.batches) > 16:
            self.batches.clear()
        self.batches[pick] = model, (faces, lines)
        return faces, lines

    def panel_rows(self):
        if self.error:
            return [(self.error, "")]
        if self.result is None:
            return [("Click a vertex, edge or face", ""), ("Double-click a whole body", "")]
        return [(label, value_text(value, unit)) for label, value, unit in self.result["rows"]]

    def panel_box(self, context):
        """In the corner where the panels of the other tools open."""
        from . import cad_ui

        scale = cad_ui.panel_scale(context)
        toolbar = next((item for item in self.area.regions if item.type == "TOOLS"), None)
        offset = max(0, toolbar.x + toolbar.width - self.region.x) if toolbar is not None and toolbar.width > 1 else 0
        blf.size(0, 11 * scale)
        rows = self.panel_rows()
        text = max(blf.dimensions(0, label)[0] + blf.dimensions(0, value)[0] for label, value in rows)
        width = min(max(PANEL_WIDTH * scale, text + 40 * scale), max(1, self.region.width - offset - 24 * scale))
        return offset + 12 * scale, 83 * scale, width, (len(rows) * ROW + 34) * scale

    def draw_panel(self, context, cad_ui, fill):
        scale = cad_ui.panel_scale(context)
        left, bottom, width, height = self.panel_box(context)
        cad_ui.rounded_rect(fill, left, bottom, width, height, 8 * scale, cad_ui.ui_color("background", cad_ui.panel_opacity()))
        cad_ui.rounded_border(fill, left, bottom, width, height, 8 * scale, max(1.0, scale),
                              cad_ui.ui_color("border", 0.6 * cad_ui.panel_opacity()))
        pad, y = 11 * scale, bottom + height - 18 * scale

        def write(text, x, color):
            blf.color(0, *color)
            blf.position(0, x, y, 0)
            blf.draw(0, text)

        blf.size(0, 11 * scale)
        write("MEASURE", left + pad, cad_ui.ui_color("accent"))
        for number, (label, value) in enumerate(self.panel_rows()):
            y -= (22 if number == 0 else ROW) * scale
            write(label, left + pad, cad_ui.ui_color("text", 0.72 if value else 1.0))
            write(value, left + width - pad - blf.dimensions(0, value)[0], cad_ui.ui_color("text"))
        gpu.state.blend_set("ALPHA")

    def draw_values(self):
        context = bpy.context
        if context.area != self.area or context.region != self.region or context.region_data is None:
            return
        from . import cad_feedback, cad_ui

        if self.sizes is not None and self.sizes.body() is not None:
            self.sizes.draw()
        scale, units = cad_ui.panel_scale(context), millimeters_per_unit(context.scene)
        fill = gpu.shader.from_builtin("UNIFORM_COLOR")
        blend = gpu.state.blend_get()
        gpu.state.blend_set("ALPHA")

        def project(point):
            return location_3d_to_region_2d(self.region, context.region_data, Vector(point))

        try:
            for pick, color in ((*((pick, cad_ui.ui_color("accent")[:3]) for pick in self.picks), (self.hover, HOVER))):
                if pick is None or pick.kind != "POINT" or (obj := pick.body) is None:
                    continue
                model = viewport.geometry(context, obj)
                if model is not None and 0 < pick.index <= len(model.points) and (
                        pixel := project(obj.matrix_world @ model.points[pick.index - 1])) is not None:
                    cad_feedback.solid_pixels(fill, cad_feedback.ring_vertices(pixel, 6 * scale, 0), (*primitive_handles.RIM, 1))
                    cad_feedback.solid_pixels(fill, cad_feedback.ring_vertices(pixel, 4.5 * scale, 0), (*color, 1))
            if self.result is not None:
                for line in self.result["lines"]:
                    ends = [project(Vector(line[end]) / units) for end in "ab"]
                    if None not in ends:
                        draw_dimension(cad_ui, cad_feedback, fill, line, *ends, scale)
                if (arc := self.result["arc"]) is not None:
                    corner = tuple(Vector(arc[key]) / units for key in ("apex", "a", "b"))
                    self.draw_angle(cad_ui, cad_feedback, fill, project, corner, scale)
            self.draw_panel(context, cad_ui, fill)
        finally:
            gpu.state.blend_set(blend)

    def draw_angle(self, cad_ui, cad_feedback, fill, project, corner, scale):
        found = cad_feedback.corner_arc(project, corner, scale)
        if found is None:
            return
        middle, points = found
        strokes = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
        cad_ui.draw_dock_lines(strokes, ((middle, points[0]), (middle, points[-1])), 0, 0, 1, (*primitive_handles.COLOR, .6))
        cad_ui.draw_dock_lines(strokes, (points,), 0, 0, 1, (*primitive_handles.COLOR, 1))
        text = value_text(next(value for label, value, _ in self.result["rows"] if label == "Angle"), "deg")
        width, height = cad_ui.readout_size([text], scale)
        top = points[len(points) // 2]
        away = (top - middle).normalized()
        place = top + away * (6 * scale + abs(away.x) * width / 2 + abs(away.y) * height / 2)
        cad_feedback.draw_turned_readout(fill, (text, "live"), place, 0.0, scale)


def draw_dimension(cad_ui, cad_feedback, fill, line, start, end, scale):
    """One measured length in the view. A radius runs from the center to its arrowhead; a distance between centers
    stands aside on extension lines, as on a drawing."""
    color, rim = primitive_handles.COLOR, primitive_handles.RIM
    strokes = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    radius = line["kind"] == "radius"
    text = {"radius": "R ", "center": "Centers "}.get(line["kind"], "") + value_text(line["value"], "")
    span = end - start
    width, height = cad_ui.readout_size([text], scale)
    if span.length < 2:
        cad_feedback.draw_turned_readout(fill, (text, "live"), end + Vector((0, height / 2 + 9 * scale)), 0.0, scale)
        return
    turn = atan2(span.y, span.x)
    turn += pi if turn <= -pi / 2 + 1e-4 else -pi if turn > pi / 2 + 1e-4 else 0
    across, way = Vector((-sin(turn), cos(turn))), span.normalized()

    def stroke(a, b, thickness, shade):
        viewport.draw_polyline(strokes, batch_for_shader(strokes, "LINES", {"pos": [tuple(a), tuple(b)]}), shade, thickness * scale)

    if line["kind"] in {"center", "perpendicular"}:
        for point in (start, end):
            stroke(point, point + across * (GAP + 6) * scale, 1, (*color, .6))
        start, end = (point + across * GAP * scale for point in (start, end))
    size = primitive_handles.HEAD * scale * (.8 if span.length > 60 * scale else .5)
    heads = [(end, way)] if radius else [(start, -way), (end, way)]
    inset = way * size * .6
    a, b = start if radius else start + inset, end - inset
    stroke(a, b, 4, (*rim, .55))
    stroke(a, b, 2, (*color, 1))
    if radius:
        cad_feedback.solid_pixels(fill, cad_feedback.ring_vertices(start, 3.5 * scale, 0), (*color, 1))
    for tip, direction in heads:
        side, back = Vector((-direction.y, direction.x)) * size * .4, tip - direction * size
        for (first, second) in ((tip, back + side), (back + side, back - side), (back - side, tip)):
            stroke(first, second, 3, (*rim, 1))
        cad_feedback.solid_pixels(fill, [tuple(tip), tuple(back + side), tuple(back - side)], (*color, 1))
    cad_feedback.draw_turned_readout(fill, (text, "live"), (start + end) / 2 + across * (height / 2 + 7 * scale), turn, scale)


def register():
    global _keymap
    bpy.utils.register_class(CADWORKBENCH_OT_measure)
    keyconfig = None if bpy.app.background else bpy.context.window_manager.keyconfigs.addon
    if keyconfig is not None:
        keymap = keyconfig.keymaps.new(name="Object Mode")
        item = keymap.keymap_items.new(CADWORKBENCH_OT_measure.bl_idname, "M", "PRESS", shift=True, head=True)
        item.properties.shortcut = True
        _keymap = keymap, item


def unregister():
    global _keymap
    for callback in _handlers:
        bpy.types.SpaceView3D.draw_handler_remove(callback, "WINDOW")
    _handlers.clear()
    if _keymap is not None:
        keymap, item = _keymap
        try:
            keymap.keymap_items.remove(item)
        except (ReferenceError, RuntimeError):
            pass
        _keymap = None
    bpy.utils.unregister_class(CADWORKBENCH_OT_measure)
