# SPDX-License-Identifier: GPL-3.0-or-later
"""Viewport panel and double-arrow manipulator for live distance previews (Offset Curve, Thicken).

The operator supplies `panel_title` and `panel_rows()`; the controls edit its `distance`.
Enter or right-click confirms, Esc cancels.
"""

from math import isfinite

import blf
import bpy
import gpu
from bpy_extras.view3d_utils import location_3d_to_region_2d
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from . import cad_move, cad_ui, millimeters_per_unit, operation_preview, snapping, step_frame


_draw_handles = set()
FIELD_DRAG_THRESHOLD = 3     # pixels before a press on the Distance field turns into a drag
FIELD_DRAG_STEP = 0.05       # millimetres per pixel when dragging the Distance field (Shift: 10x finer)
# Number fields an operator can show: name -> (unit, step per pixel, minimum, maximum, integer).
# Operators override this with a `panel_numbers` attribute.
SIZE_DRAG_PIXELS = 800       # with `size_scaled_drag`: pixels of field drag for the model's whole size
DEFAULT_NUMBERS = {"distance": ("mm", FIELD_DRAG_STEP, None, None, False)}


class OffsetControls:
    @property
    def scale(self):
        """UI scale times Settings > Panel Scale, read live so a change shows at once."""
        context = bpy.context
        return max(1.0, context.preferences.system.ui_scale) * getattr(context.scene, "cad_workbench_panel_scale", 1.0)

    def __init__(self, context, operator, source, target):
        self.operator = operator
        self.area, self.region, self.workspace, self.scene = context.area, context.region, context.workspace, context.scene
        self.matrix = step_frame(target) if target is not None else source.matrix_world.copy()
        self.units = millimeters_per_unit(context.scene)
        self.handle = self.drag = self.pressed = self.field_drag = None
        self.field_cursor = None
        self.editing = None  # name of the number field being typed into
        self.typed = ""
        operator.preview = operation_preview.OperationPreview(context, matrix=self.matrix)
        operator.check(context)
        self.callback = bpy.types.SpaceView3D.draw_handler_add(self.draw, (), "WINDOW", "POST_PIXEL")
        _draw_handles.add(self.callback)
        cad_ui.set_active_tool(context, operator.panel_title)
        self.area.tag_redraw()

    def numbers(self):
        numbers = getattr(self.operator, "panel_numbers", DEFAULT_NUMBERS)
        if getattr(self.operator, "size_scaled_drag", False) and "distance" in numbers:
            result = self.operator.preview.result
            if result and result.get("model_size"):
                self.model_size = result["model_size"]
            if size := getattr(self, "model_size", None):
                # About 800 pixels of drag across the whole body, never slower than the fixed step.
                unit, step, *limits = numbers["distance"]
                numbers = {**numbers, "distance": (unit, max(step, size / SIZE_DRAG_PIXELS), *limits)}
        return numbers

    def set_number(self, context, field, value):
        _, _, low, high, integer = self.numbers()[field]
        if integer:
            value = int(round(value))
        if low is not None:
            value = max(low, value)
        if high is not None:
            value = min(high, value)
        self.change(context, field, value)

    def layout(self, context):
        tool = self.operator
        rows = tool.panel_rows()
        rows.append([("OK", "confirm", "", 1), ("Cancel", "cancel", "", 1)])
        toolbar = next((item for item in self.area.regions if item.type == "TOOLS"), None)
        offset = toolbar.x + toolbar.width - self.region.x if toolbar and context.space_data.show_region_toolbar else 0
        s = self.scale
        left, bottom = max(0, offset) + 12 * s, 83 * s
        width, height = 290 * s, (34 + len(rows) * 32) * s
        widgets = []
        for row_index, row in enumerate(rows):
            x, y = left + 8 * s, bottom + height - (58 + row_index * 32) * s
            available = width - (16 + 4 * (len(row) - 1)) * s
            for caption, kind, value, weight in row:
                length = available * weight / sum(item[3] for item in row)
                widgets.append((caption, kind, value, (x, y, length, 27 * s)))
                x += length + 4 * s
        return (left, bottom, width, height), widgets

    def projected_handle(self, context):
        result = self.operator.preview.result
        if result and "offset_handle" in result:
            self.handle = result["offset_handle"]   # None: this result has no handle (custom Pipe profile)
        if self.handle is None:
            return None
        local_axis = Vector(self.handle["direction"])
        local = Vector(self.handle["point"])
        if "value" in self.handle and not getattr(self.operator, "clamp", False):
            # Sit on the value being dragged now, not on the last preview's (like Plasticity's handles).
            local += local_axis.normalized() * (self.operator.distance - self.handle["value"])
        point = self.matrix @ (local / self.units)
        axis = (self.matrix.to_3x3() @ local_axis).normalized()
        view = context.region_data
        pixel = location_3d_to_region_2d(self.region, view, point)
        if pixel is None:
            return None
        vector, step = cad_move.body_axis_projection(self.region, view, point, axis)
        amount = vector.length if vector is not None else 0.0
        direction = vector.normalized() if amount >= .15 else Vector((0, 1))
        return pixel, direction, step * self.units / max(.35, amount)

    def draw(self):
        context = bpy.context
        if context.area != self.area or context.region != self.region:
            return
        tool, s = self.operator, self.scale
        fill = gpu.shader.from_builtin("UNIFORM_COLOR")
        previous_blend = gpu.state.blend_get()
        gpu.state.blend_set("ALPHA")
        try:
            if (handle := self.projected_handle(context)) is not None:
                pixel, direction, _ = handle
                color = (1, .64, .26, 1) if self.drag else (.98, .82, .41, 1)
                draw_double_arrow(fill, pixel, direction, s, color)
            box, widgets = self.layout(context)
            x, y, width, height = box
            from .viewport_dialog import panel_opacity

            opacity = panel_opacity(context)
            cad_ui.rounded_rect(fill, *box, 8 * s, cad_ui.ui_color("border", opacity))
            cad_ui.rounded_rect(fill, x + s, y + s, width - 2 * s, height - 2 * s, 7 * s, cad_ui.ui_color("background", opacity))
            self.text(tool.panel_title, x + 10 * s, y + height - 19 * s)
            numbers = self.numbers()
            for label, kind, value, (a, b, w, h) in widgets:
                number_field = kind in numbers and value == ""
                selected = (self.editing == kind) if number_field else getattr(tool, kind, None) == value
                color = cad_ui.ui_color("active", opacity + .12) if selected else cad_ui.ui_color("button", opacity + .12)
                cad_ui.rounded_rect(fill, a, b, w, h, 5 * s, color)
                if number_field:
                    editing = self.editing == kind
                    number = (self.typed + "|") if editing else f"{getattr(tool, kind):.5g}"
                    if not editing:
                        # Arrows hint that the field can be dragged left/right to change the value.
                        from .viewport_dialog import arrow_side

                        dragging = self.field_drag is not None and self.field_drag.target == kind
                        arrow = (1, .82, .41, 1) if dragging else (.62, .74, .90, 1)
                        mouse = getattr(self, "mouse", None)
                        lit = (arrow_side(mouse.x, (a, b, w, h), s) if mouse is not None and self.field_drag is None
                               and cad_ui.inside_box(mouse, (a, b, w, h)) else 0)
                        draw_field_arrows(fill, a, b, w, h, s, arrow, lit)
                    unit = numbers[kind][0]
                    self.text(f"{label} ({unit})" if unit else label, a + 17 * s, b + 9 * s)
                    self.text(number, a + w - 17 * s - blf.dimensions(0, number)[0], b + 9 * s)
                else:
                    blf.size(0, 11 * s)
                    self.text(label, a + (w - blf.dimensions(0, label)[0]) / 2, b + 9 * s)
            result = tool.preview.result if not tool.preview.error else None
            if error := tool.preview.error or (result or {}).get("warning", ""):
                note = (1, .78, .44, 1) if tool.preview.error else (.80, .86, .95, 1)
                blf.size(0, 11 * s)
                line, lines = "", []
                for word in error.split():
                    next_line = f"{line} {word}".strip()
                    if line and blf.dimensions(0, next_line)[0] > width - 18 * s:
                        lines.append(line)
                        line = word
                    else:
                        line = next_line
                lines.append(line)
                for index, text in enumerate(lines[:3], 1):
                    self.text(text, x + 8 * s, y + height + (len(lines[:3]) - index + .5) * 15 * s,
                              color=note)
        finally:
            gpu.state.blend_set(previous_blend)

    def text(self, value, x, y, *, color=None):
        blf.size(0, 11 * self.scale)
        blf.color(0, *(color or cad_ui.ui_color("text")))
        blf.position(0, x, y, 0)
        blf.draw(0, value)
        gpu.state.blend_set("ALPHA")

    def update_field_cursor(self, context, mouse):
        """Show a left-right cursor over the Distance field so dragging it is discoverable."""
        from .viewport_dialog import arrow_side

        self.mouse = mouse
        _, widgets = self.layout(context)
        numbers = self.numbers()
        box = next((bounds for _, kind, value, bounds in widgets if not self.editing and kind in numbers
                    and value == "" and cad_ui.inside_box(mouse, bounds)), None)
        wanted = field_cursor(self.field_drag, box is not None, box is not None and arrow_side(mouse.x, box, self.scale))
        self.field_cursor = apply_cursor(context.window, self.field_cursor, wanted)

    def close(self, context):
        if self.field_cursor:
            self.field_cursor = None
            context.window.cursor_modal_restore()
        if self.callback in _draw_handles:
            bpy.types.SpaceView3D.draw_handler_remove(self.callback, "WINDOW")
            _draw_handles.remove(self.callback)
        if context.area == self.area:
            cad_ui.set_active_tool(context)

    def change(self, context, field, value):
        setattr(self.operator, field, value)
        self.operator.check(context)
        if field == "distance" and not getattr(self.operator, "clamp", False):
            # Slide the last lines to the new distance now; the engine's exact lines replace them shortly.
            self.operator.preview.slide(value)
        self.area.tag_redraw()

    def confirm(self, context):
        if getattr(self.operator, "kind", "") == "OFFSET_CURVE" and abs(self.operator.distance) < .001:
            self.operator.cancel(context)   # nothing to offset: OK at zero closes the tool
            return {"CANCELLED"}
        if self.operator.preview.error:
            return {"RUNNING_MODAL"}
        self.close(context)
        return self.operator.execute(context)

    def modal(self, context, event):
        pressed = event.value == "PRESS"
        if (context.area != self.area or context.workspace != self.workspace or context.scene != self.scene
                or (pressed and event.type == "ESC")):
            self.operator.cancel(context)
            return {"CANCELLED"}
        if pressed and event.type == "RIGHTMOUSE" and context.region == self.region:
            # Right-click finishes the tool like drawing curves does; an invalid preview stays open.
            self.editing = None
            return self.confirm(context)
        if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE"}:
            return {"PASS_THROUGH"}
        if context.region != self.region or context.region_data is None:
            return {"RUNNING_MODAL"}
        if pressed and event.type in {"RET", "NUMPAD_ENTER"}:
            if not self.editing:
                return self.confirm(context)
            self.editing = None
        elif pressed and self.editing and (event.type == "BACK_SPACE" or (event.unicode and event.unicode in "-0123456789.,")):
            self.typed = self.typed[:-1] if event.type == "BACK_SPACE" else self.typed + event.unicode.replace(",", ".")
            try:
                value = float(self.typed)
            except ValueError:
                value = None
            if value is not None and isfinite(value):
                self.set_number(context, self.editing, value)
        elif event.type == "LEFTMOUSE":
            mouse = cad_move.pointer_position(context, event)
            panel, widgets = self.layout(context)
            box = next((bounds for _, _, _, bounds in widgets if cad_ui.inside_box(mouse, bounds)), None)
            hit = next(((kind, value) for _, kind, value, bounds in widgets if cad_ui.inside_box(mouse, bounds)), None)
            if pressed:
                self.pressed = hit
                if hit is not None and hit[0] in self.numbers() and hit[1] == "":
                    self.field_drag = FieldDrag(hit[0], event, getattr(self.operator, hit[0]))
                if not cad_ui.inside_box(mouse, panel) and (handle := self.projected_handle(context)) is not None:
                    pixel, direction, ratio = handle
                    if (mouse - pixel).length <= 20 * self.scale:
                        self.editing = None
                        self.drag = mouse, direction, ratio, self.operator.distance
            elif event.value == "RELEASE":
                if self.drag is not None and hasattr(self.operator, "snap_distance"):
                    snapping.show_axis_cue(context)
                self.drag = None
                field_drag, self.field_drag = self.field_drag, None
                control, self.pressed = self.pressed, None
                if field_drag is not None:
                    field_drag.finish(context)
                    self.update_field_cursor(context, mouse)
                if field_drag is not None and field_drag.moved:
                    # The press was a drag on the Distance field, not a click to type a value.
                    self.area.tag_redraw()
                    return {"RUNNING_MODAL"}
                if control is not None and control == hit:
                    field, value = control
                    if field == "confirm":
                        return self.confirm(context)
                    if field == "cancel":
                        self.operator.cancel(context)
                        return {"CANCELLED"}
                    from .viewport_dialog import arrow_side

                    if field in self.numbers() and value == "" and (side := arrow_side(mouse.x, box, self.scale)):
                        # ◀ ▶ step the value by one (a tenth with Shift).
                        self.editing = None
                        step = 1 if self.numbers()[field][4] or not event.shift else .1
                        self.set_number(context, field, round(getattr(self.operator, field) + side * step, 3))
                        self.area.tag_redraw()
                        return {"RUNNING_MODAL"}
                    self.editing = field if field in self.numbers() and value == "" else None
                    self.typed = ""
                    if not self.editing:
                        # A True value marks an on/off toggle (Pipe Clamp).
                        self.change(context, field, (not getattr(self.operator, field)) if value is True else value)
        if event.type == "MOUSEMOVE":
            self.update_field_cursor(context, cad_move.pointer_position(context, event))
        if event.type == "MOUSEMOVE" and self.field_drag is not None:
            drag = self.field_drag
            if drag.update(context, event, FIELD_DRAG_THRESHOLD * self.scale):
                self.editing = None
                step = self.numbers()[drag.target][1]
                self.set_number(context, drag.target, round(drag.original + drag.pixels / self.scale * step, 3))
                self.update_field_cursor(context, cad_move.pointer_position(context, event))
        elif event.type == "MOUSEMOVE" and self.drag is not None:
            start, direction, ratio, distance = self.drag
            fine = snapping.fine_event(self, event, self.drag)
            delta = (cad_move.pointer_position(context, fine) - start).dot(direction)
            value = distance + delta * ratio
            if (snap := getattr(self.operator, "snap_distance", None)) is not None:
                value = snap(context, event, value, ratio)   # Mirror: the plane sticks to vertices and faces
            self.change(context, "distance", value)
        self.area.tag_redraw()
        return {"RUNNING_MODAL"}


def draw_field_arrows(shader, x, y, width, height, scale, color, lit=0):
    """Small left and right triangles at the ends of a draggable number field; `lit` (-1 or 1) marks the arrow
    under the pointer, which steps the value when clicked."""
    middle, size, inset = y + height / 2, 4.5 * scale, 6 * scale
    left, right = x + inset, x + width - inset
    zone = 20 * scale
    for side, points in ((-1, [(left, middle), (left + size * 1.4, middle + size), (left + size * 1.4, middle - size)]),
                         (1, [(right, middle), (right - size * 1.4, middle - size), (right - size * 1.4, middle + size)])):
        if side == lit:
            cad_ui.rounded_rect(shader, x if side < 0 else x + width - zone, y, zone, height, 5 * scale,
                                (1, 1, 1, .10))
        shader.bind()
        shader.uniform_float("color", (1, 1, 1, 1) if side == lit else color)
        batch_for_shader(shader, "TRIS", {"pos": points}).draw(shader)


def field_cursor(drag, over_field, arrow):
    """Pointer shape for number fields: hidden while a drag runs, a left-right arrow over the draggable middle,
    the normal pointer over the step arrows, and None (Blender's own) elsewhere."""
    if drag is not None:
        return "NONE" if drag.moved else "SCROLL_X"
    if over_field:
        return "DEFAULT" if arrow else "SCROLL_X"
    return None


def apply_cursor(window, current, wanted):
    if wanted != current:
        if wanted is None:
            window.cursor_modal_restore()
        else:
            window.cursor_modal_set(wanted)
    return wanted


class FieldDrag:
    """A drag on a number field, as in Blender: the pointer hides, wraps at the edge of the viewport so the drag
    never runs out of room, and comes back to where the drag began. Shift slows each step to a tenth."""

    EDGE = 40

    def __init__(self, target, event, original):
        self.target, self.original = target, original
        self.press = event.mouse_x, event.mouse_y
        self.last = event.mouse_x
        self.pixels = 0.0
        self.travel = 0
        self.moved = False

    def update(self, context, event, threshold):
        step = event.mouse_x - self.last
        self.last = event.mouse_x
        self.travel += step
        self.pixels += step * (.1 if event.shift else 1)
        if not self.moved and abs(self.travel) >= threshold:
            self.moved = True
        region = context.region
        if self.moved and region is not None and not (
                region.x + self.EDGE < event.mouse_x < region.x + region.width - self.EDGE):
            center = region.x + region.width // 2
            context.window.cursor_warp(center, event.mouse_y)
            self.last = center
        return self.moved

    def finish(self, context):
        if self.moved:
            context.window.cursor_warp(*self.press)


def draw_double_arrow(shader, center, direction, scale, color):
    """Small arrow with heads at both ends: drag either way along the offset axis."""
    side = Vector((-direction.y, direction.x))
    half, head, width = 15 * scale, 7 * scale, 4.5 * scale
    stem = 1.2 * scale
    points = []
    start, end = center - direction * (half - head), center + direction * (half - head)
    for a, b, c in ((start + side * stem, end + side * stem, end - side * stem),
                    (start + side * stem, end - side * stem, start - side * stem)):
        points += [a, b, c]
    for sign in (1, -1):
        tip = center + direction * half * sign
        base = center + direction * (half - head) * sign
        points += [tip, base + side * width, base - side * width]
    shader.bind()
    shader.uniform_float("color", color)
    batch_for_shader(shader, "TRIS", {"pos": [tuple(point) for point in points]}).draw(shader)
    cad_ui.rounded_rect(shader, center.x - 3 * scale, center.y - 3 * scale, 6 * scale, 6 * scale, 3 * scale, color)


def clear():
    for callback in _draw_handles:
        bpy.types.SpaceView3D.draw_handler_remove(callback, "WINDOW")
    _draw_handles.clear()
