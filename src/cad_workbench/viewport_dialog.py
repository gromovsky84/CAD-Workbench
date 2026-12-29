# SPDX-License-Identifier: GPL-3.0-or-later
"""Operator settings as a panel inside the 3D view instead of a Blender popup dialog.

Blender's `invoke_props_dialog` closes on any click outside it, so a right-click on empty space
cancels instead of accepting. This panel shows the same settings (read from the operator's own
`draw()`), and OK, Enter or a right-click in the viewport accept; Cancel or Esc cancel.

Use it in `invoke`:

    if (started := viewport_dialog.start(self, context, "Fillet Edge")) is not None:
        return started
    return context.window_manager.invoke_props_dialog(self)

and forward events from the operator's `modal` (or inherit `ViewportDialog`, which provides one).
"""

from math import degrees, isfinite, radians
import traceback
from types import FunctionType, MethodType

import blf
import bpy
import gpu

_draw_handles = set()
# Open (non-passive) panels. A panel opened while another is still waiting for OK in the same view
# (primitives drawn one after another) takes the next free slot to the right instead of covering it.
_open_panels = []


def draw_object_outline(context, obj, scale):
    """Outline an input (a Loft section curve) while the pointer is over its row in the panel."""
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    from . import cad_ui, viewport

    if obj is None:
        return
    try:
        model = viewport.geometry(context, obj)
    except ReferenceError:
        return
    if model is None:
        return
    lines = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    strokes = []
    for edge in model.edges:
        pixels = [location_3d_to_region_2d(context.region, context.region_data, obj.matrix_world @ p) for p in edge]
        if len(pixels) >= 2 and all(p is not None for p in pixels):
            strokes.append(pixels)
    if strokes:
        from gpu_extras.batch import batch_for_shader

        points = [point for stroke in strokes for pair in zip(stroke, stroke[1:]) for point in pair]
        lines.bind()
        lines.uniform_float("color", cad_ui.ui_color("accent"))
        lines.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
        lines.uniform_float("lineWidth", 3.5 * scale)
        batch_for_shader(lines, "LINES", {"pos": [(p.x, p.y) for p in points]}).draw(lines)
DRAG_THRESHOLD = 3   # pixels before a press on a number field turns into a drag


class _Recorder:
    """Stands in for `UILayout` while the operator's draw() runs and records every `prop()`.

    Items drawn into the same `row()` share a group and become one panel row (a label there names the row)."""

    _next_group = 0

    def __init__(self, items, group=None):
        self._items, self._group = items, group

    def prop(self, data, name, text=None, expand=False, **_):
        if data is not None and find_rna(data, name) is not None:
            self._items.append((("PROP", data, name, text), self._group))

    def prop_enum(self, data, name, value, text=None, **_):
        self._items.append((("ENUM_VALUE", data, name, value, text), self._group))

    def label(self, text="", **_):
        if text:
            self._items.append((("LABEL", text), self._group))

    def action(self, text, method):
        # A button that calls `operator.<method>(context)`; its result (a set such as {"FINISHED"}) goes back to Blender.
        self._items.append((("ACTION", text, method), self._group))

    def note(self, text, role=""):
        # A framed line of information inside the panel (what the tool applies to, a size limit).
        if text:
            self._items.append((("NOTE", text, role), None))

    def progress(self, text="", factor=None, **_):
        # A bar that fills with `factor` (0 to 1) while something is computed; None: the text alone.
        self._items.append((("PROGRESS", text, factor), None))

    def operator(self, *_, **__):
        return _Ignored()

    def row(self, *_, **__):
        _Recorder._next_group += 1
        return _Recorder(self._items, _Recorder._next_group)

    def __getattr__(self, name):
        # column(), box(), split(), separator()... return a recorder into the same list, outside any row.
        return lambda *args, **kwargs: _Recorder(self._items)

    def __setattr__(self, name, value):
        if name in {"_items", "_group"}:
            super().__setattr__(name, value)


class _Ignored:
    def __setattr__(self, name, value):
        pass

    def __getattr__(self, name):
        return _Ignored()


class _DrawProxy:
    """`self` for a draw() call: forwards to the operator but hands out the recorder as `layout`."""

    def __init__(self, operator, layout):
        object.__setattr__(self, "_operator", operator)
        object.__setattr__(self, "layout", layout)

    def __getattr__(self, name):
        # Plain methods are rebound to the proxy so their `self.layout` is the recorder;
        # static and class methods keep their own binding.
        for owner in type(self._operator).__mro__:
            if name in owner.__dict__:
                value = owner.__dict__[name]
                if isinstance(value, FunctionType):
                    return MethodType(value, self)
                break
        return getattr(self._operator, name)

    def __setattr__(self, name, value):
        setattr(self._operator, name, value)

    @property
    def bl_rna(self):
        return self._operator.bl_rna

    @property
    def properties(self):
        return self._operator.properties


def recorded_items(operator, context, method="draw"):
    items = []
    draw = getattr(type(operator), method, None)
    if draw is None:
        return all_properties(operator)
    proxy = _DrawProxy(operator, _Recorder(items))
    try:
        draw(proxy, context)
    except Exception:  # noqa: BLE001 - never leave the panel empty because draw() needs real UILayout
        traceback.print_exc()
        return all_properties(operator)
    for index, (item, group) in enumerate(items):
        if item[0] in {"PROP", "ENUM_VALUE"} and item[1] is proxy:
            items[index] = (item[0], operator, *item[2:]), group
    return items


def all_properties(operator):
    return [(("PROP", operator, prop.identifier, None), None) for prop in operator.properties.bl_rna.properties
            if prop.identifier != "rna_type" and not prop.is_hidden
            and prop.type not in {"COLLECTION", "POINTER", "STRING"}]


def prop_cells(item):
    """Panel cells for one recorded prop or enum value, or [] when it cannot be shown."""
    if item[0] == "ACTION":
        return [("ACTION", None, item[2], item[1])]
    if item[0] == "ENUM_VALUE":
        _, data, name, value, text = item
        label = text or next((e.name for e in rna(data, name).enum_items if e.identifier == value), value)
        return [("ENUM_VALUE", (data, name), value, label)]
    _, data, name, text = item
    prop = rna(data, name)
    label = text if text else prop.name or name
    if prop.type == "ENUM":
        choices = [(e.identifier, e.name) for e in prop.enum_items]
        if prop.is_enum_flag or not choices:
            return []
        if len(choices) <= 4:
            return [("ENUM_VALUE", (data, name), key, title) for key, title in choices]
        return [("CYCLE", (data, name), [key for key, _ in choices], label)]
    if prop.type == "BOOLEAN" and not prop.is_array:
        return [("BOOL", (data, name), None, label)]
    if prop.type in {"FLOAT", "INT"} and not prop.is_array:
        return [("NUMBER", (data, name), None, label)]
    return []


def panel_opacity(context):
    """Background alpha of the viewport tool panels (Settings > Panel Opacity); text stays opaque."""
    return getattr(context.scene, "cad_workbench_panel_opacity", 1.0)


def arrow_side(x, bounds, scale):
    """-1 or 1 when `x` is on the left or right arrow of a number field, else 0."""
    left, _, width, _ = bounds
    zone = 20 * scale
    return -1 if x <= left + zone else 1 if x >= left + width - zone else 0


def find_rna(data, name):
    """RNA definition of a property; an operator keeps its own under `properties`."""
    for owner in (data, getattr(data, "properties", None)):
        rna_type = getattr(owner, "bl_rna", None)
        if rna_type is not None and name in rna_type.properties:
            return rna_type.properties[name]
    return None


def rna(data, name):
    return find_rna(data, name)


class DialogPanel:
    slot = 0   # place from the left among this view's open panels
    @property
    def scale(self):
        """UI scale times Settings > Panel Scale, read live so a change shows at once."""
        context = bpy.context
        return max(1.0, context.preferences.system.ui_scale) * getattr(context.scene, "cad_workbench_panel_scale", 1.0)

    def __init__(self, context, operator, title, *, passive=False, draw_method="draw", on_confirm=None):
        """`passive`: a settings panel shown beside a running tool (curve drawing). It handles only what happens
        on the panel and leaves every other event to the tool. It has OK and Cancel only with `on_confirm`, the
        tool's own finish: called with the context, it closes the panel itself or keeps it open on an error."""
        from . import cad_ui

        self.operator, self.title = operator, title
        self.passive, self.draw_method, self.on_confirm = passive, draw_method, on_confirm
        self.area, self.region = context.area, context.region
        self.workspace, self.scene = context.workspace, context.scene
        self.pressed = self.drag = self.editing = None
        self.typed = ""
        self.cursor = None
        self.callback = bpy.types.SpaceView3D.draw_handler_add(self.draw, (), "WINDOW", "POST_PIXEL")
        _draw_handles.add(self.callback)
        self.slot = 0
        if not passive:
            taken = {panel.slot for panel in _open_panels if panel.area == self.area}
            self.slot = next(slot for slot in range(len(taken) + 1) if slot not in taken)
            _open_panels.append(self)
            cad_ui.set_active_tool(context, title)
        self.area.tag_redraw()

    # ----- model -----
    def rows(self, context):
        units = []   # consecutive items of one row() group form one unit
        for item, group in recorded_items(self.operator, context, self.draw_method):
            if group is not None and units and units[-1][0] == group:
                units[-1][1].append(item)
            else:
                units.append((group, [item]))
        rows, caption = [], None
        for index, (group, items) in enumerate(units):
            if len(items) > 1:
                caption = self.flush_heading(rows, caption)
                cells = []
                for item in items:
                    cells.extend([("TEXT", None, None, item[1])] if item[0] == "LABEL" else prop_cells(item))
                data = next((cell[1][0] for cell in cells if cell[1] is not None), None)
                # A row's own label points at the row's data, so hovering it can highlight that input.
                cells = [("TEXT", (data, None), None, cell[3]) if cell[0] == "TEXT" else cell for cell in cells]
                if any(cell[0] != "TEXT" for cell in cells):
                    rows.append(cells)
                continue
            item = items[0]
            if item[0] in {"NOTE", "PROGRESS"}:
                caption = self.flush_heading(rows, caption)
                rows.append([(item[0], None, item[2], item[1])])
                continue
            if item[0] == "LABEL":
                # A label before another label is a section heading; before a field it names that field's row.
                self.flush_heading(rows, caption)
                caption = item[1]
                continue
            heading, caption = caption, None
            cells = prop_cells(item)
            if not cells:
                continue
            if (item[0] == "ENUM_VALUE" and rows and rows[-1][-1][0] == "ENUM_VALUE"
                    and rows[-1][-1][1] == cells[0][1] and not heading):
                rows[-1].extend(cells)
                continue
            if heading and (cells[0][0] in {"BOOL", "NUMBER"} or (item[0] == "PROP" and item[3] == "")):
                cells.insert(0, ("TEXT", None, None, heading))
            elif heading:
                rows.append([("HEADING", None, None, heading)])
            rows.append(cells)
        # Two short controls (booleans) share a row to keep the panel compact.
        packed = []
        for row in rows:
            if (packed and len(row) == 1 and len(packed[-1]) == 1 and row[0][0] == packed[-1][0][0] == "BOOL"):
                packed[-1].append(row[0])
            else:
                packed.append(row)
        return packed

    @staticmethod
    def flush_heading(rows, caption):
        if caption:
            rows.append([("HEADING", None, None, caption)])
        return None

    def layout(self, context):
        rows = self.rows(context)
        if not self.passive or self.on_confirm is not None:
            rows.append([("CONFIRM", None, None, getattr(self.operator, "confirm_text", "OK")), ("CANCEL", None, None, "Cancel")])
        toolbar = next((item for item in self.area.regions if item.type == "TOOLS"), None)
        offset = toolbar.x + toolbar.width - self.region.x if toolbar and context.space_data.show_region_toolbar else 0
        s = self.scale
        steps = [24 if row[0][0] == "HEADING" else 30 if row[0][0] in {"NOTE", "PROGRESS"} else 32 for row in rows]
        width, height = getattr(self.operator, "panel_width", 300) * s, (34 + sum(steps)) * s
        left, bottom = max(0, offset) + 12 * s, 83 * s
        if self.slot:
            # Beside the panels still open in this view; past the right edge, back over the last one that fits.
            room = max(1, int((self.region.width - left - 12 * s + 8 * s) // (width + 8 * s)))
            left += min(self.slot, room - 1) * (width + 8 * s)
        widgets = []
        top = bottom + height - 26 * s
        for row, step in zip(rows, steps):
            top -= step * s
            x, y = left + 8 * s, top
            # A number among many buttons (a Patch edge's tension) needs room for its value between the arrows.
            weights = [2 if widget[0] == "TEXT" or (widget[0] == "NUMBER" and len(row) > 3) else 1 for widget in row]
            unit = (width - (16 + 4 * (len(row) - 1)) * s) / sum(weights)
            for widget, weight in zip(row, weights):
                widgets.append((*widget, (x, y, unit * weight, {"HEADING": 20, "NOTE": 24, "PROGRESS": 24}.get(widget[0], 27) * s)))
                x += unit * weight + 4 * s
        return (left, bottom, width, height), widgets

    def error(self):
        for name in ("preview", "dialog_preview"):
            preview = getattr(self.operator, name, None)
            if preview is not None and getattr(preview, "error", ""):
                return preview.error
        return getattr(self.operator, "dialog_error", "") or ""

    @staticmethod
    def display_value(data, name):
        prop, value = rna(data, name), getattr(data, name)
        if prop.type == "FLOAT" and prop.subtype == "ANGLE":
            return degrees(value), "°"
        return value, ""

    def set_value(self, context, data, name, value):
        prop = rna(data, name)
        if prop.type == "FLOAT" and prop.subtype == "ANGLE":
            value = radians(value)
        if prop.type == "INT":
            value = int(round(value))
        value = min(max(value, prop.hard_min), prop.hard_max)
        if getattr(data, name) != value:
            setattr(data, name, value)
            self.changed(context)

    def changed(self, context):
        check = getattr(self.operator, "check", None)
        if check is not None:
            check(context)
        self.area.tag_redraw()

    # ----- viewport badges -----
    def badges(self, context):
        """Clickable value badges the operator places in the viewport (e.g. G0/G1/G2 on Patch and Loft edges):
        (box, label, target, values, effective, tension, text) in region pixels. The operator's
        viewport_badges(context) gives (world point, label, (data, property), values[, effective value
        [, (data, tension property)]]). A badge with a tension shows it beside a G1/G2 label, and a sideways
        drag on the badge sets it. Without values the badge is a number field of its own, the label its name: a
        sideways drag changes it, a click types it. With the operator's `badges_apart`, a badge that would cover an earlier one is
        left out until the view is closer."""
        from bpy_extras.view3d_utils import location_3d_to_region_2d

        source = getattr(self.operator, "viewport_badges", None)
        if source is None or context.region_data is None:
            return []
        s, apart = self.scale, getattr(self.operator, "badges_apart", False)
        blf.size(0, 10 * s)
        placed = []
        try:
            items = source(context)
        except Exception:
            traceback.print_exc()
            return []
        for point, label, target, values, *extra in items:
            pixel = location_3d_to_region_2d(context.region, context.region_data, point)
            if pixel is None:
                continue
            effective = extra[0] if extra else None
            tension = extra[1] if len(extra) > 1 and label != "G0" else None
            text = f"{label}  {getattr(*tension):.2f}" if tension is not None else label
            if values is None:
                text = f"{label}  " + (self.typed + "|" if self.editing == tension else f"{getattr(*tension):.5g}")
            width = blf.dimensions(0, text)[0] + 12 * s
            height = 17 * s
            x, y = pixel.x - width / 2, pixel.y + 7 * s
            if apart and any(x < left + wide and left < x + width and y < low + high and low < y + height
                             for (left, low, wide, high), *_ in placed):
                continue
            placed.append(((x, y, width, height), label, target, values, effective, tension, text))
        return placed

    def badge_at(self, context, mouse):
        from . import cad_ui

        return next((index for index, badge in enumerate(self.badges(context))
                     if cad_ui.inside_box(mouse, badge[0])), None)

    def draw_badges(self, context, fill):
        from . import cad_ui

        s = self.scale
        mouse = getattr(self, "mouse", None)
        dragged = self.drag.target if self.drag is not None else None
        for box, _, _, values, _, tension, label in self.badges(context):
            lit = (mouse is not None and cad_ui.inside_box(mouse, box)) or (
                tension is not None and tension in (dragged, self.editing))
            x, y, w, h = box
            if values is None:   # a dot on the place the number belongs to
                cad_ui.rounded_rect(fill, x + w / 2 - 4 * s, y - 11 * s, 8 * s, 8 * s, 4 * s, cad_ui.ui_color("border"))
                cad_ui.rounded_rect(fill, x + w / 2 - 3 * s, y - 10 * s, 6 * s, 6 * s, 3 * s, cad_ui.ui_color("accent"))
            cad_ui.rounded_rect(fill, x - s, y - s, w + 2 * s, h + 2 * s, 6 * s, cad_ui.ui_color("border"))
            cad_ui.rounded_rect(fill, x, y, w, h, 5 * s, cad_ui.ui_color("active") if lit else cad_ui.ui_color("background"))
            blf.size(0, 10 * s)
            self.text(label, x + (w - blf.dimensions(0, label)[0]) / 2, y + 5 * s, color=cad_ui.ui_color("accent") if not lit
                      else (1, 1, 1, 1), size=10)

    def cycle_badge(self, context, index, backwards=False, mouse=None):
        badges = self.badges(context)
        if index is None or index >= len(badges):
            return
        box, _, target, values, effective, *_ = badges[index]
        if values is None:
            self.commit_typed(context)
            self.editing, self.typed = target, ""
            self.area.tag_redraw()
            return
        current = getattr(*target)
        if all(isinstance(value, int) for value in values):
            # A number badge ("−  U 3  +") is a stepper: its left half steps down, its right half up.
            if mouse is not None:
                backwards = mouse.x < box[0] + box[2] / 2
            position = values.index(current) if current in values else 0
            position = min(max(position + (-1 if backwards else 1), 0), len(values) - 1)
            if values[position] != current:
                setattr(*target, values[position])
                self.changed(context)
            return
        if current not in values and effective:
            current = effective
        step = -1 if backwards else 1
        setattr(*target, values[(values.index(current) + step) % len(values)] if current in values else values[0])
        self.changed(context)

    # ----- drawing -----
    def draw(self):
        context = bpy.context
        if context.area != self.area or context.region != self.region:
            return
        from . import cad_ui
        from .offset_interaction import draw_field_arrows

        s = self.scale
        fill = gpu.shader.from_builtin("UNIFORM_COLOR")
        previous_blend = gpu.state.blend_get()
        gpu.state.blend_set("ALPHA")
        try:
            box, widgets = self.layout(context)
            x, y, width, height = box
            hover_data = self.hovered_data(widgets)
            hover_row = {id(widget) for widget in self.hovered_row(widgets)}
            if hover_data is not None and (highlight := getattr(self.operator, "panel_highlight", None)):
                draw_object_outline(context, highlight(hover_data), s)
            self.draw_badges(context, fill)
            opacity = panel_opacity(context)
            cad_ui.rounded_rect(fill, *box, 8 * s, cad_ui.ui_color("border", opacity))
            cad_ui.rounded_rect(fill, x + s, y + s, width - 2 * s, height - 2 * s, 7 * s, cad_ui.ui_color("background", opacity))
            self.text(self.title, x + 10 * s, y + height - 19 * s)
            for widget in widgets:
                kind, target, value, label, (a, b, w, h) = widget
                selected = False
                if kind == "ENUM_VALUE":
                    selected = getattr(*target) == value
                elif kind == "BOOL":
                    selected = bool(getattr(*target))
                elif kind == "NUMBER":
                    selected = self.editing == target
                if kind == "HEADING":
                    blf.size(0, 10 * s)
                    self.text(label.upper(), a + 2 * s, b + 6 * s, color=cad_ui.ui_color("accent"), limit=w - 4 * s, size=10)
                    title_width = min(w, blf.dimensions(0, label.upper())[0] + 8 * s)
                    cad_ui.rounded_rect(fill, a + title_width, b + 9 * s, w - title_width, max(1.0, s), 0,
                                        (*cad_ui.ui_color("accent")[:3], .35))
                    continue
                if kind == "NOTE":
                    # A thin accent frame around a line of information: part of the panel, not a heading.
                    cad_ui.rounded_rect(fill, a, b, w, h, 5 * s, (*cad_ui.ui_color("accent")[:3], .55))
                    cad_ui.rounded_rect(fill, a + s, b + s, w - 2 * s, h - 2 * s, 4 * s, cad_ui.ui_color("background", opacity))
                    blf.size(0, 11 * s)
                    if value:
                        # A role (Base, Cutter) on the left in the accent colour, the body's name after it.
                        blf.size(0, 10 * s)
                        role = value.upper()
                        role_width = blf.dimensions(0, role)[0]
                        self.text(role, a + 8 * s, b + 8 * s, color=cad_ui.ui_color("accent"), limit=w * .4, size=10)
                        start = a + min(w * .4, role_width) + 18 * s
                        self.text(label, start, b + 8 * s, color=cad_ui.ui_color("text", .9), limit=a + w - 8 * s - start)
                        continue
                    self.text(label, a + max(8 * s, (w - blf.dimensions(0, label)[0]) / 2), b + 8 * s,
                              color=cad_ui.ui_color("text", .9), limit=w - 16 * s)
                    continue
                if kind == "PROGRESS":
                    cad_ui.rounded_rect(fill, a, b, w, h, 5 * s, cad_ui.ui_color("button", opacity + .12))
                    if value:
                        cad_ui.rounded_rect(fill, a, b, max(10 * s, w * min(value, 1)), h, 5 * s,
                                            cad_ui.ui_color("active", opacity + .12))
                    blf.size(0, 11 * s)
                    self.text(label, a + max(8 * s, (w - blf.dimensions(0, label)[0]) / 2), b + 8 * s, limit=w - 16 * s)
                    continue
                if kind == "TEXT":
                    # Only the label of the row under the pointer lights up.
                    lit = id(widget) in hover_row
                    if lit:
                        cad_ui.rounded_rect(fill, a, b, w, h, 5 * s, (*cad_ui.ui_color("accent")[:3], .16))
                    self.text(label, a + 6 * s, b + 9 * s, color=cad_ui.ui_color("accent") if lit else cad_ui.ui_color("text", .9),
                              limit=w - 10 * s)
                    continue
                cad_ui.rounded_rect(fill, a, b, w, h, 5 * s, cad_ui.ui_color("active", opacity + .12) if selected else cad_ui.ui_color("button", opacity + .12))
                if kind == "NUMBER":
                    number, unit = self.display_value(*target)
                    shown = self.typed + "|" if self.editing == target else (
                        f"{number:{getattr(self.operator, 'number_format', '.5g')}}{unit}" if isinstance(number, float) else f"{number}")
                    if self.editing != target:
                        dragging = self.drag is not None and self.drag.target == target
                        mouse = getattr(self, "mouse", None)
                        lit = (arrow_side(mouse.x, (a, b, w, h), s) if mouse is not None and self.drag is None
                               and cad_ui.inside_box(mouse, (a, b, w, h)) else 0)
                        draw_field_arrows(fill, a, b, w, h, s, (1, .82, .41, 1) if dragging else (.62, .74, .90, 1), lit)
                    self.text(label, a + 17 * s, b + 9 * s, limit=w - 34 * s - blf.dimensions(0, shown)[0])
                    self.text(shown, a + w - 17 * s - blf.dimensions(0, shown)[0], b + 9 * s)
                else:
                    if kind == "CYCLE":
                        current = getattr(*target)
                        names = {e.identifier: e.name for e in rna(*target).enum_items}
                        label = f"{label}: {names.get(current, current)}"
                    elif kind == "BOOL":
                        label = ("✓ " if selected else "") + label
                    blf.size(0, 11 * s)
                    color = cad_ui.ui_color("text") if selected or kind != "BOOL" else cad_ui.ui_color("text", .8)
                    self.text(label, a + max(4 * s, (w - blf.dimensions(0, label)[0]) / 2), b + 9 * s,
                              limit=w - 8 * s, color=color)
            if error := self.error():
                blf.size(0, 11 * s)
                line, lines = "", []
                for word in error.split():
                    candidate = f"{line} {word}".strip()
                    if line and blf.dimensions(0, candidate)[0] > width - 18 * s:
                        lines.append(line)
                        line = word
                    else:
                        line = candidate
                lines.append(line)
                for index, text in enumerate(lines[:3], 1):
                    self.text(text, x + 8 * s, y + height + (len(lines[:3]) - index + .5) * 15 * s, color=(1, .78, .44, 1))
        finally:
            gpu.state.blend_set(previous_blend)

    def lit_part(self, context):
        """What the pointer lights up on the panel. `quiet_hover` operators redraw the view only when this changes:
        in a heavy scene a redraw for every pointer move beside the panel is felt."""
        from . import cad_ui

        mouse = getattr(self, "mouse", None)
        if mouse is None:
            return None
        return cad_ui.inside_box(mouse, self.layout(context)[0]), self.badge_at(context, mouse)

    def hovered_row(self, widgets):
        """The widgets of the panel row under the pointer (one row, or none)."""
        from . import cad_ui

        mouse = getattr(self, "mouse", None)
        if mouse is None:
            return []
        rows = {}
        for widget in widgets:
            rows.setdefault(widget[4][1], []).append(widget)
        for row in rows.values():
            a, b = row[0][4][0], row[0][4][1]
            right = row[-1][4][0] + row[-1][4][2]
            if cad_ui.inside_box(mouse, (a, b, right - a, row[0][4][3])):
                return row
        return []

    def hovered_data(self, widgets):
        for row in (self.hovered_row(widgets),):
            if row:
                # Only rows of a list item (a Loft section, a Patch edge) outline their input in the viewport;
                # the operator's own settings rows (Start Edge, Edges...) have nothing to point at.
                return next((w[1][0] for w in row if w[0] == "TEXT" and w[1] is not None
                             and isinstance(w[1][0], bpy.types.PropertyGroup)), None)
        return None

    def text(self, value, x, y, *, color=None, limit=None, size=11):
        from . import cad_ui

        blf.size(0, size * self.scale)
        if limit is not None:
            while value and blf.dimensions(0, value)[0] > max(0, limit):
                value = value[:-2] + "…" if len(value) > 2 else ""
        blf.color(0, *(color or cad_ui.ui_color("text")))
        blf.position(0, x, y, 0)
        blf.draw(0, value)
        gpu.state.blend_set("ALPHA")

    # ----- events -----
    def close(self, context):
        from . import cad_ui

        if self.cursor:
            self.cursor = None
            context.window.cursor_modal_restore()
        if self.callback in _draw_handles:
            bpy.types.SpaceView3D.draw_handler_remove(self.callback, "WINDOW")
            _draw_handles.discard(self.callback)
        if self in _open_panels:
            _open_panels.remove(self)
        self.operator.viewport_panel = None
        if context.area == self.area:
            if not self.passive:
                cad_ui.set_active_tool(context)
            self.area.tag_redraw()

    def confirm(self, context):
        if self.on_confirm is not None:
            return self.on_confirm(context)
        self.close(context)
        result = self.operator.execute(context)
        # RUNNING_MODAL: the operator goes on in its own modal() (Loft computing), under the same handler.
        if "CANCELLED" in result and (cancel := getattr(self.operator, "cancel", None)) is not None:
            cancel(context)
        return result

    def cancel(self, context):
        self.close(context)
        if (cancel := getattr(self.operator, "cancel", None)) is not None:
            cancel(context)
        return {"CANCELLED"}

    def leaves_to_tool(self, context, event):
        """Passive panel: True when `event` belongs to the running tool rather than to the panel."""
        from . import cad_move, cad_ui

        if context.area != self.area or context.region != self.region or context.region_data is None:
            return True
        if event.type == "MOUSEMOVE":
            if self.drag is None:
                self.update_cursor(context, cad_move.pointer_position(context, event))
                self.area.tag_redraw()
            return self.drag is None
        if self.editing is not None:
            if event.type == "ESC" and event.value == "PRESS":
                self.editing, self.typed = None, ""
                self.area.tag_redraw()
                return False
            return event.type not in {"RET", "NUMPAD_ENTER", "BACK_SPACE", "LEFTMOUSE"} and not (
                event.value == "PRESS" and event.unicode and event.unicode in "-0123456789.,")
        if event.type == "LEFTMOUSE":
            if event.value == "PRESS":
                mouse = cad_move.pointer_position(context, event)
                panel, _ = self.layout(context)
                return not cad_ui.inside_box(mouse, panel) and self.badge_at(context, mouse) is None
            return self.pressed is None and self.drag is None
        return True

    def modal(self, context, event):
        from . import cad_move, cad_ui

        if self.passive and self.leaves_to_tool(context, event):
            return None
        pressed = event.value == "PRESS"
        if (context.area != self.area or context.workspace != self.workspace or context.scene != self.scene
                or (pressed and event.type == "ESC")):
            return self.cancel(context)
        if pressed and event.type == "RIGHTMOUSE" and context.region == self.region:
            # Right-click on the viewport accepts, like finishing a curve.
            self.commit_typed(context)
            return self.confirm(context)
        if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "TRACKPADPAN", "TRACKPADZOOM"}:
            return {"PASS_THROUGH"}
        if context.region != self.region or context.region_data is None:
            return {"RUNNING_MODAL"}
        if event.type == "MOUSEMOVE" and self.drag is None and self.pressed is None:
            mouse = cad_move.pointer_position(context, event)
            if not cad_ui.inside_box(mouse, self.layout(context)[0]):
                # Outside the panel the viewport keeps its hover: a gizmo (the fillet arrow) highlights and
                # takes the next click instead of the click selecting the whole object.
                before = self.lit_part(context)
                self.update_cursor(context, mouse)
                if not getattr(self.operator, "quiet_hover", False) or self.lit_part(context) != before:
                    self.area.tag_redraw()
                return {"PASS_THROUGH"}
        if pressed and event.type in {"RET", "NUMPAD_ENTER"}:
            if self.editing is None:
                return self.confirm(context)
            self.commit_typed(context)
        elif pressed and self.editing is not None and (
                event.type == "BACK_SPACE" or (event.unicode and event.unicode in "-0123456789.,")):
            self.typed = self.typed[:-1] if event.type == "BACK_SPACE" else self.typed + event.unicode.replace(",", ".")
            self.commit_typed(context, keep=True)
        elif event.type == "LEFTMOUSE":
            mouse = cad_move.pointer_position(context, event)
            panel, widgets = self.layout(context)
            hit = next((w for w in widgets if cad_ui.inside_box(mouse, w[4])), None)
            if pressed:
                self.pressed = hit[:3] if hit else None
                if hit is not None and hit[0] == "NUMBER":
                    from .offset_interaction import FieldDrag

                    self.drag = FieldDrag(hit[1], event, self.display_value(*hit[1])[0])
                if hit is None and not cad_ui.inside_box(mouse, panel):
                    badge = self.badge_at(context, mouse)
                    if badge is not None:
                        self.pressed = ("BADGE", badge, None)
                        tension = self.badges(context)[badge][5]
                        if tension is not None:
                            # A sideways drag on a G1/G2 badge sets the tension; a click still switches the mode.
                            from .offset_interaction import FieldDrag

                            self.drag = FieldDrag(tension, event, self.display_value(*tension)[0])
                        return {"RUNNING_MODAL"}
                    self.passed_press = True
                    return {"PASS_THROUGH"}
                self.passed_press = False
            elif (event.value == "CLICK_DRAG" and self.pressed is None and self.drag is None
                    and not cad_ui.inside_box(mouse, panel)):
                return {"PASS_THROUGH"}   # a box selection beside the panel
            elif event.value == "RELEASE":
                drag, self.drag = self.drag, None
                pressed_widget, self.pressed = self.pressed, None
                if drag is None and pressed_widget is None and getattr(self, "passed_press", False):
                    # The press went past the panel (a button in the sidebar, a click in the viewport): its release
                    # must follow, or the sidebar's toggle stays held and takes no clicks for a while.
                    self.passed_press = False
                    return {"PASS_THROUGH"}
                if pressed_widget is not None and pressed_widget[0] == "BADGE":
                    if drag is not None:
                        drag.finish(context)
                        self.update_cursor(context, mouse)
                    if (drag is None or not drag.moved) and self.badge_at(context, mouse) == pressed_widget[1]:
                        self.cycle_badge(context, pressed_widget[1], event.shift, mouse)
                    return {"RUNNING_MODAL"}
                if drag is not None:
                    drag.finish(context)
                    self.update_cursor(context, mouse)
                if drag is not None and drag.moved:
                    return {"RUNNING_MODAL"}
                if pressed_widget is not None and hit is not None and pressed_widget == hit[:3]:
                    return self.click(context, hit, mouse, event.shift)
        if event.type == "MOUSEMOVE":
            self.update_cursor(context, cad_move.pointer_position(context, event))
            if self.drag is not None:
                drag = self.drag
                if drag.update(context, event, DRAG_THRESHOLD * self.scale):
                    self.editing = None
                    self.set_value(context, *drag.target, drag.original + drag.pixels / self.scale
                                   * self.drag_step(drag.target, drag.original))
                    self.update_cursor(context, cad_move.pointer_position(context, event))
        self.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def drag_step(self, target, original):
        prop = rna(*target)
        if prop.type == "INT":
            return .08 * max(prop.step, 1)
        if prop.subtype == "ANGLE":
            return .5
        if target[1].endswith("tension"):
            return .01
        # An operator can give a field a fixed rate (Array on Surface's offset, sized to the target body), so the
        # same mouse travel always moves the result by the same amount, whatever the value the drag starts from.
        rates = getattr(self.operator, "drag_rates", None)
        if rates is not None and target[0] == self.operator:
            rate = rates(bpy.context).get(target[1])
            if rate:
                return rate
        # About 200 pixels to double a value, never slower than 0.02 per pixel.
        return max(abs(original), 4.0) * .005

    def click(self, context, widget, mouse=None, shift=False):
        kind, target, value = widget[:3]
        if kind == "NUMBER" and mouse is not None and (side := arrow_side(mouse.x, widget[4], self.scale)):
            # The ◀ ▶ ends step the value by one (a tenth with Shift), like Blender's number fields.
            self.commit_typed(context)
            self.editing = None
            prop = rna(*target)
            step = max(prop.step, 1) if prop.type == "INT" else (1 if not shift else .1)
            steps = getattr(self.operator, "arrow_steps", None)
            if steps is not None and target[0] == self.operator and (own := steps(context).get(target[1])):
                step = own * (.1 if shift else 1)
            self.set_value(context, *target, self.display_value(*target)[0] + side * step)
            return {"RUNNING_MODAL"}
        if kind == "ACTION":
            self.commit_typed(context)
            return getattr(self.operator, value)(context) or {"RUNNING_MODAL"}
        if kind == "CONFIRM":
            self.commit_typed(context)
            return self.confirm(context)
        if kind == "CANCEL":
            return self.cancel(context)
        self.commit_typed(context)
        if kind == "NUMBER":
            self.editing, self.typed = target, ""
        elif kind == "ENUM_VALUE":
            setattr(*target, value)
            self.changed(context)
        elif kind == "BOOL":
            setattr(*target, not getattr(*target))
            self.changed(context)
        elif kind == "CYCLE":
            current = getattr(*target)
            setattr(*target, value[(value.index(current) + 1) % len(value)] if current in value else value[0])
            self.changed(context)
        return {"RUNNING_MODAL"}

    def commit_typed(self, context, keep=False):
        if self.editing is None:
            return
        try:
            value = float(self.typed)
        except ValueError:
            value = None
        if value is not None and isfinite(value):
            self.set_value(context, *self.editing, value)
        if not keep:
            self.editing, self.typed = None, ""

    def update_cursor(self, context, mouse):
        from . import cad_ui

        self.mouse = mouse
        panel, widgets = self.layout(context)
        from .offset_interaction import apply_cursor, field_cursor

        box = next((w[4] for w in widgets if self.editing is None and w[0] == "NUMBER"
                    and cad_ui.inside_box(mouse, w[4])), None)
        if box is None and self.editing is None and not cad_ui.inside_box(mouse, panel) and any(
                badge[5] is not None and cad_ui.inside_box(mouse, badge[0]) for badge in self.badges(context)):
            # A tension badge drags sideways like a number field (its whole box, no step arrows).
            wanted = field_cursor(self.drag, True, 0)
        else:
            wanted = field_cursor(self.drag, box is not None, box is not None and arrow_side(mouse.x, box, self.scale))
        self.cursor = apply_cursor(context.window, self.cursor, wanted)


def note(layout, text, icon="NONE", role=""):
    """A framed line of information in the panel; a boxed label in Blender's own dialog.
    `role` (Base, Cutter...) is shown before the text, in the accent colour in the viewport panel."""
    if isinstance(layout, _Recorder):
        layout.note(text, role)
    else:
        layout.box().label(text=f"{role}: {text}" if role else text, icon=icon)


def open_panels(context):
    """The panels open in this 3D view, those of other tools included."""
    return [panel for panel in _open_panels if panel.area == context.area]


def available(context):
    return (not bpy.app.background and context.area is not None and context.area.type == "VIEW_3D"
            and context.region is not None and context.region.type == "WINDOW" and context.region_data is not None)


def start(operator, context, title=None):
    """Open the viewport panel for `operator`; returns None when there is no 3D view to show it in."""
    if not available(context):
        return None
    operator.viewport_panel = DialogPanel(context, operator, title or operator.bl_label)
    context.window_manager.modal_handler_add(operator)
    operator.modal_handler_active = True
    return {"RUNNING_MODAL"}


def add_modal_handler(operator, context):
    """Add the operator's modal handler unless the viewport panel already added it. A second handler for the
    same operator makes Blender free it while the other still runs, which crashes Blender."""
    if not getattr(operator, "modal_handler_active", False):
        context.window_manager.modal_handler_add(operator)
        operator.modal_handler_active = True


def forward(operator, context, event):
    """Call first in an operator's own modal(): returns the panel's result, or None when no panel is open
    (or a passive panel leaves the event to the operator)."""
    panel = getattr(operator, "viewport_panel", None)
    return panel.modal(context, event) if panel is not None else None


class ViewportDialog:
    """Mixin for operators without their own modal()."""

    viewport_panel = None

    def modal(self, context, event):
        return forward(self, context, event) or {"CANCELLED"}


def clear():
    for callback in _draw_handles:
        bpy.types.SpaceView3D.draw_handler_remove(callback, "WINDOW")
    _draw_handles.clear()
    _open_panels.clear()
