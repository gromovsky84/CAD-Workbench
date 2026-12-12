# SPDX-License-Identifier: GPL-3.0-or-later
"""Construct and edit a cylindrical CAD spiral with viewport handles."""

import json
from math import ceil, copysign, cos, isfinite, pi, sin, tau

import blf
import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, StringProperty
from bpy_extras.view3d_utils import location_3d_to_region_2d
import gpu
from mathutils import Quaternion, Vector

from . import (
    cad_interaction, cad_move, cad_ui, curves, millimeters_per_unit, primitive_draw,
    rebuild_history, sketch_editor, snapping, viewport, viewport_dialog,
)


_editing = {}
_draw_handles = set()
DIMENSIONS = {"L": ("length", "Length"), "R": ("radius", "Radius"),
              "T": ("turns", "Turns"), "P": ("pitch", "Pitch")}


def is_spiral(obj):
    return obj is not None and curves.SPIRAL_KEY in obj and curves.TRIMMED_KEY not in obj


def spiral_radius(radius, end_radius, turns, taper_turns, share):
    """Same rule as engine.helix_radius: constant, then easing to the end radius over the last turns."""
    end = end_radius or radius
    start = 0.0 if not taper_turns or taper_turns >= turns else 1 - taper_turns / turns
    if share <= start:
        return radius
    t = (share - start) / (1 - start)
    if start > 0:
        t = t * t * (3 - 2 * t)
    return radius + (end - radius) * t


def previewing(context, obj):
    return _editing.get(context.area.as_pointer()) == obj.session_uid


class CADWORKBENCH_OT_spiral(bpy.types.Operator):
    bl_idname = "cad_workbench.spiral"
    bl_label = "Spiral"
    bl_description = "Draw a CAD spiral and drag the length and radius handles"
    # No REGISTER: the settings live in the viewport panel while drawing, not in Blender's redo panel.
    bl_options = {"UNDO", "BLOCKING"}

    axis: EnumProperty(name="Axis", items=[
        ("NORMAL", "Workplane Normal", "Follow the workplane or selected circle normal"),
        *[(name, name, f"World {name} axis") for name in curves.WORLD_AXES],
    ])
    radius: FloatProperty(name="Radius (mm)", default=25, min=.001)
    length: FloatProperty(name="Length (mm)", default=100, min=.001)
    turns: FloatProperty(name="Turns", default=4, min=.01, max=500)
    end_radius: FloatProperty(name="End Radius (mm)", default=1, min=.001,
                              description="Radius at the end of the spiral; follows Radius until you change it")
    taper_turns: FloatProperty(name="Taper Turns", default=4, min=.01, max=500,
                               description="Turns over which the radius goes to the end radius: all turns give an "
                                           "even cone, fewer change only the last turns")
    left_hand: BoolProperty(name="Left-Handed", default=False)
    center: FloatVectorProperty(size=3, options={"HIDDEN", "SKIP_SAVE"})
    orientation: FloatVectorProperty(size=4, default=(1, 0, 0, 0), options={"HIDDEN", "SKIP_SAVE"})
    placed: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})
    reverse_axis: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})
    target: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and cad_interaction.in_workspace(context)

    def invoke(self, context, event):
        region = context.region
        if region is None or region.type != "WINDOW":
            region = next((item for item in context.area.regions if item.type == "WINDOW"), None) if context.area else None
        if region is None:
            self.report({"WARNING"}, "Open Spiral in a 3D viewport to place and adjust it.")
            return {"CANCELLED"}
        with context.temp_override(region=region):
            return self.start_preview(context)

    def start_preview(self, context):
        self.area, self.region, self.workspace, self.scene = context.area, context.region, context.workspace, context.scene
        self.area_id = self.area.as_pointer()
        self.units = millimeters_per_unit(context.scene)
        self.drag = self.input_field = None
        self.sizing = False
        self.pressed_control = None
        self.hover_center = None
        self.typed = ""
        self.edit_matrix = None
        self.plane = primitive_draw.workplane(context)
        if self.target:
            obj = bpy.data.objects.get(self.target)
            if not is_spiral(obj):
                return {"CANCELLED"}
            for name, value in json.loads(obj[curves.SPIRAL_KEY]).items():
                setattr(self, name, value)
            self.center, self.orientation = obj.matrix_world.translation, obj.matrix_world.to_quaternion()
            self.edit_matrix = obj.matrix_world.copy()
            self.axis, self.placed = "NORMAL", True
            _editing[self.area_id] = obj.session_uid
        else:
            active = context.active_object
            if curves.is_profile(active) and curves.CIRCLE_KEY in active and curves.TRIMMED_KEY not in active:
                self.center = active.matrix_world.translation
                self.orientation = active.matrix_world.to_quaternion()
                self.radius = active[curves.CIRCLE_KEY] * active.matrix_world.to_3x3().col[0].length
                self.length, self.placed = self.radius * 4, True
            else:
                radius = max(.001, context.region_data.view_distance * self.units * .075)
                if not self.properties.is_property_set("radius"):
                    self.radius = radius
            if not self.placed:
                self.center, self.orientation = self.plane.translation, self.plane.to_quaternion()
        self.draw_handle = bpy.types.SpaceView3D.draw_handler_add(self.draw_preview, (), "WINDOW", "POST_PIXEL")
        _draw_handles.add(self.draw_handle)
        cad_ui.set_active_tool(context, "Spiral")
        if not self.end_radius_set() or self.end_radius <= .001:
            self.end_radius = self.radius   # a cylinder until the end radius is changed
        if not self.properties.is_property_set("taper_turns") or not .01 < self.taper_turns < self.turns:
            self.taper_turns = self.turns   # an even cone over the whole length until fewer turns are asked for
        self.synced_radius = self.radius
        self.synced_turns = self.turns
        if self.placed:
            self.open_panel(context)
        self.show_prompt()
        context.window_manager.modal_handler_add(self)
        self.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def frame(self, context):
        if (matrix := getattr(self, "edit_matrix", None)) is not None:
            return matrix
        rotation = Quaternion(self.orientation) if self.placed else context.scene.cursor.matrix.to_quaternion()
        if self.axis in curves.WORLD_AXES:
            rotation = curves.WORLD_AXES[self.axis].to_track_quat("Z", "Y")
        if self.reverse_axis:
            rotation = rotation @ Quaternion((1, 0, 0), pi)
        matrix = rotation.to_matrix().to_4x4()
        matrix.translation = self.center if self.placed else context.scene.cursor.location
        return matrix

    def values(self):
        values = {field: getattr(self, field)
                  for field in ("radius", "end_radius", "taper_turns", "length", "turns", "left_hand")}
        if not self.end_radius_set():
            values["end_radius"] = self.radius
        values["taper_turns"] = (min(self.taper_turns, self.turns)
                                 if self.properties.is_property_set("taper_turns") else self.turns)
        return values

    def draw(self, context):
        if not self.target:
            self.layout.prop(self, "axis")
        self.layout.prop(self, "length")
        self.layout.prop(self, "turns")
        self.layout.prop(self, "radius")
        self.layout.prop(self, "end_radius")
        self.layout.prop(self, "taper_turns")
        self.layout.prop(self, "left_hand")

    def check(self, context):
        self.sync_end()
        self.show_prompt()
        return True

    def end_radius_set(self):
        return self.properties.is_property_set("end_radius")

    def sync_end(self):
        """End Radius follows Radius while they are equal, so a cylinder stays a cylinder; once changed it
        moves smoothly on its own. Taper Turns cannot exceed the turns."""
        synced = getattr(self, "synced_radius", None)
        if synced is not None and abs(self.end_radius - synced) <= 1e-9 * max(1.0, synced):
            self.end_radius = self.radius
        self.synced_radius = self.radius
        turns = getattr(self, "synced_turns", None)
        if self.taper_turns > self.turns or (turns is not None and abs(self.taper_turns - turns) <= 1e-6):
            self.taper_turns = self.turns   # Taper Turns follows Turns while it covers them all
        self.synced_turns = self.turns

    def open_panel(self, context):
        if getattr(self, "viewport_panel", None) is None and viewport_dialog.available(context):
            self.viewport_panel = viewport_dialog.DialogPanel(context, self, "Spiral")

    def panel_event(self, context, event):
        """Events over the settings panel (or while it is editing a field) go to the panel."""
        panel = getattr(self, "viewport_panel", None)
        if panel is None:
            return None
        press = event.value == "PRESS"
        over = cad_ui.inside_box(cad_move.pointer_position(context, event), panel.layout(context)[0])
        if not (over or panel.drag or panel.editing is not None or panel.pressed
                or (press and event.type in {"RIGHTMOUSE", "RET", "NUMPAD_ENTER", "ESC"} and not self.input_field)):
            return None
        return panel.modal(context, event)

    def show_prompt(self):
        if self.input_field:
            field, label = self.input_field
            value = self.length / self.turns if field == "pitch" else getattr(self, field)
            message = f"Spiral · {label} {self.typed or f'{value:.4g}'} · Enter applies"
        elif not self.placed:
            message = "Spiral · Pick the center · X / Y / Z chooses the axis"
        else:
            axis = f" · {self.axis}" if self.axis != "NORMAL" else ""
            instruction = "Move to set length · Click to lock" if self.sizing else "Drag arrows · Enter or right-click creates"
            message = (f"Spiral{axis} · L {self.length:.4g} mm · R {self.radius:.4g} mm · {self.turns:.4g} turns"
                       f" · {instruction}")
        self.area.header_text_set(message + " · Esc cancels")

    def controls(self, context):
        return   # the settings panel (opened on placing) has every field and OK; no separate strip
        scale = cad_ui.panel_scale(context)
        region = context.region
        toolbar = next((item for item in context.area.regions if item.type == "TOOLS"), None)
        left = max(0, toolbar.x + toolbar.width - region.x) if toolbar and context.space_data.show_region_toolbar else 0
        sidebar = next((item for item in context.area.regions if item.type == "UI"), None)
        right = sidebar.x - region.x if sidebar and context.space_data.show_region_ui and sidebar.width > 1 else region.width
        x, y = left + 12 * scale, 85 * scale
        if x + 232 * scale > right or y + 30 * scale > region.height:
            return
        for action, width in (("less", 28), ("turns", 100), ("more", 28), ("create", 64)):
            yield action, (x, y, width * scale, 30 * scale)
            x += (width + 4) * scale

    def draw_controls(self, context):
        scale = cad_ui.panel_scale(context)
        shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        entering_turns = self.input_field == DIMENSIONS["T"]
        value = self.typed if entering_turns and self.typed else f"{self.turns:.6g}"
        labels = {"less": "−", "turns": f"Turns  {value}", "more": "+", "create": "Create"}
        old_blend = gpu.state.blend_get()
        gpu.state.blend_set("ALPHA")
        try:
            for action, box in self.controls(context):
                x, y, width, height = box
                disabled = action == "create" and not self.placed
                active = action == self.pressed_control or (action == "turns" and entering_turns)
                fill = cad_ui.ui_color("active") if active else cad_ui.ui_color("button", cad_ui.panel_opacity() + .12)
                border = cad_ui.ui_color("border")
                cad_ui.rounded_rect(shader, *box, 6 * scale, border)
                cad_ui.rounded_rect(shader, x + scale, y + scale, width - 2 * scale, height - 2 * scale, 5 * scale, fill)
                blf.size(0, 12 * scale)
                color = cad_ui.ui_color("text", 0.55) if disabled else cad_ui.ui_color("text")
                blf.color(0, *color)
                text_width, text_height = blf.dimensions(0, labels[action])
                blf.position(0, x + (width - text_width) / 2, y + (height - text_height) / 2, 0)
                blf.draw(0, labels[action])
                gpu.state.blend_set("ALPHA")
        finally:
            gpu.state.blend_set(old_blend)

    def handles(self, context, matrix):
        region, view = context.region, context.region_data
        start = location_3d_to_region_2d(region, view, matrix.translation)
        if start is None:
            return []
        handles = []
        for field, axis, fallback in (("length", 2, (0, 1)), ("radius", 0, (1, 0))):
            direction = matrix.to_3x3().col[axis].copy()
            point = matrix.translation + direction * (getattr(self, field) / self.units)
            tip = location_3d_to_region_2d(region, view, point)
            if tip is None:
                continue
            projected = tip - start
            screen = projected.normalized() if projected.length > 5 else Vector(fallback)
            handles.append((field, start, start + screen * max(32, projected.length), point, direction))
        return handles

    def draw_preview(self):
        context = bpy.context
        if context.area != self.area or context.region != self.region:
            return
        shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
        if not self.placed:
            if self.hover_center is not None:
                pixel = location_3d_to_region_2d(context.region, context.region_data, self.hover_center)
                if pixel is not None:
                    cad_ui.draw_dock_lines(shader, (((-6, 0), (6, 0)), ((0, -6), (0, 6))),
                                           pixel.x, pixel.y, 1, (.32, .76, 1, 1))
            self.draw_controls(context)
            return
        matrix = self.frame(context)
        count = min(8000, max(32, ceil(self.turns * 48)))
        sweep = tau * self.turns * (-1 if self.left_hand else 1)
        length = self.length / self.units

        def radius(share):
            return spiral_radius(self.radius, self.end_radius, self.turns, self.taper_turns, share) / self.units

        points = [
            location_3d_to_region_2d(context.region, context.region_data, matrix @ Vector((
                radius(i / count) * cos(sweep * i / count), radius(i / count) * sin(sweep * i / count),
                length * i / count,
            ))) for i in range(count + 1)
        ]
        segments = [(a, b) for a, b in zip(points, points[1:]) if a is not None and b is not None]
        if segments:
            cad_ui.draw_dock_lines(shader, segments, 0, 0, 1, (.32, .76, 1, 1))
        for field, start, tip, _, _ in self.handles(context, matrix):
            direction = (tip - start).normalized()
            normal = Vector((-direction.y, direction.x))
            base = tip - direction * 13
            color = (1, .63, .24, 1) if self.drag and self.drag[0] == field else (.95, .8, .42, 1)
            cad_ui.draw_dock_lines(shader, ((start, tip), (base + normal * 5, tip, base - normal * 5)),
                                   0, 0, 1, color)
            blf.size(0, 11)
            blf.color(0, *color)
            blf.position(0, tip.x + 7, tip.y + 4, 0)
            blf.draw(0, field.capitalize())
        self.draw_controls(context)

    def drag_handle(self, context, event):
        mouse = cad_move.pointer_position(context, event)
        handles = self.handles(context, self.frame(context))
        hit = min(handles, key=lambda item: (item[2] - mouse).length_squared, default=None)
        if hit is None:
            return
        field, start, tip, point, axis = hit
        if (tip - mouse).length > 18 or axis.length < 1e-9:
            return
        projected, step = cad_move.body_axis_projection(self.region, context.region_data, point, axis.normalized())
        ratio = step * self.units / (axis.length * max(.35, projected.length if projected is not None else 0))
        self.drag = field, mouse, (tip - start).normalized(), getattr(self, field), ratio

    def snap_along(self, context, event, origin, axis, distance):
        """Snap a length along `axis`: to vertices, edges and faces, else in grid steps along the axis
        (Z included), the same spacing the base snaps to on the workplane."""
        active = snapping.modes(context, event)
        geometry = active - snapping.GRID_MODES
        if geometry and (hit := snapping.spatial_hit(context, event, active=geometry, visible_only=True)):
            target, label, _ = hit
            snapping.show_axis_cue(context, target, label)
            return (target - origin).dot(axis)
        if not active & snapping.GRID_MODES:
            snapping.show_axis_cue(context)
            return distance
        _, step = snapping.sketch_grid(context, self.plane)
        snapped = round(distance / step) * step or copysign(step, distance)
        snapping.show_axis_cue(context, origin + axis * snapped, "Grid")
        return snapped

    def size_to_pointer(self, context, event):
        view = context.region_data
        origin = Vector(self.center)
        center = location_3d_to_region_2d(self.region, view, origin)
        if center is None:
            return
        axis = self.frame(context).to_3x3().col[2]
        if self.reverse_axis:
            axis = -axis
        projected, step = cad_move.body_axis_projection(self.region, view, origin, axis)
        direction = projected.normalized() if projected is not None and projected.length >= .15 else Vector((0, 1))
        delta = (cad_move.pointer_position(context, event) - center).dot(direction)
        self.reverse_axis = delta < 0
        length = abs(delta) * step / max(.35, projected.length if projected is not None else 0)
        # Snap the length to points, edges, faces or the grid step, like the other drawing tools.
        snapped = self.snap_along(context, event, origin, axis.normalized(), copysign(length, delta))
        self.reverse_axis = snapped < 0
        self.length = max(.001, abs(snapped) * self.units)

    def control_event(self, context, event):
        if self.drag or event.type not in {"LEFTMOUSE", "MOUSEMOVE"}:
            return None
        pointer = cad_move.pointer_position(context, event)
        action = next((name for name, bounds in self.controls(context) if cad_ui.inside_box(pointer, bounds)), None)
        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            self.pressed_control = action
        elif event.type == "LEFTMOUSE" and event.value == "RELEASE" and self.pressed_control is not None:
            pressed, self.pressed_control = self.pressed_control, None
            if action == pressed:
                if action == "create" and self.placed:
                    return self.confirm(context)
                if action == "turns":
                    self.input_field, self.typed = DIMENSIONS["T"], ""
                elif action in {"less", "more"}:
                    self.turns += 1 if action == "more" else -1
                    self.input_field = None
            return {"RUNNING_MODAL"}
        return {"RUNNING_MODAL"} if action is not None or self.pressed_control is not None else None

    def confirm(self, context):
        self.cancel(context)
        return self.execute(context)

    def close_panel(self, context):
        panel = getattr(self, "viewport_panel", None)
        if panel is not None:
            panel.close(context)

    def modal(self, context, event):
        press = event.value == "PRESS"
        if (context.area != self.area or context.workspace != self.workspace or context.scene != self.scene
                or (press and event.type == "ESC")
                or (press and event.type == "RIGHTMOUSE" and not self.placed)):
            self.cancel(context)
            return {"CANCELLED"}
        if context.region_data is not None and (result := self.panel_event(context, event)) is not None:
            if result == {"RUNNING_MODAL"}:
                self.show_prompt()
            return result
        if press and event.type == "RIGHTMOUSE":
            # Right-click finishes a placed spiral, like finishing a curve.
            self.input_field = None
            return self.confirm(context)
        if context.region_data is None:
            return {"RUNNING_MODAL"}
        if (result := self.control_event(context, event)) is not None:
            if result == {"RUNNING_MODAL"}:
                self.show_prompt()
                self.area.tag_redraw()
            return result
        if press and event.type in {"RET", "NUMPAD_ENTER"}:
            if self.input_field:
                self.input_field = None
            elif self.placed:
                return self.confirm(context)
        elif press and event.type in curves.WORLD_AXES and not self.target:
            self.axis = event.type
            self.reverse_axis = False
            if self.sizing:
                self.size_to_pointer(context, event)
        elif press and event.type in DIMENSIONS and (self.placed or event.type == "T"):
            self.input_field, self.typed = DIMENSIONS[event.type], ""
            if event.type in {"L", "P"}:
                self.sizing = False
        elif press and self.placed and event.type == "H" and not event.is_repeat:
            self.left_hand = not self.left_hand
        elif press and self.input_field and (event.type == "BACK_SPACE" or (
                event.unicode and event.unicode in "0123456789.,")):
            self.typed = self.typed[:-1] if event.type == "BACK_SPACE" else self.typed + event.unicode.replace(",", ".")
            self.set_dimension()
        elif event.type == "LEFTMOUSE" and press:
            self.input_field = None
            if self.placed:
                if self.sizing:
                    self.size_to_pointer(context, event)
                    self.sizing = False
                else:
                    self.drag_handle(context, event)
            elif (matrix := primitive_draw.placement_frame(context, event, self.plane, exact=True)[0]) is not None:
                self.center, self.orientation = matrix.translation, matrix.to_quaternion()
                self.placed = self.sizing = True
                self.open_panel(context)
                if not self.properties.is_property_set("length"):
                    self.length = .001
                primitive_draw.clear_grid(self.area_id)
                snapping.show_axis_cue(context)
        elif event.type == "LEFTMOUSE" and event.value == "RELEASE":
            self.drag = None
        elif event.type == "MOUSEMOVE" and self.drag:
            field, start, direction, original, ratio = self.drag
            event = snapping.fine_event(self, event, self.drag)
            delta = (cad_move.pointer_position(context, event) - start).dot(direction)
            value = max(.001, original + ratio * delta)
            matrix = self.frame(context)
            axis = matrix.to_3x3().col[2 if field == "length" else 0].normalized()
            snapped = self.snap_along(context, event, matrix.translation, axis, value / self.units)
            setattr(self, field, max(.001, abs(snapped) * self.units))
        elif event.type == "MOUSEMOVE" and self.sizing and not self.input_field:
            self.size_to_pointer(context, event)
        elif event.type in {"MOUSEMOVE", "LEFT_CTRL", "RIGHT_CTRL", "LEFT_ALT", "RIGHT_ALT"} and not self.placed:
            hit = primitive_draw.placement_frame(context, event, self.plane, exact=False)[0]
            self.hover_center = hit.translation.copy() if hit is not None else None
        elif event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE"} or event.type.startswith("NUMPAD_"):
            return {"PASS_THROUGH"}
        self.sync_end()
        self.show_prompt()
        self.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def set_dimension(self):
        try:
            value = float(self.typed)
        except ValueError:
            return
        if not isfinite(value):
            return
        name, _ = self.input_field
        if name == "pitch":
            self.length = max(.001, value * self.turns)
        else:
            setattr(self, name, value)

    def cancel(self, context):
        self.close_panel(context)
        _editing.pop(self.area_id, None)
        if self.draw_handle in _draw_handles:
            bpy.types.SpaceView3D.draw_handler_remove(self.draw_handle, "WINDOW")
            _draw_handles.remove(self.draw_handle)
        primitive_draw.clear_grid(self.area_id)
        try:
            self.area.header_text_set(None)
            self.area.tag_redraw()
        except ReferenceError:
            return
        if context.area == self.area:
            snapping.show_axis_cue(context)
            cad_ui.set_active_tool(context)

    def execute(self, context):
        if getattr(self, "draw_handle", None) in _draw_handles:
            # Accepted from the settings panel: stop the drawing preview first.
            self.cancel(context)
        obj = bpy.data.objects.get(self.target) if self.target else None
        if self.target and not is_spiral(obj):
            return {"CANCELLED"}
        try:
            if obj is None:
                curves.create_profile(context, "CAD Spiral", self.frame(context), spiral=self.values())
            else:
                before = obj[curves.SPIRAL_KEY]
                dimensions = json.loads(before)
                dimensions.update({name: value for name, value in self.values().items()
                                   if self.properties.is_property_set(name)})
                obj[curves.SPIRAL_KEY] = json.dumps(dimensions)
                try:
                    result = curves.wire_preview(context, obj)
                    rebuild_history(context, {}, changed_profiles={obj: None})
                except curves.ERRORS:
                    obj[curves.SPIRAL_KEY] = before
                    raise
                viewport.remember(context, obj, result, curves.viewport_stamp(obj))
                sketch_editor.invalidate(context)
        except curves.ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        if context.area is not None:
            context.area.tag_redraw()
        return {"FINISHED"}


def register():
    bpy.utils.register_class(CADWORKBENCH_OT_spiral)


def unregister():
    for handle in _draw_handles:
        bpy.types.SpaceView3D.draw_handler_remove(handle, "WINDOW")
    _draw_handles.clear()
    _editing.clear()
    bpy.utils.unregister_class(CADWORKBENCH_OT_spiral)
