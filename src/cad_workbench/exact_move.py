# SPDX-License-Identifier: GPL-3.0-or-later
"""The panel with exact numbers for a running move or rotation (N): bodies, curves and curve points."""

from math import floor, log10

from bpy.props import EnumProperty, FloatProperty

from . import viewport_dialog

AXES = "xyz"


def distance_property(axis):
    return FloatProperty(name=f"Move {axis}", description="Distance in millimetres", options={"SKIP_SAVE"})


def angle_property(axis):
    return FloatProperty(name=f"Rotate {axis}", subtype="ANGLE", options={"SKIP_SAVE"})


def rounded(value, size):
    """`value` without the digits that float32 coordinates of about `size` cannot hold."""
    return round(value, min(6, max(0, floor(-log10(max(abs(size), 1e-9) * 2e-7))))) + 0.0


def turned(axes, values):
    """`axes @ values` as a list in double precision; a Vector would round 0.005."""
    return [sum(axes[row][column] * values[column] for column in range(3)) for row in range(3)]


class ExactMove:
    """Mixin for a modal move operator. The operator calls `start_exact` with the frames and the values the mouse has
    reached, and gives `check` (show the numbers) and `finish_exact` (accept them)."""

    move_x: distance_property("X")
    move_y: distance_property("Y")
    move_z: distance_property("Z")
    rotate_x: angle_property("X")
    rotate_y: angle_property("Y")
    rotate_z: angle_property("Z")
    exact_axes: EnumProperty(name="Axes", options={"SKIP_SAVE"}, items=(
        ("GLOBAL", "Global", "The numbers go along the world's axes"),
        ("LOCAL", "Local", "The numbers go along the object's own axes")))

    viewport_panel = None
    number_format = ".7g"
    exact_turns = False   # Rotate fields too

    def start_exact(self, context, title, frames, frame, at, move, rotate=None):
        """`frames`: {"GLOBAL" / "LOCAL": (axes as a 3x3, the numbers of the axes to show)}, `at`: a world point
        whose distance from the view sets how fast a dragged field goes."""
        self.exact_frames, self.exact_at = frames, at.copy()
        self.exact_axes = frame if frame in frames else next(iter(frames))
        self.exact_turns = rotate is not None
        for name, value in zip(self.exact_names(range(3)), (*move, *(rotate or ()))):
            setattr(self, name, value)
        self.viewport_panel = viewport_dialog.DialogPanel(context, self, title, on_confirm=self.confirm_exact)
        self.area.header_text_set(f"{title} · Type a number · Tab: next field · Enter or right-click to confirm · "
                                  "Esc cancels")

    def exact_names(self, axes=None):
        axes = self.exact_frames[self.exact_axes][1] if axes is None else axes
        kinds = ("move", "rotate") if self.exact_turns else ("move",)
        return [f"{kind}_{AXES[axis]}" for kind in kinds for axis in axes]

    def exact_offset(self):
        """The typed move in millimetres along the world's axes."""
        axes, shown = self.exact_frames[self.exact_axes]
        # A float property gives 0.005 back as 0.00499999989: seven digits are what it holds.
        values = [float(f"{getattr(self, f'move_{name}'):.7g}") if axis in shown else 0.0
                  for axis, name in enumerate(AXES)]
        return turned(axes, values)

    @property
    def panel_width(self):
        return 360 if self.exact_turns else 300

    def draw(self, context):
        layout = self.layout
        if len(self.exact_frames) > 1:
            layout.prop(self, "exact_axes", expand=True)
        for axis in self.exact_frames[self.exact_axes][1]:
            row = layout.row()
            row.prop(self, f"move_{AXES[axis]}")
            if self.exact_turns:
                row.prop(self, f"rotate_{AXES[axis]}")

    def drag_rates(self, context):
        """A dragged distance follows the mouse: about a pixel's size in the view, as a round number."""
        from . import cad_move

        pixel = cad_move.view_plane_offset(context.region, context.region_data, (0, 0), (1, 0), self.exact_at).length
        rate = 10.0 ** round(log10(max(pixel * self.exact_scale(context), 1e-4)))
        return dict.fromkeys(("move_x", "move_y", "move_z"), rate)

    @staticmethod
    def exact_scale(context):
        from . import millimeters_per_unit

        return millimeters_per_unit(context.scene)

    def exact_modal(self, context, event):
        """Every event while the panel is open. Tab goes through the fields, a digit starts the first one."""
        panel = self.viewport_panel
        if event.value == "PRESS" and context.area == panel.area and context.region == panel.region:
            names = self.exact_names()
            if event.type == "TAB":
                current = panel.editing[1] if panel.editing is not None else None
                panel.commit_typed(context)
                step = -1 if event.shift else 1
                place = (names.index(current) + step if current in names else 0 if step > 0 else -1) % len(names)
                panel.editing, panel.typed = (self, names[place]), ""
                panel.area.tag_redraw()
                return {"RUNNING_MODAL"}
            if panel.editing is None and event.unicode and event.unicode in "-0123456789.,":
                panel.editing, panel.typed = (self, names[0]), ""
        return panel.modal(context, event)

    def confirm_exact(self, context):
        self.viewport_panel.close(context)
        return self.finish_exact(context)
