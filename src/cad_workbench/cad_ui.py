# SPDX-License-Identifier: GPL-3.0-or-later
"""Workspace-local presentation for the CAD sidebar and tool shelf."""

from dataclasses import dataclass, field
from itertools import pairwise
from math import cos, pi, sin

import blf
import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, EnumProperty, IntProperty
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from . import ADDON_ID, BOOLEANS, PRIMITIVES, PRIMITIVE_ICONS, WORKSPACE_KEY, hide_old_markers, release_engine, warm_engine
from . import arrays, bridge, bridge_surface, cad_interaction, curve_cut, curves, direct_features, face_tools, mirror_curves, sketch_editor, subd_body, surface_edit, surfaces
from . import measure, offset_tools, snap_state


_subscriptions = object()
_pending = {}
_dock_draw_handle = None
_dock_keymap = None
_context_keymap = None
_box_keymap = None
_hovered = {}
_hot_buttons = {}   # region pointer -> the corner button under the mouse
_active_tools = {}
_open_menus = {}
_context_pies = {}

MODELING_SHORTCUTS = (
    ("F", False, "PATCH", "Patch", "patch"),
    ("L", True, "LOFT", "Loft", "loft"),
    ("T", False, "TRIM", "Trim", "trim_curve"),
    ("J", False, "SEW", "Sew Surfaces", "sew_surfaces"),
    ("O", False, "OFFSET", "Offset Curve", "offset_curve"),
    ("M", False, "MIRROR", "Mirror", "mirror"),
)

CURVE_BUTTONS = (
    ("POLY", "Line", "CURVE_PATH", True),
    ("POLY", "Polyline", "IPO_LINEAR", False),
    ("RECT", "Rectangle", "MESH_PLANE", False),
    ("CIRCLE", "Circle", "CURVE_BEZCIRCLE", False),
    ("ARC", "Arc", "SPHERECURVE", False),
    ("BEZIER", "Spline", "CURVE_BEZCURVE", False),
)



def panel_scale(context):
    """UI scale times Settings > Panel Scale for every panel and menu the add-on draws in the viewport."""
    return max(1.0, context.preferences.system.ui_scale) * getattr(context.scene, "cad_workbench_panel_scale", 1.0)


def panel_opacity():
    """Settings > Panel Opacity for the backgrounds of the add-on's viewport panels and menus."""
    return getattr(bpy.context.scene, "cad_workbench_panel_opacity", 1.0)


# Settings > Colors: the add-on's own viewport panels, menus and the dock. Each is RGBA; alpha is the colour's own
# strength, and panel backgrounds are further scaled by Panel Opacity.
UI_COLORS = {
    "background": ("Background", "Panel and menu background", (0.055, 0.073, 0.101, 0.97)),
    "border": ("Border", "Panel and menu outline", (0.45, 0.57, 0.73, 0.90)),
    "button": ("Button", "Fields and buttons", (0.14, 0.20, 0.29, 1.0)),
    "active": ("Active", "Pressed, chosen and hovered buttons", (0.23, 0.43, 0.67, 0.95)),
    "text": ("Text", "Labels and values", (0.94, 0.96, 1.0, 1.0)),
    "accent": ("Accent", "Headings, the row under the pointer and dragged values", (1.0, 0.74, 0.36, 1.0)),
}


def ui_color(name, alpha=1.0):
    """A colour from Settings > Colors, with its alpha multiplied by `alpha`."""
    value = getattr(bpy.context.scene, f"cad_workbench_color_{name}", None)
    r, g, b, a = tuple(value) if value is not None else UI_COLORS[name][2]
    return r, g, b, min(1.0, a * alpha)

def tangent_arc_command():
    return MenuCommand("Tangent Arc", "cad_workbench.curve", "SPHERECURVE", {"kind": "ARC", "tangent": True})


@dataclass
class MenuCommand:
    label: str
    operator: str
    icon: str = "NONE"
    properties: dict = field(default_factory=dict)
    enabled: bool = True
    heading: bool = False   # a section title row (no operator), drawn as a label

    def action(self):
        namespace, name = self.operator.split(".")
        return getattr(getattr(bpy.ops, namespace), name)

    def available(self):
        return self.enabled and self.action().poll()


def draw_native_menu(layout, commands):
    layout.operator_context = "INVOKE_REGION_WIN"
    for command in commands:
        if command is None:
            layout.separator()
            continue
        if command.heading:
            layout.label(text=command.label)
            continue
        row = layout.row()
        row.enabled = command.enabled
        draw_menu_command(row, command)


def draw_menu_command(layout, command):
    props = layout.operator(command.operator, text=command.label, icon=command.icon)
    for name, value in command.properties.items():
        setattr(props, name, value)


class CADWORKBENCH_MT_primitives(bpy.types.Menu):
    bl_label = "Primitives"

    @staticmethod
    def commands(context):
        return [*(
            MenuCommand(label, "cad_workbench.primitive", PRIMITIVE_ICONS[kind], {"kind": kind, "placement": "DRAW"})
            for kind, label, _ in PRIMITIVES
        ), None, MenuCommand("Align to Surface", "wm.context_toggle",
                              "CHECKBOX_HLT" if context.scene.cad_workbench_primitive_align_surface else "CHECKBOX_DEHLT",
                              {"data_path": "scene.cad_workbench_primitive_align_surface"})]

    def draw(self, context):
        draw_native_menu(self.layout, self.commands(context))


def menu_heading(label):
    """A section title in a CAD menu: not clickable, skipped by quick actions."""
    return MenuCommand(label, "", enabled=False, heading=True)


class CADWORKBENCH_MT_curves(bpy.types.Menu):
    bl_label = "Curves"

    @staticmethod
    def commands(context):
        commands = [menu_heading("Create")]
        commands.extend(MenuCommand(label, "cad_workbench.curve", icon, {"kind": kind, "single": single})
                        for kind, label, icon, single in CURVE_BUTTONS)
        commands.append(tangent_arc_command())
        commands.append(MenuCommand("Spiral", "cad_workbench.spiral", "FORCE_VORTEX"))
        active = context.active_object
        if active is not None and curves.SPIRAL_KEY in active and curves.TRIMMED_KEY not in active:
            commands.append(MenuCommand("Edit Spiral", "cad_workbench.spiral", "FORCE_VORTEX", {"target": active.name}))
        commands.extend((None, menu_heading("Edit"), MenuCommand("Trim (T)", "cad_workbench.trim_curve", "SCULPTMODE_HLT")))
        commands.append(MenuCommand("Join Curves (J)", "cad_workbench.join_curves", "AUTOMERGE_ON"))
        commands.append(MenuCommand("Close Curve (F)", "cad_workbench.close_curve", "CURVE_NCIRCLE",
                                    enabled=bool(curves.close_ends(context))))
        commands.append(MenuCommand("Mirror (M)", "cad_workbench.mirror_curves", "MOD_MIRROR",
                                    enabled=bool(mirror_curves.sources(context))))
        commands.append(MenuCommand("Offset Curve (O)", "cad_workbench.offset_curve", "MOD_OFFSET",
                                    enabled=offset_tools.shortcut_ready(context)))
        commands.append(MenuCommand("Edges to Curves", "cad_workbench.edges_to_curves", "OUTLINER_OB_CURVE",
                                    enabled=bool(curves.edge_copy_sources(context))))
        commands.append(MenuCommand("Bridge Curve", "cad_workbench.bridge_curve", "IPO_BEZIER",
                                    enabled=bridge.available(context)))
        commands.append(MenuCommand("Split Curve", "cad_workbench.split_curve", "HANDLE_ALIGNED"))
        commands.append(MenuCommand("Center Origin", "cad_workbench.center_curve_origin", "PIVOT_BOUNDBOX",
                                    enabled=bpy.ops.cad_workbench.center_curve_origin.poll()))
        commands.append(MenuCommand("Rebuild Curve", "cad_workbench.rebuild_points", "MOD_CURVE",
                                    enabled=bpy.ops.cad_workbench.rebuild_points.poll()))
        if curves.is_editable_spline(context.active_object):
            commands.append(MenuCommand("Spline Type", "cad_workbench.spline_type", "CURVE_BEZCURVE"))
        commands.append(MenuCommand("Bevel Corner (Ctrl+B)", "cad_workbench.bevel_corner", "MOD_BEVEL",
                                    enabled=bool(curves.bevel_targets(context))))
        if sketch_editor.session(context) is not None:
            commands.append(MenuCommand("Extrude (E)", "cad_workbench.extrude_sketch_region", "EMPTY_ARROWS"))
            commands.append(MenuCommand("Loft (Shift+L)", "cad_workbench.loft", "SURFACE_DATA",
                                        enabled=surfaces.available(context, "LOFT")))
            commands.append(MenuCommand("Done Sketch", "cad_workbench.finish_sketch", "CHECKMARK"))
            return commands
        commands.append(MenuCommand("Sketch on Face", "cad_workbench.edit_sketch", "FACESEL", {"on_face": True}))
        commands.append(MenuCommand("Edit Sketch", "cad_workbench.edit_sketch", "CURVE_BEZCURVE"))
        obj = context.active_object
        if obj is not None and curves.REGION_KEY in obj:
            commands.append(MenuCommand("Extrude Region", "cad_workbench.extrude_region", "EMPTY_ARROWS"))
        if curves.is_profile(obj):
            if curves.CIRCLE_KEY in obj:
                commands.append(MenuCommand("Circle Radius", "cad_workbench.curve", "CURVE_BEZCIRCLE",
                                            {"kind": "CIRCLE", "target": obj.name}))
            commands.append(MenuCommand("Extrude Curve", "cad_workbench.extrude_curve", "EMPTY_ARROWS"))
            commands.append(MenuCommand("Rebuild from Curve", "cad_workbench.rebuild_curve", "FILE_REFRESH"))
        return commands

    def draw(self, context):
        draw_native_menu(self.layout, self.commands(context))


class CADWORKBENCH_MT_modify(bpy.types.Menu):
    bl_label = "Modify"

    @staticmethod
    def topology_commands(context):
        current = direct_features.selected_feature(context)
        commands = [MenuCommand(label, "cad_workbench.direct_feature", "MOD_BEVEL" if kind == "FILLET" else "EMPTY_ARROWS",
                                {"kind": kind}, current == kind)
                    for kind, (label, _, _) in direct_features.FEATURES.items() if kind != "CHAMFER"]
        from . import direct

        if (cylinder_face := direct.selected_cylinder_face(context)) is not None:
            label = "Change Diameter" if cylinder_face.kind == "RADIUS" else "Push Face"
            commands[1] = MenuCommand(label, "cad_workbench.face_offset", "EMPTY_ARROWS")
        if current == "EDIT_FILLET":
            commands[0] = MenuCommand("Resize Fillet", "cad_workbench.direct_feature", "MOD_BEVEL",
                                      properties={"kind": "FILLET", "edit_selected": True})
        planar = face_tools.selected_face(context, multiple=True)
        commands.extend((
            MenuCommand("Chamfer Edge", "cad_workbench.direct_feature", "SHARPCURVE", {"kind": "CHAMFER"},
                        current == "FILLET"),
            MenuCommand("Move Edges / Vertices (G)", "cad_workbench.move_topology", "EDGESEL",
                        enabled=bpy.ops.cad_workbench.move_topology.poll()),
            MenuCommand("Move Cutout (G)", "cad_workbench.move_cutout", "FACESEL",
                        enabled=bpy.ops.cad_workbench.move_cutout.poll()),
            MenuCommand("Extrude Face (E)", "cad_workbench.drag_extrusion", "EMPTY_ARROWS",
                        {"solid_face": True}, bool(planar and curves.REGION_KEY not in planar[0])),
            MenuCommand("Split Face", "cad_workbench.split_face", "SCULPTMODE_HLT",
                        enabled=face_tools.CADWORKBENCH_OT_split_face.poll(context)),
            MenuCommand("Loop Split (Ctrl+R)", "cad_workbench.loop_split", "MOD_EDGESPLIT",
                        enabled=face_tools.CADWORKBENCH_OT_loop_split.poll(context)),
            MenuCommand("Cut / Split Body", "cad_workbench.cut_by_curve", "SCULPTMODE_HLT",
                        enabled=curve_cut.selection(context) is not None),
            MenuCommand("Remove Face (Shift+X)", "cad_workbench.remove_face", "TRASH",
                        enabled=face_tools.CADWORKBENCH_OT_remove_face.poll(context)),
            MenuCommand("Shell", "cad_workbench.shell", "MOD_WIREFRAME", enabled=bpy.ops.cad_workbench.shell.poll()),
            MenuCommand("Edges to Curves", "cad_workbench.edges_to_curves", "OUTLINER_OB_CURVE",
                        enabled=bool(curves.edge_copy_sources(context))),
            MenuCommand("Edit Surface", "cad_workbench.edit_surface", "MESH_GRID",
                        enabled=surface_edit.selected_face(context) is not None),
            MenuCommand("Remove Cut (X)", "cad_workbench.remove_cut", "X",
                        enabled=face_tools.CADWORKBENCH_OT_remove_cut.poll(context)),
        ))
        return commands

    @staticmethod
    def surface_commands(context):
        from . import revolve

        return [
            MenuCommand("Loft (Shift+L)", "cad_workbench.loft", "SURFACE_DATA",
                        enabled=surfaces.available(context, "LOFT")),
            MenuCommand("Revolve", "cad_workbench.revolve", "MOD_SCREW", enabled=revolve.available(context)),
            MenuCommand("Patch (F)", "cad_workbench.patch", "OUTLINER_OB_SURFACE",
                        enabled=surfaces.available(context, "PATCH")),
            MenuCommand("Sew Surfaces (J)", "cad_workbench.sew_surfaces", "AUTOMERGE_ON",
                        enabled=surfaces.available(context, "SEW")),
            MenuCommand("Offset Curve (O)", "cad_workbench.offset_curve", "MOD_OFFSET"),
            MenuCommand("Thicken", "cad_workbench.thicken", "MOD_SOLIDIFY"),
            MenuCommand("Pipe", "cad_workbench.pipe", "MOD_SKIN", enabled=bpy.ops.cad_workbench.pipe.poll()),
            MenuCommand("Bridge Surface", "cad_workbench.bridge_surface", "SMOOTHCURVE",
                        enabled=bridge_surface.available(context)),
            MenuCommand("Subdivision to CAD", "cad_workbench.subdivision_body", "MOD_SUBSURF",
                        enabled=subd_body.available(context)),
        ]

    @staticmethod
    def body_commands(context):
        if mirror_curves.sources(context):
            commands = [MenuCommand("Mirror (M)", "cad_workbench.mirror_curves", "MOD_MIRROR")]
        else:
            commands = [MenuCommand("Mirror (M)", "cad_workbench.mirror", "MOD_MIRROR",
                                    enabled=cad_interaction.is_body(context.active_object))]
        commands.append(MenuCommand("Align by Surface", "cad_workbench.align_by_surface", "FACESEL",
                                    enabled=bpy.ops.cad_workbench.align_by_surface.poll()))
        icons = {"FUSE": "SELECT_EXTEND", "CUT": "SELECT_SUBTRACT", "COMMON": "SELECT_INTERSECT"}
        commands.extend(MenuCommand(label, "cad_workbench.boolean", icons[kind], {"kind": kind}) for kind, label, _ in BOOLEANS)
        commands.extend((None, MenuCommand("Array Along Curve", "cad_workbench.array", "CURVES",
                                          properties={"kind": "CURVE"},
                                          enabled=arrays.selected_inputs(context, "CURVE")[0] is not None),
                         MenuCommand("Array on Surface", "cad_workbench.pick_array_face", "SURFACE_NSURFACE"),
                         MenuCommand("Radial Array", "cad_workbench.pick_radial_center", "MESH_CIRCLE",
                                     enabled=bpy.ops.cad_workbench.pick_radial_center.poll()),
                         MenuCommand("Rectangular Array", "cad_workbench.array", "MOD_ARRAY",
                                     {"kind": "RECTANGULAR"}, arrays.spatial_inputs(context, "RECTANGULAR")[0] is not None)))
        commands.append(MenuCommand("Center Origin", "cad_workbench.center_curve_origin", "PIVOT_BOUNDBOX",
                                    enabled=bpy.ops.cad_workbench.center_curve_origin.poll()))
        commands.append(MenuCommand("Separate Bodies", "cad_workbench.separate_bodies", "OUTLINER_OB_EMPTY",
                                    enabled=bpy.ops.cad_workbench.separate_bodies.poll()))
        return commands

    @staticmethod
    def column_groups(context):
        """Three columns of titled groups, side by side in the dock popup: edges and faces, then solid tools |
        surfaces, then curves | transform, booleans, arrays. The command lists keep their own order for the
        context menu, so the groups pick from them by position."""
        topology = CADWORKBENCH_MT_modify.topology_commands(context)
        surface = CADWORKBENCH_MT_modify.surface_commands(context)
        body = CADWORKBENCH_MT_modify.body_commands(context)
        # topology: Fillet, Push, Chamfer, Move Edges, Move Cutout, Extrude, Split Face, Loop Split, Cut / Split Body,
        # Remove Face, Shell, Edges to Curves, Edit Surface, Remove Cut. surface: Loft, Revolve, Patch, Sew, Offset Curve, Thicken, Pipe,
        # Bridge Surface, Subdivision to CAD.
        # body: Mirror, Align, Union, Cut, Intersection, separator, four arrays, Center Origin, Separate.
        return [
            [menu_heading("Edges & Faces"), *topology[:8], topology[9], topology[13],
             menu_heading("Solid"), topology[10], topology[8]],
            [menu_heading("Surfaces"), *surface[:4], surface[7], surface[8], topology[12], surface[5], surface[6],
             menu_heading("Curves"), surface[4], topology[11]],
            [menu_heading("Transform"), *body[:2], body[10], menu_heading("Boolean"), *body[2:5],
             menu_heading("Array"), *body[6:10], body[11]],
        ]

    @staticmethod
    def commands(context):
        first, second, third = CADWORKBENCH_MT_modify.column_groups(context)
        return [*first, *second, *third]

    def draw(self, context):
        draw_native_menu(self.layout, self.commands(context))


class CADWORKBENCH_MT_select(bpy.types.Menu):
    bl_label = "Select"

    @staticmethod
    def commands(context):
        selection = context.window_manager.cad_workbench_selection
        is_active = selection.body == context.active_object and cad_interaction.is_body(selection.body)
        commands = [menu_heading("Selection Mode")]
        commands += [MenuCommand(label, "cad_workbench.selection_mode",
                                 cad_interaction.MODE_ICONS.get(mode, "RESTRICT_SELECT_OFF"), {"mode": mode})
                     for mode, label, _ in cad_interaction.MODES]
        commands.append(None)
        commands.append(menu_heading("Select Related"))
        for mode, label, _ in cad_interaction.GROUP_SELECTION_MODES:
            edge = mode in cad_interaction.EDGE_GROUP_MODES
            reference = selection.edge_indices if edge else selection.face_indices
            icon = "EDGESEL" if edge or mode == "FACE_BOUNDARIES" else "FACESEL"
            commands.append(MenuCommand(label, "cad_workbench.select_group", icon, {"mode": mode},
                                        enabled=is_active and bool(reference)))
        return commands

    def draw(self, context):
        draw_native_menu(self.layout, self.commands(context))


class CADWORKBENCH_MT_step(bpy.types.Menu):
    bl_label = "STEP"

    @staticmethod
    def commands(context):
        return [MenuCommand("Import STEP", "cad_workbench.import_step", "IMPORT"),
                MenuCommand("Export STEP", "cad_workbench.export_step", "EXPORT")]

    def draw(self, context):
        draw_native_menu(self.layout, self.commands(context))


VIEW_MODES = (
    ("SOLID", "Solid", "Show shaded CAD faces and edges", "SHADING_SOLID"),
    ("XRAY", "Transparent", "See through shaded CAD faces", "XRAY"),
    ("WIRE", "Wireframe", "Show front and rear CAD edges without filled faces", "SHADING_WIRE"),
)


def current_view_mode(context):
    """The mode the header, the Display menu and the Z pie mark. None in Blender's Material Preview and Rendered."""
    if context.space_data.shading.type in {"MATERIAL", "RENDERED"}:
        return None
    if cad_interaction.wireframe_view(context):
        return "WIRE"
    return "XRAY" if cad_interaction.transparent_view(context) else "SOLID"


class CADWORKBENCH_OT_view_mode(bpy.types.Operator):
    bl_idname = "cad_workbench.view_mode"
    bl_label = "CAD Display"
    mode: EnumProperty(items=[(mode, label, description) for mode, label, description, _ in VIEW_MODES],
                       options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, properties):
        return next(description for mode, _, description, _ in VIEW_MODES if properties.mode == mode)

    @classmethod
    def poll(cls, context):
        return cad_interaction.in_workspace(context) and context.area is not None and context.area.type == "VIEW_3D"

    def execute(self, context):
        shading = context.space_data.shading
        shading.type = "WIREFRAME" if self.mode == "WIRE" else "SOLID"
        shading.show_xray = self.mode == "XRAY"
        context.area.tag_redraw()
        return {"FINISHED"}


LIGHT_MODES = (
    ("STUDIO", "Studio", "Light CAD bodies with the studio light", "LIGHT"),
    ("MATCAP", "MatCap", "Show CAD bodies with the MatCap chosen last. Pick another one in Blender's Viewport Shading > "
     "Lighting", "MATSHADERBALL"),
)


class CADWORKBENCH_OT_view_light(bpy.types.Operator):
    bl_idname = "cad_workbench.view_light"
    bl_label = "CAD Lighting"
    light: EnumProperty(items=[item[:3] for item in LIGHT_MODES], options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, properties):
        return next(description for light, _, description, _ in LIGHT_MODES if properties.light == light)

    @classmethod
    def poll(cls, context):
        return CADWORKBENCH_OT_view_mode.poll(context)

    def execute(self, context):
        shading = context.space_data.shading
        if shading.type != "SOLID":   # only Solid and Transparent are lit this way
            shading.type = "SOLID"
            shading.show_xray = False
        shading.light = self.light
        context.area.tag_redraw()
        return {"FINISHED"}


class CADWORKBENCH_MT_display(bpy.types.Menu):
    bl_label = "Display"

    @staticmethod
    def commands(context):
        current = current_view_mode(context)
        return [*(MenuCommand(label, "cad_workbench.view_mode", "CHECKMARK" if current == mode else icon, {"mode": mode})
                  for mode, label, _, icon in VIEW_MODES),
                MenuCommand("Show CAD Edges", "wm.context_toggle",
                            "CHECKBOX_HLT" if context.scene.cad_workbench_show_edges else "CHECKBOX_DEHLT",
                            {"data_path": "scene.cad_workbench_show_edges"}, current != "WIRE"),
                MenuCommand("Show Hidden Curves", "wm.context_toggle",
                            "CHECKBOX_HLT" if context.scene.cad_workbench_show_hidden_curves else "CHECKBOX_DEHLT",
                            {"data_path": "scene.cad_workbench_show_hidden_curves"}, current != "WIRE"),
                MenuCommand("Show Engine Mesh", "wm.context_toggle",
                            "CHECKBOX_HLT" if context.scene.cad_workbench_show_mesh else "CHECKBOX_DEHLT",
                            {"data_path": "scene.cad_workbench_show_mesh"})]

    def draw(self, context):
        draw_native_menu(self.layout, self.commands(context))


class CADWORKBENCH_MT_display_pie(bpy.types.Menu):
    """Z in the CAD workspace: the header's display buttons and Studio / MatCap, nothing else.
    Elsewhere, and in Edit Mode, poll fails and Z opens Blender's own shading pie."""
    bl_label = "CAD Display"

    @classmethod
    def poll(cls, context):
        return CADWORKBENCH_OT_view_mode.poll(context) and context.mode == "OBJECT"

    def draw(self, context):
        current = current_view_mode(context)
        modes = {mode: (label, icon) for mode, label, _, icon in VIEW_MODES}
        pie = self.layout.menu_pie()
        # Left, right, bottom, top, then top left and top right. Wireframe and Solid stay where Blender's pie has them.
        for mode in ("WIRE", "SOLID", "XRAY"):
            label, icon = modes[mode]
            pie.operator("cad_workbench.view_mode", text=label, icon=icon, depress=current == mode).mode = mode
        edges = pie
        if current == "WIRE":   # wireframe always shows the edges
            edges = pie.row()
            edges.enabled = False
        edges.prop(context.scene, "cad_workbench_show_edges", text="Show CAD Edges", icon="EDGESEL", toggle=True)
        shading = context.space_data.shading
        for light, label, _, icon in LIGHT_MODES:
            pie.operator("cad_workbench.view_light", text=label, icon=icon,
                         depress=shading.type == "SOLID" and shading.light == light).light = light


class CADWORKBENCH_MT_sketch_actions(bpy.types.Menu):
    bl_label = "Sketch Tools"

    @staticmethod
    def commands(context):
        commands = [tangent_arc_command(), *(command for command in CADWORKBENCH_MT_curves.commands(context)
                    if command and command.operator in {"cad_workbench.trim_curve", "cad_workbench.offset_curve",
                                                        "cad_workbench.extrude_sketch_region",
                                                        "cad_workbench.spiral"})]
        if bpy.ops.cad_workbench.move_curve_point.poll():
            commands.insert(0, MenuCommand("Move Curve Point (G)", "cad_workbench.move_curve_point", "EMPTY_ARROWS"))
            if sum(map(len, context.window_manager.cad_workbench_selection.points_by_curve.values())) > 1:
                commands.insert(1, MenuCommand("Scale Curve Points (S)", "cad_workbench.scale_curve_points", "FULLSCREEN_ENTER"))
        elif bpy.ops.cad_workbench.move_body.poll():
            commands.insert(0, MenuCommand("Move Curve (G)", "cad_workbench.move_body", "EMPTY_ARROWS"))
        if (numbers := numbers_command()).enabled:
            commands.insert(1, numbers)
        return [*commands, None, *CADWORKBENCH_MT_display.commands(context)]

    def draw(self, context):
        draw_native_menu(self.layout, self.commands(context))


class CADWORKBENCH_MT_context_actions(bpy.types.Menu):
    bl_label = "Object Actions"

    @staticmethod
    def commands(context):
        obj = context.active_object
        if subd_body.available(context):
            return [MenuCommand("Subdivision to CAD", "cad_workbench.subdivision_body", "MOD_SUBSURF")]
        if curves.is_profile(obj) or (obj and curves.REGION_KEY in obj):
            commands = [command for command in CADWORKBENCH_MT_curves.commands(context)
                        if command and not command.heading and command.operator != "cad_workbench.curve"]
            if curves.is_profile(obj) and curves.CIRCLE_KEY in obj:
                commands.insert(0, MenuCommand("Circle Radius", "cad_workbench.curve", "CURVE_BEZCIRCLE",
                                               {"kind": "CIRCLE", "target": obj.name}))
            commands.extend(command for command in CADWORKBENCH_MT_modify.surface_commands(context)
                            if command.enabled and command.operator != "cad_workbench.offset_curve")
            if (numbers := numbers_command()).enabled:
                commands.insert(0, numbers)
            return commands
        elif obj is not None and obj.select_get() and cad_interaction.is_body(obj):
            commands = [command for command in CADWORKBENCH_MT_modify.topology_commands(context) if command.enabled]
            commands.extend(command for command in CADWORKBENCH_MT_modify.surface_commands(context) if command.enabled)
            if sketch_editor.selected_workplane(context):
                commands.append(MenuCommand("Sketch on Face", "cad_workbench.edit_sketch", "FACESEL", {"on_face": True}))
            commands.append(MenuCommand("Mirror (M)", "cad_workbench.mirror", "MOD_MIRROR"))
            from . import mirror

            if mirror.MIRROR_KEY in obj and mirror.settings_of(obj)["mode"] != "MERGE":
                commands.append(MenuCommand("Mirror Settings", "cad_workbench.mirror", "MOD_MIRROR",
                                            {"target": obj.name}))
            halves = mirror.halves_to_join(context)
            if len(halves) == 1:
                commands.append(MenuCommand("Apply Mirror (J)", "cad_workbench.mirror_apply", "CHECKMARK",
                                            {"target": halves[0].name}))
            if len([item for item in context.selected_objects if cad_interaction.is_body(item)]) >= 2:
                commands.extend(command for command in CADWORKBENCH_MT_modify.commands(context)
                                if command and command.operator == "cad_workbench.boolean")
            if bpy.ops.cad_workbench.move_vertex.poll():
                commands.append(context_quick_action(context))
            if subd_body.editable_steps(context):
                commands.append(MenuCommand("Edit Mesh", "cad_workbench.subdivision_edit", "EDITMODE_HLT"))
            if bpy.ops.cad_workbench.separate_bodies.poll():
                commands.append(MenuCommand("Separate Bodies", "cad_workbench.separate_bodies", "OUTLINER_OB_EMPTY"))
            commands.extend((MenuCommand("Move CAD (G)", "cad_workbench.move_body", "EMPTY_ARROWS",
                                         enabled=bpy.ops.cad_workbench.move_body.poll()),
                             MenuCommand("Rotate CAD (R)", "cad_workbench.rotate_body", "CON_ROTLIKE",
                                         enabled=bpy.ops.cad_workbench.rotate_body.poll()),
                             MenuCommand("Transform CAD (G, N)", "cad_workbench.move_body", "PREFERENCES",
                                         {"numbers": True}, bpy.ops.cad_workbench.move_body.poll()),
                             MenuCommand("Duplicate CAD (Shift+D)", "cad_workbench.duplicate_body", "DUPLICATE",
                                         enabled=bpy.ops.cad_workbench.duplicate_body.poll()),
                             MenuCommand("Align by Surface", "cad_workbench.align_by_surface", "FACESEL",
                                         enabled=bpy.ops.cad_workbench.align_by_surface.poll()),
                             MenuCommand("Measure (Shift+M)", "cad_workbench.measure", "DRIVER_DISTANCE"),
                             MenuCommand("Frame CAD Object", "cad_workbench.frame", "VIEWZOOM"),
                             MenuCommand("Create Mesh Copy", "cad_workbench.mesh_copy", "MESH_DATA")))
            return commands
        return []

    def draw(self, context):
        draw_native_menu(self.layout, self.commands(context))


def numbers_command():
    """The panel with exact X / Y / Z for the picked curve points or the selected curves."""
    points = bpy.ops.cad_workbench.move_curve_point.poll()
    return MenuCommand("Move by Numbers (G, N)", f"cad_workbench.{'move_curve_point' if points else 'move_body'}",
                       "PREFERENCES", {"numbers": True}, points or bpy.ops.cad_workbench.move_body.poll())


def context_quick_action(context):
    if bpy.ops.cad_workbench.move_curve_point.poll():
        return MenuCommand("Move Curve Point (G)", "cad_workbench.move_curve_point", "EMPTY_ARROWS")
    if bpy.ops.cad_workbench.move_vertex.poll():
        return MenuCommand("Move Vertex (G)", "cad_workbench.move_vertex", "VERTEXSEL")
    obj = context.active_object
    if obj is not None and obj.select_get() and cad_interaction.is_body(obj):
        feature = direct_features.selected_feature(context)
        operator = ("cad_workbench.direct_feature" if feature in {"FILLET", "EDIT_FILLET"} else
                    "cad_workbench.edit_surface" if surface_edit.selected_face(context) else "cad_workbench.move_body")
        if operator == "cad_workbench.move_body":
            return MenuCommand("Move CAD (G)", operator, "EMPTY_ARROWS", enabled=bpy.ops.cad_workbench.move_body.poll())
        return next(command for command in CADWORKBENCH_MT_modify.topology_commands(context)
                    if command.operator == operator and command.enabled)
    return MenuCommand("Edit Sketch", "cad_workbench.edit_sketch", "CURVE_BEZCURVE")


class CADWORKBENCH_MT_context(bpy.types.Menu):
    bl_label = "CAD"

    @staticmethod
    def entries(context):
        if sketch_editor.session(context) is not None:
            commands = CADWORKBENCH_MT_curves.commands(context)
            shapes = [command for command in commands if command and command.operator == "cad_workbench.curve"
                      and not command.properties.get("tangent")]
            done = next(command for command in commands if command and command.operator == "cad_workbench.finish_sketch")
            return [*((command, command.icon) for command in (shapes[0], shapes[1], done, *shapes[2:])),
                    (CADWORKBENCH_MT_sketch_actions, "TOOL_SETTINGS")]
        quick = context_quick_action(context)
        obj = context.active_object
        actions = (obj is not None and obj.select_get() and cad_interaction.is_cad(obj)) or subd_body.available(context)
        return [(CADWORKBENCH_MT_primitives, "MESH_CUBE"), (CADWORKBENCH_MT_curves, "CURVE_DATA"),
                (CADWORKBENCH_MT_select, "RESTRICT_SELECT_OFF"), (CADWORKBENCH_MT_modify, "MODIFIER"),
                (CADWORKBENCH_MT_display, "SHADING_SOLID"), (quick if quick.enabled else None, quick.icon),
                (CADWORKBENCH_MT_step, "FILE"), (CADWORKBENCH_MT_context_actions if actions else None, "OBJECT_DATA")]

    def draw(self, context):
        pie = self.layout.menu_pie()
        pie.operator_context = "INVOKE_REGION_WIN"
        for entry, icon in self.entries(context):
            if entry is None:
                pie.separator()
            elif isinstance(entry, MenuCommand):
                draw_menu_command(pie, entry)
            else:
                pie.menu(entry.__name__, icon=icon)


PIE_SLOTS = (("4", -1, 0), ("6", 1, 0), ("2", 0, -1), ("8", 0, 1),
             ("7", -1, 1), ("9", 1, 1), ("1", -1, -1), ("3", 1, -1))


def context_pie_layout(context, origin):
    left, bottom, right, top = context_pie_bounds(context)
    scale = min(panel_scale(context), (right - left) / 820, (top - bottom) / 490)
    center_x = max(left + 407 * scale, min(origin[0], right - 407 * scale))
    center_y = max(bottom + 234 * scale, min(origin[1], top - 234 * scale))
    buttons = []
    for (key, dx, dy), (entry, icon) in zip(PIE_SLOTS, CADWORKBENCH_MT_context.entries(context)):
        if entry is not None:
            x = center_x + dx * (103 if dy else 135) * scale
            y = center_y + dy * (61 if dx else 108) * scale
            buttons.append((key, dx, dy, entry, icon, (x - 67 * scale, y - 15 * scale, 134 * scale, 30 * scale)))
    return scale, buttons


def context_pie_bounds(context):
    region = context.region
    ui = panel_scale(context)
    left, right = 6 * ui, region.width - 6 * ui
    for panel in context.area.regions:
        if panel.width <= 1:
            continue
        if panel.type == "TOOLS" and context.space_data.show_region_toolbar:
            left = max(left, panel.x + panel.width - region.x + 6 * ui)
        if panel.type == "UI" and context.space_data.show_region_ui:
            right = min(right, panel.x - region.x - 6 * ui)
    if context.space_data.show_gizmo_navigate:
        right -= 30 * ui
    if right - left < region.width / 2:
        left, right = 6 * ui, region.width - 6 * ui
    return left, 6 * ui, right, region.height - 8 * ui


def context_pie_submenu(context, scale, buttons, opened):
    if opened is None:
        return None
    _, dx, dy, menu, _, (x, y, w, h) = opened
    commands = menu.commands(context)
    if not commands:
        return None
    left, right = min(item[-1][0] for item in buttons), max(item[-1][0] + item[-1][2] for item in buttons)
    bottom, top = min(item[-1][1] for item in buttons), max(item[-1][1] + item[-1][3] for item in buttons)
    pad, gap = 5 * scale, 6 * scale
    min_x, min_y, max_x, max_y = context_pie_bounds(context)
    width, height = max_x - min_x, max_y - min_y
    column_width, row_height = 188 * scale, 23 * scale
    available = (max_y - top - gap if dy > 0 else bottom - min_y - gap) - 2 * pad if not dx else height - 2 * pad
    rows_per_column = max(1, int(available // row_height))
    columns = (len(commands) + rows_per_column - 1) // rows_per_column
    rows_per_column = (len(commands) + columns - 1) // columns
    if dx:
        max_width = left - min_x - gap if dx < 0 else max_x - right - gap
        columns, rows_per_column = 1, len(commands)
        column_width = min(column_width, max_width - 2 * pad)
        row_height = min(row_height, available / rows_per_column)
    else:
        column_width = min(column_width, (width - 4 * pad) / columns)
    full_w, full_h = columns * column_width + 2 * pad, rows_per_column * row_height + 2 * pad
    if dx:
        x = left - full_w - gap if dx < 0 else right + gap
        y = max(min_y, min(y + h / 2 - full_h / 2, max_y - full_h))
    else:
        x = max(min_x, min(x + w / 2 - full_w / 2, max_x - full_w))
        y = top + gap if dy > 0 else bottom - full_h - gap
    rows = [(command, x + pad + (i // rows_per_column) * column_width,
             y + full_h - pad - (i % rows_per_column + 1) * row_height, column_width, row_height)
            for i, command in enumerate(commands)]
    return (x, y, full_w, full_h), rows


class CADWORKBENCH_OT_context_menu(bpy.types.Operator):
    bl_idname = "cad_workbench.context_menu"
    bl_label = "CAD Context Menu"
    bl_options = {"INTERNAL", "BLOCKING"}

    @classmethod
    def poll(cls, context):
        return dock_visible(context)

    def invoke(self, context, event):
        if menu_is_open(context):
            bpy.ops.cad_workbench.close_dock()
        self.area, self.region = context.area, context.region
        self.origin = self.opened = self.pressed = None
        self.cursor = (event.mouse_region_x, event.mouse_region_y)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def cancel(self, context):
        _context_pies.pop(self.region.as_pointer(), None)
        self.area.tag_redraw()

    def modal(self, context, event):
        if context.area != self.area or not dock_visible(context) or event.type == "ESC":
            self.cancel(context)
            return {"CANCELLED"}
        self.cursor = (event.mouse_x - self.region.x, event.mouse_y - self.region.y)
        if self.origin is None:
            if event.type == "RIGHTMOUSE" and event.value == "RELEASE":
                editing = sketch_editor.session(context)
                if (editing is not None and active_tool_label(context) == "Sketch"
                        and not cad_interaction.sketch_geometry_at(context, Vector(self.cursor), editing)):
                    return bpy.ops.cad_workbench.finish_sketch("EXEC_DEFAULT", True)
                self.origin = self.cursor
                _context_pies[self.region.as_pointer()] = self
                self.area.tag_redraw()
            return {"RUNNING_MODAL"}
        if event.type == "RIGHTMOUSE" and event.value == "PRESS":
            self.cancel(context)
            return {"CANCELLED"}
        scale, buttons = context_pie_layout(context, self.origin)
        opened = next((button for button in buttons if button[0] == self.opened), None)
        popup = context_pie_submenu(context, scale, buttons, opened)
        button = next((item for item in buttons if inside_box(self.cursor, item[-1])), None)
        row = next((command for command, *box in popup[1] if inside_box(self.cursor, box)), None) if popup else None
        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            self.pressed = button or row
        elif event.type == "LEFTMOUSE" and event.value == "RELEASE":
            if self.pressed == (button or row):
                if button is not None and not isinstance(button[3], MenuCommand):
                    self.opened = button[0] if self.opened != button[0] else None
                elif button is not None or row is not None:
                    return self.run(context, button[3] if button is not None else row)
                elif popup is None or not inside_box(self.cursor, popup[0]):
                    self.cancel(context)
                    return {"CANCELLED"}
        elif event.value == "PRESS" and event.type.startswith("NUMPAD_"):
            button = next((item for item in buttons if item[0] == event.type.removeprefix("NUMPAD_")), None)
            if button is not None:
                if isinstance(button[3], MenuCommand):
                    return self.run(context, button[3])
                self.opened = button[0]
        self.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def run(self, context, command):
        if not command.available():
            return {"RUNNING_MODAL"}
        self.cancel(context)
        try:
            run_menu_command(context, command)
        except RuntimeError as error:
            self.report({"WARNING"}, error_text(error))
        return {"FINISHED"}


class CADWORKBENCH_OT_modeling_shortcut(bpy.types.Operator):
    bl_idname = "cad_workbench.modeling_shortcut"
    bl_label = "CAD Modeling Shortcut"
    bl_options = {"INTERNAL"}

    operation: EnumProperty(items=[(kind, name, "") for _, _, kind, name, _ in MODELING_SHORTCUTS])

    @classmethod
    def poll(cls, context):
        return dock_visible(context)

    def invoke(self, context, event):
        operation = self.operation
        if active_tool_label(context) == "Trim":
            return {"CANCELLED"}
        if (operation == "OFFSET" and context.selected_objects
                and not any(map(cad_interaction.is_cad, context.selected_objects))):
            return {"PASS_THROUGH"}   # ordinary Blender objects keep Blender's O (Proportional Editing)
        if operation == "MIRROR":
            return self.mirror(context)
        # J joins whatever is selected: curves into one contour, surfaces into one body. F closes an open curve
        # or connects two picked curve ends; anything else F gets is a boundary to patch.
        curve_tool = ("join_curves" if operation == "SEW" and curves.join_sources(context) else
                      "close_curve" if operation == "PATCH" and curves.close_ends(context) else None)
        if curve_tool is not None:
            if menu_is_open(context):
                bpy.ops.cad_workbench.close_dock()
            return self.start(curve_tool, "EXEC_DEFAULT", True)
        if operation == "SEW" and (outcome := self.join_mirror(context)) is not None:
            return outcome
        if operation == "OFFSET":
            ready = offset_tools.shortcut_ready(context)
        else:
            ready = operation == "TRIM" or surfaces.available(context, operation)
        if not ready:
            info = {"LOFT": surfaces.LOFT_SELECTION, "PATCH": surfaces.PATCH_SELECTION,
                    "OFFSET": "Select a curve, a planar face or edges of a CAD body, then press O to offset."}.get(
                operation, "Select at least two curves with matching ends, two open CAD bodies whose edges meet, "
                "or a half with its Live mirror, then press J.")
            if operation == "PATCH" and sketch_editor.session(context) is not None:
                info = "Pick the two ends of an open curve (Shift-click), or one whole open curve, then press F to close it."
            self.report({"INFO"}, info)
            return {"CANCELLED"}
        if menu_is_open(context):
            bpy.ops.cad_workbench.close_dock()
        operator = next(action for _, _, kind, _, action in MODELING_SHORTCUTS if kind == operation)
        return self.start(operator, "INVOKE_DEFAULT", operation == "PATCH")

    def start(self, operator, *call, **settings):
        """Run a tool. When it refuses the selection, its message is shown as a hint, not as a Python traceback."""
        try:
            outcome = getattr(bpy.ops.cad_workbench, operator)(*call, **settings)
        except RuntimeError as error:
            self.report({"WARNING"}, error_text(error))
            return {"CANCELLED"}
        return {"CANCELLED"} if "CANCELLED" in outcome else {"FINISHED"}

    def join_mirror(self, context):
        """J on a half with a Live or Copy mirror (either half or both picked) merges the two into one body. None when
        the selection is something else; two open halves picked together are sewn like any surfaces."""
        from . import mirror

        found = mirror.halves_to_join(context)
        bodies = [obj for obj in context.selected_objects if cad_interaction.is_body(obj)]
        if not found or len(bodies) > 1 and all(obj.get(surfaces.SURFACE_KEY) for obj in bodies):
            return None
        if len(found) > 1:
            self.report({"INFO"}, "This body has several mirrored copies. Select the copy to merge, then press J.")
            return {"CANCELLED"}
        if menu_is_open(context):
            bpy.ops.cad_workbench.close_dock()
        return self.start("mirror_apply", "EXEC_DEFAULT", True, target=found[0].name, touching=True)

    def mirror(self, context):
        """M mirrors the selected curves, or the active body. With ordinary Blender objects selected the key goes on
        to Blender (Move to Collection)."""
        active, editing = context.active_object, sketch_editor.session(context) is not None
        if mirror_curves.sources(context):
            operator = "mirror_curves"
        elif not editing and cad_interaction.is_body(active) and active.select_get():
            operator = "mirror"
        elif context.selected_objects and not any(map(cad_interaction.is_cad, context.selected_objects)):
            return {"PASS_THROUGH"}
        else:
            self.report({"INFO"}, "Select the curves to mirror, then press M." if editing
                        else "Select curves or a CAD body to mirror, then press M.")
            return {"CANCELLED"}
        if menu_is_open(context):
            bpy.ops.cad_workbench.close_dock()
        return self.start(operator, "INVOKE_DEFAULT")


DOCK_ICONS = {
    CADWORKBENCH_MT_primitives: (
        ((8, 16), (15, 12), (15, 5), (8, 1), (1, 5), (1, 12), (8, 16)),
        ((1, 12), (8, 8), (15, 12)), ((8, 8), (8, 1)),
    ),
    CADWORKBENCH_MT_curves: (
        ((2, 4), (5, 4), (7, 6), (9, 10), (11, 12), (14, 12)),
        ((2, 2), (4, 4), (2, 6), (0, 4), (2, 2)),
        ((14, 10), (16, 12), (14, 14), (12, 12), (14, 10)),
    ),
    CADWORKBENCH_MT_modify: (
        ((1, 12), (5, 12)), ((9, 12), (15, 12)), ((7, 9), (7, 15)),
        ((1, 5), (10, 5)), ((14, 5), (15, 5)), ((12, 2), (12, 8)),
    ),
    CADWORKBENCH_MT_select: (
        ((1, 4), (1, 1), (4, 1)), ((12, 1), (15, 1), (15, 4)),
        ((1, 12), (1, 15), (4, 15)), ((12, 15), (15, 15), (15, 12)),
        ((6, 10), (10, 10), (10, 6), (6, 6), (6, 10)),
    ),
    CADWORKBENCH_MT_step: (
        ((3, 1), (13, 1), (13, 11), (9, 15), (3, 15), (3, 1)),
        ((9, 15), (9, 11), (13, 11)), ((6, 5), (10, 5)), ((6, 8), (10, 8)),
    ),
    # Measure: a dimension line between its two extension lines.
    measure.CADWORKBENCH_OT_measure: (
        ((1, 2), (1, 14)), ((15, 2), (15, 14)), ((1, 9), (15, 9)),
        ((4, 11.5), (1, 9), (4, 6.5)), ((12, 11.5), (15, 9), (12, 6.5)),
    ),
}

def arc_path(x, y, rx, ry, start=0, end=2 * pi):
    return tuple((x + rx * cos(start + (end - start) * step / 16),
                  y + ry * sin(start + (end - start) * step / 16)) for step in range(17))


def radial_dots(count=8, radius=5.6, dot=1.7):
    """Radial Array: copies as short dots spaced evenly round a circle."""
    return tuple(((8 + radius * cos(a) + dot / 2 * sin(a), 8 + radius * sin(a) - dot / 2 * cos(a)),
                  (8 + radius * cos(a) - dot / 2 * sin(a), 8 + radius * sin(a) + dot / 2 * cos(a)))
                 for a in (2 * pi * index / count + pi / 8 for index in range(count)))


def sheet_point(u, v):
    """A bent sheet (two wavy sides) for Array on Surface, u along the wave, v across it."""
    x = 1 + 11 * u + 3 * v
    return x, 2.5 + 11 * v + 2 * sin(pi * (2 * u - 0.5)) * (1 - 0.4 * v)


def control_net():
    """Edit Surface: a face divided by a U/V net, with a control point on each inner crossing."""
    low, high, radius = 4.9, 11.1, 1.7
    lines = [((0.5, 0.5), (15.5, 0.5), (15.5, 15.5), (0.5, 15.5), (0.5, 0.5))]
    for at in (low, high):
        # The net's lines stop at the points, which stay open circles.
        for start, end in ((0.5, low - radius), (low + radius, high - radius), (high + radius, 15.5)):
            lines += [((at, start), (at, end)), ((start, at), (end, at))]
    return (*lines, *(arc_path(u, v, radius, radius) for u in (low, high) for v in (low, high)))


def surface_dots(dot=0.06):
    """Array on Surface: the bent sheet's outline and dots lying on it along its curve."""
    outline = (*(sheet_point(step / 12, 0) for step in range(13)), *(sheet_point(1 - step / 12, 1) for step in range(13)))
    return ((*outline, outline[0]),
            *((sheet_point(u - dot, v), sheet_point(u + dot, v)) for v in (0.33, 0.67) for u in (0.25, 0.5, 0.75)))


def mirror_wings():
    """Mirror: a butterfly, its two wings either side of a dashed axis."""
    wing = ((9.9, 12.2), *arc_path(13, 11.9, 2.4, 2.4, 0.75 * pi, -0.25 * pi), (12.1, 7.6),
            *arc_path(12, 4.3, 2.4, 2.4, 0.25 * pi, -pi))
    return (wing, tuple((16 - x, y) for x, y in wing),
            *(((8, y), (8, y + 2)) for y in (0.5, 4.8, 9.2, 13.5)))


def closing_circle(radius=6.4, end=0.3 * pi, dot=1.1):
    """Close Curve: an open circle, a dot on each of its two ends, and the missing part between them dashed."""
    ends = ((8 + radius * cos(a), 8 + radius * sin(a)) for a in (end, -end))
    return (arc_path(8, 8, radius, radius, end, 2 * pi - end),
            *(arc_path(x, y, size, size) for x, y in ends for size in (dot, dot / 2)),
            *(arc_path(8, 8, radius, radius, a - 0.055 * pi, a + 0.055 * pi) for a in (0.1 * pi, -0.1 * pi)))


TRIM_GLYPH = (
    arc_path(4, 3, 2.5, 2.5), arc_path(12, 3, 2.5, 2.5),
    ((5.5, 5), (14, 15)), ((10.5, 5), (2, 15)),
)
COMMAND_GLYPHS = {
    "MOD_SKIN": (((1, 9), (5, 13), (11, 13), (15, 9)), ((1, 4), (5, 8), (11, 8), (15, 4)),
                 ((1, 4), (1, 9)), ((15, 4), (15, 9))),
    "SURFACE_DATA": (((1, 3), (5, 2), (11, 5), (15, 4), (15, 13), (11, 14), (5, 11), (1, 12), (1, 3)),
                     ((1, 7), (5, 6), (11, 9), (15, 8))),
    "OUTLINER_OB_SURFACE": (((1, 4), (8, 2), (15, 4), (13, 12), (8, 15), (3, 12), (1, 4)),
                           ((3, 9), (8, 7), (13, 9))),
    "AUTOMERGE_ON": (((1, 4), (6, 4), (6, 12), (1, 12), (1, 4)),
                    ((15, 4), (10, 4), (10, 12), (15, 12), (15, 4)), ((6, 8), (10, 8))),
    "MOD_SUBSURF": (((1, 1), (15, 1), (15, 15), (1, 15), (1, 1)), arc_path(8, 8, 5.5, 5.5)),
    "EDITMODE_HLT": (((2, 3), (14, 3), (8, 14), (2, 3)), ((8, 14), (8, 3))),
    "TRASH": (((2, 12), (14, 12)), ((4, 12), (5, 2), (11, 2), (12, 12)), ((6, 12), (6, 15), (10, 15), (10, 12))),
    "MOD_MIRROR": mirror_wings(),
    "DRIVER_DISTANCE": DOCK_ICONS[measure.CADWORKBENCH_OT_measure],
    "MESH_CUBE": DOCK_ICONS[CADWORKBENCH_MT_primitives],
    "MESH_CYLINDER": (arc_path(8, 12, 6, 3), arc_path(8, 4, 6, 3, pi, 2 * pi),
                      ((2, 12), (2, 4)), ((14, 12), (14, 4))),
    "MESH_UVSPHERE": (arc_path(8, 8, 7, 7), arc_path(8, 8, 3.5, 7), ((1, 8), (15, 8))),
    "META_CAPSULE": (arc_path(8, 10, 4, 4, 0, pi), arc_path(8, 6, 4, 4, pi, 2 * pi),
                     ((4, 6), (4, 10)), ((12, 6), (12, 10))),
    "MESH_CONE": (((1, 2), (8, 14), (15, 2), (1, 2)),),
    "CURVE_PATH": (((2, 3), (14, 13)),),
    "IPO_LINEAR": (((1, 3), (6, 11), (10, 6), (15, 14)),),
    "MESH_PLANE": (((1, 3), (15, 3), (15, 13), (1, 13), (1, 3)),),
    "CURVE_BEZCIRCLE": (arc_path(8, 8, 7, 7),),
    "CURVE_NCIRCLE": closing_circle(),     # Close Curve
    "SPHERECURVE": (arc_path(8, 4, 7, 8, 0, pi),),
    "CURVE_BEZCURVE": DOCK_ICONS[CADWORKBENCH_MT_curves],
    "MOD_SCREW": (((8, 1), (8, 16)), ((10, 15), (13, 12), (13, 10), (11, 8)),
                  arc_path(8, 5, 6.5, 3.1, pi, 2.45 * pi), ((11, 6), (9, 8), (12, 9))),
    "MOD_OFFSET": (((2, 3), (7, 8), (2, 13)), ((7, 2), (13, 8), (7, 14))),
    "FORCE_VORTEX": (tuple((8 + 6 * cos(pi * step / 9), 2 + step / 3 + 1.8 * sin(pi * step / 9))
                           for step in range(37)),),
    "SCULPTMODE_HLT": TRIM_GLYPH,
    # Loop Split: a box with a loop running round its faces.
    "MOD_EDGESPLIT": (((1, 4), (11, 4), (11, 14), (1, 14), (1, 4)), ((11, 4), (15, 7), (15, 16), (11, 14)),
                      ((1, 14), (5, 16), (15, 16)), ((6, 4), (6, 14), (10, 16)), ((11, 9), (15, 11.5))),
    "CHECKMARK": (((2, 8), (6, 3), (14, 13)),),
    "CHECKBOX_DEHLT": (((2, 2), (14, 2), (14, 14), (2, 14), (2, 2)),),
    "CHECKBOX_HLT": (((2, 2), (14, 2), (14, 14), (2, 14), (2, 2)), ((4, 8), (7, 5), (12, 11))),
    # Selection modes, like Blender's: a box with the picked part marked (a corner, an edge, the front face,
    # the whole box), and a pointer for Auto.
    "FACESEL": (((2, 2), (12, 2), (14, 5), (14, 14), (4, 14), (2, 11), (2, 2)), ((2, 11), (12, 11), (12, 2)),
                ((4, 5), (6, 3)), ((4, 8), (9, 3)), ((5, 10), (10, 5)), ((8, 10), (10, 8))),
    "VERTEXSEL": (((2, 2), (12, 2), (14, 5), (14, 14), (4, 14), (2, 11), (2, 2)), ((2, 11), (12, 11), (12, 2)),
                  ((0.5, 9.5), (3.5, 9.5), (3.5, 12.5), (0.5, 12.5), (0.5, 9.5))),
    "EDGESEL": (((2, 2), (12, 2), (14, 5), (14, 14), (4, 14), (2, 11), (2, 2)), ((2, 11), (12, 11), (12, 2)),
                ((2, 10), (12, 10)), ((2, 12), (12, 12))),
    "OBJECT_DATAMODE": (((2, 2), (12, 2), (14, 5), (14, 14), (4, 14), (2, 11), (2, 2)), ((2, 11), (12, 11), (12, 2)),
                        ((4, 5), (6, 3)), ((4, 8), (9, 3)), ((5, 10), (10, 5)), ((8, 10), (10, 8)),
                        ((5, 12.5), (11, 12.5)), ((13, 7), (13, 12))),
    "RESTRICT_SELECT_OFF": (((4, 15), (4, 3), (7, 6), (9.5, 1), (11.5, 2), (9, 7), (13, 7), (4, 15)),),
    "EMPTY_ARROWS": (((8, 2), (8, 14)), ((4, 10), (8, 14), (12, 10)), ((2, 2), (14, 2))),
    # Split Curve: a curve with a new point (square) on it and the point's handle line.
    "HANDLE_ALIGNED": (((1, 3), (3.5, 5.2), (6.5, 7.2)), ((9.5, 8.8), (12.5, 10.8), (15, 13)),
                       ((6.5, 6.5), (9.5, 6.5), (9.5, 9.5), (6.5, 9.5), (6.5, 6.5)),
                       ((3, 4.5), (5, 5.7)), ((11, 10.3), (13, 11.5))),
    # Bridge Curve: two edges (thick stubs with end points) joined by a smooth S-shaped bridge.
    "IPO_BEZIER": (((1, 3), (5, 3)), ((1, 2), (1, 4)), ((11, 13), (15, 13)), ((15, 12), (15, 14)),
                   tuple((5 * (1 - s) ** 3 + 27 * (1 - s) ** 2 * s + 21 * (1 - s) * s * s + 11 * s ** 3,
                          3 * (1 - s) ** 3 + 9 * (1 - s) ** 2 * s + 39 * (1 - s) * s * s + 13 * s ** 3)
                         for s in (step / 12 for step in range(13)))),
    # Bridge Surface: a wall and a floor (thick, with end marks) joined by a round.
    "SMOOTHCURVE": (((3, 15), (3, 9)), ((1.5, 9), (4.5, 9)), ((9, 3), (15, 3)), ((9, 1.5), (9, 4.5)),
                    arc_path(9, 9, 6, 6, pi, 1.5 * pi)),
    "MOD_BEVEL": (((2, 1), (2, 8), (3, 11), (5, 13), (8, 14), (15, 14)),),
    # Chamfer Edge: a corner cut off straight.
    "SHARPCURVE": (((2, 1), (2, 8), (8, 14), (15, 14)),),
    # Thicken: a curved sheet with its offset copy and the closed ends between them.
    "MOD_SOLIDIFY": (tuple((x, 6 + 2.5 * sin(pi * (x - 1) / 7)) for x in range(1, 16)),
                     tuple((x, 10 + 2.5 * sin(pi * (x - 1) / 7)) for x in range(1, 16)),
                     ((1, 6), (1, 10)), ((15, 6), (15, 10))),
    # Shell: a hollowed body, open at the top, its wall all round.
    "MOD_WIREFRAME": (((2, 14), (2, 2), (14, 2), (14, 14), (11, 14), (11, 5), (5, 5), (5, 14), (2, 14)),),
    "SELECT_EXTEND": (arc_path(6, 8, 4.5, 5.5), arc_path(10, 8, 4.5, 5.5)),
    # Boolean Cut: a ball with a quarter cut out of it.
    "SELECT_SUBTRACT": (arc_path(8, 8, 6.5, 6.5, pi / 2, 2 * pi), ((14.5, 8), (8, 8), (8, 14.5))),
    "SELECT_INTERSECT": (arc_path(4, 8, 7, 6, -pi / 4, pi / 4),
                         arc_path(12, 8, 7, 6, 3 * pi / 4, 5 * pi / 4)),
    "CURVES": (((2, 3), (5, 8), (10, 8), (14, 13)), ((1, 1), (3, 1)), ((8, 6), (10, 6)), ((13, 15), (15, 15))),
    "MOD_ARRAY": (((2, 2), (5, 2)), ((10, 2), (13, 2)), ((2, 8), (5, 8)), ((10, 8), (13, 8)),
                  ((2, 14), (5, 14)), ((10, 14), (13, 14))),
    "MESH_CIRCLE": radial_dots(),          # Radial Array
    "MESH_GRID": control_net(),            # Edit Surface
    "SURFACE_NSURFACE": surface_dots(),    # Array on Surface
    "FILE_REFRESH": (arc_path(8, 8, 6, 6, 0, 1.8 * pi), ((12, 1), (14, 5), (10, 5))),
    "IMPORT": (((8, 15), (8, 5)), ((4, 9), (8, 5), (12, 9)), ((2, 6), (2, 2), (14, 2), (14, 6))),
    "EXPORT": (((8, 5), (8, 15)), ((4, 11), (8, 15), (12, 11)), ((2, 6), (2, 2), (14, 2), (14, 6))),
    # Edges to Curves: a body corner and the curve copied off its edge.
    "OUTLINER_OB_CURVE": (((2, 2), (2, 9), (8, 9)), ((2, 9), (5, 12)),
                          ((7, 3), (10, 4), (12, 7), (13, 11), (15, 14))),
    # Center Origin: a box with its centre marked.
    "PIVOT_BOUNDBOX": (((2, 2), (14, 2), (14, 14), (2, 14), (2, 2)), ((8, 5), (8, 11)), ((5, 8), (11, 8))),
    # Rebuild Curve: a curve through evenly spaced points.
    "MOD_CURVE": (((1, 4), (5, 10), (10, 11), (15, 6)), ((1, 3), (1, 5)), ((5, 9), (5, 11)), ((10, 10), (10, 12)),
                  ((15, 5), (15, 7))),
}


def draw_tool_header(self, context):
    if cad_interaction.in_workspace(context) and context.mode == "OBJECT":
        cad_interaction.draw_selection_modes(self.layout, context)
        self.layout.separator()
        row = self.layout.row(align=True)
        current = current_view_mode(context)
        for mode, _, _, icon in VIEW_MODES:
            row.operator("cad_workbench.view_mode", text="", icon=icon, depress=current == mode).mode = mode
        edges = row.row()
        edges.enabled = current != "WIRE"
        edges.prop(context.scene, "cad_workbench_show_edges", text="", icon="EDGESEL", toggle=True)
        self.layout.separator()


def set_active_tool(context, label=None):
    if context.area is None:
        return
    key = context.area.as_pointer()
    if label:
        _active_tools[key] = label
    else:
        _active_tools.pop(key, None)
    context.area.tag_redraw()


def active_tool_label(context):
    return _active_tools.get(context.area.as_pointer()) or (
        "Sketch" if sketch_editor.session(context) else "CAD Select" if cad_interaction.face_tool_active(context) else ""
    )


def cad_view_visible(context):
    return bool(
        context.workspace and context.workspace.get(WORKSPACE_KEY)
        and context.area and context.area.type == "VIEW_3D"
        and context.region and context.region.type == "WINDOW"
    )


def dock_visible(context):
    return cad_view_visible(context) and context.mode == "OBJECT"


def dock_buttons(context):
    menus = [CADWORKBENCH_MT_curves]
    if sketch_editor.session(context) is None:
        menus.insert(0, CADWORKBENCH_MT_primitives)
        menus.extend((CADWORKBENCH_MT_modify, CADWORKBENCH_MT_select, CADWORKBENCH_MT_step))
    menus.append(measure.CADWORKBENCH_OT_measure)   # a tool, not a menu: a click starts it
    scale = panel_scale(context)
    height, gap = 28 * scale, 4 * scale
    width = min(106 * scale, (context.region.width - 26 * scale - (len(menus) - 1) * gap) / len(menus))
    if width < 34 * scale or context.region.height < 85 * scale:
        return []
    left = (context.region.width - (len(menus) * width + (len(menus) - 1) * gap)) / 2
    return [
        (menu, left + index * (width + gap), 15 * scale, width, height)
        for index, menu in enumerate(menus)
    ]


def dock_menu_at(context, location):
    if not dock_visible(context):
        return None
    x, y = location
    for menu, left, bottom, width, height in dock_buttons(context):
        if left <= x < left + width and bottom <= y < bottom + height:
            return menu.__name__
    return None


def menu_layout(context):
    key = context.region.as_pointer()
    name = _open_menus.get(key)
    button = next((row for row in dock_buttons(context) if row[0].__name__ == name), None) if name else None
    if button is None:
        return None
    menu, x, y, width, height = button
    scale = panel_scale(context)
    commands = menu.commands(context)
    bottom = y + height + (40 if active_tool_label(context) else 12) * scale
    available = context.region.height - bottom - 14 * scale
    grouped = getattr(menu, "column_groups", None)
    if grouped is not None and context.region.width >= (3 * 176 + 16) * scale:
        # Long menus open as compact side-by-side columns instead of one tall list.
        groups = grouped(context)
        columns, column_size = len(groups), 176
        row_height = min(23 * scale, available / (max(map(len, groups)) + 0.7))
    else:
        row_height = min(27 * scale, available / (len(commands) + 0.7))
        columns = 2 if row_height < 20 * scale and context.region.width >= 412 * scale else 1
        groups = [commands] if columns == 1 else [commands[:(len(commands) + 1) // 2], commands[(len(commands) + 1) // 2:]]
        row_height, column_size = min(27 * scale, available / (len(groups[0]) + 0.7)), 200
    if row_height < 12 * scale:
        return None
    pad = row_height * 0.35
    total_width = min((column_size * columns) * scale, context.region.width - 16 * scale)
    left = max(8 * scale, min(x + width / 2 - total_width / 2, context.region.width - total_width - 8 * scale))
    total_height = row_height * max(map(len, groups)) + 2 * pad
    column_width = (total_width - 2 * pad) / columns
    rows = [
        (command, left + pad + column * column_width, bottom + total_height - pad - (index + 1) * row_height,
         column_width, row_height)
        for column, group in enumerate(groups) for index, command in enumerate(group)
    ]
    return (left, bottom, total_width, total_height), rows


def inside_box(location, box):
    x, y = location
    left, bottom, width, height = box
    return left <= x < left + width and bottom <= y < bottom + height


def corner_buttons(context, count, width=142):
    """Places of the buttons in the lower right corner of the view, from the bottom up."""
    region = context.region
    scale = panel_scale(context)
    width, height, gap = width * scale, 27 * scale, 4 * scale
    right = region.width
    if context.space_data.show_region_ui:
        sidebar = next((item for item in context.area.regions if item.type == "UI"), None)
        if sidebar is not None and sidebar.width > 1:
            right = min(right, sidebar.x - region.x)
    x = right - width - 15 * scale
    buttons = dock_buttons(context) if dock_visible(context) else ()
    bottom = 15 * scale
    if buttons and x < buttons[-1][1] + buttons[-1][3] + 10 * scale:
        bottom = 82 * scale
    if x < 6 * scale or bottom + count * (height + gap) - gap > region.height:
        return ()
    return [(x, bottom + offset * (height + gap), width, height) for offset in range(count)]


def box_controls(context):
    from . import primitive_draw

    options = tuple(reversed(primitive_draw.BOX_OPTIONS))
    return [(*option, bounds) for option, bounds in zip(options, corner_buttons(context, len(options)))]


def subdivision_controls(context):
    """The buttons that stay on screen while a body made from a mesh is picked, or its mesh is edited:
    (operator, its properties, label, key, icon, place)."""
    if not cad_view_visible(context) or not context.space_data.show_gizmo:
        return ()
    if context.mode == "OBJECT" and (menu_is_open(context) or active_tool_label(context) != "CAD Select"):
        return ()
    step = subd_body.live_step(context)
    if step is None:
        return ()
    live = "CHECKBOX_HLT" if subd_body.is_live(step) else "CHECKBOX_DEHLT"
    options = (("object.mode_set", {"mode": "OBJECT"}, "Back to Body", "Tab", "CHECKMARK")
               if context.mode == "EDIT_MESH" else
               ("cad_workbench.subdivision_edit", {"target": step.name}, "Edit Mesh", "Tab", "EDITMODE_HLT"),
               ("cad_workbench.subdivision_live", {"target": step.name}, "Live", "", live))
    return [(*option, bounds) for option, bounds in zip(options, corner_buttons(context, len(options)))]


class CADWORKBENCH_GT_corner_button(bpy.types.Gizmo):
    """Takes the clicks of one button of subdivision_controls. In Edit Mode the tool under the mouse would get them
    before any key map of the add-on; a gizmo comes before every tool."""
    bl_idname = "CADWORKBENCH_GT_corner_button"
    __slots__ = ("place",)

    def draw(self, context):
        pass   # drawn with the dock, so that it looks the same and stays during a drag

    def test_select(self, context, location):
        controls = subdivision_controls(context)
        key = context.region.as_pointer()
        inside = self.place < len(controls) and inside_box(location, controls[self.place][-1])
        hot = _hot_buttons.get(key)
        if inside and hot != self.place:
            _hot_buttons[key] = self.place
            context.region.tag_redraw()
        elif not inside and hot == self.place:
            del _hot_buttons[key]
            context.region.tag_redraw()
        return 0 if inside else -1


class CADWORKBENCH_OT_corner_button(bpy.types.Operator):
    bl_idname = "cad_workbench.corner_button"
    bl_label = "Subdivision Body"
    bl_options = {"INTERNAL"}

    place: IntProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return bool(subdivision_controls(context))

    @classmethod
    def description(cls, context, properties):
        controls = subdivision_controls(context)
        if properties.place >= len(controls):
            return ""
        operator = controls[properties.place][0]
        if operator == "object.mode_set":
            return "Leave the mesh and go back to the body"
        return getattr(subd_body, "CADWORKBENCH_OT_" + operator.partition(".")[2]).bl_description

    def execute(self, context):
        controls = subdivision_controls(context)
        if self.place >= len(controls):
            return {"CANCELLED"}
        operator, values, *_ = controls[self.place]
        group, _, name = operator.partition(".")
        try:
            return getattr(getattr(bpy.ops, group), name)("EXEC_DEFAULT", True, **values)
        except RuntimeError as error:
            self.report({"WARNING"}, error_text(error))
            return {"CANCELLED"}


class CADWORKBENCH_GGT_subdivision(bpy.types.GizmoGroup):
    bl_idname = "CADWORKBENCH_GGT_subdivision"
    bl_label = "Subdivision Body"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_options = {"PERSISTENT"}

    @classmethod
    def poll(cls, context):
        return bool(subdivision_controls(context))

    def setup(self, context):
        for place in range(2):
            gizmo = self.gizmos.new(CADWORKBENCH_GT_corner_button.bl_idname)
            gizmo.place = place
            gizmo.target_set_operator(CADWORKBENCH_OT_corner_button.bl_idname).place = place


def popup_hit(context, location):
    popup = menu_layout(context)
    if popup is None or not inside_box(location, popup[0]):
        return None
    return next((index for index, (_, *box) in enumerate(popup[1]) if inside_box(location, box)), -1)


def menu_is_open(context):
    return bool(context.region and (context.region.as_pointer() in _open_menus
                                    or context.region.as_pointer() in _context_pies))


def dock_action(context, location):
    if not dock_visible(context):
        return None
    button = dock_menu_at(context, location)
    return button if button is not None else popup_hit(context, location)


def error_text(error):
    """The message of an operator called from Python that failed: Blender puts "Error: " in front of it."""
    return str(error).strip().removeprefix("Error: ")


def run_menu_command(context, command):
    if command is None or not command.available():
        return
    _open_menus.pop(context.region.as_pointer(), None)
    undo = command.operator in {"cad_workbench.patch", "cad_workbench.remove_face", "cad_workbench.edit_surface",
                                "cad_workbench.join_curves", "cad_workbench.close_curve", "cad_workbench.edges_to_curves", "cad_workbench.rebuild_points", "cad_workbench.center_curve_origin", "cad_workbench.spline_type", "cad_workbench.scale_curve_points",
                                "cad_workbench.revolve", "cad_workbench.spiral", "cad_workbench.extrude_curve",
                                "cad_workbench.offset_curve", "cad_workbench.thicken", "cad_workbench.shell", "cad_workbench.pipe",
                                "cad_workbench.bridge_curve", "cad_workbench.bridge_surface",
                                "cad_workbench.subdivision_body", "cad_workbench.subdivision_edit"}
    command.action()("INVOKE_DEFAULT", undo, **command.properties)


class CADWORKBENCH_OT_dock_click(bpy.types.Operator):
    bl_idname = "cad_workbench.dock_click"
    bl_label = "Open CAD Tool Menu"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return dock_visible(context)

    def invoke(self, context, event):
        key = context.region.as_pointer()
        action = dock_action(context, (event.mouse_region_x, event.mouse_region_y))
        if action is None:
            if _open_menus.pop(key, None):
                context.region.tag_redraw()
            return {"PASS_THROUGH"}
        self.pressed = action
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type == "ESC":
            return {"CANCELLED"}
        if event.type != "LEFTMOUSE" or event.value != "RELEASE":
            return {"RUNNING_MODAL"}
        action = dock_action(context, (event.mouse_region_x, event.mouse_region_y))
        if action != self.pressed:
            return {"CANCELLED"}
        key = context.region.as_pointer()
        if action == measure.CADWORKBENCH_OT_measure.__name__:
            _open_menus.pop(key, None)
            bpy.ops.cad_workbench.measure("INVOKE_DEFAULT")
        elif isinstance(action, str):
            if _open_menus.get(key) == action:
                _open_menus.pop(key)
            else:
                _open_menus[key] = action
        elif action >= 0:
            try:
                run_menu_command(context, menu_layout(context)[1][action][0])
            except RuntimeError as error:
                self.report({"WARNING"}, error_text(error))
        context.region.tag_redraw()
        return {"FINISHED"}


class CADWORKBENCH_OT_close_dock(bpy.types.Operator):
    bl_idname = "cad_workbench.close_dock"
    bl_label = "Close CAD Tool Menu"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return dock_visible(context) and menu_is_open(context)

    def execute(self, context):
        _open_menus.pop(context.region.as_pointer(), None)
        context.region.tag_redraw()
        return {"FINISHED"}


class CADWORKBENCH_OT_navigate_dock(bpy.types.Operator):
    bl_idname = "cad_workbench.navigate_dock"
    bl_label = "Navigate CAD Tool Menu"
    bl_options = {"INTERNAL"}
    direction: IntProperty(min=-1, max=1)

    @classmethod
    def poll(cls, context):
        return CADWORKBENCH_OT_close_dock.poll(context)

    def execute(self, context):
        popup = menu_layout(context)
        if popup is None:
            return {"CANCELLED"}
        key = context.region.as_pointer()
        rows = popup[1]
        available = [index for index, (command, *_) in enumerate(rows) if command is not None and command.available()]
        if not available:
            return {"CANCELLED"}
        current = _hovered.get(key)
        if self.direction:
            index = available.index(current) if current in available else (-1 if self.direction > 0 else 0)
            _hovered[key] = available[(index + self.direction) % len(available)]
        elif current in available:
            try:
                run_menu_command(context, rows[current][0])
            except RuntimeError as error:
                self.report({"WARNING"}, error_text(error))
        context.region.tag_redraw()
        return {"FINISHED"}


class CADWORKBENCH_OT_dock_hover(bpy.types.Operator):
    bl_idname = "cad_workbench.dock_hover"
    bl_label = "Highlight CAD Tool Menu"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return dock_visible(context)

    def invoke(self, context, event):
        key = context.region.as_pointer()
        menu = dock_action(context, (event.mouse_region_x, event.mouse_region_y))
        if _hovered.get(key) != menu:
            if menu is None:
                _hovered.pop(key, None)
            else:
                _hovered[key] = menu
            context.region.tag_redraw()
        return {"PASS_THROUGH"}


def rounded_rect(shader, x, y, width, height, radius, color):
    corners = ((x + width - radius, y + height - radius), (x + radius, y + height - radius),
               (x + radius, y + radius), (x + width - radius, y + radius))
    perimeter = [
        (cx + radius * cos((corner + step / 6) * pi / 2), cy + radius * sin((corner + step / 6) * pi / 2))
        for corner, (cx, cy) in enumerate(corners)
        for step in range(7)
    ]
    center = (x + width / 2, y + height / 2)
    points = [point for first, second in pairwise([*perimeter, perimeter[0]]) for point in (center, first, second)]
    shader.bind()
    shader.uniform_float("color", color)
    batch_for_shader(shader, "TRIS", {"pos": points}).draw(shader)


def rounded_border(shader, x, y, width, height, radius, thickness, color):
    """Outline of a rounded_rect only, so a translucent background can sit inside it without the border showing through."""
    corners = ((x + width - radius, y + height - radius), (x + radius, y + height - radius),
               (x + radius, y + radius), (x + width - radius, y + radius))
    inner = radius - thickness
    edge = []
    for corner, (cx, cy) in enumerate(corners):
        for step in range(7):
            c, s = cos((corner + step / 6) * pi / 2), sin((corner + step / 6) * pi / 2)
            edge.append(((cx + radius * c, cy + radius * s), (cx + inner * c, cy + inner * s)))
    points = [point for (a, b), (c, d) in pairwise([*edge, edge[0]]) for point in (a, c, d, a, d, b)]
    shader.bind()
    shader.uniform_float("color", color)
    batch_for_shader(shader, "TRIS", {"pos": points}).draw(shader)


# On-screen dimensions (length, angle, radius, array distance): a small translucent panel in the menus' style.
READOUT_TEXT = 10
READOUT_ROW = 17
READOUT_PADDING = 7
READOUT_OPACITY = 0.6
READOUT_GREEN = (0.69, 1.0, 0.30, 1.0)


def readout_size(texts, scale):
    blf.size(0, READOUT_TEXT * scale)
    width = max(blf.dimensions(0, text)[0] for text in texts)
    return width + 2 * READOUT_PADDING * scale, (READOUT_ROW * len(texts) + 2) * scale


def draw_readout(shader, rows, x, y, scale):
    """Dimension rows (text, state) in one panel with its lower left corner at x, y; the text is always opaque.

    States: 'live' follows the mouse, 'active' takes the next typed digit, 'typing' is being typed, 'locked' is fixed,
    'snap' names what the cursor has caught, 'next' is 'active' for a value whose neighbours have panels of their own.
    """
    width, height = readout_size([text for text, _ in rows], scale)
    line = max(1.0, scale)
    rounded_rect(shader, x + line, y + line, width - 2 * line, height - 2 * line, 5 * scale - line,
                 ui_color("background", READOUT_OPACITY * panel_opacity()))
    rounded_border(shader, x, y, width, height, 5 * scale, line, ui_color("border", 0.6 * panel_opacity()))
    digit = blf.dimensions(0, "0")[1]
    text_color = (*ui_color("text")[:3], 1.0)
    for index, (text, state) in enumerate(rows):
        bottom = y + height - scale - READOUT_ROW * scale * (index + 1)
        # A lone value needs no mark for where typing goes; among several the active one is tinted.
        if state in {"typing", "next"} or state == "active" and len(rows) > 1:
            rounded_rect(shader, x + 2 * line, bottom + scale, width - 4 * line, (READOUT_ROW - 2) * scale, 3.5 * scale,
                         ui_color("active", 1.0 if state == "typing" else 0.4))
        blf.color(0, *(READOUT_GREEN if state in {"locked", "snap"} else text_color))
        blf.position(0, x + READOUT_PADDING * scale, bottom + (READOUT_ROW * scale - digit) / 2, 0)
        blf.draw(0, text)
    gpu.state.blend_set("ALPHA")


def draw_dock_lines(shader, paths, x, y, scale, color):
    points = [
        (x + px * scale, y + py * scale)
        for path in paths for start, end in pairwise(path) for px, py in (start, end)
    ]
    shader.bind()
    shader.uniform_float("color", color)
    shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
    shader.uniform_float("lineWidth", 1.5 * scale)
    batch_for_shader(shader, "LINES", {"pos": points}).draw(shader)


def draw_dock():
    context = bpy.context
    if not cad_view_visible(context):
        return
    scale = panel_scale(context)
    color_text = ui_color("text")
    color_icon = (0.67, 0.81, 0.95, 1.0)
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    lines = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    old_blend = gpu.state.blend_get()
    gpu.state.blend_set("ALPHA")
    try:
        width, height = context.region.width, context.region.height
        inset = min(2 * scale, width / 4, height / 4)
        frame = ((inset, inset), (width - inset, inset), (width - inset, height - inset),
                 (inset, height - inset), (inset, inset))
        draw_dock_lines(lines, (frame,), 0, 0, 1, (0.33, 0.69, 0.97, 0.62))
        if dock_visible(context):
            draw_dock_controls(context, shader, lines, scale, color_text, color_icon)
            draw_box_controls(context, shader, lines, scale, color_text, color_icon)
        hot = _hot_buttons.get(context.region.as_pointer())
        for place, (_, _, label, key, icon, bounds) in enumerate(subdivision_controls(context)):
            draw_corner_button(shader, lines, scale, bounds, icon, label, key, color_text, color_icon, hot == place)
        if dock_visible(context):
            if (pie := _context_pies.get(context.region.as_pointer())) is not None:
                draw_context_pie(context, pie, shader, lines, color_text, color_icon)
    finally:
        gpu.state.blend_set(old_blend)


def draw_dock_controls(context, shader, lines, scale, color_text, color_icon):
    buttons = dock_buttons(context)
    if not buttons:
        return
    key = context.region.as_pointer()
    hovered = _hovered.get(key)
    opened = _open_menus.get(key)
    _, x, y, _, height = buttons[0]
    _, last_x, _, last_width, _ = buttons[-1]
    pad = 5 * scale
    width = last_x + last_width - x + 2 * pad
    left, bottom, full_height = x - pad, y - pad, height + 2 * pad

    if buttons:
        rounded_rect(shader, left, bottom - 2 * scale, width, full_height, 12 * scale, (0.01, 0.015, 0.03, 0.24))
        rounded_rect(shader, left, bottom, width, full_height, 12 * scale, ui_color("border", 0.37 * panel_opacity()))
        rounded_rect(shader, left + scale, bottom + scale, width - 2 * scale, full_height - 2 * scale,
                     11 * scale, ui_color("background", 0.89 * panel_opacity()))
        blf.size(0, 11 * scale)
        for menu, x, y, button_width, height in buttons:
            tool = menu is measure.CADWORKBENCH_OT_measure
            active = opened == menu.__name__ or tool and active_tool_label(context) == menu.bl_label
            hot = hovered == menu.__name__
            fill = (ui_color("active", 0.74) if active else ui_color("active", 0.58) if hot
                    else ui_color("button", 0.35))
            rounded_rect(shader, x, y, button_width, height, 8 * scale, fill)
            caption = menu.bl_label if blf.dimensions(0, menu.bl_label)[0] + 44 * scale <= button_width else ""
            label_width = blf.dimensions(0, caption)[0] + 8 * scale if caption else 0
            icon_x = x + (button_width - label_width - 26 * scale) / 2
            mid_y = y + height / 2
            draw_dock_lines(lines, DOCK_ICONS[menu], icon_x, mid_y - 7.2 * scale, 0.9 * scale, color_icon)
            if caption:
                blf.color(0, *color_text)
                blf.position(0, icon_x + 23 * scale, mid_y - 4 * scale, 0)
                blf.draw(0, caption)
                gpu.state.blend_set("ALPHA")
            if not tool:
                draw_dock_lines(lines, (((0, 0), (3, 3), (6, 0)),),
                                icon_x + label_width + 21 * scale, mid_y - scale, scale, color_icon)
        status = active_tool_label(context)
        if status:
            blf.size(0, 11 * scale)
            status_width = blf.dimensions(0, status)[0] + 30 * scale
            status_x = (context.region.width - status_width) / 2
            status_y = bottom + full_height + 7 * scale
            rounded_rect(shader, status_x, status_y, status_width, 22 * scale, 7 * scale, ui_color("background", 0.87 * panel_opacity()))
            rounded_rect(shader, status_x + 9 * scale, status_y + 8 * scale, 6 * scale, 6 * scale,
                         3 * scale, (0.40, 0.76, 0.98, 1.0))
            blf.color(0, *color_text)
            blf.position(0, status_x + 21 * scale, status_y + 7 * scale, 0)
            blf.draw(0, status)
            gpu.state.blend_set("ALPHA")
    if (popup := menu_layout(context)) is not None:
        draw_menu_popup(popup, hovered, shader, lines, scale, color_text, color_icon)


def draw_menu_popup(popup, hovered, shader, lines, scale, color_text, color_icon):
    box, rows = popup
    left, bottom, width, height = box
    rounded_rect(shader, *box, 9 * scale, ui_color("border", 0.74 * panel_opacity()))
    rounded_rect(shader, left + scale, bottom + scale, width - 2 * scale, height - 2 * scale,
                 8 * scale, ui_color("background", 0.99 * panel_opacity()))
    for index, (command, x, y, width, height) in enumerate(rows):
        if command is None:
            draw_dock_lines(lines, (((x + 4 * scale, y + height / 2),
                                     (x + width - 4 * scale, y + height / 2)),),
                            0, 0, 1, (0.56, 0.66, 0.78, 0.24))
            continue
        if command.heading:
            blf.size(0, min(10 * scale, height * 0.5))
            blf.color(0, 0.56, 0.70, 0.86, 1)
            blf.position(0, x + 9 * scale, y + height / 2 - 3.5 * scale, 0)
            blf.draw(0, command.label.upper())
            continue
        enabled = command.available()
        if enabled and index == hovered:
            rounded_rect(shader, x, y + scale, width, height - 2 * scale, 5 * scale, ui_color("active", 0.62))
        blf.size(0, min(12 * scale, height * 0.58))
        icon_scale = min(scale, height / 20)
        label_x = x + 9 * scale
        if (glyph := COMMAND_GLYPHS.get(command.icon)) is not None:
            draw_dock_lines(lines, glyph, label_x, y + height / 2 - 8 * icon_scale, icon_scale,
                            color_icon if enabled else (0.47, 0.56, 0.67, 1))
            label_x += 16 * icon_scale + 8 * scale
        blf.color(0, *(color_text if enabled else (0.53, 0.60, 0.69, 1)))
        blf.position(0, label_x, y + height / 2 - 4 * scale, 0)
        blf.draw(0, command.label)
        gpu.state.blend_set("ALPHA")

def draw_context_pie(context, pie, shader, lines, color_text, color_icon):
    scale, buttons = context_pie_layout(context, pie.origin)
    opened = next((button for button in buttons if pie.opened == button[0]), None)
    for key, _, _, entry, icon, box in buttons:
        x, y, width, height = box
        is_command = isinstance(entry, MenuCommand)
        color = ui_color("active") if pie.opened == key or inside_box(pie.cursor, box) else ui_color("button", 0.97 * panel_opacity())
        rounded_rect(shader, *box, 5 * scale, color)
        if (glyph := COMMAND_GLYPHS.get(icon)) is not None:
            draw_dock_lines(lines, glyph, x + 7 * scale, y + 7 * scale, .9 * scale, color_icon)
        label = entry.label if is_command else entry.bl_label
        label_x = x + (25 if icon in COMMAND_GLYPHS else 9) * scale
        blf.size(0, 11 * scale)
        while blf.dimensions(0, label)[0] > x + width - 17 * scale - label_x and len(label) > 1:
            label = label[:-2] + "…"
        blf.color(0, *(color_text if not is_command or entry.available() else (0.53, 0.60, 0.69, 1)))
        blf.position(0, label_x, y + 10 * scale, 0)
        blf.draw(0, label)
        blf.color(0, *color_icon)
        blf.position(0, x + width - 11 * scale, y + 10 * scale, 0)
        blf.draw(0, key)
        gpu.state.blend_set("ALPHA")
    if (popup := context_pie_submenu(context, scale, buttons, opened)) is not None:
        hovered = next((i for i, (_, *box) in enumerate(popup[1]) if inside_box(pie.cursor, box)), None)
        draw_menu_popup(popup, hovered, shader, lines, scale, color_text, color_icon)


def draw_box_controls(context, shader, lines, scale, color_text, color_icon):
    from . import primitive_draw

    session = primitive_draw.active_box(context)
    if session is None:
        return
    for key, field, label, bounds in box_controls(context):
        icon = "CHECKBOX_HLT" if getattr(session, field) else "CHECKBOX_DEHLT"
        draw_corner_button(shader, lines, scale, bounds, icon, label, key, color_text, color_icon)


def draw_corner_button(shader, lines, scale, bounds, icon, label, key, color_text, color_icon, hot=False):
    x, y, width, height = bounds
    rounded_rect(shader, x, y, width, height, 6 * scale, ui_color("background", 0.99 * panel_opacity()))
    if hot:
        rounded_rect(shader, x, y, width, height, 6 * scale, ui_color("active", 0.58))
    draw_dock_lines(lines, COMMAND_GLYPHS[icon], x + 8 * scale, y + (height - 16 * scale) / 2, scale, color_icon)
    blf.size(0, 11 * scale)
    blf.color(0, *color_text)
    blf.position(0, x + 30 * scale, y + 9 * scale, 0)
    blf.draw(0, label)
    if key:
        blf.color(0, *color_icon)
        blf.position(0, x + width - max(19 * scale, blf.dimensions(0, key)[0] + 11 * scale), y + 9 * scale, 0)
        blf.draw(0, key)
    gpu.state.blend_set("ALPHA")


def configure_owners(workspace):
    owners = workspace.owner_ids
    for owner in list(owners):
        if owner.name != ADDON_ID:
            owners.remove(owner)
    if ADDON_ID not in owners:
        owners.new(ADDON_ID)
    workspace.use_filter_by_owner = True


def configure_viewport(window, area):
    space = area.spaces.active
    space.show_region_ui = True
    space.show_region_tool_header = True
    for kind in ("HEADER", "TOOL_HEADER"):
        region = next((item for item in area.regions if item.type == kind), None)
        if region is not None and region.alignment == "BOTTOM":
            with bpy.context.temp_override(window=window, area=area, region=region):
                if bpy.ops.screen.region_flip.poll():
                    bpy.ops.screen.region_flip()
    area.tag_redraw()


def activate_sidebar(area):
    sidebar = next((item for item in area.regions if item.type == "UI"), None)
    if sidebar is None:
        return True
    try:
        sidebar.active_panel_category = "CAD"
    except (TypeError, AttributeError):
        # Panel categories exist only after Blender draws the sidebar.
        sidebar.tag_redraw()
        return False
    sidebar.tag_redraw()
    return True


def apply_pending_layout():
    manager = bpy.context.window_manager
    if manager is None:
        _pending.clear()
        return None
    for window in tuple(manager.windows):
        state = _pending.get(window.as_pointer())
        if state is None:
            continue
        workspace, attempts, configured = state
        if window.workspace == workspace:
            areas = [area for area in window.screen.areas if area.type == "VIEW_3D"]
            if not configured:
                from . import upgrade_history_visibility

                with bpy.context.temp_override(window=window):
                    upgrade_history_visibility(bpy.context)
                sync_engine()
                configure_owners(workspace)
                for area in areas:
                    configure_viewport(window, area)
                _pending[window.as_pointer()] = workspace, attempts, True
                continue
            ready = [activate_sidebar(area) for area in areas]
            if all(ready):
                _pending.pop(window.as_pointer())
                continue
        if attempts > 1:
            _pending[window.as_pointer()] = workspace, attempts - 1, configured
        else:
            _pending.pop(window.as_pointer())
    live = {window.as_pointer() for window in manager.windows}
    for key in _pending.keys() - live:
        del _pending[key]
    return 0.06 if _pending else None


def any_cad_workspace():
    manager = bpy.context.window_manager
    return manager is not None and any(window.workspace.get(WORKSPACE_KEY) for window in manager.windows)


def watch_engine_workspace():
    if any_cad_workspace():
        sketch_editor.watch_axis_views()
        return 0.15
    release_engine()
    return None


def sync_engine():
    if any_cad_workspace():
        try:
            warm_engine(bpy.context)
        except (ValueError, OSError):
            pass  # The engine check reports a missing or invalid configuration.
        if not bpy.app.timers.is_registered(watch_engine_workspace):
            bpy.app.timers.register(watch_engine_workspace, first_interval=0.25)
    else:
        release_engine()


def request_layout(window, workspace):
    if bpy.app.background:
        return
    _pending[window.as_pointer()] = workspace, 30, False
    if not bpy.app.timers.is_registered(apply_pending_layout):
        bpy.app.timers.register(apply_pending_layout, first_interval=0.02)


def update_active_workspaces():
    manager = bpy.context.window_manager
    areas = []
    if manager is not None:
        for window in manager.windows:
            if window.workspace.get(WORKSPACE_KEY):
                request_layout(window, window.workspace)
                areas.extend(window.screen.areas)
    active_areas = {area.as_pointer() for area in areas}
    active_regions = {region.as_pointer() for area in areas for region in area.regions}
    for state, live in ((_active_tools, active_areas), (_hovered, active_regions), (_open_menus, active_regions)):
        for key in state.keys() - live:
            del state[key]
    snap_state.sync()
    sync_engine()


def subscribe():
    bpy.msgbus.clear_by_owner(_subscriptions)
    bpy.msgbus.subscribe_rna(
        key=(bpy.types.Window, "workspace"), owner=_subscriptions, args=(), notify=update_active_workspaces,
    )
    bpy.msgbus.subscribe_rna(key=(bpy.types.Window, "scene"), owner=_subscriptions, args=(), notify=snap_state.sync)


@persistent
def on_load(_):
    _pending.clear()
    _hovered.clear()
    _active_tools.clear()
    _open_menus.clear()
    _context_pies.clear()
    subscribe()
    update_active_workspaces()
    hide_old_markers()


@persistent
def before_load(_):
    from . import primitive_draw, primitive_handles

    primitive_draw.clear_sessions()
    primitive_handles.clear()
    release_engine()


@persistent
def redraw_outliners_after_undo(_scene):
    manager = bpy.context.window_manager
    if manager is None:
        return
    snap_state.sync()   # undo may return the scene to before CAD saved the user's snapping
    for window in manager.windows:
        if window.workspace.get(WORKSPACE_KEY):
            for area in window.screen.areas:
                if area.type == "OUTLINER":
                    # Undo can invalidate IDs cached in the Outliner tree.
                    area.tag_redraw()


CLASSES = (
    CADWORKBENCH_MT_primitives, CADWORKBENCH_MT_curves, CADWORKBENCH_MT_modify, CADWORKBENCH_MT_select,
    CADWORKBENCH_MT_step, CADWORKBENCH_MT_display, CADWORKBENCH_MT_sketch_actions, CADWORKBENCH_MT_context_actions,
    CADWORKBENCH_OT_view_mode, CADWORKBENCH_OT_view_light, CADWORKBENCH_MT_display_pie, CADWORKBENCH_MT_context, CADWORKBENCH_OT_context_menu, CADWORKBENCH_OT_modeling_shortcut,
    CADWORKBENCH_OT_dock_click, CADWORKBENCH_OT_dock_hover, CADWORKBENCH_OT_close_dock,
    CADWORKBENCH_OT_navigate_dock, CADWORKBENCH_OT_corner_button, CADWORKBENCH_GT_corner_button,
    CADWORKBENCH_GGT_subdivision,
)


def register():
    global _dock_draw_handle, _dock_keymap, _context_keymap, _box_keymap
    bpy.types.Scene.cad_workbench_show_edges = BoolProperty(
        name="Show CAD Edges", default=True,
        description="Show CAD edge lines in shaded views. Selected elements remain highlighted",
    )
    bpy.types.Scene.cad_workbench_show_hidden_curves = BoolProperty(
        name="Show Hidden Curves", default=True,
        description=("Draw sketch curves faintly through the bodies: a curve lying on a face or hidden behind "
                     "a body stays visible"),
    )
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    if not bpy.app.background:
        bpy.types.VIEW3D_HT_tool_header.prepend(draw_tool_header)
        _dock_draw_handle = bpy.types.SpaceView3D.draw_handler_add(draw_dock, (), "WINDOW", "POST_PIXEL")
        keyconfig = bpy.context.window_manager.keyconfigs.addon
        if keyconfig is not None:
            keymap = keyconfig.keymaps.new(name="3D View", space_type="VIEW_3D")
            click = keymap.keymap_items.new(CADWORKBENCH_OT_dock_click.bl_idname, "LEFTMOUSE", "PRESS")
            hover = keymap.keymap_items.new(CADWORKBENCH_OT_dock_hover.bl_idname, "MOUSEMOVE", "ANY", any=True)
            close = keymap.keymap_items.new(CADWORKBENCH_OT_close_dock.bl_idname, "ESC", "PRESS")
            object_mode = keyconfig.keymaps.new(name="Object Mode")
            context_menu = object_mode.keymap_items.new(
                CADWORKBENCH_OT_context_menu.bl_idname, "RIGHTMOUSE", "PRESS", head=True,
            )
            object_shortcuts, view_shortcuts = [], []
            object_shortcuts.append(object_mode.keymap_items.new("cad_workbench.move_body", "G", "PRESS", head=True))
            object_shortcuts.append(object_mode.keymap_items.new("cad_workbench.rotate_body", "R", "PRESS", head=True))
            object_shortcuts.append(object_mode.keymap_items.new("cad_workbench.move_cutout", "G", "PRESS", head=True))
            object_shortcuts.append(object_mode.keymap_items.new("cad_workbench.move_topology", "G", "PRESS", head=True))
            object_shortcuts.append(object_mode.keymap_items.new("cad_workbench.move_vertex", "G", "PRESS", head=True))
            object_shortcuts.append(object_mode.keymap_items.new("cad_workbench.move_curve_point", "G", "PRESS", head=True))
            object_shortcuts.append(object_mode.keymap_items.new("cad_workbench.scale_curve_points", "S", "PRESS", head=True))
            for key in ("X", "DEL"):
                object_shortcuts.append(object_mode.keymap_items.new("cad_workbench.delete_objects", key, "PRESS", head=True))
                # Ahead of Delete: with CAD edges picked, X / Delete removes those cuts, never the whole body.
                object_shortcuts.append(object_mode.keymap_items.new("cad_workbench.remove_cut", key, "PRESS", head=True))
            view_shortcuts.append(keymap.keymap_items.new(
                "cad_workbench.select_curve_points_box", "B", "PRESS", head=True,
            ))
            box_keymap = keyconfig.keymaps.new(name="3D View Tool: Select Box", space_type="VIEW_3D")
            box_items = []
            for shift, ctrl in ((False, False), (True, False), (False, True)):
                item = box_keymap.keymap_items.new(
                    "cad_workbench.select_curve_points_box", "LEFTMOUSE", "CLICK_DRAG",
                    shift=shift, ctrl=ctrl, head=True,
                )
                item.properties.toolbar = True
                box_items.append(item)
            _box_keymap = box_keymap, *box_items
            object_shortcuts.append(object_mode.keymap_items.new(
                "cad_workbench.duplicate_body", "D", "PRESS", shift=True, head=True,
            ))
            object_shortcuts.append(object_mode.keymap_items.new(
                "cad_workbench.bevel_corner", "B", "PRESS", ctrl=True, head=True,
            ))
            remove_face = object_mode.keymap_items.new(
                "cad_workbench.remove_face", "X", "PRESS", shift=True, head=True,
            )
            remove_face.properties.shortcut = True
            object_shortcuts.append(remove_face)
            loop_split = object_mode.keymap_items.new(
                "cad_workbench.loop_split", "R", "PRESS", ctrl=True, head=True,
            )
            loop_split.properties.shortcut = True
            object_shortcuts.append(loop_split)
            view_shortcuts.append(keymap.keymap_items.new(
                "cad_workbench.copy_bodies", "C", "PRESS", ctrl=True, head=True,
            ))
            for key, shift, operation, _, _ in MODELING_SHORTCUTS:
                # Blender's toolbar toggle on T lives in the view keymap.
                shortcut_map = keymap if operation == "TRIM" else object_mode
                item = shortcut_map.keymap_items.new(
                    CADWORKBENCH_OT_modeling_shortcut.bl_idname, key, "PRESS", shift=shift, head=True,
                )
                item.properties.operation = operation
                (view_shortcuts if operation == "TRIM" else object_shortcuts).append(item)
            for key, projection in sketch_editor.PROJECTION_SHORTCUTS.items():
                item = keymap.keymap_items.new("cad_workbench.sketch_projection", key, "PRESS", head=True)
                item.properties.projection = projection
                view_shortcuts.append(item)
            # The menu's poll limits it to the CAD workspace: elsewhere the key goes on to Blender's pie.
            display_pie = keymap.keymap_items.new("wm.call_menu_pie", "Z", "PRESS", head=True)
            display_pie.properties.name = CADWORKBENCH_MT_display_pie.__name__
            view_shortcuts.append(display_pie)
            _context_keymap = object_mode, context_menu, *object_shortcuts
            navigation = []
            for key, direction in (("UP_ARROW", -1), ("DOWN_ARROW", 1), ("RET", 0), ("NUMPAD_ENTER", 0)):
                item = keymap.keymap_items.new(CADWORKBENCH_OT_navigate_dock.bl_idname, key, "PRESS")
                item.properties.direction = direction
                navigation.append(item)
            _dock_keymap = keymap, click, hover, close, *navigation, *view_shortcuts
        subscribe()
        bpy.app.handlers.load_pre.append(before_load)
        bpy.app.handlers.load_post.append(on_load)
        bpy.app.handlers.undo_post.append(redraw_outliners_after_undo)
        bpy.app.handlers.redo_post.append(redraw_outliners_after_undo)
        update_active_workspaces()
        # bpy.data is restricted while add-ons register: the file that is open now gets it a moment later.
        bpy.app.timers.register(hide_old_markers, first_interval=0)


def unregister():
    global _dock_draw_handle, _dock_keymap, _context_keymap, _box_keymap
    del bpy.types.Scene.cad_workbench_show_edges
    del bpy.types.Scene.cad_workbench_show_hidden_curves
    if not bpy.app.background:
        bpy.types.VIEW3D_HT_tool_header.remove(draw_tool_header)
        if _dock_keymap is not None:
            keymap, *items = _dock_keymap
            for item in items:
                keymap.keymap_items.remove(item)
            _dock_keymap = None
        if _context_keymap is not None:
            keymap, *items = _context_keymap
            for item in items:
                keymap.keymap_items.remove(item)
            _context_keymap = None
        if _box_keymap is not None:
            keymap, *items = _box_keymap
            for item in items:
                keymap.keymap_items.remove(item)
            _box_keymap = None
        bpy.types.SpaceView3D.draw_handler_remove(_dock_draw_handle, "WINDOW")
        _dock_draw_handle = None
        bpy.app.handlers.load_pre.remove(before_load)
        bpy.app.handlers.load_post.remove(on_load)
        bpy.app.handlers.undo_post.remove(redraw_outliners_after_undo)
        bpy.app.handlers.redo_post.remove(redraw_outliners_after_undo)
        bpy.msgbus.clear_by_owner(_subscriptions)
        if bpy.app.timers.is_registered(hide_old_markers):
            bpy.app.timers.unregister(hide_old_markers)
        if bpy.app.timers.is_registered(apply_pending_layout):
            bpy.app.timers.unregister(apply_pending_layout)
        if bpy.app.timers.is_registered(watch_engine_workspace):
            bpy.app.timers.unregister(watch_engine_workspace)
    _pending.clear()
    _hovered.clear()
    _active_tools.clear()
    _open_menus.clear()
    _context_pies.clear()
    release_engine()
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
