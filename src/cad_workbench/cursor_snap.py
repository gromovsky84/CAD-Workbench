# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender's 3D cursor snaps to CAD bodies and curves.

view3d.cursor3d reads the depth buffer of Blender's own objects, and the cursor drag snaps to meshes only; CAD bodies
are drawn by the add-on and are invisible to both. The operator here runs ahead of Blender's items for the Cursor tool
and Shift + right-click, takes the point from the CAD geometry under the pointer, and leaves the rest to Blender.
"""

import bpy
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Vector

from . import arrays, cad_interaction, snapping, viewport

TOOL_KEYMAP = "3D View Tool: Cursor"
VIEW_KEYMAP = "3D View"
_keymaps = []


def snap_point(context, event, *, exact=False):
    """(world point, label, face normal or None) on the CAD geometry under the pointer, or None.

    Vertices, edge midpoints and circle centers come first, then edges, face middles and the face itself.
    """
    region, view = context.region, context.region_data
    pixel = Vector((event.mouse_x - region.x, event.mouse_y - region.y))
    if not (0 <= pixel.x < region.width and 0 <= pixel.y < region.height):
        return None
    # Mesh vertices are not candidates (a dense mesh would stall the drag), but meshes still hide what is behind them.
    meshes = [obj for obj in context.visible_objects if obj.type == "MESH" and not cad_interaction.is_cad(obj)]
    hit = snapping.spatial_hit(context, event, exact=exact, exclude=meshes, active=snapping.GEOMETRY_MODES,
                               visible_only=True, include_source=True)
    visibility = snapping.SnapVisibility(context)
    if hit is not None:
        screen = location_3d_to_region_2d(region, view, hit[0])
        if screen is None or not visibility.exposed(hit[3], hit[0], screen):
            hit = None
    origin, ray = visibility.ray(pixel)
    face = visibility.nearest_face(origin, ray, curved=True)
    host = None
    if face is not None:
        _, world, normal, planar, surface = face
        host = planar if planar is not None else surface[0] if surface is not None else None
    normal = normal if host is not None else None
    if (center := arrays.circle_center_snap(context, pixel, (), hit)) is not None:
        return center, "Circle Center", normal
    if hit is not None:
        return hit[0], hit[1], normal
    if host is None:
        return None   # empty space, or a Blender mesh in front
    model = visibility.models[host]
    cast = viewport.ray_cast(host, model, origin, ray)
    if cast is not None:
        middle = arrays.face_center_snap(context, host, model, cast[4], pixel)
        if middle is not None:
            return middle, "Face Center", normal
    if exact and surface is not None and (accurate := snapping.exact_surface(context, surface, world)) is not None:
        world, normal = accurate
    return world, "Face", normal


def over_mesh(context, event):
    """Whether the nearest thing under the pointer is a Blender mesh, not a CAD body."""
    visibility = snapping.SnapVisibility(context)
    pixel = Vector((event.mouse_x - context.region.x, event.mouse_y - context.region.y))
    face = visibility.nearest_face(*visibility.ray(pixel), curved=True)
    return face is not None and face[3] is None and face[4] is None


def native_settings(context, event, keymap_name):
    """Blender's cursor settings (Surface Project, Orientation) for this press; None if Blender has no such shortcut."""
    keymap = context.window_manager.keyconfigs.user.keymaps.find(
        keymap_name, space_type="VIEW_3D", region_type="WINDOW")
    item = next((item for item in keymap.keymap_items if item.idname == "view3d.cursor3d" and item.active
                 and item.type == event.type and item.value == "PRESS" and bool(item.shift) == event.shift),
                None) if keymap is not None else None
    if item is None:
        return None
    properties = item.properties
    if keymap_name == TOOL_KEYMAP:
        tool = context.workspace.tools.from_space_view3d_mode(context.mode, create=False)
        if tool is not None and tool.idname == "builtin.cursor":
            properties = tool.operator_properties("view3d.cursor3d")
    return {"use_depth": properties.use_depth, "orientation": properties.orientation}


class CADWORKBENCH_OT_snap_cursor(bpy.types.Operator):
    bl_idname = "cad_workbench.snap_cursor"
    bl_label = "Set 3D Cursor on CAD Geometry"
    bl_description = ("Place the 3D cursor on CAD vertices, edges, faces and centers; "
                      "hold Alt while dragging to place it freely")
    bl_options = {"INTERNAL"}
    tool: bpy.props.BoolProperty(default=False, options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and cad_interaction.in_workspace(context) and context.region_data is not None

    def invoke(self, context, event):
        from . import cad_ui

        if self.tool:
            if cad_ui.dock_action(context, (event.mouse_region_x, event.mouse_region_y)) is not None:
                bpy.ops.cad_workbench.dock_click("INVOKE_DEFAULT")
                return {"FINISHED"}
            if bpy.ops.cad_workbench.close_dock.poll():
                bpy.ops.cad_workbench.close_dock()
        self.native = native_settings(context, event, TOOL_KEYMAP if self.tool else VIEW_KEYMAP)
        if (self.native is None or not any(cad_interaction.is_cad(obj) for obj in context.visible_objects)
                or over_mesh(context, event)):
            return {"PASS_THROUGH"}
        self.area, self.button = context.area, event.type
        self.start = context.scene.cursor.matrix.copy()
        self.place(context, event)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def place(self, context, event, *, exact=False):
        # Blender places and turns the cursor first, so off the CAD bodies it behaves as it always does.
        bpy.ops.view3d.cursor3d("INVOKE_DEFAULT", **self.native)
        hit = None if event.alt else snap_point(context, event, exact=exact)
        if hit is None:
            snapping.show_axis_cue(context)
        else:
            point, label, normal = hit
            cursor = context.scene.cursor
            if self.native["orientation"] == "GEOM" and normal is not None:
                matrix = normal.to_track_quat("Z", "Y").to_matrix().to_4x4()
                matrix.translation = point
                cursor.matrix = matrix
            else:
                cursor.location = point
            snapping.show_axis_cue(context, point, label)
        context.area.tag_redraw()

    def finish(self, context):
        snapping.show_axis_cue(context)
        self.area.tag_redraw()

    def cancel(self, context):
        context.scene.cursor.matrix = self.start
        self.finish(context)

    def modal(self, context, event):
        stopped = (event.value == "PRESS" and event.type != self.button
                   and event.type in {"ESC", "LEFTMOUSE", "RIGHTMOUSE"})
        if stopped or context.area != self.area or context.region_data is None:
            self.cancel(context)
            return {"CANCELLED"}
        if event.type == self.button and event.value == "RELEASE":
            self.place(context, event, exact=True)
            self.finish(context)
            return {"FINISHED"}
        if event.type in {"MOUSEMOVE", "LEFT_ALT", "RIGHT_ALT"}:
            self.place(context, event)
        return {"RUNNING_MODAL"}


def register():
    bpy.utils.register_class(CADWORKBENCH_OT_snap_cursor)
    keyconfig = None if bpy.app.background else bpy.context.window_manager.keyconfigs.addon
    if keyconfig is None:
        return
    for name, button, shift in ((TOOL_KEYMAP, "LEFTMOUSE", False), (VIEW_KEYMAP, "RIGHTMOUSE", True)):
        keymap = keyconfig.keymaps.new(name=name, space_type="VIEW_3D")
        item = keymap.keymap_items.new(CADWORKBENCH_OT_snap_cursor.bl_idname, button, "PRESS", shift=shift, head=True)
        item.properties.tool = name == TOOL_KEYMAP
        _keymaps.append((keymap, item))


def unregister():
    for keymap, item in _keymaps:
        try:
            keymap.keymap_items.remove(item)
        except (ReferenceError, RuntimeError):
            pass
    _keymaps.clear()
    bpy.utils.unregister_class(CADWORKBENCH_OT_snap_cursor)
