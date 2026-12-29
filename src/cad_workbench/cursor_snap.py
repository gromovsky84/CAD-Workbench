# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender's 3D cursor snaps to CAD bodies and curves.

view3d.cursor3d reads the depth buffer of Blender's own objects, and the cursor drag snaps to meshes only; CAD bodies
are drawn by the add-on and are invisible to both. The operator here runs ahead of Blender's items for the Cursor tool
and Shift + right-click, takes the point from the CAD geometry under the pointer, and leaves the rest to Blender.

Blender's Snap pie (Shift + S) knows only whole objects here, so Cursor to Selected went to the body's origin. The pie
of the CAD workspace is the same one, except that both cursor items go to the picked vertices, edges and faces.

Blender paints the cursor before the add-on draws, so a solid body covered it; draw_cursor repeats it on top.
"""

from itertools import pairwise
from math import cos, floor, sin, tau

import bpy
from bpy_extras.view3d_utils import location_3d_to_region_2d
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector
from mathutils.geometry import closest_point_on_tri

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
        _, world, normal, planar, surface, _ = face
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


def cursor_axes(theme):
    """The cursor's cross as (points, colors) of line pairs, one unit long, in the theme's colors like Blender's own."""
    interface, inner = theme.user_interface, (*theme.view_3d.view_overlay[:3], 1.0)
    points, colors = [], []
    for index, color in enumerate((interface.axis_x, interface.axis_y, interface.axis_z)):
        # The negative end is paler and darker.
        negative = [min(max(floor(255 * (0.75 * value + 0.25)) - 60, 0), 255) / 255 for value in color[:3]]
        for sign, tip in ((1, color[:3]), (-1, negative)):
            axis = Vector((0, 0, 0))
            axis[index] = sign
            points += [axis, axis * 0.85, axis * 0.85, axis * 0.25]
            colors += [(*tip, 1.0)] * 2 + [inner] * 2
    return points, colors


def draw_cursor(context):
    """Draw Blender's 3D cursor again, over the CAD bodies, with the same look and size (POST_VIEW)."""
    region, view, overlay = context.region, context.region_data, context.space_data.overlay
    if (view is None or not (overlay.show_overlays and overlay.show_cursor)
            or context.mode.startswith(("PAINT", "SCULPT"))):
        return
    cursor = context.scene.cursor
    pixel = location_3d_to_region_2d(region, view, cursor.location)
    if pixel is None:
        return   # behind the view
    system = context.preferences.system
    unit = round(18 * system.ui_scale) + 2 * system.pixel_size   # Blender's widget unit
    window = view.window_matrix
    depth = -(view.view_matrix @ cursor.location).z if view.is_perspective else 1
    size = unit * depth * 2 / (min(window[0].xyz.length, window[1].xyz.length) * max(region.width, region.height))
    shader = gpu.shader.from_builtin("POLYLINE_FLAT_COLOR")
    points, colors = cursor_axes(context.preferences.themes[0])
    axes = batch_for_shader(shader, "LINES", {"pos": points, "color": colors})
    ring = batch_for_shader(shader, "LINE_STRIP", {
        "pos": [(0.5 * cos(tau * index / 12), 0.5 * sin(tau * index / 12), 0) for index in range(13)],
        "color": [(1, 0, 0, 1) if index % 2 else (1, 1, 1, 1) for index in range(13)],
    })
    gpu.state.depth_test_set("NONE")
    gpu.state.blend_set("ALPHA")
    with gpu.matrix.push_pop(), gpu.matrix.push_pop_projection():
        # The ring always faces the view and sits on a whole pixel, as Blender's does.
        across, up = 2 / region.width, 2 / region.height
        gpu.matrix.load_projection_matrix(Matrix((
            (unit * across, 0, 0, (floor(pixel.x) + 0.5) * across - 1),
            (0, unit * up, 0, (floor(pixel.y) + 0.5) * up - 1), (0, 0, 0, 0), (0, 0, 0, 1))))
        gpu.matrix.load_identity()
        viewport.draw_polyline(shader, ring, None, system.pixel_size)
    with gpu.matrix.push_pop():
        rotation = cursor.matrix.to_quaternion()
        gpu.matrix.multiply_matrix(Matrix.LocRotScale(cursor.location, rotation, Vector((size, size, size))))
        viewport.draw_polyline(shader, axes, None, system.pixel_size)


def edge_middle(lines):
    """The middle (local) of one contour: halfway along a single open edge, the center of anything else."""
    if len(lines) == 1:
        path = lines[0]
        if (path[0] - path[-1]).length > 1e-5 * sum((b - a).length for a, b in pairwise(path)):
            return snapping.path_midpoint(path)
        if (center := viewport.circle_center(path)) is not None:
            return center
    spans = [((a + b) / 2, (b - a).length) for path in lines for a, b in pairwise(path)]
    total = sum(length for _, length in spans)
    return sum((middle * length for middle, length in spans), Vector()) / total if total else lines[0][0].copy()


def contours(lines):
    """The edges grouped into runs that share end points, so a rim split into arcs counts as one contour."""
    size = max((abs(value) for path in lines for point in (path[0], path[-1]) for value in point), default=0)
    reach = max(1e-6, 1e-5 * size)
    groups = []   # (edges, their end points)
    for path in lines:
        run, ends, apart = [path], [path[0], path[-1]], []
        for group in groups:
            if any((a - b).length <= reach for a in (path[0], path[-1]) for b in group[1]):
                run += group[0]
                ends += group[1]
            else:
                apart.append(group)
        groups = [*apart, (run, ends)]
    return [run for run, _ in groups]


def face_middle(context, obj, model, face):
    """The middle (world space) of a face: the center of a flat one, also over a hole in it, the point on the axis of
    one that wraps around (a hole's wall), and the nearest point of the surface for any other curved face."""
    triangles = [tuple(model.vertices[index] for index in triangle)
                 for triangle, owner in zip(model.triangles, model.faces) if owner == face]
    weights = [(b - a).cross(c - a).length for a, b, c in triangles]
    total = sum(weights)
    if not total:
        return None
    center = sum(((a + b + c) * (weight / 3) for (a, b, c), weight in zip(triangles, weights)), Vector()) / total
    flat = face <= len(model.types) and model.types[face - 1] == "Plane"
    if flat or model.extrusion_normal(face) is None:
        return obj.matrix_world @ center
    nearest = min((closest_point_on_tri(center, *triangle) for triangle in triangles),
                  key=lambda point: (point - center).length_squared)
    world = obj.matrix_world @ nearest
    exact = snapping.exact_surface(context, (obj, face), world)
    return exact[0] if exact is not None else world


def picked_elements(context, *, active=False):
    """The picked CAD elements as [(body, kind, numbers)]; with `active`, only the one picked last."""
    picked = cad_interaction.selection_snapshot(context)
    if active:
        index = context.window_manager.cad_workbench_selection.index
        return [(picked.body, picked.kind, (index,))] if picked.body is not None and picked.kind and index else []
    objects = {str(obj.session_uid): obj for obj in picked.objects}
    found = [(objects[uid], kind, numbers) for kind, groups in (("EDGE", picked.edges), ("POINT", picked.points))
             for uid, numbers in groups.items() if uid in objects and numbers]
    if picked.body is not None and picked.faces:
        found.append((picked.body, "FACE", picked.faces))
    return found


def picked_middle(context, *, active=False):
    """The world point in the middle of the picked CAD vertices, edges and faces, or None."""
    points = []
    for obj, kind, numbers in picked_elements(context, active=active):
        model = viewport.geometry(context, obj)
        if model is None:
            continue
        if kind == "POINT":
            points += [obj.matrix_world @ model.points[index - 1] for index in numbers if index <= len(model.points)]
        elif kind == "EDGE":
            lines = [model.edges[index - 1] for index in numbers
                     if index <= len(model.edges) and len(model.edges[index - 1]) > 1]
            points += [obj.matrix_world @ edge_middle(contour) for contour in contours(lines)]
        elif kind == "FACE":
            points += [point for index in numbers
                       if (point := face_middle(context, obj, model, index)) is not None]
    return sum(points, Vector()) / len(points) if points else None


class CADWORKBENCH_OT_cursor_to_picked(bpy.types.Operator):
    bl_idname = "cad_workbench.cursor_to_picked"
    bl_label = "Cursor to Selected"
    bl_options = {"INTERNAL", "UNDO"}
    active: bpy.props.BoolProperty(default=False, options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def description(cls, context, properties):
        if properties.active:
            return "Place the 3D cursor on the CAD vertex, edge or face picked last"
        return "Place the 3D cursor in the middle of the picked CAD vertices, edges or faces"

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and cad_interaction.in_workspace(context)

    def execute(self, context):
        point = picked_middle(context, active=self.active)
        if point is None:
            self.report({"WARNING"}, "Select CAD vertices, edges or faces first")
            return {"CANCELLED"}
        context.scene.cursor.location = point
        return {"FINISHED"}


class CADWORKBENCH_MT_snap_pie(bpy.types.Menu):
    """Shift + S in the CAD workspace: Blender's Snap pie, item for item, with the cursor going to picked CAD elements.
    Elsewhere, and in Edit Mode, poll fails and Shift + S opens Blender's own pie."""
    bl_label = "Snap"

    @classmethod
    def poll(cls, context):
        return CADWORKBENCH_OT_cursor_to_picked.poll(context)

    def draw(self, context):
        pie = self.layout.menu_pie()

        def cursor_item(text, native, active):
            if picked_elements(context, active=active):
                pie.operator("cad_workbench.cursor_to_picked", text=text, icon="CURSOR").active = active
            else:
                pie.operator(native, text=text, icon="CURSOR")

        # Left, right, bottom, top, then the corners: the places Blender's own pie gives them.
        pie.operator("view3d.snap_cursor_to_grid", text="Cursor to Grid", icon="CURSOR")
        pie.operator("view3d.snap_selected_to_grid", text="Selection to Grid", icon="RESTRICT_SELECT_OFF")
        cursor_item("Cursor to Selected", "view3d.snap_cursor_to_selected", False)
        pie.operator("view3d.snap_selected_to_cursor", text="Selection to Cursor",
                     icon="RESTRICT_SELECT_OFF").use_offset = False
        pie.operator("view3d.snap_selected_to_cursor", text="Selection to Cursor (Keep Offset)",
                     icon="RESTRICT_SELECT_OFF").use_offset = True
        pie.operator("view3d.snap_selected_to_active", text="Selection to Active", icon="RESTRICT_SELECT_OFF")
        pie.operator("view3d.snap_cursor_to_center", text="Cursor to World Origin", icon="CURSOR")
        cursor_item("Cursor to Active", "view3d.snap_cursor_to_active", True)


CLASSES = CADWORKBENCH_OT_snap_cursor, CADWORKBENCH_OT_cursor_to_picked, CADWORKBENCH_MT_snap_pie


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    keyconfig = None if bpy.app.background else bpy.context.window_manager.keyconfigs.addon
    if keyconfig is None:
        return
    for name, button, shift in ((TOOL_KEYMAP, "LEFTMOUSE", False), (VIEW_KEYMAP, "RIGHTMOUSE", True)):
        keymap = keyconfig.keymaps.new(name=name, space_type="VIEW_3D")
        item = keymap.keymap_items.new(CADWORKBENCH_OT_snap_cursor.bl_idname, button, "PRESS", shift=shift, head=True)
        item.properties.tool = name == TOOL_KEYMAP
        _keymaps.append((keymap, item))
    # The menu's poll limits it to the CAD workspace: elsewhere the key goes on to Blender's pie.
    keymap = keyconfig.keymaps.new(name=VIEW_KEYMAP, space_type="VIEW_3D")
    item = keymap.keymap_items.new("wm.call_menu_pie", "S", "PRESS", shift=True, head=True)
    item.properties.name = CADWORKBENCH_MT_snap_pie.__name__
    _keymaps.append((keymap, item))


def unregister():
    for keymap, item in _keymaps:
        try:
            keymap.keymap_items.remove(item)
        except (ReferenceError, RuntimeError):
            pass
    _keymaps.clear()
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
