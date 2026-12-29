# SPDX-License-Identifier: GPL-3.0-or-later
"""Subdivision to CAD: a mesh under a Subdivision Surface modifier as an exact CAD body, linked to the mesh.

The body is the first step of its History, like a primitive. Its mesh stays in the scene, hidden; Edit Mesh shows it
at the body, and the body follows every edit. The surface is the limit of the subdivision (subd_patches.py).

In Edit Mode the engine is not needed to see it: refresh_drawn() draws the same surface as a fine mesh on every redraw,
also in the middle of a drag. The exact body is made when the mesh is left, or, when later steps are built on it, each
time the hand rests. A picked vertex or edge of the body is moved through the mesh (move_cage)."""

import hashlib
import json
import time

import bmesh
import bpy
import gpu
import numpy as np
from bpy.props import PointerProperty, StringProperty
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix

from . import (BREP_KEY, apply_solid, cad_interaction, cad_mode, curves, history_consumers, history_highlight,
               history_object, history_upstream, millimeters_per_unit, origin_matrix, rebuild_history, run_engine,
               step_output, draft_meshes, subd_patches, viewport)


KEY = "cad_workbench_subdivision"          # on the body's step: how the mesh lies in it, what it was made from
ERROR_KEY = "cad_workbench_subdivision_error"
CAGE_KEY = "cad_workbench_subdivision_cage"      # on the mesh: its edits are followed
EDITING_KEY = "cad_workbench_subdivision_editing"   # on the mesh while Edit Mesh shows it: its display before
QUIET = 0.15      # seconds without an edit before the body is computed
REST = 0.5        # the same while the mesh is edited: the engine must not start between two drags
MANY = 2000       # faces of a mesh from which on the patches of its quads are joined: each face costs time later
DRAWN_QUADS = 30_000    # of the surface drawn in Edit Mode, at most (or two steps)
CAGE_LINE, CAGE_POINT, CAGE_PICKED = (0.05, 0.07, 0.10, 0.6), (0.05, 0.07, 0.10, 1.0), (1.0, 0.48, 0.12, 1.0)
FLAT = 1e-7       # of its size: a patch this flat is a plane
_changed_at = 0.0
_drafts = set()   # session uids of bodies that show a quick mesh until the edit is over
_drawn = {}       # session uid of a mesh in Edit Mode -> Drawing
_failed = {}      # step session uid -> the mesh state its body could not be made from


class Reshaped(dict):
    """`lost_parts` of a body whose mesh was cut into other faces: later steps find theirs by the nearest place."""


def subdivision_modifier(obj):
    if obj is None or obj.type != "MESH":
        return None
    return next((item for item in obj.modifiers if item.type == "SUBSURF"), None)


def available(context):
    obj = context.active_object
    return (context.mode == "OBJECT" and obj is not None and obj.select_get() and obj.library is None
            and not obj.get(BREP_KEY) and subdivision_modifier(obj) is not None)


def settings_of(step):
    return json.loads(step[KEY])


# ---------------------------------------------------------------- the mesh

def control_mesh(context, obj, modifier):
    """(mesh, function that frees it): what goes into the Subdivision Surface modifier, after those above it."""
    if obj.mode == "EDIT":
        obj.update_from_editmode()
    position = list(obj.modifiers).index(modifier)
    if not any(item.show_viewport for item in obj.modifiers[:position]):
        if obj.mode != "EDIT":
            return obj.data, lambda: None
        mesh = obj.data.copy()   # in Edit Mode the creases of the mesh itself cannot be read
        return mesh, lambda: bpy.data.meshes.remove(mesh)
    copy, data = obj.copy(), obj.data.copy()
    copy.data = data
    for key in [key for key in copy.keys() if key.startswith("cad_workbench_")]:
        del copy[key]
    for item in list(copy.modifiers)[position:]:
        copy.modifiers.remove(item)
    context.scene.collection.objects.link(copy)
    copy.hide_viewport = False
    copy.hide_set(False)
    try:
        context.view_layer.update()
        mesh = bpy.data.meshes.new_from_object(copy.evaluated_get(context.evaluated_depsgraph_get()))
    finally:
        bpy.data.objects.remove(copy, do_unlink=True)
        bpy.data.meshes.remove(data)
    return mesh, lambda: bpy.data.meshes.remove(mesh)


def read_mesh(context, obj):
    """The control mesh as plain arrays: points (scene units, the mesh's own space), faces, sharpness."""
    modifier = subdivision_modifier(obj)
    if modifier is None:
        raise ValueError("The mesh has no Subdivision Surface modifier.")
    if modifier.subdivision_type != "CATMULL_CLARK":
        raise ValueError("Set the Subdivision Surface modifier to Catmull-Clark: Simple does not round the mesh.")
    mesh, free = control_mesh(context, obj, modifier)
    try:
        if not mesh.polygons:
            raise ValueError("The mesh has no faces.")

        def read(items, name, size, kind):
            values = np.empty(len(items) * size, kind)
            items.foreach_get(name, values)
            return values

        points = read(mesh.vertices, "co", 3, np.float32).reshape(-1, 3).astype(float)
        corners = read(mesh.loops, "vertex_index", 1, np.int32)
        sizes = read(mesh.polygons, "loop_total", 1, np.int32)
        edges = read(mesh.edges, "vertices", 2, np.int32).reshape(-1, 2)

        def sharpness(name, count):
            layer = mesh.attributes.get(name) if modifier.use_creases else None
            return subd_patches.SHARP * read(layer.data, "value", 1, np.float32) ** 2 if layer else np.zeros(count)

        return {"points": points, "corners": corners, "sizes": sizes, "edges": edges,
                "edge_sharp": sharpness("crease_edge", len(edges)),
                "vertex_sharp": sharpness("crease_vert", len(points)),
                "keep_corners": modifier.boundary_smooth == "PRESERVE_CORNERS"}
    finally:
        free()


def state_of(data):
    """A short text that is the same as long as the mesh is."""
    digest = hashlib.blake2b(digest_size=16)
    for value in data.values():
        digest.update(np.asarray(value).tobytes())
    return digest.hexdigest()


def converted(data, matrix):
    """(engine request, layout, whether partial creases were approximated). `matrix`: 4 x 4, from the mesh to mm in
    the body's space. Bodies of one layout have the same faces, edges and vertices under the same numbers."""
    points = data["points"] @ matrix[:3, :3].T + matrix[:3, 3]
    faces = np.split(data["corners"], np.cumsum(data["sizes"])[:-1])
    if np.linalg.det(matrix[:3, :3]) < 0:   # mirrored by its scale
        faces = [face[::-1] for face in faces]
    creased = np.flatnonzero(data["edge_sharp"])
    held = np.flatnonzero(data["vertex_sharp"])
    corners = np.flatnonzero(np.bincount(data["corners"]) == 1) if data["keep_corners"] else ()
    parts, approximate = subd_patches.convert(
        points, faces, {tuple(map(int, data["edges"][index])): float(data["edge_sharp"][index]) for index in creased},
        {int(index): float(data["vertex_sharp"][index]) for index in held}, corners, len(faces) > MANY)
    layout = hashlib.blake2b(data["corners"].tobytes() + data["sizes"].tobytes(), digest_size=16)
    layout.update(json.dumps([[len(knots) for patch in part for knots in patch[:2]] for part in parts]).encode())
    request = {"action": "SUBDIVISION", "parts": [[patch_payload(*patch) for patch in part] for part in parts]}
    return request, layout.hexdigest(), approximate


def patch_payload(knots_u, knots_v, poles):
    payload = {"u": knots_u.tolist(), "v": knots_v.tolist(), "poles": poles.tolist()}
    cloud = poles.reshape(-1, 3)
    middle = cloud.mean(axis=0)
    size = np.ptp(cloud, axis=0).max()
    normal = np.linalg.svd(cloud - middle, full_matrices=False)[2][2]
    if np.abs((cloud - middle) @ normal).max() < FLAT * size:
        facing = np.cross(poles[-1, 0] - poles[0, 0], poles[0, -1] - poles[0, 0])
        payload["plane"] = [middle.tolist(), (normal if normal @ facing > 0 else -normal).tolist()]
        payload["straight"] = [bool(straight(side, size)) for side in (poles[:, 0], poles[-1], poles[:, -1], poles[0])]
    return payload


def straight(side, size):
    along = side[-1] - side[0]
    length = np.linalg.norm(along)
    return length > 0 and np.linalg.norm(np.cross(side - side[0], along / length), axis=1).max() < FLAT * size


def placed_matrix(context, step):
    """From the mesh's own space to the space the step is computed in, in mm."""
    matrix = np.array(settings_of(step)["matrix"], dtype=float)
    matrix[:3] *= millimeters_per_unit(context.scene)
    return matrix


# ---------------------------------------------------------------- the link

def cage_of(context, step):
    cage = step.cad_workbench_cage
    return cage if cage is not None and cage.name in context.scene.objects else None


def bodies_of(context, cage):
    return [obj for obj in context.scene.objects if KEY in obj and obj.cad_workbench_cage == cage]


def is_live(step):
    """Whether the body follows its mesh. Switched off, it stays as it is, and catches up when switched on again."""
    return settings_of(step).get("live", True)


def live_step(context):
    """The step the Live button belongs to: of the mesh in Edit Mode, or of the picked body."""
    obj = context.active_object
    if context.mode == "EDIT_MESH":
        steps = bodies_of(context, obj) if obj is not None and CAGE_KEY in obj else []
    else:
        steps = editable_steps(context) if context.mode == "OBJECT" and obj is not None and obj.select_get() else []
    return steps[0] if steps else None


def update_bodies(context, cage):
    """Compute the bodies of an edited mesh and the steps after them again. Returns whether anything changed."""
    data = read_mesh(context, cage)
    state, pending, updated = state_of(data), {}, {}
    for step in bodies_of(context, cage):
        settings = settings_of(step)
        if not settings.get("live", True):
            continue
        if settings["state"] == state:   # as the body was made, perhaps after an edit that failed was undone
            _failed.pop(step.session_uid, None)
            if ERROR_KEY in step:
                del step[ERROR_KEY]
            continue
        if _failed.get(step.session_uid) == state:
            continue
        try:
            request, layout, approximate = converted(data, placed_matrix(context, step))
            with step_output(context, step):
                result = run_engine(context, request)
        except curves.ERRORS:
            _failed[step.session_uid] = state
            raise
        if layout != settings["layout"]:
            result["lost_parts"] = Reshaped()
        pending[step] = result
        updated[step] = {**settings, "state": state, "layout": layout, "approximate": approximate,
                         "joined": len(data["sizes"]) > MANY}
    if not pending:
        return False
    try:
        rebuild_history(context, dict(pending))
    except Exception:
        _failed.update((step.session_uid, state) for step in pending)
        raise
    for step, settings in updated.items():
        step[KEY] = json.dumps(settings)
        _failed.pop(step.session_uid, None)
        lost = sum(pending[step].get("lost_parts", {}).values())
        if lost:
            step[ERROR_KEY] = f"{lost} picked edges or faces are gone from the mesh"
        elif ERROR_KEY in step:
            del step[ERROR_KEY]
    selection = context.window_manager.cad_workbench_selection
    if selection.body is not None and any(step in history_upstream(selection.body) for step in pending):
        cad_interaction.clear_selection(context)
    return True


def follow(context, cage):
    """update_bodies for a timer: what went wrong is kept with the step, for the History panel."""
    try:
        if cage.mode != "EDIT":
            return update_bodies(context, cage)
        with draft_meshes():
            changed = update_bodies(context, cage)
        if changed:
            made = set(bodies_of(context, cage))
            _drafts.update(obj.session_uid for obj in context.scene.objects
                           if obj.get(BREP_KEY) and not made.isdisjoint(history_upstream(obj)))
        return changed
    except (*curves.ERRORS, RuntimeError) as error:
        print(f"CAD Workbench: {cage.name}: the body could not follow the mesh: {error}")
        for step in bodies_of(context, cage):
            step[ERROR_KEY] = str(error)
        return True


def waits(context, cage):
    """Whether the exact bodies can wait until Edit Mode is left: they are drawn without the engine, and no step is
    built on them."""
    if cage.mode != "EDIT" or cage.session_uid not in _drawn or _drawn[cage.session_uid].failed:
        return False
    consumers = history_consumers(context.scene)
    return not any(consumers.get(step) for step in bodies_of(context, cage) if is_live(step))


def transforming(window):
    """Whether a mesh tool is being dragged: the body waits for its end, or each step of the drag would stall."""
    return any(operator.bl_idname.startswith(("TRANSFORM_OT", "MESH_OT")) for operator in window.modal_operators)


def _follow_timer():
    context = bpy.context
    window = next((window for window in context.window_manager.windows if window.screen), None)
    try:
        cages = [obj for obj in context.scene.objects if obj.type == "MESH" and CAGE_KEY in obj]
        quiet = REST if any(cage.mode == "EDIT" for cage in cages) else QUIET
        if time.monotonic() - _changed_at < quiet or window is not None and transforming(window):
            return QUIET
        with context.temp_override(**({"window": window} if window is not None else {})):
            changed = False
            for cage in cages:
                if cage.mode == "EDIT" and EDITING_KEY not in cage and (steps := bodies_of(bpy.context, cage)):
                    # Undo went back into Edit Mode, or the mesh was opened from the Outliner.
                    show_cage(bpy.context, cage, steps[0], shown_body(bpy.context, steps[0]))
                refresh_drawn(bpy.context)
                if not waits(bpy.context, cage):
                    changed |= follow(bpy.context, cage)
                if EDITING_KEY in cage and cage.mode != "EDIT":
                    finish_editing(bpy.context, cage)
                    changed = True
        refresh_drawn(context)
        if changed and window is not None:
            for area in window.screen.areas:
                if area.type == "VIEW_3D":
                    area.tag_redraw()
        return QUIET * 2 if any(EDITING_KEY in cage for cage in cages) else None
    except (ReferenceError, RuntimeError, AttributeError) as error:
        print(f"CAD Workbench: a body could not follow its mesh: {error}")
        return None


def schedule(*_):
    global _changed_at
    _changed_at = time.monotonic()
    if not bpy.app.timers.is_registered(_follow_timer):
        bpy.app.timers.register(_follow_timer, first_interval=QUIET)


@bpy.app.handlers.persistent
def on_edited(_, depsgraph):
    for update in depsgraph.updates:
        if update.is_updated_geometry and isinstance(update.id, bpy.types.Object) and CAGE_KEY in update.id:
            schedule()
            return


@bpy.app.handlers.persistent
def on_restored(*_):
    """After undo, redo and loading: the body and the mesh can come from different moments."""
    _failed.clear()
    for uid in list(_drawn):
        drop_drawing(uid)
    if any(CAGE_KEY in obj for obj in bpy.context.scene.objects):
        schedule()


# ---------------------------------------------------------------- the surface during an edit

class Drawing:
    """What is drawn for a mesh in Edit Mode: its surface in place of the bodies, and the mesh itself over it."""

    def __init__(self):
        self.shape = None      # what `surface` was made for: the faces and creases
        self.surface = None    # subd_patches.Drawn
        self.stamp = None      # what was drawn last
        self.data = None
        self.failed = False
        self.bodies = set()    # session uids of the bodies that show it


def edited_mesh(cage):
    """read_mesh() straight from Edit Mode, also in the middle of a drag; None when modifiers come first."""
    modifier = subdivision_modifier(cage)
    if modifier is None or modifier.subdivision_type != "CATMULL_CLARK":
        return None
    if any(item.show_viewport for item in list(cage.modifiers)[:list(cage.modifiers).index(modifier)]):
        return None
    mesh = bmesh.from_edit_mesh(cage.data)
    if not mesh.faces:
        return None
    mesh.verts.index_update()

    def sharpness(items, name):
        layer = items.layers.float.get(name) if modifier.use_creases else None
        if layer is None:
            return np.zeros(len(items))
        return subd_patches.SHARP * np.array([item[layer] for item in items], np.float32) ** 2

    return {"points": np.array([value for vertex in mesh.verts for value in vertex.co], np.float32)
                      .reshape(-1, 3).astype(float),
            "corners": np.array([corner.vert.index for face in mesh.faces for corner in face.loops], np.int32),
            "sizes": np.array([len(face.loops) for face in mesh.faces], np.int32),
            "edges": np.array([vertex.index for edge in mesh.edges for vertex in edge.verts], np.int32).reshape(-1, 2),
            "edge_sharp": sharpness(mesh.edges, "crease_edge"), "vertex_sharp": sharpness(mesh.verts, "crease_vert"),
            "keep_corners": modifier.boundary_smooth == "PRESERVE_CORNERS"}


def drawn_surface(data, mirrored=False, quads=DRAWN_QUADS):
    """subd_patches.Drawn for a mesh from read_mesh() or edited_mesh()."""
    corners, sizes = data["corners"].astype(np.int64), data["sizes"].astype(np.int64)
    if mirrored:   # each face the other way round, from the same corner
        first = np.repeat(np.cumsum(sizes) - sizes, sizes)
        place = np.arange(len(corners)) - first
        corners = corners[first + (-place) % np.repeat(sizes, sizes)]
    keys = np.unique(subd_patches.edge_key(corners, corners[subd_patches.Topology(corners, sizes).next]))
    edge_sharp, creased = np.zeros(len(keys)), np.flatnonzero(data["edge_sharp"])
    wanted = subd_patches.edge_key(*data["edges"][creased].astype(np.int64).T)
    places = np.minimum(np.searchsorted(keys, wanted), len(keys) - 1)
    found = keys[places] == wanted
    edge_sharp[places[found]] = np.minimum(data["edge_sharp"][creased][found], subd_patches.SHARP)
    vertex_sharp = np.minimum(data["vertex_sharp"], subd_patches.SHARP)
    if data["keep_corners"]:
        vertex_sharp[np.bincount(corners, minlength=len(vertex_sharp)) == 1] = subd_patches.SHARP
    return subd_patches.Drawn(data["points"], corners, sizes, edge_sharp, vertex_sharp, quads)


def drop_drawing(uid):
    drawing = _drawn.pop(uid, None)
    if drawing is not None:
        hide_drawing(drawing)


def hide_drawing(drawing):
    for uid in drawing.bodies:
        viewport.drop_feature_preview(uid)
    drawing.bodies = set()


def refresh_drawn(context):
    """Let the bodies of the mesh in Edit Mode show its surface as it is now. Called on every redraw."""
    cage = context.view_layer.objects.active
    editing = cage is not None and cage.mode == "EDIT" and cage.type == "MESH" and CAGE_KEY in cage
    for uid in list(_drawn):
        if editing and uid == cage.session_uid:
            continue
        other = next((obj for obj in context.scene.objects if obj.session_uid == uid), None)
        if other is None or EDITING_KEY not in other:   # until the timer has made the exact body
            drop_drawing(uid)
    if not editing:
        return
    drawing = _drawn.setdefault(cage.session_uid, Drawing())
    data = edited_mesh(cage)
    drawing.data = data
    if data is None:
        drawing.failed = True
        hide_drawing(drawing)
        return
    steps = bodies_of(context, cage)
    state = state_of(data)
    placement = cage.matrix_world.copy()
    stamp = state, placement, [(step.session_uid, step[KEY]) for step in steps]
    if stamp == drawing.stamp:
        return
    drawing.stamp = stamp
    hide_drawing(drawing)
    changed = [step for step in steps if is_live(step) and settings_of(step)["state"] != state]
    shape = (placement.determinant() < 0, *(data[key].tobytes() for key in ("corners", "sizes", "edges", "edge_sharp",
                                                                            "vertex_sharp")), data["keep_corners"])
    try:
        if shape != drawing.shape:
            drawing.surface, drawing.shape = drawn_surface(data, shape[0]), shape
        drawing.failed = False
    except ValueError:   # the timer lets the History say what is wrong
        drawing.failed, drawing.shape = True, None
        return
    if not changed:
        return
    positions, normals, lines = drawing.surface.surface(data["points"])
    for body in {shown_body(context, step) for step in changed}:
        local = np.array(body.matrix_world.inverted_safe() @ placement)
        turn, shift = local[:3, :3], local[:3, 3]
        turned = normals @ np.linalg.inv(turn) * (-1 if shape[0] else 1)
        turned /= np.maximum(np.linalg.norm(turned, axis=1), 1e-300)[:, None]
        viewport.feature_preview(body, viewport.DrawnSurface(
            positions @ turn.T + shift, turned, drawing.surface.triangles, lines @ turn.T + shift,
            drawing.surface.closed))
        drawing.bodies.add(body.session_uid)


def draw_cage(context, scale):
    """The lines and points of the mesh in Edit Mode over its body: Blender draws its own under the CAD bodies."""
    cage = context.view_layer.objects.active
    drawing = _drawn.get(cage.session_uid) if cage is not None else None
    space = context.space_data
    if (drawing is None or drawing.data is None or cage.mode != "EDIT"
            or not getattr(getattr(space, "overlay", None), "show_overlays", True)):
        return
    mesh, data = bmesh.from_edit_mesh(cage.data), drawing.data
    if len(mesh.verts) != len(data["points"]) or len(mesh.edges) != len(data["edges"]):
        return
    points = data["points"].astype(np.float32)
    picked = np.array([vertex.select for vertex in mesh.verts], bool)
    shown = np.array([not vertex.hide for vertex in mesh.verts], bool)
    lines = np.array([not edge.hide for edge in mesh.edges], bool)
    picked_lines = np.array([edge.select for edge in mesh.edges], bool) & lines
    line_shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    point_shader = gpu.shader.from_builtin("POINT_UNIFORM_COLOR")
    with gpu.matrix.push_pop():
        gpu.matrix.multiply_matrix(cage.matrix_world)
        for chosen, color, width in ((lines & ~picked_lines, CAGE_LINE, 1.2), (picked_lines, CAGE_PICKED, 2.0)):
            if chosen.any():
                batch = batch_for_shader(line_shader, "LINES", {"pos": points[data["edges"][chosen].ravel()]})
                viewport.draw_polyline(line_shader, batch, color, width * scale)
        if not context.tool_settings.mesh_select_mode[0]:
            return
        for chosen, color, size in ((shown & ~picked, CAGE_POINT, 7), (shown & picked, CAGE_PICKED, 9)):
            if chosen.any():
                point_shader.bind()
                point_shader.uniform_float("color", color)
                gpu.state.point_size_set(size * scale)
                batch_for_shader(point_shader, "POINTS", {"pos": points[chosen]}).draw(point_shader)


# ---------------------------------------------------------------- moving the body by its own vertices and edges

def moves_cage(context, obj):
    """Whether picked vertices and edges of this body are moved through its mesh: the body comes straight from it."""
    return obj is not None and KEY in obj and cage_of(context, obj) is not None


def cage_vertices(context, step, points):
    """The vertices of the mesh that hold these points of the body (in its space, scene units)."""
    cage = cage_of(context, step)
    data = read_mesh(context, cage)
    surface = drawn_surface(data, quads=0)
    if len(data["points"]) != len(cage.data.vertices):
        raise ValueError("Modifiers above the Subdivision Surface change the mesh: use History > Edit Mesh.")
    matrix = np.array(origin_matrix(step).inverted_safe() @ Matrix(settings_of(step)["matrix"]))
    places = surface.places() @ matrix[:3, :3].T + matrix[:3, 3]
    used = np.zeros(len(places), bool)
    used[surface.levels[1].topology.corners] = True   # not the loose vertices
    edges, corners = surface.levels[0].topology.edges, data["corners"]
    start = np.cumsum(data["sizes"]) - data["sizes"]
    found = set()
    for point in points:
        distance = np.linalg.norm(places - np.array(point), axis=1)
        index = int(np.argmin(np.where(used, distance, np.inf)))
        if index < len(data["points"]):
            found.add(index)
        elif (index := index - len(data["points"])) < len(edges):
            found.update(edges[index].tolist())
        else:
            index -= len(edges)
            found.update(corners[start[index]:start[index] + data["sizes"][index]].tolist())
    return found


def move_cage(context, step, points, *, release, axis=None):
    """Go to Edit Mesh with the vertices behind these points of the body picked, and move them with the mouse."""
    if not is_live(step):
        raise ValueError("Live is off, so the body does not follow its mesh. Switch Live on to move its points.")
    vertices = cage_vertices(context, step, points)
    cage = cage_of(context, step)
    start_editing(context, step)
    context.tool_settings.mesh_select_mode = (True, False, False)
    mesh = bmesh.from_edit_mesh(cage.data)
    for items in (mesh.faces, mesh.edges, mesh.verts):
        for item in items:
            item.select = False
    mesh.select_history.clear()
    mesh.verts.ensure_lookup_table()
    for index in vertices:
        mesh.verts[index].hide_set(False)
        mesh.verts[index].select = True
    mesh.select_flush_mode()
    bmesh.update_edit_mesh(cage.data, loop_triangles=False, destructive=False)
    context.view_layer.update()
    options = {"constraint_axis": tuple(index == axis for index in range(3))} if axis is not None else {}
    return bpy.ops.transform.translate("INVOKE_DEFAULT", release_confirm=release, orient_type="GLOBAL", **options)


def use_move_tool(context):
    """In Edit Mode of a CAD workspace: move arrows, and a point moves when it is dragged. Another tool the user has
    chosen there stays."""
    if not cad_interaction.in_workspace(context) or bpy.app.background:
        return
    tool = context.workspace.tools.from_space_view3d_mode("EDIT_MESH", create=False)
    if tool is not None and tool.idname != "builtin.select_box":
        return
    area = context.area if context.area is not None and context.area.type == "VIEW_3D" else next(
        (area for area in context.window.screen.areas if area.type == "VIEW_3D"), None)
    if area is None:
        return
    region = next(region for region in area.regions if region.type == "WINDOW")
    try:
        with context.temp_override(area=area, region=region):
            bpy.ops.wm.tool_set_by_id(name="builtin.move")
            bpy.ops.wm.tool_set_by_id(name="builtin.select", as_fallback=True)
    except RuntimeError as error:
        print(f"CAD Workbench: the Move tool could not be chosen: {error}")


# ---------------------------------------------------------------- Edit Mesh

def shown_body(context, step):
    """The finished body the step is part of."""
    root = history_object(context)
    if root is not None and step in history_upstream(root):
        return root
    consumers, seen = history_consumers(context.scene), {step}
    queue = [step]
    while queue:
        node = queue.pop(0)
        if node.visible_get():
            return node
        for user in consumers.get(node, ()):
            if user not in seen:
                seen.add(user)
                queue.append(user)
    return step


def start_editing(context, step):
    cage = cage_of(context, step)
    if cage is None:
        raise ValueError("The mesh of this body was deleted. The body itself stays as it is.")
    if cage.name not in context.view_layer.objects:
        raise ValueError(f"The collection of {cage.name} is excluded from this view layer.")
    body = shown_body(context, step)
    show_cage(context, cage, step, body)
    if not cage.visible_get():
        back_to_body(cage)
        cage.hide_set(True)
        raise ValueError(f"Show the collection of {cage.name} first: its mesh is there.")
    settings = settings_of(step)
    if "joined" not in settings:   # made when patches were always joined: it is made anew on the way back
        step[KEY] = json.dumps({**settings, "state": "", "joined": False})
    _failed.pop(step.session_uid, None)   # a later step that could not follow may have been fixed since
    cad_interaction.clear_selection(context)
    for obj in context.selected_objects:
        obj.select_set(False)
    cage.select_set(True)
    context.view_layer.objects.active = cage
    bpy.ops.object.mode_set(mode="EDIT")
    use_move_tool(context)
    schedule()


def show_cage(context, cage, step, body):
    """Show the mesh where its body is now, as the lines of the control mesh: the body itself shows the surface."""
    frame = history_highlight.history_matrix(body, step) @ origin_matrix(step).inverted_safe()
    modifier = subdivision_modifier(cage)
    cage[EDITING_KEY] = json.dumps({
        "display_type": cage.display_type, "show_in_front": cage.show_in_front,
        "show_in_editmode": modifier.show_in_editmode if modifier else True,
    })
    cage.hide_viewport = False
    cage.hide_set(False)
    cage.display_type, cage.show_in_front = "WIRE", True
    if modifier is not None:
        modifier.show_in_editmode = False
    context.view_layer.update()
    cage.matrix_world = frame @ Matrix(settings_of(step)["matrix"])


def back_to_body(cage):
    """Give the mesh its own display back."""
    before = json.loads(cage[EDITING_KEY])
    cage.display_type, cage.show_in_front = before["display_type"], before["show_in_front"]
    if (modifier := subdivision_modifier(cage)) is not None:
        modifier.show_in_editmode = before["show_in_editmode"]
    del cage[EDITING_KEY]


def finish_editing(context, cage):
    """Hide the mesh again and select the body it belongs to."""
    steps = bodies_of(context, cage)
    viewport.forget(obj for obj in context.scene.objects if obj.session_uid in _drafts)
    _drafts.clear()
    was_active = context.view_layer.objects.active == cage
    back_to_body(cage)
    if not steps:
        return
    cage.hide_set(True)
    if was_active:
        cad_mode.select_body(context, shown_body(context, steps[-1]))


# ---------------------------------------------------------------- operators and panel

class CADWORKBENCH_OT_subdivision_body(bpy.types.Operator):
    bl_idname = "cad_workbench.subdivision_body"
    bl_label = "Subdivision to CAD"
    bl_description = ("Make an exact CAD body of the mesh under its Subdivision Surface modifier. The mesh stays, "
                      "hidden: History > Edit Mesh changes the body and the steps after it")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        if available(context):
            return True
        cls.poll_message_set("Select a mesh with a Subdivision Surface modifier in Object Mode")
        return False

    def execute(self, context):
        cage = context.active_object
        modifier = subdivision_modifier(cage)
        try:
            data = read_mesh(context, cage)
            place, turn, _ = cage.matrix_world.decompose()
            frame = Matrix.LocRotScale(place, turn, None)
            relative = [list(row) for row in frame.inverted() @ cage.matrix_world]
            matrix = np.array(relative)
            matrix[:3] *= millimeters_per_unit(context.scene)
            request, layout, approximate = converted(data, matrix)
            result = run_engine(context, request)
        except (*curves.ERRORS, RuntimeError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        body = apply_solid(context, f"CAD {cage.name}", result)
        body.matrix_world = frame
        body[KEY] = json.dumps({"matrix": relative, "state": state_of(data), "layout": layout,
                                "approximate": approximate, "joined": len(data["sizes"]) > MANY})
        body.cad_workbench_cage = cage
        cage[CAGE_KEY] = True
        cage.select_set(False)
        cage.hide_set(True)
        context.view_layer.update()
        cad_mode.select_body(context, body)
        position = list(cage.modifiers).index(modifier)
        ignored = [item.name for item in list(cage.modifiers)[position + 1:] if item.show_viewport]
        if ignored:
            self.report({"WARNING"}, f"Modifiers after {modifier.name} are not in the body: {', '.join(ignored)}")
        elif approximate:
            self.report({"WARNING"}, "Some partial creases are too fine to follow exactly; they are slightly sharper")
        elif not result["solid"]:
            self.report({"INFO"}, "The mesh is open, so the body is a surface")
        return {"FINISHED"}


class CADWORKBENCH_OT_subdivision_edit(bpy.types.Operator):
    bl_idname = "cad_workbench.subdivision_edit"
    bl_label = "Edit Mesh"
    bl_description = "Edit the mesh this body is made from. Tab goes back to the body"
    bl_options = {"REGISTER", "UNDO"}

    target: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and bool(editable_steps(context))

    def execute(self, context):
        step = context.scene.objects.get(self.target) if self.target else editable_steps(context)[0]
        if step is None or KEY not in step:
            return {"CANCELLED"}
        try:
            start_editing(context, step)
        except (ValueError, RuntimeError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


class CADWORKBENCH_OT_subdivision_live(bpy.types.Operator):
    bl_idname = "cad_workbench.subdivision_live"
    bl_label = "Live"
    bl_description = ("The body follows every edit of its mesh. Off: the body stays as it is while the mesh is edited, "
                      "and catches up when Live is switched on again")
    bl_options = {"REGISTER", "UNDO"}

    target: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return context.mode in {"OBJECT", "EDIT_MESH"}

    def execute(self, context):
        step = context.scene.objects.get(self.target) if self.target else live_step(context)
        if step is None or KEY not in step or (cage := cage_of(context, step)) is None:
            return {"CANCELLED"}
        live = not is_live(step)
        for body in bodies_of(context, cage):
            body[KEY] = json.dumps({**settings_of(body), "live": live})
        schedule()
        for window in context.window_manager.windows:
            for area in window.screen.areas:
                if area.type == "VIEW_3D":
                    area.tag_redraw()
        return {"FINISHED"}


def editable_steps(context):
    """The steps made from a mesh in the History of the active body."""
    body = context.active_object
    if body is None or not body.get(BREP_KEY):
        return []
    return [step for step in history_upstream(body) if KEY in step and cage_of(context, step) is not None]


def draw_settings(context, panel, step):
    cage = cage_of(context, step)
    if cage is None:
        panel.label(text="The mesh was deleted", icon="ERROR")
        return
    panel.label(text=f"Mesh: {cage.name}", icon="MESH_DATA")
    if message := step.get(ERROR_KEY):
        panel.label(text=message, icon="ERROR")
    if settings_of(step).get("approximate"):
        panel.label(text="Partial creases are approximate", icon="INFO")
    live = is_live(step)
    row = panel.row(align=True)
    row.operator("cad_workbench.subdivision_live", icon="CHECKBOX_HLT" if live else "CHECKBOX_DEHLT",
                 depress=live).target = step.name
    row.operator("cad_workbench.subdivision_edit", icon="EDITMODE_HLT").target = step.name


CLASSES = (CADWORKBENCH_OT_subdivision_body, CADWORKBENCH_OT_subdivision_edit, CADWORKBENCH_OT_subdivision_live)
HANDLERS = (("depsgraph_update_post", on_edited), ("undo_post", on_restored), ("redo_post", on_restored),
            ("load_post", on_restored))


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Object.cad_workbench_cage = PointerProperty(type=bpy.types.Object)
    for name, handler in HANDLERS:
        getattr(bpy.app.handlers, name).append(handler)


def unregister():
    if bpy.app.timers.is_registered(_follow_timer):
        bpy.app.timers.unregister(_follow_timer)
    for uid in list(_drawn):
        drop_drawing(uid)
    for name, handler in HANDLERS:
        getattr(bpy.app.handlers, name).remove(handler)
    del bpy.types.Object.cad_workbench_cage
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
