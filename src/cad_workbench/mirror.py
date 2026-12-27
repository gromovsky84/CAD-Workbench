# SPDX-License-Identifier: GPL-3.0-or-later
"""Mirror a CAD solid or surface about a world plane or a picked flat face.

Three results, like Blender's Mirror modifier and Plasticity's Mirror:
- LIVE: a separate mirrored copy that follows the original. Every new step built on the original (Fillet,
  Push Face, a Boolean...) hands the copy over to the new step, so the copy always mirrors the latest body.
- COPY: a mirrored copy of the body as it is now (it still follows edits made to earlier History steps).
- MERGE: original and copy fused into one solid without a seam; the original is consumed. Apply Mirror turns
  a Live or Copy mirror into this.
"""

import json

import bpy
import gpu
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, StringProperty
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector

from . import (HISTORY_HIDDEN_KEY, apply_solid, cad_interaction, chain_origin, curves, hide_history_source, history_consumers,
               history_inputs, history_upstream, millimeters_per_unit, operation_preview, origin_matrix,
               placement, rebuild_history, run_engine, show_history_source, snapping, solid_payload, viewport,
               with_origin)
from . import viewport_dialog


MIRROR_KEY = "cad_workbench_mirror"
PLANES = ("XY", "XZ", "YZ")
PLANE_NORMALS = {"XY": (0, 0, 1), "XZ": (0, 1, 0), "YZ": (1, 0, 0)}   # engine.MIRROR_NORMALS
KEY_PLANES = {"X": "YZ", "Y": "XZ", "Z": "XY"}   # the axis a key names is the plane's normal, as in Plasticity
MODES = (
    ("LIVE", "Live", "A mirrored copy that follows every new step built on the original"),
    ("COPY", "Copy", "A mirrored copy of the body as it is now"),
    ("MERGE", "Merge", "Fuse the original and its mirror into one solid without a seam"),
)
MAGNET_PIXELS = 10   # how near the dragged plane sticks to the end of the original
PLANE_COLOR = (.35, .62, 1.0)


def settings_of(obj):
    """Stored mirror settings; steps saved before Live Mirror are plain copies with no offset."""
    settings = json.loads(obj[MIRROR_KEY])
    settings.setdefault("mode", "COPY")
    settings.setdefault("offset", 0.0)
    return settings


def is_live(obj):
    return obj is not None and MIRROR_KEY in obj and settings_of(obj)["mode"] == "LIVE"


def copies_of(scene, body):
    """Visible Live and Copy mirrors made of `body` as it is now."""
    return [obj for obj in scene.objects if MIRROR_KEY in obj and obj.cad_workbench_operand_a == body
            and not obj.get(HISTORY_HIDDEN_KEY) and settings_of(obj)["mode"] != "MERGE"]


def halves_to_join(context):
    """The Live and Copy mirrors that J may merge with their originals: every selected body must be the mirror or its
    original. Several answers mean that the selection does not tell which one."""
    bodies = [obj for obj in context.selected_objects if cad_interaction.is_body(obj)]
    if not bodies:
        return []
    return [obj for obj in context.scene.objects if MIRROR_KEY in obj and not obj.get(HISTORY_HIDDEN_KEY)
            and settings_of(obj)["mode"] != "MERGE" and obj.cad_workbench_operand_a is not None
            and all(body in (obj, obj.cad_workbench_operand_a) for body in bodies)]


def history_label(obj):
    step = settings_of(obj)
    plane = "Face" if step["plane"] == "CUSTOM" else step["plane"]
    mode = {"LIVE": " · Live", "MERGE": " · Merged"}.get(step["mode"], "")
    return f"{obj.name} · {plane}{mode}"


ARRAY_KEY = "cad_workbench_array"   # arrays.ARRAY_KEY (arrays imports this module's package first)


def is_follower(obj):
    """A body that follows the newest step of its original: a Live mirror or an array made with instances."""
    if is_live(obj):
        return True
    if obj is None or ARRAY_KEY not in obj:
        return False
    return json.loads(obj[ARRAY_KEY]).get("instances", False)


def mirror_request(context, source, settings, pending=None):
    if not cad_interaction.is_body(source):
        raise ValueError("The source CAD object is missing.")
    data = (pending or {}).get(source)
    request = {"action": "MIRROR", "source": solid_payload(context, source, data["brep"] if data else None),
               "plane": settings["plane"], "origin": list(settings["origin"]),
               "offset": settings.get("offset", 0.0), "mode": settings.get("mode", "COPY")}
    if settings["plane"] == "CUSTOM":
        request["normal"] = list(settings["normal"])
    if settings["mode"] == "MERGE" and settings.get("rounds"):
        request["rounds"] = True
    return request


def build_mirror(context, source, settings, pending=None):
    return run_engine(context, mirror_request(context, source, settings, pending))


# ---------------------------------------------------------------- following the original

def consumes(step, node):
    """True when `step` continues `node` as the same body (a Fillet on it, a Union with it), not when `node` is
    only a tool for it (the cutter of a Cut, the tool of a Split) or `step` is another mirror's copy."""
    if MIRROR_KEY in step:
        return settings_of(step)["mode"] == "MERGE" and step.cad_workbench_operand_a == node
    if is_follower(step):
        return False   # an instanced array of the body is another body, not its next step
    from . import BOOLEAN_KEY, curve_cut

    if step.get(BOOLEAN_KEY) in {"CUT", "COMMON"} or curve_cut.CURVE_CUT_KEY in step:
        return step.cad_workbench_operand_a == node
    return node in history_inputs(step)


def live_tip(mirror, consumers):
    """The newest step that continues the mirror's original: walk down while the body is hidden because exactly
    one later step consumed it."""
    node, seen = mirror.cad_workbench_operand_a, set()
    while node is not None and node not in seen and node.get(HISTORY_HIDDEN_KEY):
        seen.add(node)
        following = [step for step in consumers.get(node, ())
                     if step != mirror and consumes(step, node) and mirror not in history_upstream(step)]
        if len(following) != 1:
            break
        node = following[0]
    return node


def follow_live(context):
    """Hand every Live mirror and instanced array over to the newest step of its original; returns those that
    moved."""
    from . import arrays

    mirrors = [obj for obj in context.scene.objects if is_follower(obj)]
    if not mirrors:
        return set()
    consumers = history_consumers(context.scene)
    moved = set()
    for mirror in mirrors:
        tip = live_tip(mirror, consumers)
        if tip is not None and tip != mirror.cad_workbench_operand_a:
            if ARRAY_KEY in mirror and any(offset := chain_origin(tip, mirror.cad_workbench_operand_a)):
                arrays.move_pivot(mirror, offset)
            mirror.cad_workbench_operand_a = tip
            moved.add(mirror)
    return moved


def _follow_timer():
    """Runs right after an operator finished: the new step is complete (its keys set) by then."""
    try:
        context = bpy.context
        window = next((window for window in context.window_manager.windows if window.screen), None)
        override = {"window": window} if window is not None else {}
        with context.temp_override(**override):
            from . import arrays

            # An edit made on a copy of an instanced array goes to the original first; the array then follows it.
            retargeted = arrays.retarget_instance_edits(bpy.context)
            moved = follow_live(bpy.context) | retargeted
            if moved:
                rebuild_history(bpy.context, {}, force=moved)
                for area in (window.screen.areas if window else ()):
                    if area.type == "VIEW_3D":
                        area.tag_redraw()
    except (*curves.ERRORS, ReferenceError, RuntimeError) as error:
        print(f"CAD Workbench: Live Mirror could not follow the original: {error}")
    return None


def schedule_follow(*_):
    if not bpy.app.timers.is_registered(_follow_timer):
        bpy.app.timers.register(_follow_timer, first_interval=0.05)


def on_consumed(context, obj):
    """Called when a step hides its source body (__init__.hide_history_source)."""
    if any(MIRROR_KEY in item or ARRAY_KEY in item for item in context.scene.objects):
        schedule_follow()


# ---------------------------------------------------------------- live previews

def reflection(settings, units):
    """The world matrix of the mirror's reflection (engine.mirror_plane), in scene units (4x4 numpy, float64)."""
    normal = np.array(settings["normal"] if settings["plane"] == "CUSTOM" else PLANE_NORMALS[settings["plane"]],
                      dtype=np.float64)
    normal /= np.linalg.norm(normal)
    distance = (np.dot(settings["origin"], normal) + settings["offset"]) / units
    matrix = np.identity(4)
    matrix[:3, :3] -= 2 * np.outer(normal, normal)
    matrix[:3, 3] = 2 * distance * normal
    return matrix


def copy_reflection(mirror, units):
    """The reflection that takes the original to where the copy stands now, in world space."""
    # The copy's own placement: it can have been moved since, and its B-rep has its own origin.
    own = np.array(mirror.matrix_world @ origin_matrix(mirror).inverted_safe())
    size = max(1.0, np.abs(np.array(mirror.matrix_world)[:3, 3]).max())
    if np.abs(own - np.identity(4)).max() <= 1e-6 * size:
        own = np.identity(4)   # not moved: only float32 rounding, which would part the halves
    return own @ reflection(settings_of(mirror), units)


def welded(across, matrix, geometry):
    """`geometry`, drawn under `matrix`, reflected by `across` (world) and joined to it along the mirror plane
    (Geometry.welded), or None when the halves do not touch. The gap it closes is only what float32 coordinates
    leave: a few millionths of the size and position."""
    placed = np.array(matrix, dtype=np.float64)
    scale = np.linalg.norm(placed[:3, :3], axis=0).min()
    if not geometry.triangles or scale < 1e-9:
        return None
    extent = max(max(abs(low), abs(high)) for low, high in geometry.bounds)
    reach = 2e-6 * (extent + max(np.abs(placed[:3, 3]).max(), np.abs(across[:3, 3]).max()) / scale)
    return geometry.welded(np.linalg.inv(placed) @ across @ placed, reach)


def same_body(matrix, geometry, twin_matrix, twin):
    """Whether `twin` shows the body `geometry` holds, with the same face, edge and point numbers. Not while the
    copy still waits to be recomputed after a change of the original."""
    if (list(geometry.types) != list(twin.types) or len(geometry.edges) != len(twin.edges)
            or len(geometry.points) != len(twin.points)
            or [list(edges) for edges in geometry.face_edges] != [list(edges) for edges in twin.face_edges]):
        return False

    def world(placement, points):
        placed = np.array(placement, dtype=np.float64)
        return np.asarray(points, dtype=np.float64).reshape((-1, 3)) @ placed[:3, :3].T + placed[:3, 3]

    def ends(model, last):
        return [edge[last] for edge in model.edges if edge]

    first, second = world(matrix, geometry.points), world(twin_matrix, twin.points)
    if not len(first):
        return False
    near = 1e-4 * np.ptp(first, axis=0).max() + 1e-6 * np.abs(first).max()
    if np.abs(first - second).max() > near:
        return False
    if [len(edge) > 0 for edge in geometry.edges] != [len(edge) > 0 for edge in twin.edges]:
        return False
    a, b = world(matrix, ends(geometry, 0)), world(matrix, ends(geometry, -1))
    c, d = world(twin_matrix, ends(twin, 0)), world(twin_matrix, ends(twin, -1))
    if not len(a):
        return True
    along = np.maximum(np.abs(a - c).max(axis=1), np.abs(b - d).max(axis=1))
    against = np.maximum(np.abs(a - d).max(axis=1), np.abs(b - c).max(axis=1))
    return bool(np.minimum(along, against).max() <= near)


def checked_twin(across, matrix, geometry, own_matrix, own):
    """The welded twin of the original's mesh when it can stand in for the copy's mesh `own`, else None."""
    if (twin := welded(across, matrix, geometry)) is None:
        return None
    # Points and edges are compared once for a pair of meshes, not on every redraw.
    stamp = tuple(tuple(row) for row in own_matrix), tuple(tuple(row) for row in matrix)
    kept = getattr(twin, "stands_for", None)
    if kept is None or kept[0] is not own or kept[1] != stamp:
        kept = twin.stands_for = own, stamp, same_body(own_matrix, own, matrix, twin)
    return twin if kept[2] else None


def resting_copies(context, objects, replaced, previews):
    """What visible mirror copies that touch their original are drawn as while nothing is being changed: session
    uid -> (matrix, geometry), the original's own mesh reflected and joined to it. The copy's own mesh serves
    picking, and drawing when the halves stand apart or the original is hidden."""
    drawn = {obj.session_uid: obj for obj in objects if obj.type == "EMPTY" and obj.session_uid not in replaced
             and obj.session_uid not in previews}
    units = millimeters_per_unit(context.scene)
    result, visited = {}, set()

    def placed(obj):
        """(matrix, geometry) `obj` is drawn with. A mirror of a mirror joins on to the first one as drawn."""
        uid = obj.session_uid
        if uid not in visited:
            visited.add(uid)
            if MIRROR_KEY in obj and (found := twin_of(obj)) is not None:
                result[uid] = found
        return result.get(uid) or (obj.matrix_world, viewport.display_geometry(context, obj))

    def twin_of(obj):
        source = obj.cad_workbench_operand_a
        if (source is None or source.session_uid not in drawn or settings_of(obj)["mode"] == "MERGE"
                or any(viewport.deformation(item) is not None or viewport.get_feature_preview(item) is not None
                       for item in (obj, source))):
            return None
        own = viewport.geometry(context, obj)
        matrix, geometry = placed(source)
        if own is None or geometry is None:
            return None
        twin = checked_twin(copy_reflection(obj, units), matrix, geometry, obj.matrix_world, own)
        return (matrix, twin) if twin is not None else None

    for obj in drawn.values():
        if MIRROR_KEY in obj:
            placed(obj)
    return result


def welded_operation(context, operation, objects, resting):
    """The Mirror tool's own preview, joined to the original like the finished copy (see resting_copies)."""
    if not operation or (mirrors := operation_preview.mirrored(context)) is None:
        return operation
    source, settings = mirrors
    if source not in objects or source.session_uid in operation[2]:
        return operation
    matrix, geometry = resting.get(source.session_uid) or (source.matrix_world,
                                                           viewport.display_geometry(context, source))
    if geometry is None:
        return operation
    across = reflection(settings, millimeters_per_unit(context.scene))
    twin = checked_twin(across, matrix, geometry, operation[0], operation[1])
    return (matrix, twin, operation[2]) if twin is not None else operation


def live_previews(context, objects, replaced, operation, extrusion):
    """What the visible Live mirrors show while their original is being changed: session uid -> (matrix, geometry).

    The preview of the original (`operation`, `extrusion`, a drag's feature preview, a move) is drawn a second
    time, reflected: the engine computes nothing for the copy, and a cancelled tool leaves nothing to undo.
    After OK the copy goes on showing the new step until _follow_timer has rebuilt it."""
    from . import cad_move

    mirrors = [obj for obj in objects if is_live(obj) and obj.session_uid not in replaced]
    if not mirrors:
        return {}
    shown = {}
    if operation:
        shown.update(dict.fromkeys(operation_preview.continued(context), operation[:2]))
    if extrusion and extrusion[2] is not None:
        shown[extrusion[2]] = extrusion[:2]
    moving = cad_move.moving(context.area)
    consumers = history_consumers(context.scene) if bpy.app.timers.is_registered(_follow_timer) else None

    def changed(mirror):
        """(matrix, geometry) of the original as it is being changed, or None while nothing happens to it."""
        source = mirror.cad_workbench_operand_a
        if source is None:
            return None
        if source.session_uid in shown:
            return shown[source.session_uid]
        if (geometry := viewport.get_feature_preview(source)) is not None:
            return source.matrix_world, geometry
        if consumers is not None:
            tip = live_tip(mirror, consumers)
            if tip is not None and tip != source and (geometry := viewport.geometry(context, tip)) is not None:
                return placement(tip), geometry
        if source.session_uid in moving and source.matrix_world != moving[source.session_uid]:
            if (geometry := viewport.geometry(context, source)) is not None:
                return source.matrix_world, geometry
        return None

    units = millimeters_per_unit(context.scene)
    result = {}
    # A mirror of a mirror follows the first one, so go round until nothing more changes.
    for _ in mirrors:
        waiting = [mirror for mirror in mirrors if mirror.session_uid not in result]
        for mirror in waiting:
            if (found := changed(mirror)) is None:
                continue
            matrix, geometry = found
            across = copy_reflection(mirror, units)
            if (twin := welded(across, matrix, geometry)) is not None:
                found = matrix, twin   # the halves touch: one matrix and shared points leave no gap
            else:
                found = Matrix(across.tolist()) @ matrix, geometry.mirrored()
            result[mirror.session_uid] = shown[mirror.session_uid] = found
        if len(waiting) == sum(mirror.session_uid not in result for mirror in mirrors):
            break
    return result


# ---------------------------------------------------------------- plane picking and drawing

def picked_face_plane(context):
    """(origin mm, world normal) of the flat face selected on the active body, or None."""
    selection = context.window_manager.cad_workbench_selection
    obj = context.active_object
    if obj is None or obj != selection.body or not selection.single_face:
        return None
    model = viewport.geometry(context, obj)
    if model is None or selection.index > len(model.types) or model.types[selection.index - 1] != "Plane":
        return None
    local_normal = Vector(selection.axis)
    on_face = model.region_anchor(selection.index)
    if not local_normal.length or on_face is None:
        return None
    local_normal.normalize()
    point = Vector(selection.point)
    point -= local_normal * (point - on_face).dot(local_normal)
    return world_plane(context, obj, point, local_normal)


def world_plane(context, obj, local_point, local_normal):
    normal = (obj.matrix_world.to_3x3().inverted_safe().transposed() @ local_normal).normalized()
    normal = Vector(tuple(0.0 if abs(value) < 1e-6 else value for value in normal)).normalized()
    origin = (obj.matrix_world @ local_point) * millimeters_per_unit(context.scene)
    return list(origin), list(normal)


def face_under_mouse(context, event, exclude=()):
    """(origin mm, world normal) of the flat CAD face under the pointer, or None."""
    coord = (event.mouse_region_x, event.mouse_region_y)
    hits = []
    for obj in cad_interaction.visible_cad_objects(context):
        if obj in exclude or not cad_interaction.is_body(obj):
            continue
        hit = cad_interaction.pick_surface(context, obj, context.region, context.region_data, coord)
        if hit is not None:
            hits.append(hit)
    if not hits:
        return None
    _, obj, point, normal, face = min(hits, key=lambda hit: hit[0])
    model = viewport.geometry(context, obj)
    if model is None or face > len(model.types) or model.types[face - 1] != "Plane":
        return None
    return world_plane(context, obj, point, Vector(normal).normalized())


def plane_rectangle(corners, point, normal, axes):
    """Corners of a rectangle on the plane, level with the body and a little larger than it. Its sides run along the
    two `axes` nearest the plane, so it stands square to the world (or to the body) instead of on a corner."""
    across = max(axes, key=lambda axis: axis.cross(normal).length)
    side = (across - normal * across.dot(normal)).normalized()
    other = normal.cross(side).normalized()
    centre = sum(corners, Vector()) / len(corners)
    size = max((corner - centre).length for corner in corners) * 2
    margin = max(size * .12, 1e-4)
    middle = centre - normal * (centre - point).dot(normal)
    spans = []
    for axis in (side, other):
        reach = [(corner - centre).dot(axis) for corner in corners]
        spans.append((axis * (min(reach) - margin), axis * (max(reach) + margin)))
    (left, right), (bottom, top) = spans
    return [middle + left + bottom, middle + right + bottom, middle + right + top, middle + left + top]


def body_corners(context, operator, source):
    """The source's bounding box corners in local space, kept while its mesh stays the same."""
    model = viewport.geometry(context, source)
    if model is None:
        return None
    kept = getattr(operator, "plane_bounds", None)
    if kept is None or kept[0] is not model:
        positions = model.vertices or [point for edge in model.edges for point in edge]
        if not positions:
            return None
        ranges = [(min(point[axis] for point in positions), max(point[axis] for point in positions))
                  for axis in range(3)]
        kept = operator.plane_bounds = model, [Vector((x, y, z)) for x in ranges[0] for y in ranges[1]
                                               for z in ranges[2]]
    return kept[1]


def draw_plane(operator):
    """A translucent rectangle on the mirror plane. It comes from the panel's own values, not from the engine's
    preview, so it follows the plane buttons at once and stays while a preview is computed or has failed."""
    context = bpy.context
    controls = getattr(operator, "controls", None)
    if controls is None or context.area != controls.area:
        return
    source = bpy.data.objects.get(operator.source_name)
    if source is None or (corners := body_corners(context, operator, source)) is None:
        return
    custom = operator.plane == "CUSTOM"
    normal = Vector(operator.normal) if custom else Vector(PLANE_NORMALS[operator.plane])
    if not normal.length:
        return
    normal.normalize()
    matrix = placement(source)
    point = (Vector(operator.origin) + normal * operator.distance) / millimeters_per_unit(context.scene)
    axes = [Vector(axis) for axis in PLANE_NORMALS.values()]
    if custom:
        axes = [axis for column in matrix.to_3x3().col if (axis := column.normalized()).length] or axes
    corners = plane_rectangle([matrix @ corner for corner in corners], point, normal, axes)
    if (view := context.region_data) is not None:
        # A plane picked on a face lies exactly in it: lift it towards the viewer so the two do not flicker.
        eye = view.view_matrix.inverted_safe()
        towards = eye.translation - corners[0] if view.is_perspective else eye.to_3x3().col[2]
        lift = normal * ((corners[2] - corners[0]).length * (.0005 if towards.dot(normal) >= 0 else -.0005))
        corners = [corner + lift for corner in corners]
    draw_rectangle(corners)


def draw_rectangle(corners):
    outline = [tuple(corners[i % 4]) for n in range(4) for i in (n, n + 1)]
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    blend = gpu.state.blend_get()
    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("LESS_EQUAL")
    gpu.state.depth_mask_set(False)
    try:
        shader.bind()
        shader.uniform_float("color", (*PLANE_COLOR, .16))
        batch_for_shader(shader, "TRIS", {"pos": [tuple(p) for p in corners]},
                         indices=((0, 1, 2), (0, 2, 3))).draw(shader)
        # The outline shows faintly through bodies, so the plane can be found from any side.
        for test, alpha in (("NONE", .25), ("LESS_EQUAL", .75)):
            gpu.state.depth_test_set(test)
            shader.uniform_float("color", (*PLANE_COLOR, alpha))
            batch_for_shader(shader, "LINES", {"pos": outline}).draw(shader)
    finally:
        gpu.state.depth_mask_set(True)
        gpu.state.depth_test_set("NONE")
        gpu.state.blend_set(blend)


def axis_key(operator, context, event):
    """X, Y or Z pressed while a Mirror panel is open: mirror along that axis. Returns whether the key was taken."""
    plane = KEY_PLANES.get(event.type)
    if (plane is None or event.value != "PRESS" or event.ctrl or event.alt or event.oskey
            or context.area != operator.controls.area):
        return False
    operator.controls.editing = None
    operator.controls.change(context, "plane", plane)
    return True


def clicked_plane(operator, context, event, exclude=()):
    """A press beside the panel and the arrow puts the mirror plane on the flat face under the pointer
    (Plasticity-style). Returns whether the press was taken."""
    from . import cad_move, cad_ui

    controls = operator.controls
    if not (event.type == "LEFTMOUSE" and event.value == "PRESS" and context.area == controls.area
            and context.region == controls.region and context.region_data is not None):
        return False
    mouse = cad_move.pointer_position(context, event)
    panel, _ = controls.layout(context)
    handle = controls.projected_handle(context)
    if cad_ui.inside_box(mouse, panel) or (handle is not None and (mouse - handle[0]).length <= 20 * controls.scale):
        return False
    if (face := face_under_mouse(context, event, exclude)) is not None:
        operator.origin, operator.normal = face
        operator.plane, operator.distance, operator.has_face = "CUSTOM", 0.0, True
        operator.check(context)
        context.area.tag_redraw()
    return True


def snapped_offset(context, event, value, ratio, *, normal, origin, points, exclude, scale):
    """The dragged plane's offset (mm), snapped: to the vertex, edge midpoint or parallel flat face under the
    pointer, else to the nearest end of `points` (world) when the plane comes close to it, so that both halves
    meet. Follows Blender's snapping switch: Ctrl turns it round, Shift (fine drag) and Alt drag freely.
    `ratio` is millimetres per pixel."""
    active = snapping.modes(context, event) & (snapping.FACE_MODES | {"VERTEX", "EDGE_MIDPOINT"})
    if not active or event.shift or not normal.length:
        snapping.show_axis_cue(context)
        return value
    normal, units = normal.normalized(), millimeters_per_unit(context.scene)

    def offset(point):
        return (point * units - origin).dot(normal)

    hit = snapping.spatial_hit(context, event, exclude=exclude, active=active)
    if hit is not None:
        point, label, facing = hit
        if label != "Face" or (facing is not None and abs(facing.dot(normal)) > .99999):
            snapping.show_axis_cue(context, point, label)
            return offset(point)
    if points:
        ends = min(points, key=offset), max(points, key=offset)
        nearest = min(ends, key=lambda point: abs(offset(point) - value))
        if abs(offset(nearest) - value) <= MAGNET_PIXELS * scale * ratio:
            snapping.show_axis_cue(context, nearest, "Vertex")
            return offset(nearest)
    snapping.show_axis_cue(context)
    return value


# ---------------------------------------------------------------- operators

class CADWORKBENCH_OT_mirror(viewport_dialog.ViewportDialog, bpy.types.Operator):
    bl_idname = "cad_workbench.mirror"
    bl_label = "Mirror"
    bl_description = ("Mirror a CAD body about a world plane (X, Y, Z) or a flat face (click one in the viewport). "
                      "Live keeps the copy following the original; Merge fuses both halves into one solid")
    bl_options = {"UNDO"}

    target: StringProperty(options={"HIDDEN"})
    source: StringProperty(options={"HIDDEN"})
    plane: EnumProperty(items=[(plane, plane, "") for plane in PLANES] + [("CUSTOM", "Face", "The picked face's plane")],
                        default="YZ", name="Plane")
    origin: FloatVectorProperty(name="Plane Origin (mm)", size=3, subtype="XYZ", precision=3)
    normal: FloatVectorProperty(name="Plane Normal", size=3, subtype="XYZ", precision=5, default=(1, 0, 0))
    distance: FloatProperty(name="Offset (mm)", precision=3, description="Move the plane along its normal")
    mode: EnumProperty(name="Result", items=MODES, default="LIVE")

    panel_numbers = {"distance": ("mm", 0.05, None, None, False)}
    preview = controls = None
    source_name = ""
    has_face = False

    @property
    def panel_title(self):
        return "Mirror" if getattr(self, "has_face", False) else "Mirror · click a flat face for its plane"

    def panel_rows(self):
        planes = [(f"{key} · {plane}", "plane", plane, 1) for key, plane in KEY_PLANES.items()]
        if self.has_face:
            planes.append(("Face", "plane", "CUSTOM", 1.2))
        return [planes, [("Offset", "distance", "", 1)],
                [("Live", "mode", "LIVE", 1), ("Copy", "mode", "COPY", 1), ("Merge", "mode", "MERGE", 1)]]

    def stored(self):
        obj = bpy.data.objects.get(self.target) if self.target else None
        if self.target and (obj is None or MIRROR_KEY not in obj):
            raise ValueError("The original Mirror step is missing.")
        return obj, (settings_of(obj) if obj is not None else None)

    def invoke(self, context, event):
        try:
            obj, settings = self.stored()
        except ValueError:
            return {"CANCELLED"}
        if obj is None:
            source = context.active_object
            if not cad_interaction.is_body(source):
                return {"CANCELLED"}
            self.source = source.name
            if (face := picked_face_plane(context)) is not None:
                self.plane, (self.origin, self.normal) = "CUSTOM", face
            else:
                self.origin = context.scene.cursor.location * millimeters_per_unit(context.scene)
        else:
            source = obj.cad_workbench_operand_a
            self.plane, self.origin, self.distance, self.mode = (settings["plane"], settings["origin"],
                                                                 settings["offset"], settings["mode"])
            if settings["plane"] == "CUSTOM":
                self.normal = settings["normal"]
        self.has_face = self.plane == "CUSTOM"
        if source is None:
            return {"CANCELLED"}
        self.source_name = source.name
        if operation_preview.available(context) and context.region_data is not None:
            from .offset_interaction import OffsetControls

            self.controls = OffsetControls(context, self, source, obj)
            # The plane's handle is in world millimetres: no object matrix. The copy is drawn from its own origin.
            self.controls.matrix = Matrix.Identity(4)
            self.preview.matrix = Matrix.Identity(4) if obj is None else origin_matrix(obj)
            self.check(context)
            self.plane_handle = bpy.types.SpaceView3D.draw_handler_add(draw_plane, (self,), "WINDOW", "POST_VIEW")
            context.window_manager.modal_handler_add(self)
            return {"RUNNING_MODAL"}
        return (viewport_dialog.start(self, context, None)
                or context.window_manager.invoke_props_dialog(self))

    def modal(self, context, event):
        if self.controls is None:
            return viewport_dialog.forward(self, context, event) or {"CANCELLED"}
        exclude = {bpy.data.objects.get(self.target)} if self.target else set()
        if axis_key(self, context, event) or clicked_plane(self, context, event, exclude):
            return {"RUNNING_MODAL"}
        result = self.controls.modal(context, event)
        if result & {"FINISHED", "CANCELLED"}:   # not PASS_THROUGH: that is only the view being turned
            self.remove_plane()
        return result

    def snap_distance(self, context, event, value, ratio):
        source = bpy.data.objects.get(self.source_name)
        model = viewport.geometry(context, source) if source is not None else None
        matrix = placement(source) if source is not None else None
        target = bpy.data.objects.get(self.target) if self.target else None
        return snapped_offset(
            context, event, value, ratio, origin=Vector(self.origin), scale=self.controls.scale,
            normal=Vector(self.normal) if self.plane == "CUSTOM" else Vector(PLANE_NORMALS[self.plane]),
            points=[matrix @ point for point in model.points] if model is not None else [],
            exclude={target} if target is not None else set())

    def remove_plane(self):
        snapping.show_axis_cue(bpy.context)
        handle = getattr(self, "plane_handle", None)
        if handle is not None:
            bpy.types.SpaceView3D.draw_handler_remove(handle, "WINDOW")
            self.plane_handle = None

    def draw(self, context):
        self.layout.prop(self, "plane", expand=True)
        self.layout.prop(self, "origin")
        if self.plane == "CUSTOM":
            self.layout.prop(self, "normal")
        self.layout.prop(self, "distance")
        self.layout.prop(self, "mode", expand=True)

    def settings(self, context, previous=None):
        """The panel's values; a call from a script or History (no panel) keeps every stored value it does not set,
        and a new mirror's plane goes through the 3D Cursor unless an origin is given."""
        def given(name):
            return self.controls is not None or self.properties.is_property_set(name)

        def value(name, key):
            return getattr(self, name) if previous is None or given(name) else previous[key]

        plane = value("plane", "plane")
        if previous is None and not given("origin"):
            origin = list(context.scene.cursor.location * millimeters_per_unit(context.scene))
        else:
            origin = list(value("origin", "origin"))
        settings = {"plane": plane, "origin": origin, "offset": value("distance", "offset"),
                    "mode": value("mode", "mode")}
        if plane == "CUSTOM":
            keep = previous is not None and previous["plane"] == "CUSTOM" and not given("normal")
            settings["normal"] = list(previous["normal"] if keep else self.normal)
        # Rounds cut along the mirror plane join into whole ones. A merge made before that keeps its faces and edges in
        # their old order, or later steps built on it would land on other edges.
        settings["rounds"] = previous is None or previous["mode"] != "MERGE" or previous.get("rounds", False)
        return settings

    def source_object(self, context, obj):
        if obj is not None:
            return obj.cad_workbench_operand_a
        return bpy.data.objects.get(self.source) if self.source else context.active_object

    def check(self, context):
        if self.preview is None:
            return True
        try:
            obj, previous = self.stored()
            source = self.source_object(context, obj)
            settings = self.settings(context, previous)
            # The preview stands in for the step being edited and, when merging, for the original as well.
            replace = (obj,) if obj is not None else ()
            if settings["mode"] == "MERGE":
                replace += (source,)
            self.preview.replace = frozenset(item.session_uid for item in replace if item is not None)
            self.preview.mirrors = (source, settings) if settings["mode"] != "MERGE" else None
            self.preview.queue(with_origin(obj, mirror_request(context, source, settings)))
        except curves.ERRORS as error:
            self.preview.queue(None)
            self.preview.error = str(error)
        return True

    def cancel(self, context):
        self.remove_plane()
        if self.controls is not None:
            self.controls.close(context)
        if self.preview is not None:
            self.preview.close()

    def execute(self, context):
        self.remove_plane()
        try:
            obj, previous = self.stored()
            if obj is not None and settings_of(obj)["mode"] == "LIVE":
                follow_live(context)
            source = self.source_object(context, obj)
            settings = self.settings(context, previous)
            request = with_origin(obj, mirror_request(context, source, settings))
            result = (self.preview.take(request, wait=True) if self.preview is not None else None) \
                or run_engine(context, request)
            if obj is None:
                obj = apply_solid(context, "CAD Mirror", result, center=True)
                obj.cad_workbench_operand_a = source
            else:
                rebuild_history(context, {obj: result})
            obj[MIRROR_KEY] = json.dumps(settings)
            if settings["mode"] == "MERGE":
                hide_history_source(context, source)
            elif previous is not None and previous["mode"] == "MERGE":
                show_history_source(context, source)
            cad_interaction.clear_selection(context)
        except curves.ERRORS as error:
            self.cancel(context)
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


class CADWORKBENCH_OT_mirror_apply(bpy.types.Operator):
    bl_idname = "cad_workbench.mirror_apply"
    bl_label = "Apply Mirror"
    bl_description = ("Fuse the original and its mirrored copy into one solid without a seam. "
                      "The copy stops following the original")
    bl_options = {"REGISTER", "UNDO"}

    target: StringProperty(options={"HIDDEN"})
    touching: BoolProperty(default=False, options={"HIDDEN", "SKIP_SAVE"})   # J: leave halves with a gap as they are

    def execute(self, context):
        obj = bpy.data.objects.get(self.target) if self.target else context.active_object
        if obj is None or MIRROR_KEY not in obj:
            return {"CANCELLED"}
        settings = settings_of(obj)
        if settings["mode"] == "MERGE":
            return {"CANCELLED"}
        try:
            if settings["mode"] == "LIVE":
                follow_live(context)
            source = obj.cad_workbench_operand_a
            settings["mode"], settings["rounds"] = "MERGE", True
            result = run_engine(context, with_origin(obj, mirror_request(context, source, settings)))
            if self.touching and result.get("warning"):
                self.report({"ERROR"}, "The mirrored halves do not touch, so they stay two bodies.")
                return {"CANCELLED"}
            rebuild_history(context, {obj: result})
            obj[MIRROR_KEY] = json.dumps(settings)
            hide_history_source(context, source)
        except curves.ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        if result.get("warning"):
            self.report({"WARNING"}, result["warning"])
        cad_interaction.select_body(context, obj)
        return {"FINISHED"}


def register():
    bpy.utils.register_class(CADWORKBENCH_OT_mirror)
    bpy.utils.register_class(CADWORKBENCH_OT_mirror_apply)
    for handlers in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post, bpy.app.handlers.load_post):
        if schedule_follow not in handlers:
            handlers.append(schedule_follow)


def unregister():
    for handlers in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post, bpy.app.handlers.load_post):
        if schedule_follow in handlers:
            handlers.remove(schedule_follow)
    if bpy.app.timers.is_registered(_follow_timer):
        bpy.app.timers.unregister(_follow_timer)
    bpy.utils.unregister_class(CADWORKBENCH_OT_mirror_apply)
    bpy.utils.unregister_class(CADWORKBENCH_OT_mirror)
