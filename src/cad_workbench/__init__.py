# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender workspace, CAD operators, and the local Open CASCADE bridge."""

import contextlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from tempfile import TemporaryDirectory

import bpy
from bpy.props import (BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty, PointerProperty,
                       StringProperty)
from bpy_extras.io_utils import ExportHelper, ImportHelper
from mathutils import Matrix, Vector

from . import engine_pool
from .engine_worker import EngineWorker


ADDON_ID = __package__
WORKSPACE_KEY = "cad_workbench_workspace"
BREP_KEY = "cad_workbench_brep"
OLD_MARKER_SIZE = 0.001   # the axes that CAD objects showed before hide_marker
PRIMITIVE_KEY = "cad_workbench_primitive"
DIMENSIONS_KEY = "cad_workbench_dimensions"
BOX_CENTER_KEY = "cad_workbench_box_centered"
DIRECT_KEY = "cad_workbench_direct_steps"
BOOLEAN_KEY = "cad_workbench_boolean"
CUT_PHASE_KEY = "cad_workbench_cut_phase"
JUNCTIONS_KEY = "cad_workbench_union_edges"
FILLET_FACES_KEY = "cad_workbench_fillet_faces"
HISTORY_FACES_KEY = "cad_workbench_history_faces"
SURFACE_KEY = "cad_workbench_surface"
COLLECTION_ROLE_KEY = "cad_workbench_collection_role"
COLLECTION_NAMES = {"PRIMITIVE": "CAD Primitives", "SKETCH": "CAD Sketches", "OPERATION": "CAD Operations"}
HISTORY_HIDDEN_KEY = "cad_workbench_history_hidden"
HISTORY_VISIBILITY_VERSION = "cad_workbench_history_visibility_v1"
# A frozen history step keeps its B-rep: edits of its sources stop there instead of recomputing it.
FROZEN_KEY = "cad_workbench_history_frozen"
# Set on a step whose sources changed while it (or every step using it) was frozen.
STALE_KEY = "cad_workbench_history_stale"
# A step made of placed bodies or curves (Loft, Boolean, Array...) is computed in the world, and its B-rep is kept
# from this world point (mm): the place its object's origin had when it was computed. Missing: the world's origin.
# On any other step (Fillet, Extrude, a primitive...) it is the origin's place (mm) in the space the step is computed
# in, its source's: Center Origin sets it, and kept_from_origin() takes every new result there.
ORIGIN_KEY = "cad_workbench_body_origin"
FACE_ATTRIBUTE = "cad_workbench_face_index"
FACE_TYPES_KEY = "cad_workbench_surface_types"
PREVIEW_HINTS_KEY = "cad_workbench_preview_hints"   # meshing of a body whose history was accepted
ACCEPTED_BOOLEAN_KEY = "cad_workbench_accepted_boolean"   # the Boolean that made a body whose history was accepted
ENGINE = Path(__file__).with_name("engine.py")
_workspace_engine = None
_engine_pool = engine_pool.WorkerPool()
PRIMITIVES = (
    ("BOX", "Box", "Create a rectangular solid"),
    ("CYLINDER", "Cylinder", "Create a circular cylinder"),
    ("SPHERE", "Sphere", "Create a sphere"),
    ("CAPSULE", "Capsule", "Create a cylinder with hemispherical ends"),
    ("TRIANGLE", "Triangle", "Create a triangular prism"),
)
PRIMITIVE_FIELDS = {
    "BOX": ("length", "width", "height"), "TRIANGLE": ("length", "width", "height"),
    "CYLINDER": ("radius", "height"), "CAPSULE": ("radius", "height"), "SPHERE": ("radius",),
}
PRIMITIVE_ICONS = {
    "BOX": "MESH_CUBE", "CYLINDER": "MESH_CYLINDER", "SPHERE": "MESH_UVSPHERE",
    "CAPSULE": "META_CAPSULE", "TRIANGLE": "MESH_CONE",
}
BOOLEANS = (
    ("FUSE", "Union", "Combine all the selected bodies"),
    ("CUT", "Cut", "Subtract the other selected bodies from the base (the active body)"),
    ("COMMON", "Intersection", "Keep what the base (the active body) shares with the other selected bodies"),
)
PREVIEW_QUALITIES = (
    ("LOW", "Low", "Coarse viewport tessellation"),
    ("MEDIUM", "Medium", "Balanced viewport tessellation"),
    ("HIGH", "High", "Fine viewport tessellation"),
    ("CUSTOM", "Custom", "Your own tessellation: an angle for small rounds and a chord error for large ones"),
)
DRAG_QUALITY = {"LOW": "LOW", "MEDIUM": "LOW", "HIGH": "MEDIUM"}   # meshes sent while a size is dragged


class CustomAngle(float):
    """The angular deflection of the Custom Preview Quality: the engine request then carries preview_custom."""


def resolution_fields(linear, angular):
    fields = {"deflection": linear, "angular_deflection": float(angular)}
    if isinstance(angular, CustomAngle):
        fields["preview_custom"] = True
    return fields


def preferences(context):
    return context.preferences.addons[ADDON_ID].preferences


def engine_python(context):
    configured = preferences(context).python_path.strip()
    path = Path(bpy.path.abspath(configured)) if configured else None
    if path is None:
        path = ENGINE.with_name("runtime") / "python.exe"
    if path is None or not path.is_file():
        raise ValueError("Configure the CAD engine Python in CAD Workbench preferences.")
    return path


def preview_resolution(context, mesh_output=False, *, quality=None):
    tolerance = preferences(context).deflection
    if quality is None:
        quality = "MEDIUM" if mesh_output else context.scene.cad_workbench_preview_quality
    if quality == "CUSTOM":
        scene = context.scene
        return max(0.0001, scene.cad_workbench_custom_chord), CustomAngle(scene.cad_workbench_custom_angle)
    factor, angle = {"LOW": (5, 0.55), "MEDIUM": (1, 0.25), "HIGH": (0.2, 0.10)}[quality]
    return max(0.0001, tolerance * factor), angle


def drag_resolution(context):
    """A coarser mesh for the previews sent while a size is dragged; the released size is meshed at the
    scene's own Preview Quality."""
    quality = context.scene.cad_workbench_preview_quality
    if quality == "CUSTOM":
        linear, angular = preview_resolution(context)
        return linear * 5, CustomAngle(min(angular * 2, 0.55))
    return preview_resolution(context, quality=DRAG_QUALITY[quality])


def warm_engine(context):
    global _workspace_engine
    python = engine_python(context)
    if _workspace_engine and (
        _workspace_engine.python != python or _workspace_engine.process.poll() is not None
    ):
        release_engine()
    if _workspace_engine is None:
        _workspace_engine = EngineWorker(python, ENGINE)
    return _workspace_engine


def release_engine():
    global _workspace_engine
    _engine_pool.close()
    if _workspace_engine is not None:
        worker, _workspace_engine = _workspace_engine, None
        worker.close()


def start_engine_request(context, request, *, mesh_output=False, resolution=None):
    worker = warm_engine(context)
    if not worker.available():
        return None
    linear, angular = resolution if resolution is not None else preview_resolution(context, mesh_output)
    return worker.start({**request, **resolution_fields(linear, angular)})


def engine_processes(context):
    """How many engine processes may compute independent requests at once (1: no parallel work)."""
    count = preferences(context).parallel_processes
    return count if count > 0 else engine_pool.auto_size()


def warm_mode(context):
    return not bpy.app.background and context.workspace and context.workspace.get(WORKSPACE_KEY)


# Set while History recomputes a step nobody sees (a source hidden under the step that uses it): its requests
# ask for the B-rep only, without the viewport mesh, which costs as much as the operation on a heavy body.
# The viewport meshes the body on demand if it is shown again.
_brep_only = False
# The ORIGIN_KEY of the placed step History recomputes now: its result comes back from the same origin as before.
_body_origin = None
# While a mesh is edited (subd_body.py) the bodies made from it are meshed as coarsely as during a drag.
_draft = False


@contextlib.contextmanager
def draft_meshes():
    """Results inside get the quick mesh of a dragged size; forget them in the viewport once the edit is over."""
    global _draft
    before, _draft = _draft, True
    try:
        yield
    finally:
        _draft = before


def brep_only_request(request):
    if _draft:
        request = {**request, "draft_mesh": True}
    if _body_origin is not None:
        request = {**request, "body_origin": _body_origin}
    return {**request, "brep_only": True} if _brep_only else request


@contextlib.contextmanager
def step_output(context, obj):
    """Requests inside recompute the History step `obj`, not the one being visited."""
    global _brep_only, _body_origin
    before = _brep_only, _body_origin
    _body_origin = placed_origin(obj)
    _brep_only = obj.type == "EMPTY" and not obj.visible_get(view_layer=context.view_layer)
    try:
        yield
    finally:
        _brep_only, _body_origin = before


def with_origin(obj, request):
    """A request that recomputes the placed step `obj` (None: a new one), for a result in the object's own space."""
    if obj is None or ORIGIN_KEY not in obj:
        return request
    return {**request, "body_origin": list(obj[ORIGIN_KEY])}


def run_engine_many(context, requests, *, mesh_output=False, resolution=None):
    """Compute independent requests side by side: results in order, an `engine_pool.Failure` for each error."""
    linear, angular = resolution if resolution is not None else preview_resolution(context, mesh_output)
    payloads = [{**brep_only_request(request), **resolution_fields(linear, angular)}
                for request in requests]
    return run_payloads(context, payloads)


def run_payloads(context, payloads):
    count = engine_processes(context)
    if len(payloads) == 1 or count <= 1:
        results = []
        with engine_pool.immediate():
            for payload in payloads:
                try:
                    results.append(run_engine(context, payload, resolution=(payload["deflection"],
                                                                             payload["angular_deflection"])))
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    results.append(engine_pool.Failure(str(error)))
        return results
    python = engine_python(context)
    if warm_mode(context):
        try:
            main = warm_engine(context)
            _engine_pool.resize(python, ENGINE, count - 1)
            return _engine_pool.run(payloads, main)
        except OSError:
            pass
    return engine_pool.run_detached(python, ENGINE, payloads, count)


ABANDONED_WAIT = 3.0   # seconds to let an abandoned preview finish before a fresh engine process is started


def run_engine(context, request, source=None, destination=None, *, mesh_output=False, resolution=None):
    request = brep_only_request(request)
    if _draft and resolution is None:
        resolution = drag_resolution(context)
    batch = engine_pool.active()
    if batch is not None and source is None and destination is None:
        linear, angular = resolution if resolution is not None else preview_resolution(context, mesh_output)
        answer = batch.answer({**request, **resolution_fields(linear, angular)})
        if answer is not None:
            return answer
    if (not bpy.app.background and context.workspace and context.workspace.get(WORKSPACE_KEY)
            and source is None and destination is None):
        try:
            warm_engine(context).settle(ABANDONED_WAIT)
            job = start_engine_request(context, request, mesh_output=mesh_output, resolution=resolution)
        except OSError:
            job = None
        if job is not None:
            return job.wait()
    python = engine_python(context)
    with TemporaryDirectory(prefix="blender-cad-") as folder:
        work = Path(folder)
        if source is not None:
            shutil.copyfile(source, work / "model.step")
        if source is not None or destination is not None:
            request["path"] = "model.step"
        linear, angular = resolution if resolution is not None else preview_resolution(context, mesh_output)
        payload = {**request, **resolution_fields(linear, angular)}
        (work / "request.json").write_text(json.dumps(payload), encoding="utf-8")
        process = subprocess.run(
            [str(python), "-I", str(ENGINE), "request.json", "response.json"],
            cwd=work,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            timeout=60,
            check=False,
        )
        response = work / "response.json"
        if process.returncode or not response.is_file():
            detail = process.stderr.strip().splitlines()
            suffix = f" {detail[-1]}" if detail else ""
            raise ValueError(f"CAD engine exited with code {process.returncode}.{suffix}")
        result = json.loads(response.read_text(encoding="utf-8"))
        if "error" in result:
            raise ValueError(result["error"])
        if destination is not None:
            # Stage next to the destination so a failed export preserves the original.
            target = Path(destination)
            with TemporaryDirectory(prefix=".cad-step-", dir=target.parent) as staging:
                staged = Path(staging) / "model.step"
                shutil.copyfile(work / "model.step", staged)
                staged.replace(target)
        return result


def millimeters_per_unit(scene):
    return scene.unit_settings.scale_length * 1000.0


def placement(obj):
    """The object's world matrix from its own transform and its parents'. Blender leaves matrix_world as it
    was for an object hidden with hide_viewport (a History source): moved while hidden, it kept the old
    placement, and a fused ball was sent to the engine at the origin instead of where it stands."""
    chain, item = [], obj
    while item is not None:
        chain.append(item)
        item = item.parent
    if not any(item.hide_viewport for item in chain):
        return obj.matrix_world
    if obj.parent is None:
        return obj.matrix_basis
    return placement(obj.parent) @ obj.matrix_parent_inverse @ obj.matrix_basis


def cad_matrix(context, obj, *, matrix=None):
    scale = millimeters_per_unit(context.scene)
    if matrix is None:
        matrix = placement(obj)
    return [
        [matrix[row][column] * (scale if column == 3 else 1.0)
         for column in range(4)]
        for row in range(3)
    ]


def solid_payload(context, obj, brep=None):
    return {"brep": obj[BREP_KEY] if brep is None else brep, "matrix": cad_matrix(context, obj)}


def boolean_bodies(context):
    """Selected bodies a Boolean can take: solids and open bodies (the engine closes flat openings for it)."""
    return [obj for obj in context.selected_objects if obj.get(BREP_KEY) and curves.REGION_KEY not in obj]


def selected_for_export(context):
    return [obj for obj in context.selected_objects if obj.get(BREP_KEY) or curves.is_profile(obj)]


def preview_mesh(context, name, result):
    scale = millimeters_per_unit(context.scene)
    mesh = bpy.data.meshes.new(name)
    try:
        vertices = [tuple(value / scale for value in point) for point in result["vertices"]]
        mesh.from_pydata(vertices, [], result["triangles"])
        mesh.update()
        if result.get("face_indices"):
            indices = mesh.attributes.new(FACE_ATTRIBUTE, "INT", "FACE")
            indices.data.foreach_set("value", result["face_indices"])
            mesh[FACE_TYPES_KEY] = json.dumps(result["surface_types"])
            shade_preview(mesh, result["face_indices"], result["surface_types"])
    except Exception:
        bpy.data.meshes.remove(mesh)
        raise

    return mesh


def shade_preview(mesh, faces, surfaces):
    mesh.polygons.foreach_set("use_smooth", [surfaces[face - 1] != "Plane" for face in faces])
    first_face, sharp = {}, set()
    for polygon, face in zip(mesh.polygons, faces):
        for edge in polygon.edge_keys:
            if first_face.setdefault(edge, face) != face:
                sharp.add(edge)
    for edge in mesh.edges:
        if edge.key in sharp:
            edge.use_edge_sharp = True


def copy_materials(source, destination):
    for material in source.materials:
        destination.materials.append(material)


def is_sketch_item(obj):
    """What belongs in the Sketch collection: a sketch, a CAD curve or a sketch's regions."""
    if obj.type != "EMPTY":
        return False
    if obj.get(sketch_editor.SKETCH_GROUP) or curves.REGION_KEY in obj:
        return True
    return BREP_KEY not in obj and any(
        key in obj for key in (curves.SKETCH_KEY, curves.CIRCLE_KEY, curves.SPIRAL_KEY, curves.TRIMMED_KEY))


def gather_sketch_items(context, collection):
    """Move sketches and curves lying in the scene's own collection to the Sketch collection, which must be shown.
    Earlier versions left them there while it was hidden."""
    root = context.scene.collection
    for obj in [obj for obj in root.objects if is_sketch_item(obj)]:
        if obj.name not in collection.objects:
            collection.objects.link(obj)
        root.objects.unlink(obj)


def creation_collection(context, role=None, *, reveal=True):
    """The collection new objects of `role` go to. `reveal` shows it when it is unchecked or hidden, so that the
    new object is seen."""
    root = context.scene.collection
    active = context.collection or root
    if not context.scene.cad_workbench_auto_collections:
        return active
    if role is None:
        return root if active.get(COLLECTION_ROLE_KEY) in COLLECTION_NAMES else active

    collection = next((child for child in root.children if child.get(COLLECTION_ROLE_KEY) == role), None)
    if collection is None:
        collection = bpy.data.collections.new(COLLECTION_NAMES[role])
        collection[COLLECTION_ROLE_KEY] = role
        root.children.link(collection)
        context.view_layer.update()
    if reveal:
        layer = context.view_layer.layer_collection.children[collection.name]
        if layer.exclude or layer.hide_viewport or collection.hide_viewport:
            collection.hide_viewport = False
            layer.exclude = False
            layer.hide_viewport = False
            context.view_layer.update()
            # Blender forgets the hidden state of single objects while their collection is unchecked.
            for obj in collection.objects:
                if ((obj.get(curves.TRIM_REMOVED_KEY) or sketch_ops.REGION_EMPTY_KEY in obj)
                        and obj.name in context.view_layer.objects):
                    obj.hide_set(True)
        if role == "SKETCH":
            gather_sketch_items(context, collection)
    return collection


def hide_marker(obj):
    """Hide the axes Blender draws at the origin of a CAD object's empty: the add-on draws the body or curve itself.
    Every other kind of empty shows from some zoom on, since its size has a lower limit; an image empty has
    switches that hide it at any scale."""
    obj.empty_display_size = 0.0001
    obj.empty_display_type = "IMAGE"
    obj.show_empty_image_perspective = obj.show_empty_image_orthographic = False


def hide_old_markers():
    """The same for CAD objects saved by earlier versions. Empties of the user, and markers the user changed, stay."""
    for obj in bpy.data.objects:
        if (obj.type == "EMPTY" and obj.library is None and obj.empty_display_type == "PLAIN_AXES"
                and abs(obj.empty_display_size - OLD_MARKER_SIZE) < 1e-7
                and any(key.startswith("cad_workbench_") for key in obj.keys())):
            hide_marker(obj)


def origin_matrix(obj):
    """From the object's own space to the world its step was computed in (see ORIGIN_KEY)."""
    if ORIGIN_KEY not in obj:
        return Matrix.Identity(4)
    scene = obj.users_scene[0] if obj.users_scene else bpy.context.scene
    units = millimeters_per_unit(scene)
    return Matrix.Translation(Vector([value / units for value in obj[ORIGIN_KEY]]))


def placed_origin(obj):
    """The origin the engine returns a placed step from. Other steps are moved afterwards (kept_from_origin): their
    blends reuse the source's mesh, which a moved shape would lose."""
    return list(obj[ORIGIN_KEY]) if ORIGIN_KEY in obj and is_placed_step(obj) else None


def step_frame(obj):
    """The world frame in which a tool that edits the step `obj` gets its results: the source's space, moved along
    with the body. The same as the object's own unless its origin was centered."""
    return obj.matrix_world @ origin_matrix(obj).inverted_safe()


def shifted_mesh(result, origin):
    """An engine result with its viewport mesh in coordinates measured from `origin` (mm)."""
    x, y, z = origin

    def shifted(points):
        return [(point[0] - x, point[1] - y, point[2] - z) for point in points]

    moved = {**result, **{key: shifted(result[key]) for key in ("vertices", "points") if key in result}}
    if "edges" in result:
        moved["edges"] = [shifted(edge) for edge in result["edges"]]
    if "cylinder" in result:
        moved["cylinder"] = {**result["cylinder"], "base": shifted([result["cylinder"]["base"]])[0]}
    return moved


def kept_from_origin(context, obj, result):
    """A new result of the step `obj`, computed in its source's space, in the space of its object (see ORIGIN_KEY)."""
    if ORIGIN_KEY not in obj or is_placed_step(obj) or not result.get("brep"):
        return result
    origin = list(obj[ORIGIN_KEY])
    brep = run_engine(context, {"action": "SHIFT_BODY", "brep": result["brep"], "origin": origin})["brep"]
    return {**shifted_mesh(result, origin), "brep": brep}


def chain_origin(step, source):
    """How far (mm) the space of `step` is from that of `source`, an earlier step of the same body."""
    offset, seen = (0.0, 0.0, 0.0), set()   # plain numbers: a Vector keeps seven digits only
    while step is not None and step != source and step not in seen:
        seen.add(step)
        if ORIGIN_KEY in step and not is_placed_step(step):
            offset = tuple(a + b for a, b in zip(offset, step[ORIGIN_KEY]))
        step = step.cad_workbench_operand_a
    return offset if step == source else (0.0, 0.0, 0.0)


def follow_source_origin(step, source, offset):
    """The B-rep of `source` is measured from a new origin now, `offset` (mm) in its old space: the points `step`
    keeps in that space follow, so that it gives the same body at the same place when it is recomputed."""
    if step.cad_workbench_operand_a != source or not step.get(BREP_KEY):
        return   # a tool, a path or a target is placed by its own object
    if arrays.ARRAY_KEY in step:
        arrays.move_pivot(step, offset)   # copies turn about, or lie on, the place the source's origin had
        return
    if is_placed_step(step):
        return

    def moved(point):
        return [float(a - b) for a, b in zip(point, offset)]

    step[ORIGIN_KEY] = moved(step.get(ORIGIN_KEY, (0.0, 0.0, 0.0)))
    for key in (face_tools.SPLIT_KEY, move_topology.KEY, revolve.REVOLVE_KEY):
        if key not in step:
            continue
        settings = json.loads(step[key])
        if key == revolve.REVOLVE_KEY:
            settings["origin"] = moved(settings["origin"])
        if "plane" in settings:
            settings["plane"] = [moved(settings["plane"][0]), settings["plane"][1]]
        if "endpoints" in settings:
            settings["endpoints"] = [[edge, moved(point)] for edge, point in settings["endpoints"]]
        if settings.get("vertex_points"):
            settings["vertex_points"] = [moved(point) for point in settings["vertex_points"]]
        step[key] = json.dumps(settings)


def move_origin(context, obj, brep, middle):
    """Put the origin of `obj` in the middle of its body, which stays where it is. Returns (B-rep from the new
    origin, offset in mm), or None when it is there already. `middle` (mm) is the middle of its mesh."""
    units = millimeters_per_unit(context.scene)
    moved = run_engine(context, {"action": "CENTER_BODY", "brep": brep, "middle": list(middle), "units": units})
    offset = moved["offset"]
    if not any(offset):
        return None
    obj.location = obj.matrix_basis @ Vector([value / units for value in offset])
    obj[ORIGIN_KEY] = [a + b for a, b in zip(obj.get(ORIGIN_KEY, (0.0, 0.0, 0.0)), offset)]
    context.view_layer.update()
    return moved["brep"], offset


def centered_result(context, obj, result):
    """A new body's engine result with the object's origin moved to the middle of the body."""
    if not result.get("vertices"):
        return result
    middle = [(min(axis) + max(axis)) / 2 for axis in zip(*result["vertices"])]
    try:
        moved = move_origin(context, obj, result["brep"], middle)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"CAD Workbench: the origin of {obj.name} could not be centered: {error}")
        return result
    if moved is None:
        return result
    brep, offset = moved
    return {**shifted_mesh(result, offset), "brep": brep}


def is_placed_step(obj):
    """A step computed in the world from placed bodies or curves, not in the space of the body it edits."""
    return bool(obj.get(BOOLEAN_KEY)) or any(key in obj for key in (
        surfaces.SURFACE_FEATURE, bridge_surface.KEY, mirror.MIRROR_KEY, arrays.ARRAY_KEY))


def can_center_body(obj):
    """Bodies whose origin can move: all but a sketch's fill, which lies in the sketch, and linked ones."""
    return (obj.type == "EMPTY" and bool(obj.get(BREP_KEY)) and curves.REGION_KEY not in obj
            and obj.library is None and obj.override_library is None)


def center_body(context, obj):
    """Move an existing body's origin to its middle; the body, its children and the History steps built from it
    keep their place in the world. Returns True when the origin moved."""
    model = viewport.geometry(context, obj)
    if model is None or not model.vertices:
        return False
    units = millimeters_per_unit(context.scene)
    moved = move_origin(context, obj, obj[BREP_KEY], [(low + high) / 2 * units for low, high in model.bounds])
    if moved is None:
        return False
    obj[BREP_KEY], offset = moved
    back = Vector([-value / units for value in offset])
    for child in obj.children:
        # Only the location changes: setting matrix_world would round the rotation, and it does not work out
        # for a child or parent that is hidden.
        child.location += child.matrix_parent_inverse.to_3x3().inverted_safe() @ back
    for step in context.scene.objects:
        if step != obj:
            follow_source_origin(step, obj, offset)
    context.view_layer.update()
    return True


def left_origin(result):
    """Whether a recomputed body lies wholly to one side of its origin: its sources were moved away."""
    return bool(result.get("vertices")) and any(
        min(axis) > 1e-3 or max(axis) < -1e-3 for axis in zip(*result["vertices"]))


def apply_solid(context, name, result, at_cursor=False, *, collection=None, center=False):
    obj = bpy.data.objects.new(name, None)
    hide_marker(obj)
    (collection if collection is not None else creation_collection(context, "OPERATION")).objects.link(obj)
    if at_cursor:
        obj.location = context.scene.cursor.location
    if obj.visible_get(view_layer=context.view_layer):
        for selected in context.selected_objects:
            selected.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj
    if center:
        result = centered_result(context, obj, result)
    store_geometry(obj, result)
    viewport.remember(context, obj, result)
    return obj


def store_geometry(obj, geometry):
    obj[BREP_KEY] = geometry["brep"]
    obj[SURFACE_KEY] = not geometry["solid"]
    if "cut_phase" in geometry:
        obj[CUT_PHASE_KEY] = geometry["cut_phase"]
    for field, key in (("junction_edges", JUNCTIONS_KEY), ("fillet_faces", FILLET_FACES_KEY),
                       ("history_faces", HISTORY_FACES_KEY)):
        if field in geometry:
            obj[key] = json.dumps(geometry[field])
        elif key in obj:
            del obj[key]


def direct_steps(obj):
    return json.loads(obj.get(DIRECT_KEY, "[]"))


def cylinder_dimensions(dimensions, steps):
    radius, height = dimensions
    bottom, top = 0.0, height
    for kind, offset in steps:
        if kind == "RADIUS":
            radius += offset
        elif kind == "TOP":
            top += offset
        else:
            bottom += offset
        if radius <= 0.001 or top - bottom <= 0.001:
            raise ValueError("A cylinder history step collapses the radius or height.")
    return (radius, top - bottom), bottom


def primitive_request(kind, dimensions, steps=(), *, centered=False):
    start_mm = 0.0
    if kind == "CYLINDER":
        dimensions, start_mm = cylinder_dimensions(dimensions, steps)
    return {
        "action": "PRIMITIVE", "primitive": kind, "dimensions": dimensions,
        "start_mm": start_mm, "centered": centered,
    }


def build_primitive(context, kind, dimensions, steps=(), *, centered=False):
    return run_engine(context, primitive_request(kind, dimensions, steps, centered=centered))


def operands(obj):
    return obj.cad_workbench_operand_a, obj.cad_workbench_operand_b


def boolean_operands(obj):
    """All the bodies of a Boolean step: the base, the second body, then any further ones."""
    return *operands(obj), *sketch_ops.region_sources(obj)


def boolean_request(context, kind, *bodies, pending=None, cut_phase=0.0, check_cut_overlap=False):
    pending = pending or {}
    shapes = []
    for obj in bodies:
        item = solid_payload(context, obj, pending.get(obj, {}).get("brep"))
        if kind == "CUT" and obj.get(PRIMITIVE_KEY) == "CYLINDER":
            item["cylinder"] = True
        shapes.append(item)
    return {
        "action": "BOOLEAN", "kind": kind, "operands": shapes,
        **({"cut_phase": cut_phase, "check_cut_overlap": check_cut_overlap} if kind == "CUT" else {}),
    }


def build_boolean(context, kind, *bodies, pending=None, cut_phase=0.0):
    return run_engine(context, boolean_request(context, kind, *bodies, pending=pending, cut_phase=cut_phase))


def remap_rims(context, source, settings, pending):
    """The settings after a change of size upstream. The faces and edges keep their numbers, except the rims of round
    holes: a wider hole can run over the seam of a ball, which numbers its rims anew."""
    old, new = source.get(BREP_KEY), pending[source].get("brep")
    if BOOLEAN_KEY not in source or not (old and new) or "edge" not in settings or settings.get("loop"):
        return settings

    def mapped(edge):
        try:
            return run_engine(context, {"action": "REMAP_TOPOLOGY", "old": old, "new": new, "shift": (0, 0, 0),
                                        "edges": [edge], "rims_only": True})["edges"][0]
        except ValueError:
            return edge

    numbers = {edge: mapped(edge) for edge in dict.fromkeys([settings["edge"], *settings.get("edges", ())])}
    updated = {**settings, "edge": numbers[settings["edge"]]}
    if "edges" in settings:
        updated["edges"] = list(dict.fromkeys(numbers[edge] for edge in settings["edges"]))
    return updated


def remap_without_step(context, source, settings, pending):
    """The settings of a step on `source`, which lost an earlier step of its History. Faces and edges are found where
    they were: their numbers shift with every face that is gone. `lost_parts` of the result counts by source what went
    with the removed step; a step with nothing left to work on raises."""
    numbers = {name: list(dict.fromkeys(items)) for name, items in (
        ("edges", [*([settings["edge"]] if "edge" in settings else ()), *settings.get("edges", ()),
                   *(edge for edge, _ in settings.get("endpoints", ()) if edge)]),
        ("faces", [*([settings["face"]] if "face" in settings else ()), *settings.get("faces", ())]),
        ("vertices", settings.get("vertices", ())),
    )}
    if not any(numbers.values()):
        return settings
    old, new = source.get(BREP_KEY), pending[source].get("brep")
    if not (old and new):
        raise ValueError("The original geometry is no longer available.")
    blend = "distance" in settings and "edge" in settings and settings.get("kind", "CHAMFER") in {"FILLET", "CHAMFER"}
    reshaped = isinstance(pending[source]["lost_parts"], subd_body.Reshaped)
    found = run_engine(context, {"action": "REMAP_WITHOUT_STEP", "old": old, "new": new, "blend": blend and not reshaped,
                                 "nearest": reshaped, **numbers})
    edges, faces, vertices, chains = ({int(number): item for number, item in found[name].items()}
                                      for name in ("edges", "faces", "vertices", "chains"))
    gone = ("What this step works on is gone from the edited mesh." if reshaped else
            "What this step works on went with the removed step. Delete it too: turn on Also Delete Dependent Steps.")
    updated, lost = dict(settings), 0
    if "edge" in settings:
        picked = settings.get("edges") or [settings["edge"]]
        runs = {edge: chains.get(edge) or edges[edge] for edge in dict.fromkeys([settings["edge"], *picked])}
        left = list(dict.fromkeys(new for edge in picked for new in runs[edge]))
        lost = sum(not runs[edge] for edge in dict.fromkeys(picked))
        if not left or lost and not blend:
            raise ValueError(gone)
        updated["edge"] = (runs[settings["edge"]] or left)[0]
        if "edges" in settings or blend and len(left) > 1:
            updated["edges"] = left
    if "face" in settings or "faces" in settings:
        picked = settings.get("faces") or [settings["face"]]
        left = list(dict.fromkeys(new for face in picked for new in faces[face]))
        lost += sum(not faces[face] for face in dict.fromkeys(picked))
        if not left:
            raise ValueError(gone)
        if "face" in settings:
            updated["face"] = (faces[settings["face"]] or left)[0]
        if settings.get("faces"):
            updated["faces"] = left
    if settings.get("vertices"):
        moved = [vertices[number] for number in settings["vertices"]]
        if None in moved:
            raise ValueError(gone)
        updated["vertices"] = [number for number, _ in moved]
        updated["vertex_points"] = [point for _, point in moved]
    if "face" in settings and (shift := found["face_shifts"].get(str(settings["face"]))):
        if "plane" in settings:
            point, normal = settings["plane"]
            updated["plane"] = [[a + b for a, b in zip(point, shift)], normal]
        if "endpoints" in settings:
            ends = []
            for edge, point in settings["endpoints"]:
                if edge and not edges[edge]:
                    raise ValueError(gone)
                ends.append([edges[edge][0] if edge else edge, [a + b for a, b in zip(point, shift)]])
            updated["endpoints"] = ends
    if lost:
        pending[source]["lost_parts"][source.name] = lost
    return updated


def remap_step(context, source, settings, pending, shift):
    if source is None or source not in pending or pending[source].get("brep") == source.get(BREP_KEY):
        return settings
    if "lost_parts" in pending[source]:
        return remap_without_step(context, source, settings, pending)
    if shift is None:
        if (face_tools.SPLIT_KEY not in source and curve_cut.CURVE_CUT_KEY not in source
                and not pending[source].get("aligned_push")):
            return remap_rims(context, source, settings, pending)
        # Reconnecting or merging faces can change face and edge numbering.
        shift = (0, 0, 0)
    if not pending[source].get("brep") or not source.get(BREP_KEY):
        raise ValueError("The original geometry is no longer available.")
    request = {"action": "REMAP_TOPOLOGY", "old": source[BREP_KEY], "new": pending[source]["brep"], "shift": shift}
    if "edge" in settings:
        if FILLET_FACES_KEY in source and pending[source].get("fillet_faces"):
            request["fillet_faces"] = [json.loads(source[FILLET_FACES_KEY]), pending[source]["fillet_faces"]]
        numbers = list(dict.fromkeys([settings["edge"], *settings.get("edges", ())]))
        result = run_engine(context, {**request, "edges": numbers})["edges"]
        mapped = dict(zip(numbers, result))
        updated = {**settings, "edge": mapped[settings["edge"]]}
        if "edges" in settings:
            # Pieces of one rim can come back as one edge: each edge once.
            updated["edges"] = list(dict.fromkeys(mapped[edge] for edge in settings["edges"]))
        if settings.get("loop") and settings.get("faces"):
            # Loop Split limited to selected faces keeps its faces too.
            updated["faces"] = [run_engine(context, {**request, "face": face})["face"] for face in settings["faces"]]
        return updated
    if "face" in settings:
        if faces := settings.get("faces"):
            mapped = {
                face: run_engine(context, {**request, "face": face})["face"]
                for face in dict.fromkeys([settings["face"], *faces])
            }
            if len(set(mapped.values())) != len(mapped):
                raise ValueError("The selected faces merged after rebuilding.")
            return {**settings, "face": mapped[settings["face"]], "faces": [mapped[face] for face in faces]}
        result = run_engine(context, {**request, "face": settings["face"]})
        updated = {**settings, "face": result["face"]}
        if "plane" in settings:
            if result["face_shift"] is None:
                raise ValueError("The split plane could not be located after rebuilding.")
            point, normal = settings["plane"]
            updated["plane"] = [[a + b for a, b in zip(point, result["face_shift"])], normal]
        if "endpoints" in settings and result.get("face_shift") is not None:
            # A cut drawn along the surface follows its face when the face moves.
            updated["endpoints"] = [[edge, [a + b for a, b in zip(point, result["face_shift"])]]
                                    for edge, point in settings["endpoints"]]
        return updated
    return settings


CUT_TURNS = (1.6, 3.5)   # further turns of a cutter about its axis, when a blend does not build on the cut


def build_on_cut(context, source, settings, pending, shift, only_user, build):
    """The settings mapped to the rebuilt `source` and the blend `build` makes with them. Open CASCADE sometimes
    cannot blend the rim of a round cut because of where the seam of the cutter meets it: the cut is then made again
    with the cylinder turned about its axis, which gives the same body. `only_user`: no other step uses `source`."""
    try:
        mapped = remap_step(context, source, settings, pending, shift)
        return mapped, build(mapped, pending)
    except ValueError:
        if not (only_user and source in pending and source.get(BOOLEAN_KEY) == "CUT"
                and any(body is not None and body.get(PRIMITIVE_KEY) == "CYLINDER" for body in boolean_operands(source)[1:])):
            raise
        for turn in CUT_TURNS:
            try:
                with step_output(context, source):
                    cut = build_boolean(context, "CUT", *boolean_operands(source), pending=pending,
                                        cut_phase=pending[source].get("cut_phase", 0.0) + turn)
                if "lost_parts" in pending[source]:
                    cut["lost_parts"] = pending[source]["lost_parts"]
                trial = {**pending, source: cut}
                mapped = remap_step(context, source, settings, trial, shift)
                result = build(mapped, trial)
            except ValueError:
                continue
            pending[source] = cut
            return mapped, result
        raise


def history_inputs(obj):
    if obj is None:
        return ()
    if curves.EXTRUSION_KEY in obj:
        return operands(obj) if obj.cad_workbench_operand_b else (obj.cad_workbench_operand_a,)
    if revolve.REVOLVE_KEY in obj:
        return operands(obj) if obj.cad_workbench_operand_b else (obj.cad_workbench_operand_a,)
    if curves.REGION_KEY in obj or surfaces.SURFACE_FEATURE in obj:
        return sketch_ops.region_sources(obj)
    if curve_cut.CURVE_CUT_KEY in obj:
        return operands(obj)
    if offset_tools.KEY in obj:
        return operands(obj) if obj.cad_workbench_operand_b else (obj.cad_workbench_operand_a,)
    if bridge.KEY in obj or bridge_surface.KEY in obj:
        return operands(obj)
    if any(key in obj for key in (chamfers.CHAMFER_KEY, direct_features.FEATURE_KEY, face_tools.SPLIT_KEY,
                                  face_tools.REMOVE_FACE_KEY, mirror.MIRROR_KEY, surface_edit.KEY,
                                  move_topology.KEY)):
        return (obj.cad_workbench_operand_a,)
    if arrays.ARRAY_KEY in obj:
        return operands(obj) if obj.cad_workbench_operand_b else (obj.cad_workbench_operand_a,)
    if obj.get(BOOLEAN_KEY):
        return boolean_operands(obj)
    return ()


def hide_history_source(context, obj):
    if obj.name in context.view_layer.objects:
        obj.hide_set(True)
    if obj.library is None and len(obj.users_scene) <= 1:
        obj[HISTORY_HIDDEN_KEY] = True
        obj.hide_viewport = True
    # A new step consumed `obj`: a Live Mirror of it moves on to the new step.
    mirror.on_consumed(context, obj)


def show_history_source(context, obj):
    if obj.get(HISTORY_HIDDEN_KEY):
        obj[HISTORY_HIDDEN_KEY] = False
        obj.hide_viewport = False
        context.view_layer.update()
    if obj.name in context.view_layer.objects:
        obj.hide_set(False)


def upgrade_history_visibility(context):
    scene = context.scene
    if scene.get(HISTORY_VISIBILITY_VERSION) or scene.library is not None:
        return
    classical = (direct_features.FEATURE_KEY, chamfers.CHAMFER_KEY, face_tools.SPLIT_KEY,
                 face_tools.REMOVE_FACE_KEY, surface_edit.KEY)
    for feature in list(scene.objects):
        if feature.get(BOOLEAN_KEY) or curve_cut.CURVE_CUT_KEY in feature:
            consumed = history_inputs(feature)
        elif any(key in feature for key in classical):
            consumed = (feature.cad_workbench_operand_a,)
        elif curves.FACE_EXTRUSION_KEY in feature:
            source = feature.cad_workbench_operand_a
            consumed = (sketch_ops.extrusion_join_target(feature),)
            if source is not None and source.get(curves.REGION_KEY) and source.hide_get(view_layer=context.view_layer):
                consumed += (source,)
        elif surfaces.SURFACE_FEATURE in feature:
            consumed = surfaces.consumed_sources(sketch_ops.region_sources(feature), surfaces.settings(feature))
        else:
            continue
        for source in consumed:
            if source is not None and source.name in scene.objects and HISTORY_HIDDEN_KEY not in source:
                hide_history_source(context, source)
    legacy = scene.collection.children.get("Collection")
    if (scene.cad_workbench_auto_collections and legacy is not None and legacy.library is None
            and legacy.users == 1 and not legacy.children and legacy.objects
            and COLLECTION_ROLE_KEY not in legacy
            and all(obj.get(BREP_KEY) and history_inputs(obj) for obj in legacy.objects)
            and not any(child.get(COLLECTION_ROLE_KEY) == "OPERATION" for child in scene.collection.children)):
        legacy.name = COLLECTION_NAMES["OPERATION"]
        legacy[COLLECTION_ROLE_KEY] = "OPERATION"
    scene[HISTORY_VISIBILITY_VERSION] = True


def history_consumers(scene):
    consumers = {}
    for node in scene.objects:
        for source in history_inputs(node):
            if source is not None:
                consumers.setdefault(source, set()).add(node)
    return consumers


def frozen_blocked(scene, consumers=None):
    """Hidden intermediate steps whose every user is frozen (or itself blocked): nothing visible needs them."""
    consumers = history_consumers(scene) if consumers is None else consumers
    blocked = set()
    changed = True
    while changed:
        changed = False
        for node, users in consumers.items():
            if (node in blocked or not node.get(HISTORY_HIDDEN_KEY) or not history_inputs(node)
                    or node.get(FROZEN_KEY)):
                continue
            if all(user.get(FROZEN_KEY) or user in blocked for user in users):
                blocked.add(node)
                changed = True
    return blocked


def history_upstream(obj):
    found, stack = [], [obj]
    while stack:
        node = stack.pop()
        if node is None or node in found:
            continue
        found.append(node)
        stack.extend(history_inputs(node))
    return found


def rebuild_history(context, pending, changed_profiles=None, *, moved=(), shift=None, skip_pending=(), force=()):
    changed_profiles = changed_profiles or {}
    pending = {obj: kept_from_origin(context, obj, result) for obj, result in pending.items()}
    moved = set(moved)
    force = set(force)
    updated_settings = {}
    cut_results = {}
    bridged = {}   # bridge curves recomputed in place, with their profile before, to undo on failure
    stale = set()

    # Visit dependencies first, then stage every new mesh before changing the file.
    resolved = set(pending)
    visiting = set()
    waiting = set()   # steps whose engine answer (or a source's) comes with the next parallel wave
    consumers = history_consumers(context.scene)
    required = set(consumers)
    blocked = frozen_blocked(context.scene, consumers)

    def changed(source):
        if source in changed_profiles or source in moved:
            return True
        if source not in pending:
            return False
        # A step recomputed to the very same B-rep changes nothing downstream.
        brep = pending[source].get("brep")
        return brep is None or brep != source.get(BREP_KEY)

    def visit(obj):
        inputs = history_inputs(obj)
        if obj in resolved or obj in waiting or not inputs:
            return
        if obj in visiting:
            raise ValueError("The CAD operation history contains a cycle.")
        visiting.add(obj)
        for source in inputs:
            visit(source)
        if any(source in waiting for source in inputs):
            waiting.add(obj)
            visiting.remove(obj)
            return
        # A skipped hidden step passes its staleness on to the frozen step it feeds.
        needed = any(changed(source) or (source in stale and source in blocked) for source in inputs)
        if needed and obj not in force and (obj.get(FROZEN_KEY) or obj in blocked):
            # Frozen: keep the stored result; the step is recomputed when it is unfrozen.
            stale.add(obj)
            needed = False
        if needed or obj in force:
            global _brep_only, _body_origin
            _body_origin = placed_origin(obj)
            _brep_only = obj.type == "EMPTY" and not obj.visible_get(view_layer=context.view_layer)
            try:
                if curves.FACE_EXTRUSION_KEY in obj:
                    topology = sketch_ops.extrusion_topology(obj)
                    settings = remap_step(context, inputs[0], topology, pending, shift)
                    pending[obj] = sketch_ops.build_face_extrusion(
                        context, inputs[0], settings["face"], obj[curves.EXTRUSION_KEY], pending,
                        along_normal=obj.get(sketch_ops.FACE_NORMAL_KEY, False),
                        join_target=sketch_ops.extrusion_join_target(obj), faces=settings.get("faces", ()),
                        region=sketch_ops.region_request(sketch_ops.extrusion_mode(obj)), **sketch_ops.extrusion_extras(obj),
                    )
                    if settings != topology:
                        key = sketch_ops.FACE_SET_KEY if "faces" in settings else curves.FACE_EXTRUSION_KEY
                        updated_settings[obj] = key, settings.get("faces", settings["face"])
                elif curves.EXTRUSION_KEY in obj:
                    source = inputs[0]
                    pending[obj] = curves.build_extrusion(
                        context, source, obj[curves.EXTRUSION_KEY], changed_profiles.get(source),
                        axis=obj.get(curves.EXTRUSION_AXIS_KEY, "PROFILE"), **curves.extrusion_sides(obj),
                    )
                elif revolve.REVOLVE_KEY in obj:
                    pending[obj] = revolve.build_revolve(context, obj, changed_profiles)
                elif curves.REGION_KEY in obj:
                    pending[obj] = sketch_ops.build_regions(
                        context, inputs, changed_profiles, reference=obj.cad_workbench_operand_a,
                        allow_empty=obj.cad_workbench_operand_a is not None and obj not in required,
                    )
                elif curve_cut.CURVE_CUT_KEY in obj:
                    config = curve_cut.settings(obj)
                    key = (*inputs, config["mode"], config.get("extend", False))
                    if key not in cut_results:
                        cut_results[key] = curve_cut.build(context, *inputs, config, pending, changed_profiles)
                    pieces = cut_results[key]
                    if len(pieces) != config["count"]:
                        raise ValueError("The curve cut now produces a different number of pieces.")
                    pending[obj] = pieces[config["piece"]]
                elif surfaces.SURFACE_FEATURE in obj:
                    settings = surfaces.settings(obj)
                    faces = []
                    for source, face in zip(inputs, settings["faces"], strict=True):
                        if face < 0:
                            face = -remap_step(context, source, {"edge": -face}, pending, shift)["edge"]
                        elif face > 0:
                            face = remap_step(context, source, {"face": face}, pending, shift)["face"]
                        faces.append(face)
                    mapped = {**settings, "faces": faces}
                    pending[obj] = surfaces.build(context, inputs, mapped, pending, changed_profiles)
                    if mapped != settings:
                        updated_settings[obj] = surfaces.SURFACE_FEATURE, mapped
                elif offset_tools.KEY in obj:
                    source = inputs[0]
                    settings = offset_tools.settings(obj)
                    mapped = remap_step(context, source, settings, pending, shift)
                    section = obj.cad_workbench_operand_b if mapped.get("shape") == "CUSTOM" else None
                    pending[obj] = run_engine(context, offset_tools.feature_request(context, source, mapped, pending,
                                                                                     section=section))
                    if mapped != settings:
                        updated_settings[obj] = offset_tools.KEY, mapped
                elif arrays.ARRAY_KEY in obj:
                    settings = arrays.array_settings(obj)
                    target = obj.cad_workbench_operand_b
                    surface_array = settings["kind"] == "SURFACE" or settings.get("placement") == "SURFACE"
                    mapped = remap_step(context, target, settings, pending, shift) if surface_array else settings
                    pending[obj] = arrays.build_array(context, inputs[0], target, mapped, pending, changed_profiles)
                    if mapped != settings:
                        updated_settings[obj] = arrays.ARRAY_KEY, mapped
                elif chamfers.CHAMFER_KEY in obj:
                    settings = chamfers.settings_for(obj)
                    mapped, pending[obj] = build_on_cut(
                        context, inputs[0], settings, pending, shift, consumers[inputs[0]] == {obj},
                        lambda mapped, built: chamfers.build_chamfer(context, inputs[0], mapped, built))
                    if mapped != settings:
                        updated_settings[obj] = chamfers.CHAMFER_KEY, mapped
                elif direct_features.FEATURE_KEY in obj:
                    settings = direct_features.settings_for(obj)
                    mapped, pending[obj] = build_on_cut(
                        context, inputs[0], settings, pending, shift, consumers[inputs[0]] == {obj},
                        lambda mapped, built: direct_features.build_feature(
                            context, inputs[0], mapped, built, updated_settings=updated_settings, moving=bool(moved)))
                    if pending[obj].get("trimmed_fillet"):
                        mapped = {**mapped, "trim_intersections": True}
                    if mapped != settings:
                        updated_settings[obj] = direct_features.FEATURE_KEY, mapped
                elif face_tools.SPLIT_KEY in obj:
                    settings = json.loads(obj[face_tools.SPLIT_KEY])
                    mapped = remap_step(context, inputs[0], settings, pending, shift)
                    pending[obj] = face_tools.build_split(context, inputs[0], mapped, pending)
                    if mapped != settings:
                        updated_settings[obj] = face_tools.SPLIT_KEY, mapped
                elif face_tools.REMOVE_FACE_KEY in obj:
                    settings = json.loads(obj[face_tools.REMOVE_FACE_KEY])
                    mapped = remap_step(context, inputs[0], settings, pending, shift)
                    pending[obj] = face_tools.build_remove(context, inputs[0], mapped, pending)
                    if mapped != settings:
                        updated_settings[obj] = face_tools.REMOVE_FACE_KEY, mapped
                elif surface_edit.KEY in obj:
                    source = inputs[0]
                    settings = json.loads(obj[surface_edit.KEY])
                    mapped = remap_step(context, source, settings, pending, shift)
                    brep = pending[source]["brep"] if source in pending else source[BREP_KEY]
                    pending[obj] = run_engine(context, surface_edit.request(brep, mapped))
                    if mapped != settings:
                        updated_settings[obj] = surface_edit.KEY, mapped
                elif bridge.KEY in obj:
                    # A curve result: recomputed in place, then rebuilt like an edited curve downstream.
                    bridged.setdefault(obj, (obj[curves.TRIMMED_KEY], obj[bridge.KEY]))
                    with engine_pool.immediate():   # changes the curve in place: not replayable
                        bridge.rebuild(context, obj, pending, shift)
                    changed_profiles[obj] = None
                elif bridge_surface.KEY in obj:
                    pending[obj] = bridge_surface.build(context, obj, pending)
                elif mirror.MIRROR_KEY in obj:
                    pending[obj] = mirror.build_mirror(context, inputs[0], json.loads(obj[mirror.MIRROR_KEY]), pending)
                elif move_topology.KEY in obj:
                    settings = move_topology.settings_of(obj)
                    mapped = remap_step(context, inputs[0], settings, pending, shift)
                    pending[obj] = move_topology.build_move(context, inputs[0], mapped, pending)
                    if mapped.get("vertices") and pending[obj].get("vertex_points"):
                        mapped = {**mapped, "vertex_points": pending[obj]["vertex_points"]}
                    if mapped != settings:
                        updated_settings[obj] = move_topology.KEY, mapped
                else:
                    if any(source is None or not source.get(BREP_KEY) for source in inputs):
                        raise ValueError("Missing source solid.")
                    pending[obj] = build_boolean(context, obj[BOOLEAN_KEY], *inputs, pending=pending,
                                                 cut_phase=obj.get(CUT_PHASE_KEY, 0.0))
                if obj in pending:
                    pending[obj] = kept_from_origin(context, obj, pending[obj])
                    lost = next((pending[source]["lost_parts"] for source in inputs
                                 if "lost_parts" in pending.get(source, ())), None)
                    if lost is not None:   # an earlier step is gone: the numbers on this one shift too
                        pending[obj] = {**pending[obj], "lost_parts": lost}
            except engine_pool.Deferred:
                # Builders only read state before their engine call: replaying the step later is safe.
                pending.pop(obj, None)
                waiting.add(obj)
                visiting.remove(obj)
                return
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                raise ValueError(f"{obj.name}: {error}") from error
            finally:
                _brep_only, _body_origin = False, None
        visiting.remove(obj)
        resolved.add(obj)

    # Independent steps run side by side: each wave visits the whole history, steps whose engine answer
    # is not known yet wait, and their requests are computed together before the next wave.
    batch = engine_pool.Batch() if engine_processes(context) > 1 else None
    started = time.perf_counter()
    try:
        with engine_pool.collecting(batch):
            while True:
                waiting.clear()
                for node in context.scene.objects:
                    visit(node)
                if not waiting:
                    break
                if batch is None or not batch.wanted:
                    raise ValueError("The CAD history could not be scheduled.")
                batch.compute(lambda payloads: run_payloads(context, payloads))
        if batch is not None and batch.parallel > 1:
            print(f"CAD Workbench: History rebuilt in {time.perf_counter() - started:.2f} s, "
                  f"{batch.waves} waves, up to {batch.parallel} steps at once")
    except Exception:
        for obj, (profile, config) in bridged.items():
            obj[curves.TRIMMED_KEY], obj[bridge.KEY] = profile, config
        raise

    for node in skip_pending:
        pending.pop(node, None)
    for node in stale:
        node[STALE_KEY] = True
    for node in pending:
        if STALE_KEY in node and node not in stale:
            del node[STALE_KEY]
    staged = {}
    try:
        for obj, geometry in pending.items():
            if obj.type == "MESH" and not geometry.get("empty"):
                mesh = preview_mesh(context, obj.data.name, geometry)
                staged[obj] = mesh
                copy_materials(obj.data, mesh)
    except Exception:
        for mesh in staged.values():
            bpy.data.meshes.remove(mesh)
        raise
    for obj, result in pending.items():
        if result.get("empty"):
            if sketch_ops.REGION_EMPTY_KEY not in obj:
                obj[sketch_ops.REGION_EMPTY_KEY] = not obj.hide_get()
            obj.hide_set(True)
            continue
        if sketch_ops.REGION_EMPTY_KEY in obj:
            if obj[sketch_ops.REGION_EMPTY_KEY]:
                obj.hide_set(False)
            del obj[sketch_ops.REGION_EMPTY_KEY]
        if obj in staged:
            old_mesh = obj.data
            obj.data = staged[obj]
            if old_mesh.users == 0:
                bpy.data.meshes.remove(old_mesh)
        store_geometry(obj, result)
        if "triangles" in result:   # a hidden step came back without its mesh: meshed when shown
            viewport.remember(context, obj, result)
    for obj, (key, settings) in updated_settings.items():
        obj[key] = json.dumps(settings) if isinstance(settings, dict) else settings
    for obj, result in pending.items():
        # Sources moved far off leave the origin behind (a Loft's curves, a Live Mirror's original). A body other
        # steps are built from keeps it: their settings are in its space.
        if (ORIGIN_KEY in obj and not consumers.get(obj) and not result.get("empty") and left_origin(result)
                and obj.visible_get(view_layer=context.view_layer)):
            try:
                center_body(context, obj)
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                print(f"CAD Workbench: the origin of {obj.name} could not be centered: {error}")
    return len(pending)


def update_primitive(context, obj, dimensions, position=None):
    old_dimensions = tuple(obj[DIMENSIONS_KEY])
    pending = {}
    if dimensions != old_dimensions:
        pending[obj] = build_primitive(context, obj[PRIMITIVE_KEY], dimensions, direct_steps(obj),
                                       centered=bool(obj.get(BOX_CENTER_KEY)))
    context.view_layer.update()
    scale = millimeters_per_unit(context.scene)
    previous_position = placement(obj).translation.copy()   # a hidden source's matrix_world is stale
    delta = (Vector(position) - previous_position * scale) / scale if position is not None else Vector((0, 0, 0))
    if delta.length * scale <= 1e-4:
        if pending:
            rebuild_history(context, pending)
    else:
        old_location = obj.location.copy()
        local_delta = delta
        if obj.parent is not None:
            parent = placement(obj.parent) @ obj.matrix_parent_inverse
            local_delta = parent.to_3x3().inverted() @ delta
        obj.location += local_delta
        try:
            context.view_layer.update()
            actual_shift = (placement(obj).translation - previous_position) * scale
            rebuild_history(context, pending, moved=(obj, *obj.children_recursive), shift=list(actual_shift))
        except Exception:
            obj.location = old_location
            context.view_layer.update()
            raise
    obj[DIMENSIONS_KEY] = dimensions
    cad_mode.clear_selection(context)


from . import viewport_dialog  # noqa: E402  (no package imports at module level)

class CADWORKBENCH_Preferences(bpy.types.AddonPreferences):
    bl_idname = ADDON_ID

    python_path: StringProperty(
        name="Override engine Python",
        description="Leave empty to use the Open CASCADE runtime bundled with the extension",
        subtype="FILE_PATH",
    )
    deflection: FloatProperty(
        name="Preview tolerance (mm)", default=0.1, min=0.001, max=10.0,
        description="Lower values produce a finer viewport mesh",
    )
    parallel_processes: IntProperty(
        name="Parallel engine processes", default=0, min=0, max=16,
        description=("Open CASCADE processes that compute independent bodies and History branches at once. "
                     "0 picks half the CPU cores, up to 4; 1 computes everything in order"),
    )

    def draw(self, context):
        self.layout.prop(self, "python_path")
        self.layout.operator("cad_workbench.check_engine")
        self.layout.prop(self, "deflection")
        self.layout.prop(self, "parallel_processes")


class CADWORKBENCH_OT_reset_ui_colors(bpy.types.Operator):
    bl_idname = "cad_workbench.reset_ui_colors"
    bl_label = "Reset Colors"
    bl_description = "Return the panel, button and border colours to the defaults"
    bl_options = {"UNDO"}

    def execute(self, context):
        for name in cad_ui.UI_COLORS:
            context.scene.property_unset(f"cad_workbench_color_{name}")
        for area in context.screen.areas if context.screen else ():
            area.tag_redraw()
        return {"FINISHED"}


class CADWORKBENCH_OT_check_engine(bpy.types.Operator):
    bl_idname = "cad_workbench.check_engine"
    bl_label = "Check CAD Engine"

    def execute(self, context):
        try:
            result = run_engine(context, {"action": "CHECK"})
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Open CASCADE Python bindings · OCP {result['version']}")
        return {"FINISHED"}


class CADWORKBENCH_OT_open(bpy.types.Operator):
    bl_idname = "cad_workbench.open"
    bl_label = "CAD"
    bl_description = "Open the CAD workspace"
    toggle: bpy.props.BoolProperty(default=False, options={"HIDDEN"})

    def execute(self, context):
        if self.toggle and context.workspace.get(WORKSPACE_KEY):
            destination = cad_mode.previous_workspace(context.window)
            if destination is None:
                self.report({"INFO"}, "Create or select a standard Blender workspace to return to.")
                return {"CANCELLED"}
            sketch_editor.end(context)
            snap_state.sync(leaving=context.window)   # the switch itself lands after this operator
            context.window.workspace = destination
            return {"FINISHED"}
        if not context.workspace.get(WORKSPACE_KEY):
            cad_mode.remember_workspace(context.window, context.workspace)
        upgrade_history_visibility(context)
        snap_state.enter(context.scene)
        cad = next((item for item in bpy.data.workspaces if item.get(WORKSPACE_KEY)), None)
        if cad is None:
            before = {item.as_pointer() for item in bpy.data.workspaces}
            if bpy.ops.workspace.duplicate() != {"FINISHED"}:
                self.report({"ERROR"}, "Could not create a CAD workspace.")
                return {"CANCELLED"}
            cad = next((item for item in bpy.data.workspaces if item.as_pointer() not in before), None)
            if cad is None:
                self.report({"ERROR"}, "Blender did not return a new workspace.")
                return {"CANCELLED"}
            cad.name = "CAD"
            cad[WORKSPACE_KEY] = True
            cad.use_pin_scene = False

        for screen in cad.screens:
            for area in screen.areas:
                if area.type == "VIEW_3D":
                    area.spaces.active.show_region_ui = True
        if context.window.workspace != cad:
            context.window.workspace = cad
        if not bpy.app.background:
            cad_ui.request_layout(context.window, cad)
            cad_mode.activate_workspace(context.window, cad)
        return {"FINISHED"}


def open_primitive_settings(window, area, name):
    """Open the settings panel of a just drawn primitive once the drawing operator has finished."""
    area_pointer = area.as_pointer()

    def open_panel():
        manager = bpy.context.window_manager
        if manager is None or window not in tuple(manager.windows):
            return None
        area = next((area for area in window.screen.areas if area.as_pointer() == area_pointer), None)
        region = next((region for region in area.regions if region.type == "WINDOW"), None) if area else None
        if region is None or bpy.data.objects.get(name) is None:
            return None
        with bpy.context.temp_override(window=window, area=area, region=region):
            if bpy.context.mode == "OBJECT":
                bpy.ops.cad_workbench.primitive("INVOKE_DEFAULT", edit=True, created=True, target=name)
        return None

    bpy.app.timers.register(open_panel, first_interval=0.01)


class CADWORKBENCH_OT_primitive(bpy.types.Operator):
    bl_idname = "cad_workbench.primitive"
    bl_label = "CAD Solid"
    bl_options = {"UNDO"}   # settings live in the viewport panel and History, not the redo panel

    kind: EnumProperty(items=PRIMITIVES)
    edit: bpy.props.BoolProperty(options={"HIDDEN"})
    created: bpy.props.BoolProperty(options={"HIDDEN", "SKIP_SAVE"})   # just drawn: Cancel removes the primitive
    target: StringProperty(options={"HIDDEN"})
    length: FloatProperty(name="Length (mm)", default=100.0, min=0.001)
    width: FloatProperty(name="Width (mm)", default=60.0, min=0.001)
    height: FloatProperty(name="Height (mm)", default=40.0, min=0.001)
    radius: FloatProperty(name="Radius (mm)", default=25.0, min=0.001)
    position: FloatVectorProperty(name="Position (mm)", size=3, subtype="XYZ", precision=3)
    # Position as three numbers for the viewport panel, which shows single values.
    position_x: FloatProperty(name="Position X (mm)", precision=3, options={"SKIP_SAVE"})
    position_y: FloatProperty(name="Position Y (mm)", precision=3, options={"SKIP_SAVE"})
    position_z: FloatProperty(name="Position Z (mm)", precision=3, options={"SKIP_SAVE"})
    placement: EnumProperty(
        items=(("CORNER", "Corner", "Place the starting corner at the 3D Cursor"),
               ("CENTER", "Center", "Place the center at the 3D Cursor"),
               ("PICK", "Place", "Pick the center in the viewport on the current work plane"),
               ("DRAW", "Draw", "Drag to place and size the primitive"),
               ("DRAW_CENTER", "Draw from Center", "Drag out a box around the picked center")),
        default="CORNER", options={"HIDDEN"},
    )
    center: FloatVectorProperty(size=3, options={"HIDDEN"})
    orientation: FloatVectorProperty(size=4, default=(1, 0, 0, 0), options={"HIDDEN"})
    placed: bpy.props.BoolProperty(options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def invoke(self, context, event):
        if self.edit:
            obj = bpy.data.objects.get(self.target) if self.target else context.active_object
            if obj is None or not obj.get(PRIMITIVE_KEY):
                return {"CANCELLED"}
            self.kind = obj[PRIMITIVE_KEY]
            self.position = placement(obj).translation * millimeters_per_unit(context.scene)
            for field, value in zip(PRIMITIVE_FIELDS[self.kind], obj[DIMENSIONS_KEY]):
                setattr(self, field, value)
            self.target = obj.name
            self.position_x, self.position_y, self.position_z = self.position
            self.original = (tuple(obj[DIMENSIONS_KEY]), tuple(self.position))
            if viewport_dialog.available(context):
                self.size_handles = primitive_handles.SizeHandles(context, self)   # first, so the panel covers them
            return (viewport_dialog.start(self, context, f"{self.kind.title()} Settings")
                    or context.window_manager.invoke_props_dialog(self))
        if self.placement in {"DRAW", "DRAW_CENTER"} and not self.placed:
            if context.area is None or context.area.type != "VIEW_3D" or context.region_data is None:
                return {"CANCELLED"}
            self.placement_area = context.area.as_pointer()
            self.draw_session = primitive_draw.PrimitiveDraw(
                context, kind=self.kind, centered=self.kind == "BOX" and self.placement == "DRAW_CENTER",
                height=self.height,
            )
            cad_ui.set_active_tool(context, self.draw_session.label)
            context.window_manager.modal_handler_add(self)
            return {"RUNNING_MODAL"}
        if self.kind == "BOX" and self.placement == "PICK" and not self.placed:
            if context.area is None or context.area.type != "VIEW_3D" or context.region_data is None:
                return {"CANCELLED"}
            self.placement_area = context.area.as_pointer()
            self.plane = primitive_draw.workplane(context)
            cad_ui.set_active_tool(context, "Place Box")
            context.area.header_text_set("Pick the box center · Alt places freely · Esc cancels")
            context.window_manager.modal_handler_add(self)
            return {"RUNNING_MODAL"}
        return self.execute(context)

    def set_position(self, position):
        self.position = position
        self.position_x, self.position_y, self.position_z = position

    def close_handles(self, context):
        if handles := getattr(self, "size_handles", None):
            self.size_handles = None
            handles.close(context)

    def discard_created(self, context, obj):
        """Cancel in the panel of a just drawn primitive removes it, unless something was already built on it."""
        if history_consumers(context.scene).get(obj):
            return False
        cad_mode.clear_selection(context)
        bpy.data.objects.remove(obj, do_unlink=True)
        if not bpy.app.background:
            bpy.ops.ed.undo_push(message="Cancel Primitive")   # the drawn primitive has an undo step of its own
        return True

    def edited_values(self):
        if any(self.properties.is_property_set(f"position_{axis}") for axis in "xyz"):
            self.position = (self.position_x, self.position_y, self.position_z)
        return tuple(getattr(self, field) for field in PRIMITIVE_FIELDS[self.kind]), tuple(self.position)

    def check(self, context):
        """While the settings panel is open, the primitive follows every change at once."""
        if not self.edit or getattr(self, "original", None) is None:
            return False
        obj = bpy.data.objects.get(self.target)
        if obj is None or obj.get(PRIMITIVE_KEY) != self.kind:
            return False
        dimensions, position = self.edited_values()
        try:
            update_primitive(context, obj, dimensions, position)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            self.report({"WARNING"}, str(error))
        return True

    def cancel(self, context):
        self.close_handles(context)
        if self.edit and (original := getattr(self, "original", None)) is not None:
            self.original = None
            obj = bpy.data.objects.get(self.target)
            if obj is None or obj.get(PRIMITIVE_KEY) != self.kind:
                pass
            # With the panel still open it is Blender that ends the operator (a closed window), not the user.
            elif self.created and getattr(self, "viewport_panel", None) is None and self.discard_created(context, obj):
                pass
            elif self.edited_values() != original:
                try:
                    update_primitive(context, obj, *original)
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    self.report({"ERROR"}, str(error))
        primitive_draw.clear_grid(getattr(self, "placement_area", None))
        if session := getattr(self, "draw_session", None):
            session.close()
        if context.area is not None:
            snapping.show_axis_cue(context)
            cad_mode.set_box_preview(context)
            cad_ui.set_active_tool(context)
            context.area.header_text_set(None)

    def modal(self, context, event):
        if (panel := getattr(self, "viewport_panel", None)) is not None:
            if context.area != panel.area or context.workspace != panel.workspace or context.scene != panel.scene:
                self.original = None   # leaving the view closes the panel; the primitive stays as it is
            elif (handles := getattr(self, "size_handles", None)) and (result := handles.modal(context, event)) is not None:
                return result
        if (panel_result := viewport_dialog.forward(self, context, event)) is not None:
            return panel_result
        if session := getattr(self, "draw_session", None):
            result = session.modal(context, event)
            if "FINISHED" in result:
                if self.kind in {"BOX", "TRIANGLE"}:
                    self.length, self.width, self.height = session.size * session.scale
                else:
                    self.radius = session.radius * session.scale
                    if self.kind != "SPHERE":
                        self.height = session.height * session.scale
                self.center = session.center
                self.orientation = session.orientation
                self.placed = True
                self.cancel(context)
                return self.finish_placed(context)
            if "CANCELLED" in result:
                self.cancel(context)
            return result
        if (context.area is None or context.area.as_pointer() != self.placement_area
                or (event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS")):
            self.cancel(context)
            return {"CANCELLED"}
        if context.region is None or context.region.type != "WINDOW" or context.region_data is None:
            return {"RUNNING_MODAL"}
        click = event.type == "LEFTMOUSE" and event.value == "PRESS"
        if event.type in {"MOUSEMOVE", "LEFT_ALT", "RIGHT_ALT", "LEFT_CTRL", "RIGHT_CTRL"} or click:
            matrix, _ = primitive_draw.placement_frame(context, event, self.plane, exact=click)
            if matrix is None:
                cad_mode.set_box_preview(context)
                return {"RUNNING_MODAL"}
            scale = millimeters_per_unit(context.scene)
            self.center = matrix.translation
            self.orientation = matrix.to_quaternion()
            if click:
                self.placed = True
                self.cancel(context)
                return self.finish_placed(context)
            cad_mode.set_box_preview(context, matrix, Vector((self.length, self.width, self.height)) / scale)
        return {"PASS_THROUGH"} if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE"} else {"RUNNING_MODAL"}

    def finish_placed(self, context):
        """Create the drawn primitive, then open its settings panel (sizes and position) right away."""
        result = self.execute(context)
        obj = context.view_layer.objects.active
        if "FINISHED" in result and obj is not None and obj.get(PRIMITIVE_KEY) and context.area is not None:
            open_primitive_settings(context.window, context.area, obj.name)
        return result

    def draw(self, context):
        for field in PRIMITIVE_FIELDS[self.kind]:
            if self.kind == "CAPSULE" and field == "height":
                self.layout.prop(self, field, text="Total Height (mm)")
            else:
                self.layout.prop(self, field)
        if self.edit:
            for axis in "xyz":
                self.layout.prop(self, f"position_{axis}")

    def execute(self, context):
        if self.edit:
            self.close_handles(context)
            self.edited_values()
        current = (bpy.data.objects.get(self.target) if self.target else context.active_object) if self.edit else None
        if self.edit and (current is None or current.get(PRIMITIVE_KEY) != self.kind):
            return {"CANCELLED"}
        if current is not None:
            dimensions = tuple(getattr(self, name) if self.properties.is_property_set(name) else old
                               for name, old in zip(PRIMITIVE_FIELDS[self.kind], current[DIMENSIONS_KEY]))
            try:
                update_primitive(context, current, dimensions, self.position if self.properties.is_property_set("position") else None)
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                self.created = False   # OK that failed returns the drawn size; it does not remove the primitive
                self.report({"ERROR"}, str(error))
                return {"CANCELLED"}
            return {"FINISHED"}
        if self.placement in {"PICK", "DRAW", "DRAW_CENTER"} and not self.placed:
            return {"CANCELLED"}
        centered = self.kind in {"BOX", "TRIANGLE"} and self.placement != "CORNER"
        if self.kind == "CAPSULE" and not self.properties.is_property_set("height"):
            self.height = max(self.height, 3 * self.radius)
        dimensions = tuple(getattr(self, field) for field in PRIMITIVE_FIELDS[self.kind])
        try:
            result = build_primitive(context, self.kind, dimensions, centered=centered)
            collection = creation_collection(context, "PRIMITIVE")
            obj = apply_solid(context, f"CAD {self.kind.title()}", result, at_cursor=True, collection=collection)
            if self.placement in {"PICK", "DRAW", "DRAW_CENTER"}:
                obj.location = self.center
                obj.rotation_mode = "QUATERNION"
                obj.rotation_quaternion = self.orientation
            obj[PRIMITIVE_KEY] = self.kind
            obj[DIMENSIONS_KEY] = dimensions
            if centered:
                obj[BOX_CENTER_KEY] = True
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        if not bpy.app.background:
            cad_mode.reveal_first_primitive(context, obj)
        return {"FINISHED"}


class CADWORKBENCH_OT_boolean(viewport_dialog.ViewportDialog, bpy.types.Operator):
    bl_idname = "cad_workbench.boolean"
    bl_label = "CAD Boolean"
    bl_options = {"UNDO"}

    kind: EnumProperty(name="Operation", items=BOOLEANS)
    swap: BoolProperty(name="Swap Bodies", description="Reverse the operand order", options={"SKIP_SAVE"})
    base: IntProperty(name="Base Body", default=1, min=1, options={"SKIP_SAVE"},
                      description="Which of the selected bodies is the base; 1 is the active body")

    @classmethod
    def poll(cls, context):
        return (
            context.mode == "OBJECT"
            and len(context.selected_objects) >= 2
            and len(boolean_bodies(context)) == len(context.selected_objects)
            and context.active_object in context.selected_objects
        )

    def ordered_bodies(self, context):
        bodies = boolean_bodies(context)
        active = context.active_object
        if len(bodies) < 2 or active not in bodies:
            return ()
        bodies = [active, *(obj for obj in bodies if obj != active)]
        if len(bodies) == 2:
            return tuple(reversed(bodies)) if self.swap else tuple(bodies)
        base = bodies.pop((self.base - 1) % len(bodies))
        return base, *bodies

    def invoke(self, context, event):
        bodies = self.ordered_bodies(context)
        if bodies and operation_preview.available(context):
            self.preview = operation_preview.OperationPreview(context, replace=bodies)
            self.check(context)
        return (viewport_dialog.start(self, context, None)
                or context.window_manager.invoke_props_dialog(self, width=300))

    def check(self, context):
        if preview := getattr(self, "preview", None):
            bodies = self.ordered_bodies(context)
            # Live mirrors follow the base of a Cut or Intersection, and every body of a Union.
            preview.continues = (frozenset(body.session_uid for body in bodies[:1])
                                 if self.kind in {"CUT", "COMMON"} else None)
            # The bodies show see-through over the result: what a Cut takes away, what the others are made of.
            preview.ghosts = (((viewport.GHOST_REMOVED, bodies[1:]),) if self.kind == "CUT" else
                              ((viewport.GHOST_BASE, bodies[:1]), (viewport.GHOST_TOOL, bodies[1:])))
            preview.queue(boolean_request(context, self.kind, *bodies, check_cut_overlap=True) if bodies else None)
        return True

    def cancel(self, context):
        if preview := getattr(self, "preview", None):
            preview.close()

    def draw(self, context):
        self.layout.prop(self, "kind", expand=True)
        bodies = self.ordered_bodies(context)
        if bodies:
            several = len(bodies) > 2
            if self.kind == "CUT":
                roles = ["Base", *["Cutter"] * (len(bodies) - 1)]
            elif several:
                roles = ["Base" if self.kind == "COMMON" else "Body", *["Body"] * (len(bodies) - 1)]
            else:
                roles = ["Body A", "Body B"]
            shown = len(bodies) if len(bodies) <= 6 else 5
            for role, body in zip(roles, bodies[:shown]):
                viewport_dialog.note(self.layout, body.name, icon="OBJECT_DATA", role=role)
            if shown < len(bodies):
                viewport_dialog.note(self.layout, f"{len(bodies) - shown} more bodies", icon="OBJECT_DATA")
            if not several:
                self.layout.prop(self, "swap", toggle=True, icon="ARROW_LEFTRIGHT")
            elif self.kind != "FUSE":
                self.layout.prop(self, "base")
        if (preview := getattr(self, "preview", None)) and preview.error:
            self.layout.label(text=preview.error, icon="ERROR")

    def execute(self, context):
        try:
            bodies = self.ordered_bodies(context)
            if not bodies:
                raise ValueError("Select two or more CAD bodies to run the Boolean operation.")
            request = boolean_request(context, self.kind, *bodies, check_cut_overlap=True)
            preview = getattr(self, "preview", None)
            result = (preview.take(request, wait=True) if preview is not None else None) or run_engine(context, request)
            label = next(label for key, label, _ in BOOLEANS if key == self.kind)
            obj = apply_solid(context, f"CAD {label}", result, center=True)
            obj[BOOLEAN_KEY] = self.kind
            obj.cad_workbench_operand_a, obj.cad_workbench_operand_b = bodies[:2]
            for body in bodies[2:]:
                obj.cad_workbench_region_sources.add().curve = body
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        finally:
            self.cancel(context)
        for body in bodies:
            hide_history_source(context, body)
        return {"FINISHED"}


class CADWORKBENCH_OT_import(bpy.types.Operator, ImportHelper):
    bl_idname = "cad_workbench.import_step"
    bl_label = "Import STEP"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".step"
    filter_glob: StringProperty(default="*.step;*.stp", options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def execute(self, context):
        source = Path(self.filepath)
        try:
            result = run_engine(context, {"action": "IMPORT"}, source=source)
            apply_solid(context, source.stem, result, center=True)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


class CADWORKBENCH_OT_export(bpy.types.Operator, ExportHelper):
    bl_idname = "cad_workbench.export_step"
    bl_label = "Export STEP"

    filename_ext = ".step"
    filter_glob: StringProperty(default="*.step;*.stp", options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and bool(selected_for_export(context))

    def execute(self, context):
        try:
            objects = [
                {"profile": curves.profile_payload(context, obj), "matrix": cad_matrix(context, obj)}
                if curves.is_profile(obj) else solid_payload(context, obj)
                for obj in selected_for_export(context)
            ]
            run_engine(context, {
                "action": "EXPORT", "objects": objects,
            }, destination=self.filepath)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


SPONSOR_URL = "https://github.com/sponsors/gromovsky84"


class CADWORKBENCH_PT_tools(bpy.types.Panel):
    bl_label = "CAD Workbench"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "CAD"

    @classmethod
    def poll(cls, context):
        return context.workspace is not None and bool(context.workspace.get(WORKSPACE_KEY))

    def draw_header(self, context):
        self.layout.label(icon="MESH_CUBE")

    def draw_header_preset(self, context):
        # Right side of the panel header: opens the author's GitHub Sponsors page.
        self.layout.operator("wm.url_open", text="Support", icon="FUND").url = SPONSOR_URL
        # Keeps the button clear of the drag dots.
        self.layout.separator(factor=3.0)

    def draw(self, context):
        layout = self.layout
        tabs = layout.row(align=True)
        tabs.scale_y = 1.15
        tabs.prop(context.window_manager, "cad_workbench_sidebar_section", expand=True)
        if context.window_manager.cad_workbench_sidebar_section == "DIAGNOSTICS":
            diagnostics.draw_panel(layout, context)
            return
        if context.window_manager.cad_workbench_sidebar_section == "SETTINGS":
            settings = layout.box()
            settings.operator("cad_workbench.check_engine", icon="PREFERENCES")
            settings.prop(context.scene, "cad_workbench_preview_quality", text="Preview", icon="SHADING_SOLID")
            if context.scene.cad_workbench_preview_quality == "CUSTOM":
                custom = settings.column(align=True)
                custom.prop(context.scene, "cad_workbench_custom_angle", text="Small Rounds (Angle)")
                custom.prop(context.scene, "cad_workbench_custom_chord", text="Large Rounds (Chord, mm)")
            settings.prop(context.scene, "cad_workbench_show_mesh", icon="MESH_DATA")
            panels = settings.row(align=True)
            panels.prop(context.scene, "cad_workbench_panel_opacity", text="Panel Opacity", slider=True)
            panels.prop(context.scene, "cad_workbench_panel_scale", text="Scale")
            colors = settings.column(align=True)
            heading = colors.row()
            heading.label(text="Colors", icon="COLOR")
            heading.operator("cad_workbench.reset_ui_colors", text="", icon="LOOP_BACK")
            grid = colors.grid_flow(columns=2, even_columns=True, align=True)
            for name, (label, _, _) in cad_ui.UI_COLORS.items():
                grid.prop(context.scene, f"cad_workbench_color_{name}", text=label)
            settings.prop(context.scene, "cad_workbench_sketch_grid")
            settings.prop(context.scene, "cad_workbench_snap_step")
            settings.prop(context.scene, "cad_workbench_auto_collections")
            return
        if not context.space_data.show_region_tool_header:
            cad_mode.draw_selection_modes(layout, context)
        cad_mode.draw_legacy_upgrade(layout, context)
        sketch = layout.box()
        if sketch_editor.draw_tools(sketch, context):
            return
        obj = context.active_object
        modeling = None
        if obj is not None and obj.get(BREP_KEY):
            modeling = layout.box().column(align=True)
            cad_mode.draw_tools(modeling, context, obj)
        if modeling is not None and obj.get(PRIMITIVE_KEY) == "CYLINDER":
            if not cad_mode.face_tool_active(context):
                modeling.operator("cad_workbench.pick_face", icon="FACESEL")
            face = direct.selected_cylinder_face(context)
            if face is not None:
                label = "Change Diameter" if face.kind == "RADIUS" else "Enter Face Offset"
                modeling.operator("cad_workbench.face_offset", text=label, icon="EMPTY_ARROWS")
        if modeling is not None:
            mesh = modeling.row()
            mesh.operator_context = "INVOKE_REGION_WIN"   # its panel opens in the 3D view, not in the sidebar
            mesh.operator("cad_workbench.mesh_copy", icon="MESH_DATA")
            direct_features.draw_fillet_options(layout, context, direct_features.selected_feature(context))


class CADWORKBENCH_PT_history(bpy.types.Panel):
    bl_label = "History"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "CAD"

    @classmethod
    def poll(cls, context):
        return CADWORKBENCH_PT_tools.poll(context)

    def draw_header(self, context):
        self.layout.label(icon="TIME")

    def draw(self, context):
        obj = history_object(context)
        if obj is None:
            self.layout.label(text="Create or select a CAD body.")
            return
        column = self.layout.box().column(align=True)
        for copy in mirror.copies_of(context.scene, obj):
            # A Live or Copy mirror is a body of its own, but belongs on top of its original's steps too.
            history_ui.choose(context, column.row(align=True), copy, mirror.history_label(copy), "MOD_MIRROR")
        draw_history(column, context, obj, set())
        if history_inputs(obj) and curves.REGION_KEY not in obj:
            self.layout.operator("cad_workbench.history_accept", icon="CHECKMARK").target = obj.name
        if arrays.separable(context, obj):
            self.layout.operator("cad_workbench.separate_bodies", icon="OUTLINER_OB_EMPTY").target = obj.name
        history_ui.draw_settings(context, self.layout)


def history_object(context):
    active = context.active_object
    if active is not None and active.get(BREP_KEY):
        return active

    def belongs_to_sketch(obj, anchor, seen):
        if obj is None or obj in seen:
            return False
        seen.add(obj)
        if obj == anchor or obj.cad_workbench_sketch_group == anchor:
            return True
        sources = (sketch_ops.region_sources(obj) if curves.REGION_KEY in obj
                   else boolean_operands(obj) if obj.get(BOOLEAN_KEY) else operands(obj))
        return any(belongs_to_sketch(source, anchor, seen) for source in sources)

    candidates = [obj for obj in context.view_layer.objects if obj.get(BREP_KEY) and obj.visible_get()]
    if active is not None and curves.is_profile(active) and active.select_get():
        # A selected curve (a spiral, say) shows its own history, or the newest body built from it.
        users = [obj for obj in candidates if belongs_to_sketch(obj, active, set())]
        return max(users, key=lambda obj: obj.session_uid, default=active)
    editing = sketch_editor.session(context)
    anchor = editing.anchor if editing is not None else None
    if anchor is None and active is not None:
        anchor = active if active.get(sketch_editor.SKETCH_GROUP) else active.cad_workbench_sketch_group
    if anchor is not None:
        related = [obj for obj in candidates if belongs_to_sketch(obj, anchor, set())]
        if related:
            candidates = related
    return max(candidates, key=lambda obj: obj.session_uid, default=None)


def draw_history(layout, context, obj, seen, depth=0):
    if obj is None:
        layout.label(text="Missing source solid", icon="ERROR")
        return
    if obj in seen:
        layout.label(text=obj.name)
        return
    seen.add(obj)
    row = layout.row(align=True)
    if obj.get(FROZEN_KEY):
        # Sources of a frozen step are greyed: editing them no longer changes this result.
        layout = layout.column(align=True)
        layout.active = False
    if depth:
        row.separator(factor=min(depth, 4) * 0.55)
    choose = history_ui.choose
    if curves.is_profile(obj):
        choose(context, row, obj, obj.name, "IPO_BEZIER" if bridge.KEY in obj else "CURVE_DATA")
        row.operator("cad_workbench.select_curve", text="", icon="RESTRICT_SELECT_OFF").target = obj.name
        if bridge.KEY in obj:
            for source in operands(obj):
                draw_history(layout, context, source, seen, depth + 1)
    elif chamfers.CHAMFER_KEY in obj:
        choose(context, row, obj, obj.name, "MOD_BEVEL")
        draw_history(layout, context, obj.cad_workbench_operand_a, seen, depth + 1)
    elif direct_features.FEATURE_KEY in obj:
        settings = direct_features.settings_for(obj)
        fillet = settings["kind"] == "FILLET"
        text = obj.name
        if fillet and obj.name.startswith("CAD Fillet Edge"):
            size = settings["distance"]
            shape = settings.get("profile", "ROUND")
            label = ("Fillet" if shape == "ROUND" else
                     next(name for mode, name, _ in direct_features.FILLET_PROFILES if mode == shape))
            text = f"{label} · {size:.3f} mm" if size else f"{label} · 0 mm"
        choose(context, row, obj, text, "MOD_BEVEL" if fillet else "EMPTY_ARROWS")
        draw_history(layout, context, obj.cad_workbench_operand_a, seen, depth + 1)
    elif arrays.ARRAY_KEY in obj:
        choose(context, row, obj, obj.name, "MOD_ARRAY")
        source, target = operands(obj)
        draw_history(layout, context, source, seen, depth + 1)
        # A radial or rectangular array in free space has no target; one that needs its target reports it missing.
        if target is not None or not arrays.valid_inputs(obj, None, arrays.array_settings(obj)):
            draw_history(layout, context, target, seen, depth + 1)
    elif face_tools.SPLIT_KEY in obj or face_tools.REMOVE_FACE_KEY in obj:
        choose(context, row, obj, obj.name, "TRASH" if face_tools.REMOVE_FACE_KEY in obj else "SCULPTMODE_HLT")
        draw_history(layout, context, obj.cad_workbench_operand_a, seen, depth + 1)
    elif curve_cut.CURVE_CUT_KEY in obj:
        choose(context, row, obj, obj.name, "SCULPTMODE_HLT")
        for source in operands(obj):
            draw_history(layout, context, source, seen, depth + 1)
    elif surfaces.SURFACE_FEATURE in obj:
        choose(context, row, obj, obj.name, "SURFACE_DATA")
        for source in sketch_ops.region_sources(obj):
            draw_history(layout, context, source, seen, depth + 1)
    elif surface_edit.KEY in obj:
        choose(context, row, obj, obj.name, "MESH_GRID")
        draw_history(layout, context, obj.cad_workbench_operand_a, seen, depth + 1)
    elif bridge_surface.KEY in obj:
        choose(context, row, obj, obj.name, "SMOOTHCURVE")
        for source in operands(obj):
            draw_history(layout, context, source, seen, depth + 1)
    elif move_topology.KEY in obj:
        choose(context, row, obj, obj.name, move_topology.icon(obj))
        draw_history(layout, context, obj.cad_workbench_operand_a, seen, depth + 1)
    elif mirror.MIRROR_KEY in obj:
        choose(context, row, obj, mirror.history_label(obj), "MOD_MIRROR")
        draw_history(layout, context, obj.cad_workbench_operand_a, seen, depth + 1)
    elif curves.FACE_EXTRUSION_KEY in obj:
        choose(context, row, obj, obj.name, "FACESEL")
        for source in history_inputs(obj):
            draw_history(layout, context, source, seen, depth + 1)
    elif curves.REGION_KEY in obj:
        choose(context, row, obj, obj.name, "FACESEL")
        for source in sketch_ops.region_sources(obj):
            if source is not None:
                draw_history(layout, context, source, seen, depth + 1)
    elif curves.EXTRUSION_KEY in obj:
        choose(context, row, obj, obj.name, "EMPTY_ARROWS")
        source = obj.cad_workbench_operand_a
        if source is None:
            layout.label(text="Missing source curve", icon="ERROR")
        else:
            draw_history(layout, context, source, seen, depth + 1)
    elif offset_tools.KEY in obj:
        kind = offset_tools.settings(obj)["kind"]
        icon = {"OFFSET_CURVE": "MOD_OFFSET", "PIPE": "MOD_SKIN"}.get(kind, "MOD_SOLIDIFY")
        choose(context, row, obj, obj.name, icon)
        draw_history(layout, context, obj.cad_workbench_operand_a, seen, depth + 1)
    elif revolve.REVOLVE_KEY in obj:
        choose(context, row, obj, obj.name, "MOD_SCREW")
        for source in history_inputs(obj):
            draw_history(layout, context, source, seen, depth + 1)
    elif obj.get(PRIMITIVE_KEY):
        choose(context, row, obj, obj.name, PRIMITIVE_ICONS[obj[PRIMITIVE_KEY]])
        for index, (kind, distance) in enumerate(direct_steps(obj)):
            row = layout.row()
            row.label(text="", icon="BLANK1")
            label = direct.EDIT_LABELS[kind]
            choose(context, row, obj, f"{label}  {distance:+.3f} mm", "EMPTY_ARROWS", index=index)
    elif subd_body.KEY in obj:
        failed = subd_body.ERROR_KEY in obj
        choose(context, row, obj, obj.name, "ERROR" if failed else "MOD_SUBSURF")
        if subd_body.cage_of(context, obj) is not None:
            row.operator("cad_workbench.subdivision_edit", text="", icon="EDITMODE_HLT").target = obj.name
    elif obj.get(BOOLEAN_KEY):
        label = next(label for kind, label, _ in BOOLEANS if kind == obj[BOOLEAN_KEY])
        choose(context, row, obj, label, "MOD_BOOLEAN")
        for source in boolean_operands(obj):
            draw_history(layout, context, source, seen, depth + 1)
    else:
        row.label(text=obj.name, icon="OBJECT_DATA")


def draw_cad_button(self, context):
    self.layout.operator(
        "cad_workbench.open",
        text="CAD",
        depress=bool(context.workspace and context.workspace.get(WORKSPACE_KEY)),
    ).toggle = True


CLASSES = (
    CADWORKBENCH_OT_reset_ui_colors,
    CADWORKBENCH_Preferences,
    CADWORKBENCH_OT_check_engine,
    CADWORKBENCH_OT_open,
    CADWORKBENCH_OT_primitive,
    CADWORKBENCH_OT_boolean,
    CADWORKBENCH_OT_import,
    CADWORKBENCH_OT_export,
    CADWORKBENCH_PT_tools,
    CADWORKBENCH_PT_history,
)


from . import arrays, chamfers, curves, direct, sketch_ops, viewport, sketch_editor
from . import cad_interaction as cad_mode
from . import cad_feedback, cad_ui, curve_cut, direct_features, face_tools, mirror, mirror_curves, sketch_extrusion, snapping, surfaces
from . import primitive_draw, primitive_handles, cad_move, surface_edit, history_ui, operation_preview, snap_state
from . import offset_tools, revolve, spiral
from . import move_topology
from . import cursor_snap, measure, mesh_snap
from . import bridge, bridge_surface
from . import subd_body
from . import diagnostics


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Object.cad_workbench_operand_a = PointerProperty(type=bpy.types.Object)
    bpy.types.Object.cad_workbench_operand_b = PointerProperty(type=bpy.types.Object)
    # The body a sketch was started on: a plain link, not a parent, so its curves stay free objects.
    bpy.types.Object.cad_workbench_sketch_host = PointerProperty(type=bpy.types.Object)
    bpy.types.Scene.cad_workbench_auto_collections = BoolProperty(
        name="Auto Collections", default=True,
        description="Group new CAD primitives, sketches and operation results in their own collections",
    )
    bpy.types.Scene.cad_workbench_primitive_align_surface = BoolProperty(
        name="Align to Surface", default=True,
        description="Orient a drawn primitive using the surface normal when snapping to a face",
    )
    bpy.types.Scene.cad_workbench_preview_quality = EnumProperty(
        name="Viewport Quality", items=PREVIEW_QUALITIES, default="MEDIUM",
    )
    bpy.types.Scene.cad_workbench_custom_angle = FloatProperty(
        name="Custom Angle", subtype="ANGLE", default=0.12, min=0.02, max=0.8, precision=1,
        description=("Largest angle between neighbouring mesh segments: sets how many segments go around small "
                     "fillets, holes and curves"),
    )
    bpy.types.Scene.cad_workbench_custom_chord = FloatProperty(
        name="Custom Chord", default=0.1, min=0.001, max=100.0, precision=3,
        description=("Largest distance (mm) between the mesh and the exact surface: sets the density of large "
                     "fillets and long curves. Body-size limits are off in Custom; a mesh over 400k triangles "
                     "is still coarsened"),
    )
    bpy.types.Scene.cad_workbench_show_mesh = BoolProperty(
        name="Show Engine Mesh", default=False,
        description="Draw the triangles Open CASCADE meshed for the viewport over the CAD bodies",
    )
    bpy.types.Scene.cad_workbench_panel_opacity = FloatProperty(
        name="Panel Opacity", description="How solid the tool panels in the viewport are; lower shows the scene through",
        default=0.8, min=0.3, max=1.0, subtype="FACTOR",
    )
    for name, (label, description, default) in cad_ui.UI_COLORS.items():
        setattr(bpy.types.Scene, f"cad_workbench_color_{name}", FloatVectorProperty(
            name=label, description=description, subtype="COLOR_GAMMA", size=4, min=0.0, max=1.0, default=default,
        ))
    bpy.types.Scene.cad_workbench_panel_scale = FloatProperty(
        name="Panel Scale", description="Size of the tool panels in the viewport", default=1.0, min=0.6, max=2.0,
    )
    bpy.types.Scene.cad_workbench_snap_step = FloatProperty(
        name="Snap Step (mm)", description="Fixed sketch grid spacing, placement and size increment",
        default=1.0, min=0.001, precision=3,
    )
    bpy.types.Scene.cad_workbench_sketch_grid = EnumProperty(
        name="Workplane Grid", default="VIEW",
        items=(("VIEW", "Adaptive", "Adjust the sketch and primitive placement grid as you zoom"),
               ("FIXED", "Fixed Step", "Use Snap Step in millimeters for the sketch and primitive placement grid")),
    )
    bpy.types.WindowManager.cad_workbench_sidebar_section = EnumProperty(
        items=(("TOOLS", "Tools", "CAD operations"), ("SETTINGS", "Settings", "Engine and viewport settings"),
               ("DIAGNOSTICS", "Diagnostics", "Surface analysis: zebra, curvature, draft")),
        default="TOOLS", options={"SKIP_SAVE"},
    )
    direct.register()
    curves.register()
    arrays.register()
    sketch_ops.register()
    sketch_editor.register()
    chamfers.register()
    cad_move.register()
    cad_mode.register()
    direct_features.register()
    face_tools.register()
    diagnostics.register()
    curve_cut.register()
    surfaces.register()
    bpy.utils.register_class(surface_edit.CADWORKBENCH_OT_edit_surface)
    bpy.utils.register_class(surface_edit.CADWORKBENCH_OT_move_vertex)
    mirror.register()
    mirror_curves.register()
    move_topology.register()
    revolve.register()
    spiral.register()
    offset_tools.register()
    bridge.register()
    bridge_surface.register()
    subd_body.register()
    history_ui.register()
    sketch_extrusion.register()
    cad_ui.register()
    cad_feedback.register()
    cursor_snap.register()
    mesh_snap.register()
    measure.register()
    bpy.types.VIEW3D_HT_header.prepend(draw_cad_button)


def unregister():
    snap_state.restore_all()
    viewport_dialog.clear()
    primitive_draw.clear_sessions()
    primitive_handles.clear()
    bpy.types.VIEW3D_HT_header.remove(draw_cad_button)
    measure.unregister()
    mesh_snap.unregister()
    cursor_snap.unregister()
    cad_feedback.unregister()
    cad_ui.unregister()
    sketch_extrusion.unregister()
    history_ui.unregister()
    subd_body.unregister()
    bridge_surface.unregister()
    bridge.unregister()
    offset_tools.unregister()
    spiral.unregister()
    revolve.unregister()
    move_topology.unregister()
    mirror_curves.unregister()
    mirror.unregister()
    bpy.utils.unregister_class(surface_edit.CADWORKBENCH_OT_move_vertex)
    bpy.utils.unregister_class(surface_edit.CADWORKBENCH_OT_edit_surface)
    surfaces.unregister()
    curve_cut.unregister()
    face_tools.unregister()
    diagnostics.unregister()
    direct_features.unregister()
    cad_mode.unregister()
    cad_move.unregister()
    chamfers.unregister()
    sketch_editor.unregister()
    sketch_ops.unregister()
    arrays.unregister()
    curves.unregister()
    direct.unregister()
    del bpy.types.WindowManager.cad_workbench_sidebar_section
    del bpy.types.Scene.cad_workbench_snap_step
    del bpy.types.Scene.cad_workbench_panel_opacity
    del bpy.types.Scene.cad_workbench_panel_scale
    for name in cad_ui.UI_COLORS:
        delattr(bpy.types.Scene, f"cad_workbench_color_{name}")
    del bpy.types.Scene.cad_workbench_sketch_grid
    del bpy.types.Scene.cad_workbench_preview_quality
    del bpy.types.Scene.cad_workbench_custom_angle
    del bpy.types.Scene.cad_workbench_custom_chord
    del bpy.types.Scene.cad_workbench_show_mesh
    del bpy.types.Scene.cad_workbench_auto_collections
    del bpy.types.Scene.cad_workbench_primitive_align_surface
    del bpy.types.Object.cad_workbench_operand_b
    del bpy.types.Object.cad_workbench_sketch_host
    del bpy.types.Object.cad_workbench_operand_a
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
