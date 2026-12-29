# SPDX-License-Identifier: GPL-3.0-or-later
"""The mesh Create Mesh Copy makes, and its preview on the body: the CAD worker's triangles, quads or n-gons, rows
along the CAD faces (CAD Rows), or an even mesh of quads (Quad Topology).

Quad Topology is laid over the triangles by quad_remesh.py in a process of its own, which is ended as soon as a setting
it depends on changes, so Blender stays free however long the remesher takes. quad_relax.py then evens out its lines.
"""

from collections import namedtuple
from itertools import pairwise
import json
from math import cos, exp, radians, sqrt
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

import bpy
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.interpolate import poly_3d_calc

from . import (
    curves, engine_python, millimeters_per_unit, operation_preview, quad_relax, quad_symmetry, run_engine,
    start_engine_request, viewport,
)


ERRORS = (OSError, ValueError, subprocess.SubprocessError)
POLL = 0.03             # seconds between looks at the running work
SLICE = 0.02            # seconds of relaxing and shading done per look, so the view keeps moving
BREATH = 0.005          # seconds between those looks
SETTLE = 0.3            # a quad run starts once the settings have rested this long
OUTDATED = 1.5          # a triangulation for settings already changed is waited for this long, then ended
ENGINE_LIMIT = 30       # the CAD worker's own limit
QUAD_LIMIT = 300
PREVIEW_TRIANGLES = 400_000
WIRE = (0.05, 0.07, 0.10, 0.85)
MARKED = (0.30, 0.62, 1.0, 0.30)     # the face whose segments are set, and its two pairs of sides
SIDE_COLORS = ((0.30, 0.95, 0.40, 1.0), (1.0, 0.62, 0.20, 1.0))
CLEAR_WIRE = 20_000     # polygons up to which the wire is drawn at full strength; a denser one would hide the body
# The presets by quality: the largest distance from the exact shape as a share of the body's size, and the angle.
QUALITY = {"LOW": (0.005, 0.55), "MEDIUM": (0.001, 0.25), "HIGH": (0.0002, 0.10)}
# The remesher's stages: where each starts on the progress bar and its share of a usual run.
STAGES = {
    "preprocessing": (0.0, 0.30), "sizing": (0.30, 0.02), "refinement": (0.31, 0.01), "cross field": (0.32, 0.13),
    "singularities": (0.45, 0.05), "layout": (0.50, 0.10), "quantization": (0.60, 0.18), "meshing": (0.78, 0.02),
    "parametrization": (0.50, 0.28), "extraction": (0.78, 0.02), "relaxation": (0.80, 0.08), "fitting": (0.88, 0.12),
}
_pace = 1.0   # how this computer's last quad run compared with expected_seconds()

# `resolution`: (chord in mm, angle) of the triangles. `remesh`: the items of openclare's settings for Quad Topology,
# None for the CAD worker's mesh or a curve. `angle`: degrees from which an edge is followed, or None to follow the
# borders of the CAD faces. `relax`: 0 to 1. `keep_smooth`: whether relaxed lines stay on the borders between faces
# that meet smoothly. `options`: the items of the worker's "copy" limits.
Settings = namedtuple("Settings", "resolution remesh angle relax keep_smooth options",
                      defaults=(None, None, 0.0, True, ()))


def body_size(context, obj):
    """The diagonal of the body's or curve's box in mm, 0 when it is not known."""
    model = viewport.geometry(context, obj)
    if model is None or not (model.vertices or model.edges):
        return 0.0
    points = model.vertices or [point for edge in model.edges for point in edge]
    size = Vector([max(axis) - min(axis) for axis in zip(*points)]).length
    return size * millimeters_per_unit(context.scene)


def resolution(size, quality):
    """A preset's chord and angle for a body of this size, so a mesh is as dense on a large body as on a small one."""
    share, angle = QUALITY[quality]
    return max(0.0001, size * share) if size else 0.1, angle


def source_resolution(size):
    """Triangles close enough to the body to lay quads on."""
    return max(0.0001, size / 4000) if size else 0.1, 0.2


def engine_request(context, obj):
    if curves.is_profile(obj):
        return {"action": "WIRE_PREVIEW", "profile": curves.profile_payload(context, obj)}
    return {**viewport.preview_request(obj), "action": "MESH_COPY"}


def with_options(request, settings):
    return {**request, "copy": dict(settings.options)} if settings.options else request


def unrelaxed(settings):
    """The settings the remesher itself depends on."""
    return settings._replace(relax=0.0, keep_smooth=True)


def symmetry(settings):
    return dict(settings.remesh).get("symmetry")


def asked_quads(mesh, settings):
    """About how many quads the settings give, for the time they take."""
    remesh = dict(settings.remesh)
    if "quads" in remesh:
        return remesh["quads"]
    points, area = mesh["vertices"], 0.0
    for triangle in mesh["triangles"]:
        a, b, c = (Vector(points[index]) for index in triangle)
        area += (b - a).cross(c - a).length / 2
    return min(area / (float(remesh["largest_quad"]) * float(remesh["smallest_quad"])), remesh["most_quads"])


def expected_seconds(triangles, quads):
    return 1.5 + triangles / 25_000 + quads / 1500


class QuadRun:
    """One run of quad_remesh.py."""

    def __init__(self, python, folder, mesh_path, settings, mesh):
        self.settings = settings
        self.response, self.log = folder / "quads.json", folder / "quads.log"
        self.response.unlink(missing_ok=True)
        request = folder / "quads-request.json"
        request.write_text(json.dumps({"mesh": str(mesh_path), "angle": settings.angle,
                                       "settings": dict(settings.remesh)}), encoding="utf-8")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
        with self.log.open("wb") as log:
            self.process = subprocess.Popen(
                [str(python), "-I", str(Path(__file__).with_name("quad_remesh.py")), str(request), str(self.response)],
                cwd=folder, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.DEVNULL, creationflags=flags)
        self.expected = expected_seconds(len(mesh["triangles"]), asked_quads(mesh, settings))
        self.started = self.attempt_started = self.stage_started = time.monotonic()
        self.lines, self.attempt, self.position, self.done = 0, 1, (0.0, 0.05), 0.0

    def progress(self):
        """(share of the present attempt done, its seconds left, attempt). The remesher only tells which stage began,
        so within a stage the bar moves with the time that stage usually takes."""
        lines = self.log.read_text(encoding="utf-8", errors="replace").split("\n")[:-1]
        now = time.monotonic()
        for line in lines[self.lines:]:
            line = line.strip()
            if line.startswith("again"):
                self.attempt += 1
                self.attempt_started = now
                self.position, self.done = (0.0, 0.05), 0.0
            name, _, step = line.partition(" ") if line.startswith("quantization ") else (line, "", "")
            if name in STAGES:
                start, share = STAGES[name]
                done, _, total = step.partition("/")
                if done.isdigit() and total.isdigit() and int(total):
                    inside = min(1.0, (int(done) - 1) / int(total))
                    start, share = start + share * inside, share * (1 - inside)
                self.position = start, share
            self.stage_started = now
        self.lines = len(lines)
        start, share = self.position
        expected = self.expected * _pace
        done = start + share * (1 - exp(-(now - self.stage_started) / max(0.05, share * expected)))
        self.done = done = max(self.done, done)   # a later pass of the same attempt never moves the bar back
        spent = now - self.attempt_started
        total = spent / done if done > 0.25 else max(expected, spent)
        return min(done, 0.99), total * (1 - done), self.attempt

    def ready(self):
        return self.process.poll() is not None

    def result(self):
        global _pace
        if not self.response.is_file():
            raise ValueError(f"The quad remesher stopped with code {self.process.returncode}. Try another quad count.")
        answer = json.loads(self.response.read_text(encoding="utf-8"))
        if "error" in answer:
            raise ValueError(answer["error"])
        if self.attempt == 1:
            _pace = min(max((time.monotonic() - self.started) / self.expected, 0.1), 10.0)
        return answer

    def close(self):
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait(timeout=2)


class SurfaceNormals:
    """The body's exact normals at any point near it, from the triangles they were computed on."""

    def __init__(self, mesh, faces=None):
        """`faces`: the numbers of the triangles to keep, None for all."""
        chosen = range(len(mesh["triangles"])) if faces is None else faces
        self.points, self.triangles, self.normals = [], [], []
        places = {}
        per_face = {}
        for number in chosen:
            face = mesh["face_indices"][number]
            if face not in per_face:
                known = mesh["surface_normals"]
                per_face[face] = dict(known[face - 1]) if 0 < face <= len(known) else {}
            triangle, normals = [], []
            for vertex in mesh["triangles"][number]:
                if vertex not in places:
                    places[vertex] = len(self.points)
                    self.points.append(Vector(mesh["vertices"][vertex]))
                triangle.append(places[vertex])
                normals.append(per_face[face].get(vertex))
            self.triangles.append(triangle)
            self.normals.append(normals)
        self.tree = BVHTree.FromPolygons(self.points, self.triangles, all_triangles=True)

    def on(self, location, number, flat):
        corners = [self.points[index] for index in self.triangles[number]]
        total = Vector((0, 0, 0))
        for weight, normal in zip(poly_3d_calc(corners, location), self.normals[number]):
            total += weight * (Vector(normal) if normal is not None else flat)
        return total.normalized() if total.length_squared > 1e-12 else flat

    def nearest(self, point):
        location, flat, number, _ = self.tree.find_nearest(point)
        return None if location is None else self.on(location, number, flat)

    def around(self, point, reach, limit):
        """The normals of the sides that meet near `point`, nearest first; closer to each other than `limit` (a
        cosine) they count as one side."""
        found = []
        distance = self.tree.find_nearest(point)[3]
        if distance is None:
            return found
        for location, flat, number, _ in sorted(self.tree.find_nearest_range(point, distance + reach),
                                                key=lambda hit: hit[3]):
            normal = self.on(location, number, flat)
            if all(normal.dot(other) < limit for other in found):
                found.append(normal)
        return found


def polygon_normal(points):
    total = Vector((0, 0, 0))
    for a, b in pairwise(points[1:]):
        total += (a - points[0]).cross(b - points[0])
    return total.normalized()


def shade_quads(mesh, answer, angle):
    """Generator that gives the quads the body's exact normals (answer["corner_normals"], a list per polygon), so they
    shade like the CAD body. It yields between small pieces of work."""
    vertices = [Vector(point) for point in answer["vertices"]]
    corner_normals = []
    if answer["polygon_faces"] is not None:
        numbers = {}
        for number, face in enumerate(mesh["face_indices"]):
            numbers.setdefault(face, []).append(number)
        yield
        # A relaxed vertex may have left its own face for one that continues it smoothly.
        free, regions = answer.get("free", ()), answer.get("regions") or {}
        sides, known = {}, {}
        for polygon, face in zip(answer["polygons"], answer["polygon_faces"]):
            normals = []
            for vertex in polygon:
                side = regions.get(face, (face,)) if vertex in free else (face,)
                if side not in sides:
                    chosen = [number for member in side for number in numbers.get(member, ())]
                    sides[side] = SurfaceNormals(mesh, chosen or None)
                    yield
                if (vertex, side) not in known:
                    known[vertex, side] = sides[side].nearest(vertices[vertex])
                    yield
                normals.append(known[vertex, side])
            corner_normals.append(normals)
    else:
        surface = SurfaceNormals(mesh)
        yield
        # Only along a sharp edge does a point have several normals, one for each side.
        reach = {}
        for a, b in answer["sharp_edges"]:
            length = (vertices[a] - vertices[b]).length * 0.1
            for vertex in (a, b):
                reach[vertex] = min(length, reach.get(vertex, length))
        limit = cos(angle * 0.7)
        known = {}
        for polygon in answer["polygons"]:
            facing = None
            normals = []
            for vertex in polygon:
                if vertex not in known:
                    known[vertex] = (surface.around(vertices[vertex], reach[vertex], limit) if vertex in reach
                                     else [surface.nearest(vertices[vertex])])
                    yield
                choices = known[vertex]
                if len(choices) > 1:
                    if facing is None:
                        facing = polygon_normal([vertices[index] for index in polygon])
                    normals.append(max(choices, key=facing.dot))
                else:
                    normals.append(choices[0] if choices else None)
            corner_normals.append(normals)
    for polygon, normals in zip(answer["polygons"], corner_normals):
        if None in normals:
            facing = polygon_normal([vertices[index] for index in polygon])
            normals[:] = [facing if normal is None else normal for normal in normals]
    answer["corner_normals"] = corner_normals


def finish_quads(mesh, answer, settings):
    """Generator that relaxes and shades the remesher's answer; it yields the share done and returns the result."""
    result = dict(answer)
    plane = symmetry(settings)
    if plane:
        for _ in quad_symmetry.regroup(mesh, result, plane):
            yield 0.0
    if settings.relax:
        center = quad_symmetry.middle(mesh["vertices"], quad_symmetry.AXES[plane]) if plane else 0.0
        pairs = quad_symmetry.twins(result, plane, center) if plane else ()
        result = yield from quad_relax.relax(mesh, result, crease(settings), settings.relax, settings.keep_smooth)
        if plane:
            result["vertices"] = quad_symmetry.restore(result["vertices"], pairs, plane, center)
    for _ in shade_quads(mesh, result, crease(settings)):
        yield 1.0
    return result


def compute(context, obj, settings):
    """The finished result without a preview (a script, or OK in Blender's own dialog)."""
    mesh = run_engine(context, with_options(engine_request(context, obj), settings), resolution=settings.resolution)
    if settings.remesh is None:
        return mesh
    if symmetry(settings):
        quad_symmetry.check(mesh, symmetry(settings))
    with TemporaryDirectory(prefix="blender-cad-quads-", ignore_cleanup_errors=True) as folder:
        run = QuadRun(engine_python(context), Path(folder), write_mesh(Path(folder), mesh), settings, mesh)
        try:
            run.process.wait(timeout=QUAD_LIMIT)
            answer = run.result()
        finally:
            run.close()
    steps = finish_quads(mesh, answer, settings)
    while True:
        try:
            next(steps)
        except StopIteration as finished:
            return finished.value


def crease(settings):
    return radians(settings.angle or 0)


def write_mesh(folder, mesh):
    path = folder / "mesh.json"
    path.write_text(json.dumps({key: mesh[key] for key in ("vertices", "triangles", "face_indices")}), encoding="utf-8")
    return path


def quad_mesh(context, name, result):
    """The Blender mesh of a Quad Topology result."""
    scale = millimeters_per_unit(context.scene)
    mesh = bpy.data.meshes.new(name)
    try:
        mesh.from_pydata([tuple(value / scale for value in point) for point in result["vertices"]], [],
                         result["polygons"])
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        sharp = {(min(pair), max(pair)) for pair in result["sharp_edges"]}
        for edge in mesh.edges:
            if edge.key in sharp:
                edge.use_edge_sharp = True
        mesh.update()
        normals = [tuple(normal) for corners in result["corner_normals"] for normal in corners]
        if len(normals) == len(mesh.loops):
            mesh.normals_split_custom_set(normals)
    except Exception:
        bpy.data.meshes.remove(mesh)
        raise
    return mesh


def as_polygons(result):
    """The worker's result with its quads or n-gons in place of the triangles, and without the vertices none uses."""
    if "polygons" not in result:
        return result
    numbers = {}
    polygons = [[numbers.setdefault(vertex, len(numbers)) for vertex in polygon] for polygon in result["polygons"]]
    return {**result, "vertices": [result["vertices"][vertex] for vertex in numbers], "triangles": polygons,
            "face_indices": result["polygon_faces"],
            "surface_normals": [[(numbers[vertex], normal) for vertex, normal in known if vertex in numbers]
                                for known in result["surface_normals"]]}


class CopyGeometry(viewport.Geometry):
    """The mesh copy as the viewport draws it: its own shading, with the edges of its polygons over it."""

    marked = 0      # the CAD face shown as chosen in CAD Rows
    sides = ()      # its borders: (which of SIDE_COLORS, vertex numbers)

    def __init__(self, result, scale):
        self.polygons = result.get("polygons") or result.get("triangles", ())
        super().__init__({**self.split(result), "edges": result["edges"] if not self.polygons else [], "points": []},
                         scale)
        if "corner_normals" in result:
            positions, faces, normals, triangles, sources = [], [], [], [], []
            for face, polygon, corners in zip(self.faces, self.polygons, result["corner_normals"]):
                first = len(positions)
                positions.extend(self.vertices[index] for index in polygon)
                sources.extend(polygon)
                normals.extend(corners)
                faces.extend([1] * len(polygon))
                triangles.extend(tuple(first + index for index in piece)
                                 for piece in self.pieces(result["vertices"], polygon))
            self.surface_shading = positions, faces, normals, triangles, sources

    @staticmethod
    def pieces(vertices, polygon):
        """A polygon as triangles of its own corner numbers; a quad is cut along its shorter diagonal."""
        if len(polygon) == 4:
            a, b, c, d = (Vector(vertices[index]) for index in polygon)
            if (b - d).length_squared < (a - c).length_squared:
                return (0, 1, 3), (1, 2, 3)
        return [(0, index, index + 1) for index in range(1, len(polygon) - 1)]

    @classmethod
    def split(cls, result):
        if "corner_normals" not in result:   # the worker's own triangles, also under its quads and n-gons
            return {key: result[key] for key in ("vertices", "triangles", "face_indices", "surface_normals")
                    if key in result}
        triangles = [tuple(polygon[index] for index in piece) for polygon in result["polygons"]
                     for piece in cls.pieces(result["vertices"], polygon)]
        return {"vertices": result["vertices"], "triangles": triangles, "face_indices": [1] * len(triangles)}

    def draw_details(self, selection, selected, temporary, scale, perspective, *, wireframe=False, show_edges=True,
                     outline=True):
        if not self.polygons:
            super().draw_details(selection, selected, temporary, scale, perspective, wireframe=wireframe,
                                 show_edges=show_edges, outline=outline)
            points = [point for edge in self.edges for point in edge]
            if points:
                self.draw_points("copy_points", points, viewport.BODY_OUTLINE, 5)
            return
        if "copy_wire" not in self.batches:
            pairs = {(min(pair), max(pair)) for polygon in self.polygons
                     for pair in pairwise((*polygon, polygon[0]))}
            self.prepare_lines("copy_wire", [self.vertices[index] for pair in pairs for index in pair])
        strength = max(0.3, min(1.0, sqrt(CLEAR_WIRE / len(self.polygons))))
        color = viewport.WIRE_COLOR if wireframe else (*WIRE[:3], WIRE[3] * strength)
        self.draw_lines("copy_wire", None, color, 1.1 * scale)
        if self.marked:
            self.draw_marked(scale)

    def mark(self, face, handle):
        """Show the CAD face `face` (0 for none) as chosen. `handle`: its entry in the result's "handles"."""
        self.marked = face
        self.sides = ([(k % 2, line) for k, line in enumerate(handle["sides"])] if "sides" in handle
                      else [(k, line) for k, lines in enumerate(handle["borders"]) for line in lines]
                      if "borders" in handle else [(0, line) for _, line in handle.get("edges", ())])
        for key in ("copy_marked", "copy_side_0", "copy_side_1"):
            self.batches.pop(key, None)

    def draw_marked(self, scale):
        if "copy_marked" not in self.batches:
            shader = gpu.shader.from_builtin("UNIFORM_COLOR")
            chosen = [triangle for triangle, face in zip(self.triangles, self.faces) if face == self.marked]
            if not chosen:
                return
            self.batches["copy_marked"] = shader, batch_for_shader(shader, "TRIS", {"pos": self.vertices},
                                                                   indices=chosen)
        shader, batch = self.batches["copy_marked"]
        shader.bind()
        shader.uniform_float("color", MARKED)
        batch.draw(shader)
        for color, strength in enumerate(SIDE_COLORS):
            points = [self.vertices[vertex] for kind, line in self.sides if kind == color
                      for pair in pairwise(line) for vertex in pair]
            if points:
                self.draw_lines(f"copy_side_{color}", points, strength, 3 * scale)

    def draw_mesh_wire(self, scale):
        pass   # Show Engine Mesh: the copy's own edges are drawn already


class MeshCopyPreview:
    """The mesh the present settings give, shown in place of the body (a session of operation_preview)."""

    continues, mirrors, ghosts = frozenset(), None, ()   # what operation_preview asks of a session while drawing
    TOO_DENSE = ", too dense to show"

    def __init__(self, context, obj):
        self.window, self.area, self.workspace = context.window, context.area, context.workspace
        self.scene, self.active = context.scene, obj
        self.key = self.area.as_pointer()
        if previous := operation_preview._sessions.get(self.key):
            previous.close()
        operation_preview._sessions[self.key] = self
        self.replace, self.matrix = frozenset((obj.session_uid,)), obj.matrix_world.copy()
        self.request = engine_request(context, obj)
        self.python = engine_python(context)
        self.size = body_size(context, obj)
        self.folder = TemporaryDirectory(prefix="blender-cad-quads-", ignore_cleanup_errors=True)
        self.closed = False
        self.wanted = self.completed = self.result = None
        self.error, self.changed, self.shown_status = "", 0.0, None
        self.meshes = {}                     # the last meshes of the worker by resolution and options
        self.answers, self.results = {}, {}  # the remesher's last answers by unrelaxed settings, the last quads
        self.symmetric = None                # the triangulation found symmetric last, and its plane
        self.written = None                  # the triangulation in the folder, by resolution
        self.job = self.job_key = self.run = self.finishing = None
        self.finished = 0.0                  # share of the relaxing done
        self.marked, self.handles = 0, ()    # the CAD face chosen in CAD Rows; what can be set on each face
        self.timer = self.tick

    # ----- what the panel asks -----
    def want(self, settings):
        if self.closed or settings == self.wanted:
            return
        self.wanted, self.changed, self.error = settings, time.monotonic(), ""
        self.finishing = None
        if self.run is not None and self.run.settings != unrelaxed(settings):
            self.run.close()
            self.run = None
        if not bpy.app.timers.is_registered(self.timer):
            bpy.app.timers.register(self.timer, first_interval=0.0)

    def ready(self):
        return not self.closed and self.completed == self.wanted and self.result is not None

    def status(self):
        """(text, share done or None) for the panel's progress bar."""
        if self.error:
            return "No mesh for these settings", None
        if self.ready():
            if "polygons" in self.result:
                sizes = [len(polygon) for polygon in self.result["polygons"]]
                counts = ((sizes.count(4), "quads"), (sizes.count(3), "triangles"),
                          (sum(size > 4 for size in sizes), "n-gons"))
                text = ", ".join(f"{count:,} {name}" for count, name in counts if count)
                return text + (self.TOO_DENSE if len(sizes) > PREVIEW_TRIANGLES else ""), None
            if "triangles" not in self.result:
                return f"{sum(len(edge) for edge in self.result['edges']):,} points", None
            count = len(self.result["triangles"])
            return f"{count:,} triangles" + (self.TOO_DENSE if count > PREVIEW_TRIANGLES else ""), None
        if self.run is not None:
            done, left, attempt = self.run.progress()
            text = f"Building quads  {done:.0%}"
            if attempt > 1:
                return f"{text}, attempt {attempt}", done
            return f"{text}, about {max(1, round(left))} s left", done
        if self.finishing is not None:
            if self.wanted.relax and self.finished < 1:
                return f"Relaxing lines  {self.finished:.0%}", self.finished
            return "Building quads  99%", 0.99
        waited = time.monotonic() - self.changed
        return f"Reading the body  {waited:.0f} s" if waited >= 1 else "Reading the body", 0.0

    # ----- the faces of CAD Rows -----
    def shown(self):
        """(matrix, geometry) of the mesh in the viewport, or None."""
        display = operation_preview._display.get(self.key)
        return display[:2] if display is not None and not self.closed else None

    def face_at(self, region, view, coord):
        """The number of the CAD face under a pixel, 0 beside the body."""
        shown = self.shown()
        if shown is None or not self.handles or shown[1].tree is None:
            return 0
        matrix, geometry = shown
        origin, ray = viewport.mouse_ray(region, view, coord)
        inverse = matrix.inverted_safe()
        _, _, triangle, _ = geometry.tree.ray_cast(inverse @ origin, (inverse.to_3x3() @ ray).normalized())
        return 0 if triangle is None else geometry.faces[triangle]

    def handle(self):
        """The entry of the chosen face in the result's "handles"."""
        return self.handles[self.marked - 1] if 0 < self.marked <= len(self.handles) else {}

    def mark(self, face):
        self.marked = face
        if (shown := self.shown()) is not None:
            shown[1].mark(face if self.handle() else 0, self.handle())
        self.area.tag_redraw()

    # ----- the work -----
    def tick(self):
        try:
            if (self.window.workspace != self.workspace or self.window.scene != self.scene
                    or not any(area == self.area for area in self.window.screen.areas)
                    or self.window.view_layer.objects.active != self.active):
                self.close(from_timer=True)
                return None
            try:
                self.advance()
            except ERRORS as error:
                self.settle(self.wanted, None, str(error))
            # The panel shows the status: redraw only when it reads differently.
            text, done = self.status()
            if (shown := (text, round(done or 0, 2))) != self.shown_status:
                self.shown_status = shown
                self.area.tag_redraw()
            if self.completed == self.wanted and self.job is None:
                return None
        except ReferenceError:
            self.close(from_timer=True)
            return None
        return BREATH if self.finishing is not None else POLL

    def advance(self):
        wanted, now = self.wanted, time.monotonic()
        if self.job is not None:
            current = self.job_key == (wanted.resolution, wanted.options)
            if self.job.ready():
                job, self.job = self.job, None
                try:
                    mesh = job.result()
                except ERRORS:
                    if current:
                        raise
                else:
                    while len(self.meshes) > 2:
                        del self.meshes[next(iter(self.meshes))]
                    self.meshes[self.job_key] = mesh
            elif now - self.job.started > (ENGINE_LIMIT if current else OUTDATED):
                self.job.cancel()
                self.job = None
                if current:
                    raise ValueError("The CAD engine exceeded 30 seconds. Choose a coarser mesh.")
            elif current:
                return
        if self.completed == wanted:
            return
        if wanted in self.results:
            self.settle(wanted, self.results[wanted])
            return
        key = wanted.resolution, wanted.options
        mesh = self.meshes.get(key)
        if mesh is None:
            if self.job is None:
                with bpy.context.temp_override(window=self.window, area=self.area):
                    # None while the worker is busy with another tool: asked again at the next look.
                    self.job = start_engine_request(bpy.context, with_options(self.request, wanted),
                                                    resolution=wanted.resolution)
                self.job_key = key
            return
        if wanted.remesh is None:
            self.settle(wanted, mesh)
            return
        base = unrelaxed(wanted)
        if self.finishing is None and base in self.answers:
            self.finishing, self.finished = finish_quads(mesh, self.answers[base], wanted), 0.0
        if self.finishing is not None:
            limit = time.monotonic() + SLICE
            try:
                while time.monotonic() < limit:
                    self.finished = next(self.finishing)
            except StopIteration as finished:
                self.finishing = None
                while len(self.results) > 3:
                    del self.results[next(iter(self.results))]
                self.results[wanted] = finished.value
                self.settle(wanted, finished.value)
        elif self.run is not None:
            if self.run.ready():
                run, self.run = self.run, None
                answer = run.result()
                while len(self.answers) > 2:
                    del self.answers[next(iter(self.answers))]
                self.answers[base] = answer
            elif now - self.run.started > QUAD_LIMIT:
                self.run.close()
                self.run = None
                raise ValueError("The quad remesher found no mesh in 5 minutes. Try another quad count.")
        elif now - self.changed >= SETTLE:
            if (plane := symmetry(base)) and (key, plane) != self.symmetric:
                quad_symmetry.check(mesh, plane)
                self.symmetric = key, plane
            folder = Path(self.folder.name)
            if self.written != wanted.resolution:
                write_mesh(folder, mesh)
                self.written = wanted.resolution
            self.run = QuadRun(self.python, folder, folder / "mesh.json", base, mesh)

    def settle(self, settings, result, error=""):
        self.completed, self.result, self.error = settings, result, error
        faces = len(result.get("polygons") or result.get("triangles", ())) if result else 0
        if result is None and self.handles and dict(settings.options).get("asked"):
            pass    # segments of a face that give no mesh: the last mesh stays, with the numbers to change
        elif result is None or faces > PREVIEW_TRIANGLES:
            self.handles = ()
            operation_preview._display.pop(self.key, None)
        else:
            self.handles = result.get("handles", ())
            operation_preview._display[self.key] = (
                self.matrix, CopyGeometry(result, millimeters_per_unit(self.scene)), self.replace)
            if self.handles and self.marked:
                self.mark(self.marked)
        self.area.tag_redraw()

    def close(self, *, from_timer=False):
        if self.closed:
            return
        self.closed = True
        if operation_preview._sessions.get(self.key) is self:
            del operation_preview._sessions[self.key]
            operation_preview._display.pop(self.key, None)
        if not from_timer and bpy.app.timers.is_registered(self.timer):
            bpy.app.timers.unregister(self.timer)
        if self.job is not None:
            self.job.abandoned = True
            self.job = None
        if self.run is not None:
            self.run.close()
            self.run = None
        self.folder.cleanup()
        try:
            self.area.tag_redraw()
        except ReferenceError:
            pass
