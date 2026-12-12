# SPDX-License-Identifier: GPL-3.0-or-later
"""Draw the selected history step over the current CAD result."""

from collections import defaultdict
import json

import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from . import HISTORY_FACES_KEY, PRIMITIVE_KEY, direct_steps, face_tools, viewport


COLOR = (0.25, 0.78, 1.0)
_highlights = {}


def clear(context):
    if context.area is not None:
        _highlights.pop(context.area.as_pointer(), None)


def reset():
    _highlights.clear()


def changed_faces(obj, model, source, original):
    if original is None or original.tree is None or model.tree is None:
        return ()
    to_source = source.matrix_world.inverted_safe() @ obj.matrix_world
    stretch = max(column.length for column in to_source.to_3x3().col)
    tolerance = 2 * (stretch * model.deflection + original.deflection)
    triangles = defaultdict(list)
    for face, indices in zip(model.faces, model.triangles):
        triangles[face].append(indices)
    faces = []
    for face, pieces in triangles.items():
        # A few interior samples distinguish newly exposed cavity and blend faces in older models.
        samples = sorted({0, len(pieces) // 3, 2 * len(pieces) // 3, len(pieces) - 1})
        for index in samples:
            first, second, third = (model.vertices[i] for i in pieces[index])
            point = to_source @ ((first + second + third) / 3)
            nearest, _, triangle, distance = original.tree.find_nearest(point)
            if nearest is None:
                faces.append(face)
                break
            both_planes = model.types[face - 1] == original.types[original.faces[triangle] - 1] == "Plane"
            if distance > (2e-6 if both_planes else max(2e-6, tolerance)):
                faces.append(face)
                break
    return tuple(faces)


def cylinder_faces(obj, model, index):
    steps = direct_steps(obj)
    if not model.cylinder or not 0 <= index < len(steps):
        return ()
    kind, _ = steps[index]
    if kind == "RADIUS":
        return (model.cylinder["face"],)
    direction = Vector(model.cylinder["axis"])
    caps = [face for face, surface in enumerate(model.types, 1) if surface == "Plane"]
    caps.sort(key=lambda face: model.region_anchor(face).dot(direction))
    return (caps[-1 if kind == "TOP" else 0],) if caps else ()


class Highlight:
    def __init__(self, node, obj, model, faces=(), *, outline_only=False):
        self.node, self.obj, self.model = node, obj, model
        self.faces = frozenset(faces)
        self.outline_only = outline_only
        self.prepared = False
        self.fill = self.lines = None

    def prepare(self):
        if self.prepared:
            return
        self.prepared = True
        model = self.model
        if self.faces and not self.outline_only:
            triangles = [model.vertices[index] for face, tri in zip(model.faces, model.triangles)
                         if face in self.faces for index in tri]
            if triangles:
                shader = gpu.shader.from_builtin("UNIFORM_COLOR")
                self.fill = shader, batch_for_shader(shader, "TRIS", {"pos": triangles})
        if self.faces and model.face_edges:
            indices = {edge for face in self.faces if 0 < face <= len(model.face_edges)
                       for edge in model.face_edges[face - 1]}
        else:
            indices = range(1, len(model.edges) + 1)
        points = [point for edge in sorted(indices) if edge not in model.seam_edges
                  for point in model.line_vertices(edge)]
        if points:
            shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
            self.lines = shader, batch_for_shader(shader, "LINES", {"pos": points})

    def draw(self, context, root, scale, *, wireframe=False):
        self.prepare()
        with gpu.matrix.push_pop():
            gpu.matrix.multiply_matrix(self.obj.matrix_world)
            through = self.obj != root and not wireframe
            if self.fill is not None and not wireframe:
                shader, batch = self.fill
                shader.bind()
                shader.uniform_float("color", (*COLOR, 0.39))
                batch.draw(shader)
            if through:
                depth = gpu.state.depth_test_get()
                gpu.state.depth_test_set("NONE")
                if self.lines:
                    viewport.draw_polyline(*self.lines, (*COLOR, 0.41), 2 * scale)
                gpu.state.depth_test_set(depth)
            if self.lines:
                viewport.draw_polyline(*self.lines, (*COLOR, 1.0), 2.8 * scale)
            elif self.model.triangles:
                self.model.draw_outline(scale, context.region_data.is_perspective, (*COLOR, 1.0))


def prepare(context, options):
    clear(context)
    if context.area is None or options is None or not options.node:
        return
    node = options.node
    if options.index < 0 and node.get(PRIMITIVE_KEY):
        return
    model = viewport.geometry(context, node)
    if model is None:
        return
    source = node.cad_workbench_operand_a
    faces = ()
    if options.index >= 0:
        faces = cylinder_faces(node, model, options.index)
    elif model.fillet_faces:
        faces = model.fillet_faces
    elif HISTORY_FACES_KEY in node:
        faces = json.loads(node[HISTORY_FACES_KEY])
    elif source is not None:
        original = viewport.geometry(context, source)
        if original and face_tools.REMOVE_FACE_KEY in node:
            face = json.loads(node[face_tools.REMOVE_FACE_KEY])["face"]
            mark = Highlight(node, source, original, (face,), outline_only=True)
            _highlights[context.area.as_pointer()] = mark
            return
        faces = changed_faces(node, model, source, original)
    _highlights[context.area.as_pointer()] = Highlight(node, node, model, faces)


def active(context, options):
    if options is None or context.area is None:
        return None
    mark = _highlights.get(context.area.as_pointer())
    return mark if mark and mark.node == options.node else None
