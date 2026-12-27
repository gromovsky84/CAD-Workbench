# SPDX-License-Identifier: GPL-3.0-or-later
"""Draw the selected history step over the current CAD result."""

from collections import defaultdict
from itertools import pairwise
import json
import math

import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from . import (HISTORY_FACES_KEY, PRIMITIVE_KEY, direct_features, direct_steps, face_tools, history_inputs,
               is_placed_step, move_topology, operands, origin_matrix, placement, sketch_ops, surface_edit, viewport)


COLOR = (0.25, 0.78, 1.0)
_highlights = {}


def clear(context):
    if context.area is not None:
        _highlights.pop(context.area.as_pointer(), None)


def reset():
    _highlights.clear()


def history_path(root, node):
    """The steps from `root` down to `node`, both included; empty when `root` was not built from it."""
    stack, seen = [(root,)], set()
    while stack:
        path = stack.pop()
        step = path[-1]
        if step == node:
            return path
        if step is None or step in seen:
            continue
        seen.add(step)
        stack.extend((*path, source) for source in reversed(history_inputs(step)))
    return ()


def geometry_frame(step):
    """The world frame a step's B-rep was computed in: its source's for a step that edits one body (it is
    parented to the source), the world for steps that join placed bodies, from the origin their B-rep is kept from."""
    if is_placed_step(step):
        return origin_matrix(step)
    parent = step.parent
    if parent is not None and (parent in operands(step) or parent in history_inputs(step)):
        return placement(parent) @ origin_matrix(step)
    return origin_matrix(step)


def history_matrix(root, node):
    """Where the geometry of a history step sits in the body `root` shows now. A hidden source keeps the
    place it had when it was consumed, so a body moved later leaves it behind."""
    path = history_path(root, node)
    if not path:
        return placement(node)
    matrix = placement(root)
    for user, step in pairwise(path):
        if step.visible_get():
            matrix = placement(step)   # still a body or curve of its own, drawn where it stands
        else:
            matrix = matrix @ geometry_frame(user).inverted_safe() @ placement(step)
    return matrix.copy()


def history_offset(root, node):
    """From the step's own world placement to where its geometry sits in the finished body."""
    return history_matrix(root, node) @ placement(node).inverted_safe()


def moves_faces(step):
    """Whether the step carries faces of its source to new places instead of only trimming or adding faces."""
    if direct_features.FEATURE_KEY in step:
        return direct_features.settings_for(step)["kind"] == "PUSH_FACE"
    return move_topology.KEY in step or surface_edit.KEY in step


def surviving_faces(old, new, to_old):
    """{face of `new`: the face of `old` it is a piece of}, for the faces that still lie on the old surface."""
    if old.tree is None or new.tree is None:
        return {}
    stretch = max(column.length for column in to_old.to_3x3().col)
    curved = max(2e-6, 2 * (stretch * new.deflection + old.deflection))
    extent = max((abs(value) for axis in old.bounds for value in axis), default=0.0)
    flat = max(2e-6, 1e-6 * extent)   # float32 vertices of a big body are off by more than a fixed step
    pieces = defaultdict(list)
    for face, indices in zip(new.faces, new.triangles):
        pieces[face].append(indices)
    found = {}
    for face, triangles in pieces.items():
        kind = new.types[face - 1]
        samples = sorted({part * (len(triangles) - 1) // 4 for part in range(5)})
        votes = defaultdict(int)
        for index in samples:
            first, second, third = (new.vertices[i] for i in triangles[index])
            nearest, _, triangle, distance = old.tree.find_nearest(to_old @ ((first + second + third) / 3))
            if nearest is None:
                continue
            source = old.faces[triangle]
            if old.types[source - 1] == kind and distance <= (flat if kind == "Plane" else curved):
                votes[source] += 1
        if votes:
            source = max(votes, key=votes.get)
            if 2 * votes[source] > len(samples):
                found[face] = source
    return found


def face_measures(model):
    """{face: (area, centre)}."""
    areas, centres = defaultdict(float), {}
    for face, (i, j, k) in zip(model.faces, model.triangles):
        a, b, c = model.vertices[i], model.vertices[j], model.vertices[k]
        area = (b - a).cross(c - a).length / 2
        areas[face] += area
        centres[face] = centres.get(face, Vector((0, 0, 0))) + area * (a + b + c) / 3
    return {face: (area, centres[face] / area) for face, area in areas.items() if area > 0}


def face_neighbours(model):
    users = defaultdict(set)
    for face, edges in enumerate(model.face_edges, 1):
        for edge in edges:
            users[edge].add(face)
    return {face: set().union(*(users[edge] for edge in edges)) - {face}
            for face, edges in enumerate(model.face_edges, 1)}


def carried_faces(old, new, to_old):
    """surviving_faces() plus the faces a push or a moved vertex carried off their surface: paired by their
    type, the surviving faces around them, their size and how far they went, the closest pairs first."""
    found = surviving_faces(old, new, to_old)
    kept = set(found.values())
    before, after = face_measures(old), face_measures(new)
    around_old, around_new = face_neighbours(old), face_neighbours(new)
    stretch = max(column.length for column in to_old.to_3x3().col)
    size = max(Vector([high - low for low, high in old.bounds]).length, 1e-9)
    pairs = []
    for face in after.keys() - found.keys():
        beside = {found[other] for other in around_new.get(face, ()) if other in found}
        area, centre = after[face]
        centre = to_old @ centre
        for source in before.keys() - kept:
            if old.types[source - 1] != new.types[face - 1]:
                continue
            source_area, source_centre = before[source]
            distance = (centre - source_centre).length / size
            if distance > 1:
                continue
            reference = around_old.get(source, set()) & kept
            union = reference | beside
            differ = 1 - len(reference & beside) / len(union) if union else 0
            grown = abs(math.log(area * stretch * stretch / source_area))
            pairs.append((differ + distance + 0.5 * grown, face, source))
    used = set()
    for _, face, source in sorted(pairs):
        if face not in found and source not in used:
            found[face] = source
            used.add(source)
    return found


def faces_now(context, root, node, model, faces):
    """The faces of the finished body `root` that the given faces of the step `node` became."""
    path = history_path(root, node)[::-1]
    final = viewport.geometry(context, root)
    if not path or final is None or not faces:
        return ()

    def follow(source, first, target, second, faces, match):
        to_first = history_matrix(root, source).inverted_safe() @ history_matrix(root, target)
        return {face for face, origin in match(first, second, to_first).items() if origin in faces}

    direct = surviving_faces(model, final, history_matrix(root, node).inverted_safe() @ placement(root))
    result = {face for face, origin in direct.items() if origin in faces}
    if set(faces) <= set(direct.values()) or not any(moves_faces(step) for step in path[1:]):
        return tuple(result)
    # Meshed side by side: hidden steps are rebuilt without a mesh.
    viewport.prefetch(context, [step for pair in pairwise(path) if moves_faces(pair[1]) for step in pair])
    current, shape, tracked = node, model, set(faces)
    for source, step in pairwise(path):
        if not moves_faces(step):
            continue
        before, after = viewport.geometry(context, source), viewport.geometry(context, step)
        if before is None or after is None:
            return tuple(result)
        if source != current:
            tracked = follow(current, shape, source, before, tracked, surviving_faces)
        tracked = follow(source, before, step, after, tracked, carried_faces)
        current, shape = step, after
    if current != root:
        tracked = follow(current, shape, root, final, tracked, surviving_faces)
    return tuple(result | tracked)


def changed_faces(obj, model, source, original):
    if original is None or original.tree is None or model.tree is None:
        return ()
    to_source = placement(source).inverted_safe() @ geometry_frame(obj)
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


def added_faces(obj, model, source, original):
    """The faces an extrusion joined to its body added to it. A side of the body that merged with a new wall in
    its plane is a face the body had, whichever part of it the samples of changed_faces() fall on."""
    to_source = placement(source).inverted_safe() @ geometry_frame(obj)
    kept = set(surviving_faces(original, model, to_source))
    kept.update(surviving_faces(model, original, to_source.inverted_safe()).values())
    return tuple(sorted(set(model.faces) - kept))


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
        """Marks `faces` of `obj`, the finished body or an earlier step of it, for the picked step `node`."""
        self.node, self.obj, self.model = node, obj, model
        self.final = None   # the finished body's mesh the mark was made for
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
            gpu.matrix.multiply_matrix(history_matrix(root, self.obj))
            through = self.node != root and not wireframe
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
    root = options.root

    def show(mark):
        mark.final = viewport.geometry(context, root)
        _highlights[context.area.as_pointer()] = mark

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
        if original and face_tools.REMOVE_FACE_KEY in node and "face" in json.loads(node[face_tools.REMOVE_FACE_KEY]):
            face = json.loads(node[face_tools.REMOVE_FACE_KEY])["face"]
            show(Highlight(node, source, original, (face,), outline_only=True))
            return
        if original and direct_features.FEATURE_KEY in node and moves_faces(node):
            # The pushed faces themselves, not the walls that grew with them.
            settings = direct_features.settings_for(node)
            pushed = set(settings.get("faces") or [settings["face"]])
            to_source = placement(source).inverted_safe() @ geometry_frame(node)
            faces = [face for face, origin in carried_faces(original, model, to_source).items() if origin in pushed]
        if original and sketch_ops.extrusion_join_target(node) == source:
            faces = added_faces(node, model, source, original)
        faces = faces or changed_faces(node, model, source, original)
    if node == root or root is None:
        show(Highlight(node, node, model, faces))
    elif current := faces_now(context, root, node, model, faces):
        # Marked on the finished body itself: later steps may have moved or trimmed these faces.
        show(Highlight(node, root, viewport.geometry(context, root), current))
    else:
        # Nothing of the step is left on the body (or it is still a body of its own): its outline as it was.
        show(Highlight(node, node, model, faces, outline_only=not node.visible_get()))


def active(context, options):
    if options is None or context.area is None:
        return None
    mark = _highlights.get(context.area.as_pointer())
    if mark and mark.node == options.node and mark.final is not viewport.geometry(context, options.root):
        prepare(context, options)   # the body was rebuilt since: its faces are numbered anew
        mark = _highlights.get(context.area.as_pointer())
    return mark if mark and mark.node == options.node else None
