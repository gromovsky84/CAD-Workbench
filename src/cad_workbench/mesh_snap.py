# SPDX-License-Identifier: GPL-3.0-or-later
"""Vertices, edges and edge midpoints of ordinary Blender meshes near the pointer.

A detailed scene holds millions of vertices, far too many to look at one by one in Python on every mouse move. The
evaluated mesh of each object is read into arrays once and kept until it changes; its screen positions are kept until
the view or the object moves.
"""

from collections import OrderedDict
from math import cos, radians, sin, tau
from time import monotonic

import bpy
from bpy.app.handlers import persistent
from mathutils import Vector
import numpy as np


CACHE_BYTES = 2 << 30
IDLE_SECONDS = 30
PART = 256
BLOCK = 64                     # points or edges with neighbouring numbers, which mostly lie side by side
CROWD = 1024                   # blocks near the pointer that are worth a closer look at once
ENOUGH = 200                   # nearest points or edges that leave the ones farther out no chance
RING = 12                      # places looked at around a point of a mesh to find its plane there
GROWTH = 7                     # doublings of the ring while the mesh stays flat
FLAT = cos(radians(.5))        # normals of one flat region
SIMILAR = cos(radians(35))     # normals of one smooth surface; a sharper turn is an edge
_cache = OrderedDict()   # object session_uid -> (key, MeshPoints), the most recently used last
_used = 0.0


class ScreenBlocks:
    """Screen boxes of runs of BLOCK points or edges (`low` and `high` corners, N x 2, pixels): a mouse move looks only
    into the runs near the pointer, not through millions of points."""

    def __init__(self, low, high):
        starts = np.arange(0, len(low), BLOCK)
        self.item_low, self.item_high = low, high
        self.low = np.fmin.reduceat(low, starts, axis=0) if len(low) else low
        self.high = np.fmax.reduceat(high, starts, axis=0) if len(high) else high

    def near(self, mouse, reach):
        """(numbers of the items whose boxes come within the reach, reach), the reach growing up to the one given.
        It starts smaller only over a crowd."""
        mouse = np.array(mouse, np.float32)
        steps = [(self.touched(mouse, reach), reach)]
        while len(steps[-1][0]) > CROWD and steps[-1][1] > .5:
            smaller = steps[-1][1] / 2
            steps.append((self.touched(mouse, smaller), smaller))
        for blocks, size in reversed(steps):
            low, high = mouse - size, mouse + size
            if 8 * len(blocks) > len(self.low):   # numbered without order: quicker without picking out the runs
                items = np.flatnonzero((self.item_low[:, 0] <= high[0]) & (self.item_high[:, 0] >= low[0]))
            else:
                items = (blocks[:, None] * BLOCK + np.arange(BLOCK)).ravel()
                items = items[items < len(self.item_low)]
                items = items[(self.item_low[items, 0] <= high[0]) & (self.item_high[items, 0] >= low[0])]
            yield items[(self.item_low[items, 1] <= high[1]) & (self.item_high[items, 1] >= low[1])], size

    def touched(self, mouse, reach):
        return np.flatnonzero(((self.low <= mouse + reach) & (self.high >= mouse - reach)).all(axis=1))


class MeshPoints:
    def __init__(self, mesh):
        self.points = np.empty((len(mesh.vertices), 3), np.float32)
        mesh.vertices.foreach_get("co", self.points.ravel())
        self.edges = np.empty((len(mesh.edges), 2), np.int32)
        mesh.edges.foreach_get("vertices", self.edges.ravel())
        self._middles = None
        self.stamp = None
        self.pixels = self.weights = self.middle_pixels = None
        self.vertex_blocks = self.middle_blocks = self.edge_blocks = None

    @property
    def middles(self):
        if self._middles is None:
            self._middles = (self.points[self.edges[:, 0]] + self.points[self.edges[:, 1]]) / 2
        return self._middles

    def size(self):
        # What the arrays take once all of them are in use.
        return 24 * len(self.points) + 44 * len(self.edges)

    def look(self, region, view, matrix):
        """Bind the arrays to the current view; the screen positions follow when they are asked for."""
        clip = view.perspective_matrix @ matrix
        stamp = region.width, region.height, tuple(tuple(row) for row in clip)
        if self.stamp != stamp:
            self.stamp = stamp
            self.clip = np.array(clip, np.float32)
            self.half = np.array((region.width / 2, region.height / 2), np.float32)
            self.pixels = self.weights = self.middle_pixels = None
            self.vertex_blocks = self.middle_blocks = self.edge_blocks = None

    def screen(self, points):
        """Region pixels of local points (NaN behind the eye) and their clip weights."""
        weights = points @ self.clip[3, :3] + self.clip[3, 3]
        weights[weights <= 0] = np.nan
        pixels = points @ self.clip[:2, :3].T + self.clip[:2, 3]
        pixels /= weights[:, None]
        pixels += 1
        pixels *= self.half
        return pixels, weights

    def vertex_screen(self):
        if self.pixels is None:
            self.pixels, self.weights = self.screen(self.points)
        return self.pixels

    def near_points(self, kind, mouse, reach):
        """Numbers of the vertices or edge midpoints within `reach` pixels, nearest first, with their distances. Of
        a crowd under the pointer (a dense mesh seen from afar) only the nearest."""
        if kind == "VERTEX":
            pixels = self.vertex_screen()
            if self.vertex_blocks is None:
                self.vertex_blocks = ScreenBlocks(pixels, pixels)
            blocks = self.vertex_blocks
        else:
            if self.middle_pixels is None:
                self.middle_pixels, _ = self.screen(self.middles)
                self.middle_blocks = ScreenBlocks(self.middle_pixels, self.middle_pixels)
            pixels, blocks = self.middle_pixels, self.middle_blocks
        for close, reach in blocks.near(mouse, reach):
            gaps = np.hypot(*(pixels[close] - np.array(mouse, np.float32)).T)
            inside = gaps <= reach
            if inside.sum() >= ENOUGH:
                break
        close, gaps = close[inside], gaps[inside]
        order = np.argsort(gaps, kind="stable")
        return close[order], gaps[order]

    def near_edges(self, mouse, reach):
        """Numbers of the edges within `reach` pixels, nearest first, with their distances and the fractions along
        them (in space) of the points under the pointer; of a crowd only the nearest."""
        pixels = self.vertex_screen()
        if self.edge_blocks is None:
            first, last = pixels[self.edges[:, 0]], pixels[self.edges[:, 1]]
            self.edge_blocks = ScreenBlocks(np.minimum(first, last), np.maximum(first, last))
        for close, reach in self.edge_blocks.near(mouse, reach):
            ends = self.edges[close]
            first, last = pixels[ends[:, 0]].astype(float), pixels[ends[:, 1]].astype(float)
            delta, offset = last - first, np.array(mouse, float) - first
            length = (delta * delta).sum(axis=1)
            fractions = np.clip((offset * delta).sum(axis=1) / np.where(length > 0, length, 1), 0, 1)
            gaps = np.hypot(*(offset - delta * fractions[:, None]).T)
            inside = gaps <= reach
            if inside.sum() >= ENOUGH:
                break
        order = np.flatnonzero(inside)
        order = order[np.argsort(gaps[order], kind="stable")]
        # Halfway along an edge on screen is not halfway in space when the edge runs away from the eye.
        near, far = (self.weights[ends[order, end]].astype(float) for end in (0, 1))
        fractions = fractions[order]
        fractions = fractions * near / (fractions * near + (1 - fractions) * far)
        return close[order], gaps[order], fractions

    def positions(self, kind, indices):
        # In parts: seen from afar, tens of thousands of points are near the pointer and only the first are used.
        points = self.points if kind == "VERTEX" else self.middles
        for start in range(0, len(indices), PART):
            yield from map(Vector, points[indices[start:start + PART]].tolist())

    def edge_ends(self, indices):
        for start in range(0, len(indices), PART):
            for first, last in self.points[self.edges[indices[start:start + PART]]].tolist():
                yield Vector(first), Vector(last)

    def level_with(self, kind, direction, span):
        """Local points (N x 3) whose product with the local `direction` falls inside `span`."""
        points = self.points if kind == "VERTEX" else self.middles
        along = points @ np.array(direction, np.float32)
        return points[(along >= span[0]) & (along <= span[1])]


def points_of(obj, evaluated):
    """MeshPoints of the object's evaluated mesh, or None if it has no vertices."""
    global _used
    mesh = evaluated.data
    if mesh is None or not len(mesh.vertices):
        return None
    if not _cache and not bpy.app.timers.is_registered(drop_unused):
        bpy.app.timers.register(drop_unused, first_interval=IDLE_SECONDS)
    _used = monotonic()
    key = len(mesh.vertices), len(mesh.edges), mesh.vertices[0].as_pointer()
    known = _cache.get(obj.session_uid)
    if known is None or known[0] != key:
        known = _cache[obj.session_uid] = key, MeshPoints(mesh)
        total = sum(points.size() for _, points in _cache.values())
        while total > CACHE_BYTES and len(_cache) > 1:
            oldest = next(uid for uid in _cache if uid != obj.session_uid)
            total -= _cache.pop(oldest)[1].size()
    _cache.move_to_end(obj.session_uid)
    return known[1]


def surface_normal(obj, point, normal, step):
    """The steady world normal of the evaluated mesh around `point`, a place on it; `normal` is that of the polygon
    there, turned to the viewer, and `step` the distance to look around (a few pixels).

    On a flat region the plane is fitted to a wide stretch of it: one polygon of a dense mesh is too small to give
    its direction exactly. On a curved one the normals around are averaged, so single polygons do not tilt it.
    """
    matrix = obj.matrix_world
    inverse = matrix.inverted_safe()
    turn = inverse.to_3x3().transposed()

    def ring(center, axis, radius, height):
        side = axis.orthogonal().normalized()
        across = axis.cross(side)
        found = []
        for number in range(RING):
            angle = tau * (number + .3) / RING
            above = center + (side * cos(angle) + across * sin(angle)) * radius + axis * height
            start = inverse @ above
            way = inverse @ (above - axis * (2 * height)) - start
            hit, local, facing, _ = obj.ray_cast(start, way, distance=way.length)
            if hit:
                facing = (turn @ facing).normalized()
                found.append((matrix @ local, -facing if facing.dot(axis) < 0 else facing))
        return found

    rounding = 2e-6 * max(map(abs, (*point, *matrix.translation)))
    around = ring(point, normal, step, step)

    def level(axis):
        return [(place, facing) for place, facing in around
                if facing.dot(axis) > FLAT and abs((place - point).dot(axis)) <= max(rounding, .004 * step)]

    axis, flat = normal, level(normal)
    if len(flat) < 3:
        # A sliver or a dent in a flat region: most of the polygons around agree on another direction.
        for _, facing in around:
            if facing.dot(normal) > SIMILAR and len(agreed := level(facing)) > max(len(flat), RING // 2):
                axis, flat = facing, agreed
    if len(flat) < 3:
        return curved_normal([(point, normal), *around, *ring(point, normal, step / 2, step)])
    radius = step
    center, axis, spread = fitted_plane(flat, axis)
    for _ in range(GROWTH):
        radius *= 2
        allowed = max(rounding, 3 * spread)
        near = [(place, facing) for place, facing in ring(point - axis * (point - center).dot(axis), axis, radius, step)
                if facing.dot(axis) > FLAT and abs((place - center).dot(axis)) <= allowed]
        if len(near) < 3:
            break
        flat += near
        center, axis, spread = fitted_plane(flat, axis)
    for column in range(3):
        if 1 - 1e-10 < abs(axis[column]) or sum(abs(axis[i]) for i in range(3) if i != column) < 1e-5:
            level_axis = Vector((0, 0, 0))
            level_axis[column] = 1 if axis[column] > 0 else -1
            return level_axis
    return axis


def curved_normal(samples):
    """The normal of a smooth or uneven surface at the first of the samples (place, normal), from those around it."""
    normals = np.array([tuple(facing) for _, facing in samples], float)
    alike = normals @ normals.T > SIMILAR
    # The polygon at the place itself counts, unless hardly any other is turned like it.
    lead = 0 if alike[0].sum() > len(samples) // 4 else int(alike.sum(axis=1).argmax())
    axis = normals[alike[lead]].sum(axis=0)
    chosen = normals @ (axis / np.linalg.norm(axis)) > SIMILAR
    axis = normals[chosen].sum(axis=0)
    axis /= np.linalg.norm(axis)
    if 3 * chosen.sum() > 2 * len(samples):
        # The places lie more evenly than the polygons of a rough scan are turned.
        fitted = fitted_plane([sample for sample, take in zip(samples, chosen) if take], Vector(axis), rough=True)[1]
        if fitted.dot(Vector(axis)) > SIMILAR:
            return fitted
    return Vector(axis)


def fitted_plane(samples, axis, *, rough=False):
    """(point, normal, largest distance from it) of the plane through the samples (place, normal)."""
    places = np.array([tuple(place) for place, _ in samples], float)
    center = places.mean(axis=0)
    _, sizes, rows = np.linalg.svd(places - center, full_matrices=False)
    fitted = rows[2] if rows[2] @ np.array(tuple(axis)) >= 0 else -rows[2]
    mean = np.array([tuple(facing) for _, facing in samples], float).mean(axis=0)
    mean /= np.linalg.norm(mean)
    if sizes[1] < .1 * sizes[0] or (fitted @ mean < FLAT and not rough):
        fitted = mean   # places nearly in a line say nothing about the turn round it
    spread = float(np.abs((places - center) @ fitted).max())
    return Vector(center), Vector(fitted).normalized(), spread


def boxes(objects):
    """Corners of the objects' bounding boxes (N x 8 x 3, local) and their world matrices (N x 4 x 4)."""
    corners = np.array([[tuple(corner) for corner in obj.bound_box] for obj in objects], float).reshape(-1, 8, 3)
    matrices = np.array([[tuple(row) for row in obj.matrix_world] for obj in objects], float).reshape(-1, 4, 4)
    return corners, matrices


def boxes_near(region, view, corners, matrices, mouse, reach):
    """Which boxes may hold something within `reach` pixels of the pointer."""
    clip = np.array(view.perspective_matrix, float) @ matrices
    position = np.einsum("nij,nkj->nki", clip[:, :, :3], corners) + clip[:, None, :, 3]
    weights = position[..., 3]
    ahead = (weights > 0).all(axis=1)
    pixels = ((1 + position[..., :2] / np.where(weights > 0, weights, 1)[..., None])
              * (region.width / 2, region.height / 2))
    inside = (pixels.min(axis=1) - reach <= mouse) & (pixels.max(axis=1) + reach >= mouse)
    return ~ahead | inside.all(axis=1)


def drop_unused():
    idle = monotonic() - _used
    if idle < IDLE_SECONDS and _cache:
        return IDLE_SECONDS - idle + 1
    _cache.clear()
    return None


@persistent
def forget_changed(scene, depsgraph):
    if _cache:
        for update in depsgraph.updates:
            if update.is_updated_geometry and isinstance(update.id, bpy.types.Object):
                _cache.pop(update.id.original.session_uid, None)


@persistent
def forget_all(*_):
    _cache.clear()


HANDLERS = (("depsgraph_update_post", forget_changed), ("frame_change_post", forget_all), ("undo_post", forget_all),
            ("redo_post", forget_all), ("load_pre", forget_all))


def register():
    for name, handler in HANDLERS:
        getattr(bpy.app.handlers, name).append(handler)


def unregister():
    for name, handler in HANDLERS:
        getattr(bpy.app.handlers, name).remove(handler)
    if bpy.app.timers.is_registered(drop_unused):
        bpy.app.timers.unregister(drop_unused)
    _cache.clear()
