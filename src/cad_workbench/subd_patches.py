# SPDX-License-Identifier: GPL-3.0-or-later
"""The limit surface of a Catmull-Clark subdivision mesh as bicubic B-spline patches (numpy only, no Blender).

Away from its extraordinary points (where other than four edges meet) the limit surface is a bicubic B-spline. Next to
one it is made of ever smaller bicubic tiles, half the size at each subdivision step. A patch whose knots halve
towards that corner follows them exactly, down to the last cell of 2^-DEPTH of half an edge; the corner itself is
put on the limit point. Every quad of the control mesh gives one patch, so the patches show its edges; joined, they
become large rectangles wherever only regular vertices lie between them.

The mesh is subdivided once first: all faces are quads then, whatever they were."""

import numpy as np

SHARP = 10.0            # Blender's crease 1.0: a sharp edge at every step
DEPTH = 5               # halvings of the knots towards an extraordinary point
CREASE_STEPS = 4        # partial creases are subdivided away in at most this many steps ...
CREASE_QUADS = 20_000   # ... and to at most this many quads
FLAT = 1e-7             # of the size of the mesh: quads this near to one plane are one flat face
LEFT_SHARP = 1.5        # sharpness left after them that still counts as a sharp edge
NODES = np.array([0, 1, 3, 4])   # of the 5 x 5 points on a tile, the 4 x 4 that define its polynomial
FACE_SPAN = 1 << 20     # packs (quad, row, column) and (vertex, vertex) into one number
CORNER_U, CORNER_V = np.array([0, 1, 1, 0]), np.array([0, 0, 1, 1])


def edge_key(a, b):
    return np.minimum(a, b) * (1 << 32) + np.maximum(a, b)


def summed(index, values, count):
    return np.stack([np.bincount(index, values[:, axis], count) for axis in range(3)], axis=1)


class Topology:
    """Faces of any size as flat arrays; a corner is one vertex of one face."""

    def __init__(self, corners, sizes):
        self.corners, self.sizes = corners, sizes
        self.first = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        self.face = np.repeat(np.arange(len(sizes)), sizes)
        self.place = np.arange(len(corners)) - self.first[self.face]
        start, size = self.first[self.face], sizes[self.face]
        self.next = start + (self.place + 1) % size
        self.previous = start + (self.place - 1) % size
        self.edge_keys, self.edge = np.unique(edge_key(corners, corners[self.next]), return_inverse=True)
        self.edges = np.stack([self.edge_keys >> 32, self.edge_keys & 0xffffffff], axis=1)
        self.edge_faces = np.bincount(self.edge)   # an edge is `edge` of the corner it starts from

    def whole_quads(self):
        """For each quad of the next step the number of the patch it belongs to: a quad stays whole, another face gives
        one patch at each of its corners."""
        return np.where(self.sizes[self.face] == 4, self.first[self.face], np.arange(len(self.corners)))

    @property
    def quads(self):
        return self.corners.reshape(-1, 4)


class Level:
    """A control mesh with the sharpness of its edges and vertices."""

    def __init__(self, points, topology, edge_sharp, vertex_sharp):
        self.points, self.topology = points, topology
        self.edge_sharp, self.vertex_sharp = edge_sharp, vertex_sharp

    def settle(self):
        """Make what is left of partial creases sharp or smooth."""
        for sharp in (self.edge_sharp, self.vertex_sharp):
            rest = sharp < SHARP
            sharp[rest] = np.where(sharp[rest] > LEFT_SHARP, SHARP, 0)

    def partial(self):
        return any(((sharp > 0) & (sharp < SHARP)).any() for sharp in (self.edge_sharp, self.vertex_sharp))

    def subdivided(self, known=None):
        """One Catmull-Clark step, creases as in OpenSubdiv. The four quads of face f come in the order of its corners,
        each turned so that a quad's children keep its directions. `known`: the result for other points, whose faces
        and creases are used again."""
        mesh, points, sharp, corner = self.topology, self.points, self.edge_sharp, self.vertex_sharp
        vertices, edges, faces = len(points), len(mesh.edges), len(mesh.sizes)
        centres = summed(mesh.face, points[mesh.corners], faces) / mesh.sizes[:, None]
        middles = points[mesh.edges].mean(axis=1)
        smooth = (points[mesh.edges].sum(axis=1) + summed(mesh.edge, centres[mesh.face], edges)) / 4
        weight = np.clip(sharp, 0, 1)[:, None]
        weight[mesh.edge_faces != 2] = 1
        edge_points = weight * middles + (1 - weight) * smooth

        ends, others = mesh.edges.ravel(), mesh.edges[:, ::-1].ravel()
        valence = np.maximum(np.bincount(ends, minlength=vertices), 1)[:, None]
        around = np.maximum(np.bincount(mesh.corners, minlength=vertices), 1)[:, None]
        ring = summed(ends, np.repeat(middles, 2, axis=0), vertices) / valence
        inner = summed(mesh.corners, centres[mesh.face], vertices) / around
        rounded = (inner + 2 * ring + (valence - 3) * points) / valence

        def ruled(sharpness):
            """(new vertex points, which rule each follows: 1 smooth, 2 crease, 3 corner)"""
            on = np.repeat(sharpness > 0, 2)
            count = np.bincount(ends, on, vertices)
            crease = (summed(ends[on], points[others[on]], vertices) + 6 * points) / 8
            moved = np.where((count == 2)[:, None], crease, np.where((count > 2)[:, None], points, rounded))
            return moved, np.clip(count, 1, 3)

        left = np.where(sharp >= SHARP, SHARP, np.maximum(sharp - 1, 0))
        moved, rule = ruled(sharp)
        if ((sharp > 0) & (sharp < SHARP)).any():
            # An edge whose crease wears off during this step counts for the part of it that it lasts.
            after, rule_after = ruled(left)
            fading = np.repeat((sharp > 0) & (left == 0), 2)
            share = (np.bincount(ends[fading], np.repeat(sharp, 2)[fading], vertices)
                     / np.maximum(np.bincount(ends[fading], minlength=vertices), 1))
            turned = rule != rule_after
            moved[turned] = share[turned, None] * moved[turned] + (1 - share[turned, None]) * after[turned]
        hold = np.clip(corner, 0, 1)[:, None]
        moved = hold * points + (1 - hold) * moved
        new = np.concatenate([moved, edge_points, centres])
        if known is not None:
            return Level(new, known.topology, known.edge_sharp, known.vertex_sharp)

        start = np.arange(len(mesh.corners))
        children = np.stack([mesh.corners, vertices + mesh.edge, vertices + edges + mesh.face,
                             vertices + mesh.edge[mesh.previous]], axis=1)
        children = children[start[:, None], (np.arange(4) - mesh.place[:, None]) % 4]
        topology = Topology(children.ravel(), np.full(len(children), 4))
        edge_sharp = np.zeros(len(topology.edges))
        halves = edge_key(mesh.edges.T.ravel(), vertices + np.tile(np.arange(edges), 2))
        edge_sharp[np.searchsorted(topology.edge_keys, halves)] = np.tile(left, 2)
        vertex_sharp = np.concatenate([np.where(corner >= SHARP, SHARP, np.maximum(corner - 1, 0)),
                                       np.zeros(edges + faces)])
        return Level(new, topology, edge_sharp, vertex_sharp)

    def limit(self):
        """Where every vertex ends up on the limit surface (no partial creases left)."""
        mesh, points, count = self.topology, self.points, len(self.points)
        ends, others = mesh.edges.ravel(), mesh.edges[:, ::-1].ravel()
        valence = np.bincount(ends, minlength=count)[:, None]
        opposite = points[np.roll(mesh.quads, -2, axis=1)].reshape(-1, 3)
        smooth = (valence ** 2 * points + 4 * summed(ends, points[others], count)
                  + summed(mesh.corners, opposite, count)) / (valence * (valence + 5))
        on = np.repeat(self.edge_sharp > 0, 2)
        creases = np.bincount(ends, on, count)
        crease = (summed(ends[on], points[others[on]], count) + 4 * points) / 6
        result = np.where((creases == 2)[:, None], crease, np.where((creases > 2)[:, None], points, smooth))
        held = self.vertex_sharp > 0
        result[held] = points[held]
        return result

    def part(self, faces):
        """Only these quads. The cut border counts as sharp: points within two quads of it are not to be used."""
        mesh = self.topology
        used, corners = np.unique(mesh.quads[faces].ravel(), return_inverse=True)
        topology = Topology(corners.ravel().astype(np.int64), np.full(np.count_nonzero(faces), 4))
        sharp = self.edge_sharp[np.searchsorted(mesh.edge_keys, edge_key(*used[topology.edges].T))]
        sharp[topology.edge_faces == 1] = SHARP
        return Level(self.points[used], topology, sharp, self.vertex_sharp[used])

    def sectors(self):
        """For each corner a number that the corners at its vertex share up to the next crease on each side."""
        mesh, count = self.topology, len(self.topology.corners)
        by_edge = np.argsort(mesh.edge, kind="stable")
        first = np.searchsorted(mesh.edge[by_edge], np.arange(len(mesh.edges)))
        smooth = np.flatnonzero((mesh.edge_faces == 2) & (self.edge_sharp <= 0))
        one, two = by_edge[first[smooth]], by_edge[first[smooth] + 1]
        a, b = np.concatenate([one, mesh.next[one]]), np.concatenate([mesh.next[two], two])
        sector = np.arange(count)
        while True:
            before = sector.copy()
            low = np.minimum(sector[a], sector[b])
            np.minimum.at(sector, a, low)
            np.minimum.at(sector, b, low)
            if (sector == before).all():
                return sector

    def regular_corners(self):
        """For each corner, whether the surface in its sector (between creases) is a plain B-spline at the vertex; and
        how many sharp edges meet at each vertex (3 for a held corner)."""
        mesh, sector = self.topology, self.sectors()
        count = len(sector)
        size = np.bincount(sector, minlength=count)[sector]
        creases = np.bincount(mesh.edges.ravel(), np.repeat(self.edge_sharp > 0, 2), len(self.points)).astype(int)
        creases[self.vertex_sharp > 0] = 3
        here = creases[mesh.corners]
        regular = ((here == 0) & (size == 4)) | ((here == 2) & (size == 2)) | ((here > 2) & (size == 1))
        return regular, creases


def lagrange(t):
    """Weights of the values at NODES for the cubic through them, at `t` (0..4)."""
    return np.stack([np.prod([(t - other) / (node - other) for other in NODES if other != node], axis=0)
                     for node in NODES.astype(float)], axis=-1)


def basis(knots, values):
    """Cubic B-spline basis over simple inner knots, a row per value."""
    flat = np.concatenate([[knots[0]] * 3, knots, [knots[-1]] * 3])
    count = len(knots) + 2
    rows = np.zeros((len(values), count))
    for row, t in enumerate(values):
        span = min(max(np.searchsorted(flat, t, "right") - 1, 3), count - 1)
        weights = [1.0]
        for degree in range(1, 4):
            left = [t - flat[span + 1 - j] for j in range(1, degree + 1)]
            right = [flat[span + j] - t for j in range(1, degree + 1)]
            saved, raised = 0.0, []
            for k in range(degree):
                part = weights[k] / (right[k] + left[degree - 1 - k])
                raised.append(saved + right[k] * part)
                saved = left[degree - 1 - k] * part
            weights = raised + [saved]
        rows[row, span - 3:span + 1] = weights
    return rows


class Limit:
    """The limit surface: evaluation at any parameter, and its patches."""

    def __init__(self, points, corners, sizes, edge_sharp, vertex_sharp, depth=DEPTH, join=False):
        self.depth, self.approximate, self.join = depth, False, join
        level = Level(points, Topology(corners, sizes), edge_sharp, vertex_sharp)
        self._check(level)
        steps, patch = 0, None   # the patch each quad belongs to: a control quad, or one corner of another face
        whole = level.topology.whole_quads()
        while level.partial():
            if steps == CREASE_STEPS or 4 * len(level.topology.sizes) > CREASE_QUADS:
                self.approximate = True
                level.settle()
                break
            level = level.subdivided()
            patch = whole if patch is None else np.repeat(patch, 4)
            steps += 1
        base = level.topology
        polygon = base.sizes != 4
        beside = np.zeros(len(level.points), bool)   # vertices of a face that is no quad
        beside[base.corners[polygon[base.face]]] = True
        self.parent = base.face   # quad of the working mesh -> face of the control mesh
        self.from_polygon = polygon[base.face]
        self.patch = whole if patch is None else np.repeat(patch, 4)
        self.mesh = level = level.subdivided()
        regular, self.creases = level.regular_corners()
        self.regular = regular.reshape(-1, 4)
        self.irregular = ~self.regular.all(axis=1)
        # Control faces whose surface is not one polynomial: the lines inside them stay knots.
        self.divided = np.bincount(base.face, beside[base.corners], len(base.sizes)) > 0
        np.logical_or.at(self.divided, self.parent, self.irregular)
        self._sample()

    @staticmethod
    def _check(level):
        """Refuse what has no such surface; make the border sharp."""
        mesh = level.topology
        if (mesh.edge_faces > 2).any():
            raise ValueError("The mesh has edges with more than two faces. Fix them before the conversion.")
        ways = np.bincount(mesh.edge, mesh.corners < mesh.corners[mesh.next], len(mesh.edges))
        if ((mesh.edge_faces == 2) & (ways != 1)).any():
            raise ValueError("Some faces of the mesh are turned inside out. Recalculate the normals (Shift+N in Edit Mode).")
        level.edge_sharp[mesh.edge_faces == 1] = SHARP

    def _sample(self):
        """Limit points on a 4 x 4 grid of every quad, and on finer and finer grids next to extraordinary points."""
        level, quads = self.mesh, len(self.regular)
        special = np.zeros(len(level.points), bool)
        special[level.topology.quads[~self.regular]] = True
        centre = special[level.topology.quads]
        close = np.zeros(len(level.points), bool)
        close[level.topology.quads[self.irregular | centre.any(axis=1)]] = True
        close = close[level.topology.quads].any(axis=1)
        quad, row, column = np.arange(quads), np.zeros(quads, np.int64), np.zeros(quads, np.int64)
        self.samples = {}
        for step in range(1, self.depth + 3):
            level = level.subdivided()
            quad = np.repeat(quad, 4)
            row = (2 * np.repeat(row, 4).reshape(-1, 4) + CORNER_U).ravel()
            column = (2 * np.repeat(column, 4).reshape(-1, 4) + CORNER_V).ravel()
            if step >= 2:
                key = ((quad[:, None] * FACE_SPAN + row[:, None] + CORNER_U) * FACE_SPAN + column[:, None] + CORNER_V)
                key, index = np.unique(key.ravel(), return_index=True)
                self.samples[step] = key, level.limit()[level.topology.corners[index]]
            if step == self.depth + 2:
                break
            if step == 2:
                keep = close[quad]
            elif step > 2:
                side, keep = 2 ** step, np.zeros(len(quad), bool)
                for corner in range(4):
                    across = row if CORNER_U[corner] == 0 else side - 1 - row
                    along = column if CORNER_V[corner] == 0 else side - 1 - column
                    keep |= centre[quad, corner] & (across < 6) & (along < 6)
            else:
                continue
            if not keep.any():
                break
            if not keep.all():
                level = level.part(keep)
                quad, row, column = quad[keep], row[keep], column[keep]

    def _sampled(self, step, quad, row, column):
        keys, points = self.samples[step]
        return points[np.searchsorted(keys, (quad * FACE_SPAN + row) * FACE_SPAN + column)]

    def evaluate(self, quad, u, v):
        """Points at (u, v), 0..1 on each quad; not inside the last cell at an extraordinary corner."""
        result = np.zeros((len(quad), 3))

        def tile(chosen, step, row, column, a, b, back_u=None, back_v=None):
            if not len(chosen):
                return
            side = 2 ** step
            across, along = lagrange(a), lagrange(b)
            for i, first in enumerate(NODES):
                for j, second in enumerate(NODES):
                    x, y = row + first, column + second
                    if back_u is not None:
                        x, y = np.where(back_u, side - x, x), np.where(back_v, side - y, y)
                    result[chosen] += (across[:, i] * along[:, j])[:, None] * self._sampled(step, quad[chosen], x, y)

        irregular = self.irregular[quad]
        plain = np.flatnonzero(~irregular)
        tile(plain, 2, 0, 0, u[plain] * 4, v[plain] * 4)
        # Measured from the nearest corner.
        back_u, back_v = u > 0.5, v > 0.5
        x, y = np.where(back_u, 1 - u, u), np.where(back_v, 1 - v, v)
        corner = np.where(back_u, np.where(back_v, 2, 1), np.where(back_v, 3, 0))
        regular = self.regular[quad, corner]
        quarter = np.flatnonzero(irregular & regular)
        tile(quarter, 3, 0, 0, x[quarter] * 8, y[quarter] * 8, back_u[quarter], back_v[quarter])
        far = np.maximum(x, y)
        near = irregular & ~regular
        rings = np.maximum(np.ceil(-np.log2(np.where(far > 0, far, 1)) - 1e-9).astype(int), 2)
        for ring in np.unique(rings[near & (far > 0)]):
            chosen = np.flatnonzero(near & (far > 0) & (rings == ring))
            size = 2.0 ** -ring
            row = (x[chosen] >= size * (1 - 1e-12)).astype(np.int64) * 4
            column = (y[chosen] >= size * (1 - 1e-12)).astype(np.int64) * 4
            tile(chosen, ring + 2, row, column, x[chosen] / size * 4 - row, y[chosen] / size * 4 - column,
                 back_u[chosen], back_v[chosen])
        ends = np.flatnonzero(near & (far <= 0))
        if len(ends):
            step = max(self.samples)
            result[ends] = self._sampled(step, quad[ends], np.where(back_u[ends], 2 ** step, 0),
                                         np.where(back_v[ends], 2 ** step, 0))
        return result

    def _one_plane(self, one, two):
        """Whether these quads lie flat in one plane: lines across a flat face only stand in the way of a fillet."""
        points = self.samples[2][1].reshape(len(self.regular), -1, 3)
        size = np.ptp(self.mesh.points, axis=0).max() * FLAT
        middle = points[:, 12]
        normal = np.cross(points[:, -1] - points[:, 0], points[:, 4] - points[:, 20])
        normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-300)[:, None]
        flat = np.abs(np.einsum("qpk,qk->qp", points - middle[:, None], normal)).max(axis=1) < size
        apart = np.abs(np.einsum("qpk,qk->qp", points[two] - middle[one][:, None], normal[one])).max(axis=1)
        return flat[one] & flat[two] & (apart < size)

    def _rectangles(self):
        """Grids of (quad, turn): quads that make one smooth B-spline sheet. A cell's side d is side (d + turn) of its
        quad."""
        mesh, corners = self.mesh.topology, len(self.mesh.topology.corners)
        by_edge = np.argsort(mesh.edge, kind="stable")
        first = np.searchsorted(mesh.edge[by_edge], np.arange(len(mesh.edges)))
        shared = np.flatnonzero(mesh.edge_faces == 2)
        twin = np.full(corners, -1)
        one, two = by_edge[first[shared]], by_edge[first[shared] + 1]
        twin[one], twin[two] = two, one
        face, across = np.arange(corners) // 4, np.maximum(twin, 0) // 4
        polygon = self.from_polygon[face] | self.from_polygon[across]
        inside = (twin >= 0) & (self.parent[face] == self.parent[across]) & ~polygon   # a middle line of a control quad
        regular = self.regular.ravel()
        crossable = ((twin >= 0) & (self.mesh.edge_sharp[mesh.edge] <= 0) & regular & regular[mesh.next] & ~polygon)
        if not self.join:
            crossable &= (self.patch[face] == self.patch[across]) | self._one_plane(face, across)
        self.knot_line = ~inside | self.divided[self.parent[face]]
        twin, inside, crossable = twin.tolist(), inside.tolist(), crossable.tolist()

        def side(cell, direction):
            return 4 * cell[0] + (direction + cell[1]) % 4

        def beyond(cell, direction):
            other = twin[side(cell, direction)]
            return other // 4, (other % 4 - direction - 2) % 4

        def border(grid, direction):
            return (grid[0] if direction == 0 else [row[-1] for row in grid] if direction == 1 else
                    grid[-1] if direction == 2 else [row[0] for row in grid])

        used, result = set(), []

        def grown(grid, direction):
            """Add the next row of quads on this side; False when it is not there or not smooth."""
            cells = border(grid, direction)
            if not all(crossable[side(cell, direction)] for cell in cells):
                return False
            row = [beyond(cell, direction) for cell in cells]
            quads = {quad for quad, _ in row}
            along = 2 if direction in (1, 3) else 1
            if (len(quads) < len(row) or quads & used
                    or not all(crossable[side(cell, along)] for cell in row[:-1])):
                return False
            used.update(quads)
            if direction == 0:
                grid.insert(0, row)
            elif direction == 2:
                grid.append(row)
            else:
                for line, cell in zip(grid, row):
                    line.insert(len(line) if direction == 1 else 0, cell)
            return True

        def halved(grid):
            """A sheet that closes on itself (a tube) in two halves: a face must not meet itself."""
            for direction, count in ((2, len(grid)), (1, len(grid[0]))):
                own = {quad for quad, _ in border(grid, (direction + 2) % 4)}
                if count < 2 or not any(twin[side(cell, direction)] >= 0 and beyond(cell, direction)[0] in own
                                        for cell in border(grid, direction)):
                    continue
                cut = count // 4 * 2 or 1
                parts = ((grid[:cut], grid[cut:]) if direction == 2 else
                         ([row[:cut] for row in grid], [row[cut:] for row in grid]))
                return [piece for part in parts for piece in halved(part)]
            return [grid]

        for quad in range(len(self.regular)):
            if quad in used:
                continue
            used.add(quad)
            grid = [[(quad, 0)]]
            open_sides = [] if self.from_polygon[quad] else [1, 3, 2, 0]
            while open_sides:
                for direction in tuple(open_sides):
                    while grown(grid, direction):
                        # Never stop on the middle line of a control quad.
                        if not inside[side(border(grid, direction)[0], direction)]:
                            break
                    else:
                        open_sides.remove(direction)
            result.extend(halved(grid))
        return result

    def _layout(self, grid):
        """Knots of a rectangle, its sample parameters, and where those samples are (quad, u, v)."""
        quads = np.array([[quad for quad, _ in row] for row in grid])
        turns = np.array([[turn for _, turn in row] for row in grid])
        rows, columns = quads.shape

        def odd(row, column, corner):
            return not self.regular[quads[row, column], (corner + turns[row, column]) % 4]

        corners = [odd(0, 0, 0), odd(0, -1, 1), odd(-1, -1, 2), odd(-1, 0, 3)]

        def knots(count, low, high, needed):
            lines = {0.0, float(count)} | {float(line) for line in range(1, count) if needed(line)}
            if low:
                lines |= {2.0 ** -step for step in range(1, self.depth + 1)} | ({1.0} if count > 1 else set())
            if high:
                lines |= {count - 2.0 ** -step for step in range(1, self.depth + 1)} | (
                    {count - 1.0} if count > 1 else set())
            return np.array(sorted(lines))

        def samples(lines, low, high):
            # Two more than the knots: one near each end, outside the cells at extraordinary points.
            first, last = int(low), len(lines) - 2 - int(high)
            return np.sort(np.concatenate([lines, [lines[first] + (lines[first + 1] - lines[first]) / 3,
                                                   lines[last] + (lines[last + 1] - lines[last]) * 2 / 3]]))

        ends_u = corners[0] or corners[3], corners[1] or corners[2]
        ends_v = corners[0] or corners[1], corners[2] or corners[3]
        knots_u = knots(columns, *ends_u, lambda line: self.knot_line[
            4 * quads[:, line - 1] + (1 + turns[:, line - 1]) % 4].any())
        knots_v = knots(rows, *ends_v, lambda line: self.knot_line[
            4 * quads[line - 1] + (2 + turns[line - 1]) % 4].any())
        samples_u, samples_v = samples(knots_u, *ends_u), samples(knots_v, *ends_v)
        u, v = (values.ravel() for values in np.meshgrid(samples_u, samples_v, indexing="ij"))
        column, row = np.minimum(u.astype(int), columns - 1), np.minimum(v.astype(int), rows - 1)
        a, b, turn = u - column, v - row, turns[row, column]
        return knots_u, knots_v, samples_u, samples_v, quads[row, column], (
            np.choose(turn, [a, 1 - b, 1 - a, b])), np.choose(turn, [b, a, 1 - b, 1 - a])

    def patches(self):
        """Connected parts of the surface, each a list of (knots u, knots v, poles)."""
        grids = self._rectangles()
        layouts = [self._layout(grid) for grid in grids]
        points = self.evaluate(*(np.concatenate([layout[index] for layout in layouts]) for index in (4, 5, 6)))
        inverses, sheets, start = {}, [], 0

        def solved(knots, samples):
            key = knots.tobytes(), samples.tobytes()
            if key not in inverses:
                inverses[key] = np.linalg.inv(basis(knots, samples))
            return inverses[key]

        for knots_u, knots_v, samples_u, samples_v, quads, _, _ in layouts:
            values = points[start:start + len(quads)].reshape(len(samples_u), len(samples_v), 3)
            start += len(quads)
            poles = np.einsum("ia,jb,abk->ijk", solved(knots_u, samples_u), solved(knots_v, samples_v), values)
            sheets.append((knots_u, knots_v, poles))
        self._settle_corners(grids, sheets)

        label, quads = np.arange(len(self.mesh.points)), self.mesh.topology.quads
        while True:
            before = label.copy()
            np.minimum.at(label, quads.ravel(), np.repeat(label[quads].min(axis=1), 4))
            label = label[label]
            if (before == label).all():
                break
        parts = {}
        for grid, sheet in zip(grids, sheets):
            parts.setdefault(int(label[quads[grid[0][0][0], 0]]), []).append(sheet)
        return list(parts.values())

    def _settle_corners(self, grids, sheets):
        """Tangent directions of the last cells at extraordinary points, the only place where a patch is not the limit
        surface. Faces round a smooth point get one tangent plane. Where a face turns straight past the point (two
        faces, or one beside a crease), its two sides leave it in opposite directions: a hair less or more would
        flip its normal there."""
        mesh, quads = self.mesh.topology, self.mesh.topology.quads
        valence = np.bincount(mesh.edges.ravel())
        faces = np.bincount(mesh.corners)
        found = {}
        for grid, (_, _, poles) in zip(grids, sheets):
            for corner, (cell, a, b) in enumerate(((grid[0][0], 1, 1), (grid[0][-1], -1, 1),
                                                   (grid[-1][-1], -1, -1), (grid[-1][0], 1, -1))):
                place = (corner + cell[1]) % 4
                if self.regular[cell[0], place]:
                    continue
                view, start = poles[::a, ::b], 4 * cell[0] + place
                along_next = corner in (0, 2)   # the quad's own next side leaves along the patch's u here
                one, two = mesh.edge[start], mesh.edge[mesh.previous[start]]
                if not along_next:
                    one, two = two, one
                found.setdefault(int(quads[cell[0], place]), []).append((view, a * b, int(one), int(two)))
        for vertex, views in found.items():
            if self.mesh.vertex_sharp[vertex] > 0 or self.creases[vertex] not in (0, 2):
                continue
            centre = views[0][0][0, 0].copy()
            rays = {}
            doubled = self.creases[vertex] == 0 and valence[vertex] == 2
            for view, _, one, two in views:
                # Round a vertex of two faces the surface closes in too fast for the knots, and the first poles
                # come out folded back: the second ones still lie in order.
                rays[one], rays[two] = (((view[2, 0] - centre) / 3, (view[0, 2] - centre) / 3) if doubled else
                                        (view[1, 0] - centre, view[0, 1] - centre))
                if doubled:
                    view[1, 1] = centre + (view[2, 2] - centre) / 3
            straight = (list(rays) if doubled else
                        [edge for edge in rays if self.mesh.edge_sharp[edge] > 0] if self.creases[vertex] == 2 else [])
            line = None
            if len(straight) == 2:
                line = rays[straight[0]] - rays[straight[1]]
                line /= max(np.linalg.norm(line), 1e-300)
                for edge in straight:
                    rays[edge] = line * (rays[edge] @ line)
                for view, _, one, two in views:
                    view[1, 0], view[0, 1] = centre + rays[one], centre + rays[two]
            if self.creases[vertex] or not 2 <= faces[vertex] <= 6:
                continue   # beyond six faces a flat last cell shades worse than the plain one
            if line is not None:
                inner = [view[1, 1] - centre for view, _, _, _ in views]
                normal = np.cross(line, inner[0] - inner[-1])
            else:
                normal = np.zeros(3)
                for view, sign, _, _ in views:
                    turn = np.cross(view[1, 0] - centre, view[0, 1] - centre) * sign
                    normal += turn / max(np.linalg.norm(turn), 1e-300)
            length = np.linalg.norm(normal)
            if length < 1e-9 * (1 if line is None else np.linalg.norm(inner[0] - inner[-1])):
                continue
            normal /= length
            for view, _, _, _ in views:
                view[:2, :2] -= ((view[:2, :2] - centre) @ normal)[..., None] * normal


class Drawn:
    """The limit surface as a fine mesh, computed again for moved points in milliseconds: what is seen during a drag."""

    def __init__(self, points, corners, sizes, edge_sharp, vertex_sharp, quads):
        level = Level(points, Topology(corners, sizes), edge_sharp, vertex_sharp)
        Limit._check(level)
        self.levels, patch = [level], None
        while patch is None or level.partial() or 4 * len(level.topology.sizes) <= quads:
            if patch is not None and level.partial() and (len(self.levels) > CREASE_STEPS
                                                          or 4 * len(level.topology.sizes) > max(quads, CREASE_QUADS)):
                level.settle()
                continue
            patch = level.topology.whole_quads() if patch is None else np.repeat(patch, 4)
            level = level.subdivided()
            self.levels.append(level)
        mesh = level.topology
        _, first, slots = np.unique(level.sectors(), return_index=True, return_inverse=True)
        self.sources = mesh.corners[first]   # a vertex on a crease is there once for each side
        self.slots = slots.ravel()
        one, two, three, four = self.slots.reshape(-1, 4).T
        self.triangles = np.concatenate([np.stack([one, two, three], axis=1), np.stack([one, three, four], axis=1)])
        low, high = np.full(len(mesh.edges), len(patch)), np.full(len(mesh.edges), -1)
        np.minimum.at(low, mesh.edge, np.repeat(patch, 4))
        np.maximum.at(high, mesh.edge, np.repeat(patch, 4))
        self.lines = mesh.edges[(low != high) | (level.edge_sharp > 0)].ravel()
        self.closed = bool((self.levels[0].topology.edge_faces == 2).all())

    def surface(self, points):
        """(positions, normals, points of the lines between the patches, two for each piece)."""
        level = self.levels[0] = Level(points, self.levels[0].topology, self.levels[0].edge_sharp,
                                       self.levels[0].vertex_sharp)
        with np.errstate(divide="ignore", invalid="ignore"):   # loose vertices of the mesh
            for index in range(1, len(self.levels)):
                level = self.levels[index] = level.subdivided(self.levels[index])
            limit = level.limit()
        one, two, three, four = limit[level.topology.quads].transpose(1, 0, 2)
        facing = np.cross(three - one, four - two)
        normals = summed(self.slots, np.repeat(facing, 4, axis=0), len(self.sources))
        normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-300)[:, None]
        return limit[self.sources], normals, limit[self.lines]

    def places(self):
        """Limit points of the mesh's vertices, of the middles of its edges and of its faces, in this order."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.levels[1].limit()


def convert(points, faces, edge_sharp=None, vertex_sharp=None, corners=(), join=False):
    """Patches of the limit surface of a control mesh: (connected parts, whether partial creases were approximated).

    `faces`: vertex numbers per face; `edge_sharp`: {(a, b): 0..10}; `vertex_sharp`: {vertex: 0..10}; `corners`:
    vertices that stay sharp corners; `join`: as few patches as there can be instead of one for each quad."""
    used, corner_list = np.unique(np.concatenate([np.asarray(face, np.int64) for face in faces]), return_inverse=True)
    corner_list = corner_list.ravel().astype(np.int64)
    sizes = np.array([len(face) for face in faces])
    keys = np.unique(edge_key(corner_list, corner_list[Topology(corner_list, sizes).next]))
    sharp, held = np.zeros(len(keys)), np.zeros(len(used))
    number = {int(vertex): index for index, vertex in enumerate(used)}
    for (a, b), value in (edge_sharp or {}).items():
        if a in number and b in number:
            key = edge_key(np.int64(number[a]), np.int64(number[b]))
            index = np.searchsorted(keys, key)
            if index < len(keys) and keys[index] == key:
                sharp[index] = min(value, SHARP)
    for vertex, value in (vertex_sharp or {}).items():
        if vertex in number:
            held[number[vertex]] = min(value, SHARP)
    for vertex in corners:
        held[number[vertex]] = SHARP
    surface = Limit(np.asarray(points, float)[used], corner_list, sizes, sharp, held, join=join)
    return surface.patches(), surface.approximate
