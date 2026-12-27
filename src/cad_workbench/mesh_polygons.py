# SPDX-License-Identifier: GPL-3.0-or-later
"""Turn the triangles of a CAD body into the faces of its mesh copy: triangles, quads or n-gons, no wider than asked.

Loaded by engine.py for Create Mesh Copy; plain Python, no Blender and no Open CASCADE. A vertex belongs to every CAD
face it lies on, and faces of the copy never cross a border between two CAD faces, so the copy stays watertight.
"""

from math import acos, cos, dist, pi, radians, sqrt


SLIT_WIDTH = 1.02            # a gap is a slit while its two short sides together are hardly longer than its long one
QUAD_CORNER = radians(75)    # a quad's corners may be this far from a right angle
FLAT = cos(radians(0.5))
MOST_PIECES = 1024           # one edge is cut into at most this many
MOST_FACES = 1_500_000


def subtract(a, b):
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def cross(a, b):
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def unit(a):
    length = sqrt(dot(a, a))
    return (a[0] / length, a[1] / length, a[2] / length) if length else (0.0, 0.0, 0.0)


def key(a, b):
    return (a, b) if a < b else (b, a)


def sides(loop):
    return zip(loop, (*loop[1:], loop[0]))


def close_gaps(vertices, triangles, faces):
    """Fill the slits one narrow triangle wide that the triangulation can leave between two CAD faces, where one of
    them has a point the other lacks. Returns the triangles to add and their CAD faces."""
    owner = {pair: face for triangle, face in zip(triangles, faces) for pair in sides(triangle)}
    following = {}
    for a, b in owner:
        if (b, a) not in owner:
            following.setdefault(a, []).append(b)
    added, owners = [], []
    for a, ends in following.items():
        for b in ends:
            for c in following.get(b, ()):
                # Each slit once, from its longest side.
                if a not in following.get(c, ()):
                    continue
                longest, *others = (dist(vertices[p], vertices[q]) for p, q in ((a, b), (b, c), (c, a)))
                if longest > max(others) and sum(others) < longest * SLIT_WIDTH:
                    added.append((b, a, c))
                    owners.append(owner[a, b])
    return added, owners


class Copy:
    """The faces of the copy while they are merged and cut. Each is (loop of vertices, CAD face, its triangles)."""

    def __init__(self, vertices, triangles, faces, flat_faces):
        self.vertices, self.flat_faces = vertices, flat_faces
        self.items = {number: (tuple(triangle), face, (tuple(triangle),))
                      for number, (triangle, face) in enumerate(zip(triangles, faces))}
        self.next = len(self.items)
        self.owner = {}
        for number, (loop, _, _) in self.items.items():
            for pair in sides(loop):
                self.owner[pair] = number

    def normal(self, loop):
        origin = self.vertices[loop[0]]
        total = [0.0, 0.0, 0.0]
        spokes = [subtract(self.vertices[index], origin) for index in loop[1:]]
        for a, b in zip(spokes, spokes[1:]):
            for axis, value in enumerate(cross(a, b)):
                total[axis] += value
        return unit(total)

    def inner_edges(self, wanted=lambda face: True):
        """The edges between two faces of the copy on the same CAD face."""
        for (a, b), number in list(self.owner.items()):
            other = self.owner.get((b, a))
            if a < b and other is not None and other != number:
                face = self.items[number][1]
                if face == self.items[other][1] and wanted(face):
                    yield a, b, number, other

    def joined(self, first, second, a, b):
        """The loop round both faces without their common edge a-b, or None when it would touch itself (round a hole)."""
        one, two = self.items[first][0], self.items[second][0]
        start, other = one.index(b), two.index(a)
        loop = [*one[start:], *one[:start], *(*two[other:], *two[:other])[1:-1]]
        # More edges in common leave a dead end: there and back again.
        changed = True
        while changed and len(loop) > 2:
            changed = False
            for index in range(len(loop)):
                if loop[index - 1] == loop[(index + 1) % len(loop)]:
                    for place in sorted({index, (index + 1) % len(loop)}, reverse=True):
                        del loop[place]
                    changed = True
                    break
        return tuple(loop) if len(loop) > 2 and len(set(loop)) == len(loop) else None

    def merge(self, first, second, loop):
        one, two = self.items.pop(first), self.items.pop(second)
        for old in (one, two):
            for pair in sides(old[0]):
                self.owner.pop(pair, None)
        for pair in sides(loop):
            self.owner[pair] = self.next
        self.items[self.next] = loop, one[1], one[2] + two[2]
        self.next += 1

    def corner_error(self, loop):
        """How far the loop's worst corner is from a right angle."""
        worst = 0.0
        points = [self.vertices[index] for index in loop]
        for index, point in enumerate(points):
            back = unit(subtract(points[index - 1], point))
            on = unit(subtract(points[(index + 1) % len(points)], point))
            worst = max(worst, abs(acos(max(-1.0, min(1.0, dot(back, on)))) - pi / 2))
        return worst

    def convex(self, loop, normal, slack=2e-3):
        points = [self.vertices[index] for index in loop]
        for index, point in enumerate(points):
            back, on = subtract(point, points[index - 1]), subtract(points[(index + 1) % len(points)], point)
            if dot(cross(back, on), normal) < -slack * sqrt(dot(back, back) * dot(on, on)):
                return False
        return True

    def pair(self, bend):
        """Join pairs of triangles into quads, the best shaped first; `bend`: cosine of the largest fold in one."""
        found = []
        for a, b, first, second in self.inner_edges():
            one, two = self.items[first][0], self.items[second][0]
            if len(one) != 3 or len(two) != 3:
                continue
            normal = self.normal(one)
            if dot(normal, self.normal(two)) < bend:
                continue
            loop = self.joined(first, second, a, b)
            if loop is None or len(loop) != 4:
                continue
            error = self.corner_error(loop)
            if error <= QUAD_CORNER and self.convex(loop, normal):
                found.append((round(error, 6), a, b, first, second, loop))
        for *_, first, second, loop in sorted(found):
            if first in self.items and second in self.items:
                self.merge(first, second, loop)

    def dissolve(self, wanted, bend, convex):
        """Take out the inner edges of the `wanted` CAD faces, the longest first, while the faces stay simple loops.
        A flat face without holes becomes one n-gon; round each hole the two shortest cuts stay."""
        normals = {}
        edges = sorted(((dist(self.vertices[a], self.vertices[b]), a, b)
                        for a, b, _, _ in self.inner_edges(wanted)), reverse=True)
        again = True
        while again:   # a cut kept at first can become removable once its neighbours are gone
            again = False
            kept = []
            for length, a, b in edges:
                first, second = self.owner.get((a, b)), self.owner.get((b, a))
                if first is None or second is None or first == second:
                    continue
                for number in (first, second):
                    if number not in normals:
                        normals[number] = self.normal(self.items[number][0])
                loop = None
                if dot(normals[first], normals[second]) >= bend:
                    loop = self.joined(first, second, a, b)
                if loop is None or (convex and not self.convex(loop, normals[first])):
                    kept.append((length, a, b))
                    continue
                larger = first if len(self.items[first][0]) >= len(self.items[second][0]) else second
                normals[self.next] = normals[larger]
                self.merge(first, second, loop)
                again = True
            edges = kept if len(kept) < len(edges) else []


class Cutter:
    """Cuts the faces of a copy whose edges are longer than `width` (all edges) or `length` (borders of CAD faces).

    An edge is cut into 2, 4, 8... equal pieces, the same for both faces beside it; opposite sides of a quad get the
    same number, so a quad becomes a regular grid. `on_edge(a, b, share)` and `on_face(face, point)` put a new point on
    the exact curve or surface."""

    def __init__(self, copy, width, length, on_edge, on_face):
        self.copy, self.width, self.length = copy, width, length
        self.on_edge, self.on_face = on_edge, on_face
        self.points = {}   # edge: the points inside it, from its lower vertex to the higher one
        faces = {}
        for (a, b), number in copy.owner.items():
            faces.setdefault(key(a, b), set()).add(copy.items[number][1])
        self.faces = faces
        self.borders = {pair for pair, around in faces.items() if len(around) > 1 or on_edge(*pair, 0.5) is not None}

    def pieces(self, a, b):
        limit = self.width or 0
        if self.length and key(a, b) in self.borders:
            limit = min(limit, self.length) if limit else self.length
        if not limit:
            return 1
        wanted, count = dist(self.copy.vertices[a], self.copy.vertices[b]) / limit * 0.999, 1
        while count < wanted:
            count *= 2
        if count > MOST_PIECES:
            raise ValueError("The largest width is too small for this body. Raise Max Width or Edge Max Length.")
        return count

    def add(self, point):
        self.copy.vertices.append(tuple(point))
        if len(self.copy.vertices) > MOST_FACES:
            raise ValueError("The mesh would be too dense. Raise Max Width or Edge Max Length.")
        return len(self.copy.vertices) - 1

    def cut(self, a, b, count, face=None):
        """Make the points inside edge a-b."""
        a, b = key(a, b)
        start, end = self.copy.vertices[a], self.copy.vertices[b]
        made = []
        for step in range(1, count):
            share = step / count
            point = self.on_edge(a, b, share) if (a, b) in self.borders else None
            if point is None:
                point = tuple(p + (q - p) * share for p, q in zip(start, end))
                if (a, b) not in self.borders:
                    point = self.on_face(face, point)
            made.append(self.add(point))
        self.points[a, b] = made
        return made

    def inside(self, a, b):
        found = self.points.get(key(a, b), ())
        return list(found) if a < b else list(reversed(found))

    def run(self):
        copy = self.copy
        parent = {}

        def root(pair):
            while (up := parent.setdefault(pair, pair)) != pair:
                parent[pair] = parent[up]
                pair = parent[pair]
            return pair

        for loop, _, _ in copy.items.values():
            if len(loop) == 4:
                a, b, c, d = loop
                for one, two in ((key(a, b), key(d, c)), (key(b, c), key(a, d))):
                    parent[root(one)] = root(two)
        counts = {}
        for pair in self.faces:
            group = root(pair)
            counts[group] = max(counts.get(group, 1), self.pieces(*pair))
        for pair, around in self.faces.items():
            if (count := counts[root(pair)]) > 1:
                self.cut(*pair, count, next(iter(around)))
        loose, done = [], []
        for loop, face, triangles in copy.items.values():
            if not any(key(*pair) in self.points for pair in sides(loop)):
                done.append((loop, face, triangles))
            elif len(loop) == 4:
                done.extend((quad, face, None) for quad in self.grid(loop, face))
            elif len(loop) == 3:
                loose.extend((triangle, face) for triangle in self.split(loop, face, True))
            else:
                outline = tuple(index for a, b in sides(loop) for index in (a, *self.inside(a, b)))
                done.append((outline, face, tuple(piece for triangle in triangles
                                                 for piece in self.split(triangle, face, False))))
        return done, loose

    def grid(self, loop, face):
        a, b, c, d = loop
        low, high = [a, *self.inside(a, b), b], [d, *self.inside(d, c), c]
        left, right = [a, *self.inside(a, d), d], [b, *self.inside(b, c), c]
        at = self.copy.vertices
        columns, rows = len(low) - 1, len(left) - 1
        lines = [low]
        for row in range(1, rows):
            v = row / rows
            line = [left[row]]
            for column in range(1, columns):
                u = column / columns
                line.append(self.add(self.on_face(face, tuple(
                    (1 - v) * at[low[column]][axis] + v * at[high[column]][axis]
                    + (1 - u) * at[left[row]][axis] + u * at[right[row]][axis]
                    - (1 - u) * (1 - v) * at[a][axis] - u * (1 - v) * at[b][axis]
                    - u * v * at[c][axis] - (1 - u) * v * at[d][axis] for axis in range(3)))))
            line.append(right[row])
            lines.append(line)
        lines.append(high)
        return [(one[i], one[i + 1], two[i + 1], two[i]) for one, two in zip(lines, lines[1:]) for i in range(columns)]

    def split(self, triangle, face, inner):
        """The pieces of a triangle whose edges are cut; `inner`: the new edges inside it are cut by the width too."""
        found, waiting = [], [tuple(triangle)]
        while waiting:
            loop = waiting.pop()
            middles = []
            for a, b in sides(loop):
                inside = self.inside(a, b)
                middle = inside[len(inside) // 2] if inside else None
                if middle is not None:
                    half = len(inside) // 2
                    for (p, q), part in (((a, middle), inside[:half]), ((middle, b), inside[half + 1:])):
                        if part:
                            self.points[key(p, q)] = part if p < q else part[::-1]
                middles.append(middle)
            count = 3 - middles.count(None)
            if not count:
                found.append(loop)
                continue
            # Turned so that the first side is cut and, of two cuts, the second side has the other one.
            while middles[0] is None or (count == 2 and middles[1] is None):
                middles, loop = middles[1:] + middles[:1], loop[1:] + loop[:1]
            a, b, c = loop
            m, n, o = middles
            if count == 1:
                pieces, fresh = ((a, m, c), (m, b, c)), ((m, c),)
            elif count == 2:
                at = self.copy.vertices
                if dist(at[a], at[n]) <= dist(at[m], at[c]):
                    pieces, fresh = ((m, b, n), (a, m, n), (a, n, c)), ((m, n), (a, n))
                else:
                    pieces, fresh = ((m, b, n), (a, m, c), (m, n, c)), ((m, n), (m, c))
            else:
                pieces, fresh = ((a, m, o), (m, b, n), (o, n, c), (m, n, o)), ((m, n), (n, o), (o, m))
            if inner and self.width:
                for pair in fresh:
                    if (pieces_wanted := self.pieces(*pair)) > 1:
                        self.cut(*pair, pieces_wanted, face)
            waiting.extend(pieces)
        return found


def fan(vertices, loop):
    if len(loop) == 4:
        a, b, c, d = loop
        if dist(vertices[b], vertices[d]) < dist(vertices[a], vertices[c]):
            return (a, b, d), (b, c, d)
    return tuple((loop[0], loop[index], loop[index + 1]) for index in range(1, len(loop) - 1))


def build(vertices, triangles, faces, flat_faces, *, topology, convex, angle, width, length, on_edge, on_face):
    """The faces of the copy as (loops, CAD face of each, triangles of each). New vertices are added to `vertices`."""
    copy = Copy(vertices, triangles, faces, flat_faces)
    bend = cos(min(max(angle * 1.5, radians(10)), radians(80)))
    if topology == "NGONS":
        copy.dissolve(lambda face: face in flat_faces, FLAT, convex)
    if topology != "TRIS" or width or length:
        copy.pair(bend)
    if topology == "NGONS":
        # The slivers between two nearly equal lines of a cylinder or a blend join the strip beside them.
        copy.dissolve(lambda face: face not in flat_faces, cos(angle * 0.3), True)
    items = [*copy.items.values()]
    if width or length:
        items, loose = Cutter(copy, width, length, on_edge, on_face).run()
        if loose:
            rest = Copy(vertices, [triangle for triangle, _ in loose], [face for _, face in loose], flat_faces)
            if topology != "TRIS":
                rest.pair(bend)
            items.extend(rest.items.values())
    if topology == "TRIS":
        items = [(piece, face, (piece,)) for loop, face, pieces in items for piece in pieces or fan(vertices, loop)]
    return [(loop, face, pieces or fan(vertices, loop)) for loop, face, pieces in items]
