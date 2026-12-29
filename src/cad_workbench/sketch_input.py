# SPDX-License-Identifier: GPL-3.0-or-later
"""Typed lengths/angles and direction hints while drawing sketch curves.

Values are in sketch-plane millimetres (the drawing tool's local coordinates); angles are degrees from the
sketch's X axis, counter-clockwise. "Corner" is an angle between two segments (180 is straight on), or between the
first segment and the X axis where there is no sketch plane to turn in.
"""

import ast
from dataclasses import dataclass
from math import asin, atan2, cos, degrees, isfinite, pi, radians, sin, sqrt
import operator

from mathutils import Vector
import numpy as np


TYPE_CHARACTERS = {
    **{name: str(digit) for digit, name in enumerate(
        ("ZERO", "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE"))},
    "PERIOD": ".", "COMMA": ".", "MINUS": "-", "SLASH": "/",
}
NUMPAD_CHARACTERS = {
    **{f"NUMPAD_{digit}": str(digit) for digit in range(10)},
    "NUMPAD_PERIOD": ".", "NUMPAD_MINUS": "-", "NUMPAD_PLUS": "+", "NUMPAD_ASTERIX": "*", "NUMPAD_SLASH": "/",
}
TEXT_CHARACTERS = set("0123456789.,+-*/()")
OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}
ANGLE_STEP = 15.0          # degrees, while Shift is held
HINT_PIXELS = 8            # how close the cursor must pass a hint line
HINT_MIN_PIXELS = 18       # no hints right next to the last point
UNITS = {"Angle": "°", "Corner": "°"}
LABELS = {"Corner": "Angle"}


def evaluate(text):
    """A typed value: a number or simple arithmetic (25+5, 100/3, 2*(3+4)). None when incomplete."""
    text = text.replace(",", ".").strip()
    if not text:
        return None

    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](walk(node.operand))
        raise ValueError(text)

    try:
        value = walk(ast.parse(text, mode="eval"))
    except (SyntaxError, ValueError, ZeroDivisionError, TypeError):
        return None
    return value if isfinite(value) else None


def format_value(value, unit=""):
    text = f"{value:.3f}".rstrip("0").rstrip(".")
    return f"{'0' if text in {'-0', ''} else text}{unit or ' mm'}"


@dataclass
class Field:
    name: str
    text: str = ""
    locked: float | None = None

    def value(self):
        typed = evaluate(self.text)
        return typed if typed is not None else self.locked


class TypedInput:
    """The value fields of one drawing step: type a number, Tab locks it and moves on."""

    def __init__(self, *, numpad=False):
        self.fields = []
        self.active = 0
        self.numpad = numpad   # the numpad starts a value too: the tool does not leave it to the view

    def configure(self, names):
        if [item.name for item in self.fields] != list(names):
            self.fields = [Field(name) for name in names]
            self.active = 0

    def reset(self):
        self.fields = [Field(item.name) for item in self.fields]
        self.active = 0

    @property
    def typing(self):
        return any(item.text or item.locked is not None for item in self.fields)

    def values(self):
        return {item.name: item.value() for item in self.fields}

    def has_values(self):
        return any(value is not None for value in self.values().values())

    def character(self, event):
        if event.ctrl or event.alt or event.oskey:
            return None
        if event.unicode and event.unicode in TEXT_CHARACTERS and not event.type.startswith("NUMPAD_"):
            return "." if event.unicode == "," else event.unicode
        if event.type in NUMPAD_CHARACTERS:
            # The numpad also turns and aligns the view: it types only once a value is being typed.
            return NUMPAD_CHARACTERS[event.type] if self.typing or self.numpad else None
        if not event.shift:
            return TYPE_CHARACTERS.get(event.type)
        return None

    def handle(self, event):
        """Consume a key press that edits the values. True when it was used."""
        if not self.fields or event.value != "PRESS":
            return False
        field = self.fields[self.active]
        if (character := self.character(event)) is not None:
            field.text += character
            return True
        if event.type == "TAB" and not (event.ctrl or event.alt):
            if (typed := evaluate(field.text)) is not None:
                field.locked = typed
            field.text = ""
            self.active = (self.active + (-1 if event.shift else 1)) % len(self.fields)
            return True
        if event.type == "BACK_SPACE" and self.typing:
            if field.text:
                field.text = field.text[:-1]
            elif field.locked is not None:
                field.locked = None
            else:
                self.reset()
            return True
        return False

    def rows(self, live):
        """Overlay rows: (name, text, state), state is 'typing', 'active', 'locked' or 'live'."""
        rows = []
        for index, item in enumerate(self.fields):
            unit, name = UNITS.get(item.name, ""), LABELS.get(item.name, item.name)
            if index == self.active and item.text:
                rows.append((name, f"{item.text}|", "typing"))
            elif item.locked is not None:
                rows.append((name, format_value(item.locked, unit), "locked"))
            elif (value := live.get(item.name)) is not None:
                rows.append((name, format_value(value, unit), "active" if index == self.active else "live"))
        return rows


# --- Geometry from typed values -------------------------------------------------------------------------------

def angle_direction(angle):
    return Vector((cos(radians(angle)), sin(radians(angle)), 0.0))


def side_directions(center, reference, point):
    """The unit direction from center to reference, and the one across it on the side `point` lies on."""
    center = np.array(center, dtype=np.float64)
    along, offset = np.array(reference, dtype=np.float64) - center, np.array(point, dtype=np.float64) - center
    along /= np.linalg.norm(along)
    across = offset - along * offset.dot(along)
    if np.linalg.norm(across) <= 1e-6 * max(1.0, np.linalg.norm(offset)):
        # The point is on the line itself: turn in the sketch plane, or towards X from its normal.
        across = np.array((-along[1], along[0], 0.0))
        if np.linalg.norm(across) < 1e-6:
            across = np.array((1.0, 0.0, 0.0))
    across -= along * across.dot(along)   # exactly square, or a typed length would come out a little off
    return along, across / np.linalg.norm(across)


def corner_angle(before, corner, after):
    """The angle (0 to 180 degrees) between the segments that meet at `corner`, or None for a segment of no length."""
    corner = np.array(corner, dtype=np.float64)
    a, b = np.array(before) - corner, np.array(after) - corner
    if np.linalg.norm(a) < 1e-9 or np.linalg.norm(b) < 1e-9:
        return None
    return degrees(atan2(np.linalg.norm(np.cross(a, b)), a.dot(b)))


def line_point(base, point, length=None, angle=None, corner=None, previous=None):
    """End of a segment from base: the typed length along the cursor direction, or along the typed angle. `corner`
    is a typed angle to the segment that comes to base from `previous`, on the cursor's side of that segment."""
    # In doubles: a mathutils Vector would round a typed length to float32.
    base, offset = np.array(base, dtype=np.float64), np.array(point, dtype=np.float64) - np.array(base, dtype=np.float64)
    reach = np.linalg.norm(offset)
    if corner is not None and previous is not None:
        along, across = side_directions(base, previous, point)
        direction = along * cos(radians(corner)) + across * sin(radians(corner))
        if length is None:
            length = reach
    elif angle is not None:
        direction = np.array((cos(radians(angle)), sin(radians(angle)), 0.0))
        if length is None:
            length = offset.dot(direction)
    elif length is None:
        return list(point)
    else:
        direction = offset / reach if reach > 1e-9 else np.array((1.0, 0.0, 0.0))
    return (base + direction * length).tolist()


def corner_point(before, after, point, corner, length=None):
    """The point between two fixed neighbours whose two segments meet at the typed angle: on the line from `before`
    to the cursor, or at the typed length from `before`. It stays on the cursor's side of the neighbours."""
    before = np.array(before, dtype=np.float64)
    offset, distance = np.array(point) - before, float(np.linalg.norm(np.array(after) - before))
    if distance < 1e-9:
        return list(point)
    along, across = side_directions(before, after, point)
    corner = abs((corner + 180.0) % 360.0 - 180.0)
    if min(corner, 180.0 - corner) < 1e-6:
        # Straight on, or folded back: the point is on the line through both neighbours.
        return (before + along * (length if length is not None else offset.dot(along))).tolist()
    corner = radians(corner)
    current = atan2(offset.dot(across), offset.dot(along))
    if length is None:
        # The rest of the triangle's half turn is shared by the angles at the two neighbours.
        turn = current if 1e-6 < current < pi - corner - 1e-6 else (pi - corner) / 2
        length = distance * sin(pi - corner - turn) / sin(corner)
    else:
        far = asin(min(1.0, abs(length) * sin(corner) / distance))
        turns = [turn for angle in (far, pi - far) if (turn := pi - corner - angle) > 1e-6]
        turn = min(turns, key=lambda value: abs(value - current)) if turns else 0.0
    return (before + (along * cos(turn) + across * sin(turn)) * length).tolist()


@dataclass
class Measure:
    """What the shown length and angle belong to, for drawing them on the line: the measured segment, and the corner
    as (center, point on the first leg, point on the second leg), or None for a curve."""
    start: Vector
    end: Vector
    corner: tuple | None


def rectangle_corner(first, point, width=None, height=None):
    first, point = Vector(first), Vector(point)
    corner = point.copy()
    if width is not None:
        corner.x = first.x + (abs(width) if point.x >= first.x else -abs(width))
    if height is not None:
        corner.y = first.y + (abs(height) if point.y >= first.y else -abs(height))
    return list(corner)


def circle_rim(center, point, radius=None):
    if radius is None:
        return list(point)
    center, point = Vector(center), Vector(point)
    offset = point - center
    direction = offset.normalized() if offset.length > 1e-9 else Vector((1.0, 0.0, 0.0))
    return list(center + direction * abs(radius))


def arc_bend(start, end, point, radius=None):
    """The bend point of a 3-point arc with the typed radius, on the cursor's side of the chord (minor arc)."""
    if radius is None:
        return list(point)
    start, end, point = Vector(start), Vector(end), Vector(point)
    chord = end - start
    half = chord.length / 2
    if half < 1e-9:
        return list(point)
    middle = (start + end) / 2
    normal = Vector((-chord.y, chord.x, 0.0)).normalized()
    if (point - middle).dot(normal) < 0:
        normal.negate()
    radius = max(abs(radius), half)
    return list(middle + normal * (radius - sqrt(max(0.0, radius * radius - half * half))))


def arc_radius(start, end, bend):
    a, b, c = Vector(start), Vector(end), Vector(bend)
    ab, ac = b - a, c - a
    normal = ab.cross(ac)
    if normal.length_squared < 1e-20:
        return None
    center = a + (ac.cross(normal) * ab.length_squared + normal.cross(ab) * ac.length_squared) / (2 * normal.length_squared)
    return (a - center).length


def live_values(names, base, point, extra=None):
    """What the fields would read for the point under the cursor."""
    offset = Vector(point) - Vector(base)
    values = {}
    for name in names:
        if name == "Length":
            values[name] = offset.length
        elif name == "Angle":
            values[name] = degrees(atan2(offset.y, offset.x))
        elif name == "Width":
            values[name] = abs(offset.x)
        elif name == "Height":
            values[name] = abs(offset.y)
        elif name == "Radius":
            values[name] = extra if extra is not None else offset.length
    return values


# --- Direction hints ------------------------------------------------------------------------------------------

@dataclass
class Hint:
    point: list
    label: str
    kind: str                       # guide colour key
    direction: Vector | None = None
    reference: list | None = None   # aligned point, drawn with a dashed line


def snap_angle(base, point, step=ANGLE_STEP):
    base, point = Vector(base), Vector(point)
    offset = point - base
    if offset.length < 1e-9:
        return None
    angle = round(degrees(atan2(offset.y, offset.x)) / step) * step
    direction = angle_direction(angle)
    label = f"{(angle + 180) % 360 - 180:g}°".replace("-180°", "180°")
    return Hint(list(base + direction * offset.dot(direction)), label, "ANGLE", direction)


def snap_corner(previous, base, point, step=ANGLE_STEP):
    """Like snap_angle, for the angle to the segment from `previous`."""
    angle = corner_angle(previous, base, point)
    if angle is None:
        return None
    angle = round(angle / step) * step
    snapped = Vector(line_point(base, point, corner=angle, previous=previous))
    return Hint(list(snapped), f"{angle:g}°", "ANGLE", (snapped - Vector(base)).normalized())


def hint_directions(previous=(), start_direction=None):
    """Candidate directions through the last point: horizontal, vertical, along/across the previous segment,
    parallel to earlier segments of the same curve, along/across the curve the first point joined."""
    candidates = [("Horizontal", "H", Vector((1.0, 0.0, 0.0))), ("Vertical", "V", Vector((0.0, 1.0, 0.0)))]
    if previous:
        last = previous[-1]
        candidates.append(("Extension", "EXTENSION", last))
        candidates.append(("Perpendicular", "PERPENDICULAR", Vector((-last.y, last.x, 0.0))))
        candidates.extend(("Parallel", "PARALLEL", item) for item in previous[:-1])
    elif start_direction is not None:
        candidates.append(("Tangent", "EXTENSION", start_direction))
        candidates.append(("Perpendicular", "PERPENDICULAR", Vector((-start_direction.y, start_direction.x, 0.0))))
    unique = []
    for label, kind, direction in candidates:
        direction = Vector((direction.x, direction.y, 0.0))
        if direction.length < 1e-9:
            continue
        direction.normalize()
        if any(abs(direction.cross(other).z) < 1e-6 for _, _, other in unique):
            continue
        unique.append((label, kind, direction))
    return unique


def infer(base, point, pixels_per_mm, directions, references=(), *, step=None, ui_scale=1.0):
    """The hint the cursor point falls on, or None. Distances are judged on screen (pixels_per_mm)."""
    base, point = Vector(base), Vector(point)
    offset = point - base
    if offset.length * pixels_per_mm < HINT_MIN_PIXELS * ui_scale:
        return None
    tolerance = HINT_PIXELS * ui_scale / pixels_per_mm
    if step:
        hint = snap_angle(base, point, step)
        return hint
    best = None
    for label, kind, direction in directions:
        along = offset.dot(direction)
        gap = (offset - direction * along).length
        if gap <= tolerance and (best is None or gap < best[0]):
            best = gap, Hint(list(base + direction * along), label, kind, direction)
    hint = best[1] if best else None
    current = Vector(hint.point) if hint else point
    aligned = None
    for reference in references:
        reference = Vector(reference)
        if (reference - base).length < 1e-6:
            continue
        for axis in (0, 1):
            if hint is None:
                candidate = current.copy()
                candidate[axis] = reference[axis]
            elif abs(hint.direction[axis]) > 1e-6:
                candidate = base + hint.direction * ((reference[axis] - base[axis]) / hint.direction[axis])
            else:
                continue
            distance = (candidate - current).length
            if distance <= tolerance and (candidate - reference).length > tolerance \
                    and (aligned is None or distance < aligned[0]):
                aligned = distance, candidate, reference
    if aligned is not None:
        _, candidate, reference = aligned
        if hint is None:
            return Hint(list(candidate), "Aligned", "ALIGN", None, list(reference))
        return Hint(list(candidate), f"{hint.label} · Aligned", hint.kind, hint.direction, list(reference))
    return hint
