# SPDX-License-Identifier: GPL-3.0-or-later
"""Axis constraints and reference alignment for free curve placement."""

from dataclasses import dataclass

from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Vector

from . import cad_move, millimeters_per_unit, snapping, viewport
from .curves import WORLD_AXES


@dataclass
class Guide:
    axis: str
    origin: Vector
    point: Vector
    reference: Vector | None = None


def screen_direction(project, origin, anchor, direction, step):
    sample = project(origin + direction * step)
    if sample is None:
        sample = project(origin - direction * step)
    if sample is not None and (sample - anchor).length >= 5:
        return (sample - anchor).normalized()
    return None


def point_on_axis(region, view, pixel, origin, direction):
    near = max(view.view_distance * 4, (origin - view.view_location).length + view.view_distance)
    ray_origin, ray = viewport.mouse_ray(region, view, pixel, clamp=near)
    delta = ray_origin - origin
    angle = direction.dot(ray)
    if 1 - angle * angle > 1e-6:
        return (delta.dot(direction) - angle * delta.dot(ray)) / (1 - angle * angle)
    return None


def snap_grid_distance(context, plane, origin, direction, distance):
    frame, spacing = snapping.visible_grid(context, plane)
    inverse = frame.inverted_safe()
    local_direction = inverse.to_3x3() @ direction
    axis = max(range(3), key=lambda index: abs(local_direction[index]))
    component = local_direction[axis]
    if abs(abs(component) - 1) <= 1e-6:
        start = (inverse @ origin)[axis]
        target = round((start + distance * component) / spacing) * spacing
        return (target - start) / component
    return round(distance / spacing) * spacing


def infer(context, event, plane, origin, locked, active, hit, *, exact, automatic_axes=WORLD_AXES):
    if event.alt and not locked:
        return None
    region, view = context.region, context.region_data
    mouse = Vector((event.mouse_x - region.x, event.mouse_y - region.y))
    if not (0 <= mouse.x < region.width and 0 <= mouse.y < region.height):
        return None

    def project(point):
        return location_3d_to_region_2d(region, view, point)

    anchor = project(origin)
    if anchor is None:
        return None
    cursor_offset = mouse - anchor
    scale = max(1.0, context.preferences.system.ui_scale)
    tolerance = 0.001 / millimeters_per_unit(context.scene)
    step = max((origin - view.view_location).length, view.view_distance, 1e-5) * 0.05
    axes = []
    for axis in (locked,) if locked else automatic_axes:
        direction = WORLD_AXES[axis]
        screen = screen_direction(project, origin, anchor, direction, step)
        if locked:
            axes.append((0, axis, direction, screen))
        elif screen is not None and cursor_offset.length >= 18 * scale:
            gap = (cursor_offset - screen * cursor_offset.dot(screen)).length
            if gap <= 10 * scale:
                axes.append((gap, axis, direction, screen))
    if not axes:
        return None

    _, axis, direction, screen = min(axes, key=lambda item: item[0])
    label = f"{axis} Locked" if locked else f"{axis} Axis"
    if hit is not None:
        world, target_label, _, _ = hit
        point = origin + direction * (world - origin).dot(direction)
        if (point - world).length <= tolerance:
            return Guide(axis, origin, point), target_label
        if locked:
            return Guide(axis, origin, point, world), f"{label} · {target_label}"
        return None

    distance = None
    if screen is not None:
        pixel = anchor + screen * cursor_offset.dot(screen)
        distance = point_on_axis(region, view, pixel, origin, direction)
        if distance is not None:
            reference = snapping.axis_reference(context, origin, direction, pixel, active, exact=exact)
            if reference is not None:
                world, target_label = reference
                point = origin + direction * (world - origin).dot(direction)
                return Guide(axis, origin, point, world), f"{label} · {target_label} Alignment"
    if distance is None:
        if not locked:
            return None
        distance = cad_move.screen_axis_distance(region, view, anchor, mouse, origin, direction)
    if active & snapping.GRID_MODES:
        distance = snap_grid_distance(context, plane, origin, direction, distance)
        label += " · Grid"
    return Guide(axis, origin, origin + direction * distance), label
