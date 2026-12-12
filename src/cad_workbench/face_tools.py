# SPDX-License-Identifier: GPL-3.0-or-later
"""Operations on an individually selected CAD face."""

import json
import time
from itertools import pairwise
from typing import NamedTuple

import bpy
from bpy.props import BoolProperty
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Vector

from . import BREP_KEY, apply_solid, hide_history_source, millimeters_per_unit, run_engine, start_engine_request
from . import cad_interaction, curves, sketch_editor, snapping, viewport


SPLIT_KEY = "cad_workbench_face_split"
REMOVE_FACE_KEY = "cad_workbench_removed_face"
NAVIGATION_SETTLE = 0.12
_cut_lines = {}


def selected_face(context, *, planar=False, multiple=False):
    if context.mode != "OBJECT" or sketch_editor.session(context) is not None:
        return None
    obj = context.active_object
    selection = context.window_manager.cad_workbench_selection
    faces = selection.face_indices
    if (not cad_interaction.is_body(obj) or not obj.select_get() or selection.body != obj
            or not faces or (not multiple and len(faces) != 1)):
        return None
    model = viewport.geometry(context, obj)
    if model is None or any(not 1 <= face <= len(model.types) for face in faces):
        return None
    if planar and any(model.types[face - 1] != "Plane" for face in faces):
        return None
    return obj, selection


def build_split(context, source, settings, pending=None):
    data = (pending or {}).get(source)
    return run_engine(context, {
        "action": "SPLIT_FACE", "brep": data["brep"] if data is not None else source[BREP_KEY],
        **settings,
    })


def build_remove(context, source, settings, pending=None):
    data = (pending or {}).get(source)
    return run_engine(context, {
        "action": "REMOVE_FACE", "brep": data["brep"] if data is not None else source[BREP_KEY], **settings,
    })


def add_face_result(context, source, name, result, key, settings):
    obj = apply_solid(context, name, result)
    obj.parent = obj.cad_workbench_operand_a = source
    obj[key] = json.dumps(settings)
    hide_history_source(context, source)
    cad_interaction.clear_selection(context)


class CADWORKBENCH_OT_remove_face(bpy.types.Operator):
    bl_idname = "cad_workbench.remove_face"
    bl_label = "Remove Face"
    bl_description = "Remove the selected CAD face and leave its boundary open"
    bl_options = {"UNDO"}
    shortcut: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        face = selected_face(context)
        return face is not None and len(viewport.geometry(context, face[0]).types) > 1

    def invoke(self, context, event):
        if self.shortcut:
            from . import cad_ui

            if not cad_ui.dock_visible(context):
                return {"PASS_THROUGH"}
        return self.execute(context)

    def execute(self, context):
        source, selection = selected_face(context)
        settings = {"face": selection.index}
        try:
            result = build_remove(context, source, settings)
        except curves.ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        add_face_result(context, source, "CAD Remove Face", result, REMOVE_FACE_KEY, settings)
        return {"FINISHED"}


def cut_line(context):
    if (points := _cut_lines.get(context.area.as_pointer())) is None:
        return None
    return tuple(location_3d_to_region_2d(context.region, context.region_data, point) if point is not None else None
                 for point in points)


class CutHit(NamedTuple):
    edge: int
    point: Vector
    pixel: Vector
    label: str = ""
    guide: int = 0


def edge_continuations(model, face, start, tolerance):
    """Find the first boundary reached by extending each straight edge incident to the start."""
    normal = model.face_normal(face)
    paths = [(index, model.edges[index - 1]) for index in model.face_edges[face - 1]
             if 1 <= index <= len(model.edges) and index not in model.seam_edges]
    for reference, path in paths:
        if len(path) < 2 or (path[-1] - path[0]).length <= tolerance:
            continue
        if (path[-1] - start).length < tolerance:
            direction = (path[-1] - path[0]).normalized()
        elif (path[0] - start).length < tolerance:
            direction = (path[0] - path[-1]).normalized()
        else:
            continue
        if any((point - path[0]).cross(direction).length > tolerance for point in path[1:-1]):
            continue
        across = normal.cross(direction).normalized()
        intersections = []
        follows_boundary = False
        for edge, boundary in paths:
            if edge == reference:
                continue
            for a, b in pairwise(boundary):
                left, right = (a - start).dot(across), (b - start).dot(across)
                if abs(left) <= tolerance and abs(right) <= tolerance:
                    distances = ((a - start).dot(direction), (b - start).dot(direction))
                    if min(distances) <= tolerance < max(distances):
                        follows_boundary = True
                    continue
                if left * right > 0 and min(abs(left), abs(right)) > tolerance:
                    continue
                fraction = max(0.0, min(1.0, left / (left - right)))
                end = a.lerp(b, fraction)
                distance = (end - start).dot(direction)
                if distance > tolerance:
                    intersections.append((distance, edge, end))
        if follows_boundary or not intersections:
            continue
        _, edge, end = min(intersections, key=lambda item: item[:2])
        middle = start.lerp(end, 0.5)
        _, _, triangle, _ = model.tree.ray_cast(middle + normal * (4 * tolerance), -normal, 8 * tolerance)
        if triangle is not None and model.faces[triangle] == face:
            yield reference, edge, end


class CADWORKBENCH_OT_split_face(bpy.types.Operator):
    bl_idname = "cad_workbench.split_face"
    bl_label = "Split Face"
    bl_description = "Split a face between two boundary points using the view or a section plane"
    bl_options = {"UNDO"}

    mode: bpy.props.EnumProperty(items=(
        ("VIEW", "View", "Project the cut from the current viewport"),
        ("SECTION", "Section", "Cut across the surface with a plane independent of the viewport"),
    ))

    @classmethod
    def poll(cls, context):
        return (cad_interaction.in_workspace(context) and context.region_data is not None
                and selected_face(context) is not None)

    def invoke(self, context, event):
        self.source, selection = selected_face(context)
        self.face = selection.index
        self.brep = self.source[BREP_KEY]
        self.model = viewport.geometry(context, self.source)
        self.matrix = self.source.matrix_world.copy()
        self.area = context.area
        self.workspace, self.scene = context.workspace, context.scene
        self.start = None
        self.continuations = ()
        self.planar = self.model.types[self.face - 1] == "Plane"
        self.view_stamp = None
        self.navigation_until = 0.0
        self.silhouette_view, self.silhouette = None, []
        self.request = self.timer = self.job = None
        _cut_lines[self.area.as_pointer()] = None, None
        snapping.show_axis_cue(context)
        self.prompt(context)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def prompt(self, context):
        from . import cad_ui

        stage = "Pick the opposite boundary" if self.start is not None else "Pick a point on the face boundary"
        if self.continuations:
            stage = "Follow an edge direction or pick the opposite boundary"
        mode = "Section" if self.mode == "SECTION" else "View"
        self.area.header_text_set(f"Split Face · {stage} · Alt places freely · P switches View/Section")
        cad_ui.set_active_tool(context, f"Split Face · {mode} (P)")

    def cleanup(self, context):
        from . import cad_ui

        self.stop_calculation(context)
        try:
            _cut_lines.pop(self.area.as_pointer(), None)
            self.area.header_text_set(None)
            if context.area == self.area:
                snapping.show_axis_cue(context)
                cad_ui.set_active_tool(context)
        except ReferenceError:
            pass

    def cancel(self, context):
        self.cleanup(context)

    def modal(self, context, event):
        if (context.area != self.area or context.workspace != self.workspace or context.scene != self.scene) or (
            event.value == "PRESS" and event.type in {"ESC", "RIGHTMOUSE"}
        ):
            self.cleanup(context)
            return {"CANCELLED"}
        if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE",
                          "TRACKPADPAN", "TRACKPADZOOM", "MOUSEROTATE", "NDOF_MOTION"}:
            self.navigation_until = time.monotonic() + NAVIGATION_SETTLE
            return {"PASS_THROUGH"}
        if self.request is not None:
            if event.type == "TIMER":
                return self.finish_cut(context)
            if event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"}:
                return {"PASS_THROUGH"}
            return {"RUNNING_MODAL"}
        if context.region is None or context.region.type != "WINDOW" or event.type in {"TIMER", "INBETWEEN_MOUSEMOVE"}:
            return {"PASS_THROUGH"}
        if event.type == "P" and event.value == "PRESS" and not (event.alt or event.ctrl or event.shift or event.oskey):
            if not event.is_repeat:
                self.mode = "SECTION" if self.mode == "VIEW" else "VIEW"
                self.prompt(context)
            return {"RUNNING_MODAL"}
        picking = event.type == "LEFTMOUSE" and event.value == "PRESS"
        if not picking and event.type not in {"MOUSEMOVE", "LEFT_ALT", "RIGHT_ALT"}:
            return {"RUNNING_MODAL"}
        view = context.region_data
        stamp = tuple(tuple(row) for row in view.perspective_matrix)
        previous, self.view_stamp = self.view_stamp, stamp
        now = time.monotonic()
        if self.start is not None and event.type == "MOUSEMOVE":
            # Navigation redraws use the last world-space points, without picking under the orbit cursor.
            if previous is not None and previous != stamp:
                self.navigation_until = now + NAVIGATION_SETTLE
            if now < self.navigation_until:
                return {"PASS_THROUGH"}
        pixel = Vector((event.mouse_x - context.region.x, event.mouse_y - context.region.y))
        region = context.region
        try:
            self.check_source()
            hit = None
            if 0 <= pixel.x < region.width and 0 <= pixel.y < region.height:
                hit = self.boundary_hit(context, pixel, precise=not event.alt, exact=picking)
                if not event.alt and self.continuations:
                    guide = self.continuation_hit(context, pixel)
                    if guide is not None and (hit is None or not hit.label or
                                              (guide.pixel - hit.pixel).length < 3):
                        hit = guide
            start_pixel = (location_3d_to_region_2d(region, view, self.matrix @ self.start.point)
                           if self.start is not None else None)
            if hit is not None and hit.label:
                snapping.show_axis_cue(context, self.matrix @ hit.point, hit.label)
            else:
                snapping.show_axis_cue(context)
            _cut_lines[self.area.as_pointer()] = (self.matrix @ self.start.point if self.start else None,
                                                self.matrix @ hit.point if hit is not None else None)
            self.area.tag_redraw()
            if picking and hit is not None:
                if self.start is None:
                    self.start = hit
                    if self.planar:
                        tolerance = 0.001 / millimeters_per_unit(context.scene)
                        self.continuations = tuple(edge_continuations(self.model, self.face, hit.point, tolerance))
                    _cut_lines[self.area.as_pointer()] = self.matrix @ hit.point, None
                    self.prompt(context)
                elif start_pixel is not None and (hit.pixel - start_pixel).length >= 3:
                    self.queue_cut(context, start_pixel, hit)
        except (*curves.ERRORS, ReferenceError) as error:
            self.cleanup(context)
            self.report({"WARNING"}, str(error))
            return {"CANCELLED"}
        return {"RUNNING_MODAL"} if picking else {"PASS_THROUGH"}

    def check_source(self):
        if self.source.get(BREP_KEY) != self.brep or self.source.matrix_world != self.matrix:
            raise ValueError("The selected body changed during the cut.")

    def continuation_hit(self, context, pixel):
        region, view = context.region, context.region_data
        start = location_3d_to_region_2d(region, view, self.matrix @ self.start.point)
        reach = 9 * max(1, context.preferences.system.ui_scale)
        if start is None or (pixel - start).length < reach * 1.5:
            return None
        candidates = []
        for reference, edge, point in self.continuations:
            end = location_3d_to_region_2d(region, view, self.matrix @ point)
            if end is None or (end - start).length < reach * 1.5 or (pixel - start).dot(end - start) <= 0:
                continue
            if (gap := viewport.distance_to_segment(pixel, start, end)) <= reach:
                candidates.append((gap, CutHit(edge, point, end, "Edge Direction", reference)))
        return min(candidates, key=lambda item: item[0])[1] if candidates else None

    def boundary_hit(self, context, pixel, *, precise, exact):
        view = context.region_data
        if not self.planar:
            inverse = (view.view_matrix @ self.matrix).inverted_safe()
            eye = inverse.translation if view.is_perspective else inverse.to_3x3() @ Vector((0, 0, 1))
            stamp = view.is_perspective, tuple(eye)
            if stamp != self.silhouette_view:
                self.silhouette = self.model.silhouette_segments(eye, view.is_perspective, face=self.face)
                self.silhouette_view = stamp
        scale = max(1, context.preferences.system.ui_scale)
        nearby = list(viewport.nearby_edges(
            context, self.source, self.model, pixel, 16 * scale,
            indices=self.model.face_edges[self.face - 1], silhouette=self.silhouette,
        ))
        candidates = [(1, gap + (0 if edge else 2 * scale), edge, point, endpoint, "")
                      for gap, edge, point, _, endpoint in nearby]
        if precise:
            inverse = self.matrix.inverted_safe()
            centers = snapping.midpoint_cache(self.model, self.matrix)
            for edge in {item[1] for item in nearby if item[1]}:
                path = self.model.edges[edge - 1]
                midpoint = snapping.edge_midpoint(centers, self.matrix, edge, path)
                landmarks = (
                    ("Vertex", path[0], self.matrix @ path[0]),
                    ("Vertex", path[-1], self.matrix @ path[-1]),
                    ("Edge Midpoint", inverse @ midpoint, midpoint),
                )
                for label, point, world in landmarks:
                    endpoint = location_3d_to_region_2d(context.region, view, world)
                    if endpoint is not None and (gap := (endpoint - pixel).length) <= 12 * scale:
                        candidates.append((0, gap, edge, point, endpoint, label))
        tolerance = max(1e-6, 2.5 * self.model.deflection * max(col.length for col in self.matrix.to_3x3().col))
        clamp = cad_interaction.pick_clamp(context, [(self.source, self.model)])
        through = cad_interaction.transparent_view(context) or cad_interaction.wireframe_view(context)
        inverse_transpose = self.matrix.to_3x3().inverted_safe().transposed()
        for _, _, edge, point, endpoint, label in sorted(candidates, key=lambda item: item[:2]):
            origin, ray = viewport.mouse_ray(context.region, view, endpoint, clamp=clamp)
            depth = ((self.matrix @ point) - origin).dot(ray)
            occlusion = None if through else viewport.ray_cast(self.source, self.model, origin, ray)
            if occlusion is not None:
                face = occlusion[4]
                near = tolerance
                if edge and (face == self.face or edge in self.model.face_edges[face - 1]):
                    normal = (inverse_transpose @ occlusion[3]).normalized()
                    near /= max(0.16, abs(normal.dot(ray)))
                if occlusion[0] + near < depth:
                    continue
            if exact and label == "Edge Midpoint":
                world = snapping.exact_edge_world(context, self.source, edge, self.matrix @ point, True)
                point = self.matrix.inverted_safe() @ world
                endpoint = location_3d_to_region_2d(context.region, view, world, default=endpoint)
            return CutHit(edge, point, endpoint, label)
        return None

    def queue_cut(self, context, start_pixel, hit):
        from . import cad_ui

        local_normal = Vector((0, 0, 0))
        if not self.planar and self.mode == "VIEW":
            view = context.region_data
            origin, direction = viewport.mouse_ray(context.region, view, start_pixel, clamp=view.view_distance)
            other, other_direction = viewport.mouse_ray(context.region, view, hit.pixel, clamp=view.view_distance)
            normal = direction.cross(other_direction if view.is_perspective else other - origin)
            if normal.length_squared < 1e-16 or abs(self.matrix.to_3x3().determinant()) < 1e-12:
                raise ValueError("The cutting plane could not be determined.")
            local_normal = self.matrix.to_3x3().transposed() @ normal.normalized()
        scale = millimeters_per_unit(context.scene)
        self.request = {
            "action": "SPLIT_FACE", "brep": self.brep, "face": self.face, "single_cut": True,
            "section": self.mode == "SECTION",
            "plane": [list(self.start.point * scale), list(local_normal.normalized())],
            "endpoints": [[entry.edge, list(entry.point * scale)] for entry in (self.start, hit)],
        }
        if hit.guide:
            self.request["guide_edge"] = hit.guide
        self.queued = time.monotonic()
        self.timer = context.window_manager.event_timer_add(0.05, window=context.window)
        self.area.header_text_set("Split Face · Calculating cut · Esc to cancel")
        cad_ui.set_active_tool(context, "Splitting Face")
        _cut_lines.pop(self.area.as_pointer(), None)
        snapping.show_axis_cue(context)

    def stop_calculation(self, context):
        if self.timer is not None:
            context.window_manager.event_timer_remove(self.timer)
            self.timer = None
        if self.job is not None:
            self.job.cancel()
            self.job = None
        self.request = None

    def finish_cut(self, context):
        try:
            self.check_source()
            if self.job is None:
                self.job = start_engine_request(context, self.request)
                if self.job is None and time.monotonic() - self.queued > 30:
                    raise ValueError("The CAD engine is busy. Try the cut again.")
                return {"RUNNING_MODAL"}
            if not self.job.ready():
                if time.monotonic() - self.job.started > 30:
                    raise ValueError("The cut exceeded the CAD engine time limit.")
                return {"RUNNING_MODAL"}
            job, self.job = self.job, None
            result = job.result()
        except (*curves.ERRORS, ReferenceError) as error:
            self.stop_calculation(context)
            try:
                self.check_source()
            except (ValueError, ReferenceError):
                self.cleanup(context)
                self.report({"WARNING"}, str(error))
                return {"CANCELLED"}
            self.report({"WARNING"}, str(error))
            _cut_lines[self.area.as_pointer()] = self.matrix @ self.start.point, None
            self.prompt(context)
            return {"RUNNING_MODAL"}
        settings = {"face": self.face, "plane": result["split_plane"], "single_cut": True}
        self.cleanup(context)
        add_face_result(context, self.source, "CAD Split Face", result, SPLIT_KEY, settings)
        return {"FINISHED"}


def register():
    bpy.utils.register_class(CADWORKBENCH_OT_split_face)
    bpy.utils.register_class(CADWORKBENCH_OT_remove_face)


def unregister():
    _cut_lines.clear()
    bpy.utils.unregister_class(CADWORKBENCH_OT_remove_face)
    bpy.utils.unregister_class(CADWORKBENCH_OT_split_face)
