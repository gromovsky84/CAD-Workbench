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
from . import cad_interaction, curves, sketch_editor, snapping, viewport, viewport_dialog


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
    bl_description = "Remove the selected CAD faces and leave their boundary open"
    bl_options = {"UNDO"}
    shortcut: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        # Several faces too: a click on a Loft or Patch part often picks its smooth neighbours with it.
        face = selected_face(context, multiple=True)
        return face is not None and len(viewport.geometry(context, face[0]).types) > len(face[1].face_indices)

    def invoke(self, context, event):
        if self.shortcut:
            from . import cad_ui

            if not cad_ui.dock_visible(context):
                return {"PASS_THROUGH"}
        return self.execute(context)

    def execute(self, context):
        source, selection = selected_face(context, multiple=True)
        settings = {"face": selection.index}
        if len(faces := selection.face_indices) > 1:
            settings["faces"] = [face for face in faces if face != selection.index]
        try:
            result = build_remove(context, source, settings)
        except curves.ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        add_face_result(context, source, "CAD Remove Face", result, REMOVE_FACE_KEY, settings)
        return {"FINISHED"}


class CADWORKBENCH_OT_remove_cut(bpy.types.Operator):
    bl_idname = "cad_workbench.remove_cut"
    bl_label = "Remove Cut"
    bl_description = ("Remove the selected cut edges: the two faces of one surface on either side become one face "
                      "again and the body keeps its shape")
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        if context.mode != "OBJECT" or sketch_editor.session(context) is not None:
            return False
        obj = context.active_object
        selection = context.window_manager.cad_workbench_selection
        return (cad_interaction.is_body(obj) and obj.select_get() and selection.body == obj
                and bool(selection.edge_indices) and not selection.other_edges)

    def execute(self, context):
        source = context.active_object
        edges = context.window_manager.cad_workbench_selection.edge_indices
        settings = {"dissolve": True, "edge": edges[0]}
        if len(edges) > 1:
            settings["edges"] = list(edges[1:])
        try:
            result = build_remove(context, source, settings)
        except curves.ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        add_face_result(context, source, "CAD Remove Cut", result, REMOVE_FACE_KEY, settings)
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


SPLIT_MODES = (
    ("SURFACE", "Surface", "Draw the cut along the face's surface between the two points, whatever the view"),
    ("VIEW", "View", "Project the cut from the current viewport"),
    ("SECTION", "Section", "Cut across the surface with a plane independent of the viewport"),
    ("LOOP", "Loop", "Loop Split (Ctrl+R): cut round a ring of faces"),
)


class CADWORKBENCH_OT_split_face(bpy.types.Operator):
    bl_idname = "cad_workbench.split_face"
    bl_label = "Split Face"
    bl_description = ("Split a face between two boundary points: along its surface, projected from the view "
                      "or with a section plane")
    bl_options = {"UNDO"}

    mode: bpy.props.EnumProperty(name="Cut", items=SPLIT_MODES, options={"SKIP_SAVE"})

    def draw(self, context):
        self.layout.prop(self, "mode")
        viewport_dialog.note(self.layout, "Pick two boundary points · P switches the cut · Alt places freely")

    def check(self, context):
        if self.mode == "LOOP":
            self.handoff = True
        else:
            self.prompt(context)
        return True

    @classmethod
    def poll(cls, context):
        # Without a selected face the tool starts by picking one.
        return (cad_interaction.in_workspace(context) and context.region_data is not None
                and context.mode == "OBJECT" and sketch_editor.session(context) is None
                and any(cad_interaction.is_body(obj) for obj in context.visible_objects))

    def invoke(self, context, event):
        self.area = context.area
        self.workspace, self.scene = context.workspace, context.scene
        self.request = self.timer = self.job = None
        self.handoff = False
        self.source = None
        self.start = None
        self.continuations = ()
        if selected_face(context) is not None:
            self.setup_face(context)
        snapping.show_axis_cue(context)
        self.viewport_panel = None
        if viewport_dialog.available(context):
            self.viewport_panel = viewport_dialog.DialogPanel(context, self, "Split Face", passive=True)
        self.prompt(context)
        viewport_dialog.add_modal_handler(self, context)
        return {"RUNNING_MODAL"}

    def setup_face(self, context):
        self.source, selection = selected_face(context)
        self.face = selection.index
        self.brep = self.source[BREP_KEY]
        self.model = viewport.geometry(context, self.source)
        self.matrix = self.source.matrix_world.copy()
        self.start = None
        self.continuations = ()
        self.planar = self.model.types[self.face - 1] == "Plane"
        self.view_stamp = None
        self.navigation_until = 0.0
        self.silhouette_view, self.silhouette = None, []
        _cut_lines[self.area.as_pointer()] = None, None

    def pick_face(self, context, event):
        """First click when no face was selected: select the face under the pointer and cut it."""
        region = context.region
        pixel = Vector((event.mouse_x - region.x, event.mouse_y - region.y))
        hits = [hit for obj in context.visible_objects if cad_interaction.is_body(obj)
                and (hit := cad_interaction.pick_surface(context, obj, region, context.region_data, pixel))]
        if not hits:
            return
        _, obj, _, _, face = min(hits, key=lambda hit: hit[0])
        model = viewport.geometry(context, obj)
        point = model.region_anchor(face)
        if point is None:
            return
        cad_interaction.select_face(context, context.window_manager.cad_workbench_selection, obj, face, point,
                                    model.face_normal(face), False)
        if selected_face(context) is not None:
            self.setup_face(context)
            self.prompt(context)
            self.area.tag_redraw()

    def prompt(self, context):
        from . import cad_ui

        if self.source is None:
            mode = dict((key, name) for key, name, _ in SPLIT_MODES)[self.mode]
            self.area.header_text_set(f"Split Face ({mode}) · Click the face to cut · Esc to cancel")
            cad_ui.set_active_tool(context, f"Split Face · {mode} (P)")
            return
        stage = "Pick the opposite boundary" if self.start is not None else "Pick a point on the face boundary"
        if self.continuations:
            stage = "Follow an edge direction or pick the opposite boundary"
        mode = dict((key, name) for key, name, _ in SPLIT_MODES)[self.mode]
        self.area.header_text_set(f"Split Face ({mode}) · {stage} · Alt places freely · "
                                  "P switches Surface/View/Section · Ctrl+R: Loop")
        cad_ui.set_active_tool(context, f"Split Face · {mode} (P)")

    def cleanup(self, context):
        from . import cad_ui

        self.stop_calculation(context)
        panel, self.viewport_panel = getattr(self, "viewport_panel", None), None
        if panel is not None:
            panel.close(context)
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
        if self.handoff:
            self.cleanup(context)
            bpy.ops.cad_workbench.loop_split("INVOKE_DEFAULT")
            return {"FINISHED"}
        if self.request is None and (result := viewport_dialog.forward(self, context, event)) is not None:
            if {"FINISHED", "CANCELLED"} & result:
                self.cleanup(context)
            return result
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
        if self.source is None:
            if event.type == "LEFTMOUSE" and event.value == "PRESS":
                self.pick_face(context, event)
                return {"RUNNING_MODAL"}
            if event.type == "P" and event.value == "PRESS" and not event.is_repeat:
                order = ("SURFACE", "VIEW", "SECTION")
                self.mode = order[(order.index(self.mode) + 1) % len(order)] if self.mode in order else "SURFACE"
                self.prompt(context)
                return {"RUNNING_MODAL"}
            return {"PASS_THROUGH"}
        if event.type == "P" and event.value == "PRESS" and not (event.alt or event.ctrl or event.shift or event.oskey):
            if not event.is_repeat:
                order = ("SURFACE", "VIEW", "SECTION")
                self.mode = order[(order.index(self.mode) + 1) % len(order)] if self.mode in order else "SURFACE"
                self.prompt(context)
                self.area.tag_redraw()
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
        if self.mode == "SURFACE":
            # A cut along the surface runs between boundary points: no silhouette ends.
            self.silhouette_view, self.silhouette = None, []
        elif not self.planar:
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
        if not self.planar and self.mode == "SURFACE":
            self.request = {
                "action": "SPLIT_FACE", "brep": self.brep, "face": self.face, "surface": True,
                "endpoints": [[entry.edge, list(entry.point * scale)] for entry in (self.start, hit)],
            }
        else:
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
        if self.request.get("surface"):
            settings = {"face": self.face, "surface": True, "endpoints": self.request["endpoints"]}
        else:
            settings = {"face": self.face, "plane": result["split_plane"], "single_cut": True}
        self.cleanup(context)
        add_face_result(context, self.source, "CAD Split Face", result, SPLIT_KEY, settings)
        return {"FINISHED"}



# ----- Loop Split (Ctrl+R) -------------------------------------------------------------------------------
# Blender's loop cut on a CAD body: hover a face, the edge of that face nearest the pointer picks the ring of
# four-sided faces the loop runs round (the engine walks it, LOOP_PREVIEW), and the loop follows the pointer
# along the ring. Click places it; the panel then sets its position, the number of cuts and the mode, and OK,
# Enter, right-click or a click in the viewport splits the faces (SPLIT_FACE with "loop") as a History step.

LOOP_MODES = (
    ("LOOP", "Loop", "Cut round the whole ring of four-sided faces"),
    ("SELECTED", "Selected Faces", "Cut only the selected faces of the ring"),
    ("FREE", "Free Line", "Draw a free cut across one face (Split Face)"),
)
LOOP_COLOR = (0.99, 0.72, 0.29, 1.0)
LOOP_HIDDEN_ALPHA = 0.3
LOOP_STEP = 0.05   # Ctrl: position in 5 % steps
LOOP_SNAP_PIXELS = 12   # the loop snaps to the middle of the edges within this distance of the pointer
LOOP_SNAP_SHARE = 0.15  # but on a face that is small on screen, within this share of its width
LOOP_MAX_CUTS = 64
_loop_lines = {}   # area pointer -> polylines (world points) of the loop being placed


def loop_fractions(position, cuts):
    """Fractions along the start edge: one cut at `position`, or `cuts` evenly spaced cuts shifted by it."""
    if cuts <= 1:
        return [min(max(position, 0.001), 0.999)]
    spacing = 1 / (cuts + 1)
    offset = min(max(position - 0.5, -0.8 * spacing), 0.8 * spacing)
    return [spacing * (number + 1) + offset for number in range(cuts)]


def snaps_to_middle(fractions, signed, reach):
    """Whether the pointer is close enough to the loop through the middle of the edges to snap to it.
    `signed` holds the pointer's screen distance to the loop at each of `fractions` (None: not on screen)."""
    middle = next((gap for fraction, gap in zip(fractions, signed) if abs(fraction - 0.5) < 1e-6), None)
    if middle is None:
        return False
    known = [gap for gap in signed if gap is not None]
    return abs(middle) <= min(reach, LOOP_SNAP_SHARE * (max(known) - min(known)))


def loop_request(brep, settings):
    request = {"action": "SPLIT_FACE", "brep": brep, "loop": True, "edge": settings["edge"],
               "fractions": loop_fractions(settings["position"], settings["cuts"])}
    if settings.get("faces"):
        request["faces"] = settings["faces"]
    return request


def blended_lines(preview, fraction):
    """The preview lines at `fraction`, blended between the engine's rows on either side. Rows that cross
    different faces (an earlier cut ends between them) are not blended: the nearer one is drawn."""
    from bisect import bisect_left

    rows, fractions = preview["rows"], preview["fractions"]
    if len(rows) == 1:
        return rows[0]
    high = min(max(bisect_left(fractions, fraction), 1), len(rows) - 1)
    low = high - 1
    weight = (fraction - fractions[low]) / max(fractions[high] - fractions[low], 1e-12)
    one, two = rows[low], rows[high]
    if len(one) != len(two) or any(len(a) != len(b) for a, b in zip(one, two)):
        return one if weight < 0.5 else two
    return [[[a + (b - a) * weight for a, b in zip(first, second)] for first, second in zip(line, other)]
            for line, other in zip(one, two)]


def draw_loop_lines():
    context = bpy.context
    if context.area is None or context.region_data is None:
        return
    entry = _loop_lines.get(context.area.as_pointer())
    if not entry:
        return
    obj, model, lines = entry
    import gpu
    from gpu_extras.batch import batch_for_shader

    region, view = context.region, context.region_data
    try:
        matrix = obj.matrix_world
    except ReferenceError:
        return
    through = cad_interaction.transparent_view(context) or cad_interaction.wireframe_view(context)
    clamp = cad_interaction.pick_clamp(context, [(obj, model)])
    tolerance = max(1e-6, 4 * model.deflection * max(col.length for col in matrix.to_3x3().col))
    visible, hidden = [], []
    for line in lines:
        pixels = []
        for point in line:
            world = matrix @ point
            pixel = location_3d_to_region_2d(region, view, world)
            shown = True
            if pixel is not None and not through:
                origin, ray = viewport.mouse_ray(region, view, pixel, clamp=clamp)
                hit = viewport.ray_cast(obj, model, origin, ray)
                shown = hit is None or hit[0] + tolerance >= (world - origin).dot(ray)
            pixels.append((pixel, shown))
        for (a, a_shown), (b, b_shown) in pairwise(pixels):
            if a is not None and b is not None:
                (visible if a_shown and b_shown else hidden).extend((a, b))
    scale = max(1, context.preferences.system.ui_scale)
    shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    previous = gpu.state.blend_get()
    gpu.state.blend_set("ALPHA")
    try:
        for points, alpha, width in ((hidden, LOOP_HIDDEN_ALPHA, 1.5), (visible, 1.0, 2.5)):
            if points:
                shader.bind()
                shader.uniform_float("color", (*LOOP_COLOR[:3], alpha))
                shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
                shader.uniform_float("lineWidth", width * scale)
                batch_for_shader(shader, "LINES", {"pos": points}).draw(shader)
    finally:
        gpu.state.blend_set(previous)


class CADWORKBENCH_OT_loop_split(bpy.types.Operator):
    bl_idname = "cad_workbench.loop_split"
    bl_label = "Loop Split"
    bl_description = ("Split faces along a loop round a ring of four-sided faces, like Blender's Loop Cut "
                      "(Ctrl+R): hover a face near the edge to cross, click to place")
    bl_options = {"UNDO"}

    shortcut: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})
    mode: bpy.props.EnumProperty(name="Mode", items=LOOP_MODES, options={"SKIP_SAVE"})
    position: bpy.props.FloatProperty(name="Position (%)", min=0.1, max=99.9, default=50.0, precision=1,
                                      options={"SKIP_SAVE"})
    cuts: bpy.props.IntProperty(name="Cuts", min=1, max=LOOP_MAX_CUTS, default=1, options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return (cad_interaction.in_workspace(context) and context.mode == "OBJECT"
                and sketch_editor.session(context) is None
                and any(cad_interaction.is_body(obj) for obj in context.visible_objects))

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "mode")
        if getattr(self, "placed", False):
            layout.prop(self, "position")
        layout.prop(self, "cuts")
        hint = ("Click to place · Shift-click: pick faces · Wheel: cuts · Tab: Loop / Selected"
                if not getattr(self, "placed", False)
                else "Click in the view, Enter or right-click to split")
        viewport_dialog.note(layout, hint)

    def invoke(self, context, event):
        from . import cad_ui

        if self.shortcut and not cad_ui.dock_visible(context):
            return {"PASS_THROUGH"}
        if not viewport_dialog.available(context):
            self.report({"WARNING"}, "Loop Split needs a 3D view.")
            return {"CANCELLED"}
        selection = context.window_manager.cad_workbench_selection
        self.selected = {}
        if selection.body is not None and selection.kind == "FACE" and cad_interaction.is_body(selection.body):
            self.selected = {selection.body.name: tuple(selection.face_indices)}
        if any(len(faces) > 1 for faces in self.selected.values()):
            self.mode = "SELECTED"
        self.area, self.workspace, self.scene = context.area, context.workspace, context.scene
        self.placed = False
        self.hover = None          # (body, face, edge) under the pointer
        self.last_hover = None
        self.previews = {}         # (body name, B-rep, edge, faces) -> engine preview or an error text
        self.job = self.job_key = None
        self.pressed = False
        self.handoff = None
        self.fraction = 0.5
        self.snap = False
        self.middle = False        # snapped to the middle of the edges
        self.pixel = None
        self.timer = context.window_manager.event_timer_add(0.03, window=context.window)
        self.draw_handle = bpy.types.SpaceView3D.draw_handler_add(draw_loop_lines, (), "WINDOW", "POST_PIXEL")
        self.viewport_panel = viewport_dialog.DialogPanel(context, self, "Loop Split", passive=True)
        viewport_dialog.add_modal_handler(self, context)
        self.prompt(context)
        cad_ui.set_active_tool(context, "Loop Split (Ctrl+R)")
        return {"RUNNING_MODAL"}

    # ----- state -----
    def limit_faces(self, obj):
        return self.selected.get(obj.name, ()) if self.mode == "SELECTED" else ()

    def preview_key(self):
        if self.hover is None:
            return None
        obj, _, edge = self.hover
        try:
            return obj.name, obj[BREP_KEY], edge, tuple(self.limit_faces(obj))
        except (ReferenceError, KeyError):
            return None

    def prompt(self, context, message=""):
        if self.placed:
            text = "Loop Split · Set position and cuts in the panel · Click, Enter or right-click to split · Esc"
        else:
            mode = "Selected Faces" if self.mode == "SELECTED" else "Loop"
            text = (f"Loop Split ({mode}) · Hover a face near the edge to cross · Click to place · "
                    f"Shift-click: pick faces · Wheel: cuts ({self.cuts}) · Tab: Loop / Selected · "
                    "Snaps to edge midpoints · Ctrl: 5% steps · Esc")
        try:
            self.area.header_text_set(f"{text}  —  {message}" if message else text)
        except ReferenceError:
            pass

    def cleanup(self, context):
        from . import cad_ui

        if self.timer is not None:
            context.window_manager.event_timer_remove(self.timer)
            self.timer = None
        if self.job is not None:
            self.job.cancel()
            self.job = None
        if self.draw_handle is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self.draw_handle, "WINDOW")
            self.draw_handle = None
        panel, self.viewport_panel = getattr(self, "viewport_panel", None), None
        if panel is not None:
            panel.close(context)
        try:
            _loop_lines.pop(self.area.as_pointer(), None)
            self.area.header_text_set(None)
            self.area.tag_redraw()
        except ReferenceError:
            pass
        if context.area == self.area:
            snapping.show_axis_cue(context)
            cad_ui.set_active_tool(context)

    def cancel(self, context):
        self.cleanup(context)

    # ----- engine previews -----
    def poll_job(self, context):
        if self.job is not None:
            if not self.job.ready():
                return
            job, key, self.job = self.job, self.job_key, None
            try:
                self.previews[key] = job.result()
            except (*curves.ERRORS, ReferenceError) as error:
                self.previews[key] = str(error)
            self.refresh(context, self.pixel)
        key = self.preview_key()
        if key is None or key in self.previews:
            return
        request = {"action": "LOOP_PREVIEW", "brep": key[1], "edge": key[2]}
        if key[3]:
            request["faces"] = list(key[3])
        self.job = start_engine_request(context, request)
        self.job_key = key
        if self.job is None:   # no warm engine (background, or busy): compute it now
            try:
                self.previews[key] = run_engine(context, request)
            except curves.ERRORS as error:
                self.previews[key] = str(error)
            self.refresh(context, self.pixel)

    def current_preview(self):
        key = self.preview_key()
        return self.previews.get(key) if key is not None else None

    def refresh(self, context, pixel=None):
        """Redraw the loop: under the pointer while hovering, at the panel's position once placed."""
        preview = self.current_preview()
        area = self.area.as_pointer()
        if not isinstance(preview, dict):
            _loop_lines.pop(area, None)
            self.middle = False
            snapping.show_axis_cue(context)
            if isinstance(preview, str):
                message = preview
            elif self.hover is not None or self.placed:
                message = ""
            elif self.mode == "SELECTED":
                message = "Hover one of the selected faces (Tab: whole Loop)"
            else:
                message = "No CAD face under the pointer"
            self.prompt(context, message)
            self.area.tag_redraw()
            return
        obj, _, _ = self.hover
        scale = millimeters_per_unit(context.scene)
        if not self.placed and pixel is not None:
            self.fraction = self.fraction_at(context, obj, preview, pixel, scale)
            self.position = self.fraction * 100
        fractions = loop_fractions(self.position / 100, self.cuts)
        lines = [[Vector(point) / scale for point in line]
                 for fraction in fractions for line in blended_lines(preview, fraction)]
        _loop_lines[area] = obj, viewport.geometry(context, obj), lines
        self.show_middle(context, obj, preview, scale)
        self.prompt(context)
        self.area.tag_redraw()

    def show_middle(self, context, obj, preview, scale):
        """Mark the snapped edge midpoint: the hovered face's one nearest the pointer."""
        point = None
        if self.middle and not self.placed and self.pixel is not None and self.hover is not None:
            row = min(range(len(preview["rows"])), key=lambda index: abs(preview["fractions"][index] - 0.5))
            lines = preview["rows"][row]
            faces = (preview.get("row_faces") or [[]] * (row + 1))[row]
            lines = [line for line, number in zip(lines, faces) if number == self.hover[1]] or lines
            ends = [obj.matrix_world @ (Vector(end) / scale) for line in lines for end in (line[0], line[-1])]
            shown = [((pixel - self.pixel).length, index) for index, end in enumerate(ends)
                     if (pixel := location_3d_to_region_2d(context.region, context.region_data, end)) is not None]
            if shown:
                point = ends[min(shown)[1]]
        snapping.show_axis_cue(context, point, "Edge Midpoint" if self.cuts == 1 else "Evenly Spaced")

    def fraction_at(self, context, obj, preview, pixel, scale):
        """The fraction whose loop passes through the pointer. On the hovered face the rows' lines lie side by
        side; the pointer is between the two whose signed screen distances change sign, and the fraction
        follows it linearly between them, so the loop slides smoothly instead of hopping between rows."""
        region, view, matrix = context.region, context.region_data, obj.matrix_world
        face = self.hover[1] if self.hover is not None else 0
        row_faces = preview.get("row_faces") or [[] for _ in preview["rows"]]
        signed = []
        for row, faces in zip(preview["rows"], row_faces):
            lines = [line for line, number in zip(row, faces) if number == face] or row
            best = None
            for line in lines:
                pixels = [location_3d_to_region_2d(region, view, matrix @ (Vector(point) / scale)) for point in line]
                for a, b in pairwise(pixels):
                    if a is None or b is None or (b - a).length_squared < 1e-12:
                        continue
                    closest = a.lerp(b, viewport.segment_fraction(pixel, a, b))
                    distance = (pixel - closest).length
                    if best is None or distance < abs(best):
                        side = (b - a).x * (pixel - a).y - (b - a).y * (pixel - a).x
                        best = distance if side >= 0 else -distance
            signed.append(best)
        fractions = preview["fractions"]
        reach = LOOP_SNAP_PIXELS * max(1, context.preferences.system.ui_scale)
        self.middle = not self.snap and snaps_to_middle(fractions, signed, reach)
        if self.middle:
            return 0.5
        fraction = None
        crossings = [(abs(one) + abs(two), index) for index, (one, two) in enumerate(pairwise(signed))
                     if one is not None and two is not None and (one >= 0) != (two >= 0)]
        if crossings:
            _, index = min(crossings)
            one, two = signed[index], signed[index + 1]
            fraction = fractions[index] + (fractions[index + 1] - fractions[index]) * one / (one - two)
        else:
            known = [(abs(value), index) for index, value in enumerate(signed) if value is not None]
            if known:
                fraction = fractions[min(known)[1]]
        if fraction is None:
            fraction = self.fraction
        if self.snap:
            fraction = round(fraction / LOOP_STEP) * LOOP_STEP
        return min(max(fraction, 0.001), 0.999)

    def face_under(self, context, pixel):
        """(body, face) nearest under the pointer, any face of any visible CAD body."""
        hits = [hit for obj in context.visible_objects if cad_interaction.is_body(obj)
                and (hit := cad_interaction.pick_surface(context, obj, context.region, context.region_data, pixel))]
        if not hits:
            return None
        _, obj, _, _, face = min(hits, key=lambda hit: hit[0])
        return obj, face

    def toggle_face(self, context, obj, face, pixel):
        model = viewport.geometry(context, obj)
        point = model.region_anchor(face)
        if point is None:
            return
        selection = context.window_manager.cad_workbench_selection
        cad_interaction.select_face(context, selection, obj, face, point, model.face_normal(face), True)
        faces = tuple(selection.face_indices) if selection.body == obj and selection.kind == "FACE" else ()
        self.selected = {obj.name: faces} if faces else {}
        self.mode = "SELECTED"
        self.hover = self.pick(context, pixel)
        self.poll_job(context)
        self.refresh(context, pixel)

    def pick(self, context, pixel):
        """(body, face, nearest edge of that face) under the pointer, or None."""
        region, view = context.region, context.region_data
        hits = []
        for obj in context.visible_objects:
            if not cad_interaction.is_body(obj):
                continue
            if self.mode == "SELECTED" and obj.name not in self.selected:
                continue
            hit = cad_interaction.pick_surface(context, obj, region, view, pixel)
            if hit is not None:
                hits.append(hit)
        if not hits:
            return None
        _, obj, _, _, face = min(hits, key=lambda hit: hit[0])
        if self.mode == "SELECTED" and face not in self.selected.get(obj.name, ()):
            return None
        model = viewport.geometry(context, obj)
        scale = max(1, context.preferences.system.ui_scale)
        reach = max(region.width, region.height) + 100 * scale
        nearest = min(viewport.nearby_edges(context, obj, model, pixel, reach, indices=model.face_edges[face - 1]),
                      key=lambda item: item[0], default=None)
        return None if nearest is None else (obj, face, nearest[1])

    # ----- events -----
    def modal(self, context, event):
        if self.handoff is not None:
            return self.hand_off(context)
        if (context.area != self.area or context.workspace != self.workspace or context.scene != self.scene):
            self.cleanup(context)
            return {"CANCELLED"}
        if event.type == "TIMER":
            self.poll_job(context)
            return {"PASS_THROUGH"}
        if self.placed:
            return self.modal_placed(context, event)
        result = viewport_dialog.forward(self, context, event)
        if result is not None:
            if {"FINISHED", "CANCELLED"} & result:
                self.cleanup(context)
            return result
        if event.value == "PRESS" and event.type in {"ESC", "RIGHTMOUSE"}:
            self.cleanup(context)
            return {"CANCELLED"}
        if context.region is None or context.region.type != "WINDOW" or context.region_data is None:
            return {"PASS_THROUGH"}
        pixel = Vector((event.mouse_x - context.region.x, event.mouse_y - context.region.y))
        self.snap = event.ctrl
        pressed = event.value == "PRESS" and not event.is_repeat
        if pressed and event.type in {"WHEELUPMOUSE", "WHEELDOWNMOUSE", "PAGE_UP", "PAGE_DOWN",
                                      "NUMPAD_PLUS", "NUMPAD_MINUS"} and not (event.ctrl or event.alt):
            step = 1 if event.type in {"WHEELUPMOUSE", "PAGE_UP", "NUMPAD_PLUS"} else -1
            self.cuts = min(max(self.cuts + step, 1), LOOP_MAX_CUTS)
            self.check(context)
            return {"RUNNING_MODAL"}
        if pressed and event.type == "TAB":
            self.mode = "LOOP" if self.mode == "SELECTED" else "SELECTED"
            self.check(context)
            return {"RUNNING_MODAL"}
        if event.type == "LEFTMOUSE":
            if event.value == "PRESS":
                self.pressed = True
                return {"RUNNING_MODAL"}
            if event.value == "RELEASE" and self.pressed:
                # Act on the release, so the panel opened by the click does not take it.
                self.pressed = False
                hit = self.face_under(context, pixel)
                if hit is not None and (event.shift or (
                        self.mode == "SELECTED" and hit[1] not in self.selected.get(hit[0].name, ()))):
                    # Shift-click picks faces for Selected Faces (and switches to it); in that mode a click
                    # on a face outside the selection adds it.
                    self.toggle_face(context, *hit, pixel)
                elif isinstance(self.current_preview(), dict):
                    self.place(context)
                return {"RUNNING_MODAL"}
        if event.type in {"MOUSEMOVE", "LEFT_CTRL", "RIGHT_CTRL"}:
            if 0 <= pixel.x < context.region.width and 0 <= pixel.y < context.region.height:
                hover, self.pixel = self.pick(context, pixel), pixel
                previous = self.current_preview()
                if (hover is not None and self.hover is not None and hover[0] == self.hover[0]
                        and isinstance(previous, dict) and hover[2] in previous.get("edges", ())
                        and any(hover[1] in faces for faces in previous.get("row_faces", ()))):
                    # Still on the same ring (the opposite side of a face, the next face): keep its start
                    # edge, so the loop slides on instead of flipping to a new ring.
                    hover = hover[0], hover[1], self.hover[2]
                self.hover = hover
                if hover is not None:
                    self.last_hover = hover
                self.poll_job(context)
                self.refresh(context, pixel)
            return {"PASS_THROUGH"}
        return {"PASS_THROUGH"}

    def place(self, context):
        self.placed = True
        if self.cuts == 1:
            self.position = self.fraction * 100
        if self.viewport_panel is not None:
            self.viewport_panel.close(context)
        self.viewport_panel = viewport_dialog.DialogPanel(context, self, "Loop Split")
        self.refresh(context)

    def modal_placed(self, context, event):
        from . import cad_ui

        panel = self.viewport_panel
        if (panel is not None and event.type == "LEFTMOUSE" and event.value == "PRESS" and context.region == panel.region
                and panel.pressed is None and panel.editing is None):
            mouse = Vector((event.mouse_x - context.region.x, event.mouse_y - context.region.y))
            if not cad_ui.inside_box(mouse, panel.layout(context)[0]):
                # A click in the view splits, like confirming Blender's loop cut.
                return panel.confirm(context)
        result = viewport_dialog.forward(self, context, event)
        return result if result is not None else {"PASS_THROUGH"}

    def check(self, context):
        if self.mode == "FREE":
            self.handoff = "FREE"
            # The hand-off runs on the next event; a timer tick comes within a few hundredths of a second.
            return True
        self.poll_job(context)
        self.refresh(context)
        return True

    def hand_off(self, context):
        """Free Line: switch to Split Face, on the face last under the pointer."""
        hover = self.hover or self.last_hover
        self.cleanup(context)
        selection = context.window_manager.cad_workbench_selection
        if hover is not None:
            obj, face, _ = hover
            model = viewport.geometry(context, obj)
            point = model.region_anchor(face)
            if point is not None:
                cad_interaction.select_face(context, selection, obj, face, point, model.face_normal(face), False)
        # With no face under the pointer Split Face starts by picking one.
        bpy.ops.cad_workbench.split_face("INVOKE_DEFAULT")
        return {"FINISHED"}

    def execute(self, context):
        hover, preview = self.hover, self.current_preview()
        if hover is None or not isinstance(preview, dict):
            self.cleanup(context)
            return {"CANCELLED"}
        source, _, edge = hover
        settings = {"loop": True, "edge": edge, "position": self.position / 100, "cuts": self.cuts}
        if faces := self.limit_faces(source):
            settings["faces"] = list(faces)
        settings["fractions"] = loop_fractions(settings["position"], settings["cuts"])
        self.cleanup(context)
        try:
            result = build_split(context, source, settings)
        except curves.ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        add_face_result(context, source, "CAD Loop Split", result, SPLIT_KEY, settings)
        return {"FINISHED"}


def register():
    bpy.utils.register_class(CADWORKBENCH_OT_loop_split)
    bpy.utils.register_class(CADWORKBENCH_OT_split_face)
    bpy.utils.register_class(CADWORKBENCH_OT_remove_face)
    bpy.utils.register_class(CADWORKBENCH_OT_remove_cut)


def unregister():
    _cut_lines.clear()
    _loop_lines.clear()
    bpy.utils.unregister_class(CADWORKBENCH_OT_remove_cut)
    bpy.utils.unregister_class(CADWORKBENCH_OT_remove_face)
    bpy.utils.unregister_class(CADWORKBENCH_OT_split_face)
    bpy.utils.unregister_class(CADWORKBENCH_OT_loop_split)
