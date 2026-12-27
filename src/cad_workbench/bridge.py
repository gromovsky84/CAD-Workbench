# SPDX-License-Identifier: GPL-3.0-or-later
"""Bridge Curve: a G0/G1/G2 curve joining two curves or CAD body edges, kept in history.

The bridge is a curve object (a Bezier stored as a trimmed-wire profile) whose settings and two sources live on
the object, so editing a source recomputes it and everything built from it."""

import json

import bpy
import gpu
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector

from . import BREP_KEY, cad_interaction, cad_matrix, curves, millimeters_per_unit, operation_preview, run_engine
from . import snapping, viewport, viewport_dialog


KEY = "cad_workbench_bridge"
SELECTION = "Select two curves or CAD edges to bridge (Shift-click the second one)."
SIDES = ("start", "end")
CONTINUITIES = (("G0", "G0", "Position only: the bridge meets the curve at a corner"),
                ("G1", "G1", "Tangent: the bridge leaves in the curve's direction"),
                ("G2", "G2", "Curvature: the bridge also matches how the curve bends"))
TANGENTS = (("EDGE", "Edge", "Continue along the edge or curve"),
            ("FACE", "Face", "Leave the edge across its face, in the face's tangent plane"))
TENSION_HELP = "How far the bridge keeps the end's direction before turning: 1 is natural, more is fuller"
HANDLE_RADIUS = 7   # pixels (times panel scale) that pick a viewport handle
_overlays = set()


def is_bridge(obj):
    return obj is not None and KEY in obj


def settings(obj):
    return json.loads(obj[KEY])


def body_edge_inputs(context):
    selected = context.window_manager.cad_workbench_selection
    bodies = {str(obj.session_uid): obj for obj in context.selected_objects if obj.get(BREP_KEY)}
    return [(bodies[uid], edge) for uid, edges in selected.edges_by_body.items() if uid in bodies for edge in edges]


def selection(context):
    """The bridge inputs: selected curves (edge 0) and picked body edges, the active one first."""
    if context.mode != "OBJECT":
        return []
    picked = [(obj, 0) for obj in context.selected_objects if curves.is_profile(obj)]
    picked.extend(body_edge_inputs(context))
    active = context.active_object
    picked.sort(key=lambda item: item[0] != active)
    return picked


def available(context):
    return context.mode == "OBJECT" and (len(selection(context)) == 2 or is_bridge(context.active_object))


def surface_edge(context, obj, edge):
    """True for a body edge on the open boundary of a surface (one face), where Face tangency is the natural
    default."""
    if not edge:
        return False
    model = viewport.geometry(context, obj)
    return (model is not None and edge not in model.seam_edges
            and sum(edge in edges for edges in model.face_edges) == 1)


def end_payload(context, obj, edge, config, side, pending=None):
    if obj is None:
        raise ValueError("A bridge source is missing.")
    index = SIDES.index(side)
    item = {"matrix": cad_matrix(context, obj), "edge": edge,
            "continuity": config["continuity"][index], "tension": config["tension"][index],
            "tangent": config["tangent"][index], "flip": config["flip"][index],
            "position": config["position"][index]}
    if edge:
        updated = (pending or {}).get(obj)
        item["brep"] = updated["brep"] if updated is not None else obj.get(BREP_KEY)
        if not item["brep"]:
            raise ValueError("A bridge source body has no geometry.")
    else:
        item["profile"] = curves.profile_payload(context, obj)
    return item


def request(context, sources, config, target=None, pending=None, *, samples=False):
    frame = None
    if target is not None:
        frame = cad_matrix(context, target, matrix=target.matrix_world.inverted_safe())
    return {"action": "BRIDGE_CURVE", "frame": frame, "samples": samples,
            "points": config.get("points", 0), "offsets": config.get("offsets", []),
            "ends": [end_payload(context, obj, edge, config, side, pending)
                     for (obj, edge), side in zip(sources, SIDES)]}


def display(result):
    return {key: result[key] for key in ("edges", "points") if key in result}


def store(context, obj, config, result):
    obj[curves.TRIMMED_KEY] = json.dumps(result["profile"])
    obj[KEY] = json.dumps({**config, "position": [round(value, 6) for value in result["positions"]]})
    viewport.remember(context, obj, display(result), curves.viewport_stamp(obj))


def sources_of(obj):
    return obj.cad_workbench_operand_a, obj.cad_workbench_operand_b


def rebuild(context, obj, pending, shift):
    """Recompute a bridge after a source changed (history rebuild). Edge numbers follow a rebuilt body."""
    from . import remap_step

    config = settings(obj)
    edges = list(config["edges"])
    for index, source in enumerate(sources_of(obj)):
        if edges[index] and source in pending:
            edges[index] = remap_step(context, source, {"edge": edges[index]}, pending, shift)["edge"]
    config = {**config, "edges": edges}
    result = run_engine(context, request(context, list(zip(sources_of(obj), edges)), config, obj, pending))
    store(context, obj, config, result)


def draw_overlay(operator):
    context = bpy.context
    panel = getattr(operator, "viewport_panel", None)
    if panel is None or context.area != panel.area or context.region != panel.region:
        return
    try:
        handles = operator.handles(context)
    except ReferenceError:
        return
    if not handles:
        return
    gpu.state.blend_set("ALPHA")
    s = panel.scale
    lines = [point for handle in handles if handle["line"] is not None for point in handle["line"]]
    if lines:
        shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
        batch = batch_for_shader(shader, "LINES", {"pos": [(*point, 0) for point in lines]})
        viewport.draw_polyline(shader, batch, (0.75, 0.8, 0.85, 0.7), 1.2 * s)
    shader = gpu.shader.from_builtin("POINT_UNIFORM_COLOR")
    hovered = operator.hovered
    for handle in handles:
        if handle["pixel"] is None:
            continue
        lit = handle["id"] == hovered or handle["id"] == getattr(operator, "dragging", None)
        color = {"TENSION": (0.45, 0.95, 0.5, 1), "POINT": (1.0, 0.72, 0.28, 1)}.get(handle["kind"], (0.55, 0.85, 1.0, 1))
        shader.bind()
        shader.uniform_float("color", (1, 1, 1, 1) if lit else color)
        gpu.state.point_size_set((10 if lit else 8) * s)
        batch_for_shader(shader, "POINTS", {"pos": [(*handle["pixel"], 0)]}).draw(shader)
    gpu.state.point_size_set(1)
    gpu.state.blend_set("NONE")


def tension_property(side):
    return FloatProperty(name=f"{side} Tension", description=TENSION_HELP, default=1.0, min=0.05, max=5.0,
                         soft_min=0.05, soft_max=5.0, precision=2, step=1)


def position_property(side):
    return FloatProperty(name=f"{side} Position", default=1.0, min=0.0, max=1.0, precision=3, step=1,
                         description="Where the bridge sits along its curve or edge, from its start (0) to its end (1)")


class CADWORKBENCH_OT_bridge_curve(bpy.types.Operator):
    bl_idname = "cad_workbench.bridge_curve"
    bl_label = "Bridge Curve"
    bl_description = ("Join two curves or CAD edges with a curve that meets them with G0, G1 or G2 continuity. "
                      "Shift-click the second curve or edge")
    bl_options = {"UNDO"}

    start_continuity: EnumProperty(name="Start", items=CONTINUITIES, default="G1")
    end_continuity: EnumProperty(name="End", items=CONTINUITIES, default="G1")
    start_tension: tension_property("Start")
    end_tension: tension_property("End")
    start_position: position_property("Start")
    end_position: position_property("End")
    start_tangent: EnumProperty(name="Start Tangent", items=TANGENTS)
    end_tangent: EnumProperty(name="End Tangent", items=TANGENTS)
    start_flip: BoolProperty(name="Start Flip", description="Leave the start the opposite way")
    end_flip: BoolProperty(name="End Flip", description="Arrive at the end from the opposite side")
    points: IntProperty(name="Points", default=0, min=0, max=16,
                        description="Free control points along the middle of the bridge, to drag in the viewport. "
                                    "The ends keep their G0/G1/G2 join and tension")
    offsets: StringProperty(options={"HIDDEN", "SKIP_SAVE"},
                            description="How far each free point was dragged from where it sits on the plain bridge (mm)")
    target: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    hovered = None

    @classmethod
    def poll(cls, context):
        # A History edit names its bridge in `target`, whatever is selected; a new bridge checks the selection
        # when it runs (the menu greys it out through available()).
        return context.mode == "OBJECT" and cad_interaction.in_workspace(context)

    # ----- settings -----
    def config(self):
        return {
            "edges": list(self.edges),
            "continuity": [getattr(self, f"{side}_continuity") for side in SIDES],
            "tension": [round(getattr(self, f"{side}_tension"), 4) for side in SIDES],
            "tangent": [getattr(self, f"{side}_tangent") for side in SIDES],
            "flip": [getattr(self, f"{side}_flip") for side in SIDES],
            "position": [round(getattr(self, f"{side}_position"), 6) for side in SIDES],
            "points": self.points,
            "offsets": self.point_offsets(),
        }

    def point_offsets(self):
        """The free points' offsets; a new number of points starts them on the plain bridge again."""
        try:
            offsets = json.loads(self.offsets) if self.offsets else []
        except ValueError:
            offsets = []
        if len(offsets) != self.points:
            offsets = [[0.0, 0.0, 0.0] for _ in range(self.points)]
            self.offsets = json.dumps(offsets)
        return offsets

    def load(self, config, *, keep_set=False):
        for index, side in enumerate(SIDES):
            for name in ("continuity", "tension", "tangent", "flip", "position"):
                prop = f"{side}_{name}"
                if not (keep_set and self.properties.is_property_set(prop)):
                    setattr(self, prop, config[name][index])
        if not (keep_set and self.properties.is_property_set("points")):
            self.points = config.get("points", 0)
            self.offsets = json.dumps(config.get("offsets", []))

    def prepare(self, context):
        """Find the bridge to edit, or make a new one from the selection. Returns an error text or None."""
        if not self.target and is_bridge(context.active_object) and len(selection(context)) != 2:
            self.target = context.active_object.name
        if self.target:
            obj = bpy.data.objects.get(self.target)
            if not is_bridge(obj):
                return "The bridge curve is missing."
            config = settings(obj)
            self.sources = [source.name if source else "" for source in sources_of(obj)]
            self.edges = list(config["edges"])
            self.load(config, keep_set=True)
            self.created = False
            return None
        picked = selection(context)
        if len(picked) != 2:
            return SELECTION
        self.sources = [obj.name for obj, _ in picked]
        self.edges = [edge for _, edge in picked]
        for (obj, edge), side in zip(picked, SIDES):
            if not self.properties.is_property_set(f"{side}_tangent"):
                setattr(self, f"{side}_tangent", "FACE" if surface_edge(context, obj, edge) else "EDGE")
        config = self.config()
        for index, side in enumerate(SIDES):
            if not self.properties.is_property_set(f"{side}_position"):
                config["position"][index] = None   # the engine starts from the nearest ends
        result = run_engine(context, request(context, self.inputs(), config, samples=True))
        obj = curves.create_profile(context, "CAD Bridge Curve", Matrix.Identity(4), wire=result["profile"],
                                    geometry=display(result))
        obj.cad_workbench_operand_a, obj.cad_workbench_operand_b = picked[0][0], picked[1][0]
        store(context, obj, config, result)
        self.start_position, self.end_position = result["positions"]
        cad_interaction.clear_selection(context)
        self.target, self.created, self.last = obj.name, True, result
        return None

    def inputs(self):
        return [(bpy.data.objects.get(name), edge) for name, edge in zip(self.sources, self.edges)]

    def spec(self):
        target = bpy.data.objects.get(self.target)
        if not is_bridge(target):
            raise ValueError("The bridge curve is missing.")
        return target, self.inputs(), self.config()

    # ----- run -----
    def invoke(self, context, event):
        try:
            error = self.prepare(context)
        except curves.ERRORS as failure:
            error = str(failure)
        if error:
            self.report({"ERROR"}, error)
            return {"CANCELLED"}
        if not viewport_dialog.available(context) or not operation_preview.available(context):
            return {"FINISHED"} if self.created else self.execute(context)
        target = bpy.data.objects[self.target]
        self.preview = operation_preview.OperationPreview(context, replace=(target,), matrix=target.matrix_world)
        if not hasattr(self, "last"):
            self.last = None
        self.check(context)
        self.overlay = bpy.types.SpaceView3D.draw_handler_add(draw_overlay, (self,), "WINDOW", "POST_PIXEL")
        _overlays.add(self.overlay)
        return viewport_dialog.start(self, context, "Bridge Curve")

    def check(self, context):
        if preview := getattr(self, "preview", None):
            try:
                target, sources, config = self.spec()
                preview.queue(request(context, sources, config, target, samples=True))
            except curves.ERRORS as error:
                preview.queue(None)
                preview.error = str(error)
        return True

    def execute(self, context):
        try:
            if not hasattr(self, "sources"):
                if error := self.prepare(context):
                    raise ValueError(error)
            target, sources, config = self.spec()
            built = request(context, sources, config, target, samples=True)
            preview = getattr(self, "preview", None)
            result = (preview.take(built, wait=True) if preview is not None else None) or run_engine(context, built)
            store(context, target, config, result)
            from . import rebuild_history

            rebuild_history(context, {}, changed_profiles={target: None})
            self.close_overlay()
            curves.select_curve(context, target)
        except curves.ERRORS as error:
            self.cancel(context)
            self.report({"ERROR"}, str(error))
            return {"FINISHED"} if getattr(self, "created", False) else {"CANCELLED"}
        return {"FINISHED"}

    def cancel(self, context):
        self.close_overlay()
        if preview := getattr(self, "preview", None):
            preview.close()

    def close_overlay(self):
        overlay = getattr(self, "overlay", None)
        if overlay in _overlays:
            bpy.types.SpaceView3D.draw_handler_remove(overlay, "WINDOW")
            _overlays.discard(overlay)
        self.overlay = None

    def modal(self, context, event):
        handled = self.drag_handles(context, event)
        if handled is not None:
            return handled
        result = viewport_dialog.forward(self, context, event) or {"CANCELLED"}
        if self.viewport_panel is None:
            self.close_overlay()
            if "CANCELLED" in result and getattr(self, "created", False):
                # Esc keeps the new bridge with the settings it was made with (one undo step).
                return {"FINISHED"}
        return result

    # ----- panel -----
    def draw(self, context):
        for side, title in zip(SIDES, ("Start", "End")):
            row = self.layout.row(align=True)
            row.label(text=title)
            row.prop(self, f"{side}_continuity", expand=True)
            row = self.layout.row(align=True)
            if getattr(self, f"{side}_continuity") != "G0":
                row.prop(self, f"{side}_tension", text="Tension")
            row.prop(self, f"{side}_position", text="Position")
            row = self.layout.row(align=True)
            if self.edges[SIDES.index(side)]:
                row.prop(self, f"{side}_tangent", expand=True)
            row.prop(self, f"{side}_flip", text="Flip")
        self.layout.prop(self, "points")
        if (preview := getattr(self, "preview", None)) and preview.error:
            self.layout.label(text=preview.error, icon="ERROR")

    def result(self):
        preview = getattr(self, "preview", None)
        if preview is not None and preview.result is not None and not preview.closed:
            self.last = preview.result
        return getattr(self, "last", None)

    def result_offsets(self):
        """The free-point offsets the shown result was built with (the preview may lag behind the panel)."""
        preview = getattr(self, "preview", None)
        completed = preview.completed if preview is not None and not preview.closed else None
        offsets = (completed or {}).get("offsets")
        return offsets if offsets is not None and len(offsets) == self.points else self.point_offsets()

    def viewport_badges(self, context):
        """G0/G1/G2 at each end: a click switches the continuity, a sideways drag sets the tension."""
        result = self.result()
        if not result:
            return []
        scale = millimeters_per_unit(context.scene)
        badges = []
        for side, end in zip(SIDES, result["bridge_ends"]):
            mode = getattr(self, f"{side}_continuity")
            badges.append((Vector(end["point"]) / scale, mode, (self, f"{side}_continuity"), ("G0", "G1", "G2"),
                           mode, (self, f"{side}_tension")))
        return badges

    # ----- viewport handles -----
    def handles(self, context):
        """Pixel positions of the drag handles: each end's point (slides along its source) and, for a G1/G2
        end, a tension point on the end's tangent line."""
        from bpy_extras.view3d_utils import location_3d_to_region_2d

        result = self.result()
        if not result or context.region_data is None:
            return []
        scale = millimeters_per_unit(context.scene)
        handles = []

        def pixel(point):
            return location_3d_to_region_2d(context.region, context.region_data, Vector(point) / scale)

        for index, (side, end) in enumerate(zip(SIDES, result["bridge_ends"])):
            base = pixel(end["point"])
            if base is None:
                continue
            handles.append({"id": (side, "POSITION"), "kind": "POSITION", "pixel": base, "line": None})
            if getattr(self, f"{side}_continuity") == "G0":
                continue
            reach = Vector(end["tangent"]) * result["chord"]
            tip = pixel(Vector(end["point"]) + reach * getattr(self, f"{side}_tension") / 3)
            far = pixel(Vector(end["point"]) + reach)
            if tip is not None and far is not None:
                handles.append({"id": (side, "TENSION"), "kind": "TENSION", "pixel": tip, "line": (base, tip),
                                "axis": (base, far)})
        inner = result.get("inner_points") or []
        if self.points and len(inner) == self.points:
            # The control polygon, so the free points read as a net to pull, then a handle on each free point.
            polygon = [pixel(point) for point in result["control_polygon"]]
            net = [point for a, b in zip(polygon, polygon[1:]) if a is not None and b is not None for point in (a, b)]
            if net:
                handles.append({"id": ("net", 0), "kind": "NET", "pixel": None, "line": net})
            for index, point in enumerate(inner):
                if (at := pixel(point)) is not None:
                    handles.append({"id": ("inner", index), "kind": "POINT", "pixel": at, "line": None,
                                    "point": Vector(point)})
        return handles

    def handle_at(self, context, mouse):
        reach = HANDLE_RADIUS * self.viewport_panel.scale
        # Tension handles first: at a short tangent they sit on top of the end point.
        handles = sorted((handle for handle in self.handles(context) if handle["pixel"] is not None),
                         key=lambda handle: handle["kind"] != "TENSION")
        near = [((handle["pixel"] - mouse).length, order, handle["id"]) for order, handle in enumerate(handles)]
        near = [item for item in near if item[0] <= reach]
        return min(near)[2] if near else None

    def over_panel(self, context, mouse):
        from . import cad_ui

        panel = self.viewport_panel
        box, widgets = panel.layout(context)
        return cad_ui.inside_box(mouse, box) or panel.badge_at(context, mouse) is not None

    def drag_handles(self, context, event):
        from . import cad_move

        panel = self.viewport_panel
        if panel is None or context.region != panel.region or context.region_data is None:
            return None
        dragging = getattr(self, "dragging", None)
        mouse = cad_move.pointer_position(context, event)
        if dragging is None:
            if event.type == "MOUSEMOVE":
                hovered = None if self.over_panel(context, mouse) else self.handle_at(context, mouse)
                if hovered != self.hovered:
                    self.hovered = hovered
                    panel.area.tag_redraw()
                return None
            if event.type == "LEFTMOUSE" and event.value == "PRESS" and not self.over_panel(context, mouse):
                picked = self.handle_at(context, mouse)
                if picked is not None:
                    self.dragging, self.drag_key = picked, object()
                    if picked[0] == "inner":
                        # Drag the free point in the view plane through where it is now.
                        found = next(item for item in self.handles(context) if item["id"] == picked)
                        offset = self.point_offsets()[picked[1]]
                        self.drag_start = found["point"], found["point"] - Vector(self.result_offsets()[picked[1]]), offset
                    return {"RUNNING_MODAL"}
            return None
        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            self.dragging = None
            panel.area.tag_redraw()
            return {"RUNNING_MODAL"}
        if event.type in {"RIGHTMOUSE", "ESC"} and event.value == "PRESS":
            self.dragging = None
            return None
        if event.type == "MOUSEMOVE":
            fine = snapping.fine_event(self, event, self.drag_key)
            self.drag_to(context, dragging, cad_move.pointer_position(context, fine))
            return {"RUNNING_MODAL"}
        return {"RUNNING_MODAL"} if event.type == "LEFTMOUSE" else None

    def drag_to(self, context, handle, mouse):
        from bpy_extras.view3d_utils import location_3d_to_region_2d

        side, kind = handle
        result = self.result()
        if not result:
            return
        if side == "inner":
            from . import cad_move

            point, base, _ = self.drag_start
            scale = millimeters_per_unit(context.scene)
            begin = location_3d_to_region_2d(context.region, context.region_data, point / scale)
            if begin is None:
                return
            moved = point + cad_move.view_plane_offset(context.region, context.region_data, begin, mouse,
                                                       point / scale) * scale
            offsets = self.point_offsets()
            offsets[kind] = [round(value, 5) for value in moved - base]
            self.offsets = json.dumps(offsets)
            self.viewport_panel.changed(context)
            return
        index = SIDES.index(side)
        if kind == "TENSION":
            found = next((item for item in self.handles(context) if item["id"] == handle), None)
            if found is None:
                return
            start, far = found["axis"]
            axis = far - start
            if axis.length_squared < 1:
                return
            share = (mouse - start).dot(axis) / axis.length_squared
            value = round(min(max(3 * share, 0.05), 5.0), 2)
            prop = f"{side}_tension"
        else:
            samples = result.get("samples") or []
            if index >= len(samples) or len(samples[index]) < 2:
                return
            scale = millimeters_per_unit(context.scene)
            points = [location_3d_to_region_2d(context.region, context.region_data, Vector(point) / scale)
                      for point in samples[index]]
            best = None
            for number, (a, b) in enumerate(zip(points, points[1:])):
                if a is None or b is None:
                    continue
                segment = b - a
                t = 0.0 if segment.length_squared < 1e-9 else min(max((mouse - a).dot(segment) / segment.length_squared, 0), 1)
                gap = (a + segment * t - mouse).length
                if best is None or gap < best[0]:
                    best = gap, (number + t) / (len(points) - 1)
            if best is None:
                return
            value = round(best[1], 4)
            prop = f"{side}_position"
        if abs(getattr(self, prop) - value) > 1e-6:
            setattr(self, prop, value)
            self.viewport_panel.changed(context)


CLASSES = (CADWORKBENCH_OT_bridge_curve,)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for overlay in _overlays:
        bpy.types.SpaceView3D.draw_handler_remove(overlay, "WINDOW")
    _overlays.clear()
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
