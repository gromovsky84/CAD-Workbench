# SPDX-License-Identifier: GPL-3.0-or-later
"""Build editable B-rep surfaces from sketches and sew matching shells."""

import json
import time

import blf
import bpy
import gpu
from bpy.props import BoolProperty, CollectionProperty, EnumProperty, FloatProperty, IntProperty, StringProperty
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Vector

from . import (
    BREP_KEY, SURFACE_KEY, apply_solid, cad_matrix, hide_history_source, placement,
    rebuild_history, run_engine, solid_payload, start_engine_request, with_origin,
)
from . import cad_interaction, curves, operation_preview, sketch_editor, snapping, viewport
from .sketch_ops import region_sources
from . import viewport_dialog


SURFACE_FEATURE = "cad_workbench_surface_feature"
FEATURES = {"LOFT": "Loft", "PATCH": "Patch", "SEW": "Sew Surfaces"}
SEW_SOLIDS = "Solid bodies stay separate: Sew Surfaces (J) joins only open surfaces. Use Union to merge solids."
LOFT_SELECTION = ("Select two sections for Loft. Shift-click to add edges, faces or curves, or a curve through the middle "
                  "of closed sections as their center line.")
PATCH_SELECTION = ("Select CAD edges or curves forming one closed boundary, or two open sides facing each other. "
                   "Alt-click an open edge to select its loop. In the panel, Shift-click curves to add guides")
QUAD_SIDES = (
    ("NATURAL", "Natural", "The free sides head straight for the other edge"),
    ("NORMAL", "Normal", "The free sides leave the selected edges square to them"),
    ("NEXT", "Next", "The free sides continue the next open edges of the bodies"),
    ("ADJACENT", "Adjacent", "The free sides run along the faces beside the selected edges, flush with them"),
)
CONTINUITIES = (("G0", "G0", "Position"), ("G1", "G1", "Tangency"), ("G2", "G2", "Curvature"))


def selection(context, kind):
    # Loft also works from a sketch in progress: its curves plus a shift-clicked body edge (the sketch is finished first).
    if context.mode != "OBJECT" or (kind != "LOFT" and sketch_editor.session(context) is not None):
        return []
    if kind == "SEW":
        return [(obj, 0) for obj in context.selected_objects if cad_interaction.is_body(obj)]
    selected = context.window_manager.cad_workbench_selection
    edge_groups = selected.edges_by_body
    sections = []
    for obj in context.selected_objects:
        if curves.is_profile(obj):
            sections.append((obj, 0))
        elif kind == "PATCH" and obj.get(BREP_KEY):
            sections.extend((obj, -index) for index in edge_groups.get(str(obj.session_uid), ()))
        elif kind == "LOFT" and obj.get(BREP_KEY):
            if selected.body == obj and selected.single_face:
                sections.append((obj, selected.index))
            elif edges := edge_groups.get(str(obj.session_uid), ()):
                # Several picked edges of one body (a Loft's side is an edge per segment): the Whole Side span
                # takes the side they lie on from the first one.
                sections.append((obj, -edges[0]))
            elif obj.get(curves.REGION_KEY):
                sections.append((obj, 1))
    return sections


def picked_edges(context, obj, face):
    """Every edge picked on a body section (the section itself names the first), or () for a single edge."""
    if face >= 0 or obj is None:
        return ()
    edges = tuple(context.window_manager.cad_workbench_selection.edges_by_body.get(str(obj.session_uid), ()))
    return edges if len(edges) > 1 and edges[0] == -face else ()


def available(context, kind):
    return len(selection(context, kind)) >= (1 if kind == "PATCH" else 2)


def ordered_sections(context):
    sections = selection(context, "LOFT")
    if len(sections) < 2:
        return sections
    centers = {item: section_center(context, *item) for item in sections}
    bodies = [centers[item] for item in sections if item[1]]
    direction = bodies[1] - bodies[0] if len(bodies) == 2 else Vector((0, 0, 0))
    if direction.length_squared > 1e-12:
        axis = max(range(3), key=lambda i: abs(direction[i]))
        if direction[axis] < 0:
            direction.negate()
        return sorted(sections, key=lambda item: (centers[item].dot(direction), item[0].name))
    axis = max(range(3), key=lambda i: max(point[i] for point in centers.values())
               - min(point[i] for point in centers.values()))
    return sorted(sections, key=lambda item: (centers[item][axis], item[0].name))


def input_polylines(context, obj, face):
    """World-space polylines of a Loft input: a curve's preview, or one picked body edge."""
    model = viewport.geometry(context, obj)
    if model is None:
        return []
    if face < 0:
        edges = [model.edges[-face - 1]] if -face <= len(model.edges) else []
    else:
        edges = model.edges
    return [[obj.matrix_world @ Vector(point) for point in edge] for edge in edges if len(edge) >= 2]


def polyline_gap(lines_a, lines_b):
    """The smallest distance between two sets of polylines (vertices against segments, both ways)."""
    from mathutils.geometry import intersect_point_line

    def vertex_gap(points, lines):
        best = float("inf")
        for line in lines:
            for a, b in zip(line, line[1:]):
                for point in points:
                    closest, factor = intersect_point_line(point, a, b)
                    closest = a if factor <= 0 else b if factor >= 1 else closest
                    best = min(best, (point - closest).length)
        return best

    points_a = [p for line in lines_a for p in line]
    points_b = [p for line in lines_b for p in line]
    return min(vertex_gap(points_a, lines_b), vertex_gap(points_b, lines_a))


def network_roles(context, items):
    """Split Loft inputs that form a curve network into (sections, guides), or None.

    In a network every section crosses every guide, and no two sections (or two guides) touch, so the inputs
    split into two such families. Body edges and faces are always sections; with only curves, the larger family
    is (or, on a tie, the family of the first input)."""
    if len(items) < 3 or any(face > 0 for _, face in items):
        return None
    lines = [input_polylines(context, *item) for item in items]
    if not all(lines):
        return None
    points = [p for group in lines for line in group for p in line]
    low = Vector([min(p[i] for p in points) for i in range(3)])
    high = Vector([max(p[i] for p in points) for i in range(3)])
    tolerance = max((high - low).length * 0.004, 1e-6)
    count = len(items)
    touch = [[i != j and polyline_gap(lines[i], lines[j]) <= tolerance for j in range(count)] for i in range(count)]
    color = [None] * count
    color[0] = 0
    pending = [0]
    while pending:
        i = pending.pop()
        for j in range(count):
            if touch[i][j]:
                if color[j] is None:
                    color[j] = 1 - color[i]
                    pending.append(j)
                elif color[j] == color[i]:
                    return None
    if None in color:
        return None
    families = [[i for i in range(count) if color[i] == side] for side in (0, 1)]
    if any(not touch[i][j] for i in families[0] for j in families[1]):
        return None
    bodies = {color[i] for i, (_, face) in enumerate(items) if face < 0}
    if len(bodies) > 1:
        return None
    if bodies:
        section_side = bodies.pop()
    else:
        section_side = 0 if len(families[0]) >= len(families[1]) else 1
    sections, guides = families[section_side], families[1 - section_side]
    if len(sections) < 2 or not guides:
        return None
    return [items[i] for i in sections], [items[i] for i in guides]


def center_role(context, items):
    """Split Loft inputs into (sections, center line) when one open curve comes with closed sections, or None: that
    curve cannot be a section of the same Loft, so it is the line the sections travel along."""
    lines = []
    for obj, face in items:
        if face == 0:
            try:
                if not curves.profile_payload(context, obj)["closed"]:
                    lines.append((obj, face))
            except curves.ERRORS:
                return None   # reported when the Loft is built
        elif face < 0:
            edge = input_polylines(context, obj, face)
            if not edge or (edge[0][0] - edge[0][-1]).length > 1e-5 * max((p - edge[0][0]).length for p in edge[0]):
                return None
    if len(lines) != 1 or len(items) < 3:
        return None
    return [item for item in items if item != lines[0]], lines[0]


def section_center(context, obj, face):
    model = viewport.geometry(context, obj)
    if model is not None:
        if face > 0:
            if (point := model.region_anchor(face)) is not None:
                return obj.matrix_world @ point
        else:
            points = model.edges[-face - 1] if -len(model.edges) <= face < 0 else model.points
            if points:
                center = sum(points, Vector((0, 0, 0))) / len(points)
                return obj.matrix_world @ center
    return obj.matrix_world.translation


def settings(obj):
    return json.loads(obj[SURFACE_FEATURE])


def is_loft(obj):
    return SURFACE_FEATURE in obj and settings(obj)["kind"] == "LOFT"


def loft_inputs(obj):
    for source in region_sources(obj):
        if source is not None:
            yield source
            if source.get(curves.REGION_KEY):
                yield from region_sources(source)


def surface_request(context, sources, config, pending=None, changed_profiles=None, *, target=None):
    pending = pending or {}
    changed_profiles = changed_profiles or {}
    kind = config["kind"]
    field = {"LOFT": "sections", "PATCH": "curves", "SEW": "surfaces"}[kind]
    items, body_numbers = [], {}
    for index, (obj, face) in enumerate(zip(sources, config["faces"], strict=True)):
        if obj is None:
            raise ValueError("A surface input is missing.")
        if kind != "SEW" and not face:
            items.append({"profile": curves.profile_payload(context, obj, changed_profiles.get(obj)),
                          "matrix": cad_matrix(context, obj)})
        else:
            result = pending.get(obj)
            if result is not None and result.get("empty"):
                raise ValueError(f"{obj.name} does not contain a usable surface.")
            if kind == "SEW" and (result["solid"] if result is not None else not obj.get(SURFACE_KEY)):
                raise ValueError("Select open surfaces to sew.")
            item = solid_payload(context, obj, result["brep"] if result is not None else None)
            if face < 0:
                item["edge"] = -face
                if kind == "LOFT" and config.get("edge_chain"):
                    item["chain"] = True   # the whole sheet side the picked edge lies on
                if kind == "LOFT" and len(picked := (config.get("edge_sets") or [[]] * (index + 1))[index]) > 1:
                    item["edges"] = list(picked)   # a chain of picked edges
                if kind == "PATCH":
                    item["body"] = body_numbers.setdefault(obj, len(body_numbers))
                    if "continuity" in config:
                        item["continuity"] = config["continuity"][index]
                    if "tension" in config:
                        item["tension"] = config["tension"][index]
            elif face:
                item["face"] = face
            items.append(item)
    request = {"action": kind, field: items, "ruled": config.get("ruled", False), "tangent": config.get("tangent", False)}
    if kind == "PATCH":
        request["join"] = config.get("join", False)
        if count := config.get("guide_count", 0):
            request["curves"], request["guides"] = items[:-count], items[-count:]
        if config.get("sides", "NATURAL") != "NATURAL":
            request["sides"] = config["sides"]
    elif kind == "LOFT":
        if count := config.get("guide_count", 0):
            request["sections"], request["guides"] = items[:-count], items[-count:]
            if config.get("center_line"):   # counted with the guides, last of them
                request["center_line"] = request["guides"].pop()
        if "continuity" in config:
            request["continuity"] = tuple(config["continuity"])
        if "tension" in config:
            request["tension"] = tuple(config["tension"])
        if "seam_smoothing" in config:
            request["seam_smoothing"] = config["seam_smoothing"]
    return with_origin(target, request)


def build(context, sources, config, pending=None, changed_profiles=None, *, target=None):
    return run_engine(context, surface_request(context, sources, config, pending, changed_profiles, target=target))


def consumed_sources(sources, config):
    if config["kind"] == "SEW":
        return tuple(dict.fromkeys(sources))
    if config["kind"] == "PATCH" and config.get("join"):
        return tuple(dict.fromkeys(obj for obj, face in zip(sources, config["faces"], strict=True) if face < 0))
    return ()


def apply(context, kind, sections, *, ruled=False, tangent=False, target=None):
    sources = [obj for obj, _ in sections]
    config = {"kind": kind, "faces": [face for _, face in sections], "ruled": ruled, "tangent": tangent}
    result = build(context, sources, config, target=target)
    return store_surface(context, sources, config, result, target)


def store_surface(context, sources, config, result, target):
    if target is None:
        kind = config["kind"]
        target = apply_solid(context, f"CAD {FEATURES[kind]}", result, center=True)
        for obj in consumed_sources(sources, config):
            hide_history_source(context, obj)
        cad_interaction.clear_selection(context)
    else:
        rebuild_history(context, {target: result})
    target.cad_workbench_region_sources.clear()
    for obj in sources:
        target.cad_workbench_region_sources.add().curve = obj
    target[SURFACE_FEATURE] = json.dumps(config)
    return target


def edge_middle(context, obj, index):
    """World point halfway along a CAD body's edge (1-based), for a viewport badge."""
    model = viewport.geometry(context, obj) if obj is not None else None
    if model is None or not 0 < index <= len(model.edges) or not model.edges[index - 1]:
        return None
    points = model.edges[index - 1]
    if len(points) % 2:
        middle = points[len(points) // 2]
    else:
        middle = (points[len(points) // 2 - 1] + points[len(points) // 2]) / 2
    return obj.matrix_world @ middle


CONTINUITY_NAMES = {"DEFAULT": "Auto", "G0": "G0", "G1": "G1", "G2": "G2"}
TENSION_HELP = ("How far the surface keeps to the face it continues before turning away (G1/G2): "
                "1 is natural, more is fuller, less turns sooner")


def tension_property(name, update=None):
    return FloatProperty(name=name, description=TENSION_HELP, default=1.0, min=0.25, max=3.0,
                         soft_min=0.25, soft_max=3.0, precision=2, step=1, update=update)


def guide_chosen(item, _context):
    if item.guide and item.center:
        item.center = False


def center_chosen(item, _context):
    if item.center and item.guide:
        item.guide = False


class CADWORKBENCH_PG_loft_section(bpy.types.PropertyGroup):
    source: StringProperty()
    face: IntProperty(name="Face")
    order: IntProperty(name="Order", min=1)
    guide: BoolProperty(name="Guide Curve", description="Use this curve along the loft instead of as a section",
                        update=guide_chosen)
    center: BoolProperty(name="Center Line", update=center_chosen,
                         description="The sections travel along this curve and the sides bend with it. It runs through "
                                     "the sections, not along their edges")
    edges: StringProperty(description="All picked edges of this body section, comma separated")


class CADWORKBENCH_OT_loft(bpy.types.Operator):
    bl_idname = "cad_workbench.loft"
    bl_label = "Loft"
    bl_description = "Create a CAD surface between curves, sketch regions, or a selected body edge or face"
    bl_options = {"UNDO"}

    ruled: BoolProperty(name="Ruled", description="Use straight transitions between consecutive sections")
    tangent: BoolProperty(name="Tangent to Faces (G1)", description="Match the adjacent faces at two open boundary edges")
    start_continuity: EnumProperty(name="Start", items=CONTINUITIES)
    end_continuity: EnumProperty(name="End", items=CONTINUITIES)
    start_tension: tension_property("Start Tension")
    end_tension: tension_property("End Tension")
    seam_smoothing: FloatProperty(
        name="Seam Smoothing", min=0.0, max=5.0, default=0.3, precision=2,
        description="Degrees a G1 Loft may lean off a side made of several faces, near their seams only, so the "
                    "seams leave no crease across it. 0 follows the faces exactly")
    edge_span: EnumProperty(name="Edges", items=(
        ("SIDE", "Whole Side", "Loft from the whole open side (or opening) a picked edge lies on"),
        ("EDGE", "Picked Edges", "Loft from the picked edges only (one edge, or a chain of them)"),
    ))
    target: StringProperty(options={"HIDDEN"})
    sections: CollectionProperty(type=CADWORKBENCH_PG_loft_section, options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def invoke(self, context, event):
        obj = bpy.data.objects.get(self.target) if self.target else None
        if not self.target and sketch_editor.session(context) is not None:
            picked = ordered_sections(context)
            if len(picked) < 2:
                self.report({"ERROR"}, LOFT_SELECTION)
                return {"CANCELLED"}
            center = center_role(context, picked)
            roles = network_roles(context, picked) if center is None else None
            guide_start = len(roles[0]) if roles else len(picked)
            if roles:
                picked = [*roles[0], *roles[1]]
            elif center:
                picked = [*center[0], center[1]]
            self.edge_span = "EDGE" if roles else "SIDE"
            names = [(source.name, face, picked_edges(context, source, face)) for source, face in picked]
            bpy.ops.cad_workbench.finish_sketch()
            self.sections.clear()
            for order, (name, face, edges) in enumerate(names, 1):
                item = self.sections.add()
                item.source, item.face, item.order = name, face, order
                item.edges = ",".join(map(str, edges))
                item.center = center is not None and order == len(names)
                item.guide = order > guide_start and not item.center
            return self.open_panel(context, None)
        if self.target:
            if obj is None or SURFACE_FEATURE not in obj or settings(obj)["kind"] != "LOFT":
                return {"CANCELLED"}
            config = settings(obj)
            sources = zip(region_sources(obj), config["faces"], strict=True)
            self.ruled = config["ruled"]
            legacy = ("G1", "G1") if config.get("tangent") else ("G0", "G0")
            self.start_continuity, self.end_continuity = config.get("continuity", legacy)
            self.start_tension, self.end_tension = config.get("tension", (1.0, 1.0))
            self.seam_smoothing = config.get("seam_smoothing", 0.3)
            self.edge_span = "SIDE" if config.get("edge_chain", False) else "EDGE"
            self.tangent = False
            guide_start = len(config["faces"]) - config.get("guide_count", 0)
            has_center = config.get("center_line", False)
            edge_sets = list(config.get("edge_sets", ()))
        else:
            sources = ordered_sections(context)
            guide_start = len(sources)
            center = center_role(context, sources)
            has_center = center is not None
            if has_center:
                sources = [*center[0], center[1]]
                self.edge_span = "SIDE"
            elif (roles := network_roles(context, sources)) is not None:
                # A curve network: the curves running across the sections become guides by themselves.
                sources = [*roles[0], *roles[1]]
                guide_start = len(roles[0])
                self.edge_span = "EDGE"
            else:
                self.edge_span = "SIDE"
            sources = list(sources)
            edge_sets = [picked_edges(context, source, face) for source, face in sources]
            if any(edge_sets):
                # Several picked edges are the side itself: a chain on a body whose whole side would differ.
                self.edge_span = "EDGE"
        self.sections.clear()
        sources = list(sources)   # editing hands them over one by one, and the last one is counted below
        for order, (source, face) in enumerate(sources, 1):
            item = self.sections.add()
            item.source, item.face, item.order = source.name if source else "", face, order
            item.edges = ",".join(map(str, edge_sets[order - 1])) if order <= len(edge_sets) else ""
            item.center = has_center and order == len(sources)
            item.guide = order > guide_start and not item.center
        if len(self.sections) < 2:
            self.report({"ERROR"}, LOFT_SELECTION)
            return {"CANCELLED"}
        return self.open_panel(context, obj)

    def open_panel(self, context, obj):
        self.from_dialog = True
        if operation_preview.available(context):
            self.preview = operation_preview.OperationPreview(
                context, replace=(obj,) if obj else (), matrix=placement(obj) if obj else None,
            )
            self.check(context)
        return (viewport_dialog.start(self, context, None)
                or context.window_manager.invoke_props_dialog(self, width=360))

    def check(self, context):
        if preview := getattr(self, "preview", None):
            try:
                target = bpy.data.objects.get(self.target) if self.target else None
                sources, config = self.build_spec(context, target)
                preview.queue(surface_request(context, sources, config, target=target))
            except curves.ERRORS as error:
                preview.queue(None)
                preview.error = str(error)
        return True

    def draw(self, context):
        sections = self.ordered()
        center = [item for item in self.sections if item.center]
        if not center and sections and sections[0].face < 0:
            row = self.layout.row(align=True)
            row.label(text="Start Edge")
            row.prop(self, "start_continuity", expand=True)
            if self.start_continuity != "G0":
                self.layout.prop(self, "start_tension", text="Start Tension")
        if not center and sections and sections[-1].face < 0:
            row = self.layout.row(align=True)
            row.label(text="End Edge")
            row.prop(self, "end_continuity", expand=True)
            if self.end_continuity != "G0":
                self.layout.prop(self, "end_tension", text="End Tension")
        if any(section.face < 0 for section in sections):
            row = self.layout.row(align=True)
            row.label(text="Edges")
            row.prop(self, "edge_span", expand=True)
            if self.edge_span == "SIDE" and not center and any(
                    section.face < 0 and mode != "G0" for section, mode in
                    ((sections[0], self.start_continuity), (sections[-1], self.end_continuity))):
                self.layout.prop(self, "seam_smoothing", text="Seam Smoothing (deg)")
        row = self.layout.row()
        row.enabled = not any(item.guide or item.center for item in self.sections) and self.start_continuity == self.end_continuity == "G0"
        row.prop(self, "ruled", text="Ruled (straight between sections)")
        for title, items in (("Sections", sections), ("Center Line", center), ("Guide Curves", self.guide_items())):
            if not items:
                continue
            box = self.layout.box()
            box.label(text=title)
            for section in items:
                # One row per input: its name, then its order and role, so it reads as one block.
                row = box.row(align=True)
                name = section.source or "Missing curve"
                row.label(text=f"{name} · Edge {-section.face}" if section.face < 0 else name, icon="CURVE_DATA")
                if not (section.guide or center):   # along a center line the sections stand in its own order
                    row.prop(section, "order", text="#")
                if section.face > 0:
                    row.prop(section, "face")
                elif section.face == 0:
                    row.prop(section, "guide", text="Guide")
                    row.prop(section, "center", text="Center")
        if (preview := getattr(self, "preview", None)) and preview.error:
            self.layout.label(text=preview.error, icon="ERROR")

    def viewport_badges(self, context):
        """G0/G1/G2 badges on the edges the Loft starts or ends at; a click switches the continuity and a drag
        sideways sets the tension of a G1/G2 end."""
        sections = self.ordered()
        badges = []
        if any(item.center for item in self.sections):
            return badges   # the ends of a Loft along a center line follow the line
        for section, prop, tension in ((sections[0] if sections else None, "start_continuity", "start_tension"),
                                       (sections[-1] if len(sections) > 1 else None, "end_continuity", "end_tension")):
            if section is not None and section.face < 0:
                point = edge_middle(context, bpy.data.objects.get(section.source), -section.face)
                if point is not None:
                    mode = getattr(self, prop)
                    badges.append((point, mode, (self, prop), ("G0", "G1", "G2"), mode, (self, tension)))
        return badges

    def toggle_input(self, context, event):
        """While the Loft panel is open, Shift-click on a curve in the viewport adds it to the Loft (a guide when
        it runs across the sections, the center line when it is the only open curve, else one more section at the end) or takes it out again. True when handled."""
        from . import cad_ui

        panel = getattr(self, "viewport_panel", None)
        if panel is None or context.region != panel.region or context.region_data is None or not self.sections:
            return False
        mouse = Vector((event.mouse_x - context.region.x, event.mouse_y - context.region.y))
        if cad_ui.inside_box(mouse, panel.layout(context)[0]) or panel.badge_at(context, mouse) is not None:
            return False
        exclude = {obj for obj in context.visible_objects if not curves.is_profile(obj)}
        hit = snapping.spatial_hit(context, event, active={"EDGE"}, exclude=exclude, include_source=True)
        obj = hit[3] if hit is not None else None
        if obj is None:
            return False
        existing = next((index for index, item in enumerate(self.sections) if item.source == obj.name), None)
        if existing is not None:
            if not (self.sections[existing].guide or self.sections[existing].center) and len(self.ordered()) <= 2:
                self.report({"INFO"}, "A Loft needs at least two sections.")
                return True
            self.sections.remove(existing)
            for order, item in enumerate(self.ordered(), 1):
                item.order = order
        else:
            current = [(bpy.data.objects.get(item.source), item.face) for item in self.ordered()]
            current += [(bpy.data.objects.get(item.source), 0) for item in self.guide_items()]
            whole = all(o is not None for o, _ in current)
            lined = any(item.center for item in self.sections)
            center = center_role(context, [*current, (obj, 0)]) if whole and not lined else None
            center = center is not None and center[1][0] == obj
            roles = network_roles(context, [*current, (obj, 0)]) if whole and not (lined or center) else None
            guide = not center and (roles is not None and any(o == obj for o, _ in roles[1])
                     or (roles is None and any(item.guide for item in self.sections)))
            if roles is not None:
                # The new curve made (or joined) a network: take its split for every input.
                guides = {o.name for o, _ in roles[1]}
                for item in self.sections:
                    item.guide = item.source in guides and item.face == 0
            item = self.sections.add()
            item.source, item.face = obj.name, 0
            item.guide, item.center = guide, center
            item.order = len(self.ordered()) if not (guide or center) else 1
            if roles is not None and any(section.face < 0 for section in self.sections):
                self.edge_span = "EDGE"   # a network runs between the picked edges themselves, as on opening
        self.check(context)
        panel.area.tag_redraw()
        return True

    def panel_highlight(self, data):
        """The curve of the Loft row under the pointer, outlined in the viewport."""
        return bpy.data.objects.get(getattr(data, "source", "") or "")

    def ordered(self):
        return sorted((item for item in self.sections if not (item.guide or item.center)), key=lambda item: item.order)

    def guide_items(self):
        return [item for item in self.sections if item.guide and not item.center]

    def build_spec(self, context, target):
        guides = []
        edge_sets = []
        center = False
        if self.sections:
            sections = [(bpy.data.objects.get(item.source), item.face) for item in self.ordered()]
            guides = [(bpy.data.objects.get(item.source), 0) for item in self.guide_items()]
            lines = [(bpy.data.objects.get(item.source), 0) for item in self.sections if item.center]
            if len(lines) > 1:
                raise ValueError("A Loft has one center line. Turn Center off on the other curves.")
            if lines and guides:
                raise ValueError("Use either a center line or guide curves in one Loft.")
            center = bool(lines)
            guides += lines
            edge_sets = [[int(value) for value in item.edges.split(",") if value] for item in self.ordered()]
        elif target is not None:
            saved = settings(target)
            sections = list(zip(region_sources(target), saved["faces"], strict=True))
            edge_sets = [list(value) for value in saved.get("edge_sets", ())]
            if count := saved.get("guide_count", 0):
                sections, guides = sections[:-count], sections[-count:]
            center = saved.get("center_line", False)
        else:
            sections = ordered_sections(context)
            if (roles := center_role(context, sections)) is not None:
                sections, guides, center = roles[0], [roles[1]], True
            edge_sets = [list(picked_edges(context, obj, face)) for obj, face in sections]
        if len(sections) < 2:
            raise ValueError(LOFT_SELECTION)
        modes = ["G1", "G1"] if self.tangent else [self.start_continuity, self.end_continuity]
        if not self.tangent:
            modes = [mode if face < 0 else "G0" for mode, (_, face) in zip(modes, (sections[0], sections[-1]))]
        if center:
            modes = ["G0", "G0"]   # the sides leave the sections along the line
        all_inputs = [*sections, *guides]
        sources = tuple(obj for obj, _ in all_inputs)
        config = {"kind": "LOFT", "faces": [face for _, face in all_inputs], "guide_count": len(guides),
                  "ruled": self.ruled, "continuity": modes,
                  "tension": [round(self.start_tension, 4), round(self.end_tension, 4)],
                  "seam_smoothing": round(self.seam_smoothing, 4),
                  "edge_chain": self.edge_span == "SIDE"}
        if center:
            config["center_line"] = True
        edge_sets = (edge_sets + [[]] * len(all_inputs))[:len(all_inputs)]
        if any(len(edges) > 1 for edges in edge_sets):
            config["edge_sets"] = edge_sets
        return sources, config

    def execute(self, context):
        target = bpy.data.objects.get(self.target) if self.target else None
        try:
            if self.target and (target is None or not is_loft(target)):
                raise ValueError("The Loft to edit is no longer available.")
            sources, config = self.build_spec(context, target)
            if getattr(self, "from_dialog", False) and context.window is not None and context.area is not None:
                return self.start_calculation(context, sources, config, target)
            store_surface(context, sources, config, build(context, sources, config, target=target), target)
        except curves.ERRORS as error:
            self.cancel(context)
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}

    def start_calculation(self, context, sources, config, target):
        from . import cad_ui

        self.sources, self.config = sources, config
        self.request = surface_request(context, self.sources, self.config, target=target)
        self.output = target
        self.previous_brep = target[BREP_KEY] if target else None
        self.area = context.area
        self.workspace, self.scene = context.workspace, context.scene
        self.job = None
        self.queued = time.monotonic()
        self.timer = context.window_manager.event_timer_add(0.05, window=context.window)
        last = len(sources) - 1 - config["guide_count"]
        self.ends = [(side, sources[index], config["faces"][index])
                     for side, index in enumerate((0, last)) if config["faces"][index] < 0]
        self.preview = getattr(self, "preview", None)
        self.handle = None
        self.pick_guides = False
        # Continuity and guides are set in the Loft panel, so after OK the Loft is built as soon as it is ready.
        self.adjusting = False
        self.confirm_pending = not self.adjusting
        if self.preview is not None:
            self.preview.queue(self.request)
        if self.adjusting:
            self.handle = bpy.types.SpaceView3D.draw_handler_add(self.draw_controls, (), "WINDOW", "POST_PIXEL")
        self.update_header()
        cad_ui.set_active_tool(context, "Loft")
        viewport_dialog.add_modal_handler(self, context)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if (event.type == "LEFTMOUSE" and event.value == "PRESS" and event.shift
                and self.toggle_input(context, event)):
            return {"RUNNING_MODAL"}
        if (panel_result := viewport_dialog.forward(self, context, event)) is not None:
            return panel_result
        if (context.workspace != self.workspace or context.scene != self.scene or context.area != self.area
                or (event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS")):
            self.cancel(context)
            return {"CANCELLED"}
        if self.preview is not None:
            return self.preview_modal(context, event)
        if event.type != "TIMER":
            if event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE", "MIDDLEMOUSE", "WHEELUPMOUSE",
                              "WHEELDOWNMOUSE", "TRACKPADPAN", "TRACKPADZOOM"}:
                return {"PASS_THROUGH"}
            return {"RUNNING_MODAL"}
        try:
            if self.job is None:
                self.job = start_engine_request(context, self.request)
                if self.job is None and time.monotonic() - self.queued > 30:
                    raise ValueError("The CAD engine is still busy. Try Loft again.")
                return {"RUNNING_MODAL"}
            if not self.job.ready():
                if time.monotonic() - self.job.started > 30:
                    raise ValueError("Loft exceeded the CAD engine time limit.")
                return {"RUNNING_MODAL"}
            job, self.job = self.job, None
            result = job.result()
            if surface_request(context, self.sources, self.config, target=self.output) != self.request or (
                self.output is not None and self.output.get(BREP_KEY) != self.previous_brep
            ):
                raise ValueError("A Loft input changed during calculation. Run Loft again.")
            store_surface(context, self.sources, self.config, result, self.output)
        except (*curves.ERRORS, ReferenceError) as error:
            self.cancel(context)
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.cancel(context)
        return {"FINISHED"}

    def control_boxes(self, context):
        scale = max(1.0, context.preferences.system.ui_scale)
        for side, obj, face in self.ends:
            center = section_center(context, obj, face)
            pixel = location_3d_to_region_2d(context.region, context.region_data, center)
            if pixel is not None:
                yield side, (pixel.x - 16 * scale, pixel.y + 6 * scale, 32 * scale, 23 * scale)

    def guide_button(self, context):
        scale = max(1.0, context.preferences.system.ui_scale)
        return 15 * scale, 53 * scale, 123 * scale, 24 * scale

    def draw_controls(self):
        from . import cad_ui

        context = bpy.context
        if context.area != self.area or context.region_data is None:
            return
        scale = max(1.0, context.preferences.system.ui_scale)
        fill = gpu.shader.from_builtin("UNIFORM_COLOR")
        lines = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
        count = self.config["guide_count"]
        blend = gpu.state.blend_get()
        gpu.state.blend_set("ALPHA")
        try:
            for obj in self.sources[-count:] if count else ():
                model = viewport.geometry(context, obj)
                if model is not None:
                    for edge in model.edges:
                        pixels = [location_3d_to_region_2d(context.region, context.region_data, obj.matrix_world @ p) for p in edge]
                        if len(pixels) >= 2 and all(p is not None for p in pixels):
                            cad_ui.draw_dock_lines(lines, [pixels], 0, 0, 1, (0.70, 0.57, 1, 1))
            blf.size(0, 12 * scale)
            blf.color(0, 0.9, 0.95, 1.0, 1.0)
            for side, (x, y, width, height) in self.control_boxes(context):
                label = self.config["continuity"][side]
                cad_ui.rounded_rect(fill, x, y, width, height, 5 * scale, cad_ui.ui_color("button"))
                blf.position(0, x + (width - blf.dimensions(0, label)[0]) / 2, y + 6 * scale, 0)
                blf.draw(0, label)
            x, y, width, height = self.guide_button(context)
            color = cad_ui.ui_color("active") if self.pick_guides else cad_ui.ui_color("button")
            cad_ui.rounded_rect(fill, x, y, width, height, 5 * scale, color)
            blf.position(0, x + 10 * scale, y + 6 * scale, 0)
            blf.draw(0, f"Guide Curves ({count})")
        finally:
            gpu.state.blend_set(blend)

    def toggle_guide_mode(self):
        self.pick_guides = not self.pick_guides
        self.update_header()
        self.area.tag_redraw()

    def update_header(self):
        if self.preview is not None and self.preview.error:
            prompt = f"Loft · {self.preview.error}"
        elif self.preview is None or self.preview.completed != self.request:
            prompt = "Loft · Updating preview · Esc cancels"
        elif self.pick_guides:
            prompt = "Loft · Click curves to add or remove guides · G returns to ends"
        else:
            prompt = "Loft · Click an end label · G picks guides · Enter confirms"
        if getattr(self, "header", None) != prompt:
            self.header = prompt
            self.area.header_text_set(prompt)

    def pick_guide(self, context, event):
        exclude = {obj for obj in context.visible_objects if not curves.is_profile(obj)}
        hit = snapping.spatial_hit(context, event, active={"EDGE"}, exclude=exclude, include_source=True)
        if hit is None or hit[3] is None:
            return
        obj = hit[3]
        sources, faces = list(self.sources), list(self.config["faces"])
        count = self.config["guide_count"]
        sections = len(sources) - count
        if obj in sources and sources.index(obj) >= sections:
            index = sources.index(obj)
            del sources[index]
            del faces[index]
            count -= 1
        elif obj not in sources:
            sources.append(obj)
            faces.append(0)
            count += 1
        else:
            self.report({"INFO"}, "This curve is already a Loft section. Change its role in Loft Settings.")
            return
        self.sources = tuple(sources)
        self.config.update(faces=faces, guide_count=count)
        self.request = surface_request(context, self.sources, self.config, target=self.output)
        self.preview.queue(self.request)
        self.confirm_pending = False
        self.update_header()
        self.area.tag_redraw()

    def preview_modal(self, context, event):
        from . import cad_ui

        try:
            if event.type == "TIMER":
                if self.preview.closed:
                    self.cancel(context)
                    return {"CANCELLED"}
                if self.confirm_pending and self.preview.completed == self.request:
                    if self.preview.error:
                        self.confirm_pending = False
                        if not self.adjusting:
                            raise ValueError(self.preview.error)
                    elif self.preview.result is not None:
                        return self.finish_preview(context)
                self.update_header()
                return {"RUNNING_MODAL"}
            if self.adjusting and event.value == "PRESS" and event.type == "G":
                self.toggle_guide_mode()
                return {"RUNNING_MODAL"}
            if self.adjusting and event.value == "PRESS" and event.type == "LEFTMOUSE" and context.region_data is not None:
                pixel = (event.mouse_x - context.region.x, event.mouse_y - context.region.y)
                if cad_ui.inside_box(pixel, self.guide_button(context)):
                    self.toggle_guide_mode()
                    return {"RUNNING_MODAL"}
                if self.pick_guides:
                    self.pick_guide(context, event)
                    return {"RUNNING_MODAL"}
                for side, bounds in self.control_boxes(context):
                    if cad_ui.inside_box(pixel, bounds):
                        modes = [key for key, _, _ in CONTINUITIES]
                        current = self.config["continuity"][side]
                        self.config["continuity"][side] = modes[(modes.index(current) + 1) % len(modes)]
                        self.request = surface_request(context, self.sources, self.config, target=self.output)
                        self.preview.queue(self.request)
                        self.confirm_pending = False
                        self.update_header()
                        self.area.tag_redraw()
                        break
                return {"RUNNING_MODAL"}
            if event.value == "PRESS" and event.type in {"RET", "NUMPAD_ENTER"}:
                if self.preview.completed != self.request or self.preview.result is None:
                    self.confirm_pending = not self.preview.error
                    return {"RUNNING_MODAL"}
                return self.finish_preview(context)
        except (*curves.ERRORS, ReferenceError) as error:
            self.cancel(context)
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"PASS_THROUGH"}

    def finish_preview(self, context):
        if surface_request(context, self.sources, self.config, target=self.output) != self.request or (
                self.output is not None and self.output.get(BREP_KEY) != self.previous_brep
        ):
            raise ValueError("A Loft input changed. Run Loft again.")
        store_surface(context, self.sources, self.config, self.preview.result, self.output)
        self.cancel(context)
        return {"FINISHED"}

    def cancel(self, context):
        from . import cad_ui

        if (preview := getattr(self, "preview", None)) is not None:
            preview.close()
            self.preview = None
        if getattr(self, "timer", None) is None:
            return
        context.window_manager.event_timer_remove(self.timer)
        self.timer = None
        if self.handle is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self.handle, "WINDOW")
            self.handle = None
        if self.job is not None:
            self.job.cancel()
            self.job = None
        try:
            self.area.header_text_set(None)
            if context.area == self.area:
                cad_ui.set_active_tool(context)
        except ReferenceError:
            pass


class CADWORKBENCH_PG_patch_boundary(bpy.types.PropertyGroup):
    source: StringProperty()
    index: IntProperty()
    supported: BoolProperty()
    continuity: EnumProperty(
        name="Continuity", items=(("DEFAULT", "Auto", "Use the overall continuity above"), *CONTINUITIES),
        default="DEFAULT",
    )
    tension: tension_property("Tension")


class CADWORKBENCH_PG_patch_guide(bpy.types.PropertyGroup):
    source: StringProperty()
    use: BoolProperty(name="Use", default=True, description="Shape the Patch with this guide curve")


def patch_runs(context, sections):
    """How the Patch inputs connect, from their viewport polylines: a list of (closed, input numbers) per run of
    touching inputs, or None when an input has no preview yet."""
    lines = [input_polylines(context, obj, index if index < 0 else 0) if obj is not None else []
             for obj, index in sections]
    if not all(lines):
        return None
    points = [p for group in lines for line in group for p in line]
    low = Vector([min(p[i] for p in points) for i in range(3)])
    high = Vector([max(p[i] for p in points) for i in range(3)])
    tolerance = max((high - low).length * 0.002, 1e-6)
    ends = []   # (input number, point) for each polyline end
    for number, group in enumerate(lines):
        for line in group:
            ends += [(number, line[0]), (number, line[-1])]
    parent = list(range(len(ends)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(ends)):
        for j in range(i + 1, len(ends)):
            if ends[i][0] == ends[j][0] and j == i + 1 and i % 2 == 0:
                parent[root(i)] = root(j)   # the two ends of one polyline
            elif (ends[i][1] - ends[j][1]).length <= tolerance:
                parent[root(i)] = root(j)
    runs = {}
    for i, (number, point) in enumerate(ends):
        runs.setdefault(root(i), []).append(i)
    result = []
    for members in runs.values():
        # A run is closed when every end meets another end.
        loose = sum(1 for i in members
                    if not any(j != i and (ends[i][1] - ends[j][1]).length <= tolerance for j in members))
        result.append((loose == 0, sorted({ends[i][0] for i in members})))
    return result


def patch_tension_changed(operator, context):
    """The overall Tension sets every edge's; an edge can then be tuned on its own (its row or a badge drag)."""
    for item in operator.boundary:
        if item.tension != operator.tension:
            item.tension = operator.tension


class CADWORKBENCH_OT_patch(viewport_dialog.ViewportDialog, bpy.types.Operator):
    bl_idname = "cad_workbench.patch"
    bl_label = "Patch"
    bl_description = PATCH_SELECTION
    bl_options = {"UNDO"}

    join: BoolProperty(name="Join", default=True, description="Sew the patch into the open CAD bodies")
    continuity: EnumProperty(name="Continuity", items=CONTINUITIES, default="G0")
    tension: tension_property("Tension", patch_tension_changed)
    sides: EnumProperty(name="Boundary", items=QUAD_SIDES, default="ADJACENT",
                        description="Quad Sided: how the two free sides between the selected edges run")
    boundary: CollectionProperty(type=CADWORKBENCH_PG_patch_boundary, options={"SKIP_SAVE"})
    guides: CollectionProperty(type=CADWORKBENCH_PG_patch_guide, options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return available(context, "PATCH")

    def invoke(self, context, event):
        self.boundary.clear()
        self.guides.clear()
        for obj, index in selection(context, "PATCH"):
            item = self.boundary.add()
            item.source, item.index = obj.name, index
            item.supported = self.has_support(context, obj, index)
            item.tension = self.tension
        runs = patch_runs(context, [(context.scene.objects.get(item.source), item.index) for item in self.boundary])
        # Two runs that do not close by themselves: Patch draws the free sides between them (Quad Sided).
        self.quad = "" if runs is None or len(runs) != 2 else "OPENINGS" if all(c for c, _ in runs) else (
            "SIDES" if not any(c for c, _ in runs) else "")
        if operation_preview.available(context):
            self.preview = operation_preview.OperationPreview(context)
            self.check(context)
        return (viewport_dialog.start(self, context, None)
                or context.window_manager.invoke_props_dialog(self, width=400))

    @staticmethod
    def has_support(context, obj, index):
        if index >= 0:
            return False
        model = viewport.geometry(context, obj)
        return (model is not None and -index not in model.seam_edges
                and sum(-index in edges for edges in model.face_edges) == 1)

    @staticmethod
    def can_join(sections):
        bodies = [obj for obj, index in sections if index < 0]
        return bool(bodies) and all(obj is not None and obj.get(SURFACE_KEY) for obj in bodies)

    def draw(self, context):
        sections = [(context.scene.objects.get(item.source), item.index) for item in self.boundary]
        row = self.layout.row()
        row.enabled = self.can_join(sections)
        row.prop(self, "join")
        row = self.layout.row()
        row.enabled = any(item.supported for item in self.boundary)
        row.prop(self, "continuity", expand=True)
        if any(item.supported and self.edge_mode(item) != "G0" for item in self.boundary):
            self.layout.prop(self, "tension")
        quad = getattr(self, "quad", "")
        if quad == "SIDES":
            viewport_dialog.note(self.layout, "Patch draws the two free sides", icon="MOD_LATTICE", role="Quad Sided")
            self.layout.label(text="Boundary")
            self.layout.row(align=True).prop(self, "sides", expand=True)
        elif quad == "OPENINGS":
            viewport_dialog.note(self.layout, "A surface between the two openings", icon="MOD_LATTICE", role="Quad Sided")
        # Guide curves: Shift-click a curve in the viewport (the panel lists them once there are any).
        if self.guides:
            box = self.layout.box()
            box.label(text=f"Guide Curves ({len(self.guides)})")
        for guide in self.guides:
            row = box.row(align=True)
            row.label(text=guide.source or "Missing curve", icon="CURVE_DATA")
            row.prop(guide, "use", text="Use")
        if any(item.supported for item in self.boundary):
            box = self.layout.box()
            box.label(text="Boundary Edges")
            for item in self.boundary:
                if item.supported:
                    row = box.row(align=True)
                    single = len({other.source for other in self.boundary}) == 1
                    row.label(text=f"Edge {-item.index}" if single else f"{item.source} / Edge {-item.index}")
                    row.prop(item, "continuity", text="")
                    if self.edge_mode(item) != "G0":
                        row.prop(item, "tension", text="T")
        if (preview := getattr(self, "preview", None)) and preview.error:
            self.layout.label(text=preview.error, icon="ERROR")

    def edge_mode(self, item):
        return self.continuity if item.continuity == "DEFAULT" else item.continuity

    def viewport_badges(self, context):
        """A continuity badge on each Patch edge that borders a face; a click switches G0/G1/G2 and a drag
        sideways sets that edge's tension."""
        badges = []
        for item in self.boundary:
            if item.supported and (point := edge_middle(context, context.scene.objects.get(item.source),
                                                        -item.index)) is not None:
                # The badge shows what the edge gets (an Auto edge follows the overall setting); Auto itself
                # stays in the panel row.
                effective = self.edge_mode(item)
                badges.append((point, effective, (item, "continuity"), ("G0", "G1", "G2"), effective,
                               (item, "tension")))
        return badges

    def build_spec(self, context):
        if self.boundary:
            sections = [(context.scene.objects.get(item.source), item.index) for item in self.boundary]
            modes = [self.edge_mode(item) if item.supported else "G0" for item in self.boundary]
            tensions = [round(item.tension, 4) for item in self.boundary]
        else:
            sections = selection(context, "PATCH")
            modes = [self.continuity if self.has_support(context, obj, index) else "G0" for obj, index in sections]
            tensions = [round(self.tension, 4)] * len(sections)
        if not sections or any(obj is None for obj, _ in sections):
            raise ValueError(PATCH_SELECTION)
        guides = [(context.scene.objects.get(item.source), 0) for item in self.guides if item.use]
        if any(obj is None for obj, _ in guides):
            raise ValueError("A Patch guide curve is missing.")
        sources, indices = zip(*sections, *guides)
        config = {"kind": "PATCH", "faces": indices, "continuity": modes, "tension": tensions,
                  "join": self.join and self.can_join(sections)}
        if guides:
            config["guide_count"] = len(guides)
        if getattr(self, "quad", "") == "SIDES":
            config["sides"] = self.sides
        return sources, config

    def modal(self, context, event):
        if (event.type == "LEFTMOUSE" and event.value == "PRESS" and event.shift
                and self.toggle_guide(context, event)):
            return {"RUNNING_MODAL"}
        return super().modal(context, event)

    def toggle_guide(self, context, event):
        """While the Patch panel is open, Shift-click on a curve in the viewport makes it a guide curve the
        surface passes through, or takes it out again. True when handled."""
        from . import cad_ui

        panel = getattr(self, "viewport_panel", None)
        if panel is None or context.region != panel.region or context.region_data is None:
            return False
        mouse = Vector((event.mouse_x - context.region.x, event.mouse_y - context.region.y))
        if cad_ui.inside_box(mouse, panel.layout(context)[0]) or panel.badge_at(context, mouse) is not None:
            return False
        exclude = {obj for obj in context.visible_objects if not curves.is_profile(obj)}
        hit = snapping.spatial_hit(context, event, active={"EDGE"}, exclude=exclude, include_source=True)
        obj = hit[3] if hit is not None else None
        if obj is None:
            return False
        existing = next((index for index, item in enumerate(self.guides) if item.source == obj.name), None)
        if existing is not None:
            self.guides.remove(existing)
        elif any(item.source == obj.name for item in self.boundary):
            self.report({"INFO"}, "This curve is part of the Patch boundary.")
            return True
        else:
            self.guides.add().source = obj.name
        self.check(context)
        panel.area.tag_redraw()
        return True

    def panel_highlight(self, data):
        """The guide curve of the row under the pointer, outlined in the viewport."""
        return bpy.data.objects.get(getattr(data, "source", "") or "")

    def check(self, context):
        if preview := getattr(self, "preview", None):
            try:
                sources, config = self.build_spec(context)
                preview.replace = frozenset(obj.session_uid for obj in consumed_sources(sources, config))
                preview.queue(surface_request(context, sources, config))
            except curves.ERRORS as error:
                preview.queue(None)
                preview.error = str(error)
        return True

    def cancel(self, context):
        if preview := getattr(self, "preview", None):
            preview.close()

    def execute(self, context):
        try:
            sources, config = self.build_spec(context)
            request = surface_request(context, sources, config)
            preview = getattr(self, "preview", None)
            result = preview.take(request, wait=True) if preview else None
            store_surface(context, sources, config, result or run_engine(context, request), None)
        except curves.ERRORS as error:
            self.cancel(context)
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


class CADWORKBENCH_OT_sew_surfaces(bpy.types.Operator):
    bl_idname = "cad_workbench.sew_surfaces"
    bl_label = "Sew Surfaces"
    bl_description = "Select open CAD bodies whose boundary edges already meet and sew them into one shell"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        if available(context, "SEW"):
            return True
        cls.poll_message_set("Select at least two open CAD bodies with matching boundaries")
        return False

    def execute(self, context):
        sections = selection(context, "SEW")
        if any(not obj.get(SURFACE_KEY) for obj, _ in sections):
            self.report({"ERROR"}, SEW_SOLIDS)
            return {"CANCELLED"}
        try:
            apply(context, "SEW", sections)
        except curves.ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


CLASSES = (CADWORKBENCH_PG_loft_section, CADWORKBENCH_OT_loft, CADWORKBENCH_PG_patch_boundary,
           CADWORKBENCH_PG_patch_guide, CADWORKBENCH_OT_patch, CADWORKBENCH_OT_sew_surfaces)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
