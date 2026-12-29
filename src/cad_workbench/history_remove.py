# SPDX-License-Identifier: GPL-3.0-or-later
"""Delete history steps and their dependent CAD results, or reconnect compatible steps."""

import json

import bpy
from bpy.props import BoolProperty, IntProperty, StringProperty

from . import (
    BREP_KEY, FACE_TYPES_KEY, FILLET_FACES_KEY, HISTORY_HIDDEN_KEY, JUNCTIONS_KEY, PREVIEW_HINTS_KEY, SURFACE_KEY,
    ACCEPTED_BOOLEAN_KEY, BOOLEAN_KEY, FROZEN_KEY, ORIGIN_KEY,
    cad_mode, chamfers, curves,
    direct, direct_features, direct_steps, face_tools, follow_source_origin, history_inputs, origin_matrix, placement, rebuild_history, run_engine, sketch_ops,
    show_history_source, viewport,
)


def dependency_graph(context):
    return {
        obj: {source for source in (*history_inputs(obj), obj.cad_workbench_sketch_group) if source is not None}
        for obj in context.scene.objects
    }


def local_object(context, obj):
    return (obj.library is None and obj.override_library is None
            and all(scene == context.scene for scene in obj.users_scene)
            and all(collection.library is None for collection in obj.users_collection))


def deletion_inputs(obj):
    return {source for source in (obj.parent, obj.cad_workbench_sketch_group, obj.cad_workbench_operand_a,
                                  obj.cad_workbench_operand_b, *sketch_ops.region_sources(obj)) if source is not None}


def unused_history(context, selected=()):
    from . import sketch_editor

    selected = set(selected)
    protected = sketch_editor.active_anchors()
    candidates = {
        obj for obj in context.scene.objects
        if obj not in protected and obj not in selected and local_object(context, obj)
        and not obj.use_fake_user
        and (obj.get(sketch_editor.SKETCH_GROUP) or (obj.hide_viewport and obj.get(HISTORY_HIDDEN_KEY)))
        and (selected or not obj.get(curves.JOIN_SOURCE_KEY))
    }
    if selected:
        reachable = set()
        pending = set().union(*(deletion_inputs(obj) for obj in selected)) & candidates
        while pending:
            source = pending.pop()
            reachable.add(source)
            pending.update(deletion_inputs(source) & (candidates - reachable))
        candidates = reachable
    users = bpy.data.user_map(subset=candidates) if candidates else {}
    # Blender reports the owning scene and collections as users as well as actual references.
    object_users = {obj: inputs - {context.scene, *obj.users_collection} for obj, inputs in users.items()}
    while used := {obj for obj in candidates if object_users.get(obj, set()) - candidates - selected}:
        candidates.difference_update(used)
    return candidates


def plan_regions(context, doomed, graph):
    """What deleting `doomed` curves does to the fills (CAD Regions) that list them. A sketch has one fill for
    all its curves, so it must not hold them in place. Returns the fills left without curves, to delete too;
    {fill: its remaining curves}; and {fill: new geometry} where it changes. Changes nothing itself. Raises
    ValueError when a body is built from an area the curves bound."""
    emptied, kept, pending = set(), {}, {}
    for region, inputs in graph.items():
        if curves.REGION_KEY not in region or region in doomed or not inputs & doomed or not local_object(context, region):
            continue
        listed = sketch_ops.region_sources(region)
        sources = [curve for curve in listed if curve is not None and curve not in doomed]
        users = [obj for obj, needs in graph.items() if region in needs and obj not in doomed]
        if all(curve.get(curves.TRIM_REMOVED_KEY) for curve in sources):
            if not users:
                emptied.add(region)
            continue
        reference = region.cad_workbench_operand_a
        result = sketch_ops.build_regions(context, sources, reference=reference, allow_empty=True)
        # Without a sketch the fill lies in the space of its first curve.
        moved = reference is None and sources[0] != listed[0]
        if (result.get("empty") or moved or result["brep"] != region.get(BREP_KEY)
                or sketch_ops.REGION_EMPTY_KEY in region):
            for user in users:
                if moved or not keeps_faces(context, region, user, result, graph):
                    raise ValueError(f"{user.name} is built from this curve. Delete it too, or use Delete History Step.")
            pending[region] = result
        kept[region] = sources
    return emptied, kept, pending


def keeps_faces(context, region, user, result, graph):
    """`user` extrudes only areas of the fill that `result` still has with the same outline."""
    if (result.get("empty") or curves.FACE_EXTRUSION_KEY not in user or user.cad_workbench_operand_a != region
            or any(obj.get(FROZEN_KEY) for obj in {user} | dependents(graph, user))):
        return False
    topology = sketch_ops.extrusion_topology(user)
    request = {"action": "REMAP_TOPOLOGY", "old": region[BREP_KEY], "new": result["brep"], "shift": (0, 0, 0)}
    try:
        return all(run_engine(context, {**request, "face": face})["face_kept"]
                   for face in topology.get("faces", (topology["face"],)))
    except ValueError:   # no single matching area
        return False


def detach_regions(context, kept, pending):
    """Apply `plan_regions`: rebuild the fills and take the deleted curves off their lists."""
    if pending:
        rebuild_history(context, dict(pending), shift=(0, 0, 0))
    for region, sources in kept.items():
        region.cad_workbench_region_sources.clear()
        for curve in sources:
            region.cad_workbench_region_sources.add().curve = curve
        if region.cad_workbench_operand_a is None and region.parent != sources[0]:
            region.parent = sources[0]


def delete_objects(context, objects):
    from . import history_ui, sketch_editor

    history_ui.reset_options(context)
    cad_mode.clear_selection(context)
    bpy.data.batch_remove(ids=tuple(objects))
    sketch_editor.invalidate(context)
    if context.area:
        context.area.tag_redraw()


class CADWORKBENCH_OT_delete_objects(bpy.types.Operator):
    bl_idname = "cad_workbench.delete_objects"
    bl_label = "Delete CAD Objects"
    bl_description = "Delete selected CAD objects and optionally remove their unused hidden history"
    bl_options = {"UNDO"}

    cleanup: BoolProperty(name="Remove Unused History", default=True, options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        from . import sketch_editor

        selected = getattr(context, "selected_objects", ())
        return (context.mode == "OBJECT" and cad_mode.in_workspace(context) and context.area is not None
                and context.area.type == "VIEW_3D" and sketch_editor.session(context) is None
                and bool(selected) and all(cad_mode.is_cad(obj) for obj in selected))

    def invoke(self, context, event):
        if event.type in {"X", "DEL"} and bpy.ops.cad_workbench.remove_cut.poll():
            return {"PASS_THROUGH"}   # the key removes the picked cut edges: this operator is asked first
        selected = set(context.selected_objects)
        try:
            emptied = plan_regions(context, selected, dependency_graph(context))[0]
        except (*curves.ERRORS, RuntimeError) as error:
            self.report({"WARNING"}, str(error))
            return {"CANCELLED"}
        self.extra = len(unused_history(context, selected | emptied))
        return context.window_manager.invoke_props_dialog(self, title=self.bl_label, confirm_text="Delete")

    def draw(self, context):
        self.layout.label(text=f"{len(context.selected_objects)} selected", icon="TRASH")
        if self.extra:
            self.layout.prop(self, "cleanup", text=f"Remove Unused History ({self.extra})")

    def execute(self, context):
        selected = set(context.selected_objects)
        if not selected or any(not local_object(context, obj) for obj in selected):
            self.report({"WARNING"}, "Delete only local CAD objects from this scene.")
            return {"CANCELLED"}
        graph = dependency_graph(context)
        try:
            emptied, kept, pending = plan_regions(context, selected, graph)
            selected |= emptied
            extra = unused_history(context, selected) if self.cleanup else set()
            if any(inputs & selected for obj, inputs in graph.items() if obj not in selected | extra | kept.keys()):
                self.report({"WARNING"}, "Select the dependent CAD results too, or use Delete History Step.")
                return {"CANCELLED"}
            detach_regions(context, kept, pending)
        except (*curves.ERRORS, RuntimeError) as error:
            self.report({"WARNING"}, str(error))
            return {"CANCELLED"}
        delete_objects(context, selected | extra)
        return {"FINISHED"}


class CADWORKBENCH_OT_clean_unused_history(bpy.types.Operator):
    bl_idname = "cad_workbench.clean_unused_history"
    bl_label = "Clean Unused CAD History"
    bl_description = "Remove unused CAD history objects and empty sketch groups left in this scene"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and cad_mode.in_workspace(context)

    def invoke(self, context, event):
        self.count = len(unused_history(context))
        if not self.count:
            self.report({"INFO"}, "No unused CAD history found.")
            return {"CANCELLED"}
        return context.window_manager.invoke_props_dialog(self, title=self.bl_label, confirm_text="Clean")

    def draw(self, context):
        self.layout.label(text=f"{self.count} unused objects", icon="TRASH")

    def execute(self, context):
        extra = unused_history(context)
        if not extra:
            return {"CANCELLED"}
        delete_objects(context, extra)
        return {"FINISHED"}


def dependents(graph, source):
    found = {source}
    remaining = dict(graph)
    while followers := {obj for obj, inputs in remaining.items() if obj not in found and inputs & found}:
        found.update(followers)
        for obj in followers:
            del remaining[obj]
    return found - {source}


def removal_plan(context, node):
    """For Delete History Step: the dependency graph without the fills that can do without the curve `node`,
    and what `detach_regions` needs for them. Fills that cannot stay dependent steps."""
    graph = dependency_graph(context)
    try:
        _, kept, pending = plan_regions(context, {node}, graph)
    except (*curves.ERRORS, RuntimeError):
        return graph, {}, {}
    return {obj: inputs - {node} if obj in kept else inputs for obj, inputs in graph.items()}, kept, pending


def compatible_source(obj):
    from . import move_topology, offset_tools

    if not any(key in obj for key in (direct_features.FEATURE_KEY, chamfers.CHAMFER_KEY,
                                      face_tools.SPLIT_KEY, face_tools.REMOVE_FACE_KEY, offset_tools.KEY,
                                      move_topology.KEY)):
        return None
    source = obj.cad_workbench_operand_a
    if source is None or not source.get(BREP_KEY):
        return None
    # An origin moved to the body's middle is a sum of float32 locations.
    tolerance = max(1e-7, 4e-7 * placement(obj).translation.length) if ORIGIN_KEY in obj else 1e-7
    if all(abs(a - b) < tolerance for row_a, row_b in zip(placement(obj), placement(source) @ origin_matrix(obj))
           for a, b in zip(row_a, row_b)):
        return source
    return None


def reconnect(context, node, source, graph):
    """Rebuild what follows `node` from its `source`. Returns {step name: how many picked faces or edges it lost}."""
    lost = {}
    result = run_engine(context, viewport.preview_request(source))
    result.update(brep=source[BREP_KEY], solid=not source.get(SURFACE_KEY), removed_step=True, lost_parts=lost)
    for field, key in (("junction_edges", JUNCTIONS_KEY), ("fillet_faces", FILLET_FACES_KEY)):
        if key in source:
            result[field] = json.loads(source[key])
    rebuild_history(context, {node: result}, skip_pending=(node,))
    for obj, inputs in graph.items():
        if node not in inputs:
            continue
        if ORIGIN_KEY in node:
            follow_source_origin(obj, node, [-value for value in node[ORIGIN_KEY]])
        for key in ("cad_workbench_operand_a", "cad_workbench_operand_b"):
            if getattr(obj, key) == node:
                setattr(obj, key, source)
        for item in obj.cad_workbench_region_sources:
            if item.curve == node:
                item.curve = source
    return {user.name: count for name, count in lost.items()
            for user in graph if context.scene.objects[name] in graph[user]}


class CADWORKBENCH_OT_history_remove(bpy.types.Operator):
    bl_idname = "cad_workbench.history_remove"
    bl_label = "Delete History Step"
    bl_description = "Remove this operation or source from the history"
    bl_options = {"UNDO"}

    target: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    index: IntProperty(default=-1, options={"HIDDEN", "SKIP_SAVE"})
    cascade: BoolProperty(name="Also Delete Dependent Steps", options={"SKIP_SAVE"})

    def invoke(self, context, event):
        node = context.scene.objects.get(self.target)
        if node is None:
            return {"CANCELLED"}
        followers = dependents(removal_plan(context, node)[0], node) if self.index < 0 else ()
        self.follower_count = len(followers)
        self.can_reconnect = not followers or compatible_source(node) is not None
        self.cascade = not self.can_reconnect
        return context.window_manager.invoke_props_dialog(self, title=self.bl_label, confirm_text="Delete")

    def draw(self, context):
        self.layout.label(text=self.target, icon="TRASH")
        if self.index >= 0:
            self.layout.label(text="Rebuild the cylinder without this face offset.")
        elif self.follower_count:
            row = self.layout.row()
            row.enabled = self.can_reconnect
            row.prop(self, "cascade")
            if self.cascade:
                self.layout.label(text=f"{self.follower_count} dependent step(s) will be deleted.", icon="INFO")
            else:
                self.layout.label(text="Dependent steps will be rebuilt from the previous shape.")

    def execute(self, context):
        from . import history_ui, sketch_editor

        node = context.scene.objects.get(self.target)
        if node is None or not (cad_mode.is_cad(node) or node.get(sketch_editor.SKETCH_GROUP)):
            return {"CANCELLED"}
        if sketch_editor.session(context) is not None:
            self.report({"INFO"}, "Finish the sketch before deleting history steps.")
            return {"CANCELLED"}
        try:
            if self.index >= 0:
                steps = direct_steps(node)
                if not 0 <= self.index < len(steps):
                    return {"CANCELLED"}
                direct.update_cylinder(context, node, steps[:self.index] + steps[self.index + 1:])
            else:
                self.remove_node(context, node)
        except (*curves.ERRORS, RuntimeError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        history_ui.reset_options(context)
        cad_mode.clear_selection(context)
        if context.area:
            context.area.tag_redraw()
        return {"FINISHED"}

    def remove_node(self, context, node):
        graph, kept, pending = removal_plan(context, node)
        followers = dependents(graph, node)
        affected = ({node} | followers) if self.cascade else {node}
        if any(obj.library is not None or any(scene != context.scene for scene in obj.users_scene) for obj in affected):
            raise ValueError("A step to be removed is linked or belongs to another scene.")
        source = compatible_source(node) if followers and not self.cascade else None
        if followers and not self.cascade and source is None:
            raise ValueError("Delete the dependent steps to remove this source.")
        restored = set().union(*(graph[obj] for obj in affected)) - affected
        still_used = set().union(*(inputs for obj, inputs in graph.items() if obj not in affected))
        active_was_removed = context.active_object in affected
        if source is not None:
            lost = reconnect(context, node, source, graph)
            if lost:
                self.report({"WARNING"}, "Some picked faces or edges went with the removed step: " + ", ".join(
                    f"{name} ({count})" for name, count in lost.items()))
            restored.discard(source)
        detach_regions(context, kept, pending)
        for entry in affected:
            for child in tuple(entry.children):
                if child not in affected:
                    matrix = placement(child).copy()
                    child.parent = source if entry == node and source is not None else None
                    child.matrix_world = matrix
        for entry in affected:
            bpy.data.objects.remove(entry, do_unlink=True)
        if source is not None and active_was_removed:
            show_history_source(context, source)
            cad_mode.select_body(context, source)
            return
        visible = [obj for obj in restored - still_used if cad_mode.is_cad(obj)]
        for obj in visible:
            show_history_source(context, obj)
        if active_was_removed and visible:
            cad_mode.select_body(context, max(visible, key=lambda item: item.session_uid))

# What an accepted body keeps: its shape and what the viewport needs to draw it. Every other
# cad_workbench_* property is a step's parameters or a history marker.
KEPT_KEYS = {BREP_KEY, SURFACE_KEY, FILLET_FACES_KEY, JUNCTIONS_KEY, FACE_TYPES_KEY, PREVIEW_HINTS_KEY,
             ACCEPTED_BOOLEAN_KEY}


def accept_history(context, obj):
    """Make obj a plain body with its current shape: no steps, no links to its sources, and the hidden
    history that only fed it deleted. Visible sources stay as bodies of their own. Returns deleted count."""
    from . import history_ui

    # The History panel points at the step it shows: Blender counts that as a user, and a hidden step
    # the panel had open was kept (an accepted body left its Box, Cut and Fillet behind).
    history_ui.reset_options(context)
    request = viewport.preview_request(obj)
    hints = {key: request[key] for key in ("loft", "pipe", "pipe_extent", "adaptive") if request.get(key)}
    extra = unused_history(context, [obj])
    # A fillet on a cut body falls back to rounding along the cut (fillet_after_cut), and a fused one
    # draws its junction edges: keep what made the body for that.
    if obj.get(BOOLEAN_KEY):
        obj[ACCEPTED_BOOLEAN_KEY] = obj[BOOLEAN_KEY]
    for key in [key for key in obj.keys() if key.startswith("cad_workbench_") and key not in KEPT_KEYS]:
        del obj[key]
    if hints:
        obj[PREVIEW_HINTS_KEY] = json.dumps(hints)
    obj.cad_workbench_operand_a = None
    obj.cad_workbench_operand_b = None
    obj.cad_workbench_cage = None
    obj.cad_workbench_region_sources.clear()
    # Steps still pointing at what is removed would lose their source: keep anything another body uses.
    graph = dependency_graph(context)
    extra = {node for node in extra if not any(node in inputs for user, inputs in graph.items()
                                               if user not in extra and user != obj)}
    if extra:
        delete_objects(context, extra)
    return len(extra)


class CADWORKBENCH_OT_history_accept(bpy.types.Operator):
    bl_idname = "cad_workbench.history_accept"
    bl_label = "Accept History"
    bl_description = ("Keep this body as it is now and drop its whole history: no more recomputing when "
                      "earlier steps change, and the hidden steps that only fed it are deleted")
    bl_options = {"UNDO"}

    target: StringProperty(options={"SKIP_SAVE"})

    def body(self, context):
        from . import history_object

        obj = bpy.data.objects.get(self.target) if self.target else history_object(context)
        if obj is None or not obj.get(BREP_KEY) or curves.REGION_KEY in obj or not history_inputs(obj):
            return None
        return obj if local_object(context, obj) else None

    def invoke(self, context, event):
        obj = self.body(context)
        if obj is None:
            self.report({"INFO"}, "This body has no history to accept.")
            return {"CANCELLED"}
        from . import history_ui

        self.target = obj.name
        history_ui.reset_options(context)   # the panel's pointer to a hidden step would keep it from the count
        self.count = len(unused_history(context, [obj]))
        return context.window_manager.invoke_props_dialog(self, title=self.bl_label, confirm_text="Accept")

    def draw(self, context):
        self.layout.label(text=f"{self.target}: keep the shape, drop the history", icon="CHECKMARK")
        if self.count:
            self.layout.label(text=f"{self.count} hidden history objects will be deleted", icon="TRASH")

    def execute(self, context):
        obj = self.body(context)
        if obj is None:
            return {"CANCELLED"}
        removed = accept_history(context, obj)
        self.report({"INFO"}, f"History accepted ({removed} hidden objects removed).")
        for area in context.screen.areas if context.screen else ():
            area.tag_redraw()
        return {"FINISHED"}
