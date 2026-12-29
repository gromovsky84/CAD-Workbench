# SPDX-License-Identifier: GPL-3.0-or-later
"""Inspect and edit a selected CAD history step below the history tree."""

import json

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty, PointerProperty, StringProperty
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Matrix, Vector

from . import (
    BOOLEAN_KEY, BREP_KEY, BOOLEANS, BOX_CENTER_KEY, CUT_PHASE_KEY, DIMENSIONS_KEY, PRIMITIVE_FIELDS, PRIMITIVE_KEY, arrays, boolean_operands, boolean_request, chamfers, curve_cut, curves, direct,
    FROZEN_KEY, STALE_KEY, direct_features, direct_steps, face_tools, history_inputs, history_object, history_upstream, millimeters_per_unit, mirror, operands,
    placement, primitive_request, rebuild_history, sketch_ops, surfaces, update_primitive, viewport,
    origin_matrix, run_engine, with_origin,
)
from . import bridge, bridge_surface, history_highlight, history_remove, operation_preview, snapping, subd_body, surface_edit


LARGE_VALUE_MM = 500.0
LARGE_VALUE_DRAG_STEP = 550.0
_history_previews = {}
_loading_options = False


def clear_preview(context):
    if context.area and (preview := _history_previews.pop(context.area.as_pointer(), None)):
        preview.close()


def reset_options(context):
    clear_preview(context)
    history_highlight.clear(context)
    options = context.window_manager.cad_workbench_history_options
    options.root = options.node = None
    options.index = -1


def update_preview(options, context):
    if _loading_options or not operation_preview.available(context) or options_for(context) is None:
        return
    node = options.node
    action, fields, fixed = parameters(context, node, options.index)
    values = {key: getattr(options, key) for key in fields}
    move_operand = action == "primitive" and node != options.root
    if move_operand and all(values[key] == fields[key] for key in PRIMITIVE_FIELDS[node[PRIMITIVE_KEY]]):
        clear_preview(context)
        return
    if all(tuple(value) == tuple(fields[key]) if isinstance(value, Vector) else value == fields[key]
           for key, value in values.items()):
        clear_preview(context)
        return
    matrix = history_highlight.history_matrix(options.root, node)
    offset = history_highlight.history_offset(options.root, node)
    try:
        if action == "primitive":
            kind = node[PRIMITIVE_KEY]
            dimensions = tuple(values[key] for key in PRIMITIVE_FIELDS[kind])
            request = primitive_request(kind, dimensions, direct_steps(node), centered=bool(node.get(BOX_CENTER_KEY)))
            matrix.translation = offset @ (Vector(values["position"]) / millimeters_per_unit(context.scene))
        elif action == "boolean":
            request = with_origin(node, boolean_request(context, values["operation"], *boolean_operands(node),
                                                        cut_phase=node.get(CUT_PHASE_KEY, 0.0)))
        elif action == "face_offset":
            steps = direct_steps(node)
            steps[options.index] = (fixed["kind"], values["distance"])
            request = primitive_request("CYLINDER", node[DIMENSIONS_KEY], steps)
        elif action == "array":
            request = with_origin(node, arrays.array_request(context, *operands(node), {**values, **fixed}))
        elif action == "extrude_curve":
            request = curves.extrusion_request(context, node.cad_workbench_operand_a, **values)
        elif action == "extrude_region":
            topology = sketch_ops.extrusion_topology(node)
            if "face" in values:
                topology["face"] = values["face"]
            join_target = sketch_ops.body_target(node, values.get("extrude_body"))
            request = sketch_ops.face_extrusion_request(
                context, node.cad_workbench_operand_a, distance=values["distance"], **topology,
                along_normal=bool(node.get(sketch_ops.FACE_NORMAL_KEY)),
                join_target=join_target,
                region=sketch_ops.region_request(sketch_ops.extrusion_mode(node)),
                **{**sketch_ops.extrusion_extras(node), "symmetric": values["symmetric"], "back": values["back"]},
            )
        elif action == "loop_split":
            request = face_tools.loop_request(node.cad_workbench_operand_a[BREP_KEY], loop_step(node, values))
        elif action in {"direct_feature", "chamfer"}:
            source = node.cad_workbench_operand_a
            config = {**values, **{key: value for key, value in fixed.items() if key not in {"edge_set", "face_set", "joint_data"}}}
            if fixed.get("edge_set"):
                config["edges"] = json.loads(fixed["edge_set"])
            if fixed.get("face_set"):
                config["faces"] = json.loads(fixed["face_set"])
            if fixed.get("joint_data"):
                config.update(json.loads(fixed["joint_data"]))
            if action == "chamfer":
                request = chamfers.chamfer_request(source, config)
            elif config["kind"] == "FILLET" and config["distance"] == 0:
                request = viewport.preview_request(source)
            else:
                config[direct_features.FEATURES[config["kind"]][2]] = config.pop("element")
                config["trim_intersections"] = direct_features.settings_for(node).get("trim_intersections", False)
                request = direct_features.modeling_request(context, source, config)
        else:
            return
    except (*curves.ERRORS, AttributeError):
        clear_preview(context)
        return
    if "body_origin" not in request:   # the result comes in the space the step is computed in
        matrix = matrix @ origin_matrix(node).inverted_safe()
    key = context.area.as_pointer()
    preview = _history_previews.get(key)
    if preview is None or preview.closed:
        preview = operation_preview.OperationPreview(
            context, replace=(options.root, node) if not move_operand else (), matrix=matrix, overlay_only=move_operand,
        )
        _history_previews[key] = preview
    if not move_operand:
        # Switched to Same Body: the preview holds the body the extrusion starts from, too.
        consumed = (node.cad_workbench_operand_a,) if values.get("extrude_body") == "SAME" else ()
        preview.replace = frozenset(obj.session_uid for obj in (options.root, node, *consumed) if obj is not None)
    if preview.matrix != matrix:
        preview.matrix = matrix
        if not preview.overlay_only and preview.result is not None:
            preview.show(preview.result)
    if request["action"] in {"FILLET", "CHAMFER"}:
        preview.queue_quick(context, request)
    else:
        preview.queue(request)


def loop_step(obj, values):
    """A Loop Split step with the History panel's position (%) and number of cuts."""
    step = json.loads(obj[face_tools.SPLIT_KEY])
    step.update(position=values["loop_position"] / 100, cuts=values["loop_cuts"])
    step["fractions"] = face_tools.loop_fractions(step["position"], step["cuts"])
    return step


def fast_number(field, name, *, minimum=None):
    bounds = {"min": minimum} if minimum is not None else {}
    return FloatProperty(
        name=name, description="Drag to change the value quickly. Hold Shift for finer adjustment",
        step=LARGE_VALUE_DRAG_STEP, precision=3, options={"SKIP_SAVE"},
        get=lambda options: getattr(options, field), set=lambda options, value: setattr(options, field, value),
        **bounds,
    )


class CADWORKBENCH_PG_history_options(bpy.types.PropertyGroup):
    root: PointerProperty(type=bpy.types.Object)
    node: PointerProperty(type=bpy.types.Object)
    index: IntProperty(default=-1)
    length: FloatProperty(name="Length (mm)", min=0.001, update=update_preview)
    width: FloatProperty(name="Width (mm)", min=0.001, update=update_preview)
    height: FloatProperty(name="Height (mm)", min=0.001, update=update_preview)
    radius: FloatProperty(name="Radius (mm)", min=0.001, update=update_preview)
    position: FloatVectorProperty(name="Position (mm)", size=3, subtype="XYZ", precision=3, update=update_preview)
    distance: FloatProperty(name="Distance (mm)", precision=3, update=update_preview)
    axis: EnumProperty(name="Direction", items=curves.EXTRUSION_AXES, update=update_preview)
    symmetric: curves.symmetric_property(update=update_preview)
    back: curves.back_property(update=update_preview)
    merge_flush: BoolProperty(name="Merge Flush Faces", default=True, update=update_preview,
                              description=direct_features.MERGE_FLUSH_TOOLTIP)
    profile: EnumProperty(name="Profile", items=direct_features.FILLET_PROFILES, update=update_preview)
    tension: FloatProperty(name="Tension", min=0, max=1, precision=2, update=update_preview)
    end_radius: FloatProperty(name="End Radius (mm)", min=0.001, precision=3, update=update_preview)
    overdrive: BoolProperty(name="Overdrive", update=update_preview, description=chamfers.OVERDRIVE_TOOLTIP)
    extrude_body: EnumProperty(name="Result", items=sketch_ops.EXTRUDE_BODIES, update=update_preview)
    operation: EnumProperty(name="Operation", items=BOOLEANS, update=update_preview)
    axis_plane: EnumProperty(name="Plane", items=[(plane, plane, "") for plane in ("XY", "XZ", "YZ")]
                             + [("CUSTOM", "Face", "A picked face's plane")])
    origin: FloatVectorProperty(name="Plane Origin (mm)", size=3, subtype="XYZ", precision=3)
    normal: FloatVectorProperty(name="Plane Normal", size=3, subtype="XYZ", precision=4)
    face: IntProperty(name="Face", min=1, update=update_preview)
    loop_position: FloatProperty(name="Position (%)", min=0.1, max=99.9, precision=1, update=update_preview)
    loop_cuts: IntProperty(name="Cuts", min=1, max=64, update=update_preview)
    count: IntProperty(name="Copies", min=1, max=200, update=update_preview)
    columns: IntProperty(name="Columns", min=1, max=200, update=update_preview)
    rows: IntProperty(name="Rows", min=1, max=200, update=update_preview)
    align: BoolProperty(name="Align Copies", update=update_preview)
    margin_u: FloatProperty(name="U Margin (%)", min=0, max=49.9, precision=1, update=update_preview)
    margin_v: FloatProperty(name="V Margin (%)", min=0, max=49.9, precision=1, update=update_preview)
    normal_offset: FloatProperty(name="Normal Offset (mm)", precision=3, update=update_preview)

    length_fast: fast_number("length", "Length (mm)", minimum=0.001)
    width_fast: fast_number("width", "Width (mm)", minimum=0.001)
    height_fast: fast_number("height", "Height (mm)", minimum=0.001)
    radius_fast: fast_number("radius", "Radius (mm)", minimum=0.001)
    distance_fast: fast_number("distance", "Distance (mm)")
    end_radius_fast: fast_number("end_radius", "End Radius (mm)", minimum=0.001)
    normal_offset_fast: fast_number("normal_offset", "Normal Offset (mm)")
    position_fast: FloatVectorProperty(
        name="Position (mm)", size=3, subtype="XYZ", step=LARGE_VALUE_DRAG_STEP, precision=3,
        description="Drag to change the value quickly. Hold Shift for finer adjustment",
        options={"SKIP_SAVE"}, get=lambda options: tuple(options.position),
        set=lambda options, value: setattr(options, "position", value),
    )


def numeric_widget(options, field, saved):
    fast = f"{field}_fast"
    if fast not in options.bl_rna.properties:
        return field
    magnitude = max(abs(component) for component in saved) if field == "position" else abs(saved)
    # Keep the same widget while dragging, including when the draft crosses the threshold.
    return fast if magnitude >= LARGE_VALUE_MM else field


def parameters(context, obj, index):
    if index >= 0:
        steps = direct_steps(obj)
        if index < len(steps):
            kind, distance = steps[index]
            return "face_offset", {"distance": distance}, {"kind": kind, "index": index}
    elif obj.get(PRIMITIVE_KEY):
        values = dict(zip(PRIMITIVE_FIELDS[obj[PRIMITIVE_KEY]], obj[DIMENSIONS_KEY]))
        values["position"] = placement(obj).translation * millimeters_per_unit(context.scene)
        return "primitive", values, {}
    elif direct_features.FEATURE_KEY in obj:
        step = direct_features.settings_for(obj)
        kind = step["kind"]
        _, _, element = direct_features.FEATURES[kind]
        values = {"distance": step["distance"]}
        if kind == "PUSH_FACE":
            values["merge_flush"] = step.get("merge_flush", True)
        if kind == "FILLET":
            values.update(profile=step.get("profile", "ROUND"), tension=step.get("tension", 0.5),
                          end_radius=step.get("end_radius", 2.0), overdrive=step.get("overdrive", False))
        args = {"kind": kind, "element": step[element], "edge_set": json.dumps(step["edges"]) if "edges" in step else ""}
        if "faces" in step:
            args["face_set"] = json.dumps(step["faces"])
        if joints := direct_features.saved_joints(step):
            args["joint_data"] = joints
        return "direct_feature", values, args
    elif chamfers.CHAMFER_KEY in obj:
        step = chamfers.settings_for(obj)
        return "chamfer", {"distance": step["distance"], "overdrive": step.get("overdrive", False)}, {
            "edge": step["edge"], "edge_set": json.dumps(step["edges"]) if "edges" in step else "",
        }
    elif obj.get(BOOLEAN_KEY):
        return "boolean", {"operation": obj[BOOLEAN_KEY]}, {}
    elif arrays.ARRAY_KEY in obj:
        step = arrays.array_settings(obj)
        if step["kind"] in arrays.SPATIAL_ARRAYS:
            return "", {}, {}
        return "array", {key: value for key, value in step.items() if key != "kind"}, {"kind": step["kind"]}
    elif mirror.MIRROR_KEY in obj:
        step = json.loads(obj[mirror.MIRROR_KEY])
        return "mirror", {"axis_plane": step["plane"], "origin": step["origin"]}, {}
    elif face_tools.SPLIT_KEY in obj:
        step = json.loads(obj[face_tools.SPLIT_KEY])
        if step.get("loop"):
            return "loop_split", {"loop_position": step["position"] * 100, "loop_cuts": step["cuts"]}, {}
        if "plane" not in step:   # a cut drawn along the surface: no numeric settings
            return "", {}, {}
        return "split", dict(face=step["face"], origin=step["plane"][0], normal=step["plane"][1]), {}
    elif curves.FACE_EXTRUSION_KEY in obj:
        values = {"distance": obj[curves.EXTRUSION_KEY], **curves.extrusion_sides(obj)}
        if not obj.get(sketch_ops.FACE_SET_KEY):
            values["face"] = obj[curves.FACE_EXTRUSION_KEY]
        if obj.get(sketch_ops.FACE_NORMAL_KEY):
            values["extrude_body"] = sketch_ops.extrusion_body(obj)
        return "extrude_region", values, {}
    elif curves.EXTRUSION_KEY in obj:
        return "extrude_curve", {"axis": obj.get(curves.EXTRUSION_AXIS_KEY, "PROFILE"),
                                 "distance": obj[curves.EXTRUSION_KEY], **curves.extrusion_sides(obj)}, {}
    return "", {}, {}


def options_for(context):
    options = context.window_manager.cad_workbench_history_options
    return options if options.node is not None and options.root == history_object(context) else None


def primitive_chosen(context):
    """Whether the settings of a primitive are open in History: the viewport then moves that primitive."""
    options = options_for(context)
    return options is not None and options.index < 0 and bool(options.node.get(PRIMITIVE_KEY))


def choose(context, layout, obj, text, icon, *, index=-1):
    options = context.window_manager.cad_workbench_history_options
    active = options.root == history_object(context) and options.node == obj and options.index == index
    click = layout.operator("cad_workbench.history_pick", text=text, icon=icon, depress=active)
    click.target, click.index = obj.name, index
    if index < 0 and any(source is not None for source in history_inputs(obj)):
        if obj.get(STALE_KEY):
            layout.label(text="", icon="FILE_REFRESH")
        layout.operator("cad_workbench.history_freeze", text="", icon="FREEZE",
                        depress=bool(obj.get(FROZEN_KEY))).target = obj.name


def draw_sketch_points(panel, obj):
    """A curve's settings in History: spline type/degree like when drawing it, and its points to edit, add or remove."""
    sketch = json.loads(obj[curves.SKETCH_KEY])
    if curves.is_editable_spline(obj):
        row = panel.row()
        row.operator_context = "INVOKE_REGION_WIN"
        kind = next(label for value, label, _ in curves.SPLINE_TYPES if value == sketch.get("spline_type", "FIT"))
        degree = f", degree {sketch.get('spline_degree') or 3}" if sketch.get("spline_type") == "CONTROL" else ""
        row.operator("cad_workbench.spline_type", text="Spline Settings", icon="PREFERENCES").target = obj.name
        panel.label(text=kind + degree.replace(", d", " · D"), icon="CURVE_BEZCURVE")
    points = sketch["points"]
    panel.label(text=f"{len(points)} points" + (", closed" if sketch["closed"] else ""), icon="VERTEXSEL")
    column = panel.column(align=True)
    removable = len(points) > curves.sketch_point_count_limit(sketch)
    for index, point in enumerate(points):
        row = column.row(align=True)
        row.operator_context = "INVOKE_REGION_WIN"
        text = f"{index + 1}:  " + "  ".join(f"{value:.4g}" for value in point)
        edit = row.operator("cad_workbench.sketch_point", text=text)
        edit.target, edit.index, edit.action = obj.name, index, "EDIT"
        cell = row.row(align=True)
        cell.enabled = sketch["closed"] or index < len(points) - 1
        add = cell.operator("cad_workbench.sketch_point", text="", icon="ADD")
        add.target, add.index, add.action = obj.name, index, "INSERT"
        cell = row.row(align=True)
        cell.enabled = removable
        remove = cell.operator("cad_workbench.sketch_point", text="", icon="REMOVE")
        remove.target, remove.index, remove.action = obj.name, index, "REMOVE"


def draw_settings(context, layout):
    from . import offset_tools, revolve, spiral

    options = options_for(context)
    if options is None:
        return
    obj = options.node
    action, values, args = parameters(context, obj, options.index)
    panel = layout.box()
    heading = panel.row(align=True)
    text = direct.EDIT_LABELS.get(args.get("kind"), obj.name) if options.index >= 0 else obj.name
    heading.label(text=text, icon="PREFERENCES")
    erase = heading.operator("cad_workbench.history_remove", text="", icon="TRASH")
    erase.target, erase.index = obj.name, options.index
    heading.operator("cad_workbench.history_pick", text="", icon="X").target = ""
    if curve_cut.CURVE_CUT_KEY in obj:
        config = curve_cut.settings(obj)
        panel.label(text=curve_cut.LABELS[config["mode"]], icon="SCULPTMODE_HLT")
        if config["count"] > 1:
            panel.label(text=f"Piece {config['piece'] + 1} of {config['count']}")
        tool = obj.cad_workbench_operand_b
        kind = curve_cut.tool_kind(tool) if tool is not None else None
        if kind not in {None, "CURVE"}:
            panel.label(text=f"{curve_cut.TOOL_NAMES[kind]}: {tool.name}"
                        + (" (extended)" if config.get("extend") else ""), icon="MESH_PLANE")
            panel.operator("cad_workbench.update_cut_tool", icon="FILE_REFRESH").target = obj.name
        return
    if surfaces.SURFACE_FEATURE in obj:
        config = surfaces.settings(obj)
        panel.label(text=f"{len(sketch_ops.region_sources(obj))} inputs")
        if config["kind"] == "LOFT":
            panel.operator("cad_workbench.loft", text="Loft Settings", icon="PREFERENCES").target = obj.name
        elif config["kind"] == "PATCH" and config.get("join"):
            panel.label(text="Joined to Open Body", icon="AUTOMERGE_ON")
        return
    if offset_tools.KEY in obj:
        row = panel.row()
        row.operator_context = "INVOKE_REGION_WIN"
        if offset_tools.is_feature(obj, "THICKEN"):
            row.operator("cad_workbench.thicken", text="Thickness Settings", icon="MOD_SOLIDIFY").target = obj.name
        elif offset_tools.is_feature(obj, "SHELL"):
            row.operator("cad_workbench.shell", text="Shell Settings", icon="MOD_WIREFRAME").target = obj.name
        elif offset_tools.is_feature(obj, "PIPE"):
            row.operator("cad_workbench.pipe", text="Pipe Settings", icon="MOD_SKIN").target = obj.name
        else:
            row.operator("cad_workbench.offset_curve", text="Offset Settings", icon="MOD_OFFSET").target = obj.name
        return
    if revolve.REVOLVE_KEY in obj or spiral.is_spiral(obj):
        row = panel.row()
        row.operator_context = "INVOKE_REGION_WIN"
        if revolve.REVOLVE_KEY in obj:
            row.operator("cad_workbench.revolve", text="Revolve Settings", icon="MOD_SCREW").target = obj.name
        else:
            row.operator("cad_workbench.spiral", text="Edit Spiral", icon="FORCE_VORTEX").target = obj.name
        return
    if bridge.KEY in obj:
        row = panel.row()
        row.operator_context = "INVOKE_REGION_WIN"
        row.operator("cad_workbench.bridge_curve", text="Bridge Settings", icon="IPO_BEZIER").target = obj.name
        return
    if bridge_surface.KEY in obj:
        row = panel.row()
        row.operator_context = "INVOKE_REGION_WIN"
        row.operator("cad_workbench.bridge_surface", text="Bridge Settings", icon="SMOOTHCURVE").target = obj.name
        return
    if mirror.MIRROR_KEY in obj:
        step = mirror.settings_of(obj)
        source = obj.cad_workbench_operand_a
        labels = {"LIVE": ("Live: follows the original", "LINKED"), "COPY": ("Copy of the original", "DUPLICATE"),
                  "MERGE": ("Merged into one solid", "AUTOMERGE_ON")}
        text, icon = labels[step["mode"]]
        panel.label(text=text, icon=icon)
        panel.label(text=f"Original · {source.name if source else 'Missing'}", icon="OBJECT_DATA")
        row = panel.row()
        row.operator_context = "INVOKE_REGION_WIN"
        row.operator("cad_workbench.mirror", text="Mirror Settings", icon="MOD_MIRROR").target = obj.name
        if step["mode"] != "MERGE":
            panel.operator("cad_workbench.mirror_apply", icon="CHECKMARK").target = obj.name
        return
    if subd_body.KEY in obj:
        subd_body.draw_settings(context, panel, obj)
        return
    if surface_edit.KEY in obj:
        row = panel.row()
        row.operator_context = "INVOKE_REGION_WIN"
        row.operator("cad_workbench.edit_surface", text="Edit Control Points", icon="MESH_GRID").target = obj.name
        return
    from . import move_topology

    if move_topology.KEY in obj:
        step = move_topology.settings_of(obj)
        x, y, z = step["offset"]
        panel.label(text=f"Offset {x:.3f}, {y:.3f}, {z:.3f} mm", icon="EMPTY_ARROWS")
        row = panel.row()
        row.operator_context = "INVOKE_REGION_WIN"
        row.operator("cad_workbench.move_topology_settings", text="Move Settings", icon="PREFERENCES").target = obj.name
        return
    if curves.SKETCH_KEY in obj and curves.TRIMMED_KEY not in obj and options.index < 0:
        draw_sketch_points(panel, obj)
        return
    if arrays.ARRAY_KEY in obj and arrays.array_settings(obj)["kind"] in arrays.SPATIAL_ARRAYS:
        panel.operator("cad_workbench.array", text="Array Settings", icon="PREFERENCES").target = obj.name
        return
    if face_tools.REMOVE_FACE_KEY in obj:
        removed = json.loads(obj[face_tools.REMOVE_FACE_KEY])
        if removed.get("dissolve"):
            edges = [removed["edge"], *removed.get("edges", ())]
            text = f"Cut edge {edges[0]} removed" if len(edges) == 1 else f"{len(edges)} cut edges removed"
            panel.label(text=text, icon="EDGESEL")
            return
        faces = [removed["face"], *removed.get("faces", ())]
        text = f"Face {faces[0]} removed" if len(faces) == 1 else f"Faces {', '.join(map(str, sorted(faces)))} removed"
        panel.label(text=text, icon="FACESEL")
        return
    if action == "boolean":
        for text, source in zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", boolean_operands(obj)):
            panel.label(text=f"{text} · {source.name if source else 'Missing'}", icon="OBJECT_DATA")
    if action == "direct_feature" and args["kind"] == "FILLET":
        if args["edge_set"]:
            panel.label(text=f"{len(json.loads(args['edge_set']))} edges", icon="EDGESEL")
        else:
            panel.label(text=f"Edge {args['element']}", icon="EDGESEL")
        if direct_features.settings_for(obj).get("trim_intersections"):
            panel.label(text="Trim intersecting rounds", icon="MOD_BOOLEAN")
    elif action == "direct_feature":
        label = f"{len(json.loads(args['face_set']))} faces" if args.get("face_set") else f"Face {args['element']}"
        panel.label(text=label, icon="FACESEL")
    elif action == "extrude_region" and (faces := obj.get(sketch_ops.FACE_SET_KEY)):
        mode = dict((key, name) for key, name, _ in sketch_ops.EXTRUDE_MODES)[sketch_ops.extrusion_mode(obj)]
        panel.label(text=f"{len(faces)} faces · {mode}",
                    icon="FACESEL")
    elif action == "loop_split":
        faces = json.loads(obj[face_tools.SPLIT_KEY]).get("faces")
        panel.label(text=f"Loop on {len(faces)} selected faces" if faces else "Loop round the ring", icon="FACESEL")
    if not values:
        panel.label(text="No numeric parameters")
        return
    fields = list(values)
    if "profile" in fields:
        fields.remove("profile")
        panel.prop(options, "profile")
        if options.profile not in direct_features.TENSION_PROFILES:
            fields.remove("tension")
        if options.profile != "VARIABLE" or args.get("joint_data"):
            fields.remove("end_radius")
        if options.profile == "VARIABLE" and options.profile == values["profile"] and not obj.hide_get():
            row = panel.row()
            row.operator_context = "INVOKE_REGION_WIN"
            button = row.operator("cad_workbench.direct_feature", text="Fillet Settings", icon="PREFERENCES")
            button.kind, button.target = "FILLET", obj.name
        if options.profile != "ROUND" and "overdrive" in fields:
            fields.remove("overdrive")
    if "symmetric" in fields and options.symmetric:
        fields.remove("back")   # the second side follows Distance
    for field in fields:
        widget = numeric_widget(options, field, values[field])
        if field == "distance" and "profile" in values:
            label = {"ROUND": "Radius (mm)", "CHORDAL": "Chord Width (mm)",
                     "VARIABLE": "All Radii (mm)" if args.get("joint_data") else "Start Radius (mm)"}.get(options.profile, "Setback (mm)")
            panel.prop(options, widget, text=label)
        elif field == "extrude_body":
            panel.row(align=True).prop(options, field, expand=True)
        elif action == "array" and field in arrays.SURFACE_LABELS:
            panel.prop(options, widget, text=arrays.SURFACE_LABELS[field])
        elif action == "primitive" and obj.get(PRIMITIVE_KEY) == "CAPSULE" and field == "height":
            panel.prop(options, widget, text="Total Height (mm)")
        else:
            panel.prop(options, widget, slider=field == "tension")
    if action == "primitive":
        panel.operator("cad_workbench.history_move", icon="ORIENTATION_GLOBAL")
    if (preview := _history_previews.get(context.area.as_pointer())) and preview.error:
        panel.label(text=preview.error, icon="ERROR")
    panel.operator("cad_workbench.history_apply", icon="CHECKMARK")


class CADWORKBENCH_OT_history_pick(bpy.types.Operator):
    bl_idname = "cad_workbench.history_pick"
    bl_label = "History Step Settings"
    bl_description = "Show the saved parameters below the history list"
    bl_options = {"INTERNAL"}

    target: StringProperty(options={"SKIP_SAVE"})
    index: IntProperty(default=-1, options={"SKIP_SAVE"})

    def execute(self, context):
        global _loading_options

        clear_preview(context)
        options = context.window_manager.cad_workbench_history_options
        obj = bpy.data.objects.get(self.target)
        options.node = obj
        options.root = history_object(context) if obj is not None else None
        options.index = self.index
        if obj is not None:
            _loading_options = True
            try:
                for key, value in parameters(context, obj, self.index)[1].items():
                    setattr(options, key, value)
            finally:
                _loading_options = False
        history_highlight.prepare(context, options if obj is not None else None)
        if context.area:
            context.area.tag_redraw()
        return {"FINISHED"}


class CADWORKBENCH_OT_history_freeze(bpy.types.Operator):
    bl_idname = "cad_workbench.history_freeze"
    bl_label = "Freeze History Step"
    bl_options = {"UNDO", "INTERNAL"}

    target: StringProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, properties):
        obj = bpy.data.objects.get(properties.target)
        if obj is not None and obj.get(FROZEN_KEY):
            if obj.get(STALE_KEY):
                return "Unfreeze: its sources changed while frozen, so the step is recomputed now"
            return "Unfreeze: recompute this step again when its sources change"
        return ("Freeze: keep this result as it is. Edits of its sources stop here instead of recomputing "
                "this step and the hidden steps that only feed it")

    def execute(self, context):
        obj = bpy.data.objects.get(self.target)
        if obj is None or not history_inputs(obj):
            return {"CANCELLED"}
        if not obj.get(FROZEN_KEY):
            obj[FROZEN_KEY] = True
        else:
            del obj[FROZEN_KEY]
            outdated = [node for node in history_upstream(obj) if node.get(STALE_KEY)]
            if outdated:
                try:
                    rebuild_history(context, {}, force=outdated)
                except ValueError as error:
                    obj[FROZEN_KEY] = True
                    self.report({"ERROR"}, str(error))
                    return {"CANCELLED"}
        for area in context.screen.areas if context.screen else ():
            area.tag_redraw()
        return {"FINISHED"}


class CADWORKBENCH_OT_history_apply(bpy.types.Operator):
    bl_idname = "cad_workbench.history_apply"
    bl_label = "Apply"
    bl_description = "Apply these parameters and rebuild dependent CAD steps"
    bl_options = {"UNDO"}

    def execute(self, context):
        options = options_for(context)
        if options is None:
            return {"CANCELLED"}
        obj = options.node
        action, fields, fixed = parameters(context, obj, options.index)
        values = {key: getattr(options, key) for key in fields}
        if not action:
            return {"CANCELLED"}
        clear_preview(context)
        try:
            if action == "primitive":
                update_primitive(context, obj, tuple(values[key] for key in PRIMITIVE_FIELDS[obj[PRIMITIVE_KEY]]),
                                 values["position"])
            elif action == "boolean":
                kind = values["operation"]
                if kind != obj[BOOLEAN_KEY]:
                    result = run_engine(context, with_origin(obj, boolean_request(
                        context, kind, *boolean_operands(obj), cut_phase=obj.get(CUT_PHASE_KEY, 0.0))))
                    rebuild_history(context, {obj: {**result, "boolean_kind": kind}}, shift=(0, 0, 0))
                    obj[BOOLEAN_KEY] = kind
            elif action == "loop_split":
                step = loop_step(obj, values)
                result = face_tools.build_split(context, obj.cad_workbench_operand_a, step)
                rebuild_history(context, {obj: result}, shift=(0, 0, 0))
                obj[face_tools.SPLIT_KEY] = json.dumps(step)
            elif action == "split":
                step = {**json.loads(obj[face_tools.SPLIT_KEY]), "face": values["face"],
                        "plane": [list(values["origin"]), list(values["normal"])]}
                result = face_tools.build_split(context, obj.cad_workbench_operand_a, step)
                rebuild_history(context, {obj: result}, shift=(0, 0, 0))
                obj[face_tools.SPLIT_KEY] = json.dumps(step)
            else:
                if action == "mirror":
                    values["plane"] = values.pop("axis_plane")
                if "extrude_body" in values:
                    values["body"] = values.pop("extrude_body")
                command = getattr(bpy.ops.cad_workbench, action)
                if command("EXEC_DEFAULT", target=obj.name, **values, **fixed) != {"FINISHED"}:
                    return {"CANCELLED"}
        except (*curves.ERRORS, RuntimeError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        if action == "direct_feature" and fixed["kind"] == "PUSH_FACE":
            return bpy.ops.cad_workbench.history_pick(target=obj.name)
        history_highlight.prepare(context, options)
        return {"FINISHED"}


def primitive_frames(context, node):
    """The axes the arrows and X / Y / Z move a History primitive along, in the space of its position."""
    from . import cad_move

    # Cursor, View and the like are not offered for a source inside a body: they count as Global here.
    frames = [(Matrix.Identity(3), "Global")]
    local = cad_move.own_axes(placement(node))
    if local is not None and not cad_move.same_axes(local, frames[0][0]):
        frames.append((local, "Local"))
        if context.scene.transform_orientation_slots[0].type in {"LOCAL", "NORMAL"}:
            frames.reverse()
    return frames


class CADWORKBENCH_OT_history_move(bpy.types.Operator):
    bl_idname = "cad_workbench.history_move"
    bl_label = "Position in Viewport"
    bl_description = "Pick the primitive position in the viewport, then apply it from History"
    bl_options = {"INTERNAL"}
    drag: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})
    axis: IntProperty(default=-1, min=-1, max=2, options={"HIDDEN", "SKIP_SAVE"})
    grab: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})   # started with G: follows the pointer until a click

    @classmethod
    def description(cls, context, properties):
        if properties.axis >= 0:
            return f"Drag along {'XYZ'[properties.axis]} of Transform Orientation. Apply from History to rebuild the model"
        if properties.drag:
            return "Drag freely in the view plane. Apply from History to rebuild the model"
        return cls.bl_description

    @classmethod
    def poll(cls, context):
        return context.area is not None and context.area.type == "VIEW_3D" and not bpy.app.background

    def invoke(self, context, event):
        from . import cad_move

        options = options_for(context)
        if options is None or options.index >= 0 or not options.node.get(PRIMITIVE_KEY):
            return {"CANCELLED"}
        self.area = context.area
        self.node = options.node
        self.start = Vector(options.position)
        self.scale = millimeters_per_unit(context.scene)
        # The position is the primitive's own; the body made from it may have been moved since.
        self.offset = history_highlight.history_offset(options.root, options.node)
        self.along = self.axis   # the axis of this move; X / Y / Z change it after G
        self.frames, self.turn = primitive_frames(context, options.node), 0
        if self.drag or self.grab:
            if context.region is None or context.region_data is None:
                return {"CANCELLED"}
            self.origin_mouse = Vector((event.mouse_x - context.region.x, event.mouse_y - context.region.y))
            if self.along >= 0 and not self.measure_axis(context):
                return {"CANCELLED"}
            self.area.header_text_set(
                "Move primitive · X / Y / Z to constrain · Click to set the position, then Apply in History · Esc cancels"
                if self.grab else "Move primitive · Release to set the position · Esc cancels")
        else:
            self.area.header_text_set("Pick the primitive position at the current view depth · Esc cancels")
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def measure_axis(self, context):
        """How the pointer moves the primitive along the axis; False where the axis points at the viewer."""
        from . import cad_move

        world = self.offset @ (self.start / self.scale)
        direction = self.offset.to_3x3() @ self.frames[self.turn][0].col[self.along]
        pixels, step = cad_move.body_axis_projection(context.region, context.region_data, world, direction)
        if pixels is None or pixels.length < 1e-3:
            return False
        self.pixels_per_mm = pixels / (step * self.scale)
        return True

    def modal(self, context, event):
        try:
            return self.move(context, event)
        except Exception:
            self.cancel(context)   # without this the header line stayed on the screen after an error
            raise

    def move(self, context, event):
        from . import cad_move

        options = options_for(context)
        if (context.area != self.area or options is None or options.node != self.node
                or event.type in {"ESC", "RIGHTMOUSE"}):
            self.cancel(context)
            return {"CANCELLED"}
        click = (event.type == "LEFTMOUSE" and event.value == ("RELEASE" if self.drag else "PRESS")
                 or self.grab and event.type in {"RET", "NUMPAD_ENTER"} and event.value == "PRESS")
        turned = self.grab and event.type in {"X", "Y", "Z"} and event.value == "PRESS"
        if turned and context.region and context.region_data:
            before = self.along, self.turn
            axis, self.turn = cad_move.next_axis(self.along, self.turn, "XYZ".index(event.type), self.frames)
            self.along = -1 if axis is None else axis
            if self.along >= 0 and not self.measure_axis(context):
                self.along, self.turn = before
        if context.region and context.region.type == "WINDOW" and context.region_data and (event.type == "MOUSEMOVE" or click or turned):
            co = Vector((event.mouse_x - context.region.x, event.mouse_y - context.region.y))
            if (self.drag or self.grab) and self.along >= 0:
                delta = (co - self.origin_mouse).dot(self.pixels_per_mm) / self.pixels_per_mm.length_squared
                own = self.frames[self.turn][0].col[self.along].copy()
                exclude = {options.root, self.node, *options.root.children_recursive}
                direction = self.offset.to_3x3() @ own
                stretch = direction.length
                position = self.start + own * (self.scale / stretch) * snapping.axis_hit(
                    context, event, self.offset @ (self.start / self.scale), direction / stretch,
                    delta * stretch / self.scale, plane=self.offset, exact=click, exclude=exclude,
                )
            else:
                world = self.offset @ (self.start / self.scale)
                to_own = self.offset.inverted_safe()
                begin = (self.origin_mouse if self.drag or self.grab
                         else location_3d_to_region_2d(context.region, context.region_data, world))
                if begin is None:
                    return {"RUNNING_MODAL"}   # the primitive is behind the view
                moved = cad_move.view_plane_offset(context.region, context.region_data, begin, co, world)
                position = self.start + to_own.to_3x3() @ moved * self.scale
            options.position = position
            self.area.tag_redraw()
            if click:
                snapping.show_axis_cue(context)
                self.area.header_text_set(None)
                return {"FINISHED"}
        return {"RUNNING_MODAL"}

    def cancel(self, context):
        snapping.show_axis_cue(context)
        options = options_for(context)
        if options is not None and options.node == self.node:
            options.position = self.start
        self.area.header_text_set(None)
        self.area.tag_redraw()


def placement_preview(context):
    from . import cad_move, cad_ui

    if cad_move.move_gizmo_active(context) or cad_ui.active_tool_label(context) in {"Move CAD", "Rotate CAD", "Transform CAD"}:
        return None
    options = options_for(context)
    if options is None or options.index >= 0 or not options.node.get(PRIMITIVE_KEY):
        return None
    obj = options.node
    operand = obj != options.root
    preview = _history_previews.get(context.area.as_pointer())
    model = preview.model if operand and preview and preview.overlay_only and not preview.closed else None
    computed = model is not None
    if model is None:
        model = viewport.geometry(context, obj)
    if model is None:
        return None
    matrix = history_highlight.history_matrix(options.root, obj)
    offset = history_highlight.history_offset(options.root, obj)
    matrix.translation = offset @ (Vector(options.position) / millimeters_per_unit(context.scene))
    if computed:
        matrix = matrix @ origin_matrix(obj).inverted_safe()
    return matrix, model, operand


class CADWORKBENCH_GGT_history_move(bpy.types.GizmoGroup):
    bl_idname = "CADWORKBENCH_GGT_history_move"
    bl_label = "Move History Primitive"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_options = {"3D", "PERSISTENT"}

    @classmethod
    def poll(cls, context):
        from . import cad_interaction, cad_move, cad_ui, sketch_editor

        if (not cad_interaction.in_workspace(context) or context.mode != "OBJECT" or context.region_data is None
                or cad_ui.menu_is_open(context) or sketch_editor.session(context) is not None
                or cad_move.move_gizmo_active(context)
                or cad_ui.active_tool_label(context) in {"Edit Surface", "Move Vertex", "Move CAD", "Rotate CAD",
                                                         "Transform CAD"}):
            return False
        options = options_for(context)
        return options is not None and options.index < 0 and bool(options.node.get(PRIMITIVE_KEY))

    def setup(self, context):
        self.center = self.gizmos.new("GIZMO_GT_move_3d")
        self.center.properties.draw_style = "RING_2D"
        self.center.properties.draw_options = {"FILL_SELECT"}
        self.center.color = (0.43, 0.84, 1)
        self.center.color_highlight = (0.75, 0.94, 1)
        self.center.scale_basis = 0.26
        self.center.line_width = 2.5
        self.center.alpha = self.center.alpha_highlight = 1
        self.center.use_draw_modal = True
        self.center.target_set_operator(CADWORKBENCH_OT_history_move.bl_idname).drag = True
        self.arrows = []
        for axis, color in enumerate(((0.90, 0.30, 0.29), (0.38, 0.78, 0.39), (0.34, 0.58, 0.98))):
            arrow = self.gizmos.new("GIZMO_GT_arrow_3d")
            arrow.color = color
            arrow.color_highlight = tuple(min(1, component + 0.22) for component in color)
            arrow.alpha = arrow.alpha_highlight = 1
            arrow.scale_basis = 0.78
            arrow.line_width = 2
            arrow.use_draw_modal = True
            arrow.use_draw_offset_scale = True
            arrow.matrix_offset.translation = (0, 0, 0.43)
            properties = arrow.target_set_operator(CADWORKBENCH_OT_history_move.bl_idname)
            properties.drag, properties.axis = True, axis
            self.arrows.append(arrow)

    def draw_prepare(self, context):
        options = options_for(context)
        if options is None or options.index >= 0 or not options.node.get(PRIMITIVE_KEY):
            self.center.hide = True
            for arrow in self.arrows:
                arrow.hide = True
            return
        offset = history_highlight.history_offset(options.root, options.node)
        origin = offset @ (Vector(options.position) / millimeters_per_unit(context.scene))
        rotation = context.region_data.view_rotation
        matrix = rotation.to_matrix().to_4x4()
        matrix.translation = origin
        self.center.matrix_basis = matrix
        self.center.hide = False
        eye = rotation @ Vector((0, 0, 1))
        axes = primitive_frames(context, options.node)[0][0]
        for axis, arrow in enumerate(self.arrows):
            direction = (offset.to_3x3() @ axes.col[axis]).normalized()
            basis = direction.to_track_quat("Z", "Y").to_matrix().to_4x4()
            basis.translation = origin
            arrow.matrix_basis = basis
            arrow.hide = abs(direction.dot(eye)) > 0.992


CLASSES = (CADWORKBENCH_PG_history_options, CADWORKBENCH_OT_history_pick,
           CADWORKBENCH_OT_history_apply, history_remove.CADWORKBENCH_OT_history_remove,
           history_remove.CADWORKBENCH_OT_history_accept,
           history_remove.CADWORKBENCH_OT_delete_objects, history_remove.CADWORKBENCH_OT_clean_unused_history,
           CADWORKBENCH_OT_history_move, CADWORKBENCH_GGT_history_move, CADWORKBENCH_OT_history_freeze)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.cad_workbench_history_options = PointerProperty(type=CADWORKBENCH_PG_history_options)


def unregister():
    history_highlight.reset()
    for preview in _history_previews.values():
        preview.close()
    _history_previews.clear()
    del bpy.types.WindowManager.cad_workbench_history_options
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
