# SPDX-License-Identifier: GPL-3.0-or-later
"""Offset curves and add real CAD edges or wall thickness to a body."""

import json

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty
from mathutils import Vector

from . import BREP_KEY, SURFACE_KEY, apply_solid, cad_interaction, cad_matrix, curves, hide_history_source
from . import millimeters_per_unit
from . import operation_preview, placement, rebuild_history, run_engine, sketch_editor, sketch_ops, step_frame


KEY = "cad_workbench_offset_feature"
MODES = (
    ("CURVE", "Curve", "Create a separate offset curve in the same plane"),
    # Kept for history steps saved before In Face was merged into Along Body; not offered in the UI.
    ("FACE", "In Face", "Inset a closed boundary to divide a planar face"),
    ("SECTION", "Along Body", "Draw the offset onto the body: it runs over the faces on one side of the "
                              "selected edges (the sign picks the side) and flows across edges onto the next "
                              "flat faces"),
)
CORNERS = (("ROUND", "Round", "Fill the gap at a corner with an arc"),
           ("LINEAR", "Linear", "Run both sides of a corner straight on until they meet"),
           ("NATURAL", "Natural", "Run both sides of a corner on with their own bend until they meet"),
           # Only for In Face history steps saved before the Gap fill choice.
           ("SHARP", "Sharp", "Extend offset segments until they meet"))


def selection(context):
    obj = context.active_object
    if curves.is_profile(obj):
        return obj, {}
    if not cad_interaction.is_body(obj):
        return None, {}
    picked = context.window_manager.cad_workbench_selection
    if curves.REGION_KEY in obj:
        # A sketch's fill stands for its outline: the curve itself, or the outline of the picked region.
        sources = sketch_ops.region_sources(obj)
        if len(sources) == 1 and curves.is_profile(sources[0]):
            return sources[0], {}
        if picked.body == obj and picked.face_indices:
            return (obj, {"face": picked.index}) if picked.single_face else (None, {})
        return obj, {}
    if picked.body == obj and picked.single_face:
        return obj, {"face": picked.index}
    edges = picked.edges_by_body.get(str(obj.session_uid), ())
    return (obj, {"edge": edges[0], "edges": list(edges)}) if edges else (None, {})


def shortcut_ready(context):
    """O has something to offset: a selected curve or fill, a picked face or edges, or an offset step to edit."""
    obj = context.active_object
    if obj is None or not CADWORKBENCH_OT_offset_curve.poll(context):
        return False
    source, topology = selection(context)
    return bool(topology) or obj.select_get()


def is_region(obj):
    return obj is not None and curves.REGION_KEY in obj


def create_offset_curves(context, source, result):
    """The offset's curves (several when the contour falls apart), in the source's sketch; closed ones are filled
    as Join Curves does. Returns a warning, or ''."""
    created = []
    flat = curves.is_profile(source) or is_region(source)   # a body's edges lie in planes of their own
    world = source.matrix_world.copy()
    group = source.cad_workbench_operand_a if is_region(source) else source.cad_workbench_sketch_group
    profiles = result.get("profiles") or [result["profile"]]
    for profile in profiles:
        if radius := result.get("radius"):
            # Seven digits: the object's float32 matrix leaves noise past them.
            obj = curves.create_profile(context, "CAD Offset Curve", world.copy(), radius=float(f"{radius:.7g}"))
        else:
            obj = curves.create_profile(context, "CAD Offset Curve", world.copy(), wire=profile,
                                        geometry=result if len(profiles) == 1 else None)
        created.append((obj, profile["closed"]))
    context.view_layer.update()
    editing, warning = sketch_editor.session(context), ""
    for obj, closed in created:
        if editing is not None:
            if sketch_editor.coplanar(context, obj, editing.anchor.matrix_world):
                continue                       # the open sketch fills its closed contours by itself
            obj.cad_workbench_sketch_group = None
        if group is not None and sketch_editor.coplanar(context, obj, group.matrix_world) \
                and not sketch_editor.sketch_region_used(context, group):
            obj.cad_workbench_sketch_group = group
        if closed and flat:
            try:
                sketch_editor.fill_curve(context, obj)
            except curves.ERRORS as error:
                warning = f"Offset made, but not filled: {error}"
    curves.select_curve(context, created[0][0])
    for obj, _ in created[1:]:
        obj.select_set(True)
    return warning


def settings(obj):
    return json.loads(obj[KEY])


def even_scale(frame):
    """The one scale of a rotation that is neither mirrored nor stretched (1.0 within float32 noise), or None."""
    lengths = [axis.length for axis in frame.col]
    scale = sum(lengths) / 3
    skew = max(abs(frame.col[a].dot(frame.col[b])) for a, b in ((0, 1), (0, 2), (1, 2)))
    if scale <= 0 or frame.determinant() < 0 or max(lengths) - min(lengths) > scale * 1e-5 or skew > scale * scale * 1e-5:
        return None
    return 1.0 if abs(scale - 1) < 1e-6 else scale


def feature_request(context, source, config, pending=None, section=None):
    if source is None:
        raise ValueError("The offset source is missing.")
    frame = placement(source).to_3x3()
    try:
        inverse = frame.inverted()
    except ValueError as error:
        raise ValueError("The source must have nonzero scale along its axes.") from error
    request = {
        **config, "action": config["kind"],
        "matrix": [row[:3] + [0.0] for row in cad_matrix(context, source)],
        "inverse": [list(row) + [0.0] for row in inverse],
        "normal": list((inverse.transposed() @ Vector((0, 0, 1))).normalized()),
    }
    if config.get("mode") == "CURVE" and (curves.is_profile(source) or is_region(source)) \
            and (scale := even_scale(frame)) is not None:
        # In the curve's own plane: a tilted float32 rotation would leave the result a hair off its sketch,
        # and the sketch could not fill it.
        request.update(matrix=[[scale if row == column else 0.0 for column in range(4)] for row in range(3)],
                       inverse=[[1 / scale if row == column else 0.0 for column in range(4)] for row in range(3)],
                       normal=[0.0, 0.0, 1.0])
    if curves.is_profile(source):
        request["profile"] = curves.profile_payload(context, source)
    else:
        updated = (pending or {}).get(source)
        request["brep"] = updated["brep"] if updated is not None else source[BREP_KEY]
    if section is not None:
        # The custom profile in the same frame as the path: world orientation around the path's origin.
        matrix = cad_matrix(context, section)
        origin = cad_matrix(context, source)
        request["section"] = {
            "profile": curves.profile_payload(context, section),
            "matrix": [row[:3] + [row[3] - base[3]] for row, base in zip(matrix, origin)],
        }
    return request


ZERO_PROBE = .01   # mm: the preview distance of an Offset Curve that still shows zero


class OffsetDialog:
    def start_controls(self, context, source, target):
        """Viewport panel + manipulator when a 3D view is available; returns None otherwise."""
        if source is None or not operation_preview.available(context) or context.region_data is None:
            return None
        from .offset_interaction import OffsetControls

        self.source_name = source.name
        self.controls = OffsetControls(context, self, source, target)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        return self.controls.modal(context, event)

    def start_dialog(self, context, source, replace):
        if source is None:
            return {"CANCELLED"}
        self.source_name = source.name
        if operation_preview.available(context):
            self.preview = operation_preview.OperationPreview(
                context, replace=replace, matrix=step_frame(replace[0]) if replace else source.matrix_world,
            )
            self.check(context)
        return context.window_manager.invoke_props_dialog(self, width=350)

    def section_object(self, target, config):
        """A second input curve (the Pipe's custom profile); other tools have none."""
        return None

    def check(self, context):
        if preview := getattr(self, "preview", None):
            try:
                source, target, config = self.parameters(context)
                request = feature_request(context, source, config, section=self.section_object(target, config))
                if self.starts_at_zero(config):
                    # Zero gives no offset: preview a hair's breadth away, so the arrow, the drag speed and the
                    # sliding lines are ready at once; OK at zero just closes the tool.
                    request.update(distance=ZERO_PROBE, zero_probe=True)
                # A new Along Body offset previews only its curves over the body: no re-meshing while dragging.
                lines_only = config.get("flow") and target is None
                if lines_only:
                    request["preview_only"] = True
                preview.replace = frozenset(obj.session_uid for obj in (target or source,)
                                            if obj is not None and config.get("mode") != "CURVE" and not lines_only)
                preview.queue(request)
            except curves.ERRORS as error:
                preview.queue(None)
                preview.error = str(error)
        return True

    def starts_at_zero(self, config):
        return self.kind == "OFFSET_CURVE" and abs(config.get("distance", 1.0)) < .001

    def draw_error(self):
        if (preview := getattr(self, "preview", None)) and preview.error:
            self.layout.label(text=preview.error, icon="ERROR")

    def cancel(self, context):
        if controls := getattr(self, "controls", None):
            controls.close(context)
        if preview := getattr(self, "preview", None):
            preview.close()

    def execute(self, context):
        try:
            source, target, config = self.parameters(context)
            section = self.section_object(target, config)
            request = feature_request(context, source, config, section=section)
            preview = getattr(self, "preview", None)
            result = (preview.take(request, wait=True) if preview is not None else None) or run_engine(context, request)
            if "profile" in result:
                if warning := create_offset_curves(context, source, result):
                    self.report({"WARNING"}, warning)
            elif target is None:
                target = apply_solid(context, f"CAD {self.bl_label}", result)
                target.parent = target.cad_workbench_operand_a = source
                target.cad_workbench_operand_b = section
                target[KEY] = json.dumps(config)
                hide_history_source(context, source)
                if section is not None:
                    hide_history_source(context, section)
                context.view_layer.update()
            else:
                target.cad_workbench_operand_b = section
                rebuild_history(context, {target: result})
                target[KEY] = json.dumps(config)
            cad_interaction.clear_selection(context)
        except curves.ERRORS as error:
            self.cancel(context)
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}

    def target_settings(self):
        target = bpy.data.objects.get(self.target) if self.target else None
        config = settings(target) if target is not None and KEY in target else None
        if self.target and (config is None or config["kind"] != self.kind):
            raise ValueError("The original CAD operation is missing.")
        return target, config


class CADWORKBENCH_OT_offset_curve(OffsetDialog, bpy.types.Operator):
    bl_idname = "cad_workbench.offset_curve"
    bl_label = "Offset Curve"
    bl_description = ("Make a parallel curve, inset a planar face, or split a solid's faces at a shifted "
                      "section (O)")
    bl_options = {"UNDO"}
    kind = "OFFSET_CURVE"

    mode: EnumProperty(name="Result", items=MODES, options={"SKIP_SAVE"})
    corners: EnumProperty(name="Gap Fill", items=CORNERS, description="How the offset closes the gaps at corners")
    distance: FloatProperty(name="Distance (mm)", default=0, options={"SKIP_SAVE"},
                            description="Change the sign to offset in the opposite direction")
    clamp: BoolProperty(name="Clamp", default=False,
                        description="Along Body: stop the distance where the offset would run off the body's faces")
    target: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    size_scaled_drag = True   # dragging the Distance field moves faster on big bodies

    @classmethod
    def poll(cls, context):
        return (context.mode == "OBJECT" and cad_interaction.in_workspace(context)
                and (selection(context)[0] is not None or is_feature(context.active_object, cls.kind)))

    def invoke(self, context, event):
        if not self.target and is_feature(context.active_object, self.kind) and selection(context)[0] is None:
            self.target = context.active_object.name
        target, config = self.target_settings()
        if target is not None:
            source = target.cad_workbench_operand_a
            self.mode, self.distance, self.corners = config["mode"], config["distance"], config["corners"]
            self.clamp = config.get("clamp", False)
        else:
            source, self.topology = selection(context)
            if not self.properties.is_property_set("mode"):
                self.mode = "SECTION" if self.topology and not is_region(source) else "CURVE"
            if self.corners == "SHARP":
                self.corners = "NATURAL"
            if not self.properties.is_property_set("distance"):
                self.distance = 0.0   # a new offset starts from zero, not from the last one (like Plasticity)
        self.has_body = cad_interaction.is_body(source) and not is_region(source)
        if (started := self.start_controls(context, source, target)) is not None:
            return started
        return self.start_dialog(context, source, (target,) if target else ())

    panel_title = "Offset Curve"

    def panel_rows(self):
        rows = [[("Distance", "distance", "", 1)]]
        if self.mode == "SECTION":
            rows = [[("Distance", "distance", "", 1), ("Clamp", "clamp", True, .42)]]
        if uses_corners(self.mode, self.distance):
            rows.insert(0, [(label, "corners", name, 1) for name, label, _ in corner_choices(self.mode)])
        if self.has_body and not self.target:
            rows.insert(0, [("Curve", "mode", "CURVE", 1), ("Along Body", "mode", "SECTION", 1.3)])
        return rows

    def parameters(self, context):
        target, saved = self.target_settings()
        if target is not None:
            values = {name: getattr(self, name) if self.properties.is_property_set(name) else saved[name]
                      for name in ("distance", "corners")}
            if "flow" in saved:
                values["clamp"] = self.clamp if self.properties.is_property_set("clamp") else saved.get("clamp", False)
            return target.cad_workbench_operand_a, target, {**saved, **values}
        if hasattr(self, "topology"):
            source, topology = bpy.data.objects.get(self.source_name), self.topology
        else:
            source, topology = selection(context)
        mode = self.mode if self.properties.is_property_set("mode") else (
            "SECTION" if topology and not is_region(source) else "CURVE")
        config = {**topology, "kind": self.kind, "mode": mode, "distance": self.distance, "corners": self.corners}
        if mode == "SECTION":
            # Steps saved before the flowing offset keep the old section/inset result (no "flow" key).
            config.update(flow=True, clamp=self.clamp)
        return source, None, config

    def draw(self, context):
        if self.has_body and not self.target:
            row = self.layout.row(align=True)
            row.prop_enum(self, "mode", "CURVE")
            row.prop_enum(self, "mode", "SECTION")
        if uses_corners(self.mode, self.distance):
            row = self.layout.row(align=True)
            for name, _, _ in corner_choices(self.mode):
                row.prop_enum(self, "corners", name)
        self.layout.prop(self, "distance")
        if self.mode == "SECTION":
            self.layout.prop(self, "clamp")
        self.draw_error()


def uses_corners(mode, distance):
    """Gap fill only changes curve offsets (and old In Face steps); Along Body insets stay sharp."""
    return mode in {"CURVE", "FACE"}


def corner_choices(mode):
    names = {"ROUND", "SHARP"} if mode == "FACE" else {"ROUND", "LINEAR", "NATURAL"}
    return [item for item in CORNERS if item[0] in names]


def is_feature(obj, kind):
    return obj is not None and KEY in obj and settings(obj)["kind"] == kind


class CADWORKBENCH_OT_thicken(OffsetDialog, bpy.types.Operator):
    bl_idname = "cad_workbench.thicken"
    bl_label = "Thicken"
    bl_description = "Give an open CAD surface or sewn shell solid walls"
    bl_options = {"UNDO"}
    kind = "THICKEN"

    distance: FloatProperty(name="Thickness (mm)", default=-2, description="Signed thickness along the surface normals")
    target: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return (context.mode == "OBJECT" and cad_interaction.in_workspace(context)
                and (is_feature(obj, cls.kind) or (cad_interaction.is_body(obj) and obj.get(SURFACE_KEY))))

    def invoke(self, context, event):
        if not self.target and is_feature(context.active_object, self.kind):
            self.target = context.active_object.name
        target, config = self.target_settings()
        source = target.cad_workbench_operand_a if target else context.active_object
        if config is not None:
            self.distance = config["distance"]
        if (started := self.start_controls(context, source, target)) is not None:
            return started
        return self.start_dialog(context, source, (target,) if target else ())

    panel_title = "Thicken"

    def panel_rows(self):
        return [[("Thickness", "distance", "", 1)]]

    def parameters(self, context):
        target, config = self.target_settings()
        source = target.cad_workbench_operand_a if target else (
            bpy.data.objects.get(self.source_name) if hasattr(self, "source_name") else context.active_object
        )
        distance = config["distance"] if config is not None and not self.properties.is_property_set("distance") else self.distance
        return source, target, {"kind": self.kind, "distance": distance}

    def draw(self, context):
        self.layout.prop(self, "distance")
        self.draw_error()


def shell_faces(context, obj):
    """Faces of `obj` picked to stay open (1-based OCCT numbers)."""
    picked = context.window_manager.cad_workbench_selection
    return tuple(picked.face_indices) if obj is not None and picked.body == obj else ()


class CADWORKBENCH_OT_shell(OffsetDialog, bpy.types.Operator):
    bl_idname = "cad_workbench.shell"
    bl_label = "Shell"
    bl_description = ("Hollow a solid body into walls of the given thickness. Selected faces of the body stay "
                      "open; with no face selected the body becomes a closed hollow")
    bl_options = {"UNDO"}
    kind = "SHELL"

    distance: FloatProperty(name="Thickness (mm)", default=-2,
                            description="Wall thickness: negative grows the walls into the body, positive around it")
    target: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return (context.mode == "OBJECT" and cad_interaction.in_workspace(context)
                and (is_feature(obj, cls.kind) or (cad_interaction.is_body(obj) and not obj.get(SURFACE_KEY))))

    def invoke(self, context, event):
        obj = context.active_object
        if not self.target and is_feature(obj, self.kind) and not shell_faces(context, obj):
            self.target = obj.name
        target, config = self.target_settings()
        source = target.cad_workbench_operand_a if target else obj
        self.open_faces = tuple(config.get("faces", ())) if config is not None else shell_faces(context, source)
        if config is not None:
            self.distance = config["distance"]
        if (started := self.start_controls(context, source, target)) is not None:
            return started
        return self.start_dialog(context, source, (target,) if target else ())

    panel_title = "Shell"

    def panel_rows(self):
        return [[("Thickness", "distance", "", 1)]]

    def parameters(self, context):
        target, config = self.target_settings()
        if target is not None:
            distance = self.distance if self.properties.is_property_set("distance") else config["distance"]
            return target.cad_workbench_operand_a, target, {**config, "distance": distance}
        source = bpy.data.objects.get(self.source_name) if hasattr(self, "source_name") else context.active_object
        faces = getattr(self, "open_faces", None)
        faces = shell_faces(context, source) if faces is None else faces
        config = {"kind": self.kind, "distance": self.distance}
        if faces:
            config.update(face=faces[0], faces=list(faces))
        return source, None, config

    def draw(self, context):
        self.layout.prop(self, "distance")
        faces = len(getattr(self, "open_faces", ()))
        self.layout.label(text=f"{faces} open face{'s' if faces != 1 else ''}" if faces else "Closed hollow")
        self.draw_error()


PIPE_SHAPES = (
    ("ROUND", "Round", "Circular tube"),
    ("POLYGON", "Polygon", "Regular polygon profile (3 sides = triangle)"),
    ("CUSTOM", "Custom", "Sweep another selected closed curve along the path"),
)


def closed_profile(context, obj):
    try:
        return curves.profile_payload(context, obj).get("closed", False)
    except curves.ERRORS:
        return False


class CADWORKBENCH_OT_pipe(OffsetDialog, bpy.types.Operator):
    bl_idname = "cad_workbench.pipe"
    bl_label = "Pipe"
    bl_description = ("Sweep a round, polygon or custom closed profile along a curve, spline or line into a solid. "
                      "For a custom profile select the closed profile curve together with the path curve")
    bl_options = {"UNDO"}
    kind = "PIPE"

    shape: EnumProperty(name="Profile", items=PIPE_SHAPES, default="ROUND")
    distance: FloatProperty(name="Radius (mm)", default=2, min=.001, description="Radius of the tube profile")
    sides: IntProperty(name="Sides", default=6, min=3, max=64, description="Polygon sides (3 = triangle)")
    rotation: FloatProperty(name="Rotation (°)", default=0, description="Turns the profile around the curve")
    twist: FloatProperty(name="Twist (°)", default=0,
                         description="Turns the profile gradually along the path, from 0 at the start to this angle")
    clamp: BoolProperty(name="Clamp", default=False,
                        description="Limit the radius to the largest that keeps the coils and bends apart")
    section: StringProperty(name="Profile Curve", options={"HIDDEN", "SKIP_SAVE"},
                            description="Closed curve swept as the custom profile")
    target: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    panel_title = "Pipe"
    panel_numbers = {
        "distance": ("mm", 0.05, .001, None, False),
        "sides": ("", 0.08, 3, 64, True),
        "rotation": ("°", 0.5, None, None, False),
        "twist": ("°", 1.0, None, None, False),
    }
    VALUES = ("shape", "distance", "sides", "rotation", "twist", "clamp")

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return (context.mode == "OBJECT" and cad_interaction.in_workspace(context)
                and (is_feature(obj, cls.kind) or curves.is_profile(obj)))

    def invoke(self, context, event):
        if not self.target and is_feature(context.active_object, self.kind):
            self.target = context.active_object.name
        target, config = self.target_settings()
        source = target.cad_workbench_operand_a if target else context.active_object
        if target is None and not self.section:
            others = [obj for obj in context.selected_objects if obj != source and curves.is_profile(obj)]
            if len(others) == 1:
                other = others[0]
                # The closed curve is the profile; when both are closed the active one is the path.
                if closed_profile(context, source) and not closed_profile(context, other):
                    source, other = other, source
                self.section = other.name
                if not self.properties.is_property_set("shape"):
                    self.shape = "CUSTOM"
        elif target is not None and target.cad_workbench_operand_b is not None:
            self.section = target.cad_workbench_operand_b.name
        if config is not None:
            for name in self.VALUES:
                if name in config:
                    setattr(self, name, config[name])
            if "shape" not in config:
                self.shape, self.sides = ("POLYGON", config["sides"]) if config.get("sides") else ("ROUND", 6)
        elif not self.properties.is_property_set("distance") and context.region_data is not None:
            # Start at a size that is visible in the current view.
            view = context.region_data.view_distance * millimeters_per_unit(context.scene)
            radius = view * .01
            if source is not None and curves.SPIRAL_KEY in source:
                # Neighbouring turns must not grow into each other.
                spiral = json.loads(source[curves.SPIRAL_KEY])
                if spiral.get("turns", 0) > 1:
                    radius = min(radius, abs(spiral["length"]) / spiral["turns"] * .2)
            self.distance = float(f"{max(.01, radius):.2g}")
        if (started := self.start_controls(context, source, target)) is not None:
            return started
        return self.start_dialog(context, source, (target,) if target else ())

    def section_object(self, target, config):
        if config.get("shape") != "CUSTOM":
            return None
        section = bpy.data.objects.get(self.section) if self.section else None
        if section is None and target is not None:
            section = target.cad_workbench_operand_b
        if section is None:
            raise ValueError("Select a closed curve as the custom profile together with the path curve.")
        return section

    def panel_rows(self):
        shapes = [("Round", "shape", "ROUND", 1), ("Polygon", "shape", "POLYGON", 1)]
        if self.section:
            shapes.append(("Custom", "shape", "CUSTOM", 1))
        rows = [shapes]
        if self.shape == "POLYGON":
            rows.append([("Sides", "sides", "", 1)])
        if self.shape != "CUSTOM":
            # Clamp sits next to the radius it limits (True: an on/off toggle).
            rows.append([("Radius", "distance", "", 1), ("Clamp", "clamp", True, .42)])
        if self.shape != "ROUND":
            rows.append([("Rotation", "rotation", "", 1), ("Twist", "twist", "", 1)])
        return rows

    def parameters(self, context):
        target, config = self.target_settings()
        source = target.cad_workbench_operand_a if target else (
            bpy.data.objects.get(self.source_name) if hasattr(self, "source_name") else context.active_object
        )
        values = {name: getattr(self, name) for name in self.VALUES}
        if config is not None:
            values = {name: values[name] if self.properties.is_property_set(name) or name not in config
                      else config[name] for name in values}
        return source, target, {"kind": self.kind, **values}

    def draw(self, context):
        self.layout.prop(self, "shape", expand=True)
        if self.shape == "POLYGON":
            self.layout.prop(self, "sides")
        if self.shape != "CUSTOM":
            self.layout.prop(self, "distance")
            self.layout.prop(self, "clamp")
        if self.shape != "ROUND":
            self.layout.prop(self, "rotation")
            self.layout.prop(self, "twist")
        self.draw_error()


CLASSES = (CADWORKBENCH_OT_offset_curve, CADWORKBENCH_OT_thicken, CADWORKBENCH_OT_shell, CADWORKBENCH_OT_pipe)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    from . import offset_interaction

    offset_interaction.clear()
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
