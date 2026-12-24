# SPDX-License-Identifier: GPL-3.0-or-later
"""Bridge Surface: a smooth or chamfered surface between two open bodies that cross or stand apart. The bodies
are trimmed behind it and joined to it; settings and both sources stay in history."""

import json

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, StringProperty
from mathutils import Vector

from . import BREP_KEY, HISTORY_HIDDEN_KEY, SURFACE_KEY, apply_solid, cad_interaction, curves, hide_history_source
from . import operands, operation_preview, placement, rebuild_history, run_engine, show_history_source, solid_payload
from . import viewport_dialog, with_origin


KEY = "cad_workbench_bridge_surface"
SELECTION = "Select two open CAD bodies (surfaces) to bridge"
SHAPES = (("G2", "G2", "Smooth: the bridge goes on from both surfaces with their own curvature"),
          ("CHAMFER", "Chamfer", "Straight across, with a sharp edge on both surfaces"))
ENDS = (("BOTH", "Both", "The bridge ends run smoothly from the border of one surface to the border of the other"),
        ("SHORT", "Short", "The bridge ends with the shorter surface; the longer one keeps what lies beyond"),
        ("LONG", "Long", "The bridge goes on to the ends of the longer surface"),
        ("NONE", "None", "The bridge goes on past the ends of both surfaces"))
FIELDS = ("width", "tension", "sense_1", "sense_2", "shape", "trim", "ends")


def settings_of(obj):
    settings = json.loads(obj[KEY])
    if isinstance(settings["trim"], str):   # 0.4.37 chose which of the surfaces to cut here
        settings.update(trim=settings["trim"] != "NONE", ends="BOTH")
    return settings


def selected(context):
    """The two open bodies to bridge, the active one first, or ()."""
    if context.mode != "OBJECT":
        return ()
    bodies = [obj for obj in context.selected_objects if obj.get(BREP_KEY)]
    if len(bodies) != 2 or not all(obj.get(SURFACE_KEY) for obj in bodies):
        return ()
    return tuple(sorted(bodies, key=lambda obj: obj != context.active_object))


def available(context):
    active = context.active_object
    return bool(selected(context)) or context.mode == "OBJECT" and active is not None and KEY in active


def consumed(sources, trim):
    """The sources that go on as part of the bridged body, so are hidden behind it."""
    return tuple(sources) if trim else ()


def surface_items(context, sources, pending=None):
    items = []
    for obj in sources:
        result = (pending or {}).get(obj)
        if obj is None or not (result or obj.get(BREP_KEY)):
            raise ValueError("A bridged surface is missing.")
        if result["solid"] if result is not None else not obj.get(SURFACE_KEY):
            raise ValueError("Bridge Surface needs open bodies. A source is a closed solid.")
        items.append(solid_payload(context, obj, result and result["brep"]))
    return items


def request(context, sources, settings, pending=None):
    return {"action": "BRIDGE_SURFACE", "surfaces": surface_items(context, sources, pending),
            "width": settings["width"], "tension": settings["tension"], "shape": settings["shape"],
            "trim": settings["trim"], "ends": settings["ends"],
            "senses": [settings["sense_1"], settings["sense_2"]]}


def build(context, obj, pending=None):
    """Recompute a bridge after a source changed (history rebuild)."""
    return run_engine(context, request(context, operands(obj), settings_of(obj), pending))


class CADWORKBENCH_OT_bridge_surface(viewport_dialog.ViewportDialog, bpy.types.Operator):
    bl_idname = "cad_workbench.bridge_surface"
    bl_label = "Bridge Surface"
    bl_description = ("Join two open bodies that cross or stand apart with a smooth surface. "
                      "What lies behind the bridge is cut off")
    bl_options = {"UNDO"}

    width: FloatProperty(name="Width (mm)", default=10.0, min=0.001, soft_max=100000.0, precision=3,
                         options={"SKIP_SAVE"},
                         description="Distance between the two lines where the bridge meets the surfaces")
    tension: FloatProperty(name="Tension", default=1.0, min=0.05, max=3.0, precision=2, step=1,
                           options={"SKIP_SAVE"},
                           description="How far the bridge goes on along the surfaces before it turns: "
                                       "1 is close to a round fillet, more is a tighter corner")
    sense_1: BoolProperty(name="Sense 1", default=True, options={"SKIP_SAVE"},
                          description="Which side of surface 1 the bridge is on")
    sense_2: BoolProperty(name="Sense 2", default=True, options={"SKIP_SAVE"},
                          description="Which side of surface 2 the bridge is on")
    shape: EnumProperty(name="Shape", items=SHAPES, options={"SKIP_SAVE"})
    ends: EnumProperty(name="Trim Walls", items=ENDS, options={"SKIP_SAVE"})
    trim: BoolProperty(name="Trim Surfaces", default=True, options={"SKIP_SAVE"},
                       description="Cut both surfaces off behind the bridge and join all three. "
                                   "Off leaves them as they are and makes the bridge a body of its own")
    target: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        # A History edit names its bridge in `target`, whatever is selected.
        return context.mode == "OBJECT"

    def prepare(self, context):
        """Find the bridge to edit or the two surfaces, and fill in the settings that were not given."""
        if not self.target and not selected(context):
            active = context.active_object
            if active is not None and KEY in active:
                self.target = active.name
        if self.target:
            target = bpy.data.objects.get(self.target)
            if target is None or KEY not in target:
                raise ValueError("The bridge surface is missing.")
            sources, start = operands(target), settings_of(target)
        else:
            sources = selected(context)
            if not sources:
                raise ValueError(SELECTION + ".")
            view = context.region_data.view_rotation @ Vector((0, 0, 1)) if context.region_data else (0, 0, 1)
            start = {}
            if not all(self.properties.is_property_set(name) for name in ("width", "sense_1", "sense_2")):
                guess = run_engine(context, {"action": "BRIDGE_SURFACE_GUESS", "toward": list(view),
                                             "surfaces": surface_items(context, sources)})
                start = {"width": guess["width"], "sense_1": guess["senses"][0], "sense_2": guess["senses"][1]}
        for name, value in start.items():
            if not self.properties.is_property_set(name):
                setattr(self, name, value)
        self.sources = [obj.name if obj is not None else "" for obj in sources]

    def bodies(self):
        return tuple(bpy.data.objects.get(name) for name in self.sources)

    def settings(self):
        return {name: getattr(self, name) for name in FIELDS}

    def invoke(self, context, event):
        try:
            self.prepare(context)
        except curves.ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        if operation_preview.available(context):
            target = bpy.data.objects.get(self.target) if self.target else None
            self.preview = operation_preview.OperationPreview(
                context, replace=(target,) if target else (), matrix=placement(target) if target else None)
            self.check(context)
        return (viewport_dialog.start(self, context, None)
                or context.window_manager.invoke_props_dialog(self, width=300))

    def check(self, context):
        if preview := getattr(self, "preview", None):
            hidden = [obj for obj in (bpy.data.objects.get(self.target) if self.target else None,
                                      *consumed(self.bodies(), self.trim)) if obj is not None]
            preview.replace = frozenset(obj.session_uid for obj in hidden)
            try:
                target = bpy.data.objects.get(self.target) if self.target else None
                preview.queue(with_origin(target, request(context, self.bodies(), self.settings())))
            except curves.ERRORS as error:
                preview.queue(None)
                preview.error = str(error)
        return True

    def draw(self, context):
        for number, body in enumerate(self.bodies(), 1):
            viewport_dialog.note(self.layout, body.name if body else "Missing", icon="SURFACE_DATA", role=str(number))
        self.layout.prop(self, "width")
        if self.shape == "G2":
            self.layout.prop(self, "tension")
        row = self.layout.row(align=True)
        row.prop(self, "sense_1", toggle=True)
        row.prop(self, "sense_2", toggle=True)
        self.layout.row(align=True).prop(self, "shape", expand=True)
        self.layout.label(text="Trim Walls")
        self.layout.row(align=True).prop(self, "ends", expand=True)
        self.layout.prop(self, "trim")
        if (preview := getattr(self, "preview", None)) and preview.error:
            self.layout.label(text=preview.error, icon="ERROR")

    def execute(self, context):
        try:
            if not getattr(self, "sources", None):
                self.prepare(context)
            sources, settings = self.bodies(), self.settings()
            target = bpy.data.objects.get(self.target) if self.target else None
            if self.target and (target is None or KEY not in target):
                raise ValueError("The bridge surface is missing.")
            step = with_origin(target, request(context, sources, settings))
            preview = getattr(self, "preview", None)
            result = (preview.take(step, wait=True) if preview is not None else None) or run_engine(context, step)
            before = ()
            if target is None:
                target = apply_solid(context, "CAD Bridge Surface", result, center=True)
                target.cad_workbench_operand_a, target.cad_workbench_operand_b = sources
            else:
                before = consumed(sources, settings_of(target)["trim"])
                rebuild_history(context, {target: result})
            target[KEY] = json.dumps(settings)
        except curves.ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        finally:
            self.cancel(context)
        after = consumed(sources, settings["trim"])
        for obj in after:
            if obj not in before or not obj.get(HISTORY_HIDDEN_KEY):
                hide_history_source(context, obj)
        for obj in before:
            if obj not in after and obj.get(HISTORY_HIDDEN_KEY):
                show_history_source(context, obj)
        cad_interaction.clear_selection(context)
        return {"FINISHED"}

    def cancel(self, context):
        if preview := getattr(self, "preview", None):
            preview.close()


def register():
    bpy.utils.register_class(CADWORKBENCH_OT_bridge_surface)


def unregister():
    bpy.utils.unregister_class(CADWORKBENCH_OT_bridge_surface)
