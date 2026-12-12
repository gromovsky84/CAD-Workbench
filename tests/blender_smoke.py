"""CAD Workbench smoke test inside Blender (background mode).

Do not run directly; use tests/run_tests.py, which sets BLENDER_USER_RESOURCES to a
temporary profile so the user's own Blender setup is never touched.
  blender -b --factory-startup --python tests/blender_smoke.py -- <zip> <outdir>
"""
import os, sys, traceback
from pathlib import Path
import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
archive, out = Path(argv[0]), Path(argv[1])
out.mkdir(parents=True, exist_ok=True)
results = []

ONLY = [word for word in os.environ.get("CAD_SMOKE_ONLY", "").split(",") if word]   # e.g. "accept history"

def step(name, fn):
    if ONLY and name != "install+enable" and not any(word in name for word in ONLY):
        return
    try:
        info = fn()
        results.append(("PASS", name, info))
    except Exception as e:
        results.append(("FAIL", name, f"{type(e).__name__}: {e}"))
        traceback.print_exc()

def install():
    r = bpy.ops.extensions.package_install_files('EXEC_DEFAULT', filepath=str(archive), repo="user_default", enable_on_install=True)
    assert r == {"FINISHED"}, r
step("install+enable", install)
mod_name = next(a.module for a in bpy.context.preferences.addons if a.module.endswith("cad_workbench"))
addon = sys.modules[mod_name]

step("engine CHECK", lambda: addon.run_engine(bpy.context, {"action": "CHECK"}))

def props(op):
    rna = op.get_rna_type()
    return {p.identifier: p.type for p in rna.properties if p.identifier != "rna_type"}
ops = sorted(dir(bpy.ops.cad_workbench))
with open(out / "operators.txt", "w", encoding="utf-8") as f:
    for name in ops:
        f.write(f"{name}: {props(getattr(bpy.ops.cad_workbench, name))}\n")
results.append(("INFO", "operators", len(ops)))

for obj in list(bpy.context.scene.objects):
    bpy.data.objects.remove(obj, do_unlink=True)
state = {}

def describe(o):
    assert o is not None and addon.BREP_KEY in o, "no B-rep stored"
    return f"{o.name} [{o.type}] brep={len(o[addon.BREP_KEY])} chars"

def box():
    assert bpy.ops.cad_workbench.primitive(kind="BOX", length=12, width=10, height=5) == {"FINISHED"}
    o = bpy.context.active_object; state["box"] = o
    return describe(o)
step("primitive BOX", box)

def cyl():
    assert bpy.ops.cad_workbench.primitive(kind="CYLINDER", radius=2, height=8) == {"FINISHED"}
    o = bpy.context.active_object; state["cyl"] = o
    o.location = (0.006, 0.005, -0.001); bpy.context.view_layer.update()
    return describe(o)
step("primitive CYLINDER", cyl)

def sphere():
    assert bpy.ops.cad_workbench.primitive(kind="SPHERE", radius=3) == {"FINISHED"}
    o = bpy.context.active_object; o.location.x = 0.05
    return o.name
step("primitive SPHERE", sphere)

def boolean_cut():
    bpy.ops.object.select_all(action="DESELECT")
    state["cyl"].select_set(True); state["box"].select_set(True)
    bpy.context.view_layer.objects.active = state["box"]
    # The viewport panel shows Base and Cutter in framed notes, not as orange section headings.
    dialog = sys.modules[mod_name + ".viewport_dialog"]
    seen = {}

    # A plain operator borrowing Boolean's draw: unregistering a subclass of a registered operator
    # breaks the original's poll for the rest of the session.
    boolean = addon.CADWORKBENCH_OT_boolean

    class Probe(bpy.types.Operator):
        bl_idname = "cad_workbench.test_boolean_rows"
        bl_label = "Boolean rows probe"
        kind: boolean.__annotations__["kind"]
        swap: boolean.__annotations__["swap"]
        draw, ordered_bodies = boolean.draw, boolean.ordered_bodies

        def execute(self, context):
            panel = dialog.DialogPanel.__new__(dialog.DialogPanel)
            panel.operator, panel.passive, panel.draw_method, panel.title = self, True, "draw", "CAD Boolean"
            seen["rows"] = [[f"{cell[0]}:{cell[2] if cell[0] == 'NOTE' else ''}:{cell[3]}" for cell in row]
                            for row in panel.rows(context)]
            return {"FINISHED"}

    bpy.utils.register_class(Probe)
    try:
        bpy.ops.cad_workbench.test_boolean_rows(kind="CUT")
    finally:
        bpy.utils.unregister_class(Probe)
    rows = seen["rows"]
    assert [f"NOTE:Base:{state['box'].name}"] in rows and [f"NOTE:Cutter:{state['cyl'].name}"] in rows, rows
    assert not any(cell.startswith("HEADING") for row in rows for cell in row), rows
    assert bpy.ops.cad_workbench.boolean(kind="CUT") == {"FINISHED"}
    o = bpy.context.active_object; state["cut"] = o
    return f"{describe(o)} operands={[x.name for x in addon.operands(o) if x]}"
step("boolean CUT", boolean_cut)

def export_import():
    bpy.ops.object.select_all(action="DESELECT")
    state["cut"].select_set(True); bpy.context.view_layer.objects.active = state["cut"]
    p = out / "cut.step"
    assert bpy.ops.cad_workbench.export_step(filepath=str(p)) == {"FINISHED"}
    assert bpy.ops.cad_workbench.import_step(filepath=str(p)) == {"FINISHED"}
    return f"step={p.stat().st_size}B imported {describe(bpy.context.active_object)}"
step("STEP export/import", export_import)

def edge_features():
    assert bpy.ops.cad_workbench.primitive(kind="BOX", length=20, width=20, height=10) == {"FINISHED"}
    base = bpy.context.active_object; base.location.y = 0.1
    # `target` means "edit an existing history step"; new features act on the active object.
    assert bpy.ops.cad_workbench.chamfer(edge=1, distance=1.0) == {"FINISHED"}
    ch = bpy.context.active_object
    assert ch is not base, "chamfer did not create a new step"
    assert bpy.ops.cad_workbench.direct_feature(kind="FILLET", element=3, distance=1.5) == {"FINISHED"}
    fi = bpy.context.active_object; state["fillet"] = fi
    assert fi is not ch, "fillet did not create a new step"
    # edit the chamfer step through history and check it is stored
    assert bpy.ops.cad_workbench.chamfer(target=ch.name, edge=1, distance=0.5) == {"FINISHED"}
    return f"chamfer {describe(ch)}; fillet {describe(fi)}"
step("chamfer + fillet", edge_features)

def edge_feature_panel():
    """Rows of the Fillet Edge viewport panel: a framed "N edges selected" note and a Fillet/Chamfer switch."""
    dialog = sys.modules[mod_name + ".viewport_dialog"]
    features = sys.modules[mod_name + ".direct_features"]
    seen = {}

    class Probe(features.CADWORKBENCH_OT_direct_feature):
        bl_idname = "cad_workbench.test_panel_rows"
        bl_label = "Panel rows probe"

        def execute(self, context):
            panel = dialog.DialogPanel.__new__(dialog.DialogPanel)
            panel.operator, panel.passive, panel.draw_method, panel.title = self, True, "draw", "Fillet Edge"
            panel.editing, panel.area = None, type("Area", (), {"tag_redraw": lambda _: None})()
            seen["fillet"] = [[cell[0] + ":" + str(cell[3]) for cell in row] for row in panel.rows(context)]
            switch = next(cell for row in panel.rows(context) for cell in row
                          if cell[0] == "ENUM_VALUE" and cell[2] == "CHAMFER")
            panel.click(context, (*switch, (0, 0, 1, 1)))
            seen["kind"] = self.kind
            seen["chamfer"] = [[cell[0] + ":" + str(cell[3]) for cell in row] for row in panel.rows(context)]
            return {"FINISHED"}

    bpy.utils.register_class(Probe)
    try:
        bpy.ops.cad_workbench.test_panel_rows(kind="FILLET", edge_set="[1, 2, 3]", distance=1.0)
    finally:
        bpy.utils.unregister_class(Probe)
    fillet, chamfer = seen["fillet"], seen["chamfer"]
    assert fillet[0] == ["NOTE:3 edges selected"], fillet
    assert fillet[1] == ["ENUM_VALUE:Fillet", "ENUM_VALUE:Chamfer"], fillet
    assert not any(cell.startswith("HEADING") for row in fillet for cell in row), fillet
    assert seen["kind"] == "CHAMFER", seen["kind"]
    assert not any("Profile" in cell for row in chamfer for cell in row), chamfer
    assert any(cell == "NUMBER:Distance (mm)" for row in chamfer for cell in row), chamfer
    return f"fillet {fillet}; chamfer {chamfer}"
step("edge feature panel", edge_feature_panel)

def preview_density():
    """Custom Preview Quality reaches the engine, and a drag's coarse fillet mesh is refined on release."""
    from types import SimpleNamespace
    features = sys.modules[mod_name + ".direct_features"]
    ctx, scene = bpy.context, bpy.context.scene
    source = state["fillet"].cad_workbench_operand_a
    request = features.feature_request(source, {"kind": "FILLET", "edge": 5, "distance": 1.0})
    scene.cad_workbench_preview_quality = "MEDIUM"
    coarse_mesh = addon.drag_resolution(ctx)
    assert coarse_mesh == addon.preview_resolution(ctx, quality="LOW"), coarse_mesh
    coarse = addon.run_engine(ctx, request, resolution=coarse_mesh)
    drag = SimpleNamespace(preview_result=coarse, preview_amount=1.0, distance=1.0, drag_mesh=coarse_mesh,
                           kind="FILLET", preview_source=state["fillet"])
    features.CADWORKBENCH_OT_direct_feature.refine_preview(drag, ctx)
    fine = addon.run_engine(ctx, request)
    assert drag.preview_result["brep"] == coarse["brep"]
    assert len(drag.preview_result["triangles"]) == len(fine["triangles"]) > len(coarse["triangles"]), (
        len(coarse["triangles"]), len(drag.preview_result["triangles"]), len(fine["triangles"]))
    features.viewport.feature_preview(state["fillet"])
    scene.cad_workbench_preview_quality = "CUSTOM"
    scene.cad_workbench_custom_chord, scene.cad_workbench_custom_angle = 0.01, 0.1
    linear, angular = addon.preview_resolution(ctx)
    assert addon.resolution_fields(linear, angular).get("preview_custom"), (linear, angular)
    custom = addon.run_engine(ctx, request)
    scene.cad_workbench_preview_quality = "MEDIUM"
    assert len(custom["triangles"]) > len(fine["triangles"]), (len(custom["triangles"]), len(fine["triangles"]))
    return (f"drag {len(coarse['triangles'])} -> released {len(drag.preview_result['triangles'])} tris; "
            f"custom {len(custom['triangles'])}")
step("preview density (drag / custom)", preview_density)

def mirror():
    src = state["fillet"]
    bpy.ops.object.select_all(action="DESELECT")
    src.select_set(True); bpy.context.view_layer.objects.active = src
    assert bpy.ops.cad_workbench.mirror(plane="YZ") == {"FINISHED"}
    assert bpy.context.active_object is not src
    return describe(bpy.context.active_object)
step("mirror", mirror)

def mesh_copy():
    bpy.ops.object.select_all(action="DESELECT")
    o = state["fillet"]; o.select_set(True); bpy.context.view_layer.objects.active = o
    assert bpy.ops.cad_workbench.mesh_copy() == {"FINISHED"}
    m = bpy.context.active_object
    assert m.type == "MESH" and len(m.data.polygons) > 0
    assert m.data.has_custom_normals, "mesh copy has no custom normals from the CAD surfaces"
    return f"{m.name} polys={len(m.data.polygons)}"
step("mesh copy", mesh_copy)

def bridge_curve():
    import json
    from mathutils import Matrix
    curves = sys.modules[mod_name + ".curves"]
    bridge = sys.modules[mod_name + ".bridge"]
    ctx = bpy.context
    ctx.workspace[addon.WORKSPACE_KEY] = True
    a = curves.create_profile(ctx, "Bridge A", Matrix.Identity(4),
                              sketch={"kind": "POLY", "points": [[0, 0, 0], [10, 0, 0]], "closed": False})
    b = curves.create_profile(ctx, "Bridge B", Matrix.Identity(4),
                              sketch={"kind": "POLY", "points": [[20, 10, 5], [30, 10, 5]], "closed": False})
    sys.modules[mod_name + ".cad_interaction"].clear_selection(ctx)
    bpy.ops.object.select_all(action="DESELECT")
    a.select_set(True); b.select_set(True); ctx.view_layer.objects.active = a
    assert bpy.ops.cad_workbench.bridge_curve(start_continuity="G2", end_continuity="G1") == {"FINISHED"}
    made = ctx.active_object
    assert bridge.is_bridge(made) and curves.TRIMMED_KEY in made, "no bridge curve"
    config = bridge.settings(made)
    assert config["position"] == [1.0, 0.0] and config["continuity"] == ["G2", "G1"], config
    assert json.loads(made[curves.TRIMMED_KEY])["degree"] == 4
    # A bridge is a curve: it extrudes, and the extrusion follows when a source curve moves its point.
    made.select_set(True); ctx.view_layer.objects.active = made
    assert bpy.ops.cad_workbench.extrude_curve(distance=3) == {"FINISHED"}
    body = ctx.active_object
    assert addon.BREP_KEY in body and body.cad_workbench_operand_a == made
    before_curve, before_body = made[curves.TRIMMED_KEY], body[addon.BREP_KEY]
    sketch = json.loads(a[curves.SKETCH_KEY]); sketch["points"][1] = [12, -3, 0]
    curves.commit_points(ctx, {a: (curves.SKETCH_KEY, json.dumps(sketch))})
    assert made[curves.TRIMMED_KEY] != before_curve, "the bridge did not follow its source"
    assert json.loads(made[curves.TRIMMED_KEY])["poles"][0][:2] == [12, -3]
    assert body[addon.BREP_KEY] != before_body, "the extrusion of the bridge was not rebuilt"
    # Edit the step through history: G0 at both ends makes a straight line.
    assert bpy.ops.cad_workbench.bridge_curve(target=made.name, start_continuity="G0", end_continuity="G0") == {"FINISHED"}
    assert json.loads(made[curves.TRIMMED_KEY])["degree"] == 1
    # A body edge: Face tangency by default on an open surface edge.
    sheet_curve = curves.create_profile(ctx, "Bridge Sheet", Matrix.Identity(4),
                                        sketch={"kind": "POLY", "points": [[0, 40, 0], [10, 40, 0]], "closed": False})
    bpy.ops.object.select_all(action="DESELECT"); sheet_curve.select_set(True); ctx.view_layer.objects.active = sheet_curve
    assert bpy.ops.cad_workbench.extrude_curve(distance=10) == {"FINISHED"}
    sheet = ctx.active_object
    model = sys.modules[mod_name + ".viewport"].geometry(ctx, sheet)
    top = next(i for i, edge in enumerate(model.edges, 1)
               if edge and all(abs(p.z * addon.millimeters_per_unit(ctx.scene) - 10) < 1e-4 for p in edge))
    bpy.ops.object.select_all(action="DESELECT")
    sel = ctx.window_manager.cad_workbench_selection
    sel.body, sel.kind, sel.index, sel.edge_set = sheet, "EDGE", top, ""
    sheet.select_set(True); b.select_set(True); ctx.view_layer.objects.active = sheet
    assert bpy.ops.cad_workbench.bridge_curve() == {"FINISHED"}
    edge_bridge = ctx.active_object
    config = bridge.settings(edge_bridge)
    assert config["edges"] == [top, 0] and config["tangent"][0] == "FACE", config
    return f"{made.name} G2/G1 -> follows source, G0 line; edge bridge {edge_bridge.name} edge {top} FACE"
step("bridge curve", bridge_curve)

def freeze_history():
    # Counts engine calls in order: run it without the parallel scheduler, which replays deferred steps.
    prefs = bpy.context.preferences.addons[mod_name].preferences
    saved, prefs.parallel_processes = prefs.parallel_processes, 1
    try:
        return freeze_history_steps()
    finally:
        prefs.parallel_processes = saved

def freeze_history_steps():
    ctx = bpy.context
    assert bpy.ops.cad_workbench.primitive(kind="BOX", length=20, width=20, height=10) == {"FINISHED"}
    base = ctx.active_object; base.location = (0.3, 0, 0)
    assert bpy.ops.cad_workbench.primitive(kind="CYLINDER", radius=3, height=30) == {"FINISHED"}
    tool = ctx.active_object; tool.location = (0.3, 0, -0.01)
    ctx.view_layer.update()
    bpy.ops.object.select_all(action="DESELECT")
    tool.select_set(True); base.select_set(True); ctx.view_layer.objects.active = base
    assert bpy.ops.cad_workbench.boolean(kind="CUT") == {"FINISHED"}
    cut = ctx.active_object
    assert bpy.ops.cad_workbench.chamfer(edge=1, distance=1.0) == {"FINISHED"}
    top = ctx.active_object
    calls, mesh_skipped = [], []
    original = addon.run_engine
    chamfers = sys.modules[mod_name + ".chamfers"]

    def counted(context, request, *args, **kwargs):
        calls.append(request["action"])
        mesh_skipped.append(addon._brep_only)
        return original(context, request, *args, **kwargs)

    def edit_tool(radius):
        calls.clear()
        addon.run_engine = chamfers.run_engine = counted
        try:
            addon.update_primitive(ctx, tool, (radius, 30.0))
        finally:
            addon.run_engine = chamfers.run_engine = original
        return list(calls)

    # A step recomputed to the same B-rep does not recompute what is built on it.
    same = addon.build_primitive(ctx, "CYLINDER", tuple(tool[addon.DIMENSIONS_KEY]))
    assert same["brep"] == tool[addon.BREP_KEY], "a primitive rebuilt with the same size changed its B-rep"
    calls.clear(); addon.run_engine = chamfers.run_engine = counted
    try:
        addon.rebuild_history(ctx, {tool: same})
    finally:
        addon.run_engine = chamfers.run_engine = original
    assert calls == [], calls
    # Frozen cut: editing the cutter stops at the cut; it is marked stale.
    before = cut[addon.BREP_KEY], top[addon.BREP_KEY]
    assert bpy.ops.cad_workbench.history_freeze(target=cut.name) == {"FINISHED"}
    made = edit_tool(4.0)
    assert made == ["PRIMITIVE"], made
    assert (cut[addon.BREP_KEY], top[addon.BREP_KEY]) == before and cut.get(addon.STALE_KEY)
    # Unfreezing recomputes the stale cut and the chamfer on it.
    assert bpy.ops.cad_workbench.history_freeze(target=cut.name) == {"FINISHED"}
    assert addon.FROZEN_KEY not in cut and addon.STALE_KEY not in cut
    assert cut[addon.BREP_KEY] != before[0] and top[addon.BREP_KEY] != before[1]
    # Freezing the last step also skips the hidden steps that only feed it.
    assert cut.get(addon.HISTORY_HIDDEN_KEY)
    assert bpy.ops.cad_workbench.history_freeze(target=top.name) == {"FINISHED"}
    before = cut[addon.BREP_KEY], top[addon.BREP_KEY]
    made = edit_tool(3.5)
    assert made == ["PRIMITIVE"], made
    assert (cut[addon.BREP_KEY], top[addon.BREP_KEY]) == before
    assert cut.get(addon.STALE_KEY) and top.get(addon.STALE_KEY)
    assert bpy.ops.cad_workbench.history_freeze(target=top.name) == {"FINISHED"}
    assert not cut.get(addon.STALE_KEY) and not top.get(addon.STALE_KEY)
    assert cut[addon.BREP_KEY] != before[0] and top[addon.BREP_KEY] != before[1]
    mesh_skipped.clear()
    made = edit_tool(3.0)
    assert made == ["PRIMITIVE", "BOOLEAN", "CHAMFER"], made
    # The hidden cut comes back without a viewport mesh; the visible chamfer keeps its mesh.
    assert mesh_skipped == [False, True, False], mesh_skipped
    assert not addon._brep_only and top.visible_get() and not cut.visible_get()
    model = addon.viewport.geometry(ctx, cut)
    assert model is not None and model.triangles, "a hidden step is not meshed when asked for"
    return (f"same B-rep: 0 calls; frozen {cut.name}/{top.name}: only the primitive; unfreeze recomputes; "
            "hidden cut recomputed without a mesh")
step("freeze history", freeze_history)

def accept_history():
    """Accept History: the body keeps its shape, loses its steps and links, the hidden steps go away,
    the visible cutter stays, and editing that cutter no longer recomputes anything."""
    ctx = bpy.context
    assert bpy.ops.cad_workbench.primitive(kind="BOX", length=20, width=20, height=10) == {"FINISHED"}
    base = ctx.active_object; base.location = (-0.3, 0, 0)
    assert bpy.ops.cad_workbench.primitive(kind="CYLINDER", radius=3, height=30) == {"FINISHED"}
    tool = ctx.active_object; tool.location = (-0.3, 0, -0.01)
    ctx.view_layer.update()
    bpy.ops.object.select_all(action="DESELECT")
    tool.select_set(True); base.select_set(True); ctx.view_layer.objects.active = base
    assert bpy.ops.cad_workbench.boolean(kind="CUT") == {"FINISHED"}
    cut = ctx.active_object
    assert addon.history_inputs(cut) == (base, tool), addon.history_inputs(cut)
    # Earlier steps may leave a CAD edge selection behind: the new fillet must act on this cut.
    addon.cad_mode.clear_selection(ctx)
    bpy.ops.object.select_all(action="DESELECT")
    cut.select_set(True); ctx.view_layer.objects.active = cut
    before = set(bpy.data.objects)
    assert bpy.ops.cad_workbench.direct_feature(kind="FILLET", element=1, distance=1.0) == {"FINISHED"}
    made = [o for o in bpy.data.objects if o not in before]
    assert len(made) == 1, [o.name for o in made]
    top = made[0]
    assert addon.history_inputs(top) == (cut,), [getattr(o, "name", o) for o in addon.history_inputs(top)]
    tool.hide_set(False); tool.hide_viewport = False   # a visible source stays a body of its own
    tool.pop(addon.HISTORY_HIDDEN_KEY, None)
    shape, name = top[addon.BREP_KEY], top.name
    hidden = [o.name for o in (cut, base)]
    # The History panel showing a hidden step must not keep that step alive.
    options = ctx.window_manager.cad_workbench_history_options
    options.root, options.node = top, cut
    assert bpy.ops.cad_workbench.history_accept(target=name) == {"FINISHED"}
    top = bpy.data.objects[name]
    assert top[addon.BREP_KEY] == shape, "the accepted body changed its shape"
    assert addon.history_inputs(top) == (), addon.history_inputs(top)
    assert top.cad_workbench_operand_a is None and top.cad_workbench_operand_b is None
    left = [key for key in top.keys() if key.startswith("cad_workbench_")]
    assert addon.FILLET_FACES_KEY in left and not any("direct_feature" in key for key in left), left
    assert all(n not in bpy.data.objects for n in hidden), [n for n in hidden if n in bpy.data.objects]
    assert tool.name in bpy.data.objects, "the visible cutter was deleted"
    model = addon.viewport.geometry(ctx, top)
    assert model is not None and model.triangles and model.fillet_faces, "the accepted body does not draw"
    request = addon.viewport.preview_request(top)
    assert request["adaptive"], request
    calls, original = [], addon.run_engine

    def counted(context, req, *args, **kwargs):
        calls.append(req["action"])
        return original(context, req, *args, **kwargs)

    addon.run_engine = counted
    try:
        addon.update_primitive(ctx, tool, (2.0, 30.0))
    finally:
        addon.run_engine = original
    assert calls == ["PRIMITIVE"] and top[addon.BREP_KEY] == shape, calls
    bpy.ops.ed.undo_push(message="accept")
    return f"{name}: {len(left)} keys kept, {len(hidden)} hidden steps deleted, cutter edit recomputes nothing"
step("accept history", accept_history)

def overdrive():
    """Fillet and Chamfer with Overdrive: stored in the step, kept when History edits the size."""
    import json
    ctx = bpy.context
    assert bpy.ops.cad_workbench.primitive(kind="BOX", length=40, width=40, height=20) == {"FINISHED"}
    base = ctx.active_object; base.location = (0, 0.4, 0)
    addon.cad_mode.clear_selection(ctx)
    before = set(bpy.data.objects)
    assert bpy.ops.cad_workbench.direct_feature(kind="FILLET", element=1, distance=8.0, overdrive=True) == {"FINISHED"}
    fillet = next(o for o in bpy.data.objects if o not in before)
    direct_features = sys.modules[mod_name + ".direct_features"]
    assert direct_features.settings_for(fillet).get("overdrive"), direct_features.settings_for(fillet)
    assert bpy.ops.cad_workbench.direct_feature(target=fillet.name, kind="FILLET", element=1, distance=6.0) == {"FINISHED"}
    settings = direct_features.settings_for(fillet)
    assert settings.get("overdrive") and abs(settings["distance"] - 6.0) < 1e-6, settings
    ctx.view_layer.objects.active = base; base.hide_set(False); base.hide_viewport = False
    before = set(bpy.data.objects)
    assert bpy.ops.cad_workbench.chamfer(edge=2, distance=3.0, overdrive=True) == {"FINISHED"}
    chamfer = next(o for o in bpy.data.objects if o not in before)
    chamfers = sys.modules[mod_name + ".chamfers"]
    assert chamfers.settings_for(chamfer).get("overdrive"), chamfers.settings_for(chamfer)
    assert bpy.ops.cad_workbench.chamfer(target=chamfer.name, edge=2, distance=2.0) == {"FINISHED"}
    assert chamfers.settings_for(chamfer).get("overdrive"), chamfers.settings_for(chamfer)
    options = sys.modules[mod_name + ".history_ui"].parameters(ctx, fillet, -1)
    assert options[1].get("overdrive") is True, options
    return f"{fillet.name} and {chamfer.name} keep Overdrive through History edits"
step("overdrive", overdrive)

def parallel_history():
    """Two independent chamfer branches feeding a union: one parallel wave of 2, then the union."""
    ctx = bpy.context
    pool = sys.modules[mod_name + ".engine_pool"]
    prefs = ctx.preferences.addons[mod_name].preferences
    branches = []
    for x in (0.0, 0.005):
        assert bpy.ops.cad_workbench.primitive(kind="BOX", length=10, width=10, height=10) == {"FINISHED"}
        body = ctx.active_object; body.location = (x, 0, 0)
        ctx.view_layer.update()
        assert bpy.ops.cad_workbench.chamfer(edge=1, distance=1.0) == {"FINISHED"}
        branches.append((body, ctx.active_object))
    bpy.ops.object.select_all(action="DESELECT")
    for _, top in branches:
        top.select_set(True)
    ctx.view_layer.objects.active = branches[0][1]
    assert bpy.ops.cad_workbench.boolean(kind="FUSE") == {"FINISHED"}
    union = ctx.active_object
    waves = []
    compute = pool.Batch.compute

    def counted(self, run_many):
        waves.append(len(self.wanted))
        return compute(self, run_many)

    def rebuild(size, processes):
        prefs.parallel_processes = processes
        # Different sizes: identical boxes give identical chamfer requests, which run once.
        pending = {body: addon.build_primitive(ctx, "BOX", (size + i, size, size))
                   for i, (body, _) in enumerate(branches)}
        addon.rebuild_history(ctx, pending)
        return [top[addon.BREP_KEY] for _, top in branches] + [union[addon.BREP_KEY]]

    saved = prefs.parallel_processes
    pool.Batch.compute = counted
    try:
        parallel = rebuild(12.0, 4)
        assert waves == [2, 1], waves
        waves.clear()
        rebuild(11.0, 1)
        assert waves == [], waves
        assert rebuild(12.0, 1) == parallel, "parallel rebuild differs from the sequential one"
    finally:
        pool.Batch.compute = compute
        prefs.parallel_processes = saved
    return f"waves {[2, 1]}, same B-rep as sequential"
step("parallel history", parallel_history)

def save_reload():
    f = out / "history.blend"; name = state["cut"].name
    bpy.ops.wm.save_as_mainfile(filepath=str(f))
    bpy.ops.wm.open_mainfile(filepath=str(f))
    o = bpy.data.objects[name]
    assert addon.BREP_KEY in o
    return f"reloaded {name}, operands={[x.name for x in addon.operands(o) if x]}"
step("save/reload history", save_reload)

print("\n===== CAD SMOKE RESULTS", bpy.app.version_string)
for r in results:
    print(*r, sep=" | ")
(out / "results.txt").write_text("\n".join(" | ".join(map(str, r)) for r in results), encoding="utf-8")
