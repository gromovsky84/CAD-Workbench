"""Shift+right-click and Shift+Enter finish a spline and start the next one; one Spline Type panel applies to the
whole series. The panel's snap element toggles switch Blender's snapping elements.

Run through tests/run_tests.py --gui (temporary profile):
  blender --factory-startup --enable-event-simulate --python tests/gui_spline_series.py -- <zip> <outdir>
"""
import gc
import sys
import time
import traceback
from importlib import import_module
from pathlib import Path

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
archive, out = Path(argv[0]), Path(argv[1])
out.mkdir(parents=True, exist_ok=True)
results, state, steps = [], {}, []


def log(status, name, info=""):
    results.append((status, name, info))
    print("GUI", status, name, info, flush=True)


def finish():
    (out / "results.txt").write_text("\n".join(" | ".join(map(str, r)) for r in results), encoding="utf-8")
    bpy.ops.wm.quit_blender()


def view3d():
    window = bpy.context.window_manager.windows[0]
    area = max((a for a in window.screen.areas if a.type == "VIEW_3D"), key=lambda a: a.width * a.height)
    return window, area, next(r for r in area.regions if r.type == "WINDOW")


def screenshot(name):
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        bpy.ops.screen.screenshot_area(filepath=str((out / f"{name}.png").resolve()))


def module(name=""):
    return import_module(state["module"] + (f".{name}" if name else ""))


def controls():
    cls = module("offset_interaction").OffsetControls
    return next((o for o in gc.get_objects() if isinstance(o, cls) and o.callback is not None
                 and o.callback in module("offset_interaction")._draw_handles), None)


def simulate(kind, value, x, y):
    view3d()[0].event_simulate(kind, value, x=int(x), y=int(y))


def settled(ctrl):
    preview = ctrl.operator.preview
    return preview.request is not None and preview.completed == preview.request
def simulate_mod(kind, value, x, y, **mods):
    view3d()[0].event_simulate(kind, value, x=int(x), y=int(y), **mods)


def step(fn):
    steps.append(fn)
    return fn


def click(x, y, button="LEFTMOUSE", **mods):
    simulate_mod("MOUSEMOVE", "NOTHING", x, y, **mods)
    simulate_mod(button, "PRESS", x, y, **mods)
    simulate_mod(button, "RELEASE", x, y, **mods)


def splines():
    import json
    curves = module("curves")
    return [o for o in bpy.data.objects if curves.SKETCH_KEY in o and json.loads(o[curves.SKETCH_KEY])["kind"] == "BEZIER"]


def centre():
    _, _, region = view3d()
    return region.x + region.width * 0.5, region.y + region.height * 0.5


@step
def setup():
    r = bpy.ops.extensions.package_install_files('EXEC_DEFAULT', filepath=str(archive), repo="user_default",
                                                 enable_on_install=True)
    assert r == {"FINISHED"}, r
    state["module"] = next(a.module for a in bpy.context.preferences.addons if a.module.endswith("cad_workbench"))
    window, area, region = view3d()
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.cad_workbench.open() == {"FINISHED"}
        bpy.context.scene.tool_settings.use_snap = False
    return 1.0


@step
def first_spline():
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.cad_workbench.curve('INVOKE_DEFAULT', kind="BEZIER") == {"RUNNING_MODAL"}
    cx, cy = centre()
    for dx, dy in ((-200, 120), (-60, 160), (80, 120)):
        click(cx + dx, cy + dy)
    # Shift is held only for the finishing right-click.
    simulate_mod("RIGHTMOUSE", "PRESS", cx + 200, cy + 200, shift=True)
    simulate_mod("RIGHTMOUSE", "RELEASE", cx + 200, cy + 200, shift=True)
    return 0.5


@step
def second_spline():
    curves = module("curves")
    log("PASS" if not curves._spline_drafts and len(curves._series_display) == 1 and not splines() else "FAIL",
        "Shift+right-click keeps the spline tool drawing, the first spline waits in the series",
        (len(curves._spline_drafts), len(curves._series_display), len(splines())))
    cx, cy = centre()
    for dx, dy in ((-200, 0), (-60, 40), (80, 0)):
        click(cx + dx, cy + dy)
    simulate_mod("RET", "PRESS", cx, cy, shift=True)
    simulate_mod("RET", "RELEASE", cx, cy, shift=True)
    return 0.5


@step
def third_spline():
    curves = module("curves")
    log("PASS" if len(curves._series_display) == 2 and not curves._spline_drafts else "FAIL",
        "Shift+Enter adds a second spline to the series", len(curves._series_display))
    cx, cy = centre()
    for dx, dy in ((-200, -120), (-60, -80), (80, -120), (180, -100)):
        click(cx + dx, cy + dy)
    click(cx + 220, cy - 200, "RIGHTMOUSE")   # a plain right-click ends the series
    return 0.8


@step
def panel_open():
    curves = module("curves")
    drafts = list(curves._spline_drafts.values())
    ok = len(drafts) == 1 and len(drafts[0].others) == 2
    log("PASS" if ok else "FAIL", "one Spline Type panel opens for the three splines",
        [len(d.others) for d in drafts])
    screenshot("1_series_panel")
    if not ok:
        return None
    import gc
    panel = next((o for o in gc.get_objects() if isinstance(o, module("viewport_dialog").DialogPanel)
                  and o.callback in module("viewport_dialog")._draw_handles), None)
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        panel.operator.spline_type = "CONTROL"
        panel.operator.check(bpy.context)
    cx, cy = centre()
    simulate_mod("RET", "PRESS", cx, cy)
    simulate_mod("RET", "RELEASE", cx, cy)
    return 0.8


@step
def created():
    import json
    made = splines()
    types = sorted(json.loads(o[module("curves").SKETCH_KEY]).get("spline_type") for o in made)
    log("PASS" if len(made) == 3 and types == ["CONTROL"] * 3 else "FAIL",
        "the chosen Spline Type is applied to all three splines", types)
    screenshot("2_series_done")
    return 0.3


@step
def snap_toggles():
    from types import SimpleNamespace
    tools = bpy.context.scene.tool_settings
    editor, curves = module("sketch_editor"), module("curves")
    defaults = module("snap_state").SAVED_KEY in bpy.context.scene   # the CAD workspace saved the user's snapping
    tools.use_snap, tools.snap_elements = True, {"GRID", "VERTEX", "EDGE", "EDGE_MIDPOINT", "FACE"}
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        bpy.ops.cad_workbench.snap_element(element="GRID")
        no_grid = (tools.use_snap, set(tools.snap_elements))
        bpy.ops.cad_workbench.snap_element(element="GRID")
        tools.snap_elements = {"VERTEX"}
        bpy.ops.cad_workbench.snap_element(element="VERTEX")
        last_off = (tools.use_snap, set(tools.snap_elements))
        bpy.ops.cad_workbench.snap_element(element="FACE")
        face_on = (tools.use_snap, set(tools.snap_elements))
    ok = (defaults and no_grid == (True, {"VERTEX", "EDGE", "EDGE_MIDPOINT", "FACE"})
          and last_off == (False, {"VERTEX"}) and face_on == (True, {"VERTEX", "FACE"}))
    log("PASS" if ok else "FAIL", "snapping starts on; each element toggles alone, the last one turns Snapping off",
        (defaults, no_grid, last_off, face_on))
    plain = SimpleNamespace(ctrl=False, alt=False)
    tools.use_snap = False
    off = curves.curve_snap_modes(bpy.context, plain)
    tools.use_snap, tools.snap_elements = True, {"GRID"}
    grid_only = curves.curve_snap_modes(bpy.context, plain)
    ok = off == set() and grid_only == {"GRID"}
    log("PASS" if ok else "FAIL", "curve tools snap to nothing with Snapping off, and only to the elements switched on",
        (off, grid_only))
    keymap = bpy.context.window_manager.keyconfigs.addon.keymaps.get("Object Mode")
    found = [item for item in (keymap.keymap_items if keymap else ())
             if item.idname == "cad_workbench.modeling_shortcut" and item.type == "J"]
    ok = bool(found) and found[0].properties.operation == "SEW" and not found[0].shift
    log("PASS" if ok else "FAIL", "J runs Sew Surfaces", [(i.type, i.properties.operation) for i in found])
    return None


def runner():
    try:
        delay = steps[0]()
    except Exception as error:
        traceback.print_exc()
        log("FAIL", steps[0].__name__, f"{type(error).__name__}: {error}")
        finish()
        return None
    steps.pop(0)
    if delay is None or not steps:
        finish()
        return None
    return delay


bpy.app.timers.register(runner, first_interval=1.0)
