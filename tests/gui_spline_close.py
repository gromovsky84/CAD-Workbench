"""Spline drawing: the Spline Type dialog must stay open after closing the loop or right-click finishing.

Run through tests/run_tests.py --gui (temporary profile):
  blender --factory-startup --enable-event-simulate --python tests/gui_spline_close.py -- <zip> <outdir>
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
def step(fn):
    steps.append(fn)
    return fn


def click(x, y, button="LEFTMOUSE"):
    simulate("MOUSEMOVE", "NOTHING", x, y)
    simulate(button, "PRESS", x, y)
    simulate(button, "RELEASE", x, y)


def splines():
    curves = module("curves")
    return [o for o in bpy.data.objects if curves.SKETCH_KEY in o
            and __import__("json").loads(o[curves.SKETCH_KEY])["kind"] == "BEZIER"]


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
    return 1.0


def draw_spline(finish):
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.cad_workbench.curve('INVOKE_DEFAULT', kind="BEZIER") == {"RUNNING_MODAL"}
    cx, cy = region.x + region.width * 0.5, region.y + region.height * 0.5
    points = [(cx - 150, cy - 80), (cx + 150, cy - 90), (cx + 10, cy + 140)]
    for x, y in points:
        click(x, y)
    if finish == "close":
        click(*points[0])                      # click the first point to close the loop
    else:
        click(cx + 60, cy + 160, "RIGHTMOUSE")  # right-click finishes an open spline


def dialog_open():
    return bool(module("curves")._spline_drafts)


@step
def close_loop():
    draw_spline("close")
    return 1.0


@step
def after_close():
    state["open_after_close"] = dialog_open()
    screenshot("1_after_closing_click")
    # The user then moves the mouse towards the dialog's buttons or away from it.
    _, _, region = view3d()
    cx, cy = region.x + region.width * 0.5, region.y + region.height * 0.5
    for i in range(1, 16):
        simulate("MOUSEMOVE", "NOTHING", cx - 150 + 20 * i, cy - 80 - 15 * i)
    return 1.0


@step
def still_open():
    # The dialog must survive the click's release and a short wait, until the user confirms it.
    ok = state["open_after_close"] and dialog_open()
    log("PASS" if ok else "FAIL", "Spline Type dialog stays open after closing the loop",
        f"right after: {state['open_after_close']}, 1 s later: {dialog_open()}")
    _, _, region = view3d()
    simulate("RET", "PRESS", region.x + region.width * 0.5, region.y + region.height * 0.5)
    simulate("RET", "RELEASE", region.x + region.width * 0.5, region.y + region.height * 0.5)
    return 1.0


@step
def confirmed():
    made = splines()
    closed = made and __import__("json").loads(made[-1][module("curves").SKETCH_KEY])["closed"]
    log("PASS" if len(made) == 1 and closed and not dialog_open() else "FAIL", "Enter confirms a closed spline",
        f"{len(made)} splines, closed={closed}")
    return 0.3


@step
def right_click_finish():
    draw_spline("rmb")
    return 1.0


@step
def after_right_click():
    ok = dialog_open()
    log("PASS" if ok else "FAIL", "Spline Type dialog stays open after right-click finish", ok)
    screenshot("2_after_right_click")
    _, _, region = view3d()
    x, y = region.x + region.width * 0.85, region.y + region.height * 0.25
    simulate("MOUSEMOVE", "NOTHING", x, y)
    simulate("RIGHTMOUSE", "PRESS", x, y)       # accept with a right-click on empty space
    simulate("RIGHTMOUSE", "RELEASE", x, y)
    return 1.0


@step
def confirmed_open():
    log("PASS" if len(splines()) == 2 else "FAIL", "right-click on empty space accepts Spline Type", f"{len(splines())} splines")
    return 0.5


def sketch_of(obj):
    import json
    return json.loads(obj["cad_workbench_sketch"])


@step
def history_points():
    import gc
    obj = splines()[-1]
    state["spline"] = obj.name
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.cad_workbench.history_pick(target=obj.name)
        count = len(sketch_of(obj)["points"])
        bpy.ops.cad_workbench.sketch_point("INVOKE_DEFAULT", target=obj.name, index=0, action="INSERT")
        inserted = len(sketch_of(obj)["points"])
        bpy.ops.cad_workbench.sketch_point("INVOKE_DEFAULT", target=obj.name, index=1, action="REMOVE")
        removed = len(sketch_of(obj)["points"])
        log("PASS" if inserted == count + 1 and removed == count else "FAIL",
            "History adds and removes spline points", (count, inserted, removed))
        state["first"] = list(sketch_of(obj)["points"][0])
        assert bpy.ops.cad_workbench.sketch_point("INVOKE_DEFAULT", target=obj.name, index=0) == {"RUNNING_MODAL"}
    cls = module("viewport_dialog").DialogPanel
    panel = next((o for o in gc.get_objects() if isinstance(o, cls) and o.callback in module("viewport_dialog")._draw_handles), None)
    state["panel"] = panel
    with bpy.context.temp_override(window=window, area=area, region=region):
        panel.set_value(bpy.context, panel.operator, "z", state["first"][2] + 7)
    x, y = region.x + region.width * 0.85, region.y + region.height * 0.25
    simulate("MOUSEMOVE", "NOTHING", x, y)
    simulate("RIGHTMOUSE", "PRESS", x, y)
    simulate("RIGHTMOUSE", "RELEASE", x, y)
    return 0.5


@step
def history_point_moved():
    obj = bpy.data.objects[state["spline"]]
    z = sketch_of(obj)["points"][0][2]
    log("PASS" if abs(z - state["first"][2] - 7) < 1e-4 else "FAIL", "a point edited from History moves", z)
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        result = bpy.ops.cad_workbench.spline_type("EXEC_DEFAULT", target=obj.name, spline_type="CONTROL", degree=2)
    sketch = sketch_of(obj)
    ok = result == {"FINISHED"} and sketch.get("spline_type") == "CONTROL" and sketch.get("spline_degree") == 2
    log("PASS" if ok else "FAIL", "Spline Settings from History change type and degree", sketch.get("spline_degree"))
    screenshot("3_history_points")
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
