"""Interactive Thicken test in a real Blender window: manipulator drag, preview latency, right-click confirm.

Run through tests/run_tests.py --gui (temporary profile):
  blender --factory-startup --enable-event-simulate --python tests/gui_thicken.py -- <zip> <outdir>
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
SHELL = Path(__file__).with_name("data") / "open_box_shell.brep64"   # 20 x 20 x 10 mm box without top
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


@step
def make_surface_and_invoke():
    addon = module()
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        brep = SHELL.read_text()
        result = {**addon.run_engine(bpy.context, {"action": "PREVIEW", "brep": brep}), "brep": brep, "solid": False}
        surface = addon.apply_solid(bpy.context, "CAD Open Box", result)
        view = area.spaces.active.region_3d
        view.view_location, view.view_distance = (0.01, 0.01, 0.005), 0.09
        assert bpy.ops.cad_workbench.thicken('INVOKE_DEFAULT') == {"RUNNING_MODAL"}
    state["surface"] = surface.name
    log("PASS", "Thicken opens viewport panel (modal)")
    return 0.5


@step
def initial():
    ctrl = controls()
    assert ctrl is not None, "Thicken controls not running"
    if not settled(ctrl):
        return "wait"
    with bpy.context.temp_override(**dict(zip(("window", "area", "region"), view3d()))):
        handle = ctrl.projected_handle(bpy.context)
    log("PASS" if handle else "FAIL", "Thicken manipulator is shown", ctrl.operator.preview.error or "")
    screenshot("1_thicken_start")
    state["handle"] = handle
    return 0.2


@step
def drag():
    ctrl = controls()
    _, _, region = view3d()
    pixel, direction, ratio = state["handle"]
    start = region.x + pixel.x, region.y + pixel.y
    state["before"] = ctrl.operator.distance
    simulate("MOUSEMOVE", "NOTHING", *start)
    simulate("LEFTMOUSE", "PRESS", *start)
    pixels = 3 / ratio  # +3 mm along the arrow
    for i in range(1, 11):
        simulate("MOUSEMOVE", "NOTHING", start[0] + direction.x * pixels * i / 10, start[1] + direction.y * pixels * i / 10)
    simulate("LEFTMOUSE", "RELEASE", start[0] + direction.x * pixels, start[1] + direction.y * pixels)
    state["dragged"] = time.perf_counter()
    return 0.0


@step
def after_drag():
    ctrl = controls()
    if not settled(ctrl):
        return "wait"
    latency = time.perf_counter() - state["dragged"]
    d = ctrl.operator.distance
    log("PASS" if abs(d - (state["before"] + 3)) < 0.2 else "FAIL", "drag arrow changes thickness",
        f"{state['before']:.3g} -> {d:.3g}")
    log("PASS" if not ctrl.operator.preview.error else "FAIL", "preview after drag", ctrl.operator.preview.error or "")
    log("INFO", "preview ready after release", f"{latency * 1000:.0f} ms")
    screenshot("2_thicken_dragged")
    return 0.2


@step
def right_click():
    _, _, region = view3d()
    x, y = region.x + region.width * 0.85, region.y + region.height * 0.2
    simulate("MOUSEMOVE", "NOTHING", x, y)
    simulate("RIGHTMOUSE", "PRESS", x, y)
    simulate("RIGHTMOUSE", "RELEASE", x, y)
    return 1.0


@step
def check():
    tools = module("offset_tools")
    made = [o for o in bpy.data.objects if tools.KEY in o]
    settings = tools.settings(made[0]) if made else {}
    ok = len(made) == 1 and settings.get("kind") == "THICKEN" and controls() is None
    log("PASS" if ok else "FAIL", "right-click applies Thicken", settings or "no thicken object")
    screenshot("3_thicken_applied")
    return None


def runner():
    try:
        delay = steps[0]()
    except Exception as error:
        traceback.print_exc()
        log("FAIL", steps[0].__name__, f"{type(error).__name__}: {error}")
        finish()
        return None
    if delay == "wait":
        state["waits"] = state.get("waits", 0) + 1
        if state["waits"] > 300:
            log("FAIL", steps[0].__name__, "timed out waiting for preview")
            finish()
            return None
        return 0.01
    steps.pop(0)
    if delay is None or not steps:
        finish()
        return None
    return delay


bpy.app.timers.register(runner, first_interval=1.0)
