"""Interactive Offset test in a real Blender window (not background mode).

Drives the Offset manipulator with simulated mouse/keyboard events and saves screenshots.
Run through tests/run_gui.py, which uses a temporary profile:
  blender --factory-startup --enable-event-simulate --python tests/gui_offset.py -- <zip> <outdir>
"""
import gc
import sys
import traceback
from pathlib import Path

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
archive, out = Path(argv[0]), Path(argv[1])
out.mkdir(parents=True, exist_ok=True)
results = []
state = {}


def log(status, name, info=""):
    results.append((status, name, info))
    print("GUI", status, name, info, flush=True)


def finish():
    (out / "results.txt").write_text("\n".join(" | ".join(map(str, r)) for r in results), encoding="utf-8")
    bpy.ops.wm.quit_blender()


def view3d():
    window = bpy.context.window_manager.windows[0]
    area = max((a for a in window.screen.areas if a.type == "VIEW_3D"), key=lambda a: a.width * a.height)
    region = next(r for r in area.regions if r.type == "WINDOW")
    return window, area, region


def screenshot(name):
    window, area, region = view3d()
    path = (out / f"{name}.png").resolve()
    with bpy.context.temp_override(window=window, area=area, region=region):
        result = bpy.ops.screen.screenshot_area(filepath=str(path))
    if not path.is_file():
        log("INFO", "screenshot failed", f"{name}: {result}")


def controls():
    from importlib import import_module
    cls = import_module(state["module"] + ".offset_interaction").OffsetControls
    return next((o for o in gc.get_objects() if isinstance(o, cls)), None)


def simulate(kind, value, x, y, **keys):
    window, _, _ = view3d()
    window.event_simulate(kind, value, x=int(x), y=int(y), **keys)


def to_window(region, point):
    return region.x + point[0], region.y + point[1]


def preview_ready(ctrl):
    p = ctrl.operator.preview
    return p.result is not None or p.error


steps = []


def step(fn):
    steps.append(fn)
    return fn


@step
def setup():
    r = bpy.ops.extensions.package_install_files('EXEC_DEFAULT', filepath=str(archive), repo="user_default",
                                                 enable_on_install=True)
    assert r == {"FINISHED"}, r
    state["module"] = next(a.module for a in bpy.context.preferences.addons if a.module.endswith("cad_workbench"))
    return 0.5


@step
def open_and_invoke():
    window, area, region = view3d()
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.cad_workbench.open() == {"FINISHED"}
    return 1.0


@step
def make_box_and_invoke():
    window, area, region = view3d()
    log("INFO", "workspace", window.workspace.name)
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.cad_workbench.primitive(kind="BOX", length=20, width=20, height=10) == {"FINISHED"}
        box = bpy.context.active_object
        state["box"] = box.name
        view = area.spaces.active.region_3d
        view.view_location = (0.01, 0.01, 0.005)   # box is 20 x 20 x 10 mm
        view.view_distance = 0.09
        sel = bpy.context.window_manager.cad_workbench_selection
        sel.body, sel.kind, sel.index, sel.face_set = box, "FACE", 6, ""
        assert bpy.ops.cad_workbench.offset_curve('INVOKE_DEFAULT', distance=-5) == {"RUNNING_MODAL"}
    log("PASS", "invoke Offset on top face")
    return 1.0


@step
def initial_preview():
    ctrl = controls()
    assert ctrl is not None, "OffsetControls not running"
    if not preview_ready(ctrl):
        return 0.3  # wait
    tool = ctrl.operator
    log("PASS" if tool.mode == "SECTION" else "FAIL", "default mode is Along Body", tool.mode)
    log("PASS" if not ctrl.operator.preview.error else "FAIL", "preview at -5 mm", ctrl.operator.preview.error or "")
    screenshot("1_start_minus5")
    return 0.2


@step
def drag_handle_up():
    ctrl = controls()
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        pixel, direction, ratio = ctrl.projected_handle(bpy.context)
    start = to_window(region, pixel)
    state["before"] = ctrl.operator.distance
    simulate("MOUSEMOVE", "NOTHING", *start)
    simulate("LEFTMOUSE", "PRESS", *start)
    # 7 mm along the axis away from the body: from -5 to about +2 (inset inside the face)
    pixels = 7 / ratio
    for i in range(1, 11):
        simulate("MOUSEMOVE", "NOTHING", start[0] + direction.x * pixels * i / 10, start[1] + direction.y * pixels * i / 10)
    simulate("LEFTMOUSE", "RELEASE", start[0] + direction.x * pixels, start[1] + direction.y * pixels)
    return 1.0


@step
def after_handle_drag():
    ctrl = controls()
    if ctrl.operator.preview.result is None and not ctrl.operator.preview.error:
        return 0.3
    d = ctrl.operator.distance
    log("PASS" if d > 0 else "FAIL", "drag handle to positive side", f"{state['before']:.3g} -> {d:.3g}")
    log("PASS" if not ctrl.operator.preview.error else "FAIL", "positive distance insets in face",
        ctrl.operator.preview.error or "")
    screenshot("2_after_drag_plus")
    return 0.2


@step
def drag_distance_field():
    ctrl = controls()
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        _, widgets = ctrl.layout(bpy.context)
    x, y, w, h = next(bounds for _, kind, _, bounds in widgets if kind == "distance")
    start = to_window(region, (x + w / 2, y + h / 2))
    state["before"] = ctrl.operator.distance
    simulate("MOUSEMOVE", "NOTHING", *start)
    simulate("LEFTMOUSE", "PRESS", *start)
    for i in range(1, 9):
        simulate("MOUSEMOVE", "NOTHING", start[0] + 5 * i * ctrl.scale, start[1])
    simulate("LEFTMOUSE", "RELEASE", start[0] + 40 * ctrl.scale, start[1])
    state["field"] = start
    return 0.8


@step
def after_field_drag():
    ctrl = controls()
    d = ctrl.operator.distance
    ok = abs(d - (state["before"] + 2.0)) < 0.05 and not ctrl.editing
    log("PASS" if ok else "FAIL", "drag Distance field changes value", f"{state['before']:.4g} -> {d:.4g}")
    return 0.2


@step
def type_distance():
    ctrl = controls()
    x, y = state["field"]
    simulate("LEFTMOUSE", "PRESS", x, y)
    simulate("LEFTMOUSE", "RELEASE", x, y)
    for key, text in (("MINUS", "-"), ("THREE", "3")):
        simulate(key, "PRESS", x, y, unicode=text)
        simulate(key, "RELEASE", x, y)
    return 0.6


@step
def typed_value():
    # Simulated events are handled after this timer returns, so check them one step later.
    ctrl = controls()
    editing = ctrl.editing
    x, y = state["field"]
    simulate("RET", "PRESS", x, y)
    simulate("RET", "RELEASE", x, y)
    log("PASS" if editing and abs(ctrl.operator.distance + 3) < 1e-6 else "FAIL",
        "click Distance field and type -3", f"editing={editing} distance={ctrl.operator.distance}")
    return 1.0


@step
def confirm():
    ctrl = controls()
    if ctrl.operator.preview.result is None and not ctrl.operator.preview.error:
        return 0.3
    screenshot("3_typed_minus3")
    # finish with a right-click in empty viewport space, like drawing curves
    window, area, region = view3d()
    x, y = region.x + region.width * 0.85, region.y + region.height * 0.2
    simulate("MOUSEMOVE", "NOTHING", x, y)
    simulate("RIGHTMOUSE", "PRESS", x, y)
    simulate("RIGHTMOUSE", "RELEASE", x, y)
    return 1.0


@step
def check_result():
    from importlib import import_module
    offset_tools = import_module(state["module"] + ".offset_tools")
    made = [o for o in bpy.data.objects if offset_tools.KEY in o]
    gc.collect()
    ok = len(made) == 1 and offset_tools.settings(made[0])["mode"] == "SECTION"
    ok = ok and abs(offset_tools.settings(made[0])["distance"] + 3) < 1e-6
    log("PASS" if ok else "FAIL", "right-click applies Along Body step",
        offset_tools.settings(made[0]) if made else "no offset object")
    screenshot("4_applied")
    return None


def runner():
    while steps:
        try:
            delay = steps[0]()
        except Exception as error:
            traceback.print_exc()
            log("FAIL", steps[0].__name__, f"{type(error).__name__}: {error}")
            finish()
            return None
        if delay is None:
            steps.pop(0)
            finish()
            return None
        if steps[0].__name__ in {"initial_preview", "after_handle_drag", "confirm"} and delay == 0.3:
            state["waits"] = state.get("waits", 0) + 1
            if state["waits"] > 100:
                log("FAIL", steps[0].__name__, "timed out waiting for preview")
                finish()
                return None
            return delay
        steps.pop(0)
        return delay
    finish()
    return None


bpy.app.timers.register(runner, first_interval=1.0)
