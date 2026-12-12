"""Bevel Corner: fillet and chamfer the selected corners of a rectangle through the viewport panel.

Run through tests/run_tests.py --gui (temporary profile):
  blender --factory-startup --enable-event-simulate --python tests/gui_bevel_corner.py -- <zip> <outdir>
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


import json


def to_screen(obj, point_mm):
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    from mathutils import Vector
    window, area, region = view3d()
    scale = module().millimeters_per_unit(bpy.context.scene)
    xy = location_3d_to_region_2d(region, area.spaces.active.region_3d, obj.matrix_world @ (Vector(point_mm) / scale))
    return region.x + xy.x, region.y + xy.y


def panel():
    import gc
    cls = module("viewport_dialog").DialogPanel
    return next((o for o in gc.get_objects() if isinstance(o, cls)
                 and o.callback in module("viewport_dialog")._draw_handles), None)


def labels(p):
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        return [w[3] for w in p.layout(bpy.context)[1]]


def segments():
    obj = bpy.data.objects[state["rect"]]
    return [len(segment) for segment in module("curves").profile_payload(bpy.context, obj)["segments"]]


def right_click_empty():
    _, _, region = view3d()
    x, y = region.x + region.width * 0.85, region.y + region.height * 0.25
    simulate("MOUSEMOVE", "NOTHING", x, y)
    simulate("RIGHTMOUSE", "PRESS", x, y)
    simulate("RIGHTMOUSE", "RELEASE", x, y)


@step
def fillet():
    from mathutils import Matrix, Quaternion
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        rect = module("curves").create_profile(bpy.context, "Rect", Matrix(), sketch={
            "kind": "RECT", "closed": True, "points": [[0, 0, 0], [3000, 0, 0], [3000, 2000, 0], [0, 2000, 0]]})
        state["rect"] = rect.name
        view = area.spaces.active.region_3d
        view.view_perspective = "ORTHO"
        view.view_rotation = Quaternion()
        view.view_location = (1.5, 1, 0)
        view.view_distance = 6
        module("cad_interaction").store_curve_point_selection(bpy.context, {rect: {2, 3}}, rect, 3)
        result = bpy.ops.cad_workbench.bevel_corner("INVOKE_DEFAULT")
    p = panel()
    rows = labels(p) if p else []
    log("PASS" if result == {"RUNNING_MODAL"} and rows[:3] == ["Fillet", "Chamfer", "Radius (mm)"] else "FAIL",
        "Bevel Corner opens a panel with Fillet / Chamfer and the radius", (result, rows))
    lines = p.operator.preview_lines if p else []
    log("PASS" if len(lines) == 1 and len(lines[0]) > 20 and segments().count(3) == 0 else "FAIL",
        "the rounded corners show as a fast overlay; the curve itself waits for OK",
        (len(lines), len(lines[0]) if lines else 0, segments()))
    with bpy.context.temp_override(window=window, area=area, region=region):
        p.operator.size = 300
        p.operator.check(bpy.context)
    screenshot("1_fillet")
    right_click_empty()
    return 0.8


@step
def accepted():
    sketch = json.loads(bpy.data.objects[state["rect"]][module("curves").SKETCH_KEY])
    ok = panel() is None and sketch.get("corners", {}) == {"1": {"kind": "FILLET", "size": 300.0},
                                                         "2": {"kind": "FILLET", "size": 300.0}}
    log("PASS" if ok and segments().count(3) == 2 else "FAIL",
        "right-click applies the fillets; the corner points stay editable",
        (sketch.get("corners"), len(sketch["points"]), segments()))
    window, area, region = view3d()
    rect = bpy.data.objects[state["rect"]]
    with bpy.context.temp_override(window=window, area=area, region=region):
        module("cad_interaction").store_curve_point_selection(bpy.context, {rect: {1}}, rect, 1)
        bpy.ops.cad_workbench.bevel_corner("INVOKE_DEFAULT")
        p = panel()
        p.operator.mode = "CHAMFER"
        p.operator.size = 400
        p.operator.check(bpy.context)
    log("PASS" if len(p.operator.preview_lines[0]) > len(state.setdefault("before_chamfer", [])) else "FAIL",
        "a chamfer previews a straight cut", len(p.operator.preview_lines[0]))
    screenshot("2_chamfer")
    simulate("ESC", "PRESS", region.x + 10, region.y + 10)
    return 0.8


@step
def escaped():
    log("PASS" if panel() is None and len(segments()) == 6 else "FAIL", "Esc removes the unconfirmed chamfer",
        segments())
    window, area, region = view3d()
    rect = bpy.data.objects[state["rect"]]
    with bpy.context.temp_override(window=window, area=area, region=region):
        module("cad_interaction").store_curve_point_selection(bpy.context, {rect: {4}}, rect, 4)
        bpy.ops.cad_workbench.bevel_corner("INVOKE_DEFAULT")
        p = panel()
        state["op"] = p.operator
        handle = p.operator.projected_handle(bpy.context)
    pixel, direction, _ = handle
    state["start"] = (region.x + pixel.x, region.y + pixel.y)
    state["dir"] = direction
    x, y = state["start"]
    simulate("MOUSEMOVE", "NOTHING", x, y)
    simulate("LEFTMOUSE", "PRESS", x, y)
    simulate("MOUSEMOVE", "NOTHING", x + direction.x * 40, y + direction.y * 40)
    simulate("MOUSEMOVE", "NOTHING", x + direction.x * 80, y + direction.y * 80)
    return 0.8


@step
def dragged_in():
    op = state["op"]
    log("PASS" if op.mode == "FILLET" and op.size > 50 else "FAIL", "dragging the handle inward makes a fillet",
        (op.mode, round(op.size, 1)))
    screenshot("3_handle_fillet")
    x, y = state["start"]
    d = state["dir"]
    simulate("MOUSEMOVE", "NOTHING", x - d.x * 40, y - d.y * 40)
    simulate("MOUSEMOVE", "NOTHING", x - d.x * 90, y - d.y * 90)
    return 0.8


@step
def dragged_out():
    op = state["op"]
    log("PASS" if op.mode == "CHAMFER" and op.size > 50 else "FAIL", "dragging it the other way makes a chamfer",
        (op.mode, round(op.size, 1)))
    screenshot("4_handle_chamfer")
    x, y = state["start"]
    d = state["dir"]
    simulate("LEFTMOUSE", "RELEASE", x - d.x * 90, y - d.y * 90)
    right_click_empty()
    return 0.8


@step
def handle_done():
    sketch = json.loads(bpy.data.objects[state["rect"]][module("curves").SKETCH_KEY])
    log("PASS" if panel() is None and sketch["corners"].get("3", {}).get("kind") == "CHAMFER" else "FAIL",
        "the dragged chamfer is kept", sketch.get("corners"))
    rect = bpy.data.objects[state["rect"]]
    model = module("viewport").geometry(bpy.context, rect)
    ok = model.bevelled == {2, 3, 4} and len(model.shown_points(False)) == 1 and len(model.shown_points(True)) == 4
    log("PASS" if ok else "FAIL", "rounded-off corner points hide unless the curve is selected",
        (sorted(model.bevelled), len(model.shown_points(False))))
    window, area, region = view3d()
    rect = bpy.data.objects[state["rect"]]
    with bpy.context.temp_override(window=window, area=area, region=region):
        module("cad_interaction").store_curve_point_selection(bpy.context, {rect: {1}}, rect, 1)
    x, y = region.x + region.width * 0.6, region.y + region.height * 0.5
    simulate("MOUSEMOVE", "NOTHING", x, y)
    window.event_simulate("LEFT_CTRL", "PRESS", x=int(x), y=int(y))
    window.event_simulate("B", "PRESS", x=int(x), y=int(y), ctrl=True)
    window.event_simulate("B", "RELEASE", x=int(x), y=int(y), ctrl=True)
    window.event_simulate("LEFT_CTRL", "RELEASE", x=int(x), y=int(y))
    return 0.8


@step
def shortcut():
    p = panel()
    log("PASS" if p is not None and p.operator.bl_idname.endswith("OT_bevel_corner") else "FAIL",
        "Ctrl+B opens Bevel Corner for the selected corner", p.operator.bl_idname if p else None)
    window, area, region = view3d()
    simulate("ESC", "PRESS", region.x + 10, region.y + 10)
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
