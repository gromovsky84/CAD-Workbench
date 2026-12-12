"""Spline drawn between the ends of two curves: Tangent Start and Tangent End in the Spline Type panel.

Run through tests/run_tests.py --gui (temporary profile):
  blender --factory-startup --enable-event-simulate --python tests/gui_spline_tangent.py -- <zip> <outdir>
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


@step
def lines():
    from mathutils import Matrix, Quaternion
    window, area, region = view3d()
    scale = module().millimeters_per_unit(bpy.context.scene)
    u = scale
    with bpy.context.temp_override(window=window, area=area, region=region):
        a = module("curves").create_profile(bpy.context, "Line A", Matrix(), sketch={
            "kind": "POLY", "closed": False, "points": [[-3 * u, 0, 0], [-1 * u, 0, 0]]})
        b = module("curves").create_profile(bpy.context, "Line B", Matrix(), sketch={
            "kind": "POLY", "closed": False, "points": [[1 * u, 2 * u, 0], [1 * u, 4 * u, 0]]})
        state["a"], state["b"] = a.name, b.name
        view = area.spaces.active.region_3d
        view.view_perspective = "ORTHO"
        view.view_rotation = Quaternion()
        view.view_location = (0, 1, 0)
        view.view_distance = 10
        for obj in bpy.context.view_layer.objects:
            obj.select_set(False)
    return 1.0


@step
def draw():
    window, area, region = view3d()
    a, b = bpy.data.objects[state["a"]], bpy.data.objects[state["b"]]
    scale = module().millimeters_per_unit(bpy.context.scene)
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.cad_workbench.curve('INVOKE_DEFAULT', kind="BEZIER") == {"RUNNING_MODAL"}
    state["start"] = to_screen(a, [-1 * scale, 0, 0])
    state["middle"] = to_screen(a, [0.6 * scale, 0.2 * scale, 0])
    state["end"] = to_screen(b, [1 * scale, 2 * scale, 0])
    click(*state["start"])
    return 0.5


@step
def drawing_panel():
    p = panel()
    rows = []
    if p is not None:
        window, area, region = view3d()
        with bpy.context.temp_override(window=window, area=area, region=region):
            _, widgets = p.layout(bpy.context)
        rows = [w[3] for w in widgets]
        x, y, w, h = next(w[4] for w in widgets if w[3] == "Control Points")
        click(region.x + x + w / 2, region.y + y + h / 2)
    log("PASS" if p is not None and p.passive and rows == ["Fit Points", "Control Points", "Tangent (T)"] else "FAIL",
        "a Spline panel is shown while drawing", rows)
    screenshot("0_drawing_panel")
    return 0.5


@step
def finish_drawing():
    p = panel()
    op = p.operator if p is not None else None
    log("PASS" if op is not None and op.spline_type == "CONTROL" and len(op.points) == 1 else "FAIL",
        "clicking the panel changes the type without adding a point",
        (op.spline_type, len(op.points)) if op else None)
    for x, y in (state["middle"], state["end"]):
        click(x, y)
    click(state["end"][0] + 120, state["end"][1] - 60, "RIGHTMOUSE")
    return 1.0


@step
def panel_rows():
    p = panel()
    rows = []
    if p is not None:
        window, area, region = view3d()
        with bpy.context.temp_override(window=window, area=area, region=region):
            rows = [w[3] for w in p.layout(bpy.context)[1]]
    op = p.operator if p else None
    ok = ("Tangent Start" in rows and "Tangent End" in rows and op.tangent_start and op.tangent_end
          and op.spline_type == "CONTROL")
    log("PASS" if ok else "FAIL", "Spline Type offers Tangent Start and Tangent End, both on", rows)
    screenshot("1_spline_type")
    window, area, region = view3d()
    x, y = region.x + region.width * .8, region.y + region.height * .2
    simulate("MOUSEMOVE", "NOTHING", x, y)
    simulate("RIGHTMOUSE", "PRESS", x, y)
    simulate("RIGHTMOUSE", "RELEASE", x, y)
    return 1.0


def spline():
    curves = module("curves")
    return next(o for o in bpy.data.objects if curves.SKETCH_KEY in o
                and json.loads(o[curves.SKETCH_KEY])["kind"] == "BEZIER")


@step
def tangents_stored():
    from mathutils import Vector
    obj = spline()
    sketch = json.loads(obj[module("curves").SKETCH_KEY])
    payload = module("curves").profile_payload(bpy.context, obj)
    if payload["kind"] == "BSPLINE":
        poles = [Vector(p) for p in payload["poles"]]
        leave, arrive = (poles[1] - poles[0]).normalized(), (poles[-1] - poles[-2]).normalized()
    else:
        first, last = payload["segments"][0], payload["segments"][-1]
        leave = (Vector(first[1]) - Vector(first[0])).normalized()
        arrive = (Vector(last[3]) - Vector(last[2])).normalized()
    ok = (leave - Vector((1, 0, 0))).length < 1e-3 and (arrive - Vector((0, 1, 0))).length < 1e-3
    log("PASS" if ok else "FAIL", "the spline leaves along line A and arrives along line B",
        ([round(v, 3) for v in leave], [round(v, 3) for v in arrive], sorted(sketch)))
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        state["edit"] = bpy.ops.cad_workbench.spline_type('EXEC_DEFAULT', target=obj.name, tangent_start=True,
                                                          tangent_end=False)
    return 0.5


@step
def end_off():
    sketch = json.loads(spline()[module("curves").SKETCH_KEY])
    ok = state["edit"] == {"FINISHED"} and "end_tangent_off" in sketch and "end_tangent" not in sketch \
        and "start_tangent" in sketch
    log("PASS" if ok else "FAIL", "History: Tangent End can be turned off", sorted(sketch))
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
