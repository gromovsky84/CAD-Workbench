"""Split Curve: hover shows a marker on the curve, each click cuts it there.

Run through tests/run_tests.py --gui (temporary profile):
  blender --factory-startup --enable-event-simulate --python tests/gui_split_curve.py -- <zip> <outdir>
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


def curve_objects():
    curves = module("curves")
    return sorted(o.name for o in bpy.data.objects if curves.is_profile(o) and o.visible_get())


@step
def line():
    from mathutils import Matrix, Quaternion
    window, area, region = view3d()
    u = module().millimeters_per_unit(bpy.context.scene)
    with bpy.context.temp_override(window=window, area=area, region=region):
        obj = module("curves").create_profile(bpy.context, "Line", Matrix(), sketch={
            "kind": "POLY", "closed": False, "points": [[-3 * u, 0, 0], [3 * u, 0, 0]]})
        state["line"] = obj.name
        view = area.spaces.active.region_3d
        view.view_perspective = "ORTHO"
        view.view_rotation = Quaternion()
        view.view_location = (0, 0, 0)
        view.view_distance = 10
        for other in bpy.context.view_layer.objects:
            other.select_set(False)
        assert bpy.ops.cad_workbench.split_curve('INVOKE_DEFAULT') == {"RUNNING_MODAL"}
    x, y = to_screen(obj, [-1 * u, 0, 0])
    simulate("MOUSEMOVE", "NOTHING", x, y + 3)
    return 0.5


@step
def move():
    x, y = to_screen(bpy.data.objects[state["line"]], [-1 * module().millimeters_per_unit(bpy.context.scene), 0, 0])
    simulate("MOUSEMOVE", "NOTHING", x + 2, y + 3)
    return 0.5


@step
def hover():
    window, area, region = view3d()
    marker = module("sketch_ops")._split_markers.get(area.as_pointer())
    log("PASS" if marker is not None and abs(marker.y) < 1e-6 else "FAIL", "hovering the curve shows a split marker on it",
        tuple(round(v, 4) for v in marker) if marker else None)
    screenshot("1_hover")
    x, y = to_screen(bpy.data.objects[state["line"]], [-1 * module().millimeters_per_unit(bpy.context.scene), 0, 0])
    click(x, y + 3)
    return 0.5


def labels(p):
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        return [w[3] for w in p.layout(bpy.context)[1]]


def line_points():
    return json.loads(bpy.data.objects[state["line"]][module("curves").SKETCH_KEY])["points"]


def split_panel():
    import gc
    cls = module("viewport_dialog").DialogPanel
    return next((o for o in gc.get_objects() if isinstance(o, cls) and o.passive
                 and o.callback in module("viewport_dialog")._draw_handles), None)


@step
def first_point():
    names = curve_objects()
    points = line_points()
    p = split_panel()
    rows = labels(p) if p else []
    log("PASS" if rows[:2] == ["Add Point", "Cut"] else "FAIL", "the Split panel offers Add Point and Cut", rows)
    ok = len(names) == 1 and len(points) == 3 and abs(points[1][1]) < 1e-3
    log("PASS" if ok else "FAIL", "a click adds an editable point; the curve stays one", (names, points))
    u = module().millimeters_per_unit(bpy.context.scene)
    x, y = to_screen(bpy.data.objects[state["line"]], [1 * u, 0, 0])
    click(x, y)
    return 0.5


@step
def second_point():
    points = line_points()
    log("PASS" if len(curve_objects()) == 1 and len(points) == 4 else "FAIL", "a second click adds another point",
        points)
    screenshot("2_points")
    split_panel().operator.mode = "CUT"
    u = module().millimeters_per_unit(bpy.context.scene)
    x, y = to_screen(bpy.data.objects[state["line"]], [2 * u, 0, 0])
    click(x, y)
    return 0.5


@step
def cut():
    names = curve_objects()
    log("PASS" if len(names) == 2 else "FAIL", "in Cut mode a click cuts the curve in two", names)
    window, area, region = view3d()
    simulate("RET", "PRESS", region.x + 10, region.y + 10)
    return 0.5


@step
def finished():
    window, area, region = view3d()
    log("PASS" if area.as_pointer() not in module("sketch_ops")._split_markers else "FAIL", "Enter ends the tool")
    from mathutils import Matrix, Vector
    curves = module("curves")
    with bpy.context.temp_override(window=window, area=area, region=region):
        spline = curves.create_profile(bpy.context, "Spline", Matrix(), sketch={
            "kind": "BEZIER", "closed": False, "points": [[0, 0, 0], [1000, 800, 0], [2000, 0, 0]]})
        before = curves.sketch_path(json.loads(spline[curves.SKETCH_KEY])["points"], "BEZIER", False, None)
        on_curve = [list(before[8])]
        index = module("sketch_ops").add_split_point(bpy.context, spline, on_curve[0])
    sketch = json.loads(spline[curves.SKETCH_KEY])
    after = curves.sketch_path(sketch["points"], "BEZIER", False, None)
    through = min((point - Vector(on_curve[0])).length for point in after)
    ok = index == 1 and len(sketch["points"]) == 4 and through < 1e-3 and sketch.get("spline_type", "FIT") == "FIT"
    log("PASS" if ok else "FAIL", "a point added to a spline sits on it and the spline stays smooth and editable",
        (index, len(sketch["points"]), round(through, 4)))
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
