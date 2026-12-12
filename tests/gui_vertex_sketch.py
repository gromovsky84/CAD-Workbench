"""Dragging a vertex of a body made from a sketch moves the sketch point and rebuilds the body."""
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


@step
def make():
    from mathutils import Matrix, Vector
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        sketch = {"kind": "RECT", "closed": True, "points": [[0, 0, 0], [40, 0, 0], [40, 30, 0], [0, 30, 0]]}
        rect = module("curves").create_profile(bpy.context, "CAD Rectangle", Matrix(), sketch=sketch)
        for obj in bpy.context.view_layer.objects:
            obj.select_set(obj == rect)
        bpy.context.view_layer.objects.active = rect
        assert bpy.ops.cad_workbench.regions() == {"FINISHED"}
        body = next(o for o in bpy.data.objects if module("curves").REGION_KEY in o)
        state["rect"], state["body"], state["brep"] = rect.name, body.name, body["cad_workbench_brep"]
        view = area.spaces.active.region_3d
        view.view_location, view.view_distance = (0.02, 0.015, 0), 0.15
        selection = bpy.context.window_manager.cad_workbench_selection
        selection.mode = "POINT"
        model = module("viewport").geometry(bpy.context, body)
        scale = module().millimeters_per_unit(bpy.context.scene)
        corner = Vector((40, 30, 0)) / scale
        index = min(range(1, len(model.points) + 1), key=lambda i: (body.matrix_world @ model.points[i - 1] - corner).length)
        module("cad_interaction").select_body(bpy.context, body)
        selection.body, selection.index, selection.kind = body, index, "POINT"
        state["corner"] = to_screen(rect, (40, 30, 0))
    simulate("MOUSEMOVE", "NOTHING", *state["corner"])
    return 0.3


@step
def drag_vertex():
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        poll = bpy.ops.cad_workbench.move_vertex.poll()
        result = bpy.ops.cad_workbench.move_vertex("INVOKE_DEFAULT")
        active = bpy.context.active_object.name
    log("PASS" if poll and result == {"FINISHED"} and active == state["rect"] else "FAIL",
        "dragging a sketch body's vertex picks up the sketch point (no Edit Surface error)", (poll, result, active))
    x, y = state["corner"]
    simulate("MOUSEMOVE", "NOTHING", x + 40, y + 25)
    return 0.3


@step
def drop_vertex():
    x, y = state["corner"]
    click(x + 40, y + 25)
    return 0.8


@step
def check():
    rect, body = bpy.data.objects[state["rect"]], bpy.data.objects[state["body"]]
    points = json.loads(rect["cad_workbench_sketch"])["points"]
    moved = points[2] != [40, 30, 0] and points[2][:2] != [40.0, 30.0]
    rebuilt = body["cad_workbench_brep"] != state["brep"]
    log("PASS" if moved and rebuilt else "FAIL", "the sketch point moved and the region rebuilt",
        (points, rebuilt))
    screenshot("1_moved")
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
