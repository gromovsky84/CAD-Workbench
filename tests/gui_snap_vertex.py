"""With every snap element on, a line drawn in Free View snaps to a box's top corner (the vertex wins over the
grid that keeps floor drawings on the floor).

Run through tests/run_tests.py --gui (temporary profile):
  blender --factory-startup --enable-event-simulate --python tests/gui_snap_vertex.py -- <zip> <outdir>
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




def step(fn):
    steps.append(fn)
    return fn


from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Vector


def simulate(kind, value, x, y):
    view3d()[0].event_simulate(kind, value, x=int(x), y=int(y))


def click(x, y, button="LEFTMOUSE"):
    simulate("MOUSEMOVE", "NOTHING", x, y)
    simulate(button, "PRESS", x, y)
    simulate(button, "RELEASE", x, y)


def to_screen(world):
    window, area, region = view3d()
    xy = location_3d_to_region_2d(region, area.spaces.active.region_3d, world)
    return region.x + xy.x, region.y + xy.y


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
def box():
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.cad_workbench.primitive(kind="BOX", length=2000, width=2000, height=2000) == {"FINISHED"}
        body = bpy.context.active_object
        model = module("viewport").geometry(bpy.context, body)
        points = [body.matrix_world @ Vector(p) for edge in model.edges if edge for p in (edge[0], edge[-1])]
        top = max(points, key=lambda p: (p.z, p.x + p.y))
        state["top"], state["height"] = top, max(p.z for p in points)
        view = area.spaces.active.region_3d
        view.view_location, view.view_distance = top - Vector((0.5, 0.5, 1.0)), 9
        assert bpy.ops.cad_workbench.sketch_projection(projection="FREE") == {"FINISHED"}
        body.select_set(False)
        log("INFO", "snapping", (bpy.context.scene.tool_settings.use_snap, sorted(bpy.context.scene.tool_settings.snap_elements)))
    return 0.8


@step
def draw():
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        result = bpy.ops.cad_workbench.curve("INVOKE_DEFAULT", kind="POLY")
    assert result == {"RUNNING_MODAL"}, result
    x, y = to_screen(state["top"])
    simulate("MOUSEMOVE", "NOTHING", x + 3, y + 2)
    return 0.4


@step
def first_point():
    x, y = to_screen(state["top"])
    click(x + 3, y + 2)
    screenshot("1_top_corner")
    return 0.4


@step
def second_point():
    x, y = to_screen(state["top"])
    click(x + 150, y - 120)
    return 0.4


@step
def finish_line():
    x, y = to_screen(state["top"])
    simulate("RIGHTMOUSE", "PRESS", x + 150, y - 120)
    simulate("RIGHTMOUSE", "RELEASE", x + 150, y - 120)
    return 0.8


@step
def check():
    import json
    curves = module("curves")
    lines = [o for o in bpy.data.objects if curves.SKETCH_KEY in o]
    scale = module().millimeters_per_unit(bpy.context.scene)
    starts = []
    for line in lines:
        points = json.loads(line[curves.SKETCH_KEY])["points"]
        starts += [line.matrix_world @ (Vector(p) / scale) for p in points]
    target = state["top"]
    near = min((p - target).length for p in starts) if starts else None
    log("PASS" if near is not None and near < 1e-3 else "FAIL",
        "with every snap element on, the line starts on the box's top corner, not on the floor grid",
        (near, [tuple(round(c, 3) for c in p) for p in starts]))
    screenshot("2_line")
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
