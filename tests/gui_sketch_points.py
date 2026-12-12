"""Sketch curve points in Auto selection mode: drag one point, Shift-click to add points, drag them together.

Run through tests/run_tests.py --gui (temporary profile):
  blender --factory-startup --enable-event-simulate --python tests/gui_sketch_points.py -- <zip> <outdir>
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


def points_mm():
    return [list(p) for p in __import__("json").loads(bpy.data.objects[state["curve"]][module("curves").SKETCH_KEY])["points"]]


def screen(index):
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    from mathutils import Vector
    window, area, region = view3d()
    obj = bpy.data.objects[state["curve"]]
    scale = module().millimeters_per_unit(bpy.context.scene)
    local = Vector(points_mm()[index]) / scale
    xy = location_3d_to_region_2d(region, area.spaces.active.region_3d, obj.matrix_world @ local)
    return region.x + xy.x, region.y + xy.y


def drag(index, dx, dy, shift=False):
    x, y = screen(index)
    simulate("MOUSEMOVE", "NOTHING", x, y)
    view3d()[0].event_simulate("LEFTMOUSE", "PRESS", x=int(x), y=int(y), shift=shift)
    for share in (.25, .5, .75, 1):
        simulate("MOUSEMOVE", "NOTHING", x + dx * share, y + dy * share)
    simulate("LEFTMOUSE", "RELEASE", x + dx, y + dy)


@step
def sketch():
    from mathutils import Matrix
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        scale = module().millimeters_per_unit(bpy.context.scene)
        curve = module("curves").create_profile(
            bpy.context, "Points", Matrix(), sketch={"kind": "BEZIER", "closed": False,
                                                     "points": [[0, 0, 0], [scale * 1.5, scale * .8, 0],
                                                                [scale * 3, 0, 0], [scale * 4, scale * 1, 0]]})
        state["curve"] = curve.name
        for obj in bpy.context.view_layer.objects:
            obj.select_set(obj == curve)
        bpy.context.view_layer.objects.active = curve
        assert bpy.ops.cad_workbench.edit_sketch() == {"FINISHED"}
        bpy.ops.cad_workbench.selection_mode(mode="AUTO")
        view = area.spaces.active.region_3d
        view.view_perspective = "ORTHO"
        view.view_rotation = __import__("mathutils").Quaternion()
        view.view_location = (2, 0.4, 0)
        view.view_distance = 7
    selection = bpy.context.window_manager.cad_workbench_selection
    log("INFO", "selection mode", selection.mode)
    return 1.0


@step
def drag_one():
    state["before"] = points_mm()
    drag(1, 0, 60)
    return 1.0


@step
def dragged_one():
    after, before = points_mm(), state["before"]
    moved = [i for i in range(len(after)) if after[i] != before[i]]
    log("PASS" if moved == [1] else "FAIL", "Auto mode: dragging a sketch point moves it", moved)
    screenshot("1_dragged")
    x, y = screen(2)
    view3d()[0].event_simulate("LEFTMOUSE", "PRESS", x=int(x), y=int(y), shift=True)
    simulate("LEFTMOUSE", "RELEASE", x, y)
    return 0.5


@step
def shift_second():
    x, y = screen(3)
    simulate("MOUSEMOVE", "NOTHING", x, y)
    view3d()[0].event_simulate("LEFTMOUSE", "PRESS", x=int(x), y=int(y), shift=True)
    simulate("LEFTMOUSE", "RELEASE", x, y)
    return 0.5


@step
def two_selected():
    selection = bpy.context.window_manager.cad_workbench_selection
    obj = bpy.data.objects[state["curve"]]
    chosen = sorted(selection.selected_points(obj))
    log("PASS" if chosen == [2, 3, 4] or chosen == [3, 4] else "FAIL", "Shift-click adds points to the selection", chosen)
    state["chosen"] = chosen
    state["before"] = points_mm()
    screenshot("2_shift_selected")
    drag(2, 50, 0)
    return 1.0


@step
def dragged_group():
    after, before = points_mm(), state["before"]
    moved = [i + 1 for i in range(len(after)) if after[i] != before[i]]
    log("PASS" if moved == state["chosen"] else "FAIL", "dragging one selected point moves all selected points",
        (moved, state["chosen"]))
    screenshot("3_group_dragged")
    x, y = screen(3)
    click(x, y)
    return 0.5


@step
def click_collapses():
    selection = bpy.context.window_manager.cad_workbench_selection
    chosen = sorted(selection.selected_points(bpy.data.objects[state["curve"]]))
    log("PASS" if chosen == [4] or (selection.index == 4 and len(chosen) <= 1) else "FAIL",
        "a plain click keeps only the clicked point", (chosen, selection.index))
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
