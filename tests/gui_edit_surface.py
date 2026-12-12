"""Edit Surface: Refit panel and span steppers, box and Shift selection of control points, moving several
points at once, orbiting the view while the net is shown, right-click applies."""
import gc
import json
import sys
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


def operator():
    cls = module("surface_edit").CADWORKBENCH_OT_edit_surface
    for item in gc.get_objects():
        try:
            if isinstance(item, cls) and getattr(item, "handler", None) is not None:
                return item
        except ReferenceError:
            continue
    return None


def simulate(kind, value, x, y, **keys):
    view3d()[0].event_simulate(kind, value, x=int(x), y=int(y), **keys)


def click(x, y, button="LEFTMOUSE", **keys):
    simulate("MOUSEMOVE", "NOTHING", x, y)
    simulate(button, "PRESS", x, y, **keys)
    simulate(button, "RELEASE", x, y, **keys)


def step(fn):
    steps.append(fn)
    return fn


def in_view(fn):
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        return fn(bpy.context, region)


def pole_pixel(op, u, v):
    from bpy_extras.view3d_utils import location_3d_to_region_2d

    def find(context, region):
        at = location_3d_to_region_2d(region, context.region_data, op.world_point(u, v))
        return region.x + at.x, region.y + at.y
    return in_view(find)


def badge_boxes(op):
    return in_view(lambda context, region: [(box, label, region.x, region.y)
                                            for box, label, *_ in op.viewport_panel.badges(context)])


def press_badge(op, index, side):
    (x, y, w, h), _, rx, ry = badge_boxes(op)[index]
    click(rx + x + (w * .85 if side > 0 else w * .15), ry + y + h / 2)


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
def open_edit():
    from mathutils import Euler

    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.cad_workbench.primitive(kind="BOX", length=40, width=40, height=10) == {"FINISHED"}
        box = bpy.context.active_object
        state["box"] = box.name
        model = module("viewport").geometry(bpy.context, box)
        top = max(range(1, len(model.types) + 1), key=lambda face: model.face_normal(face).z)
        select = bpy.context.window_manager.cad_workbench_selection
        select.body, select.kind, select.index, select.face_set = box, "FACE", top, ""
        view = area.spaces.active.region_3d
        view.view_perspective = "PERSP"
        view.view_rotation = Euler((0.6, 0, 0.5)).to_quaternion()
        view.view_location, view.view_distance = (0.02, 0.02, 0.01), 0.16
        result = bpy.ops.cad_workbench.edit_surface("INVOKE_DEFAULT")
    op = operator()
    panel = op and op.viewport_panel
    rows = []
    if panel:
        rows = in_view(lambda context, region: [cell[3] for row in panel.rows(context) for cell in row])
    ok = result == {"RUNNING_MODAL"} and panel is not None and all(
        word in rows for word in ("Refit", "Continuity", "Free", "G2", "Flatness", "Degree", "Spans", "Weight"))
    log("PASS" if ok else "FAIL", "Edit Surface opens with the Refit panel beside the net", (result, rows))
    log("PASS" if op and len(badge_boxes(op)) == 2 else "FAIL", "U and V span steppers in the viewport",
        op and [b[1] for b in badge_boxes(op)])
    state["size"] = op.size if op else None
    screenshot("1_open")
    return 0.3


@step
def add_spans():
    op = operator()
    press_badge(op, 0, +1)
    return 0.3


@step
def add_spans_again():
    op = operator()
    log("PASS" if op.spans_u == 2 and op.refit else "FAIL", "the U plus stepper adds a span and turns Refit on",
        (op.spans_u, op.refit, op.size))
    press_badge(op, 0, +1)
    return 0.3


@step
def remove_span():
    op = operator()
    press_badge(op, 0, -1)
    return 0.3


@step
def check_spans():
    op = operator()
    ok = op.spans_u == 2 and op.size == (op.degree_u + 2, op.degree_v + op.spans_v)
    log("PASS" if ok else "FAIL", "the U minus stepper removes a span and the net follows", (op.spans_u, op.size))
    region = view3d()[2]
    # A box over the whole viewport (from an empty corner) selects every movable point.
    start = (region.x + region.width * .97, region.y + region.height * .97)
    simulate("MOUSEMOVE", "NOTHING", *start)
    simulate("LEFTMOUSE", "PRESS", *start)
    simulate("MOUSEMOVE", "NOTHING", region.x + region.width * .5, region.y + region.height * .6)
    simulate("MOUSEMOVE", "NOTHING", region.x + region.width * .02, region.y + 5)
    return 0.3


@step
def release_box():
    region = view3d()[2]
    simulate("LEFTMOUSE", "RELEASE", region.x + region.width * .02, region.y + 5)
    return 0.3


@step
def check_box():
    op = operator()
    movable = {(u, v) for u in range(op.size[0]) for v in range(op.size[1]) if op.movable(u, v)}
    log("PASS" if op.picked and op.picked == movable else "FAIL", "box selection picks the points inside it",
        (len(op.picked), len(movable)))
    screenshot("2_box_selected")
    # Shift-click removes one point from the selection.
    state["dropped"] = (1, 1)
    click(*pole_pixel(op, 1, 1), shift=True)
    return 0.3


@step
def drag_group():
    op = operator()
    log("PASS" if (1, 1) not in op.picked and len(op.picked) > 1 else "FAIL", "Shift-click toggles a point off",
        len(op.picked))
    state["group"] = set(op.picked)
    x, y = pole_pixel(op, 2, 2)
    simulate("MOUSEMOVE", "NOTHING", x, y)
    simulate("LEFTMOUSE", "PRESS", x, y)
    simulate("MOUSEMOVE", "NOTHING", x, y + 20)
    simulate("MOUSEMOVE", "NOTHING", x, y + 45)
    return 0.3


@step
def drop_group():
    op = operator()
    x, y = pole_pixel(op, 2, 2)
    simulate("LEFTMOUSE", "RELEASE", x, y)
    return 0.6


@step
def check_group():
    op = operator()
    moved = {point for point, offset in op.offsets.items() if offset.length > 1e-6}
    deltas = {tuple(round(value, 6) for value in op.offsets[point]) for point in moved}
    ok = moved == state["group"] and len(deltas) == 1
    log("PASS" if ok else "FAIL", "dragging a selected point moves the whole selection by the same amount",
        (len(moved), len(state["group"]), len(deltas)))
    screenshot("3_group_moved")
    window, area, region = view3d()
    state["rotation"] = area.spaces.active.region_3d.view_rotation.copy()
    x, y = region.x + region.width * .8, region.y + region.height * .3
    simulate("MOUSEMOVE", "NOTHING", x, y)
    simulate("MIDDLEMOUSE", "PRESS", x, y)
    for k in range(1, 6):
        simulate("MOUSEMOVE", "NOTHING", x + 12 * k, y + 6 * k)
    simulate("MIDDLEMOUSE", "RELEASE", x + 60, y + 30)
    return 0.6


@step
def check_orbit():
    window, area, region = view3d()
    rotation = area.spaces.active.region_3d.view_rotation
    turned = rotation.rotation_difference(state["rotation"]).angle > 1e-3
    log("PASS" if turned and operator() is not None else "FAIL",
        "the middle mouse orbits the view while Edit Surface runs", rotation.rotation_difference(state["rotation"]).angle)
    screenshot("4_orbited")
    click(region.x + region.width * .9, region.y + region.height * .9, button="RIGHTMOUSE")
    return 1.0


@step
def check_applied():
    surface_key = module("surface_edit").KEY
    results_objects = [obj for obj in bpy.data.objects if surface_key in obj]
    config = json.loads(results_objects[0][surface_key]) if results_objects else {}
    ok = (operator() is None and results_objects and config.get("refit", {}).get("spans") == [2, config["refit"]["spans"][1]]
          and config["offsets"])
    log("PASS" if ok else "FAIL", "right-click applies the refit face with the moved points",
        (len(results_objects), config.get("refit"), len(config.get("offsets", []))))
    screenshot("5_applied")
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
