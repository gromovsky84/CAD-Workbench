"""Interactive Pipe test in a real Blender window: round/polygon profile, sides, rotation, radius arrow, right-click, history.

Run through tests/run_tests.py --gui (temporary profile):
  blender --factory-startup --enable-event-simulate --python tests/gui_pipe.py -- <zip> <outdir>
"""
import gc
import math
import sys
import time
import traceback
from importlib import import_module
from pathlib import Path

import bpy
from mathutils import Euler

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


def widget(ctrl, kind, value=None):
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        _, widgets = ctrl.layout(bpy.context)
    x, y, w, h = next(bounds for _, k, v, bounds in widgets if k == kind and (value is None or v == value))
    return region.x + x + w / 2, region.y + y + h / 2


def field_bounds(ctrl, kind):
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        bounds = next(b for _, k, v, b in ctrl.layout(bpy.context)[1] if k == kind and v == "")
    return region.x + bounds[0], region.y + bounds[1], bounds[2], bounds[3]


def click(x, y):
    simulate("MOUSEMOVE", "NOTHING", x, y)
    simulate("LEFTMOUSE", "PRESS", x, y)
    simulate("LEFTMOUSE", "RELEASE", x, y)


def drag_x(x, y, pixels):
    simulate("MOUSEMOVE", "NOTHING", x, y)
    simulate("LEFTMOUSE", "PRESS", x, y)
    for i in range(1, 11):
        simulate("MOUSEMOVE", "NOTHING", x + pixels * i / 10, y)
    simulate("LEFTMOUSE", "RELEASE", x + pixels, y)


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
def spiral_and_pipe():
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.cad_workbench.spiral('EXEC_DEFAULT', radius=20, length=60, turns=3) == {"FINISHED"}
        state["spiral"] = bpy.context.active_object.name
        view = area.spaces.active.region_3d
        view.view_location, view.view_distance = (0, 0, 0.03), 0.16
        assert bpy.ops.cad_workbench.pipe('INVOKE_DEFAULT', distance=3) == {"RUNNING_MODAL"}
    log("PASS", "Pipe opens on a spiral")
    return 0.3


@step
def round_preview():
    ctrl = controls()
    if not settled(ctrl):
        return "wait"
    log("PASS" if not ctrl.operator.preview.error else "FAIL", "round pipe preview", ctrl.operator.preview.error)
    screenshot("1_round")
    click(*widget(ctrl, "shape", "POLYGON"))
    return 0.5


@step
def polygon_to_triangle():
    ctrl = controls()
    ok = ctrl.operator.shape == "POLYGON" and ctrl.operator.sides == 6
    log("PASS" if ok else "FAIL", "Polygon button gives 6 sides", f"{ctrl.operator.shape} {ctrl.operator.sides}")
    drag_x(*widget(ctrl, "sides", ""), -60 * ctrl.scale)   # 60 px * 0.08 = -4.8 -> clamp at 3 or round
    return 0.5


@step
def triangle_check():
    ctrl = controls()
    if not settled(ctrl):
        return "wait"
    log("PASS" if ctrl.operator.sides == 3 else "FAIL", "drag Sides field down to a triangle", ctrl.operator.sides)
    log("PASS" if not ctrl.operator.preview.error else "FAIL", "triangle preview", ctrl.operator.preview.error)
    drag_x(*widget(ctrl, "rotation", ""), 60 * ctrl.scale)  # +30 degrees
    return 0.5


@step
def rotation_check():
    ctrl = controls()
    if not settled(ctrl):
        return "wait"
    rotation = ctrl.operator.rotation
    log("PASS" if abs(rotation - 30) < 0.6 else "FAIL", "drag Rotation field", f"{rotation:.3g} deg")
    screenshot("2_triangle_rotated")
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        pixel, direction, ratio = ctrl.projected_handle(bpy.context)
    state["radius"] = ctrl.operator.distance
    x, y = region.x + pixel.x, region.y + pixel.y
    pixels = 1.0 / ratio
    simulate("MOUSEMOVE", "NOTHING", x, y)
    simulate("LEFTMOUSE", "PRESS", x, y)
    for i in range(1, 11):
        simulate("MOUSEMOVE", "NOTHING", x + direction.x * pixels * i / 10, y + direction.y * pixels * i / 10)
    simulate("LEFTMOUSE", "RELEASE", x + direction.x * pixels, y + direction.y * pixels)
    return 0.5


@step
def radius_check():
    ctrl = controls()
    if not settled(ctrl):
        return "wait"
    radius = ctrl.operator.distance
    log("PASS" if abs(radius - state["radius"] - 1) < 0.1 else "FAIL", "drag radius arrow",
        f"{state['radius']:.3g} -> {radius:.3g}")
    _, _, region = view3d()
    x, y = region.x + region.width * 0.85, region.y + region.height * 0.2
    simulate("MOUSEMOVE", "NOTHING", x, y)
    simulate("RIGHTMOUSE", "PRESS", x, y)
    simulate("RIGHTMOUSE", "RELEASE", x, y)
    return 1.0


@step
def applied():
    tools = module("offset_tools")
    made = [o for o in bpy.data.objects if tools.KEY in o]
    settings = tools.settings(made[0]) if made else {}
    ok = len(made) == 1 and settings.get("kind") == "PIPE" and settings.get("shape") == "POLYGON"         and settings.get("sides") == 3
    log("PASS" if ok else "FAIL", "right-click applies Pipe", settings or "no pipe")
    screenshot("3_applied")
    state["pipe"] = made[0].name if made else None
    state["brep"] = made[0][module().BREP_KEY] if made else None
    return 0.3


@step
def edit_source_curve():
    window, area, region = view3d()
    spiral = bpy.data.objects[state["spiral"]]
    with bpy.context.temp_override(window=window, area=area, region=region):
        result = bpy.ops.cad_workbench.spiral('EXEC_DEFAULT', target=spiral.name, radius=26)
    pipe = bpy.data.objects[state["pipe"]]
    changed = pipe[module().BREP_KEY] != state["brep"]
    log("PASS" if result == {"FINISHED"} and changed else "FAIL", "editing the spiral rebuilds the pipe",
        f"{result} changed={changed}")
    screenshot("4_after_spiral_edit")
    return 0.3


@step
def custom_profile_pipe():
    """A closed star curve drawn away from the path is swept along a second spiral, with twist."""
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.cad_workbench.spiral('EXEC_DEFAULT', radius=15, length=40, turns=1) == {"FINISHED"}
        path = bpy.context.active_object
        path.location.x += 0.08
        data = bpy.data.curves.new("Star", "CURVE")
        spline = data.splines.new("POLY")
        star = [(math.cos(i * math.pi / 5) * (0.004 if i % 2 == 0 else 0.0018),
                 math.sin(i * math.pi / 5) * (0.004 if i % 2 == 0 else 0.0018)) for i in range(10)]
        spline.points.add(len(star) - 1)
        for point, (x, y) in zip(spline.points, star):
            point.co = (x, y, 0, 1)
        spline.use_cyclic_u = True
        profile = bpy.data.objects.new("Star Profile", data)
        bpy.context.scene.collection.objects.link(profile)
        profile.location = (-0.05, 0, 0)
        for obj in bpy.context.view_layer.objects:
            obj.select_set(obj in (path, profile))
        bpy.context.view_layer.objects.active = path
        view = area.spaces.active.region_3d
        bpy.data.objects[state["pipe"]].hide_set(True)   # keep the first pipe out of the screenshots
        view.view_location, view.view_distance = (0.065, 0, 0.018), 0.16
        view.view_rotation = Euler((math.radians(65), 0, math.radians(30))).to_quaternion()
        log("INFO", "selected before Pipe", [o.name for o in bpy.context.selected_objects])
        assert bpy.ops.cad_workbench.pipe('INVOKE_DEFAULT') == {"RUNNING_MODAL"}
    state["path"], state["profile"] = path.name, profile.name
    return 0.3


@step
def path_and_profile_shot():
    screenshot("5a_path_and_star_profile")
    return 0.0


@step
def custom_preview():
    ctrl = controls()
    if not settled(ctrl):
        return "wait"
    tool = ctrl.operator
    ok = tool.shape == "CUSTOM" and tool.section == state["profile"] and not tool.preview.error
    log("PASS" if ok else "FAIL", "two selected curves open Pipe with the custom profile",
        f"{tool.shape} section={tool.section} {tool.preview.error or ''}")
    screenshot("5_custom_profile")
    drag_x(*widget(ctrl, "twist", ""), 90 * ctrl.scale)   # +90 degrees
    return 0.5


@step
def twist_check():
    ctrl = controls()
    if not settled(ctrl):
        return "wait"
    twist = ctrl.operator.twist
    log("PASS" if abs(twist - 90) < 1.1 and not ctrl.operator.preview.error else "FAIL", "drag Twist field",
        f"{twist:.3g} deg {ctrl.operator.preview.error or ''}")
    screenshot("6_custom_twisted")
    _, _, region = view3d()
    x, y = region.x + region.width * 0.85, region.y + region.height * 0.2
    simulate("MOUSEMOVE", "NOTHING", x, y)
    simulate("RIGHTMOUSE", "PRESS", x, y)
    simulate("RIGHTMOUSE", "RELEASE", x, y)
    return 1.0


@step
def custom_applied():
    tools = module("offset_tools")
    path, profile = bpy.data.objects[state["path"]], bpy.data.objects[state["profile"]]
    made = [o for o in bpy.data.objects if tools.KEY in o and o.cad_workbench_operand_a == path]
    settings = tools.settings(made[0]) if made else {}
    ok = (len(made) == 1 and settings.get("shape") == "CUSTOM" and made[0].cad_workbench_operand_b == profile
          and profile.hide_get() and profile in module().history_inputs(made[0]))
    log("PASS" if ok else "FAIL", "right-click applies custom Pipe linked to its profile", settings or "no pipe")
    screenshot("7_custom_applied")
    return 0.3


@step
def large_spiral_pipe():
    """A user's case: a big 10-turn spiral. The preview must come quickly with a sensible default radius."""
    window, area, region = view3d()
    for obj in list(bpy.data.objects):
        obj.hide_set(True)
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.cad_workbench.spiral('EXEC_DEFAULT', radius=1379, length=1227, turns=10) == {"FINISHED"}
        view = area.spaces.active.region_3d
        view.view_location, view.view_distance = (0, 0, 0.6), 5.0
        state["started"] = time.perf_counter()
        assert bpy.ops.cad_workbench.pipe('INVOKE_DEFAULT') == {"RUNNING_MODAL"}
    return 0.0


@step
def large_spiral_preview():
    ctrl = controls()
    if not settled(ctrl):
        return "wait"
    seconds = time.perf_counter() - state["started"]
    tool = ctrl.operator
    ok = seconds < 4 and not tool.preview.error and tool.distance < 1227 / 10 / 2
    log("PASS" if ok else "FAIL", "big 10-turn spiral: quick preview, radius below half the pitch",
        f"{seconds:.1f} s, radius {tool.distance:.3g} mm, tris {len(tool.preview.result['triangles'])} "
        f"{tool.preview.error or ''}")
    screenshot("8_large_spiral")
    ctrl.change(bpy.context, "distance", 500.0)
    return 0.0


@step
def large_spiral_too_thick():
    ctrl = controls()
    if not settled(ctrl):
        return "wait"
    result, error = ctrl.operator.preview.result or {}, ctrl.operator.preview.error
    warning = result.get("warning", "")
    log("PASS" if not error and "overlap" in warning else "FAIL",
        "500 mm radius on that spiral builds, with an overlap warning", error or warning)
    screenshot("9_overlap_warning")
    x, y = widget(ctrl, "clamp", True)
    click(x, y)
    return 0.3


@step
def large_spiral_clamped():
    ctrl = controls()
    if not settled(ctrl):
        return "wait"
    result = ctrl.operator.preview.result or {}
    applied = result.get("applied_distance", 0)
    ok = ctrl.operator.clamp and 0 < applied < 1227 / 10 / 2 and not ctrl.operator.preview.error
    log("PASS" if ok else "FAIL", "Clamp next to Radius limits it to the coil spacing",
        f"clamp={ctrl.operator.clamp} applied={applied:.4g} {result.get('warning', '')}")
    screenshot("10_clamped")
    x, y = widget(ctrl, "distance", "")
    state["before_step"] = ctrl.operator.distance
    a, b, w, h = field_bounds(ctrl, "distance")
    click(a + w - 8 * ctrl.scale, b + h / 2)
    return 0.3


@step
def radius_arrow_step():
    ctrl = controls()
    step = ctrl.operator.distance - state["before_step"]
    log("PASS" if abs(step - 1) < 1e-6 else "FAIL", "the right arrow of the Radius field adds 1", f"{step:+.4g}")
    ctrl.operator.cancel(bpy.context)
    return 0.3


@step
def history_shows_spiral():
    """The hidden spiral under a pipe is outlined when its History row is picked."""
    window, area, region = view3d()
    spiral = bpy.data.objects[state["spiral"]]
    with bpy.context.temp_override(window=window, area=area, region=region):
        bpy.context.view_layer.objects.active = bpy.data.objects[state["pipe"]]
        bpy.ops.cad_workbench.history_pick(target=spiral.name)
    mark = module("history_highlight")._highlights.get(area.as_pointer())
    ok = mark is not None and mark.node == spiral
    log("PASS" if ok else "FAIL", "picking the spiral in History outlines it", f"{mark and mark.node}")
    screenshot("11_history_spiral")
    with bpy.context.temp_override(window=window, area=area, region=region):
        bpy.ops.cad_workbench.history_pick(target="")
    return 0.3


@step
def modify_menu():
    window, area, region = view3d()
    ui = module("cad_ui")
    with bpy.context.temp_override(window=window, area=area, region=region):
        ui._open_menus[region.as_pointer()] = "CADWORKBENCH_MT_modify"
        region.tag_redraw()
        layout = ui.menu_layout(bpy.context)
    labels = [row[0].label for row in layout[1] if row[0]] if layout else []
    box = layout[0] if layout else None
    log("PASS" if "Pipe" in labels and box and box[2] > box[3] else "FAIL", "Modify menu: compact columns with Pipe",
        f"{len(labels)} items, box {tuple(round(v) for v in box) if box else None}")
    return 0.5


@step
def modify_menu_shot():
    screenshot("10_modify_menu")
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
        if state["waits"] > 400:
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
