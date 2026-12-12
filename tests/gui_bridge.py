"""Interactive Bridge Curve test in a real Blender window (not background mode).

Run through tests/run_tests.py --only gui_bridge, which uses a temporary profile:
  blender --factory-startup --enable-event-simulate --python tests/gui_bridge.py -- <zip> <outdir>
"""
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
results = []
state = {}
steps = []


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


def simulate(kind, value, x, y):
    view3d()[0].event_simulate(kind, value, x=int(x), y=int(y))


def step(fn):
    steps.append(fn)
    return fn


def tool():
    cls = module("bridge").CADWORKBENCH_OT_bridge_curve
    return next((o for o in gc.get_objects() if isinstance(o, cls) and getattr(o, "viewport_panel", None)), None)


def settled(preview):
    return preview is not None and preview.request is not None and preview.completed == preview.request


def handle(op, side, kind):
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        found = next((h for h in op.handles(bpy.context) if h["id"] == (side, kind)), None)
    return found, region


@step
def setup():
    r = bpy.ops.extensions.package_install_files('EXEC_DEFAULT', filepath=str(archive), repo="user_default",
                                                 enable_on_install=True)
    assert r == {"FINISHED"}, r
    state["module"] = next(a.module for a in bpy.context.preferences.addons if a.module.endswith("cad_workbench"))
    return 0.5


@step
def open_workspace():
    window, area, region = view3d()
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.cad_workbench.open() == {"FINISHED"}
    return 1.0


@step
def invoke():
    from mathutils import Matrix
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        curves = module("curves")
        a = curves.create_profile(bpy.context, "Bridge A", Matrix.Identity(4),
                                  sketch={"kind": "POLY", "points": [[0, 0, 0], [30, 0, 0]], "closed": False})
        b = curves.create_profile(bpy.context, "Bridge B", Matrix.Identity(4),
                                  sketch={"kind": "POLY", "points": [[60, 30, 0], [60, 60, 0]], "closed": False})
        for obj in bpy.context.view_layer.objects:
            obj.select_set(obj in (a, b))
        bpy.context.view_layer.objects.active = a
        view = area.spaces.active.region_3d
        view.view_rotation = (1, 0, 0, 0)   # top view
        view.view_perspective = "ORTHO"
        view.view_location = (0.03, 0.03, 0)
        view.view_distance = 0.12
        result = bpy.ops.cad_workbench.bridge_curve("INVOKE_DEFAULT")
    made = [o for o in bpy.data.objects if o.get("cad_workbench_bridge")]
    log("PASS" if result == {"RUNNING_MODAL"} and len(made) == 1 else "FAIL",
        "pressing Bridge makes the bridge curve at once and opens its panel", (result, [o.name for o in made]))
    state["bridge"] = made[0].name if made else ""
    return 0.5


@step
def initial():
    op = tool()
    if op is None or not settled(op.preview):
        return "wait"
    config = module("bridge").settings(bpy.data.objects[state["bridge"]])
    log("PASS" if config["position"] == [1.0, 0.0] and op.preview.error == "" else "FAIL",
        "the bridge starts at the nearest curve ends, G1 both", (config["position"], op.preview.error))
    screenshot("bridge-initial")
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        badges = op.viewport_panel.badges(bpy.context)
    log("PASS" if [b[1] for b in badges] == ["G1", "G1"] else "FAIL", "G1 badges sit at both ends",
        [b[1] for b in badges])
    x, y, w, h = badges[0][0]
    point = (region.x + x + w / 2, region.y + y + h / 2)
    simulate("MOUSEMOVE", "NOTHING", *point)
    simulate("LEFTMOUSE", "PRESS", *point)
    simulate("LEFTMOUSE", "RELEASE", *point)
    return 0.3


@step
def badge_clicked():
    op = tool()
    if op is None or not settled(op.preview):
        return "wait"
    log("PASS" if op.start_continuity == "G2" and not op.preview.error else "FAIL",
        "clicking the start badge switches it to G2", (op.start_continuity, op.preview.error))
    found, region = handle(op, "start", "TENSION")
    if found is None:
        log("FAIL", "a tension handle sits on the start tangent")
        return None
    state["tension"] = op.start_tension
    start, far = found["axis"]
    x, y = region.x + found["pixel"].x, region.y + found["pixel"].y
    target = start + (far - start) * 0.6   # tension 1.8
    simulate("MOUSEMOVE", "NOTHING", x, y)
    simulate("LEFTMOUSE", "PRESS", x, y)
    for share in (0.25, 0.5, 0.75, 1.0):
        simulate("MOUSEMOVE", "NOTHING", x + (region.x + target.x - x) * share, y + (region.y + target.y - y) * share)
    simulate("LEFTMOUSE", "RELEASE", region.x + target.x, region.y + target.y)
    return 0.3


@step
def tension_dragged():
    op = tool()
    if op is None or not settled(op.preview):
        return "wait"
    log("PASS" if abs(op.start_tension - 1.8) < 0.15 and op.start_continuity == "G2" else "FAIL",
        "dragging the tension handle along the tangent sets the start tension", round(op.start_tension, 3))
    screenshot("bridge-tension")
    found, region = handle(op, "start", "POSITION")
    samples = op.result()["samples"][0]
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    from mathutils import Vector
    scale = module().millimeters_per_unit(bpy.context.scene)
    middle = location_3d_to_region_2d(region, view3d()[1].spaces.active.region_3d,
                                      Vector(samples[len(samples) // 2]) / scale)
    x, y = region.x + found["pixel"].x, region.y + found["pixel"].y
    simulate("MOUSEMOVE", "NOTHING", x, y)
    simulate("LEFTMOUSE", "PRESS", x, y)
    for share in (0.25, 0.5, 0.75, 1.0):
        simulate("MOUSEMOVE", "NOTHING", x + (region.x + middle.x - x) * share, y + (region.y + middle.y - y) * share)
    simulate("LEFTMOUSE", "RELEASE", region.x + middle.x, region.y + middle.y)
    return 0.3


@step
def position_dragged():
    op = tool()
    if op is None or not settled(op.preview):
        return "wait"
    log("PASS" if abs(op.start_position - 0.5) < 0.05 else "FAIL",
        "dragging the start point slides it along its curve", round(op.start_position, 3))
    screenshot("bridge-position")
    window, area, region = view3d()
    op.points = 2
    op.viewport_panel.changed(bpy.context)
    return 0.3


@step
def points_added():
    op = tool()
    if op is None or not settled(op.preview):
        return "wait"
    found, region = handle(op, "inner", 0)
    state["start"] = list(op.preview.result["bridge_ends"][0]["point"])
    log("PASS" if found is not None and len(op.preview.result["inner_points"]) == 2 else "FAIL",
        "Points 2 shows two free points on the bridge", len(op.preview.result.get("inner_points", [])))
    if found is None:
        return None
    x, y = region.x + found["pixel"].x, region.y + found["pixel"].y
    simulate("MOUSEMOVE", "NOTHING", x, y)
    simulate("LEFTMOUSE", "PRESS", x, y)
    for share in (0.25, 0.5, 0.75, 1.0):
        simulate("MOUSEMOVE", "NOTHING", x - 120 * share, y + 60 * share)
    simulate("LEFTMOUSE", "RELEASE", x - 120, y + 60)
    return 0.3


@step
def point_dragged():
    op = tool()
    if op is None or not settled(op.preview):
        return "wait"
    offsets = json.loads(op.offsets)
    start = list(op.preview.result["bridge_ends"][0]["point"])
    moved = any(abs(value) > 1 for value in offsets[0])
    log("PASS" if moved and max(abs(a - b) for a, b in zip(start, state["start"])) < 1e-6 else "FAIL",
        "dragging a free point reshapes the middle and leaves the ends in place", offsets)
    screenshot("bridge-points")
    window, area, region = view3d()
    point = (region.x + region.width * 0.8, region.y + region.height * 0.2)
    simulate("MOUSEMOVE", "NOTHING", *point)
    simulate("RIGHTMOUSE", "PRESS", *point)
    simulate("RIGHTMOUSE", "RELEASE", *point)
    return 0.5


@step
def accepted():
    obj = bpy.data.objects[state["bridge"]]
    config = module("bridge").settings(obj)
    poles = json.loads(obj["cad_workbench_trimmed_curve"])["poles"]
    ok = (tool() is None and config["continuity"] == ["G2", "G1"] and abs(config["position"][0] - 0.5) < 0.05
          and abs(config["tension"][0] - 1.8) < 0.15 and abs(poles[0][0] - 15) < 2
          and config["points"] == 2 and any(abs(value) > 1 for value in config["offsets"][0]))
    log("PASS" if ok else "FAIL", "right-click keeps the edited bridge with its free points", (config, poles[0]))
    screenshot("bridge-accepted")
    window, area, region = view3d()
    ui = module("cad_ui")
    with bpy.context.temp_override(window=window, area=area, region=region):
        ui._open_menus[region.as_pointer()] = "CADWORKBENCH_MT_curves"
        region.tag_redraw()
        layout = ui.menu_layout(bpy.context)
    labels = [row[0].label for row in layout[1] if row[0]] if layout else []
    log("PASS" if "Bridge Curve" in labels and "IPO_BEZIER" in ui.COMMAND_GLYPHS else "FAIL",
        "Curves menu lists Bridge Curve with its own icon", labels)
    return 0.5


@step
def menu_shot():
    screenshot("bridge-menu")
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
        if state["waits"] > 3000:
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
