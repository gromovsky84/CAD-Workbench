"""Interactive Spiral test in a real Blender window: place, size, finish with Enter and with right-click.

Run through tests/run_tests.py --gui (temporary profile):
  blender --factory-startup --enable-event-simulate --python tests/gui_spiral.py -- <zip> <outdir>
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


def spirals():
    curves = module("curves")
    return [o for o in bpy.data.objects if curves.SPIRAL_KEY in o]


def draw_spiral(finish_key):
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.cad_workbench.spiral('INVOKE_DEFAULT') == {"RUNNING_MODAL"}
    cx, cy = region.x + region.width * 0.45, region.y + region.height * 0.5
    simulate("MOUSEMOVE", "NOTHING", cx, cy)
    simulate("LEFTMOUSE", "PRESS", cx, cy)          # place the base
    simulate("LEFTMOUSE", "RELEASE", cx, cy)
    for i in range(1, 11):                          # size it
        simulate("MOUSEMOVE", "NOTHING", cx + 8 * i, cy + 12 * i)
    simulate("LEFTMOUSE", "PRESS", cx + 80, cy + 120)
    simulate("LEFTMOUSE", "RELEASE", cx + 80, cy + 120)
    simulate(finish_key, "PRESS", cx + 80, cy + 120)
    simulate(finish_key, "RELEASE", cx + 80, cy + 120)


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
def exec_direct():
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        result = bpy.ops.cad_workbench.spiral('EXEC_DEFAULT', radius=25, length=100, turns=4)
    log("PASS" if result == {"FINISHED"} and len(spirals()) == 1 else "FAIL", "spiral with typed values", result)
    return 0.5


@step
def with_enter():
    draw_spiral("RET")
    return 1.5


@step
def check_enter():
    log("PASS" if len(spirals()) == 2 else "FAIL", "draw spiral, finish with Enter", f"{len(spirals())} spirals")
    screenshot("1_spiral_enter")
    return 0.2


@step
def with_right_click():
    draw_spiral("RIGHTMOUSE")
    return 1.5


@step
def check_right_click():
    log("PASS" if len(spirals()) == 3 else "FAIL", "draw spiral, finish with right-click", f"{len(spirals())} spirals")
    for obj in spirals():
        log("INFO", obj.name, obj[module("curves").SPIRAL_KEY])
    screenshot("2_spiral_right_click")
    return 0.3


def panel():
    import gc
    cls = module("viewport_dialog").DialogPanel
    return next((o for o in gc.get_objects() if isinstance(o, cls) and o.operator is not None
                 and getattr(o.operator, "viewport_panel", None) is o), None)


@step
def panel_while_drawing():
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.cad_workbench.spiral('INVOKE_DEFAULT') == {"RUNNING_MODAL"}
    cx, cy = region.x + region.width * 0.55, region.y + region.height * 0.45
    simulate("MOUSEMOVE", "NOTHING", cx, cy)
    simulate("LEFTMOUSE", "PRESS", cx, cy)
    simulate("LEFTMOUSE", "RELEASE", cx, cy)
    for i in range(1, 11):
        simulate("MOUSEMOVE", "NOTHING", cx, cy + 14 * i)
    simulate("LEFTMOUSE", "PRESS", cx, cy + 140)
    simulate("LEFTMOUSE", "RELEASE", cx, cy + 140)
    return 0.5


@step
def panel_fields():
    p = panel()
    with bpy.context.temp_override(**dict(zip(("window", "area", "region"), view3d()))):
        rows = [w[3] for w in p.layout(bpy.context)[1]] if p else []
        if p:
            op = p.operator
            linked = abs(op.end_radius - op.radius) < 1e-6 and abs(op.taper_turns - op.turns) < 1e-6
            p.set_value(bpy.context, op, "turns", 8)
            p.set_value(bpy.context, op, "radius", op.radius * 1.1)
            linked = linked and abs(op.end_radius - op.radius) < 1e-6 and op.taper_turns == 8
            log("PASS" if linked else "FAIL", "End Radius and Taper Turns follow Radius and Turns until changed",
                (op.radius, op.end_radius, op.turns, op.taper_turns))
            spiral_radius = module("spiral").spiral_radius
            ends = [spiral_radius(op.radius, op.radius * f, 8, 8, 1) for f in (.3, .31, .5, 1.5)]
            middle = spiral_radius(op.radius, op.radius * .5, 8, 8, .5)
            smooth = (all(abs(e - op.radius * f) < 1e-6 for e, f in zip(ends, (.3, .31, .5, 1.5)))
                      and abs(middle - op.radius * .75) < 1e-6)
            log("PASS" if smooth else "FAIL", "End Radius narrows or widens smoothly, an even cone over all turns",
                (ends, middle))
            from types import SimpleNamespace as E
            fine, owner, key = module("snapping").fine_event, E(), object()
            track = [fine(owner, E(mouse_x=x, mouse_y=0, shift=s), key).mouse_x
                     for x, s in ((0, False), (100, False), (100, True), (200, True), (200, False), (300, False))]
            log("PASS" if track == [0, 100, 100, 110, 110, 210] else "FAIL",
                "Shift slows manipulator drags to a tenth without jumps", track)
            p.set_value(bpy.context, p.operator, "end_radius", p.operator.radius * 0.4)
            p.set_value(bpy.context, p.operator, "taper_turns", 3)
    ok = p is not None and any("End Radius" in r for r in rows) and any("Taper" in r for r in rows)
    log("PASS" if ok else "FAIL", "Spiral settings show in the viewport panel while drawing", rows)
    return 0.5


@step
def panel_accept():
    screenshot("3_spiral_panel_tapered")
    _, _, region = view3d()
    x, y = region.x + region.width * 0.9, region.y + region.height * 0.2
    simulate("MOUSEMOVE", "NOTHING", x, y)
    simulate("RIGHTMOUSE", "PRESS", x, y)
    simulate("RIGHTMOUSE", "RELEASE", x, y)
    return 1.0


@step
def tapered_created():
    newest = spirals()[-1] if len(spirals()) == 4 else None
    import json
    data = json.loads(newest[module("curves").SPIRAL_KEY]) if newest else {}
    ok = panel() is None and data.get("taper_turns") == 3 and 0 < data.get("end_radius", 0) < data.get("radius", 0)
    log("PASS" if ok else "FAIL", "right-click creates the tapered spiral", data)
    screenshot("4_tapered_spiral")
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.cad_workbench.primitive(kind="BOX", length=20, width=20, height=20) == {"FINISHED"}
        for obj in bpy.context.selected_objects:
            obj.select_set(False)
        newest.select_set(True)
        bpy.context.view_layer.objects.active = newest
        shown = module().history_object(bpy.context)
    log("PASS" if shown == newest else "FAIL", "a selected spiral shows in History", shown and shown.name)
    redo = sorted(cls.bl_idname for cls in bpy.types.Operator.__subclasses__()
                  if cls.__module__.startswith(state["module"]) and "REGISTER" in getattr(cls, "bl_options", ())
                  and cls.bl_idname not in {"cad_workbench.import_step", "cad_workbench.join_curves"})
    log("PASS" if not redo else "FAIL", "no CAD tool opens Blender's redo panel over the viewport panels", redo)
    return 0.5


@step
def history_panel_shot():
    screenshot("5_history_spiral")
    tools = bpy.context.scene.tool_settings
    tools.use_snap, tools.snap_elements = True, {"INCREMENT"}
    bpy.context.scene.cad_workbench_snap_step = 50.0
    bpy.context.scene.cad_workbench_sketch_grid = "FIXED"
    state["count"] = len(spirals())
    draw_spiral("RET")
    return 1.5


@step
def snapped_length():
    import json
    newest = spirals()[-1] if len(spirals()) == state["count"] + 1 else None
    length = json.loads(newest[module("curves").SPIRAL_KEY])["length"] if newest else 0
    ok = length > 0 and abs(length / 50 - round(length / 50)) < 1e-4
    log("PASS" if ok else "FAIL", "spiral length snaps to the increment step", f"{length:.4g} mm")
    bpy.context.scene.tool_settings.use_snap = False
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
