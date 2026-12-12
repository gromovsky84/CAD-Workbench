"""Many small chamfers: profiles hovering and drawing a body with lots of small faces."""
import gc
import json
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


def step(fn):
    steps.append(fn)
    return fn


def panel():
    cls = module("viewport_dialog").DialogPanel
    return next((o for o in gc.get_objects() if isinstance(o, cls) and o.callback in module("viewport_dialog")._draw_handles), None)


def widget(p, kind, label=None):
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        _, widgets = p.layout(bpy.context)
    x, y, w, h = next(b for k, t, v, l, b in widgets if k == kind and (label is None or label in l))
    return region.x + x + w / 2, region.y + y + h / 2


def labels(p):
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        return [w[3] for w in p.layout(bpy.context)[1]]


def settled(preview):
    return preview is None or (preview.request is not None and preview.completed == preview.request)


def empty_right_click():
    _, _, region = view3d()
    x, y = region.x + region.width * 0.85, region.y + region.height * 0.25
    simulate("MOUSEMOVE", "NOTHING", x, y)
    simulate("RIGHTMOUSE", "PRESS", x, y)
    simulate("RIGHTMOUSE", "RELEASE", x, y)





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


def timed(label, fn):
    import cProfile, io, pstats
    profile = cProfile.Profile()
    t = time.perf_counter()
    profile.enable()
    try:
        result = fn()
    finally:
        profile.disable()
    elapsed = time.perf_counter() - t
    log("INFO", label, f"{elapsed:.2f}s {result}")
    stream = io.StringIO()
    pstats.Stats(profile, stream=stream).sort_stats("cumtime").print_stats(40)
    with open(out / "profile.txt", "a", encoding="utf-8") as handle:
        handle.write(f"===== {label} {elapsed:.2f}s\n{stream.getvalue()}\n")
    return result


def select_only(*objects, active=None):
    for obj in bpy.context.view_layer.objects:
        obj.select_set(False)
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = active or objects[-1]


@step
def build():
    window, area, region = view3d()
    mm = module().millimeters_per_unit(bpy.context.scene)
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.cad_workbench.primitive(kind="BOX", length=100, width=80, height=40) == {"FINISHED"}
        body = bpy.context.active_object
        assert bpy.ops.cad_workbench.primitive(kind="BOX", length=12, width=10, height=30) == {"FINISHED"}
        tool = bpy.context.active_object
        geo = module("viewport").geometry(bpy.context, body)
        pts = [body.matrix_world @ p for e in geo.edges for p in e]
        lo = [min(p[i] for p in pts) for i in range(3)]
        hi = [max(p[i] for p in pts) for i in range(3)]
        tool.location = (lo[0] + 12 / mm, lo[1] + 8 / mm, hi[2] - 8 / mm)
        bpy.context.view_layer.update()
        state["top"] = hi[2]
        select_only(tool)
        timed("array 4x4", lambda: bpy.ops.cad_workbench.array("EXEC_DEFAULT", kind="RECTANGULAR", columns=4, rows=4,
                                                              distance_u=66, distance_v=51))
        array = bpy.context.active_object
        select_only(array, body, active=body)
        bpy.ops.view3d.view_all()
        screenshot("before_cut")
        ag = module("viewport").geometry(bpy.context, array)
        apts = [array.matrix_world @ p for e in ag.edges for p in e]
        log("INFO", "bounds", ([round(v, 4) for v in lo], [round(v, 4) for v in hi],
                               [round(min(p[i] for p in apts), 4) for i in range(3)], [round(max(p[i] for p in apts), 4) for i in range(3)]))
        timed("boolean cut", lambda: bpy.ops.cad_workbench.boolean("EXEC_DEFAULT", kind="CUT"))
        cut = bpy.context.active_object
        geo = module("viewport").geometry(bpy.context, cut)
        top = state["top"]
        x0, y0 = lo[0] + 12 / mm, lo[1] + 8 / mm
        seed = [i for i, e in enumerate(geo.edges, 1)
                if all(abs((cut.matrix_world @ p).z - top) < 1e-6 and x0 - 1e-6 <= (cut.matrix_world @ p).x <= x0 + 12 / mm + 1e-6
                       and y0 - 1e-6 <= (cut.matrix_world @ p).y <= y0 + 10 / mm + 1e-6 for p in e)]
        match = module().run_engine(bpy.context, {"action": "MATCH_TOPOLOGY", "brep": cut[module().BREP_KEY],
                                                 "mode": "REPEAT_CUTOUT_EDGES", "edges": seed, "index": seed[0]})
        edges = match["indices"]
        log("INFO", "rim edges", (seed, len(edges)))
        select_only(cut)
        timed("chamfer 64 edges", lambda: bpy.ops.cad_workbench.chamfer("EXEC_DEFAULT", edge=edges[0],
                                                                        edge_set=json.dumps(edges), distance=1.0))
        state["names"] = array.name, bpy.context.active_object.name
        bpy.ops.view3d.view_all()
    return 1.0


@step
def edit_array():
    window, area, region = view3d()
    array_name, chamfer_name = state["names"]
    with bpy.context.temp_override(window=window, area=area, region=region):
        timed("edit array spacing (rebuild)", lambda: bpy.ops.cad_workbench.array(
            "EXEC_DEFAULT", target=array_name, kind="RECTANGULAR", columns=4, rows=4, distance_u=63, distance_v=51))
    screenshot("after_edit")
    t = time.perf_counter()
    with bpy.context.temp_override(window=window, area=area, region=region):
        bpy.ops.wm.redraw_timer(type="DRAW", iterations=20)
    log("INFO", "20 redraws", f"{time.perf_counter() - t:.2f}s")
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
        if state["waits"] > 4000:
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
