"""A body with 30 square pockets on a curved face (tests/data/cutout_array.brep64): Alt-click loop selection,
Similar Edges from a sample of edges, and a fillet on all 120 opening edges with Clamp Size."""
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
BREP = Path(__file__).with_name("data") / "cutout_array.brep64"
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


def module(name=""):
    return import_module(state["module"] + (f".{name}" if name else ""))


def step(fn):
    steps.append(fn)
    return fn


def selection():
    return bpy.context.window_manager.cad_workbench_selection


def cutout_loops(model):
    return sorted({tuple(sorted(loop)) for loop in model.inner_loops.values()})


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
        addon = module()
        result = addon.run_engine(bpy.context, {"action": "PREVIEW", "brep": BREP.read_text()})
        result.update(brep=BREP.read_text(), solid=True)
        obj = addon.apply_solid(bpy.context, "Cutout Array", result)
        state["body"] = obj.name
        bpy.ops.view3d.view_all()
    return 1.0


@step
def outline_follows_outer_silhouette():
    """The selected body's orange outline is drawn from a screen mask: only around the whole shape."""
    window, area, region = view3d()
    obj = bpy.data.objects[state["body"]]
    with bpy.context.temp_override(window=window, area=area, region=region):
        module("cad_interaction").clear_selection(bpy.context)
        module("cad_interaction").select_body(bpy.context, obj)
        model = module("viewport").geometry(bpy.context, obj)
    low = [min(vertex[i] for vertex in model.vertices) for i in range(3)]
    high = [max(vertex[i] for vertex in model.vertices) for i in range(3)]
    view = area.spaces.active.region_3d
    view.view_perspective = "PERSP"
    view.view_location = [(a + b) / 2 for a, b in zip(low, high)]
    view.view_distance = 2.2 * max(b - a for a, b in zip(low, high))
    from mathutils import Euler
    view.view_rotation = Euler((1.1, 0.0, 2.4)).to_quaternion()
    area.tag_redraw()
    return 0.6


@step
def outline_screenshot():
    window, area, region = view3d()
    viewport = module("viewport")
    with bpy.context.temp_override(window=window, area=area, region=region):
        bpy.ops.screen.screenshot_area(filepath=str((out / "outline.png").resolve()))
    target = viewport._outline_targets.get(region.as_pointer())
    if target is not None:
        import numpy as np
        pixels = np.asarray(target[1].texture_color.read().to_list(), dtype=np.float32)
        log("INFO", "mask coverage", float((pixels[..., 0] > 0.5).mean()))
    log("PASS" if region.as_pointer() in viewport._outline_targets else "FAIL",
        "selected body outline is drawn from a silhouette mask", "see outline.png")
    return 0.2


@step
def alt_click_loop():
    window, area, region = view3d()
    obj = bpy.data.objects[state["body"]]
    with bpy.context.temp_override(window=window, area=area, region=region):
        model = module("viewport").geometry(bpy.context, obj)
        loops = cutout_loops(model)
        edge = loops[0][0]
        point, axis = model.edge_position(edge, model.edges[edge - 1][0])
        module("cad_interaction").select_edges(bpy.context, selection(), obj, model, edge, point, axis, False, True)
    picked = sorted(selection().edge_indices)
    log("PASS" if len(loops) == 30 and picked == list(loops[0]) else "FAIL",
        "Alt-click on a cutout edge selects its whole contour", (len(loops), picked, loops[0]))
    state["loops"] = loops
    return 0.3


@step
def similar_from_sample():
    window, area, region = view3d()
    obj = bpy.data.objects[state["body"]]
    first = state["loops"][0]
    with bpy.context.temp_override(window=window, area=area, region=region):
        model = module("viewport").geometry(bpy.context, obj)
        cad = module("cad_interaction")
        point, axis = model.edge_position(first[0], model.edges[first[0] - 1][0])
        cad.select_edges(bpy.context, selection(), obj, model, first[0], point, axis, False, False)
        point, axis = model.edge_position(first[1], model.edges[first[1] - 1][0])
        cad.select_edges(bpy.context, selection(), obj, model, first[1], point, axis, True, False)
        assert sorted(selection().edge_indices) == sorted(first[:2]), list(selection().edge_indices)
        assert bpy.ops.cad_workbench.select_group(mode="SIMILAR_EDGES") == {"FINISHED"}
    picked = set(selection().edge_indices)
    ok = len(picked) == 60 and all(len(picked & set(loop)) == 2 for loop in state["loops"])
    log("PASS" if ok else "FAIL", "Similar Edges repeats a two-edge sample on every cutout", len(picked))
    return 0.3


@step
def fillet_all_openings():
    window, area, region = view3d()
    obj = bpy.data.objects[state["body"]]
    edges = [edge for loop in state["loops"] for edge in loop]
    with bpy.context.temp_override(window=window, area=area, region=region):
        started = time.perf_counter()
        r = bpy.ops.cad_workbench.direct_feature(kind="FILLET", source=obj.name, element=edges[0],
                                                 edge_set=json.dumps(edges), distance=2000.0, clamp_size=True)
        seconds = time.perf_counter() - started
    result = bpy.context.active_object
    state["fillet"] = result.name
    settings = json.loads(result.get("cad_workbench_direct_feature", "{}"))
    ok = r == {"FINISHED"} and 150 < settings.get("distance", 0) < 250 and seconds < 10
    log("PASS" if ok else "FAIL", "Fillet on 120 opening edges with Clamp Size",
        f"{seconds:.1f} s, applied {settings.get('distance', 0):.1f} mm")
    return 0.5


@step
def repeated_request_is_cached():
    """The warm engine answers a request it already computed (history rebuild, undo/redo) from memory."""
    window, area, region = view3d()
    obj = bpy.data.objects[state["body"]]
    source = obj.cad_workbench_operand_a or obj
    edges = [edge for loop in state["loops"] for edge in loop]
    request = {"action": "FILLET", "brep": source["cad_workbench_brep"], "edge": edges[0], "edges": edges,
               "distance": 30.0}
    addon = module()
    times = []
    with bpy.context.temp_override(window=window, area=area, region=region):
        for _ in range(2):
            started = time.perf_counter()
            result = addon.run_engine(bpy.context, dict(request))
            times.append(time.perf_counter() - started)
    ok = bool(result.get("brep")) and times[1] < 0.5 and times[1] < times[0] / 3
    log("PASS" if ok else "FAIL", "A repeated fillet request is answered from the engine cache",
        f"first {times[0]:.2f} s, again {times[1]:.2f} s")
    return 0.2


@step
def freeze_in_history_panel():
    window, area, region = view3d()
    obj = bpy.data.objects[state["fillet"]]
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.cad_workbench.history_freeze(target=obj.name) == {"FINISHED"}
    area.spaces.active.show_region_ui = True
    ui = next(r for r in area.regions if r.type == "UI")
    try:
        ui.active_panel_category = "CAD"
    except (AttributeError, TypeError):
        pass
    area.tag_redraw()
    log("PASS" if obj.get(module().FROZEN_KEY) else "FAIL", "Freeze toggles on the fillet step", obj.name)
    return 0.8


@step
def freeze_screenshot():
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        bpy.ops.screen.screenshot_area(filepath=str((out / "history_frozen.png").resolve()))
    log("INFO", "history panel with a frozen step", "see history_frozen.png")
    return 0.2


@step
def cancel_stale_job():
    """Releasing a drag kills a slow preview for an older size; the next request starts a fresh engine."""
    window, area, region = view3d()
    obj = bpy.data.objects[state["body"]]
    source = obj.cad_workbench_operand_a or obj
    edges = [edge for loop in state["loops"] for edge in loop]
    addon = module()
    with bpy.context.temp_override(window=window, area=area, region=region):
        job = addon.start_engine_request(bpy.context, {"action": "FILLET", "brep": source["cad_workbench_brep"],
                                                       "edge": edges[0], "edges": edges, "distance": 40.0})
        assert job is not None and not job.ready()
        started = time.perf_counter()
        job.cancel()
        result = addon.run_engine(bpy.context, {"action": "PREVIEW", "brep": source["cad_workbench_brep"]})
        seconds = time.perf_counter() - started
    ok = bool(result.get("triangles")) and seconds < 2.5
    log("PASS" if ok else "FAIL", "A cancelled preview job does not delay the next request", f"{seconds:.2f} s")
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
