"""Fillet Edge settings panel open, the fillet arrow still works: hovering it highlights it (the panel no longer
eats mouse moves), dragging it goes on from the panel's radius, and releasing hands the new radius back to the
same panel (it stays on screen during the drag), with the edge still selected."""
import gc
import sys
import traceback
from importlib import import_module
from pathlib import Path

import bpy
from bpy_extras.view3d_utils import location_3d_to_region_2d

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


def module(name=""):
    return import_module(state["module"] + (f".{name}" if name else ""))


def step(fn):
    steps.append(fn)
    return fn


def simulate(kind, value, x, y):
    view3d()[0].event_simulate(kind, value, x=int(x), y=int(y))


def screenshot(name):
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        bpy.ops.screen.screenshot_area(filepath=str((out / f"{name}.png").resolve()))


def panels():
    return list(module("viewport_dialog")._open_panels)


def arrow():
    cls = module("direct_features").CADWORKBENCH_GGT_direct_feature
    def match(item):
        try:
            return type(item) is cls   # removed operators raise on any attribute access
        except ReferenceError:
            return False

    group = next((o for o in gc.get_objects() if match(o)), None)
    return getattr(group, "arrow", None)


def settled(preview):
    return preview is None or (preview.request is not None and preview.completed == preview.request)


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
    return 0.5


@step
def open_panel():
    window, area, region = view3d()   # the CAD workspace's view, after open()
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.cad_workbench.primitive(kind="BOX", length=40, width=40, height=40) == {"FINISHED"}
        obj = bpy.context.active_object
        state["body"] = obj.name
        model = module("viewport").geometry(bpy.context, obj)
        edge = 1
        point, axis = model.edge_position(edge, (model.edges[edge - 1][0] + model.edges[edge - 1][-1]) / 2)
        module("cad_interaction").select_edges(bpy.context, bpy.context.window_manager.cad_workbench_selection,
                                               obj, model, edge, point, axis, False, False)
        state["edge"] = edge
        view = area.spaces.active.region_3d
        low = [min(vertex[i] for vertex in model.vertices) for i in range(3)]
        high = [max(vertex[i] for vertex in model.vertices) for i in range(3)]
        view.view_location = [(lo + hi) / 2 for lo, hi in zip(low, high)]
        view.view_distance = 4 * max(hi - lo for lo, hi in zip(low, high))
        result = bpy.ops.cad_workbench.direct_feature('INVOKE_DEFAULT', kind="FILLET", distance=4.0)
    log("PASS" if result == {"RUNNING_MODAL"} and len(panels()) == 1 else "FAIL", "Fillet Edge panel opens",
        (result, len(panels())))
    return 0.5


@step
def aim_arrow():
    p = panels()[0]
    if not settled(getattr(p.operator, "dialog_preview", None)):
        return "wait"
    state["operator"] = p.operator
    state["start"] = p.operator.distance
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        point, axis = module("direct_features").handle_pose(bpy.context, "FILLET")
        scale = module().millimeters_per_unit(bpy.context.scene)
        start = location_3d_to_region_2d(region, region.data, point)
        end = location_3d_to_region_2d(region, region.data, point + axis.normalized() * (1 / scale))
    state["origin"] = start
    log("INFO", "pixels per mm along the arrow", round((end - start).length, 2))
    screenshot("panel_open")
    state["direction"] = (end - start).normalized()
    state["probe"] = 0
    return 0.1


@step
def hover_arrow():
    """Move along the arrow until the gizmo highlights (events are handled after this callback returns)."""
    gizmo = arrow()
    if state["probe"] and gizmo is not None and gizmo.is_highlight:
        state["grab"] = state["last"]
        log("PASS", "the fillet arrow highlights under the pointer while the panel is open", state["probe"])
        return 0.1
    if state["probe"] >= 40:
        log("FAIL", "the fillet arrow highlights under the pointer while the panel is open",
            "never highlighted" if gizmo is not None else "no gizmo")
        screenshot("no_highlight")
        steps.clear()
        steps.append(lambda: None)
        return 0.1
    state["probe"] += 1
    _, _, region = view3d()
    position = state["origin"] + state["direction"] * (6 + 3 * state["probe"])
    state["last"] = region.x + position.x, region.y + position.y
    simulate("MOUSEMOVE", "NOTHING", *state["last"])
    steps.insert(1, hover_arrow)
    return 0.15


def watch_preview_edges():
    """Record edges drawn as selected on a Fillet preview: the source's edge numbers mean other edges there."""
    viewport = module("viewport")
    original = viewport.Geometry.draw_details
    state["preview_edges"], state["preview_draws"] = [], 0

    def draw_details(geometry, shown, *args, **kwargs):
        if any(viewport.get_feature_preview(obj) is geometry for obj in bpy.data.objects):
            state["preview_draws"] += 1
            if shown.mode == "EDGE" and (shown.index or shown.edges):
                state["preview_edges"].append(tuple(shown.edges) or (shown.index,))
        return original(geometry, shown, *args, **kwargs)

    viewport.Geometry.draw_details = draw_details
    state["restore_draw"] = lambda: setattr(viewport.Geometry, "draw_details", original)


@step
def drag_arrow():
    watch_preview_edges()
    x, y = state["grab"]
    direction = -state["direction"] if state.get("inward") else state["direction"]
    simulate("LEFTMOUSE", "PRESS", x, y)
    for i in range(1, 9):
        simulate("MOUSEMOVE", "NOTHING", x + direction.x * 6 * i, y + direction.y * 6 * i)
    state["release"] = x + direction.x * 48, y + direction.y * 48
    return 0.6


@step
def release_arrow():
    state["restore_draw"]()
    seen = state["preview_edges"]
    log("PASS" if state["preview_draws"] and not seen else "FAIL",
        "no edge of the dragged Fillet preview is drawn as selected", f"draws={state['preview_draws']} lit={seen[:3]}")
    screenshot("during_arrow_drag")
    simulate("LEFTMOUSE", "RELEASE", *state["release"])
    return 1.0


@step
def reopened():
    open_now = panels()
    if open_now and not settled(getattr(open_now[0].operator, "dialog_preview", None)):
        return "wait"
    screenshot("after_arrow_drag")
    old = state["operator"]
    distance = open_now[0].operator.distance if open_now else None
    ok = (len(open_now) == 1 and open_now[0].operator is old and distance is not None
          and distance > state["start"] + 0.5)
    log("PASS" if ok else "FAIL", f"dragging the arrow grows the panel's {state.get('label', 'fillet')} and keeps its panel",
        f"{state['start']:.3f} -> {distance} panels={len(open_now)}")
    picked = list(bpy.context.window_manager.cad_workbench_selection.edge_indices) or [
        bpy.context.window_manager.cad_workbench_selection.index]
    log("PASS" if state["edge"] in picked else "FAIL", "the edge stays selected", picked)
    window, area, region = view3d()
    simulate("ESC", "PRESS", region.x + 300, region.y + 300)
    simulate("ESC", "RELEASE", region.x + 300, region.y + 300)
    return 0.5


@step
def closed():
    log("PASS" if not panels() else "FAIL", "Esc closes the panel", len(panels()))
    return 0.5 if len(steps) > 1 else None


@step
def chamfer_panel():
    """Same again from a Chamfer panel on this convex edge: dragging against the arrow (into the body, the way
    the chamfer face moves) grows the chamfer."""
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        obj = bpy.data.objects[state["body"]]
        model = module("viewport").geometry(bpy.context, obj)
        edge = state["edge"]
        point, axis = model.edge_position(edge, (model.edges[edge - 1][0] + model.edges[edge - 1][-1]) / 2)
        module("cad_interaction").select_edges(bpy.context, bpy.context.window_manager.cad_workbench_selection,
                                               obj, model, edge, point, axis, False, False)
        result = bpy.ops.cad_workbench.direct_feature('INVOKE_DEFAULT', kind="CHAMFER", distance=4.0)
    log("PASS" if result == {"RUNNING_MODAL"} and len(panels()) == 1 else "FAIL", "Chamfer Edge panel opens",
        (result, len(panels())))
    state["label"] = "chamfer"
    state["inward"] = True
    steps[1:1] = [aim_arrow, hover_arrow, drag_arrow, release_arrow, reopened, closed]
    return 0.5


def runner():
    try:
        delay = steps[0]()
    except Exception as error:
        traceback.print_exc()
        log("FAIL", steps[0].__name__, f"{type(error).__name__}: {error}")
        finish()
        return None
    if delay == "wait":
        return 0.2
    steps.pop(0)
    if delay is None or not steps:
        finish()
        return None
    return delay


bpy.app.timers.register(runner, first_interval=1.0)
