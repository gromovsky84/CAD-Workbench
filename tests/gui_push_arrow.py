"""Push Face settings panel open: the arrow sits on the pushed face (not at the face's old place inside the
body), dragging it keeps the same panel on screen the whole time, and the release hands the new size back to it."""
import gc
import sys
import traceback
from importlib import import_module
from pathlib import Path

import bpy
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Vector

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
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.cad_workbench.primitive(kind="BOX", length=40, width=40, height=40) == {"FINISHED"}
        obj = bpy.context.active_object
        model = module("viewport").geometry(bpy.context, obj)
        view = area.spaces.active.region_3d
        eye = view.view_rotation @ Vector((0, 0, 1))
        face = max(set(model.faces), key=lambda index: model.face_normal(index).dot(eye))
        normal = model.face_normal(face)
        module("cad_interaction").select_face(bpy.context, bpy.context.window_manager.cad_workbench_selection,
                                              obj, face, model.region_anchor(face), normal, False)
        state["normal"] = normal
        low = [min(vertex[i] for vertex in model.vertices) for i in range(3)]
        high = [max(vertex[i] for vertex in model.vertices) for i in range(3)]
        view.view_location = [(lo + hi) / 2 for lo, hi in zip(low, high)]
        view.view_distance = 5 * max(hi - lo for lo, hi in zip(low, high))
        feature = module("direct_features").selected_feature(bpy.context)
        result = bpy.ops.cad_workbench.direct_feature('INVOKE_DEFAULT', kind="PUSH_FACE", distance=10.0)
    log("PASS" if feature == "PUSH_FACE" and result == {"RUNNING_MODAL"} and len(panels()) == 1 else "FAIL",
        "Push Face panel opens", (feature, result, len(panels())))
    return 0.5


def arrow_offset():
    """How far (mm, along the face normal) the arrow sits from the face before the push."""
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        features = module("direct_features")
        moved, _ = features.handle_pose(bpy.context, "PUSH_FACE")
        still, _ = features.handle_pose(bpy.context, "PUSH_FACE", follow=False)
        scale = module().millimeters_per_unit(bpy.context.scene)
    obj = bpy.context.active_object
    normal = (obj.matrix_world.to_3x3() @ state["normal"]).normalized()
    return (moved - still).dot(normal) * scale


@step
def aim_arrow():
    p = panels()[0]
    if not settled(getattr(p.operator, "dialog_preview", None)):
        return "wait"
    state["panel"], state["operator"] = p, p.operator
    state["start"] = p.operator.distance
    offset = arrow_offset()
    log("PASS" if abs(offset - state["start"]) < 0.01 else "FAIL", "the arrow sits on the pushed face",
        f"offset={offset:.3f} distance={state['start']:.3f}")
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        point, axis = module("direct_features").handle_pose(bpy.context, "PUSH_FACE")
        scale = module().millimeters_per_unit(bpy.context.scene)
        start = location_3d_to_region_2d(region, region.data, point)
        end = location_3d_to_region_2d(region, region.data, point + axis.normalized() * (1 / scale))
    state["origin"] = start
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
        log("PASS", "the push arrow highlights under the pointer while the panel is open", state["probe"])
        return 0.1
    if state["probe"] >= 40:
        log("FAIL", "the push arrow highlights under the pointer while the panel is open",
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


@step
def drag_arrow():
    x, y = state["grab"]
    direction = state["direction"]
    simulate("LEFTMOUSE", "PRESS", x, y)
    for i in range(1, 9):
        simulate("MOUSEMOVE", "NOTHING", x + direction.x * 6 * i, y + direction.y * 6 * i)
    state["release"] = x + direction.x * 48, y + direction.y * 48
    return 0.6


@step
def during_drag():
    open_now = panels()
    log("PASS" if open_now == [state["panel"]] else "FAIL", "the panel stays on screen during the drag",
        len(open_now))
    offset = arrow_offset()
    log("PASS" if offset > state["start"] + 0.5 else "FAIL", "the arrow follows the dragged face",
        f"{offset:.3f}")
    screenshot("during_arrow_drag")
    simulate("LEFTMOUSE", "RELEASE", *state["release"])
    return 1.0


@step
def released():
    open_now = panels()
    if open_now and not settled(getattr(open_now[0].operator, "dialog_preview", None)):
        return "wait"
    screenshot("after_arrow_drag")
    distance = open_now[0].operator.distance if open_now else None
    ok = (open_now == [state["panel"]] and open_now[0].operator is state["operator"]
          and distance is not None and distance > state["start"] + 0.5)
    log("PASS" if ok else "FAIL", "the release hands the dragged size to the same panel",
        f"{state['start']:.3f} -> {distance} panels={len(open_now)}")
    offset = arrow_offset()
    log("PASS" if distance is not None and abs(offset - distance) < 0.01 else "FAIL",
        "the arrow stays on the pushed face after the drag", f"offset={offset:.3f}")
    window, area, region = view3d()
    simulate("RIGHTMOUSE", "PRESS", region.x + 300, region.y + 300)
    simulate("RIGHTMOUSE", "RELEASE", region.x + 300, region.y + 300)
    return 1.0


@step
def applied():
    obj = bpy.context.active_object
    features = module("direct_features")
    ok = not panels() and obj is not None and features.FEATURE_KEY in obj
    log("PASS" if ok else "FAIL", "right-click applies the pushed face",
        (len(panels()), obj.name if obj else None))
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
        return 0.2
    steps.pop(0)
    if delay is None or not steps:
        finish()
        return None
    return delay


bpy.app.timers.register(runner, first_interval=1.0)
