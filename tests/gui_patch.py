"""Patch: Shift-click guide curves into the panel, Quad Sided between two open curves, rebuild from History."""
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



def make_curve(points, name="CAD Curve", kind="POLY"):
    from mathutils import Matrix
    sketch = {"kind": kind, "closed": False, "points": [list(p) for p in points]}
    if kind == "BEZIER":
        sketch["spline_type"] = "FIT"
    return module("curves").create_profile(bpy.context, name, Matrix(), sketch=sketch)


def select(objects):
    module("cad_interaction").clear_selection(bpy.context)
    for obj in bpy.context.view_layer.objects:
        obj.select_set(obj in objects)
    bpy.context.view_layer.objects.active = objects[0]


def shift_click(x, y):
    window = view3d()[0]
    window.event_simulate("MOUSEMOVE", "NOTHING", x=int(x), y=int(y))
    window.event_simulate("LEFT_SHIFT", "PRESS", x=int(x), y=int(y))
    window.event_simulate("LEFTMOUSE", "PRESS", x=int(x), y=int(y), shift=True)
    window.event_simulate("LEFTMOUSE", "RELEASE", x=int(x), y=int(y), shift=True)
    window.event_simulate("LEFT_SHIFT", "RELEASE", x=int(x), y=int(y))


@step
def setup():
    from mathutils import Quaternion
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
def make_curves():
    from mathutils import Quaternion
    # Opening the CAD workspace changes the screen, so the 3D view is looked up again here.
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        corners = [(-50, -50, 0), (50, -50, 0), (50, 50, 0), (-50, 50, 0)]
        square = [make_curve((corners[i], corners[(i + 1) % 4]), "Side") for i in range(4)]
        guide = make_curve([(-50, 0, 0), (0, 0, 30), (50, 0, 0)], "Guide", "BEZIER")
        state["square"], state["guide"] = [o.name for o in square], guide.name
        select(square)
        u = module().millimeters_per_unit(bpy.context.scene)
        state["u"] = u
        view = area.spaces.active.region_3d
        view.view_perspective = "ORTHO"
        view.view_rotation = Quaternion((0.85, 0.35, 0.15, 0.36))
        view.view_location, view.view_distance = (0, 0, 20 / u), 260 / u
    return 1.0


@step
def open_patch():
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        state["started"] = time.monotonic()
        result = bpy.ops.cad_workbench.patch("INVOKE_DEFAULT")
    log("PASS" if result == {"RUNNING_MODAL"} else "FAIL", "Patch opens on four curves", result)
    return 0.5


@step
def plain_preview():
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    p = panel()
    preview = getattr(p.operator, "preview", None) if p else None
    if preview is not None and not settled(preview):
        return "wait"
    rows = labels(p)
    log("PASS" if preview is not None and not preview.error and not any("Guide Curves" in r for r in rows)
        else "FAIL", "Patch preview, no Guide Curves list yet", (getattr(preview, "error", None), rows))
    state["plain"] = preview.request
    screenshot("1_patch_plain")
    window, area, region = view3d()
    pixel = location_3d_to_region_2d(region, area.spaces.active.region_3d, (0, 0, 30 / state["u"]))
    state["guide_pixel"] = (region.x + pixel.x, region.y + pixel.y)
    shift_click(*state["guide_pixel"])
    return 0.5


@step
def guide_preview():
    p = panel()
    preview = getattr(p.operator, "preview", None) if p else None
    if preview is not None and not settled(preview):
        return "wait"
    guides = [g.source for g in p.operator.guides]
    rows = labels(p)
    log("PASS" if guides == [state["guide"]] and preview.request.get("guides") and not preview.error else "FAIL",
        "Shift-click on a curve adds it as a guide and the preview follows",
        (guides, preview.error, [r for r in rows if "Guide" in r]))
    screenshot("2_patch_guide")
    # A second Shift-click takes the guide out again, a third puts it back.
    shift_click(*state["guide_pixel"])
    return 0.5


@step
def guide_removed():
    p = panel()
    preview = getattr(p.operator, "preview", None) if p else None
    if preview is not None and not settled(preview):
        return "wait"
    log("PASS" if not p.operator.guides and not preview.request.get("guides") else "FAIL",
        "a second Shift-click takes the guide out", [g.source for g in p.operator.guides])
    shift_click(*state["guide_pixel"])
    return 0.5


@step
def guide_use_off():
    p = panel()
    preview = getattr(p.operator, "preview", None) if p else None
    if preview is not None and not settled(preview):
        return "wait"
    x, y = widget(p, "BOOL", "Use")
    simulate("MOUSEMOVE", "NOTHING", x, y)
    simulate("LEFTMOUSE", "PRESS", x, y)
    simulate("LEFTMOUSE", "RELEASE", x, y)
    return 0.5


@step
def guide_use_back():
    p = panel()
    preview = getattr(p.operator, "preview", None) if p else None
    if preview is not None and not settled(preview):
        return "wait"
    log("PASS" if p.operator.guides and not p.operator.guides[0].use and not preview.request.get("guides")
        else "FAIL", "unticking Use in the guide's row leaves it out of the preview",
        [(g.source, g.use) for g in p.operator.guides])
    p.operator.guides[0].use = True
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        p.operator.check(bpy.context)
    return 0.5


@step
def accept_guide():
    p = panel()
    preview = getattr(p.operator, "preview", None) if p else None
    if preview is not None and not settled(preview):
        return "wait"
    state["before"] = {o.name for o in bpy.data.objects}
    state["started"] = time.monotonic()
    empty_right_click()
    return 1.0


@step
def guide_done():
    made = [o for o in bpy.data.objects if o.name not in state["before"] and o.name.startswith("CAD Patch")]
    if not made and time.monotonic() - state["started"] < 40:
        return "wait"
    log("PASS" if made else "FAIL", "right-click creates the Patch with its guide", [o.name for o in made])
    if not made:
        return 0.5
    patch = made[0]
    config = json.loads(patch[module("surfaces").SURFACE_FEATURE])
    sources = [o.name for o in module("sketch_ops").region_sources(patch)]
    log("PASS" if config.get("guide_count") == 1 and sources[-1] == state["guide"] else "FAIL",
        "History keeps the guide curve", (config.get("guide_count"), sources))
    top = max((patch.matrix_world @ v).z for v in module("viewport").geometry(bpy.context, patch).points) \
        if module("viewport").geometry(bpy.context, patch) and module("viewport").geometry(bpy.context, patch).points else None
    screenshot("3_patch_done")
    before = patch["cad_workbench_brep"]
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        # Raising the guide's middle point (as from History) rebuilds the Patch.
        result = bpy.ops.cad_workbench.sketch_point("EXEC_DEFAULT", target=state["guide"], index=1,
                                                    action="EDIT", x=0, y=0, z=45)
    rebuilt = patch["cad_workbench_brep"] != before
    log("PASS" if result == {"FINISHED"} and rebuilt else "FAIL", "moving a guide point rebuilds the Patch",
        (result, rebuilt, top))
    screenshot("4_patch_rebuilt")
    return 0.5


@step
def quad_setup():
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        first = make_curve([(-50, -50, 60), (50, -50, 60)], "Low")
        second = make_curve([(-50, 50, 90), (0, 60, 100), (50, 50, 90)], "High", "BEZIER")
        select([first, second])
        state["before"] = {o.name for o in bpy.data.objects}
        state["started"] = time.monotonic()
        result = bpy.ops.cad_workbench.patch("INVOKE_DEFAULT")
    log("PASS" if result == {"RUNNING_MODAL"} else "FAIL", "Patch opens on two open curves facing each other", result)
    return 0.5


@step
def quad_preview():
    p = panel()
    preview = getattr(p.operator, "preview", None) if p else None
    if preview is not None and not settled(preview):
        return "wait"
    rows = labels(p)
    log("PASS" if getattr(p.operator, "quad", "") == "SIDES" and any("free sides" in r for r in rows)
        and any("Adjacent" in r for r in rows) and not preview.error else "FAIL",
        "two open curves make a Quad Sided Patch with a Boundary choice", (preview.error, rows))
    screenshot("5_quad_preview")
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        p.operator.sides = "NORMAL"
        p.operator.check(bpy.context)
    return 0.5


@step
def quad_normal():
    p = panel()
    preview = getattr(p.operator, "preview", None) if p else None
    if preview is not None and not settled(preview):
        return "wait"
    log("PASS" if preview.request.get("sides") == "NORMAL" and not preview.error else "FAIL",
        "Boundary Normal rebuilds the preview", (preview.request.get("sides"), preview.error))
    empty_right_click()
    return 1.0


@step
def quad_done():
    made = [o for o in bpy.data.objects if o.name not in state["before"] and o.name.startswith("CAD Patch")]
    if not made and time.monotonic() - state["started"] < 40:
        return "wait"
    config = json.loads(made[0][module("surfaces").SURFACE_FEATURE]) if made else {}
    log("PASS" if made and config.get("sides") == "NORMAL" else "FAIL", "the Quad Sided Patch is created",
        ([o.name for o in made], config.get("sides")))
    screenshot("6_quad_done")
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
