"""Loft between edges of two bodies, with and without a curve between them."""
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


def simulate(kind, value, x, y, shift=False):
    view3d()[0].event_simulate(kind, value, x=int(x), y=int(y), shift=shift)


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
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.cad_workbench.open() == {"FINISHED"}
    return 1.0


@step
def bodies():
    from mathutils import Matrix, Vector
    window, area, region = view3d()
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.cad_workbench.primitive(kind="BOX", length=40, width=40, height=40) == {"FINISHED"}
        big = bpy.context.active_object
        assert bpy.ops.cad_workbench.primitive(kind="BOX", length=20, width=20, height=20) == {"FINISHED"}
        small = bpy.context.active_object
        small.location = (0.08, 0.0, 0.0)
        bpy.context.view_layer.update()
        sketch = {"kind": "BEZIER", "closed": False, "spline_type": "FIT",
                  "points": [[60, 5, 30], [55, 5, 18], [62, 5, 8], [60, 5, 0]]}
        curve = module("curves").create_profile(bpy.context, "CAD Bezier", Matrix(), sketch=sketch)
        state["names"] = big.name, small.name, curve.name
        cad = module("cad_interaction")
        selection = bpy.context.window_manager.cad_workbench_selection
        cad.clear_selection(bpy.context)
        for obj in bpy.context.view_layer.objects:
            obj.select_set(False)
        picks = []
        for obj, x in ((big, 0.02), (small, 0.07)):
            model = module("viewport").geometry(bpy.context, obj)
            def score(i):
                pts = [obj.matrix_world @ p for p in model.edges[i - 1]]
                return sum(abs(p.x - x) + abs(p.y - 0.0) for p in pts) / len(pts) + abs(pts[0].z - pts[-1].z) * -1
            index = min(range(1, len(model.edges) + 1), key=score)
            cad.select_edges(bpy.context, selection, obj, model, index, Vector(model.edges[index - 1][0]),
                             Vector((0, 0, 1)), bool(picks), False)
            picks.append((obj.name, index))
        # Several edges picked on one body (a Loft's side is an edge per segment) still make one section.
        model = module("viewport").geometry(bpy.context, big)
        extra = next(i for i in range(1, len(model.edges) + 1) if i != picks[0][1])
        cad.select_edges(bpy.context, selection, big, model, extra, Vector(model.edges[extra - 1][0]),
                         Vector((0, 0, 1)), True, False)
        found = [(o.name, f) for o, f in module("surfaces").selection(bpy.context, "LOFT")]
        log("PASS" if sum(name == big.name and f < 0 for name, f in found) == 1 else "FAIL",
            "two edges picked on one body make one Loft section", found)
        section = next(f for name, f in found if name == big.name)
        chain = module("surfaces").picked_edges(bpy.context, big, section)
        log("PASS" if sorted(chain) == sorted((picks[0][1], extra)) else "FAIL",
            "the section keeps both picked edges for a Picked Edges chain", chain)
        cad.select_edges(bpy.context, selection, big, model, extra, Vector(model.edges[extra - 1][0]),
                         Vector((0, 0, 1)), True, False)
        curve.select_set(True)
        state["picks"] = picks
        view = area.spaces.active.region_3d
        view.view_location, view.view_distance = (0.04, 0.0, 0.01), 0.25
        sections = module("surfaces").ordered_sections(bpy.context)
        log("INFO", "sections", [(o.name, f) for o, f in sections])
        state["before"] = {o.name for o in bpy.data.objects}
        state["started"] = time.monotonic()
        result = bpy.ops.cad_workbench.loft("INVOKE_DEFAULT")
    log("PASS" if result == {"RUNNING_MODAL"} else "FAIL", "Loft opens on two body edges and a curve", result)
    return 0.5


@step
def preview_shot():
    p = panel()
    preview = getattr(p.operator, "preview", None) if p else None
    if preview is not None and not settled(preview):
        return "wait"
    log("PASS" if preview is not None and not preview.error else "FAIL", "preview between bodies",
        getattr(preview, "error", None))
    screenshot("1_bodies_preview")
    empty_right_click()
    return 1.0


@step
def done_shot():
    made = [o for o in bpy.data.objects if o.name not in state["before"]]
    if not made and time.monotonic() - state["started"] < 30:
        return "wait"
    log("PASS" if made else "FAIL", "Loft between bodies is created", [o.name for o in made])
    state["made"] = [o.name for o in made]
    viewport = module("viewport")
    original = viewport.Geometry.draw_base_edges
    state["coloured"] = set()

    def draw_base_edges(geometry, *args, surface_curve=False, **kwargs):
        if surface_curve:
            state["coloured"].update(obj.name for obj in bpy.data.objects
                                     if obj.type == "EMPTY" and viewport._cache.get(obj.session_uid, (None, None))[1] is geometry)
        return original(geometry, *args, surface_curve=surface_curve, **kwargs)

    viewport.Geometry.draw_base_edges = draw_base_edges
    state["restore_edges"] = lambda: setattr(viewport.Geometry, "draw_base_edges", original)
    view3d()[1].tag_redraw()
    return 0.5


@step
def curve_colour():
    state["restore_edges"]()
    screenshot("2_bodies_done")
    curve = state["names"][2]
    log("PASS" if curve in state["coloured"] else "FAIL",
        "the Loft's source curve is drawn in the surface-curve colour", sorted(state["coloured"]))
    for name in state["made"]:
        bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)
    return 1.0


@step
def network():
    """Two body edges, a curve between them and curves running across: the across curves become guides."""
    from mathutils import Matrix, Vector
    window, area, region = view3d()
    big, small, middle = (bpy.data.objects[name] for name in state["names"])
    mm = module().millimeters_per_unit(bpy.context.scene)
    edge_points = []
    for name, index in state["picks"]:
        obj = bpy.data.objects[name]
        points = [obj.matrix_world @ p for p in module("viewport").geometry(bpy.context, obj).edges[index - 1]]
        edge_points.append(sorted((points[0], points[-1]), key=lambda p: p.z))
    curve_points = [middle.matrix_world @ p for edge in module("viewport").geometry(bpy.context, middle).edges
                    for p in (edge[0], edge[-1])]
    curve_ends = sorted((min(curve_points, key=lambda p: p.z), max(curve_points, key=lambda p: p.z)), key=lambda p: p.z)
    guides = []
    with bpy.context.temp_override(window=window, area=area, region=region):
        for level in (0, 1):
            points = [edge_points[0][level], curve_ends[level], edge_points[1][level]]
            sketch = {"kind": "BEZIER", "closed": False, "spline_type": "FIT",
                      "points": [list(p * mm) for p in points]}
            guides.append(module("curves").create_profile(bpy.context, "CAD Guide", Matrix(), sketch=sketch))
        cad = module("cad_interaction")
        selection = bpy.context.window_manager.cad_workbench_selection
        cad.clear_selection(bpy.context)
        for obj in bpy.context.view_layer.objects:
            obj.select_set(False)
        for count, (name, index) in enumerate(state["picks"]):
            obj = bpy.data.objects[name]
            model = module("viewport").geometry(bpy.context, obj)
            cad.select_edges(bpy.context, selection, obj, model, index, Vector(model.edges[index - 1][0]),
                             Vector((0, 0, 1)), bool(count), False)
        # The second guide is left out: it is Shift-clicked into the open Loft panel below.
        for obj in (middle, guides[0]):
            obj.select_set(True)
        state["guides"] = {guides[0].name}
        state["late_guide"] = guides[1].name
        state["before"] = {o.name for o in bpy.data.objects}
        state["started"] = time.monotonic()
        result = bpy.ops.cad_workbench.loft("INVOKE_DEFAULT")
    p = panel()
    roles = {item.source: item.guide for item in p.operator.sections} if p else {}
    ok = result == {"RUNNING_MODAL"} and all(roles.get(n) for n in state["guides"]) and not roles.get(middle.name)
    log("PASS" if ok else "FAIL", "curves across the sections become guides by themselves", (result, roles))
    rows = labels(p) if p else []
    log("PASS" if "Whole Side" in rows and "Picked Edges" in rows else "FAIL", "Loft panel offers Whole Side / Picked Edges", rows)
    return 0.5


@step
def network_preview():
    p = panel()
    preview = getattr(p.operator, "preview", None) if p else None
    if preview is not None and not settled(preview):
        return "wait"
    log("PASS" if preview is not None and not preview.error else "FAIL", "curve network preview",
        getattr(preview, "error", None))
    screenshot("3_network_preview")
    shift_click_guide()
    return 0.5


def shift_click_guide():
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    window, area, region = view3d()
    guide = bpy.data.objects[state["late_guide"]]
    points = [guide.matrix_world @ p for edge in module("viewport").geometry(bpy.context, guide).edges for p in edge]
    with bpy.context.temp_override(window=window, area=area, region=region):
        pixel = location_3d_to_region_2d(region, region.data, points[len(points) // 4])
    x, y = region.x + pixel.x, region.y + pixel.y
    simulate("MOUSEMOVE", "NOTHING", x, y)
    simulate("LEFTMOUSE", "PRESS", x, y, shift=True)
    simulate("LEFTMOUSE", "RELEASE", x, y, shift=True)


@step
def guide_added():
    p = panel()
    preview = getattr(p.operator, "preview", None) if p else None
    if preview is not None and not settled(preview):
        return "wait"
    roles = {item.source: item.guide for item in p.operator.sections}
    log("PASS" if roles.get(state["late_guide"]) is True and not preview.error and not bpy.data.objects[
        state["late_guide"]].select_get() else "FAIL",
        "Shift-click on a curve adds it to the open Loft as a guide, and the preview follows", (roles, preview.error))
    screenshot("3a_guide_added")
    shift_click_guide()
    return 0.5


@step
def guide_removed():
    p = panel()
    preview = getattr(p.operator, "preview", None) if p else None
    if preview is not None and not settled(preview):
        return "wait"
    roles = {item.source: item.guide for item in p.operator.sections}
    log("PASS" if state["late_guide"] not in roles and not preview.error else "FAIL",
        "a second Shift-click takes the curve out of the Loft again", (roles, preview.error))
    shift_click_guide()
    return 0.5


@step
def guide_back():
    p = panel()
    preview = getattr(p.operator, "preview", None) if p else None
    if preview is not None and not settled(preview):
        return "wait"
    roles = {item.source: item.guide for item in p.operator.sections}
    log("PASS" if roles.get(state["late_guide"]) is True else "FAIL", "and a third adds it back", roles)
    scene = bpy.context.scene
    scene.cad_workbench_color_button = (0.1, 0.45, 0.2, 1.0)
    scene.cad_workbench_color_border = (0.9, 0.5, 0.1, 1.0)
    got = module("cad_ui").ui_color("button")
    log("PASS" if abs(got[1] - 0.45) < 1e-6 else "FAIL", "Settings > Colors change the panel's button colour", got)
    for area in bpy.context.screen.areas:
        area.tag_redraw()
    return 0.5


@step
def colored_shot():
    bpy.context.window_manager.cad_workbench_sidebar_section = "SETTINGS"
    for area in bpy.context.screen.areas:
        area.tag_redraw()
    return 0.5


@step
def settings_shot():
    screenshot("3b_custom_colors")
    # The Loft panel's own buttons take the Button colour: sample a pixel of an unselected button.
    window, area, region = view3d()
    p = panel()
    with bpy.context.temp_override(window=window, area=area, region=region):
        widgets = p.layout(bpy.context)[1]
    button = next(w for w in widgets if w[0] == "ENUM_VALUE" and getattr(*w[1]) != w[2])
    a, b, w, h = button[4]
    image = bpy.data.images.load(str((out / "3b_custom_colors.png").resolve()))
    px, py = int(a + 3 + region.x - area.x), int(b + h / 2 + region.y - area.y)
    width = image.size[0]
    pixel = image.pixels[(py * width + px) * 4:(py * width + px) * 4 + 3]
    log("PASS" if pixel[1] > pixel[0] + 0.1 and pixel[1] > pixel[2] + 0.1 else "FAIL",
        "the Loft panel's buttons use Settings > Colors > Button", [round(v, 2) for v in pixel])
    # Hovering a settings row lights only that row's label, not every label of the operator.
    labels = [w for w in widgets if w[0] == "TEXT" and w[3] in {"Start Edge", "End Edge", "Edges"}]
    from mathutils import Vector
    a, b, w, h = labels[0][4]
    p.mouse = Vector((a + w / 2, b + h / 2))
    lit = [w[3] for w in p.hovered_row(widgets) if w[0] == "TEXT"]
    log("PASS" if lit == [labels[0][3]] else "FAIL", "hovering a row lights only its own label", (lit, len(labels)))
    bpy.context.window_manager.cad_workbench_sidebar_section = "TOOLS"
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        bpy.ops.cad_workbench.reset_ui_colors()
    got = module("cad_ui").ui_color("button")
    log("PASS" if abs(got[1] - 0.20) < 1e-3 else "FAIL", "Reset Colors restores the defaults", got)
    empty_right_click()
    return 1.0


@step
def network_done():
    made = [o for o in bpy.data.objects if o.name not in state["before"]]
    if not made and time.monotonic() - state["started"] < 30:
        return "wait"
    log("PASS" if made else "FAIL", "Loft through the curve network is created", [o.name for o in made])
    screenshot("4_network_done")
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
