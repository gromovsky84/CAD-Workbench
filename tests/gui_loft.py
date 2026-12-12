"""Loft through open curves: preview, accept, rebuild, no crash."""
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
    from mathutils import Matrix
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.cad_workbench.open() == {"FINISHED"}
        curves = module("curves")
        made = []
        # Three open curves side by side, like hand-drawn loft sections.
        for x, bend in ((-60, 20), (0, 35), (60, 10)):
            sketch = {"kind": "BEZIER", "closed": False, "spline_type": "FIT",
                      "points": [[x, -40, 0], [x + bend, 0, 0], [x - 5, 40, 0], [x + 10, 55, 0]]}
            made.append(curves.create_profile(bpy.context, "CAD Bezier", Matrix(), sketch=sketch))
        for obj in bpy.context.view_layer.objects:
            obj.select_set(obj in made)
        bpy.context.view_layer.objects.active = made[0]
        state["sections"] = [obj.name for obj in made]
        view = area.spaces.active.region_3d
        view.view_location, view.view_distance = (0, 0.01, 0), 0.22
        log("INFO", "sections", state["sections"])
    return 1.0


@step
def start_loft():
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        log("INFO", "workspace", bpy.context.workspace.name)
        state["started"] = time.monotonic()
        result = bpy.ops.cad_workbench.loft("INVOKE_DEFAULT")
        log("PASS" if result == {"RUNNING_MODAL"} else "FAIL", "Loft opens on three open curves", result)
    return 0.5


@step
def loft_preview():
    p = panel()
    preview = getattr(p.operator, "preview", None) if p else None
    if preview is not None and not (preview.request is not None and preview.completed == preview.request):
        return "wait"
    log("PASS" if p is not None and preview is not None and not preview.error else "FAIL",
        "Loft preview on open curves", f"{time.monotonic() - state['started']:.1f} s {getattr(preview, 'error', None)!r}")
    rows = labels(p)
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        _, widgets = p.layout(bpy.context)
    kinds = [w[0] for w in widgets]
    ok = "HEADING" in kinds and all(name in rows for name in state["sections"])
    log("PASS" if ok else "FAIL", "Loft panel: Sections heading and one row per curve", rows)
    row = next(w for w in widgets if w[0] == "TEXT" and w[3] == state["sections"][1])
    x, y, w, h = row[4]
    simulate("MOUSEMOVE", "NOTHING", region.x + x + w / 2, region.y + y + h / 2)
    return 0.5


@step
def loft_hover():
    p = panel()
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        _, widgets = p.layout(bpy.context)
    data = p.hovered_data(widgets)
    lit = p.operator.panel_highlight(data) if data is not None else None
    log("PASS" if lit is not None and lit.name == state["sections"][1] else "FAIL",
        "hovering a curve's row highlights that curve", lit.name if lit else None)
    screenshot("1_loft_panel")
    empty_right_click()
    return 1.0


@step
def loft_done():
    surfaces = [o for o in bpy.data.objects if o.name.startswith("CAD Loft")]
    if not surfaces and time.monotonic() - state["started"] < 40:
        return "wait"
    log("PASS" if surfaces else "FAIL", "right-click creates the Loft", [o.name for o in surfaces])
    screenshot("2_loft_done")
    if surfaces:
        state["loft"] = surfaces[0].name
        state["brep"] = surfaces[0]["cad_workbench_brep"]
        window, area, region = view3d()
        with bpy.context.temp_override(window=window, area=area, region=region):
            # Moving a section point (as from History) rebuilds the surface.
            result = bpy.ops.cad_workbench.sketch_point("EXEC_DEFAULT", target=state["sections"][1], index=1,
                                                        action="EDIT", x=40, y=0, z=15)
        rebuilt = bpy.data.objects[state["loft"]]["cad_workbench_brep"] != state["brep"]
        log("PASS" if result == {"FINISHED"} and rebuilt else "FAIL",
            "moving a section point rebuilds the Loft", (result, rebuilt))
        screenshot("3_loft_rebuilt")
    return 0.5


@step
def extend_setup():
    from mathutils import Matrix, Vector
    loft = bpy.data.objects.get(state.get("loft", ""))
    if loft is None:
        return None
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        curves = module("curves")
        made = []
        for x, bend in ((120, 15), (180, 25)):
            sketch = {"kind": "BEZIER", "closed": False, "spline_type": "FIT",
                      "points": [[x, -40, 10], [x + bend, 0, 10], [x - 5, 40, 10], [x + 10, 55, 10]]}
            made.append(curves.create_profile(bpy.context, "CAD Bezier", Matrix(), sketch=sketch))
        state["extend_curves"] = [obj.name for obj in made]
        module("cad_interaction").clear_selection(bpy.context)
        for obj in bpy.context.view_layer.objects:
            obj.select_set(obj in made)
        bpy.context.view_layer.objects.active = made[-1]
        view = area.spaces.active.region_3d
        view.view_location, view.view_distance = (0.06, 0.01, 0), 0.45
        model = module("viewport").geometry(bpy.context, loft)
        edge = max(range(1, len(model.edges) + 1),
                   key=lambda i: min(p.x for p in model.edges[i - 1]) if model.edges[i - 1] else -1e9)
        state["extend_edge"] = edge
        points = model.edges[edge - 1]
        middle = loft.matrix_world @ points[len(points) // 2]
    view.update()
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    pixel = location_3d_to_region_2d(region, view, middle)
    state["edge_pixel"] = (region.x + pixel.x, region.y + pixel.y)
    simulate("MOUSEMOVE", "NOTHING", *state["edge_pixel"])
    return 0.3


@step
def extend_click():
    x, y = state["edge_pixel"]
    window = view3d()[0]
    window.event_simulate("LEFT_SHIFT", "PRESS", x=int(x), y=int(y))
    window.event_simulate("LEFTMOUSE", "PRESS", x=int(x), y=int(y), shift=True)
    window.event_simulate("LEFTMOUSE", "RELEASE", x=int(x), y=int(y), shift=True)
    window.event_simulate("LEFT_SHIFT", "RELEASE", x=int(x), y=int(y))
    return 0.5


@step
def extend_loft():
    loft = bpy.data.objects[state["loft"]]
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        sections = module("surfaces").ordered_sections(bpy.context)
        names = [(obj.name, face) for obj, face in sections]
        log("PASS" if len(sections) == 3 and (loft, -state["extend_edge"]) in sections else "FAIL",
            "two curves plus a shift-clicked Loft edge are three Loft sections",
            (names, state["extend_edge"], sorted(o.name for o in bpy.context.selected_objects)))
        before = {o.name for o in bpy.data.objects}
        state["started"] = time.monotonic()
        result = bpy.ops.cad_workbench.loft("INVOKE_DEFAULT")
        state["before"] = before
    log("PASS" if result == {"RUNNING_MODAL"} else "FAIL", "Loft opens from a Loft edge and two curves", result)
    return 0.5


@step
def extend_preview():
    p = panel()
    preview = getattr(p.operator, "preview", None) if p else None
    if preview is not None and not settled(preview):
        return "wait"
    log("PASS" if preview is not None and not preview.error else "FAIL", "Loft preview from a Loft edge",
        getattr(preview, "error", None))
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        badges = p.badges(bpy.context)
    log("PASS" if len(badges) == 1 and badges[0][1] == "G0" else "FAIL", "a G0 badge sits on the Loft's start edge",
        [b[1] for b in badges])
    if badges:
        x, y, w, h = badges[0][0]
        state["badge"] = (region.x + x + w / 2, region.y + y + h / 2)
        simulate("MOUSEMOVE", "NOTHING", *state["badge"])
        simulate("LEFTMOUSE", "PRESS", *state["badge"])
        simulate("LEFTMOUSE", "RELEASE", *state["badge"])
    return 0.5


@step
def extend_badge():
    p = panel()
    preview = getattr(p.operator, "preview", None) if p else None
    if preview is not None and not settled(preview):
        return "wait"
    modes = (p.operator.start_continuity, p.operator.end_continuity) if p else None
    log("PASS" if modes and "G1" in modes and not preview.error else "FAIL",
        "clicking the badge switches that edge to G1 and the preview follows", (modes, preview.error))
    screenshot("4_extend_preview")
    # A sideways drag on the G1 badge sets that edge's tension (and does not switch the mode again).
    x, y = state["badge"]
    state["tension_before"] = p.operator.start_tension
    simulate("LEFTMOUSE", "PRESS", x, y)
    for step in range(1, 7):
        simulate("MOUSEMOVE", "NOTHING", x + 10 * step, y)
    simulate("LEFTMOUSE", "RELEASE", x + 60, y)
    return 0.5


@step
def extend_tension():
    p = panel()
    preview = getattr(p.operator, "preview", None) if p else None
    if preview is not None and not settled(preview):
        return "wait"
    tension = p.operator.start_tension
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        text = p.badges(bpy.context)[0][6]
    log("PASS" if p.operator.start_continuity == "G1" and tension > state["tension_before"] + .3
        and not preview.error and f"{tension:.2f}" in text else "FAIL",
        "dragging the G1 badge sideways raises its tension, shown on the badge, and the preview follows",
        (p.operator.start_continuity, round(tension, 3), text, preview.error))
    log("PASS" if any("Tension" in row for row in labels(p)) else "FAIL", "the Loft panel shows Start Tension",
        labels(p))
    state["tension"] = tension
    screenshot("4b_extend_tension")
    empty_right_click()
    return 1.0


@step
def extend_done():
    made = [o for o in bpy.data.objects if o.name not in state["before"] and o.name.startswith("CAD Loft")]
    if not made and time.monotonic() - state["started"] < 40:
        return "wait"
    log("PASS" if made else "FAIL", "the second Loft continues from the first one's edge", [o.name for o in made])
    if made:
        stored = json.loads(made[0][module("surfaces").SURFACE_FEATURE]).get("tension")
        log("PASS" if stored and abs(stored[0] - state["tension"]) < 1e-3 else "FAIL",
            "the Loft keeps its tension in History", stored)
    screenshot("5_extend_done")
    state["loft2"] = made[0].name if made else None
    return 0.5


@step
def sketch_setup():
    from mathutils import Matrix
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    loft = bpy.data.objects.get(state.get("loft2") or "")
    if loft is None:
        return None
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        curves = module("curves")
        made = []
        for x, bend in ((240, 10), (300, 20)):
            sketch = {"kind": "BEZIER", "closed": False, "spline_type": "FIT",
                      "points": [[x, -40, 0], [x + bend, 0, 0], [x - 5, 40, 0], [x + 10, 55, 0]]}
            made.append(curves.create_profile(bpy.context, "CAD Bezier", Matrix(), sketch=sketch))
        module("cad_interaction").clear_selection(bpy.context)
        for obj in bpy.context.view_layer.objects:
            obj.select_set(obj in made)
        bpy.context.view_layer.objects.active = made[0]
        state["sketch_curves"] = [obj.name for obj in made]
        assert bpy.ops.cad_workbench.edit_sketch() == {"FINISHED"}
        for obj in made:
            obj.select_set(True)
        view = area.spaces.active.region_3d
        view.view_location, view.view_distance = (0.18, 0.01, 0), 0.5
        model = module("viewport").geometry(bpy.context, loft)
        # The Loft's far side is split into several edges (a face per section segment); click the longest piece.
        far = max(min(p.x for p in e) for e in model.edges if e)
        side = [i for i, e in enumerate(model.edges, 1) if e and min(p.x for p in e) > far - 0.035]
        edge = max(side, key=lambda i: (model.edges[i - 1][0] - model.edges[i - 1][-1]).length)
        state["sketch_edge"] = edge
        ends = [p for i in side for p in model.edges[i - 1]]
        state["side_ends"] = [loft.matrix_world @ min(ends, key=lambda p: p.y), loft.matrix_world @ max(ends, key=lambda p: p.y)]
        points = model.edges[edge - 1]
        middle = loft.matrix_world @ points[len(points) // 2]
        state["in_sketch"] = module("sketch_editor").session(bpy.context) is not None
    view.update()
    pixel = location_3d_to_region_2d(region, view, middle)
    state["edge_pixel"] = (region.x + pixel.x, region.y + pixel.y)
    simulate("MOUSEMOVE", "NOTHING", *state["edge_pixel"])
    return 0.3


@step
def sketch_click():
    x, y = state["edge_pixel"]
    window = view3d()[0]
    window.event_simulate("LEFT_SHIFT", "PRESS", x=int(x), y=int(y))
    window.event_simulate("LEFTMOUSE", "PRESS", x=int(x), y=int(y), shift=True)
    window.event_simulate("LEFTMOUSE", "RELEASE", x=int(x), y=int(y), shift=True)
    window.event_simulate("LEFT_SHIFT", "RELEASE", x=int(x), y=int(y))
    return 0.5


@step
def sketch_loft():
    loft = bpy.data.objects[state["loft2"]]
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        sections = module("surfaces").ordered_sections(bpy.context)
        names = [(obj.name, face) for obj, face in sections]
        log("PASS" if state["in_sketch"] and len(sections) == 3 and (loft, -state["sketch_edge"]) in sections
            else "FAIL", "in a sketch: shift-click a Loft edge keeps the sketch curves selected",
            (state["in_sketch"], names, state["sketch_edge"], state["edge_pixel"],
             bpy.context.window_manager.cad_workbench_selection.kind))
        commands = module("cad_ui").CADWORKBENCH_MT_curves.commands(bpy.context)
        entry = next((c for c in commands if c and c.operator == "cad_workbench.loft"), None)
        log("PASS" if entry is not None and entry.enabled else "FAIL", "the sketch's Curves menu offers Loft",
            getattr(entry, "enabled", None))
        state["before"] = {o.name for o in bpy.data.objects}
        state["started"] = time.monotonic()
        result = bpy.ops.cad_workbench.loft("INVOKE_DEFAULT")
        ended = module("sketch_editor").session(bpy.context) is None
    log("PASS" if result == {"RUNNING_MODAL"} and ended else "FAIL",
        "Loft from a sketch finishes the sketch and opens", (result, ended))
    return 0.5


@step
def sketch_preview():
    p = panel()
    preview = getattr(p.operator, "preview", None) if p else None
    if preview is not None and not settled(preview):
        return "wait"
    log("PASS" if preview is not None and not preview.error else "FAIL", "Loft preview from a sketch",
        getattr(preview, "error", None))
    screenshot("6_sketch_preview")
    empty_right_click()
    return 1.0


@step
def sketch_done():
    made = [o for o in bpy.data.objects if o.name not in state["before"] and o.name.startswith("CAD Loft")]
    if not made and time.monotonic() - state["started"] < 40:
        return "wait"
    log("PASS" if made else "FAIL", "the Loft from a sketch is created", [o.name for o in made])
    if made:
        window, area, region = view3d()
        with bpy.context.temp_override(window=window, area=area, region=region):
            model = module("viewport").geometry(bpy.context, made[0])
        corners = [made[0].matrix_world @ p for e in model.edges if e for p in (e[0], e[-1])]
        gaps = [min((corner - end).length for corner in corners) * 1000 for end in state["side_ends"]]
        log("PASS" if max(gaps) < 1.0 else "FAIL",
            "one picked edge lofts from the whole side of the sheet (all its edges)", [round(g, 3) for g in gaps])
        before = made[0]["cad_workbench_brep"]
        for mode in ("G1", "G2"):
            with bpy.context.temp_override(window=window, area=area, region=region):
                try:
                    result = bpy.ops.cad_workbench.loft("EXEC_DEFAULT", target=made[0].name, start_continuity=mode,
                                                        end_continuity="G0")
                except RuntimeError as error:
                    # The sheet's own faces meet with G1 only, so G2 along its whole side may be impossible.
                    result = str(error)
                    ok = mode == "G2" and "Use G1" in result
                    log("PASS" if ok else "FAIL", "G2 that cannot be met explains itself", result)
                    continue
            config = json.loads(made[0]["cad_workbench_surface_feature"]) if "cad_workbench_surface_feature" in made[0] else {}
            log("PASS" if result == {"FINISHED"} and made[0]["cad_workbench_brep"] != before else "FAIL",
                f"the new Loft meets the sheet's whole side with {mode}", (result, config.get("continuity")))
            screenshot(f"8_{mode}")
    screenshot("7_sketch_done")
    window, area, region = view3d()
    view = area.spaces.active.region_3d
    view.view_location, view.view_distance = (0, 0.01, 0), 0.22
    return 0.5


@step
def loft_hole():
    from mathutils import Matrix
    loft = bpy.data.objects.get(state.get("loft", ""))
    if loft is None:
        return None
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        circle = module("curves").create_profile(bpy.context, "Hole", Matrix.Translation((0, 0.008, 0.03)), radius=12)
        for obj in bpy.context.view_layer.objects:
            obj.select_set(obj in (loft, circle))
        bpy.context.view_layer.objects.active = loft
        result = bpy.ops.cad_workbench.cut_by_curve("EXEC_DEFAULT", mode="CUT")
    made = [o for o in bpy.data.objects if o.parent == loft and o.get("cad_workbench_curve_cut")]
    log("PASS" if result == {"FINISHED"} and len(made) == 1 and made[0].get("cad_workbench_surface") else "FAIL",
        "a closed curve cuts a hole in the Loft surface", (result, [o.name for o in made]))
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
