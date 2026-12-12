"""Operator settings in the viewport panel: OK, Enter and right-click on empty space accept.

Run through tests/run_tests.py --gui (temporary profile):
  blender --factory-startup --enable-event-simulate --python tests/gui_dialogs.py -- <zip> <outdir>
"""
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


def settled(ctrl):
    preview = ctrl.operator.preview
    return preview.request is not None and preview.completed == preview.request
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
        assert bpy.ops.cad_workbench.primitive(kind="BOX", length=20, width=20, height=10) == {"FINISHED"}
        assert bpy.ops.cad_workbench.chamfer(edge=1, distance=1.0) == {"FINISHED"}
        state["chamfer"] = bpy.context.active_object.name
    return 1.0


@step
def chamfer_panel():
    window, area, region = view3d()
    view = area.spaces.active.region_3d
    view.view_location, view.view_distance = (0.01, 0.01, 0.005), 0.09
    with bpy.context.temp_override(window=window, area=area, region=region):
        result = bpy.ops.cad_workbench.chamfer('INVOKE_DEFAULT', target=state["chamfer"])
    p = panel()
    log("PASS" if result == {"RUNNING_MODAL"} and p is not None else "FAIL", "Chamfer opens as a viewport panel",
        f"{result} rows={labels(p) if p else None}")
    return 0.3


@step
def chamfer_drag():
    p = panel()
    if not settled(getattr(p.operator, "preview", None)):
        return "wait"
    state["before"] = p.operator.distance
    x, y = widget(p, "NUMBER", "Distance")
    simulate("MOUSEMOVE", "NOTHING", x, y)
    simulate("LEFTMOUSE", "PRESS", x, y)
    for i in range(1, 9):
        simulate("MOUSEMOVE", "NOTHING", x + 5 * i * p.scale, y)
    simulate("LEFTMOUSE", "RELEASE", x + 40 * p.scale, y)
    return 0.5


@step
def chamfer_dragged():
    p = panel()
    if not settled(getattr(p.operator, "preview", None)):
        return "wait"
    d = p.operator.distance
    log("PASS" if d > state["before"] + 0.5 else "FAIL", "drag the Distance field", f"{state['before']:.3g} -> {d:.3g}")
    screenshot("1_chamfer_panel")
    state["distance"] = d
    empty_right_click()
    return 1.0


@step
def chamfer_applied():
    chamfer = bpy.data.objects[state["chamfer"]]
    stored = module("chamfers").settings_for(chamfer)["distance"]
    ok = panel() is None and abs(stored - state["distance"]) < 1e-4
    log("PASS" if ok else "FAIL", "right-click on empty space applies Chamfer", f"stored {stored:.4g}")
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        bpy.context.view_layer.objects.active = chamfer
        assert bpy.ops.cad_workbench.direct_feature(kind="FILLET", element=3, distance=1.5) == {"FINISHED"}
        state["fillet"] = bpy.context.active_object.name
        result = bpy.ops.cad_workbench.direct_feature('INVOKE_DEFAULT', kind="FILLET", target=state["fillet"])
    p = panel()
    log("PASS" if p is not None else "FAIL", "Fillet opens as a viewport panel", f"{result} rows={labels(p) if p else None}")
    return 0.3


@step
def fillet_ok():
    p = panel()
    if not settled(getattr(p.operator, "dialog_preview", None)):
        return "wait"
    screenshot("2_fillet_panel")
    x, y = widget(p, "CONFIRM")
    simulate("MOUSEMOVE", "NOTHING", x, y)
    simulate("LEFTMOUSE", "PRESS", x, y)
    simulate("LEFTMOUSE", "RELEASE", x, y)
    return 1.0


@step
def fillet_applied():
    log("PASS" if panel() is None else "FAIL", "OK button still applies Fillet")
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        result = bpy.ops.cad_workbench.direct_feature('INVOKE_DEFAULT', kind="FILLET", target=state["fillet"])
    simulate("ESC", "PRESS", region.x + 300, region.y + 300)
    simulate("ESC", "RELEASE", region.x + 300, region.y + 300)
    return 1.0


@step
def fillet_escape():
    log("PASS" if panel() is None else "FAIL", "Esc cancels the panel")
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.cad_workbench.primitive(kind="BOX", length=20, width=20, height=10) == {"FINISHED"}
        box = bpy.context.active_object
        select = bpy.context.window_manager.cad_workbench_selection
        select.body, select.kind, select.index, select.face_set = box, "FACE", 6, ""
        assert bpy.ops.cad_workbench.remove_face() == {"FINISHED"}, "remove face"
        opened = bpy.context.active_object
        loop = sorted(next(iter(module("viewport").geometry(bpy.context, opened).boundary_loops.values())))
        module("cad_interaction").clear_selection(bpy.context)
        opened.select_set(True)
        bpy.context.view_layer.objects.active = opened
        select.body, select.kind, select.index, select.edge_set = opened, "EDGE", loop[0], json.dumps(loop)
        result = bpy.ops.cad_workbench.patch('INVOKE_DEFAULT')
    p = panel()
    rows = labels(p) if p else []
    ok = result == {"RUNNING_MODAL"} and any("Join" in r for r in rows) and any("G1" in r for r in rows)
    log("PASS" if ok else "FAIL", "Patch panel shows Join and G0/G1/G2", f"{result} rows={rows}")
    return 0.5


@step
def patch_accept():
    p = panel()
    if p is None or not settled(getattr(p.operator, "preview", None)):
        return "wait" if p is not None else None
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        badges = p.badges(bpy.context)
        if badges:
            p.cycle_badge(bpy.context, 0)
            after = p.badges(bpy.context)[0][1]
    log("PASS" if badges and badges[0][1] == "G0" and after == "G1" else "FAIL",
        "Patch edge badges show only G0/G1/G2 (Auto shown as its value); a click switches one",
        ([b[1] for b in badges], after if badges else None))
    if badges:
        with bpy.context.temp_override(window=window, area=area, region=region):
            p.cycle_badge(bpy.context, 0, backwards=True)
            p.operator.boundary[0].continuity = "DEFAULT"   # back to Auto, as the panel row does
    screenshot("3_patch_panel")
    scene = bpy.context.scene
    scene.cad_workbench_panel_opacity, scene.cad_workbench_panel_scale = .55, 1.3
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        width = p.layout(bpy.context)[0][2]
        area.tag_redraw()
    log("PASS" if width > 300 * 1.25 else "FAIL", "Panel Scale enlarges the viewport panel", f"width {width:.0f}")
    state["restore"] = True
    return 0.3


@step
def scaled_shot():
    p = panel()
    screenshot("4_patch_scaled_transparent")
    scene = bpy.context.scene
    scene.cad_workbench_panel_opacity, scene.cad_workbench_panel_scale = .8, 1.0
    x, y = widget(p, "ENUM_VALUE", "G1")
    simulate("MOUSEMOVE", "NOTHING", x, y)
    simulate("LEFTMOUSE", "PRESS", x, y)
    simulate("LEFTMOUSE", "RELEASE", x, y)
    return 0.3


@step
def patch_g1():
    p = panel()
    if not settled(getattr(p.operator, "preview", None)):
        return "wait"
    ok = p.operator.continuity == "G1" and not p.operator.preview.error
    log("PASS" if ok else "FAIL", "Patch G1 picked in the panel", f"{p.operator.continuity} {p.operator.preview.error!r}")
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        badges = p.badges(bpy.context)
    log("PASS" if badges and all(b[6] == "G1  1.00" for b in badges) else "FAIL",
        "G1 Patch badges show the edge tension", [b[6] for b in badges])
    if badges:
        x, y, w, h = badges[0][0]
        x, y = region.x + x + w / 2, region.y + y + h / 2
        simulate("MOUSEMOVE", "NOTHING", x, y)
        simulate("LEFTMOUSE", "PRESS", x, y)
        for step in range(1, 7):
            simulate("MOUSEMOVE", "NOTHING", x + 10 * step, y)
        simulate("LEFTMOUSE", "RELEASE", x + 60, y)
    return 0.5


@step
def patch_tension():
    p = panel()
    if not settled(getattr(p.operator, "preview", None)):
        return "wait"
    edges = [round(item.tension, 3) for item in p.operator.boundary]
    ok = (edges[0] > 1.3 and all(t == 1.0 for t in edges[1:]) and p.operator.boundary[0].continuity == "DEFAULT"
          and not p.operator.preview.error)
    log("PASS" if ok else "FAIL", "dragging a Patch badge sets only that edge's tension, the mode stays",
        (edges, p.operator.preview.error))
    rows = labels(p)
    log("PASS" if any("Tension" in r for r in rows) else "FAIL", "the Patch panel shows Tension", rows)
    screenshot("5_patch_tension")
    p.operator.tension = 1.5   # the overall field, as the panel sets it
    log("PASS" if all(abs(item.tension - 1.5) < 1e-6 for item in p.operator.boundary) else "FAIL",
        "the overall Tension sets every edge", [round(item.tension, 3) for item in p.operator.boundary])
    p.changed(bpy.context)
    return 0.5


@step
def patch_tension_preview():
    p = panel()
    if not settled(getattr(p.operator, "preview", None)):
        return "wait"
    log("PASS" if not p.operator.preview.error else "FAIL", "the Patch preview follows the tension",
        p.operator.preview.error)
    empty_right_click()
    return 1.0


@step
def patch_applied():
    obj = bpy.context.active_object
    log("PASS" if panel() is None and obj and obj.name.startswith("CAD Patch") else "FAIL",
        "right-click applies Patch", obj.name if obj else None)
    return 0.5


def open_box_settings():
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.cad_workbench.primitive(kind="BOX", length=20, width=20, height=10) == {"FINISHED"}
        state["box"] = bpy.context.active_object.name
    module().open_primitive_settings(window, area, state["box"])   # what finishing a drawn primitive calls


@step
def primitive_panel_opens():
    open_box_settings()
    return 0.5


@step
def primitive_live_edit():
    p = panel()
    rows = labels(p) if p else []
    ok = p is not None and any("Length" in r for r in rows) and any("Position" in r for r in rows)
    log("PASS" if ok else "FAIL", "a primitive opens its settings in the viewport panel", rows)
    if p:
        window, area, region = view3d()
        with bpy.context.temp_override(window=window, area=area, region=region):
            p.set_value(bpy.context, p.operator, "length", 50)
        dims = tuple(bpy.data.objects[state["box"]][module().DIMENSIONS_KEY])
        log("PASS" if dims[0] == 50 else "FAIL", "the primitive follows the panel at once", dims)
        screenshot("5_box_settings")
        _, _, region = view3d()
        simulate("ESC", "PRESS", region.x + 50, region.y + 50)
        simulate("ESC", "RELEASE", region.x + 50, region.y + 50)
    return 0.5


@step
def primitive_cancel_restores():
    dims = tuple(bpy.data.objects[state["box"]][module().DIMENSIONS_KEY])
    log("PASS" if panel() is None and dims[0] == 20 else "FAIL", "Esc restores the primitive", dims)
    open_box_settings()
    return 0.5


@step
def primitive_accept():
    p = panel()
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        p.set_value(bpy.context, p.operator, "height", 35)
    empty_right_click()
    return 0.5


@step
def primitive_applied():
    dims = tuple(bpy.data.objects[state["box"]][module().DIMENSIONS_KEY])
    log("PASS" if panel() is None and dims[2] == 35 else "FAIL", "right-click keeps the edited primitive", dims)
    open_box_settings()
    state["first_box"] = state["box"]
    return 0.5


def open_panels():
    return list(module("viewport_dialog")._open_panels)


@step
def primitive_second_panel():
    # A second primitive drawn before OK on the first: its panel opens beside, not over, the first one.
    open_box_settings()
    return 0.5


@step
def primitive_panels_side_by_side():
    panels = open_panels()
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        boxes = [p.layout(bpy.context)[0] for p in panels]
    ok = len(boxes) == 2 and boxes[1][0] >= boxes[0][0] + boxes[0][2]
    log("PASS" if ok else "FAIL", "a second settings panel opens beside the first", boxes)
    screenshot("6_two_primitive_panels")
    empty_right_click()   # accepts the newest panel
    return 0.5


@step
def primitive_first_panel_stays():
    panels = open_panels()
    log("PASS" if len(panels) == 1 and panels[0].operator.target == state["first_box"] else "FAIL",
        "right-click accepts the newest panel and leaves the first open", [p.operator.target for p in panels])
    empty_right_click()
    return 0.5


@step
def primitive_panels_closed():
    log("PASS" if not open_panels() else "FAIL", "a second right-click accepts the first panel", len(open_panels()))
    return 0.5


@step
def imprint_panel():
    from mathutils import Matrix
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.cad_workbench.primitive(kind="BOX", length=20, width=20, height=10) == {"FINISHED"}
        box = bpy.context.active_object
        line = module("curves").create_profile(bpy.context, "Imprint Line", Matrix.Translation((0, 0, 0.03)),
                                               sketch={"kind": "POLY", "closed": False,
                                                       "points": [[-5, 10, 0], [25, 10, 0]]})
        for obj in bpy.context.view_layer.objects:
            obj.select_set(obj in (box, line))
        bpy.context.view_layer.objects.active = box
        state["imprint_box"] = box.name
        assert bpy.ops.cad_workbench.cut_by_curve("INVOKE_DEFAULT") == {"RUNNING_MODAL"}
    p = panel()
    with bpy.context.temp_override(window=window, area=area, region=region):
        p.operator.mode = "IMPRINT"
        rows = labels(p)
    log("PASS" if "Imprint" in rows else "FAIL", "Cut by Curve offers Imprint", rows)
    screenshot("6_imprint_panel")
    empty_right_click()
    return 1.0


@step
def imprint_applied():
    made = [o for o in bpy.data.objects if o.name.startswith("CAD Imprint")]
    ok = panel() is None and len(made) == 1 and made[0].parent == bpy.data.objects[state["imprint_box"]]
    log("PASS" if ok else "FAIL", "Imprint keeps one body with the curve drawn on it", [o.name for o in made])
    screenshot("7_imprint_done")
    return 0.5


@step
def sketch_on_face():
    from mathutils import Matrix, Vector
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.cad_workbench.primitive(kind="BOX", length=20, width=20, height=10) == {"FINISHED"}
        box = bpy.context.active_object
        box.location.x += 0.1
        bpy.context.view_layer.update()
        model = module("viewport").geometry(bpy.context, box)
        top = next(i for i in range(1, len(model.types) + 1) if model.types[i - 1] == "Plane"
                   and model.region_anchor(i) is not None and model.region_anchor(i).z > 0.009)
        selection = bpy.context.window_manager.cad_workbench_selection
        module("cad_interaction").select_face(bpy.context, selection, box, top, model.region_anchor(top),
                                              Vector((0, 0, 1)), False)
        box.select_set(True)
        bpy.context.view_layer.objects.active = box
        result = bpy.ops.cad_workbench.edit_sketch(on_face=True)
        editing = module("sketch_editor").session(bpy.context)
        anchor = editing.anchor if editing else None
        line = module("curves").create_profile(bpy.context, "Face Line", anchor.matrix_world if anchor else Matrix(),
                                               sketch={"kind": "POLY", "closed": False,
                                                       "points": [[0, 0, 0], [5, 3, 0]]})
        host = module("sketch_editor").sketch_host(anchor) if anchor else None
        ok = (result == {"FINISHED"} and anchor is not None and anchor.parent is None and host == box
              and line.parent is None)
        log("PASS" if ok else "FAIL", "a curve drawn on a face is not parented to the body",
            (result, anchor.parent if anchor else "-", host.name if host else None, line.parent))
        base = module("sketch_ops").extrusion_base(line, anchor=anchor)
        log("PASS" if base == box else "FAIL", "the sketch still knows its body for face extrusions",
            base.name if base else None)
        bpy.ops.cad_workbench.finish_sketch()
    return 0.5


@step
def field_cursor_open():
    window, area, region = view3d()
    view = area.spaces.active.region_3d
    view.view_location, view.view_distance = (0.01, 0.01, 0.005), 0.09
    with bpy.context.temp_override(window=window, area=area, region=region):
        bpy.ops.cad_workbench.chamfer('INVOKE_DEFAULT', target=state["chamfer"])
    p = panel()
    _, _, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        _, widgets = p.layout(bpy.context)
    x, y, w, h = next(b for k, t, v, l, b in widgets if k == "NUMBER" and "Distance" in l)
    state["field"] = region.x + x, region.y + y, w, h
    simulate("MOUSEMOVE", "NOTHING", region.x + x + 8 * p.scale, region.y + y + h / 2)
    return 0.3


@step
def field_cursor_arrow():
    p = panel()
    over_arrow = p.cursor
    x, y, w, h = state["field"]
    simulate("MOUSEMOVE", "NOTHING", x + w / 2, y + h / 2)
    state["arrow_cursor"] = over_arrow
    return 0.3


@step
def field_cursor_middle():
    p = panel()
    ok = state["arrow_cursor"] == "DEFAULT" and p.cursor == "SCROLL_X"
    log("PASS" if ok else "FAIL", "pointer is normal over the step arrows and left-right over the field",
        (state["arrow_cursor"], p.cursor))
    screenshot("8_field_middle")
    x, y, w, h = state["field"]
    _, _, region = view3d()
    edge = region.x + region.width - 10
    state["before"] = p.operator.distance
    state["pixels"] = edge - (x + w / 2)
    simulate("LEFTMOUSE", "PRESS", x + w / 2, y + h / 2)
    for share in (.25, .5, .75, 1):
        simulate("MOUSEMOVE", "NOTHING", x + w / 2 + (edge - x - w / 2) * share, y + h / 2)
    return 0.3


@step
def field_wrapped():
    p = panel()
    drag = p.drag
    hidden = p.cursor
    _, _, region = view3d()
    center = region.x + region.width // 2
    x, y, w, h = state["field"]
    state["wrap"] = (drag is not None and drag.last == center, hidden)
    for step_x in range(1, 7):
        simulate("MOUSEMOVE", "NOTHING", center + 50 * step_x, y + h / 2)
    simulate("LEFTMOUSE", "RELEASE", center + 300, y + h / 2)
    return 0.5


@step
def field_drag_kept_going():
    p = panel()
    gained = p.operator.distance - state["before"]
    wrapped, hidden = state["wrap"]
    log("PASS" if wrapped and hidden == "NONE" else "FAIL", "the pointer hides and wraps at the viewport edge",
        state["wrap"])
    log("PASS" if gained > 0 and p.cursor != "NONE" else "FAIL", "the drag keeps changing the value past the edge",
        (round(gained, 4), p.cursor))
    simulate("ESC", "PRESS", *state["field"][:2])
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
