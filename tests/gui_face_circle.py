"""A circle drawn on a side face of a body while the floor sketch already holds a curve gets a sketch on that
face, so it fills and shows the Extrude Sketch arrow like a circle drawn on the floor; the floor sketch keeps
its region."""
import gc
import time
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
SIZE = 60   # metres-sized parts, as in real scenes: float32 placement errors grow with the coordinates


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


def click(x, y):
    simulate("MOUSEMOVE", "NOTHING", x, y)
    simulate("LEFTMOUSE", "PRESS", x, y)
    simulate("LEFTMOUSE", "RELEASE", x, y)


def to_screen(world):
    window, area, region = view3d()
    xy = location_3d_to_region_2d(region, area.spaces.active.region_3d, world)
    return region.x + xy.x, region.y + xy.y


@step
def make():
    from mathutils import Matrix
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.cad_workbench.primitive(kind="BOX", length=40 * SIZE, width=40 * SIZE, height=40 * SIZE) == {"FINISHED"}
        body = bpy.context.active_object
        state["body"] = body.name
        scale = module().millimeters_per_unit(bpy.context.scene)
        floor = module("curves").create_profile(bpy.context, "Floor Circle", Matrix.Translation((0.1 * SIZE, 0.1 * SIZE, 0)),
                                                radius=10 * SIZE)
        state["floor"] = floor.name
        model = module("viewport").geometry(bpy.context, body)
        view = area.spaces.active.region_3d
        view.view_location, view.view_distance = (0.03 * SIZE, 0.03 * SIZE, 0.02 * SIZE), 0.3 * SIZE
        eye = view.view_rotation @ Vector((0, 0, 1))
        face = max((index for index in set(model.faces) if abs(model.face_normal(index).z) < 0.5),
                   key=lambda index: model.face_normal(index).dot(eye))
        normal = (body.matrix_world.to_3x3() @ model.face_normal(face)).normalized()
        center = body.matrix_world @ model.region_anchor(face)
        rim = center + normal.cross(Vector((0, 0, 1))).normalized() * (8 * SIZE / scale)
        # Screen points are taken in the next step: the view matrices update only on the next redraw.
        state["normal"], state["center_world"], state["rim_world"] = normal, center, rim
        for obj in bpy.context.view_layer.objects:
            obj.select_set(False)
        bpy.context.view_layer.objects.active = body   # an active curve would fix the sketch to its plane
        result = bpy.ops.cad_workbench.curve("INVOKE_DEFAULT", kind="CIRCLE")
    log("PASS" if result == {"RUNNING_MODAL"} else "FAIL", "the Circle tool starts", result)
    editing = session()
    floor_group = bpy.data.objects[state["floor"]].cad_workbench_sketch_group
    log("PASS" if floor_group is not None and editing is not None and editing.anchor == floor_group else "FAIL",
        "the floor circle belongs to the open floor sketch", floor_group.name if floor_group else None)
    state["floor_group"] = floor_group.name if floor_group else ""
    return 0.3


@step
def place_center():
    state["center"], state["rim"] = to_screen(state["center_world"]), to_screen(state["rim_world"])
    simulate("MOUSEMOVE", "NOTHING", *state["center"])
    click(*state["center"])
    return 0.3


@step
def place_rim():
    simulate("MOUSEMOVE", "NOTHING", *state["rim"])
    click(*state["rim"])
    return 0.6


def session():
    window, area, _ = view3d()
    return module("sketch_editor").session(type("C", (), {"window": window, "area": area})())


@step
def check_circle():
    curves = module("curves")
    sketch_editor = module("sketch_editor")
    made = [o for o in bpy.data.objects if curves.CIRCLE_KEY in o and o.name != state["floor"]]
    if not made:
        log("FAIL", "a circle is drawn on the face", [o.name for o in bpy.data.objects])
        screenshot("no_circle")
        return None
    circle = made[0]
    log("INFO", "circle placement", (tuple(round(v, 4) for v in circle.matrix_world.translation),
                                     tuple(round(v, 3) for v in circle.matrix_world.col[2].xyz)))
    screenshot("after_circle")
    anchor = circle.cad_workbench_sketch_group
    editing = session()
    ok = (anchor is not None and anchor.name != state["floor_group"]
          and sketch_editor.sketch_host(anchor) == bpy.data.objects[state["body"]]
          and editing is not None and editing.anchor == anchor)
    log("PASS" if ok else "FAIL", "the face circle gets its own sketch on the face, which stays open",
        (anchor.name if anchor else None, editing.anchor.name if editing and editing.anchor else None))
    region = next((o for o in bpy.data.objects if curves.REGION_KEY in o
                   and o.cad_workbench_operand_a is not None and o.cad_workbench_operand_a.name == state["floor_group"]),
                  None)
    log("PASS" if region is not None else "FAIL", "the floor sketch keeps its filled region",
        region.name if region else None)
    state["started"] = time.monotonic()
    return 0.3


@step
def extrude_arrow():
    editing = session()
    if editing is not None and editing.geometry is None and time.monotonic() - state["started"] < 15:
        return "wait"
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        picked = module("sketch_extrusion").target(bpy.context)
    if picked is None:
        log("FAIL", "the face circle shows the Extrude Sketch arrow", ("no target", editing.error if editing else None))
        screenshot("no_arrow")
        return None
    obj, face, point, local_normal = picked
    normal = (obj.matrix_world.to_3x3() @ local_normal).normalized()
    log("PASS" if abs(abs(normal.dot(state["normal"])) - 1) < 1e-4 else "FAIL",
        "the face circle shows the Extrude Sketch arrow along the face normal", tuple(round(v, 4) for v in normal))
    screenshot("face_circle")
    state["face"], state["face_anchor"] = face, editing.anchor.name
    with bpy.context.temp_override(window=window, area=area, region=region):
        result = bpy.ops.cad_workbench.curve("INVOKE_DEFAULT", kind="BEZIER")
    editing = session()
    log("PASS" if result == {"RUNNING_MODAL"} and editing is not None and editing.anchor is not None
        and editing.anchor.name == state["floor_group"] else "FAIL",
        "the Spline tool after a face circle draws on the floor sketch, not on the face's plane",
        (result, editing.anchor.name if editing and editing.anchor else None))
    simulate("ESC", "PRESS", region.x + 300, region.y + 300)
    simulate("ESC", "RELEASE", region.x + 300, region.y + 300)
    return 0.4


@step
def circle_again():
    window, area, region = view3d()
    state["known"] = {o.name for o in bpy.data.objects}
    with bpy.context.temp_override(window=window, area=area, region=region):
        result = bpy.ops.cad_workbench.curve("INVOKE_DEFAULT", kind="CIRCLE")
    log("PASS" if result == {"RUNNING_MODAL"} else "FAIL", "the Circle tool starts again", result)
    scale = module().millimeters_per_unit(bpy.context.scene)
    center = Vector((0.03 * SIZE, -0.04 * SIZE, 0))
    state["center_world"], state["rim_world"] = center, center + Vector((8 * SIZE / scale, 0, 0))
    return 0.3


@step
def floor_center():
    state["center"], state["rim"] = to_screen(state["center_world"]), to_screen(state["rim_world"])
    simulate("MOUSEMOVE", "NOTHING", *state["center"])
    click(*state["center"])
    return 0.3


@step
def floor_rim():
    simulate("MOUSEMOVE", "NOTHING", *state["rim"])
    click(*state["rim"])
    return 0.6


@step
def floor_again():
    curves = module("curves")
    made = [o for o in bpy.data.objects if o.name not in state["known"] and curves.CIRCLE_KEY in o]
    if not made:
        log("FAIL", "a circle off the body lands on the floor again", "no circle")
        return None
    circle = made[0]
    placed = circle.matrix_world
    on_floor = abs(placed.translation.z) < 1e-6 and placed.col[2].xyz.normalized().z > 0.9999
    editing = session()
    group = circle.cad_workbench_sketch_group
    log("PASS" if on_floor and group is not None and group.name == state["floor_group"]
        and editing is not None and editing.anchor == group else "FAIL",
        "a circle off the body lands on the floor again, in the floor sketch",
        (tuple(round(v, 4) for v in placed.translation), group.name if group else None))
    screenshot("floor_again")
    # Back to the face sketch to extrude its circle.
    editing.anchor_name = state["face_anchor"]
    editing.stamp = None
    editing.invalidate()
    state["started"] = time.monotonic()
    return 0.3


@step
def extrude_face_circle():
    editing = session()
    if editing.geometry is None and time.monotonic() - state["started"] < 15:
        return "wait"
    window, area, region = view3d()
    body = bpy.data.objects[state["body"]]
    editing.selected = state["face"]
    with bpy.context.temp_override(window=window, area=area, region=region):
        result = bpy.ops.cad_workbench.extrude_sketch_region("EXEC_DEFAULT", distance=10 * SIZE, join=True)
    made = bpy.context.active_object
    log("PASS" if result == {"FINISHED"} and made is not None and made != body and made.get("cad_workbench_brep")
        else "FAIL", "the face circle extrudes joined to the body", (result, made.name if made else None))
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
