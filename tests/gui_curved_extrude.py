"""Extrude Face on a curved face: imprint a circle on a lying cylinder, then extrude the patch outward and inward.

Run through tests/run_tests.py --gui (temporary profile):
  blender --factory-startup --enable-event-simulate --python tests/gui_curved_extrude.py -- <zip> <outdir>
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


def click(x, y, button="LEFTMOUSE"):
    simulate("MOUSEMOVE", "NOTHING", x, y)
    simulate(button, "PRESS", x, y)
    simulate(button, "RELEASE", x, y)


def splines():
    curves = module("curves")
    return [o for o in bpy.data.objects if curves.SKETCH_KEY in o
            and __import__("json").loads(o[curves.SKETCH_KEY])["kind"] == "BEZIER"]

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


import json


def to_screen(obj, point_mm):
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    from mathutils import Vector
    window, area, region = view3d()
    scale = module().millimeters_per_unit(bpy.context.scene)
    xy = location_3d_to_region_2d(region, area.spaces.active.region_3d, obj.matrix_world @ (Vector(point_mm) / scale))
    return region.x + xy.x, region.y + xy.y


def panel():
    import gc
    cls = module("viewport_dialog").DialogPanel
    return next((o for o in gc.get_objects() if isinstance(o, cls)
                 and o.callback in module("viewport_dialog")._draw_handles), None)


def body_volume(obj):
    return module("viewport").geometry(bpy.context, obj).volume if hasattr(module("viewport").geometry(bpy.context, obj), "volume") else None


@step
def build():
    from math import cos, sin, pi
    from mathutils import Matrix, Quaternion
    window, area, region = view3d()
    u = module().millimeters_per_unit(bpy.context.scene)
    with bpy.context.temp_override(window=window, area=area, region=region):
        half = pi / 4
        assert bpy.ops.cad_workbench.primitive(kind="CYLINDER", radius=30, height=100) == {"FINISHED"}
        body = bpy.context.active_object
        body.rotation_euler = (0, pi / 2, 0)
        body.location = (-50 / u, 0, 0)
        bpy.context.view_layer.update()
        circle = module("curves").create_profile(bpy.context, "Imprint Circle", Matrix.Translation((0, 0, 60 / u)),
                                                 radius=12)
        for obj in bpy.context.view_layer.objects:
            obj.select_set(obj in (body, circle))
        bpy.context.view_layer.objects.active = body
        state["body"] = body.name
        view = area.spaces.active.region_3d
        view.view_perspective = "ORTHO"
        view.view_rotation = Quaternion((0.85, 0.35, 0.15, 0.36))
        view.view_location = (0, 0, 0)
        view.view_distance = 200 / u
        assert bpy.ops.cad_workbench.cut_by_curve("INVOKE_DEFAULT") == {"RUNNING_MODAL"}
    p = panel()
    with bpy.context.temp_override(window=window, area=area, region=region):
        p.operator.mode = "IMPRINT"
    x, y = region.x + region.width * 0.85, region.y + region.height * 0.25
    simulate("MOUSEMOVE", "NOTHING", x, y)
    simulate("RIGHTMOUSE", "PRESS", x, y)
    simulate("RIGHTMOUSE", "RELEASE", x, y)
    return 1.5


@step
def imprinted():
    from mathutils import Vector
    window, area, region = view3d()
    made = [o for o in bpy.data.objects if o.name.startswith("CAD Imprint")]
    log("PASS" if len(made) == 1 else "FAIL", "the circle is imprinted on the cylinder", [o.name for o in made])
    body = made[0]
    state["imprinted"] = body.name
    model = module("viewport").geometry(bpy.context, body)
    curved = [i for i in range(1, len(model.types) + 1) if model.types[i - 1] != "Plane"]
    log("PASS" if len(curved) == 2 else "FAIL", "the outline across the cylinder's seam is one face",
        [model.types[i - 1] for i in curved])
    patch = next(i for i in curved if model.extrusion_normal(i) is not None)
    normal = model.extrusion_normal(patch)
    up = (body.matrix_world.to_3x3() @ normal).normalized()
    log("PASS" if up.z > 0.99 else "FAIL", "the patch extrudes along its mean normal (up)", tuple(round(v, 3) for v in up))
    with bpy.context.temp_override(window=window, area=area, region=region):
        selection = bpy.context.window_manager.cad_workbench_selection
        module("cad_interaction").select_face(bpy.context, selection, body, patch, model.region_anchor(patch),
                                              normal, False)
        body.select_set(True)
        bpy.context.view_layer.objects.active = body
        enabled = module("sketch_extrusion").solid_target(bpy.context) is not None
    log("PASS" if enabled else "FAIL", "Extrude Face is offered for the curved face")
    point = module("viewport").geometry(bpy.context, body).region_anchor(patch)
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    xy = location_3d_to_region_2d(region, area.spaces.active.region_3d, body.matrix_world @ point)
    state["press"] = (region.x + xy.x, region.y + xy.y)
    state["up"] = location_3d_to_region_2d(region, area.spaces.active.region_3d, body.matrix_world @ point + Vector((0, 0, 0.02 / module().millimeters_per_unit(bpy.context.scene) * 1000))) - xy
    with bpy.context.temp_override(window=window, area=area, region=region):
        simulate("MOUSEMOVE", "NOTHING", *state["press"])
    return 0.3


@step
def extrude_start():
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        result = bpy.ops.cad_workbench.drag_extrusion("INVOKE_DEFAULT", solid_face=True)
    log("PASS" if result == {"RUNNING_MODAL"} else "FAIL", "Extrude Face starts on the curved face", result)
    x, y = state["press"]
    up = state["up"].normalized() * 60
    simulate("MOUSEMOVE", "NOTHING", x + up.x / 2, y + up.y / 2)
    simulate("MOUSEMOVE", "NOTHING", x + up.x, y + up.y)
    return 1.0


@step
def extrude_click():
    screenshot("1_dragging")
    x, y = state["press"]
    up = state["up"].normalized() * 60
    click(x + up.x, y + up.y)
    return 1.5


@step
def extruded():
    made = [o for o in bpy.data.objects if o.name.startswith("CAD Face Extrusion")]
    log("PASS" if made else "FAIL", "the curved face is extruded and joined", [o.name for o in made])
    screenshot("2_extruded")
    from mathutils import Vector
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.cad_workbench.primitive(kind="BOX", length=20, width=20, height=10) == {"FINISHED"}
        assert bpy.ops.cad_workbench.direct_feature(kind="FILLET", element=3, distance=4) == {"FINISHED"}
        body = bpy.context.active_object
        model = module("viewport").geometry(bpy.context, body)
        face = min(model.fillet_faces)
        normal = model.face_normal(face)
        selection = bpy.context.window_manager.cad_workbench_selection
        module("cad_interaction").select_face(bpy.context, selection, body, face, model.region_anchor(face), normal, False)
        body.select_set(True)
        bpy.context.view_layer.objects.active = body
        feature = module("direct_features").selected_feature(bpy.context)
        _, axis = module("direct_features").handle_pose(bpy.context, "EDIT_FILLET")
    world = (body.matrix_world.to_3x3() @ normal).normalized()
    ok = feature == "EDIT_FILLET" and axis.normalized().dot(world) > 0.99
    log("PASS" if ok else "FAIL", "the Resize Fillet arrow follows the fillet face's normal, not screen up",
        (feature, tuple(round(v, 2) for v in axis.normalized()), tuple(round(v, 2) for v in world)))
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
