"""MatCap shading of CAD bodies: both layers of Blender's MatCap (diffuse and specular) and Blender's base colour,
next to a plain Blender mesh cube for comparison.

Run through tests/run_tests.py --gui (temporary profile):
  blender --factory-startup --enable-event-simulate --python tests/gui_matcap.py -- <zip> <outdir>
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




def step(fn):
    steps.append(fn)
    return fn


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
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.ops.cad_workbench.primitive(kind="BOX", length=2000, width=2000, height=2000) == {"FINISHED"}
        bpy.ops.mesh.primitive_uv_sphere_add(radius=1.2, location=(3.2, 0, 1.0), segments=64, ring_count=32)
        bpy.ops.object.shade_smooth()
        bpy.ops.mesh.primitive_cube_add(size=2, location=(0, 3.2, 1.0))
    return 1.0


@step
def shading():
    space = view3d()[1].spaces.active
    space.shading.type = "SOLID"
    space.shading.light = "MATCAP"
    space.shading.studio_light = "hard_surface_red.exr"
    view = space.region_3d
    view.view_location, view.view_distance = (1.5, 1.5, 0.8), 11
    return 1.5


@step
def check():
    viewport = module("viewport")
    entry = next((value for key, value in viewport._matcaps.items() if key.endswith("hard_surface_red.exr")), None)
    ok = entry is not None and entry[0] is not None and entry[1] is not None
    log("PASS" if ok else "FAIL", "the MatCap loads its diffuse and specular layers", entry)
    screenshot("1_matcap_red")
    space = view3d()[1].spaces.active
    space.shading.studio_light = "basic_grey.exr"
    return 1.2


@step
def grey():
    screenshot("2_matcap_grey")
    view3d()[1].spaces.active.shading.show_specular_highlight = False
    return 0.8


@step
def no_specular():
    screenshot("3_matcap_grey_no_specular")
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
