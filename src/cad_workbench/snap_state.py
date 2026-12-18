"""Blender's snapping inside and outside the CAD workspace.

Entering CAD saves the user's snapping in the scene and applies the CAD set (the defaults the first
time, later whatever was chosen while in CAD); leaving CAD keeps the CAD set and restores the user's.
Both are scene custom properties, so a file saved in CAD still restores the user's snapping on exit
after it is reopened, and undo keeps them in step with the tool settings they describe.
"""

import json

import bpy

from . import WORKSPACE_KEY

SAVED_KEY = "cad_workbench_saved_snap"   # the user's snapping, kept while the scene is shown in CAD
CAD_KEY = "cad_workbench_cad_snap"       # the CAD snapping, kept while the scene is outside CAD
LEGACY_KEY = "cad_workbench_snap_defaults"   # older versions set the CAD defaults once per scene

# 3D snapping in tool_settings; names missing from a Blender version are skipped. snap_elements is
# made of snap_elements_base and snap_elements_individual, so those two are stored instead.
PROPERTIES = (
    "use_snap", "snap_elements_base", "snap_elements_individual", "snap_target", "use_snap_align_rotation",
    "use_snap_self", "use_snap_project", "use_snap_peel_object", "use_snap_backface_culling",
    "use_snap_grid_absolute", "use_snap_translate", "use_snap_rotate", "use_snap_scale", "use_snap_edit",
    "use_snap_nonedit", "use_snap_selectable", "use_snap_to_same_target", "snap_face_nearest_steps",
    "snap_angle_increment_3d", "snap_angle_increment_3d_precision",
)


def cad_defaults():
    from .sketch_editor import SNAP_ELEMENTS

    return {"use_snap": True, "snap_elements": [element for element, _ in SNAP_ELEMENTS]}


def capture(tools):
    names = PROPERTIES if hasattr(tools, "snap_elements_base") else (*PROPERTIES, "snap_elements")
    state = {}
    for name in names:
        if hasattr(tools, name):
            value = getattr(tools, name)
            state[name] = sorted(value) if isinstance(value, (set, frozenset)) else value
    return state


def apply(tools, state):
    for name, value in state.items():
        try:
            setattr(tools, name, set(value) if isinstance(value, list) else value)
        except (AttributeError, TypeError, ValueError):
            pass   # a setting this Blender version does not have or no longer accepts


def stored(scene, key):
    try:
        state = json.loads(scene.get(key) or "null")
    except (TypeError, ValueError):
        return None
    return state if isinstance(state, dict) else None


def enter(scene):
    """Save the user's snapping and switch to the CAD set; a scene already in CAD keeps its saved state."""
    if SAVED_KEY in scene:
        return
    tools = scene.tool_settings
    scene[SAVED_KEY] = json.dumps(capture(tools))
    cad = stored(scene, CAD_KEY)
    if cad is not None:
        apply(tools, cad)
    elif not scene.get(LEGACY_KEY):
        apply(tools, cad_defaults())   # an older version's scene already holds its CAD snapping


def leave(scene):
    """Keep the CAD set for the next entry and restore the user's snapping; nothing saved, nothing done."""
    if SAVED_KEY not in scene:
        return
    tools = scene.tool_settings
    user = stored(scene, SAVED_KEY)
    scene[CAD_KEY] = json.dumps(capture(tools))
    if user is not None:
        apply(tools, user)
    del scene[SAVED_KEY]


def sync(*, leaving=None):
    """Enter scenes shown in a CAD workspace and leave the others; `leaving` is a window about to switch out."""
    manager = bpy.context.window_manager
    scenes = getattr(bpy.data, "scenes", None)   # restricted while add-ons register at startup; load_post follows
    if manager is None or scenes is None:
        return
    shown = {window.scene.as_pointer() for window in manager.windows
             if window != leaving and window.workspace.get(WORKSPACE_KEY)}
    for scene in scenes:
        if scene.as_pointer() in shown:
            enter(scene)
        else:
            leave(scene)


def restore_all():
    """Give every scene back the user's snapping, as when the add-on is disabled while in CAD."""
    try:
        scenes = tuple(bpy.data.scenes)
    except AttributeError:
        return   # restricted data during startup or shutdown
    for scene in scenes:
        try:
            leave(scene)
        except (AttributeError, TypeError, RuntimeError):
            pass
