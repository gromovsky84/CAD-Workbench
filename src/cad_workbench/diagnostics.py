# SPDX-License-Identifier: GPL-3.0-or-later
"""Surface diagnostics on CAD bodies: zebra stripes, curvature map and draft angle.

The add-on draws CAD bodies itself, so the analyses are a shader over the same per-(vertex, face) buffers the
normal shading uses. Normals come from the exact surfaces (OCCT), and the curvature map reads the principal
curvatures the engine evaluates on the exact surface at every mesh node (PREVIEW request with "curvature").
Display settings are uniforms: changing stripes, ranges or the pull direction redraws without new buffers.
"""

import math

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty
import gpu
from gpu_extras.batch import batch_for_shader
import numpy as np


MODES = (
    ("NONE", "Off", "Normal shading", "SHADING_SOLID", 0),
    ("ZEBRA", "Zebra", "Reflection stripes: kinks show G0 edges, bends G1, smooth runs G2", "MOD_WAVE", 1),
    ("CURVATURE", "Curvature", "Colour map of the exact surface curvature", "SPHERECURVE", 2),
    ("DRAFT", "Draft", "Draft angle of every face against a pull direction (moulding)", "TRIA_UP", 3),
)
MODE_INDEX = {item[0]: item[4] for item in MODES}
CURVATURE_KINDS = (
    ("MEAN", "Mean", "Average of the two principal curvatures"),
    ("GAUSSIAN", "Gaussian", "Product of the principal curvatures (shown as its signed square root): "
                             "positive on domes, negative on saddles, zero on flat and developable faces"),
    ("MIN", "Min", "Smaller principal curvature"),
    ("MAX", "Max", "Larger principal curvature"),
)
KIND_INDEX = {item[0]: index for index, item in enumerate(CURVATURE_KINDS)}
AUTO_PERCENTILE = 95.0   # Auto Range: this share of the body's vertices stays inside the colour scale


def mode(context=None):
    scene = getattr(context or bpy.context, "scene", None)
    return getattr(scene, "cad_workbench_analysis", "NONE") if scene is not None else "NONE"


def dense_wanted(context=None):
    """Whether body previews should use the denser analysis mesh (Zebra: stripes follow the normal field
    closely only where triangles are small)."""
    return mode(context) == "ZEBRA"


def mesh_needs(context=None):
    """(curvatures, dense mesh) the viewport meshes of CAD bodies need for the current analysis."""
    return curvature_wanted(context), dense_wanted(context)


def curvature_wanted(context=None):
    """Whether body previews should carry the per-vertex curvatures (only while the curvature map is on)."""
    return mode(context) == "CURVATURE"


VERTEX = """
void main()
{
  vec4 view = modelView * vec4(pos, 1.0);
  viewPosition = view.xyz;
  viewNormal = mat3(normalMatrix) * nor;
  principal = curv;
  gl_Position = projection * view;
}
"""

FRAGMENT = """
vec3 ramp(float t)
{
  /* Blue (concave) - cyan - green (flat) - yellow - red (convex), the usual CAD curvature scale. */
  t = clamp(t, -1.0, 1.0) * 0.5 + 0.5;
  vec3 c0 = vec3(0.10, 0.25, 0.95);
  vec3 c1 = vec3(0.05, 0.80, 0.95);
  vec3 c2 = vec3(0.20, 0.85, 0.25);
  vec3 c3 = vec3(0.98, 0.88, 0.10);
  vec3 c4 = vec3(0.95, 0.15, 0.10);
  if (t < 0.25) return mix(c0, c1, t / 0.25);
  if (t < 0.5) return mix(c1, c2, (t - 0.25) / 0.25);
  if (t < 0.75) return mix(c2, c3, (t - 0.5) / 0.25);
  return mix(c3, c4, (t - 0.75) / 0.25);
}

void main()
{
  vec3 N = normalize(viewNormal);
  if (!gl_FrontFacing) {
    N = -N;
  }
  vec3 I = perspective != 0 ? normalize(viewPosition) : vec3(0.0, 0.0, -1.0);
  float facing = max(dot(N, -I), 0.0);
  vec3 rgb;
  if (mode == 1) {
    /* Zebra: stripes of a striped room reflected in the surface, even in reflection angle. */
    vec3 R = reflect(I, N);
    float along = vertical != 0 ? R.x : R.y;
    float x = asin(clamp(along, -1.0, 1.0)) / 3.14159265 * stripes;
    float d = abs(fract(x) - 0.5);
    float w = max(fwidth(x), 1e-4);
    float white = smoothstep(0.25 - w, 0.25 + w, d);
    rgb = mix(vec3(0.04), vec3(0.96), white) * (0.75 + 0.25 * facing);
  }
  else if (mode == 2) {
    float k1 = principal.x;
    float k2 = principal.y;
    float k = kind == 0 ? 0.5 * (k1 + k2) : kind == 1 ? sign(k1 * k2) * sqrt(abs(k1 * k2)) : kind == 2 ? k1 : k2;
    rgb = ramp(k * scale) * (0.55 + 0.45 * facing);
  }
  else {
    /* Draft: the angle between the face and the pull direction (0 = a wall along the pull). */
    vec3 world = normalize(mat3(viewInverse) * N);
    float s = dot(world, pull);
    vec3 positive = vec3(0.20, 0.80, 0.30);
    vec3 negative = vec3(0.90, 0.22, 0.18);
    vec3 under = vec3(0.98, 0.82, 0.15);
    rgb = s >= limit ? positive : s <= -limit ? negative : under;
    rgb *= 0.55 + 0.45 * facing;
  }
  fragColor = gather > 0.0 ? gathered(rgb, alpha, viewPosition.z, gather) : vec4(rgb, alpha);
}
"""

_shader = None


def shader():
    global _shader
    if _shader is None:
        from .viewport import GATHERED

        interface = gpu.types.GPUStageInterfaceInfo("cad_diagnostics_interface")
        interface.smooth("VEC3", "viewPosition")
        interface.smooth("VEC3", "viewNormal")
        interface.smooth("VEC2", "principal")
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant("MAT4", "modelView")
        info.push_constant("MAT4", "projection")
        info.push_constant("MAT4", "normalMatrix")
        info.push_constant("MAT4", "viewInverse")
        info.push_constant("VEC3", "pull")
        info.push_constant("INT", "perspective")
        info.push_constant("INT", "mode")
        info.push_constant("INT", "kind")
        info.push_constant("INT", "vertical")
        info.push_constant("FLOAT", "scale")
        info.push_constant("FLOAT", "stripes")
        info.push_constant("FLOAT", "limit")
        info.push_constant("FLOAT", "alpha")
        info.push_constant("FLOAT", "gather")
        info.vertex_in(0, "VEC3", "pos")
        info.vertex_in(1, "VEC3", "nor")
        info.vertex_in(2, "VEC2", "curv")
        info.vertex_out(interface)
        info.fragment_out(0, "VEC4", "fragColor")
        info.vertex_source(VERTEX)
        info.fragment_source(GATHERED + FRAGMENT)
        _shader = gpu.shader.create_from_info(info)
    return _shader


def slot_curvatures(curvatures, faces, sources):
    """(k_min, k_max) per shading slot (a vertex on one face) from the engine's per-face lists."""
    lookup = [dict((vertex, (low, high)) for vertex, low, high in face) for face in curvatures]
    zero = (0.0, 0.0)
    return [lookup[face - 1].get(vertex, zero) if 0 < face <= len(lookup) else zero
            for face, vertex in zip(faces, sources)]


def auto_scales(values):
    """1 / (curvature that reaches the end of the colour scale) for each kind, from a body's own values,
    so the map uses its whole range; planes only (all zero) give 0 (everything green)."""
    if not values:
        return [0.0] * 4
    k = np.asarray(values, dtype=np.float64)
    k1, k2 = k[:, 0], k[:, 1]
    product = k1 * k2
    kinds = (0.5 * (k1 + k2), np.sign(product) * np.sqrt(np.abs(product)), k1, k2)
    scales = []
    for value in kinds:
        top = float(np.percentile(np.abs(value), AUTO_PERCENTILE))
        if top < 1e-9:
            top = float(np.abs(value).max())
        scales.append(1.0 / top if top > 1e-9 else 0.0)
    return scales


def build_batch(positions, normals, triangles, curvatures):
    return batch_for_shader(shader(), "TRIS", {"pos": positions, "nor": normals, "curv": curvatures},
                            indices=triangles)


def pull_direction(scene):
    axis = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}[scene.cad_workbench_draft_axis]
    return tuple(-value for value in axis) if scene.cad_workbench_draft_flip else axis


def draw(batch, auto, alpha, gather=0.0):
    """Draw one body's analysis batch with the scene's settings (the model-view matrix is the body's).
    `gather`: the view distance in the first pass of viewport.draw_blended, else 0."""
    context = bpy.context
    scene = context.scene
    current = mode(context)
    model_view = gpu.matrix.get_model_view_matrix()
    region = getattr(context, "region_data", None)
    view = region.view_matrix if region is not None else model_view
    program = shader()
    program.bind()
    program.uniform_float("modelView", model_view)
    program.uniform_float("projection", gpu.matrix.get_projection_matrix())
    program.uniform_float("normalMatrix", model_view.to_3x3().inverted_safe().transposed().to_4x4())
    program.uniform_float("viewInverse", view.to_3x3().inverted_safe().to_4x4())
    program.uniform_float("pull", pull_direction(scene))
    program.uniform_int("perspective", int(bool(region is None or region.is_perspective)))
    program.uniform_int("mode", MODE_INDEX[current])
    kind = KIND_INDEX[scene.cad_workbench_curvature_kind]
    program.uniform_int("kind", kind)
    program.uniform_int("vertical", int(scene.cad_workbench_zebra_direction == "VERTICAL"))
    if scene.cad_workbench_curvature_auto:
        scale = auto[kind]
    else:
        scale = 1.0 / max(scene.cad_workbench_curvature_radius, 1e-6)
    program.uniform_float("scale", scale)
    program.uniform_float("stripes", float(scene.cad_workbench_zebra_stripes))
    program.uniform_float("limit", math.sin(math.radians(scene.cad_workbench_draft_angle)))
    program.uniform_float("alpha", alpha)
    program.uniform_float("gather", gather)
    batch.draw(program)


def _redraw(self, context):
    for window in context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def draw_panel(layout, context):
    scene = context.scene
    box = layout.box()
    box.label(text="Surface Analysis", icon="VIEWZOOM")
    modes = box.row(align=True)
    modes.scale_y = 1.1
    modes.prop(scene, "cad_workbench_analysis", expand=True)
    current = scene.cad_workbench_analysis
    if current == "ZEBRA":
        column = box.column(align=True)
        column.prop(scene, "cad_workbench_zebra_stripes")
        column.row(align=True).prop(scene, "cad_workbench_zebra_direction", expand=True)
        box.label(text="Kinks: G0 · bends: G1 · smooth: G2", icon="INFO")
    elif current == "CURVATURE":
        box.row(align=True).prop(scene, "cad_workbench_curvature_kind", expand=True)
        column = box.column(align=True)
        column.prop(scene, "cad_workbench_curvature_auto")
        row = column.row(align=True)
        row.active = not scene.cad_workbench_curvature_auto
        row.prop(scene, "cad_workbench_curvature_radius")
        legend = box.row(align=True)
        legend.label(text="Blue: concave")
        legend.label(text="Green: flat")
        legend.label(text="Red: convex")
        if not scene.cad_workbench_curvature_auto:
            box.label(text=f"Full colour at radius {scene.cad_workbench_curvature_radius:g} mm or less")
    elif current == "DRAFT":
        row = box.row(align=True)
        row.prop(scene, "cad_workbench_draft_axis", expand=True)
        row.prop(scene, "cad_workbench_draft_flip", text="", icon="ARROW_LEFTRIGHT")
        box.prop(scene, "cad_workbench_draft_angle")
        legend = box.row(align=True)
        legend.label(text="Green: + draft")
        legend.label(text="Yellow: < min")
        legend.label(text="Red: − draft")
    display = layout.box()
    display.label(text="Display", icon="SHADING_RENDERED")
    display.prop(scene, "cad_workbench_show_mesh", icon="MESH_DATA")


def register():
    scene = bpy.types.Scene
    scene.cad_workbench_analysis = EnumProperty(
        name="Analysis", items=MODES, default="NONE", update=_redraw,
        description="Surface diagnostics drawn on CAD bodies",
    )
    scene.cad_workbench_zebra_stripes = IntProperty(
        name="Stripes", default=14, min=2, max=80, update=_redraw,
        description="Number of zebra stripes across the reflected half-room",
    )
    scene.cad_workbench_zebra_direction = EnumProperty(
        name="Direction", default="HORIZONTAL", update=_redraw,
        items=(("HORIZONTAL", "Horizontal", "Stripes run across the view"),
               ("VERTICAL", "Vertical", "Stripes run up the view")),
    )
    scene.cad_workbench_curvature_kind = EnumProperty(
        name="Curvature", items=CURVATURE_KINDS, default="MEAN", update=_redraw,
    )
    scene.cad_workbench_curvature_auto = BoolProperty(
        name="Auto Range", default=True, update=_redraw,
        description="Fit the colour scale to each body's own curvatures",
    )
    scene.cad_workbench_curvature_radius = FloatProperty(
        name="Radius (mm)", default=5.0, min=0.001, soft_max=1000.0, precision=3, update=_redraw,
        description="Radius at which the colour scale ends: tighter bends than this show fully red or blue",
    )
    scene.cad_workbench_draft_axis = EnumProperty(
        name="Pull", default="Z", update=_redraw,
        items=(("X", "X", "Pull along world X"), ("Y", "Y", "Pull along world Y"), ("Z", "Z", "Pull along world Z")),
    )
    scene.cad_workbench_draft_flip = BoolProperty(
        name="Reverse Pull", default=False, update=_redraw, description="Pull the other way along the axis",
    )
    scene.cad_workbench_draft_angle = FloatProperty(
        name="Min Draft (°)", default=1.0, min=0.0, max=89.0, precision=1, update=_redraw,
        description="Smallest draft angle that counts as enough; faces closer to the pull direction show yellow",
    )


def unregister():
    for name in ("analysis", "zebra_stripes", "zebra_direction", "curvature_kind", "curvature_auto",
                 "curvature_radius", "draft_axis", "draft_flip", "draft_angle"):
        prop = f"cad_workbench_{name}"
        if hasattr(bpy.types.Scene, prop):
            delattr(bpy.types.Scene, prop)
