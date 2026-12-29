# SPDX-License-Identifier: GPL-3.0-or-later
"""In-memory tessellation, drawing and BRep topology picking."""

from collections import OrderedDict
import copy
from functools import cached_property
from itertools import chain, pairwise
from math import asin, cos, pi, radians
import json
import subprocess
import time

from bpy_extras.view3d_utils import (
    location_3d_to_region_2d, region_2d_to_origin_3d, region_2d_to_vector_3d,
)
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Color, Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import closest_point_on_tri
import numpy as np

from . import (
    ACCEPTED_BOOLEAN_KEY, BOOLEAN_KEY, BREP_KEY, DIMENSIONS_KEY, FILLET_FACES_KEY, JUNCTIONS_KEY, PREVIEW_HINTS_KEY,
    PRIMITIVE_KEY,
    millimeters_per_unit, preview_resolution, run_engine,
)


_cache = OrderedDict()
CACHE_SIZE = 1024   # meshed bodies kept: more visible bodies than this would be meshed again at every redraw
_temporary = {}
_feature_previews = {}
_face_extrusions = {}
BODY_COLOR = (0.57, 0.65, 0.73)   # unselected CAD bodies (Studio and Flat lighting)
BODY_TINT = (0.81, 0.69, 0.53, 1.0)
SURFACE_CURVE_COLOR = (0.10, 0.30, 0.85, 1.0)   # curves a Loft or Patch is built from (dark blue)
BODY_OUTLINE = (1.0, 0.56, 0.20, 1.0)
SELECTED_FACE = (0.15, 0.59, 0.97)   # display colour, the same under Studio, Flat and every MatCap
SELECTED_FACE_OUTLINE = (0.3, 0.72, 1.0, 1.0)
SELECTED_EDGE = (1.0, 0.58, 0.15, 1.0)   # selected edges and selected curves alike
WIRE_COLOR = (0.70, 0.79, 0.89, 0.86)
CURVE_COLOR = (0.16, 0.44, 1.0, 1.0)   # sketch curves: blue, apart from the dark body edges (as in Plasticity)
HIDDEN_CURVE_ALPHA = 0.45   # the part of a curve a body hides (or a face it lies on) is still drawn, fainter


def draw_polyline(shader, batch, color, width):
    shader.bind()
    if color is not None:
        shader.uniform_float("color", color)
    shader.uniform_float("lineWidth", width)
    shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
    batch.draw(shader)


_outline_targets = {}
_outline_shader = None
OUTLINE_FRAGMENT = """
void main()
{
  ivec2 size = textureSize(mask, 0);
  ivec2 pixel = clamp(ivec2(uv * vec2(size)), ivec2(0), size - 1);
  if (texelFetch(mask, pixel, 0).r > 0.5) {
    discard;
  }
  int reach = int(ceil(radius));
  float nearest = 1.0e6;
  for (int y = -reach; y <= reach; y++) {
    for (int x = -reach; x <= reach; x++) {
      ivec2 other = clamp(pixel + ivec2(x, y), ivec2(0), size - 1);
      if (texelFetch(mask, other, 0).r > 0.5) {
        nearest = min(nearest, length(vec2(float(x), float(y))));
      }
    }
  }
  float coverage = clamp(radius + 0.5 - nearest, 0.0, 1.0);
  if (coverage <= 0.0) {
    discard;
  }
  fragColor = vec4(color.rgb, color.a * coverage);
}
"""


MATCAP_VERTEX = """
void main()
{
  vec4 view = modelView * vec4(pos, 1.0);
  viewPosition = view.xyz;
  viewNormal = mat3(normalMatrix) * nor;
  vertexColor = color;
  pickedFace = picked;
  gl_Position = projection * view;
}
"""

MATCAP_FRAGMENT = """
void main()
{
  vec3 N = normalize(viewNormal);
  if (!gl_FrontFacing) {
    N = -N;
  }
  /* The MatCap lookup Blender's Workbench uses: a basis around the view ray, so a perspective view
     samples the MatCap the way Solid mode does. */
  vec3 I = perspective != 0 ? normalize(-viewPosition) : vec3(0.0, 0.0, 1.0);
  float a = 1.0 / (1.0 + I.z);
  float b = -I.x * I.y * a;
  vec3 b1 = vec3(1.0 - I.x * I.x * a, b, -I.x);
  vec3 b2 = vec3(b, 1.0 - I.y * I.y * a, -I.y);
  vec2 uv = vec2(dot(b1, N), dot(b2, N));
  if (flip != 0) {
    uv.x = -uv.x;
  }
  /* Blender's MatCaps hold a diffuse and a specular layer: the base colour takes the diffuse light, the
     specular highlight is added on top when Specular Lighting is on. */
  vec2 at = uv * 0.496 + 0.5;
  vec3 light = vertexColor.rgb * texture(matcap, at).rgb;
  if (specular != 0) {
    light += texture(matcapSpecular, at).rgb;
  }
  if (pickedFace > 0.5) {
    /* A selected face keeps its own blue: multiplied by the MatCap it went black on a dark one and brown or
       green on a coloured one. The MatCap only shades it, within limits, so its shape still reads. */
    vec3 full = texture(matcap, at).rgb;
    if (specular != 0) {
      full += texture(matcapSpecular, at).rgb;
    }
    float level = max(dot(full, vec3(0.2126, 0.7152, 0.0722)), 0.0);
    light = vertexColor.rgb * (0.55 + 0.6 * level / (level + 0.25));
  }
  fragColor = gather > 0.0 ? gathered(light, vertexColor.a, viewPosition.z, gather) : vec4(light, vertexColor.a);
}
"""

# Transparent bodies are drawn in two passes (draw_blended). Blending is not commutative: drawn once, the layers of
# a body mix in the order of its triangles, and a wall seen through itself breaks into patches. The first pass adds
# up the colours of all layers of a pixel, near ones weighing more; the second blends every layer with that one
# mean colour, so their order cannot show, while the viewport's own depth still hides what is behind other objects.
GATHERED = """
vec4 gathered(vec3 color, float alpha, float depth, float reach)
{
  return vec4(color, 1.0) * alpha * exp(clamp(depth / reach + 1.0, -2.0, 2.0));
}
"""

GATHER_VERTEX = """
void main()
{
  vec4 view = modelView * vec4(pos, 1.0);
  viewDepth = view.z;
  vertexColor = color;
  gl_Position = projection * view;
}
"""

GATHER_FRAGMENT = GATHERED + """
void main()
{
  fragColor = gathered(vertexColor.rgb, vertexColor.a, viewDepth, gather);
}
"""

BLEND_FRAGMENT = """
void main()
{
  vec2 at = (gl_FragCoord.xy - origin) / extent;
  ivec2 size = textureSize(layers, 0);
  vec4 sum = texelFetch(layers, clamp(ivec2(at * vec2(size)), ivec2(0), size - 1), 0);
  vec3 mean = sum.rgb / max(sum.a, 1e-6);
  /* Blender's own colour shaders, which Studio and Flat used, turn their colours linear for an sRGB target. */
  if (srgbTarget && displayColors != 0) {
    mean = mix(pow((mean + 0.055) / 1.055, vec3(2.4)), mean / 12.92, lessThan(mean, vec3(0.04045)));
  }
  fragColor = vec4(mean, layerAlpha);
}
"""

_transparent_targets = {}
_gather_shader = None
_blend_shaders = {}


def gather_shader():
    """Studio and Flat colours for the first pass of draw_blended."""
    global _gather_shader
    if _gather_shader is None:
        interface = gpu.types.GPUStageInterfaceInfo("cad_gather_interface")
        interface.smooth("VEC4", "vertexColor")
        interface.smooth("FLOAT", "viewDepth")
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant("MAT4", "modelView")
        info.push_constant("MAT4", "projection")
        info.push_constant("FLOAT", "gather")
        info.vertex_in(0, "VEC3", "pos")
        info.vertex_in(1, "VEC4", "color")
        info.vertex_out(interface)
        info.fragment_out(0, "VEC4", "fragColor")
        info.vertex_source(GATHER_VERTEX)
        info.fragment_source(GATHER_FRAGMENT)
        _gather_shader = gpu.shader.create_from_info(info)
    return _gather_shader


def blend_shader(colored):
    """Second pass of draw_blended; the opacity comes from the batch's colours or, without them, a uniform."""
    if colored not in _blend_shaders:
        interface = gpu.types.GPUStageInterfaceInfo(f"cad_blend_interface_{int(colored)}")
        interface.smooth("FLOAT", "layerAlpha")
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant("MAT4", "modelView")
        info.push_constant("MAT4", "projection")
        info.push_constant("VEC2", "origin")
        info.push_constant("VEC2", "extent")
        info.push_constant("INT", "displayColors")
        info.push_constant("BOOL", "srgbTarget")   # Blender sets it itself when the shader is bound
        info.sampler(0, "FLOAT_2D", "layers")
        info.vertex_in(0, "VEC3", "pos")
        if colored:
            info.vertex_in(1, "VEC4", "color")
        else:
            info.push_constant("FLOAT", "alpha")
        info.vertex_out(interface)
        info.fragment_out(0, "VEC4", "fragColor")
        info.vertex_source("void main()\n{\n  layerAlpha = %s;\n  gl_Position = projection * (modelView * vec4(pos, 1.0));"
                           "\n}\n" % ("color.a" if colored else "alpha"))
        info.fragment_source(BLEND_FRAGMENT)
        _blend_shaders[colored] = gpu.shader.create_from_info(info)
    return _blend_shaders[colored]


def draw_blended(region, view_distance, layers):
    """Draw see-through surfaces so that the order of bodies and triangles does not show. `layers`: (matrix, draw)
    pairs; draw(gather) adds the surface's colours up and returns what Geometry.draw_surfaces returns."""
    depth_test = gpu.state.depth_test_get()
    target, colors = screen_target(_transparent_targets, region, "layers", "RGBA32F", depth=False)
    view = gpu.matrix.get_model_view_matrix()
    projection = gpu.matrix.get_projection_matrix()
    drawn = []
    with target.bind():
        gpu.state.active_framebuffer_get().clear(color=(0.0, 0.0, 0.0, 0.0))
        gpu.state.depth_test_set("NONE")
        gpu.state.depth_mask_set(False)
        gpu.state.blend_set("ADDITIVE_PREMULT")
        with gpu.matrix.push_pop(), gpu.matrix.push_pop_projection():
            gpu.matrix.load_matrix(view)
            gpu.matrix.load_projection_matrix(projection)
            for matrix, draw in layers:
                with gpu.matrix.push_pop():
                    gpu.matrix.multiply_matrix(matrix)
                    if (surface := draw(max(view_distance, 1e-6))) is not None:
                        drawn.append((matrix, *surface))
    gpu.state.depth_test_set(depth_test)
    gpu.state.blend_set("ALPHA")
    x, y, width, height = gpu.state.viewport_get()
    for matrix, batch, alpha, display_colors in drawn:
        shader = blend_shader(alpha is None)
        shader.bind()
        shader.uniform_float("modelView", view @ matrix)
        shader.uniform_float("projection", projection)
        shader.uniform_float("origin", (x, y))
        shader.uniform_float("extent", (width, height))
        shader.uniform_int("displayColors", int(display_colors))
        shader.uniform_sampler("layers", colors)
        if alpha is not None:
            shader.uniform_float("alpha", alpha)
        batch.draw(shader)


GHOST_BASE = (0.42, 0.72, 0.22, 0.30)     # Union and Intersection: the first body (green) ...
GHOST_TOOL = (0.16, 0.34, 1.0, 0.30)      # ... and the others (blue)
GHOST_REMOVED = (0.95, 0.20, 0.16, 0.30)  # Cut: the cutters


def draw_ghosts(region, view_distance, ghosts, scale, *, wireframe=False, show_edges=True):
    """The bodies of a Boolean over its preview, see-through, each group in one colour. `ghosts`: (color, [(matrix,
    geometry)]) groups. Each group is blended by itself: draw_blended gives a pixel the mean colour of all its layers,
    hidden ones included, and the colours would run into each other. Call it with the edges' projection, pulled
    towards the viewer: the bodies' faces lie exactly on the result's, and would flicker."""
    for color, bodies in ghosts:
        line = (*color[:3], 0.8) if wireframe else (*(0.45 * value for value in color[:3]), 0.75)
        if not wireframe:
            draw_blended(region, view_distance, [
                (matrix, lambda gather, matrix=matrix, model=model: model.draw_surfaces(
                    model.vertices, color, (), False, matrix=matrix, gather=gather))
                for matrix, model in bodies if model.triangles])
        if show_edges:
            for matrix, model in bodies:
                with gpu.matrix.push_pop():
                    gpu.matrix.multiply_matrix(matrix)
                    model.prepare_edge_batches()
                    for key in ("edges", "transitions", "junctions"):
                        if model.batches.get(key) is not None:
                            model.draw_lines(key, None, line, 1.2 * scale)


_matcap_shader = None
_matcaps = {}          # MatCap file path -> (diffuse GPUTexture, specular GPUTexture or None)
MATCAP_BASE = (0.8, 0.8, 0.8)   # Blender's default material colour, which its MatCap shading multiplies
_matcap_loading = set()


def matcap_shader():
    global _matcap_shader
    if _matcap_shader is None:
        interface = gpu.types.GPUStageInterfaceInfo("cad_matcap_interface")
        interface.smooth("VEC3", "viewPosition")
        interface.smooth("VEC3", "viewNormal")
        interface.smooth("VEC4", "vertexColor")
        interface.smooth("FLOAT", "pickedFace")
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant("MAT4", "modelView")
        info.push_constant("MAT4", "projection")
        info.push_constant("MAT4", "normalMatrix")
        info.push_constant("INT", "perspective")
        info.push_constant("INT", "flip")
        info.push_constant("INT", "specular")
        info.push_constant("FLOAT", "gather")
        info.sampler(0, "FLOAT_2D", "matcap")
        info.sampler(1, "FLOAT_2D", "matcapSpecular")
        info.vertex_in(0, "VEC3", "pos")
        info.vertex_in(1, "VEC3", "nor")
        info.vertex_in(2, "VEC4", "color")
        info.vertex_in(3, "FLOAT", "picked")
        info.vertex_out(interface)
        info.fragment_out(0, "VEC4", "fragColor")
        info.vertex_source(MATCAP_VERTEX)
        info.fragment_source(GATHERED + MATCAP_FRAGMENT)
        _matcap_shader = gpu.shader.create_from_info(info)
    return _matcap_shader


def matcap_layers(path):
    """The diffuse and specular layers of a MatCap EXR as RGBA float rows, bottom row first, or None.
    Blender's own image loader gives only the first layer of these multilayer files."""
    try:
        import OpenImageIO as oiio
        import numpy as np
    except ImportError:
        return None
    image = oiio.ImageInput.open(path)
    if image is None:
        return None
    try:
        spec = image.spec()
        pixels = image.read_image(0, 0, 0, spec.nchannels, "float")
    finally:
        image.close()
    if pixels is None:
        return None
    names = list(spec.channelnames)

    def layer(prefix):
        picks = [names.index(f"{prefix}{channel}") if f"{prefix}{channel}" in names else None for channel in "RGBA"]
        if any(index is None for index in picks[:3]):
            return None
        rgba = np.ones((spec.height, spec.width, 4), dtype=np.float32)
        for slot, index in enumerate(picks):
            if index is not None:
                rgba[:, :, slot] = pixels[:, :, index]
        return np.ascontiguousarray(rgba[::-1])

    diffuse = layer("diffuse.")
    if diffuse is None:
        diffuse = layer("")
    return (diffuse, layer("specular.")) if diffuse is not None else None


def _texture(rows):
    height, width = rows.shape[:2]
    return gpu.types.GPUTexture((width, height), format="RGBA16F",
                                data=gpu.types.Buffer("FLOAT", rows.size, rows.ravel().tolist()))


def _load_matcap(path):
    """Copy a MatCap image into GPU textures of our own (a timer: blend data cannot change while drawing)."""
    import bpy

    _matcap_loading.discard(path)
    try:
        layers = matcap_layers(path)
    except Exception:
        layers = None
    if layers is not None:
        try:
            diffuse, specular = layers
            _matcaps[path] = _texture(diffuse), (_texture(specular) if specular is not None else None)
        except Exception:
            layers = None
    if layers is None:
        try:
            image = bpy.data.images.load(path, check_existing=False)
        except RuntimeError:
            _matcaps[path] = None
            return None
        try:
            # image.size/pixels stay empty for a freshly loaded EXR; the GPU upload reads the file itself
            source = gpu.texture.from_image(image)
            _matcaps[path] = gpu.types.GPUTexture((source.width, source.height), format="RGBA16F",
                                                  data=source.read()), None
        except Exception:
            _matcaps[path] = None
        finally:
            bpy.data.images.remove(image)
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()
    return None


def surface_lighting():
    """('MATCAP', texture, flip), ('FLAT',) or ('STUDIO',): how the viewport's Solid shading lights bodies."""
    import bpy

    space = bpy.context.space_data
    shading = getattr(space, "shading", None)
    if shading is None or shading.type != "SOLID":
        return ("STUDIO",)
    if shading.light == "FLAT":
        return ("FLAT",)
    if shading.light != "MATCAP":
        return ("STUDIO",)
    light = next((item for item in bpy.context.preferences.studio_lights
                  if item.type == "MATCAP" and item.name == shading.studio_light), None)
    if light is None or not light.path:
        return ("STUDIO",)
    if light.path not in _matcaps:
        if light.path not in _matcap_loading:
            _matcap_loading.add(light.path)
            bpy.app.timers.register(lambda path=light.path: _load_matcap(path), first_interval=0)
        return ("STUDIO",)
    texture = _matcaps[light.path]
    if texture is None:
        return ("STUDIO",)
    return "MATCAP", texture, bool(getattr(shading, "use_matcap_flip", False)), light.path


STUDIO_LIGHT = np.array(Vector((0.3, -0.5, 0.8)).normalized(), dtype=np.float32)   # in world axes


def studio_turn(matrix):
    """The part of an object's matrix that turns its normals into world axes, rounded so it can key a batch:
    moving a body changes nothing, turning it does."""
    if matrix is None:
        return (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
    turn = matrix.to_3x3().inverted_safe().transposed()
    size = max(row.length for row in turn) or 1.0
    return tuple(tuple(round(value / size, 4) + 0.0 for value in row) for row in turn)


def studio_brightness(normals, turn, solid):
    """Studio light per normal. The light stands still in the world: read in a body's own axes, a body drawn on a
    vertical sketch plane or turned as a copy had its top as dark as its underside."""
    world = np.asarray(normals, dtype=np.float32).reshape((-1, 3)) @ np.array(turn, dtype=np.float32).T
    lengths = np.linalg.norm(world, axis=1)
    facing = (world @ STUDIO_LIGHT) / np.where(lengths > 1e-12, lengths, 1.0)
    return 0.62 + 0.38 * (np.maximum(facing, 0.0) if solid else np.abs(facing))


def outline_shader():
    global _outline_shader
    if _outline_shader is None:
        interface = gpu.types.GPUStageInterfaceInfo("cad_outline_interface")
        interface.smooth("VEC2", "uv")
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant("VEC4", "color")
        info.push_constant("FLOAT", "radius")
        info.sampler(0, "FLOAT_2D", "mask")
        info.vertex_in(0, "VEC2", "position")
        info.vertex_out(interface)
        info.fragment_out(0, "VEC4", "fragColor")
        info.vertex_source("void main()\n{\n  uv = position * 0.5 + 0.5;\n  gl_Position = vec4(position, 0.0, 1.0);\n}\n")
        info.fragment_source(OUTLINE_FRAGMENT)
        _outline_shader = gpu.shader.create_from_info(info)
    return _outline_shader


def screen_target(targets, region, name, format, *, depth=True):
    """(framebuffer, texture) of the region's size, kept in `targets`. Not a GPUOffScreen: making one unbinds the
    viewport, and everything drawn after it in that redraw is lost."""
    key = region.as_pointer(), name
    size = region.width, region.height
    target = targets.get(key)
    if target is None or target[0] != size:
        color = gpu.types.GPUTexture(size, format=format)
        buffer = gpu.types.GPUTexture(size, format="DEPTH_COMPONENT32F") if depth else None
        framebuffer = gpu.types.GPUFrameBuffer(depth_slot=buffer, color_slots=(color,))
        target = targets[key] = size, framebuffer, color, buffer
    return target[1:3]


def silhouette_mask(region, drawables):
    """Render the selected bodies (1) and every other body (0) as flat coverage with depth, so only the
    outer silhouette of what is selected and visible remains; cutouts and other inner contours vanish."""
    target, mask = screen_target(_outline_targets, region, "mask", "RGBA8")
    view = gpu.matrix.get_model_view_matrix()
    projection = gpu.matrix.get_projection_matrix()
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    with target.bind():
        framebuffer = gpu.state.active_framebuffer_get()
        framebuffer.clear(color=(0.0, 0.0, 0.0, 0.0), depth=1.0)
        gpu.state.depth_test_set("LESS_EQUAL")
        gpu.state.depth_mask_set(True)
        gpu.state.blend_set("NONE")
        with gpu.matrix.push_pop(), gpu.matrix.push_pop_projection():
            gpu.matrix.load_matrix(view)
            gpu.matrix.load_projection_matrix(projection)
            for matrix, geometry, vertices, outlined in drawables:
                with gpu.matrix.push_pop():
                    gpu.matrix.multiply_matrix(matrix)
                    batch = geometry.mask_batch(shader, vertices)
                    shader.bind()
                    shader.uniform_float("color", (1.0, 1.0, 1.0, 1.0) if outlined else (0.0, 0.0, 0.0, 0.0))
                    batch.draw(shader)
    return mask


def draw_silhouette_outline(mask, color, scale):
    """Draw `color` just outside the mask's covered pixels, about 2 px x UI scale wide."""
    shader = outline_shader()
    quad = batch_for_shader(shader, "TRIS", {"position": ((-1, -1), (1, -1), (1, 1), (-1, -1), (1, 1), (-1, 1))})
    gpu.state.depth_test_set("NONE")
    gpu.state.depth_mask_set(False)
    gpu.state.blend_set("ALPHA")
    with gpu.matrix.push_pop(), gpu.matrix.push_pop_projection():
        gpu.matrix.load_identity()
        gpu.matrix.load_projection_matrix(gpu.matrix.get_projection_matrix().Identity(4))
        shader.bind()
        shader.uniform_float("color", color)
        shader.uniform_float("radius", 2.0 * scale)
        shader.uniform_sampler("mask", mask)
        quad.draw(shader)


NORMAL_FRAGMENT = """
void main()
{
  vec3 N = normalize(viewNormal);
  if (!gl_FrontFacing) {
    N = -N;
  }
  /* The normal's z is rebuilt from x and y, its sign travels with the body number. */
  fragColor = vec4(N.xy, viewDepth, N.z < 0.0 ? -body : body);
}
"""

# Reads the texture NORMAL_FRAGMENT writes. The view depth is stored as it is: taken back from the depth buffer it
# is too coarse for occlusion a few millimetres deep in a big scene.
CAVITY_LIBRARY = """
vec3 surface_normal(vec4 surface)
{
  return vec3(surface.xy, sqrt(max(0.0, 1.0 - dot(surface.xy, surface.xy))) * sign(surface.a));
}

vec3 view_position(ivec2 pixel, float z)
{
  vec2 screen = (vec2(pixel) + 0.5) / vec2(textureSize(surfaces, 0)) * 2.0 - 1.0;
  float w = projection[2][3] * z + projection[3][3];
  return vec3((screen.x * w - projection[2][0] * z - projection[3][0]) / projection[0][0],
              (screen.y * w - projection[2][1] * z - projection[3][1]) / projection[1][1], z);
}
"""

# Blender's World Space cavity (Workbench, after the Alchemy ambient obscurance): r = occlusion, g = edges.
# Blender hides the noise by adding up redraws; here 4 x 4 pixels share out the directions and CAVITY_FRAGMENT
# averages them, so the picture is clean from the first redraw.
OCCLUSION_FRAGMENT = CAVITY_LIBRARY + """
void main()
{
  ivec2 size = textureSize(surfaces, 0);
  ivec2 pixel = ivec2(gl_FragCoord.xy);
  vec4 surface = texelFetch(surfaces, pixel, 0);
  if (surface.a == 0.0) {
    discard;
  }
  vec3 position = view_position(pixel, surface.z);
  vec3 N = surface_normal(surface);
  float w = projection[2][3] * position.z + projection[3][3];
  vec2 reach = 0.5 * reachDistance * vec2(projection[0][0], projection[1][1]) / w * vec2(size);
  int cell = (pixel.x & 3) + 4 * (pixel.y & 3);
  float turn = (float((cell * 7) & 15) + 0.5) / 16.0;
  float shift = (float((cell * 11 + 5) & 15) + 0.5) / 16.0;
  float occlusion = 0.0;
  float edges = 0.0;
  for (int i = 0; i < samples; i++) {
    float angle = 6.2831853 * turn + 2.3999632 * float(i);
    float radius = (float(i) + shift) / float(samples);
    ivec2 other = ivec2(floor(gl_FragCoord.xy + vec2(cos(angle), sin(angle)) * radius * reach));
    if (other == pixel || any(lessThan(other, ivec2(0))) || any(greaterThanEqual(other, size))) {
      continue;
    }
    vec4 hit = texelFetch(surfaces, other, 0);
    bool background = hit.a == 0.0;
    vec3 direction = view_position(other, background ? position.z : hit.z) - position;
    if (background) {
      direction.z -= reachDistance;
    }
    float far = length(direction);
    float height = dot(direction, N);
    float bias = 0.05 * far + 0.0001 * min(1.0, reachDistance);
    float weight = 1.0 / max(far * (1.0 + far * far * attenuation), 1e-12);
    if (height > bias) {
      occlusion += height * weight;
    }
    else if (-height > bias) {
      edges -= height * weight;
    }
  }
  fragColor = vec4(occlusion, edges, 0.0, 0.0) / float(samples);
}
"""

CAVITY_FRAGMENT = CAVITY_LIBRARY + """
float soft_clamp(float curvature, float control)
{
  return curvature < 0.5 / control ? curvature * (1.0 - curvature * control) : 0.25 / control;
}

vec4 neighbour(ivec2 pixel)
{
  return texelFetch(surfaces, clamp(pixel, ivec2(0), textureSize(surfaces, 0) - 1), 0);
}

float screen_curvature(ivec2 pixel, vec4 center)
{
  vec4 up = neighbour(pixel + ivec2(0, step));
  vec4 down = neighbour(pixel - ivec2(0, step));
  vec4 right = neighbour(pixel + ivec2(step, 0));
  vec4 left = neighbour(pixel - ivec2(step, 0));
  /* Like Blender's screen-space curvature: nothing across the outline of a body. */
  float body = abs(center.a);
  if (abs(up.a) != body || abs(down.a) != body || abs(right.a) != body || abs(left.a) != body) {
    return 0.0;
  }
  float difference = (up.g - down.g) + (right.r - left.r);
  return difference < 0.0 ? -2.0 * soft_clamp(-difference, screenFactors.y)
                          : 2.0 * soft_clamp(difference, screenFactors.x);
}

/* The mean of the 4 x 4 pixels that share the directions, kept on the same surface so creases stay sharp. */
vec2 world_occlusion(ivec2 pixel, vec4 center)
{
  vec3 position = view_position(pixel, center.z);
  vec3 N = surface_normal(center);
  vec2 total = vec2(0.0);
  float weight = 0.0;
  for (int y = -2; y < 2; y++) {
    for (int x = -2; x < 2; x++) {
      ivec2 other = clamp(pixel + ivec2(x, y), ivec2(0), textureSize(surfaces, 0) - 1);
      vec4 surface = texelFetch(surfaces, other, 0);
      if (abs(surface.a) != abs(center.a) || dot(surface_normal(surface), N) < 0.9) {
        continue;
      }
      vec3 offset = view_position(other, surface.z) - position;
      if (abs(dot(offset, N)) > 0.2 * length(offset) + 0.02 * reachDistance) {
        continue;
      }
      total += texelFetch(occlusion, other, 0).rg;
      weight += 1.0;
    }
  }
  return total / max(weight, 1.0);
}

void main()
{
  ivec2 pixel = ivec2(uv * vec2(textureSize(surfaces, 0)));
  vec4 center = texelFetch(surfaces, pixel, 0);
  if (center.a == 0.0) {
    discard;
  }
  float factor = 1.0;
  if (screenFactors.x > 0.0) {
    factor += screen_curvature(pixel, center);
  }
  if (reachDistance > 0.0) {
    vec2 world = world_occlusion(pixel, center);
    factor *= (1.0 - clamp(world.r * worldFactors.y, 0.0, 1.0)) * (1.0 + world.g * worldFactors.x);
  }
  /* Blender multiplies the colour by this factor; alpha blending black darkens a valley by exactly that much,
     white lightens a ridge. */
  fragColor = factor < 1.0 ? vec4(0.0, 0.0, 0.0, 1.0 - max(factor, 0.0))
                           : vec4(1.0, 1.0, 1.0, min(1.0, factor - 1.0) * 0.5);
  /* An ordinary mesh in front of the body keeps its own look. The body is pulled forward a little, so rounding
     far from the scene's origin cannot hide the shading behind the body's own fill. */
  float w = projection[2][3] * center.z + projection[3][3];
  float z = center.z + 0.002 * w / projection[1][1];
  float depth = (projection[2][2] * z + projection[3][2]) / (projection[2][3] * z + projection[3][3]) * 0.5 + 0.5;
  gl_FragDepth = clamp(depth - 0.000001, 0.0, 1.0);
}
"""

SCREEN_VERTEX = "void main()\n{\n  uv = position * 0.5 + 0.5;\n  gl_Position = vec4(position, 0.0, 1.0);\n}\n"
CAVITY_SAMPLES = 64   # per pixel; the 4 x 4 average multiplies them by 16
CAVITY_BODIES = 1 << 20   # body numbers a 32-bit float tells apart with room to spare

_normal_shader = None
_occlusion_shader = None
_cavity_shader = None
_cavity_targets = {}


def normal_shader():
    global _normal_shader
    if _normal_shader is None:
        interface = gpu.types.GPUStageInterfaceInfo("cad_normal_interface")
        interface.smooth("VEC3", "viewNormal")
        interface.smooth("FLOAT", "viewDepth")
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant("MAT4", "modelView")
        info.push_constant("MAT4", "projection")
        info.push_constant("MAT4", "normalMatrix")
        info.push_constant("FLOAT", "body")
        info.vertex_in(0, "VEC3", "pos")
        info.vertex_in(1, "VEC3", "nor")
        info.vertex_out(interface)
        info.fragment_out(0, "VEC4", "fragColor")
        info.vertex_source("void main()\n{\n  viewNormal = mat3(normalMatrix) * nor;\n"
                           "  vec4 view = modelView * vec4(pos, 1.0);\n  viewDepth = view.z;\n"
                           "  gl_Position = projection * view;\n}\n")
        info.fragment_source(NORMAL_FRAGMENT)
        _normal_shader = gpu.shader.create_from_info(info)
    return _normal_shader


def occlusion_shader():
    global _occlusion_shader
    if _occlusion_shader is None:
        interface = gpu.types.GPUStageInterfaceInfo("cad_occlusion_interface")
        interface.smooth("VEC2", "uv")
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant("MAT4", "projection")
        info.push_constant("FLOAT", "reachDistance")
        info.push_constant("FLOAT", "attenuation")
        info.push_constant("INT", "samples")
        info.sampler(0, "FLOAT_2D", "surfaces")
        info.vertex_in(0, "VEC2", "position")
        info.vertex_out(interface)
        info.fragment_out(0, "VEC4", "fragColor")
        info.vertex_source(SCREEN_VERTEX)
        info.fragment_source(OCCLUSION_FRAGMENT)
        _occlusion_shader = gpu.shader.create_from_info(info)
    return _occlusion_shader


def cavity_shader():
    global _cavity_shader
    if _cavity_shader is None:
        interface = gpu.types.GPUStageInterfaceInfo("cad_cavity_interface")
        interface.smooth("VEC2", "uv")
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant("MAT4", "projection")
        info.push_constant("VEC2", "screenFactors")
        info.push_constant("VEC2", "worldFactors")
        info.push_constant("FLOAT", "reachDistance")
        info.push_constant("INT", "step")
        info.sampler(0, "FLOAT_2D", "surfaces")
        info.sampler(1, "FLOAT_2D", "occlusion")
        info.vertex_in(0, "VEC2", "position")
        info.vertex_out(interface)
        info.fragment_out(0, "VEC4", "fragColor")
        info.depth_write("ANY")
        info.vertex_source(SCREEN_VERTEX)
        info.fragment_source(CAVITY_FRAGMENT)
        _cavity_shader = gpu.shader.create_from_info(info)
    return _cavity_shader


def cavity_settings(context):
    """(world, screen) when the viewport's Solid shading has Cavity on, else None. `world` is (ridge, valley,
    distance, attenuation, samples) of World Space, `screen` the (ridge, valley) shader controls of Screen Space;
    the part that Type leaves out is None."""
    shading = getattr(context.space_data, "shading", None)
    if shading is None or shading.type != "SOLID" or not shading.show_cavity:
        return None
    world = screen = None
    if shading.cavity_type in {"WORLD", "BOTH"}:
        display = context.scene.display
        ridge, valley = shading.cavity_ridge_factor, shading.cavity_valley_factor
        if display.matcap_ssao_distance > 0 and (ridge > 0 or valley > 0):
            world = (ridge, valley, display.matcap_ssao_distance, display.matcap_ssao_attenuation,
                     min(display.matcap_ssao_samples, CAVITY_SAMPLES))
    if shading.cavity_type in {"SCREEN", "BOTH"}:
        ridge, valley = shading.curvature_ridge_factor, shading.curvature_valley_factor
        if ridge > 0 or valley > 0:
            screen = 0.5 / max(ridge * ridge, 1e-4), 0.7 / max(valley * valley, 1e-4)
    return (world, screen) if world or screen else None


def draw_cavity(region, drawables, settings, pixel=1.0):
    """Blender's Cavity over the CAD bodies: render their view normals, depths and body numbers, find the World
    Space occlusion (also between bodies), then darken valleys and lighten ridges in the viewport."""
    world, _ = settings
    target, surfaces = screen_target(_cavity_targets, region, "surfaces", "RGBA32F")
    view = gpu.matrix.get_model_view_matrix()
    projection = gpu.matrix.get_projection_matrix()
    shader = normal_shader()
    with target.bind():
        framebuffer = gpu.state.active_framebuffer_get()
        framebuffer.clear(color=(0.0, 0.0, 0.0, 0.0), depth=1.0)
        gpu.state.depth_test_set("LESS_EQUAL")
        gpu.state.depth_mask_set(True)
        gpu.state.blend_set("NONE")
        with gpu.matrix.push_pop(), gpu.matrix.push_pop_projection():
            gpu.matrix.load_matrix(view)
            gpu.matrix.load_projection_matrix(projection)
            for body, (matrix, geometry, vertices) in enumerate(drawables):
                with gpu.matrix.push_pop():
                    gpu.matrix.multiply_matrix(matrix)
                    model_view = gpu.matrix.get_model_view_matrix()
                    batch = geometry.normal_batch(shader, vertices)
                    shader.bind()
                    shader.uniform_float("modelView", model_view)
                    shader.uniform_float("projection", projection)
                    shader.uniform_float("normalMatrix", model_view.to_3x3().inverted_safe().transposed().to_4x4())
                    shader.uniform_float("body", float(body % CAVITY_BODIES + 1))
                    batch.draw(shader)
    occlusion = surfaces
    if world:
        target, occlusion = screen_target(_cavity_targets, region, "occlusion", "RG16F", depth=False)
        with target.bind():
            gpu.state.active_framebuffer_get().clear(color=(0.0, 0.0, 0.0, 0.0))
            draw_occlusion(surfaces, projection, world)
    composite_cavity(surfaces, occlusion, projection, settings, pixel)


def draw_occlusion(surfaces, projection, world):
    """World Space cavity of the bodies in `surfaces`, into the bound framebuffer."""
    shader = occlusion_shader()
    gpu.state.depth_test_set("NONE")
    gpu.state.depth_mask_set(False)
    gpu.state.blend_set("NONE")
    shader.bind()
    shader.uniform_float("projection", projection)
    shader.uniform_float("reachDistance", world[2])
    shader.uniform_float("attenuation", world[3])
    shader.uniform_int("samples", world[4])
    shader.uniform_sampler("surfaces", surfaces)
    screen_quad(shader).draw(shader)


def composite_cavity(surfaces, occlusion, projection, settings, pixel=1.0):
    """Darken valleys and lighten ridges of the bodies in `surfaces` over the bound framebuffer."""
    world, screen = settings
    shader = cavity_shader()
    gpu.state.depth_test_set("LESS_EQUAL")
    gpu.state.depth_mask_set(False)
    gpu.state.blend_set("ALPHA")
    shader.bind()
    shader.uniform_float("projection", projection)
    shader.uniform_float("screenFactors", screen or (0.0, 0.0))
    shader.uniform_float("worldFactors", world[:2] if world else (0.0, 0.0))
    shader.uniform_float("reachDistance", world[2] if world else 0.0)
    shader.uniform_int("step", max(1, round(pixel)))
    shader.uniform_sampler("surfaces", surfaces)
    shader.uniform_sampler("occlusion", occlusion)
    screen_quad(shader).draw(shader)


def screen_quad(shader):
    return batch_for_shader(shader, "TRIS", {"position": ((-1, -1), (1, -1), (1, 1), (-1, -1), (1, 1), (-1, 1))})


def free_outline_targets():
    _cavity_targets.clear()
    _transparent_targets.clear()
    _outline_targets.clear()


def circle_center(path):
    """The center of an edge's points when they run along a circle for about half a turn or more, else None."""
    if len(path) < 5:
        return None
    a, b, c = path[0], path[len(path) // 3], path[2 * len(path) // 3]
    ab, ac = b - a, c - a
    normal = ab.cross(ac)
    if normal.length_squared <= 1e-12 * ab.length_squared * ac.length_squared:
        return None
    center = a + (ac.length_squared * normal.cross(ab) + ab.length_squared * ac.cross(normal)) / (
        2 * normal.length_squared)
    radius = (a - center).length
    normal.normalize()
    # Points are float32: the allowance grows with their distance from the origin.
    tolerance = max(1e-4 * radius, 1e-6 * max(map(abs, center)))
    if any(abs((point - center).length - radius) > tolerance or abs((point - center).dot(normal)) > tolerance
           for point in path):
        return None
    turn = sum(2 * asin(min(1.0, (end - start).length / (2 * radius))) for start, end in pairwise(path))
    return center if turn >= 0.95 * pi else None


SMOOTH_EDGE_COS = cos(radians(1))


class Geometry:
    def __init__(self, result, scale):
        self.vertices = [Vector(point) / scale for point in result.get("vertices", ())]
        self.triangles = result.get("triangles", ())
        self.faces = result.get("face_indices", ())
        self.surface_normals = result.get("surface_normals", ())
        self.surface_curvatures = result.get("surface_curvatures", ())
        self.types = result.get("surface_types", ())
        self.face_edges = result.get("face_edges", ())
        self.boundary_loops = {}
        for entries in result.get("boundary_loops", ()):
            loop = frozenset(entries)
            self.boundary_loops.update(dict.fromkeys(loop, loop))
        self.inner_loops = {}
        for entries in result.get("inner_loops", ()):
            loop = frozenset(entries)
            for edge in loop:
                self.inner_loops.setdefault(edge, loop)
        self.deflection = result.get("preview_deflection", 0) / scale
        self.cylinder = result.get("cylinder")
        self.solid_count = result.get("solid_count", 0)
        self.fillet_edges = set(result.get("fillet_edges", ()))
        self.seam_edges = set(result.get("seam_edges", ()))
        self.transitions = set(result.get("transition_edges", ()))
        self.junctions = set(result.get("junction_edges", ()))
        self.fillet_faces = set(result["fillet_faces"]) if "fillet_faces" in result else None
        self.edge_links = {}
        for first, second in result.get("edge_links", ()):
            self.edge_links.setdefault(first, []).append(second)
            self.edge_links.setdefault(second, []).append(first)
        self.edges = [[Vector(point) / scale for point in edge] for edge in result["edges"]]
        self.points = [Vector(point) / scale for point in result["points"]]
        # Corner points a Bevel Corner rounded off: shown (and picked) only while their curve is selected.
        self.bevelled = set(result.get("bevelled", ()))
        self.batches = {}
        self.surface_shading = None
        self.shading_arrays = None
        self.region_anchors = {}
        self.circles = None
        self.blend_normals = {}
        self.silhouette_data = None
        self.silhouette_view = None
        self.edge_projection_stamp = None
        self.edge_projections = {}
        self.snap_midpoint_matrix = None
        self.snap_midpoints = {}
        self.reflection = None
        self.pivot = Vector()   # what X-ray sorts the bodies by, in the space of `vertices`
        self.welds = []         # (reflection, tolerance, joined twin or None), the newest last
        self.vertex_array = None
        self.light_variants = 3   # colourings kept for other placements and lights, besides the one drawn

    def for_copies(self, count):
        """The same mesh to be drawn `count` times under different matrices. The buffers are shared; every turned
        copy keeps its own lit colours instead of pushing out the others' on each redraw."""
        shared = copy.copy(self)
        shared.batches = dict(self.batches)
        shared.light_variants = count + 3
        return shared

    def welded(self, reflection, reach):
        """This mesh reflected and joined to itself at the mirror plane, or None when it does not touch the plane.

        `reflection` is a 4x4 numpy matrix in the space of `vertices`. Both halves are then drawn under one matrix
        and share the very same points along the plane, so no background pixel shows between them: a mirror body
        meshed on its own has other points along a rounded seam, and another matrix rounds even equal points
        differently. Points nearer to the plane than `reach` count as lying on it. Faces, edges and points keep
        their numbers."""
        if not self.triangles:
            return None
        for item in self.welds:
            if np.abs(item[0] - reflection).max() <= item[1]:
                return item[2]
        turn, shift = reflection[:3, :3], reflection[:3, 3]

        def reflected(points):
            if points is self.vertices:
                if self.vertex_array is None:
                    self.vertex_array = np.asarray(points, dtype=np.float64).reshape((-1, 3))
                flat = self.vertex_array
            else:
                flat = np.asarray(points, dtype=np.float64).reshape((-1, 3))
            turned = flat @ turn.T + shift
            return turned, np.linalg.norm(turned - flat, axis=1) <= 2 * reach

        vertices, seam = reflected(self.vertices)
        if not seam.any():
            self.welds = [*self.welds[-3:], (reflection.copy(), reach * .1, None)]
            return None

        def joined(points):
            turned, on_plane = reflected(points)
            return [point if stays else Vector(other)
                    for point, stays, other in zip(points, on_plane.tolist(), turned.tolist())]

        if self.surface_shading is None:
            self.surface_shading = self.surface_buffers(self.vertices)
        _, faces, normals, triangles, sources = self.surface_shading
        twin = copy.copy(self)
        for name in ("tree", "bounds", "smooth_edges"):   # cached for the points of this half
            twin.__dict__.pop(name, None)
        twin.vertices = [point if stays else Vector(other)
                         for point, stays, other in zip(self.vertices, seam.tolist(), vertices.tolist())]
        twin.edges = [joined(edge) for edge in self.edges]
        twin.points = joined(self.points)
        # A reflection turns the triangles inside out: turn them back, as in mirrored().
        twin.triangles = [(a, c, b) for a, b, c in self.triangles]
        across = np.asarray(normals, dtype=np.float64).reshape((-1, 3)) @ np.linalg.inv(turn)
        twin.surface_shading = ([twin.vertices[index] for index in sources], faces,
                                [Vector(normal).normalized() for normal in across.tolist()],
                                [(a, c, b) for a, b, c in triangles], sources)
        twin.batches, twin.welds, twin.region_anchors, twin.blend_normals = {}, [], {}, {}
        twin.edge_projections, twin.snap_midpoints = {}, {}
        twin.shading_arrays = twin.silhouette_data = twin.silhouette_view = twin.reflection = twin.circles = None
        twin.edge_projection_stamp = twin.snap_midpoint_matrix = twin.vertex_array = None
        twin.pivot = Vector((turn @ np.array(self.pivot) + shift).tolist())
        self.welds = [*self.welds[-3:], (reflection.copy(), reach * .1, twin)]
        return twin

    def mirrored(self):
        """This mesh for drawing under a reflecting matrix, for a Live mirror of a previewed body. A reflection
        turns the triangles inside out, and MatCap, Cavity and the analysis shaders tell a face's sides by the
        winding, so the triangles are turned back. Points and exact normals are shared, nothing is meshed anew."""
        if not self.triangles:
            return self
        if self.surface_shading is None:
            self.surface_shading = self.surface_buffers(self.vertices)
        if self.reflection is None or self.reflection[0] is not self.surface_shading:
            self.prepare_edge_batches()
            positions, faces, normals, triangles, sources = self.surface_shading
            twin = copy.copy(self)
            twin.triangles = [(a, c, b) for a, b, c in self.triangles]
            twin.surface_shading = positions, faces, normals, [(a, c, b) for a, b, c in triangles], sources
            twin.batches = {key: self.batches[key] for key in ("edges", "transitions", "junctions")
                            if key in self.batches}
            twin.shading_arrays = twin.silhouette_data = twin.silhouette_view = twin.reflection = None
            self.reflection = self.surface_shading, twin
        return self.reflection[1]

    @cached_property
    def tree(self):
        return BVHTree.FromPolygons(self.vertices, self.triangles, all_triangles=True) if self.triangles else None

    @cached_property
    def bounds(self):
        points = self.vertices or [point for edge in self.edges for point in edge]
        return [(min(axis), max(axis)) for axis in zip(*points)]

    def view_extent(self, obj, direction):
        if not self.vertices:
            return 0.0
        local = obj.matrix_world.to_3x3().transposed() @ direction
        return sum(component * extent[component >= 0] for component, extent in zip(local, self.bounds))

    def line_vertices(self, edge_index):
        return [point for segment in pairwise(self.edges[edge_index - 1]) for point in segment]

    def tangent_chain(self, edge):
        connected = {edge}
        remaining = [edge]
        while remaining:
            for other in self.edge_links.get(remaining.pop(), ()):
                if other not in connected:
                    connected.add(other)
                    remaining.append(other)
        return connected

    def nearest_edge_segment(self, edge, near):
        segments = [(a, b) for a, b in pairwise(self.edges[edge - 1]) if a != b]
        return min(segments, key=lambda pair: distance_to_segment(near, *pair))

    def edge_position(self, edge, near):
        a, b = self.nearest_edge_segment(edge, near)
        return a.lerp(b, segment_fraction(near, a, b)), (b - a).normalized()

    def blend_normal(self, edge, near):
        key = edge, tuple(near)
        if key not in self.blend_normals:
            a, b = self.nearest_edge_segment(edge, near)
            vertex_ids = {index for index, vertex in enumerate(self.vertices) if vertex == a or vertex == b}
            normals = {}
            for indices, face in zip(self.triangles, self.faces):
                if len(vertex_ids.intersection(indices)) == 2:
                    p, q, r = (self.vertices[index] for index in indices)
                    normal = (q - p).cross(r - p)
                    if normal.length_squared:
                        normals[face] = normal.normalized()
            self.blend_normals[key] = tuple(normals.values())
        return self.blend_normals[key]

    def edge_concave(self, edge, near):
        """Whether the solid's faces meet inward at the edge near `near` (a shaft into a wall), from the
        triangles on both sides of the edge's nearest segment: one face's far corner lies in front of the other."""
        a, b = self.nearest_edge_segment(edge, near)
        vertex_ids = {index for index, vertex in enumerate(self.vertices) if vertex == a or vertex == b}
        sides = {}
        for indices, face in zip(self.triangles, self.faces):
            if len(vertex_ids.intersection(indices)) == 2 and face not in sides:
                p, q, r = (self.vertices[index] for index in indices)
                normal = (q - p).cross(r - p)
                far = next(self.vertices[index] for index in indices if index not in vertex_ids)
                if normal.length_squared:
                    sides[face] = normal.normalized(), far
        if len(sides) != 2:
            return False
        (n1, f1), (n2, f2) = sides.values()
        return n1.dot(f2 - a) + n2.dot(f1 - a) > 0

    @cached_property
    def smooth_edges(self):
        """Edges whose two faces run on into each other (a flat side into a rounded end): the exact surface normals
        agree along the edge, so a Fillet or Chamfer has nothing to cut there."""
        sides = {}
        for face, edges in enumerate(self.face_edges, 1):
            for edge in edges:
                if edge in self.fillet_edges:
                    sides.setdefault(edge, set()).add(face)
        sides = {edge: faces for edge, faces in sides.items()
                 if len(faces) == 2 and max(faces) <= len(self.surface_normals) and edge <= len(self.edges)}
        wanted = {tuple(point) for edge in sides for point in self.edges[edge - 1]}
        numbers = {}
        for number, vertex in enumerate(self.vertices):
            if (key := tuple(vertex)) in wanted:
                numbers.setdefault(key, []).append(number)
        normals = {face: dict(self.surface_normals[face - 1]) for faces in sides.values() for face in faces}

        def normal_at(face, point):
            return next((Vector(normals[face][number]) for number in numbers.get(tuple(point), ())
                         if number in normals[face]), None)

        smooth = set()
        for edge, (first, second) in sides.items():
            pairs = [(a, b) for point in self.edges[edge - 1]
                     if (a := normal_at(first, point)) is not None and (b := normal_at(second, point)) is not None]
            if pairs and all(a.dot(b) >= SMOOTH_EDGE_COS * a.length * b.length for a, b in pairs):
                smooth.add(edge)
        return smooth

    def region_anchor(self, face):
        if face not in self.region_anchors:
            triangles = []
            for (i, j, k), index in zip(self.triangles, self.faces):
                if index == face:
                    a, b, c = self.vertices[i], self.vertices[j], self.vertices[k]
                    weight = (b - a).cross(c - a).length
                    if weight:
                        triangles.append((a, b, c, weight, (a + b + c) / 3))
            if not triangles:
                return None
            center = sum((weight * centroid for _, _, _, weight, centroid in triangles), Vector((0, 0, 0)))
            center /= sum(item[3] for item in triangles)
            if not any((closest_point_on_tri(center, a, b, c) - center).length < 1e-7
                       for a, b, c, _, _ in triangles):
                center = max(triangles, key=lambda item: item[3])[-1]
            self.region_anchors[face] = center
        return self.region_anchors[face]

    def circle_centers(self):
        """Centers (local) of the round edges: whole circles and arcs of about half a turn or more."""
        if self.circles is None:
            found = (circle_center(path) for index, path in enumerate(self.edges, 1) if index not in self.seam_edges)
            self.circles = list({tuple(round(value, 6) for value in center): center
                                 for center in found if center is not None}.values())
        return self.circles

    def face_normal(self, face):
        """The face's mean normal (its vector area): the normal of a flat face, the average one of a curved face."""
        total = Vector((0, 0, 0))
        for (i, j, k), index in zip(self.triangles, self.faces):
            if index == face:
                a, b, c = self.vertices[i], self.vertices[j], self.vertices[k]
                total += (b - a).cross(c - a)
        return total.normalized() if total.length_squared > 1e-18 else Vector((0, 0, 0))

    def extrusion_normal(self, face):
        """The mean normal a curved face extrudes along, or None when the face wraps around: a band round a cylinder
        or a ball extrudes along its normals (the engine's extrusion_normal / is_band)."""
        total, area = Vector((0, 0, 0)), 0.0
        for (i, j, k), index in zip(self.triangles, self.faces):
            if index == face:
                a, b, c = self.vertices[i], self.vertices[j], self.vertices[k]
                piece = (b - a).cross(c - a)
                total += piece
                area += piece.length
        edges = [edge for edge in self.face_edges[face - 1] if 1 <= edge <= len(self.edges)]
        band = any(edge in self.seam_edges for edge in edges) and all(len(self.edges[edge - 1]) for edge in edges)
        return total.normalized() if area and total.length > (0.5 if band else 0.15) * area else None

    def anchor_normal(self, face):
        """The normal at the face's anchor point, for faces with no direction of their own."""
        anchor, best = self.region_anchor(face), None
        for (i, j, k), index in zip(self.triangles, self.faces):
            if index == face:
                a, b, c = self.vertices[i], self.vertices[j], self.vertices[k]
                normal = (b - a).cross(c - a)
                distance = (closest_point_on_tri(anchor, a, b, c) - anchor).length
                if normal.length_squared > 1e-24 and (best is None or distance < best[0]):
                    best = distance, normal.normalized()
        return best[1] if best else None

    @staticmethod
    def whole_selected(selection, selected):
        return selected and not selection.index and selection.mode in {"AUTO", "BODY"}

    def draw_fill(self, selection, selected, temporary, *, transparent=False, extrusion=False, matrix=None,
                  gather=0.0):
        if self.triangles:
            vertices = self.vertices if temporary is None else temporary
            color = BODY_TINT if self.whole_selected(selection, selected) else (*BODY_COLOR, 1.0)
            if extrusion:
                color = (0.52, 0.50, 0.91, 1.0)
            if transparent:
                color = (*color[:3], 0.28)
            faces = selection.faces if selection.mode == "FACE" else ()
            return self.draw_surfaces(vertices, color, faces, temporary is not None, analysis=True, matrix=matrix,
                                      gather=gather)
        return None

    def normal_batch(self, shader, vertices=None):
        if vertices is not None:
            positions, _, normals, triangles, _ = self.surface_buffers(vertices, moving=True)
            return batch_for_shader(shader, "TRIS", {"pos": positions, "nor": normals}, indices=triangles)
        if "normals" not in self.batches:
            if self.surface_shading is None:
                self.surface_shading = self.surface_buffers(self.vertices)
            positions, _, normals, triangles, _ = self.surface_shading
            self.batches["normals"] = shader, batch_for_shader(shader, "TRIS", {"pos": positions, "nor": normals},
                                                               indices=triangles)
        return self.batches["normals"][1]

    def mask_batch(self, shader, vertices=None):
        if vertices is not None:
            return batch_for_shader(shader, "TRIS", {"pos": vertices}, indices=self.triangles)
        if "mask" not in self.batches:
            self.batches["mask"] = shader, batch_for_shader(shader, "TRIS", {"pos": self.vertices}, indices=self.triangles)
        return self.batches["mask"][1]

    def draw_details(self, selection, selected, temporary, scale, perspective, *, wireframe=False, show_edges=True,
                     outline=True):
        if temporary is not None:
            return
        whole = self.whole_selected(selection, selected)
        if show_edges or not self.triangles:
            self.draw_base_edges(whole, scale, wireframe, surface_curve=getattr(selection, "surface_curve", False))
        if self.triangles and outline and (whole or (wireframe and show_edges and not self.batches.get("edges"))):
            self.draw_outline(scale, perspective, BODY_OUTLINE if whole else WIRE_COLOR)
        if selection.mode == "EDGE" and 0 < selection.index <= len(self.edges):
            indices = selection.edges or (selection.index,)
            key = "edge", indices
            line = ([point for index in indices if 0 < index <= len(self.edges) for point in self.line_vertices(index)]
                    if key not in self.batches else None)
            if line or key in self.batches:
                self.draw_lines(key, line, SELECTED_EDGE, 3 * scale)
        if selection.mode == "FACE" and selection.faces:
            # In every mode: on a MatCap as blue as the selection, or under Zebra, the outline tells the face.
            key = "edge", ("face", selection.faces)
            boundary = {edge for face in selection.faces if 0 < face <= len(self.face_edges)
                        for edge in self.face_edges[face - 1]}
            line = ([point for index in boundary if index not in self.seam_edges for point in self.line_vertices(index)]
                    if key not in self.batches else None)
            if line or key in self.batches:
                self.draw_lines(key, line, SELECTED_FACE_OUTLINE, 2.7 * scale)
        if selection.mode == "POINT" and self.points and (selected or not self.triangles):
            self.draw_points(("points", selected), self.shown_points(selected), (0.96, 0.83, 0.46, 1) if selected else (0.93, 0.96, 1, 1), 6)
            indices = getattr(selection, "points", ()) or (selection.index,)
            if selected:
                self.draw_selected_points(indices)

    def draw_mesh_wire(self, scale):
        """The triangles the engine meshed for the viewport (Settings > Show Engine Mesh)."""
        if "mesh_wire" not in self.batches:
            pairs = set()
            for a, b, c in self.triangles:
                for first, second in ((a, b), (b, c), (c, a)):
                    pairs.add((first, second) if first < second else (second, first))
            vertices = self.vertices
            self.prepare_lines("mesh_wire", [vertices[index] for pair in pairs for index in pair])
        self.draw_lines("mesh_wire", None, (0.95, 0.55, 0.15, 0.55), 0.8 * scale)

    def shown_points(self, selected):
        if selected or not self.bevelled:
            return self.points
        return [point for index, point in enumerate(self.points, 1) if index not in self.bevelled]

    def draw_selected_points(self, indices):
        points = [self.points[index - 1] for index in indices if 0 < index <= len(self.points)]
        if points:
            self.draw_points(("point", indices), points, (1, 0.48, 0.12, 1), 12)

    def prepare_edge_batches(self):
        if "edges" not in self.batches:
            lines, transitions, junctions = [], [], []
            for index in range(1, len(self.edges) + 1):
                if index in self.seam_edges:
                    continue
                batch = junctions if index in self.junctions else transitions if index in self.transitions else lines
                batch.extend(self.line_vertices(index))
            for key, batch in (("edges", lines), ("transitions", transitions), ("junctions", junctions)):
                if batch:
                    self.prepare_lines(key, batch)
            self.batches.setdefault("edges", None)

    def draw_hidden_curve(self, whole, scale, *, surface_curve=False):
        """A curve drawn through the bodies (no depth test): a sketch on a face or behind a body stays visible."""
        if self.triangles:
            return
        self.prepare_edge_batches()
        color = SELECTED_EDGE if whole else SURFACE_CURVE_COLOR if surface_curve else CURVE_COLOR
        color = (*color[:3], color[3] * HIDDEN_CURVE_ALPHA)
        for key in ("edges", "transitions", "junctions"):
            if self.batches.get(key) is not None:
                self.draw_lines(key, None, color, (2.0 if whole else 1.3) * scale)

    def draw_base_edges(self, whole, scale, wireframe, *, surface_curve=False):
        self.prepare_edge_batches()
        for key, color, width in (
            ("edges", SELECTED_EDGE if whole and not self.triangles else (0.11, 0.15, 0.20, 0.95), 3 if whole and not self.triangles else 1.35),
            ("transitions", (0.075, 0.11, 0.15, 1), 1.55),
            ("junctions", (0.09, 0.22, 0.34, 1), 2.1),
        ):
            if self.batches.get(key) is not None:
                if surface_curve and not whole and not self.triangles:
                    color, width = SURFACE_CURVE_COLOR, 1.6
                elif not whole and not self.triangles and not wireframe:
                    color, width = CURVE_COLOR, 1.6
                elif wireframe:
                    color = BODY_OUTLINE if whole else WIRE_COLOR
                self.draw_lines(key, None, color, width * scale)

    def surface_buffers(self, vertices, *, moving=False):
        """Per (vertex, face) slots with the exact surface normal OCCT gave (or the mean of the triangle
        normals around it while the body is being moved): faces meet with hard edges."""
        cad_normals = [dict(face) for face in self.surface_normals] if not moving else []
        slots, positions, faces, triangles, normals, sources = {}, [], [], [], [], []
        fallback_normals = {}
        for (a, b, c), face in zip(self.triangles, self.faces):
            exact = cad_normals[face - 1] if 0 < face <= len(cad_normals) else {}
            triangle_normal = None
            triangle = []
            for index in (a, b, c):
                key = index, face
                slot = slots.get(key)
                if slot is None:
                    slot = slots[key] = len(positions)
                    positions.append(vertices[index])
                    faces.append(face)
                    sources.append(index)
                    direction = exact.get(index)
                    normals.append(Vector(direction) if direction is not None else None)
                if normals[slot] is None:
                    if triangle_normal is None:
                        triangle_normal = (vertices[b] - vertices[a]).cross(vertices[c] - vertices[a])
                    if slot in fallback_normals:
                        fallback_normals[slot] += triangle_normal
                    else:
                        fallback_normals[slot] = triangle_normal.copy()
                triangle.append(slot)
            triangles.append(triangle)
        for slot, normal in fallback_normals.items():
            normals[slot] = normal.normalized()
        return positions, faces, normals, triangles, sources

    def draw_analysis(self, vertices, color, moving, gather=0.0):
        """Diagnostics > Surface Analysis (zebra, curvature, draft) in place of the normal shading."""
        from . import diagnostics

        if moving:
            positions, _, normals, triangles, _ = self.surface_buffers(vertices, moving=True)
            batch = diagnostics.build_batch(positions, normals, triangles, [(0.0, 0.0)] * len(positions))
            auto = [0.0] * 4
        else:
            if "analysis" not in self.batches:
                if self.surface_shading is None:
                    self.surface_shading = self.surface_buffers(vertices)
                positions, faces, normals, triangles, sources = self.surface_shading
                values = (diagnostics.slot_curvatures(self.surface_curvatures, faces, sources)
                          if self.surface_curvatures else [(0.0, 0.0)] * len(positions))
                self.batches["analysis"] = (diagnostics.build_batch(positions, normals, triangles, values),
                                            diagnostics.auto_scales(values if self.surface_curvatures else ()))
            batch, auto = self.batches["analysis"]
        diagnostics.draw(batch, auto, color[3], gather)
        return batch, color[3], False

    def draw_surfaces(self, vertices, color, selected_faces, moving, *, analysis=False, matrix=None, gather=0.0):
        """`matrix`: the body's placement in the world, which the Studio light needs. `gather`: the view distance
        in the first pass of draw_blended, else 0. Returns (batch, opacity or None when the batch's colours hold it,
        whether the colours are display colours) for its second pass."""
        if analysis:
            from . import diagnostics

            if diagnostics.mode() != "NONE":
                return self.draw_analysis(vertices, color, moving, gather)
        lighting = surface_lighting()
        turn = studio_turn(matrix) if lighting[0] == "STUDIO" else None
        key = "solid", color, selected_faces, lighting[0], lighting[-1], turn
        if moving or key not in self.batches:
            if moving:
                positions, faces, normals, triangles, _ = self.surface_buffers(vertices, moving=True)
            else:
                if self.surface_shading is None:
                    self.surface_shading = self.surface_buffers(vertices)
                # As arrays: a body turned with R is lit anew on every redraw.
                if self.shading_arrays is None or self.shading_arrays[0] is not self.surface_shading:
                    positions, faces, normals, triangles, _ = self.surface_shading
                    self.shading_arrays = (
                        self.surface_shading, np.array(positions, dtype=np.float32).reshape((-1, 3)), np.array(faces),
                        np.array(normals, dtype=np.float32).reshape((-1, 3)),
                        np.array(triangles, dtype=np.int32).reshape((-1, 3)))
                _, positions, faces, normals, triangles = self.shading_arrays
            opacity = min(1, color[3] * 1.7)
            picked = np.isin(np.asarray(faces), list(selected_faces))
            if lighting[0] == "MATCAP":
                # Blender's MatCap multiplies the base colour; the texture gives the light.
                base = (*MATCAP_BASE, color[3]) if tuple(color[:3]) == BODY_COLOR else color
                colors = np.tile(np.array(base, dtype=np.float32), (len(positions), 1))
                # The MatCap shader works in linear light, the other two in display colours.
                colors[picked] = (*Color(SELECTED_FACE).from_srgb_to_scene_linear(), opacity)
                shader = matcap_shader()
                batch = batch_for_shader(shader, "TRIS", {"pos": positions, "nor": normals, "color": colors,
                                                          "picked": picked.astype(np.float32)}, indices=triangles)
            else:
                colors = np.tile(np.array(color, dtype=np.float32), (len(positions), 1))
                colors[picked] = (*SELECTED_FACE, opacity)
                if turn is not None:
                    colors[:, :3] *= studio_brightness(normals, turn, self.solid_count)[:, None]
                colors = colors.astype(np.float32, copy=False)
                shader = gpu.shader.from_builtin("SMOOTH_COLOR")
                batch = batch_for_shader(shader, "TRIS", {"pos": positions, "color": colors}, indices=triangles)
            if not moving:
                variants = [item for item in self.batches if isinstance(item, tuple) and item[0] == "solid"
                            and bool(item[2]) == bool(selected_faces)]
                for old in variants if selected_faces else variants[:-self.light_variants]:
                    del self.batches[old]
                self.batches[key] = shader, batch
        else:
            shader, batch = self.batches[key]
        if lighting[0] == "MATCAP":
            import bpy

            model_view = gpu.matrix.get_model_view_matrix()
            normal_matrix = model_view.to_3x3().inverted_safe().transposed().to_4x4()
            region = getattr(bpy.context, "region_data", None)
            shader.bind()
            shader.uniform_float("modelView", model_view)
            shader.uniform_float("projection", gpu.matrix.get_projection_matrix())
            shader.uniform_float("normalMatrix", normal_matrix)
            shader.uniform_int("perspective", int(bool(region is None or region.is_perspective)))
            shader.uniform_int("flip", int(lighting[2]))
            diffuse, specular = lighting[1]
            shader.uniform_sampler("matcap", diffuse)
            shader.uniform_sampler("matcapSpecular", specular or diffuse)
            shading = getattr(getattr(bpy.context, "space_data", None), "shading", None)
            shader.uniform_int("specular", int(specular is not None and bool(
                getattr(shading, "show_specular_highlight", True))))
            shader.uniform_float("gather", gather)
        elif gather:
            shader = gather_shader()
            shader.bind()
            shader.uniform_float("modelView", gpu.matrix.get_model_view_matrix())
            shader.uniform_float("projection", gpu.matrix.get_projection_matrix())
            shader.uniform_float("gather", gather)
        batch.draw(shader)
        return batch, None, lighting[0] != "MATCAP"

    def silhouette_indices(self, eye, perspective, *, face=0):
        if self.silhouette_data is None:
            triangles = np.asarray(self.triangles, dtype=np.intp).reshape((-1, 3))
            vertices = np.asarray(self.vertices, dtype=np.float32).reshape((-1, 3))
            a, b, c = vertices[triangles].transpose(1, 0, 2)
            normals = np.cross(b - a, c - a)
            offsets = np.einsum("ij,ij->i", normals, a)
            edges = np.sort(triangles[:, (0, 1, 1, 2, 2, 0)].reshape((-1, 2)), axis=1)
            keys = edges[:, 0] * len(vertices) + edges[:, 1]
            order = np.argsort(keys)
            _, starts, counts = np.unique(keys[order], return_index=True, return_counts=True)
            self.silhouette_data = vertices, normals, offsets, edges[order[starts]], order // 3, starts, counts
        _, normals, offsets, edges, incidents, starts, counts = self.silhouette_data
        front = np.einsum("ij,j->i", normals, np.asarray(eye, dtype=np.float32)) > (offsets if perspective else 0)
        front = front[incidents]
        if face:
            belongs = np.asarray(self.faces)[incidents] == face
            outline = np.logical_or.reduceat(front & belongs, starts) & np.logical_or.reduceat(~front & belongs, starts)
        else:
            outline = (counts == 1) | (np.logical_or.reduceat(front, starts) & np.logical_or.reduceat(~front, starts))
        return edges[outline].ravel()

    def silhouette_segments(self, eye, perspective, *, face=0):
        return [self.vertices[index] for index in self.silhouette_indices(eye, perspective, face=face)]

    def draw_outline(self, scale, perspective, color):
        inverse = gpu.matrix.get_model_view_matrix().inverted_safe()
        eye = inverse.translation if perspective else inverse.to_3x3() @ Vector((0, 0, 1))
        stamp = perspective, tuple(eye)
        if stamp != self.silhouette_view:
            self.silhouette_view = stamp
            self.batches.pop("outline", None)
            outline = self.silhouette_indices(eye, perspective)
            if outline.size:
                self.prepare_lines("outline", self.silhouette_data[0][outline])
        if "outline" in self.batches:
            self.draw_lines("outline", None, color, 2.5 * scale)

    def prepare_lines(self, key, points):
        shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
        if isinstance(key, tuple) and key[0] == "edge":
            for old in [item for item in self.batches if isinstance(item, tuple) and item[0] == "edge"]:
                del self.batches[old]
        self.batches[key] = shader, batch_for_shader(shader, "LINES", {"pos": points})

    def draw_lines(self, key, points, color, width=1.0):
        if key not in self.batches:
            self.prepare_lines(key, points)
        shader, batch = self.batches[key]
        draw_polyline(shader, batch, color, width)

    def draw_points(self, key, points, color, size):
        if key not in self.batches:
            shader = gpu.shader.from_builtin("POINT_UNIFORM_COLOR")
            if isinstance(key, tuple):
                for old in [item for item in self.batches if isinstance(item, tuple) and item[0] == "point"]:
                    del self.batches[old]
            self.batches[key] = shader, batch_for_shader(shader, "POINTS", {"pos": points})
        shader, batch = self.batches[key]
        shader.bind()
        shader.uniform_float("color", color)
        gpu.state.point_size_set(size)
        batch.draw(shader)


def remember(context, obj, data, stamp=None):
    scale = millimeters_per_unit(context.scene)
    # A mesh without the curvatures is remeshed with them while the curvature map is on (geometry()).
    key = ((obj.get(BREP_KEY) if stamp is None else stamp), scale, preview_resolution(context),
           ("surface_curvatures" in data, bool(data.get("analysis_mesh"))))
    identifier = obj.session_uid
    if JUNCTIONS_KEY in obj and "junction_edges" not in data:
        data = {**data, "junction_edges": json.loads(obj[JUNCTIONS_KEY])}
    elif (obj.get(BOOLEAN_KEY) or obj.get(ACCEPTED_BOOLEAN_KEY)) == "FUSE" and "junction_edges" not in data:
        data = {**data, "junction_edges": data.get("transition_edges", ())}
    if FILLET_FACES_KEY in obj and "fillet_faces" not in data:
        data = {**data, "fillet_faces": json.loads(obj[FILLET_FACES_KEY])}
    _cache[identifier] = key, Geometry(data, scale)
    _cache.move_to_end(identifier)
    if len(_cache) > CACHE_SIZE:
        _cache.popitem(last=False)
    return _cache[identifier][1]


def forget(objects):
    """Mesh these bodies afresh the next time they are drawn."""
    for obj in objects:
        _cache.pop(obj.session_uid, None)


def preview_request(obj):
    from . import bridge_surface, chamfers, direct_features, face_tools, offset_tools, subd_body, surfaces

    surface_kind = surfaces.settings(obj)["kind"] if surfaces.SURFACE_FEATURE in obj else ""
    pipe = offset_tools.is_feature(obj, "PIPE")
    pipe_extent = 0
    if pipe and offset_tools.settings(obj).get("shape") != "CUSTOM":
        pipe_extent = offset_tools.settings(obj)["distance"]
    adaptive = (surface_kind == "PATCH" or chamfers.CHAMFER_KEY in obj
                or face_tools.REMOVE_FACE_KEY in obj or FILLET_FACES_KEY in obj
                or (direct_features.FEATURE_KEY in obj and direct_features.settings_for(obj)["kind"] == "FILLET"))
    from . import diagnostics

    request = {"action": "PREVIEW", "brep": obj[BREP_KEY],
               "loft": face_tools.SPLIT_KEY in obj or surface_kind in {"LOFT", "SEW"} or bridge_surface.KEY in obj
               or subd_body.KEY in obj or (pipe and not pipe_extent),
               "pipe": pipe, "pipe_extent": pipe_extent,
               "adaptive": adaptive}
    if PREVIEW_HINTS_KEY in obj:   # a body whose history was accepted meshes as the step that made it
        request.update(json.loads(obj[PREVIEW_HINTS_KEY]))
    if obj.get(PRIMITIVE_KEY) in {"SPHERE", "CAPSULE"} and (dimensions := obj.get(DIMENSIONS_KEY)):
        request["round_radius"] = dimensions[0]
    if diagnostics.curvature_wanted():
        request["curvature"] = True
    if diagnostics.dense_wanted():
        request["analysis_mesh"] = True
    return request


def fresh(cached, wanted):
    """Whether a cached mesh key serves the wanted one: same B-rep, scale and density, and the curvatures
    when the curvature map needs them (a mesh that has them still serves once the map is off)."""
    return cached[:3] == wanted[:3] and cached[3][1] == wanted[3][1] and (cached[3][0] or not wanted[3][0])


def geometry(context, obj):
    from . import curves

    if obj is None:
        return None
    brep = obj.get(BREP_KEY)
    if not brep and not curves.is_profile(obj):
        return None
    from . import diagnostics

    scale = millimeters_per_unit(context.scene)
    stamp = brep or curves.viewport_stamp(obj)
    needs = diagnostics.mesh_needs(context) if brep else (False, False)
    key = stamp, scale, preview_resolution(context), needs
    previous = _cache.get(obj.session_uid)
    if previous is not None and fresh(previous[0], key):
        _cache.move_to_end(obj.session_uid)
        return previous[1]
    try:
        if brep:
            result = run_engine(context, preview_request(obj))
        else:
            result = curves.wire_preview(context, obj)
        return remember(context, obj, result, stamp)
    except (OSError, ValueError, subprocess.SubprocessError):
        _cache[obj.session_uid] = key, None
        return None


def prefetch(context, objects):
    """Mesh the bodies the viewport is about to draw side by side, instead of one by one in geometry().

    Opening a file or changing Preview Quality leaves every body without a mesh at the new density;
    their preview requests are independent, so the engine pool computes them at once.
    """
    from . import diagnostics, run_engine_many

    scale = millimeters_per_unit(context.scene)
    resolution = preview_resolution(context)
    needs = diagnostics.mesh_needs(context)
    missing = []
    for obj in objects:
        brep = obj.get(BREP_KEY)
        if not brep or obj.session_uid in _feature_previews:
            continue
        previous = _cache.get(obj.session_uid)
        if previous is None or not fresh(previous[0], (brep, scale, resolution, needs)):
            missing.append(obj)
    if len(missing) < 2:
        return
    missing = missing[:96]   # one round of requests
    started = time.perf_counter()
    results = run_engine_many(context, [preview_request(obj) for obj in missing])
    print(f"CAD Workbench: meshed {len(missing)} bodies side by side in {time.perf_counter() - started:.2f} s")
    for obj, result in zip(missing, results):
        if not isinstance(result, Exception):
            remember(context, obj, result, obj[BREP_KEY])


class _Triangles(np.ndarray):
    """An array that is true when it is not empty, as the lists of Geometry are."""

    def __bool__(self):
        return self.size > 0


class DrawnSurface(Geometry):
    """A mesh given as arrays, for a surface that changes on every redraw. It can be drawn, not picked."""

    def __init__(self, positions, normals, triangles, lines, solid):
        super().__init__({"edges": (), "points": ()}, 1.0)
        self.vertices = positions.astype(np.float32)
        self.triangles = triangles.astype(np.int32).view(_Triangles)
        self.faces = np.zeros(len(positions), np.int32)
        self.surface_shading = (self.vertices, self.faces, normals.astype(np.float32), self.triangles,
                                np.arange(len(positions)))
        self.shading_arrays = (self.surface_shading, *self.surface_shading[:1], self.faces, self.surface_shading[2],
                               self.triangles)
        self.lines = lines.astype(np.float32)
        self.solid_count = int(solid)

    def prepare_edge_batches(self):
        if "edges" not in self.batches:
            if len(self.lines):
                self.prepare_lines("edges", self.lines)
            else:
                self.batches["edges"] = None

    def welded(self, reflection, reach):
        return None

    def mirrored(self):
        twin = copy.copy(self)
        twin.triangles = self.triangles[:, (0, 2, 1)]
        twin.surface_shading = (*self.surface_shading[:3], twin.triangles, self.surface_shading[4])
        twin.shading_arrays = (twin.surface_shading, *self.shading_arrays[1:4], twin.triangles)
        twin.batches, twin.silhouette_data, twin.silhouette_view = {}, None, None
        return twin


def deform(obj, vertices=None):
    if vertices is None:
        _temporary.pop(obj.session_uid, None)
    else:
        _temporary[obj.session_uid] = vertices


def deformation(obj):
    return _temporary.get(obj.session_uid)


def feature_preview(obj, geometry=None):
    if geometry is None:
        _feature_previews.pop(obj.session_uid, None)
    else:
        _feature_previews[obj.session_uid] = geometry


def drop_feature_preview(uid):
    _feature_previews.pop(uid, None)


def get_feature_preview(obj):
    return _feature_previews.get(obj.session_uid)


def face_extrusion_preview(area, obj, geometry=None, *, replace=None):
    key = area.as_pointer()
    if geometry is None:
        _face_extrusions.pop(key, None)
    else:
        _face_extrusions[key] = (obj.matrix_world.copy(), geometry, replace.session_uid if replace else None)


def get_face_extrusion_preview(area):
    return _face_extrusions.get(area.as_pointer())


def display_geometry(context, obj):
    return get_feature_preview(obj) or geometry(context, obj)


def reset():
    free_outline_targets()
    _cache.clear()
    _temporary.clear()
    _feature_previews.clear()
    _face_extrusions.clear()


def mouse_ray(region, view, coord, clamp=None):
    """Origin and direction of the view ray under a region pixel.

    In perspective the direction comes from the projection's scale. region_2d_to_vector_3d() subtracts the eye from
    a point on the near clip plane, which with a small Clip Start or a far camera misses the pixel in float32.
    """
    origin = region_2d_to_origin_3d(region, view, coord, clamp=clamp)
    if not view.is_perspective:
        return origin, region_2d_to_vector_3d(region, view, coord)
    window, axes = view.window_matrix, view.view_matrix
    right = (2 * coord[0] / region.width - 1 + window[0][2]) / window[0][0]
    up = (2 * coord[1] / region.height - 1 + window[1][2]) / window[1][1]
    return origin, (axes[0].xyz * right + axes[1].xyz * up - axes[2].xyz).normalized()


def edge_depth_pull(region, projection, scale, perspective):
    if not region.height or abs(projection[1][1]) <= 1e-6:
        return 0.0
    pull = 6 * scale / (region.height * abs(projection[1][1]))
    return min(pull, 0.08) if perspective else pull


def ray_cast(obj, geometry_data, origin, ray):
    if geometry_data is None or geometry_data.tree is None:
        return None
    inverse = obj.matrix_world.inverted_safe()
    point, normal, triangle, _ = geometry_data.tree.ray_cast(
        inverse @ origin, (inverse.to_3x3() @ ray).normalized(),
    )
    if point is None:
        return None
    distance = ((obj.matrix_world @ point) - origin).length
    return distance, obj, point, normal, geometry_data.faces[triangle]


def segment_fraction(cursor, start, end):
    delta = end - start
    length = delta.length_squared
    return max(0, min(1, (cursor - start).dot(delta) / length)) if length else 0


def distance_to_segment(cursor, start, end):
    return (cursor - start.lerp(end, segment_fraction(cursor, start, end))).length


def nearby_edges(context, obj, data, cursor, threshold, *, indices=None, silhouette=()):
    region, view = context.region, context.region_data
    clip = view.perspective_matrix @ obj.matrix_world
    stamp = region.width, region.height, tuple(tuple(row) for row in clip)
    if data.edge_projection_stamp != stamp:
        data.edge_projection_stamp = stamp
        data.edge_projections.clear()
    indices = range(1, len(data.edges) + 1) if indices is None else indices
    edges = ((index, data.edges[index - 1]) for index in indices if index not in data.seam_edges)
    half_width, half_height = region.width / 2, region.height / 2
    for index, edge in chain(edges, ((0, segment) for segment in zip(silhouette[::2], silhouette[1::2]))):
        reach = threshold + 3 if index in data.junctions else threshold
        projected = data.edge_projections.get(index) if index else None
        if projected is None:
            pixels, weights = [], []
            for point in edge:
                position = clip @ point.to_4d()
                weight = 1 / position.w if position.w > 0 else 0
                weights.append(weight)
                pixels.append(Vector(((1 + position.x * weight) * half_width,
                                      (1 + position.y * weight) * half_height)) if weight else None)
            visible = [point for point in pixels if point is not None]
            bounds = tuple((min(p[axis] for p in visible), max(p[axis] for p in visible)) for axis in (0, 1)) if visible else ()
            projected = bounds, pixels, weights
            if index:
                data.edge_projections[index] = projected
        bounds, pixels, weights = projected
        if not bounds or any(not low - reach <= cursor[axis] <= high + reach for axis, (low, high) in enumerate(bounds)):
            continue
        best = None
        for (a, b), (first, last), (a_inverse, b_inverse) in zip(pairwise(edge), pairwise(pixels), pairwise(weights)):
            if first is None or last is None or a == b:
                continue
            fraction = segment_fraction(cursor, first, last)
            pixel = first.lerp(last, fraction)
            distance = (cursor - pixel).length
            if distance <= reach and (best is None or distance < best[0]):
                a_weight = (1 - fraction) * a_inverse
                b_weight = fraction * b_inverse
                best = distance, index, a.lerp(b, b_weight / (a_weight + b_weight)), (b - a).normalized(), pixel
        if best is not None:
            yield best


def screen_points(context, obj, points):
    """Region pixels (N x 2) of local points, and which of them lie in front of the eye (the others have no pixel)."""
    local = np.ones((len(points), 4))
    if len(points):
        local[:, :3] = [tuple(point) for point in points]
    clip = local @ np.array(context.region_data.perspective_matrix @ obj.matrix_world).T
    ahead = clip[:, 3] > 1e-9
    depth = np.where(ahead, clip[:, 3], 1.0)
    half = np.array((context.region.width / 2, context.region.height / 2))
    return (1 + clip[:, :2] / depth[:, None]) * half, ahead, depth


def in_box(pixels, box):
    pixels = np.asarray(pixels)
    return ((pixels >= box[:2]) & (pixels <= box[2:])).all(axis=-1)


def clip_segments(first, last, box):
    """The part of each screen segment inside the box, as start and end fractions, and whether there is any."""
    low, high = np.array(box[:2]), np.array(box[2:])
    delta = last - first
    flat = delta == 0
    inside = (first >= low) & (first <= high)
    step = np.where(flat, 1.0, delta)
    a, b = (low - first) / step, (high - first) / step
    enter = np.where(flat, np.where(inside, -np.inf, np.inf), np.minimum(a, b)).max(axis=-1)
    leave = np.where(flat, np.where(inside, np.inf, -np.inf), np.maximum(a, b)).min(axis=-1)
    start, end = np.maximum(enter, 0.0), np.minimum(leave, 1.0)
    return start, end, start <= end


def body_in_box(context, obj, data, box):
    """Whether the whole body or curve lies inside the box."""
    points = data.vertices or [point for edge in data.edges for point in edge]
    pixels, ahead, _ = screen_points(context, obj, points)
    return bool(len(points) and ahead.all() and in_box(pixels, box).all())


def edges_in_box(context, obj, data, box, touching):
    """{edge number: [(local point, pixel)]} of the edges inside the box (`touching`: also those crossing it),
    with a few points of each edge's part in the box for the caller's visibility check."""
    found = {}
    for index, edge in enumerate(data.edges, 1):
        if index in data.seam_edges or len(edge) < 2:
            continue
        pixels, ahead, depth = screen_points(context, obj, edge)
        if not touching and not (ahead.all() and in_box(pixels, box).all()):
            continue
        start, end, hit = clip_segments(pixels[:-1], pixels[1:], box)
        segments = np.flatnonzero(hit & ahead[:-1] & ahead[1:])
        if not len(segments):
            continue
        fractions = (0.5,) if len(segments) >= 4 else (0.125, 0.375, 0.625, 0.875)
        samples = []
        for segment in segments[np.linspace(0, len(segments) - 1, min(len(segments), 8)).astype(int)]:
            for fraction in fractions:
                along = start[segment] + (end[segment] - start[segment]) * fraction
                pixel = pixels[segment] + (pixels[segment + 1] - pixels[segment]) * along
                near, far = (1 - along) / depth[segment], along / depth[segment + 1]
                samples.append((edge[segment].lerp(edge[segment + 1], float(far / (near + far))), Vector(pixel.tolist())))
        found[index] = samples
    return found


def clipped_center(corners, box):
    """The middle of a screen triangle's part inside the box, or None."""
    polygon = [tuple(corner) for corner in corners]
    for axis in (0, 1):
        for limit, sign in ((box[axis], 1), (box[axis + 2], -1)):
            kept = []
            for a, b in zip(polygon, polygon[1:] + polygon[:1]):
                before, after = sign * (a[axis] - limit), sign * (b[axis] - limit)
                if before >= 0:
                    kept.append(a)
                if before * after < 0:
                    ratio = before / (before - after)
                    kept.append((a[0] + (b[0] - a[0]) * ratio, a[1] + (b[1] - a[1]) * ratio))
            polygon = kept
            if not polygon:
                return None
    return Vector((sum(p[0] for p in polygon) / len(polygon), sum(p[1] for p in polygon) / len(polygon)))


def faces_in_box(context, obj, data, box, touching):
    """{face number: [pixel]} of the faces inside the box (`touching`: also those reaching into it), with
    pixels over the face's larger triangles for the caller's visibility check."""
    if not data.triangles:
        return {}
    pixels, ahead, _ = screen_points(context, obj, data.vertices)
    triangles, faces = np.array(data.triangles), np.array(data.faces)
    corners, front = pixels[triangles], ahead[triangles].all(axis=1)
    if touching:
        turned = np.roll(corners, -1, axis=1)
        hit = clip_segments(corners, turned, box)[2].any(axis=1)
        # The box lies wholly inside a triangle: its corner is on the same side of all three sides.
        side, reach = turned - corners, np.array(box[:2]) - corners
        cross = side[..., 0] * reach[..., 1] - side[..., 1] * reach[..., 0]
        hit |= (cross > 0).all(axis=1) | (cross < 0).all(axis=1)
        hit &= front
        numbers = np.unique(faces[hit])
    else:
        hit = front & in_box(corners, box).all(axis=1)
        numbers = np.setdiff1d(faces, faces[~hit])
    first, second = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    areas = np.abs(first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0])
    order = np.flatnonzero(hit)
    order = order[np.lexsort((-areas[order], faces[order]))]
    ordered = faces[order]
    found = {}
    for number in numbers.tolist():
        begin, stop = np.searchsorted(ordered, number), np.searchsorted(ordered, number, side="right")
        centers = (clipped_center(corners[entry].tolist(), box) for entry in order[begin:min(stop, begin + 24)])
        found[number] = [center for center in centers if center is not None]
    return found


def pick_wire(context, obj, data, cursor, mode):
    def project(point):
        return location_3d_to_region_2d(context.region, context.region_data, obj.matrix_world @ point)

    if mode == "POINT":
        candidates = [
            ((cursor - pixel).length, index)
            for index, point in enumerate(data.points, 1) if (pixel := project(point)) is not None
            and (index not in data.bevelled or obj.select_get())
        ]
    else:
        candidates = []
        for index, edge in enumerate(data.edges, 1):
            pixels = [project(point) for point in edge]
            candidates.extend(
                (distance_to_segment(cursor, a, b), index) for a, b in pairwise(pixels)
                if a is not None and b is not None
            )
    best = min(candidates, default=None)
    return best if best is not None and best[0] <= 12 else None
