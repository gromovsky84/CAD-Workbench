# SPDX-License-Identifier: GPL-3.0-or-later
"""Turn a triangle mesh into quads with openclare, in a process of its own.

    python.exe -I quad_remesh.py request.json response.json

The add-on runs this with the bundled Python, never inside Blender: a run takes seconds, so the add-on ends the
process when a setting changes, and Blender neither waits for the library nor keeps its file open. Each stage's name
goes to stdout as it begins; mesh_copy.py turns them into the progress bar.
"""

from array import array
import ctypes
import json
import os
from pathlib import Path
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))    # python -I leaves this folder out

import quad_sizes


NAMES = ("openclare_capi.dll",) if os.name == "nt" else ("libopenclare_capi.so",)
PATIENCE = 10.0     # seconds after which a run that starts over yet again settles for the best mesh it has
CLOSING = 8.0       # seconds the edge loops are given to close up instead of spiralling round the body
ON_STAGE = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_char_p, ctypes.c_void_p)


def load_library():
    folder = Path(os.environ.get("CAD_WORKBENCH_OPENCLARE") or Path(sys.executable).parent / "openclare")
    path = next((folder / name for name in NAMES if (folder / name).is_file()), None)
    if path is None:
        raise ValueError("The quad remesher is missing from this installation. Reinstall CAD Workbench.")
    library = ctypes.CDLL(str(path))
    pointer, size, text = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p
    library.openclare_remesh_watched.restype = pointer
    library.openclare_remesh_watched.argtypes = [
        pointer, size,                  # positions
        pointer, size,                  # triangles
        pointer, size,                  # corner vertices
        pointer, pointer,               # density per vertex, group per triangle
        pointer, size,                  # guide edges
        pointer, pointer, pointer, size,  # guide curves
        pointer, pointer, size,         # poles
        text, text, ON_STAGE,           # preset, settings, on_stage
        pointer, text, pointer,         # on_shape, stages it wants, hurry
        pointer, size, pointer, size,   # forms
        pointer,                        # user
    ]
    library.openclare_hurry_new.restype = pointer
    library.openclare_hurry_set.argtypes = library.openclare_hurry_free.argtypes = [pointer]
    for name, result in (("ok", ctypes.c_int32), ("error", text), ("vertex_count", size), ("face_count", size),
                         ("corner_count", size), ("hard_edge_count", size), ("copy_positions", None),
                         ("copy_face_groups", ctypes.c_int32), ("copy_hard_edges", None), ("free", None)):
        function = getattr(library, f"openclare_result_{name}")
        function.restype = result
        function.argtypes = [pointer, pointer] if name.startswith("copy_") else [pointer]
    library.openclare_result_copy_faces.restype = None
    library.openclare_result_copy_faces.argtypes = [pointer, pointer, pointer]
    return library


def address(values):
    return values.buffer_info()[0] if len(values) else None


def remesh(request, on_stage):
    """`request`: the file with the body's triangles (vertices, triangles, face_indices from 1), angle in degrees or
    None to follow the borders of the CAD faces, and settings by their openclare names, with either quads or largest_quad
    and smallest_quad in mm. Returns vertices, polygons, the CAD face of each polygon
    (None by angle) and the edges to keep sharp."""
    library = load_library()
    source = json.loads(Path(request["mesh"]).read_text(encoding="utf-8"))
    vertices = source["vertices"]
    triangles, owners = source["triangles"], source["face_indices"]
    settings, angle = dict(request["settings"]), request.get("angle")
    density = array("f")
    # Along the borders of the CAD faces the quads follow them, and must be small enough to. By angle, or with sizes of
    # its own, the body is taken as it is.
    if angle is None and "quads" in settings:
        vertices, triangles, owners, weights, contrast = quad_sizes.sizes(
            vertices, triangles, owners, settings["quads"], float(settings.get("adaptivity", 0)))
        if weights:
            density = array("f", weights)
            settings["density_contrast"] = f"{contrast:.6g}"
    # Single precision loses detail far from the origin, so the body is moved to it for the run.
    center = [(min(axis) + max(axis)) / 2 for axis in zip(*vertices)]
    positions = array("f", (value - middle for point in vertices for value, middle in zip(point, center)))
    corners = array("I", (index for triangle in triangles for index in triangle))
    groups = array("I", (face - 1 for face in owners) if angle is None else ())
    settings = "".join(f"{name} = {value}\n" for name, value in settings.items())
    if angle is not None:
        settings += f"crease_angle = {angle:.6g}\n"
    hurry = library.openclare_hurry_new()
    started, restarts, closing = time.monotonic(), 0, None

    def stage(name, _):
        nonlocal restarts, closing
        name = name.decode("utf-8", "replace")
        if closing is None and name.startswith("quantization"):
            closing = threading.Timer(CLOSING, library.openclare_hurry_set, (hurry,))
            closing.daemon = True
            closing.start()
        restarts += name.startswith("again")
        # A border no quads can follow (a sharp tip) makes the remesher start over a dozen times for little gain, and
        # its last resort, the "parametrization", is slow unless hurried.
        if name == "parametrization" or (restarts and time.monotonic() - started > PATIENCE):
            library.openclare_hurry_set(hurry)
        on_stage(name)
        return 0

    callback = ON_STAGE(stage)
    result = library.openclare_remesh_watched(
        address(positions), len(vertices), address(corners), len(triangles), None, 0, address(density), address(groups),
        None, 0, None, None, None, 0, None, None, 0, b"hard-surface", settings.encode(), callback,
        None, None, hurry, None, 0, None, 0, None)
    if closing is not None:
        closing.cancel()
        closing.join()
    library.openclare_hurry_free(hurry)
    if not result:
        raise ValueError("The quad remesher gave no result.")
    try:
        if not library.openclare_result_ok(result):
            error = library.openclare_result_error(result) or b""
            raise ValueError(f"No quad mesh for these settings: {error.decode('utf-8', 'replace') or 'unknown error'}")
        points = array("f", bytes(12 * library.openclare_result_vertex_count(result)))
        sizes = array("I", bytes(4 * library.openclare_result_face_count(result)))
        loops = array("I", bytes(4 * library.openclare_result_corner_count(result)))
        faces = array("I", bytes(4 * len(sizes)))
        hard = array("I", bytes(8 * library.openclare_result_hard_edge_count(result)))
        if not sizes:
            raise ValueError("No quad mesh for these settings. Raise the quad count.")
        library.openclare_result_copy_positions(result, address(points))
        library.openclare_result_copy_faces(result, address(sizes), address(loops))
        grouped = bool(groups) and library.openclare_result_copy_face_groups(result, address(faces))
        if hard:
            library.openclare_result_copy_hard_edges(result, address(hard))
    finally:
        library.openclare_result_free(result)
    polygons, start = [], 0
    for size in sizes:
        polygons.append(loops[start:start + size].tolist())
        start += size
    x, y, z = center
    return {
        "vertices": [(points[i] + x, points[i + 1] + y, points[i + 2] + z) for i in range(0, len(points), 3)],
        "polygons": polygons,
        "polygon_faces": [face + 1 for face in faces] if grouped else None,
        "sharp_edges": [(hard[i], hard[i + 1]) for i in range(0, len(hard), 2)],
    }


def main(source, destination):
    try:
        request = json.loads(Path(source).read_text(encoding="utf-8"))
        result = remesh(request, lambda name: print(name, flush=True))
    except (OSError, ValueError, AttributeError) as error:
        result = {"error": str(error)}
    # Written aside and renamed, so the add-on never reads half a file.
    staged = Path(destination).with_suffix(".tmp")
    staged.write_text(json.dumps(result), encoding="utf-8")
    staged.replace(destination)


if __name__ == "__main__":
    main(*sys.argv[1:3])
