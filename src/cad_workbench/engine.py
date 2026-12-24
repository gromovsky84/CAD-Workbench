# SPDX-License-Identifier: GPL-3.0-or-later
"""Run an Open CASCADE operation in the separately installed Python runtime."""

import base64
import bisect
from functools import lru_cache
from importlib import import_module
import io
import itertools
import json
import math
import os
import sys
from pathlib import Path
from threading import Thread
import time
import zlib


BLEND_PREVIEW_LIMIT = 240
EDGE_ANGLE = 0.2  # max turning angle (radians) between sampled points of a curved edge
COLLECTIONS = {
    "point_array": ("TColgp", "TColgp_Array1OfPnt", "Array1_gp_Pnt"),
    "pnt2d_array": ("TColgp", "TColgp_Array1OfPnt2d", "Array1_gp_Pnt2d"),
    "pnt_array2": ("TColgp", "TColgp_Array2OfPnt", "Array2_gp_Pnt"),
    "real_array": ("TColStd", "TColStd_Array1OfReal", "Array1_double"),
    "int_array": ("TColStd", "TColStd_Array1OfInteger", "Array1_int"),
    "shape_map": ("TopTools", "TopTools_MapOfShape", "Map_TopoDS_Shape_TopTools_ShapeMapHasher"),
    "shape_index": ("TopTools", "TopTools_IndexedMapOfShape", "IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher"),
    "shape_adjacency": ("TopTools", "TopTools_IndexedDataMapOfShapeListOfShape",
                        "IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher"),
    "shape_list": ("TopTools", "TopTools_ListOfShape", "List_TopoDS_Shape"),
    "shape_sequence": ("TopTools", "TopTools_HSequenceOfShape", "HSequence_TopoDS_Shape"),
}


@lru_cache(maxsize=None)
def collection_type(kind):
    module, alias, template = COLLECTIONS[kind]
    legacy = getattr(import_module(f"OCP.{module}"), alias, None)
    return legacy if legacy is not None else getattr(import_module("OCP.collections"), template)


@lru_cache(maxsize=None)
def shape_cast(kind):
    from OCP.TopoDS import TopoDS

    return getattr(TopoDS, f"{kind}_s", None) or getattr(TopoDS, kind)


def is_valid(shape):
    """BRepCheck on all cores: validity checks of big bodies cost as much as the operation itself."""
    from OCP.BRepCheck import BRepCheck_Analyzer

    return BRepCheck_Analyzer(shape, True, True).IsValid()


@lru_cache(maxsize=None)
def parallel_booleans():
    """Run every Boolean/Splitter (BOPAlgo) on all cores; OCCT leaves it off by default."""
    from OCP.BOPAlgo import BOPAlgo_Options

    BOPAlgo_Options.SetParallelMode_s(True)
    fast_shape_lists()


def fast_shape_lists():
    """Iterate OCCT shape lists without the binding's own iterator.

    Starting a `for` over a TopTools list through the binding costs about 0.3 ms however short the
    list is. Topology code walks thousands of two-face edge lists per result (0.12 s of every preview
    on a body with 30 cutouts); First/Last/RemoveFirst on a copy are a hundred times cheaper.
    """
    kind = collection_type("shape_list")
    if getattr(kind, "_cad_fast_iter", False):
        return

    def iterate(shapes):
        count = shapes.Size()
        if count <= 2:
            return iter(() if count == 0 else (shapes.First(),) if count == 1 else (shapes.First(), shapes.Last()))
        rest, items = kind(), []
        rest.Assign(shapes)
        while not rest.IsEmpty():
            items.append(rest.First())
            rest.RemoveFirst()
        return iter(items)

    kind.__iter__ = iterate
    kind._cad_fast_iter = True


def read_shape(encoded):
    from OCP.BRep import BRep_Builder
    from OCP.BRepTools import BRepTools
    from OCP.TopoDS import TopoDS_Shape

    if _source_override is not None and encoded is _source_override[0]:
        return _source_override[1]   # the pre-meshed copy of this request's source (see meshed_source)
    shape = TopoDS_Shape()
    data = zlib.decompress(base64.b64decode(encoded))
    if data[:40].lstrip().startswith(b"Open CASCADE Topology"):
        from OCP.BinTools import BinTools

        BinTools.Read_s(shape, io.BytesIO(data))
    else:
        # B-reps saved before 2026-12 keep the ASCII format.
        BRepTools.Read_s(shape, io.BytesIO(data), BRep_Builder())
    return shape


def pack_shape(shape):
    # The binary format writes 15x and reads 5x faster than ASCII and packs a quarter smaller:
    # on a body with 30 chamfered cutouts that is 0.08 s of every operation.
    from OCP.BinTools import BinTools

    from OCP.BinTools import BinTools_FormatVersion_CURRENT

    stream = io.BytesIO()
    # Never the viewport mesh: a result can carry its source's triangulation (meshed_source).
    BinTools.Write_s(shape, stream, False, False, BinTools_FormatVersion_CURRENT)
    return base64.b64encode(zlib.compress(stream.getvalue())).decode("ascii")


def placed_shape(item, phase=0.0):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf

    shape = make_wire(item["profile"]) if "profile" in item else read_shape(item["brep"])
    if phase and item.get("cylinder"):
        turn = gp_Trsf()
        turn.SetRotation(gp_Ax1(gp_Pnt(), gp_Dir(0, 0, 1)), phase)
        shape = BRepBuilderAPI_Transform(shape, turn, True).Shape()
    return transform_shape(shape, item["matrix"])


CENTER_EXACT_FACES = 200   # above this the middle of the viewport mesh serves: exact bounds get slow


def body_from_origin(shape, origin):
    """The shape in coordinates measured from `origin` (mm), its new zero point."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf, gp_Vec

    move = gp_Trsf()
    move.SetTranslation(gp_Vec(*(-value for value in origin)))
    return BRepBuilderAPI_Transform(shape, move, True).Shape()


def center_body(request):
    """The body re-expressed from the middle of its bounds: {"brep", "offset"}, `offset` (mm, in the old space)
    being the new zero point. `units` is millimetres per Blender unit: the offset is one a Blender location
    (float32) holds exactly, so the body stays where it was to the last digit."""
    import struct
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    shape, middle = read_shape(request["brep"]), request["middle"]
    if sum(1 for _ in shape_faces(shape)) <= CENTER_EXACT_FACES:
        bounds = Bnd_Box()
        BRepBndLib.AddOptimal_s(shape, bounds, False, False)
        if not bounds.IsVoid():
            low, high = bounds.CornerMin(), bounds.CornerMax()
            middle = [(a + b) / 2 for a, b in zip(low.Coord(), high.Coord())]
    units = request["units"]
    offset = [struct.unpack("f", struct.pack("f", round(value, 3) / units))[0] * units for value in middle]
    if max(abs(value) for value in offset) < 1e-6:
        return {"offset": [0.0, 0.0, 0.0]}
    return {"brep": pack_shape(body_from_origin(shape, offset)), "offset": offset}


def transform_shape(shape, matrix):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_GTransform, BRepBuilderAPI_Transform
    from OCP.gp import gp_GTrsf, gp_Trsf

    columns = list(zip(*matrix))[:3]
    norms = [math.hypot(*column) for column in columns]
    if min(norms) <= 1e-9:
        raise ValueError("A CAD object has a collapsed scale axis.")
    # Similarity transforms preserve analytic surfaces such as cylinders.
    if all(math.isclose(length, norms[0], rel_tol=1e-6) for length in norms) and all(
        abs(sum(a * b for a, b in zip(columns[i], columns[j]))) <= norms[0] ** 2 * 1e-6
        for i, j in ((0, 1), (0, 2), (1, 2))
    ):
        transform = gp_Trsf()
        transform.SetValues(*(value for row in matrix for value in row))
        return BRepBuilderAPI_Transform(shape, transform, True).Shape()
    placement = gp_GTrsf()
    for row, values in enumerate(matrix, 1):
        for column, value in enumerate(values, 1):
            placement.SetValue(row, column, value)
    return BRepBuilderAPI_GTransform(shape, placement, True).Shape()


def make_primitive(request):
    from OCP.BRepPrimAPI import (
        BRepPrimAPI_MakeBox,
        BRepPrimAPI_MakeCylinder,
        BRepPrimAPI_MakeSphere,
    )
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    constructors = {
        "BOX": BRepPrimAPI_MakeBox,
        "CYLINDER": BRepPrimAPI_MakeCylinder,
        "SPHERE": BRepPrimAPI_MakeSphere,
    }
    dimensions = request["dimensions"]
    if any(not math.isfinite(value) or value <= 0 for value in dimensions):
        raise ValueError("CAD dimensions must be finite and positive.")
    if request["primitive"] == "CAPSULE":
        return make_capsule(*dimensions)
    if request["primitive"] == "TRIANGLE":
        return make_triangular_prism(*dimensions, centered=request.get("centered", False))
    if request["primitive"] == "CYLINDER":
        axis = gp_Ax2(gp_Pnt(0, 0, request.get("start_mm", 0.0)), gp_Dir(0, 0, 1))
        return BRepPrimAPI_MakeCylinder(axis, *dimensions).Shape()
    if request["primitive"] == "BOX" and request.get("centered"):
        corner = gp_Pnt(*(-value / 2 for value in dimensions))
        return BRepPrimAPI_MakeBox(corner, *dimensions).Shape()
    return constructors[request["primitive"]](*dimensions).Shape()


def make_triangular_prism(length, width, height, *, centered):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Pnt, gp_Vec

    x, y, z = (-length / 2, -width / 2, -height / 2) if centered else (0, 0, 0)
    boundary = BRepBuilderAPI_MakePolygon(
        gp_Pnt(x, y, z), gp_Pnt(x + length, y, z), gp_Pnt(x + length / 2, y + width, z), True,
    )
    base = BRepBuilderAPI_MakeFace(boundary.Wire()).Face()
    return BRepPrimAPI_MakePrism(base, gp_Vec(0, 0, height)).Shape()


def make_capsule(radius, height):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol, BRepPrimAPI_MakeSphere
    from OCP.GC import GC_MakeArcOfCircle
    from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt

    diameter = 2 * radius
    if math.isclose(height, diameter, rel_tol=1e-7, abs_tol=1e-7):
        return BRepPrimAPI_MakeSphere(gp_Pnt(0, 0, radius), radius).Shape()
    if height < diameter:
        raise ValueError("Capsule total height must be at least twice the radius.")

    top_center = height - radius
    diagonal = radius / math.sqrt(2)
    bottom, top = gp_Pnt(), gp_Pnt(0, 0, height)
    lower, upper = gp_Pnt(radius, 0, radius), gp_Pnt(radius, 0, top_center)
    lower_cap = GC_MakeArcOfCircle(bottom, gp_Pnt(diagonal, 0, radius - diagonal), lower).Value()
    upper_cap = GC_MakeArcOfCircle(upper, gp_Pnt(diagonal, 0, top_center + diagonal), top).Value()
    outline = BRepBuilderAPI_MakeWire(
        BRepBuilderAPI_MakeEdge(lower_cap).Edge(), BRepBuilderAPI_MakeEdge(lower, upper).Edge(),
        BRepBuilderAPI_MakeEdge(upper_cap).Edge(), BRepBuilderAPI_MakeEdge(top, bottom).Edge(),
    )
    profile = BRepBuilderAPI_MakeFace(outline.Wire()).Face()
    return BRepPrimAPI_MakeRevol(profile, gp_Ax1(gp_Pnt(), gp_Dir(0, 0, 1))).Shape()


MIRROR_NORMALS = {"XY": (0, 0, 1), "XZ": (0, 1, 0), "YZ": (1, 0, 0)}


def mirror_plane(request, source):
    """The mirror plane as (point, unit normal) in millimetres: a world plane or a picked face's plane (CUSTOM),
    moved `offset` along its normal. A custom plane that lies on one of the source's planar faces takes that face's
    exact plane, since the picked plane comes from float32 viewport triangles."""
    from OCP.gp import gp_Pnt, gp_Vec

    origin = request["origin"]
    normal = request.get("normal") if request["plane"] == "CUSTOM" else MIRROR_NORMALS[request["plane"]]
    offset = request.get("offset", 0.0)
    if normal is None or not all(math.isfinite(value) for value in (*origin, *normal, offset)):
        raise ValueError("Enter a finite mirror plane.")
    length = math.hypot(*normal)
    if length < 1e-9:
        raise ValueError("The mirror plane needs a nonzero normal.")
    point, direction = gp_Pnt(*origin), gp_Vec(*(value / length for value in normal))
    if request["plane"] == "CUSTOM":
        reach = max(1e-4, 1e-6 * max(map(abs, origin)))
        for face in shape_faces(source):
            try:
                face_point, face_normal = face_plane(face)
            except ValueError:
                continue
            face_normal.Normalize()
            if (abs(abs(face_normal.Dot(direction)) - 1) < 1e-6
                    and abs(gp_Vec(face_point, point).Dot(face_normal)) < reach):
                if face_normal.Dot(direction) < 0:
                    face_normal.Reverse()
                along = gp_Vec(face_point, point).Dot(face_normal)
                point = point.Translated(face_normal.Multiplied(-along))
                direction = face_normal
                break
    point = point.Translated(direction.Multiplied(offset))
    return point.Translated(direction.Multiplied(mirror_plane_shift(source, point, direction))), direction


def mirror_plane_shift(source, point, direction):
    """How far (mm) to move a mirror plane so that it passes exactly through the end or vertex it was snapped to.
    The snapped offset comes from Blender's float32 coordinates: some 1e-7 of them off, which left a hairline gap or
    overlap between the halves. Only a distance within that error counts, so a gap left on purpose stays."""
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_VERTEX
    from OCP.TopoDS import TopoDS
    from OCP.gp import gp_Vec

    corners = [BRep_Tool.Pnt_s(TopoDS.Vertex(vertex)) for vertex in unique_shapes(source, TopAbs_VERTEX)]
    if not corners:
        return 0.0
    size = max(abs(value) for corner in (point, *corners) for value in (corner.X(), corner.Y(), corner.Z()))
    reach = max(1e-4, 1e-6 * size)
    distances = [gp_Vec(point, corner).Dot(direction) for corner in corners]
    # The end of the body first: that is where the halves meet.
    for end in (min(distances), max(distances)):
        if abs(end) <= reach:
            return end
    nearest = min(distances, key=abs)
    return nearest if abs(nearest) <= reach else 0.0


def mirror_shape(request, metadata=None):
    """Mirror copy of the source; MERGE fuses source and copy into one body and removes the seam faces."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Ax2, gp_Dir, gp_Trsf

    source = placed_shape(request["source"])
    point, direction = mirror_plane(request, source)
    transform = gp_Trsf()
    transform.SetMirror(gp_Ax2(point, gp_Dir(direction)))
    merging = request.get("mode") == "MERGE"
    lids = []
    if merging:
        try:
            # Open halves are closed first: their lids meet in the plane and vanish, which leaves a solid.
            source, lids = close_openings(source)
        except ValueError:
            pass   # an opening that is not flat: the surfaces are merged as they are
    mirrored = BRepBuilderAPI_Transform(source, transform, True)
    copy = mirrored.Shape()
    if metadata is not None:
        # The plane handle: the panel's double arrow sits on the plane, level with the body's centre, and drags
        # the plane's offset.
        from OCP.Bnd import Bnd_Box
        from OCP.BRepBndLib import BRepBndLib
        from OCP.gp import gp_Pnt, gp_Vec

        bounds = Bnd_Box()
        BRepBndLib.Add_s(source, bounds, False)
        anchor = point
        if not bounds.IsVoid():
            low, high = bounds.CornerMin(), bounds.CornerMax()
            centre = gp_Pnt((low.X() + high.X()) / 2, (low.Y() + high.Y()) / 2, (low.Z() + high.Z()) / 2)
            anchor = centre.Translated(direction.Multiplied(-gp_Vec(point, centre).Dot(direction)))
        metadata["offset_handle"] = {"point": [anchor.X(), anchor.Y(), anchor.Z()],
                                     "direction": [direction.X(), direction.Y(), direction.Z()],
                                     "value": request.get("offset", 0.0)}
        metadata["mirror_plane"] = [[point.X(), point.Y(), point.Z()], [direction.X(), direction.Y(), direction.Z()]]
    if not merging:
        return copy
    operation = boolean_operation("FUSE", source, copy)
    if not operation.IsDone():
        raise ValueError("Open CASCADE could not merge the mirrored halves.")
    result = operation.Shape()
    if lids:
        result = reopen("FUSE", operation, result, (source, copy),
                        (lids, [mirrored.ModifiedShape(lid) for lid in lids]))
    merged = unify_faces(result)
    if not is_valid(merged):
        raise ValueError("Merging the mirrored halves gave an invalid body.")
    if metadata is not None and len(unique_shapes(merged, TopAbs_SOLID_kind())) > 1:
        metadata["warning"] = "The halves do not touch: the result holds two separate solids."
    return merged


def boolean_fuzz(first, second):
    """Fuzzy value for a Boolean of `first` and `second`, or 0 to run it exactly.

    Bodies placed by Blender's float32 matrices land a few millionths of their coordinates off a face they
    were snapped flush with, and an exact Cut then leaves a micron-thin sliver of the base (a flickering
    face). A blanket fuzzy value is not safe: from about 1e-3 mm OCCT drops most cylinders of an array cut
    out of a large filleted body. So only a measured near-contact gets one, just above that gap: a planar
    face parallel to one of the other body within the float32 error of the coordinates, or a cylinder
    nearly on another one (same axis and radius)."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    bounds = Bnd_Box()
    for shape in (first, second):
        BRepBndLib.Add_s(shape, bounds, False)   # the same with or without a mesh on the shape
    if bounds.IsVoid():
        return 0.0
    reach = max(abs(value) for corner in (bounds.CornerMin(), bounds.CornerMax()) for value in corner.Coord())
    gap = near_contact_gap(first, second, max(BOOLEAN_FUZZ, reach * 1e-6))
    return 0.0 if gap is None else min(max(BOOLEAN_FUZZ, reach * 1e-6), 2 * gap + 1e-7)


BOOLEAN_FUZZ = 1e-5   # mm


def near_contact_gap(first, second, limit):
    """Largest gap in (exact, `limit`] between a plane or cylinder of `first` and a parallel plane or
    coaxial cylinder of `second`; None when no such pair exists.

    The gap is measured over the faces' boundaries, not only at the surfaces' origins: a body rotated in
    Blender (drawn on a side face, or turned 90 degrees) gets float32 matrix terms like -4.4e-8, so a
    cylinder cap whose centre sits exactly on a box face is still tilted against it. Measured at the
    origin that gap is 0, the Boolean ran exact and kept both coplanar faces overlapping (a flickering
    disc after Union, a leftover patch of the base after Cut)."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane

    exact = 1e-9

    def surfaces(shape):
        planes, cylinders = [], []
        for face in shape_faces(shape):
            surface = BRepAdaptor_Surface(face, False)
            kind = surface.GetType()
            if kind == GeomAbs_Plane:
                position = surface.Plane().Position()
                normal, origin = position.Direction(), position.Location()
                planes.append(((normal.X(), normal.Y(), normal.Z()), (origin.X(), origin.Y(), origin.Z()), face))
            elif kind == GeomAbs_Cylinder:
                cylinder = surface.Cylinder()
                axis, origin = cylinder.Axis().Direction(), cylinder.Location()
                cylinders.append(((axis.X(), axis.Y(), axis.Z()), (origin.X(), origin.Y(), origin.Z()),
                                  cylinder.Radius(), face))
        return planes, cylinders

    def boundary(face):
        """Points along the face's edges (ends and 8 spans each): where a tilt opens the widest gap."""
        points = []
        for edge in map(shape_cast("Edge"), unique_shapes(face, TopAbs_EDGE_kind())):
            if BRep_Tool.Degenerated_s(edge):
                continue
            curve = BRepAdaptor_Curve(edge)
            start, end = curve.FirstParameter(), curve.LastParameter()
            for step in range(9):
                point = curve.Value(start + (end - start) * step / 8)
                points.append((point.X(), point.Y(), point.Z()))
        return points

    def parallel(a, b):
        cross = (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
        return math.hypot(*cross) <= 1e-6

    def offset(normal, origin, point):
        return abs(sum(n * (p - o) for n, p, o in zip(normal, point, origin)))

    def off_axis(axis, origin, point):
        delta = [p - o for p, o in zip(point, origin)]
        along = sum(a * d for a, d in zip(axis, delta))
        return math.dist(delta, [a * along for a in axis])

    def plane_gap(plane, face):
        normal, origin = plane[:2]
        return max((offset(normal, origin, point) for point in boundary(face)), default=0.0)

    def cylinder_gap(cylinder, face):
        axis, origin, radius = cylinder[:3]
        return max((abs(off_axis(axis, origin, point) - radius) for point in boundary(face)), default=0.0)

    (planes_a, cylinders_a), (planes_b, cylinders_b) = surfaces(first), surfaces(second)
    found = None
    for plane in planes_a:
        normal, origin, face = plane
        for other in planes_b:
            other_normal, other_origin, other_face = other
            if not parallel(normal, other_normal) or offset(normal, origin, other_origin) > limit:
                continue
            gap = max(offset(normal, origin, other_origin), plane_gap(plane, other_face), plane_gap(other, face))
            if exact < gap <= limit:
                found = max(found or 0.0, gap)
    for cylinder in cylinders_a:
        axis, origin, radius, face = cylinder
        for other in cylinders_b:
            other_axis, other_origin, other_radius, other_face = other
            if not parallel(axis, other_axis):
                continue
            gap = max(abs(radius - other_radius), off_axis(axis, origin, other_origin))
            if gap > limit:
                continue
            gap = max(gap, cylinder_gap(cylinder, other_face), cylinder_gap(other, face))
            if exact < gap <= limit:
                found = max(found or 0.0, gap)
    return found


def separate_solids(shape):
    """The arguments a body gives a Boolean: normally the body itself, but the solids of a compound (an array)
    one by one when they may overlap each other, since a compound of overlapping solids is not a valid argument."""
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer

    solids = unique_shapes(shape, TopAbs_SOLID)
    if len(solids) < 2 or TopExp_Explorer(shape, TopAbs_FACE, TopAbs_SOLID).More():
        return [shape]
    boxes = [bounding_box(solid) for solid in solids]
    return solids if any(not a.IsOut(b) for a, b in itertools.combinations(boxes, 2)) else [shape]


def bounding_box(shape):
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    bounds = Bnd_Box()
    BRepBndLib.Add_s(shape, bounds, False)
    return bounds


def operands_fuzz(shapes):
    """`boolean_fuzz` for a base and any number of tools: tools that meet each other count as well."""
    first, *tools = shapes
    pairs = [(first, tool) for tool in tools]
    if len(tools) > 1:
        boxes = [bounding_box(tool) for tool in tools]
        pairs += [(tools[a], tools[b]) for a, b in itertools.combinations(range(len(tools)), 2)
                  if not boxes[a].IsOut(boxes[b])]
    return max((boolean_fuzz(a, b) for a, b in pairs), default=0.0)


def boolean_operation(kind, first, second, fuzz=None):
    """BRepAlgoAPI Cut/Fuse/Common; faces left a float32 step off flush (`boolean_fuzz`) meet. `second` may be a
    list of tools: tools that overlap each other must go in separately, never in one compound (a compound of
    overlapping solids is not a valid argument; Fuse then returns little more than the overlaps). `fuzz` is
    measured here unless given."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse

    operation = {"CUT": BRepAlgoAPI_Cut, "FUSE": BRepAlgoAPI_Fuse, "COMMON": BRepAlgoAPI_Common}[kind]()
    arguments, tools = (collection_type("shape_list")() for _ in range(2))
    arguments.Append(first)
    seconds = list(second) if isinstance(second, (list, tuple)) else [second]
    for tool in seconds:
        tools.Append(tool)
    operation.SetArguments(arguments)
    operation.SetTools(tools)
    if fuzz is None:
        fuzz = max((boolean_fuzz(first, tool) for tool in seconds), default=0.0)
    if fuzz:
        operation.SetFuzzyValue(fuzz)
    operation.Build()
    return operation


def flat_caps(shape):
    """Flat faces that close the open border of a surface body, openings with holes in them included. Raises
    ValueError when an opening is not flat."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.ShapeAnalysis import ShapeAnalysis_FreeBounds
    from OCP.ShapeFix import ShapeFix_Face
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_IN

    refused = ("This Boolean needs a solid, or an open body whose openings are flat. "
               "Close the curved opening with Patch first.")
    adjacency = edge_adjacency(shape)
    border = collection_type("shape_sequence")()
    for edge in map(shape_cast("Edge"), unique_shapes(shape, TopAbs_EDGE)):
        if BRep_Tool.Degenerated_s(edge) or not adjacency.Contains(edge):
            continue
        faces = list(adjacency.FindFromKey(edge))
        if len(faces) == 1 and not BRep_Tool.IsClosed_s(edge, shape_cast("Face")(faces[0])):
            border.Append(edge)
    if not border.Length():
        raise ValueError(refused)
    wires = collection_type("shape_sequence")()
    ShapeAnalysis_FreeBounds.ConnectEdgesToWires_s(border, 1e-6, False, wires)

    outlines = []   # (area, wire, flat face inside it, plane point, plane normal, a point of the wire)
    for number in range(1, wires.Length() + 1):
        wire = shape_cast("Wire")(wires.Value(number))
        if not BRep_Tool.IsClosed_s(wire):
            raise ValueError(refused)
        maker = BRepBuilderAPI_MakeFace(wire, True)
        if not maker.IsDone():
            raise ValueError(refused)
        face = maker.Face()
        curve = BRepAdaptor_Curve(shape_cast("Edge")(unique_shapes(wire, TopAbs_EDGE)[0]))
        middle = curve.Value((curve.FirstParameter() + curve.LastParameter()) / 2)
        outlines.append((face_area(face), wire, face, *outward_plane(face), middle))
    outlines.sort(key=lambda item: -item[0])

    # An outline inside another one of the same plane is a hole in its cap (a cutter ran through the opening).
    limit = max(1e-4, math.sqrt(box_area(shape)) * 1e-6)
    depths, caps = [], {}
    for number, (_, wire, face, point, normal, middle) in enumerate(outlines):
        around = [other for other in range(number)
                  if normal.IsParallel(outlines[other][4], 1e-5)
                  and on_plane(outlines[other][3], outlines[other][4], point, limit)
                  and BRepClass_FaceClassifier(outlines[other][2], middle, 1e-6).State() == TopAbs_IN]
        depths.append(len(around))
        if len(around) % 2 == 0:
            caps[number] = face, []
        else:
            caps[max(around, key=lambda other: depths[other])][1].append(wire)
    closed = []
    for face, holes in caps.values():
        if holes:
            maker = BRepBuilderAPI_MakeFace(face)
            for wire in holes:
                maker.Add(wire)
            fix = ShapeFix_Face(maker.Face())
            fix.Perform()   # turns the holes' wires the right way round
            face = shape_cast("Face")(fix.Face())
        closed.append(face)
    return closed


def on_plane(origin, normal, point, limit):
    from OCP.gp import gp_Vec

    return abs(gp_Vec(origin, point).Dot(normal)) <= limit


def outward_solids(shape):
    """The shape with every solid's faces turned outwards. An inside-out solid (an import, say) stands
    for all the space around it: Union with it loses the bodies and Cut keeps the wrong side."""
    from OCP.BRep import BRep_Builder
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.BRepLib import BRepLib
    from OCP.TopAbs import TopAbs_FACE, TopAbs_IN
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS_Compound

    solids, turned = [], False
    for item in unique_shapes(shape, TopAbs_SOLID_kind()):
        solid = shape_cast("Solid")(item)
        classifier = BRepClass3d_SolidClassifier(solid)
        classifier.PerformInfinitePoint(1e-6)
        if classifier.State() == TopAbs_IN:
            BRepLib.OrientClosedSolid_s(solid)
            turned = True
        solids.append(solid)
    if not turned or TopExp_Explorer(shape, TopAbs_FACE, TopAbs_SOLID_kind()).More():
        return shape
    if len(solids) == 1:
        return solids[0]
    builder, compound = BRep_Builder(), TopoDS_Compound()
    builder.MakeCompound(compound)
    for solid in solids:
        builder.Add(compound, solid)
    return compound


def close_openings(shape):
    """(solid, lids): a body for Booleans. A solid comes back as it is, with no lids; an open body (half of a
    mirrored part, a body after Remove Face) is closed by flat lids, which `reopen` takes out of the result."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
    from OCP.BRepLib import BRepLib
    from OCP.TopAbs import TopAbs_SHELL

    if unique_shapes(shape, TopAbs_SOLID_kind()):
        return outward_solids(shape), []
    caps = flat_caps(shape)
    for tolerance in (1e-6, 1e-4, SURFACE_TOLERANCE):   # borders of rounds are only approximately shared
        sewing = BRepBuilderAPI_Sewing(tolerance)
        for item in (shape, *caps):
            sewing.Add(item)
        sewing.Perform()
        shells = unique_shapes(sewing.SewedShape(), TopAbs_SHELL)
        if len(shells) != 1 or sewing.NbFreeEdges() or sewing.NbMultipleEdges():
            continue
        shell = shape_cast("Shell")(shells[0])
        shell.Closed(True)
        solid = BRepBuilderAPI_MakeSolid(shell).Solid()
        if not BRepLib.OrientClosedSolid_s(solid) or not is_valid(solid):
            continue
        if abs(solid_volume(solid)) <= 1e-9 * box_area(shape) ** 1.5:
            break
        sewn = [sewing.Modified(cap) for cap in caps]
        lids = [face for face in shape_faces(solid)
                if any(face.IsSame(item) for item in (*caps, *sewn))]
        if len(lids) == len(caps):
            return solid, lids
    raise ValueError("The open body could not be closed for the Boolean. Close it with Patch first.")


def reopen(kind, operation, result, operands, lids):
    """The Boolean's result without what is left of the operands' lids: an open body stays open where it was.
    `lids` holds a list for each operand, empty for a solid."""
    from OCP.BRep import BRep_Builder
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Plane
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopoDS import TopoDS_Compound, TopoDS_Shell

    index = shape_index(result, TopAbs_FACE)

    def pieces(face):
        return {index.FindIndex(piece) for piece in (face, *operation.Modified(face))} - {0}

    def borders(number):
        return unique_shapes(index.FindKey(number), TopAbs_EDGE)

    own, dropped = set(), set()   # faces of the open bodies themselves; what is left of their lids
    for operand, covers in zip(operands, lids):
        for face in shape_faces(operand) if covers else ():
            (dropped if any(face.IsSame(lid) for lid in covers) else own).update(pieces(face))
    dropped -= own
    if not dropped:
        return result   # the lids are gone: the Boolean closed the body
    rim = collection_type("shape_index")()
    for number in dropped:
        for edge in borders(number):
            rim.Add(edge)
    if kind == "FUSE":
        # The other body ends flush with the opening: its end belongs to the opening too.
        limit = max(1e-4, math.sqrt(box_area(result)) * 1e-6)
        planes = [outward_plane(lid) for covers in lids for lid in covers]
        for operand, covers in zip(operands, lids):
            for face in () if covers else shape_faces(operand):
                if BRepAdaptor_Surface(face).GetType() != GeomAbs_Plane:
                    continue
                point, normal = outward_plane(face)
                if any(normal.Dot(other) > 1 - 1e-9 and on_plane(origin, other, point, limit)
                       for origin, other in planes):
                    dropped.update(number for number in pieces(face) - own
                                   if any(rim.Contains(edge) for edge in borders(number)))
        for number in dropped:
            for edge in borders(number):
                rim.Add(edge)

    kept = [face for face in shape_faces(result) if index.FindIndex(face) not in dropped]
    groups = connected_faces(kept) if kept else []
    if kind == "FUSE":
        # What sticks out through the opening hangs on the lid alone: it goes with the lid.
        groups = [group for group in groups
                  if any(index.FindIndex(face) in own for face in group)
                  or not any(rim.Contains(edge) for face in group for edge in unique_shapes(face, TopAbs_EDGE))]
    if not groups:
        raise ValueError("The Boolean leaves nothing of the open body.")
    builder = BRep_Builder()
    shells = []
    for group in groups:
        shell = TopoDS_Shell()
        builder.MakeShell(shell)
        for face in group:
            builder.Add(shell, face)
        shells.append(shell)
    if len(shells) == 1:
        return shells[0]
    compound = TopoDS_Compound()
    builder.MakeCompound(compound)
    for shell in shells:
        builder.Add(compound, shell)
    return compound


def joined_tools(shapes, lids):
    """(shapes, lids) for an Intersection: tools that overlap each other are fused first, or their borders would
    cut the common volume into pieces. Separate tools stay as they are."""
    from OCP.TopAbs import TopAbs_SOLID

    pieces = [piece for shape in shapes[1:] for piece in separate_solids(shape)]
    if len(pieces) < 2:
        return shapes, lids
    operation = boolean_operation("FUSE", pieces[0], pieces[1:], operands_fuzz(shapes[1:]))
    if not operation.IsDone():
        raise ValueError("Open CASCADE could not join the bodies to intersect with.")
    joined = operation.Shape()
    if len(unique_shapes(joined, TopAbs_SOLID)) == sum(len(unique_shapes(piece, TopAbs_SOLID)) for piece in pieces):
        return shapes, lids
    joined, _ = merge_flush_faces(joined, operation, shapes[1:], operands_fuzz(shapes[1:]))
    if any(lids[1:]):
        raise ValueError("Intersection with overlapping bodies needs solids. Close the open body with Patch first.")
    return [shapes[0], joined], [lids[0], []]


def same_surface(first, second, tolerance):
    """Whether two faces lie on one plane or one cylinder, facing the same way."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
    from OCP.gp import gp_Vec

    a, b = BRepAdaptor_Surface(first, False), BRepAdaptor_Surface(second, False)
    if a.GetType() != b.GetType():
        return False
    if a.GetType() == GeomAbs_Plane:
        (origin, normal), (point, other) = outward_plane(first), outward_plane(second)
        return normal.Angle(other) <= 1e-6 and on_plane(origin, normal, point, tolerance)
    if a.GetType() == GeomAbs_Cylinder:
        a, b = a.Cylinder(), b.Cylinder()
        axis = a.Axis()
        gap = gp_Vec(axis.Location(), b.Location()).Crossed(gp_Vec(axis.Direction())).Magnitude()
        return (axis.Direction().IsParallel(b.Axis().Direction(), 1e-6) and gap <= tolerance
                and abs(a.Radius() - b.Radius()) <= tolerance)
    return False


def flush_edges(shape, tolerance):
    """Edges between two different faces of one plane or cylinder."""
    adjacency = edge_adjacency(shape)
    found = []
    for number in range(1, adjacency.Extent() + 1):
        faces = [shape_cast("Face")(face) for face in adjacency.FindFromIndex(number)]
        if len(faces) == 2 and not faces[0].IsSame(faces[1]) and same_surface(*faces, tolerance):
            found.append(adjacency.FindKey(number))
    return found


def merge_flush_faces(shape, operation, operands, fuzz=0.0):
    """(shape, history): the Boolean's result with the flush faces of different bodies joined into one, so no line
    is left where the bodies met. Lines a body already had on its own faces (Split Face, Loop Split) stay.
    `history` is None when nothing was joined."""
    from OCP.GProp import GProp_GProps
    from OCP.BRepGProp import BRepGProp
    from OCP.ShapeFix import ShapeFix_ShapeTolerance
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SOLID, TopAbs_VERTEX

    def volume(item):
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(item, props)
        return props.Mass()

    tolerance = max(1e-6, 2 * fuzz)
    flush = flush_edges(shape, tolerance)
    if not flush:
        return shape, None
    present = shape_index(shape, TopAbs_EDGE)
    drawn = collection_type("shape_map")()
    for operand in operands:
        for edge in flush_edges(operand, tolerance):
            for image in (edge, *operation.Modified(edge)):
                if present.Contains(image):
                    drawn.Add(image)
    if all(drawn.Contains(edge) for edge in flush):
        return shape, None
    try:
        unifier = ShapeUpgrade_UnifySameDomain(shape, True, True, False)
        unifier.SetSafeInputMode(True)
        unifier.SetLinearTolerance(tolerance)
        unifier.SetAngularTolerance(1e-6)
        unifier.KeepShapes(drawn)
        unifier.Build()
        merged = unifier.Shape()
        if fuzz and not merged.IsNull():
            # The bodies were a float32 step off flush, so part of a joined face's border lies that far off it.
            limits = ShapeFix_ShapeTolerance()
            before = shape_index(shape, TopAbs_FACE)
            for face in shape_faces(merged):
                if not before.Contains(face):
                    for kind in (TopAbs_EDGE, TopAbs_VERTEX):
                        limits.LimitTolerance(face, tolerance, 0.0, kind)
        if (merged.IsNull() or len(unique_shapes(merged, TopAbs_SOLID)) != len(unique_shapes(shape, TopAbs_SOLID))
                or len(unique_shapes(merged, TopAbs_FACE)) >= len(unique_shapes(shape, TopAbs_FACE))
                or not is_valid(merged) or not math.isclose(volume(merged), volume(shape), rel_tol=1e-5)):
            return shape, None
    except Exception as error:   # noqa: BLE001
        if not occt_error(error):
            raise
        return shape, None
    return merged, unifier.History()


def carried_numbers(numbers, old, new, history, kind):
    """The numbers of faces or edges of `old` in `new`, the shape `merge_flush_faces` made of it."""
    before, after = shape_index(old, kind), shape_index(new, kind)
    found = set()
    for number in numbers:
        item = before.FindKey(number)
        found.update(after.FindIndex(image) for image in (item, *history.Modified(item)))
    return sorted(found - {0})


def make_boolean(request, phase=0.0, metadata=None):
    """The first operand is the base; all the others are applied to it in one operation. Cut removes them all,
    Intersection keeps what the base shares with any of them."""
    kind = request["kind"]
    if kind == "CUT":
        phase = request.get("cut_phase", phase)
    closed = [close_openings(placed_shape(item, phase)) for item in request["operands"]]
    shapes, lids = [shape for shape, _ in closed], [covers for _, covers in closed]
    if len(shapes) < 2:
        raise ValueError("A Boolean needs at least two bodies.")
    if kind == "CUT":
        operation, shapes, phase = cut_operation(request, shapes, phase)
        if metadata is not None:
            metadata["cut_phase"] = phase
    else:
        if kind == "COMMON":
            shapes, lids = joined_tools(shapes, lids)
            pieces = shapes
        else:
            pieces = [piece for shape in shapes for piece in separate_solids(shape)]
        operation = boolean_operation(kind, pieces[0], pieces[1:], operands_fuzz(shapes))
        if not operation.IsDone():
            raise ValueError("Open CASCADE could not complete the boolean operation.")
    result = operation.Shape()
    # An open cutter cuts as the volume it encloses: its lid stays as a wall of the cut.
    if kind == "CUT":
        lids = [lids[0], *([] for _ in shapes[1:])]
    if any(lids):
        result = reopen(kind, operation, result, shapes, lids)
        if metadata is not None:
            metadata["open_body"] = True
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE

    junctions = boolean_junctions(result, operation, shapes) if kind == "FUSE" else []
    merged, history = merge_flush_faces(result, operation, shapes, operands_fuzz(shapes))
    if history is not None:
        junctions = carried_numbers(junctions, result, merged, history, TopAbs_EDGE)
    if metadata is not None:
        face_index = shape_index(result, TopAbs_FACE)
        affected = {face_index.FindIndex(piece) for tool in shapes[1:] for face in shape_faces(tool)
                    for piece in (face, *operation.Modified(face))}
        if kind != "CUT":
            affected.update(face_index.FindIndex(piece) for face in shape_faces(shapes[0])
                            for piece in operation.Modified(face))
        affected = sorted(affected - {0})
        metadata["history_faces"] = affected if history is None else carried_numbers(
            affected, result, merged, history, TopAbs_FACE)
    return merged, junctions


def cut_surface_area(operation, base, tools, result):
    """Area of the cutters' faces that the Cut leaves in the result, faces lying on the base excepted: zero
    when every cutter misses or only touches the base. The volume check it replaces integrated the whole body
    twice, 0.5 s on a body with 30 filleted cutouts; these few faces take milliseconds."""
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_FACE

    present = shape_index(result, TopAbs_FACE)
    on_base = collection_type("shape_index")()
    for face in shape_faces(base):
        on_base.Add(face)
        for piece in operation.Modified(face):
            on_base.Add(piece)
    area = 0.0
    for face in (face for tool in tools for face in shape_faces(tool)):
        for piece in (face, *operation.Modified(face)):
            if present.Contains(piece) and not on_base.Contains(piece):
                props = GProp_GProps()
                BRepGProp.SurfaceProperties_s(piece, props)
                area += props.Mass()
    return area


def box_area(shape):
    """Squared diagonal of the bounding box: an area scale for tolerances."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    bounds = Bnd_Box()
    BRepBndLib.Add_s(shape, bounds, False)
    return 0.0 if bounds.IsVoid() else bounds.SquareExtent()


def cut_operation(request, shapes, phase):
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer

    operands = request["operands"]
    # Changing a cylinder's parameter seam preserves its position, radius and height.
    offsets = (0, math.pi / 4, -math.pi / 4, math.pi / 8, -math.pi / 8) if any(
        item.get("cylinder") for item in operands
    ) else (0,)
    check = request.get("check_cut_overlap")
    no_overlap = removed_base = False
    for offset in offsets:
        angle = math.remainder(phase + offset, math.tau)
        first, *tools = (placed_shape(item, angle) if offset and item.get("cylinder") else shape
                         for item, shape in zip(operands, shapes, strict=True))
        pieces = [piece for tool in tools for piece in separate_solids(tool)]
        try:
            operation = boolean_operation("CUT", first, pieces, operands_fuzz([first, *tools]))
        except RuntimeError:
            continue
        if not operation.IsDone():
            continue
        result = operation.Shape()
        if result.IsNull() or not TopExp_Explorer(result, TopAbs_SOLID).More():
            removed_base = True
            continue
        if not is_valid(result):
            continue
        if check and cut_surface_area(operation, first, tools, result) <= max(1e-12, box_area(first) * 1e-9):
            no_overlap = True
            continue
        return operation, [first, *tools], angle
    if no_overlap:
        raise ValueError("Cut removed no volume. Move the cutter so it overlaps the base.")
    if removed_base:
        raise ValueError("Cut leaves no solid. Move or resize the cutter to retain part of the base.")
    raise ValueError("Open CASCADE could not produce valid Cut geometry.")


def make_wire(profile):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeWire
    from OCP.GC import GC_MakeArcOfCircle
    from OCP.Geom import Geom_BezierCurve, Geom_BSplineCurve
    from OCP.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Pnt

    if profile["kind"] == "CIRCLE":
        circle = gp_Circ(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), profile["radius"])
        return BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(circle).Edge()).Wire()
    if profile["kind"] == "WIRE":
        return shape_cast("Wire")(read_shape(profile["brep"]))
    if profile["kind"] == "HELIX":
        return make_helix(profile)
    if profile["kind"] == "BSPLINE":
        coordinates, values, counts = (profile[key] for key in ("poles", "knots", "multiplicities"))
        poles = collection_type("point_array")(1, len(coordinates))
        knots = collection_type("real_array")(1, len(values))
        multiplicities = collection_type("int_array")(1, len(counts))
        for index, point in enumerate(coordinates, 1):
            poles.SetValue(index, gp_Pnt(*point))
        for index, (value, count) in enumerate(zip(values, counts), 1):
            knots.SetValue(index, value)
            multiplicities.SetValue(index, count)
        spline = Geom_BSplineCurve(poles, knots, multiplicities, profile["degree"])
        edge = BRepBuilderAPI_MakeEdge(spline)
        if not edge.IsDone():
            raise ValueError("Open CASCADE could not create a curve from these control points.")
        return BRepBuilderAPI_MakeWire(edge.Edge()).Wire()

    wire = BRepBuilderAPI_MakeWire()
    for controls in profile["segments"]:
        if len(controls) == 2:
            edge = BRepBuilderAPI_MakeEdge(*(gp_Pnt(*point) for point in controls))
        elif len(controls) == 3:
            arc = GC_MakeArcOfCircle(*(gp_Pnt(*point) for point in controls))
            if not arc.IsDone():
                raise ValueError("Choose three non-collinear points for the arc.")
            edge = BRepBuilderAPI_MakeEdge(arc.Value())
        else:
            poles = collection_type("point_array")(1, len(controls))
            for index, point in enumerate(controls, 1):
                poles.SetValue(index, gp_Pnt(*point))
            edge = BRepBuilderAPI_MakeEdge(Geom_BezierCurve(poles))
        if not edge.IsDone():
            raise ValueError("A curve segment is degenerate. Check for coincident points.")
        wire.Add(edge.Edge())
        if not wire.IsDone():
            raise ValueError("The curve segments do not form a connected wire.")
    return wire.Wire()


def helix_end_radius(profile):
    end = profile.get("end_radius", 0.0) or profile["radius"]
    if not math.isfinite(end) or end <= 0:
        raise ValueError("The spiral end radius must be positive.")
    return end


def helix_radius(profile, share):
    """Radius at `share` (0..1) of the way along a spiral: constant, then easing to the end radius over the
    last `taper_turns` turns (all of them when 0)."""
    radius, end, turns = profile["radius"], helix_end_radius(profile), profile["turns"]
    taper = profile.get("taper_turns", 0.0)
    start = 0.0 if not taper or taper >= turns else 1 - taper / turns
    if share <= start:
        return radius
    t = (share - start) / (1 - start)
    if start > 0:
        t = t * t * (3 - 2 * t)   # smooth start of the taper where it leaves the straight coils
    return radius + (end - radius) * t


def tapered_helix(profile, sweep, end):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeWire
    from OCP.GeomAPI import GeomAPI_PointsToBSpline
    from OCP.GeomAbs import GeomAbs_C2
    from OCP.gp import gp_Pnt

    length, turns = profile["length"], profile["turns"]
    count = max(64, math.ceil(abs(turns) * 48))
    points = collection_type("point_array")(1, count + 1)
    for index in range(count + 1):
        share = index / count
        radius = helix_radius(profile, share)
        points.SetValue(index + 1, gp_Pnt(radius * math.cos(sweep * share), radius * math.sin(sweep * share),
                                          length * share))
    parameters = collection_type("real_array")(1, count + 1)
    for index in range(count + 1):
        parameters.SetValue(index + 1, index / count)
    tolerance = max(1e-4, min(profile["radius"], end) * 2e-5)
    # Parameters follow the turn angle, as on an exact helix: chord-length spacing bunches up where the radius
    # is small and the fitted curve then waves and loops there.
    curve = GeomAPI_PointsToBSpline(points, parameters, 3, 5, GeomAbs_C2, tolerance)
    if not curve.IsDone():
        raise ValueError("Open CASCADE could not create the tapered spiral.")
    return BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(curve.Curve()).Edge()).Wire()


def make_helix(profile):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeWire
    from OCP.BRepLib import BRepLib
    from OCP.Geom import Geom_CylindricalSurface
    from OCP.Geom2d import Geom2d_Line
    from OCP.gp import gp_Ax3, gp_Dir2d, gp_Pnt2d

    radius, length, turns = (profile[name] for name in ("radius", "length", "turns"))
    if not all(math.isfinite(value) and value > 0 for value in (radius, length, turns)):
        raise ValueError("Spiral radius, length and turns must be positive.")
    sweep = math.tau * turns * (-1 if profile.get("left_hand") else 1)
    end = helix_end_radius(profile)
    taper = profile.get("taper_turns", 0.0)
    if math.isclose(end, radius, rel_tol=1e-9):
        uv = Geom2d_Line(gp_Pnt2d(0, 0), gp_Dir2d(sweep, length))
        surface = Geom_CylindricalSurface(gp_Ax3(), radius)
        span = math.hypot(sweep, length)
    elif taper and taper < turns - 1e-9:
        return tapered_helix(profile, sweep, end)
    else:
        # An even taper is exact: a conical helix is a straight line on the cone's (angle, slant) plane.
        from OCP.Geom import Geom_ConicalSurface

        angle = math.atan2(end - radius, length)
        slant = length / math.cos(angle)
        uv = Geom2d_Line(gp_Pnt2d(0, 0), gp_Dir2d(sweep, slant))
        surface = Geom_ConicalSurface(gp_Ax3(), angle, radius)
        span = math.hypot(sweep, slant)
    builder = BRepBuilderAPI_MakeEdge(uv, surface, 0.0, span)
    if not builder.IsDone():
        raise ValueError("Open CASCADE could not create the spiral.")
    edge = builder.Edge()
    if not BRepLib.BuildCurve3d_s(edge, 1e-5, MaxSegment=max(64, math.ceil(turns) * 16)):
        raise ValueError("Open CASCADE could not prepare the spiral curve.")
    return BRepBuilderAPI_MakeWire(edge).Wire()


def close_revolve_profile(wire, origin, direction):
    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeWire
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.TopExp import TopExp
    from OCP.gp import gp_Vec

    edges = []
    walk = BRepTools_WireExplorer(wire)
    while walk.More():
        edges.append(walk.Current())
        walk.Next()
    if not edges:
        raise ValueError("The profile is empty.")
    start = BRep_Tool.Pnt_s(TopExp.FirstVertex_s(edges[0], True))
    end = BRep_Tool.Pnt_s(TopExp.LastVertex_s(edges[-1], True))
    along = gp_Vec(direction)
    on_axis = [origin.Translated(along.Multiplied(gp_Vec(origin, point).Dot(along))) for point in (end, start)]
    builder = BRepBuilderAPI_MakeWire(wire)
    for first, second in zip([end, *on_axis], [*on_axis, start]):
        if first.Distance(second) > 1e-6:
            builder.Add(BRepBuilderAPI_MakeEdge(first, second).Edge())
            if not builder.IsDone():
                raise ValueError("The profile could not be closed to the rotation axis.")
    return builder.Wire()


def revolve_profile(request):
    from OCP.Bnd import Bnd_Box
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_Transform
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.gp import gp_Ax1, gp_Ax3, gp_Dir, gp_Pnt, gp_Trsf

    degrees = request["angle"]
    if not math.isfinite(degrees) or not 1e-4 <= abs(degrees) <= 360:
        raise ValueError("Enter a nonzero rotation angle up to 360 degrees.")
    position, axis = request["origin"], request["direction"]
    if not all(math.isfinite(value) for value in (*position, *axis)) or math.hypot(*axis) < 1e-9:
        raise ValueError("Choose a valid rotation axis.")
    origin = gp_Pnt(*position)
    direction = gp_Dir(*axis)
    wire = make_wire(request["profile"])
    if request.get("close_to_axis") and not wire.Closed():
        wire = close_revolve_profile(wire, origin, direction)
    base = wire
    solid = wire.Closed()
    if solid:
        face = BRepBuilderAPI_MakeFace(wire, True)
        if not face.IsDone() or not is_valid(face.Face()):
            raise ValueError("The closed profile must bound a planar face.")
        base = face.Face()
        plane = BRepAdaptor_Surface(base).Plane()
        normal = plane.Axis().Direction()
        if plane.Distance(origin) > 1e-5 or abs(normal.Dot(direction)) > 1e-7:
            raise ValueError("Place the rotation axis in the closed profile's plane.")
        transform = gp_Trsf()
        transform.SetTransformation(gp_Ax3(origin, normal, direction))
        bounds = Bnd_Box()
        BRepBndLib.AddOptimal_s(BRepBuilderAPI_Transform(wire, transform, True).Shape(), bounds, False, False)
        if bounds.CornerMin().Y() < -1e-5 and bounds.CornerMax().Y() > 1e-5:
            raise ValueError("A solid profile must stay on one side of the rotation axis.")
    if degrees < 0:
        direction.Reverse()
    axis = gp_Ax1(origin, direction)
    builder = (BRepPrimAPI_MakeRevol(base, axis, True) if abs(degrees) == 360
               else BRepPrimAPI_MakeRevol(base, axis, math.radians(abs(degrees)), True))
    if not builder.IsDone():
        raise ValueError("Open CASCADE could not revolve this profile.")
    result = builder.Shape()
    if solid and not TopExp_Explorer(result, TopAbs_SOLID).More():
        raise ValueError("Open CASCADE could not create a solid from this profile.")
    return result


def back_length(request):
    """How far an extrusion also goes the other way from its profile (mm), 0 for one side."""
    back = float(request.get("back") or 0.0)
    if not math.isfinite(back) or back < 0:
        raise ValueError("Enter a second side of 0 mm or more.")
    return back if back >= 0.001 else 0.0


def both_ways(shape, vector, share):
    """(shape, vector) of a sweep that also reaches `share` x the vector's length behind the shape: one straight
    sweep from the far end of the second side, so no edge is left where the profile stands."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf

    if not share:
        return shape, vector
    shift = gp_Trsf()
    shift.SetTranslation(vector.Multiplied(-share))
    return BRepBuilderAPI_Transform(shape, shift, True).Shape(), vector.Multiplied(1 + share)


def make_extrusion(request):
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Vec

    profile = request["profile"]
    distance = request["distance"]
    if not math.isfinite(distance) or abs(distance) < 0.001:
        raise ValueError("Enter a nonzero extrusion distance (at least 0.001 mm).")
    direction = request.get("direction", (0, 0, 1))
    if len(direction) != 3 or not all(math.isfinite(value) for value in direction):
        raise ValueError("Choose a valid extrusion direction.")
    sweep = gp_Vec(*(distance * value for value in direction))
    if sweep.SquareMagnitude() < 1e-14:
        raise ValueError("The extrusion vector is too short.")
    base = make_wire(profile)
    if profile["closed"]:
        face = BRepBuilderAPI_MakeFace(base, True)
        if not face.IsDone() or not is_valid(face.Face()):
            raise ValueError("The closed profile must bound one planar face without self-intersections.")
        base = face.Face()
        normal = gp_Vec(BRepAdaptor_Surface(base).Plane().Axis().Direction())
        if abs(sweep.Dot(normal)) <= sweep.Magnitude() * 1e-8:
            raise ValueError("Choose a direction that leaves the plane of the closed profile.")
    prism = BRepPrimAPI_MakePrism(*both_ways(base, sweep, back_length(request) / abs(distance)))
    if not prism.IsDone() or not is_valid(prism.Shape()):
        raise ValueError("Open CASCADE could not extrude the profile.")
    return prism.Shape()


def offset_source(request):
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepTools import BRepTools
    from OCP.GeomAbs import GeomAbs_Plane
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_WIRE

    if "profile" in request:
        return shape_cast("Wire")(placed_shape(request)), None, None
    body = placed_shape(request)
    if face_id := request.get("face"):
        face = face_at(body, face_id)
        face_plane(face)
        return BRepTools.OuterWire_s(face), body, face
    edge_map = shape_index(body, TopAbs_EDGE)
    indices = request.get("edges", ())
    if not indices or any(not 1 <= index <= edge_map.Extent() for index in indices):
        raise ValueError("Select a planar face or a connected chain of CAD edges.")
    edges = [edge_map.FindKey(index) for index in indices]
    supports = []
    for face in shape_faces(body):
        if BRepAdaptor_Surface(face).GetType() != GeomAbs_Plane:
            continue
        boundary = shape_index(face, TopAbs_EDGE)
        if not all(boundary.Contains(edge) for edge in edges):
            continue
        supports.append(face)
        for loop in unique_shapes(face, TopAbs_WIRE):
            boundary = shape_index(loop, TopAbs_EDGE)
            if boundary.Extent() == len(edges) and all(boundary.Contains(edge) for edge in edges):
                return shape_cast("Wire")(loop), body, face
    wire = connected_wire(edges)
    if request["mode"] in {"SECTION", "FACE"} and not wire.Closed() and len(supports) != 1 and not (
            request["mode"] == "SECTION" and request.get("flow")):
        raise ValueError("Select a planar face or an edge chain on one face.")
    return wire, body, supports[0] if supports else None


def offset_section(body, origin, normal, distance):
    from OCP.Bnd import Bnd_Box
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse, BRepAlgoAPI_Splitter
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.gp import gp_Dir, gp_Pln, gp_Vec

    solids = unique_shapes(body, TopAbs_SOLID)
    if len(solids) != 1:
        raise ValueError("Along Body requires one closed solid.")
    bounds = Bnd_Box()
    BRepBndLib.AddOptimal_s(body, bounds, False)
    if bounds.IsVoid() or bounds.IsOpen():
        raise ValueError("The body must have finite dimensions.")
    plane_point = origin.Translated(normal.Multiplied(distance))
    middle = bounds.CornerMin().Translated(gp_Vec(bounds.CornerMin(), bounds.CornerMax()).Multiplied(.5))
    center = middle.Translated(normal.Multiplied(gp_Vec(middle, plane_point).Dot(normal)))
    span = math.sqrt(bounds.SquareExtent())
    cutter = BRepBuilderAPI_MakeFace(gp_Pln(center, gp_Dir(normal)), -span, span, -span, span).Face()
    arguments, tools = collection_type("shape_list")(), collection_type("shape_list")()
    arguments.Append(body)
    tools.Append(cutter)
    split = BRepAlgoAPI_Splitter()
    split.SetArguments(arguments)
    split.SetTools(tools)
    split.Build()
    pieces = unique_shapes(split.Shape(), TopAbs_SOLID) if split.IsDone() else []
    if len(pieces) < 2:
        raise ValueError("The shifted section must cross the body. Try another distance or sign.")
    arguments.Clear()
    tools.Clear()
    arguments.Append(pieces[0])
    for piece in pieces[1:]:
        tools.Append(piece)
    fuse = BRepAlgoAPI_Fuse()
    fuse.SetArguments(arguments)
    fuse.SetTools(tools)
    fuse.Build()
    if not fuse.IsDone():
        raise ValueError("Could not keep the section as edges on one body.")
    return fuse.Shape()


FLOW_LIMIT = 160   # source pieces followed across faces before the walk stops


def flow_plane(face):
    """(point, unit normal) of a planar face, or None for a curved one."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Plane

    if BRepAdaptor_Surface(face).GetType() != GeomAbs_Plane:
        return None
    return face_plane(face)


def flow_inside(face, point, tolerance):
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.TopAbs import TopAbs_IN

    return BRepClass_FaceClassifier(face, point, tolerance).State() == TopAbs_IN


def flow_inward(face, normal, middle, tangent, step):
    """Unit vector in the face's plane, across the edge at `middle`, pointing into the face."""
    side = normal.Crossed(tangent)
    if side.SquareMagnitude() < 1e-20:
        return None
    side.Normalize()
    if flow_inside(face, middle.Translated(side.Multiplied(step)), step * .1):
        return side
    if flow_inside(face, middle.Translated(side.Multiplied(-step)), step * .1):
        return side.Reversed()
    return None


def flow_edge_frame(edge, reverse=False):
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.gp import gp_Pnt, gp_Vec

    curve = BRepAdaptor_Curve(edge)
    middle, tangent = gp_Pnt(), gp_Vec()
    curve.D1((curve.FirstParameter() + curve.LastParameter()) / 2, middle, tangent)
    if reverse:
        tangent.Reverse()
    if tangent.SquareMagnitude() > 1e-20:
        tangent.Normalize()
    return curve, middle, tangent


def flow_segment(first, second):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge

    return BRepBuilderAPI_MakeEdge(first, second).Edge() if first.Distance(second) > 1e-7 else None


def flow_ring(disk, inner):
    """`disk` with the circle `inner` as its hole, or None. No Boolean: on two big circles a hair apart the
    Boolean takes seconds (its time grows with radius / gap)."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace

    whole = face_area(disk)
    for wire in (inner.Reversed(), inner):
        maker = BRepBuilderAPI_MakeFace(disk)
        maker.Add(shape_cast("Wire")(wire))
        # A hole wound the wrong way adds its area instead of taking it away.
        if maker.IsDone() and face_area(maker.Face()) < whole:
            return maker.Face()
    return None


def flow_clear_front(front, flat, boundary, tolerance, samples=32):
    """Whether a closed front lies wholly inside its face without touching the boundary, so it needs no
    trimming (the Boolean is slow next to a big circle, see `flow_ring`)."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.TopAbs import TopAbs_IN

    curve = BRepAdaptor_Curve(front)
    if not curve.IsClosed():
        return False
    gap = BRepExtrema_DistShapeShape(front, boundary)
    if not gap.IsDone() or not gap.NbSolution() or gap.Value() <= tolerance:
        return False
    first, last = curve.FirstParameter(), curve.LastParameter()
    return all(BRepClass_FaceClassifier(flat.dev, curve.Value(first + (last - first) * index / samples), 1e-7).State()
               == TopAbs_IN for index in range(samples))


class FlowSource:
    """Points at a known distance from the selected chain, unfolded into the plane of the face being filled.
    LINE: distance grows along `w` from the line through `o`; RADIAL: with the radius around `c`
    (`sigma` -1: toward the centre). `a`, `b` bound the piece (its window), `base` is its edge (None: a point)."""

    def __init__(self, **values):
        self.entry = None
        self.base = None
        self.__dict__.update(values)

    def moved(self, transform, **values):
        from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform

        copy = FlowSource(**{**self.__dict__, **values})
        for name in ("o", "c", "a", "b"):
            if getattr(copy, name, None) is not None:
                setattr(copy, name, getattr(copy, name).Transformed(transform))
        for name in ("w", "u", "normal"):
            if getattr(copy, name, None) is not None:
                setattr(copy, name, getattr(copy, name).Transformed(transform))
        if copy.base is not None:
            copy.base = shape_cast("Edge")(BRepBuilderAPI_Transform(copy.base, transform, True).Shape())
        return copy

    def distance(self, point):
        from OCP.gp import gp_Vec

        if self.kind == "LINE":
            return gp_Vec(self.o, point).Dot(self.w)
        return self.sigma * (self.c.Distance(point) - self.r0)

    def angle(self, point):
        from OCP.gp import gp_Vec

        offset = gp_Vec(self.c, point)
        value = math.atan2(offset.Dot(self.normal.Crossed(self.u)), offset.Dot(self.u))
        while value < self.alpha0 - 1e-9:
            value += math.tau
        return value

    def ray(self, point):
        from OCP.gp import gp_Vec

        if self.kind == "LINE":
            return self.w
        radial = gp_Vec(self.c, point)
        if radial.SquareMagnitude() < 1e-20:
            return None
        radial.Normalize()
        return radial.Multiplied(self.sigma)

    def at_angle(self, angle, radius):
        return self.c.Translated(self.u.Multiplied(math.cos(angle) * radius)
                                 .Added(self.normal.Crossed(self.u).Multiplied(math.sin(angle) * radius)))

    def build(self, reach):
        """(band face, front edge or None) for the given total distance."""
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
        from OCP.Geom import Geom_Circle
        from OCP.gp import gp_Ax2, gp_Dir

        if self.kind == "LINE":
            ends = [point.Translated(self.w.Multiplied(reach - self.distance(point))) for point in (self.a, self.b)]
            front = flow_segment(ends[0], ends[1])
            pieces = [self.base or flow_segment(self.a, self.b), flow_segment(self.b, ends[1]), front,
                      flow_segment(ends[0], self.a)]
        else:
            radius = self.r0 + self.sigma * reach
            if radius > 1e-7:
                circle = Geom_Circle(gp_Ax2(self.c, gp_Dir(self.normal), gp_Dir(self.u)), radius)
                if self.alpha1 - self.alpha0 >= math.tau - 1e-9:
                    front = BRepBuilderAPI_MakeEdge(circle).Edge()
                else:
                    front = BRepBuilderAPI_MakeEdge(circle, self.alpha0, self.alpha1).Edge()
                ends = [self.at_angle(self.alpha0, radius), self.at_angle(self.alpha1, radius)]
            else:
                front, ends = None, [self.c, self.c]
            if self.alpha1 - self.alpha0 >= math.tau - 1e-9:
                pieces = [front] if self.base is None else [self.base, front]
            else:
                start = self.a if self.a is not None else self.c
                end = self.b if self.b is not None else self.c
                pieces = [self.base or flow_segment(start, end), flow_segment(end, ends[1]), front,
                          flow_segment(ends[0], start)]
        pieces = [piece for piece in pieces if piece is not None]
        try:
            if self.kind == "RADIAL" and self.alpha1 - self.alpha0 >= math.tau - 1e-9:
                # A whole ring: the disk of the larger circle less the smaller one.
                from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut

                outer, inner = (front, self.base) if self.sigma > 0 else (self.base, front)
                if outer is None:
                    return None, front
                disk = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(outer).Wire(), True).Face()
                if inner is None:
                    band = disk
                else:
                    band = flow_ring(disk, BRepBuilderAPI_MakeWire(inner).Wire())
                    if band is None:
                        hole = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(inner).Wire(), True).Face()
                        faces = unique_shapes(BRepAlgoAPI_Cut(disk, hole).Shape(), TopAbs_FACE_kind())
                        band = shape_cast("Face")(faces[0]) if len(faces) == 1 else None
            else:
                builder = BRepBuilderAPI_MakeWire()
                for piece in pieces:
                    builder.Add(piece)
                if not builder.IsDone():
                    return None, front
                maker = BRepBuilderAPI_MakeFace(builder.Wire(), True)
                band = maker.Face() if maker.IsDone() else None
        except RuntimeError:
            return None, front
        return band, front


class FlowFace:
    """A face of the walk with its flat development: a planar face is its own development; a cylinder
    (a fillet) is rolled out flat, (radius * angle, height) in the XY plane, which keeps lengths on it."""

    def __init__(self, face):
        from OCP.BRep import BRep_Tool
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
        from OCP.TopAbs import TopAbs_EDGE
        from OCP.gp import gp_Vec

        self.face = face
        surface = BRepAdaptor_Surface(face)
        self.edges = [shape_cast("Edge")(edge) for edge in unique_shapes(face, TopAbs_EDGE)]
        if surface.GetType() == GeomAbs_Plane:
            self.kind, self.dev = "PLANE", face
            self.normal = face_plane(face)[1]
            self.dev_edges = list(self.edges)
            return
        if surface.GetType() != GeomAbs_Cylinder or any(BRep_Tool.IsClosed_s(edge, face) for edge in self.edges):
            raise ValueError("unsupported")
        self.kind, self.surface = "CYLINDER", surface
        self.radius = surface.Cylinder().Radius()
        self.normal = gp_Vec(0, 0, 1)
        self.vertices = {}
        self.dev_edges = [self.develop_edge(edge) for edge in self.edges]
        self.dev = self.develop_face()

    def dev_point(self, u, v):
        from OCP.gp import gp_Pnt

        return gp_Pnt(self.radius * u, v, 0)

    def dev_vertex(self, vertex):
        from OCP.BRep import BRep_Tool
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex

        for key, made in self.vertices.items():
            if key.IsSame(vertex):
                return made
        uv = BRep_Tool.Parameters_s(vertex, self.face)
        made = BRepBuilderAPI_MakeVertex(self.dev_point(uv.X(), uv.Y())).Vertex()
        self.vertices[vertex] = made
        return made

    def develop_edge(self, edge):
        from OCP.BRep import BRep_Tool
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
        from OCP.Geom2dAdaptor import Geom2dAdaptor_Curve
        from OCP.GeomAPI import GeomAPI_PointsToBSpline
        from OCP.GeomAbs import GeomAbs_Line
        from OCP.TopAbs import TopAbs_FORWARD
        from OCP.TopExp import TopExp

        forward = shape_cast("Edge")(edge.Oriented(TopAbs_FORWARD))
        curve = BRep_Tool.CurveOnSurface_s(forward, self.face, 0.0, 0.0)
        if isinstance(curve, tuple):
            curve = curve[0]
        first, last = BRep_Tool.Range_s(forward)
        ends = [self.dev_vertex(TopExp.FirstVertex_s(forward)), self.dev_vertex(TopExp.LastVertex_s(forward))]
        if Geom2dAdaptor_Curve(curve).GetType() == GeomAbs_Line:
            return BRepBuilderAPI_MakeEdge(ends[0], ends[1]).Edge()
        count = 24
        points = collection_type("point_array")(1, count + 1)
        for index in range(count + 1):
            uv = curve.Value(first + (last - first) * index / count)
            points.SetValue(index + 1, self.dev_point(uv.X(), uv.Y()))
        fitted = GeomAPI_PointsToBSpline(points, 3, 8)
        return BRepBuilderAPI_MakeEdge(fitted.Curve(), ends[0], ends[1]).Edge()

    def develop_face(self):
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
        from OCP.BRepTools import BRepTools, BRepTools_WireExplorer

        builder = BRepBuilderAPI_MakeWire()
        walk = BRepTools_WireExplorer(BRepTools.OuterWire_s(self.face), self.face)
        while walk.More():
            builder.Add(self.dev_edge(walk.Current()))
            walk.Next()
        return BRepBuilderAPI_MakeFace(builder.Wire(), True).Face()

    def dev_edge(self, edge):
        return next(dev for original, dev in zip(self.edges, self.dev_edges) if original.IsSame(edge))

    def ends(self, edge):
        """Development points of the edge's first and last vertex (orientation ignored)."""
        from OCP.BRep import BRep_Tool
        from OCP.TopAbs import TopAbs_FORWARD
        from OCP.TopExp import TopExp

        forward = shape_cast("Edge")(edge.Oriented(TopAbs_FORWARD))
        vertices = TopExp.FirstVertex_s(forward), TopExp.LastVertex_s(forward)
        if self.kind == "PLANE":
            return [BRep_Tool.Pnt_s(vertex) for vertex in vertices]
        return [BRep_Tool.Pnt_s(self.dev_vertex(vertex)) for vertex in vertices]

    def frame3d(self, dev_middle, dev_vector):
        """(outward normal, the dev direction as a 3D direction) at a point of the development."""
        from OCP.BRepLProp import BRepLProp_SLProps
        from OCP.TopAbs import TopAbs_REVERSED
        from OCP.gp import gp_Pnt, gp_Vec

        if self.kind == "PLANE":
            return self.normal, dev_vector
        u, v = dev_middle.X() / self.radius, dev_middle.Y()
        point, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
        self.surface.D1(u, v, point, du, dv)
        props = BRepLProp_SLProps(self.surface, u, v, 1, 1e-9)
        normal = gp_Vec(props.Normal().XYZ())
        if self.face.Orientation() == TopAbs_REVERSED:
            normal.Reverse()
        du.Normalize()
        dv.Normalize()
        return normal, du.Multiplied(dev_vector.X()).Added(dv.Multiplied(dev_vector.Y()))

    def back(self, piece):
        """A development edge laid back onto the real face."""
        if self.kind == "PLANE":
            return piece
        from OCP.BRepAdaptor import BRepAdaptor_Curve
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
        from OCP.BRepLib import BRepLib
        from OCP.BRep import BRep_Tool
        from OCP.Geom2d import Geom2d_Line, Geom2d_TrimmedCurve
        from OCP.gp import gp_Dir2d
        from OCP.Geom2dAPI import Geom2dAPI_PointsToBSpline
        from OCP.GeomAbs import GeomAbs_Line
        from OCP.gp import gp_Pnt2d

        curve = BRepAdaptor_Curve(piece)
        first, last = curve.FirstParameter(), curve.LastParameter()
        to_uv = lambda point: gp_Pnt2d(point.X() / self.radius, point.Y())
        if curve.GetType() == GeomAbs_Line:
            start, end = to_uv(curve.Value(first)), to_uv(curve.Value(last))
            length = start.Distance(end)
            if length < 1e-12:
                raise ValueError("A degenerate piece.")
            uv = Geom2d_TrimmedCurve(Geom2d_Line(start, gp_Dir2d(end.X() - start.X(), end.Y() - start.Y())), 0.0, length)
        else:
            count = 32
            points = collection_type("pnt2d_array")(1, count + 1)
            for index in range(count + 1):
                points.SetValue(index + 1, to_uv(curve.Value(first + (last - first) * index / count)))
            uv = Geom2dAPI_PointsToBSpline(points, 3, 8).Curve()
        edge = BRepBuilderAPI_MakeEdge(uv, BRep_Tool.Surface_s(self.face)).Edge()
        BRepLib.BuildCurves3d_s(edge, 1e-6)
        return edge


def flow_faces():
    """FlowFace per face, built once; None for faces the walk cannot roll out."""
    cache = []

    def get(face):
        for key, value in cache:
            if key.IsSame(face):
                return value
        try:
            value = FlowFace(face)
        except (ValueError, RuntimeError):
            value = None
        cache.append((face, value))
        return value

    return get


def flow_sources_from_chain(body, wire, ancestors, positive_face, distance, step, faces):
    """Sources on the faces next to the chain on the side picked by the distance's sign. Returns
    (sources by FlowFace, a face on that side could not be rolled out, chain edges)."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.TopAbs import TopAbs_REVERSED

    chain = []
    walk = BRepTools_WireExplorer(wire)
    while walk.More():
        chain.append(shape_cast("Edge")(walk.Current()))
        walk.Next()
    sides = []
    for edge in chain:
        if not ancestors.Contains(edge):
            raise ValueError("The selected edges are not on the body.")
        unique = []
        for face in ancestors.FindFromKey(edge):
            if not any(face.IsSame(other) for other in unique):
                unique.append(shape_cast("Face")(face))
        reverse = edge.Orientation() == TopAbs_REVERSED
        _, middle, tangent = flow_edge_frame(edge, reverse)
        labelled = []
        for face in unique:
            flat = faces(face)
            if flat is None:
                labelled.append((face, None, None, None))
                continue
            dev = flat.dev_edge(edge)
            _, dev_middle, dev_tangent = flow_edge_frame(dev, reverse)
            inward = flow_inward(flat.dev, flat.normal, dev_middle, dev_tangent, step)
            if inward is None:
                continue
            normal3, inward3 = flat.frame3d(dev_middle, inward)
            left = normal3.Crossed(tangent).Dot(inward3) > 0
            labelled.append((face, left, inward, (flat, dev, reverse)))
        sides.append((edge, labelled))
    positive = True
    if positive_face is not None:
        for _, labelled in sides:
            for face, left, _, _ in labelled:
                if face.IsSame(positive_face) and left is not None:
                    positive = left
    wanted = positive if distance > 0 else not positive
    by_face, curved, previous = [], False, None
    for edge, labelled in sides:
        picked = [item for item in labelled if item[1] is None or item[1] == wanted]
        if len(labelled) == 2 and any(item[1] is None for item in labelled):
            # One neighbour cannot be rolled out: it lies on the wanted side when the other does not.
            known = next(item for item in labelled if item[1] is not None)
            picked = [known] if known[1] == wanted else [item for item in labelled if item[1] is None]
        for face, left, inward, info in picked:
            if info is None:
                curved = True
                continue
            flat, dev, reverse = info
            source = flow_edge_source(dev, BRepAdaptor_Curve(dev), inward, flat.normal)
            source.chain_edge, source.reverse = edge, reverse
            entry = next((item for item in by_face if item[0] is flat), None)
            if entry is None:
                entry = (flat, [])
                by_face.append(entry)
            if previous is not None and previous[0] is flat:
                joint = flow_joint(previous[1], source, flat.normal)
                if joint is not None:
                    entry[1].append(joint)
            entry[1].append(source)
            previous = (flat, source)
    if not wire.Closed() and chain:
        # Open chain: carry the line on past each end along the end's tangent, so it reaches the face border.
        span = shape_size(body)
        for edge, last in ((chain[0], False), (chain[-1], True)):
            for flat, sources in by_face:
                source = next((item for item in sources if getattr(item, "chain_edge", None) is not None
                               and item.chain_edge.IsSame(edge) and item.kind != "CURVE"), None)
                if source is not None:
                    extension = flow_extension(source.base, source.reverse, source, last, span)
                    if extension is not None:
                        sources.append(extension)
    return by_face, curved, chain


def flow_extension(edge, reverse, source, last, span):
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.gp import gp_Pnt, gp_Vec

    curve = BRepAdaptor_Curve(edge)
    at_last = last != reverse
    point, tangent = gp_Pnt(), gp_Vec()
    curve.D1(curve.LastParameter() if at_last else curve.FirstParameter(), point, tangent)
    if tangent.SquareMagnitude() < 1e-20:
        return None
    tangent.Normalize()
    if not at_last:
        tangent.Reverse()
    ray = source.ray(point)
    if ray is None:
        return None
    ray = gp_Vec(ray.XYZ())
    ray.Subtract(tangent.Multiplied(ray.Dot(tangent)))
    if ray.SquareMagnitude() < 1e-12:
        return None
    ray.Normalize()
    return FlowSource(kind="LINE", o=point, w=ray, a=point, b=point.Translated(tangent.Multiplied(span)),
                      base=None, normal=gp_Vec(source.normal.XYZ()), extension=True)


def flow_edge_source(edge, curve, inward, normal):
    from OCP.BRep import BRep_Tool
    from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Line
    from OCP.TopExp import TopExp
    from OCP.gp import gp_Vec

    first, last = (BRep_Tool.Pnt_s(TopExp.FirstVertex_s(edge)), BRep_Tool.Pnt_s(TopExp.LastVertex_s(edge)))
    kind = curve.GetType()
    if kind == GeomAbs_Line:
        middle = curve.Value((curve.FirstParameter() + curve.LastParameter()) / 2)
        return FlowSource(kind="LINE", o=middle, w=gp_Vec(inward.XYZ()), a=first, b=last, base=edge,
                          normal=gp_Vec(normal.XYZ()))
    if kind == GeomAbs_Circle:
        circle = curve.Circle()
        center = circle.Location()
        middle = curve.Value((curve.FirstParameter() + curve.LastParameter()) / 2)
        sigma = 1 if gp_Vec(center, middle).Dot(inward) > 0 else -1
        u = gp_Vec(circle.XAxis().Direction())
        source = FlowSource(kind="RADIAL", c=center, sigma=sigma, r0=circle.Radius(), u=u,
                            normal=gp_Vec(normal.XYZ()), alpha0=0.0, alpha1=math.tau, a=None, b=None, base=edge)
        if not BRep_Tool.IsClosed_s(edge) and first.Distance(last) > 1e-7:
            start = source.angle(first)
            source.alpha0 = start
            if source.angle(middle) < source.angle(last):
                source.alpha1, source.a, source.b = source.angle(last), first, last
            else:                                   # the arc runs clockwise around the face normal
                source.alpha0 = 0.0
                low = source.angle(last)
                source.alpha0 = low
                source.alpha1, source.a, source.b = source.angle(first), last, first
        return source
    return FlowSource(kind="CURVE", base=edge, inward=inward, normal=gp_Vec(normal.XYZ()))


def flow_joint(before, after, normal):
    """Round fill where two chain pieces on one face turn away from the band (a convex corner)."""
    from OCP.BRep import BRep_Tool
    from OCP.TopExp import TopExp
    from OCP.gp import gp_Vec

    if before.kind == "CURVE" or after.kind == "CURVE":
        return None
    shared = None
    for one in (TopExp.FirstVertex_s(before.base), TopExp.LastVertex_s(before.base)):
        for two in (TopExp.FirstVertex_s(after.base), TopExp.LastVertex_s(after.base)):
            if one.IsSame(two):
                shared = BRep_Tool.Pnt_s(one)
    if shared is None:
        return None
    rays = [before.ray(shared), after.ray(shared)]
    if any(ray is None for ray in rays) or rays[0].Angle(rays[1]) < 1e-4:
        return None
    u = gp_Vec(rays[0].XYZ())
    turn = math.atan2(u.Crossed(rays[1]).Dot(normal), u.Dot(rays[1]))
    if turn < 0:
        u, turn = gp_Vec(rays[1].XYZ()), -turn
    return FlowSource(kind="RADIAL", c=shared, sigma=1, r0=0.0, u=u, normal=gp_Vec(normal.XYZ()),
                      alpha0=0.0, alpha1=turn, a=None, b=None, base=None)


def flow_window(edge, band, tolerance):
    """Ends of the stretch of `edge` covered by `band` (None if it is shorter than `tolerance`)."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.TopAbs import TopAbs_VERTEX
    from OCP.gp import gp_Vec

    common = BRepAlgoAPI_Common(edge, band)
    if not common.IsDone():
        return None
    points = [BRep_Tool.Pnt_s(shape_cast("Vertex")(vertex))
              for vertex in unique_shapes(common.Shape(), TopAbs_VERTEX)]
    if len(points) < 2:
        return None
    curve = BRepAdaptor_Curve(edge)
    start = curve.Value(curve.FirstParameter())
    along = gp_Vec(start, curve.Value(curve.LastParameter()))
    if along.SquareMagnitude() < 1e-20:
        return None
    along.Normalize()
    points.sort(key=lambda point: gp_Vec(start, point).Dot(along))
    if points[0].Distance(points[-1]) < tolerance:
        return None
    return points[0], points[-1]


def flow_exits(source, window, edge, here, step):
    """True when the rays of `source` leave face `here` through `window` (they would go on to the neighbour)."""
    from OCP.gp import gp_Vec

    a, b = window
    middle = a.Translated(gp_Vec(a, b).Multiplied(.5))
    start, end = here.ends(edge)
    along = gp_Vec(start, end)
    if along.Magnitude() < 1e-12:
        return False
    along.Normalize()
    inward = flow_inward(here.dev, here.normal, start.Translated(gp_Vec(start, end).Multiplied(.5)), along, step)
    ray = source.ray(middle)
    return inward is not None and ray is not None and ray.Dot(inward) < -1e-6


def flow_cross(source, window, edge, here, there, reach, tolerance):
    """The part of `source` that leaves face `here` through `window` of `edge`, moved into the development of
    face `there` so that both developments lie flat on either side of the shared edge."""
    from OCP.gp import gp_Ax3, gp_Dir, gp_Trsf, gp_Vec

    a, b = window
    middle = a.Translated(gp_Vec(a, b).Multiplied(.5))
    if all(source.distance(point) >= reach - tolerance for point in (a, b, middle)):
        return None
    start_here, end_here = here.ends(edge)
    start_there, end_there = there.ends(edge)
    along_here, along_there = gp_Vec(start_here, end_here), gp_Vec(start_there, end_there)
    if along_here.Magnitude() < tolerance or along_there.Magnitude() < tolerance:
        return None
    along_here.Normalize()
    along_there.Normalize()
    step = max(tolerance * 10, a.Distance(b) * 1e-3)
    centre_here = start_here.Translated(gp_Vec(start_here, end_here).Multiplied(.5))
    centre_there = start_there.Translated(gp_Vec(start_there, end_there).Multiplied(.5))
    inward_here = flow_inward(here.dev, here.normal, centre_here, along_here, step)
    inward_there = flow_inward(there.dev, there.normal, centre_there, along_there, step)
    ray = source.ray(middle)
    if inward_here is None or inward_there is None or ray is None or ray.Dot(inward_here) > -1e-6:
        return None                         # the rays run into this face here, not out through the edge
    away = inward_there.Reversed()
    origin = gp_Ax3(start_here, gp_Dir(along_here.Crossed(inward_here)), gp_Dir(along_here))
    target = gp_Ax3(start_there, gp_Dir(along_there.Crossed(away)), gp_Dir(along_there))
    move = gp_Trsf()
    move.SetDisplacement(origin, target)
    if source.kind == "LINE":
        child = source.moved(move, a=a, b=b, base=flow_segment(a, b))
    else:
        if source.angle(a) > source.angle(b):
            a, b = b, a
        alphas = source.angle(a), source.angle(b)
        child = source.moved(move, a=a, b=b, base=flow_segment(a, b), alpha0=alphas[0], alpha1=alphas[1])
    if child.base is None:
        return None
    child.entry = edge
    child.chain_edge = None
    return child


def offset_flow(body, wire, distance, positive_face, tolerance):
    """Curves at |distance| from the chain measured over the body's faces, on the side the sign picks, that
    cross edges onto the next faces: planar faces and cylinders (fillets) are laid out flat around each edge
    they cross. Returns (edges, stopped at a face it cannot roll out) or None when no face next to the chain on
    that side can be rolled out."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRep import BRep_Builder
    from OCP.GeomAbs import GeomAbs_Line
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS_Compound

    ancestors = collection_type("shape_adjacency")()
    TopExp.MapShapesAndAncestors_s(body, TopAbs_EDGE, TopAbs_FACE, ancestors)
    reach = abs(distance)
    step = max(tolerance * 20, min(reach, 1.0) * 1e-3)
    faces = flow_faces()
    by_face, curved, chain = flow_sources_from_chain(body, wire, ancestors, positive_face, distance, step, faces)
    if not by_face:
        return None
    chain_map = collection_type("shape_map")()
    for edge in chain:
        chain_map.Add(edge)
    pending = [(flat, list(sources)) for flat, sources in by_face]
    gathered = []                     # (FlowFace, all sources) in the order faces were reached
    blocked = curved
    count = sum(len(sources) for _, sources in pending)
    while pending:
        flat, fresh = pending.pop(0)
        entry = next((item for item in gathered if item[0] is flat), None)
        if entry is None:
            entry = (flat, [])
            gathered.append(entry)
        entry[1].extend(fresh)
        for source in fresh:
            if source.kind == "CURVE" or getattr(source, "extension", False):
                continue
            band, _ = source.build(reach)
            if band is None:
                continue
            for edge, dev in zip(flat.edges, flat.dev_edges):
                if chain_map.Contains(edge) or (source.entry is not None and edge.IsSame(source.entry)):
                    continue
                if BRepAdaptor_Curve(dev).GetType() != GeomAbs_Line:
                    continue
                window = flow_window(dev, band, tolerance * 10)
                if window is None:
                    continue
                neighbours = [shape_cast("Face")(item) for item in ancestors.FindFromKey(edge)
                              if not item.IsSame(flat.face)]
                if len(neighbours) != 1:
                    continue
                other = faces(neighbours[0])
                if other is None or BRepAdaptor_Curve(other.dev_edge(edge)).GetType() != GeomAbs_Line:
                    blocked = blocked or flow_exits(source, window, edge, flat, step)
                    continue
                child = flow_cross(source, window, edge, flat, other, reach, tolerance)
                if child is None or count >= FLOW_LIMIT:
                    continue
                count += 1
                pending.append((other, [child]))
    edges, motion = [], []            # motion: (face, source, development piece) of each edge, for the preview
    builder = BRep_Builder()
    for flat, sources in gathered:
        built = [(source, *source.build(reach)) if source.kind != "CURVE" else (source, *flow_curve_band(source, reach))
                 for source in sources]
        boundary = TopoDS_Compound()
        builder.MakeCompound(boundary)
        for dev in flat.dev_edges:
            builder.Add(boundary, dev)
        for index, (source, band, front) in enumerate(built):
            if front is None:
                continue
            if flow_clear_front(front, flat, boundary, tolerance):
                pieces = front
            else:
                common = BRepAlgoAPI_Common(front, flat.dev)
                if not common.IsDone():
                    continue
                pieces = common.Shape()
            others = [other_band for other, (_, other_band, _) in enumerate(built) if other != index and other_band is not None]
            if others:
                mask = TopoDS_Compound()
                builder.MakeCompound(mask)
                for other_band in others:
                    builder.Add(mask, other_band)
                cut = BRepAlgoAPI_Cut(pieces, mask)
                if cut.IsDone():
                    pieces = cut.Shape()
            for piece in unique_shapes(pieces, TopAbs_EDGE):
                piece = shape_cast("Edge")(piece)
                curve = BRepAdaptor_Curve(piece)
                if curve.LastParameter() - curve.FirstParameter() < 1e-9:
                    continue
                middle = curve.Value((curve.FirstParameter() + curve.LastParameter()) / 2)
                gap = BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(middle).Vertex(), boundary)
                if gap.IsDone() and gap.NbSolution() and gap.Value() < tolerance * 10:
                    continue                  # runs along the face's own boundary
                try:
                    edges.append(flat.back(piece))
                    motion.append((flat, source, piece))
                except (RuntimeError, ValueError):
                    blocked = True
    return edges, blocked, motion


def flow_curve_band(source, reach):
    """Band and front of a free-form chain edge in its planar face (it does not cross onto other faces)."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
    from OCP.Geom import Geom_OffsetCurve, Geom_TrimmedCurve
    from OCP.gp import gp_Dir, gp_Pnt, gp_Vec

    curve, first, last = BRep_Tool.Curve_s(source.base, 0.0, 0.0)
    point, tangent = gp_Pnt(), gp_Vec()
    curve.D1((first + last) / 2, point, tangent)
    # Geom_OffsetCurve moves along tangent x normal; pick the sign that heads into the face.
    sign = 1 if tangent.Crossed(source.normal).Dot(source.inward) > 0 else -1
    try:
        offset = Geom_OffsetCurve(Geom_TrimmedCurve(curve, first, last), sign * reach, gp_Dir(source.normal))
        front = BRepBuilderAPI_MakeEdge(offset).Edge()
        ends = [offset.Value(offset.FirstParameter()), offset.Value(offset.LastParameter())]
        starts = [curve.Value(first), curve.Value(last)]
        builder = BRepBuilderAPI_MakeWire()
        for piece in (BRepBuilderAPI_MakeEdge(curve, first, last).Edge(), flow_segment(starts[1], ends[1]),
                      front, flow_segment(ends[0], starts[0])):
            if piece is not None:
                builder.Add(piece)
        maker = BRepBuilderAPI_MakeFace(builder.Wire(), True)
        return (maker.Face() if maker.IsDone() else None), front
    except RuntimeError:
        return None, None


def zero_offset_handle(request):
    """Offset Curve arrow at distance 0 when no preview fits: on the middle of the longest chain edge, pointing
    across the chain inside the support plane (the face's, else the request's)."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.gp import gp_Vec

    try:
        wire, _, face = offset_source(request)
        edges = unique_shapes(wire, TopAbs_EDGE)

        def length(edge):
            props = GProp_GProps()
            BRepGProp.LinearProperties_s(edge, props)
            return props.Mass()

        curve = BRepAdaptor_Curve(shape_cast("Edge")(max(edges, key=length)))
        middle = (curve.FirstParameter() + curve.LastParameter()) / 2
        point, tangent = curve.Value(middle), gp_Vec()
        curve.D1(middle, point, tangent)
        normal = face_plane(face)[1] if face is not None else gp_Vec(*request["normal"])
        axis = normal.Crossed(tangent)
        if axis.SquareMagnitude() <= 1e-18 * max(1.0, tangent.SquareMagnitude()):
            axis = normal.Multiplied(1.0)
        if axis.SquareMagnitude() <= 1e-18:
            return None
        axis.Normalize()
        handle = offset_handle(edges, {**request, "distance": 0.0}, axis=axis)
        if handle is not None:
            handle["value"] = 0.0
        return handle
    except (RuntimeError, ValueError, TypeError):
        return None


ZERO_START = 1e-3   # first probe of an Along Body offset at distance 0, as a share of the selected chain's size


def zero_offset_start(request):
    """Along Body preview at distance 0, or None. A hair's breadth from a big circle OCCT takes seconds and may
    lose the line, so the offset is probed at a share of the chain's size and its lines are slid back to 0."""
    if request["mode"] != "SECTION" or not request.get("flow") or not request.get("preview_only"):
        return None
    try:
        distance = shape_size(offset_source(request)[0]) * ZERO_START
        if distance <= request["distance"]:
            return None
        result = offset_curve({**request, "distance": distance, "clamp": False}, {})
    except (RuntimeError, ValueError):
        return None   # does not fit (a narrow rim): the caller probes a hair's breadth
    handle = result.get("offset_handle")
    if handle is None:
        return None
    handle["point"] = [a - b * distance for a, b in zip(handle["point"], handle["direction"])]
    handle["value"] = 0.0
    result.pop("applied_offset", None)
    if "edge_rates" in result:
        result["edges"] = [[[a - rate * distance for a, rate in zip(point, rates)]
                            for point, rates in zip(edge, edge_rates)]
                           for edge, edge_rates in zip(result["edges"], result["edge_rates"])]
        result["edge_limits"] = [[[low + distance, high + distance] for low, high in limits]
                                 for limits in result["edge_limits"]]
        result["offset_value"] = 0.0
    else:
        result["edges"] = []
    result["points"] = []
    return result


def offset_curve(request, metadata):
    if request.get("zero_probe"):
        # The panel shows 0: preview a hair's breadth to whichever side the offset fits, so the arrow is there.
        plain = {**request, "zero_probe": False}
        if (started := zero_offset_start(plain)) is not None:
            return started
        try:
            return offset_curve(plain, metadata)
        except ValueError:
            pass
        try:
            return offset_curve({**plain, "distance": -plain["distance"]}, metadata)
        except ValueError as error:
            # Neither side previews: still hand over the arrow, so it is there at the start (the panel
            # shows the message; dragging Distance then asks the engine for the real result).
            handle = zero_offset_handle(request)
            if handle is None:
                raise
            metadata.update(offset_handle=handle, warning=str(error))
            return {"edges": [], "points": [], **metadata}
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepFeat import BRepFeat_SplitShape
    from OCP.BRepLib import BRepLib_FindSurface
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeOffset
    from OCP.GeomAbs import GeomAbs_Arc, GeomAbs_Intersection, GeomAbs_Line
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_SOLID, TopAbs_WIRE
    from OCP.gp import gp_Vec

    mode, distance = request["mode"], request["distance"]
    if not math.isfinite(distance) or abs(distance) < .001:
        raise ValueError("Enter an offset distance of at least 0.001 mm.")
    wire, body, face = offset_source(request)
    edges = unique_shapes(wire, TopAbs_EDGE)
    metadata["model_size"] = shape_size(body if body is not None else wire)
    line = BRepAdaptor_Curve(shape_cast("Edge")(edges[0])) if len(edges) == 1 else None
    straight = line is not None and line.GetType() == GeomAbs_Line
    if face is not None:
        origin, normal = face_plane(face)
    elif straight:
        origin, normal = line.Value(line.FirstParameter()), gp_Vec(*request["normal"])
    else:
        plane = BRepLib_FindSurface(wire, 1e-5, True)
        if not plane.Found():
            raise ValueError("Select a curve or edge chain that lies in one plane.")
        support = plane.Surface().Position().Transformed(plane.Location().Transformation())
        origin, normal = support.Location(), gp_Vec(support.Direction())
        component = max(normal.Coord(), key=abs)
        if component < 0:
            normal.Reverse()
    if mode == "SECTION" and request.get("flow") and body is not None:
        flowed = offset_flow_result(request, metadata, wire, body, face, edges)
        if flowed is not None:
            return flowed
    if mode == "SECTION" and distance > 0:
        # Along Body works in both directions: a negative distance moves the section into the body,
        # a positive one insets the selected boundary inside its own face (the former In Face mode).
        if body is None or face is None:
            raise ValueError("A positive distance needs a planar face or an edge chain on one face.")
        mode = "FACE"
        inset_handle = normal
    else:
        inset_handle = None
    if mode == "SECTION":
        if body is None or (face is None and not wire.Closed()):
            raise ValueError("Along Body needs a face or edge chain on a solid.")
        result = offset_section(body, origin, normal, distance)
        metadata["offset_handle"] = offset_handle(edges, request, axis=normal)
    else:
        if straight:
            tangent = gp_Vec(line.Value(line.FirstParameter()), line.Value(line.LastParameter()))
            side = normal.Crossed(tangent)
            if side.SquareMagnitude() <= tangent.SquareMagnitude() * 1e-12:
                raise ValueError("The line is perpendicular to the workplane. Use a planar profile.")
            side.Normalize()
            shift = [component * distance for component in side.Coord()]
            offset = transform_shape(wire, [[1, 0, 0, shift[0]], [0, 1, 0, shift[1]], [0, 0, 1, shift[2]]])
        else:
            # An inset in Along Body keeps sharp corners; Round/Sharp is a Curve-mode option
            # (and still honoured for old In Face history steps).
            join = GeomAbs_Arc if request["corners"] == "ROUND" and inset_handle is None else GeomAbs_Intersection

            def build_wire(value):
                builder = BRepOffsetAPI_MakeOffset(wire, join, not wire.Closed())
                try:
                    builder.Perform(value)
                except RuntimeError:
                    return None
                wires = unique_shapes(builder.Shape(), TopAbs_WIRE) if builder.IsDone() else []
                return wires[0] if len(wires) == 1 and is_valid(wires[0]) else None

            offset = build_wire(distance)
        if mode == "CURVE":
            if offset is None:
                raise ValueError("This distance does not produce one valid offset curve.")
            local = shape_cast("Wire")(transform_shape(offset, request["inverse"]))
            profile = {"kind": "WIRE", "brep": pack_shape(local), "closed": local.Closed()}
            return {"profile": profile, "offset_handle": offset_handle(edges, request, offset=offset),
                    "model_size": metadata["model_size"],
                    **topology_preview(local, request["deflection"]), "edge_links": tangent_links(local, ())}
        if body is None or face is None:
            raise ValueError("In Face requires a curve on the boundary of one planar face.")

        def imprint(candidate):
            if candidate is None:
                return None
            split = BRepFeat_SplitShape(body)
            try:
                split.Add(shape_cast("Wire")(candidate), face)
                split.Build()
            except RuntimeError:
                return None
            if split.IsDone() and split.Modified(face).Size() >= 2 and is_valid(split.Shape()):
                return split.Shape()
            return None

        if inset_handle is not None:
            # Inset: whichever side of the boundary lies inside the face is the one that imprints.
            offset = None
            for value in (-distance, distance):
                if straight:
                    candidate = transform_shape(wire, [[1, 0, 0, shift[0] * value / distance],
                                                       [0, 1, 0, shift[1] * value / distance],
                                                       [0, 0, 1, shift[2] * value / distance]])
                else:
                    candidate = build_wire(value)
                if (result := imprint(candidate)) is not None:
                    offset = candidate
                    break
        else:
            result = imprint(offset)
        if result is None and inset_handle is None and not wire.Closed() and distance < 0:
            # An open offset's sign follows wire orientation. For an inset, try the side inside the face.
            if straight:
                offset = transform_shape(wire, [[1, 0, 0, -shift[0]], [0, 1, 0, -shift[1]], [0, 0, 1, -shift[2]]])
            else:
                offset = build_wire(-distance)
            result = imprint(offset)
        if result is None:
            raise ValueError("The offset must close within the face or meet its boundary at both ends.")
        metadata["offset_handle"] = (offset_handle(edges, request, axis=inset_handle) if inset_handle is not None
                                     else offset_handle(edges, request, offset=offset))
    if (len(list(shape_faces(result))) <= len(list(shape_faces(body)))
            or len(unique_shapes(result, TopAbs_SOLID)) != len(unique_shapes(body, TopAbs_SOLID))
            or not math.isclose(solid_volume(result), solid_volume(body), rel_tol=1e-8, abs_tol=1e-6)
            or not is_valid(result)):
        raise ValueError("The offset did not divide the faces while preserving the body.")
    if request.get("preview_only"):
        # The panel draws the preview over the unchanged body: send only the new lines, not a second body.
        return {**topology_preview(transform_shape(new_edges(result, body), request["inverse"]),
                                   request["deflection"]), **metadata}
    return transform_shape(result, request["inverse"])


def new_edges(result, body):
    """Compound of the edges of `result` that do not lie on an edge of `body`."""
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopoDS import TopoDS_Compound

    old = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(old)
    for edge in unique_shapes(body, TopAbs_EDGE):
        builder.Add(old, edge)
    fresh = TopoDS_Compound()
    builder.MakeCompound(fresh)
    tolerance = max(1e-6, shape_size(body) * 1e-7)
    for edge in unique_shapes(result, TopAbs_EDGE):
        middle = flow_edge_frame(shape_cast("Edge")(edge))[1]
        gap = BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(middle).Vertex(), old)
        if not (gap.IsDone() and gap.NbSolution() and gap.Value() < tolerance * 10):
            builder.Add(fresh, edge)
    return fresh


def shape_size(shape):
    """Diagonal of the shape's bounding box (mm); 1 for an empty shape."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    bounds = Bnd_Box()
    BRepBndLib.Add_s(shape, bounds, False)
    return math.sqrt(bounds.SquareExtent()) if not bounds.IsVoid() else 1.0


def flow_preview(motion, distance, request):
    """Polylines of the offset lines plus, for each point, how it moves per mm of distance ("edge_rates"), so
    the panel can slide the lines with the pointer between two engine answers (smooth like Plasticity)."""
    from OCP.gp import gp_Pnt, gp_Vec

    inverse = request["inverse"]
    sign = 1.0 if distance >= 0 else -1.0

    def local_point(point):
        return [sum(a * b for a, b in zip(row[:3], point.Coord())) + row[3] for row in inverse]

    def local_vector(vector):
        return [sum(a * b for a, b in zip(row[:3], vector.Coord())) for row in inverse]

    edges, rates, ends, limits = [], [], [], []
    reach = max(abs(distance), request.get("model_size") or 0.0, 1.0)
    for flat, source, piece in motion:
        if flat.kind == "PLANE":
            points = [gp_Pnt(*xyz) for xyz in edge_polyline(piece, request["deflection"])]
            moves = [source.ray(point) for point in points]
        else:
            # Sample in the development by angle: a straight piece there is an arc (or helix) on the fillet,
            # and its two end points alone would draw a chord through the body.
            from OCP.BRepAdaptor import BRepAdaptor_Curve

            curve = BRepAdaptor_Curve(piece)
            first, last = curve.FirstParameter(), curve.LastParameter()
            turn = abs(curve.Value(last).X() - curve.Value(first).X()) / flat.radius
            count = max(2, min(256, math.ceil(turn / 0.03) + 1))
            developed = [curve.Value(first + (last - first) * index / (count - 1)) for index in range(count)]
            points, moves = [], []
            for point in developed:
                u, v = point.X() / flat.radius, point.Y()
                points.append(flat.surface.Value(u, v))
                ray = source.ray(point)
                moves.append(None if ray is None else flat.frame3d(point, ray)[1])
        if len(points) < 2:
            continue
        edges.append([local_point(point) for point in points])
        rates.append([[0.0, 0.0, 0.0] if move is None else local_vector(move.Multiplied(sign)) for move in moves])
        ends += [edges[-1][0], edges[-1][-1]]
        limits.append(flow_slide_limits(flat, source, developed if flat.kind != "PLANE" else points, sign, reach))
    return {"edges": edges, "points": ends, "edge_rates": rates, "edge_limits": limits, "offset_value": distance}

def flow_slide_limits(flat, source, developed, sign, reach, samples=12, steps=10):
    """For each point of a preview piece, how far the distance may change (below, above) before the point,
    slid straight along its rate, leaves its face: the panel stops the slide there until the engine answers,
    so the line never flies off the body. Points between samples take the nearer sample's limits."""
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.TopAbs import TopAbs_OUT
    from OCP.gp import gp_Pnt

    tolerance = max(1e-4, reach * 1e-5)
    span = reach
    if flat.kind != "PLANE":
        # The slide is a straight line in 3D, which leaves the round surface: keep the gap small.
        span = min(span, 0.25 * flat.radius)

    def inside(point, ray, delta):
        moved = gp_Pnt(point.X() + ray.X() * sign * delta, point.Y() + ray.Y() * sign * delta,
                       point.Z() + ray.Z() * sign * delta)
        return BRepClass_FaceClassifier(flat.dev, moved, tolerance).State() != TopAbs_OUT

    def limit(point, ray, direction):
        if inside(point, ray, direction * span):
            return direction * span
        low, high = 0.0, span
        for _ in range(steps):
            middle = (low + high) / 2
            if inside(point, ray, direction * middle):
                low = middle
            else:
                high = middle
        return direction * low

    count = len(developed)
    picks = sorted({round(index * (count - 1) / max(1, min(samples, count) - 1)) for index in range(min(samples, count))})
    found = {}
    for index in picks:
        point = developed[index]
        ray = source.ray(point)
        found[index] = [0.0, 0.0] if ray is None else [limit(point, ray, -1.0), limit(point, ray, 1.0)]
    return [found[min(picks, key=lambda pick: abs(pick - index))] for index in range(count)]

def offset_flow_result(request, metadata, wire, body, face, chain):
    """Along Body that flows over the neighbouring planar faces (Plasticity-like). None: a face next to the
    chain on the picked side is curved, so the older section/inset offset is used instead."""
    from OCP.BRep import BRep_Builder
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Splitter
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopoDS import TopoDS_Compound

    size = metadata.get("model_size") or shape_size(body)
    tolerance = max(1e-6, size * 1e-7)
    distance = request["distance"]
    flowed = offset_flow(body, wire, distance, face, tolerance)
    if flowed is None:
        return None
    edges, blocked, motion = flowed
    if not edges and request.get("clamp"):
        # Clamp: the largest distance that still leaves a curve on the body.
        low, high = 0.0, abs(distance)
        best = []
        for _ in range(18):
            middle = (low + high) / 2
            found = offset_flow(body, wire, math.copysign(middle, distance), face, tolerance)
            if found is not None and found[0]:
                low, best = middle, found
            else:
                high = middle
            if high - low < max(tolerance * 10, abs(distance) * 1e-5):
                break
        if best:
            (edges, _, motion), distance = best, math.copysign(low, distance)
    if not edges:
        raise ValueError("At this distance the offset runs off the body's faces. "
                         "Use a smaller distance or turn on Clamp.")
    compound = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(compound)
    for edge in edges:
        builder.Add(compound, edge)
    handle = offset_handle(chain, {**request, "distance": distance}, offset=compound)
    if handle is not None:
        handle["value"] = distance
    metadata.update(offset_handle=handle, model_size=size, applied_offset=distance)
    if blocked:
        metadata["warning"] = "The offset stops at some curved faces: it flows over flat faces and cylinders (fillets) only."
    if request.get("preview_only"):
        return {**flow_preview(motion, distance, {**request, "model_size": size}), **metadata}
    splitter = BRepAlgoAPI_Splitter()
    arguments, tools = collection_type("shape_list")(), collection_type("shape_list")()
    arguments.Append(body)
    for edge in edges:
        tools.Append(edge)
    splitter.SetArguments(arguments)
    splitter.SetTools(tools)
    splitter.Build()
    if not splitter.IsDone():
        raise ValueError("The offset could not be drawn onto the body.")
    result = splitter.Shape()
    if (len(list(shape_faces(result))) <= len(list(shape_faces(body)))
            or len(unique_shapes(result, TopAbs_SOLID)) != len(unique_shapes(body, TopAbs_SOLID))
            or not is_valid(result)):
        raise ValueError("The offset did not divide the faces while preserving the body.")
    return transform_shape(result, request["inverse"])


def offset_handle(edges, request, *, axis=None, offset=None):
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.gp import gp_Vec

    def length(edge):
        props = GProp_GProps()
        BRepGProp.LinearProperties_s(edge, props)
        return props.Mass()

    curve = BRepAdaptor_Curve(shape_cast("Edge")(max(edges, key=length)))
    base = curve.Value((curve.FirstParameter() + curve.LastParameter()) / 2)
    if offset is not None:
        closest = BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(base).Vertex(), offset)
        if not closest.IsDone() or closest.NbSolution() == 0:
            return None
        tip = closest.PointOnShape2(1)
        axis = gp_Vec(base, tip).Divided(request["distance"])
        if axis.SquareMagnitude() <= 1e-12:
            return None
        axis.Normalize()
    else:
        tip = base.Translated(axis.Multiplied(request["distance"]))
    point, direction = tip.Coord(), axis.Coord()
    return {"point": [sum(a * b for a, b in zip(row, point)) + row[3] for row in request["inverse"]],
            "direction": [sum(a * b for a, b in zip(row, direction)) for row in request["inverse"]]}


def tightest_bend(wire, samples=64):
    """Smallest radius of curvature along the wire's edges (infinite for straight segments)."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepLProp import BRepLProp_CLProps
    from OCP.GeomAbs import GeomAbs_Line
    from OCP.TopAbs import TopAbs_EDGE

    smallest = math.inf
    for edge in unique_shapes(wire, TopAbs_EDGE):
        curve = BRepAdaptor_Curve(shape_cast("Edge")(edge))
        if curve.GetType() == GeomAbs_Line:
            continue
        first, last = curve.FirstParameter(), curve.LastParameter()
        for index in range(samples + 1):
            props = BRepLProp_CLProps(curve, first + (last - first) * index / samples, 2, 1e-9)
            curvature = props.Curvature()
            if curvature > 1e-12:
                smallest = min(smallest, 1 / curvature)
    return smallest


def pipe_section(request, start, frame):
    """Place a closed user profile on the path: kept where it is when it already sits across the
    path start, otherwise its centre goes to the start point with its own X axis along the pipe frame."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_Transform
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.gp import gp_Ax3, gp_Dir, gp_Trsf, gp_Vec

    section = request["section"]
    wire = shape_cast("Wire")(placed_shape(section))
    if not wire_closed(wire):
        raise ValueError("The custom profile must be a closed curve.")
    maker = BRepBuilderAPI_MakeFace(wire, True)
    if not maker.IsDone():
        raise ValueError("The custom profile must be a flat closed curve.")
    face = maker.Face()
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    centre = props.CentreOfMass()
    normal = gp_Vec(BRepAdaptor_Surface(face).Plane().Axis().Direction())
    tangent = gp_Vec(frame.Direction())
    size = max(1e-3, math.sqrt(abs(props.Mass())))
    across = abs(normal.Dot(tangent)) > .999 and abs(gp_Vec(centre, start).Dot(normal)) <= size * 1e-3
    if not across:
        local_x, local_z = (gp_Vec(*(row[i] for row in section["matrix"])) for i in (0, 2))
        if normal.Dot(local_z) < 0:
            normal.Reverse()
        xdir = local_x.Subtracted(normal.Multiplied(local_x.Dot(normal)))
        if xdir.SquareMagnitude() <= 1e-12:
            xdir = gp_Vec(gp_Ax3(centre, gp_Dir(normal)).XDirection())
        move = gp_Trsf()
        move.SetDisplacement(gp_Ax3(centre, gp_Dir(normal), gp_Dir(xdir)),
                             gp_Ax3(start, frame.Direction(), frame.XDirection()))
        wire = shape_cast("Wire")(BRepBuilderAPI_Transform(wire, move, True).Shape())
    if angle := math.radians(request.get("rotation", 0.0)):
        turn = gp_Trsf()
        turn.SetRotation(frame.Axis(), angle)
        wire = shape_cast("Wire")(BRepBuilderAPI_Transform(wire, turn, True).Shape())
    return wire


def wire_closed(wire):
    from OCP.BRep import BRep_Tool
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS_Vertex

    first, last = TopoDS_Vertex(), TopoDS_Vertex()
    TopExp.Vertices_s(wire, first, last)
    if first.IsNull() or last.IsNull():
        return BRep_Tool.IsClosed_s(wire)
    return first.IsSame(last) or BRep_Tool.Pnt_s(first).Distance(BRep_Tool.Pnt_s(last)) <= 1e-6


def profile_extent(wire, point, samples=24):
    """Largest distance from `point` to the profile, sampled along its edges."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.TopAbs import TopAbs_EDGE

    extent = 0.0
    for edge in unique_shapes(wire, TopAbs_EDGE):
        curve = BRepAdaptor_Curve(shape_cast("Edge")(edge))
        first, last = curve.FirstParameter(), curve.LastParameter()
        for index in range(samples + 1):
            extent = max(extent, curve.Value(first + (last - first) * index / samples).Distance(point))
    return extent


def twist_guide(path, xdir, twist, distance, axis=None):
    """Auxiliary spine that turns `twist` degrees around the path, for a profile that twists as it sweeps.
    The reference direction is carried along the path without spinning (parallel transport). On a helix
    (`axis` = (origin, direction) of its axis) it keeps its angle to the radial direction instead, so the
    profile faces the axis the same way on every turn."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeWire
    from OCP.GCPnts import GCPnts_AbscissaPoint
    from OCP.GeomAPI import GeomAPI_PointsToBSpline
    from OCP.gp import gp_Pnt, gp_Vec

    length = GCPnts_AbscissaPoint.Length_s(path)
    first = path.FirstParameter()
    # The guide is fitted through samples, so it needs enough of them on every bend of the path as well
    # as on every turn of the twist; too few on a long spiral made the guide (and the twist) wander.
    bending, previous = 0.0, None
    for index in range(257):
        point, tangent = gp_Pnt(), gp_Vec()
        path.D1(first + (path.LastParameter() - first) * index / 256, point, tangent)
        if tangent.SquareMagnitude() > 1e-18:
            if previous is not None:
                bending += previous.Angle(tangent)
            previous = tangent
    count = int(min(3000, 48 + (abs(twist) / 360 + bending / math.tau) * 32))
    points = collection_type("point_array")(1, count + 1)
    normal = gp_Vec(xdir)
    placement = None
    for index in range(count + 1):
        parameter = GCPnts_AbscissaPoint(path, length * index / count, first).Parameter() if index else first
        point, tangent = gp_Pnt(), gp_Vec()
        path.D1(parameter, point, tangent)
        tangent.Normalize()
        if axis is not None:
            radial = helix_radial(point, tangent, axis)
            side = tangent.Crossed(radial)
            if placement is None:
                placement = normal.Dot(radial), normal.Dot(side)
            normal = radial.Multiplied(placement[0]).Added(side.Multiplied(placement[1]))
        normal = normal.Subtracted(tangent.Multiplied(normal.Dot(tangent)))
        normal.Normalize()
        binormal = tangent.Crossed(normal)
        angle = math.radians(twist) * index / count
        offset = normal.Multiplied(math.cos(angle)).Added(binormal.Multiplied(math.sin(angle)))
        points.SetValue(index + 1, point.Translated(offset.Multiplied(distance)))
    curve = GeomAPI_PointsToBSpline(points)
    if not curve.IsDone():
        raise ValueError("Could not build the twist guide for this curve.")
    return BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(curve.Curve()).Edge()).Wire()


def helix_radial(point, tangent, axis):
    """Unit direction from a helix axis out to `point`, made square to the path tangent."""
    from OCP.gp import gp_Vec

    origin, direction = axis
    radial = gp_Vec(origin, point)
    radial.Subtract(gp_Vec(direction).Multiplied(radial.Dot(gp_Vec(direction))))
    radial.Subtract(tangent.Multiplied(radial.Dot(tangent)))
    return radial.Normalized()


def helix_twist_sections(path, profile, frame, axis, twist):
    """Copies of `profile` along a helix, each turned a share of `twist` about the path in the frame
    held to the helix axis; the sweep blends between them."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex, BRepBuilderAPI_Transform
    from OCP.GCPnts import GCPnts_AbscissaPoint
    from OCP.gp import gp_Ax3, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec

    def placement(parameter, angle):
        point, tangent = gp_Pnt(), gp_Vec()
        path.D1(parameter, point, tangent)
        tangent.Normalize()
        radial = helix_radial(point, tangent, axis)
        side = tangent.Crossed(radial)
        x = radial.Multiplied(math.cos(angle)).Added(side.Multiplied(math.sin(angle)))
        return point, gp_Ax3(point, gp_Dir(tangent), gp_Dir(x))

    first = path.FirstParameter()
    start_point, start = placement(first, 0.0)
    # Where the profile's own X sits against the start radial direction.
    offset = start.XDirection().AngleWithRef(frame.XDirection(), start.Direction())
    start = gp_Ax3(start_point, frame.Direction(), frame.XDirection())
    length = GCPnts_AbscissaPoint.Length_s(path)
    count = max(2, math.ceil(abs(twist) / 20)) + 1
    sections = []
    for index in range(count):
        share = index / (count - 1)
        parameter = GCPnts_AbscissaPoint(path, length * share, first).Parameter() if index else first
        point, target = placement(parameter, offset + math.radians(twist) * share)
        move = gp_Trsf()
        move.SetDisplacement(start, target)
        section = shape_cast("Wire")(BRepBuilderAPI_Transform(profile, move, True).Shape())
        sections.append((section, BRepBuilderAPI_MakeVertex(point).Vertex()))
    return sections


def make_pipe(request, metadata):
    """Sweep a round, regular-polygon or custom closed profile along a curve into a solid,
    optionally twisting the profile around the curve."""
    from OCP.BRepAdaptor import BRepAdaptor_CompCurve
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeWire, BRepBuilderAPI_RightCorner,
        BRepBuilderAPI_RoundCorner,
    )
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepFill import BRepFill_NoContact
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakePipeShell
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Pnt, gp_Vec

    radius, sides = request["distance"], int(request.get("sides", 0))
    shape = request.get("shape") or ("POLYGON" if sides else "ROUND")
    twist = float(request.get("twist", 0.0)) if shape != "ROUND" else 0.0
    if shape != "CUSTOM" and (not math.isfinite(radius) or radius < .001):
        raise ValueError("Enter a pipe radius of at least 0.001 mm.")
    if shape == "POLYGON" and not 3 <= sides <= 64:
        raise ValueError("A polygon pipe needs 3 to 64 sides.")
    if shape == "CUSTOM" and "section" not in request:
        raise ValueError("Select a closed curve as the custom profile together with the path curve.")
    if not math.isfinite(twist):
        raise ValueError("Enter a finite twist angle.")
    spine = shape_cast("Wire")(placed_shape(request))
    path = BRepAdaptor_CompCurve(spine)
    start, tangent = gp_Pnt(), gp_Vec()
    path.D1(path.FirstParameter(), start, tangent)
    if tangent.SquareMagnitude() <= 1e-18:
        raise ValueError("The curve has no direction at its start point.")
    direction = gp_Dir(tangent)
    # Orient the profile with the curve's workplane so a polygon sits flat on it when possible.
    reference = gp_Vec(*request.get("normal", (0, 0, 1)))
    side = reference.Crossed(gp_Vec(direction))
    if side.SquareMagnitude() <= 1e-12:
        side = gp_Vec(gp_Ax2(start, direction).XDirection())
    frame = gp_Ax2(start, direction, gp_Dir(side))
    bend = tightest_bend(spine)
    helix = request["profile"] if request.get("profile", {}).get("kind") == "HELIX" else None
    pitch = abs(helix["length"]) / helix["turns"] if helix and helix.get("turns", 0) > 1 else math.inf
    limit = min(bend, pitch / 2)
    if shape != "CUSTOM" and request.get("clamp") and radius >= limit:
        # Clamp: the largest radius that neither folds on the tightest bend nor touches the next coil.
        radius = limit * .98
        metadata["applied_distance"] = radius
        metadata["warning"] = f"Radius clamped to {radius:.4g} mm."
    if shape == "CUSTOM":
        profile = pipe_section(request, start, frame)
        extent = profile_extent(profile, start)
    elif shape == "POLYGON":
        polygon = BRepBuilderAPI_MakePolygon()
        # Start half a step around so one edge, not a corner, faces the workplane.
        offset = math.pi / sides + math.radians(request.get("rotation", 0.0))
        for index in range(sides):
            angle = offset + math.tau * index / sides
            point = start.Translated(gp_Vec(frame.XDirection()).Multiplied(radius * math.cos(angle))
                                     .Added(gp_Vec(frame.YDirection()).Multiplied(radius * math.sin(angle))))
            polygon.Add(point)
        polygon.Close()
        profile, extent = polygon.Wire(), radius
    else:
        profile, extent = BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(gp_Circ(frame, radius)).Edge()).Wire(), radius

    # Viewport mesh density follows the profile size: a fixed millimeter tolerance on a large,
    # long pipe makes hundreds of thousands of triangles and stalls the preview.
    metadata["pipe_extent"] = extent
    if extent >= bend:
        # The tube folds over itself on the inside of the bend. Built anyway, like Plasticity does.
        metadata["warning"] = (f"The profile reaches {extent:.4g} mm, past the tightest bend of the curve "
                               f"({bend:.4g} mm): the pipe folds over itself there.")
    elif extent >= pitch / 2:
        # Neighbouring coils grow into each other: allowed, with a note on the limit.
        metadata["warning"] = (f"Neighbouring turns overlap: they are {pitch:.4g} mm apart, so the "
                               f"{'profile size' if shape == 'CUSTOM' else 'radius'} must stay below "
                               f"{pitch / 2:.4g} mm to keep them apart (now {extent:.4g} mm).")
    axis = None
    if helix:
        # Corrected Frenet drifts round a helix (the ribbon turns edge-on after a few coils), so the
        # profile is held at a fixed angle to the helix axis instead.
        matrix = request["matrix"]
        axis = gp_Pnt(*(row[3] for row in matrix)), gp_Dir(*(row[2] for row in matrix))
    guide, sections = None, [(profile, None)]
    if abs(twist) > 1e-9:
        if wire_closed(spine):
            raise ValueError("Twist needs an open path curve.")
        if axis is not None:
            # An auxiliary guide wanders on a long spiral (OCCT loses it after a few coils, so the twist
            # bunched up at one end). The axis frame is exact there, so turn copies of the profile
            # step by step along the path instead.
            sections = helix_twist_sections(path, profile, frame, axis, twist)
        else:
            guide = twist_guide(path, frame.XDirection(), twist, max(extent, 1e-3), axis)
    attempts = [(False, BRepBuilderAPI_RightCorner), (True, BRepBuilderAPI_RightCorner),
                (False, BRepBuilderAPI_RoundCorner)]
    if shape == "ROUND" and guide is None and len(sections) == 1:
        # Where the circle's seam starts matters to OCCT: on a tapering spiral a seam on the inside of the
        # bend can fail to close into a solid, while the same tube with the seam turned a quarter works.
        for turn in (math.pi / 2, math.pi / 4, math.pi):
            seam = gp_Ax2(frame.Location(), frame.Direction(), frame.XDirection().Rotated(frame.Axis(), turn))
            circle = BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(gp_Circ(seam, radius)).Edge()).Wire()
            attempts += [(False, BRepBuilderAPI_RightCorner, [(circle, None)])]
    if axis is not None and guide is None:
        # Binormal mode can fail on a fitted (partly tapered) spiral; the Frenet frame of a spiral is well
        # defined everywhere and holds the profile just as steadily there.
        attempts += [("FRENET", BRepBuilderAPI_RightCorner, list(sections))]
    for option, corner, *alternative in attempts:
        if alternative:
            sections = alternative[0]
        try:
            sweep = BRepOffsetAPI_MakePipeShell(spine)
            if guide is not None:
                # option False: the guide point lies in each normal plane by construction.
                sweep.SetMode(guide, option, BRepFill_NoContact)
            elif option == "FRENET":
                sweep.SetMode(True)
            elif axis is not None:
                sweep.SetMode(axis[1])   # binormal mode: the profile keeps its angle to the axis
            else:
                sweep.SetMode(option)  # False: corrected Frenet keeps the profile from twisting
            sweep.SetTransitionMode(corner)
            for section, location in sections:
                if location is None:
                    sweep.Add(section, False, False)
                else:
                    sweep.Add(section, location, False, False)
            sweep.Build()
            if not sweep.IsDone() or not sweep.MakeSolid():
                continue
            solids = unique_shapes(sweep.Shape(), TopAbs_SOLID)
            if len(solids) != 1 or not is_valid(solids[0]):
                continue
            volume = solid_volume(solids[0])
            if abs(volume) <= 1e-9:
                continue
            result = solids[0] if volume > 0 else solids[0].Reversed()
            if shape == "CUSTOM":
                metadata["offset_handle"] = None   # the custom profile has no radius to drag
            else:
                tip = start.Translated(gp_Vec(frame.XDirection()).Multiplied(radius))
                axis = frame.XDirection()
                metadata["offset_handle"] = {
                    "point": [sum(a * b for a, b in zip(row, tip.Coord())) + row[3] for row in request["inverse"]],
                    "direction": [sum(a * b for a, b in zip(row, axis.Coord())) for row in request["inverse"]],
                    "value": radius,   # lets the handle follow the field before the next preview arrives
                }
            return transform_shape(result, request["inverse"])
        except RuntimeError:
            continue
    hint = "a smaller profile or less twist" if shape == "CUSTOM" else "a smaller radius"
    raise ValueError(f"Could not build the pipe. Try {hint}: it must stay below the tightest bend.")


def thicken_handle(source, request):
    """Manipulator anchor for Thicken: the middle of the largest face, along its oriented normal."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.gp import gp_Pnt, gp_Vec

    def area(face):
        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, props)
        return props.Mass()

    face = max(shape_faces(source), key=area)
    surface = BRepAdaptor_Surface(face)
    u = (surface.FirstUParameter() + surface.LastUParameter()) / 2
    v = (surface.FirstVParameter() + surface.LastVParameter()) / 2
    base, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    surface.D1(u, v, base, du, dv)
    normal = du.Crossed(dv)
    if normal.SquareMagnitude() <= 1e-24:
        return None
    normal.Normalize()
    if face.Orientation() == TopAbs_REVERSED:
        normal.Reverse()
    tip = base.Translated(normal.Multiplied(request["distance"]))
    point, direction = tip.Coord(), normal.Coord()
    return {"point": [sum(a * b for a, b in zip(row, point)) + row[3] for row in request["inverse"]],
            "direction": [sum(a * b for a, b in zip(row, direction)) for row in request["inverse"]]}


def thicken_capped(shell, distance):
    """Inward thickness of an open shell whose openings are flat, built with booleans: Open CASCADE's offset
    gives up where an open edge ends on a face that goes on (a box with half its top removed) and its simple
    offset crosses the walls at the corners. The openings get flat caps; the closed body minus its inward
    offset is a closed hollow; the cap's slab, short of the walls round it, is cut away again. None when the
    shell does not fit (curved openings or walls at them, outward thickness)."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_Sewing
    from OCP.BRepOffset import BRepOffset_Skin
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeOffsetShape
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.GeomAbs import GeomAbs_Intersection, GeomAbs_Plane
    from OCP.ShapeAnalysis import ShapeAnalysis_FreeBounds
    from OCP.ShapeFix import ShapeFix_Solid
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_SHELL, TopAbs_SOLID, TopAbs_WIRE

    bounds = ShapeAnalysis_FreeBounds(shell, 1e-6)
    wires = unique_shapes(bounds.GetClosedWires(), TopAbs_WIRE)
    if not wires or unique_shapes(bounds.GetOpenWires(), TopAbs_WIRE):
        return None
    caps = []
    for wire in wires:
        maker = BRepBuilderAPI_MakeFace(shape_cast("Wire")(wire), True)
        if not maker.IsDone():
            return None
        caps.append(maker.Face())
    sewing = BRepBuilderAPI_Sewing(1e-6)
    sewing.Add(shell)
    for cap in caps:
        sewing.Add(cap)
    sewing.Perform()
    shells = unique_shapes(sewing.SewedShape(), TopAbs_SHELL)
    if len(shells) != 1:
        return None
    closed = ShapeFix_Solid().SolidFromShell(shape_cast("Shell")(shells[0]))
    if not is_valid(closed) or solid_volume(closed) <= 0:
        return None
    faces = list(shape_faces(closed))
    # Sewing and orienting may turn faces round: the thickness keeps its side of the surface as drawn.
    probe = next(iter(shape_faces(shell)))
    turned = any(face.IsSame(probe) and face.Orientation() != probe.Orientation() for face in faces)
    inward = -distance if turned else distance
    if inward >= 0:
        return None
    depth = -inward
    lids = [face for face in faces if any(face.IsSame(sewing.Modified(cap)) or face.IsSame(cap) for cap in caps)]
    if len(lids) != len(caps):
        return None
    offset = BRepOffsetAPI_MakeOffsetShape()
    offset.PerformByJoin(closed, inward, 1e-6, BRepOffset_Skin, False, False, GeomAbs_Intersection)
    inner = unique_shapes(offset.Shape(), TopAbs_SOLID) if offset.IsDone() else []
    if len(inner) != 1:
        return None

    def slab(face):
        """The face's prism `depth` into the closed body (flat faces only)."""
        if BRepAdaptor_Surface(face).GetType() != GeomAbs_Plane:
            return None
        _, outward = outward_plane(face)
        return BRepPrimAPI_MakePrism(face, outward.Multiplied(-depth)).Shape()

    edges = {number: unique_shapes(lid, TopAbs_EDGE) for number, lid in enumerate(lids)}
    zone, walls = [], []
    for number, lid in enumerate(lids):
        piece = slab(lid)
        if piece is None:
            return None
        zone.append(piece)
        for face in faces:
            if any(face.IsSame(other) for other in lids):
                continue
            if any(edge.IsSame(item) for edge in unique_shapes(face, TopAbs_EDGE) for item in edges[number]):
                wall = slab(face)
                if wall is None:
                    return None
                walls.append(wall)
    hollow = boolean_operation("CUT", closed, inner).Shape()
    opening = boolean_operation("FUSE", zone[0], zone[1:]).Shape() if len(zone) > 1 else zone[0]
    if walls:
        opening = boolean_operation("CUT", opening, walls).Shape()
    solids = unique_shapes(boolean_operation("CUT", hollow, [opening]).Shape(), TopAbs_SOLID)
    if len(solids) != 1:
        return None
    result = unified(solids[0])
    return result if is_valid(result) else None


def thicken_surface(request, metadata=None):
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepOffset import BRepOffset_MakeOffset, BRepOffset_Skin
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeThickSolid
    from OCP.GeomAbs import GeomAbs_Intersection
    from OCP.TopAbs import TopAbs_SHELL, TopAbs_SOLID

    distance = request["distance"]
    if not math.isfinite(distance) or abs(distance) < .001:
        raise ValueError("Enter a thickness of at least 0.001 mm.")
    shape = placed_shape(request)
    faces, shells = list(shape_faces(shape)), unique_shapes(shape, TopAbs_SHELL)
    if unique_shapes(shape, TopAbs_SOLID) or not faces:
        raise ValueError("Select an open CAD surface or shell to thicken.")
    if len(faces) == 1:
        source = faces[0]
    elif len(shells) == 1 and len(list(shape_faces(shells[0]))) == len(faces):
        source = shells[0]
        # Cut edges between faces of one surface (a split box side, the half of a top left after Remove Face)
        # make Open CASCADE's offset give up at those tangent joints and fall back to the simple offset, whose
        # walls cross at the corners. Joined first, the sharp offset works.
        from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain

        unify = ShapeUpgrade_UnifySameDomain(source, True, True, False)
        unify.Build()
        joined = unique_shapes(unify.Shape(), TopAbs_SHELL)
        if len(joined) == 1 and is_valid(joined[0]):
            source = joined[0]
    else:
        raise ValueError("Sew the surfaces into one connected shell before thickening.")
    # Try the full offset with sharp, intersected corners first: it keeps the wall thickness exact.
    # MakeThickSolidBySimple offsets faces independently and leaves thin, uneven walls at edges,
    # so it is only a fallback for shapes the full algorithm cannot handle.
    for simple in (False, "capped", True):
        try:
            if simple == "capped":
                result = thicken_capped(source, distance)
                if result is None:
                    if thicken_capped(source, -distance) is not None:
                        # The simple offset would cross the walls at such an opening (see thicken_capped).
                        raise ValueError("Open CASCADE cannot thicken this open shell outward. Try the opposite "
                                         "sign, or Shell on the closed body.")
                    continue
                if metadata is not None:
                    metadata["offset_handle"] = thicken_handle(source, request)
                return transform_shape(result, request["inverse"])
            if simple:
                operation = BRepOffsetAPI_MakeThickSolid()
                operation.MakeThickSolidBySimple(source, distance)
            else:
                operation = BRepOffset_MakeOffset()
                operation.Initialize(source, distance, 1e-6, BRepOffset_Skin, False, False, GeomAbs_Intersection, True)
                operation.MakeThickSolid()
            solids = unique_shapes(operation.Shape(), TopAbs_SOLID) if operation.IsDone() else []
            if len(solids) == 1 and is_valid(solids[0]):
                volume = solid_volume(solids[0])
                if abs(volume) > 1e-9:
                    if metadata is not None:
                        metadata["offset_handle"] = thicken_handle(source, request)
                    result = solids[0] if volume > 0 else solids[0].Reversed()
                    return transform_shape(result, request["inverse"])
        except RuntimeError:
            continue
    raise ValueError("Could not thicken this surface. Try a smaller thickness or the opposite sign.")


def face_handle(face, distance):
    """Anchor for a wall-thickness arrow: the middle of `face` moved `distance` along its outward normal."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.gp import gp_Pnt, gp_Vec

    surface = BRepAdaptor_Surface(face)
    u = (surface.FirstUParameter() + surface.LastUParameter()) / 2
    v = (surface.FirstVParameter() + surface.LastVParameter()) / 2
    base, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    surface.D1(u, v, base, du, dv)
    normal = du.Crossed(dv)
    if normal.SquareMagnitude() <= 1e-24:
        return None
    normal.Normalize()
    if face.Orientation() == TopAbs_REVERSED:
        normal.Reverse()
    return base.Translated(normal.Multiplied(distance)), normal


def face_area(face):
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    return props.Mass()


def shell_handle(source, removed, request):
    """Shell's arrow: on the largest kept face, shifted by the wall thickness (inside for a negative one)."""
    area = face_area
    kept = [face for face in shape_faces(source) if not any(face.IsSame(other) for other in removed)]
    anchor = face_handle(max(kept, key=area), request["distance"]) if kept else None
    if anchor is None:
        return None
    point, direction = anchor[0].Coord(), anchor[1].Coord()
    return {"point": [sum(a * b for a, b in zip(row, point)) + row[3] for row in request["inverse"]],
            "direction": [sum(a * b for a, b in zip(row, direction)) for row in request["inverse"]],
            "value": request["distance"]}


def shell_solid(request, metadata=None):
    """Hollow a solid: walls `distance` thick (negative inside the body, positive outside), the picked faces open.

    With no picked face the body becomes a closed hollow: the solid minus its offset (or the offset minus it)."""
    from OCP.BRep import BRep_Builder
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepOffset import BRepOffset_MakeOffset, BRepOffset_Skin
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeOffsetShape, BRepOffsetAPI_MakeThickSolid
    from OCP.GeomAbs import GeomAbs_Arc, GeomAbs_Intersection
    from OCP.ShapeFix import ShapeFix_Shape
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopoDS import TopoDS_Shell

    distance = request["distance"]
    if not math.isfinite(distance) or abs(distance) < .001:
        raise ValueError("Enter a wall thickness of at least 0.001 mm.")
    shape = placed_shape(request)
    solids = unique_shapes(shape, TopAbs_SOLID)
    if len(solids) != 1:
        raise ValueError("Shell works on one solid body. Thicken open surfaces instead.")
    source = solids[0]
    numbers = list(dict.fromkeys(request.get("faces") or ([request["face"]] if request.get("face") else [])))
    removed = [face_at(shape, number) for number in numbers]
    faces = list(shape_faces(source))
    kept = [face for face in faces if not any(face.IsSame(other) for other in removed)]
    if not kept:
        raise ValueError("Keep at least one face of the body closed.")
    kept_area, body = sum(face_area(face) for face in kept), abs(solid_volume(source))

    def thick_by_join(join):
        listed = collection_type("shape_list")()
        for face in removed:
            listed.Append(face)
        operation = BRepOffsetAPI_MakeThickSolid()
        operation.MakeThickSolidByJoin(source, listed, distance, 1e-6, BRepOffset_Skin, False, False, join)
        return operation.Shape() if operation.IsDone() else None

    def thick_open_shell(join):
        # The body without its open faces, thickened like an open surface (Thicken's full offset, or the
        # face-by-face offset as `join=None`): it gets through filleted bodies where the join above gives up.
        builder, sheet = BRep_Builder(), TopoDS_Shell()
        builder.MakeShell(sheet)
        for face in kept:
            builder.Add(sheet, face)
        if join is None:
            operation = BRepOffsetAPI_MakeThickSolid()
            operation.MakeThickSolidBySimple(sheet, distance)
        else:
            operation = BRepOffset_MakeOffset()
            operation.Initialize(sheet, distance, 1e-6, BRepOffset_Skin, False, False, join, True)
            operation.MakeThickSolid()
        return operation.Shape() if operation.IsDone() else None

    def hollow(simple):
        operation = BRepOffsetAPI_MakeOffsetShape()
        if simple:
            operation.PerformBySimple(source, distance)
        else:
            operation.PerformByJoin(source, distance, 1e-6, BRepOffset_Skin, False, False, GeomAbs_Arc)
        offset = unique_shapes(operation.Shape(), TopAbs_SOLID) if operation.IsDone() else []
        if len(offset) != 1:
            return None
        outer, inner = (source, offset[0]) if distance < 0 else (offset[0], source)
        cut = BRepAlgoAPI_Cut(outer, inner)
        return cut.Shape() if cut.IsDone() else None

    if removed:
        attempts = [lambda: thick_by_join(GeomAbs_Intersection), lambda: thick_by_join(GeomAbs_Arc),
                    lambda: thick_open_shell(GeomAbs_Intersection), lambda: thick_open_shell(GeomAbs_Arc),
                    lambda: thick_open_shell(None)]
    else:
        attempts = [lambda: hollow(False), lambda: hollow(True)]
    for attempt in attempts:
        try:
            made = attempt()
            result = unique_shapes(made, TopAbs_SOLID) if made is not None else []
            if len(result) != 1:
                continue
            if not is_valid(result[0]):
                # Offsets of filleted bodies come out with small tolerance faults that ShapeFix mends.
                fix = ShapeFix_Shape(result[0])
                fix.Perform()
                result = unique_shapes(fix.Shape(), TopAbs_SOLID)
                if len(result) != 1 or not is_valid(result[0]):
                    continue
            # A failed offset can 'succeed' and hand back the body unchanged: the walls must have an inner side.
            if len(list(shape_faces(result[0]))) <= len(kept) * 3 // 2:
                continue
            # The walls hold about thickness x kept area, and walls inside the body hold less than the body.
            volume = solid_volume(result[0])
            if not .2 < abs(volume) / (abs(distance) * kept_area) < 5 or (distance < 0 and abs(volume) >= .98 * body):
                continue
            solid = result[0] if volume > 0 else result[0].Reversed()
            if metadata is not None:
                metadata["offset_handle"] = shell_handle(source, removed, request)
            return transform_shape(solid, request["inverse"])
        except (RuntimeError, ValueError):
            continue
    raise ValueError("Could not shell this body. Try a thinner wall, the opposite sign or other open faces.")


def shape_faces(shape):
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer

    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        yield shape_cast("Face")(explorer.Current())
        explorer.Next()


def shape_index(shape, kind):
    from OCP.TopExp import TopExp
    index = collection_type("shape_index")()
    TopExp.MapShapes_s(shape, kind, index)
    return index


def unique_shapes(shape, kind):
    index = shape_index(shape, kind)
    return [index.FindKey(number) for number in range(1, index.Extent() + 1)]


def edge_polyline(edge, tolerance):
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GCPnts import GCPnts_QuasiUniformDeflection, GCPnts_TangentialDeflection
    from OCP.GeomAbs import GeomAbs_Line

    if BRep_Tool.Degenerated_s(edge):
        return []
    curve = BRepAdaptor_Curve(edge)
    if curve.GetType() == GeomAbs_Line:
        samples = GCPnts_QuasiUniformDeflection(curve, tolerance)
    else:
        # Tangential sampling also bounds the turning angle between points. Pure midpoint
        # deflection can alias on periodic curves: a helix with whole turns has every midpoint
        # on the chord, so it collapsed to a straight line in the viewport.
        samples = GCPnts_TangentialDeflection(curve, EDGE_ANGLE, tolerance, 2)
    count = samples.NbPoints() if getattr(samples, "IsDone", lambda: True)() else 0
    points = (
        [samples.Value(i) for i in range(1, count + 1)]
        if count >= 2 else [curve.Value(curve.FirstParameter()), curve.Value(curve.LastParameter())]
    )
    return [(point.X(), point.Y(), point.Z()) for point in points]


def topology_preview(shape, deflection, edges=None):
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_VERTEX

    if edges is None:
        edges = [edge_polyline(shape_cast("Edge")(edge), deflection) for edge in unique_shapes(shape, TopAbs_EDGE)]
    vertices = [BRep_Tool.Pnt_s(shape_cast("Vertex")(vertex)) for vertex in unique_shapes(shape, TopAbs_VERTEX)]
    return {"edges": edges, "points": [(vertex.X(), vertex.Y(), vertex.Z()) for vertex in vertices]}


def open_boundary_loops(shape, edges, face_edges, seams):
    from collections import Counter, defaultdict
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_VERTEX
    from OCP.TopExp import TopExp

    incidence = Counter(edge for face in face_edges for edge in face)
    free = [number for number, count in incidence.items() if count == 1 and number not in seams]
    if not free:
        return []
    vertices = shape_index(shape, TopAbs_VERTEX)
    endpoints, incident = {}, defaultdict(list)
    for number in free:
        edge = shape_cast("Edge")(edges.FindKey(number))
        if BRep_Tool.Degenerated_s(edge):
            continue
        ends = (TopExp.FirstVertex_s(edge), TopExp.LastVertex_s(edge))
        if any(vertex.IsNull() for vertex in ends):
            continue
        endpoints[number] = tuple(vertices.FindIndex(vertex) for vertex in ends)
        for vertex in endpoints[number]:
            incident[vertex].append(number)

    loops, remaining = [], set(endpoints)
    while remaining:
        seed = min(remaining)
        remaining.remove(seed)
        group, pending = {seed}, [seed]
        while pending:
            for vertex in endpoints[pending.pop()]:
                for neighbor in incident[vertex]:
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        group.add(neighbor)
                        pending.append(neighbor)
        if all(len(incident[vertex]) == 2 for number in group for vertex in endpoints[number]):
            loops.append(sorted(group))
    return loops


def inner_wire_loops(shape, edges, seams):
    """Edge numbers of every hole contour (an inner wire of a face), for Alt-click loop selection."""
    from OCP.BRepTools import BRepTools
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_WIRE

    loops = []
    for face in shape_faces(shape):
        wires = unique_shapes(face, TopAbs_WIRE)
        if len(wires) < 2:
            continue
        outer = BRepTools.OuterWire_s(face)
        for wire in wires:
            if not wire.IsSame(outer):
                loop = sorted({number for edge in unique_shapes(wire, TopAbs_EDGE)
                               if (number := edges.FindIndex(edge)) and number not in seams})
                if loop:
                    loops.append(loop)
    return loops


def tangent_links(shape, excluded):
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_VERTEX
    from OCP.TopExp import TopExp
    from OCP.gp import gp_Pnt, gp_Vec

    vertices = shape_index(shape, TopAbs_VERTEX)
    endpoints = {}
    for index, item in enumerate(unique_shapes(shape, TopAbs_EDGE), 1):
        edge = shape_cast("Edge")(item)
        if index in excluded or BRep_Tool.Degenerated_s(edge):
            continue
        curve = BRepAdaptor_Curve(edge)
        for vertex, parameter, sign in (
            (TopExp.FirstVertex_s(edge), curve.FirstParameter(), 1),
            (TopExp.LastVertex_s(edge), curve.LastParameter(), -1),
        ):
            number = vertices.FindIndex(vertex) if not vertex.IsNull() else 0
            if not number:
                continue
            tangent = gp_Vec()
            try:
                curve.D1(parameter, gp_Pnt(), tangent)
            except RuntimeError:
                continue
            if tangent.SquareMagnitude() > 1e-16:
                endpoints.setdefault(number, []).append((index, tangent.Normalized().Multiplied(sign)))
    links = set()
    limit = -math.cos(math.radians(5))
    for incident in endpoints.values():
        choices = [
            [other for other, (edge, vector) in enumerate(incident)
             if edge != index and tangent.Dot(vector) <= limit]
            for index, tangent in incident
        ]
        for entry, candidates in enumerate(choices):
            if len(candidates) == 1 and choices[candidates[0]] == [entry]:
                links.add(tuple(sorted((incident[entry][0], incident[candidates[0]][0]))))
    return sorted(links)


def edge_adjacency(shape):
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp
    adjacency = collection_type("shape_adjacency")()
    TopExp.MapShapesAndUniqueAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, adjacency, False)
    return adjacency


def boolean_junctions(shape, operation, operands):
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE

    faces = shape_index(shape, TopAbs_FACE)
    edges = shape_index(shape, TopAbs_EDGE)
    owners = {}
    for mask, operand in enumerate(operands):
        for face in shape_faces(operand):
            for surviving in [face, *operation.Modified(face)]:
                index = faces.FindIndex(surviving)
                if index:
                    owners[index] = owners.get(index, 0) | (1 << mask)
    junctions = {edges.FindIndex(edge) for edge in operation.SectionEdges()}
    adjacency = edge_adjacency(shape)
    for index in range(1, edges.Extent() + 1):
        edge = edges.FindKey(index)
        if adjacency.Contains(edge):
            masks = {owners.get(faces.FindIndex(face), 0) for face in adjacency.FindFromKey(edge)}
            if len(masks) == 2 and all(mask.bit_count() == 1 for mask in masks):   # faces of two different operands
                junctions.add(index)
    return sorted(junctions - {0})


def split_surface_edges(shape, edge_index):
    """Numbers of edges that only cut one smooth freeform surface in two: both sides are freeform faces that
    agree in normal and in both curvatures all along the edge (as when Open CASCADE splits a big round along a
    seam). They are drawn like seams. A round meeting its support or another face differs in curvature."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve2d, BRepAdaptor_Surface
    from OCP.BRepLProp import BRepLProp_SLProps
    from OCP.GeomAbs import GeomAbs_BezierSurface, GeomAbs_BSplineSurface, GeomAbs_OffsetSurface
    from OCP.TopAbs import TopAbs_REVERSED

    freeform = (GeomAbs_BSplineSurface, GeomAbs_BezierSurface, GeomAbs_OffsetSurface)
    adjacency = edge_adjacency(shape)
    hidden = set()
    for number in range(1, edge_index.Extent() + 1):
        edge = shape_cast("Edge")(edge_index.FindKey(number))
        if not adjacency.Contains(edge):
            continue
        faces = [shape_cast("Face")(face) for face in adjacency.FindFromKey(edge)]
        if len(faces) != 2 or faces[0].IsSame(faces[1]):
            continue
        surfaces = [BRepAdaptor_Surface(face) for face in faces]
        if any(surface.GetType() not in freeform for surface in surfaces):
            continue
        curves = [BRepAdaptor_Curve2d(edge, face) for face in faces]
        same = True
        for step in (0.1, 0.5, 0.9):
            local = []
            for face, surface, curve in zip(faces, surfaces, curves):
                parameter = curve.FirstParameter() + step * (curve.LastParameter() - curve.FirstParameter())
                uv = curve.Value(parameter)
                props = BRepLProp_SLProps(surface, uv.X(), uv.Y(), 2, 1e-7)
                if not props.IsNormalDefined() or not props.IsCurvatureDefined():
                    same = False
                    break
                normal = props.Normal()
                sign = -1.0 if face.Orientation() == TopAbs_REVERSED else 1.0
                local.append((normal.Reversed() if sign < 0 else normal, sorted((sign * props.MinCurvature(), sign * props.MaxCurvature()))))
            if not same:
                break
            (first, bends), (second, others) = local
            scale = max(abs(value) for value in bends + others) + 1e-9
            if first.Angle(second) > 1e-3 or any(abs(a - b) > 0.02 * scale for a, b in zip(bends, others)):
                same = False
                break
        if same:
            hidden.add(number)
    return hidden


def solid_topology(shape):
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SOLID

    adjacency = edge_adjacency(shape)
    edges = unique_shapes(shape, TopAbs_EDGE)
    face_index = shape_index(shape, TopAbs_FACE)
    face_types = {face_index.FindIndex(face): BRepAdaptor_Surface(face).GetType() for face in shape_faces(shape)}
    fillet_edges, transitions = [], []
    for index, edge in enumerate(edges, 1):
        if not adjacency.Contains(edge):
            continue
        faces = adjacency.FindFromKey(edge)
        if faces.Extent() == 2:
            fillet_edges.append(index)
            if len({face_types[face_index.FindIndex(face)] for face in faces}) > 1:
                transitions.append(index)
    return {"solid_count": len(unique_shapes(shape, TopAbs_SOLID)), "fillet_edges": fillet_edges,
            "transition_edges": transitions}


def repeat_cutout_edges(body, selected):
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FORWARD, TopAbs_REVERSED, TopAbs_WIRE

    edges = shape_index(body, TopAbs_EDGE)
    if not selected or any(not 1 <= index <= edges.Extent() for index in selected):
        raise ValueError("Select edges on one inner contour.")
    adjacency = edge_adjacency(body)
    seed = edges.FindKey(min(selected))
    if not adjacency.Contains(seed):
        raise ValueError("Select edges on one inner contour.")

    def wire_signature(wire, face):
        identifiers, measures, chords = [], [], []
        walk = BRepTools_WireExplorer(wire, face)
        while walk.More():
            edge = walk.Current()
            if BRep_Tool.Degenerated_s(edge) or BRep_Tool.IsClosed_s(edge, face):
                return None
            props = GProp_GProps()
            BRepGProp.LinearProperties_s(edge, props)
            length = props.Mass()
            if length <= 0:
                return None
            spatial_curve = BRepAdaptor_Curve(edge)
            ends = spatial_curve.Value(spatial_curve.FirstParameter()), spatial_curve.Value(spatial_curve.LastParameter())
            # Booleans can represent the same straight edge as a line or a B-spline.
            measures.append((length, ends[0].Distance(ends[1]) / length))
            curve = BRepAdaptor_Curve2d(edge, face)
            first, last = curve.Value(curve.FirstParameter()), curve.Value(curve.LastParameter())
            if edge.Orientation() == TopAbs_REVERSED:
                first, last = last, first
            chords.append((last.X() - first.X(), last.Y() - first.Y()))
            identifiers.append(edges.FindIndex(edge))
            walk.Next()
        if len(identifiers) != len(unique_shapes(wire, TopAbs_EDGE)):
            return None
        # U and V may use different units, for example on a cylinder.
        u_scale = max(1e-10, sum(abs(u) for u, _ in chords))
        v_scale = max(1e-10, sum(abs(v) for _, v in chords))
        directions = [math.atan2(v / v_scale, u / u_scale) if ratio > 1e-6 else None
                      for (u, v), (_, ratio) in zip(chords, measures)]
        return tuple(identifiers), tuple(zip(measures, directions))

    def same_edge(reference, candidate):
        (reference_length, reference_ratio), reference_angle = reference
        (length, ratio), angle = candidate
        return (math.isclose(length, reference_length, rel_tol=0.02)
                and math.isclose(ratio, reference_ratio, abs_tol=0.01)
                and (angle == reference_angle if angle is None or reference_angle is None
                     else math.cos(angle - reference_angle) >= math.cos(math.radians(10))))

    matches = set(selected)
    found_reference = False
    for surface in adjacency.FindFromKey(seed):
        face = shape_cast("Face")(surface.Oriented(TopAbs_FORWARD))
        outer = BRepTools.OuterWire_s(face)
        inner = [shape_cast("Wire")(wire) for wire in unique_shapes(face, TopAbs_WIRE) if not wire.IsSame(outer)]
        wires = [data for wire in inner if (data := wire_signature(wire, face)) is not None]
        for reference_ids, reference in wires:
            if not selected.issubset(reference_ids):
                continue
            found_reference = True
            positions = [position for position, index in enumerate(reference_ids) if index in selected]
            count = len(reference)
            for candidate_ids, candidate in wires:
                if candidate_ids == reference_ids or len(candidate) != count:
                    continue
                patterns = {
                    frozenset(candidate_ids[(position + shift) % count] for position in positions)
                    for shift in range(count)
                    if all(same_edge(profile, candidate[(position + shift) % count])
                           for position, profile in enumerate(reference))
                }
                if len(patterns) == 1:
                    matches.update(patterns.pop())
    if not found_reference:
        raise ValueError("Select edges from one closed inner contour on the CAD face.")
    return sorted(matches)


SIMILAR_LENGTH_TOLERANCE = 0.03
SIMILAR_ANGLE_TOLERANCE = math.radians(6)


def edge_profiles(body):
    """Per edge: what kind of edge it is (compared exactly), its sizes (compared with a tolerance),
    and a local frame at its middle for matching groups of edges."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d, BRepAdaptor_Surface
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepTools import BRepTools
    from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Line
    from OCP.GProp import GProp_GProps
    from OCP.gp import gp_Pnt, gp_Vec
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED, TopAbs_VERTEX, TopAbs_WIRE
    from OCP.TopExp import TopExp_Explorer

    edges = shape_index(body, TopAbs_EDGE)
    faces = shape_index(body, TopAbs_FACE)
    vertices = shape_index(body, TopAbs_VERTEX)
    adjacency = edge_adjacency(body)
    face_types, inner_edges, oriented = {}, set(), {}
    for number in range(1, faces.Extent() + 1):
        face = shape_cast("Face")(faces.FindKey(number))
        face_types[number] = int(BRepAdaptor_Surface(face).GetType())
        outer = BRepTools.OuterWire_s(face)
        for wire in unique_shapes(face, TopAbs_WIRE):
            if not wire.IsSame(outer):
                inner_edges.update(edges.FindIndex(edge) for edge in unique_shapes(wire, TopAbs_EDGE))
        walk = TopExp_Explorer(face, TopAbs_EDGE)
        while walk.More():
            edge = walk.Current()
            oriented.setdefault((edges.FindIndex(edge), number), edge.Orientation())
            walk.Next()

    def side(edge, face_number, parameter, tangent):
        """Outward normal of the face at the edge, and the direction from the edge into the face."""
        face = shape_cast("Face")(faces.FindKey(face_number))
        curve = BRepAdaptor_Curve2d(edge, face)
        uv = curve.Value(parameter)
        surface = BRepAdaptor_Surface(face)
        point, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
        surface.D1(uv.X(), uv.Y(), point, du, dv)
        normal = du.Crossed(dv)
        if normal.Magnitude() < 1e-12:
            return None
        normal.Normalize()
        if face.Orientation() == TopAbs_REVERSED:
            normal.Reverse()
        along = gp_Vec(tangent.XYZ())
        if oriented.get((edges.FindIndex(edge), face_number)) == TopAbs_REVERSED:
            along.Reverse()
        inward = normal.Crossed(along)
        return normal, inward

    profiles = {}
    for number in range(1, edges.Extent() + 1):
        edge = shape_cast("Edge")(edges.FindKey(number))
        if BRep_Tool.Degenerated_s(edge) or not adjacency.Contains(edge):
            continue
        neighbours = [faces.FindIndex(face) for face in adjacency.FindFromKey(edge)]
        if any(BRep_Tool.IsClosed_s(edge, shape_cast("Face")(faces.FindKey(face))) for face in neighbours):
            continue
        properties = GProp_GProps()
        BRepGProp.LinearProperties_s(edge, properties)
        length = properties.Mass()
        if length <= 0:
            continue
        curve = BRepAdaptor_Curve(edge)
        first, last = curve.FirstParameter(), curve.LastParameter()
        middle = (first + last) / 2
        point, tangent = gp_Pnt(), gp_Vec()
        curve.D1(middle, point, tangent)
        if tangent.Magnitude() < 1e-12:
            continue
        tangent.Normalize()
        kind = curve.GetType()
        start, end = curve.Value(first), curve.Value(last)
        if kind == GeomAbs_Circle:
            family, sizes = "CIRCLE", (length, curve.Circle().Radius())
        elif kind == GeomAbs_Line or math.isclose(length, start.Distance(end), rel_tol=1e-5):
            # A Boolean can leave a straight segment represented as a spline.
            family, sizes = "LINE", (length,)
        else:
            family, sizes = "CURVE", (length, start.Distance(end))
        sides = [side(edge, face, middle, tangent) for face in neighbours] if len(neighbours) == 2 else []
        if len(sides) == 2 and None not in sides:
            (normal_a, inward_a), (normal_b, _) = sides
            bend = normal_a.Angle(normal_b)
            convex = inward_a.Dot(normal_b) < 0 if bend > 1e-3 else None
            bisector = normal_a.Added(normal_b)
            frame_normal = bisector if bisector.Magnitude() > 1e-9 else normal_a
            frame_normal.Normalize()
        else:
            bend, convex = None, None
            frame_normal = None
        key = (family, BRep_Tool.IsClosed_s(edge), tuple(sorted(face_types[face] for face in neighbours)),
               convex, number in inner_edges)
        profiles[number] = {
            "key": key, "sizes": sizes, "bend": bend, "point": point, "tangent": tangent,
            "normal": frame_normal, "faces": set(neighbours),
            "vertices": {vertices.FindIndex(vertex) for vertex in unique_shapes(edge, TopAbs_VERTEX)},
        }
    return profiles, faces


def same_profile(reference, candidate):
    if reference["key"] != candidate["key"]:
        return False
    if not all(math.isclose(a, b, rel_tol=SIMILAR_LENGTH_TOLERANCE, abs_tol=1e-9)
               for a, b in zip(reference["sizes"], candidate["sizes"])):
        return False
    if reference["bend"] is None or candidate["bend"] is None:
        return reference["bend"] is candidate["bend"]
    return abs(reference["bend"] - candidate["bend"]) <= SIMILAR_ANGLE_TOLERANCE


def similar_edges(body, index, sample):
    """Edges like the picked one: same curve type, length, neighbouring surface types, bend angle,
    convexity and whether it lies on a cutout. With several picked edges, find the same group of
    edges around every other copy (one match per cutout or feature)."""
    from OCP.TopAbs import TopAbs_WIRE
    from OCP.gp import gp_Vec

    profiles, faces = edge_profiles(body)
    sample = sorted({number for number in sample if number in profiles})
    if index not in profiles:
        if not sample:
            return []
        index = sample[0]
    if index not in sample:
        sample = [index, *sample]
    candidates = {number: [other for other, profile in profiles.items() if same_profile(profiles[number], profile)]
                  for number in sample}
    if len(sample) == 1:
        return sorted(candidates[index])

    anchor = profiles[index]

    def frame(profile, flip):
        tangent = profile["tangent"].Reversed() if flip else profile["tangent"]
        normal = profile["normal"]
        if normal is None:
            return None
        normal = normal.Subtracted(tangent.Multiplied(normal.Dot(tangent)))
        if normal.Magnitude() < 1e-9:
            return None
        normal.Normalize()
        return profile["point"], tangent, normal, tangent.Crossed(normal)

    base = frame(anchor, False)
    if base is None:
        return sorted({other for number in sample for other in candidates[number]})
    origin, *axes = base
    offsets = {number: [gp_Vec(origin, profiles[number]["point"]).Dot(axis) for axis in axes] for number in sample}
    span = max((math.dist((0, 0, 0), offset) for offset in offsets.values()), default=0.0)
    tolerance = max(0.15 * span, 0.1 * anchor["sizes"][0], 1e-6)

    placements = []
    for start in candidates[index]:
        for flip in (False, True):
            placed = frame(profiles[start], flip)
            if placed is None:
                continue
            point, *directions = placed
            matched, score = [], 0.0
            for number in sample:
                if number == index:
                    matched.append(start)
                else:
                    offset = offsets[number]
                    target = point.Translated(sum((axis.Multiplied(amount) for axis, amount in zip(directions, offset)),
                                                  gp_Vec()))
                    best = min(candidates[number], key=lambda other: profiles[other]["point"].Distance(target),
                               default=None)
                    if best is None or profiles[best]["point"].Distance(target) > tolerance or best in matched:
                        break
                    matched.append(best)
                found, wanted = profiles[matched[-1]], profiles[number]
                score += abs(found["tangent"].Dot(wanted["tangent"]))
                if found["normal"] is not None and wanted["normal"] is not None:
                    score += found["normal"].Dot(wanted["normal"])
            else:
                placements.append((score, matched))

    # Several placements on one copy are its symmetric alternatives (each side of a square cutout):
    # keep the one turned most like the picked edges. A copy is a group of faces joined without
    # crossing the faces that carry the cutouts.
    holed = set()
    for number in range(1, faces.Extent() + 1):
        face = faces.FindKey(number)
        if len(unique_shapes(face, TopAbs_WIRE)) > 1:
            holed.add(number)
    links = {}
    for profile in profiles.values():
        free = [face for face in profile["faces"] if face not in holed]
        for face in free:
            links.setdefault(face, set()).update(free)
    cluster = {}
    for face in links:
        if face in cluster:
            continue
        cluster[face] = face
        pending = [face]
        while pending:
            for other in links[pending.pop()]:
                if other not in cluster:
                    cluster[other] = face
                    pending.append(other)

    def copy_of(matched):
        found = {cluster[face] for number in matched for face in profiles[number]["faces"] if face in cluster}
        return frozenset(found) if found else frozenset(("edges", *matched))

    chosen = {}
    for score, matched in placements:
        copy = copy_of(matched)
        if copy not in chosen or score > chosen[copy][0] + 1e-9:
            chosen[copy] = score, matched
    result = set(sample)
    for _, matched in chosen.values():
        result.update(matched)
    return sorted(result)


def topology_matches(request):
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepGProp import BRepGProp
    from OCP.GeomAbs import GeomAbs_Plane
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_WIRE

    body = read_shape(request["brep"])
    mode = request["mode"]
    if mode == "REPEAT_CUTOUT_EDGES":
        return repeat_cutout_edges(body, set(request["edges"]))
    index = request["index"]
    if mode == "SIMILAR_EDGES":
        return similar_edges(body, index, request.get("edges") or [index])
    items = list(shape_faces(body))

    def signature(face):
        surface = BRepAdaptor_Surface(face)
        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, props)
        area = props.Mass()
        if area <= 0:
            return None
        # Compare size along principal directions in length units, even
        # when the faces are reflected or oriented differently.
        extents = [math.sqrt(max(0, moment) / area) for moment in props.PrincipalProperties().Moments()]
        return (surface.GetType(), len(unique_shapes(face, TopAbs_WIRE))), (math.sqrt(area), *sorted(extents))

    if not 1 <= index <= len(items):
        raise ValueError("Select a current CAD face or edge.")
    reference = items[index - 1]
    if mode == "PARALLEL_FACES":
        plane = BRepAdaptor_Surface(reference)
        if plane.GetType() != GeomAbs_Plane:
            raise ValueError("Select a planar face to find parallel faces.")
        direction = plane.Plane().Axis().Direction()
        return [number for number, face in enumerate(items, 1)
                if (surface := BRepAdaptor_Surface(face)).GetType() == GeomAbs_Plane
                and abs(direction.Dot(surface.Plane().Axis().Direction())) >= math.cos(math.radians(1))]

    target = signature(reference)
    if target is None:
        return []
    matches = []
    for number, item in enumerate(items, 1):
        measured = signature(item)
        if measured is not None and measured[0] == target[0] and all(
            math.isclose(a, b, rel_tol=0.10, abs_tol=1e-12) for a, b in zip(target[1], measured[1], strict=True)
        ):
            matches.append(number)
    return matches


def fillet_shape(body, edges, selected, *, end_radius=None, faulty=None):
    """Round the edges with BRepFilletAPI. On failure returns None and, when `faulty` is a list,
    appends the edges of the contours Open CASCADE could not build."""
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCP.TopAbs import TopAbs_EDGE

    builder = BRepFilletAPI_MakeFillet(body)
    radii = {}
    # Edge -> contour, filled as contours are added: builder.Contour() scans every contour,
    # which made adding a hundred edges quadratic.
    known = collection_type("shape_index")()
    owners = []
    try:
        for edge, size in edges:
            position = known.FindIndex(edge)
            if position == 0:
                if end_radius is None:
                    builder.Add(size, edge)
                else:
                    builder.Add(size, end_radius, edge)
                contour = builder.NbContours()
                if contour == 0 or builder.Contour(edge) != contour:
                    return None
                if end_radius is not None and builder.NbEdges(contour) != 1:
                    return None
                for number in range(1, builder.NbEdges(contour) + 1):
                    if known.Add(builder.Edge(contour, number)) > len(owners):
                        owners.append(contour)
                radii[contour] = size
            elif not math.isclose(radii[owners[position - 1]], size):
                return None
        builder.Build()
        if not builder.IsDone():
            if faulty is not None:
                for number in range(1, builder.NbFaultyContours() + 1):
                    contour = builder.FaultyContour(number)
                    faulty.extend(builder.Edge(contour, item) for item in range(1, builder.NbEdges(contour) + 1))
            return None
        result = builder.Shape()
        if result.IsNull() or not is_valid(result):
            return None
        # Open CASCADE can report success and leave some of the edges sharp (three rounds meeting at a corner of
        # a long body): an edge that is still there was not rounded.
        left = shape_index(result, TopAbs_EDGE)
        if any(left.Contains(edge) for edge, _ in edges):
            return None
        generated = [item for edge in selected for item in builder.Generated(edge)]
        numbers = [index for index, face in enumerate(shape_faces(result), 1)
                   if any(face.IsSame(item) for item in generated)]
        return (result, numbers) if whole_blend(body, result, numbers) else None
    except Exception as error:   # noqa: BLE001 - OCCT exceptions (TopOpeBRepDS_..., StdFail_NotDone) are plain Exceptions
        if not occt_error(error) and not isinstance(error, RuntimeError):
            raise
        return None


# ---------------------------------------------------------------------------------------------
# Regular bodies. Blender stores positions, radii and rotations as float32, so a sketch drawn "line, tangent arc,
# line" reaches Open CASCADE with the arc 0.0002 mm past its lines. The plane then crosses the cylinder a millimetre
# from where it should touch it, and vertices sit up to 0.6 mm off their edges. Booleans live with that;
# BRepFilletAPI does not: it follows a tangent chain into such a joint and fails at every radius, 1 mm included.

REGULAR_ANGLE = 3e-7      # a few float32 steps of a rotation
REGULAR_GAP = 3e-7        # x the body's diagonal: a few float32 steps of a position
REGULAR_MAX_FACES = 400


def solve_linear(matrix, values):
    """Gaussian elimination with pivoting on a small square system; None when it is singular."""
    size = len(values)
    rows = [list(row) + [value] for row, value in zip(matrix, values)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(rows[row][column]))
        if abs(rows[pivot][column]) < 1e-300:
            return None
        rows[column], rows[pivot] = rows[pivot], rows[column]
        for row in range(column + 1, size):
            factor = rows[row][column] / rows[column][column]
            if factor:
                rows[row] = [a - factor * b for a, b in zip(rows[row], rows[column])]
    result = [0.0] * size
    for row in reversed(range(size)):
        result[row] = (rows[row][size] - sum(rows[row][k] * result[k] for k in range(row + 1, size))) / rows[row][row]
    return result


def least_change(rows, values):
    """The smallest correction that satisfies the linear equations (least squares when they disagree)."""
    count = len(rows[0])
    normal = [[sum(row[a] * row[b] for row in rows) + (1e-11 if a == b else 0.0) for b in range(count)]
              for a in range(count)]
    total = [0.0] * count
    for _ in range(3):   # the damping keeps free directions still; repeating takes its bias out
        left = [value - sum(a * b for a, b in zip(row, total)) for row, value in zip(rows, values)]
        step = solve_linear(normal, [sum(row[a] * item for row, item in zip(rows, left)) for a in range(count)])
        if step is None:
            return None
        total = [a + b for a, b in zip(total, step)]
    return total


_regular_bodies = {}   # B-rep text -> its regular body, or None when it needs nothing (warm worker)


def regular_body(encoded, body):
    """`body` with the float32 steps between its planes and cylinders taken out, or `body` itself when there are
    none or it has other surfaces. Faces and edges keep their numbers."""
    key = None
    if _worker_mode and encoded is not None:
        import hashlib

        key = hashlib.blake2b(encoded.encode("utf-8"), digest_size=16).digest()
        if key in _regular_bodies:
            known = _regular_bodies[key]
            return body if known is None else shape_from_raw(known)
    try:
        result = build_regular_body(body)
    except Exception as error:   # noqa: BLE001 - only a preparation: on any trouble the body goes on as it is
        if not occt_error(error) and not isinstance(error, (RuntimeError, ValueError, ArithmeticError)):
            raise
        result = None
    if key is not None:
        if len(_regular_bodies) > 16:
            _regular_bodies.clear()
        _regular_bodies[key] = None if result is None else raw_shape(result)
    return body if result is None else result


def build_regular_body(body):
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Cylinder, GeomAbs_Line, GeomAbs_Plane
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_SOLID, TopAbs_VERTEX
    from OCP.TopExp import TopExp
    from OCP.gp import gp_Ax2, gp_Ax3, gp_Circ, gp_Cylinder, gp_Dir, gp_Lin, gp_Pln, gp_Pnt, gp_Vec

    faces = list(shape_faces(body))
    if not 2 < len(faces) <= REGULAR_MAX_FACES or not unique_shapes(body, TopAbs_SOLID):
        return None
    surfaces = [BRepAdaptor_Surface(face, False) for face in faces]
    kinds = [surface.GetType() for surface in surfaces]
    if GeomAbs_Cylinder not in kinds or any(kind not in (GeomAbs_Plane, GeomAbs_Cylinder) for kind in kinds):
        return None
    edges = [shape_cast("Edge")(edge) for edge in unique_shapes(body, TopAbs_EDGE)]
    curves = []
    for edge in edges:
        if BRep_Tool.Degenerated_s(edge):
            return None
        curve = BRepAdaptor_Curve(edge)
        if curve.GetType() not in (GeomAbs_Line, GeomAbs_Circle):
            return None
        curves.append(curve)
    size = math.sqrt(box_area(body))
    gap = REGULAR_GAP * size

    def dot(a, b):
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    def cross(a, b):
        return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])

    def along(a, b, factor):
        return tuple(x + y * factor for x, y in zip(a, b))

    def unit(a):
        length = math.sqrt(dot(a, a))
        return tuple(x / length for x in a)

    # Directions a rotation step apart become one, and nearly square ones exactly square.
    directions = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]

    def direction_of(vector):
        """(number, sign) of the shared direction."""
        for number, known in enumerate(directions):
            if math.sqrt(dot(*(cross(known, vector),) * 2)) <= REGULAR_ANGLE:
                return number, 1.0 if dot(known, vector) > 0 else -1.0
        square = [known for known in directions if abs(dot(known, vector)) <= REGULAR_ANGLE]
        if len(square) >= 2:
            other = unit(cross(square[0], square[1]))
            vector = other if dot(other, vector) > 0 else tuple(-x for x in other)
        elif square:
            vector = unit(along(vector, square[0], -dot(vector, square[0])))
        directions.append(vector)
        return len(directions) - 1, 1.0

    adjacency = edge_adjacency(body)
    face_index = shape_index(body, faces[0].ShapeType())
    sides = [[face_index.FindIndex(face) - 1 for face in adjacency.FindFromKey(edge)] if adjacency.Contains(edge)
             else [] for edge in edges]
    if any(not 1 <= len(pair) <= 2 for pair in sides):
        return None

    # Planes: (direction, offset); cylinders: (direction, point of the axis, radius), shared between flush faces.
    planes, cylinders, support = [], [], []
    for surface, kind, face in zip(surfaces, kinds, faces):
        if kind == GeomAbs_Plane:
            plane = surface.Plane()
            number, _ = direction_of(plane.Axis().Direction().Coord())
            box = bounding_box(face)
            low, high = box.CornerMin().Coord(), box.CornerMax().Coord()
            normal, origin = plane.Axis().Direction().Coord(), plane.Location().Coord()
            middle = tuple((a + b) / 2 for a, b in zip(low, high))
            middle = along(middle, normal, dot(along(origin, middle, -1.0), normal))
            offset = dot(middle, directions[number])
            found = next((index for index, item in enumerate(planes)
                          if item[0] == number and abs(item[1] - offset) <= gap), None)
            if found is None:
                found = len(planes)
                planes.append((number, offset))
            support.append(found)
        else:
            cylinder = surface.Cylinder()
            number, _ = direction_of(cylinder.Axis().Direction().Coord())
            direction, origin = directions[number], cylinder.Axis().Location().Coord()
            foot = along(origin, direction, -dot(origin, direction))
            found = next((index for index, item in enumerate(cylinders)
                          if item[0] == number and math.dist(item[1], foot) <= gap
                          and abs(item[2] - cylinder.Radius()) <= gap), None)
            if found is None:
                found = len(cylinders)
                cylinders.append((number, foot, cylinder.Radius()))
            support.append(found)

    # Cylinders that all but touch a neighbouring plane touch it: the axis and the radius give way, together
    # for the cylinders of one axis.
    touching = {}   # cylinder -> {plane: side}
    for pair in sides:
        if len(pair) != 2 or kinds[pair[0]] == kinds[pair[1]]:
            continue
        flat, round_ = pair if kinds[pair[0]] == GeomAbs_Plane else pair[::-1]
        plane, cylinder = planes[support[flat]], cylinders[support[round_]]
        if abs(dot(directions[plane[0]], directions[cylinder[0]])) > 1e-12:
            continue
        off = plane[1] - dot(directions[plane[0]], cylinder[1])
        if abs(abs(off) - cylinder[2]) <= gap:
            touching.setdefault(support[round_], {})[support[flat]] = 1.0 if off > 0 else -1.0
    moved = any(abs(abs(planes[plane][1] - dot(directions[planes[plane][0]], cylinders[cylinder][1]))
                    - cylinders[cylinder][2]) > 1e-9 * size
                for cylinder, found in touching.items() for plane in found)
    vertices = [shape_cast("Vertex")(vertex) for vertex in unique_shapes(body, TopAbs_VERTEX)]
    loose = max((BRep_Tool.Tolerance_s(vertex) for vertex in vertices), default=0.0)
    if not moved and loose <= max(1e-4, gap):
        return None
    done = set()
    for cylinder in touching:
        if cylinder in done:
            continue
        number, foot, _ = cylinders[cylinder]
        family = [index for index, item in enumerate(cylinders)
                  if item[0] == number and math.dist(item[1], foot) <= gap]
        done.update(family)
        axis = directions[number]
        first = unit(cross(axis, min(directions[:3], key=lambda item: abs(dot(item, axis)))))
        second = cross(axis, first)
        rows, values = [], []
        for place, index in enumerate(family):
            for plane, side in touching.get(index, {}).items():
                normal = directions[planes[plane][0]]
                row = [dot(normal, first), dot(normal, second)] + [0.0] * len(family)
                row[2 + place] = side
                rows.append(row)
                values.append(planes[plane][1] - dot(normal, foot) - side * cylinders[index][2])
        change = least_change(rows, values)
        if change is None:
            return None
        foot = along(along(foot, first, change[0]), second, change[1])
        for place, index in enumerate(family):
            cylinders[index] = number, foot, cylinders[index][2] + change[2 + place]

    # The faces' own surfaces, their parameters kept.
    new_surfaces = []
    for surface, kind, owner in zip(surfaces, kinds, support):
        frame = (surface.Plane() if kind == GeomAbs_Plane else surface.Cylinder()).Position()
        number = planes[owner][0] if kind == GeomAbs_Plane else cylinders[owner][0]
        direction = directions[number]
        if dot(direction, frame.Direction().Coord()) < 0:
            direction = tuple(-x for x in direction)
        origin = frame.Location().Coord()
        if kind == GeomAbs_Plane:
            normal = directions[number]
            origin = along(origin, normal, planes[owner][1] - dot(origin, normal))
        else:
            origin = along(cylinders[owner][1], direction, dot(origin, direction))
        placed = gp_Ax3(gp_Pnt(*origin), gp_Dir(*direction), frame.XDirection())
        if placed.Direct() != frame.Direct():
            placed.YReverse()
        new_surfaces.append(gp_Pln(placed) if kind == GeomAbs_Plane else gp_Cylinder(placed, cylinders[owner][2]))

    # Edges where the new surfaces meet.
    new_curves, drawn = [], set()   # drawn: lines on a flat face that no other surface holds
    for edge, curve, pair in zip(edges, curves, sides):
        flats = [planes[support[face]] for face in pair if kinds[face] == GeomAbs_Plane]
        rounds = [cylinders[support[face]] for face in pair if kinds[face] == GeomAbs_Cylinder]
        middle = curve.Value((curve.FirstParameter() + curve.LastParameter()) / 2).Coord()
        if curve.GetType() == GeomAbs_Line:
            old = curve.Line()
            heading = old.Direction().Coord()
            if len(flats) == 2 and flats[0][0] != flats[1][0]:
                a, b = (directions[item[0]] for item in flats)
                direction = unit(cross(a, b))
                rows = [a, b]
                change = least_change(rows, [item[1] - dot(row, middle) for item, row in zip(flats, rows)])
                if change is None:
                    return None
                point = along(middle, change, 1.0)
            elif rounds:
                number, foot, radius = rounds[0]
                direction = directions[number]
                if any(abs(dot(directions[item[0]], direction)) > 1e-12 for item in flats) or any(
                        item[0] != number for item in rounds):
                    return None
                if flats:
                    normal = directions[flats[0][0]]
                    off = flats[0][1] - dot(normal, foot)
                    if abs(off) > radius * (1 + 1e-12) + 1e-9 * size:
                        return None
                    across = cross(direction, normal)
                    half = math.sqrt(max(0.0, radius * radius - off * off))
                    if abs(abs(off) - radius) <= 1e-9 * size:
                        half = 0.0
                    if dot(along(middle, foot, -1.0), across) < 0:
                        half = -half
                    point = along(along(foot, normal, off), across, half)
                elif len(pair) == 1 or rounds[0] == rounds[1]:
                    radial = along(middle, foot, -1.0)
                    if len(pair) == 1:   # the seam
                        radial = new_surfaces[pair[0]].Position().XDirection().Coord()
                    radial = unit(along(radial, direction, -dot(radial, direction)))
                    point = along(foot, radial, radius)
                else:
                    return None
            elif len(flats) == 2:   # a line drawn on one plane
                normal = directions[flats[0][0]]
                direction = unit(along(heading, normal, -dot(heading, normal)))
                point = along(middle, normal, flats[0][1] - dot(middle, normal))
                drawn.add(len(new_curves))
            else:
                return None
            if dot(direction, heading) < 0:
                direction = tuple(-x for x in direction)
            origin = old.Location().Coord()
            point = along(point, direction, dot(along(origin, point, -1.0), direction))
            new_curves.append(gp_Lin(gp_Pnt(*point), gp_Dir(*direction)))
        else:
            old = curve.Circle()
            if not flats:
                return None
            number, offset = flats[0]
            normal, radius, center = directions[number], old.Radius(), old.Location().Coord()
            if rounds:
                if rounds[0][0] != number:
                    return None
                center, radius = rounds[0][1], rounds[0][2]
            elif flats[0] != flats[-1] or len(flats) != 2:
                return None
            center = along(center, normal, offset - dot(center, normal))
            frame = old.Position()
            direction = normal if dot(normal, frame.Direction().Coord()) > 0 else tuple(-x for x in normal)
            new_curves.append(gp_Circ(gp_Ax2(gp_Pnt(*center), gp_Dir(*direction), frame.XDirection()), radius))

    # Vertices where the new edges meet.
    vertex_index = shape_index(body, TopAbs_VERTEX)
    incident = {}
    for number, edge in enumerate(edges):
        for vertex in unique_shapes(edge, TopAbs_VERTEX):
            incident.setdefault(vertex_index.FindIndex(vertex), []).append(number)
    points, spread = {}, {}
    for number, vertex in enumerate(vertices, 1):
        point = BRep_Tool.Pnt_s(vertex).Coord()
        start = point
        if number not in incident:
            return None
        for _ in range(6):
            rows, values = [], []
            for item in incident[number]:
                curve, weight = new_curves[item], 1e-3 if item in drawn else 1.0
                offset = along(point, curve.Location().Coord(), -1.0)
                if isinstance(curve, gp_Lin):
                    direction = curve.Direction().Coord()
                    side = unit(cross(direction, min(directions[:3], key=lambda known: abs(dot(known, direction)))))
                    for normal in (side, cross(direction, side)):
                        rows.append(tuple(x * weight for x in normal))
                        values.append(-dot(offset, normal) * weight)
                else:
                    normal = curve.Axis().Direction().Coord()
                    height = dot(offset, normal)
                    radial = along(offset, normal, -height)
                    length = math.sqrt(dot(radial, radial))
                    rows += [normal, tuple(x / length for x in radial)]
                    values += [-height, curve.Radius() - length]
            change = least_change(rows, values)
            if change is None:
                return None
            point = along(point, change, 1.0)
            if dot(change, change) < 1e-24 * size * size:
                break
        # A vertex may move by as much as it was loose, and by the steps taken out.
        if math.dist(point, start) > 4 * BRep_Tool.Tolerance_s(vertex) + math.sqrt(2 * gap * size):
            return None
        points[number] = gp_Pnt(*point)
    for number in drawn:   # drawn lines follow their ends
        first, last = (points[vertex_index.FindIndex(vertex)]
                       for vertex in (TopExp.FirstVertex_s(edges[number]), TopExp.LastVertex_s(edges[number])))
        if first.Distance(last) < 1e-6:
            return None
        new_curves[number] = gp_Lin(first, gp_Dir(gp_Vec(first, last)))
    for number in points:
        spread[number] = max(new_curves[item].Distance(points[number]) for item in incident[number])
        if spread[number] > gap:
            return None
    return assemble_regular_body(body, faces, new_surfaces, edges, curves, new_curves, vertex_index, points, spread,
                                 size)


def assemble_regular_body(body, faces, surfaces, edges, curves, new_curves, vertex_index, points, spread, size):
    """A new body on the given surfaces, curves and points with the topology, order and orientations of `body`."""
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.ElCLib import ElCLib
    from OCP.ElSLib import ElSLib
    from OCP.Geom import Geom_Circle, Geom_CylindricalSurface, Geom_Line, Geom_Plane
    from OCP.Geom2d import Geom2d_Line
    from OCP.TopAbs import (TopAbs_EDGE, TopAbs_FACE, TopAbs_FORWARD, TopAbs_REVERSED, TopAbs_ShapeEnum)
    from OCP.TopExp import TopExp
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import (TopoDS_Compound, TopoDS_CompSolid, TopoDS_Edge, TopoDS_Face, TopoDS_Iterator, TopoDS_Shell,
                            TopoDS_Solid, TopoDS_Vertex, TopoDS_Wire)
    from OCP.gp import gp_Cylinder, gp_Dir2d, gp_Lin, gp_Pnt2d

    builder = BRep_Builder()
    tight = 1e-7
    new_vertices = {}
    for number, point in points.items():
        vertex = TopoDS_Vertex()
        builder.MakeVertex(vertex, point, max(tight, 1.01 * spread[number]))
        new_vertices[number] = vertex
    new_edges, ranges = [], []
    for edge, old, curve in zip(edges, curves, new_curves):
        first, last = old.FirstParameter(), old.LastParameter()
        ends = [vertex_index.FindIndex(vertex) for vertex in (TopExp.FirstVertex_s(edge), TopExp.LastVertex_s(edge))]
        if not all(ends):
            return None
        straight = isinstance(curve, gp_Lin)
        values = []
        for end, near in zip(ends, (first, last)):
            value = ElCLib.Parameter_s(curve, points[end])
            if not straight:
                value += math.tau * round((near - value) / math.tau)
            values.append(value)
        first, last = values
        if last - first <= 1e-9 or (not straight and last - first > math.tau + 1e-9):
            return None
        fresh = TopoDS_Edge()
        builder.MakeEdge(fresh, Geom_Line(curve) if straight else Geom_Circle(curve), tight)
        builder.Range(fresh, first, last)
        for end, orientation in zip(ends, (TopAbs_FORWARD, TopAbs_REVERSED)):
            builder.Add(fresh, new_vertices[end].Oriented(orientation))
        new_edges.append(fresh)
        ranges.append((first, last))
    edge_index = shape_index(body, TopAbs_EDGE)
    face_index = shape_index(body, TopAbs_FACE)
    new_faces = []
    for face, surface in zip(faces, surfaces):
        fresh = TopoDS_Face()
        round_ = isinstance(surface, gp_Cylinder)
        builder.MakeFace(fresh, Geom_CylindricalSurface(surface) if round_ else Geom_Plane(surface),
                         TopLoc_Location(), tight)
        forward = shape_cast("Face")(face.Oriented(TopAbs_FORWARD))
        if round_:
            seen = set()
            for item in unique_shapes(face, TopAbs_EDGE):
                number = edge_index.FindIndex(item)
                if number in seen:
                    continue
                seen.add(number)
                edge = shape_cast("Edge")(item.Oriented(TopAbs_FORWARD))
                images = []
                for turned in ((False, True) if BRep_Tool.IsClosed_s(edge, forward) else (False,)):
                    sided = shape_cast("Edge")(edge.Reversed()) if turned else edge
                    old = curves[number - 1]
                    pcurve = BRep_Tool.CurveOnSurface_s(sided, forward, 0.0, 0.0)
                    if pcurve is None:
                        return None
                    a, b = old.FirstParameter(), old.LastParameter()
                    near = (pcurve.Value(a).X() + pcurve.Value(b).X()) / 2
                    first, last = ranges[number - 1]
                    curve = new_curves[number - 1]
                    middle = (first + last) / 2
                    u, v = ElSLib.Parameters_s(surface, ElCLib.Value_s(middle, curve))
                    u += math.tau * round((near - u) / math.tau)
                    if isinstance(curve, gp_Lin):
                        slope = (0.0, 1.0 if curve.Direction().Dot(surface.Axis().Direction()) > 0 else -1.0)
                    else:
                        same = curve.Axis().Direction().Dot(surface.Axis().Direction()) > 0
                        slope = (1.0 if same == surface.Position().Direct() else -1.0, 0.0)
                    images.append(Geom2d_Line(gp_Pnt2d(u - slope[0] * middle, v - slope[1] * middle),
                                              gp_Dir2d(*slope)))
                builder.UpdateEdge(new_edges[number - 1], *images, fresh, tight)
        new_faces.append(fresh)
    makers = {TopAbs_ShapeEnum.TopAbs_SHELL: (TopoDS_Shell, builder.MakeShell),
              TopAbs_ShapeEnum.TopAbs_SOLID: (TopoDS_Solid, builder.MakeSolid),
              TopAbs_ShapeEnum.TopAbs_COMPSOLID: (TopoDS_CompSolid, builder.MakeCompSolid),
              TopAbs_ShapeEnum.TopAbs_COMPOUND: (TopoDS_Compound, builder.MakeCompound),
              TopAbs_ShapeEnum.TopAbs_WIRE: (TopoDS_Wire, builder.MakeWire)}
    filled = set()

    def rebuilt(shape):
        kind = shape.ShapeType()
        if kind == TopAbs_ShapeEnum.TopAbs_EDGE:
            return new_edges[edge_index.FindIndex(shape) - 1].Oriented(shape.Orientation())
        if kind == TopAbs_ShapeEnum.TopAbs_FACE:
            number = face_index.FindIndex(shape)
            fresh = new_faces[number - 1]
            if number in filled:
                return fresh.Oriented(shape.Orientation())
            filled.add(number)
        elif kind in makers:
            maker, make = makers[kind]
            fresh = maker()
            make(fresh)
        else:
            raise ValueError("Loose vertices")
        children = TopoDS_Iterator(shape.Oriented(TopAbs_FORWARD))
        while children.More():
            builder.Add(fresh, rebuilt(children.Value()))
            children.Next()
        fresh.Closed(shape.Closed())
        return fresh.Oriented(shape.Orientation())

    result = rebuilt(body)
    if (len(unique_shapes(result, TopAbs_EDGE)) != len(edges) or len(list(shape_faces(result))) != len(faces)
            or not is_valid(result)):
        return None
    before = solid_volume(body)
    if abs(solid_volume(result) - before) > 1e-6 * abs(before) + size * size * REGULAR_GAP * size:
        return None
    return result


SMOOTH_EDGE = 1.5e-4   # 1 - cos of the kink: about 1 degree


def sharp_edges(body, selected, name):
    """The selected edges a blend can work on. Smooth ones (a rounded end running into its flat side, a cylinder's
    seam) come along when a whole body is picked: there is no corner to blend, and Open CASCADE refuses the set."""
    from OCP.BRep import BRep_Tool

    if len(selected) < 2:
        return selected
    adjacency = edge_adjacency(body)
    kept = []
    for edge in selected:
        sides = list(adjacency.FindFromKey(edge)) if adjacency.Contains(edge) else []
        if len(sides) == 1 and BRep_Tool.IsClosed_s(edge, shape_cast("Face")(sides[0])):
            continue
        if len(sides) == 2 and smooth_across(edge, *map(shape_cast("Face"), sides), limit=SMOOTH_EDGE):
            continue
        kept.append(edge)
    if not kept:
        raise ValueError(f"The selected edges are smooth: there is no corner to {name}.")
    return kept


def whole_blend(body, result, generated):
    """Whether a blend left the body in one piece with every face there. A result can pass BRepCheck and still be
    broken: an Overdrive chamfer cut loose slivers off a body, and a big round showed a hole where the mesh of
    its corner patch failed."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopLoc import TopLoc_Location

    solids = len(unique_shapes(body, TopAbs_SOLID))
    if len(unique_shapes(result, TopAbs_SOLID)) != solids:
        return False
    adjacency = edge_adjacency(result)
    if solids:
        for number in range(1, adjacency.Extent() + 1):
            around = adjacency.FindFromIndex(number)
            if around.Extent() < 2:
                edge = shape_cast("Edge")(adjacency.FindKey(number))
                if not BRep_Tool.Degenerated_s(edge) and not BRep_Tool.IsClosed_s(
                        edge, shape_cast("Face")(around.First())):
                    return False
    wanted = set(generated)
    for number, face in enumerate(shape_faces(result), 1):
        if number not in wanted or BRep_Tool.Triangulation_s(face, TopLoc_Location()) is not None:
            continue
        copy = shape_from_raw(raw_shape(face))   # the result itself stays without a mesh
        BRepMesh_IncrementalMesh(copy, max(1e-3, 2e-3 * surface_size(face)), False, 0.5, False)
        meshed = BRep_Tool.Triangulation_s(shape_cast("Face")(copy), TopLoc_Location())
        if (meshed is None or not meshed.NbTriangles()) and face_area(face) > 1e-9 * box_area(body):
            return False
    return True


# ---------------------------------------------------------------------------------------------
# Overdrive: a Fillet/Chamfer larger than its neighbourhood allows. BRepFilletAPI blends only along the two
# faces of the edge and gives up when the ball rolls off them (onto cutouts, short neighbours). Here the two
# faces are extended into a big simple "proxy" piece, the proxy edge is blended where nothing is in the way,
# and the material the blend takes away (proxy minus blended proxy) is cut from the body, or, on a concave
# edge, the material it adds is fused to it. Whatever lies under the blend (holes, cutouts, small faces)
# goes with the cut. Open edges are clipped by planes square to the edge at its ends.

def extended_face(face, middle, reach):
    """The face's surface as a big face around `middle`: planes and the straight direction of cylinders
    and cones run `reach` either way; closed directions go all round. Other surfaces keep their own bounds."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.Geom import Geom_BSplineSurface, Geom_RectangularTrimmedSurface
    from OCP.GeomAbs import (GeomAbs_BezierSurface, GeomAbs_BSplineSurface, GeomAbs_Cone, GeomAbs_Cylinder,
                             GeomAbs_Plane, GeomAbs_Sphere, GeomAbs_SurfaceOfExtrusion, GeomAbs_SurfaceOfRevolution,
                             GeomAbs_Torus)
    from OCP.GeomAdaptor import GeomAdaptor_Surface
    from OCP.GeomConvert import GeomConvert, GeomConvert_SurfToAnaSurf
    from OCP.GeomLib import GeomLib

    surface = BRep_Tool.Surface_s(face)
    kind = BRepAdaptor_Surface(face).GetType()
    if kind not in {GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Sphere, GeomAbs_Torus}:
        # A sketch circle or arc extruded is a spline surface bounded by its arc: as the cylinder it really is,
        # it goes all round, so the proxy edge is the whole circle.
        basis = surface
        while isinstance(basis, Geom_RectangularTrimmedSurface):
            basis = basis.BasisSurface()
        try:
            analytic = GeomConvert_SurfToAnaSurf(basis).ConvertToAnalytical(max(1e-4, 1e-6 * surface_size(face)))
        except Exception:   # noqa: BLE001
            analytic = None
        if analytic is not None:
            surface = analytic
            kind = GeomAdaptor_Surface(analytic).GetType()
    if kind in {GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Cone}:
        projection = GeomAPI_ProjectPointOnSurf(middle, surface)
        u, v = projection.LowerDistanceParameters() if projection.NbPoints() else (0.0, 0.0)
        if kind == GeomAbs_Plane:
            bounds = u - reach, u + reach, v - reach, v + reach
        else:
            bounds = 0.0, 2 * math.pi, v - reach, v + reach
    elif kind in {GeomAbs_Sphere, GeomAbs_Torus}:
        bounds = surface.Bounds()
    elif kind in {GeomAbs_SurfaceOfExtrusion, GeomAbs_SurfaceOfRevolution, GeomAbs_BSplineSurface,
                  GeomAbs_BezierSurface}:
        # Sketch extrusions and revolves of spline profiles: the straight (or round) direction is extended,
        # the profile keeps its own range; free-form sheets are extended tangentially.
        while isinstance(surface, Geom_RectangularTrimmedSurface):
            surface = surface.BasisSurface()
        if kind == GeomAbs_SurfaceOfExtrusion:
            projection = GeomAPI_ProjectPointOnSurf(middle, surface)
            v = projection.LowerDistanceParameters()[1] if projection.NbPoints() else 0.0
            u0, u1, _, _ = surface.Bounds()
            bounds = u0, u1, v - reach, v + reach
        elif kind == GeomAbs_SurfaceOfRevolution:
            bounds = surface.Bounds()
        else:
            surface = Geom_BSplineSurface.DownCast(GeomConvert.SurfaceToBSplineSurface_s(surface).Copy())
            for in_u in (True, False):
                for after in (True, False):
                    if not (surface.IsUPeriodic() if in_u else surface.IsVPeriodic()):
                        GeomLib.ExtendSurfByLength_s(surface, reach, 1, in_u, after)
            bounds = surface.Bounds()
        if not all(math.isfinite(value) and abs(value) < 1e12 for value in bounds):
            return None
    else:
        return None
    built = BRepBuilderAPI_MakeFace(surface, *bounds, 1e-7)
    return built.Face() if built.IsDone() else None


def overdrive_region(kind, body, edge, distance, reach, mitres=None, closed=False, stops=None):
    """(material to remove or add, convex, blended faces of the region) for one edge, or None.
    `mitres` maps "first"/"last" to the away-tangent of another blended edge meeting this one at that end, `stops`
    to the point where the ball of a rounded corner takes over (`overdrive_corners`)."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Splitter
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeVertex
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_IN, TopAbs_OUT, TopAbs_SOLID
    from OCP.gp import gp_Dir, gp_Pln, gp_Pnt, gp_Vec

    adjacency = edge_adjacency(body)
    if not adjacency.Contains(edge) or adjacency.FindFromKey(edge).Extent() != 2:
        return None
    faces = [shape_cast("Face")(face) for face in adjacency.FindFromKey(edge)]
    curve = BRepAdaptor_Curve(edge)
    first, last = curve.FirstParameter(), curve.LastParameter()
    middle = curve.Value((first + last) / 2)
    extended = [extended_face(face, middle, reach) for face in faces]
    if any(face is None for face in extended):
        return None

    # Which side is material: a point a little off the edge along the faces' mean outward normal.
    normals = []
    for face in faces:
        normal = face_normal_at(face, middle)
        if normal is None:
            return None
        normals.append(normal)
    bisector = normals[0].Added(normals[1])
    if bisector.Magnitude() < 1e-9:
        return None
    bisector.Normalize()
    step = max(1e-4, 1e-3 * distance)
    # Convex when the first face, followed away from the edge, runs against the second face's normal.
    point, tangent = gp_Pnt(), gp_Vec()
    curve.D1((first + last) / 2, point, tangent)
    if tangent.Magnitude() < 1e-12:
        return None
    inward = into_face(faces[0], middle, normals[0].Crossed(tangent), step)
    if inward is None:
        return None
    convex = inward.Dot(normals[1]) < 0
    # The proxy: the piece of a big box, cut by both extended faces, at the corner of the edge, on the material
    # side (convex) or on the air side (concave: blending the air corner gives the material to add).
    box = BRepPrimAPI_MakeBox(gp_Pnt(middle.X() - reach / 2, middle.Y() - reach / 2, middle.Z() - reach / 2),
                              reach, reach, reach).Shape()
    splitter = BRepAlgoAPI_Splitter()
    arguments, tools = collection_type("shape_list")(), collection_type("shape_list")()
    arguments.Append(box)
    for face in extended:
        tools.Append(face)
    splitter.SetArguments(arguments)
    splitter.SetTools(tools)
    splitter.Build()
    if not splitter.IsDone():
        return None
    probe = middle.Translated(bisector.Multiplied(-step if convex else step))
    proxy = None
    for piece in unique_shapes(splitter.Shape(), TopAbs_SOLID):
        if BRepClass3d_SolidClassifier(piece, probe, 1e-7).State() == TopAbs_IN:
            proxy = piece
            break
    if proxy is None:
        return None
    # The proxy's edge along ours: the one closest to the middle of ours.
    mark = BRepBuilderAPI_MakeVertex(middle).Vertex()
    best, best_gap = None, math.inf
    for candidate in unique_shapes(proxy, TopAbs_EDGE):
        measure = BRepExtrema_DistShapeShape(mark, candidate)
        if measure.IsDone() and measure.Value() < best_gap:
            best, best_gap = shape_cast("Edge")(candidate), measure.Value()
    if best is None or best_gap > max(1e-4, 1e-6 * reach):
        return None
    if kind == "FILLET":
        blended = fillet_shape(proxy, [(best, distance)], [best])
    else:
        try:
            blended = chamfer_shape(proxy, [best], distance)
        except Exception as error:   # noqa: BLE001 - OCCT exceptions are not RuntimeError subclasses
            if not occt_error(error) and not isinstance(error, RuntimeError):
                raise
            blended = None
    if blended is None:
        return None
    blended_shape, generated = blended
    blend_faces = [face for number, face in enumerate(shape_faces(blended_shape), 1) if number in set(generated)]
    operation = boolean_operation("CUT", proxy, blended_shape)
    if not operation.IsDone():
        return None
    region = operation.Shape()
    region_faces = [shape_cast("Face")(piece) for face in blend_faces
                    for piece in (list(operation.Modified(face)) or [face])]
    # Open edge: keep the region between the planes square to the edge at its ends; where another blended edge
    # meets this one, the plane halfway between the two edges instead, so the two regions meet in a mitre the
    # way the corner of a plain fillet does (square ends left a notch and a fin at each corner).
    if not closed and not BRep_Tool.IsClosed_s(edge):
        for parameter, sign, end in ((first, 1.0, "first"), (last, -1.0, "last")):
            point, tangent = gp_Pnt(), gp_Vec()
            curve.D1(parameter, point, tangent)
            if tangent.Magnitude() < 1e-12:
                return None
            away = tangent.Multiplied(sign).Normalized()
            other = (mitres or {}).get(end)
            if stops and end in stops:
                point, other = stops[end], None
            elif other is not None and away.Subtracted(other).Magnitude() > 1e-6:
                away = away.Subtracted(other)
            elif other is None and (stop := end_face_normal(body, edge, faces, end, middle)) is not None:
                # The edge ends against a flat face (an earlier chamfer, a slanted wall): the region ends on
                # its plane, as a plain blend runs out onto it, so blends done one after another cut each other
                # through instead of leaving the corner under a square end.
                away = stop
            direction = gp_Dir(away)
            half = BRepBuilderAPI_MakeFace(gp_Pln(point, direction), -reach, reach, -reach, reach).Face()
            clip = BRepAlgoAPI_Splitter()
            parts, cutters = collection_type("shape_list")(), collection_type("shape_list")()
            parts.Append(region)
            cutters.Append(half)
            clip.SetArguments(parts)
            clip.SetTools(cutters)
            clip.Build()
            if not clip.IsDone():
                return None
            kept = []
            for piece in unique_shapes(clip.Shape(), TopAbs_SOLID):
                properties = solid_centroid(piece)
                if properties is not None and gp_Vec(point, properties).Dot(gp_Vec(direction)) > 0:
                    kept.append(piece)
            if not kept:
                return None
            region = kept[0] if len(kept) == 1 else compound_of(kept)
            lying = set(faces_lying_on(region, region_faces))
            region_faces = [face for number, face in enumerate(shape_faces(region), 1) if number in lying]
    if not convex:
        # Material added to a concave edge stays within the outline of each flat face it rests on, so a big
        # fill does not stand out past the wall (a shaft entering a box: the fill stops at the box's sides).
        region = trim_to_outlines(region, faces, reach)
        if region is None:
            return None
        lying = set(faces_lying_on(region, region_faces))
        region_faces = [face for number, face in enumerate(shape_faces(region), 1) if number in lying]
    return region, convex, region_faces


def end_face_normal(body, edge, faces, end, middle):
    """The normal, turned toward `middle`, of the one planar face other than `faces` at the edge's `end`
    vertex; None when there is not exactly one such face or it is not flat."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Plane
    from OCP.TopAbs import TopAbs_FACE, TopAbs_VERTEX
    from OCP.TopExp import TopExp
    from OCP.gp import gp_Vec

    vertex = TopExp.FirstVertex_s(edge) if end == "first" else TopExp.LastVertex_s(edge)
    if vertex.IsNull():
        return None
    ancestors = collection_type("shape_adjacency")()
    TopExp.MapShapesAndUniqueAncestors_s(body, TopAbs_VERTEX, TopAbs_FACE, ancestors, False)
    if not ancestors.Contains(vertex):
        return None
    others = [shape_cast("Face")(face) for face in ancestors.FindFromKey(vertex)
              if not any(face.IsSame(own) for own in faces)]
    if len(others) != 1:
        return None
    surface = BRepAdaptor_Surface(others[0])
    if surface.GetType() != GeomAbs_Plane:
        return None
    normal = gp_Vec(surface.Plane().Axis().Direction())
    inward = gp_Vec(BRep_Tool.Pnt_s(vertex), middle)
    if abs(normal.Dot(inward)) < 1e-9 * max(1.0, inward.Magnitude()):
        return None
    return normal if normal.Dot(inward) > 0 else normal.Reversed()


def trim_to_outlines(region, faces, reach):
    """The region's part inside the prisms of the planar faces' outer boundaries, swept along their normals.
    The prisms are joined, not taken one by one: a fill that turns a corner onto the next blended edge leaves
    the outline of the face along its edge but stays over the wall it stands on."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_Transform
    from OCP.BRepLib import BRepLib
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.BRepTools import BRepTools
    from OCP.GeomAbs import GeomAbs_Plane
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.gp import gp_Trsf, gp_Vec

    prisms = []
    for face in faces:
        surface = BRepAdaptor_Surface(face)
        if surface.GetType() != GeomAbs_Plane:
            continue
        outline = BRepBuilderAPI_MakeFace(BRepTools.OuterWire_s(face), True)
        if not outline.IsDone():
            continue
        normal = gp_Vec(surface.Plane().Axis().Direction())
        shift = gp_Trsf()
        shift.SetTranslation(normal.Multiplied(-reach))
        start = BRepBuilderAPI_Transform(outline.Face(), shift, True).Shape()
        prism = shape_cast("Solid")(BRepPrimAPI_MakePrism(start, normal.Multiplied(2 * reach)).Shape())
        # The outer wire of a reversed face, or of a hole-bearing face, can give an inside-out prism.
        BRepLib.OrientClosedSolid_s(prism)
        prisms.append(prism)
    if not prisms:
        return region
    bound = prisms[0]
    if len(prisms) > 1:
        joined = boolean_operation("FUSE", prisms[0], prisms[1:])
        if not joined.IsDone():
            return None
        bound = joined.Shape()
    operation = boolean_operation("COMMON", region, bound)
    if not operation.IsDone():
        return None
    trimmed = unique_shapes(operation.Shape(), TopAbs_SOLID)
    if not trimmed:
        return None
    return trimmed[0] if len(trimmed) == 1 else compound_of(trimmed)


def into_face(face, point, candidate, step):
    """`candidate` or its reverse, whichever leads from `point` (on the face's edge) into the face."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.TopAbs import TopAbs_IN

    if candidate.Magnitude() < 1e-12:
        return None
    candidate = candidate.Normalized()
    surface = BRep_Tool.Surface_s(face)
    for direction in (candidate, candidate.Reversed()):
        projection = GeomAPI_ProjectPointOnSurf(point.Translated(direction.Multiplied(step)), surface)
        if projection.NbPoints() and BRepClass_FaceClassifier(face, projection.NearestPoint(), 1e-7).State() == TopAbs_IN:
            return direction
    return None


def face_normal_at(face, point):
    """The outward normal of the face at its point nearest `point`, or None."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.gp import gp_Pnt, gp_Vec

    projection = GeomAPI_ProjectPointOnSurf(point, BRep_Tool.Surface_s(face))
    if not projection.NbPoints():
        return None
    u, v = projection.LowerDistanceParameters()
    surface = BRepAdaptor_Surface(face)
    position, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    surface.D1(u, v, position, du, dv)
    normal = du.Crossed(dv)
    if normal.Magnitude() < 1e-12:
        return None
    normal.Normalize()
    if face.Orientation() == 1:   # TopAbs_REVERSED
        normal.Reverse()
    return normal


def solid_centroid(shape):
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    properties = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, properties)
    return properties.CentreOfMass() if abs(properties.Mass()) > 0 else None


def compound_of(shapes):
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound

    compound = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(compound)
    for shape in shapes:
        builder.Add(compound, shape)
    return compound


def faces_lying_on(shape, references):
    """Numbers of the shape's faces whose middle lies on one of the reference faces (booleans and the
    face merge rebuild faces, so identity is lost)."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.BRepTools import BRepTools

    numbers = []
    for number, face in enumerate(shape_faces(shape), 1):
        u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
        surface = BRepAdaptor_Surface(face)
        kind = surface.GetType()
        point = BRepBuilderAPI_MakeVertex(surface.Value((u0 + u1) / 2, (v0 + v1) / 2)).Vertex()
        for reference in references:
            if BRepAdaptor_Surface(reference).GetType() != kind:
                continue
            measure = BRepExtrema_DistShapeShape(point, reference)
            if measure.IsDone() and measure.Value() < 1e-5 * max(1.0, surface_size(reference)):
                numbers.append(number)
                break
    return numbers


def surface_size(face):
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    bounds = Bnd_Box()
    BRepBndLib.Add_s(face, bounds, False)
    return math.sqrt(bounds.SquareExtent()) if not bounds.IsVoid() else 1.0


def edge_mitres(edges):
    """For each edge, {"first"/"last": unit tangent leaving the vertex along the one other edge that shares it}."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.TopExp import TopExp
    from OCP.gp import gp_Pnt, gp_Vec

    ends = []
    for edge in edges:
        curve = BRepAdaptor_Curve(edge)
        entry = {}
        for end, vertex, parameter, sign in (("first", TopExp.FirstVertex_s(edge), curve.FirstParameter(), 1.0),
                                             ("last", TopExp.LastVertex_s(edge), curve.LastParameter(), -1.0)):
            point, tangent = gp_Pnt(), gp_Vec()
            curve.D1(parameter, point, tangent)
            if tangent.Magnitude() > 1e-12:
                entry[end] = (vertex, tangent.Multiplied(sign).Normalized())
        ends.append(entry)
    result = []
    for index, entry in enumerate(ends):
        mitres = {}
        for end, (vertex, _) in entry.items():
            others = [direction for other_index, other in enumerate(ends) if other_index != index
                      for other_vertex, direction in other.values() if other_vertex.IsSame(vertex)]
            if len(others) == 1:
                mitres[end] = others[0]
        result.append(mitres)
    return result


def overdrive_chains(body, selected):
    """(edges, closed flags) for Overdrive. A plain blend runs on along edges that continue the selected one
    tangentially between faces that meet smoothly (a circle split by a seam or a stray vertex); Overdrive does too.
    A chain that closes into a loop is blended as one closed edge: its proxy edge is the whole loop, and arcs
    clipped by planes at their ends (wrong past half a turn) left only a sliver."""
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS_Vertex

    edges = [shape_cast("Edge")(item) for item in unique_shapes(body, TopAbs_EDGE)]
    numbers = [next((index for index, item in enumerate(edges, 1) if item.IsSame(edge)), 0) for edge in selected]
    if not all(numbers):
        return list(selected), [False] * len(selected)
    adjacency = edge_adjacency(body)
    neighbours = {}
    for a, b in tangent_links(body, set()):
        neighbours.setdefault(a, set()).add(b)
        neighbours.setdefault(b, set()).add(a)

    def faces_of(number):
        edge = edges[number - 1]
        if not adjacency.Contains(edge) or adjacency.FindFromKey(edge).Extent() != 2:
            return None
        return [shape_cast("Face")(face) for face in adjacency.FindFromKey(edge)]

    def continues(number, other):
        """The other edge runs on between faces that meet this edge's faces smoothly at their shared vertex."""
        vertex = TopoDS_Vertex()
        if not TopExp.CommonVertex_s(edges[number - 1], edges[other - 1], vertex):
            return False
        point = BRep_Tool.Pnt_s(vertex)
        mine, theirs = faces_of(number), faces_of(other)
        if mine is None or theirs is None:
            return False
        normals = [face_normal_at(face, point) for face in mine + theirs]
        if any(normal is None for normal in normals):
            return False
        limit = math.cos(math.radians(5))
        straight = normals[0].Dot(normals[2]) > limit and normals[1].Dot(normals[3]) > limit
        crossed = normals[0].Dot(normals[3]) > limit and normals[1].Dot(normals[2]) > limit
        return straight or crossed

    result, closed, covered = [], [], set()
    for number in numbers:
        if number in covered:
            continue
        faces = faces_of(number)
        if faces is None:
            result.append(edges[number - 1]); closed.append(False); covered.add(number)
            continue
        chain, todo = {number}, [number]
        while todo:
            current = todo.pop()
            for other in neighbours.get(current, ()):
                if other not in chain and continues(current, other):
                    chain.add(other)
                    todo.append(other)
        # A loop: every vertex of the chain ends two of its edges (two arcs of a circle share both vertices).
        ends = {}
        for item in chain:
            for vertex in (TopExp.FirstVertex_s(edges[item - 1]), TopExp.LastVertex_s(edges[item - 1])):
                key = next((known for known in ends if known.IsSame(vertex)), vertex)
                ends[key] = ends.get(key, 0) + 1
        loop = len(chain) > 1 and all(count == 2 for count in ends.values())
        covered |= chain
        if loop:
            result.append(edges[number - 1]); closed.append(True)
        else:
            for item in sorted(chain):
                result.append(edges[item - 1]); closed.append(False)
    return result, closed


def overdrive_first(kind, selected):
    """Whether Overdrive builds this selection before the ordinary blend. Many edges at once (a cutout array:
    80 edges took 33 s of booleans and froze Blender) and fillets on edges that meet at a corner (Overdrive
    mitres them, leaving the corners of a cutout unrounded) go the ordinary way first; Overdrive then only
    steps in, on a few edges, where that fails."""
    if len(selected) > ISOLATED_MAX_EDGES:
        return False
    return kind == "CHAMFER" or not edges_meet_at_corner(selected)


def edges_meet_at_corner(edges):
    """Whether two of the edges share a vertex where their directions turn (not a smooth chain)."""
    from OCP.BRep import BRep_Tool
    from OCP.TopExp import TopExp
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.gp import gp_Pnt, gp_Vec

    ends = []
    for edge in edges:
        for vertex in (TopExp.FirstVertex_s(edge), TopExp.LastVertex_s(edge)):
            if vertex.IsNull():
                continue
            point, tangent = gp_Pnt(), gp_Vec()
            BRepAdaptor_Curve(edge).D1(BRep_Tool.Parameter_s(vertex, edge), point, tangent)
            ends.append((vertex, edge, tangent))
    for index, (vertex, edge, tangent) in enumerate(ends):
        for other_vertex, other_edge, other_tangent in ends[index + 1:]:
            if other_edge.IsSame(edge) or not other_vertex.IsSame(vertex):
                continue
            if tangent.Magnitude() < 1e-12 or other_tangent.Magnitude() < 1e-12:
                return True
            if abs(tangent.Normalized().Dot(other_tangent.Normalized())) < math.cos(math.radians(5)):
                return True
    return False


def overdrive_blend(kind, body, selected, distance):
    """(shape, generated face numbers) of a Fillet/Chamfer that cuts through whatever lies under it, or None.
    Any failure on the way gives None, so the ordinary blend runs instead."""
    # With balls at the corners first, then with the rounds simply running through each other there.
    for balls in ((True, False) if kind == "FILLET" and len(selected) > 2 else (False,)):
        try:
            result = build_overdrive(kind, body, selected, distance, balls)
        except Exception:   # noqa: BLE001 - OCCT and binding errors alike: Overdrive is only a first try
            result = None
        if result is not None:
            return result
    return None


MIXED_MAX_EDGES = 60


def convex_edge(body, edge):
    """True on a convex edge, False on a concave one, None where it cannot be told."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.gp import gp_Pnt, gp_Vec

    adjacency = edge_adjacency(body)
    if not adjacency.Contains(edge) or adjacency.FindFromKey(edge).Extent() != 2:
        return None
    first, second = (shape_cast("Face")(face) for face in adjacency.FindFromKey(edge))
    curve = BRepAdaptor_Curve(edge)
    middle, tangent = gp_Pnt(), gp_Vec()
    curve.D1((curve.FirstParameter() + curve.LastParameter()) / 2, middle, tangent)
    normals = face_normal_at(first, middle), face_normal_at(second, middle)
    if None in normals or tangent.Magnitude() < 1e-12:
        return None
    inward = into_face(first, middle, normals[0].Crossed(tangent), max(1e-4, 1e-4 * surface_size(first)))
    return None if inward is None else inward.Dot(normals[1]) < 0


def mixed_corners(body, selected, open_only=False):
    """(convex edges, concave edges) when some of them meet at a corner, else None. With `open_only`, a corner
    counts only where another edge that is not selected ends too."""
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_VERTEX
    from OCP.TopExp import TopExp

    if len(selected) < 2 or len(selected) > MIXED_MAX_EDGES:
        return None

    selected, _ = overdrive_chains(body, selected)   # a blend runs on along smooth chains
    sides = {True: [], False: [], None: []}
    for edge in selected:
        sides[convex_edge(body, edge)].append(edge)
    ends = collection_type("shape_map")()
    for edge in sides[False]:
        for vertex in unique_shapes(edge, TopAbs_VERTEX):
            ends.Add(vertex)
    corners = [vertex for edge in sides[True] for vertex in unique_shapes(edge, TopAbs_VERTEX) if ends.Contains(vertex)]
    if sides[None] or not corners:
        return None
    if open_only:
        picked, held = collection_type("shape_map")(), collection_type("shape_adjacency")()
        for edge in selected:
            picked.Add(edge)
        TopExp.MapShapesAndUniqueAncestors_s(body, TopAbs_VERTEX, TopAbs_EDGE, held, False)
        if all(picked.Contains(edge) for vertex in corners for edge in held.FindFromKey(vertex)):
            return None
    return sides[True], sides[False]


def staged_blend(kind, body, groups, distance):
    """(shape, generated face numbers) of a blend whose convex and concave edges (`groups`) meet at a corner with an edge
    left sharp, or None. Open CASCADE refuses the set at once, or builds a
    body with a wrong volume, and manages one kind after the other."""
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE

    for order in (groups[::-1], groups):
        shape, left, made = body, list(order), []
        try:
            while left:
                builder = (BRepFilletAPI_MakeFillet if kind == "FILLET" else BRepFilletAPI_MakeChamfer)(shape)
                edges = left.pop(0)
                for edge in edges:
                    if builder.Contour(edge) == 0:
                        builder.Add(distance, edge)
                        if builder.Contour(edge) == 0:
                            raise RuntimeError("An edge cannot be blended.")
                builder.Build()
                if not builder.IsDone():
                    raise RuntimeError("The blend failed.")
                result = builder.Shape()
                present, faces = shape_index(result, TopAbs_EDGE), shape_index(result, TopAbs_FACE)
                if any(present.Contains(edge) for edge in edges):
                    raise RuntimeError("An edge stayed sharp.")
                made = [image for face in made for image in (list(builder.Modified(face)) or [face])
                        if faces.Contains(image)]
                made += [face for edge in edges for face in builder.Generated(edge)]
                following = []
                for group in left:
                    images = [image for edge in group for image in (list(builder.Modified(edge)) or [edge])]
                    if len(images) < len(group) or not all(present.Contains(image) for image in images):
                        raise RuntimeError("An edge was lost.")
                    following.append([shape_cast("Edge")(image) for image in images])
                shape, left = result, following
        except Exception as error:   # noqa: BLE001 - this order does not work
            if not occt_error(error) and not isinstance(error, RuntimeError):
                raise
            continue
        numbers = sorted({faces.FindIndex(face) for face in made} - {0})
        if numbers and is_valid(shape) and whole_blend(body, shape, numbers):
            return shape, numbers
    return None


def overdrive_corners(body, selected, distance):
    """(regions, stops) for the corners of a big round: where three selected edges, all convex or all concave, meet
    between three flat faces, a ball of the same radius rounds the corner. The regions are like those of
    `overdrive_region`; `stops` maps an edge's place in `selected` to {"first"/"last": the point where the ball
    takes over}."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeSolid,
                                    BRepBuilderAPI_Sewing)
    from OCP.BRepLib import BRepLib
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeSphere
    from OCP.GeomAbs import GeomAbs_Plane
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL, TopAbs_VERTEX
    from OCP.TopExp import TopExp
    from OCP.gp import gp_Pnt

    adjacency = edge_adjacency(body)
    around = collection_type("shape_adjacency")()
    TopExp.MapShapesAndUniqueAncestors_s(body, TopAbs_VERTEX, TopAbs_FACE, around, False)
    meeting = {}
    for place, edge in enumerate(selected):
        for end, vertex in (("first", TopExp.FirstVertex_s(edge)), ("last", TopExp.LastVertex_s(edge))):
            if not vertex.IsNull():
                key = next((known for known in meeting if known.IsSame(vertex)), vertex)
                meeting.setdefault(key, []).append((place, end))
    regions, stops = [], {}
    for vertex, ends in meeting.items():
        if len({place for place, _ in ends}) != 3 or len(ends) != 3 or not around.Contains(vertex):
            continue
        faces = [shape_cast("Face")(face) for face in around.FindFromKey(vertex)]
        if len(faces) != 3 or any(BRepAdaptor_Surface(face).GetType() != GeomAbs_Plane for face in faces):
            continue
        convex = {convex_edge(body, selected[place]) for place, _ in ends}
        if len(convex) != 1 or None in convex:
            continue
        convex = convex.pop()
        corner = BRep_Tool.Pnt_s(shape_cast("Vertex")(vertex)).Coord()
        # `out` leads from the ball's centre to each face.
        out = [normal.Coord() if convex else normal.Reversed().Coord()
               for normal in (outward_plane(face)[1] for face in faces)]
        inward = solve_linear(out, [-distance] * 3)
        if inward is None:
            continue
        center = [a + b for a, b in zip(corner, inward)]
        touch = [[a + distance * b for a, b in zip(center, normal)] for normal in out]
        feet = {}
        for place, end in ends:
            pair = [number for number, face in enumerate(faces)
                    if any(face.IsSame(side) for side in adjacency.FindFromKey(selected[place]))]
            other = shape_cast("Vertex")((TopExp.LastVertex_s if end == "first" else TopExp.FirstVertex_s)(selected[place]))
            far = BRep_Tool.Pnt_s(other).Coord()
            length = math.dist(far, corner)
            if len(pair) != 2 or length < 1e-9:
                break
            along = [(a - b) / length for a, b in zip(far, corner)]
            step = sum(a * b for a, b in zip(inward, along))
            feet[frozenset(pair)] = place, end, [a + step * b for a, b in zip(corner, along)]
        if len(feet) != 3:
            continue
        quads = [(corner, feet[frozenset((one, two))][2], touch[one], feet[frozenset((one, three))][2])
                 for one, two, three in ((0, 1, 2), (1, 2, 0), (2, 0, 1))]
        quads += [(center, touch[one], foot, touch[two]) for (one, two), (_, _, foot) in
                  ((sorted(pair), item) for pair, item in feet.items())]
        sewing = BRepBuilderAPI_Sewing(1e-5)
        for quad in quads:
            polygon = BRepBuilderAPI_MakePolygon()
            for point in quad:
                polygon.Add(gp_Pnt(*point))
            polygon.Close()
            made = BRepBuilderAPI_MakeFace(polygon.Wire(), True)
            if not made.IsDone():
                break
            sewing.Add(made.Face())
        else:
            sewing.Perform()
            shells = unique_shapes(sewing.SewedShape(), TopAbs_SHELL)
            if len(shells) != 1 or sewing.NbFreeEdges():
                continue
            block = BRepBuilderAPI_MakeSolid(shape_cast("Shell")(shells[0])).Solid()
            BRepLib.OrientClosedSolid_s(block)
            ball = BRepPrimAPI_MakeSphere(gp_Pnt(*center), distance).Shape()
            operation = boolean_operation("CUT", block, ball)
            if not operation.IsDone():
                continue
            region = operation.Shape()
            rounded = [shape_cast("Face")(face) for face in shape_faces(region)
                       if BRepAdaptor_Surface(shape_cast("Face")(face)).GetType() != GeomAbs_Plane]
            if not rounded:
                continue
            regions.append((region, convex, rounded))
            for place, end, foot in feet.values():
                stops.setdefault(place, {})[end] = gp_Pnt(*foot)
    return regions, stops


def tightest_arc(body, selected):
    """The smallest radius among the convex arcs the round follows between a flat face and a cylinder: its ball does
    not fit inside a smaller one. None without such arcs."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GeomAbs import GeomAbs_Circle

    adjacency = edge_adjacency(body)
    found = []
    for edge in overdrive_chains(body, selected)[0]:
        curve = BRepAdaptor_Curve(edge)
        if curve.GetType() != GeomAbs_Circle or not convex_edge(body, edge):
            continue
        middle = curve.Value((curve.FirstParameter() + curve.LastParameter()) / 2)
        center = curve.Circle().Location()
        outward = [(a - b) / curve.Circle().Radius() for a, b in zip(middle.Coord(), center.Coord())]
        normals = [face_normal_at(shape_cast("Face")(face), middle) for face in adjacency.FindFromKey(edge)]
        if any(normal is not None and sum(a * b for a, b in zip(normal.Coord(), outward)) > 0.999 for normal in normals):
            found.append(curve.Circle().Radius())
    return min(found, default=None)


def past_stops(edge, stops):
    """Whether the balls at the ends of a straight edge take all of it: nothing is left for its own round."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.gp import gp_Vec

    if not stops:
        return False
    curve = BRepAdaptor_Curve(edge)
    ends = curve.Value(curve.FirstParameter()), curve.Value(curve.LastParameter())
    start, stop = stops.get("first", ends[0]), stops.get("last", ends[1])
    return gp_Vec(start, stop).Dot(gp_Vec(*ends)) <= 1e-6 * ends[0].SquareDistance(ends[1])


def build_overdrive(kind, body, selected, distance, balls):
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    bounds = Bnd_Box()
    BRepBndLib.Add_s(body, bounds, False)
    reach = 4 * (math.sqrt(bounds.SquareExtent()) + distance)
    removed, added = [], []
    selected, closed = overdrive_chains(body, selected)
    if mixed_corners(body, selected) is not None:
        return None   # material taken off one edge and added to the next leaves teeth and gaps at their corner
    mitres = edge_mitres(selected)
    corners, stops = overdrive_corners(body, selected, distance) if balls else ([], {})
    for region, convex, faces in corners:
        (removed if convex else added).append((region, faces))
    for index, edge in enumerate(selected):
        if past_stops(edge, stops.get(index)):
            continue
        found = overdrive_region(kind, body, edge, distance, reach, mitres[index], closed[index], stops.get(index))
        if found is None:
            return None
        region, convex, faces = found
        (removed if convex else added).append((region, faces))
    shape = body
    for regions, operation_kind in ((removed, "CUT"), (added, "FUSE")):
        if not regions:
            continue
        # The regions of edges that meet at a corner overlap: each goes in as its own tool.
        operation = boolean_operation(operation_kind, shape, [region for region, _ in regions])
        if not operation.IsDone():
            return None
        shape = operation.Shape()
    shape = unify_faces(shape)
    if shape is None or not is_valid(shape):
        return None
    numbers = faces_lying_on(shape, [face for _, faces in removed + added for face in faces])
    return (shape, numbers) if whole_blend(body, shape, numbers) else None


def unify_faces(shape):
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain

    try:
        unifier = ShapeUpgrade_UnifySameDomain(shape, True, True, False)
        unifier.Build()
        return unifier.Shape()
    except Exception as error:   # noqa: BLE001
        if not occt_error(error):
            raise
        return shape


def blend_section(corner, side_a, side_b, distance, profile, tension):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
    from OCP.GC import GC_MakeArcOfCircle
    from OCP.Geom import Geom_BezierCurve

    angle = side_a.Angle(side_b)
    if profile == "CHORDAL":
        distance /= 2 * math.sin(angle / 2)
    start, end = (corner.Translated(side.Multiplied(distance)) for side in (side_a, side_b))
    if profile == "ROUND":
        curve = GC_MakeArcOfCircle(end, side_b.Reversed(), start).Value()
    elif profile == "G2":
        step = distance * (0.16 + 0.29 * tension)
        # The first and last three poles are collinear so curvature vanishes at both joins.
        points = [end, end.Translated(side_b.Multiplied(-step)), end.Translated(side_b.Multiplied(-2 * step)),
                  start.Translated(side_a.Multiplied(-2 * step)), start.Translated(side_a.Multiplied(-step)), start]
        poles = collection_type("point_array")(1, len(points))
        for index, point in enumerate(points, 1):
            poles.SetValue(index, point)
        curve = Geom_BezierCurve(poles)
    else:
        poles = collection_type("point_array")(1, 3)
        for index, point in enumerate((end, corner, start), 1):
            poles.SetValue(index, point)
        weights = collection_type("real_array")(1, 3)
        weights.Init(1.0)
        weight = math.sin(angle / 2)
        if profile == "CONIC":
            weight *= math.exp(3 * (tension - 0.5))
        weights.SetValue(2, weight)
        curve = Geom_BezierCurve(poles, weights)
    curved_edge = BRepBuilderAPI_MakeEdge(curve).Edge()
    wire = BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(start, corner).Edge(),
                                   BRepBuilderAPI_MakeEdge(corner, end).Edge())
    wire.Add(curved_edge)
    return BRepBuilderAPI_MakeFace(wire.Wire()).Face(), wire.Edge(), start, end


def circular_rim(body, edge, faces):
    """(corner, sides, axis, [plane face, cylinder face], convex) when the edge is part of a closed loop where a
    plane meets a cylinder square to it, whatever the loop is made of (a sketch circle extruded: spline faces,
    the circle in arcs), else None. The sides lead from the corner into each face, so one revolved section
    serves a convex rim (cut away) and a concave one (filled)."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.Geom import Geom_RectangularTrimmedSurface
    from OCP.GeomAdaptor import GeomAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
    from OCP.GeomConvert import GeomConvert_SurfToAnaSurf
    from OCP.gp import gp_Ax1, gp_Pnt, gp_Vec

    def analytic(face):
        surface = BRep_Tool.Surface_s(face)
        while isinstance(surface, Geom_RectangularTrimmedSurface):
            surface = surface.BasisSurface()
        adaptor = GeomAdaptor_Surface(surface)
        if adaptor.GetType() in {GeomAbs_Plane, GeomAbs_Cylinder}:
            return adaptor
        try:
            converted = GeomConvert_SurfToAnaSurf(surface).ConvertToAnalytical(max(1e-4, 1e-6 * surface_size(face)))
        except Exception:   # noqa: BLE001
            return None
        return GeomAdaptor_Surface(converted) if converted is not None else None

    adaptors = [analytic(face) for face in faces]
    if any(adaptor is None for adaptor in adaptors):
        return None
    types = [adaptor.GetType() for adaptor in adaptors]
    if sorted(types, key=int) != sorted([GeomAbs_Plane, GeomAbs_Cylinder], key=int):
        return None
    if types[0] != GeomAbs_Plane:
        faces, adaptors = faces[::-1], adaptors[::-1]
    plane, cylinder = adaptors[0].Plane(), adaptors[1].Cylinder()
    axis = cylinder.Axis()
    if not plane.Axis().IsParallel(axis, 1e-6):
        return None
    _, closed = overdrive_chains(body, [edge])
    if not (BRep_Tool.IsClosed_s(edge) or closed[0]):
        return None
    curve = BRepAdaptor_Curve(edge)
    corner = curve.Value((curve.FirstParameter() + curve.LastParameter()) / 2)
    # The rim is the cylinder's circle in the plane: the corner must lie on both.
    centre = axis.Location().Translated(gp_Vec(axis.Direction()).Multiplied(
        gp_Vec(axis.Location(), corner).Dot(gp_Vec(axis.Direction()))))
    size = max(1.0, cylinder.Radius())
    if abs(centre.Distance(corner) - cylinder.Radius()) > 1e-5 * size or plane.Distance(corner) > 1e-5 * size:
        return None
    radial = gp_Vec(centre, corner).Normalized()
    step = 1e-3 * size
    sides = into_face(faces[0], corner, radial, step), into_face(faces[1], corner, gp_Vec(axis.Direction()), step)
    if any(side is None for side in sides):
        return None
    # Convex when the plane runs in toward the axis (an end cap), concave when it runs out (a wall).
    convex = sides[0].Dot(radial) < 0
    return corner, sides, gp_Ax1(centre, axis.Direction()), faces, convex


def profile_fillet(body, edge, distance, profile, tension):
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism, BRepPrimAPI_MakeRevol
    from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Cylinder, GeomAbs_Line, GeomAbs_Plane
    from OCP.TopAbs import TopAbs_FACE, TopAbs_IN, TopAbs_ON, TopAbs_REVERSED, TopAbs_SOLID
    from OCP.gp import gp_Vec

    unsupported = ("This profile needs one convex straight edge between planes, "
                   "or the full circle where a cylinder meets a plane.")
    adjacent = edge_adjacency(body)
    if (len(unique_shapes(body, TopAbs_SOLID)) != 1 or not adjacent.Contains(edge)
            or adjacent.FindFromKey(edge).Extent() != 2):
        raise ValueError(unsupported)
    faces = [shape_cast("Face")(face) for face in adjacent.FindFromKey(edge)]
    surfaces = [BRepAdaptor_Surface(face) for face in faces]
    types = [surface.GetType() for surface in surfaces]
    curve = BRepAdaptor_Curve(edge)
    first, last = curve.FirstParameter(), curve.LastParameter()
    corner = curve.Value(first)
    convex = True

    def plane_normal(face, surface):
        normal = gp_Vec(surface.Plane().Axis().Direction())
        return normal.Reversed() if face.Orientation() == TopAbs_REVERSED else normal

    if curve.GetType() == GeomAbs_Line and types == [GeomAbs_Plane, GeomAbs_Plane]:
        a, b = (plane_normal(face, surface) for face, surface in zip(faces, surfaces))
        dot = a.Dot(b)
        if 1 - abs(dot) < 1e-7:
            raise ValueError(unsupported)
        sides = (a.Multiplied(dot).Subtracted(b).Normalized(), b.Multiplied(dot).Subtracted(a).Normalized())
        sweep = gp_Vec(corner, curve.Value(last))
    elif (rim := circular_rim(body, edge, faces)) is not None:
        corner, sides, sweep, faces, convex = rim
    else:
        raise ValueError(unsupported)

    section, profile_edge, start, end = blend_section(corner, *sides, distance, profile, tension)
    if isinstance(sweep, gp_Vec):
        # Sample the attached rails at both ends and midspan before removing any material.
        samples = [sweep.Multiplied(t) for t in (0, 0.5, 1)]
        builder = BRepPrimAPI_MakePrism(section, sweep)
    else:
        samples = [gp_Vec(0, 0, 0)]
        builder = BRepPrimAPI_MakeRevol(section, sweep)
    if any(BRepClass_FaceClassifier(face, point.Translated(offset), 1e-6).State() not in {TopAbs_IN, TopAbs_ON}
           for face, point in zip(faces, (start, end)) for offset in samples):
        raise ValueError("The profile extends outside its supporting faces. Try a smaller size.")
    tool = builder.Shape()
    blend_surfaces = list(builder.Generated(profile_edge))
    # A concave rim (a shaft entering a wall) is filled: the same section, added instead of cut.
    operation = BRepAlgoAPI_Cut(body, tool) if convex else boolean_operation("FUSE", body, tool)
    if operation.IsDone():
        result = operation.Shape()
        faces_by_index = shape_index(result, TopAbs_FACE)

        def surviving_faces(face):
            return {faces_by_index.FindIndex(item) for item in (face, *operation.Modified(face))} - {0}

        indices = set().union(*(surviving_faces(face) for face in blend_surfaces))
        # Only the blend may be exposed. A surviving cutter end would leave an abrupt step.
        if (len(indices) == 1 and len(unique_shapes(result, TopAbs_SOLID)) == 1
                and not any(surviving_faces(face) for face in shape_faces(tool)
                            if not any(face.IsSame(blend) for blend in blend_surfaces))
                and is_valid(result)):
            return result, sorted(indices)
    raise ValueError("The selected edge could not take this profile at that size. Try a smaller size or Round.")


def trim_round_intersection(body, edge, radius):
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Line, GeomAbs_Plane
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_IN, TopAbs_REVERSED, TopAbs_SOLID
    from OCP.gp import gp_Vec

    adjacency = edge_adjacency(body)
    if (len(unique_shapes(body, TopAbs_SOLID)) != 1 or not adjacency.Contains(edge)
            or adjacency.FindFromKey(edge).Extent() != 2):
        return None
    faces = [shape_cast("Face")(item) for item in adjacency.FindFromKey(edge)]
    surfaces = [BRepAdaptor_Surface(face) for face in faces]
    curve = BRepAdaptor_Curve(edge)
    if curve.GetType() != GeomAbs_Line or any(surface.GetType() != GeomAbs_Plane for surface in surfaces):
        return None
    normals = [gp_Vec(surface.Plane().Axis().Direction()) for surface in surfaces]
    for face, normal in zip(faces, normals):
        if face.Orientation() == TopAbs_REVERSED:
            normal.Reverse()
    a, b = normals
    dot = a.Dot(b)
    if 1 - abs(dot) < 1e-7:
        return None
    sides = (a.Multiplied(dot).Subtracted(b).Normalized(), b.Multiplied(dot).Subtracted(a).Normalized())
    first, last = curve.FirstParameter(), curve.LastParameter()
    corner = curve.Value(first)
    sweep = gp_Vec(corner, curve.Value(last))
    length = sweep.Magnitude()
    sample = curve.Value((first + last) / 2)
    probe = min(0.01, radius * 0.02, length * 0.02)
    if probe < 1e-5:
        return None

    def attached(directions):
        return all(BRepClass_FaceClassifier(face, sample.Translated(side.Multiplied(probe)), 1e-6).State() == TopAbs_IN
                   for face, side in zip(faces, directions))

    if attached(sides):
        boolean = BRepAlgoAPI_Cut
    else:
        sides = tuple(side.Reversed() for side in sides)
        if not attached(sides):
            return None
        boolean = BRepAlgoAPI_Fuse

    setback = radius / math.tan(sides[0].Angle(sides[1]) / 2)
    previous_rounds = [face for face in shape_faces(body) if BRepAdaptor_Surface(face).GetType() == GeomAbs_Cylinder]
    if not previous_rounds:
        return None
    axis = sweep.Normalized()
    # First keep the original span. A short extension lets an existing round trim the new cylinder.
    for extension in (0.0, min(setback, length)):
        start = corner.Translated(axis.Multiplied(-extension))
        section, arc, _, _ = blend_section(start, *sides, setback, "ROUND", 0.5)
        prism = BRepPrimAPI_MakePrism(section, axis.Multiplied(length + 2 * extension))
        tool = prism.Shape()
        curved = list(prism.Generated(arc))
        operation = boolean(body, tool)
        if not curved or not operation.IsDone():
            continue
        result = operation.Shape()
        if result.IsNull() or len(unique_shapes(result, TopAbs_SOLID)) != 1:
            continue
        indexed = shape_index(result, TopAbs_FACE)

        def surviving(face):
            return {indexed.FindIndex(item) for item in (face, *operation.Modified(face))} - {0}

        new_faces = set().union(*(surviving(face) for face in curved))
        if (not new_faces or any(surviving(face) for face in shape_faces(tool)
                                if not any(face.IsSame(item) for item in curved))):
            continue
        cylinders = [BRepAdaptor_Surface(shape_cast("Face")(indexed.FindKey(index))) for index in new_faces]
        if any(surface.GetType() != GeomAbs_Cylinder or not math.isclose(surface.Cylinder().Radius(), radius, abs_tol=1e-7)
               for surface in cylinders):
            continue
        old_surfaces = [surviving(face) - new_faces for face in previous_rounds]
        if not all(old_surfaces):
            continue
        old_rounds = set().union(*old_surfaces)
        result_adjacency = edge_adjacency(result)
        for item in unique_shapes(result, TopAbs_EDGE):
            neighbors = {indexed.FindIndex(face) for face in result_adjacency.FindFromKey(item)}
            if neighbors & old_rounds and neighbors & new_faces:
                if matching_edge(result, edge) is None and is_valid(result):
                    return result, sorted(new_faces)
                break
    return None


def edge_samples(edge):
    from OCP.BRepAdaptor import BRepAdaptor_Curve

    curve = BRepAdaptor_Curve(edge)
    start, end = curve.FirstParameter(), curve.LastParameter()
    return [curve.Value(start + (end - start) * step) for step in (0.0, 0.25, 0.5, 0.75, 1.0)]


def equal_samples(first, second):
    return any(max(a.Distance(b) for a, b in zip(first, path)) < 1e-5 for path in (second, second[::-1]))


def matching_edge(shape, reference):
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE

    wanted = edge_samples(reference)
    for item in unique_shapes(shape, TopAbs_EDGE):
        edge = shape_cast("Edge")(item)
        if BRep_Tool.Degenerated_s(edge):
            continue
        if equal_samples(wanted, edge_samples(edge)):
            return edge
    return None


def overlapping_lines(reference, candidate):
    from OCP.gp import gp_Vec

    start, end = reference[0], reference[-1]
    axis = gp_Vec(start, end)
    length = axis.Magnitude()
    if length < 1e-5:
        return False
    axis.Normalize()
    offsets = [gp_Vec(start, point) for point in (candidate[0], candidate[-1])]
    if any(axis.Crossed(offset).Magnitude() > 1e-5 for offset in offsets):
        return False
    low, high = sorted(axis.Dot(offset) for offset in offsets)
    return min(length, high) - max(0, low) > 1e-5


def remap_topology(request):
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.BRepGProp import BRepGProp
    from OCP.GeomAbs import (
        GeomAbs_BSplineSurface, GeomAbs_Cylinder, GeomAbs_Line, GeomAbs_Plane, GeomAbs_Sphere, GeomAbs_Torus,
    )
    from OCP.GeomAPI import GeomAPI_ProjectPointOnCurve
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
    from OCP.gp import gp_Lin, gp_Trsf, gp_Vec

    old, new = (read_shape(request[key]) for key in ("old", "new"))
    tolerance = 0.002
    shifts = [(0, 0, 0)]
    if any(abs(value) > 1e-7 for value in request["shift"]):
        shifts.append(request["shift"])
    transforms = []
    for shift in shifts:
        transform = gp_Trsf()
        transform.SetTranslation(gp_Vec(*shift))
        transforms.append(transform)

    def unique_match(exact, loose, kind, index):
        matches = exact or loose
        if len(matches) != 1:
            raise ValueError(f"Could not safely identify the original {kind} {index} after rebuilding.")
        return next(iter(matches))

    def outward_plane_normal(face, surface):
        direction = surface.Plane().Axis().Direction()
        return direction.Reversed() if face.Orientation() == TopAbs_REVERSED else direction

    def face_support(face):
        surface = BRepAdaptor_Surface(face)
        kind = surface.GetType()
        normal = outward_plane_normal(face, surface) if kind == GeomAbs_Plane else None
        return kind, normal, surface

    def support_faces(adjacency, edge):
        if not adjacency.Contains(edge):
            return []
        return [face_support(shape_cast("Face")(item)) for item in adjacency.FindFromKey(edge)]

    def same_supports(first, second):
        def same(a, b):
            return a[0] == b[0] and (a[1] is None or a[1].IsEqual(b[1], 1e-6))

        if len(first) == len(second) == 2:
            return any(all(same(a, b) for a, b in zip(first, order)) for order in (second, second[::-1]))
        return False

    def same_moved_support(first, second, offsets):
        kind, normal, surface = first
        other_kind, other_normal, other = second
        if kind != other_kind:
            return False
        if kind == GeomAbs_Plane:
            if not normal.IsEqual(other_normal, 1e-6):
                return False
            plane = other.Plane()
            return any(plane.Distance(surface.Plane().Location().Transformed(offset)) <= tolerance for offset in offsets)
        if kind == GeomAbs_Cylinder:
            a, b = surface.Cylinder(), other.Cylinder()
            axis = gp_Lin(b.Axis())
            return (abs(a.Radius() - b.Radius()) <= tolerance
                    and a.Axis().Direction().IsParallel(b.Axis().Direction(), 1e-6)
                    and any(axis.Distance(a.Location().Transformed(offset)) <= tolerance for offset in offsets))
        if kind == GeomAbs_Torus:
            a, b = surface.Torus(), other.Torus()
            if (abs(a.MajorRadius() - b.MajorRadius()) > tolerance
                    or abs(a.MinorRadius() - b.MinorRadius()) > tolerance
                    or not a.Axis().Direction().IsParallel(b.Axis().Direction(), 1e-6)):
                return False
        elif kind == GeomAbs_Sphere:
            a, b = surface.Sphere(), other.Sphere()
            if abs(a.Radius() - b.Radius()) > tolerance:
                return False
        else:
            return False
        return any(a.Location().Transformed(offset).Distance(b.Location()) <= tolerance for offset in offsets)

    def same_moved_pair(first, second, offsets):
        return (len(first) == len(second) == 2
                and any(all(same_moved_support(a, b, offsets) for a, b in zip(first, order))
                        for order in (second, second[::-1])))

    def sections_overlap(reference, candidate, samples, candidate_samples, supports, nearby):
        def curve_range(edge):
            adaptor = BRepAdaptor_Curve(edge)
            low, high = adaptor.FirstParameter(), adaptor.LastParameter()
            return BRep_Tool.Curve_s(edge, low, high), low, high

        def mostly_on(path, displacement, curve, endpoints):
            hits = 0
            for point in path:
                point = point.Translated(displacement)
                if any(point.Distance(end) <= tolerance for end in endpoints):
                    hits += 1
                else:
                    projection = GeomAPI_ProjectPointOnCurve(point, *curve)
                    if projection.NbPoints() and projection.LowerDistance() <= tolerance:
                        hits += 1
            return hits > len(path) / 2

        offsets = [gp_Vec(*shift) for shift in shifts]
        if {item[0] for item in supports} == {GeomAbs_Cylinder, GeomAbs_Plane}:
            cylinder = next(item[2].Cylinder() for item in nearby if item[0] == GeomAbs_Cylinder)
            plane = next(item[2].Plane() for item in nearby if item[0] == GeomAbs_Plane)
            axis, normal = gp_Vec(cylinder.Axis().Direction()), gp_Vec(plane.Axis().Direction())
            if abs(axis.Dot(normal)) > 1e-6:
                # The cylindrical surface can slide along its axis. Keep each
                # translated section on its new trimming plane before comparing arcs.
                alignment = axis.Dot(normal)
                projected = []
                for offset in offsets:
                    point = samples[0].Translated(offset)
                    distance = gp_Vec(plane.Location(), point).Dot(normal)
                    projected.append(offset - axis * (distance / alignment))
                offsets.extend(projected)
        try:
            first, second = curve_range(reference), curve_range(candidate)
            return first[0] is not None and second[0] is not None and any(
                mostly_on(samples, offset, second, (candidate_samples[0], candidate_samples[-1]))
                and mostly_on(candidate_samples, offset.Reversed(), first, (samples[0], samples[-1]))
                for offset in offsets
            )
        except RuntimeError:
            return False

    def blend_neighborhoods(shape, face_index, adjacency, numbers):
        generated = {face_index.FindIndex(face) for number, face in enumerate(shape_faces(shape), 1)
                     if number in numbers}
        inherited = {face_index.FindIndex(face) for face in shape_faces(shape)
                     if BRepAdaptor_Surface(face).GetType() == GeomAbs_BSplineSurface} - generated
        blends = generated | inherited
        neighborhoods = {}
        for number in blends:
            face = face_index.FindKey(number)
            neighbors = {face_index.FindIndex(item) for edge in unique_shapes(face, TopAbs_EDGE)
                         if adjacency.Contains(edge) for item in adjacency.FindFromKey(edge)}
            supports = [face_support(shape_cast("Face")(face_index.FindKey(index)))
                        for index in sorted(neighbors - blends - {0})]
            # A surviving spline may come from an earlier round. Require at least
            # two identifiable neighbors to distinguish it from another trim.
            created_here = number in generated
            neighborhoods[number] = created_here, supports if created_here or len(supports) >= 2 else []
        return neighborhoods

    def blend_face_map(old_blends, new_blends):
        pairs = {}
        counts = {}
        for number, (created_here, reference) in old_blends.items():
            candidates = []
            for candidate, (candidate_created_here, supports) in new_blends.items():
                if created_here != candidate_created_here or not reference or len(reference) != len(supports):
                    continue
                matches = [[i for i, other in enumerate(supports) if same_moved_support(anchor, other, transforms)]
                           for anchor in reference]
                if all(len(group) == 1 for group in matches) and len({group[0] for group in matches}) == len(reference):
                    candidates.append(candidate)
                    counts[candidate] = counts.get(candidate, 0) + 1
            if len(candidates) == 1:
                pairs[number] = candidates[0]
        return {number: candidate for number, candidate in pairs.items() if counts[candidate] == 1}

    result = {}
    if numbers := request.get("edges"):
        old_edges = unique_shapes(old, TopAbs_EDGE)
        old_adjacency, new_adjacency = edge_adjacency(old), edge_adjacency(new)
        old_face_index, new_face_index = (shape_index(shape, TopAbs_FACE) for shape in (old, new))
        old_blends, new_blends, blend_map = {}, {}, {}
        if len(transforms) > 1 and (blends := request.get("fillet_faces")):
            old_blends = blend_neighborhoods(old, old_face_index, old_adjacency, set(blends[0]))
            new_blends = blend_neighborhoods(new, new_face_index, new_adjacency, set(blends[1]))
            blend_map = blend_face_map(old_blends, new_blends)

        def blend_support_pair(first, second):
            def matches(anchor, candidate):
                a = old_face_index.FindIndex(anchor[2].Face())
                b = new_face_index.FindIndex(candidate[2].Face())
                if a in old_blends or b in new_blends:
                    return blend_map.get(a) == b
                return same_moved_support(anchor, candidate, transforms)

            return (len(first) == len(second) == 2
                    and any(all(matches(a, b) for a, b in zip(first, order)) for order in (second, second[::-1])))

        new_edges = []
        for index, item in enumerate(unique_shapes(new, TopAbs_EDGE), 1):
            edge = shape_cast("Edge")(item)
            if not BRep_Tool.Degenerated_s(edge):
                new_edges.append((index, BRepAdaptor_Curve(edge).GetType(), edge_samples(edge),
                                  support_faces(new_adjacency, edge), edge))
        mapped = []
        for index in numbers:
            if not 1 <= index <= len(old_edges):
                raise ValueError(f"The original edge {index} is missing.")
            edge = shape_cast("Edge")(old_edges[index - 1])
            curve_type = BRepAdaptor_Curve(edge).GetType()
            samples = edge_samples(edge)
            supports = support_faces(old_adjacency, edge)
            exact, loose = set(), set()
            for transform in transforms:
                moved = [point.Transformed(transform) for point in samples]
                for number, candidate_type, candidate, candidate_supports, _ in new_edges:
                    if candidate_type != curve_type:
                        continue
                    if equal_samples(moved, candidate) and same_supports(supports, candidate_supports):
                        exact.add(number)
                    elif (curve_type == GeomAbs_Line and overlapping_lines(moved, candidate)
                          and same_supports(supports, candidate_supports)):
                        loose.add(number)
            if not exact and not loose and len(transforms) > 1:
                # A moving cutter can change the intersection curve while both supporting
                # surfaces are still identifiable. Each support can stay put or move.
                candidates = [(number, candidate, nearby, other) for number, _, candidate, nearby, other in new_edges
                              if same_moved_pair(supports, nearby, transforms)]
                if len(candidates) == 1 and not any(
                    number != index and same_moved_pair(supports, support_faces(old_adjacency, item), transforms[:1])
                    for number, item in enumerate(old_edges, 1)
                ):
                    loose = {candidates[0][0]}
                else:
                    loose = {number for number, candidate, nearby, other in candidates
                             if sections_overlap(edge, other, samples, candidate, supports, nearby)}
            if not exact and not loose and blend_map:
                face_pair = {old_face_index.FindIndex(item[2].Face()) for item in supports}
                if face_pair.intersection(blend_map) and not any(
                    number != index and old_adjacency.Contains(item)
                    and {old_face_index.FindIndex(face) for face in old_adjacency.FindFromKey(item)} == face_pair
                    for number, item in enumerate(old_edges, 1)
                ):
                    # The rebuilt blend can deform. The edge survives if its two
                    # faces still meet in one identifiable boundary.
                    loose = {number for number, _, _, candidate, _ in new_edges if blend_support_pair(supports, candidate)}
            mapped.append(unique_match(exact, loose, "edge", index))
        if len(set(mapped)) != len(mapped):
            raise ValueError("Previously separate edges now have the same match.")
        result["edges"] = mapped

    if number := request.get("face"):
        def area(face):
            properties = GProp_GProps()
            BRepGProp.SurfaceProperties_s(face, properties)
            return properties.Mass()

        original = face_at(old, number)
        face_type = BRepAdaptor_Surface(original).GetType()
        original_area = area(original)
        exact, loose = set(), set()
        matched_shifts = {}
        for shift, transform in zip(shifts, transforms):
            moved = shape_cast("Face")(BRepBuilderAPI_Transform(original, transform, True).Shape())
            support = BRepAdaptor_Surface(moved)
            for index, candidate in enumerate(shape_faces(new), 1):
                surface = BRepAdaptor_Surface(candidate)
                if surface.GetType() != face_type:
                    continue
                if face_type == GeomAbs_Plane:
                    a, b = support.Plane(), surface.Plane()
                    normal_a = outward_plane_normal(moved, support)
                    normal_b = outward_plane_normal(candidate, surface)
                    if not normal_a.IsEqual(normal_b, 1e-7) or a.Distance(b.Location()) > 1e-5:
                        continue
                common = BRepAlgoAPI_Common(moved, candidate)
                if not common.IsDone() or common.Shape().IsNull():
                    continue
                overlap = area(common.Shape())
                if overlap < 1e-7:
                    continue
                whole = math.isclose(overlap, original_area, rel_tol=1e-6) and math.isclose(
                    overlap, area(candidate), rel_tol=1e-6,
                )
                if whole or face_type == GeomAbs_Plane:
                    (exact if whole else loose).add(index)
                    matched_shifts.setdefault((index, whole), []).append(shift)
        result["face"] = unique_match(exact, loose, "face", number)
        face_shifts = matched_shifts[result["face"], bool(exact)]
        result["face_shift"] = face_shifts[0] if len(face_shifts) == 1 else None
    return result


def equivalent_solids(first, second):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    def volume(shape):
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(shape, props)
        return props.Mass()

    common = BRepAlgoAPI_Common(first, second)
    if not common.IsDone():
        return False
    overlap = volume(common.Shape())
    return all(math.isclose(overlap, volume(shape), rel_tol=1e-7, abs_tol=1e-7) for shape in (first, second))


def fillet_after_cut(body, selected, distance):
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE

    try:
        unifier = ShapeUpgrade_UnifySameDomain(body, True, True, False)
        unifier.SetSafeInputMode(True)
        unifier.Build()
        simplified = unifier.Shape()
        if simplified.IsNull() or simplified.IsSame(body):
            return None
        history = unifier.History()
        edges = shape_index(simplified, TopAbs_EDGE)
        faces = shape_index(simplified, TopAbs_FACE)
        previous_adjacency = edge_adjacency(body)
        adjacency = edge_adjacency(simplified)

        def mapped(index, original):
            return {number for item in (original, *history.Modified(original)) if (number := index.FindIndex(item))}

        replacements = {}
        changed = False
        for original in selected:
            indices = mapped(edges, original)
            if len(indices) != 1 or not previous_adjacency.Contains(original):
                return None
            number = indices.pop()
            edge = shape_cast("Edge")(edges.FindKey(number))
            if not adjacency.Contains(edge):
                return None
            # Only reuse an edge when both supporting faces survive in the same roles.
            before = list(previous_adjacency.FindFromKey(original))
            supports = [mapped(faces, face) for face in before]
            after = {faces.FindIndex(face) for face in adjacency.FindFromKey(edge)}
            if len(supports) != 2 or any(len(support) != 1 for support in supports) or len(after) != 2:
                return None
            if (supports[0] | supports[1]) != after:
                return None
            changed |= not edge.IsSame(original) or any(not faces.FindIndex(face) for face in before)
            replacements[number] = edge
        if changed:
            return fillet_shape(simplified, [(edge, distance) for edge in replacements.values()], replacements.values())
    except RuntimeError:
        return None
    return None


def fillet_union(context, body, selected, distance):
    from OCP.TopAbs import TopAbs_EDGE

    if context.get("pushes"):
        return None   # the fused base and its operands predate a push; the body itself is rounded instead
    earlier = context.get("earlier", ())
    union = read_shape(context["base"]) if earlier else body
    known = []
    for step in earlier:
        edge_source = read_shape(step["source"])
        edges = unique_shapes(edge_source, TopAbs_EDGE)
        for number in step.get("edges", [step["edge"]]):
            if not 1 <= number <= len(edges):
                return None
            edge = matching_edge(union, shape_cast("Edge")(edges[number - 1]))
            if edge is None:
                return None
            known.append((edge, step["distance"]))
    recovered = [matching_edge(union, edge) for edge in selected] if earlier else selected
    if any(edge is None for edge in recovered):
        return None
    if earlier:
        result = fillet_shape(union, [*known, *((edge, distance) for edge in recovered)], recovered)
        if result is not None:
            return result
    operands = context["operands"]
    if not any(operand.get("cylinder") for operand in operands):
        return None
    request = {"kind": "FUSE", "operands": operands}
    for phase in (-math.pi / 4, math.pi / 4, 3 * math.pi / 4):
        candidate, _ = make_boolean(request, phase)
        matches = [matching_edge(candidate, edge) for edge in recovered]
        if any(edge is None for edge in matches):
            continue
        previous = [(matching_edge(candidate, edge), radius) for edge, radius in known]
        if any(edge is None for edge, _ in previous):
            continue
        sizes = [*previous, *((edge, distance) for edge in matches)]
        result = fillet_shape(candidate, sizes, matches)
        if result is not None and equivalent_solids(union, candidate):
            return result
    return None


class EdgeSizeError(ValueError):
    pass



# ---------------------------------------------------------------------------------------------
# Zoned blends: a fillet or chamfer on many separate contours (every cutout of an array) is built
# zone by zone in parallel processes. OCCT spends ~20 ms per edge inside one single-threaded builder;
# the body is split by planes that cross no rounded area, each zone is rounded on its own core,
# and the pieces are sewn back and the cut seams merged away.

ZONE_MIN_EDGES = 16      # below this the split and merge cost more than they save
ZONE_MIN_CONTOURS = 4
ZONE_MARGIN = 1.0       # a blend reaches about its size from the edge; 1.5 merged neighbouring cutouts into
                         # rows from r = 150 on (3.8 s instead of 1 s). A blend that does cross a cut fails the
                         # merge checks and the whole-body blend runs instead
_zone_pool = None
_zone_timer = None
ZONE_IDLE_SECONDS = None   # helpers (~100 MB each) stay while the engine runs: a restart cost the next fillet
# ~0.7 s. A number lets them go after that many idle seconds. They end with the engine either way.


def zone_workers():
    if not Path(sys.executable).name.lower().startswith("python"):
        return 1   # helpers are spawned from the bundled Python only, never from a host application
    return max(1, min(12, (os.cpu_count() or 2) // 2))


def zone_helper_start():
    """A helper's start: end with the engine, and run one small fillet, boolean and mesh so that their first real
    job does not pay Open CASCADE's start-up (a fresh helper took ~1 s for a round it then does in 0.2 s)."""
    exit_with_parent()
    try:
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeSphere
        from OCP.TopAbs import TopAbs_EDGE, TopAbs_SOLID
        from OCP.gp import gp_Pnt

        box = BRepPrimAPI_MakeBox(10.0, 10.0, 10.0).Shape()
        ball = BRepPrimAPI_MakeSphere(gp_Pnt(10.0, 5.0, 5.0), 4.0).Shape()
        fused = unique_shapes(boolean_operation("FUSE", box, [ball]).Shape(), TopAbs_SOLID)[0]
        edge = shape_cast("Edge")(unique_shapes(box, TopAbs_EDGE)[0])
        fillet_shape(box, [(edge, 1.0)], [edge])
        unified(fused)
        is_valid(fused)
        solid_volume(fused)
    except Exception:   # noqa: BLE001 - warming up only
        pass


def zone_pool():
    """Warm helper processes, kept by the worker engine (spawned once, OCP already imported)."""
    global _zone_pool
    settle_capped_leftovers()
    if _zone_pool is None:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        pool = ProcessPoolExecutor(zone_workers(), mp_context=multiprocessing.get_context("spawn"),
                                   initializer=zone_helper_start)   # a killed engine takes its helpers along
        pool._safe_to_dynamically_spawn_children = False   # start every helper now, while the path below is hidden
        # Helpers start on the first submit. When the engine is imported by another script (tests), they must not
        # run that script again as their __main__: hide its path while they start.
        main = sys.modules.get("__main__")
        foreign = main is not None and getattr(main, "zone_job", None) is not zone_job and "__file__" in vars(main)
        path = main.__dict__.pop("__file__") if foreign else None
        # Helpers inherit the working folder: not the worker's request folder, which Blender deletes when it
        # stops the engine, while a helper may still be on its way out.
        here = os.getcwd()
        import tempfile

        os.chdir(tempfile.gettempdir())
        try:
            pool.submit(int).result()
        finally:
            os.chdir(here)
            if foreign:
                main.__file__ = path
        _zone_pool = pool
    return _zone_pool


def drop_zone_pool():
    global _zone_pool
    pool, _zone_pool = _zone_pool, None
    if pool is not None:
        for process in list((getattr(pool, "_processes", None) or {}).values()):
            process.kill()
        pool.shutdown(wait=False, cancel_futures=True)


def keep_zone_pool():
    """Restart the idle countdown after the helpers were used."""
    global _zone_timer
    from threading import Timer

    if _zone_timer is not None:
        _zone_timer.cancel()
        _zone_timer = None
    if ZONE_IDLE_SECONDS is None:
        return
    _zone_timer = Timer(ZONE_IDLE_SECONDS, drop_zone_pool)
    _zone_timer.daemon = True
    _zone_timer.start()


def raw_shape(shape):
    """Bare binary B-rep for passing between engine processes: no meshes, no compression."""
    from OCP.BinTools import BinTools, BinTools_FormatVersion_CURRENT

    stream = io.BytesIO()
    BinTools.Write_s(shape, stream, False, False, BinTools_FormatVersion_CURRENT)
    return stream.getvalue()


def shape_from_raw(data):
    from OCP.BinTools import BinTools
    from OCP.TopoDS import TopoDS_Shape

    shape = TopoDS_Shape()
    BinTools.Read_s(shape, io.BytesIO(data))
    return shape


def zone_job(job):
    """Run in a helper process: round the given edges of one zone."""
    try:
        fast_shape_lists()
        kind, encoded, numbers, distance = job
        from OCP.TopAbs import TopAbs_EDGE

        piece = shape_from_raw(encoded)
        edges = unique_shapes(piece, TopAbs_EDGE)
        selected = [shape_cast("Edge")(edges[number - 1]) for number in numbers]
        faulty = []
        if kind == "FILLET":
            result = fillet_shape(piece, [(edge, distance) for edge in selected], selected, faulty=faulty)
        else:
            result = chamfer_shape(piece, selected, distance)
        if result is None:
            index = shape_index(piece, TopAbs_EDGE)
            return {"faulty": [index.FindIndex(edge) for edge in faulty]}
        shape, generated = result
        return {"brep": raw_shape(shape), "generated": generated, "faces": len(list(shape_faces(piece)))}
    except Exception as error:   # noqa: BLE001 - reported back, the parent falls back
        return {"error": f"{type(error).__name__}: {error}"}


_probe_body = (None, None)


def zone_probe(job):
    """Run in a helper: does the feature build on these edges at this size? (Clamp Size probes in parallel.)"""
    global _probe_body
    try:
        import hashlib
        from OCP.TopAbs import TopAbs_EDGE

        fast_shape_lists()
        request, data, numbers, size = job
        key = hashlib.blake2b(data, digest_size=16).digest()
        if _probe_body[0] != key:   # the same body comes with every probe of one search: read it once
            _probe_body = key, shape_from_raw(data)
        body = _probe_body[1]
        edges = unique_shapes(body, TopAbs_EDGE)
        selected = [shape_cast("Edge")(edges[number - 1]) for number in numbers]
        try:
            shape, _ = build_edge_feature({**request, "distance": size}, body, selected, {})
        except EdgeSizeError:
            return False
        return bool(is_valid(shape))
    except Exception as error:   # noqa: BLE001 - reported back, the parent searches by itself
        return {"error": f"{type(error).__name__}: {error}"}


def parallel_prober(request, body):
    """probe(sizes, edges) -> [fits] computed side by side in the zone helpers, or None without helpers."""
    if zone_workers() < 2:
        return None
    from OCP.TopAbs import TopAbs_EDGE

    index = shape_index(body, TopAbs_EDGE)
    data = raw_shape(body)
    plain = {key: value for key, value in request.items() if key not in {"brep", "clamp_size", "clamp_seed"}}
    plain["isolate"] = False   # probes stand one contour in for many (see modify_edge's build)
    plain["overdrive"] = False

    def probe(sizes, edges):
        numbers = [index.FindIndex(edge) for edge in edges]
        jobs = [(plain, data, numbers, size) for size in sizes]
        try:
            answers = list(zone_pool().map(zone_probe, jobs, timeout=25))
        except Exception:   # noqa: BLE001 - a helper crashed or hung
            drop_zone_pool()
            raise ZoneFailure([]) from None
        keep_zone_pool()
        if any(isinstance(answer, dict) for answer in answers):
            raise ZoneFailure([])
        return answers

    return probe


def parallel_largest_size(probe, edges, low, high, body, deadline, known=()):
    """largest_size() with zone_workers() sizes tried at once per round: a ladder of halvings to find a size
    that fits, then evenly spaced sizes across the bracket. `known` holds (size, fits) already tried."""
    count = zone_workers()
    # The largest size that fits first, then the smallest failing one above it: sizes too small for OCCT
    # (a 0.1 mm chamfer at the bottom of a long ladder) fail too and must not close the bracket.
    for size, fits in known:
        if fits and (low is None or size > low):
            low = size
    for size, fits in known:
        if not fits and size < high and (low is None or size > low):
            high = size
    rounds = 0
    floor = smallest_trial_size(high, body)
    while rounds < 8 and time.monotonic() < deadline:
        rounds += 1
        if low is None:
            start = initial_trial_size(high, body)
            sizes = [s for s in (max(0.001, start / 2 ** k) for k in range(count)) if floor <= s < high]
            sizes = sorted(set(sizes))
            if not sizes:
                return None
        else:
            if high - low <= max(0.001, low * 0.005):
                break
            if high > 4 * low:   # spaced evenly on a log scale, like the bisection's geometric mean
                ratio = (high / low) ** (1 / (count + 1))
                sizes = [low * ratio ** k for k in range(1, count + 1)]
            else:
                sizes = [low + (high - low) * k / (count + 1) for k in range(1, count + 1)]
        answers = probe(sizes, edges)
        good = [size for size, fits in zip(sizes, answers) if fits]
        if low is None and not good:
            if sizes[0] <= 0.001:
                return None
            high = sizes[0]
            continue
        if good:
            low = max(low or 0.0, max(good))
        high = min([high] + [size for size, fits in zip(sizes, answers) if not fits and size > low])
    return low


class ZoneFailure(Exception):
    """A zone could not be rounded at this size (the whole feature would fail too)."""

    def __init__(self, faulty):
        super().__init__("zone failed")
        self.faulty = faulty


def edge_bounds(shapes, margin):
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    box = Bnd_Box()
    for shape in shapes:
        # Tight: a curved cutout edge's pole hull is far wider than the edge, and loose boxes merged zones
        # of cutouts whose blends are well apart (large fillets ran in a few slow zones).
        BRepBndLib.AddOptimal_s(shape, box, False, False)
    low, high = box.CornerMin(), box.CornerMax()
    low_x, low_y, low_z, high_x, high_y, high_z = low.X(), low.Y(), low.Z(), high.X(), high.Y(), high.Z()
    return [low_x - margin, low_y - margin, low_z - margin], [high_x + margin, high_y + margin, high_z + margin]


def zone_clusters(groups, margin):
    """Merge contours whose rounded areas may touch: they must be built by the same builder."""
    boxes = [edge_bounds(group, margin) for group in groups]
    parent = list(range(len(groups)))

    def root(item):
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    for first in range(len(groups)):
        for second in range(first + 1, len(groups)):
            (a_low, a_high), (b_low, b_high) = boxes[first], boxes[second]
            if all(a_low[axis] <= b_high[axis] and b_low[axis] <= a_high[axis] for axis in range(3)):
                parent[root(first)] = root(second)
    clusters = {}
    for number in range(len(groups)):
        clusters.setdefault(root(number), []).append(number)
    return [([edge for number in members for edge in groups[number]],
             [min(boxes[number][0][axis] for number in members) for axis in range(3)],
             [max(boxes[number][1][axis] for number in members) for axis in range(3)])
            for members in clusters.values()]


def axis_cuts(clusters, axis, count):
    """Up to count - 1 plane positions along one axis, each in a gap between clusters, near equal shares."""
    spans = sorted(((low[axis], high[axis], len(edges)) for edges, low, high in clusters))
    total = sum(size for _, _, size in spans)
    gaps, reach, before = [], -math.inf, 0
    for low, high, size in spans:
        if before and low > reach:
            gaps.append(((reach + low) / 2, before))
        reach = max(reach, high)
        before += size
    cuts = set()
    for zone in range(1, count):
        if gaps:
            cuts.add(min(gaps, key=lambda gap: abs(gap[1] - total * zone / count))[0])
    return sorted(cuts)


def zone_cuts(clusters, workers):
    """Planes [(axis, position)] between clusters, so that no zone holds much more than its share of
    edges: along one axis, or a grid on two axes (rows and columns of cutouts)."""
    centres = [([(low[axis] + high[axis]) / 2 for axis in range(3)], len(edges)) for edges, low, high in clusters]
    best = None
    layouts = [((axis,), (workers,)) for axis in range(3)]
    layouts += [((first, second), (a, b)) for first in range(3) for second in range(first + 1, 3)
                for a in range(2, workers + 1) for b in range(2, workers + 1) if a * b <= workers]
    for axes, counts in layouts:
        cuts = [(axis, position) for axis, count in zip(axes, counts) for position in axis_cuts(clusters, axis, count)]
        if not cuts:
            continue
        cells = {}
        for centre, size in centres:
            key = tuple(sum(centre[axis] > position for position in
                            [p for a, p in cuts if a == axis]) for axis in axes)
            cells[key] = cells.get(key, 0) + size
        if len(cells) < 2:
            continue
        score = (max(cells.values()), len(cuts))   # the slowest helper sets the time; then fewer seams
        if best is None or score < best[0]:
            best = score, cuts
    return None if best is None else best[1]


def zone_failure_holds(kind, body, selected, distance, failure):
    """A zone that failed may have hit an Open CASCADE whim the whole body does not share (a size a hair
    away builds). Trust the failure only when a contour it names fails on the whole body by itself."""
    if not failure.faulty:
        return False
    groups = [group for group in connected_edge_groups(selected)
              if any(edge.IsSame(item) for edge in group for item in failure.faulty)]
    if not groups:
        return False
    try:
        if kind == "FILLET":
            return fillet_shape(body, [(edge, distance) for edge in groups[0]], groups[0]) is None
        return chamfer_shape(body, groups[0], distance) is None
    except Exception:   # noqa: BLE001 - OCCT failed inside the builder: the size does not fit
        return True


ISOLATED_MARGINS = (0.1, 0.5)
ISOLATED_MAX_EDGES = 12


def isolated_blend(kind, body, selected, distance):
    """When the whole body will not take a blend, try it on just the part of the body the blend can reach.

    OCCT can fail an edge because of faces far from it: a fillet whose end rolls onto a face that also
    carries a field of blended cutouts fails on the whole body at a size it builds once those are cut away.
    The body is cut by axis planes just beyond the blend's reach (a tight margin first, then a wider one),
    only the piece holding the edges is blended, and the pieces are sewn and merged back. A blend that would
    cross a cut does not sew, so a wrong result is never returned. (shape, generated faces) or None."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.TopAbs import TopAbs_SOLID

    if len(unique_shapes(body, TopAbs_SOLID)) != 1 or len(selected) > ISOLATED_MAX_EDGES:
        return None   # many edges reach most of the body anyway; zones (split_blend) handle those
    box = Bnd_Box()
    BRepBndLib.Add_s(body, box, False)
    body_low, body_high = box.CornerMin().Coord(), box.CornerMax().Coord()
    gap = 1e-3 * max(1.0, math.sqrt(box.SquareExtent()))
    tried = set()
    for factor in ISOLATED_MARGINS:
        low, high = edge_bounds(selected, distance * (1 + factor) + gap)
        cuts = []
        for axis in range(3):
            if low[axis] > body_low[axis] + gap:
                cuts.append((axis, low[axis]))
            if high[axis] < body_high[axis] - gap:
                cuts.append((axis, high[axis]))
        if not cuts or tuple(cuts) in tried:
            continue
        tried.add(tuple(cuts))
        try:
            result = blend_in_pieces(kind, body, selected, distance, cuts, local=True)
        except Exception:   # noqa: BLE001 - any trouble splitting or merging: this margin does not work
            result = None
        if result is not None:
            return result
    return None


def zoned_blend(kind, body, selected, distance):
    """Round many separate contours zone by zone in parallel. Returns (shape, generated faces), None to
    use the ordinary single builder, or raises ZoneFailure when a zone cannot be built at this size."""
    try:
        return split_blend(kind, body, selected, distance)
    except ZoneFailure:
        raise
    except Exception:   # noqa: BLE001 - any trouble in splitting or merging: build in one piece
        return None


def same_bspline(first, second):
    """Exact copies of one B-spline surface (a B-rep read back in another process)."""
    from OCP.Geom import Geom_BSplineSurface

    if not (isinstance(first, Geom_BSplineSurface) and isinstance(second, Geom_BSplineSurface)):
        return False
    if (first.NbUPoles(), first.NbVPoles(), first.UDegree(), first.VDegree(), first.NbUKnots(), first.NbVKnots()) != (
            second.NbUPoles(), second.NbVPoles(), second.UDegree(), second.VDegree(), second.NbUKnots(), second.NbVKnots()):
        return False
    corners = [(1, 1), (first.NbUPoles(), first.NbVPoles()), (1, first.NbVPoles()), (first.NbUPoles(), 1)]
    return all(first.Pole(u, v).Distance(second.Pole(u, v)) <= 1e-9 for u, v in corners) and all(
        math.isclose(first.UKnot(i), second.UKnot(i), abs_tol=1e-12) for i in range(1, first.NbUKnots() + 1))


def restore_surface(face, originals):
    """Give a zone's face back the original surface object it was split from. UnifySameDomain joins
    two B-spline faces only when they share one surface object, not when they hold equal copies."""
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.Geom import Geom_BSplineSurface
    from OCP.TopLoc import TopLoc_Location

    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FORWARD, TopAbs_REVERSED

    location = TopLoc_Location()
    surface = BRep_Tool.Surface_s(face, location)
    if not isinstance(surface, Geom_BSplineSurface):
        return
    original = next((item for item in originals if same_bspline(surface, item)), None)
    if original is None:
        return
    # Edges keep their 2D curves per (surface, location): read them on the copy, store them on the original.
    builder = BRep_Builder()
    forward = shape_cast("Face")(face.Oriented(TopAbs_FORWARD))
    curves = []
    for item in unique_shapes(forward, TopAbs_EDGE):
        edge = shape_cast("Edge")(item)
        first, last = BRep_Tool.Range_s(edge, forward)
        if BRep_Tool.IsClosed_s(edge, forward):
            one = BRep_Tool.CurveOnSurface_s(shape_cast("Edge")(edge.Oriented(TopAbs_FORWARD)), forward, first, last)
            two = BRep_Tool.CurveOnSurface_s(shape_cast("Edge")(edge.Oriented(TopAbs_REVERSED)), forward, first, last)
            curves.append((edge, (one, two), first, last))
        else:
            curves.append((edge, (BRep_Tool.CurveOnSurface_s(edge, forward, first, last),), first, last))
    builder.UpdateFace(forward, original, location, BRep_Tool.Tolerance_s(face))
    for edge, pcurves, first, last in curves:
        tolerance = BRep_Tool.Tolerance_s(edge)
        if len(pcurves) == 2:
            builder.UpdateEdge(shape_cast("Edge")(edge.Oriented(TopAbs_FORWARD)), pcurves[0], pcurves[1], forward, tolerance)
        else:
            builder.UpdateEdge(edge, pcurves[0], forward, tolerance)
        builder.Range(edge, forward, first, last)


def split_blend(kind, body, selected, distance):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Splitter
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_Sewing
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID, TopAbs_VERTEX
    from OCP.TopoDS import TopoDS_Compound
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Plane
    from OCP.gp import gp_Dir, gp_Pln, gp_Pnt

    workers = zone_workers()
    if workers < 2 or len(selected) < ZONE_MIN_EDGES or len(unique_shapes(body, TopAbs_SOLID)) != 1:
        return None
    groups = connected_edge_groups(selected)
    if len(groups) < ZONE_MIN_CONTOURS:
        return None
    clusters = zone_clusters(groups, ZONE_MARGIN * distance + 1e-3)
    found = zone_cuts(clusters, workers) if len(clusters) >= 2 else None
    if found is None:
        return None
    return blend_in_pieces(kind, body, selected, distance, found)


def blend_in_pieces(kind, body, selected, distance, cuts, local=False):
    """Cut the body by axis planes (axis, position), blend the edges piece by piece, sew and merge back.
    `local`: only the piece holding the edges is blended, here; the others go back unchanged."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Splitter
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_Sewing
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_SHELL, TopAbs_SOLID, TopAbs_VERTEX, TopAbs_FACE
    from OCP.TopoDS import TopoDS_Compound
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Plane
    from OCP.gp import gp_Dir, gp_Pln, gp_Pnt

    axes = sorted({axis for axis, _ in cuts})

    box = Bnd_Box()
    BRepBndLib.Add_s(body, box, False)
    low = box.CornerMin(); high = box.CornerMax()
    size = 2 * math.sqrt(box.SquareExtent()) + 1
    center = [(low.X() + high.X()) / 2, (low.Y() + high.Y()) / 2, (low.Z() + high.Z()) / 2]
    splitter = BRepAlgoAPI_Splitter()
    arguments, tools = collection_type("shape_list")(), collection_type("shape_list")()
    arguments.Append(body)
    for axis, position in cuts:
        origin = list(center)
        origin[axis] = position
        normal = [0.0, 0.0, 0.0]
        normal[axis] = 1.0
        plane = gp_Pln(gp_Pnt(*origin), gp_Dir(*normal))
        tools.Append(BRepBuilderAPI_MakeFace(plane, -size, size, -size, size).Face())
    splitter.SetArguments(arguments)
    splitter.SetTools(tools)
    splitter.Build()
    if not splitter.IsDone():
        return None
    split = splitter.Shape()

    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.TopAbs import TopAbs_ShapeEnum

    def on_plane(points, tolerance):
        return any(all(abs(point[axis] - position) <= tolerance for point in points) for axis, position in cuts)

    def on_cut(shape, tolerance):
        # Points, not a tight box: AddOptimal on every face and edge of a heavy body took 0.6 s.
        kind = shape.ShapeType()
        if kind == TopAbs_ShapeEnum.TopAbs_VERTEX:
            return on_plane([BRep_Tool.Pnt_s(shape_cast("Vertex")(shape)).Coord()], tolerance)
        if kind == TopAbs_ShapeEnum.TopAbs_EDGE:
            edge = shape_cast("Edge")(shape)
            if BRep_Tool.Degenerated_s(edge):
                return on_plane([BRep_Tool.Pnt_s(shape_cast("Vertex")(vertex)).Coord()
                                 for vertex in unique_shapes(edge, TopAbs_VERTEX)], tolerance)
            curve = BRepAdaptor_Curve(edge)
            first, last = curve.FirstParameter(), curve.LastParameter()
            return on_plane([curve.Value(first + (last - first) * t).Coord() for t in (0.0, 0.31, 0.5, 0.73, 1.0)],
                            tolerance)
        surface = BRepAdaptor_Surface(shape_cast("Face")(shape), False)
        if surface.GetType() != GeomAbs_Plane:
            return False
        plane = surface.Plane()
        normal, origin = plane.Axis().Direction().Coord(), plane.Location().Coord()
        return any(abs(abs(normal[axis]) - 1) <= 1e-9 and abs(origin[axis] - position) <= tolerance
                   for axis, position in cuts)

    # One compound per slab between two planes; a slab may hold several solids.
    slabs = {}
    gap = 1e-6 * max(1.0, size)
    for solid in unique_shapes(split, TopAbs_SOLID):
        # A vertex off every plane lies inside the slab; else the middle of a tight box does (a volume
        # integral costs 0.2 s here, a tight box of a heavy slab 0.15 s).
        middle = next((point for vertex in unique_shapes(solid, TopAbs_VERTEX)
                       for point in [BRep_Tool.Pnt_s(shape_cast("Vertex")(vertex)).Coord()]
                       if all(abs(point[axis] - position) > gap for axis, position in cuts)), None)
        if middle is None:
            box = Bnd_Box()
            BRepBndLib.AddOptimal_s(solid, box, False, False)
            low, high = box.CornerMin(), box.CornerMax()
            middle = ((low.X() + high.X()) / 2, (low.Y() + high.Y()) / 2, (low.Z() + high.Z()) / 2)
        key = tuple(sum(middle[axis] > position for a, position in cuts if a == axis) for axis in axes)
        slabs.setdefault(key, []).append(solid)
    builder = BRep_Builder()
    # The splitter may rebuild untouched edges; follow its history to their copies in the pieces.
    moved = []
    for edge in selected:
        images = splitter.Modified(edge)
        if splitter.IsDeleted(edge) or images.Size() > 1:
            return None   # a plane crosses a rounded edge
        moved.append(images.First() if images.Size() else edge)
    jobs, owners = [], []
    for solids in slabs.values():
        compound = TopoDS_Compound()
        builder.MakeCompound(compound)
        for solid in solids:
            builder.Add(compound, solid)
        index = shape_index(compound, TopAbs_EDGE)
        numbers = [number for edge in moved if (number := index.FindIndex(edge))]
        owners.append(index)
        jobs.append((kind, raw_shape(compound), numbers, distance))
    if sum(len(job[2]) for job in jobs) != len(selected) or (not local and any(not job[2] for job in jobs)):
        return None   # an edge was cut by a plane or a slab got no edges: not worth it

    if local:
        outcomes = [zone_job(job) if job[2] else {"brep": job[1], "generated": [], "faces": None} for job in jobs]
        for outcome in outcomes:
            if outcome.get("faces", 0) is None:
                outcome["faces"] = len(list(shape_faces(shape_from_raw(outcome["brep"]))))
        if any("brep" not in outcome for outcome in outcomes):
            return None
    else:
        try:
            outcomes = list(zone_pool().map(zone_job, jobs, timeout=25))
        except Exception:   # noqa: BLE001 - a helper crashed or hung: drop the pool, build in one piece
            drop_zone_pool()
            return None
        keep_zone_pool()
    if any("error" in outcome for outcome in outcomes):
        return None
    failed = [edge for outcome, index in zip(outcomes, owners) for number in outcome.get("faulty", ())
              if number for edge in [index.FindKey(number)]]
    if any("brep" not in outcome for outcome in outcomes):
        raise ZoneFailure(failed)

    tolerance = 1e-4 * max(1.0, size)
    originals = [BRep_Tool.Surface_s(face) for face in shape_faces(body)]
    sewing = BRepBuilderAPI_Sewing(max(1e-6, 1e-7 * size))
    pieces, generated, added = [], [], 0
    for outcome in outcomes:
        piece = shape_from_raw(outcome["brep"])
        faces = list(shape_faces(piece))
        added += len(faces) - outcome["faces"]
        pieces.append(faces)
        for face in faces:
            if BRepAdaptor_Surface(face).GetType() == GeomAbs_Plane and on_cut(face, tolerance):
                continue   # a cut face: inside the body once the zones are joined
            if any(on_cut(edge, tolerance) for edge in unique_shapes(face, TopAbs_EDGE)):
                restore_surface(face, originals)
            sewing.Add(face)
        generated.extend(faces[number - 1] for number in outcome["generated"])
    sewing.Perform()
    sewn = sewing.SewedShape()
    if sewing.NbFreeEdges() or len(unique_shapes(sewn, TopAbs_SHELL)) != 1:
        return None
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid
    from OCP.ShapeFix import ShapeFix_Solid

    shell = shape_cast("Shell")(unique_shapes(sewn, TopAbs_SHELL)[0])
    solid = ShapeFix_Solid().SolidFromShell(shell)
    unify = ShapeUpgrade_UnifySameDomain(solid, True, True, False)
    keep = collection_type("shape_map")()
    for kind_ in (TopAbs_EDGE, TopAbs_VERTEX):
        for item in unique_shapes(solid, kind_):
            if not on_cut(item, tolerance):
                keep.Add(item)
    unify.KeepShapes(keep)
    unify.Build()
    result = unify.Shape()
    faces = list(shape_faces(result))
    if len(faces) != len(list(shape_faces(body))) + added or not is_valid(result):
        return None
    index = shape_index(result, TopAbs_FACE)
    history = unify.History()
    numbers = []
    for face in generated:
        sewn_face = sewing.Modified(face)
        final = history.Modified(sewn_face)
        target = final.First() if final.Size() else sewn_face
        if (number := index.FindIndex(target)) == 0:
            return None
        numbers.append(number)
    return result, sorted(numbers)


def failing_contour(kind, body, selected, distance):
    """A contour of many that does not build alone at this size, or None. A blend on 120 cutout edges whose
    zones merge (a large radius) took 8.6 s to fail on the whole body; one contour fails in a few ms, and a
    size too large for one copy is too large for the set (the same assumption as Clamp Size's search)."""
    if len(selected) < ZONE_MIN_EDGES:
        return None
    groups = connected_edge_groups(selected)
    if len(groups) < ZONE_MIN_CONTOURS:
        return None
    sample = groups[0]
    try:
        if kind == "FILLET":
            built = fillet_shape(body, [(edge, distance) for edge in sample], sample)
        else:
            built = chamfer_shape(body, sample, distance)
    except Exception as error:   # noqa: BLE001 - OCCT exceptions are not RuntimeError subclasses
        if not occt_error(error) and not isinstance(error, RuntimeError):
            raise
        built = None
    return sample if built is None else None


def connected_edge_groups(edges):
    """Split edges into groups that share vertices (one group per separate contour)."""
    from OCP.TopAbs import TopAbs_VERTEX

    vertices = collection_type("shape_index")()
    ends = []
    for edge in edges:
        ends.append({vertices.Add(vertex) for vertex in unique_shapes(edge, TopAbs_VERTEX)})
    parent = list(range(len(edges)))

    def root(item):
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    owner = {}
    for number, points in enumerate(ends):
        for point in points:
            if point in owner:
                parent[root(number)] = root(owner[point])
            else:
                owner[point] = number
    groups = {}
    for number, edge in enumerate(edges):
        groups.setdefault(root(number), []).append(edge)
    return list(groups.values())


def failing_groups(groups, faulty):
    return [group for group in groups if any(edge.IsSame(item) for edge in group for item in faulty)]


def initial_trial_size(distance, body):
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    size = max(0.001, distance / 2)
    bounds = Bnd_Box()
    BRepBndLib.Add_s(body, bounds, False)
    if not bounds.IsVoid() and not bounds.IsOpen():
        size = min(size, max(0.001, math.sqrt(bounds.SquareExtent())))
    return size


def smallest_trial_size(distance, body):
    """The smallest size Clamp Size tries: a 200 times smaller blend is not a clamped version of the asked one,
    and OCCT can hang on tiny radii (a 0.02 mm fillet on a hole rim of a 9 m test body never returned, so
    every Clamp Size request waited for its helper's 25 s timeout)."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    floor = max(0.001, distance / 200)
    bounds = Bnd_Box()
    BRepBndLib.Add_s(body, bounds, False)
    if not bounds.IsVoid() and not bounds.IsOpen():
        floor = max(floor, 1e-5 * math.sqrt(bounds.SquareExtent()))
    return min(floor, distance)


def largest_size(fits, low, high, body, deadline):
    """The largest size below `high` for which fits(size) holds (within 0.5 %), or None."""
    if low is None:
        floor = smallest_trial_size(high, body)
        size = initial_trial_size(high, body)
        for _ in range(14):
            if size >= high or size < floor:
                return None
            if fits(size):
                low = size
                break
            high = size
            size = max(0.001, size / 2)
            if size == high or time.monotonic() >= deadline:
                return None
        else:
            return None
    for _ in range(12):
        if high - low <= max(0.001, low * 0.005) or time.monotonic() >= deadline:
            break
        size = math.sqrt(low * high) if high > 4 * low else (low + high) / 2
        if fits(size):
            low = size
        else:
            high = size
    return low


def search_size(build, distance, seed, body):
    """Clamp by rebuilding the whole feature: halve until it builds, then bisect towards the limit."""
    high = distance
    best = None
    deadline = time.monotonic() + 4.0
    size = seed if seed is not None else initial_trial_size(distance, body)
    floor = smallest_trial_size(distance, body)
    for _ in range(10):
        if size >= high or size < floor:
            break
        try:
            best = build(size)
        except EdgeSizeError:
            high = size
            size = max(0.001, size / 2)
        else:
            break
        if time.monotonic() >= deadline:
            break
    if best is None:
        return None
    # Open CASCADE's limit is not always one clean edge: some radii fail inside bands that larger radii clear
    # (a sphere fused to a cylinder rounds up to 430 and again from 460 to 630 mm, not at 435-455). Look above
    # the first failing size, from the top down, before bisecting towards a limit.
    above = distance
    for fraction in (0.85, 0.7, 0.55, 0.4, 0.25, 0.1):
        size = high + (distance - high) * fraction
        if time.monotonic() >= deadline:
            break
        try:
            best = build(size, isolate=False)
        except EdgeSizeError:
            above = size
            continue
        high = above
        break
    best, _ = bisect_size(build, best, high, deadline)
    return best


def bisect_size(build, best, high, deadline):
    """Bisect between the size `best` was built at and the failing `high`: (largest result, failing size)."""
    for _ in range(8):
        low = best[2]["applied_distance"]
        if high - low <= max(0.001, low * 0.005) or time.monotonic() >= deadline:
            break
        size = math.sqrt(low * high) if high > 4 * low else (low + high) / 2
        try:
            best = build(size)
        except EdgeSizeError:
            high = size
    return best, high


# Smallest size at which a Fillet/Chamfer without Clamp Size failed, per body, edges and profile (warm worker).
# Dragging past the limit asks for ever larger sizes; each used to fail again inside OCCT (0.2-0.7 s a step
# on 20 hole rims, longer on heavy bodies). A larger size is answered at once with the same error.
# Only sizes a little above it: Open CASCADE also fails in bands (a 640-1800 mm round on a ball fused to a
# cylinder failed where 2000 mm built), so a much larger size is tried again.
_failed_sizes = {}
FAILED_SIZE_REACH = 1.25
# With Clamp Size: the result clamped to the limit, per body, edges and profile. Every size above the limit
# used to search it again (2.7 s on 20 rims of a curved face, far longer on a large test body), also on the way
# back down towards it. A size above the limit now gets that result at once.
_clamped_results = {}


def failed_size_key(request):
    import hashlib

    if not _worker_mode:
        return None
    shape = {key: request.get(key) for key in ("action", "edge", "edges", "profile", "tension", "end_radius",
                                               "union", "simplify_cut", "trim_intersections", "isolate",
                                               "clamp_size", "overdrive")}
    digest = hashlib.blake2b(request["brep"].encode("utf-8"), digest_size=16)
    digest.update(json.dumps(shape, sort_keys=True).encode("utf-8"))
    return digest.digest()


def modify_edge(request, metadata=None):
    key = failed_size_key(request)
    distance = request["distance"]
    if key is not None and request.get("clamp_size"):
        clamped = _clamped_results.get(key)
        if clamped is not None and distance > clamped[0]:
            shape, faces, outcome = clamped[1]
            if metadata is not None:
                metadata.update(outcome)
            return shape, faces
        outcome = {}
        shape, faces = edge_feature(request, outcome)
        if metadata is not None:
            metadata.update(outcome)
        if outcome.get("clamped") and outcome.get("applied_distance") is not None:
            if len(_clamped_results) > 16:
                _clamped_results.clear()
            _clamped_results[key] = outcome["applied_distance"], (shape, faces, dict(outcome))
        return shape, faces
    known = _failed_sizes.get(key) if key is not None else None
    if known is not None and known[0] <= distance <= known[0] * FAILED_SIZE_REACH:
        raise EdgeSizeError(known[1].replace(f"{known[0]:.3f} mm", f"{distance:.3f} mm"))
    try:
        return edge_feature(request, metadata)
    except EdgeSizeError as error:
        if key is not None and (known is None or distance < known[0] or distance > known[0] * FAILED_SIZE_REACH):
            if len(_failed_sizes) > 256:
                _failed_sizes.clear()
            _failed_sizes[key] = distance, str(error)
        raise


def edge_feature(request, metadata=None):
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer

    body = read_shape(request["brep"])
    edge_number, distance = request["edge"], request["distance"]
    numbers = list(dict.fromkeys(request.get("edges") or [edge_number]))
    fillet = request["action"] == "FILLET"
    name = "fillet" if fillet else "chamfer"
    edges = unique_shapes(body, TopAbs_EDGE)
    if any(not 1 <= index <= len(edges) for index in numbers) or not math.isfinite(distance) or distance <= 0:
        raise ValueError(f"Select existing CAD edges and a positive {name} size.")
    regular = regular_body(request["brep"], body)
    if regular is not body:
        body = regular
        edges = unique_shapes(body, TopAbs_EDGE)
    selected = sharp_edges(body, [shape_cast("Edge")(edges[index - 1]) for index in numbers], name)
    if not TopExp_Explorer(body, TopAbs_SOLID).More():
        adjacent = edge_adjacency(body)
        if any(not adjacent.Contains(edge) or adjacent.FindFromKey(edge).Extent() != 2 for edge in selected):
            raise ValueError("Select sheet edges shared by two faces.")
        if fillet and request.get("profile", "ROUND") not in {"ROUND", "VARIABLE"}:
            raise ValueError("Use a Round or Variable fillet on an open sheet.")
    if not request.get("clamp_size"):
        return build_edge_feature(request, body, selected, metadata)

    if request.get("profile") == "VARIABLE":
        end_radius = request.get("end_radius", 0)
        if not math.isfinite(end_radius) or end_radius <= 0:
            raise ValueError("Enter a positive end radius.")

    # The isolated retry (isolated_blend) splits the body on every failing size: above a size where it failed
    # it fails too, and after a few failures and no success it is not the way for this edge (an edge that
    # rounds at no size spent 2.5 s on splits before the search gave up).
    isolation = {"failed_at": math.inf, "failures": 0, "worked": False}

    def build(size, edges=selected, faulty=None, isolate=True):
        trial = {**request, "distance": size}
        if edges is not selected or not isolate:
            # One contour standing in for a whole array: the isolated retry (isolated_blend) would cost a
            # body split on every failing size and never helps a contour that fails like all its copies.
            trial["isolate"] = False
        elif size >= isolation["failed_at"] or (isolation["failures"] >= 3 and not isolation["worked"]):
            trial["isolate"] = False
        isolating = trial.get("isolate", True) and len(edges) <= ISOLATED_MAX_EDGES
        if request.get("profile") == "VARIABLE":
            trial["end_radius"] = max(0.001, end_radius * (size / distance))
        outcome = {}
        try:
            shape, faces = build_edge_feature(trial, body, edges, outcome, faulty=faulty)
        except EdgeSizeError:
            if isolating:
                isolation["failed_at"] = min(isolation["failed_at"], size)
                isolation["failures"] += 1
            raise
        if outcome.pop("isolated", False):
            isolation["worked"] = True
        if not is_valid(shape):
            raise EdgeSizeError(f"Open CASCADE reported invalid {name} geometry.")
        outcome["applied_distance"] = size
        if trial.get("profile") == "VARIABLE":
            outcome["applied_end_radius"] = trial["end_radius"]
        return shape, faces, outcome

    # Many separate contours (a fillet around every cutout of an array): a size that fails usually
    # fails on every copy, and one contour builds in a fraction of the whole feature. Look for the
    # size limit on the contours that failed, then confirm it once on all edges.
    groups = []
    if (not fillet or request.get("profile", "ROUND") == "ROUND") and len(selected) > 1:
        groups = connected_edge_groups(selected)
        if len(groups) < 2:
            groups = []

    def fits(size, edges):
        try:
            build(size, edges)
        except EdgeSizeError:
            return False
        return True

    seed = request.get("clamp_seed", 0.0)
    known_good = seed if 0.001 <= seed < distance else None
    weak = []
    faulty = []
    # With helper processes, sizes are tried several at a time: the asked size together with the first
    # ladder of smaller ones, then evenly across the bracket.
    probe = parallel_prober(request, body) if groups else None
    known = ()
    try:
        if probe is not None:
            floor = smallest_trial_size(distance, body)
            first = [distance] + [size for size in sorted({max(0.001, initial_trial_size(distance, body) / 2 ** k)
                                                             for k in range(zone_workers() - 1)})
                                  if floor <= size < distance]
            try:
                known = tuple(zip(first, probe(first, groups[0])))
            except ZoneFailure:
                probe, known = None, ()
            if known and not known[0][1]:
                weak = [groups[0]]
                raise EdgeSizeError(f"Cannot {name} the selected edges at {distance:.3f} mm.")
        if probe is None and groups and not fits(distance, groups[0]):
            weak = [groups[0]]
            raise EdgeSizeError(f"Cannot {name} the selected edges at {distance:.3f} mm.")
        shape, faces, outcome = build(distance, faulty=faulty)
    except EdgeSizeError as original:
        best = None
        if groups:
            # One failing contour stands for the rest; another joins only if the full build still fails.
            weak = weak or failing_groups(groups, faulty)[:1]
            high = distance
            deadline = time.monotonic() + 8.0
            for _ in range(4):
                if not weak or time.monotonic() >= deadline:
                    break
                sample = [edge for group in weak for edge in group]
                size = None
                if probe is not None:
                    try:
                        size = parallel_largest_size(probe, sample, known_good, high, body, deadline,
                                                     known if weak == [groups[0]] else ())
                    except ZoneFailure:
                        probe = None
                if probe is None:
                    size = largest_size(lambda trial: fits(trial, sample), known_good, high, body, deadline)
                if size is None:
                    break
                faulty = []
                try:
                    best = build(size, faulty=faulty)
                    break
                except EdgeSizeError:
                    high = size
                    weak += [group for group in failing_groups(groups, faulty) if group not in weak][:1]
        if best is None:
            best = search_size(build, distance, known_good, body)
        if best is None:
            raise original
        shape, faces, outcome = best
        outcome["clamped"] = True
    if metadata is not None:
        metadata.update(outcome)
    return shape, faces


def occt_error(error):
    """True for an exception raised inside Open CASCADE (OCP binds them as plain Exception subclasses,
    not RuntimeError, so `except RuntimeError` misses e.g. Standard_NoSuchObject from TopOpeBRepDS)."""
    return type(error).__module__.startswith("OCP")


def cap_faces(body, edges):
    """Flat faces where the open ends of a chain of `edges` stop, other than the edges' own faces: the cut-off
    end of a cylinder whose junction with a ball runs into it."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Plane
    from OCP.TopAbs import TopAbs_FACE, TopAbs_VERTEX
    from OCP.TopExp import TopExp

    adjacency = edge_adjacency(body)
    own = [face for edge in edges for face in adjacency.FindFromKey(edge)]
    ends = collection_type("shape_index")()
    uses = []
    for edge in edges:
        for vertex in unique_shapes(edge, TopAbs_VERTEX):
            position = ends.Add(vertex)
            if position > len(uses):
                uses.append(0)
            uses[position - 1] += 1
    around = collection_type("shape_adjacency")()
    TopExp.MapShapesAndUniqueAncestors_s(body, TopAbs_VERTEX, TopAbs_FACE, around, False)
    caps = []
    for position, count in enumerate(uses, 1):
        vertex = ends.FindKey(position)
        if count != 1 or not around.Contains(vertex):
            continue
        for face in around.FindFromKey(vertex):
            face = shape_cast("Face")(face)
            if (BRepAdaptor_Surface(face).GetType() == GeomAbs_Plane and not any(face.IsSame(item) for item in own)
                    and not any(face.IsSame(item) for item in caps)):
                caps.append(face)
    return caps


def reseamed(shape, phase):
    """A full cylinder or ball turned about its own axis: the same solid with its seam somewhere else. None for
    other shapes, which turning would move. (A turned ball must not be merged with pieces of the unturned one:
    that leaves a face with two seams that meshes as long fans; see `turned_union`.)"""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_Sphere
    from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf

    surfaces = [BRepAdaptor_Surface(face) for face in shape_faces(shape)]
    kinds = [surface.GetType() for surface in surfaces]
    if isinstance(phase, tuple) and phase[0] == "aim":
        return aimed_seam(shape, surfaces, kinds, gp_Pnt(*phase[1]), phase[2] and gp_Dir(*phase[2]))
    tilt = 0.0
    if isinstance(phase, tuple):
        phase, tilt = phase
    if kinds == [GeomAbs_Sphere]:
        frame = surfaces[0].Sphere().Position()
        axis = frame.Axis()
        if tilt:
            # Tipping a ball over moves its poles, where every meridian (the seam among them) meets.
            turn = gp_Trsf()
            turn.SetRotation(gp_Ax1(frame.Location(), frame.XDirection()), tilt)
            shape = BRepBuilderAPI_Transform(shape, turn, True).Shape()
            axis = axis.Transformed(turn)
    elif kinds.count(GeomAbs_Cylinder) == 1 and kinds.count(GeomAbs_Plane) == len(kinds) - 1 <= 2:
        axis = surfaces[kinds.index(GeomAbs_Cylinder)].Cylinder().Axis()
    else:
        return None
    turn = gp_Trsf()
    turn.SetRotation(axis, phase)
    return BRepBuilderAPI_Transform(shape, turn, True).Shape()


SEAM_SNAP = math.radians(3)   # aimed seams this close to a quarter turn of the shape's own frame take it


def aimed_seam(shape, surfaces, kinds, target, plane=None):
    """`shape` (a full ball or cylinder) turned so that its seam lies on the side away from `target` (the
    middle of the junction being rounded), and a ball's poles a quarter turn from it: the round then crosses
    neither. None for other shapes."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_Sphere
    from OCP.gp import gp_Ax3, gp_Dir, gp_Trsf, gp_Vec

    turn = gp_Trsf()
    if kinds == [GeomAbs_Sphere]:
        frame = surfaces[0].Sphere().Position()
        toward = gp_Vec(frame.Location(), target)
        if toward.Magnitude() < 1e-9:
            return None
        toward.Normalize()
        # The seam (a half circle from pole to pole) in the plane through the centre parallel to the flat end
        # the round is cut back at, on the far side: it then crosses neither the round nor that cut (where the
        # ball's pieces from both sides of the end must join into one face).
        across = gp_Vec(plane) if plane is not None else gp_Vec(frame.Direction())
        away = toward.Subtracted(across.Multiplied(toward.Dot(across)))
        if away.Magnitude() < 1e-6:
            return None
        # Snapped onto the ball's own axes when nearly along one: a frame a hair off them made the Fuse with
        # the cylinder take ten times as long (0.4 s instead of 0.03 s).
        for axis in (frame.XDirection(), frame.YDirection(), frame.Direction()):
            for sign in (1.0, -1.0):
                if away.Angle(gp_Vec(axis).Multiplied(sign)) < SEAM_SNAP:
                    away = gp_Vec(axis).Multiplied(sign)
        pole = across.Crossed(away)
        turn.SetDisplacement(frame, gp_Ax3(frame.Location(), gp_Dir(pole), gp_Dir(away.Reversed())))
    elif kinds.count(GeomAbs_Cylinder) == 1 and kinds.count(GeomAbs_Plane) == len(kinds) - 1 <= 2:
        cylinder = surfaces[kinds.index(GeomAbs_Cylinder)].Cylinder()
        axis = gp_Vec(cylinder.Axis().Direction())
        toward = gp_Vec(cylinder.Location(), target)
        toward = toward.Subtracted(axis.Multiplied(toward.Dot(axis)))
        if toward.Magnitude() < 1e-9:
            return None
        angle = gp_Vec(cylinder.Position().XDirection()).AngleWithRef(toward.Reversed(), axis)
        quarter = round(angle / (math.pi / 2)) * math.pi / 2
        # A seam only has to be on the far side: steps of 15 degrees keep the turned cylinder the same while a
        # drag moves the junction a little (its extension is then reused, see extended_operands).
        angle = quarter if abs(angle - quarter) < SEAM_SNAP else round(angle / (math.pi / 12)) * math.pi / 12
        turn.SetRotation(cylinder.Axis(), angle)
    else:
        return None
    return BRepBuilderAPI_Transform(shape, turn, True).Shape()


def centred_ball(shape, point, normal):
    """Whether `shape` is a full ball whose centre lies on the plane through `point` square to `normal` (a gp_Vec)."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Sphere
    from OCP.gp import gp_Vec

    faces = list(shape_faces(shape))
    if len(faces) != 1:
        return False
    surface = BRepAdaptor_Surface(faces[0])
    if surface.GetType() != GeomAbs_Sphere:
        return False
    sphere = surface.Sphere()
    return abs(gp_Vec(point, sphere.Location()).Dot(normal.Normalized())) < 0.01 * sphere.Radius()


def outward_plane(face):
    """(point, outward unit gp_Vec) of a flat face of a solid."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.gp import gp_Vec

    plane = BRepAdaptor_Surface(face).Plane()
    normal = gp_Vec(plane.Axis().Direction())
    if face.Orientation() == TopAbs_REVERSED:
        normal.Reverse()
    return plane.Location(), normal


def unified(shape):
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain

    unify = ShapeUpgrade_UnifySameDomain(shape, True, True, False)
    unify.Build()
    return reseated_periodic_faces(unify.Shape()) if is_valid(unify.Shape()) else shape


def reseated_periodic_faces(shape):
    """Merging pieces of a ball turned to move its seam (see `reseamed`) with pieces of the unturned ball
    leaves one face whose seam is made of meridians of both: its parameters run past a full turn, the
    viewport mesher fans long triangles across it and its area (so the body's volume) comes out wrong.
    Such a face is built again from its real boundary on its own surface, with one seam of its own."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
    from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
    from OCP.ShapeFix import ShapeFix_Face
    from OCP.TopoDS import TopoDS

    for face in shape_faces(shape):
        surface = BRep_Tool.Surface_s(face)
        if not surface.IsUPeriodic():
            continue
        u0, u1, _, _ = BRepTools.UVBounds_s(face)
        if u1 - u0 <= surface.UPeriod() + 1e-6:
            continue
        wire = BRepBuilderAPI_MakeWire()
        explorer = BRepTools_WireExplorer(BRepTools.OuterWire_s(face), face)
        while explorer.More():
            edge = explorer.Current()
            if not BRep_Tool.IsClosed_s(edge, face) and not BRep_Tool.Degenerated_s(edge):
                wire.Add(edge)
            explorer.Next()
        if not wire.IsDone():
            continue
        # Either side of the loop could be the face: the true one closes the body again.
        options = []
        for loop in (wire.Wire(), TopoDS.Wire(wire.Wire().Reversed())):
            # A surface copy of its own: pcurves added for it do not replace the old face's on shared edges.
            maker = BRepBuilderAPI_MakeFace(surface.Copy(), loop, True)
            if maker.IsDone():
                fix = ShapeFix_Face(maker.Face())
                fix.Perform()
                options.append(fix.Face())
        inside = point_inside_face(face)
        for option in options:
            if inside is not None and not face_contains(option, inside):
                continue
            rebuilt = closed_with(shape, face, option)
            if rebuilt is not None:
                return rebuilt
    return shape


def point_inside_face(face):
    """A point of `face` just inside one of its plain boundary edges, where its pcurves are sound even when
    the face as a whole is not."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve2d
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.TopAbs import TopAbs_IN
    from OCP.gp import gp_Pnt2d, gp_Vec2d

    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    surface = BRep_Tool.Surface_s(face)
    explorer = TopExp_Explorer(face, TopAbs_EDGE)
    while explorer.More():
        edge = TopoDS.Edge(explorer.Current())
        explorer.Next()
        if BRep_Tool.IsClosed_s(edge, face) or BRep_Tool.Degenerated_s(edge):
            continue
        curve = BRepAdaptor_Curve2d(edge, face)
        middle, tangent = gp_Pnt2d(), gp_Vec2d()
        curve.D1((curve.FirstParameter() + curve.LastParameter()) / 2, middle, tangent)
        if tangent.Magnitude() < 1e-12:
            continue
        step = tangent.Normalized().Multiplied(1e-3)
        for normal in (gp_Vec2d(-step.Y(), step.X()), gp_Vec2d(step.Y(), -step.X())):
            uv = gp_Pnt2d(middle.X() + normal.X(), middle.Y() + normal.Y())
            if BRepClass_FaceClassifier(face, uv, 1e-7).State() == TopAbs_IN:
                return surface.Value(uv.X(), uv.Y())
    return None


def face_contains(face, point):
    from OCP.BRep import BRep_Tool
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.ShapeAnalysis import ShapeAnalysis_Surface
    from OCP.TopAbs import TopAbs_IN

    uv = ShapeAnalysis_Surface(BRep_Tool.Surface_s(face)).ValueOfUV(point, 1e-6)
    return BRepClass_FaceClassifier(face, uv, 1e-7).State() == TopAbs_IN


def closed_with(shape, old, new):
    """`shape` with face `old` swapped for `new`, sewn into one valid solid, or None."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing
    from OCP.ShapeFix import ShapeFix_Solid
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    sewing = BRepBuilderAPI_Sewing(1e-4 * max(1.0, math.sqrt(abs(face_area(new)))))
    for face in shape_faces(shape):
        sewing.Add(new if face.IsSame(old) else face)
    sewing.Perform()
    explorer = TopExp_Explorer(sewing.SewedShape(), TopAbs_SHELL)
    if not explorer.More():
        return None
    shell = TopoDS.Shell(explorer.Current())
    explorer.Next()
    if explorer.More():
        return None
    solid = ShapeFix_Solid().SolidFromShell(shell)
    return solid if is_valid(solid) and solid_volume(solid) > 0 else None


FIRST_PHASE = (math.pi, math.pi / 2)   # the turn fillet_through_caps tries first (see there)
_fused_turned = {}


def fused_turned(operands, phase):
    """The solids of the fused operands, each full cylinder or ball turned by `phase`; the last answer is kept,
    so a push that fuses its operands this way hands the round the same body without a second Fuse."""
    from OCP.TopAbs import TopAbs_SOLID

    key = tuple(hash(raw_shape(shape)) for shape in operands), phase
    if key not in _fused_turned:
        parts = [turned if (turned := reseamed(shape, phase)) is not None else shape for shape in operands]
        if len(parts) > 1:
            operation = boolean_operation("FUSE", parts[0], parts[1:])
            fused = unique_shapes(merge_flush_faces(operation.Shape(), operation, parts, operands_fuzz(parts))[0],
                                  TopAbs_SOLID)
        else:
            fused = unique_shapes(parts[0], TopAbs_SOLID)
        _fused_turned.clear()
        _fused_turned[key] = fused
    return _fused_turned[key]


def turned_union(operands, phase, body):
    """The fused operands, each full cylinder or ball turned by `phase`: `body` with its seams moved. `body`
    itself when the fused operands are not just that body (later steps changed it)."""
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID

    fused = fused_turned(operands, phase)
    if fused and fused[0] is body:
        return body   # body was made by this same call (push_through_operands)
    volumes = [solid_volume(shape) for shape in (fused[0], body)] if len(fused) == 1 else None
    if (volumes is None or abs(volumes[0] - volumes[1]) > 1e-6 * max(abs(volumes[1]), 1e-9)
            or len(unique_shapes(fused[0], TopAbs_FACE)) != len(unique_shapes(body, TopAbs_FACE))):
        # A turned ball merged with the unturned rest of `body` leaves a face with two seams: skip that way.
        balls = any(len(list(shape_faces(shape))) == 1 and reseamed(shape, phase) is not None for shape in operands)
        return None if balls else body
    return fused[0]


def extended_operands(operands, caps, reach, phase):
    """The fused operands, each turned by `phase` when that leaves it unchanged (to move a seam away from the
    junction) and run on through the flat ends in `caps`."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.GeomAbs import GeomAbs_Plane
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.gp import gp_Vec

    planes = [outward_plane(cap) for cap in caps]
    parts = []
    for shape in operands:
        # One operand run on through a cap, kept: a push changes the ball, not the cylinder it extends.
        turned = reseamed(shape, phase) if phase else shape
        part = shape if turned is None else turned
        # Keyed by the turned shape itself: an aimed seam snaps to the same quarter turn for every size of a drag.
        key = ("part", hash(raw_shape(part)), reach,
               tuple((round(point.X(), 6), round(point.Y(), 6), round(point.Z(), 6), round(normal.X(), 9),
                      round(normal.Y(), 9), round(normal.Z(), 9)) for point, normal in planes))
        if key in _caps_cache:
            if _caps_cache[key] is None:
                return None
            parts.append(_caps_cache[key])
            continue
        for point, normal in planes:
            ends = [face for face in shape_faces(part) if BRepAdaptor_Surface(face).GetType() == GeomAbs_Plane]
            for face in ends:
                location, outward = outward_plane(face)
                if outward.Angle(normal) < 1e-6 and abs(gp_Vec(point, location).Dot(normal)) < 1e-6 * reach:
                    grown = boolean_operation("FUSE", part, [BRepPrimAPI_MakePrism(face, normal.Multiplied(reach)).Shape()])
                    solids = unique_shapes(grown.Shape(), TopAbs_SOLID)
                    if len(solids) != 1:
                        caps_cache_put(key, None)
                        return None
                    part = unified(solids[0])
                    break
        caps_cache_put(key, part)
        parts.append(part)
    fused = unique_shapes(boolean_operation("FUSE", parts[0], parts[1:]).Shape(), TopAbs_SOLID)
    return unified(fused[0]) if len(fused) == 1 else None


_caps_cache = {}
CAPS_CACHE_SIZE = 24


def caps_cache_put(key, value):
    _caps_cache[key] = value
    while len(_caps_cache) > CAPS_CACHE_SIZE:
        del _caps_cache[next(iter(_caps_cache))]


def fillet_through_caps(body, sized, selected, operands=None, stage="all"):
    """A round too big for the flat end a junction runs into (a ball fused to the bottom of a cylinder, rounded
    up most of the cylinder): run the body on through that end, round the junction there, where it now goes on,
    and cut the extension off at the end's plane again. Beyond the plane the body stays as it was, so the ball
    keeps its lower half and the round is cut by the end face, like Plasticity builds it. With the fused
    `operands` (shapes) a full cylinder or ball is also turned to move its seam off the junction: Open CASCADE
    fails whole bands of radii where a round has to cross a seam. `stage` "body" tries the extended body alone,
    "turned" only the turned operands (each failed try can cost Open CASCADE seconds, so callers put a plain
    fillet between the two). None when it fails."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakePrism
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Vec

    try:
        caps = cap_faces(body, selected)
        if not caps or len(caps) > 2:
            return None
        box = Bnd_Box()
        BRepBndLib.Add_s(body, box)
        span = box.CornerMin().Distance(box.CornerMax())
        # Rounded up to a power of two, so the extended shapes of a drag's many sizes are built once (cached).
        # A push changes the body's size a little each step: the span rounded up too, so the cylinder's extension
        # is reused (any reach past the body works).
        reach = 2 ** math.ceil(math.log2(max(2 * span, 1.0))) \
            + 2 ** math.ceil(math.log2(max(2 * max(size for _, size in sized), 1.0)))
        # The caps depend on the picked edges, so they are part of the key: without them a second selection on the
        # same body took the first one's extended body and rounded only the edges the two had in common.
        body_faces = shape_index(body, TopAbs_FACE)
        body_key = (hash(raw_shape(body)), tuple(hash(raw_shape(item)) for item in operands or ()), reach,
                    tuple(body_faces.FindIndex(cap) for cap in caps))
        adjacency = edge_adjacency(body)
        pairs = [([shape_cast("Face")(face) for face in adjacency.FindFromKey(edge)], size) for edge, size in sized]
        if any(len(faces) != 2 for faces, _ in pairs):
            return None
        inner = _caps_cache.get((body_key, "inner"))
        for cap in caps if inner is None else ():
            point, normal = outward_plane(cap)
            # Centred on the body: a plane's own origin can lie far off it (Defeaturing, imports, sketches away
            # from the origin), and the half space then covered only a corner of the body.
            low, high = box.CornerMin(), box.CornerMax()
            center = gp_Pnt(*((a + b) / 2 for a, b in zip(low.Coord(), high.Coord())))
            point = center.Translated(normal.Multiplied(gp_Vec(center, point).Dot(normal)))
            frame = gp_Ax2(point, gp_Dir(normal.Reversed()))
            corner = point.Translated(gp_Vec(frame.XDirection()).Multiplied(-2 * reach)
                                      .Added(gp_Vec(frame.YDirection()).Multiplied(-2 * reach)))
            half = BRepPrimAPI_MakeBox(gp_Ax2(corner, frame.Direction(), frame.XDirection()),
                                       4 * reach, 4 * reach, 2 * reach).Shape()   # the body's side of the plane
            inner = half if inner is None else boolean_operation("COMMON", inner, [half]).Shape()
        caps_cache_put((body_key, "inner"), inner)

        def extended_body():
            prisms = [BRepPrimAPI_MakePrism(cap, outward_plane(cap)[1].Multiplied(reach)).Shape() for cap in caps]
            solids = unique_shapes(boolean_operation("FUSE", body, prisms).Shape(), TopAbs_SOLID)
            return unified(solids[0]) if len(solids) == 1 else None

        # The middle of the junction: seams are turned to the far side of it first.
        middle = [0.0, 0.0, 0.0]
        for edge in selected:
            curve = BRepAdaptor_Curve(edge)
            point = curve.Value((curve.FirstParameter() + curve.LastParameter()) / 2)
            middle = [total + value / len(selected) for total, value in zip(middle, point.Coord())]
        cap_point, normal = outward_plane(caps[0])
        aim = ("aim", tuple(round(value, 6) for value in middle),
               tuple(round(value, 9) for value in normal.Normalized().Coord()))
        # A ball centred on the cap's plane would get its aimed seam right in that plane: Open CASCADE then took
        # seconds over the extended operands and failed (on every step of a Push), while the tipped ball of
        # FIRST_PHASE gives the one-piece round at once.
        phases = (aim, FIRST_PHASE) if not any(centred_ball(shape, cap_point, normal)
                                               for shape in operands or ()) else (FIRST_PHASE,)
        candidates = [("body", lambda: (extended_body(), body))] if stage != "turned" else []
        if operands and stage != "body":
            # First a half turn with the ball tipped over: a ball's poles, where every meridian meets, and its
            # seam then sit away from the junction, so the round comes out as one face. A seam crossing the
            # round splits it in two along the seam (the extra line across a big round).
            def turned_pair(phase):
                extended = extended_operands(operands, caps, reach, phase)
                # The body beyond the caps is only needed when the operands could be extended.
                return extended, (turned_union(operands, phase, body) if extended is not None else None)

            candidates += [(phase, lambda phase=phase: turned_pair(phase))
                           for phase in (*phases, math.pi / 2, -math.pi / 2, math.pi, math.pi / 4)]
        def cached(key, make):
            # The size-independent shapes (extended body or operands, the body beyond the caps) are the same for
            # every size of a drag: built once per body.
            if (body_key, key) not in _caps_cache:
                caps_cache_put((body_key, key), make())
            return _caps_cache[body_key, key]

        candidates = [lambda key=key, make=make: (*cached(key, make), key) for key, make in candidates]

        def cut_back(built, base, key):
            rounds = [face for index, face in enumerate(shape_faces(built[0]), 1) if index in built[1]]
            kept = boolean_operation("COMMON", built[0], [inner]).Shape()
            # The body beyond the caps comes from the same turned operands as the round, so its ball and the
            # round's ball share one parametrisation and join into one face with one seam.
            pieces = cached((key, "beyond"), lambda: unique_shapes(boolean_operation("CUT", base, [inner]).Shape(),
                                                                    TopAbs_SOLID))
            merged = boolean_operation("FUSE", kept, pieces).Shape() if pieces else kept
            solids = unique_shapes(merged, TopAbs_SOLID)
            if len(solids) != 1 or not is_valid(solids[0]):
                return None
            result = unified(solids[0]) if pieces else solids[0]
            generated = [index for index, face in enumerate(shape_faces(result), 1)
                         if any(on_offset_surface(face, item, 0.0) for item in rounds)]
            # A round changes the body by less than its area times its size; a failed cut-back (an empty
            # COMMON) drops whole parts of the body.
            area = sum(face_area(face) for index, face in enumerate(shape_faces(result), 1) if index in generated)
            change = abs(rough_volume(result) - cached("volume", lambda: rough_volume(body)))
            if not generated or change > 2 * area * max(size for _, size in sized) + 1e-6 * abs(solid_volume(body)):
                return None
            return result, generated

        for candidate in candidates:
            extended, base, key = candidate()
            if extended is None or base is None:
                continue
            grown = edge_adjacency(extended)
            edges, covered = [], set()
            for number in range(1, grown.Extent() + 1):
                faces = [shape_cast("Face")(face) for face in grown.FindFromIndex(number)]
                if len(faces) != 2:
                    continue
                matches = [index for index, ((first, second), _) in enumerate(pairs)
                           if (on_offset_surface(faces[0], first, 0.0) and on_offset_surface(faces[1], second, 0.0))
                           or (on_offset_surface(faces[0], second, 0.0) and on_offset_surface(faces[1], first, 0.0))]
                if matches:
                    edges.append((shape_cast("Edge")(grown.FindKey(number)), pairs[matches[0]][1]))
                    covered.update(matches)
            # Every picked edge must be found again: a round on some of them only is not the result asked for.
            if len(covered) == len(pairs) and (built := fillet_shape(extended, edges, [edge for edge, _ in edges])) is not None \
                    and (finished := cut_back(built, base, key)) is not None:
                return finished
        return None
    except Exception as error:   # noqa: BLE001 - OCCT failures inside the booleans or the fillet
        if not occt_error(error) and not isinstance(error, RuntimeError):
            raise
        return None


def fillet_or_through_caps(body, sized, operands=None):
    """fillet_shape, or for a round running into a flat end the first of the capped ways that works."""
    from OCP.TopAbs import TopAbs_EDGE

    selected = [edge for edge, _ in sized]
    regular = regular_body(None, body)
    if regular is not body:
        index, edges = shape_index(body, TopAbs_EDGE), unique_shapes(regular, TopAbs_EDGE)
        numbers = [index.FindIndex(edge) for edge in selected]
        if all(numbers):
            fresh = [(shape_cast("Edge")(edges[number - 1]), size) for number, (_, size) in zip(numbers, sized)]
            if (result := fillet_shape(regular, fresh, [edge for edge, _ in fresh])) is not None:
                return result
    if not cap_faces(body, selected):
        return fillet_shape(body, sized, selected)
    found = capped_fillet(body, sized, operands)
    return None if found is None else found[0]


CAPPED_WAYS = ("turned", "body", "plain")   # preferred first: same shape, different ways for Open CASCADE
# ("turned" moves the seams off the junction, so the round comes out as one face, not split along a seam)
CAPPED_SECONDS = 25.0    # longest wait for any of them
CAPPED_GRACE = 1.5       # how long a finished way waits for a preferred one still running
CAPPED_HEAD_START = 2.0  # the preferred way runs alone this long before the others join the race (a
# fresh helper takes ~1 s for its first round; a shorter start left the others running, which restarted the helpers)


def capped_way(body, sized, operands, way):
    selected = [edge for edge, _ in sized]
    if way == "plain":
        return fillet_shape(body, sized, selected)
    if way == "turned" and not operands:
        return None
    return fillet_through_caps(body, sized, selected, operands, way)


def capped_job(job):
    """Run in a helper process: one of CAPPED_WAYS."""
    try:
        fast_shape_lists()
        from OCP.TopAbs import TopAbs_EDGE

        encoded, numbered, operands, way = job
        body = shape_from_raw(encoded)
        edges = unique_shapes(body, TopAbs_EDGE)
        sized = [(shape_cast("Edge")(edges[number - 1]), size) for number, size in numbered]
        result = capped_way(body, sized, [shape_from_raw(item) for item in operands] or None, way)
        return None if result is None else {"brep": raw_shape(result[0]), "generated": result[1]}
    except Exception:   # noqa: BLE001 - this way failed; another may not
        return None


def capped_fillet(body, sized, operands=None):
    """(result, way) for a round whose junction runs into a flat end, or None. Open CASCADE fails such rounds
    in bands of radii, and a failing try can take it half a minute (300 mm: 27 s plain; a -800 mm push of a
    200 mm round: 90 s through the cap), while another way works in under a second. So the ways race in the
    helper processes; one still stuck when the answer is in is killed with its helpers."""
    from concurrent.futures import FIRST_COMPLETED, wait
    from OCP.TopAbs import TopAbs_EDGE
    import time as clock

    if zone_workers() < len(CAPPED_WAYS):
        return capped_fillet_here(body, sized, operands)
    index = shape_index(body, TopAbs_EDGE)
    numbered = [(index.FindIndex(edge), size) for edge, size in sized]
    if not all(number for number, _ in numbered):
        return None
    encoded, shipped = raw_shape(body), [raw_shape(item) for item in operands or ()]
    try:
        pool = zone_pool()
        # The preferred way alone first: it usually works, and the others then never start (a way left
        # running in a failing band of radii holds a helper for half a minute).
        first = pool.submit(capped_job, (encoded, numbered, shipped, CAPPED_WAYS[0]))
        wait([first], timeout=CAPPED_HEAD_START)
        if first.done() and first.exception() is None and first.result() is not None:
            keep_zone_pool()
            found = first.result()
            return (shape_from_raw(found["brep"]), found["generated"]), CAPPED_WAYS[0]
        futures = {first: CAPPED_WAYS[0]}
        futures.update({pool.submit(capped_job, (encoded, numbered, shipped, way)): way for way in CAPPED_WAYS[1:]})
    except Exception:   # noqa: BLE001 - no helpers: one way after another here
        drop_zone_pool()
        return capped_fillet_here(body, sized, operands)
    done, outcome, settled = {}, None, None
    deadline = clock.monotonic() + CAPPED_SECONDS
    pending = set(futures)
    while pending:
        now = clock.monotonic()
        limit = deadline if settled is None else min(deadline, settled)
        if now >= limit:
            break
        finished, pending = wait(pending, timeout=limit - now, return_when=FIRST_COMPLETED)
        for future in finished:
            try:
                done[futures[future]] = future.result()
            except Exception:   # noqa: BLE001 - a crashed helper counts as a failed way
                done[futures[future]] = None
        for way in CAPPED_WAYS:
            if way not in done:
                break
            if done[way] is not None:
                outcome = way
                break
        if outcome is not None:
            break
        if settled is None and any(value is not None for value in done.values()):
            settled = clock.monotonic() + CAPPED_GRACE
    if outcome is None:
        outcome = next((way for way in CAPPED_WAYS if done.get(way) is not None), None)
    if pending and outcome is None:
        drop_zone_pool()   # every way still running at the deadline: stuck inside Open CASCADE
    else:
        # The slower ways left running usually end in a moment. Killing them here made the next request start
        # new helpers (0.7 s each time: a 0.35 s drag step took 1.1 s); the next request waits a little for
        # them instead and only then gives up on the helpers.
        global _capped_leftovers
        _capped_leftovers = {future for future in pending if not future.cancel()}
        keep_zone_pool()
    if outcome is None:
        return None
    return (shape_from_raw(done[outcome]["brep"]), done[outcome]["generated"]), outcome


_capped_leftovers = set()
CAPPED_LEFTOVER_WAIT = 0.5   # how long a new request waits for ways an earlier race left running


def settle_capped_leftovers():
    """Before the helpers take new work: wait briefly for ways an earlier race left running, and restart the
    helpers if one is still busy (stuck in Open CASCADE, it would hold its slot for a minute)."""
    global _capped_leftovers
    from concurrent.futures import wait

    if _capped_leftovers:
        _, busy = wait(_capped_leftovers, timeout=CAPPED_LEFTOVER_WAIT)
        _capped_leftovers = set()
        if busy:
            drop_zone_pool()


def capped_fillet_here(body, sized, operands):
    for way in CAPPED_WAYS:
        if (result := capped_way(body, sized, operands, way)) is not None:
            return result, way
    return None


def build_edge_feature(request, body, selected, metadata, faulty=None):
    """Build the fillet or chamfer; an internal Open CASCADE failure counts as "too large" (EdgeSizeError),
    so Clamp Size keeps searching and the user sees a readable message, not the OCCT class name."""
    try:
        return edge_feature_shape(request, body, selected, metadata, faulty)
    except Exception as error:   # noqa: BLE001
        if not occt_error(error):
            raise
        name = "fillet" if request["action"] == "FILLET" else "chamfer"
        label = f"edge {request['edge']}" if len(selected) == 1 else "the selected edges"
        raise EdgeSizeError(f"Cannot {name} {label} at {request['distance']:.3f} mm "
                            f"(Open CASCADE failed inside the {name}). Try a smaller size.") from error


def untouched_edges(shape, edges):
    """Whether the middle of one of the edges still lies on the shape: a blend takes it away or buries it."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.TopAbs import TopAbs_SHELL

    for edge in edges:
        curve = BRepAdaptor_Curve(edge)
        middle = BRepBuilderAPI_MakeVertex(curve.Value((curve.FirstParameter() + curve.LastParameter()) / 2)).Vertex()
        for shell in unique_shapes(shape, TopAbs_SHELL):
            gap = BRepExtrema_DistShapeShape(middle, shell)
            if gap.IsDone() and gap.Value() < 1e-5:
                return True
    return False


def through_caps_fillet(request, body, selected, distance, metadata):
    operands = (union_operands(request["union"])
                if "union" in request and not request["union"].get("earlier") else None)
    found = capped_fillet(body, [(edge, distance) for edge in selected], operands)
    if found is None:
        return None
    # A round runs on along smooth chains. Through a cap it can stop at the end of the picked edge and leave the
    # rest of the chain sharp, a step in the body: then the whole chain is asked for.
    chain, _ = overdrive_chains(body, selected)
    if untouched_edges(found[0][0], [edge for edge in chain if not any(edge.IsSame(own) for own in selected)]):
        plain = fillet_shape(body, [(edge, distance) for edge in selected], selected)
        found = (plain, "plain") if plain is not None else capped_fillet(
            body, [(edge, distance) for edge in chain], operands)
        if found is None or untouched_edges(found[0][0], chain):
            return None
    if not whole_blend(body, *found[0]):
        return None
    if found[1] != "plain" and metadata is not None:
        metadata["through_caps"] = True
    return found[0]


def edge_feature_shape(request, body, selected, metadata, faulty=None):
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer

    edge_number, distance = request["edge"], request["distance"]
    fillet = request["action"] == "FILLET"
    name = "fillet" if fillet else "chamfer"
    if fillet:
        profile = request.get("profile", "ROUND")
        if profile == "VARIABLE":
            from OCP.BRep import BRep_Tool

            end_radius = request.get("end_radius", 0)
            if len(selected) != 1 or BRep_Tool.IsClosed_s(selected[0]):
                raise ValueError("Variable Fillet needs one open edge.")
            if not math.isfinite(end_radius) or end_radius <= 0:
                raise ValueError("Enter a positive end radius.")
            result = fillet_shape(body, [(selected[0], distance)], selected, end_radius=end_radius)
            if result is None:
                raise EdgeSizeError("Cannot build a variable fillet at these radii. Try a smaller size or a single edge with no tangent continuation.")
            return result
        if profile != "ROUND":
            if profile not in {"CONIC", "G2", "CHORDAL"} or len(selected) != 1:
                raise ValueError("Select one CAD edge for Conic, G2 or Chordal.")
            tension = request.get("tension", 0.5)
            if not 0 <= tension <= 1:
                raise ValueError("Tension must be between 0 and 1.")
            try:
                return profile_fillet(body, selected[0], distance, profile, tension)
            except (RuntimeError, ValueError) as error:
                raise EdgeSizeError(str(error) if isinstance(error, ValueError)
                                    else "Open CASCADE could not build this profile at that size.") from error
        # Overdrive first: BRepFilletAPI can "succeed" over holes next to the edge and close them up
        # (a 20 m fillet across four holes left a valid solid with the holes filled).
        if (request.get("overdrive") and overdrive_first("FILLET", selected)
                and (result := overdrive_blend("FILLET", body, selected, distance))):
            if metadata is not None:
                metadata["overdrive"] = True
            return result
        special = ("union" in request or request.get("simplify_cut") or request.get("trim_intersections")
                   or bool(cap_faces(body, selected)))
        try:
            result = zoned_blend("FILLET", body, selected, distance)
        except ZoneFailure as failure:
            if zone_failure_holds("FILLET", body, selected, distance, failure):
                if faulty is not None:
                    faulty.extend(failure.faulty)
                if not special:
                    raise EdgeSizeError(f"Cannot fillet the selected edges at {distance:.3f} mm. "
                                        "Try a smaller radius.") from None
            result = None
        if result is None and not special and (weak := failing_contour("FILLET", body, selected, distance)):
            if faulty is not None:
                faulty.extend(weak)
            raise EdgeSizeError(f"Cannot fillet the selected edges at {distance:.3f} mm. Try a smaller radius.")
        capped = result is None and bool(cap_faces(body, selected))
        if capped:
            # The junction runs out onto a flat cap: rounding through the cap is what works there, so it goes
            # first. A plain fillet that fails there can take Open CASCADE half a minute (a ball fused to a
            # cylinder end, 300 mm: 27 s), and the isolated and fused retries fail on such bodies too.
            result = through_caps_fillet(request, body, selected, distance, metadata)
        elif result is None:
            result = fillet_shape(body, [(edge, distance) for edge in selected], selected, faulty=faulty)
        mixed = mixed_corners(body, selected, open_only=True) if result is None else None
        if mixed is not None:
            result = staged_blend("FILLET", body, mixed, distance)
        if result is None and mixed is None and request.get("isolate", True):
            # (never with mixed corners: Open CASCADE crashed the process on the piece cut round them)
            result = isolated_blend("FILLET", body, selected, distance)
            if result is not None and faulty is not None:
                faulty.clear()
            if result is not None and metadata is not None:
                metadata["isolated"] = True
        if result is None and "union" in request:
            result = fillet_union(request["union"], body, selected, distance)
        if result is None and not capped:
            result = through_caps_fillet(request, body, selected, distance, metadata)
        if result is None and request.get("simplify_cut"):
            result = fillet_after_cut(body, selected, distance)
        if result is None and request.get("trim_intersections") and len(selected) == 1:
            try:
                result = trim_round_intersection(body, selected[0], distance)
            except RuntimeError:
                result = None
            if result is not None and metadata is not None:
                metadata["trimmed_fillet"] = True
        if (result is None and request.get("overdrive") and not overdrive_first("FILLET", selected)
                and len(selected) <= ISOLATED_MAX_EDGES):
            result = overdrive_blend("FILLET", body, selected, distance)
            if result is not None and metadata is not None:
                metadata["overdrive"] = True
        if result is None:
            label = f"edge {edge_number}" if len(selected) == 1 else "the selected edges"
            tightest = tightest_arc(body, selected) if request.get("overdrive") else None
            hint = (f"They run along an arc of {tightest:.3f} mm: a round has to stay below that."
                    if tightest is not None and tightest <= distance * (1 + 1e-9) else"Could not trim the intersecting surfaces while keeping the radius."
                    if request.get("trim_intersections") else "Try a smaller radius."
                    if request.get("overdrive") else "Try a smaller radius or Clamp Size.")
            raise EdgeSizeError(f"Cannot fillet {label} at {distance:.3f} mm. {hint}")
        return result
    if (request.get("overdrive") and overdrive_first("CHAMFER", selected)
            and (result := overdrive_blend("CHAMFER", body, selected, distance))):
        if metadata is not None:
            metadata["overdrive"] = True
        return result
    label = f"edge {edge_number}" if len(selected) == 1 else "the selected edges"
    size_hint = "Try a smaller size." if request.get("overdrive") else "Try a smaller size or Clamp Size."
    cause = None
    try:
        try:
            result = zoned_blend("CHAMFER", body, selected, distance)
        except ZoneFailure as failure:
            if zone_failure_holds("CHAMFER", body, selected, distance, failure):
                raise
            result = None
        if result is None and failing_contour("CHAMFER", body, selected, distance):
            raise ZoneFailure([])
        mixed = mixed_corners(body, selected, open_only=True) if result is None else None
        if mixed is not None:
            result = staged_blend("CHAMFER", body, mixed, distance)
            if result is None:
                raise ZoneFailure([])   # at once, such a set comes out with a wrong volume
        if result is None:
            try:
                result = chamfer_shape(body, selected, distance)
            except Exception as error:   # noqa: BLE001 - OCCT exceptions are not RuntimeError subclasses
                if not occt_error(error) and not isinstance(error, RuntimeError):
                    raise
                result = None
        if result is None and request.get("isolate", True):
            result = isolated_blend("CHAMFER", body, selected, distance)
            if result is not None and metadata is not None:
                metadata["isolated"] = True
    except ZoneFailure:
        result = None
    except Exception as error:   # noqa: BLE001 - OCCT exceptions are not RuntimeError subclasses
        if not occt_error(error) and not isinstance(error, RuntimeError):
            raise
        result = None
        cause = error
    if (result is None and "overdrive" not in request and not request.get("clamp_size")
            and len(selected) <= ISOLATED_MAX_EDGES):   # 120 cutout edges past their limit: 106 s of booleans
        # A plain chamfer cannot run past its faces the way a fillet rolls on over the next ones: where Open
        # CASCADE gives up, the chamfer goes on as Overdrive builds it (its plane continued, a concave fill
        # trimmed to the wall). Clamp Size and its probes still look for the plain limit.
        result = overdrive_blend("CHAMFER", body, selected, distance)
        if result is not None and metadata is not None:
            metadata["overdrive"] = True
    if result is None:
        raise EdgeSizeError(f"Cannot {name} {label} at {distance:.3f} mm. {size_hint}") from cause
    return result


def chamfer_shape(body, selected, distance):
    """Equal-distance chamfer on the edges: (shape, generated face numbers), or None when OCCT fails."""
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer

    builder = BRepFilletAPI_MakeChamfer(body)
    known = collection_type("shape_index")()
    for edge in selected:
        if known.FindIndex(edge) == 0:
            builder.Add(distance, edge)
            contour = builder.Contour(edge)
            if contour == 0:
                raise ValueError("A selected edge cannot be chamfered.")
            for number in range(1, builder.NbEdges(contour) + 1):
                known.Add(builder.Edge(contour, number))
    builder.Build()
    if not builder.IsDone():
        return None
    result = builder.Shape()
    generated = [item for edge in selected for item in builder.Generated(edge)]
    return result, [index for index, face in enumerate(shape_faces(result), 1)
                    if any(face.IsSame(item) for item in generated)]


def cylinder_from_faces(faces):
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepTools import BRepTools
    from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
    from OCP.GProp import GProp_GProps
    from OCP.gp import gp_Vec

    if len(faces) != 3:
        return None
    surfaces = [BRepAdaptor_Surface(face) for face in faces]
    kinds = [surface.GetType() for surface in surfaces]
    if kinds.count(GeomAbs_Cylinder) != 1 or kinds.count(GeomAbs_Plane) != 2:
        return None
    side = kinds.index(GeomAbs_Cylinder)
    cylinder = surfaces[side].Cylinder()
    u_min, u_max, _, _ = BRepTools.UVBounds_s(faces[side])
    if not math.isclose(u_max - u_min, math.tau, rel_tol=0, abs_tol=1e-6):
        return None
    axis = cylinder.Axis()
    direction = gp_Vec(axis.Direction())
    levels = []
    for face, surface, kind in zip(faces, surfaces, kinds):
        if kind != GeomAbs_Plane:
            continue
        plane = surface.Plane()
        if not axis.Direction().IsParallel(plane.Axis().Direction(), 1e-7):
            return None
        properties = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, properties)
        if not math.isclose(properties.Mass(), math.pi * cylinder.Radius() ** 2, rel_tol=1e-6):
            return None
        levels.append(gp_Vec(axis.Location(), plane.Location()).Dot(direction))
    low, high = sorted(levels)
    if high - low < 0.001:
        return None
    return side + 1, cylinder, axis.Location().Translated(direction.Multiplied(low)), high - low


# ---------------------------------------------------------------------------------------------
# Push Face across blends: rounds that join the pushed faces to their neighbours (a fillet between two fused
# bodies) are taken off (BRepAlgoAPI_Defeaturing), the sharp body is offset, and the rounds are put back with
# the radius they had, as Plasticity does. Curved faces (spheres, cylinders, cones, splines) push along their
# normals through BRepOffset; a sphere that BRepOffset cannot grow is fused with the bigger ball.

BLEND_TANGENCY = 0.02        # 1 - cos of the kink still counted as a smooth edge (about 11 degrees)
BLEND_RADIUS_SPREAD = 0.02   # a round's sampled radii may differ by 2 % (spline blends are approximations)
BLEND_LOOSE_SPREAD = 0.25    # a big spline round, radius confirmed by the rolling ball (blend_radius)
_sharp_cache = None          # (key, sharp body, rounds, pushed faces): a drag pushes one source many times


def surface_point(face):
    """A point on the face's surface in the middle of its UV bounds."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepTools import BRepTools

    u_min, u_max, v_min, v_max = BRepTools.UVBounds_s(face)
    return BRep_Tool.Surface_s(face).Value((u_min + u_max) / 2, (v_min + v_max) / 2)


def surface_distance(point, face):
    from OCP.BRep import BRep_Tool
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf

    projection = GeomAPI_ProjectPointOnSurf(point, BRep_Tool.Surface_s(face))
    return projection.LowerDistance() if projection.NbPoints() else None


def smooth_across(edge, first, second, limit=None):
    from OCP.BRepAdaptor import BRepAdaptor_Curve

    curve = BRepAdaptor_Curve(shape_cast("Edge")(edge))
    middle = curve.Value((curve.FirstParameter() + curve.LastParameter()) / 2)
    normals = face_normal_at(first, middle), face_normal_at(second, middle)
    return all(normal is not None for normal in normals) and normals[0].Dot(normals[1]) > 1 - (
        BLEND_TANGENCY if limit is None else limit)


def blend_radius(face, support):
    """The radius of a constant-radius round, or None: cylinders and tori by their geometry, other surfaces
    (OCCT's spline blends) by their strongest curvature, then refined so the rolling ball touches `support`."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepLProp import BRepLProp_SLProps
    from OCP.BRepTools import BRepTools
    from OCP.GeomAbs import GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_Sphere, GeomAbs_Torus

    surface = BRepAdaptor_Surface(face)
    kind = surface.GetType()
    if kind == GeomAbs_Cylinder:
        return surface.Cylinder().Radius()
    if kind == GeomAbs_Torus:
        return surface.Torus().MinorRadius()
    if kind in {GeomAbs_Plane, GeomAbs_Cone, GeomAbs_Sphere}:
        return None
    u_min, u_max, v_min, v_max = BRepTools.UVBounds_s(face)
    series = ([], [])
    for a in (0.25, 0.5, 0.75):
        for b in (0.25, 0.5, 0.75):
            props = BRepLProp_SLProps(surface, u_min + (u_max - u_min) * a, v_min + (v_max - v_min) * b, 2, 1e-7)
            if not props.IsCurvatureDefined():
                return None
            series[0].append(abs(props.MaxCurvature()))
            series[1].append(abs(props.MinCurvature()))
    # The rolling ball's curvature is the one that stays the same all over the round. It is usually the stronger
    # one, but a round much bigger than the junction is curved more along its run (a 3 m round on a 5 m ball).
    fits = []
    for curvatures in series:
        if min(curvatures) < 1e-9:
            continue
        radii = sorted(1 / curvature for curvature in curvatures)
        middle = radii[len(radii) // 2]
        fits.append(((radii[-1] - radii[0]) / middle, middle))
    if not fits or min(fits)[0] > BLEND_LOOSE_SPREAD:
        return None
    spread, radius = min(fits)
    # A big round is a looser spline (a 3 m round on a 3 m ball reads 2.75 to 3.05 m): its radius then has to
    # be confirmed by the ball touching the support below, not taken from the curvature alone.
    loose = spread > BLEND_RADIUS_SPREAD
    # The ball's centre sits `radius` off the blend along its normal and `radius` off the support surface.
    point = surface_point(face)
    normal = face_normal_at(face, point)
    fallback = None if loose else radius
    if normal is None:
        return fallback

    def gap(sign, size):
        center = point.Translated(normal.Multiplied(sign * size))
        distance = surface_distance(center, support)
        return None if distance is None else distance - size

    gaps = [(abs(value), sign) for sign in (1, -1) if (value := gap(sign, radius)) is not None]
    if not gaps:
        return fallback
    sign = min(gaps)[1]
    reach = max(0.1, 1.5 * spread)
    low, high = radius * (1 - reach), radius * (1 + reach)
    g_low, g_high = gap(sign, low), gap(sign, high)
    if g_low is None or g_high is None or g_low * g_high > 0:
        return fallback
    for _ in range(40):
        middle = (low + high) / 2
        value = gap(sign, middle)
        if value is None:
            return fallback
        if (value > 0) == (g_low > 0):
            low, g_low = middle, value
        else:
            high = middle
    return (low + high) / 2


def push_blends(body, selected):
    """Rounds next to the pushed faces: [(round face, radius, pushed face, [faces on its other side])]."""
    from OCP.TopAbs import TopAbs_EDGE

    adjacency = edge_adjacency(body)
    chosen = collection_type("shape_index")()
    for face in selected:
        chosen.Add(face)

    def neighbors(face):
        for edge in unique_shapes(face, TopAbs_EDGE):
            if adjacency.Contains(edge):
                for other in adjacency.FindFromKey(edge):
                    if not other.IsSame(face):
                        yield edge, shape_cast("Face")(other)

    blends, seen = [], collection_type("shape_index")()
    for face in selected:
        for edge, blend in neighbors(face):
            if chosen.Contains(blend) or seen.Contains(blend) or not smooth_across(edge, face, blend):
                continue
            others = [other for joint, other in neighbors(blend)
                      if not other.IsSame(face) and not chosen.Contains(other) and smooth_across(joint, blend, other)]
            radius = blend_radius(blend, face) if others else None
            if radius is None:
                continue
            seen.Add(blend)
            blends.append((blend, radius, face, others))
    return blends


def on_offset_surface(face, source, gap, tolerance=1e-4):
    from OCP.BRepAdaptor import BRepAdaptor_Surface

    if BRepAdaptor_Surface(face).GetType() != BRepAdaptor_Surface(source).GetType():
        return False
    distance = surface_distance(surface_point(face), source)
    return distance is not None and abs(distance - gap) <= tolerance * max(1.0, gap)


def reblend_edges(shape, blends, distance):
    """Edges of the pushed body where a round stood: between a face on a pushed face's offset surface and a face
    on the surface of the round's other side. BRepOffset's history names faces it rebuilt later, so the faces
    are told by their surfaces."""
    adjacency = edge_adjacency(shape)
    edges = []
    for number in range(1, adjacency.Extent() + 1):
        faces = [shape_cast("Face")(face) for face in adjacency.FindFromIndex(number)]
        if len(faces) != 2:
            continue
        for _, radius, face, others in blends:
            if any(on_offset_surface(first, face, abs(distance))
                   and any(on_offset_surface(second, other, 0.0) for other in others)
                   for first, second in (faces, faces[::-1])):
                edges.append((shape_cast("Edge")(adjacency.FindKey(number)), radius))
                break
    return edges


def offset_faces(body, faces, distance):
    """`body` with `faces` moved `distance` along their normals (any surface type), checked by its volume:
    a push adds (or takes away) about the faces' area times the distance. None when Open CASCADE cannot."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepOffset import BRepOffset_MakeOffset, BRepOffset_Skin
    from OCP.GeomAbs import GeomAbs_Intersection, GeomAbs_Sphere
    from OCP.TopAbs import TopAbs_SOLID

    body_faces = list(shape_faces(body))
    if len(body_faces) == 1 and len(faces) == 1 and BRepAdaptor_Surface(faces[0]).GetType() == GeomAbs_Sphere:
        # A standalone ball (a sphere primitive): the pushed ball is just a bigger or smaller one.
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeSphere

        sphere = BRepAdaptor_Surface(faces[0]).Sphere()
        if sphere.Radius() + distance <= 0.001:
            return None
        return BRepPrimAPI_MakeSphere(sphere.Location(), sphere.Radius() + distance).Shape()
    before = solid_volume(body)
    expected = sum(face_area(face) for face in faces) * distance

    def plausible(shape):
        solids = unique_shapes(shape, TopAbs_SOLID) if shape is not None and not shape.IsNull() else []
        if len(solids) != 1 or not is_valid(solids[0]):
            return None
        change = solid_volume(solids[0]) - before
        if not (change * distance > 0 and 0.25 <= change / expected <= 4):
            return None
        # BRepOffset can 'succeed' with the pushed face gone (a sphere fused to a cylinder came out as a drop):
        # every pushed face must have a face on its offset surface in the result.
        moved = list(shape_faces(solids[0]))
        if not all(any(on_offset_surface(item, face, abs(distance)) for item in moved) for face in faces):
            return None
        return solids[0]

    try:
        offset = BRepOffset_MakeOffset()
        offset.Initialize(body, 0.0, 1e-6, BRepOffset_Skin, False, False, GeomAbs_Intersection)
        for face in faces:
            offset.SetOffsetOnFace(face, distance)
        offset.MakeOffsetShape()
        result = plausible(offset.Shape()) if offset.IsDone() else None
    except Exception as error:   # noqa: BLE001 - OCCT exceptions are plain Exceptions
        if not occt_error(error) and not isinstance(error, RuntimeError):
            raise
        result = None
    if result is None and distance > 0 and len(faces) == 1:
        surface = BRepAdaptor_Surface(faces[0])
        if surface.GetType() == GeomAbs_Sphere:
            # BRepOffset fails to grow a sphere that meets other faces; the bigger ball fused on is the same body
            # where the sphere was a whole ball (two fused bodies), and the volume check turns away the rest.
            from OCP.BRepPrimAPI import BRepPrimAPI_MakeSphere

            sphere = surface.Sphere()
            ball = BRepPrimAPI_MakeSphere(sphere.Location(), sphere.Radius() + distance).Shape()
            fused = boolean_operation("FUSE", body, [ball])
            result = plausible(fused.Shape() if fused.IsDone() else None)
    return result


def union_operands(union):
    """The placed operands of a fused body with the pushes made on it since (`union["pushes"]`) replayed on
    the operand that owns each pushed face. None when a push cannot be placed on exactly one operand (a face
    joined from flush faces of several bodies belongs to them all)."""
    operands = [outward_solids(placed_shape(item)) for item in union.get("operands", ())]
    for step in union.get("pushes", ()):
        source = list(shape_faces(read_shape(step["source"])))
        if any(not 1 <= index <= len(source) for index in step["faces"]):
            return None
        faces = [source[index - 1] for index in step["faces"]]
        owner = face_owner(operands, faces)
        if owner is None:
            return None
        number, indices = owner
        operands[number] = push_face({"brep": pack_shape(operands[number]), "faces": indices, "face": indices[0],
                                      "distance": step["distance"]})
    return operands


def face_owner(operands, faces):
    """(position, face numbers) of the only operand that has all these faces, or None."""
    owners = []
    for number, operand in enumerate(operands):
        own = list(shape_faces(operand))
        picks = [[index for index, item in enumerate(own, 1) if on_offset_surface(item, face, 0.0)] for face in faces]
        if all(picks):
            owners.append((number, sorted({index for pick in picks for index in pick})))
    return owners[0] if len(owners) == 1 else None


def push_through_operands(union, body, faces, distance, blends):
    """A body made by Fuse (then rounds) pushed the way History would build it: the operand that holds the faces
    is pushed on its own (a ball stays a ball), fused again with the others, and the rounds are put back. Open
    CASCADE offsets standalone primitives reliably where it fails on the fused body. None when it cannot."""
    from OCP.TopAbs import TopAbs_SOLID

    operands = union_operands(union)
    owner = face_owner(operands or (), faces)
    if owner is None:
        return None
    number, indices = owner
    operand = operands[number]
    # From here on the History way is the right one: a failure is reported, not handed to the Defeaturing
    # fallback, which on fused curved bodies silently cuts a body away (a ball lost to a cap) and can take
    # half a minute doing it.
    pushed = push_face({"brep": pack_shape(operand), "faces": indices, "face": indices[0], "distance": distance})
    others = [item for index, item in enumerate(operands) if index != number]
    fused = boolean_operation("FUSE", pushed, others)
    joined = [pushed, *others]
    solids = unique_shapes(merge_flush_faces(fused.Shape(), fused, joined, operands_fuzz(joined))[0],
                           TopAbs_SOLID) if fused.IsDone() else []
    if len(solids) != 1:
        raise ValueError(f"A {distance:.3f} mm push separates the fused bodies.")
    if not blends:
        return solids[0]
    # A big spline round reads its radius only roughly; the size it was made with is in History.
    sizes = [step["distance"] for step in union.get("earlier", ()) if step.get("distance", 0) > 0]
    blends = [(blend, min(sizes, key=lambda size: abs(size - radius))
               if sizes and min(abs(size - radius) for size in sizes) <= 0.1 * radius else radius, *rest)
              for blend, radius, *rest in blends]
    edges = reblend_edges(solids[0], blends, distance)
    radius = max(radius for _, radius, *_ in blends)
    built = fillet_or_through_caps(solids[0], edges, [pushed, *others]) if edges else None
    if built is None:
        raise ValueError(f"The {radius:.3f} mm round does not fit after a {distance:.3f} mm push.")
    return built[0]


def push_across_blends(body, faces, distance, key, metadata=None, union=None):
    """Push `faces` of `body` and rebuild the rounds that join them to their neighbours. None when no round
    touches them; ValueError when they cannot be rebuilt. `key` names the source and faces for the cache."""
    global _sharp_cache
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Defeaturing
    from OCP.TopAbs import TopAbs_SOLID

    if union is not None:
        result = push_through_operands(union, body, faces, distance, push_blends(body, faces))
        if result is not None:
            if metadata is not None:
                metadata["reblended"] = True
            return result
    if _sharp_cache is not None and _sharp_cache[0] == key:
        _, sharp, blends, pushed = _sharp_cache
    else:
        blends = push_blends(body, faces)
        if not blends:
            return None
        defeaturing = BRepAlgoAPI_Defeaturing()
        defeaturing.SetShape(body)
        for blend, *_ in blends:
            defeaturing.AddFaceToRemove(blend)
        defeaturing.SetRunParallel(True)
        defeaturing.Build()
        solids = unique_shapes(defeaturing.Shape(), TopAbs_SOLID) if defeaturing.IsDone() else []
        if len(solids) != 1 or not is_valid(solids[0]):
            raise ValueError("The rounds next to this face cannot be taken off to push it.")
        sharp = solids[0]
        if len(list(shape_faces(sharp))) > len(list(shape_faces(body))) - len(blends):
            # Defeaturing can report success and hand the body back with its rounds still on.
            raise ValueError("The rounds next to this face cannot be taken off to push it.")
        # Taking a round off adds or removes at most about its own area times its radius. Defeaturing a round
        # between fused curved bodies can instead drop most of a body (a ball cut down to a cap) and still
        # report success; pushing that would lose the ball.
        removable = sum(face_area(blend) * radius for blend, radius, *_ in blends)
        if abs(solid_volume(sharp) - solid_volume(body)) > 2 * removable + 1e-6 * abs(solid_volume(body)):
            raise ValueError("The rounds next to this face cannot be taken off to push it.")
        pushed = []
        for face in faces:
            images = list(defeaturing.Modified(face)) or ([] if defeaturing.IsDeleted(face) else [face])
            pushed.extend(shape_cast("Face")(image) for image in images)
        _sharp_cache = key, sharp, blends, pushed
    moved = offset_faces(sharp, pushed, distance)
    if moved is None:
        raise ValueError(f"Cannot push this face by {distance:.3f} mm.")
    edges = reblend_edges(moved, blends, distance)
    if not edges:
        raise ValueError("The rounds next to this face could not be found again after the push.")
    built = fillet_or_through_caps(moved, edges)
    if built is None:
        radius = max(radius for _, radius, _, _ in blends)
        raise ValueError(f"The {radius:.3f} mm round does not fit after a {distance:.3f} mm push.")
    before, after = solid_volume(body), solid_volume(built[0])
    if (after - before) * distance < -1e-6 * abs(before):
        # Pushing faces outward can only add material, inward only remove it.
        raise ValueError(f"Cannot push this face by {distance:.3f} mm with its rounds.")
    if metadata is not None:
        metadata["reblended"] = len(blends)
    return built[0]


ALL_ROUNDS_LIMIT = 80   # faces; taking more rounds off and putting them back is too slow for a drag
_all_rounds_cache = None   # (key, sharp body, [(round, radius, supports)], pushed faces)
_all_rounds_key = None     # the source and faces whose own rounds alone could not be rebuilt


def body_rounds(body, selected):
    """Every round of `body`: (round faces, [(round, radius, supports)]). A round is a strip that runs on smoothly
    into the faces on both sides, or the ball corner between such strips; only strips between two faces that
    are not rounds are listed with their supports, the corners come back with them."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepTools import BRepTools
    from OCP.GeomAbs import GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_Sphere
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE

    adjacency, index = edge_adjacency(body), shape_index(body, TopAbs_FACE)
    pushed = {index.FindIndex(face) for face in selected}
    smooth = {}
    for number in range(1, adjacency.Extent() + 1):
        pair = [shape_cast("Face")(face) for face in adjacency.FindFromIndex(number)]
        if len(pair) != 2 or pair[0].IsSame(pair[1]):
            continue
        if smooth_across(shape_cast("Edge")(adjacency.FindKey(number)), *pair):
            first, second = (index.FindIndex(face) for face in pair)
            smooth.setdefault(first, set()).add(second)
            smooth.setdefault(second, set()).add(first)

    radii, corners = {}, set()
    for number, near in smooth.items():
        if number in pushed or len(near) < 2:
            continue
        face = shape_cast("Face")(index.FindKey(number))
        kind = BRepAdaptor_Surface(face).GetType()
        if kind == GeomAbs_Sphere:
            corners.add(number)
            continue
        if kind in {GeomAbs_Plane, GeomAbs_Cone}:
            continue
        if kind == GeomAbs_Cylinder:
            u_min, u_max, _, _ = BRepTools.UVBounds_s(face)
            if u_max - u_min > 0.95 * math.pi:
                continue   # the side of a boss with both ends rounded, not a round
        support = shape_cast("Face")(index.FindKey(min(near)))
        if (radius := blend_radius(face, support)) is not None:
            radii[number] = radius
    corners = {number for number in corners if len(smooth[number]) > 2 and smooth[number] <= set(radii) | corners}
    rounds = set(radii) | corners
    records = []
    for number, radius in radii.items():
        supports = [shape_cast("Face")(index.FindKey(item)) for item in sorted(smooth[number] - rounds)]
        if len(supports) > 1:
            records.append((shape_cast("Face")(index.FindKey(number)), radius, supports))
    return [shape_cast("Face")(index.FindKey(number)) for number in sorted(rounds)], records


def push_without_rounds(body, faces, distance, key, metadata=None):
    """Push `faces` with every round of the body taken off first and all of them put back after. For bodies whose
    rounds run on into one another (a box with all its edges rounded): the rounds next to the pushed face cannot
    be taken off alone there, and BRepOffset carries the offset across tangent faces to the whole body."""
    global _all_rounds_cache
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Defeaturing
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.TopAbs import TopAbs_SOLID

    failure = "The rounds next to this face cannot be rebuilt after the push. Push it before rounding the edges."
    if _all_rounds_cache is not None and _all_rounds_cache[0] == key:
        _, sharp, records, pushed = _all_rounds_cache
    else:
        rounds, records = body_rounds(body, faces)
        if not records or len(rounds) > ALL_ROUNDS_LIMIT:
            raise ValueError(failure)
        defeaturing = BRepAlgoAPI_Defeaturing()
        defeaturing.SetShape(body)
        for item in rounds:
            defeaturing.AddFaceToRemove(item)
        defeaturing.SetRunParallel(True)
        defeaturing.Build()
        solids = unique_shapes(defeaturing.Shape(), TopAbs_SOLID) if defeaturing.IsDone() else []
        if (len(solids) != 1 or not is_valid(solids[0])
                or len(list(shape_faces(solids[0]))) > len(list(shape_faces(body))) - len(rounds)):
            raise ValueError(failure)
        sharp = solids[0]
        removable = sum(face_area(item) for item in rounds) * max(radius for _, radius, _ in records)
        if abs(solid_volume(sharp) - solid_volume(body)) > 2 * removable:
            raise ValueError(failure)
        pushed = []
        for face in faces:
            images = list(defeaturing.Modified(face)) or ([] if defeaturing.IsDeleted(face) else [face])
            pushed.extend(shape_cast("Face")(image) for image in images)
        if not pushed:
            raise ValueError(failure)
        _all_rounds_cache = key, sharp, records, pushed
    moved = offset_faces(sharp, pushed, distance)
    if moved is None:
        raise ValueError(f"Cannot push this face by {distance:.3f} mm.")

    def lies_on(face, support):
        gap = abs(distance) if any(support.IsSame(item) for item in faces) else 0.0
        return on_offset_surface(face, support, gap)

    adjacency = edge_adjacency(moved)
    edges, found = [], set()
    for number in range(1, adjacency.Extent() + 1):
        pair = [shape_cast("Face")(face) for face in adjacency.FindFromIndex(number)]
        if len(pair) != 2:
            continue
        edge = shape_cast("Edge")(adjacency.FindKey(number))
        for position, (item, radius, supports) in enumerate(records):
            if not any(lies_on(pair[0], first) and lies_on(pair[1], second)
                       for first in supports for second in supports if not first.IsSame(second)):
                continue
            # Another edge can lie on the same two surfaces: only the one where this round stood is rounded.
            if BRepExtrema_DistShapeShape(edge, item).Value() <= 2 * radius + abs(distance):
                edges.append((edge, radius))
                found.add(position)
                break
    if len(found) != len(records):
        raise ValueError(failure)
    built = fillet_or_through_caps(moved, edges)
    if built is None:
        raise ValueError(f"The {max(radius for _, radius in edges):.3f} mm round does not fit after a {distance:.3f} mm push.")
    before, after = solid_volume(body), solid_volume(built[0])
    if (after - before) * distance <= 0:
        raise ValueError(f"Cannot push this face by {distance:.3f} mm with its rounds.")
    if metadata is not None:
        metadata["reblended"] = len(records)
    return built[0]


PUSH_FLUSH_TOLERANCE = 0.005  # Half of the viewport's 0.01 mm drag increment.


def for_each_solid(operation, request, metadata):
    """Run an operation made for one solid on a body of several (an array, a body cut in two, an imported
    assembly): each solid with picked faces, edges or vertices on its own, the others kept as they are. Shell with
    nothing picked hollows them all."""
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID, TopAbs_VERTEX
    from OCP.TopoDS import TopoDS_Compound
    from OCP.gp import gp_Pnt

    shape = read_shape(request["brep"])
    solids = unique_shapes(shape, TopAbs_SOLID)
    if len(solids) < 2:
        return operation(request, metadata)
    whole = {kind: shape_index(shape, kind) for kind in (TopAbs_FACE, TopAbs_EDGE, TopAbs_VERTEX)}

    def picked(kind, numbers):
        if any(not 1 <= number <= whole[kind].Extent() for number in numbers):
            raise ValueError("The selected geometry is no longer on the body. Select it again.")
        return [whole[kind].FindKey(number) for number in numbers]

    faces = picked(TopAbs_FACE, list(dict.fromkeys(
        request.get("faces") or ([request["face"]] if request.get("face") else []))))
    edges = picked(TopAbs_EDGE, list(request.get("edges") or ()))
    junctions = [whole[TopAbs_EDGE].FindKey(number) for number in request.get("junction_edges") or ()
                 if 1 <= number <= whole[TopAbs_EDGE].Extent()]
    points = list(request.get("vertex_points") or ())
    numbers = list(request.get("vertices") or ())
    if points:
        # The vertex where it was picked wins (an upstream edit can renumber them); where copies touch, its number.
        spots = [BRep_Tool.Pnt_s(shape_cast("Vertex")(whole[TopAbs_VERTEX].FindKey(number)))
                 for number in range(1, whole[TopAbs_VERTEX].Extent() + 1)]
        reach = 1e-4 * max(1.0, shape_size(shape))
        for position, wanted in enumerate(points[:len(numbers)]):
            target = gp_Pnt(*wanted)
            if 1 <= numbers[position] <= len(spots) and spots[numbers[position] - 1].Distance(target) <= reach:
                continue
            nearest = min(range(len(spots)), key=lambda item: spots[item].Distance(target))
            if spots[nearest].Distance(target) <= reach:
                numbers[position] = nearest + 1
    vertices = picked(TopAbs_VERTEX, numbers)
    everything = not (faces or edges or vertices)

    builder, result = BRep_Builder(), TopoDS_Compound()
    builder.MakeCompound(result)
    moved = {"moved_edges": [], "moved_vertices": []}
    for solid in solids:
        own = {kind: shape_index(solid, kind) for kind in whole}

        def inside(kind, items):
            return [own[kind].FindIndex(item) for item in items if own[kind].Contains(item)]

        part = {"faces": inside(TopAbs_FACE, faces), "edges": inside(TopAbs_EDGE, edges),
                "vertices": inside(TopAbs_VERTEX, vertices)}
        if not everything and not any(part.values()):
            builder.Add(result, solid)
            continue
        single = {key: value for key, value in request.items()
                  if key not in {"face", "faces", "edge", "edges", "vertices", "vertex_points", "junction_edges", "union"}}
        single.update({key: value for key, value in part.items() if value}, brep=pack_shape(solid))
        if part["faces"]:
            single["face"] = part["faces"][0]
        if part["edges"]:
            single["edge"] = part["edges"][0]
        if junctions:
            single["junction_edges"] = inside(TopAbs_EDGE, junctions)
        if points and part["vertices"]:
            single["vertex_points"] = [point for point, vertex in zip(points, vertices)
                                       if own[TopAbs_VERTEX].Contains(vertex)]
        outcome = {}
        built = operation(single, outcome)
        builder.Add(result, built)
        for key, kind in (("moved_edges", TopAbs_EDGE), ("moved_vertices", TopAbs_VERTEX)):
            if found := outcome.pop(key, None):
                index = shape_index(built, kind)
                moved[key].extend((kind, index.FindKey(number)) for number in found)
        outcome.pop("vertex_points", None)
        for key, value in outcome.items():
            metadata.setdefault(key, value)
    for shell in unique_shapes(shape, TopAbs_SHELL):
        if not any(shape_index(solid, TopAbs_SHELL).Contains(shell) for solid in solids):
            builder.Add(result, shell)
    for key, items in moved.items():
        if items:
            index = shape_index(result, items[0][0])
            metadata[key] = [index.FindIndex(item) for _, item in items]
    if vertices:
        metadata["vertex_points"] = [list(BRep_Tool.Pnt_s(shape_cast("Vertex")(vertex)).Coord()) for vertex in vertices]
    return result


def push_face(request, metadata=None):
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepOffset import BRepOffset_MakeOffset, BRepOffset_Skin
    from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Intersection, GeomAbs_Plane
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_SOLID, TopAbs_VERTEX

    shape = read_shape(request["brep"])
    faces = list(shape_faces(shape))
    solids = unique_shapes(shape, TopAbs_SOLID)
    indices = tuple(dict.fromkeys(request.get("faces") or [request["face"]]))
    distance = request["distance"]
    if len(solids) != 1 or any(not 1 <= index <= len(faces) for index in indices):
        raise ValueError("Select faces of a single solid.")
    if not math.isfinite(distance) or abs(distance) < 0.001:
        raise ValueError("Enter a nonzero face offset (at least 0.001 mm).")
    body, face = solids[0], faces[indices[0] - 1]
    selected = [faces[index - 1] for index in indices]
    key = hash(request["brep"]), len(request["brep"]), indices
    planar = all(BRepAdaptor_Surface(item).GetType() == GeomAbs_Plane for item in selected)
    global _all_rounds_key
    if _all_rounds_key == key and request.get("union") is None:
        blended = push_without_rounds(body, selected, distance, key, metadata)   # the next step of a drag
    else:
        try:
            blended = push_across_blends(body, selected, distance, key, metadata, request.get("union"))
        except ValueError as error:
            # Never on to the plain offset below: over tangent faces it moved the whole body, or left a step.
            try:
                blended = push_without_rounds(body, selected, distance, key, metadata)
            except ValueError:
                raise error from None
            _all_rounds_key = key
    if blended is not None:
        return blended
    surface = BRepAdaptor_Surface(face)
    dimensions = cylinder_from_faces(faces) if len(indices) == 1 and surface.GetType() == GeomAbs_Cylinder else None
    if dimensions is not None and dimensions[0] == indices[0]:
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
        from OCP.gp import gp_Ax2

        _, cylinder, base, height = dimensions
        radius = cylinder.Radius() + distance
        if radius <= 0.001:
            raise ValueError("The cylinder radius must stay above 0.001 mm.")
        placement = gp_Ax2(base, cylinder.Axis().Direction(), cylinder.Position().XDirection())
        return BRepPrimAPI_MakeCylinder(placement, radius, height).Shape()
    if not planar:
        moved = offset_faces(body, selected, distance)
        if moved is None:
            raise ValueError(f"Cannot push this face by {distance:.3f} mm.")
        return moved
    vertices = [BRep_Tool.Pnt_s(shape_cast("Vertex")(vertex)) for vertex in unique_shapes(body, TopAbs_VERTEX)]
    merge_flush = request.get("merge_flush", True)
    offsets = [push_face_offset(vertices, faces[index - 1], distance, snap_level=merge_flush) for index in indices]
    junctions = collection_type("shape_index")()
    if request.get("junction_edges"):
        edges = shape_index(shape, TopAbs_EDGE)
        for index in request["junction_edges"]:
            if 1 <= index <= edges.Extent():
                junctions.Add(edges.FindKey(index))
    aligned = push_alignment(body, offsets, junctions) if merge_flush else None
    if aligned is not None:
        offsets, protected = aligned
        # A general offset can leave two coincident caps at a vanishing step.
        try:
            result = push_prismatic_faces(body, offsets, subtract=distance < 0, protected_edges=protected)
            if metadata is not None:
                metadata["aligned_push"] = True
                measured = offsets[0][2]
                if all(math.isclose(amount, measured, rel_tol=0, abs_tol=1e-7) for _, _, amount in offsets):
                    metadata["aligned_distance"] = measured
            return result
        except ValueError:
            pass
    try:
        offset = BRepOffset_MakeOffset()
        offset.Initialize(body, 0.0, 1e-6, BRepOffset_Skin, False, False, GeomAbs_Intersection)
        for face, _, amount in offsets:
            offset.SetOffsetOnFace(face, amount)
        offset.MakeOffsetShape()
        if offset.IsDone():
            result = offset.Shape()
            if (len(unique_shapes(result, TopAbs_SOLID)) == 1
                    and solid_volume(result) > 1e-9 and is_valid(result)):
                return result
    except RuntimeError:
        pass
    return push_prismatic_faces(body, offsets, subtract=distance < 0,
                                protected_edges=aligned[1] if aligned is not None else None)


def face_plane(face):
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Plane
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.gp import gp_Vec

    surface = BRepAdaptor_Surface(face)
    if surface.GetType() != GeomAbs_Plane:
        raise ValueError("Select planar faces for this operation.")
    plane = surface.Plane()
    normal = gp_Vec(plane.Axis().Direction())
    if face.Orientation() == TopAbs_REVERSED:
        normal.Reverse()
    return plane.Location(), normal


def push_face_offset(vertices, face, distance, *, snap_level=True):
    from OCP.gp import gp_Vec

    origin, normal = face_plane(face)
    offsets = [gp_Vec(origin, vertex).Dot(normal) for vertex in vertices]
    if offsets and snap_level:
        # Blender's viewport stores snap points as single-precision vectors.
        target = min(offsets, key=lambda value: abs(value - distance))
        if abs(target) >= 0.001 and math.isclose(target, distance, rel_tol=2e-7, abs_tol=2e-6):
            distance = target
    if offsets and distance < 0:
        depth = min(offsets)
        if depth < -1e-6 and distance <= depth + 1e-6:
            raise ValueError("The offset would cross the opposite side of the solid.")
    return face, normal, distance


def push_alignment(body, offsets, junctions):
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Plane
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.gp import gp_Vec

    adjacency = edge_adjacency(body)
    selected = collection_type("shape_index")()
    touched = collection_type("shape_index")()
    for face, _, _ in offsets:
        selected.Add(face)
        touched.Add(face)

    def neighbors(face):
        for edge in unique_shapes(face, TopAbs_EDGE):
            if adjacency.Contains(edge):
                for neighbor in adjacency.FindFromKey(edge):
                    if not neighbor.IsSame(face):
                        yield shape_cast("Face")(neighbor)

    alignments = []
    side_planes = []
    found = False
    for face, normal, distance in offsets:
        origin, _ = face_plane(face)
        landing = []
        for wall in neighbors(face):
            if selected.Contains(wall) or BRepAdaptor_Surface(wall).GetType() != GeomAbs_Plane:
                continue
            if abs(face_plane(wall)[1].Dot(normal)) > 1e-7:
                continue
            for candidate in neighbors(wall):
                if selected.Contains(candidate) or BRepAdaptor_Surface(candidate).GetType() != GeomAbs_Plane:
                    continue
                point, direction = face_plane(candidate)
                if direction.Dot(normal) < 1 - 1e-12:
                    continue
                level = gp_Vec(origin, point).Dot(normal)
                if math.isclose(level, distance, rel_tol=2e-7, abs_tol=PUSH_FLUSH_TOLERANCE):
                    landing.append((level, candidate))
        if landing:
            found = True
            distance, _ = min(landing, key=lambda item: abs(item[0] - distance))
            caps = [face, *(candidate for level, candidate in landing if abs(level - distance) <= 1e-7)]
            for cap in caps:
                touched.Add(cap)
                for wall in neighbors(cap):
                    touched.Add(wall)
                    if BRepAdaptor_Surface(wall).GetType() == GeomAbs_Plane:
                        point, direction = face_plane(wall)
                        if abs(direction.Dot(normal)) <= 1e-7:
                            side_planes.append((point, direction))
        alignments.append((face, normal, distance))
    if not found:
        return None
    for candidate in shape_faces(body):
        if touched.Contains(candidate) or BRepAdaptor_Surface(candidate).GetType() != GeomAbs_Plane:
            continue
        point, direction = face_plane(candidate)
        if any(direction.Dot(normal) >= 1 - 1e-12 and abs(gp_Vec(origin, point).Dot(normal)) <= 1e-7
               for origin, normal in side_planes):
            touched.Add(candidate)
    protected = [edge for edge in unique_shapes(body, TopAbs_EDGE)
                 if adjacency.Contains(edge) and not junctions.Contains(edge)
                 and all(not touched.Contains(face) for face in adjacency.FindFromKey(edge))]
    return alignments, protected


def push_prismatic_faces(body, offsets, *, subtract, protected_edges=None):
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_EDGE

    # A swept prism leaves a corner unfilled when angled neighboring faces move together.
    face_edges = [shape_index(face, TopAbs_EDGE) for face, _, _ in offsets]
    for i, (face, normal, _) in enumerate(offsets):
        for j, (_, other, _) in enumerate(offsets[:i]):
            if not normal.IsParallel(other, 1e-7) and any(
                face_edges[j].Contains(edge) for edge in unique_shapes(face, TopAbs_EDGE)
            ):
                raise ValueError("Could not offset the selected neighboring faces together. Try a smaller distance.")
    try:
        prisms, expected = [], 0.0
        for face, normal, distance in offsets:
            prisms.append(face_prism(face, normal.Multiplied(distance)))
            props = GProp_GProps()
            BRepGProp.SurfaceProperties_s(face, props)
            expected += props.Mass() * distance
        result = prism_boolean(body, prisms, subtract=subtract, protected_edges=protected_edges)
        if result is not None:
            change = solid_volume(result) - solid_volume(body)
            if math.isclose(change, expected, rel_tol=1e-6, abs_tol=1e-6):
                return result
    except RuntimeError:
        pass
    raise ValueError("Cannot move this face while preserving its surrounding features. Try a smaller distance or edit the source feature in History.")


def rough_volume(shape):
    """Volume at Open CASCADE's default precision: a few times faster than solid_volume, for sanity checks."""
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    return props.Mass()


def solid_volume(shape):
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props, 1e-9, True)
    return props.Mass()


def prism_boolean(body, prisms, *, subtract=False, allow_disjoint=False, protected_edges=None):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.ShapeFix import ShapeFix_Shape
    from OCP.TopAbs import TopAbs_SOLID

    operation = (BRepAlgoAPI_Cut if subtract else BRepAlgoAPI_Fuse)()
    bases = collection_type("shape_list")()
    bases.Append(body)
    tools = collection_type("shape_list")()
    for prism in prisms:
        tools.Append(prism)
    operation.SetArguments(bases)
    operation.SetTools(tools)
    # A sketch on a body's face lies a float32 step off it: let such a flush prism still meet the face.
    if fuzz := max((boolean_fuzz(body, prism) for prism in prisms), default=0.0):
        operation.SetFuzzyValue(fuzz)
    operation.Build()
    if not operation.IsDone():
        return None
    # Lines drawn onto the body (Offset Curve Along Body, curve imprints) split one surface into faces;
    # merging same-surface faces after the Boolean would wipe them, so they are kept like aligned-push edges.
    marks = imprinted_edges(body)
    if marks:
        protected_edges = [*(protected_edges or ()), *marks]
    if protected_edges is None:
        operation.SimplifyResult(True, True)
    result = operation.Shape()
    if result.IsNull():
        return None
    if not is_valid(result):
        repair = ShapeFix_Shape(result)
        repair.Perform()
        result = repair.Shape()
        if result.IsNull() or not is_valid(result):
            return None
    solids = unique_shapes(result, TopAbs_SOLID)
    if solids and (len(solids) == 1 or allow_disjoint):
        if protected_edges is not None:
            result = clean_aligned_push(result, operation, protected_edges)
        return result
    return None


def imprinted_edges(shape):
    """Edges where two faces of the same plane or cylinder meet: lines drawn onto the body on purpose
    (Offset Curve Along Body, curve imprints), which a same-domain face merge would erase."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp

    ancestors = collection_type("shape_adjacency")()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, ancestors)
    found = []
    for index in range(1, ancestors.Extent() + 1):
        faces = []
        for face in ancestors.FindFromIndex(index):
            if not any(face.IsSame(other) for other in faces):
                faces.append(face)
        if len(faces) != 2:
            continue
        one, two = (BRepAdaptor_Surface(shape_cast("Face")(face)) for face in faces)
        if one.GetType() != two.GetType():
            continue
        if one.GetType() == GeomAbs_Plane:
            first, second = one.Plane(), two.Plane()
            same = (first.Axis().Direction().IsParallel(second.Axis().Direction(), 1e-9)
                    and first.Distance(second.Location()) < 1e-6)
        elif one.GetType() == GeomAbs_Cylinder:
            first, second = one.Cylinder(), two.Cylinder()
            same = (math.isclose(first.Radius(), second.Radius(), rel_tol=1e-9, abs_tol=1e-9)
                    and first.Axis().IsCoaxial(second.Axis(), 1e-9, 1e-7 * max(1.0, first.Radius())))
        else:
            same = False
        if same:
            found.append(ancestors.FindKey(index))
    return found

def clean_aligned_push(shape, operation, protected_edges):
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_SOLID

    protected = [edge for original in protected_edges for edge in (original, *operation.Modified(original))]
    volume = solid_volume(shape)
    try:
        # The first pass can merge short edges that prevented a blend face from joining.
        for _ in range(2):
            edges = shape_index(shape, TopAbs_EDGE)
            unifier = ShapeUpgrade_UnifySameDomain(shape, True, True, False)
            unifier.SetSafeInputMode(True)
            for edge in protected:
                if edges.Contains(edge):
                    unifier.KeepShape(edge)
            unifier.Build()
            merged = unifier.Shape()
            if (merged.IsNull() or merged.IsSame(shape) or len(unique_shapes(merged, TopAbs_SOLID)) != 1
                    or not is_valid(merged)
                    or not math.isclose(solid_volume(merged), volume, rel_tol=1e-8, abs_tol=1e-6)):
                break
            history = unifier.History()
            protected = [edge for original in protected if edges.Contains(original)
                         for edge in (original, *history.Modified(original))]
            shape = merged
    except RuntimeError:
        pass
    return shape


def make_regions(request):
    from OCP.BOPAlgo import BOPAlgo_Builder, BOPAlgo_BuilderFace
    from OCP.BRep import BRep_Builder
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepTools import BRepTools
    from OCP.Bnd import Bnd_Box
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopoDS import TopoDS, TopoDS_Compound
    from OCP.gp import gp_Dir, gp_Pln, gp_Pnt

    edges = [edge for item in request["curves"] for edge in unique_shapes(placed_shape(item), TopAbs_EDGE)]
    if not edges and request.get("allow_empty"):
        return None
    if not edges:
        raise ValueError("Select curves that enclose an area.")
    extent = Bnd_Box()
    for edge in edges:
        BRepBndLib.Add_s(edge, extent)
    splitter = BOPAlgo_Builder()
    # Ends snapped onto each other still differ by float32 rounding of the objects' placements (a few 1e-4 mm
    # some metres from the origin): they must still close a region.
    splitter.SetFuzzyValue(max(0.0001, 2e-6 * math.sqrt(extent.SquareExtent())) if not extent.IsVoid() else 0.0001)
    for edge in edges:
        limit = Bnd_Box()
        BRepBndLib.AddOptimal_s(edge, limit, False, False)
        z_min, z_max = limit.CornerMin().Z(), limit.CornerMax().Z()
        if max(abs(z_min), abs(z_max)) > 1e-4:
            raise ValueError("Region curves must lie on the same sketch plane.")
        splitter.AddArgument(edge)
    if len(edges) > 1:
        splitter.Perform()
        if splitter.HasErrors():
            raise ValueError("Open CASCADE could not split the curve intersections.")
        edges = unique_shapes(splitter.Shape(), TopAbs_EDGE)
    boundary = collection_type("shape_list")()
    for edge in edges:
        boundary.Append(edge)
        boundary.Append(edge.Reversed())
    face_builder = BOPAlgo_BuilderFace()
    face_builder.SetAvoidInternalShapes(True)
    face_builder.SetFace(BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(), gp_Dir(0, 0, 1))).Face())
    face_builder.SetShapes(boundary)
    face_builder.Perform()
    if face_builder.HasErrors():
        raise ValueError("Open CASCADE could not create planar regions.")
    builder = BRep_Builder()
    result = TopoDS_Compound()
    builder.MakeCompound(result)
    count = 0
    for area in face_builder.Areas():
        face = shape_cast("Face")(area)
        if BRepTools.OuterWire_s(face).IsNull():
            continue
        properties = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, properties)
        if properties.Mass() > 1e-7:
            builder.Add(result, area)
            count += 1
    if not count:
        if request.get("allow_empty"):
            return None
        raise ValueError("The selected curves do not enclose a planar region.")
    return result


def snap_point(request):
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GCPnts import GCPnts_AbscissaPoint
    from OCP.TopAbs import TopAbs_EDGE

    shape = read_shape(request["brep"]) if "brep" in request else placed_shape(request["curve"])
    edges = unique_shapes(shape, TopAbs_EDGE)
    index = request["edge"]
    if not 1 <= index <= len(edges):
        raise ValueError("The snap edge is no longer available.")
    edge = shape_cast("Edge")(edges[index - 1])
    if request.get("midpoint"):
        if "matrix" in request:
            edge = shape_cast("Edge")(transform_shape(edge, request["matrix"]))
        curve = BRepAdaptor_Curve(edge)
        try:
            locator = GCPnts_AbscissaPoint(curve, GCPnts_AbscissaPoint.Length_s(curve) / 2, curve.FirstParameter())
            if not locator.IsDone():
                raise ValueError("Could not determine the edge midpoint.")
            point = curve.Value(locator.Parameter())
        except RuntimeError as error:
            raise ValueError("Could not determine the edge midpoint.") from error
    else:
        point = closest_edge_point(edge, request["point"])
    return {"point": [point.X(), point.Y(), point.Z()]}


def closest_edge_point(edge, coordinates):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.gp import gp_Pnt

    target = BRepBuilderAPI_MakeVertex(gp_Pnt(*coordinates)).Vertex()
    distance = BRepExtrema_DistShapeShape(target, edge)
    if not distance.IsDone() or not distance.NbSolution():
        raise ValueError("Could not project to the selected edge.")
    return distance.PointOnShape2(1)


def face_at(shape, index):
    faces = list(shape_faces(shape))
    if not 1 <= index <= len(faces):
        raise ValueError("The source face is no longer available.")
    return faces[index - 1]


def snap_surface(request):
    face = face_at(read_shape(request["brep"]), request["face"])
    from OCP.gp import gp_Pnt

    hit = projected_surface_point(face, gp_Pnt(*request["point"]))
    if hit:
        point, normal = hit
        return {"point": list(point.Coord()), "normal": list(normal.Coord())}
    return {}


def projected_surface_point(face, position):
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.TopAbs import TopAbs_IN, TopAbs_ON, TopAbs_REVERSED
    from OCP.gp import gp_Pnt, gp_Pnt2d, gp_Vec
    projection = GeomAPI_ProjectPointOnSurf(position, BRep_Tool.Surface_s(face))
    if projection.NbPoints():
        u, v = projection.LowerDistanceParameters()
        if BRepClass_FaceClassifier(face, gp_Pnt2d(u, v), 1e-6).State() in {TopAbs_IN, TopAbs_ON}:
            point, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
            BRepAdaptor_Surface(face).D1(u, v, point, du, dv)
            normal = du.Crossed(dv)
            if normal.SquareMagnitude() > 1e-20:
                normal.Normalize()
                if face.Orientation() == TopAbs_REVERSED:
                    normal.Reverse()
                return point, normal
    return None


def face_prism(face, vector):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism

    prism = BRepPrimAPI_MakePrism(face, vector, True)
    if not prism.IsDone():
        raise ValueError("Open CASCADE could not extrude the face.")
    return prism.Shape()


def TopAbs_SOLID_kind():
    from OCP.TopAbs import TopAbs_SOLID

    return TopAbs_SOLID


def curve_imprint(request):
    """Draw a curve onto a body or surface: project it along its sketch normal onto the faces it first meets
    from its own side and split those faces with it. The body stays one piece; only new edges appear."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Splitter
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepProj import BRepProj_Projection
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.gp import gp_Dir, gp_Lin, gp_Pnt, gp_Vec

    body = read_shape(request["brep"])
    cutter = request["cutter"]
    wire = placed_shape(cutter)
    axis = gp_Vec(*(row[2] for row in cutter["matrix"]))
    if axis.SquareMagnitude() < 1e-18:
        raise ValueError("The curve has no usable projection direction.")
    axis.Normalize()
    origin = gp_Pnt(*(row[3] for row in cutter["matrix"]))
    projection = BRepProj_Projection(wire, body, gp_Dir(axis))
    if not projection.IsDone():
        raise ValueError("The curve does not project onto the body.")
    intersector = IntCurvesFace_ShapeIntersector()
    intersector.Load(body, 1e-6)
    edges = []
    while projection.More():
        for edge in unique_shapes(projection.Current(), TopAbs_EDGE):
            edge = shape_cast("Edge")(edge)
            if BRep_Tool.Degenerated_s(edge):
                continue
            curve = BRepAdaptor_Curve(edge)
            middle = curve.Value((curve.FirstParameter() + curve.LastParameter()) / 2)
            # Keep the faces the curve meets first: nothing of the body between the edge and the curve's plane.
            height = gp_Vec(middle, origin).Dot(axis)
            toward = gp_Dir(axis if height >= 0 else axis.Reversed())
            intersector.Perform(gp_Lin(middle, toward), 1e-4, max(abs(height), 0.0) + 1e-4)
            blocked = intersector.IsDone() and any(
                intersector.WParameter(index) > 1e-3 for index in range(1, intersector.NbPnt() + 1))
            if abs(height) > 1e-4 and blocked:
                continue
            edges.append(edge)
        projection.Next()
    if not edges:
        raise ValueError("The curve does not reach the body. Draw it over the faces you want to split.")
    splitter = BRepAlgoAPI_Splitter()
    arguments, tools = collection_type("shape_list")(), collection_type("shape_list")()
    arguments.Append(body)
    for edge in edges:
        tools.Append(edge)
    splitter.SetArguments(arguments)
    splitter.SetTools(tools)
    splitter.Build()
    if not splitter.IsDone():
        raise ValueError("The curve could not be drawn onto the body.")
    result = merge_seam_splits(splitter, body, edges)
    if not is_valid(result):
        raise ValueError("Drawing the curve onto the body did not give valid CAD geometry.")
    if len(unique_shapes(result, TopAbs_EDGE)) <= len(unique_shapes(body, TopAbs_EDGE)):
        raise ValueError("The curve did not add any edges to the body.")
    return result


def merge_seam_splits(splitter, body, tool_edges):
    """An imprinted outline that crosses a periodic face's seam (a cylinder's, a sphere's, ...) comes out as two
    faces. Rebuild each such pair as one face on a copy of the surface turned so its seam lies opposite, so the
    outline selects, extrudes and pushes as one face. Anything that does not rebuild cleanly stays as it was."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepTools import BRepTools_ReShape
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.GeomAdaptor import GeomAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Sphere, GeomAbs_SurfaceOfRevolution, GeomAbs_Torus
    from OCP.GProp import GProp_GProps
    from OCP.ShapeAnalysis import ShapeAnalysis_FreeBounds
    from OCP.ShapeFix import ShapeFix_Face, ShapeFix_Shape
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SOLID

    result = splitter.Shape()
    seams = []
    for face in unique_shapes(body, TopAbs_FACE):
        for edge in unique_shapes(face, TopAbs_EDGE):
            if BRep_Tool.IsClosed_s(shape_cast("Edge")(edge), shape_cast("Face")(face)):
                seams.extend(list(splitter.Modified(edge)) or [edge])
    if not seams:
        return result
    faces = [shape_cast("Face")(face) for face in unique_shapes(result, TopAbs_FACE)]
    owners = {}
    for index, face in enumerate(faces):
        for edge in unique_shapes(face, TopAbs_EDGE):
            # A seam piece that two faces share (rather than one face using it twice) splits an outline in two.
            if any(edge.IsSame(seam) for seam in seams):
                owners.setdefault(next(k for k, seam in enumerate(seams) if edge.IsSame(seam)), []).append(index)
    parent = list(range(len(faces)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index
    inner = set()
    for seam, pair in owners.items():
        if len(set(pair)) == 2:
            parent[root(pair[0])] = root(pair[1])
            inner.add(seam)
    groups = {}
    for index in range(len(faces)):
        groups.setdefault(root(index), []).append(index)
    reshape = BRepTools_ReShape()
    changed = False
    for members in groups.values():
        if len(members) < 2:
            continue
        surface = BRep_Tool.Surface_s(faces[members[0]])
        adaptor = GeomAdaptor_Surface(surface)
        kind = adaptor.GetType()
        axis = (adaptor.Cylinder().Axis() if kind == GeomAbs_Cylinder else adaptor.Cone().Axis() if kind == GeomAbs_Cone
                else adaptor.Sphere().Position().Axis() if kind == GeomAbs_Sphere
                else adaptor.Torus().Axis() if kind == GeomAbs_Torus
                else adaptor.AxeOfRevolution() if kind == GeomAbs_SurfaceOfRevolution else None)
        if axis is None:
            continue
        boundary = collection_type("shape_sequence")()
        for index in members:
            for edge in unique_shapes(faces[index], TopAbs_EDGE):
                if not any(edge.IsSame(seams[seam]) for seam in inner):
                    boundary.Append(edge)
        wires = collection_type("shape_sequence")()
        ShapeAnalysis_FreeBounds.ConnectEdgesToWires_s(boundary, 1e-6, False, wires)
        if wires.Length() != 1:
            continue
        props = GProp_GProps()
        for index in members:
            BRepGProp.SurfaceProperties_s(faces[index], props)
        projection = GeomAPI_ProjectPointOnSurf(props.CentreOfMass(), surface)
        if not projection.NbPoints():
            continue
        u = projection.LowerDistanceParameters()[0]
        turned = surface.Rotated(axis, u + math.pi)
        maker = BRepBuilderAPI_MakeFace(turned, shape_cast("Wire")(wires.Value(1)), True)
        if not maker.IsDone():
            continue
        fix = ShapeFix_Face(maker.Face())
        fix.Perform()
        merged = shape_cast("Face")(fix.Face())
        if faces[members[0]].Orientation() != merged.Orientation():
            merged = shape_cast("Face")(merged.Reversed())
        reshape.Replace(faces[members[0]], merged)
        for index in members[1:]:
            reshape.Remove(faces[index])
        changed = True
    if not changed:
        return result
    rebuilt = reshape.Apply(result)
    if not is_valid(rebuilt):
        repair = ShapeFix_Shape(rebuilt)
        repair.Perform()
        rebuilt = repair.Shape()
    solids = unique_shapes(result, TopAbs_SOLID)
    if rebuilt.IsNull() or not is_valid(rebuilt) or (
            solids and not math.isclose(solid_volume(rebuilt), solid_volume(result), rel_tol=1e-6)):
        return result
    return rebuilt


def surface_curve_cut(body, wire, direction, mode):
    """Cut by Curve on an open surface: Split gives the surface pieces on each side of the curve, Cut removes the
    area inside a closed curve (a hole) or, for an open curve, keeps the surface whole with the new edges."""
    from OCP.BRep import BRep_Builder
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Splitter
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_IN
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS_Shell

    splitter = BRepAlgoAPI_Splitter()
    arguments, tools = collection_type("shape_list")(), collection_type("shape_list")()
    arguments.Append(body)
    tools.Append(face_prism(wire, direction))
    splitter.SetArguments(arguments)
    splitter.SetTools(tools)
    splitter.Build()
    if not splitter.IsDone():
        raise ValueError("The curve could not cut the surface.")
    result = splitter.Shape()
    faces = list(shape_faces(result))
    if len(faces) <= len(list(shape_faces(body))):
        raise ValueError("Draw the curve across the surface so it can cut it.")
    section = list(splitter.SectionEdges())   # the new edges along the curve

    def is_section(edge):
        return any(edge.IsSame(cut) for cut in section)

    def assemble(group):
        shell, builder = TopoDS_Shell(), BRep_Builder()
        builder.MakeShell(shell)
        for face in group:
            builder.Add(shell, face)
        return shell

    if mode == "CUT" and wire.Closed():
        cap = BRepBuilderAPI_MakeFace(wire, True)
        if not cap.IsDone():
            raise ValueError("Use a closed planar curve to cut a hole in the surface.")
        classifier = BRepClass3d_SolidClassifier(face_prism(cap.Face(), direction))

        def inside(face):
            # A point on the face itself (a ring's centre of mass lies in its hole): its first mesh triangle.
            from OCP.BRep import BRep_Tool
            from OCP.BRepMesh import BRepMesh_IncrementalMesh
            from OCP.TopLoc import TopLoc_Location
            from OCP.gp import gp_XYZ, gp_Pnt

            BRepMesh_IncrementalMesh(face, 1.0, False, 0.5, True)
            location = TopLoc_Location()
            mesh = BRep_Tool.Triangulation_s(face, location)
            if mesh is None or mesh.NbTriangles() == 0:
                props = GProp_GProps()
                BRepGProp.SurfaceProperties_s(face, props)
                point = props.CentreOfMass()
            else:
                corners = mesh.Triangle(1).Get()
                total = gp_XYZ()
                for corner in corners:
                    total.Add(mesh.Node(corner).Transformed(location.Transformation()).XYZ())
                point = gp_Pnt(total.Divided(3))
            classifier.Perform(point, 1e-6)
            return classifier.State() == TopAbs_IN

        kept = [face for face in faces if not inside(face)]
        if len(kept) == len(faces):
            raise ValueError("The closed curve does not lie over the surface.")
        if not kept:
            raise ValueError("The curve encloses the whole surface.")
        return [assemble(kept)]
    if mode != "SPLIT":
        return [result]
    # Faces belong to the same piece when they share an edge that is not part of the cut.
    ancestors = collection_type("shape_adjacency")()
    TopExp.MapShapesAndAncestors_s(result, TopAbs_EDGE, TopAbs_FACE_kind(), ancestors)
    parent = list(range(len(faces)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for key in range(1, ancestors.Extent() + 1):
        edge = ancestors.FindKey(key)
        if is_section(edge):
            continue
        owners = [next(i for i, face in enumerate(faces) if face.IsSame(owner)) for owner in ancestors.FindFromIndex(key)]
        for other in owners[1:]:
            parent[root(other)] = root(owners[0])
    groups = {}
    for index, face in enumerate(faces):
        groups.setdefault(root(index), []).append(face)
    if len(groups) < 2:
        raise ValueError("Draw the curve across the surface so it splits it into pieces.")
    return [assemble(group) for group in groups.values()]


def TopAbs_FACE_kind():
    from OCP.TopAbs import TopAbs_FACE

    return TopAbs_FACE


def curve_cut(request):
    from OCP.Bnd import Bnd_Box
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse, BRepAlgoAPI_Splitter
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopLoc import TopLoc_Location
    from OCP.gp import gp_Trsf, gp_Vec
    from itertools import product

    body = read_shape(request["brep"])
    solids = unique_shapes(body, TopAbs_SOLID)
    if len(solids) > 1:
        raise ValueError("Select one CAD body to cut.")
    cutter = request["cutter"]
    wire = shape_cast("Wire")(placed_shape(cutter))
    axis = gp_Vec(*(row[2] for row in cutter["matrix"]))
    if axis.SquareMagnitude() < 1e-18:
        raise ValueError("The curve has no usable cutting direction.")
    axis.Normalize()

    def extent(shape):
        bounds = Bnd_Box()
        BRepBndLib.AddOptimal_s(shape, bounds, False)
        if bounds.IsVoid() or bounds.IsOpen():
            raise ValueError("The curve and body must have finite dimensions.")
        values = [gp_Vec(*point).Dot(axis) for point in product(
            *zip(bounds.CornerMin().Coord(), bounds.CornerMax().Coord())
        )]
        return min(values), max(values)

    low, high = extent(body)
    start, end = extent(wire)
    margin = max(1.0, (high - low) * 0.01)
    shift = low - end - margin
    span = high - start + margin - shift
    motion = gp_Trsf()
    motion.SetTranslation(axis.Multiplied(shift))
    wire = shape_cast("Wire")(wire.Moved(TopLoc_Location(motion)))
    direction = axis.Multiplied(span)
    mode = request["mode"]
    if not solids:
        return surface_curve_cut(body, wire, direction, mode)
    volume = solid_volume(body)
    if mode == "CUT" and wire.Closed():
        face = BRepBuilderAPI_MakeFace(wire, True)
        if not face.IsDone():
            raise ValueError("Use a closed planar curve to cut out the enclosed area.")
        operation = BRepAlgoAPI_Cut(body, face_prism(face.Face(), direction))
        if not operation.IsDone():
            raise ValueError("The closed curve could not cut the body.")
        pieces = unique_shapes(operation.Shape(), TopAbs_SOLID)
        if not pieces or sum(map(solid_volume, pieces)) >= volume - 1e-7:
            raise ValueError("The curve must remove part of the body.")
        if len(pieces) != 1:
            raise ValueError("This contour separates the solid. Use Split Body to create separate pieces.")
    else:
        operation = BRepAlgoAPI_Splitter()
        arguments, tools = collection_type("shape_list")(), collection_type("shape_list")()
        arguments.Append(body)
        tools.Append(face_prism(wire, direction))
        operation.SetArguments(arguments)
        operation.SetTools(tools)
        operation.Build()
        if not operation.IsDone():
            raise ValueError("The curve could not split the body.")
        pieces = unique_shapes(operation.Shape(), TopAbs_SOLID)
        if len(pieces) < 2:
            raise ValueError("Draw the curve across the body so the cutting surface can separate it.")
        if not math.isclose(sum(map(solid_volume, pieces)), volume, rel_tol=1e-8, abs_tol=1e-6):
            raise ValueError("The cut could not preserve the body's volume.")
        if mode == "CUT":
            # Join only the pieces of this cut and retain the new exterior boundaries.
            operation = BRepAlgoAPI_Fuse()
            arguments, tools = collection_type("shape_list")(), collection_type("shape_list")()
            arguments.Append(pieces[0])
            for piece in pieces[1:]:
                tools.Append(piece)
            operation.SetArguments(arguments)
            operation.SetTools(tools)
            operation.Build()
            if not operation.IsDone():
                raise ValueError("The curve could not be imprinted on the body.")
            imprinted = operation.Shape()
            if (len(unique_shapes(imprinted, TopAbs_SOLID)) != 1
                    or len(list(shape_faces(imprinted))) <= len(list(shape_faces(body)))
                    or not math.isclose(solid_volume(imprinted), volume, rel_tol=1e-8, abs_tol=1e-6)):
                raise ValueError("The curve did not create new face boundaries.")
            pieces = [imprinted]
    if not all(is_valid(piece) for piece in pieces):
        raise ValueError("The curve cut did not produce valid CAD geometry.")

    def center(piece):
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(piece, props)
        return tuple(round(value, 7) for value in props.CentreOfMass().Coord())

    return sorted(pieces, key=center)


def extended_tool_face(face, reach):
    """A surface tool face grown `reach` past its boundary on every open side (Fusion's 'extend splitting tool'):
    planes, cylinders, cones and extrusions along their straight directions, full turns where the surface is
    periodic, other surfaces by BRepLib.ExtendFace."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepTools import BRepTools
    from OCP.GeomAbs import (GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_Sphere,
                             GeomAbs_SurfaceOfExtrusion, GeomAbs_Torus)

    kind = BRepAdaptor_Surface(face).GetType()
    surface = BRep_Tool.Surface_s(face)
    u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
    if kind in {GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_SurfaceOfExtrusion, GeomAbs_Sphere,
                GeomAbs_Torus}:
        def span(periodic, period, low, high, straight):
            if periodic:
                return low, low + period
            return (low - reach, high + reach) if straight else (low, high)

        u_range = span(surface.IsUPeriodic(), surface.UPeriod() if surface.IsUPeriodic() else 0, u0, u1,
                       kind == GeomAbs_Plane)
        v_range = span(surface.IsVPeriodic(), surface.VPeriod() if surface.IsVPeriodic() else 0, v0, v1,
                       kind != GeomAbs_Sphere)
        if kind == GeomAbs_Sphere:
            v_range = (-math.pi / 2, math.pi / 2)
        if kind == GeomAbs_Cone:
            # Stop short of the apex, where the cone folds back on itself.
            cone = BRepAdaptor_Surface(face).Cone()
            apex = -cone.RefRadius() / math.sin(cone.SemiAngle()) if abs(cone.SemiAngle()) > 1e-9 else None
            if apex is not None:
                low, high = v_range
                if apex < v0:
                    low = max(low, apex + 1e-3 * reach)
                else:
                    high = min(high, apex - 1e-3 * reach)
                v_range = low, high
        built = BRepBuilderAPI_MakeFace(surface, *u_range, *v_range, 1e-6)
    else:
        from OCP.BRepLib import BRepLib
        from OCP.TopoDS import TopoDS_Face

        grown = TopoDS_Face()
        BRepLib.ExtendFace_s(face, reach, True, True, True, True, grown)
        if grown.IsNull():
            raise ValueError("The splitting surface could not be extended.")
        return grown
    if not built.IsDone():
        raise ValueError("The splitting surface could not be extended.")
    return built.Face()


def surface_pieces(result, section):
    """Group the faces of a split surface into pieces: faces stay together across edges that are not cut."""
    from OCP.BRep import BRep_Builder
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS_Shell

    faces = list(shape_faces(result))
    ancestors = collection_type("shape_adjacency")()
    TopExp.MapShapesAndAncestors_s(result, TopAbs_EDGE, TopAbs_FACE_kind(), ancestors)
    parent = list(range(len(faces)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for key in range(1, ancestors.Extent() + 1):
        edge = ancestors.FindKey(key)
        if any(edge.IsSame(cut) for cut in section):
            continue
        owners = [next(i for i, face in enumerate(faces) if face.IsSame(owner)) for owner in ancestors.FindFromIndex(key)]
        for other in owners[1:]:
            parent[root(other)] = root(owners[0])
    groups = {}
    for index, face in enumerate(faces):
        groups.setdefault(root(index), []).append(face)
    shells = []
    for group in groups.values():
        shell, builder = TopoDS_Shell(), BRep_Builder()
        builder.MakeShell(shell)
        for face in group:
            builder.Add(shell, face)
        shells.append(shell)
    return shells


def split_body(request):
    """Split Body by a plane, a surface or another body (Cut's non-curve tools). The tool is given in the body's
    own coordinates. SPLIT returns the pieces on each side of the tool (inside and outside of a tool body);
    CUT keeps one body (or surface) with the tool's intersection imprinted as new edges."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRep import BRep_Builder
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse, BRepAlgoAPI_Splitter
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopoDS import TopoDS_Compound
    from OCP.gp import gp_Ax3, gp_Dir, gp_Pln, gp_Pnt, gp_Vec

    body = read_shape(request["brep"])
    solids = unique_shapes(body, TopAbs_SOLID)
    if len(solids) > 1:
        raise ValueError("Select one CAD body to split.")
    bounds = Bnd_Box()
    BRepBndLib.Add_s(body, bounds, False)
    if bounds.IsVoid() or bounds.IsOpen():
        raise ValueError("The body must have finite dimensions.")
    corner_min, corner_max = bounds.CornerMin(), bounds.CornerMax()
    center = gp_Pnt((corner_min.X() + corner_max.X()) / 2, (corner_min.Y() + corner_max.Y()) / 2,
                    (corner_min.Z() + corner_max.Z()) / 2)
    reach = max(math.sqrt(bounds.SquareExtent()), 1.0) * 1.5
    spec = request["tool"]
    if spec["kind"] == "PLANE":
        point, normal = spec["plane"]
        axis = gp_Vec(*normal)
        if axis.SquareMagnitude() < 1e-18:
            raise ValueError("The cutting plane has no direction.")
        direction = gp_Dir(axis)
        origin = gp_Pnt(*point)
        on_plane = center.Translated(gp_Vec(direction).Multiplied(gp_Vec(center, origin).Dot(gp_Vec(direction))))
        tool = BRepBuilderAPI_MakeFace(gp_Pln(gp_Ax3(on_plane, direction)), -reach, reach, -reach, reach).Face()
    else:
        tool = placed_shape(spec)
        faces = list(shape_faces(tool))
        if not faces:
            raise ValueError("The splitting tool has no faces.")
        if spec.get("extend") and not unique_shapes(tool, TopAbs_SOLID):
            grown = TopoDS_Compound()
            builder = BRep_Builder()
            builder.MakeCompound(grown)
            for face in faces:
                builder.Add(grown, extended_tool_face(face, reach))
            tool = grown

    splitter = BRepAlgoAPI_Splitter()
    arguments, tools = collection_type("shape_list")(), collection_type("shape_list")()
    arguments.Append(body)
    tools.Append(tool)
    splitter.SetArguments(arguments)
    splitter.SetTools(tools)
    splitter.SetNonDestructive(True)
    splitter.Build()
    if not splitter.IsDone():
        raise ValueError("The tool could not split the body.")
    result = splitter.Shape()
    mode = request["mode"]

    if not solids:
        if len(list(shape_faces(result))) <= len(list(shape_faces(body))):
            raise ValueError("The tool does not cross the surface.")
        if mode == "CUT":
            pieces = [result]
        else:
            pieces = surface_pieces(result, list(splitter.SectionEdges()))
            if len(pieces) < 2:
                raise ValueError("The tool does not divide the surface into pieces.")
    else:
        volume = solid_volume(body)
        pieces = unique_shapes(result, TopAbs_SOLID)
        if len(pieces) < 2:
            raise ValueError("The tool does not cross the body. Move it so it passes through.")
        if not math.isclose(sum(map(solid_volume, pieces)), volume, rel_tol=1e-7, abs_tol=1e-6):
            raise ValueError("The split could not preserve the body's volume.")
        if mode == "CUT":
            fuse = BRepAlgoAPI_Fuse()
            arguments, tools = collection_type("shape_list")(), collection_type("shape_list")()
            arguments.Append(pieces[0])
            for piece in pieces[1:]:
                tools.Append(piece)
            fuse.SetArguments(arguments)
            fuse.SetTools(tools)
            fuse.Build()
            if not fuse.IsDone():
                raise ValueError("The tool could not be imprinted on the body.")
            imprinted = fuse.Shape()
            if (len(unique_shapes(imprinted, TopAbs_SOLID)) != 1
                    or len(list(shape_faces(imprinted))) <= len(list(shape_faces(body)))
                    or not math.isclose(solid_volume(imprinted), volume, rel_tol=1e-7, abs_tol=1e-6)):
                raise ValueError("The tool did not create new edges on the body's surface.")
            pieces = [imprinted]
    if not all(is_valid(piece) for piece in pieces):
        raise ValueError("The split did not produce valid CAD geometry.")

    def key(piece):
        props = GProp_GProps()
        if solids:
            BRepGProp.VolumeProperties_s(piece, props)
        else:
            BRepGProp.SurfaceProperties_s(piece, props)
        return tuple(round(value, 7) for value in props.CentreOfMass().Coord())

    return sorted(pieces, key=key)


class WrappedFace(ValueError):
    """A face that closes on itself (a band round a cylinder, a ball): it extrudes along its normals only."""


def is_band(face):
    """Whether the face closes on itself round an opening (a cylinder's or cone's side), without a pole."""
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE

    face = shape_cast("Face")(face)
    edges = [shape_cast("Edge")(edge) for edge in unique_shapes(face, TopAbs_EDGE)]
    return (any(BRep_Tool.IsClosed_s(edge, face) for edge in edges)
            and not any(BRep_Tool.Degenerated_s(edge) for edge in edges))


def wraps_around(face):
    try:
        extrusion_normal(face)
    except WrappedFace:
        return True
    return False


def extrusion_normal(face):
    """A flat face's normal, or for a curved face its mean outward normal (the face's vector area)."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.GeomAbs import GeomAbs_Plane
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.TopLoc import TopLoc_Location
    from OCP.gp import gp_Vec

    face = shape_cast("Face")(face)
    if BRepAdaptor_Surface(face).GetType() == GeomAbs_Plane:
        return face_plane(face)[1]
    location = TopLoc_Location()
    triangulation = BRep_Tool.Triangulation_s(face, location)
    if triangulation is None:
        BRepMesh_IncrementalMesh(face, 0.05, False, 0.2, True)
        triangulation = BRep_Tool.Triangulation_s(face, location)
    if triangulation is None:
        raise ValueError("Could not measure the curved face's direction.")
    transform = location.Transformation()
    area, total = gp_Vec(), 0.0
    for index in range(1, triangulation.NbTriangles() + 1):
        i, j, k = triangulation.Triangle(index).Get()
        a, b, c = (triangulation.Node(n).Transformed(transform) for n in (i, j, k))
        piece = gp_Vec(a, b).Crossed(gp_Vec(a, c))
        area.Add(piece)
        total += piece.Magnitude()
    if face.Orientation() == TopAbs_REVERSED:
        area.Reverse()
    if area.Magnitude() < max(1e-9, (0.5 if is_band(face) else 0.15) * total):
        raise WrappedFace("This face wraps around and has no single direction to extrude along. "
                          "Use Normals or Separate mode.")
    return area.Normalized()


def extrude_face(request):
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.gp import gp_Vec

    distance = request["distance"]
    if not math.isfinite(distance) or abs(distance) < 0.001:
        raise ValueError("Enter a nonzero extrusion distance.")
    source = read_shape(request["brep"])
    indices = dict.fromkeys(request.get("faces") or [request["face"]])
    base = (placed_shape(request["base"]) if "base" in request else source) if request.get("join") else None
    prisms, picked = [], tuple(indices)
    # Extrude Region extras: a length per face (aligned with "faces"), Taper (degrees) and Inset (mm).
    lengths = dict(zip(indices, request.get("face_distances") or ()))
    lengths = {index: lengths.get(index, distance) for index in indices}
    if any(not math.isfinite(value) or abs(value) < 0.001 for value in lengths.values()):
        raise ValueError("Every face needs a nonzero extrusion distance.")
    taper, inset = float(request.get("taper") or 0.0), float(request.get("inset") or 0.0)
    if not (math.isfinite(taper) and math.isfinite(inset)) or abs(taper) >= 89:
        raise ValueError("Enter a taper between -89 and 89 degrees.")
    shaped = abs(taper) > 1e-9 or abs(inset) > 1e-9
    along = request.get("along_normal")
    if (shaped or "face_distances" in request) and not along:
        raise ValueError("Taper, Inset and per-face lengths work on faces of a solid.")
    # Two sides: every face also goes `back` mm the other way. Straight prisms start that much earlier; shapes
    # that follow the normals or taper are built once per side and joined.
    back = back_length(request)
    sides = [lengths]
    if back:
        sides.append({index: -math.copysign(back, value) for index, value in lengths.items()})

    def straight(face, vector):
        return face_prism(*both_ways(face, vector, back / vector.Magnitude()))

    def own_prisms(index):
        """One face extruded alone: straight along its (mean) normal, or a ring when it wraps around."""
        face = face_at(source, index)
        try:
            normal = extrusion_normal(face)
        except WrappedFace:
            try:
                return [region_thick(source, [index], side[index]) for side in sides]
            except ValueError:
                raise ValueError("This face cannot be extruded that far along its normals. "
                                 "Use a shorter distance.") from None
        return [straight(face, normal.Multiplied(lengths[index]))]

    def single(index):
        if shaped:
            try:
                return [region_prism(source, [index], {index: side[index]}, taper, inset) for side in sides]
            except ValueError as error:
                if "flat faces" in str(error):
                    raise ValueError("Taper and Inset work on flat faces for now.") from None
                raise
        return own_prisms(index)

    if request.get("region") == "DIRECTION" and along and len(indices) > 1:
        # All faces move as one block along their common (area-weighted) direction: straight side walls.
        if shaped:
            raise ValueError("Taper and Inset work in the Separate and Normals modes.")
        shared = region_direction([face_at(source, index) for index in indices])
        prisms = [straight(face_at(source, index), shared.Multiplied(lengths[index])) for index in indices]
        indices = {}
    elif request.get("region") and along and len(indices) > 1:
        # Adjacent faces go out together as one region; a face alone still extrudes as a plain prism.
        for group in region_groups(source, list(indices)):
            if len(group) == 1:
                prisms.extend(single(group[0]))
                continue
            try:
                prisms.extend([region_prism(source, group, side, taper, inset) for side in sides])
            except ValueError:
                if shaped:
                    if any(surface_kind(face_at(source, index)) != "Plane" for index in group):
                        raise ValueError("Taper and Inset work on flat faces for now. "
                                         "Use them without the rounded faces or set them back to 0.") from None
                    raise
                # Curved faces (a fillet between flats) or a corner the flat build can't mitre: thicken instead.
                # OCCT's offset gives tangent faces one common thickness, so with per-face lengths the whole
                # region grows by the shortest one and each longer face is thickened on top of it by its own.
                signs = {lengths[index] > 0 for index in group}
                if len(signs) > 1:
                    raise ValueError("Per-face lengths of one region must all go out or all go in.")
                common = min((lengths[index] for index in group), key=abs)
                prisms.append(region_thick(source, group, common))
                if back:
                    prisms.append(region_thick(source, group, -math.copysign(back, common)))
                prisms.extend(region_thick(source, [index], lengths[index]) for index in group
                              if abs(lengths[index]) > abs(common) + 1e-6)
        indices = {}
    elif along and (shaped or "face_distances" in request):
        prisms = [prism for index in indices for prism in single(index)]
        indices = {}
    for index in indices:
        face = face_at(source, index)
        if along:   # base, if any, is the body the face is taken from
            prisms.extend(own_prisms(index))
            continue
        vector = gp_Vec(0, 0, distance)
        if base is not None:
            face, vector = flush_on_base(face, vector, base)
        prisms.append(straight(face, vector))
    if not request.get("join"):
        if len(prisms) == 1:
            return prisms[0]
        result = prism_boolean(prisms[0], prisms[1:], allow_disjoint=True)
        if result is None:
            raise ValueError("Could not extrude the selected faces together at this distance.")
        return result

    cut = distance < 0 and request.get("along_normal")
    solids = len(unique_shapes(base, TopAbs_SOLID))
    if not solids and along:
        if back:
            raise ValueError("Same Body on an open surface extrudes one way only. Switch to New Body, "
                             "or turn Symmetric off and set Second Side to 0.")
        return extend_sheet(base, prisms, inward=bool(cut))
    if solids != 1:
        raise ValueError("Same Body needs one solid or surface to grow from. Switch to New Body.")
    result = prism_boolean(base, prisms, subtract=bool(cut))
    if result is None and along and not cut and len(prisms) == 1 and len(picked) == len(list(shape_faces(base))):
        result = outer_solid(prisms[0])   # the whole skin grew (a ball): OCCT cannot fuse a body into its own skin
    if result is None:
        raise ValueError("The extrusion must meet the body across a face to become part of it. Switch to New Body.")
    volume = solid_volume(base)
    if cut:
        if volume - solid_volume(result) <= max(1e-8, volume * 1e-9):
            raise ValueError("The cut removes no material.")
        return result
    if solid_volume(result) - volume <= max(1e-8, volume * 1e-9):
        raise ValueError("The extrusion adds no material to the body. Extrude outward or switch to New Body.")
    return result



def face_sense(face):
    """A point inside the face (middle of its parameter range) and the outward normal there."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.gp import gp_Pnt, gp_Vec

    face = shape_cast("Face")(face)
    surface = BRepAdaptor_Surface(face)
    for part in (0.5, 0.37, 0.71):   # another point when this one is a pole
        u = surface.FirstUParameter() + part * (surface.LastUParameter() - surface.FirstUParameter())
        v = surface.FirstVParameter() + part * (surface.LastVParameter() - surface.FirstVParameter())
        point, along_u, along_v = gp_Pnt(), gp_Vec(), gp_Vec()
        surface.D1(u, v, point, along_u, along_v)
        normal = along_u.Crossed(along_v)
        if normal.Magnitude() > 1e-12:
            normal.Normalize()
            return point, normal.Reversed() if face.Orientation() == TopAbs_REVERSED else normal
    raise ValueError("Could not measure a face's direction.")


def free_edge_length(shape):
    """Total length of the open border of a surface."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp

    ancestors = collection_type("shape_adjacency")()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, ancestors)
    total = 0.0
    for index in range(1, ancestors.Extent() + 1):
        edge = shape_cast("Edge")(ancestors.FindKey(index))
        faces = list(ancestors.FindFromIndex(index))
        if (len(faces) != 1 or BRep_Tool.Degenerated_s(edge)
                or BRep_Tool.IsClosed_s(edge, shape_cast("Face")(faces[0]))):
            continue
        props = GProp_GProps()
        BRepGProp.LinearProperties_s(edge, props)
        total += props.Mass()
    return total


def outside_sheet(sheet, walls):
    """For each of the `walls` (faces already split where they meet the surface made of `sheet` faces): True when
    it lies on the surface's outward side, False on its inner side, None when it does not touch the surface.
    An open surface has no inside to classify a point against, so this is read at the edges they share, and
    walls that do not touch the surface follow their neighbours. None instead of a list: the walls contradict
    each other, the surface ends in the middle of them."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BOPTools import BOPTools_AlgoTools3D
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.gp import gp_Dir, gp_Pnt, gp_Vec

    edges = collection_type("shape_index")()

    def borders(faces):
        """{edge number: [(face number, edge as this face runs along it)]}"""
        found = {}
        for number, face in enumerate(faces):
            explorer = TopExp_Explorer(face, TopAbs_EDGE)
            while explorer.More():
                edge = shape_cast("Edge")(explorer.Current())
                if not BRep_Tool.Degenerated_s(edge):
                    found.setdefault(edges.Add(edge), []).append((number, edge))
                explorer.Next()
        return found

    def directions(face, edge):
        """Into the face and out of its outward side, at the middle of one of its edges."""
        curve = BRepAdaptor_Curve(edge)
        middle = (curve.FirstParameter() + curve.LastParameter()) / 2
        point, tangent, normal = gp_Pnt(), gp_Vec(), gp_Dir()
        curve.D1(middle, point, tangent)
        BOPTools_AlgoTools3D.GetNormalToFaceOnEdge_s(edge, shape_cast("Face")(face), middle, normal)
        if edge.Orientation() == TopAbs_REVERSED:
            tangent.Reverse()
        normal = gp_Vec(normal)
        if face.Orientation() == TopAbs_REVERSED:
            normal.Reverse()
        return normal.Crossed(tangent).Normalized(), normal

    around, own = borders(sheet), borders(walls)
    sides, linked = [None] * len(walls), [[] for _ in walls]
    for key, users in own.items():
        owners = around.get(key, ())
        if not owners:
            for number, _ in users:
                linked[number].extend(other for other, _ in users if other != number)
            continue
        if len(owners) != 2:
            continue   # the surface's open border says nothing about its sides
        into, out = directions(sheet[owners[0][0]], owners[0][1])
        across, _ = directions(sheet[owners[1][0]], owners[1][1])

        def turn(vector):
            """Angle from the first sheet face, round the edge through its outward side."""
            return math.atan2(vector.Dot(out), vector.Dot(into)) % (2 * math.pi)

        limit = turn(across)
        for number, edge in users:
            angle = turn(directions(walls[number], edge)[0])
            if min(angle, 2 * math.pi - angle, abs(angle - limit)) < 1e-5:
                continue   # runs along the surface here
            outside = angle < limit
            if sides[number] is None:
                sides[number] = outside
            elif sides[number] != outside:
                return None
    queue = [number for number, side in enumerate(sides) if side is not None]
    while queue:
        number = queue.pop()
        for other in linked[number]:
            if sides[other] is None:
                sides[other] = sides[number]
                queue.append(other)
            elif sides[other] != sides[number]:
                return None
    return sides


def opening_walls(sheet, walls):
    """Numbers of the flat `walls` that stand in the plane of a flat opening of the surface, on its border."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Plane
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_VERTEX

    edges, vertices = collection_type("shape_index")(), collection_type("shape_index")()
    users = {}
    for face in sheet:
        for edge in unique_shapes(face, TopAbs_EDGE):
            edge = shape_cast("Edge")(edge)
            if not (BRep_Tool.Degenerated_s(edge) or BRep_Tool.IsClosed_s(edge, shape_cast("Face")(face))):
                number = edges.Add(edge)
                users[number] = users.get(number, 0) + 1
    free = {number for number, count in users.items() if count == 1}
    ends, meeting = {}, {}
    for number in free:
        ends[number] = [vertices.Add(vertex) for vertex in unique_shapes(edges.FindKey(number), TopAbs_VERTEX)]
        for vertex in ends[number]:
            meeting.setdefault(vertex, []).append(number)
    found = set()
    for index, wall in enumerate(walls):
        surface = BRepAdaptor_Surface(shape_cast("Face")(wall))
        border = [number for edge in unique_shapes(wall, TopAbs_EDGE) if (number := edges.FindIndex(edge)) in free]
        if not border or surface.GetType() != GeomAbs_Plane:
            continue
        loop, queue = set(border), list(border)
        while queue:
            for vertex in ends[queue.pop()]:
                for other in meeting[vertex]:
                    if other not in loop:
                        loop.add(other)
                        queue.append(other)
        plane = surface.Plane()

        def flat(number):
            curve = BRepAdaptor_Curve(shape_cast("Edge")(edges.FindKey(number)))
            first, last = curve.FirstParameter(), curve.LastParameter()
            return all(plane.Distance(curve.Value(first + part * (last - first))) < 1e-4 for part in (0, 0.3, 0.6, 1))

        if all(flat(number) for number in loop):
            found.add(index)
    return found


def extend_sheet(base, prisms, *, inward=False):
    """Extrusions joined to an open surface (a sewn shell, a body with a face removed), which no Boolean with a
    solid can do: both are split where they meet, the faces they share and whatever the surface has inside the
    extrusion go away, and the rest is sewn into one surface. `inward` carves a pocket instead of a boss."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_BuilderAlgo
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepLib import BRepLib
    from OCP.BOPTools import BOPTools_AlgoTools3D
    from OCP.Bnd import Bnd_Box
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    from OCP.IntTools import IntTools_Context
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_IN, TopAbs_SHELL, TopAbs_SOLID
    from OCP.gp import gp_Pnt, gp_Pnt2d

    refused = ("The extrusion runs into another part of this open surface, so it cannot become part of it. "
               "Use a shorter distance or switch to New Body.")
    tool = prisms[0] if len(prisms) == 1 else prism_boolean(prisms[0], prisms[1:], allow_disjoint=True)
    if tool is None:
        raise ValueError("Could not extrude the selected faces together at this distance.")
    solids = []
    for solid in unique_shapes(tool, TopAbs_SOLID):
        solid = shape_cast("Solid")(solid)
        BRepLib.OrientClosedSolid_s(solid)
        solids.append(solid)

    operation = BRepAlgoAPI_BuilderAlgo()
    arguments = collection_type("shape_list")()
    for shape in (base, *solids):
        arguments.Append(shape)
    operation.SetArguments(arguments)
    if fuzz := max((boolean_fuzz(base, solid) for solid in solids), default=0.0):
        operation.SetFuzzyValue(fuzz)
    operation.Build()
    if not operation.IsDone():
        raise ValueError(refused)

    def pieces(shape):
        for face in shape_faces(shape):
            if operation.IsDeleted(face):
                continue
            yield from (list(operation.Modified(face)) or [face])

    sheet, walls = list(pieces(base)), [piece for solid in solids for piece in pieces(solid)]
    sheet_index, wall_index = collection_type("shape_index")(), collection_type("shape_index")()
    for piece in sheet:
        sheet_index.Add(piece)
    for piece in walls:
        wall_index.Add(piece)
    insides = []
    for solid in solids:
        bounds = Bnd_Box()
        BRepBndLib.Add_s(solid, bounds, False)
        insides.append((bounds, BRepClass3d_SolidClassifier(solid)))

    def swallows(solid, point):
        bounds, classifier = solid
        if bounds.IsOut(point):
            return False
        classifier.Perform(point, 1e-6)
        return classifier.State() == TopAbs_IN

    kept, shared, space = [], 0, IntTools_Context()
    for piece in sheet:
        if number := wall_index.FindIndex(piece):
            shared += 1
            # Both sides of the same sheet cancel out (the extruded faces, a wall grown along a step's wall);
            # two that face the same way lie on each other: one stays.
            agree = piece.Orientation() == wall_index.FindKey(number).Orientation()
            if agree != inward:
                kept.append(piece)
            continue
        point = gp_Pnt()
        BOPTools_AlgoTools3D.PointInFace_s(shape_cast("Face")(piece), point, gp_Pnt2d(), space)
        if not any(swallows(solid, point) for solid in insides):
            kept.append(piece)
    if not shared:
        raise ValueError("The extrusion must meet the body across a face to become part of it. Switch to New Body.")
    survivors = len(kept)
    walls = [piece for piece in walls if not sheet_index.Contains(piece)]
    beyond = outside_sheet(sheet, walls)
    if beyond is None:
        raise ValueError(refused)
    # A boss keeps its walls outside the surface, a pocket the ones inside it.
    walls = [piece for piece, outside in zip(walls, beyond) if outside in (None, not inward)]
    opened = 0.0
    if inward:
        # A pocket that starts at an opening runs out into it: no wall is left standing across the opening.
        whole = shared == len(sheet)   # every face goes in: a tray, its rim is the old border
        flaps = set() if whole else opening_walls(sheet, walls)
        opened = sum(free_edge_length(walls[number]) for number in flaps)
        walls = [piece.Reversed() for number, piece in enumerate(walls) if number not in flaps]
        if not survivors and not whole:
            raise ValueError("The cut removes the whole body. Use a shorter distance.")
    kept.extend(walls)

    sewing = BRepBuilderAPI_Sewing(1e-6)
    for piece in kept:
        sewing.Add(piece)
    sewing.Perform()
    result = sewing.SewedShape()
    if (result.IsNull() or sewing.NbMultipleEdges()
            or len(unique_shapes(result, TopAbs_SHELL)) > max(1, len(unique_shapes(base, TopAbs_SHELL)))):
        raise ValueError(refused)
    border, before = free_edge_length(result), free_edge_length(base)
    if border > before + opened + 1e-6 * max(1.0, before):
        raise ValueError(refused)   # a gap opened where the extrusion should have closed onto the surface

    # The surface keeps the outward side it had: the viewport and the next Extrude go by it.
    placed = shape_index(result, TopAbs_FACE)
    turned = set()
    for number, piece in enumerate(kept):
        sewn = sewing.ModifiedSubShape(piece)
        found = placed.FindIndex(sewn)
        if not found:
            continue
        turned.add(face_sense(placed.FindKey(found))[1].Dot(face_sense(piece)[1]) < 0)
    if len(turned) > 1:
        raise ValueError(refused)
    if turned == {True}:
        result = result.Reversed()

    # Merge walls that carry on a neighbouring face. Every edge between two faces the surface already had stays:
    # lines drawn or split on it are not to be wiped.
    unifier = ShapeUpgrade_UnifySameDomain(result, True, True, False)
    unifier.SetSafeInputMode(True)
    owners, old_edges = {}, collection_type("shape_index")()
    for edge in unique_shapes(base, TopAbs_EDGE):
        for image in list(operation.Modified(edge)) or [edge]:
            old_edges.Add(image)
    for piece in kept[:survivors]:
        for edge in unique_shapes(piece, TopAbs_EDGE):
            number = old_edges.FindIndex(edge)
            owners[number] = owners.get(number, 0) + 1
    placed_edges = shape_index(result, TopAbs_EDGE)
    for number, count in owners.items():
        if not number:
            continue   # made by this extrusion
        edge = sewing.ModifiedSubShape(old_edges.FindKey(number))
        if count > 1 and placed_edges.Contains(edge):
            unifier.KeepShape(edge)
    try:
        unifier.Build()
        merged = unifier.Shape()
        if (not merged.IsNull() and is_valid(merged)
                and math.isclose(face_area(merged), face_area(result), rel_tol=1e-7, abs_tol=1e-6)):
            result = merged
    except RuntimeError:
        pass
    if not is_valid(result):
        raise ValueError(refused)
    return result


def region_solve(constraints):
    """The shortest move p with v·p = value for every (unit vector v, value) constraint: a vertex shared by faces
    that each move along their own normal gets a mitred corner (Blender's Extrude Faces Along Normals); the
    in-plane rows of outline edges tilt (Taper) or pull in (Inset) the walls."""
    from OCP.gp import gp_Vec

    unique = []
    for vector, value in constraints:
        for index, (other, known, count) in enumerate(unique):
            if vector.Dot(other) > 1 - 1e-9:
                unique[index] = (other, known + value, count + 1)
                break
        else:
            unique.append((vector, value, 1))
    rows = [(vector, value / count) for vector, value, count in unique]
    if len(rows) >= 3:
        # Normal equations NᵀN p = Nᵀb: exact for three planes, least squares past that.
        gram = [[sum(v.Coord(i + 1) * v.Coord(j + 1) for v, _ in rows) for j in range(3)] for i in range(3)]
        rhs = [sum(v.Coord(i + 1) * b for v, b in rows) for i in range(3)]

        def det(m):
            return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
                    - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                    + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))

        full = det(gram)
        if abs(full) > 1e-9:
            return gp_Vec(*(det([[rhs[r] if c == column else gram[r][c] for c in range(3)] for r in range(3)]) / full
                            for column in range(3)))
        # All rows in one plane (faces round a common axis): keep the two most different ones.
        rows = list(min(((a, b) for i, a in enumerate(rows) for b in rows[i + 1:]),
                        key=lambda pair: pair[0][0].Dot(pair[1][0])))
    if len(rows) == 1:
        return rows[0][0].Multiplied(rows[0][1])
    (a, x), (b, y) = rows
    c = a.Dot(b)
    if 1 - c * c < 1e-12:
        return a.Multiplied(x)
    # p = s·a + t·b with a·p = x, b·p = y.
    s = (x - c * y) / (1 - c * c)
    t = (y - c * x) / (1 - c * c)
    return a.Multiplied(s).Added(b.Multiplied(t))


def region_displacement(normals, distance):
    return region_solve([(normal, distance) for normal in normals])


def region_direction(faces):
    """The direction a set of faces faces as a whole: the sum of their vector areas (normal times area)."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Plane
    from OCP.gp import gp_Vec

    total = gp_Vec()
    for face in faces:
        if BRepAdaptor_Surface(face).GetType() == GeomAbs_Plane:
            total.Add(face_plane(face)[1].Normalized().Multiplied(face_area(face)))
        else:
            total.Add(extrusion_normal(face).Multiplied(face_area(face)))
    if total.Magnitude() < 1e-9:
        raise ValueError("These faces point in opposite directions and have no common direction to extrude along.")
    return total.Normalized()


def surface_kind(face):
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Plane

    return "Plane" if BRepAdaptor_Surface(face).GetType() == GeomAbs_Plane else "Curved"


def region_groups(source, indices):
    """The selected faces split into groups joined by shared edges."""
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp

    edges = collection_type("shape_index")()
    TopExp.MapShapes_s(source, TopAbs_EDGE, edges)
    face_edges = {}
    for index in indices:
        face_edges[index] = {edges.FindIndex(edge) for edge in unique_shapes(face_at(source, index), TopAbs_EDGE)}
    groups = []
    for index in indices:
        joined = [group for group in groups if any(face_edges[index] & face_edges[other] for other in group)]
        merged = [index]
        for group in joined:
            merged.extend(group)
            groups.remove(group)
        groups.append(merged)
    return [sorted(group, key=list(indices).index) for group in groups]


def region_prism(source, indices, distances, taper=0.0, inset=0.0):
    """One solid for adjacent flat faces extruded together, each along its own normal by its own distance
    (`distances`: face index -> mm), with shared side walls and mitred joins where the faces meet. `taper`
    (degrees) tilts the outline walls inward (outward when negative); `inset` (mm) pulls the extrusion's foot in
    from the outline, leaving a ledge."""
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon,
                                    BRepBuilderAPI_MakeVertex, BRepBuilderAPI_Transform)
    from OCP.BRepFill import BRepFill
    from OCP.BRepLib import BRepLib
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.GeomAbs import GeomAbs_Line
    from OCP.Geom import Geom_Plane
    from OCP.ShapeFix import ShapeFix_Face
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FORWARD, TopAbs_SOLID, TopAbs_VERTEX, TopAbs_WIRE
    from OCP.TopExp import TopExp, TopExp_Explorer
    from OCP.TopoDS import TopoDS_Face, TopoDS_Vertex, TopoDS_Wire
    from OCP.gp import gp_Trsf, gp_Vec

    faces = {index: face_at(source, index) for index in indices}
    normals = {}
    for index, face in faces.items():
        try:
            normals[index] = face_plane(face)[1].Normalized()
        except ValueError:
            raise ValueError("Region extrude works on flat faces.") from None
    vertex_map, edge_map = collection_type("shape_index")(), collection_type("shape_index")()
    TopExp.MapShapes_s(source, TopAbs_VERTEX, vertex_map)
    TopExp.MapShapes_s(source, TopAbs_EDGE, edge_map)
    point = {}

    def location(key):
        if key not in point:
            point[key] = BRep_Tool.Pnt_s(shape_cast("Vertex")(vertex_map.FindKey(key)))
        return point[key]

    def ends(edge):
        first, last = TopoDS_Vertex(), TopoDS_Vertex()
        TopExp.Vertices_s(shape_cast("Edge")(edge.Oriented(TopAbs_FORWARD)), first, last)
        return vertex_map.FindIndex(first), vertex_map.FindIndex(last)

    vertex_faces, edge_faces, oriented = {}, {}, {}
    for index, face in faces.items():
        for vertex in unique_shapes(face, TopAbs_VERTEX):
            vertex_faces.setdefault(vertex_map.FindIndex(vertex), []).append(index)
        explorer = TopExp_Explorer(face, TopAbs_EDGE)
        while explorer.More():
            key = edge_map.FindIndex(explorer.Current())
            if index not in edge_faces.setdefault(key, []):
                edge_faces[key].append(index)
                oriented[key] = shape_cast("Edge")(explorer.Current())
            explorer.Next()
    outline = {key for key, owners in edge_faces.items() if len(owners) == 1}
    slope = math.tan(math.radians(taper))
    shaped = abs(slope) > 1e-12 or abs(inset) > 1e-12
    # Outline edges: their inward direction in their face's plane (the face lies to the left of its oriented
    # boundary, seen from the outward normal).
    inward, vertex_outline = {}, {}
    if shaped:
        for key in outline:
            edge = oriented[key]
            if BRepAdaptor_Curve(edge).GetType() != GeomAbs_Line:
                raise ValueError("Taper and Inset need straight outline edges for now.")
            start = BRep_Tool.Pnt_s(TopExp.FirstVertex_s(edge, True))
            end = BRep_Tool.Pnt_s(TopExp.LastVertex_s(edge, True))
            owner = edge_faces[key][0]
            inward[key] = normals[owner].Crossed(gp_Vec(start, end)).Normalized()
            for vertex in ends(edge):
                vertex_outline.setdefault(vertex, []).append(key)

    def move(key, top):
        rows = [(normals[index], distances[index] if top else 0.0) for index in vertex_faces[key]]
        for edge in vertex_outline.get(key, ()):
            owner = edge_faces[edge][0]
            rows.append((inward[edge], inset + (abs(distances[owner]) * slope if top else 0.0)))
        return region_solve(rows)

    layers = []
    for top in (False, True):
        if not top and not shaped:
            layers.append(None)
            continue
        moves = {key: move(key, top) for key in vertex_faces}
        vertices = {key: BRepBuilderAPI_MakeVertex(location(key).Translated(shift)).Vertex()
                    for key, shift in moves.items()}
        edges = {}
        for key in edge_faces:
            edge = shape_cast("Edge")(edge_map.FindKey(key).Oriented(TopAbs_FORWARD))
            first, last = ends(edge)
            start, end = moves[first], moves[last]
            if start.IsEqual(end, 1e-9, 1e-9):
                trsf = gp_Trsf()
                trsf.SetTranslation(start)
                moved = shape_cast("Edge")(BRepBuilderAPI_Transform(edge, trsf, True).Shape())
                adaptor = BRepAdaptor_Curve(moved)
                made = BRepBuilderAPI_MakeEdge(BRep_Tool.Curve_s(moved, 0.0, 0.0), vertices[first], vertices[last],
                                               adaptor.FirstParameter(), adaptor.LastParameter())
            else:
                if BRepAdaptor_Curve(edge).GetType() != GeomAbs_Line:
                    raise ValueError("Region extrude needs straight edges where the faces turn. "
                                     "Switch to Separate for this selection.")
                made = BRepBuilderAPI_MakeEdge(vertices[first], vertices[last])
            if not made.IsDone():
                raise ValueError("Could not build the extruded region's edges.")
            edges[key] = made.Edge()
        layers.append((moves, vertices, edges))

    builder = BRep_Builder()

    def layer_face(face, index, layer, distance):
        _, _, edges = layer
        trsf = gp_Trsf()
        trsf.SetTranslation(normals[index].Multiplied(distance))
        made = TopoDS_Face()
        builder.MakeFace(made, Geom_Plane(face_plane_geometry(face).Transformed(trsf)), 1e-7)
        explorer = TopExp_Explorer(face.Oriented(TopAbs_FORWARD), TopAbs_WIRE)
        while explorer.More():
            wire = TopoDS_Wire()
            builder.MakeWire(wire)
            edge_explorer = TopExp_Explorer(explorer.Current(), TopAbs_EDGE)
            while edge_explorer.More():
                old = edge_explorer.Current()
                builder.Add(wire, edges[edge_map.FindIndex(old)].Oriented(old.Orientation()))
                edge_explorer.Next()
            builder.Add(made, wire.Oriented(explorer.Current().Orientation()))
            explorer.Next()
        fix = ShapeFix_Face(made)
        fix.Perform()
        return shape_cast("Face")(fix.Face()).Oriented(face.Orientation())

    base, top = layers
    shapes = []
    for index, face in faces.items():
        shapes.append(face if base is None else layer_face(face, index, base, 0.0))
        shapes.append(layer_face(face, index, top, distances[index]))

    def base_point(key):
        return location(key) if base is None else location(key).Translated(base[0][key])

    def base_edge(key):
        return shape_cast("Edge")(edge_map.FindKey(key)) if base is None else base[2][key]

    for key in outline:
        edge = shape_cast("Edge")(edge_map.FindKey(key).Oriented(TopAbs_FORWARD))
        first, last = ends(edge)
        bottom = (base_point(first), base_point(last))
        shift = top[0][first].Subtracted(base[0][first] if base else gp_Vec())
        shift_end = top[0][last].Subtracted(base[0][last] if base else gp_Vec())
        if shift.IsEqual(shift_end, 1e-9, 1e-9) and (base is None or BRepAdaptor_Curve(edge).GetType() != GeomAbs_Line):
            shapes.append(BRepPrimAPI_MakePrism(base_edge(key), shift, True).Shape())
            continue
        a, b = bottom
        c, d = (BRep_Tool.Pnt_s(top[1][vertex]) for vertex in (last, first))
        flat = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakePolygon(a, b, c, d, True).Wire(), True)
        shapes.append(flat.Face() if flat.IsDone() else BRepFill.Face_s(base_edge(key), top[2][key]))
    size = max(max(abs(value) for value in distances.values()), 1.0)
    try:
        solid = sew_shapes(shapes, max(1e-6, 1e-7 * size))
    except ValueError:
        solid = None
    if solid is None or solid.ShapeType() != TopAbs_SOLID or not is_valid(solid):
        raise ValueError("Could not extrude these faces as one region. Try a smaller Taper or Inset.")
    BRepLib.OrientClosedSolid_s(shape_cast("Solid")(solid))
    return solid


def outer_solid(solid):
    """The solid without its cavities."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid
    from OCP.BRepClass3d import BRepClass3d
    from OCP.BRepLib import BRepLib

    filled = BRepBuilderAPI_MakeSolid(BRepClass3d.OuterShell_s(shape_cast("Solid")(solid))).Solid()
    BRepLib.OrientClosedSolid_s(filled)
    return filled if is_valid(filled) else None


def region_thick(source, indices, distance):
    """Adjacent faces with curved ones among them (a fillet between two flats) as one region: the faces as an
    open shell, thickened by `distance` along their normals, like Thicken on a surface."""
    from OCP.BRep import BRep_Builder
    from OCP.BRepOffset import BRepOffset_MakeOffset, BRepOffset_Skin
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeThickSolid
    from OCP.GeomAbs import GeomAbs_Arc, GeomAbs_Intersection
    from OCP.ShapeFix import ShapeFix_Shape
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopoDS import TopoDS_Shell

    faces = [face_at(source, index) for index in indices]
    builder, sheet = BRep_Builder(), TopoDS_Shell()
    builder.MakeShell(sheet)
    for face in faces:
        builder.Add(sheet, face)
    expected = abs(distance) * sum(face_area(face) for face in faces)
    # A ring round a cylinder grows without limit outward, and down to half its area times the distance (a third
    # for a ball) where it reaches the axis.
    low, high = .5, 2
    if any(wraps_around(face) for face in faces):
        high = math.inf
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.GeomAbs import GeomAbs_Sphere

        if any(BRepAdaptor_Surface(shape_cast("Face")(face)).GetType() == GeomAbs_Sphere for face in faces):
            low = 1 / 3
    for join in (GeomAbs_Intersection, GeomAbs_Arc, None):
        try:
            if join is None:
                operation = BRepOffsetAPI_MakeThickSolid()
                operation.MakeThickSolidBySimple(sheet, distance)
            else:
                operation = BRepOffset_MakeOffset()
                operation.Initialize(sheet, distance, 1e-6, BRepOffset_Skin, False, False, join, True)
                operation.MakeThickSolid()
            solids = unique_shapes(operation.Shape(), TopAbs_SOLID) if operation.IsDone() else []
            if len(solids) != 1:
                continue
            solid = solids[0]
            if not is_valid(solid):
                fix = ShapeFix_Shape(solid)
                fix.Perform()
                solids = unique_shapes(fix.Shape(), TopAbs_SOLID)
                if len(solids) != 1 or not is_valid(solids[0]):
                    continue
                solid = solids[0]
            volume = solid_volume(solid)
            if not low < abs(volume) / expected < high:
                continue
            return solid if volume > 0 else solid.Reversed()
        except (RuntimeError, ValueError):
            continue
    raise ValueError("Could not extrude these faces as one region at this distance. "
                     "Try a smaller distance or switch to Separate (R).")


def face_plane_geometry(face):
    from OCP.BRepAdaptor import BRepAdaptor_Surface

    return BRepAdaptor_Surface(face).Plane()


def flush_on_base(face, vector, base):
    """(face, vector) moved onto the plane of the base face a sketch region was drawn on. Blender's float32
    matrices leave such a region tilted by ~1e-7 and microns off that face; joined with a fuzzy Boolean, the
    edges round the extrusion then carry ~0.003 mm tolerances, and fillets along them fail at sizes in between
    ones that build (a rectangle on a 9.5 m box: 253 and 600 mm built, 300 mm failed)."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.GeomAbs import GeomAbs_Plane
    from OCP.TopAbs import TopAbs_VERTEX
    from OCP.gp import gp_Ax1, gp_Dir, gp_Trsf, gp_Vec

    surface = BRepAdaptor_Surface(face, False)
    if surface.GetType() != GeomAbs_Plane:
        return face, vector
    normal = surface.Plane().Position().Direction()
    points = [BRep_Tool.Pnt_s(shape_cast("Vertex")(vertex)) for vertex in unique_shapes(face, TopAbs_VERTEX)]
    if not points:
        return face, vector
    bounds = Bnd_Box()
    BRepBndLib.Add_s(base, bounds, False)
    BRepBndLib.Add_s(face, bounds, False)
    reach = max(abs(value) for corner in (bounds.CornerMin(), bounds.CornerMax()) for value in corner.Coord())
    limit = max(BOOLEAN_FUZZ, reach * 2e-6)
    best = None
    for other in shape_faces(base):
        plane_surface = BRepAdaptor_Surface(other, False)
        if plane_surface.GetType() != GeomAbs_Plane:
            continue
        plane = plane_surface.Plane()
        direction = plane.Position().Direction()
        angle = normal.Angle(direction)
        angle = min(angle, math.pi - angle)
        if angle > 1e-5:
            continue
        gap = max(plane.Distance(point) for point in points)
        if gap <= limit and (best is None or gap < best[0]):
            best = gap, plane, direction
    if best is None or best[0] <= 1e-9 and normal.IsParallel(best[2], 1e-12):
        return face, vector
    _, plane, direction = best
    pivot = points[0]
    turn = gp_Trsf()
    target = direction if normal.Dot(direction) > 0 else direction.Reversed()
    if not normal.IsParallel(target, 1e-15):
        axis = normal.Crossed(target)
        turn.SetRotation(gp_Ax1(pivot, gp_Dir(axis.XYZ())), normal.Angle(target))
    moved = pivot.Transformed(turn)
    offset = gp_Vec(plane.Location(), moved).Dot(gp_Vec(direction))
    shift = gp_Trsf()
    shift.SetTranslation(gp_Vec(direction).Multiplied(-offset))
    transform = shift.Multiplied(turn)
    flush = shape_cast("Face")(BRepBuilderAPI_Transform(face, transform, True).Shape())
    return flush, vector.Transformed(turn)


def section_axis(face, surface, origin, end, chord):
    from OCP.BRep import BRep_Tool
    from OCP.GeomAbs import GeomAbs_Cylinder
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.gp import gp_Pnt, gp_Vec

    middle = origin.Translated(chord.Multiplied(0.5))
    if surface.GetType() == GeomAbs_Cylinder:
        cylinder = surface.Cylinder().Axis()
        direction = gp_Vec(cylinder.Direction())
        if abs(chord.Dot(direction)) <= max(1e-6, chord.Magnitude() * 1e-7):
            return direction
        radial = gp_Vec(cylinder.Location(), middle)
        radial.Subtract(direction.Multiplied(radial.Dot(direction)))
        if radial.SquareMagnitude() < 1e-14:
            radial = gp_Vec(cylinder.Location(), origin)
            radial.Subtract(direction.Multiplied(radial.Dot(direction)))
        return chord.Crossed(radial)

    geometry = BRep_Tool.Surface_s(face)
    for target in (middle, origin, end):
        projection = GeomAPI_ProjectPointOnSurf(target, geometry)
        if projection.NbPoints():
            point, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
            surface.D1(*projection.LowerDistanceParameters(), point, du, dv)
            axis = chord.Crossed(du.Crossed(dv))
            if axis.SquareMagnitude() >= 1e-14:
                return axis
    return gp_Vec()


def split_face(request):
    from OCP.Bnd import Bnd_Box
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Splitter
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_Sewing
    from OCP.BRepTools import BRepTools_ReShape
    from OCP.GeomAbs import GeomAbs_Line, GeomAbs_Plane
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
    from OCP.gp import gp_Dir, gp_Pln, gp_Pnt, gp_Vec

    if request.get("loop"):
        return loop_split(request), None
    shape = read_shape(request["brep"])
    face = face_at(shape, request["face"])
    if request.get("surface"):
        return surface_split(shape, face, request["endpoints"]), None
    point, normal = request["plane"]
    origin, axis = gp_Pnt(*point), gp_Vec(*normal)
    if endpoints := request.get("endpoints"):
        edges = shape_index(shape, TopAbs_EDGE)
        boundary = shape_index(face, TopAbs_EDGE)
        points = []
        for index, position in endpoints:
            if index == 0:  # A curved face can end at its visible silhouette.
                points.append(gp_Pnt(*position))
                continue
            if not 1 <= index <= edges.Extent() or not boundary.Contains(edges.FindKey(index)):
                raise ValueError("The selected edge is no longer on the face boundary.")
            points.append(closest_edge_point(shape_cast("Edge")(edges.FindKey(index)), position))
        origin, end = points
        chord = gp_Vec(origin, end)
        if chord.SquareMagnitude() < 1e-14:
            raise ValueError("Pick two distinct points across the selected face.")
        surface = BRepAdaptor_Surface(face)
        if surface.GetType() == GeomAbs_Plane:
            if guide := request.get("guide_edge"):
                if not 1 <= guide <= edges.Extent() or not boundary.Contains(edges.FindKey(guide)):
                    raise ValueError("The reference edge is no longer on the face boundary.")
                curve = BRepAdaptor_Curve(shape_cast("Edge")(edges.FindKey(guide)))
                if curve.GetType() != GeomAbs_Line:
                    raise ValueError("Choose a straight reference edge to align the cut.")
                chord = gp_Vec(curve.Line().Direction())
            axis = chord.Crossed(gp_Vec(surface.Plane().Axis().Direction()))
        elif request.get("section"):
            axis = section_axis(face, surface, origin, end, chord)
        else:
            chord.Normalize()
            axis = axis.Subtracted(chord.Multiplied(axis.Dot(chord)))
    if axis.SquareMagnitude() < 1e-14:
        raise ValueError("The cutting plane could not be determined.")
    normal = gp_Dir(axis)

    bounds = Bnd_Box()
    BRepBndLib.Add_s(face, bounds, False)
    if bounds.IsVoid() or bounds.IsOpen():
        raise ValueError("The selected face has no finite boundary.")
    limits = (*bounds.CornerMin().Coord(), *bounds.CornerMax().Coord())
    center = gp_Pnt(*((limits[i] + limits[i + 3]) / 2 for i in range(3)))
    # Center the finite tool on the face even when a legacy cut uses the eye as its origin.
    on_plane = center.Translated(gp_Vec(normal).Multiplied(gp_Vec(center, origin).Dot(gp_Vec(normal))))
    extent = max(math.sqrt(bounds.SquareExtent()), 0.001)
    tool = BRepBuilderAPI_MakeFace(gp_Pln(on_plane, normal), -extent, extent, -extent, extent).Face()
    arguments, tools = collection_type("shape_list")(), collection_type("shape_list")()
    arguments.Append(face)
    tools.Append(tool)
    split = BRepAlgoAPI_Splitter()
    split.SetArguments(arguments)
    split.SetTools(tools)
    split.Build()
    if not split.IsDone() or split.Modified(face).Size() < 2:
        raise ValueError("The cut must cross the selected face between its boundaries.")
    pieces = list(split.Modified(face))
    if request.get("single_cut") and len(pieces) != 2:
        raise ValueError("This line crosses the face more than once. Pick a different cut.")

    # Restore shared edges on adjacent faces without dividing those faces.
    shell = next((item for item in unique_shapes(shape, TopAbs_SHELL)
                  if shape_index(item, TopAbs_FACE).Contains(face)), None)
    replacement = split.Shape()
    if shell is not None:
        sewing = BRepBuilderAPI_Sewing(1e-6)
        original_faces = list(shape_faces(shell))
        for other in original_faces:
            if not other.IsSame(face):
                sewing.Add(other)
        for piece in pieces:
            sewing.Add(piece)
        sewing.Perform()
        replacement = sewing.SewedShape()
        if (replacement.IsNull() or replacement.ShapeType() != TopAbs_SHELL
                or sewing.NbMultipleEdges()
                or len(list(shape_faces(replacement))) != len(original_faces) + len(pieces) - 1):
            raise ValueError("Could not reconnect the split face to its neighboring faces.")
        if shell.Closed() and not replacement.Closed():
            raise ValueError("The split could not preserve the closed body.")
    original = shell if shell is not None else face
    if shape.IsSame(original):
        result = replacement
    else:
        edit = BRepTools_ReShape()
        edit.Replace(original, replacement)
        result = edit.Apply(shape)
    if (len(unique_shapes(result, TopAbs_SOLID)) != len(unique_shapes(shape, TopAbs_SOLID))
            or len(list(shape_faces(result))) != len(list(shape_faces(shape))) + len(pieces) - 1):
        raise ValueError("The split could not preserve the surrounding CAD geometry.")
    return result, [[origin.X(), origin.Y(), origin.Z()], [normal.X(), normal.Y(), normal.Z()]]



# ---------------------------------------------------------------------------------------------------------
# Loop Split (Ctrl+R): Blender's loop cut on a B-rep. The hovered edge picks a ring of four-sided faces:
# each face is entered through one side and left through the opposite one, into the face across that side,
# until the ring closes or meets a face that is not four-sided. Each face is cut by a line that is straight
# in the face's UV space, from the entry point to the point at the same fraction of the opposite side, so
# the cuts follow planes, fillets and Loft sheets alike and meet edge to edge across the ring.

LOOP_CORNER_ANGLE = math.radians(35)   # a turn of the boundary sharper than this starts a new side
LOOP_MAX_FACES = 400


def wire_sides(face):
    """The face's outer wire as sides split at corners, in wire order: [[(edge, reversed), ...], ...].

    Edges that meet smoothly (a line running into a tangent arc) stay on one side. None when the face is not
    bounded by sides at all. Holes are not looked at: a cut that runs into one fails the split's check."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.gp import gp_Pnt, gp_Vec

    wire = BRepTools.OuterWire_s(face)
    if wire.IsNull():
        return None
    explorer = BRepTools_WireExplorer(wire, face)
    items = []
    while explorer.More():
        edge = explorer.Current()
        if not BRep_Tool.Degenerated_s(edge):
            items.append((edge, explorer.Orientation() == TopAbs_REVERSED))
        explorer.Next()
    if len(items) < 2:
        return None

    def tangent(edge, reversed_, at_end):
        curve = BRepAdaptor_Curve(edge)
        first, last = curve.FirstParameter(), curve.LastParameter()
        parameter = (first if reversed_ else last) if at_end else (last if reversed_ else first)
        point, vector = gp_Pnt(), gp_Vec()
        curve.D1(parameter, point, vector)
        if vector.Magnitude() < 1e-12:
            step = (last - first) * 1e-3 * (-1 if (parameter == last) else 1)
            other = curve.Value(parameter + step)
            vector = gp_Vec(point, other) if step > 0 else gp_Vec(other, point)
        if reversed_:
            vector.Reverse()
        return vector

    corners = []
    for number, (edge, reversed_) in enumerate(items):
        following, following_reversed = items[(number + 1) % len(items)]
        out, into = tangent(edge, reversed_, True), tangent(following, following_reversed, False)
        sharp = (out.Magnitude() < 1e-12 or into.Magnitude() < 1e-12 or out.Angle(into) > LOOP_CORNER_ANGLE
                 or following.IsSame(edge))   # a seam: the same edge both ways round a closed face
        corners.append(sharp)
    if not any(corners):
        return None
    start = corners.index(True) + 1
    sides, current = [], []
    for step in range(len(items)):
        number = (start + step) % len(items)
        current.append(items[number])
        if corners[number]:
            sides.append(current)
            current = []
    return sides


def side_length(side):
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GCPnts import GCPnts_AbscissaPoint

    return [GCPnts_AbscissaPoint.Length_s(BRepAdaptor_Curve(edge)) for edge, _ in side]


def side_point(side, fraction):
    """(edge, parameter) at `fraction` of the side's length, in wire order."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GCPnts import GCPnts_AbscissaPoint

    lengths = side_length(side)
    target = max(0.0, min(1.0, fraction)) * sum(lengths)
    for (edge, reversed_), length in zip(side, lengths):
        if target <= length + 1e-12 or edge is side[-1][0]:
            curve = BRepAdaptor_Curve(edge)
            first, last = curve.FirstParameter(), curve.LastParameter()
            along = min(target, length)
            start = last if reversed_ else first
            return edge, GCPnts_AbscissaPoint(curve, -along if reversed_ else along, start).Parameter()
        target -= length
    raise ValueError("Could not place the loop on a face side.")


def side_fraction(side, edge, parameter):
    """Fraction of the side's length, in wire order, at `parameter` of one of its edges."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GCPnts import GCPnts_AbscissaPoint

    lengths = side_length(side)
    before = 0.0
    for (item, reversed_), length in zip(side, lengths):
        if item.IsSame(edge):
            curve = BRepAdaptor_Curve(item)
            first, last = curve.FirstParameter(), curve.LastParameter()
            parameter = min(max(parameter, first), last)
            along = GCPnts_AbscissaPoint.Length_s(curve, last, parameter) if reversed_ else \
                GCPnts_AbscissaPoint.Length_s(curve, first, parameter)
            return (before + abs(along)) / max(sum(lengths), 1e-12)
        before += length
    raise ValueError("The loop lost its way round a face.")


def side_holding(sides, edge):
    for number, side in enumerate(sides):
        if any(item.IsSame(edge) for item, _ in side):
            return number
    return None


class LoopTopology:
    """Faces, sides and edge neighbours of a body, for tracing loops across it."""

    def __init__(self, shape, limit_faces=None):
        from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
        from OCP.TopExp import TopExp

        self.adjacency = collection_type("shape_adjacency")()
        TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, self.adjacency)
        self.limit = limit_faces
        self._sides = []

    def sides(self, face):
        for known, sides in self._sides:
            if known.IsSame(face):
                return sides
        sides = wire_sides(face)
        self._sides.append((face, sides))
        return sides

    def faces_of(self, edge):
        found = []
        if self.adjacency.Contains(edge):
            for face in self.adjacency.FindFromKey(edge):
                if not any(face.IsSame(seen) for seen in found):
                    found.append(shape_cast("Face")(face))
        return found

    def crossable(self, face):
        sides = self.sides(face)
        return (sides is not None and len(sides) == 4
                and (self.limit is None or any(face.IsSame(item) for item in self.limit)))

    def start(self, edge):
        """(start edge, faces to walk into from it). A rim of a closed face (a cylinder's side) gives its seam:
        a cut from rim to rim would not divide that face, a loop round it across the seam does."""
        from OCP.BRep import BRep_Tool

        faces = self.faces_of(edge)
        if not faces:
            raise ValueError("The edge is not on a face of this body.")
        for face in faces:
            sides = self.sides(face)
            entry = side_holding(sides, edge) if sides is not None and len(sides) == 4 else None
            if entry is None:
                continue
            across = sides[(entry + 1) % 4], sides[(entry + 3) % 4]
            if (all(len(side) == 1 for side in across) and across[0][0][0].IsSame(across[1][0][0])
                    and all(len(sides[number]) == 1 and BRep_Tool.IsClosed_s(sides[number][0][0])
                            for number in (entry, (entry + 2) % 4))):
                seam = shape_cast("Edge")(across[0][0][0])
                return seam, self.faces_of(seam)
        return edge, faces

    def trace(self, face, edge, parameter, start_edge):
        """Cuts [(face, start, end)] from the point on `edge` across `face` and on round the ring, each end an
        (edge as the face's wire holds it, parameter); and whether the loop came back to its start edge."""
        cuts = []
        at = edge, parameter
        while len(cuts) < LOOP_MAX_FACES:
            if not self.crossable(face) or any(face.IsSame(seen) for seen, _, _ in cuts):
                return cuts, False
            sides = self.sides(face)
            entry = side_holding(sides, at[0])
            if entry is None:
                return cuts, False
            exit_ = sides[(entry + 2) % 4]
            # The entry edge as this face's wire holds it: a seam has a surface curve for each side.
            start = next(item for item, _ in sides[entry] if item.IsSame(at[0])), at[1]
            if any(item.IsSame(start_edge) for item, _ in exit_):
                # Back at the start (or across a cylinder's seam to itself): close exactly where the loop
                # began, through the start edge's surface curve on this side.
                cuts.append((face, start, (next(item for item, _ in exit_ if item.IsSame(start_edge)), parameter)))
                return cuts, True
            # Opposite sides run opposite ways round the wire: the same fraction from the far corner.
            end = side_point(exit_, 1 - side_fraction(sides[entry], *start))
            cuts.append((face, start, end))
            # On into the face across the edge the point lands on (a side can meet several faces).
            across = [item for item in self.faces_of(end[0]) if not item.IsSame(face)]
            if len(across) != 1:   # an open sheet's border
                return cuts, False
            face, at = across[0], end
        raise ValueError("The loop crosses too many faces.")


def face_uv(face, at):
    """UV of a loop point on `face`: (edge as this face's wire holds it, parameter), or a 3D gp_Pnt."""
    from OCP.BRep import BRep_Tool
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.gp import gp_Pnt2d

    if isinstance(at, tuple):
        edge, parameter = at
        curve = BRep_Tool.CurveOnSurface_s(edge, face, 0.0, 0.0)
        if curve is None:
            raise ValueError("A face of the cut has no surface curve on its side.")
        return curve.Value(parameter)
    projection = GeomAPI_ProjectPointOnSurf(at, BRep_Tool.Surface_s(face))
    if not projection.NbPoints():
        raise ValueError("Could not place the cut on the face.")
    return gp_Pnt2d(*projection.LowerDistanceParameters())


def loop_cut_curve(face, start, end):
    """An edge on `face` from `start` to `end` (see face_uv) that is straight in the face's UV space:
    a straight line on a plane, an exact circle or rule on a cylinder, an iso-curve on a Loft sheet."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCP.BRepLib import BRepLib
    from OCP.Geom import Geom_TrimmedCurve
    from OCP.Geom2d import Geom2d_Line, Geom2d_TrimmedCurve
    from OCP.GeomAbs import GeomAbs_Plane
    from OCP.gp import gp_Dir2d

    uv = [face_uv(face, start), face_uv(face, end)]
    if uv[0].Distance(uv[1]) < 1e-9:
        raise ValueError("The cut collapses to a point on a face.")
    surface = BRep_Tool.Surface_s(face)
    adaptor = BRepAdaptor_Surface(face)
    points = [adaptor.Value(p.X(), p.Y()) for p in uv]
    if adaptor.GetType() == GeomAbs_Plane:
        return BRepBuilderAPI_MakeEdge(points[0], points[1]).Edge()
    (u1, v1), (u2, v2) = (p.Coord() for p in uv)
    scale = max(abs(u2 - u1), abs(v2 - v1), 1.0)
    if min(abs(u2 - u1), abs(v2 - v1)) <= 1e-9 * scale:
        # Iso-lines stay exact: a circle round a cylinder, a straight rule along it.
        if abs(u2 - u1) <= abs(v2 - v1):
            curve, a, b = surface.UIso((u1 + u2) / 2), v1, v2
        else:
            curve, a, b = surface.VIso((v1 + v2) / 2), u1, u2
        made = BRepBuilderAPI_MakeEdge(Geom_TrimmedCurve(curve, min(a, b), max(a, b)))
        if made.IsDone():
            return made.Edge()
    direction = gp_Dir2d(u2 - u1, v2 - v1)
    segment = Geom2d_TrimmedCurve(Geom2d_Line(uv[0], direction), 0.0, uv[0].Distance(uv[1]))
    edge = BRepBuilderAPI_MakeEdge(segment, surface).Edge()
    BRepLib.BuildCurves3d_s(edge, 1e-6)
    return edge


def sampled_edge(edge, count):
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GeomAbs import GeomAbs_Line

    curve = BRepAdaptor_Curve(edge)
    first, last = curve.FirstParameter(), curve.LastParameter()
    count = 2 if curve.GetType() == GeomAbs_Line else count
    return [list(curve.Value(first + (last - first) * k / (count - 1)).Coord()) for k in range(count)]


def loop_paths(shape, request):
    """The loop's cuts: ([[(face, cut edge), ...] per fraction], whether it closes, faces it crosses)."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GCPnts import GCPnts_AbscissaPoint
    from OCP.TopAbs import TopAbs_EDGE

    edges = shape_index(shape, TopAbs_EDGE)
    number = request["edge"]
    if not 1 <= number <= edges.Extent():
        raise ValueError("The loop edge is no longer on the body.")
    limit = None
    if faces := request.get("faces"):
        all_faces = list(shape_faces(shape))
        limit = [all_faces[index - 1] for index in faces if 1 <= index <= len(all_faces)]
        if not limit:
            raise ValueError("None of the selected faces is on the body.")
    topology = LoopTopology(shape, limit)
    edge, starts = topology.start(shape_cast("Edge")(edges.FindKey(number)))
    fractions = sorted({min(max(float(value), 0.0), 1.0) for value in request["fractions"]})
    if not fractions or fractions[0] <= 1e-6 or fractions[-1] >= 1 - 1e-6:
        raise ValueError("Keep the loop inside the faces, away from their corners.")
    curve = BRepAdaptor_Curve(edge)
    low = curve.FirstParameter()
    length = GCPnts_AbscissaPoint.Length_s(curve)
    lines, closed, crossed = [], False, []
    for fraction in fractions:
        # Fractions run along the hovered edge's own direction.
        parameter = GCPnts_AbscissaPoint(curve, fraction * length, low).Parameter()
        line = []
        for number, face in enumerate(starts[:2]):
            cuts, closed = topology.trace(face, edge, parameter, edge)
            line.extend(cuts)
            if closed:   # round the ring and back: the other way is the same loop
                break
        if not line:
            raise ValueError("No four-sided face meets this edge, so there is no loop to cut."
                             if limit is None else "The loop does not cross the selected faces here.")
        lines.append([(face, loop_cut_curve(face, start, end), start[0], end[0]) for face, start, end in line])
        crossed.extend(face for face, _, _ in line if not any(face.IsSame(seen) for seen in crossed))
    return lines, closed, crossed


def loop_split(request):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeWire
    from OCP.BRepFeat import BRepFeat_SplitShape

    shape = read_shape(request["brep"])
    lines, _, _ = loop_paths(shape, request)
    split = BRepFeat_SplitShape(shape)
    for line in lines:
        # One wire per loop, so neighbouring cuts share their vertex on the edge between their faces.
        wire = BRepBuilderAPI_MakeWire()
        for face, cut, _, _ in line:
            wire.Add(cut)
            if not wire.IsDone():
                raise ValueError("The loop's cuts do not meet across the faces' edges.")
            split.Add(wire.Edge(), face)
    split.Build()
    if not split.IsDone():
        raise ValueError("Open CASCADE could not split the faces along this loop.")
    result = split.Shape()
    expected = len(list(shape_faces(shape))) + sum(len(line) for line in lines)
    if len(list(shape_faces(result))) != expected or not is_valid(result):
        raise ValueError("The loop could not split every face it crosses. Try another position.")
    return result


LOOP_PREVIEW_ROWS = 33
LOOP_PREVIEW_POINTS = 25


def loop_preview(request):
    """Rows of preview lines at evenly spaced fractions along the start edge, for the Ctrl+R hover and slide:
    the viewport draws (and blends between) these instead of asking the engine on every mouse move. A row
    whose loop cannot be traced (it hits a corner) is left out."""
    shape = read_shape(request["brep"])
    count = request.get("rows", LOOP_PREVIEW_ROWS)
    from OCP.TopAbs import TopAbs_EDGE

    edge_numbers = shape_index(shape, TopAbs_EDGE)
    face_list = list(shape_faces(shape))

    def face_number(face):
        return next((number for number, item in enumerate(face_list, 1) if item.IsSame(face)), 0)

    fractions, rows, row_faces, ring_edges, closed, crossed, error = [], [], [], set(), False, 0, None
    for fraction in ((k + 1) / (count + 1) for k in range(count)):
        try:
            lines, row_closed, faces = loop_paths(shape, {**request, "fractions": [fraction]})
        except ValueError as problem:
            error = problem
            continue
        fractions.append(fraction)
        rows.append([sampled_edge(cut, LOOP_PREVIEW_POINTS) for _, cut, _, _ in lines[0]])
        # Which face each line crosses (the viewport follows the pointer on the hovered face's line), and the
        # edges the ring crosses (hovering any of them keeps this ring instead of starting another).
        row_faces.append([face_number(face) for face, _, _, _ in lines[0]])
        ring_edges.update(edge_numbers.FindIndex(item) for _, _, start, end in lines[0] for item in (start, end))
        closed = closed or row_closed
        crossed = max(crossed, len(faces))
    if not rows:
        raise error
    return {"fractions": fractions, "closed": closed, "faces": crossed, "rows": rows, "row_faces": row_faces,
            "edges": sorted(ring_edges - {0})}


def surface_split(shape, face, endpoints):
    """Split one face by a line drawn on its surface (straight in UV) between two boundary points."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.BRepFeat import BRepFeat_SplitShape
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.TopAbs import TopAbs_WIRE
    from OCP.gp import gp_Pnt

    boundary = []
    for wire in unique_shapes(face, TopAbs_WIRE):
        explorer = BRepTools_WireExplorer(shape_cast("Wire")(wire), face)
        while explorer.More():
            boundary.append(explorer.Current())
            explorer.Next()
    ends = []
    for _, position in endpoints:
        # The nearest boundary edge, not the stored index: History rebuilds can renumber edges.
        target = BRepBuilderAPI_MakeVertex(gp_Pnt(*position)).Vertex()
        best = None
        for edge in boundary:
            distance = BRepExtrema_DistShapeShape(target, edge)
            if distance.IsDone() and distance.NbSolution() and (best is None or distance.Value() < best[0]):
                if "OnEdge" in str(distance.SupportTypeShape2(1)):
                    parameter = distance.ParOnEdgeS2(1)[0]
                else:   # nearest at a vertex: the edge end it is
                    first, last = BRep_Tool.Range_s(edge)
                    vertex = BRep_Tool.Pnt_s(shape_cast("Vertex")(distance.SupportOnShape2(1)))
                    curve = BRepAdaptor_Curve(edge)
                    parameter = first if curve.Value(first).Distance(vertex) <= curve.Value(last).Distance(vertex) else last
                best = distance.Value(), edge, parameter
        if best is None:
            raise ValueError("Could not find the face boundary for the cut.")
        ends.append((best[1], best[2]))
    cut = loop_cut_curve(face, *ends)
    split = BRepFeat_SplitShape(shape)
    split.Add(cut, face)
    split.Build()
    if not split.IsDone():
        raise ValueError("Open CASCADE could not split the face along this line.")
    result = split.Shape()
    if len(list(shape_faces(result))) != len(list(shape_faces(shape))) + 1 or not is_valid(result):
        raise ValueError("The line leaves the face between its ends. Pick other points or use View.")
    return result


def dissolve_edges(request):
    """Remove cut edges: each selected edge must part two faces of one surface (a Split Face or Loop Split cut,
    a plane cut across a box side, a cut across a Loft patch). Those two faces become one again and the body
    keeps its shape; every other edge stays as it is."""
    from OCP.BRep import BRep_Tool
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    from OCP.TopAbs import TopAbs_EDGE

    shape = read_shape(request["brep"])
    edges = unique_shapes(shape, TopAbs_EDGE)
    numbers = list(dict.fromkeys([request["edge"], *request.get("edges", ())]))
    if any(not 1 <= number <= len(edges) for number in numbers):
        raise ValueError("The selected edge is no longer available.")
    chosen = [shape_cast("Edge")(edges[number - 1]) for number in numbers]
    adjacency = edge_adjacency(shape)
    for number, edge in zip(numbers, chosen):
        faces = adjacency.FindFromKey(edge).Size() if adjacency.Contains(edge) else 0
        if faces == 1 and BRep_Tool.IsClosed_s(edge, shape_cast("Face")(adjacency.FindFromKey(edge).First())):
            raise ValueError(f"Edge {number} is the seam of a round face, not a cut: there is nothing to remove.")
        if faces != 2:
            raise ValueError(f"Edge {number} is an open boundary edge: only an edge between two faces can be removed.")
    # One edge at a time: Open CASCADE will not join all the pieces of a closed surface (a Loft side cut on two
    # sides) in one go, but joins them one cut after another.
    result = shape
    for edge in chosen:
        present = unique_shapes(result, TopAbs_EDGE)
        if not any(edge.IsSame(item) for item in present):
            continue
        keep = collection_type("shape_map")()
        for item in present:
            if not item.IsSame(edge):
                keep.Add(item)
        unify = ShapeUpgrade_UnifySameDomain(result, True, True, False)
        unify.KeepShapes(keep)
        unify.Build()
        result = unify.Shape()
    left = shape_index(result, TopAbs_EDGE)
    remaining = edge_adjacency(result)

    def seam(edge):
        # Joining every piece of a closed surface (a Loft side cut on both sides) needs one seam: an edge kept
        # as that seam is hidden like any seam.
        return (remaining.Contains(edge) and remaining.FindFromKey(edge).Size() == 1
                and BRep_Tool.IsClosed_s(edge, shape_cast("Face")(remaining.FindFromKey(edge).First())))

    stuck = [number for number, edge in zip(numbers, chosen) if left.Contains(edge) and not seam(edge)]
    if stuck:
        label = f"Edge {stuck[0]}" if len(stuck) == 1 else f"Edges {', '.join(map(str, stuck))}"
        raise ValueError(f"{label} cannot be removed without changing the body: only a cut across one surface "
                         "can go (on a surface closed all the way round, like a Loft side, the last cut stays as "
                         "its seam).")
    if not is_valid(result):
        raise ValueError("Open CASCADE could not join the faces at the removed edges.")
    return result


def remove_face(request):
    from OCP.BRep import BRep_Builder
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
    from OCP.TopoDS import TopoDS_Compound, TopoDS_Shell

    shape = read_shape(request["brep"])
    numbers = list(dict.fromkeys([request["face"], *request.get("faces", ())]))
    removed_faces = [face_at(shape, number) for number in numbers]

    def is_removed(face):
        return any(face.IsSame(other) for other in removed_faces)

    builder = BRep_Builder()
    result = TopoDS_Compound()
    builder.MakeCompound(result)
    unaffected = [solid for solid in unique_shapes(shape, TopAbs_SOLID)
                  if not any(shape_index(solid, TopAbs_FACE).Contains(face) for face in removed_faces)]
    preserved_shells = [shell for solid in unaffected for shell in unique_shapes(solid, TopAbs_SHELL)]
    for solid in unaffected:
        builder.Add(result, solid)
    contained = []
    for source in unique_shapes(shape, TopAbs_SHELL):
        faces = unique_shapes(source, TopAbs_FACE)
        contained.append(shape_index(source, TopAbs_FACE))
        if any(source.IsSame(shell) for shell in preserved_shells):
            continue
        if not any(is_removed(face) for face in faces):
            builder.Add(result, source)
            continue
        # Without the faces the shell may fall apart (a Patch joined between two bodies): one shell per piece,
        # since a shell whose faces do not connect is invalid.
        kept = [face for face in faces if not is_removed(face)]
        for piece in (connected_faces(kept) if kept else ()):
            shell = TopoDS_Shell()
            builder.MakeShell(shell)
            for face in piece:
                builder.Add(shell, face)
            builder.Add(result, shell)
    for face in shape_faces(shape):
        if not is_removed(face) and not any(index.Contains(face) for index in contained):
            builder.Add(result, face)
    if not result.NbChildren():
        raise ValueError("Removing this face would leave no surface. Delete the CAD object instead.")
    return result


def connected_faces(faces):
    """`faces` split into groups that share edges."""
    from OCP.BRep import BRep_Builder
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS_Compound

    builder = BRep_Builder()
    compound = TopoDS_Compound()
    builder.MakeCompound(compound)
    for face in faces:
        builder.Add(compound, face)
    numbers = shape_index(compound, TopAbs_FACE)
    adjacency = collection_type("shape_adjacency")()
    TopExp.MapShapesAndUniqueAncestors_s(compound, TopAbs_EDGE, TopAbs_FACE, adjacency, False)
    group = list(range(numbers.Extent() + 1))

    def root(i):
        while group[i] != i:
            group[i] = group[group[i]]
            i = group[i]
        return i

    for position in range(1, adjacency.Extent() + 1):
        touching = [numbers.FindIndex(face) for face in adjacency.FindFromIndex(position)]
        for other in touching[1:]:
            group[root(other)] = root(touching[0])
    pieces = {}
    for number in range(1, numbers.Extent() + 1):
        pieces.setdefault(root(number), []).append(shape_cast("Face")(numbers.FindKey(number)))
    return list(pieces.values())


SURFACE_TOLERANCE = 0.001


def loft_edge_chain(shape, edge):
    """The edges of a sheet's side that `edge` lies on: free edges (bordering one face) joined where an inner edge
    meets them or where they join smoothly. A Loft surface is split into a face per section segment, so its side is
    several edges; picking one means all."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_VERTEX
    from OCP.TopExp import TopExp
    from OCP.gp import gp_Pnt, gp_Vec

    faces_of = edge_adjacency(shape)
    vertices = collection_type("shape_adjacency")()
    TopExp.MapShapesAndUniqueAncestors_s(shape, TopAbs_VERTEX, TopAbs_EDGE, vertices, False)

    def face_count(item):
        return faces_of.FindFromKey(item).Extent() if faces_of.Contains(item) else 0

    def leaving(item, vertex):
        curve = BRepAdaptor_Curve(item)
        point = BRep_Tool.Pnt_s(vertex)
        at_first = (BRep_Tool.Pnt_s(TopExp.FirstVertex_s(item)).Distance(point)
                    <= BRep_Tool.Pnt_s(TopExp.LastVertex_s(item)).Distance(point))
        position, direction = gp_Pnt(), gp_Vec()
        curve.D1(curve.FirstParameter() if at_first else curve.LastParameter(), position, direction)
        return direction if at_first else direction.Reversed()

    if face_count(edge) != 1:
        return [edge]
    chain = [edge]
    for end in (0, 1):
        current = edge
        vertex = TopExp.FirstVertex_s(edge) if end == 0 else TopExp.LastVertex_s(edge)
        while vertices.Contains(vertex):
            meeting = list(vertices.FindFromKey(vertex))
            following = [shape_cast("Edge")(item) for item in meeting
                         if not item.IsSame(current) and face_count(item) == 1
                         and not any(item.IsSame(known) for known in chain)]
            if len(following) != 1:
                break
            step = following[0]
            # An inner edge meeting here means the side only changes face (a kink of a polyline section is
            # still the same side); with no inner edge, only a smooth join continues the side (not a corner).
            inner = any(face_count(item) > 1 for item in meeting)
            out, back = leaving(step, vertex), leaving(current, vertex)
            smooth = out.Magnitude() > 1e-9 and back.Magnitude() > 1e-9 and out.Angle(back) > 2.8   # ~160 degrees
            if not (inner or smooth):
                break
            if end == 0:
                chain.insert(0, step)
            else:
                chain.append(step)
            first, last = TopExp.FirstVertex_s(step), TopExp.LastVertex_s(step)
            vertex = last if first.IsSame(vertex) else first
            current = step
    return chain


def chain_has_corners(chain):
    """True when consecutive edges of a side meet at an angle (a polyline section), where no single smooth face
    can match the side's tangent planes."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.TopExp import TopExp
    from OCP.gp import gp_Pnt, gp_Vec

    def direction(edge, vertex):
        curve = BRepAdaptor_Curve(edge)
        point = BRep_Tool.Pnt_s(vertex)
        at_first = (BRep_Tool.Pnt_s(TopExp.FirstVertex_s(edge)).Distance(point)
                    <= BRep_Tool.Pnt_s(TopExp.LastVertex_s(edge)).Distance(point))
        position, tangent = gp_Pnt(), gp_Vec()
        curve.D1(curve.FirstParameter() if at_first else curve.LastParameter(), position, tangent)
        return tangent if at_first else tangent.Reversed()

    for first, second in zip(chain, chain[1:]):
        shared = next((v for v in (TopExp.FirstVertex_s(first), TopExp.LastVertex_s(first))
                       if v.IsSame(TopExp.FirstVertex_s(second)) or v.IsSame(TopExp.LastVertex_s(second))), None)
        if shared is None:
            continue
        a, b = direction(first, shared), direction(second, shared)
        if a.Magnitude() > 1e-9 and b.Magnitude() > 1e-9 and a.Angle(b) < 3.1:   # more than ~2 degrees off
            return True
    return False


def loft_edges(shape, item):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeWire
    from OCP.TopAbs import TopAbs_EDGE

    edges = shape_index(shape, TopAbs_EDGE)
    index = item["edge"]
    if not 1 <= index <= edges.Extent():
        raise ValueError("The selected Loft edge is no longer available.")
    edge = shape_cast("Edge")(edges.FindKey(index))
    if item.get("chain"):
        chain = loft_edge_chain(shape, edge)
    elif len(picked := item.get("edges", ())) > 1:
        if not all(1 <= number <= edges.Extent() for number in picked):
            raise ValueError("The selected Loft edges are no longer available.")
        chain = unique_edges([shape_cast("Edge")(edges.FindKey(number)) for number in picked])
    else:
        chain = [edge]
    builder = BRepBuilderAPI_MakeWire()
    pending = list(chain)
    while pending:
        for candidate in pending:
            builder.Add(candidate)
            if builder.IsDone():
                pending.remove(candidate)
                break
        else:
            raise ValueError("The selected Loft edges do not form one connected side.")
    return builder.Wire(), chain


def unique_edges(edges):
    kept = []
    for edge in edges:
        if not any(edge.IsSame(other) for other in kept):
            kept.append(edge)
    return kept


def picked_sides(sections):
    """A body section with several picked edges takes its Whole Side only when that matches the other sections
    (all open or all closed); a chain picked on a closed opening, lofted to an open curve, uses the chain."""
    def closed(item):
        if "profile" in item:
            return shape_cast("Wire")(placed_shape(item)).Closed()
        return loft_edges(read_shape(item["brep"]), item)[0].Closed()

    if not any(item.get("chain") and len(item.get("edges", ())) > 1 for item in sections):
        return sections
    states = [closed(item) for item in sections]
    if len(set(states)) == 1:
        return sections
    result = []
    for item, state in zip(sections, states):
        if state and item.get("chain") and len(item.get("edges", ())) > 1:
            item = {**item, "chain": False}
        result.append(item)
    return result


SMOOTH_JOINT_ANGLE = math.radians(2.0)   # edges of a curve that meet within this angle are one smooth curve


def smooth_single_sections(sections):
    """A Loft section drawn as Fit Points is a chain of Bezier segments meeting tangentially. Lofted as it is,
    every segment becomes its own face, and ThruSections parametrises each face by itself: the faces meet with
    their normals off by 0.1-3 degrees (zebra stripes and the curvature map break at every seam). When every
    section is an open, smooth chain, each is merged into one B-spline first, so the Loft is one face."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeWire
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.Geom import Geom_TrimmedCurve
    from OCP.GeomConvert import GeomConvert_CompCurveToBSplineCurve
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.gp import gp_Pnt, gp_Vec

    merged = []
    for wire in sections:
        if wire.Closed():
            return sections
        curves = []
        explorer = BRepTools_WireExplorer(wire)
        while explorer.More():
            edge = explorer.Current()
            if BRep_Tool.Degenerated_s(edge):
                return sections
            adaptor = BRepAdaptor_Curve(edge)
            curve = Geom_TrimmedCurve(BRep_Tool.Curve_s(edge, 0.0, 0.0), adaptor.FirstParameter(), adaptor.LastParameter())
            if edge.Orientation() == TopAbs_REVERSED:
                curve.Reverse()
            curves.append(curve)
            explorer.Next()
        if len(curves) < 2:
            merged.append(wire)
            continue
        for before, after in zip(curves, curves[1:]):
            spot, arrive, leave = gp_Pnt(), gp_Vec(), gp_Vec()
            before.D1(before.LastParameter(), spot, arrive)
            after.D1(after.FirstParameter(), spot, leave)
            if arrive.Magnitude() < 1e-12 or leave.Magnitude() < 1e-12 or arrive.Angle(leave) > SMOOTH_JOINT_ANGLE:
                return sections   # a corner: the faces per segment stay
        joined = GeomConvert_CompCurveToBSplineCurve(curves[0])
        for curve in curves[1:]:
            if not joined.Add(curve, SURFACE_TOLERANCE, True):
                return sections
        edge = BRepBuilderAPI_MakeEdge(joined.BSplineCurve())
        if not edge.IsDone():
            return sections
        merged.append(BRepBuilderAPI_MakeWire(edge.Edge()).Wire())
    return merged


def loft_surface(request):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeWire
    from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections
    from OCP.BRepTools import BRepTools
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_WIRE

    continuity = request.get("continuity", ("G1", "G1") if request.get("tangent") else ("G0", "G0"))
    request = {**request, "sections": picked_sides(request["sections"])}
    if request.get("guides") or any(mode != "G0" for mode in continuity):
        tension = tuple(tension_value(value) for value in request.get("tension", (1.0, 1.0)))
        sections = join_supported_sides(request["sections"], continuity)
        if not request.get("guides") and len(sections) == 2 and (
                (shape := cornered_loft(sections, continuity, tension)) is not None):
            return shape
        return constrained_loft(sections, request.get("guides", ()), continuity, tension,
                                smoothing=float(request.get("seam_smoothing", JOINT_SMOOTHING)))

    sections, from_edges = [], []
    for item in request["sections"]:
        from_edges.append("edge" in item)
        if "profile" in item:
            sections.append(shape_cast("Wire")(placed_shape(item)))
            continue
        shape = read_shape(item["brep"])
        if "edge" in item:
            wire, _ = loft_edges(shape, item)
        else:
            face = face_at(shape, item["face"])
            if len(unique_shapes(face, TopAbs_WIRE)) != 1:
                raise ValueError("Each loft section must have a single contour without holes.")
            wire = BRepTools.OuterWire_s(face)
        sections.append(shape_cast("Wire")(transform_shape(wire, item["matrix"])))
    sections = join_touching_sides(sections, from_edges)
    if len(sections) < 2:
        raise ValueError("Select at least two loft sections.")
    if not any(from_edges) and len(sections) == len(from_edges):
        sections = smooth_single_sections(sections)
    closed = sections[0].Closed()
    if any(wire.Closed() != closed for wire in sections):
        raise ValueError("Use either all open or all closed sections for the loft.")
    if len(sections) == 2 and not closed and (boundary := surface_boundary(sections)) is not None:
        return fill_boundary(boundary)
    loft = BRepOffsetAPI_ThruSections(False, request.get("ruled", False), SURFACE_TOLERANCE)
    loft.CheckCompatibility(True)
    for wire in sections:
        loft.AddWire(wire)
    try:
        loft.Build()
    except RuntimeError as error:
        raise ValueError("Could not loft these sections. Check their order and spacing.") from error
    if not loft.IsDone():
        raise ValueError("Could not loft these sections. Check their order and spacing.")
    return loft.Shape()


def join_touching_sides(sections, from_edges, groups=None):
    """Body sides that continue each other end to end (the side of a Loft and of the Loft built on from it)
    form one section: lofted one after the other they make the surface fold back on itself. `groups`, when
    given, receives for each returned section the indices of the input sections it joins."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeWire
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS_Vertex

    def ends(wire):
        first, last = TopoDS_Vertex(), TopoDS_Vertex()
        TopExp.Vertices_s(wire, first, last)
        return BRep_Tool.Pnt_s(first), BRep_Tool.Pnt_s(last)

    def touching(a, b):
        if a.Closed() or b.Closed():
            return False
        points_a, points_b = ends(a), ends(b)
        size = max(points_a[0].Distance(points_a[1]), points_b[0].Distance(points_b[1]), 1.0)
        tolerance = max(SURFACE_TOLERANCE, size * 1e-6)
        return any(p.Distance(q) <= tolerance for p in points_a for q in points_b)

    sections, from_edges = list(sections), list(from_edges)
    members = [[index] for index in range(len(sections))]
    joined = True
    while joined and len(sections) > 2:
        joined = False
        for i in range(len(sections)):
            for j in range(i + 1, len(sections)):
                if not (from_edges[i] and from_edges[j] and touching(sections[i], sections[j])):
                    continue
                builder = BRepBuilderAPI_MakeWire()
                builder.Add(sections[i])
                builder.Add(sections[j])
                if not builder.IsDone():
                    continue
                sections[i] = builder.Wire()
                members[i] += members[j]
                del sections[j], from_edges[j], members[j]
                joined = True
                break
            if joined:
                break
    if groups is not None:
        groups[:] = members
    return sections


def join_supported_sides(sections, continuity):
    """G1/G2 Loft: body sides that continue each other end to end become one section, a wire with each of its
    edges matched to the face beside it in its own body (the form cornered sides take in constrained_loft).
    A G1/G2 end that is joined where the two sides, or the faces beside them, meet at an angle cannot be
    tangent along its whole length: say so."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_REVERSED
    from OCP.gp import gp_Pnt, gp_Vec

    if len(sections) <= 2 or sum("edge" in item for item in sections) < 2:
        return sections
    wires, chains = [], []
    for item in sections:
        if "edge" in item:
            shape = placed_shape(item)
            wire, chain = loft_edges(shape, item)
            wires.append(wire)
            chains.append((shape, chain))
        else:
            wires.append(None)
            chains.append(None)
    usable = [wire is not None for wire in wires]
    groups = []
    joined = join_touching_sides([wire if wire is not None else shape_cast("Wire")(placed_shape(item))
                                  for wire, item in zip(wires, sections)], usable, groups)
    if len(joined) == len(sections):
        return sections

    def midpoint(edge):
        curve = BRepAdaptor_Curve(edge)
        return curve.Value(0.5 * (curve.FirstParameter() + curve.LastParameter()))

    def direction(edge, at_end):
        curve = BRepAdaptor_Curve(edge)
        point, vector = gp_Pnt(), gp_Vec()
        reverse = edge.Orientation() == TopAbs_REVERSED
        curve.D1(curve.LastParameter() if at_end != reverse else curve.FirstParameter(), point, vector)
        return point, vector.Reversed() if reverse else vector

    def normal(face, point):
        surface = BRep_Tool.Surface_s(face)
        projection = GeomAPI_ProjectPointOnSurf(point, surface)
        if projection.NbPoints() == 0:
            return None
        u, v = projection.LowerDistanceParameters()
        du, dv = gp_Vec(), gp_Vec()
        surface.D1(u, v, gp_Pnt(), du, dv)
        vector = du.Crossed(dv)
        return vector if vector.Magnitude() > 1e-12 else None

    result = []
    for position, (wire, group) in enumerate(zip(joined, groups)):
        if len(group) == 1:
            result.append(sections[group[0]])
            continue
        mode = continuity[0] if position == 0 else continuity[1] if position == len(joined) - 1 else "G0"
        known = []   # (edge of a side, face beside it, which side)
        for member in group:
            shape, chain = chains[member]
            for edge in chain:
                faces = [face for face in shape_faces(shape) if shape_index(face, TopAbs_EDGE).Contains(edge)]
                if mode != "G0" and len(faces) != 1:
                    raise ValueError(f"{mode} needs an edge bordering exactly one face.")
                known.append((edge, faces[0] if faces else None, member))
        reader, ordered = BRepTools_WireExplorer(wire), []
        while reader.More():
            edge = shape_cast("Edge")(reader.Current())
            middle = midpoint(edge)
            ordered.append((edge, min(known, key=lambda entry: midpoint(entry[0]).Distance(middle))))
            reader.Next()
        if mode != "G0":
            for (edge, (_, face, member)), (following, (_, next_face, next_member)) in zip(ordered, ordered[1:]):
                point, out_of = direction(edge, True)
                _, into = direction(following, False)
                bent = out_of.Magnitude() > 1e-9 and into.Magnitude() > 1e-9 and out_of.Angle(into) > 0.035
                if member == next_member and not bent:
                    continue
                if bent:
                    raise ValueError(f"{mode} needs one smooth side, and the joined sides meet at an angle. "
                                     "Use G0 there, or build the second Loft on from the first with G1.")
                a, b = normal(face, point), normal(next_face, point)
                if a is not None and b is not None and min(a.Angle(b), math.pi - a.Angle(b)) > 0.035:
                    raise ValueError(f"{mode} cannot hold along the joined sides: the faces beside them meet at "
                                     f"{math.degrees(min(a.Angle(b), math.pi - a.Angle(b))):.0f}° where the sides "
                                     "join. Use G0 there, or build the second Loft on from the first with G1.")
        item = {"wire": wire, "support": [(edge, face) for edge, (_, face, _) in ordered] if mode != "G0" else None,
                "joined": True}
        result.append(item)
    return result


TENSION_RANGE = (0.25, 3.0)


def tension_value(value):
    """Tension of a G1/G2 join (Plasticity's): 1 keeps the natural surface, more pushes the surface further along
    the face it continues before it turns, less lets it turn sooner."""
    value = float(value)
    if not TENSION_RANGE[0] <= value <= TENSION_RANGE[1]:
        raise ValueError(f"Tension must be between {TENSION_RANGE[0]:g} and {TENSION_RANGE[1]:g}.")
    return value


def tensioned(tension):
    return abs(tension - 1.0) > 1e-4


def tension_points(result, groups):
    """Plate point constraints that give G1/G2 joins their tension. `result` is the surface built without tension;
    `groups` are ([(edge, support face)], tension). Near each matched edge the surface leaves the support face's
    tangent plane by some deviation; the points scale that deviation by 1 / tension, so a higher tension keeps the
    surface along the face longer and a lower one lets it bend away sooner."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.gp import gp_Pnt, gp_Vec

    groups = [(pairs, tension) for pairs, tension in groups if pairs and tensioned(tension)]
    if not groups:
        return []
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(result, props)
    area = props.Mass()
    length = 0.0
    for pairs, _ in groups:
        for edge, _ in pairs:
            edge_props = GProp_GProps()
            BRepGProp.LinearProperties_s(edge, edge_props)
            length += edge_props.Mass()
    if area <= SURFACE_TOLERANCE ** 2 or length <= SURFACE_TOLERANCE:
        return []
    # How far into the surface the points sit: a share of its width across the matched edges.
    depth = min(.3 * area / length, .2 * math.sqrt(area))
    points = []
    for pairs, tension in groups:
        factor = 1.0 - 1.0 / tension
        for edge, face in pairs:
            curve = BRepAdaptor_Curve(edge)
            surface = BRep_Tool.Surface_s(face)
            first, last = curve.FirstParameter(), curve.LastParameter()
            for fraction in (.2, .35, .5, .65, .8):
                point, tangent = gp_Pnt(), gp_Vec()
                curve.D1(first + (last - first) * fraction, point, tangent)
                projection = GeomAPI_ProjectPointOnSurf(point, surface)
                if projection.NbPoints() == 0:
                    continue
                u, v = projection.LowerDistanceParameters()
                du, dv = gp_Vec(), gp_Vec()
                surface.D1(u, v, gp_Pnt(), du, dv)
                across = du.Crossed(dv).Crossed(tangent)
                if across.Magnitude() <= 1e-12:
                    continue
                across.Normalize()
                best = None
                for sign in (1, -1):
                    target = point.Translated(across.Multiplied(sign * depth))
                    distance = BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(target).Vertex(), result)
                    if distance.IsDone() and distance.NbSolution() and (best is None or distance.Value() < best[0]):
                        best = distance.Value(), target, distance.PointOnShape2(1)
                if best is None:
                    continue
                _, target, on_surface = best
                points.append(on_surface.Translated(gp_Vec(on_surface, target).Multiplied(factor)))
    return points


def pinned_curve_edge(edges, start, end):
    """One edge along a chain of edges whose ends are moved exactly to `start` and `end` (small gaps only): the
    end poles of a clamped B-spline are its end points."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCP.Geom import Geom_TrimmedCurve
    from OCP.GeomConvert import GeomConvert, GeomConvert_CompCurveToBSplineCurve
    from OCP.TopAbs import TopAbs_REVERSED

    pieces = []
    for edge in edges:
        adaptor = BRepAdaptor_Curve(edge)
        curve = Geom_TrimmedCurve(BRep_Tool.Curve_s(edge, 0.0, 0.0), adaptor.FirstParameter(), adaptor.LastParameter())
        if edge.Orientation() == TopAbs_REVERSED:
            curve.Reverse()
        pieces.append(curve)
    joined = GeomConvert_CompCurveToBSplineCurve(pieces[0])
    for curve in pieces[1:]:
        if not joined.Add(curve, 10 * SURFACE_TOLERANCE, True):
            raise ValueError("A Loft curve has disconnected segments.")
    spline = GeomConvert.CurveToBSplineCurve_s(joined.BSplineCurve())
    if spline.IsPeriodic():
        spline.SetNotPeriodic()
    if spline.Value(spline.FirstParameter()).Distance(start) > spline.Value(spline.FirstParameter()).Distance(end):
        start, end = end, start
    spline.SetPole(1, start)
    spline.SetPole(spline.NbPoles(), end)
    return BRepBuilderAPI_MakeEdge(spline).Edge()


def guide_corner_angle(edge, at_end, corner, support):
    """Degrees between a guide's tangent where it meets a section corner and the tangent plane of the face beside
    the section edge there, or None when it cannot be measured."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.gp import gp_Pnt, gp_Vec

    from OCP.TopAbs import TopAbs_REVERSED

    curve = BRepAdaptor_Curve(edge)
    point, tangent = gp_Pnt(), gp_Vec()
    at_end = at_end != (edge.Orientation() == TopAbs_REVERSED)
    curve.D1(curve.LastParameter() if at_end else curve.FirstParameter(), point, tangent)
    vertex = BRepBuilderAPI_MakeVertex(corner).Vertex()
    face = min(support, key=lambda pair: BRepExtrema_DistShapeShape(vertex, pair[0]).Value())[1]
    surface = BRep_Tool.Surface_s(face)
    projection = GeomAPI_ProjectPointOnSurf(corner, surface)
    if projection.NbPoints() == 0 or tangent.Magnitude() <= 1e-12:
        return None
    u, v = projection.LowerDistanceParameters()
    du, dv = gp_Vec(), gp_Vec()
    surface.D1(u, v, gp_Pnt(), du, dv)
    normal = du.Crossed(dv)
    if normal.Magnitude() <= 1e-12:
        return None
    sine = abs(normal.Normalized().Dot(tangent.Normalized()))
    return math.degrees(math.asin(min(1.0, sine)))


def cornered_loft(sections, continuity, tension):
    """G1/G2 Loft between two sides that have corners (a box opening, a rectangle): one surface per smooth run of
    edges, each tangent to its own face, joined along rails from corner to corner. A rail leaves a corner along both
    faces that meet there (their tangent planes' common line), so neighbouring runs meet without a gap and the Loft
    creases only where the sections themselves have corners. None when the sides have no corners."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeWire
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.Geom import Geom_BezierCurve
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp
    from OCP.collections import Array1_gp_Pnt
    from OCP.gp import gp_Pnt, gp_Vec

    ends = []
    for item, mode in zip(sections, continuity):
        if "edge" in item:
            shape = placed_shape(item)
            wire, chain = loft_edges(shape, item)
        elif "profile" in item:
            shape, wire, chain = None, shape_cast("Wire")(placed_shape(item)), None
        else:
            return None
        reader, edges = BRepTools_WireExplorer(wire), []
        while reader.More():
            edges.append(shape_cast("Edge")(reader.Current()))
            reader.Next()
        faces = []
        for edge in edges:
            found = ([face for face in shape_faces(shape) if shape_index(face, TopAbs_EDGE).Contains(edge)]
                     if shape is not None and mode != "G0" else [])
            if mode != "G0" and shape is not None and len(found) != 1:
                raise ValueError(f"{mode} needs an edge bordering exactly one face.")
            faces.append(found[0] if found else None)
        ends.append((wire.Closed(), edges, faces))

    def tangent(edge, at_end):
        curve = BRepAdaptor_Curve(edge)
        point, vector = gp_Pnt(), gp_Vec()
        reverse = edge.Orientation() == 1   # TopAbs_REVERSED
        curve.D1(curve.LastParameter() if at_end != reverse else curve.FirstParameter(), point, vector)
        return point, vector.Reversed() if reverse else vector

    def runs(closed, edges):
        """Smooth runs of the ordered edges, split where neighbours meet at an angle."""
        breaks = []
        count = len(edges)
        for index in range(count if closed else count - 1):
            _, out_of = tangent(edges[index], True)
            _, into = tangent(edges[(index + 1) % count], False)
            if out_of.Magnitude() > 1e-9 and into.Magnitude() > 1e-9 and out_of.Angle(into) > 0.035:
                breaks.append(index + 1)
        if closed:
            if not breaks:
                return None
            start = breaks[0] % count
            order = list(range(start, count)) + list(range(start))
            cuts = {(b - start) % count for b in breaks}
            groups, current = [], []
            for position, index in enumerate(order):
                if position in cuts and current:
                    groups.append(current)
                    current = []
                current.append(index)
            groups.append(current)
            return groups
        groups, current = [], []
        for index in range(count):
            if index in breaks and current:
                groups.append(current)
                current = []
            current.append(index)
        groups.append(current)
        return groups

    split = [runs(closed, edges) for closed, edges, _ in ends]
    if any(groups is None for groups in split):
        if any(closed for closed, _, _ in ends):
            raise ValueError("G1 around a closed smooth loop is not supported yet. Use G0 there.")
        return None
    if all(len(groups) == 1 for groups in split) and not any(closed for closed, _, _ in ends):
        return None   # smooth open sides: the ordinary constrained Loft
    if ends[0][0] != ends[1][0]:
        raise ValueError("Use either two closed or two open sides for the Loft.")
    if len(split[0]) != len(split[1]):
        raise ValueError(f"The two Loft sides have {len(split[0])} and {len(split[1])} straight or smooth pieces; "
                         "G1 across corners needs the same number on both. Use G0, or match the sides.")
    closed = ends[0][0]

    def corners(index):
        _, edges, _ = ends[index]
        groups = split[index]
        points = [tangent(edges[group[0]], False)[0] for group in groups]
        if not closed:
            points.append(tangent(edges[groups[-1][-1]], True)[0])
        return points

    a_corners, b_corners = corners(0), corners(1)
    count = len(split[0])
    # Pair corner k of A with corner shift + step * k of B: the rotation (closed) and direction with the
    # shortest total corner-to-corner distance. Run k of A (corner k to k + 1) then meets the B run between the
    # paired corners.
    total = len(a_corners)
    best = None
    for step in (1, -1):
        for shift in (range(count) if closed else (0 if step == 1 else total - 1,)):
            mapping = [(shift + step * k) % total for k in range(total)]
            distance = sum(a_corners[k].Distance(b_corners[mapping[k]]) for k in range(total))
            if best is None or distance < best[0]:
                best = distance, mapping, step
    _, corner_map, step = best

    def b_run(k):
        return corner_map[k] if step == 1 else corner_map[(k + 1) % total]

    def normal(face, point):
        surface = BRep_Tool.Surface_s(face)
        projection = GeomAPI_ProjectPointOnSurf(point, surface)
        if projection.NbPoints() == 0:
            return None
        u, v = projection.LowerDistanceParameters()
        du, dv = gp_Vec(), gp_Vec()
        surface.D1(u, v, gp_Pnt(), du, dv)
        result = du.Crossed(dv)
        return result.Normalized() if result.Magnitude() > 1e-12 else None

    def corner_faces(index, k):
        """Faces of the runs on either side of corner k of section `index` (in that section's own numbering)."""
        _, edges, faces = ends[index]
        groups = split[index]
        around = []
        if closed or k < len(groups):
            around.append(faces[groups[k % len(groups)][0]])
        if closed or k > 0:
            around.append(faces[groups[(k - 1) % len(groups)][-1]])
        return [face for face in around if face is not None]

    def leave(point, chord, faces):
        """Direction a rail leaves a corner: along every face there (G1), else straight at the other side."""
        normals = [n for n in (normal(face, point) for face in faces) if n is not None]
        direction = chord.Normalized()
        if len(normals) >= 2 and normals[0].Crossed(normals[1]).Magnitude() > 1e-3:
            direction = normals[0].Crossed(normals[1]).Normalized()
        elif normals:
            flat = chord.Subtracted(normals[0].Multiplied(chord.Dot(normals[0])))
            if flat.Magnitude() > 1e-9:
                direction = flat.Normalized()
        return direction if direction.Dot(chord) >= 0 else direction.Reversed()

    rails = []
    for k, a in enumerate(a_corners):
        b = b_corners[corner_map[k]]
        chord = gp_Vec(a, b)
        length = chord.Magnitude()
        if length <= SURFACE_TOLERANCE:
            raise ValueError("The two Loft sides touch; move them apart.")
        start = leave(a, chord, corner_faces(0, k) if continuity[0] != "G0" else [])
        finish = leave(b, chord.Reversed(), corner_faces(1, corner_map[k]) if continuity[1] != "G0" else [])
        poles = Array1_gp_Pnt(1, 4)
        poles.SetValue(1, a)
        poles.SetValue(2, a.Translated(start.Multiplied(length / 3 * tension[0])))
        poles.SetValue(3, b.Translated(finish.Multiplied(length / 3 * tension[1])))
        poles.SetValue(4, b)
        rails.append(BRepBuilderAPI_MakeEdge(Geom_BezierCurve(poles)).Edge())

    def run_item(index, group, mode):
        _, edges, faces = ends[index]
        builder = BRepBuilderAPI_MakeWire()
        for edge_index in group:
            builder.Add(edges[edge_index])
        support = [(edges[i], faces[i]) for i in group] if mode != "G0" and all(faces[i] for i in group) else None
        if mode != "G0" and support is None and "edge" in sections[index]:
            raise ValueError(f"{mode} needs an open edge of a CAD face.")
        return {"wire": builder.Wire(), "support": support}

    pieces = []
    b_groups = split[1]
    for k, group in enumerate(split[0]):
        b_index = b_run(k)
        side_rails = [{"wire": BRepBuilderAPI_MakeWire(rails[k]).Wire()},
                      {"wire": BRepBuilderAPI_MakeWire(rails[(k + 1) % len(rails)]).Wire()}]
        a_mode = continuity[0] if run_item(0, group, continuity[0])["support"] or continuity[0] == "G0" else "G0"
        b_mode = continuity[1] if continuity[1] == "G0" or run_item(1, b_groups[b_index], continuity[1])["support"] else "G0"
        pieces.append(constrained_loft([run_item(0, group, a_mode), run_item(1, b_groups[b_index], b_mode)],
                                       side_rails, (a_mode, b_mode), tension))
    if len(pieces) == 1:
        return pieces[0]
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.ShapeFix import ShapeFix_Shape

    shell = sew_shapes(pieces, 10 * SURFACE_TOLERANCE)
    if not is_valid(shell):
        # The plates meet their rails within the plate tolerance; let the sewn edges take it.
        repair = ShapeFix_Shape(shell)
        repair.SetMaxTolerance(100 * SURFACE_TOLERANCE)
        repair.Perform()
        shell = repair.Shape()
    if not is_valid(shell):
        raise ValueError("The sides of this Loft did not join into a valid surface. Try G0 on one end.")
    return shell


def constrained_loft(sections, guides, continuity, tension=(1.0, 1.0), *, smoothing=None):
    from OCP.BRep import BRep_Tool
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.Bnd import Bnd_Box
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeWire
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeFilling
    from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
    from OCP.GeomAbs import GeomAbs_C0, GeomAbs_C1, GeomAbs_G1, GeomAbs_Line
    from OCP.Standard import Standard_Failure
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp

    def section_wire(item, mode):
        if "wire" in item:   # a side of a cornered Loft, already split (see cornered_loft)
            return item["wire"], item["support"] if mode != "G0" else None
        shape = placed_shape(item)
        support = None
        if "edge" in item:
            wire, chain = loft_edges(shape, item)
            if mode != "G0" and chain_has_corners(chain):
                raise ValueError(f"{mode} needs a smooth edge, and this side has corners (polyline sections). "
                                 "Use G0 there, or draw the sections as splines.")
            if mode != "G0":
                support = []
                for edge in chain:
                    faces = [face for face in shape_faces(shape) if shape_index(face, TopAbs_EDGE).Contains(edge)]
                    if len(faces) != 1:
                        raise ValueError(f"{mode} needs an edge bordering exactly one face.")
                    support.append((edge, faces[0]))
        elif mode != "G0":
            raise ValueError(f"{mode} needs an open edge of a CAD face.")
        elif "profile" in item:
            wire = shape_cast("Wire")(shape)
        else:
            wire = BRepTools.OuterWire_s(face_at(shape, item["face"]))
        return wire, support

    def ordered_edges(wire):
        reader = BRepTools_WireExplorer(wire)
        edges = []
        while reader.More():
            edges.append(reader.Current())
            reader.Next()
        if not edges:
            raise ValueError("A Loft input has no edges.")
        return edges

    def ends(edges):
        return (BRep_Tool.Pnt_s(TopExp.FirstVertex_s(edges[0], True)),
                BRep_Tool.Pnt_s(TopExp.LastVertex_s(edges[-1], True)))

    def reverse(edges):
        return [shape_cast("Edge")(edge.Reversed()) for edge in reversed(edges)]

    def joins(point, other):
        return point.Distance(other) <= SURFACE_TOLERANCE

    wires = [section_wire(item, continuity[0] if index == 0 else continuity[1] if index == len(sections) - 1 else "G0")
             for index, item in enumerate(sections)]
    if any(wire.Closed() for wire, _ in wires):
        raise ValueError("Guides and end continuity currently require open Loft sections.")
    first = ordered_edges(wires[0][0])
    last = ordered_edges(wires[-1][0])
    a0, a1 = ends(first)
    b0, b1 = ends(last)
    if a0.SquareDistance(b0) + a1.SquareDistance(b1) > a0.SquareDistance(b1) + a1.SquareDistance(b0):
        last = reverse(last)
        b0, b1 = b1, b0

    # Guides and sections drawn by snapping in Blender meet within float precision of a metre-sized scene, not
    # within the surface tolerance: accept gaps up to a ten-thousandth of the Loft's size, then close them.
    bounds = Bnd_Box()
    for wire, _ in wires:
        BRepBndLib.Add_s(wire, bounds)
    size = 0.0 if bounds.IsVoid() else math.sqrt(bounds.SquareExtent())
    snap = max(SURFACE_TOLERANCE, 1e-4 * size)
    # How closely the plate must pass through the curves: a micron, or a millionth of a large Loft's size.
    fit = max(SURFACE_TOLERANCE, 1e-6 * size)

    def near(point, other):
        return point.Distance(other) <= snap

    sides, interior, guide_edges = {}, [], []
    for item in guides:
        wire = item["wire"] if "wire" in item else shape_cast("Wire")(placed_shape(item))
        if wire.Closed():
            raise ValueError("Each Guide Curve must be open.")
        for section, _ in wires:
            distance = BRepExtrema_DistShapeShape(wire, section)
            if not distance.IsDone() or distance.Value() > snap:
                raise ValueError("Each guide must intersect every Loft section.")
        edges = ordered_edges(wire)
        start, end = ends(edges)
        first_distance = BRepExtrema_DistShapeShape(
            TopExp.FirstVertex_s(edges[0], True), wires[0][0])
        if not first_distance.IsDone() or first_distance.Value() > snap:
            edges = reverse(edges)
            start, end = end, start
        side = next((index for index, (a, b) in enumerate(((a0, b0), (a1, b1)))
                     if near(start, a) and near(end, b)), None)
        if side is not None and max(start.Distance((a0, a1)[side]), end.Distance((b0, b1)[side])) > 1e-7:
            # A side guide that stops a hair short of (or past) a section corner: make it end there exactly.
            edges = [pinned_curve_edge(edges, (a0, a1)[side], (b0, b1)[side])]
        guide_edges.append(edges)
        if side is None:
            interior.extend(edges)
        elif side in sides:
            raise ValueError("Only one guide can define each side boundary.")
        else:
            sides[side] = edges

    # G1/G2 at an end and a side guide meeting that end out of the face's tangent plane cannot both hold at the
    # corner; say so instead of the solver's tolerance failure.
    for side, side_edges in sides.items():
        for end, (edge, corner, support) in enumerate(((side_edges[0], (a0, a1)[side], wires[0][1]),
                                                       (side_edges[-1], (b0, b1)[side], wires[-1][1]))):
            if continuity[end] == "G0" or not support:
                continue
            angle = guide_corner_angle(edge, end == 1, corner, support)
            if angle is not None and angle > 2.0:
                raise ValueError(f"{continuity[end]} at the {('start', 'end')[end]} edge needs the guides to leave it "
                                 f"along its face, but a guide leaves at {angle:.0f}°. Draw the guides tangent to "
                                 "the face there, or use G0.")

    # Inner sections end on the side guides: move their ends onto the guides exactly.
    for index in range(1, len(wires) - 1):
        edges = ordered_edges(wires[index][0])
        corners = list(ends(edges))
        moved = False
        for position, point in enumerate(corners):
            best = None
            for side_edges in sides.values():
                for edge in side_edges:
                    distance = BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(point).Vertex(), edge)
                    if distance.IsDone() and distance.NbSolution() and (best is None or distance.Value() < best[0]):
                        best = distance.Value(), distance.PointOnShape2(1)
            if best is not None and 1e-7 < best[0] <= snap:
                corners[position], moved = best[1], True
        if moved:
            wires[index] = (BRepBuilderAPI_MakeWire(pinned_curve_edge(edges, *corners)).Wire(), wires[index][1])

    profiles = [first]
    for wire, _ in wires[1:-1]:
        edges = ordered_edges(wire)
        start, end = ends(edges)
        prev_start, prev_end = ends(profiles[-1])
        if start.SquareDistance(prev_start) + end.SquareDistance(prev_end) > (
                start.SquareDistance(prev_end) + end.SquareDistance(prev_start)):
            edges = reverse(edges)
        profiles.append(edges)
    profiles.append(last)
    endpoints = [ends(edges) for edges in profiles]
    # Tension only acts where an end continues a face.
    tension = tuple(value if mode != "G0" and support else 1.0
                    for value, mode, support in zip(tension, continuity, (wires[0][1], wires[-1][1])))
    if not guides and len(wires) == 2 and "G2" in continuity and any(support for _, support in (wires[0], wires[-1])):
        # G2 from a face edge to a curve: the curvature plate takes seconds and usually fails (a Loft from the
        # side of another Loft); the Bezier cross curves meet the face's curvature exactly at once.
        try:
            return interpolated_loft(wires, continuity, tension, smoothing=smoothing)
        except (ValueError, RuntimeError, Standard_Failure):
            pass
    if not guides and len(wires) > 2 and "G2" not in continuity:
        # Through inner sections the plate is slow and often misses them; the interpolated surface passes
        # through every section and leaves the matched edges tangentially.
        try:
            return interpolated_loft(wires, continuity, tension, smoothing=smoothing)
        except (ValueError, RuntimeError, Standard_Failure):
            pass
    if guides and continuity[0] == continuity[1] == "G0":
        try:
            return gordon_loft(profiles, guide_edges, endpoints, sides)
        except ValueError:
            # The plate solver can satisfy curve networks that cannot be reparametrized for Gordon interpolation.
            pass

    rails = None
    tensioned_sides = dict(sides)
    if any(mode != "G0" for mode in continuity):
        rails = planar_loft_rails(endpoints, (wires[0][1], wires[-1][1]), continuity)
        if rails is not None:
            pulled = planar_loft_rails(endpoints, (wires[0][1], wires[-1][1]), continuity, tension)
            if not guides and all(len(edges) == 1 and BRepAdaptor_Curve(edges[0]).GetType() == GeomAbs_Line
                                  for edges in profiles):
                if (face := loft_through_straight_sections(*(pulled or rails))) is not None:
                    return face
            for side, edge in enumerate(loft_rail_edges(*rails)):
                if side not in sides:
                    sides[side] = [edge]
            for side, edge in enumerate(loft_rail_edges(*(pulled or rails))):
                if side not in tensioned_sides:
                    tensioned_sides[side] = [edge]

    # The bundled OCCT filling solver reads the plate order (0, 1, 2) from this enum.
    orders = {"G0": GeomAbs_C0, "G1": GeomAbs_G1, "G2": GeomAbs_C1}
    curvature_tolerance = 0.001
    if "G2" in continuity:
        # The curvature plate can fail on a long multi-face side; a lighter plate usually still meets G2.
        attempts = [dict(Degree=4, NbPtsOnCur=25, NbIter=4, TolCurv=curvature_tolerance, MaxDeg=12, MaxSegments=14),
                    dict(Degree=3, NbPtsOnCur=15, NbIter=3, TolCurv=curvature_tolerance, MaxDeg=10, MaxSegments=12)]
    elif rails is not None and len(profiles) > 2:
        attempts = [dict(NbPtsOnCur=25, NbIter=4, MaxDeg=10, MaxSegments=12)]
    else:
        attempts = [{}]
    if guides:
        # A curve network the light plate misses (sides far from straight): denser and higher-degree plates.
        attempts.append(dict(NbPtsOnCur=25, NbIter=4, MaxDeg=10, MaxSegments=12))
    filling = None

    def constrain(edges, mode="G0", support=None, boundary=True):
        for edge in edges:
            face = next((face for known, face in support or () if known.IsSame(edge)), None)
            if face is None:
                filling.Add(edge, orders[mode], boundary)
            else:
                filling.Add(edge, face, orders[mode], boundary)

    def connect(start, end, edges):
        if edges:
            constrain(edges)
        elif not joins(start, end):
            constrain([BRepBuilderAPI_MakeEdge(start, end).Edge()])

    # Sides of two bodies joined into one section (join_supported_sides): each body meets the other within the
    # curvature tolerance, so the plate is allowed that much again across the joint.
    joined = any(item.get("joined") and mode == "G2"
                 for item, mode in ((sections[0], continuity[0]), (sections[-1], continuity[1])))

    def joint_points(wire, support):
        """Where two edges of a G1/G2 side meet, the plate drifts off the faces' tangent plane (about 1 degree):
        pin the tangent plane of both faces at each joint."""
        from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
        edges = ordered_edges(wire)
        found = []
        for edge, following in zip(edges, edges[1:]):
            point = BRep_Tool.Pnt_s(TopExp.LastVertex_s(shape_cast("Edge")(edge), True))
            for known in (edge, following):
                face = next((face for item, face in support if item.IsSame(known)), None)
                if face is None:
                    continue
                projection = GeomAPI_ProjectPointOnSurf(point, BRep_Tool.Surface_s(face))
                if projection.NbPoints():
                    found.append((*projection.LowerDistanceParameters(), face))
        return found

    def meets():
        return (filling.IsDone() and filling.G0Error() <= fit
                and (all(mode == "G0" for mode in continuity) or filling.G1Error() <= 0.01)
                and ("G2" not in continuity or filling.G2Error() <= curvature_tolerance * (2 if joined else 1)))

    def plate(options, side_map, points=()):
        nonlocal filling
        filling = BRepOffsetAPI_MakeFilling(**options)
        constrain(first, continuity[0], wires[0][1])
        connect(a1, b1, side_map.get(1))
        constrain(reverse(last), continuity[1], wires[-1][1])
        connect(b0, a0, reverse(side_map[0]) if 0 in side_map else None)
        for wire, _ in wires[1:-1]:
            constrain(ordered_edges(wire), boundary=False)
        constrain(interior, boundary=False)
        for point in points:
            filling.Add(point)
        for (wire, support), mode in ((wires[0], continuity[0]), (wires[-1], continuity[1])):
            # Pinned joints keep G1 within 0.2 degrees; with G2 the curvature plate then fails, so only G1.
            for u, v, face in joint_points(wire, support) if mode == "G1" and support else ():
                filling.Add(u, v, face, orders[mode])
        filling.Build()
        return meets()

    failure = None
    for options in attempts:
        try:
            if plate(options, sides):
                break
            failure = ValueError("The Loft could not meet the guide or continuity tolerances.")
        except Exception as error:   # OCCT raises StdFail_NotDone, which is not a Standard_Failure subclass here
            failure = ValueError("Could not build a Loft satisfying the selected constraints.")
            failure.__cause__ = error
    else:
        if not guides and any(support for _, support in (wires[0], wires[-1])):
            # The plate solver failed (sections far from the edge's shape): loft through helper sections that
            # leave the edge along the face, which gives the tangency (and curvature) without the plate.
            try:
                return interpolated_loft(wires, continuity, tension, smoothing=smoothing)
            except (ValueError, RuntimeError, Standard_Failure) as error:
                failure = ValueError(str(error))
        if joined:
            raise ValueError("G2 (curvature) could not be met along the joined sides: their faces bend differently "
                             "where they meet. Use G1 there, or build the second Loft on from the first with G2.") from failure
        if "G2" in continuity:
            raise ValueError("G2 (curvature) could not be met along this edge. Use G1 there.") from failure
        raise failure
    if any(tensioned(value) for value in tension):
        # Second plate: the same constraints, tensioned side rails, and points that pull the surface along
        # (or away from) the faces it continues.
        points = tension_points(filling.Shape(), [(wires[0][1], tension[0]), (wires[-1][1], tension[1])])
        try:
            done = plate(options, tensioned_sides, points)
        except Exception as error:   # noqa: BLE001 - StdFail_NotDone again
            raise ValueError("This Tension cannot be met here. Bring it closer to 1.") from error
        if not done:
            raise ValueError("This Tension cannot be met here. Bring it closer to 1.")
    result = filling.Shape()
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.ShapeFix import ShapeFix_Shape

    if not is_valid(result):
        repair = ShapeFix_Shape(result)
        repair.SetMaxTolerance(10 * fit)
        repair.Perform()
        result = repair.Shape()
    if not is_valid(result):
        raise ValueError("The guided Loft could not produce a valid face. Check how the guides meet the sections.")
    return result


JOINT_SMOOTHING = 0.3   # default Seam Smoothing: degrees a G1 Loft may lean off a multi-face side


JOINT_SMOOTHING_SPAN = 0.12   # share of a side's length, each side of a joint, where Seam Smoothing applies


def smooth_directions(directions, fractions, degrees, joints=None):
    """Least-squares smoothing of a field of unit directions along an edge, within `degrees` of each.
    With `joints` (fractions along the edge), the smoothed field is used only near them and blends back
    to the exact directions JOINT_SMOOTHING_SPAN away, so the rest of the edge stays exactly tangent."""
    if directions is None:
        return None
    import math
    from OCP.GeomAPI import GeomAPI_PointsToBSpline
    from OCP.GeomAbs import GeomAbs_C2
    from OCP.collections import Array1_double, Array1_gp_Pnt
    from OCP.gp import gp_Pnt, gp_Vec

    points, params = Array1_gp_Pnt(1, len(directions)), Array1_double(1, len(directions))
    for index, (direction, fraction) in enumerate(zip(directions, fractions), 1):
        points.SetValue(index, gp_Pnt(direction.X(), direction.Y(), direction.Z()))
        params.SetValue(index, fraction)
    fit = GeomAPI_PointsToBSpline(points, params, 3, 3, GeomAbs_C2, 2 * math.sin(math.radians(degrees) / 2))
    if not fit.IsDone():
        return directions
    curve = fit.Curve()
    result = []
    for direction, fraction in zip(directions, fractions):
        smooth = gp_Vec(curve.Value(fraction).XYZ())
        smooth.Normalize()
        if joints:
            reach = min(abs(fraction - joint) for joint in joints) / JOINT_SMOOTHING_SPAN
            if reach >= 1.0:
                smooth = gp_Vec(direction.XYZ())
            else:
                weight = 1.0 - reach * reach * (3.0 - 2.0 * reach)   # 1 at the joint, 0 at the span's end
                smooth = gp_Vec(direction.XYZ()).Multiplied(1.0 - weight).Added(smooth.Multiplied(weight))
                smooth.Normalize()
        result.append(smooth)
    return result


def arc_table(adaptor, reverse, count=2000):
    """(cumulative lengths, parameters, adaptor) of a dense polyline along an edge, in the wire's direction.
    OCCT's arc-length search on some B-spline edges is off by a fifth of a Loft sample step; chords are not."""
    first, last = adaptor.FirstParameter(), adaptor.LastParameter()
    params = [last + (first - last) * k / count for k in range(count + 1)] if reverse else \
        [first + (last - first) * k / count for k in range(count + 1)]
    lengths, previous, walked = [], None, 0.0
    for param in params:
        point = adaptor.Value(param)
        if previous is not None:
            walked += point.Distance(previous)
        lengths.append(walked)
        previous = point
    return lengths, params, adaptor


def piece_end(piece, last):
    lengths, params, adaptor = piece
    return adaptor.Value(params[-1] if last else params[0])


def flipped(piece):
    lengths, params, adaptor = piece
    total = lengths[-1]
    return [total - value for value in reversed(lengths)], list(reversed(params)), adaptor


def interpolated_loft(wires, continuity, tension=(1.0, 1.0), samples=80, *, smoothing=None):
    """G1 Loft through the sections, sampled finer until its border follows the matched edges closely: a
    cubic through samples cut off the corner where a plane meets a fillet (0.4 mm on a 21 m side), so the Loft did
    not close against the body (crack, step in the shading)."""
    face = None
    while True:
        errors = []
        face = _interpolated_loft_pass(wires, continuity, tension, samples, smoothing, errors)
        if not errors or errors[0][0] <= errors[0][1] or samples >= INTERPOLATED_LOFT_MAX_SAMPLES:
            return face
        samples = min(samples * 2, INTERPOLATED_LOFT_MAX_SAMPLES)


INTERPOLATED_LOFT_MAX_SAMPLES = 640


def _interpolated_loft_pass(wires, continuity, tension, samples, smoothing, errors):
    """G1 Loft from face edges when the plate solver fails: one B-spline surface whose every cross curve passes
    through all sections and leaves (or reaches) a matched edge along the face beside it. The edge is sampled,
    so the join is within a few microns of it and sewn with the edge's face by tolerance.
    `wires` are (wire, [(edge, face)] or None) per section, in order."""
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.GCPnts import GCPnts_AbscissaPoint
    from OCP.Geom import Geom_BSplineSurface
    from OCP.GeomAPI import GeomAPI_Interpolate
    from OCP.GeomLProp import GeomLProp_SLProps
    from OCP.ShapeAnalysis import ShapeAnalysis_Surface
    from OCP.collections import (Array1_bool, Array1_double, Array1_gp_Vec, Array1_int, Array2_gp_Pnt,
                                 HArray1_bool, HArray1_double, HArray1_gp_Pnt)
    from OCP.gp import gp_Vec

    if "G2" in continuity and len(wires) != 2:
        raise ValueError("G2 (curvature) could not be met along this edge. Use G1 there.")
    # Sample every section at the same fractions of its length; the matched edges' joints are among them, so
    # the surface passes exactly through each piece's ends.
    step = 1 / (samples - 1)
    regular = [k * step for k in range(samples)]
    joints = set()
    curves = []
    for wire, pairs in wires:
        # Each piece is sampled on its own edge, with a tight length tolerance: the default arc-length search on
        # a composite curve put points 20 % of a step off (a crease across the Loft where the spacing jumps).
        pieces, reader = [], BRepTools_WireExplorer(wire)
        while reader.More():
            edge = reader.Current()
            pieces.append(arc_table(BRepAdaptor_Curve(edge), edge.Orientation() == TopAbs_REVERSED))
            reader.Next()
        length = sum(piece[0][-1] for piece in pieces)
        if length <= SURFACE_TOLERANCE:
            raise ValueError("A Loft section has no length.")
        if curves:
            # Run every section the same way as the one before it, before the joints are placed: a joint taken
            # along the wire's own direction lands at 1 - f on a section that is walked backwards.
            previous = curves[-1][0]
            ends = [piece_end(pieces[0], False), piece_end(pieces[-1], True)]
            before = [piece_end(previous[0], False), piece_end(previous[-1], True)]
            if ends[0].Distance(before[0]) + ends[1].Distance(before[1]) > ends[0].Distance(before[1]) + ends[1].Distance(before[0]):
                pieces = [flipped(piece) for piece in reversed(pieces)]
        curves.append((pieces, length))
        if pairs:
            walked = 0.0
            for piece in pieces:
                walked += piece[0][-1]
                if 0.5 * step <= walked / length <= 1 - 0.5 * step:   # the last piece's end is the section's end
                    joints.add(walked / length)
    # A joint replaces the regular samples closer to it than half a step: two samples almost on top of each
    # other make the interpolated surface ripple there (bands across the Loft at the joints of a multi-face side).
    fractions = sorted({*joints, *(value for index, value in enumerate(regular)
                                   if index in (0, samples - 1) or all(abs(value - joint) >= 0.5 * step
                                                                       for joint in joints))})
    fractions[0], fractions[-1] = 0.0, 1.0
    samples = len(fractions)

    def point_at(pieces, distance):
        from bisect import bisect_left

        for index, (lengths, params, adaptor) in enumerate(pieces):
            if distance > lengths[-1] and index < len(pieces) - 1:
                distance -= lengths[-1]
                continue
            at = min(max(bisect_left(lengths, distance), 1), len(lengths) - 1)
            span = lengths[at] - lengths[at - 1]
            t = 0.0 if span <= 0 else min(max((distance - lengths[at - 1]) / span, 0.0), 1.0)
            return adaptor.Value(params[at - 1] + (params[at] - params[at - 1]) * t)

    rows = []
    for pieces, length in curves:
        rows.append([point_at(pieces, fraction * length) for fraction in fractions])

    def across(pairs, index, toward, curvatures=None):
        """Unit direction leaving the edge row `index` along its face, pointing toward the row `toward`.
        `curvatures`, when given, receives the face's normal curvature in that direction times the normal."""
        point = rows[index][toward and 0]
        result = []
        edge_row = rows[index]
        neighbour = rows[toward]
        for k, point in enumerate(edge_row):
            vertex = BRepBuilderAPI_MakeVertex(point).Vertex()
            face = min(pairs, key=lambda pair: BRepExtrema_DistShapeShape(vertex, pair[0]).Value())[1]
            surface = BRep_Tool.Surface_s(face)
            uv = ShapeAnalysis_Surface(surface).ValueOfUV(point, 1e-7)
            props = GeomLProp_SLProps(surface, uv.X(), uv.Y(), 2 if curvatures is not None else 1, 1e-9)
            if not props.IsNormalDefined():
                raise ValueError("The face beside the Loft edge has no normal there.")
            normal = gp_Vec(props.Normal())
            # The edge's own direction at the sample (not the chord to its neighbours: that is off by a degree or
            # more at the ends and over the round of a fillet, and the error shows as ripples in the Loft).
            pieces, whole = curves[index]
            gap = 1e-5 * whole
            at = fractions[k] * whole
            tangent = gp_Vec(point_at(pieces, max(at - gap, 0.0)), point_at(pieces, min(at + gap, whole)))
            direction = normal.Crossed(tangent)
            if direction.Magnitude() < 1e-12:
                raise ValueError("The Loft edge runs along the face normal.")
            direction.Normalize()
            if direction.Dot(gp_Vec(point, neighbour[k])) < 0:
                direction.Reverse()
            result.append(direction)
            if curvatures is not None:
                curvatures.append(normal.Multiplied(normal_curvature(props, normal, direction)))
        return result

    count = len(rows)
    bends = ([] if continuity[0] == "G2" else None), ([] if continuity[1] == "G2" else None)
    starts = across(wires[0][1], 0, 1, bends[0]) if continuity[0] != "G0" and wires[0][1] else None
    finishes = across(wires[-1][1], count - 1, count - 2, bends[1]) \
        if continuity[1] != "G0" and wires[-1][1] else None
    if starts is None:
        bends = None, bends[1]
    if finishes is None:
        bends = bends[0], None
    if starts is None and finishes is None:
        raise ValueError("Nothing to match.")
    smoothing = JOINT_SMOOTHING if smoothing is None else smoothing
    if joints and smoothing > 0:
        # Side faces that meet tangent can still turn at different rates across their seam; followed exactly,
        # that kink in the tangent field shows across the Loft. A smooth fit within `smoothing` degrees of the
        # faces (the Loft's Seam Smoothing, 0 = exact G1) evens it out.
        starts = smooth_directions(starts, fractions, smoothing, sorted(joints))
        finishes = smooth_directions(finishes, fractions, smoothing, sorted(joints))
    # One shared parameter list (mean chord lengths) keeps every cross curve on the same knots.
    lengths = [sum(rows[r][k].Distance(rows[r + 1][k]) for k in range(samples)) / samples for r in range(count - 1)]
    if min(lengths) <= SURFACE_TOLERANCE:
        raise ValueError("Two Loft sections touch; move them apart.")
    parameters = [0.0]
    for length in lengths:
        parameters.append(parameters[-1] + length)
    params = HArray1_double(1, count)
    for index, value in enumerate(parameters, 1):
        params.SetValue(index, value)

    # With tension, or between just two sections, the end tangents are sized here: the cross curve's own speed
    # over its first (or last) span, times the tension. Between two sections OCCT's own sizing (Load with scale)
    # jumped between neighbouring cross curves at a seam of the side and left a crease across the Loft; through
    # more sections it gives the calmer surface.
    sized = count == 2 or any(tensioned(value) for value in tension)

    def speed(k, span):
        return rows[span][k].Distance(rows[span + 1][k]) / (parameters[span + 1] - parameters[span])

    cross = []
    for k in range(samples):
        if bends[0] is not None or bends[1] is not None:
            # G2: each cross curve is one Bezier span whose first (last) three poles give the edge point, the
            # tangent along the face and the face's normal curvature across the edge.
            cross.append(curvature_cross_curve(rows[0][k], rows[1][k], starts and starts[k],
                                               finishes and finishes[k], bends[0] and bends[0][k],
                                               bends[1] and bends[1][k], tension))
            continue
        points = HArray1_gp_Pnt(1, count)
        for r in range(count):
            points.SetValue(r + 1, rows[r][k])
        interpolate = GeomAPI_Interpolate(points, params, False, SURFACE_TOLERANCE)
        tangents = Array1_gp_Vec(1, count)
        flags = HArray1_bool(1, count)
        for r in range(count):
            tangents.SetValue(r + 1, gp_Vec(0, 0, 0))
            flags.SetValue(r + 1, False)
        if starts is not None:
            tangents.SetValue(1, starts[k].Multiplied(speed(k, 0) * tension[0]) if sized else starts[k])
            flags.SetValue(1, True)
        if finishes is not None:
            tangents.SetValue(count, finishes[k].Reversed().Multiplied(speed(k, count - 2) * tension[1])
                              if sized else finishes[k].Reversed())
            flags.SetValue(count, True)
        interpolate.Load(tangents, flags, not sized)
        interpolate.Perform()
        if not interpolate.IsDone():
            raise ValueError("Could not build the Loft through these sections.")
        cross.append(interpolate.Curve())
    template = cross[0]
    pole_count = template.NbPoles()
    if any(curve.NbPoles() != pole_count for curve in cross):
        raise ValueError("Could not build the Loft through these sections.")

    along_params = HArray1_double(1, samples)
    for k, fraction in enumerate(fractions, 1):
        along_params.SetValue(k, fraction)
    lines = []
    for j in range(1, pole_count + 1):
        points = HArray1_gp_Pnt(1, samples)
        for k, curve in enumerate(cross, 1):
            points.SetValue(k, curve.Pole(j))
        interpolate = GeomAPI_Interpolate(points, along_params, False, SURFACE_TOLERANCE)
        interpolate.Perform()
        if not interpolate.IsDone():
            raise ValueError("Could not build the Loft through these sections.")
        lines.append(interpolate.Curve())
    along = lines[0]
    poles = Array2_gp_Pnt(1, along.NbPoles(), 1, pole_count)
    for j, line in enumerate(lines, 1):
        for i in range(1, along.NbPoles() + 1):
            poles.SetValue(i, j, line.Pole(i))

    def knots(curve):
        values, multiplicities = Array1_double(1, curve.NbKnots()), Array1_int(1, curve.NbKnots())
        for index in range(1, curve.NbKnots() + 1):
            values.SetValue(index, curve.Knot(index))
            multiplicities.SetValue(index, curve.Multiplicity(index))
        return values, multiplicities

    u_knots, u_mults = knots(along)
    v_knots, v_mults = knots(template)
    surface = Geom_BSplineSurface(poles, u_knots, v_knots, u_mults, v_mults, along.Degree(), template.Degree())
    # How far the border strays from the edges it must meet, between the samples.
    worst = 0.0
    v_low, v_high = surface.Bounds()[2:]
    for index in (0, count - 1):
        if not wires[index][1]:
            continue
        for k in range(samples - 1):
            middle = 0.5 * (fractions[k] + fractions[k + 1])
            reference = point_at(curves[index][0], middle * curves[index][1])
            worst = max(worst, reference.Distance(surface.Value(middle, v_low if index == 0 else v_high)))
    errors.append((worst, max(5 * SURFACE_TOLERANCE, 2e-6 * max(length for _, length in curves))))
    face = BRepBuilderAPI_MakeFace(surface, SURFACE_TOLERANCE).Face()
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.ShapeFix import ShapeFix_Shape

    if not is_valid(face):
        repair = ShapeFix_Shape(face)
        repair.Perform()
        face = repair.Shape()
    return face


def normal_curvature(props, normal, direction):
    """Normal curvature of a surface (GeomLProp_SLProps at order 2) in a unit tangent `direction`, signed along
    `normal`."""
    du, dv = props.D1U(), props.D1V()
    e, f, g = du.Dot(du), du.Dot(dv), dv.Dot(dv)
    det = e * g - f * f
    if det <= 1e-24:
        raise ValueError("The face beside the Loft edge is degenerate there.")
    # direction = a du + b dv (it lies in the tangent plane)
    x, y = direction.Dot(du), direction.Dot(dv)
    a, b = (g * x - f * y) / det, (e * y - f * x) / det
    second = props.D2U().Dot(normal) * a * a + 2 * props.DUV().Dot(normal) * a * b + props.D2V().Dot(normal) * b * b
    first = e * a * a + 2 * f * a * b + g * b * b
    return second / first if first > 1e-24 else 0.0


def curvature_cross_curve(start, end, leave, arrive, start_bend, end_bend, tension):
    """One Bezier span (as a B-spline on [0, 1]) from `start` to `end`. `leave` / `arrive` are the unit
    directions along the faces at the ends (pointing into the Loft) or None (G0); `*_bend` are the faces' normal
    curvature across the edge times their normal, or None (G1): the span then also matches that curvature (G2)."""
    from OCP.Geom import Geom_BSplineCurve
    from OCP.collections import Array1_double, Array1_gp_Pnt, Array1_int

    chord = start.Distance(end)
    ends = []
    for point, direction, bend, value in ((start, leave, start_bend, tension[0]), (end, arrive, end_bend, tension[1])):
        ends.append((point, direction, bend, value, 1 + (direction is not None) + (bend is not None and direction is not None)))
    degree = max(3, ends[0][4] + ends[1][4] - 1)
    sides = []
    for point, direction, bend, value, count in ends:
        poles = [point]
        if direction is not None:
            speed = chord * value   # |dP/dt| at the end, as the G1 Loft sizes its end tangents
            step = direction.Multiplied(speed / degree)
            poles.append(point.Translated(step))
            if bend is not None:
                # P''(end) = degree (degree - 1) (P2 - 2 P1 + P0); its normal part is curvature x speed^2.
                poles.append(point.Translated(step.Multiplied(2.0)).Translated(
                    bend.Multiplied(speed * speed / (degree * (degree - 1)))))
        sides.append(poles)
    free = degree + 1 - len(sides[0]) - len(sides[1])
    inner = []
    if free > 0:   # only a G1 + G0 span (cubic): its free pole goes on the chord
        a, b = sides[0][-1], sides[1][-1]
        inner = [a.Translated(gp_vector(a, b).Multiplied((index + 1) / (free + 1))) for index in range(free)]
    ordered = sides[0] + inner + sides[1][::-1]
    poles = Array1_gp_Pnt(1, len(ordered))
    for index, point in enumerate(ordered, 1):
        poles.SetValue(index, point)
    knots, mults = Array1_double(1, 2), Array1_int(1, 2)
    knots.SetValue(1, 0.0)
    knots.SetValue(2, 1.0)
    mults.SetValue(1, len(ordered))
    mults.SetValue(2, len(ordered))
    return Geom_BSplineCurve(poles, knots, mults, len(ordered) - 1)


def gp_vector(a, b):
    from OCP.gp import gp_Vec

    return gp_Vec(a, b)


def planar_loft_rails(endpoints, supports, continuity, tension=(1.0, 1.0)):
    """Side rails for a Loft that starts or ends on a face edge. Each rail leaves the edge's end along the
    face's tangent plane there (the face may be curved, and a sheet side may border several faces)."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.gp import gp_Pnt, gp_Vec

    def normal_at(pairs, point):
        vertex = BRepBuilderAPI_MakeVertex(point).Vertex()
        best = None
        for edge, face in pairs:
            distance = BRepExtrema_DistShapeShape(vertex, edge)
            if distance.IsDone() and (best is None or distance.Value() < best[0]):
                best = distance.Value(), face
        if best is None:
            return None
        surface = BRep_Tool.Surface_s(best[1])
        projection = GeomAPI_ProjectPointOnSurf(point, surface)
        if projection.NbPoints() == 0:
            return None
        u, v = projection.LowerDistanceParameters()
        position, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
        surface.D1(u, v, position, du, dv)
        normal = du.Crossed(dv)
        if normal.Magnitude() <= 1e-12:
            return None
        normal.Normalize()
        return normal

    normals = []
    for end, support in enumerate(supports):
        if not support:
            normals.append(None)
            continue
        side_normals = [normal_at(support, point) for point in endpoints[0 if end == 0 else -1]]
        if any(normal is None for normal in side_normals):
            return None
        normals.append(side_normals)

    intervals = [sum(a.Distance(b) for a, b in zip(first, second)) / 2
                 for first, second in zip(endpoints, endpoints[1:])]
    if any(interval <= SURFACE_TOLERANCE for interval in intervals):
        return None
    parameters = [0.0]
    for interval in intervals:
        parameters.append(parameters[-1] + interval)

    rails = []
    for side, points in enumerate(zip(*endpoints)):
        secants = [gp_Vec(a, b).Divided(interval) for a, b, interval in zip(points, points[1:], intervals)]
        tangents, accelerations = [secants[0]], [gp_Vec()]
        for left, right, before, after in zip(secants, secants[1:], intervals, intervals[1:]):
            tangents.append(left.Multiplied(after).Added(right.Multiplied(before)).Divided(before + after))
            accelerations.append(right.Subtracted(left).Multiplied(2 / (before + after)))
        tangents.append(secants[-1])
        accelerations.append(gp_Vec())
        for end, index in enumerate((0, -1)):
            normal = normals[end][side] if normals[end] else None
            if normal is None:
                continue
            chord = tangents[index]
            tangent = chord.Subtracted(normal.Multiplied(chord.Dot(normal)))
            section = gp_Vec(*endpoints[index])
            if tangent.Crossed(section).Magnitude() <= 1e-8:
                return None
            tangents[index] = tangent
            if continuity[end] == "G1":
                # Match the slope at the seam and allow the curve to turn toward the next section.
                sign = 1 if end == 0 else -1
                accelerations[index] = chord.Subtracted(tangent).Multiplied(2 * sign / intervals[index])

        poles = [points[0]]
        for index, length in enumerate(intervals):
            a, b = points[index:index + 2]
            # Tension stretches the rail's tangent where it leaves (or reaches) a face.
            first = tangents[index].Multiplied(length / 5 * (tension[0] if index == 0 else 1))
            last = tangents[index + 1].Multiplied(-length / 5 * (tension[1] if index == len(intervals) - 1 else 1))
            first_bend = first.Multiplied(2).Added(accelerations[index].Multiplied(length * length / 20))
            last_bend = last.Multiplied(2).Added(accelerations[index + 1].Multiplied(length * length / 20))
            poles.extend((a.Translated(first), a.Translated(first_bend), b.Translated(last_bend),
                          b.Translated(last), b))
        rails.append(poles)
    return parameters, rails


def loft_spline_knots(parameters, degree):
    from OCP.collections import Array1_double, Array1_int

    count = len(parameters)
    knots, multiplicities = Array1_double(1, count), Array1_int(1, count)
    for index, parameter in enumerate(parameters, 1):
        knots.SetValue(index, parameter)
        multiplicities.SetValue(index, degree + int(index in {1, count}))
    return knots, multiplicities


def loft_through_straight_sections(parameters, rails):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.Geom import Geom_BSplineSurface
    from OCP.collections import Array2_gp_Pnt

    poles = Array2_gp_Pnt(1, len(rails[0]), 1, 2)
    for column, rail in enumerate(rails, 1):
        for row, point in enumerate(rail, 1):
            poles.SetValue(row, column, point)
    u_knots, u_mults = loft_spline_knots(parameters, 5)
    v_knots, v_mults = loft_spline_knots((0.0, 1.0), 1)
    surface = Geom_BSplineSurface(poles, u_knots, v_knots, u_mults, v_mults, 5, 1)
    builder = BRepBuilderAPI_MakeFace(surface, SURFACE_TOLERANCE)
    if builder.IsDone() and is_valid(builder.Face()):
        return builder.Face()
    return None


def loft_rail_edges(parameters, rails):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCP.Geom import Geom_BSplineCurve
    from OCP.collections import Array1_gp_Pnt

    knots, multiplicities = loft_spline_knots(parameters, 5)
    for rail in rails:
        poles = Array1_gp_Pnt(1, len(rail))
        for index, point in enumerate(rail, 1):
            poles.SetValue(index, point)
        yield BRepBuilderAPI_MakeEdge(Geom_BSplineCurve(poles, knots, multiplicities, 5)).Edge()


def gordon_loft(sections, guides, endpoints, sides):
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.Geom import Geom_TrimmedCurve
    from OCP.GeomAbs import GeomAbs_C2
    from OCP.GeomAPI import GeomAPI_Interpolate
    from OCP.GeomConvert import GeomConvert, GeomConvert_ApproxCurve, GeomConvert_CompCurveToBSplineCurve
    from OCP.GeomFill import GeomFill_Gordon
    from OCP.Standard import Standard_Failure
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.collections import Array1_Geom_Curve, HArray1_gp_Pnt

    def single_curve(edges):
        bounded = []
        for edge in edges:
            adaptor = BRepAdaptor_Curve(edge)
            curve = Geom_TrimmedCurve(BRep_Tool.Curve_s(edge, 0.0, 0.0), adaptor.FirstParameter(), adaptor.LastParameter())
            if edge.Orientation() == TopAbs_REVERSED:
                curve.Reverse()
            bounded.append(curve)
        if len(bounded) == 1:
            return bounded[0]
        combined = GeomConvert_CompCurveToBSplineCurve(bounded[0])
        for curve in bounded[1:]:
            if not combined.Add(curve, SURFACE_TOLERANCE, True):
                raise ValueError("A Loft wire has disconnected segments.")
        return combined.BSplineCurve()

    def side_curve(side):
        points = [pair[side] for pair in endpoints]
        if len(points) == 2:
            return single_curve([BRepBuilderAPI_MakeEdge(*points).Edge()])
        poles = HArray1_gp_Pnt(1, len(points))
        for index, point in enumerate(points, 1):
            poles.SetValue(index, point)
        interpolator = GeomAPI_Interpolate(poles, False, SURFACE_TOLERANCE)
        interpolator.Perform()
        if not interpolator.IsDone():
            raise ValueError("The section endpoints could not define a Loft boundary.")
        return interpolator.Curve()

    def curve_array(items):
        result = Array1_Geom_Curve(1, len(items))
        for index, curve in enumerate(items, 1):
            result.SetValue(index, curve)
        return result

    def rational_approximation(curve):
        spline = GeomConvert.CurveToBSplineCurve_s(curve)
        if not spline.IsRational():
            return spline
        limit = SURFACE_TOLERANCE / 100
        approximation = GeomConvert_ApproxCurve(spline, limit, GeomAbs_C2, 40, 10)
        if approximation.IsDone() and approximation.MaxError() <= limit:
            return approximation.Curve()
        return spline

    profiles = [single_curve(edges) for edges in sections]
    rails = [single_curve(edges) for edges in guides]
    rails.extend(side_curve(side) for side in (0, 1) if side not in sides)
    # Small differences in the intersection parameters can prevent exact reparametrization
    # of circular arcs. Retry with non-rational splines fitted to a tighter tolerance.
    for approximate in (False, True):
        try:
            profile_inputs = [rational_approximation(curve) for curve in profiles] if approximate else profiles
            rail_inputs = [rational_approximation(curve) for curve in rails] if approximate else rails
            solver = GeomFill_Gordon()
            solver.Init(curve_array(profile_inputs), curve_array(rail_inputs), SURFACE_TOLERANCE)
            solver.Perform()
            if not solver.IsDone():
                continue
            face = BRepBuilderAPI_MakeFace(solver.Surface(), SURFACE_TOLERANCE)
            if not face.IsDone():
                continue
            result = face.Face()
            if is_valid(result) and (
                    not approximate or all(loft_curve_on_face(curve, result) for curve in [*profiles, *rails])):
                return result
        except Standard_Failure:
            continue
    raise ValueError("Could not loft this curve network. Check the intersections and guide order.")


def loft_curve_on_face(curve, face):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    start, end = curve.FirstParameter(), curve.LastParameter()
    for index in range(41):
        point = curve.Value(start + (end - start) * index / 40)
        distance = BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(point).Vertex(), face)
        if not distance.IsDone() or distance.Value() > SURFACE_TOLERANCE:
            return False
    return True


def patch_surface(request):
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_SOLID

    inputs, constraints, tensions, bodies, owners = [], [], [], {}, []
    for item in request["curves"]:
        if "edge" in item:
            key = item.get("body", (item["brep"], tuple(map(tuple, item["matrix"]))))
            if key not in bodies:
                bodies[key] = placed_shape(item)
            shape = bodies[key]
            edges = shape_index(shape, TopAbs_EDGE)
            if not 1 <= item["edge"] <= edges.Extent():
                raise ValueError("A selected Patch edge is no longer available.")
            edge = shape_cast("Edge")(edges.FindKey(item["edge"]))
            inputs.append(edge)
            owners.append((edge, shape))
            mode = item.get("continuity", "G0")
            if mode != "G0":
                faces = [face for face in shape_faces(shape) if shape_index(face, TopAbs_EDGE).Contains(edge)]
                if len(faces) != 1:
                    raise ValueError(f"Patch {mode} needs an edge bordering exactly one face (edge {item['edge']}).")
                constraints.append((edge, faces[0], mode))
                tensions.append(tension_value(item.get("tension", 1.0)))
        else:
            inputs.append(placed_shape(item))
    boundary = surface_boundary(inputs)
    guides = patch_guides(request.get("guides", ()))
    patch, sides = None, ()
    if boundary is None:
        runs = patch_runs(inputs)
        if len(runs) == 2 and all(wire.Closed() for wire, _ in runs):
            # Two openings facing each other (Quad Sided round a body): the Loft between them, G1/G2 at both.
            try:
                patch = patch_loft(request, runs, strict=True)
            except ValueError as error:
                raise ValueError(f"Could not bridge the two selected openings: {error}") from error
            if patch is None:
                raise ValueError("Could not bridge the two selected openings. Select each whole opening.")
        elif len(runs) == 2 and not any(wire.Closed() for wire, _ in runs):
            # Two open sides facing each other (Quad Sided): Patch draws the two missing sides itself.
            corners = quad_sides(runs, constraints, owners, request.get("sides", "NATURAL"))
            if corners:
                if request.get("sides", "NATURAL") == "NATURAL":
                    patch = patch_loft(request, runs, (), request.get("guides", ()))
                else:
                    patch = patch_loft(request, runs, corners, request.get("guides", ()))
                if patch is None:
                    sides = [bezier_edge(points) for points in corners]
                    boundary = surface_boundary([*inputs, *sides])
    if patch is not None:
        pass
    elif boundary is None:
        raise ValueError("Select CAD edges or curves that form one closed boundary for Patch, or two open sides "
                         "facing each other.")
    elif constraints or guides or sides:
        # A guide curve shapes the inside, which the rounded cap cannot follow: guides always go to the plate.
        patch = None if guides or sides else rounded_prismatic_patch(boundary, constraints, tensions)
        if patch is None:
            patch = fill_patch(boundary, constraints, tensions, guides, relaxed=bool(sides))
    else:
        patch = fill_boundary(boundary)
    if not request.get("join"):
        return patch
    if not bodies or any(unique_shapes(body, TopAbs_SOLID) for body in bodies.values()):
        raise ValueError("Join needs boundary edges on open CAD bodies.")
    try:
        return sew_shapes([*bodies.values(), patch])
    except ValueError as error:
        raise ValueError("Could not join Patch to the selected bodies. Turn off Join to make a separate surface.") from error


QUAD_SIDES = ("NATURAL", "NORMAL", "NEXT", "ADJACENT")


def patch_runs(inputs):
    """The inputs joined into runs of connected edges: [(wire, [input numbers])]."""
    from OCP.ShapeAnalysis import ShapeAnalysis_FreeBounds
    from OCP.TopAbs import TopAbs_EDGE

    edges = collection_type("shape_sequence")()
    owner = []
    for number, shape in enumerate(inputs):
        for edge in unique_shapes(shape, TopAbs_EDGE):
            edges.Append(edge)
            owner.append((shape_cast("Edge")(edge), number))
    wires = collection_type("shape_sequence")()
    ShapeAnalysis_FreeBounds.ConnectEdgesToWires_s(edges, SURFACE_TOLERANCE, False, wires)
    runs = []
    for index in range(1, wires.Length() + 1):
        wire = shape_cast("Wire")(wires.Value(index))
        members = [shape_cast("Edge")(edge) for edge in unique_shapes(wire, TopAbs_EDGE)]
        numbers = sorted({number for edge, number in owner if any(same_edge(edge, member) for member in members)})
        runs.append((wire, numbers))
    return runs


def bezier_edge(points):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCP.Geom import Geom_BezierCurve

    poles = collection_type("point_array")(1, len(points))
    for index, point in enumerate(points, 1):
        poles.SetValue(index, point)
    return BRepBuilderAPI_MakeEdge(Geom_BezierCurve(poles), points[0], points[-1]).Edge()


def patch_loft(request, runs, corners=(), guides=(), strict=False):
    """Quad Sided Patch through the Loft: one section per run (a curve, a picked edge, or a whole opening),
    G1/G2 kept from the Patch edges, the side curves (if any) as guides. None when the Loft cannot build it."""
    from OCP.Standard import Standard_Failure

    sections, modes, tensions = [], [], []
    for wire, numbers in runs:
        items = [request["curves"][number] for number in numbers]
        if not items:
            return None
        section = {key: value for key, value in items[0].items() if key not in ("body", "continuity", "tension")}
        if len(items) > 1:
            if not (wire.Closed() and all("edge" in item for item in items)
                    and len({item.get("body", item.get("brep")) for item in items}) == 1):
                return None
            section["chain"] = True   # the whole opening the picked edge lies on
        sections.append(section)
        modes.append(items[0].get("continuity", "G0"))
        tensions.append(items[0].get("tension", 1.0))
    rails = [{"profile": {"kind": "BEZIER", "closed": False,
                          "segments": [[[p.X(), p.Y(), p.Z()] for p in points]]},
              "matrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]} for points in corners]
    try:
        return loft_surface({"sections": sections, "guides": [*rails, *guides], "continuity": tuple(modes),
                             "tension": tuple(tensions)})
    except ValueError:
        if strict:
            raise   # the Loft's own explanation (corners that do not match, G2 that cannot be met...)
        return None
    except (RuntimeError, Standard_Failure):
        return None


def quad_sides(runs, constraints, owners, mode="NATURAL"):
    """The corner points of the two missing sides of a quad-sided Patch whose inputs form two open runs, or ().

    Each side is a cubic curve from an end of one run to the facing end of the other. How it leaves each corner:
    NATURAL heads for the other corner (kept in the tangent plane of a G1/G2 face), NORMAL leaves square to the
    run, NEXT follows the next open edge of the body at that corner, ADJACENT runs along the body's face that
    meets the run at that corner (so the patch stays flush with it). NEXT and ADJACENT fall back to NATURAL where
    the corner has no such edge or face."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_VERTEX
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS_Vertex
    from OCP.gp import gp_Pnt, gp_Vec

    if mode not in QUAD_SIDES:
        mode = "NATURAL"
    if len(runs) != 2:
        return ()
    ends_and_edges = []
    for wire, _ in runs:
        first, last = TopoDS_Vertex(), TopoDS_Vertex()
        TopExp.Vertices_s(wire, first, last)
        if first.IsNull() or last.IsNull():
            return ()
        ends = [BRep_Tool.Pnt_s(first), BRep_Tool.Pnt_s(last)]
        if ends[0].Distance(ends[1]) <= SURFACE_TOLERANCE:
            return ()   # a closed run: not a side
        ends_and_edges.append((ends, [shape_cast("Edge")(edge) for edge in unique_shapes(wire, TopAbs_EDGE)]))
    (a, run_a), (b, run_b) = ends_and_edges
    if a[0].Distance(b[0]) + a[1].Distance(b[1]) > a[0].Distance(b[1]) + a[1].Distance(b[0]):
        b.reverse()

    def unit(vector):
        length = vector.Magnitude()
        return vector.Divided(length) if length > 1e-12 else None

    def flatten(vector, normal):
        return vector.Subtracted(normal.Multiplied(vector.Dot(normal))) if normal is not None else vector

    def face_normal(face, point):
        surface = BRep_Tool.Surface_s(face)
        projection = GeomAPI_ProjectPointOnSurf(point, surface)
        if not projection.NbPoints():
            return None
        u, v = projection.LowerDistanceParameters()
        du, dv = gp_Vec(), gp_Vec()
        surface.D1(u, v, gp_Pnt(), du, dv)
        return unit(du.Crossed(dv))

    def touches(shape, point):
        return any(BRep_Tool.Pnt_s(shape_cast("Vertex")(vertex)).Distance(point) <= 10 * SURFACE_TOLERANCE
                   for vertex in unique_shapes(shape, TopAbs_VERTEX))

    def leaving(point, run, toward):
        """Unit direction the side leaves `point` (an end of `run`) in, heading for `toward`."""
        chord = gp_Vec(point, toward)
        edge = next((edge for edge in run if touches(edge, point)), None)
        if edge is None:
            return unit(chord)
        curve = BRepAdaptor_Curve(edge)
        first, last = curve.FirstParameter(), curve.LastParameter()
        parameter = first if curve.Value(first).Distance(point) <= curve.Value(last).Distance(point) else last
        along = gp_Vec()
        curve.D1(parameter, gp_Pnt(), along)
        along = unit(along)
        support = next((face for source, face, _ in constraints if same_edge(source, edge)), None)
        normal = face_normal(support, point) if support is not None else None
        body = next((shape for source, shape in owners if same_edge(source, edge)), None)
        direction = None
        if mode == "NORMAL" and along is not None:
            direction = normal.Crossed(along) if normal is not None else flatten(chord, along)
        elif mode == "ADJACENT" and body is not None:
            for face in shape_faces(body):
                if (support is not None and face.IsSame(support)) or shape_index(face, TopAbs_EDGE).Contains(edge):
                    continue
                if touches(face, point) and (other := face_normal(face, point)) is not None:
                    direction = normal.Crossed(other) if normal is not None else flatten(chord, other)
                    if direction.Magnitude() > 1e-9:
                        break
                    direction = None
        elif mode == "NEXT" and body is not None:
            adjacency = edge_adjacency(body)
            for number in range(1, adjacency.Extent() + 1):
                other = shape_cast("Edge")(adjacency.FindKey(number))
                if (adjacency.FindFromIndex(number).Extent() != 1 or other.IsSame(edge)
                        or any(same_edge(item, other) for item in run) or not touches(other, point)):
                    continue
                path = BRepAdaptor_Curve(other)
                start, end = path.FirstParameter(), path.LastParameter()
                at = start if path.Value(start).Distance(point) <= path.Value(end).Distance(point) else end
                tangent = gp_Vec()
                path.D1(at, gp_Pnt(), tangent)
                direction = flatten(tangent, normal)
                break
        if direction is None or direction.Magnitude() <= 1e-9:
            direction = flatten(chord, normal)
        direction = unit(direction)
        if direction is None:
            return unit(chord)
        return direction.Reversed() if direction.Dot(chord) < 0 else direction

    curvature = any(continuity == "G2" for _, _, continuity in constraints)
    sides = []
    for start, end in zip(a, b):
        length = start.Distance(end)
        if length <= SURFACE_TOLERANCE:
            continue   # the runs already meet here (a triangle-like patch)
        out, back = leaving(start, run_a, end), leaving(end, run_b, start)
        if curvature:
            # Three poles in a row at each end: the side starts straight, as a G2 join to a flat wall needs.
            sides.append((start, start.Translated(out.Multiplied(length / 5)),
                          start.Translated(out.Multiplied(2 * length / 5)),
                          end.Translated(back.Multiplied(2 * length / 5)),
                          end.Translated(back.Multiplied(length / 5)), end))
        else:
            sides.append((start, start.Translated(out.Multiplied(length / 3)),
                          end.Translated(back.Multiplied(length / 3)), end))
    return sides


def patch_guides(items):
    """The edges of the Patch's guide curves: curves inside the boundary that the surface passes through."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GCPnts import GCPnts_AbscissaPoint
    from OCP.TopAbs import TopAbs_EDGE

    edges = []
    for item in items:
        for edge in unique_shapes(placed_shape(item), TopAbs_EDGE):
            edge = shape_cast("Edge")(edge)
            if GCPnts_AbscissaPoint.Length_s(BRepAdaptor_Curve(edge)) > SURFACE_TOLERANCE:
                edges.append(edge)
    if items and not edges:
        raise ValueError("A Patch guide curve has no length.")
    return edges


def inner_guide(edge, wire, share=0.04):
    """A guide that ends on the Patch boundary, less a short piece at that end: the boundary already holds the
    surface there, and a guide point on top of it (with the edge's tangency) leaves the plate no solution."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.GCPnts import GCPnts_AbscissaPoint

    curve = BRepAdaptor_Curve(edge)
    first, last = curve.FirstParameter(), curve.LastParameter()
    length = GCPnts_AbscissaPoint.Length_s(curve)
    reach = max(10 * SURFACE_TOLERANCE, 1e-3 * length)
    start, end = first, last
    for parameter in (first, last):
        gap = BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(curve.Value(parameter)).Vertex(), wire)
        if gap.IsDone() and gap.Value() <= reach:
            inward = share * length if parameter == first else -share * length
            moved = GCPnts_AbscissaPoint(curve, inward, parameter)
            if not moved.IsDone():
                return edge
            if parameter == first:
                start = moved.Parameter()
            else:
                end = moved.Parameter()
    if (start, end) == (first, last) or end - start <= 1e-9:
        return edge
    geometry = BRep_Tool.Curve_s(edge, 0., 0.)
    if geometry is None:
        return edge
    return BRepBuilderAPI_MakeEdge(geometry, start, end).Edge()


def rounded_prismatic_patch(wire, constraints, tensions=()):
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
    from OCP.GProp import GProp_GProps
    from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_SurfaceOfExtrusion
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_REVERSED
    from OCP.gp import gp_Dir, gp_Vec

    if len(constraints) != len(unique_shapes(wire, TopAbs_EDGE)):
        return None
    planar = BRepBuilderAPI_MakeFace(wire, True)
    if not planar.IsDone() or not is_valid(planar.Face()):
        return None
    rim = planar.Face()
    _, normal = face_plane(rim)
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(rim, props)
    center, area = props.CentreOfMass(), props.Mass()
    if area <= SURFACE_TOLERANCE ** 2:
        return None

    axis = gp_Dir(normal)
    sides = set()
    for edge, face, mode in constraints:
        geometry = BRepAdaptor_Surface(face)
        kind = geometry.GetType()
        if kind == GeomAbs_Plane:
            aligned = geometry.Plane().Axis().Direction().IsNormal(axis, 1e-6)
        elif kind == GeomAbs_Cylinder:
            aligned = geometry.Cylinder().Axis().Direction().IsParallel(axis, 1e-6)
        elif kind == GeomAbs_SurfaceOfExtrusion:
            aligned = geometry.Direction().IsParallel(axis, 1e-6)
        else:
            aligned = axial_patch_support(edge, face, geometry, normal, mode)
        if not aligned:
            return None
        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, props)
        side = gp_Vec(center, props.CentreOfMass()).Dot(normal)
        if abs(side) <= SURFACE_TOLERANCE:
            return None
        sides.add(side > 0)
    if len(sides) != 1:
        return None
    reverse = sides.pop()
    if reverse:
        normal.Reverse()

    # One cap for all seams, so they share the mean tension: it raises or lowers the dome while every seam
    # stays tangent to its wall.
    height = .65 * math.sqrt(area / math.pi) * (sum(tensions) / len(tensions) if tensions else 1.0)
    # Keep the same cap on all seams. Two repeated radial poles give tangency, three also match axial curvature.
    match_curvature = any(mode == "G2" for _, _, mode in constraints)
    radial = (1, 1, 1 if match_curvature else .87, .61, .28, 0)
    axial = (0, .37, .78, 1, 1, 1)
    reader = BRepTools_WireExplorer(BRepTools.OuterWire_s(rim))
    faces = []
    while reader.More():
        edge = reader.Current()
        reverse_edge = (edge.Orientation() == TopAbs_REVERSED) != reverse
        face = rounded_patch_face(edge, center, normal, height, radial, axial, reverse_edge)
        if face is None:
            return None
        faces.append(face)
        reader.Next()
    if len(faces) != len(constraints):
        return None
    if len(faces) == 1:
        return faces[0]
    try:
        return sew_shapes(faces)
    except ValueError:
        return None


def axial_patch_support(edge, face, surface, axis, mode):
    from OCP.BRepAdaptor import BRepAdaptor_Curve2d
    from OCP.Standard import Standard_Failure
    from OCP.gp import gp_Pnt, gp_Vec

    # A transformed cylinder or spline extrusion can keep the same tangent planes and lose its analytic type.
    try:
        boundary = BRepAdaptor_Curve2d(edge, face)
        start, end = boundary.FirstParameter(), boundary.LastParameter()
        for sample in range(9):
            uv = boundary.Value(start + (end - start) * (sample + .5) / 9)
            point, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
            if mode == "G2":
                duu, dvv, duv = gp_Vec(), gp_Vec(), gp_Vec()
                surface.D2(uv.X(), uv.Y(), point, du, dv, duu, dvv, duv)
            else:
                surface.D1(uv.X(), uv.Y(), point, du, dv)
            normal = du.Crossed(dv)
            magnitude = normal.Magnitude()
            if magnitude <= 1e-12 or abs(axis.Dot(normal)) > 1e-6 * magnitude:
                return False
            if mode == "G2":
                # Match the normal derivative in the axial tangent direction for second-order contact.
                u = axis.Crossed(dv).Dot(normal) / (magnitude * magnitude)
                v = du.Crossed(axis).Dot(normal) / (magnitude * magnitude)
                for tangent, first, second in ((du, duu, duv), (dv, duv, dvv)):
                    derivative = first.Multiplied(u).Added(second.Multiplied(v))
                    if abs(derivative.Dot(normal)) > 1e-6 * magnitude * tangent.Magnitude():
                        return False
    except (RuntimeError, Standard_Failure):
        return False
    return True


def rounded_patch_face(edge, center, normal, height, radial, axial, reverse):
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.Geom import Geom_BSplineSurface, Geom_TrimmedCurve
    from OCP.GeomConvert import GeomConvert
    from OCP.Standard import Standard_Failure
    from OCP.collections import Array2_double, Array2_gp_Pnt
    from OCP.gp import gp_Vec

    curve = BRep_Tool.Curve_s(edge, 0., 0.)
    if curve is None:
        return None
    try:
        adaptor = BRepAdaptor_Curve(edge)
        trimmed = Geom_TrimmedCurve(curve, adaptor.FirstParameter(), adaptor.LastParameter())
        spline = GeomConvert.CurveToBSplineCurve_s(trimmed)
        if spline.IsPeriodic():
            first, last = spline.FirstParameter(), spline.LastParameter()
            spline.SetNotPeriodic()
            spline.Segment(first, last)
    except (RuntimeError, Standard_Failure):
        return None
    if reverse:
        spline.Reverse()
    count = len(radial)
    poles = Array2_gp_Pnt(1, spline.NbPoles(), 1, count)
    weights = Array2_double(1, spline.NbPoles(), 1, count)
    for i in range(1, spline.NbPoles() + 1):
        radius = gp_Vec(center, spline.Pole(i))
        for j, (scale, level) in enumerate(zip(radial, axial, strict=True), 1):
            poles.SetValue(i, j, center.Translated(radius.Multiplied(scale).Added(normal.Multiplied(height * level))))
            weights.SetValue(i, j, spline.Weight(i))
    knots, mults = loft_spline_knots((0., 1.), count - 1)
    surface = Geom_BSplineSurface(poles, weights, spline.Knots(), knots, spline.Multiplicities(), mults,
                                  spline.Degree(), count - 1)
    built = BRepBuilderAPI_MakeFace(surface, SURFACE_TOLERANCE)
    if built.IsDone() and is_valid(built.Face()):
        return built.Face()
    return None


def same_edge(a, b):
    """True when `b` is `a`, or a copy of it that joining a mixed boundary (body edges and curves) made."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve

    if a.IsSame(b):
        return True
    first, second = BRepAdaptor_Curve(a), BRepAdaptor_Curve(b)
    tolerance = 10 * SURFACE_TOLERANCE

    def points(curve):
        start, end = curve.FirstParameter(), curve.LastParameter()
        return [curve.Value(start + (end - start) * k / 4) for k in range(5)]

    mine, theirs = points(first), points(second)
    return (all(p.Distance(q) <= tolerance for p, q in zip(mine, theirs))
            or all(p.Distance(q) <= tolerance for p, q in zip(mine, reversed(theirs))))


def fill_patch(wire, constraints, tensions=(), guides=(), relaxed=False):
    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeFilling
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.GeomAbs import GeomAbs_C0, GeomAbs_C1, GeomAbs_G1
    from OCP.Standard import Standard_ConstructionError, Standard_Failure
    from OCP.ShapeFix import ShapeFix_Shape
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp
    from OCP.TopLoc import TopLoc_Location

    reference = constraints[0][1] if constraints else None
    location = TopLoc_Location()
    surface = BRep_Tool.Surface_s(reference, location) if reference is not None else None
    supporting_surfaces = []
    for _, face, _ in constraints:
        placement = TopLoc_Location()
        supporting_surfaces.append((BRep_Tool.Surface_s(face, placement), placement))
    if (reference is not None and not guides
            and all(other == surface and place.IsEqual(location) for other, place in supporting_surfaces)
            and all(BRep_Tool.CurveOnSurface_s(shape_cast("Edge")(edge), reference, 0., 0.) is not None
                    for edge in unique_shapes(wire, TopAbs_EDGE))):
        try:
            local_wire = shape_cast("Wire")(wire.Moved(location.Inverted()))
            exact = BRepBuilderAPI_MakeFace(surface, local_wire, True)
            if exact.IsDone() and is_valid(exact.Face()):
                return exact.Face().Moved(location)
        except (Standard_ConstructionError, Standard_Failure):
            pass

    # The filling solver in the bundled OCCT reads the derivative order (0, 1, 2) from the enum.
    orders = {"G1": GeomAbs_G1, "G2": GeomAbs_C1}
    tolerance = 0.001
    # The plate only approximates curves inside the boundary, so with guides its position error is measured
    # against the patch's size, not the fixed sewing tolerance.
    position_tolerance = SURFACE_TOLERANCE
    guides = [inner_guide(edge, wire) for edge in guides]
    if guides or relaxed:
        from OCP.Bnd import Bnd_Box
        from OCP.BRepBndLib import BRepBndLib

        bounds = Bnd_Box()
        BRepBndLib.Add_s(wire, bounds)
        for edge in guides:
            BRepBndLib.Add_s(edge, bounds)
        position_tolerance = max(SURFACE_TOLERANCE, 1e-5 * math.sqrt(bounds.SquareExtent()))
    def plate(points=()):
        filling = BRepOffsetAPI_MakeFilling(Degree=4, NbPtsOnCur=25, NbIter=4, TolCurv=tolerance,
                                           MaxDeg=12, MaxSegments=14)
        reader = BRepTools_WireExplorer(wire)
        attached = 0
        while reader.More():
            edge = reader.Current()
            support = next(((source, face, mode) for source, face, mode in constraints
                            if same_edge(source, edge)), None)
            if support is None:
                filling.Add(edge, GeomAbs_C0)
            else:
                # The body's own edge: it has the curve on its face that the tangency is read from.
                source, face, mode = support
                if not source.IsSame(edge):
                    # Run the body's edge the way the boundary runs.
                    start = BRep_Tool.Pnt_s(TopExp.FirstVertex_s(edge, True))
                    if BRep_Tool.Pnt_s(TopExp.FirstVertex_s(source, True)).Distance(start) > (
                            BRep_Tool.Pnt_s(TopExp.LastVertex_s(source, True)).Distance(start)):
                        source = shape_cast("Edge")(source.Reversed())
                filling.Add(source, face, orders[mode])
                attached += 1
            reader.Next()
        if attached != len(constraints):
            raise ValueError("Could not map the selected continuity to the Patch boundary.")
        for edge in guides:
            # Not a bound of the face: the surface only has to pass through it.
            filling.Add(edge, GeomAbs_C0, False)
        for point in points:
            filling.Add(point)
        filling.Build()
        if not (filling.IsDone() and filling.G0Error() <= position_tolerance and filling.G1Error() <= 0.01
                and filling.G2Error() <= tolerance):
            return None
        result = filling.Shape()
        if not is_valid(result):
            # A boundary of body edges and separate curves meets at copied vertices; let them join.
            repair = ShapeFix_Shape(result)
            repair.SetMaxTolerance(SURFACE_TOLERANCE)
            repair.Perform()
            result = repair.Shape()
        return result if is_valid(result) else None

    try:
        patch = plate()
    except (RuntimeError, Standard_ConstructionError, Standard_Failure) as error:
        if guides:
            raise ValueError("Could not fill the boundary through the guide curves. Keep guides inside the "
                             "boundary, ending on it.") from error
        raise ValueError("Could not fill the boundary with the selected Patch continuity. Use G0 on sharp edges.") from error
    if patch is None:
        if guides:
            raise ValueError("Patch could not pass through the guide curves with this boundary. End guides on the "
                             "boundary, leave G1/G2 edges along their faces, and make crossing guides meet.")
        raise ValueError("Patch could not meet the selected continuity. Use G0 on sharp or incompatible edges.")
    groups = [([(edge, face)], tension) for (edge, face, _), tension in zip(constraints, tensions)]
    if not any(tensioned(tension) for _, tension in groups):
        return patch
    # Second plate with points that give each matched edge its tension.
    points = tension_points(patch, groups)
    try:
        patch = plate(points)
    except (RuntimeError, Standard_ConstructionError, Standard_Failure) as error:
        raise ValueError("This Tension cannot be met here. Bring it closer to 1.") from error
    if patch is None:
        raise ValueError("This Tension cannot be met here. Bring it closer to 1.")
    return patch


def surface_boundary(sections):
    from OCP.ShapeAnalysis import ShapeAnalysis_FreeBounds
    from OCP.TopAbs import TopAbs_EDGE

    edges = collection_type("shape_sequence")()
    wires = collection_type("shape_sequence")()
    for section in sections:
        for edge in unique_shapes(section, TopAbs_EDGE):
            edges.Append(edge)
    ShapeAnalysis_FreeBounds.ConnectEdgesToWires_s(edges, SURFACE_TOLERANCE, False, wires)
    if wires.Length() == 1 and wires.Value(1).Closed():
        return shape_cast("Wire")(wires.Value(1))
    return None


def fill_boundary(wire):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeFilling
    from OCP.GeomAbs import GeomAbs_C0
    from OCP.TopAbs import TopAbs_EDGE

    planar = BRepBuilderAPI_MakeFace(wire, True)
    if planar.IsDone():
        return planar.Face()
    # Three or four sides: a Coons surface runs exactly through them and stays inside the boundary. The plate
    # below can miss a metre-sized boundary by millimetres (an invalid face) or, on a sharp corner, balloon
    # metres away from it.
    patch = coons_boundary(wire)
    if patch is not None:
        return patch
    filling = BRepOffsetAPI_MakeFilling()
    for edge in unique_shapes(wire, TopAbs_EDGE):
        filling.Add(shape_cast("Edge")(edge), GeomAbs_C0)
    try:
        filling.Build()
    except RuntimeError as error:
        raise ValueError("Could not fill the selected boundary.") from error
    if not filling.IsDone():
        raise ValueError("Could not fill the selected boundary.")
    result = filling.Shape()
    if not is_valid(result):
        from OCP.ShapeFix import ShapeFix_Shape

        repair = ShapeFix_Shape(result)
        repair.SetMaxTolerance(SURFACE_TOLERANCE)
        repair.Perform()
        result = repair.Shape()
    if not hugs_boundary(result, wire):
        raise ValueError("Could not fill the selected boundary without bulging out of it. Split it into "
                         "three- or four-sided openings.")
    return result


def hugs_boundary(shape, wire, margin=0.25):
    """Whether a filling stays near its boundary: its box grows by at most `margin` x the boundary's size."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    def bounds(item):
        box = Bnd_Box()
        BRepBndLib.AddOptimal_s(item, box, False, False)
        return box

    outer, inner = bounds(shape), bounds(wire)
    grow = margin * math.sqrt(inner.SquareExtent())
    low, high = inner.CornerMin(), inner.CornerMax()
    near, far = outer.CornerMin(), outer.CornerMax()
    return all(near.Coord(axis) >= low.Coord(axis) - grow and far.Coord(axis) <= high.Coord(axis) + grow
               for axis in (1, 2, 3))


def coons_boundary(wire):
    """A Coons face through a boundary of three or four edges (one curve per side), or None."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.Geom import Geom_TrimmedCurve
    from OCP.GeomConvert import GeomConvert
    from OCP.GeomFill import GeomFill_BSplineCurves, GeomFill_CoonsStyle
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.gp import gp_Pnt

    curves = []
    reader = BRepTools_WireExplorer(wire)
    while reader.More():
        edge = reader.Current()
        if BRep_Tool.Degenerated_s(edge):
            return None
        adaptor = BRepAdaptor_Curve(edge)
        curve = Geom_TrimmedCurve(BRep_Tool.Curve_s(edge, 0.0, 0.0), adaptor.FirstParameter(), adaptor.LastParameter())
        if edge.Orientation() == TopAbs_REVERSED:
            curve.Reverse()
        spline = GeomConvert.CurveToBSplineCurve_s(curve)
        if spline.Degree() < 3:
            spline.IncreaseDegree(3)   # a Coons patch wants four poles a side: lines and arcs have fewer
        curves.append(spline)
        reader.Next()
    if len(curves) not in (3, 4):
        return None
    # The sides meet within the sewing tolerance; the Coons filling wants them to meet exactly.
    for index, curve in enumerate(curves):
        following = curves[(index + 1) % len(curves)]
        end, start = curve.EndPoint(), following.StartPoint()
        if end.Distance(start) > 10 * SURFACE_TOLERANCE:
            return None
        meet = gp_Pnt(end.XYZ().Added(start.XYZ()).Multiplied(0.5))
        curve.SetPole(curve.NbPoles(), meet)
        following.SetPole(1, meet)
    try:
        surface = GeomFill_BSplineCurves(*curves, GeomFill_CoonsStyle).Surface()
        face = BRepBuilderAPI_MakeFace(surface, SURFACE_TOLERANCE / 10).Face()
    except Exception as error:   # noqa: BLE001 - OCCT exceptions are plain Exceptions
        if not occt_error(error) and not isinstance(error, RuntimeError):
            raise
        return None
    return face if is_valid(face) and hugs_boundary(face, wire) else None


def sew_surfaces(request):
    return sew_shapes(placed_shape(source) for source in request["surfaces"])


def sew_shapes(shapes, tolerance=SURFACE_TOLERANCE):
    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
    from OCP.BRepLib import BRepLib
    from OCP.TopAbs import TopAbs_SHELL

    shapes = list(shapes)
    # The border of a G1 Loft built on a long, several-face side can sit a few microns off the side it grows from
    # (interpolated surface), more than the strict tolerance: try a little looser before giving up.
    # The border of an interpolated G1 Loft along a long side with a plane-to-fillet joint strays from the body's
    # edge by up to ~2e-5 of its length (0.4 mm on a 21 m side): without a looser last try the Loft stays open
    # along the fillet (a crack and a step in the shading). The last try scales with the model.
    size = max((shape_size(shape) for shape in shapes), default=0.0)
    steps = [tolerance * loosen for loosen in (1.0, 4.0, 10.0)]
    if 2.5e-5 * size > steps[-1]:
        steps.append(2.5e-5 * size)
    best = None   # (free edges, sewing) of the tightest tolerance that left the fewest open edges
    for sew_tolerance in steps:
        sewing = BRepBuilderAPI_Sewing(sew_tolerance)
        for shape in shapes:
            sewing.Add(shape)
        sewing.Perform()
        shape = sewing.SewedShape()
        if shape.IsNull() or shape.ShapeType() != TopAbs_SHELL or sewing.NbMultipleEdges():
            continue
        if best is None or sewing.NbFreeEdges() < best[0]:
            best = sewing.NbFreeEdges(), sewing, shape
        if not sewing.NbFreeEdges():
            break   # nothing left open: the looser tries are not needed
    if best is None:
        raise ValueError("The open boundaries must meet in 3D and form one shell. Align the surfaces before sewing.")
    _, sewing, shape = best
    shell = shape_cast("Shell")(shape)
    if not sewing.NbFreeEdges() and BRep_Tool.IsClosed_s(shell):
        # Sewing leaves the Closed flag unset on some shells with a degenerate pole.
        shell.Closed(True)
        solid = BRepBuilderAPI_MakeSolid(shell).Solid()
        if not BRepLib.OrientClosedSolid_s(solid):
            raise ValueError("Could not orient the closed shell as a solid.")
        return solid
    return shell


REFIT_CONSTRAINTS = {"FREE": 0, "G0": 1, "G1": 2, "G2": 3}   # end values + derivatives kept by each continuity


def _basis_derivatives(knots, degree, count, t, order):
    """Values and derivatives up to `order` of all `count` B-spline basis functions at `t` (flat clamped knots),
    as rows[k][j] (The NURBS Book, A2.3)."""
    p = degree
    if t >= knots[count]:
        span = count - 1
    elif t <= knots[p]:
        span = p
    else:
        low, high = p, count
        span = (low + high) // 2
        while t < knots[span] or t >= knots[span + 1]:
            low, high = (low, span) if t < knots[span] else (span, high)
            span = (low + high) // 2
    ndu = [[0.0] * (p + 1) for _ in range(p + 1)]
    ndu[0][0] = 1.0
    left, right = [0.0] * (p + 1), [0.0] * (p + 1)
    for j in range(1, p + 1):
        left[j], right[j] = t - knots[span + 1 - j], knots[span + j] - t
        saved = 0.0
        for r in range(j):
            ndu[j][r] = right[r + 1] + left[j - r]
            temp = ndu[r][j - 1] / ndu[j][r]
            ndu[r][j] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        ndu[j][j] = saved
    top = min(order, p)
    local = [[0.0] * (p + 1) for _ in range(order + 1)]
    local[0] = [ndu[j][p] for j in range(p + 1)]
    for r in range(p + 1):
        s1, s2 = 0, 1
        a = [[0.0] * (p + 1) for _ in range(2)]
        a[0][0] = 1.0
        for k in range(1, top + 1):
            d, rk, pk = 0.0, r - k, p - k
            if r >= k:
                a[s2][0] = a[s1][0] / ndu[pk + 1][rk]
                d = a[s2][0] * ndu[rk][pk]
            j1 = 1 if rk >= -1 else -rk
            j2 = k - 1 if r - 1 <= pk else p - r
            for j in range(j1, j2 + 1):
                a[s2][j] = (a[s1][j] - a[s1][j - 1]) / ndu[pk + 1][rk + j]
                d += a[s2][j] * ndu[rk + j][pk]
            if r <= pk:
                a[s2][k] = -a[s1][k - 1] / ndu[pk + 1][r]
                d += a[s2][k] * ndu[r][pk]
            local[k][r] = d
            s1, s2 = s2, s1
    factor = p
    for k in range(1, top + 1):
        local[k] = [value * factor for value in local[k]]
        factor *= p - k
    rows = [[0.0] * count for _ in range(order + 1)]
    for k in range(order + 1):
        for j in range(p + 1):
            rows[k][span - p + j] = local[k][j]
    return rows


def _solve(matrix, columns):
    """Solve matrix @ X = columns (lists of rows) by Gauss-Jordan elimination with partial pivoting."""
    size = len(matrix)
    work = [list(matrix[i]) + list(columns[i]) for i in range(size)]
    for col in range(size):
        pivot = max(range(col, size), key=lambda row: abs(work[row][col]))
        if abs(work[pivot][col]) < 1e-300:
            raise ValueError("Refit could not solve for the control points. Use fewer spans.")
        work[col], work[pivot] = work[pivot], work[col]
        lead = work[col]
        inverse = 1.0 / lead[col]
        lead[:] = [value * inverse for value in lead]
        for row in range(size):
            if row != col and (factor := work[row][col]):
                target = work[row]
                for index in range(col, len(target)):
                    target[index] -= factor * lead[index]
    return [row[size:] for row in work]


def _fit_operator(low, high, degree, spans, ends, flatness):
    """Linear least-squares fit of a clamped B-spline with uniform knots on [low, high].

    Returns (knots, slots, matrix): `slots` lists the data the fit reads, as (parameter, derivative order),
    and pole[a] = sum(matrix[a][i] * data[i]). The first `ends` slots at each end (value and derivatives)
    are met exactly, the samples in between in the least-squares sense, with `flatness` adding a fairing term
    on the poles' second differences."""
    count = degree + spans
    knots = [low] * (degree + 1) + [low + (high - low) * i / spans for i in range(1, spans)] + [high] * (degree + 1)
    ends = min(ends, count // 2, degree + 1)
    samples = max(3 * count + 4, 16)
    params = [low + (high - low) * i / (samples - 1) for i in range(samples)]
    slots = [(t, 0) for t in params] + [(low, k) for k in range(ends)] + [(high, k) for k in range(ends)]
    width = len(slots)
    rows = [_basis_derivatives(knots, degree, count, t, 0)[0] for t in params]
    start = _basis_derivatives(knots, degree, count, low, max(ends - 1, 0))
    finish = _basis_derivatives(knots, degree, count, high, max(ends - 1, 0))
    coefficients = [None] * count   # each pole as a linear combination of the data slots
    for k in range(ends):
        for row, pole, slot in ((start[k], k, samples + k), (finish[k], count - 1 - k, samples + ends + k)):
            combination = [0.0] * width
            combination[slot] = 1.0
            for j, weight in enumerate(row):
                if j != pole and weight and coefficients[j] is not None:
                    combination = [a - weight * b for a, b in zip(combination, coefficients[j])]
            coefficients[pole] = [value / row[pole] for value in combination]
    free = [index for index in range(count) if coefficients[index] is None]
    if free:
        fixed = [index for index in range(count) if coefficients[index] is not None]
        # Second differences of the poles (first differences for a polyline) measure how far they bend.
        step = 2 if degree > 1 and count > 2 else 1
        fairing = []
        for i in range(count - step):
            row = [0.0] * count
            if step == 2:
                row[i], row[i + 1], row[i + 2] = 1.0, -2.0, 1.0
            else:
                row[i], row[i + 1] = -1.0, 1.0
            fairing.append(row)

        def normal(lines):
            return [[sum(line[a] * line[b] for line in lines) for b in free] for a in free]
        data_normal = normal(rows)
        fair_normal = normal(fairing) if fairing else [[0.0] * len(free) for _ in free]
        trace = sum(data_normal[i][i] for i in range(len(free)))
        fair_trace = sum(fair_normal[i][i] for i in range(len(free))) or 1.0
        weight = 20 * flatness * trace / fair_trace   # 1 is already a strong fairing
        matrix = [[data_normal[i][j] + weight * fair_normal[i][j] + (1e-12 * trace if i == j else 0.0)
                   for j in range(len(free))] for i in range(len(free))]

        def fixed_part(line):
            part = [0.0] * width
            for index in fixed:
                if line[index]:
                    part = [a + line[index] * b for a, b in zip(part, coefficients[index])]
            return part
        right = [[0.0] * width for _ in free]
        for sample, line in enumerate(rows):
            # Residual: line[free] . c_free - (data[sample] - fixed part of line)
            target = [-value for value in fixed_part(line)]
            target[sample] += 1.0
            for a, index in enumerate(free):
                if line[index]:
                    right[a] = [r + line[index] * value for r, value in zip(right[a], target)]
        if weight:
            for line in fairing:
                part = fixed_part(line)
                for a, index in enumerate(free):
                    if line[index]:
                        right[a] = [r - weight * line[index] * value for r, value in zip(right[a], part)]
        for index, solution in zip(free, _solve(matrix, right)):
            coefficients[index] = solution
    return knots, slots, coefficients, samples, ends


def refit_surface(spline, refit):
    """A B-spline surface with the requested degree and number of spans in U and V, fitted to `spline`.
    Continuity G0 keeps the boundary curves' ends, G1/G2 also the cross derivatives there; Free fits the
    surface alone. Returns (surface, largest boundary deviation in mm)."""
    from OCP.Geom import Geom_BSplineSurface
    from OCP.gp import gp_Pnt

    degrees = [int(value) for value in refit.get("degree", (3, 3))]
    spans = [int(value) for value in refit.get("spans", (1, 1))]
    if not all(1 <= value <= 9 for value in degrees) or not all(1 <= value <= 64 for value in spans):
        raise ValueError("Refit needs a degree of 1 to 9 and 1 to 64 spans in each direction.")
    ends = REFIT_CONSTRAINTS.get(refit.get("continuity", "G0"), 1)
    flatness = max(0.0, float(refit.get("flatness", 0.0)))
    weight = float(refit.get("weight", 1.0))
    if not (math.isfinite(flatness) and math.isfinite(weight) and weight > 0):
        raise ValueError("Invalid refit settings.")
    u0, u1, v0, v1 = spline.Bounds()
    ranges = ((u0, u1), (v0, v1))
    fits = [_fit_operator(low, high, degree, count, ends, flatness)
            for (low, high), degree, count in zip(ranges, degrees, spans)]
    # Flatness fairs the inside only: the boundary rows (and their cross-derivative rows) use the plain fit,
    # so the edges keep following the neighbouring faces.
    plain = fits if not flatness else [_fit_operator(low, high, degree, count, ends, 0.0)
                                       for (low, high), degree, count in zip(ranges, degrees, spans)]
    (u_knots, u_slots, u_matrix, _, u_ends), (v_knots, v_slots, v_matrix, v_samples, _) = fits
    u_plain, v_plain = plain[0][2], plain[1][2]

    def sample(u, k, v, l):
        if k == 0 and l == 0:
            return spline.Value(u, v).Coord()
        return spline.DN(u, v, k, l).Coord()
    grid = [[sample(u, k, v, l) for v, l in v_slots] for u, k in u_slots]
    # Fit along U for every V slot, then along V: poles = Mu . G . Mv^T, one coordinate at a time.
    half = [[tuple(sum(m * grid[i][j][axis] for i, m in enumerate(fair if j < v_samples else line) if m)
                   for axis in range(3)) for j in range(len(v_slots))] for fair, line in zip(u_matrix, u_plain)]
    inner = range(u_ends, len(half) - u_ends)
    poles = [[tuple(sum(m * row[j][axis] for j, m in enumerate(line) if m) for axis in range(3))
              for line in (v_matrix if a in inner else v_plain)] for a, row in enumerate(half)]

    pole_array = collection_type("pnt_array2")(1, len(poles), 1, len(poles[0]))
    for i, row in enumerate(poles, 1):
        for j, point in enumerate(row, 1):
            pole_array.SetValue(i, j, gp_Pnt(*point))

    def knot_arrays(knots, degree):
        values = sorted(set(knots))
        array, multiplicities = collection_type("real_array")(1, len(values)), collection_type("int_array")(1, len(values))
        for index, value in enumerate(values, 1):
            array.SetValue(index, value)
            multiplicities.SetValue(index, degree + 1 if index in {1, len(values)} else 1)
        return array, multiplicities
    (uk, um), (vk, vm) = knot_arrays(u_knots, degrees[0]), knot_arrays(v_knots, degrees[1])
    surface = Geom_BSplineSurface(pole_array, uk, vk, um, vm, degrees[0], degrees[1])
    if abs(weight - 1.0) > 1e-9:
        for i in range(2, len(poles)):
            for j in range(2, len(poles[0])):
                surface.SetWeight(i, j, weight)
    deviation = 0.0
    for index in range(41):
        f = index / 40
        for u, v in ((u0 + (u1 - u0) * f, v0), (u0 + (u1 - u0) * f, v1), (u0, v0 + (v1 - v0) * f),
                     (u1, v0 + (v1 - v0) * f)):
            deviation = max(deviation, spline.Value(u, v).Distance(surface.Value(u, v)))
    return surface, deviation


def surface_controls(shape, face_index, refit=None):
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepTools import BRepTools
    from OCP.Geom import Geom_RectangularTrimmedSurface
    from OCP.GeomAbs import GeomAbs_Plane
    from OCP.GeomConvert import GeomConvert
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_SOLID, TopAbs_VERTEX
    from OCP.gp import gp_Vec

    face = face_at(shape, face_index)
    faces = list(shape_faces(shape))
    bounds = BRepTools.UVBounds_s(face)
    surface = BRep_Tool.Surface_s(face)
    rectangular = BRepBuilderAPI_MakeFace(surface, *bounds, SURFACE_TOLERANCE).Face()
    actual, full = GProp_GProps(), GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, actual)
    BRepGProp.SurfaceProperties_s(rectangular, full)
    if not math.isclose(actual.Mass(), full.Mass(), rel_tol=1e-5, abs_tol=1e-8):
        raise ValueError("Edit Surface needs a face with a four-sided U/V boundary.")
    trimmed = Geom_RectangularTrimmedSurface(surface, *bounds)
    spline = GeomConvert.SurfaceToBSplineSurface_s(trimmed)
    if spline.IsUClosed() or spline.IsVClosed():
        raise ValueError("Split the surface at its seam to open the U/V control net before editing.")
    spline.IncreaseDegree(max(3, spline.UDegree()), max(3, spline.VDegree()))
    original = spline.UDegree(), spline.VDegree(), spline.NbUPoles(), spline.NbVPoles()
    deviation = 0.0
    if refit:
        spline, deviation = refit_surface(spline, refit)

    box_offset = None
    if (len(faces) == 6 and len(unique_shapes(shape, TopAbs_SOLID)) == 1
            and all(BRepAdaptor_Surface(item).GetType() == GeomAbs_Plane for item in faces)):
        frame = BRepAdaptor_Surface(face).Plane().Position()
        u, v, normal = (gp_Vec(axis) for axis in (frame.XDirection(), frame.YDirection(), frame.Direction()))
        vertices = [BRep_Tool.Pnt_s(shape_cast("Vertex")(item)) for item in unique_shapes(shape, TopAbs_VERTEX)]
        corners = [gp_Vec(frame.Location(), point) for point in vertices]
        depth = max((corner.Dot(normal) for corner in corners), key=abs)
        limits = (bounds[:2], bounds[2:], (0., depth))
        corner_keys = {
            tuple(min(range(2), key=lambda index: abs(value - pair[index])) for value, pair in zip(values, limits))
            for values in ([corner.Dot(axis) for axis in (u, v, normal)] for corner in corners)
            if all(min(abs(value - limit) for limit in pair) <= SURFACE_TOLERANCE
                   for value, pair in zip(values, limits))
        }
        if len(vertices) == len(corner_keys) == 8 and abs(depth) > SURFACE_TOLERANCE:
            box_offset = normal.Multiplied(depth)
    return face, faces, spline, box_offset, (original, deviation)


def deform_surface(request, *, control_net=False):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepTools import BRepTools
    from OCP.Geom import Geom_BSplineSurface
    from OCP.GeomLib import GeomLib_IsPlanarSurface
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.collections import Array1_double, Array1_int, Array2_gp_Pnt
    from OCP.gp import gp_Vec

    shape = read_shape(request["brep"])
    refit = request.get("refit")
    face, faces, spline, box_offset, (source, deviation) = surface_controls(shape, request["face"], refit)
    rows, columns = spline.NbUPoles(), spline.NbVPoles()
    keep_boundary = len(faces) > 1 and box_offset is None
    original = [[spline.Pole(u, v) for v in range(1, columns + 1)] for u in range(1, rows + 1)]
    # A refit face joined to others is sewn back with a tolerance that covers how far its edges moved.
    tolerance = SURFACE_TOLERANCE
    if refit and keep_boundary and deviation > SURFACE_TOLERANCE / 2:
        from OCP.Bnd import Bnd_Box
        from OCP.BRepBndLib import BRepBndLib

        box = Bnd_Box()
        BRepBndLib.Add_s(face, box)
        limit = max(0.01, 0.002 * math.sqrt(box.SquareExtent()))
        if deviation > limit:
            raise ValueError(f"The refit moves the face edges up to {deviation:.3g} mm off the neighbouring faces. "
                             "Add spans or raise the degree.")
        tolerance = max(SURFACE_TOLERANCE, 2.5 * deviation)
    if control_net:
        return {"poles": [[list(point.Coord()) for point in row] for row in original],
                "keep_boundary": keep_boundary, "degree": list(source[:2]),
                "spans": [source[2] - source[0], source[3] - source[1]], "deviation": deviation}
    if tuple(request["size"]) != (rows, columns):
        raise ValueError("The surface control net has changed since this edit.")
    if not request["offsets"] and not refit:
        return shape
    for u, v, offset in request["offsets"]:
        if not (0 <= u < rows and 0 <= v < columns and len(offset) == 3 and all(map(math.isfinite, offset))):
            raise ValueError("Invalid surface control point.")
        if keep_boundary and (u in {0, rows - 1} or v in {0, columns - 1}):
            raise ValueError("Boundary points are fixed on this joined face.")
        spline.SetPole(u + 1, v + 1, original[u][v].Translated(gp_Vec(*offset)))

    def make_face(surface):
        result = BRepBuilderAPI_MakeFace(surface, SURFACE_TOLERANCE).Face()
        if GeomLib_IsPlanarSurface(surface, 1e-8).IsPlanar():
            planar = BRepBuilderAPI_MakeFace(BRepTools.OuterWire_s(result), True)
            if planar.IsDone():
                return planar.Face()
        return result

    updated = make_face(spline)
    if len(faces) == 1:
        return updated
    if box_offset is None:
        result = sew_shapes([updated, *(other for other in faces if not face.IsSame(other))], tolerance)
    else:
        fixed = [[point.Translated(box_offset) for point in row] for row in original]
        moved = [[spline.Pole(u + 1, v + 1) for v in range(columns)] for u in range(rows)]

        def knots(along_u):
            count = spline.NbUKnots() if along_u else spline.NbVKnots()
            values, multiplicities = Array1_double(1, count), Array1_int(1, count)
            for index in range(1, count + 1):
                values.SetValue(index, spline.UKnot(index) if along_u else spline.VKnot(index))
                multiplicities.SetValue(index, spline.UMultiplicity(index) if along_u else spline.VMultiplicity(index))
            return values, multiplicities, spline.UDegree() if along_u else spline.VDegree()

        def linear():
            values, multiplicities = Array1_double(1, 2), Array1_int(1, 2)
            for index in (1, 2):
                values.SetValue(index, index - 1.0)
                multiplicities.SetValue(index, 2)
            return values, multiplicities, 1

        def spline_face(grid, first, second):
            # Same knots as the edited face along its edges, so the walls meet it exactly (a refit face has
            # several spans, where a Bezier through its poles would be another curve).
            poles = Array2_gp_Pnt(1, len(grid), 1, len(grid[0]))
            for u, row in enumerate(grid, 1):
                for v, point in enumerate(row, 1):
                    poles.SetValue(u, v, point)
            (uk, um, ud), (vk, vm, vd) = first, second
            return make_face(Geom_BSplineSurface(poles, uk, vk, um, vm, ud, vd))

        walls = [spline_face(list(zip(moved[u], fixed[u])), knots(False), linear()) for u in (0, -1)]
        walls.extend(spline_face([(first[v], last[v]) for first, last in zip(moved, fixed)], knots(True), linear())
                     for v in (0, -1))
        result = sew_shapes([updated, spline_face(fixed, knots(True), knots(False)), *walls])
    if unique_shapes(shape, TopAbs_SOLID) and not unique_shapes(result, TopAbs_SOLID):
        raise ValueError("The edit would open the solid. Try a smaller displacement.")
    return result


def connected_wire(edges, tolerance=0.0001):
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.ShapeAnalysis import ShapeAnalysis_FreeBounds
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_VERTEX
    from OCP.TopExp import TopExp

    sequence, wires = collection_type("shape_sequence")(), collection_type("shape_sequence")()
    count = len(edges)
    for edge in edges:
        sequence.Append(edge)
    ShapeAnalysis_FreeBounds.ConnectEdgesToWires_s(sequence, tolerance, False, wires)
    if wires.Length() != 1:
        raise ValueError("Curve endpoints must form one connected chain.")
    wire = shape_cast("Wire")(wires.Value(1))
    edges = unique_shapes(wire, TopAbs_EDGE)
    vertices = unique_shapes(wire, TopAbs_VERTEX)
    if len(edges) != count or len(vertices) != count + (0 if wire.Closed() else 1):
        raise ValueError("Select a chain of curves without branches or overlapping edges.")
    endpoints = [vertex for edge in edges for vertex in (TopExp.FirstVertex_s(shape_cast("Edge")(edge)),
                                                        TopExp.LastVertex_s(shape_cast("Edge")(edge)))]
    if (any(sum(vertex.IsSame(end) for end in endpoints) > 2 for vertex in vertices)
            or not is_valid(wire)):
        raise ValueError("Open CASCADE could not join these curves into a valid profile.")
    return wire


def split_curve(request):
    """Cut a curve in two at the point nearest `point` (curve-local mm). An open curve gives two wires, the
    longer first; a closed one opens there into a single wire that starts and ends at the cut."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeVertex, BRepBuilderAPI_MakeWire
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.gp import gp_Pnt

    wire = shape_cast("Wire")(make_wire(request["profile"]))
    edges = []
    explorer = BRepTools_WireExplorer(wire)
    while explorer.More():
        edges.append(shape_cast("Edge")(explorer.Current()))
        explorer.Next()
    hit = BRepBuilderAPI_MakeVertex(gp_Pnt(*request["point"])).Vertex()

    def nearest(edge):
        proximity = BRepExtrema_DistShapeShape(hit, edge)
        if not proximity.IsDone() or proximity.NbSolution() == 0:
            return math.inf, None
        return proximity.Value(), proximity
    scored = [(*nearest(edge), index) for index, edge in enumerate(edges)]
    distance, proximity, index = min(scored, key=lambda item: item[0])
    if proximity is None:
        raise ValueError("Point at the curve to split it.")
    edge = edges[index]
    first, last = BRep_Tool.Range_s(edge)
    curve = BRep_Tool.Curve_s(edge, first, last)
    if not edge.Location().IsIdentity():
        curve = curve.Transformed(edge.Location().Transformation())
    parameter = proximity.ParOnEdgeS2(1)[0] if "OnEdge" in str(proximity.SupportTypeShape2(1)) else (
        first if curve.Value(first).Distance(proximity.PointOnShape2(1)) < curve.Value(last).Distance(
            proximity.PointOnShape2(1)) else last)
    span = last - first
    reversed_edge = edge.Orientation() == TopAbs_REVERSED
    # Pieces along the wire's direction: an edge used reversed runs from `last` to `first`.
    margin = span * 1e-6
    near_start = parameter - first <= margin if not reversed_edge else last - parameter <= margin
    near_end = last - parameter <= margin if not reversed_edge else parameter - first <= margin
    closed = wire.Closed()
    if not closed and ((index == 0 and near_start) or (index == len(edges) - 1 and near_end)):
        raise ValueError("Pick a point inside the curve, not at its end.")

    def piece(low, high):
        made = BRepBuilderAPI_MakeEdge(curve, low, high).Edge()
        return made.Reversed() if reversed_edge else made

    if near_start or near_end:
        cut = index if near_start else index + 1   # split at a corner between edges
        before, after = edges[:cut], edges[cut:]
    else:
        head, tail = (piece(first, parameter), piece(parameter, last))
        if reversed_edge:
            head, tail = tail, head
        before, after = [*edges[:index], head], [tail, *edges[index + 1:]]

    def build(chain):
        maker = BRepBuilderAPI_MakeWire()
        for item in chain:
            maker.Add(shape_cast("Edge")(item))
        if not maker.IsDone():
            raise ValueError("The curve could not be split there.")
        return maker.Wire()

    def encoded(shape):
        props = GProp_GProps()
        BRepGProp.LinearProperties_s(shape, props)
        return props.Mass(), {"kind": "WIRE", "closed": False, "brep": pack_shape(shape)}

    if closed:
        return {"wires": [encoded(build([*after, *before]))[1]]}
    pieces = sorted((encoded(build(chain)) for chain in (before, after) if chain), key=lambda item: -item[0])
    return {"wires": [data for _, data in pieces]}


def join_curves(request):
    """Open curves with matching ends as one WIRE. `flat` tells whether it lies in the local XY plane; a closed
    wire in another plane comes in a frame of its own (`frame`, 3x4 as in duplicate_curves), so it can be filled."""
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepBuilderAPI import BRepBuilderAPI_FindPlane, BRepBuilderAPI_Transform
    from OCP.Bnd import Bnd_Box
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.gp import gp_Ax3, gp_Trsf

    edges = []
    extent = Bnd_Box()
    for item in request["curves"]:
        profile = placed_shape(item)
        if profile.Closed():
            raise ValueError("Select open curves to join.")
        BRepBndLib.Add_s(profile, extent)
        edges.extend(unique_shapes(profile, TopAbs_EDGE))
    # Snapped ends differ by float32 rounding of the objects' placements, as in make_regions. `reach` is how far
    # from the world origin the curves lie: the rounding grows with it.
    size = 0.0 if extent.IsVoid() else math.sqrt(extent.SquareExtent())
    wire = connected_wire(edges, max(0.0001, 2e-6 * max(size, request.get("reach", 0.0))))
    closed = wire.Closed()
    bounds = Bnd_Box()
    BRepBndLib.AddOptimal_s(wire, bounds, False, False)
    flat = max(abs(bounds.CornerMin().Z()), abs(bounds.CornerMax().Z())) <= 1e-4
    frame = None
    if closed and not flat and (plane := BRepBuilderAPI_FindPlane(wire, 1e-4)).Found():
        axes = gp_Ax3(plane.Plane().Position().Ax2())
        normal = axes.Direction().Coord()
        if normal[max(range(3), key=lambda i: abs(normal[i]))] < 0:
            axes.ZReverse()
            axes.YReverse()   # keeps the frame right-handed
        to_local = gp_Trsf()
        to_local.SetTransformation(axes)
        wire = shape_cast("Wire")(BRepBuilderAPI_Transform(wire, to_local, True).Shape())
        columns = [item.Coord() for item in (axes.XDirection(), axes.YDirection(), axes.Direction(), axes.Location())]
        frame = [list(row) for row in zip(*columns)]
        flat = True
    return {"kind": "WIRE", "closed": closed, "brep": pack_shape(wire), "flat": flat, "frame": frame}


def duplicate_curves(request):
    """Copy picked body edges (and the outline of picked faces) as independent CAD curves.

    Edges that meet end to end on the body join into one wire; a branch or a gap starts another. Coordinates
    stay in the body's local millimetres. A flat wire also gets a frame (3x4, axes + origin in that space)
    with Z square to its plane, and its B-rep comes in that frame, so the new curve extrudes along its normal."""
    from collections import Counter

    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import (BRepBuilderAPI_FindPlane, BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeVertex,
                                    BRepBuilderAPI_MakeWire, BRepBuilderAPI_Transform)
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.GProp import GProp_GProps
    from OCP.ShapeAnalysis import ShapeAnalysis_FreeBounds
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_REVERSED
    from OCP.TopExp import TopExp, TopExp_Explorer
    from OCP.gp import gp_Ax3, gp_Dir, gp_Trsf, gp_Vec

    body = read_shape(request["brep"])
    index = shape_index(body, TopAbs_EDGE)
    picked = []
    for number in dict.fromkeys(request.get("edges") or ()):
        if not 1 <= number <= index.Extent():
            raise ValueError("A selected edge is no longer on the body. Select it again.")
        picked.append(number)
    faces = [face_at(body, number) for number in dict.fromkeys(request.get("faces") or ())]
    # Outline of the picked faces: an edge two of them share (or a seam, used twice by one face) lies inside.
    uses = Counter()
    for face in faces:
        explorer = TopExp_Explorer(face, TopAbs_EDGE)
        while explorer.More():
            uses[index.FindIndex(explorer.Current())] += 1
            explorer.Next()
    picked.extend(number for number, count in uses.items() if count == 1 and number not in picked)
    chosen = [shape_cast("Edge")(index.FindKey(number)) for number in picked]
    chosen = [edge for edge in chosen if not BRep_Tool.Degenerated_s(edge)]
    if not chosen:
        raise ValueError("Select edges or faces of a CAD body to copy them as curves.")

    sequence, wires = collection_type("shape_sequence")(), collection_type("shape_sequence")()
    for edge in chosen:
        sequence.Append(edge)
    # Shared vertices only: edges join where the body joins them, never across a gap.
    ShapeAnalysis_FreeBounds.ConnectEdgesToWires_s(sequence, 1e-7, True, wires)

    def fresh(wire):
        """The same chain on new vertices and edges carrying only their 3D curves (no ties to the body)."""
        made_vertices = []

        def vertex(old):
            for previous, made in made_vertices:
                if previous.IsSame(old):
                    return made
            made = BRepBuilderAPI_MakeVertex(BRep_Tool.Pnt_s(old)).Vertex()
            made_vertices.append((old, made))
            return made

        ordered = []
        walker = BRepTools_WireExplorer(wire)
        while walker.More():
            ordered.append(walker.Current())
            walker.Next()
        maker = BRepBuilderAPI_MakeWire()
        for edge in ordered:
            first, last = BRep_Tool.Range_s(edge)
            curve = BRep_Tool.Curve_s(edge, first, last)
            if curve is None:
                raise ValueError("A selected edge has no 3D curve to copy.")
            # This overload already applies the edge's location: transforming again would misplace it.
            reversed_edge = edge.Orientation() == TopAbs_REVERSED
            # Without CumOri these are the curve's own ends (first -> last), whatever the edge's orientation.
            start, end = TopExp.FirstVertex_s(edge), TopExp.LastVertex_s(edge)
            made = BRepBuilderAPI_MakeEdge(curve, vertex(start), vertex(end), first, last)
            if not made.IsDone():
                raise ValueError("Open CASCADE could not copy a selected edge.")
            copy = made.Edge()
            maker.Add(shape_cast("Edge")(copy.Reversed()) if reversed_edge else copy)
            if not maker.IsDone():
                raise ValueError("Open CASCADE could not join the copied edges.")
        return maker.Wire()

    def frame(wire):
        plane = BRepBuilderAPI_FindPlane(wire, 1e-4)
        if not plane.Found():
            return None   # a single straight edge or a 3D chain keeps the body's axes
        props = GProp_GProps()
        BRepGProp.LinearProperties_s(wire, props)
        center = props.CentreOfMass()
        normal = gp_Vec(plane.Plane().Axis().Direction())
        own = [edge for edge in unique_shapes(wire, TopAbs_EDGE)]
        sources = [face for face in faces if any(edge.IsSame(item) for edge in own
                                                 for item in unique_shapes(face, TopAbs_EDGE))]
        outward = face_normal_at(sources[0], center) if len(sources) == 1 else None
        if outward is not None:
            if normal.Dot(outward) < 0:
                normal.Reverse()
        else:
            values = (normal.X(), normal.Y(), normal.Z())
            if values[max(range(3), key=lambda i: abs(values[i]))] < 0:
                normal.Reverse()
        # X: the body's X laid into the plane (its Y when X is square to it).
        for axis in ((1, 0, 0), (0, 1, 0)):
            direction = gp_Vec(*axis) - normal.Multiplied(normal.Dot(gp_Vec(*axis)))
            if direction.Magnitude() > 1e-6:
                break
        return gp_Ax3(center, gp_Dir(normal), gp_Dir(direction))

    results = []
    for number in range(1, wires.Length() + 1):
        original = shape_cast("Wire")(wires.Value(number))
        wire = fresh(original)
        closed = bool(BRep_Tool.IsClosed_s(wire)) or bool(wire.Closed())
        entry = {"frame": None}
        axes = frame(original)
        if axes is not None:
            to_local = gp_Trsf()
            to_local.SetTransformation(axes)   # body space -> frame
            wire = shape_cast("Wire")(BRepBuilderAPI_Transform(wire, to_local, True).Shape())
            origin, x, y, z = axes.Location(), axes.XDirection(), axes.YDirection(), axes.Direction()
            entry["frame"] = [[x.X(), y.X(), z.X(), origin.X()],
                              [x.Y(), y.Y(), z.Y(), origin.Y()],
                              [x.Z(), y.Z(), z.Z(), origin.Z()]]
        props = GProp_GProps()
        BRepGProp.LinearProperties_s(wire, props)
        entry["profile"] = {"kind": "WIRE", "closed": closed, "brep": pack_shape(wire)}
        results.append((props.Mass(), entry))
    return {"wires": [entry for _, entry in sorted(results, key=lambda item: -item[0])]}
def wire_sketch(request):
    """The same curve as an editable sketch, when it is exactly one: a chain of straight segments (POLY), one
    circular arc (ARC) or one spline (BEZIER with control points). {"sketch": None} for anything else."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.GeomAbs import GeomAbs_BezierCurve, GeomAbs_BSplineCurve, GeomAbs_Circle, GeomAbs_Line
    from OCP.GeomConvert import GeomConvert
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_REVERSED

    wire = shape_cast("Wire")(make_wire(request["profile"]))
    explorer, chain = BRepTools_WireExplorer(wire), []
    while explorer.More():
        chain.append(explorer.Current())
        explorer.Next()
    if not chain or len(chain) != len(unique_shapes(wire, TopAbs_EDGE)):
        return {"sketch": None}

    def coordinates(point):
        # Rounding left by an intersection must not lift a flat curve off its plane.
        return [0.0 if abs(value) < 1e-7 else value for value in point.Coord()]

    curves = [BRepAdaptor_Curve(edge) for edge in chain]
    ends = []
    for edge, curve in zip(chain, curves):
        pair = [coordinates(curve.Value(t)) for t in (curve.FirstParameter(), curve.LastParameter())]
        ends.append(pair[::-1] if edge.Orientation() == TopAbs_REVERSED else pair)
    if any(math.dist(before[1], after[0]) > 1e-3 for before, after in zip(ends, ends[1:])):
        return {"sketch": None}
    closed = math.dist(ends[0][0], ends[-1][1]) <= 1e-3
    if closed and not request["profile"]["closed"]:
        return {"sketch": None}   # a contour cut open at one point: as a sketch it would close again
    if all(curve.GetType() == GeomAbs_Line for curve in curves):
        points = [ends[0][0], *(end for _, end in ends)]
        if closed:
            points.pop()
        if len(points) < (3 if closed else 2):
            return {"sketch": None}
        return {"sketch": {"kind": "POLY", "points": points, "closed": closed}}
    if closed:
        return {"sketch": None}
    if len(curves) > 1:
        # A trimmed circle keeps the joint at its start: neighbouring arcs of one circle are one arc.
        if any(curve.GetType() != GeomAbs_Circle for curve in curves):
            return {"sketch": None}
        circles = [curve.Circle() for curve in curves]
        axis = circles[0].Axis().Direction()
        turns = [circle.Axis().Direction().Dot(axis) * (-1 if edge.Orientation() == TopAbs_REVERSED else 1)
                 for circle, edge in zip(circles, chain)]
        sweeps = [curve.LastParameter() - curve.FirstParameter() for curve in curves]
        if (any(circle.Location().Distance(circles[0].Location()) > 1e-4
                or abs(circle.Radius() - circles[0].Radius()) > 1e-4 for circle in circles)
                or any(abs(turn - turns[0]) > 1e-6 for turn in turns) or sum(sweeps) > 2 * math.pi - 1e-6):
            return {"sketch": None}
        left = sum(sweeps) / 2
        for edge, curve, sweep in zip(chain, curves, sweeps):
            if left <= sweep:
                break
            left -= sweep
        at = curve.LastParameter() - left if edge.Orientation() == TopAbs_REVERSED else curve.FirstParameter() + left
        points = [ends[0][0], coordinates(curve.Value(at)), ends[-1][1]]
        return {"sketch": {"kind": "ARC", "points": points, "closed": False}, "merged": True}
    curve, (start, end) = curves[0], ends[0]
    first, last = curve.FirstParameter(), curve.LastParameter()
    if curve.GetType() == GeomAbs_Circle:
        middle = coordinates(curve.Value((first + last) / 2))
        return {"sketch": {"kind": "ARC", "points": [start, middle, end], "closed": False}}
    if curve.GetType() not in {GeomAbs_BezierCurve, GeomAbs_BSplineCurve}:
        return {"sketch": None}
    source = BRep_Tool.Curve_s(chain[0], first, last)
    spline = GeomConvert.CurveToBSplineCurve_s(source)
    if spline.IsPeriodic():
        spline.SetNotPeriodic()
    spline.Segment(first, last)
    if spline.IsRational() or spline.NbPoles() < 2:
        return {"sketch": None}
    if chain[0].Orientation() == TopAbs_REVERSED:
        spline.Reverse()
    knots = [spline.Knot(index) for index in range(1, spline.NbKnots() + 1)
             for _ in range(spline.Multiplicity(index))]
    if len(knots) != spline.NbPoles() + spline.Degree() + 1:
        return {"sketch": None}
    return {"sketch": {"kind": "BEZIER", "spline_type": "CONTROL", "closed": False,
                       "points": [coordinates(spline.Pole(index)) for index in range(1, spline.NbPoles() + 1)],
                       "spline_degree": spline.Degree(), "spline_knots": knots}}


def center_wire(request):
    """The curve moved so the middle of its bounds is the origin: {"profile": WIRE, "offset": [x, y, z]} where
    `offset` (mm, in the old space) is where the new origin was. A curve already centred comes back unchanged."""
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.Bnd import Bnd_Box
    from OCP.gp import gp_Trsf, gp_Vec

    profile = request["profile"]
    wire = shape_cast("Wire")(make_wire(profile))
    bounds = Bnd_Box()
    BRepBndLib.AddOptimal_s(wire, bounds, False, False)
    if bounds.IsVoid():
        return {"profile": profile, "offset": [0.0, 0.0, 0.0]}
    low, high = bounds.CornerMin(), bounds.CornerMax()
    offset = [(low.X() + high.X()) / 2, (low.Y() + high.Y()) / 2, (low.Z() + high.Z()) / 2]
    if max(abs(value) for value in offset) < 1e-6:
        return {"profile": profile, "offset": [0.0, 0.0, 0.0]}
    move = gp_Trsf()
    move.SetTranslation(gp_Vec(-offset[0], -offset[1], -offset[2]))
    moved = shape_cast("Wire")(BRepBuilderAPI_Transform(wire, move, True).Shape())
    closed = bool(profile.get("closed")) or bool(moved.Closed())
    return {"profile": {"kind": "WIRE", "closed": closed, "brep": pack_shape(moved)}, "offset": offset}


def rebuild_curve(request):
    """Points for an editable spline that follows `profile`: `count` points on the curve, evenly spaced by
    length ("FIT"), or `count` control points of a cubic B-spline fitted to it by least squares ("CONTROL",
    the same pole layout as a drawn Control Points spline). A chain of arcs and lines also gets its own knots
    (see `rebuild_knots`), returned as "knots". Coordinates stay in the profile's space."""
    from OCP.BRepAdaptor import BRepAdaptor_CompCurve
    from OCP.GCPnts import GCPnts_AbscissaPoint

    wire = shape_cast("Wire")(make_wire(request["profile"]))
    closed = bool(request["profile"].get("closed")) or bool(wire.Closed())
    count, mode = int(request["count"]), request.get("mode", "FIT")
    if count < (3 if closed else 2):
        raise ValueError("Use at least three points for a closed curve, or two for an open one.")
    if count > 500:
        raise ValueError("Use at most 500 points.")
    curve = BRepAdaptor_CompCurve(wire)
    start, end = curve.FirstParameter(), curve.LastParameter()
    length = GCPnts_AbscissaPoint.Length_s(curve)
    if length < 1e-9:
        raise ValueError("The curve has no length to rebuild.")

    def along(shares):
        points = []
        for share in shares:
            if share <= 0:
                parameter = start
            elif share >= 1:
                parameter = end
            else:
                parameter = GCPnts_AbscissaPoint(curve, share * length, start).Parameter()
            p = curve.Value(parameter)
            points.append([p.X(), p.Y(), p.Z()])
        return points

    if mode == "FIT":
        steps = count if closed else count - 1
        return {"points": along([index / steps for index in range(count)]), "closed": closed}

    degree = min(3, count - 1)
    if closed:
        knots = list(range(count + 2 * degree + 1))
        multiplicities = [1] * len(knots)
    else:
        knots = list(range(count - degree + 1))
        multiplicities = [degree + 1, *([1] * (len(knots) - 2)), degree + 1]
    samples = min(max(8 * count, 120), 1200)
    shares = [index / (samples if closed else samples - 1) for index in range(samples)]
    targets = along(shares)
    low, high = (knots[degree], knots[-1 - degree]) if closed else (knots[0], knots[-1])
    parameters = [low + share * (high - low) for share in shares]
    poles, deviation = fit_control_points(targets, parameters, knots, multiplicities, degree, count, closed)
    result = {"points": poles, "closed": closed, "degree": degree, "deviation": deviation}
    if not closed and degree == 3 and (layout := rebuild_knots(wire, count)) is not None:
        knots, multiplicities, stations = layout
        parameters = [interpolated(stations, knots, share) for share in shares]
        poles, deviation = fit_control_points(targets, parameters, knots, multiplicities, degree, count, closed)
        if deviation < result["deviation"]:
            flat = [value for value, times in zip(knots, multiplicities) for _ in range(times)]
            result.update(points=poles, deviation=deviation, knots=flat)
    return result


def interpolated(stations, values, at):
    """Piecewise linear map: the value at `at`, with `values` given at the increasing `stations`."""
    from bisect import bisect_right

    index = min(max(bisect_right(stations, at), 1), len(stations) - 1)
    first, last = stations[index - 1], stations[index]
    return values[index - 1] + (values[index] - values[index - 1]) * (at - first) / (last - first)


def rebuild_knots(wire, count):
    """Knots for `count` control points that follow an open chain of smoothly joined pieces whose curvature
    jumps at the joints (a line running into a fillet). Evenly spaced knots cannot bend that suddenly: the
    fitted spline swings to both sides of the source all along it, and a Loft from it shows the swings as wavy
    zebra stripes. A double knot at each joint lets the curvature jump there; the remaining knots go where the
    curve turns most. Returns (knots, multiplicities, the knots' shares of the length), or None when the chain
    has no such joints, has corners, or needs more points than `count`."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.GCPnts import GCPnts_AbscissaPoint
    from OCP.GeomAbs import GeomAbs_BSplineCurve
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.gp import gp_Pnt, gp_Vec

    pieces = []   # [length, turning, (tangent, curvature vector) at its start, the same at its end]
    explorer = BRepTools_WireExplorer(wire)
    while explorer.More():
        edge = explorer.Current()
        curve = BRepAdaptor_Curve(edge)
        breaks = [curve.FirstParameter(), curve.LastParameter()]
        if curve.GetType() == GeomAbs_BSplineCurve:   # a curve rebuilt this way before has its joints inside
            source = curve.BSpline()
            breaks[1:1] = [source.Knot(index) for index in range(2, source.NbKnots())
                           if source.Multiplicity(index) >= source.Degree() - 1
                           and breaks[0] < source.Knot(index) < breaks[1]]
        spans = list(zip(breaks, breaks[1:]))
        reverse = edge.Orientation() == TopAbs_REVERSED
        for first, last in reversed(spans) if reverse else spans:
            inset = 1e-6 * (last - first)   # stay on this side of a joint inside a B-spline
            frames = []
            for index in range(33):
                point, tangent, bend = gp_Pnt(), gp_Vec(), gp_Vec()
                curve.D2(first + inset + (last - first - 2 * inset) * index / 32, point, tangent, bend)
                speed = tangent.Magnitude()
                if speed < 1e-12:
                    return None
                tangent.Divide(speed)
                bend = bend.Subtracted(tangent.Multiplied(bend.Dot(tangent))).Divided(speed * speed)
                frames.append((tangent, bend))
            if reverse:
                frames = [(tangent.Reversed(), bend) for tangent, bend in reversed(frames)]
            length = GCPnts_AbscissaPoint.Length_s(curve, first, last)
            if length < SURFACE_TOLERANCE:
                continue
            turning = sum(a[0].Angle(b[0]) for a, b in zip(frames, frames[1:]))
            pieces.append([length, turning, frames[0], frames[-1]])
        explorer.Next()
    if not pieces:
        return None
    total = sum(piece[0] for piece in pieces)
    joined = [pieces[0]]
    for piece in pieces[1:]:
        before = joined[-1]
        (out_of, bend_before), (into, bend_after) = before[3], piece[2]
        if out_of.Angle(into) > SMOOTH_JOINT_ANGLE:
            return None
        jump = bend_before.Subtracted(bend_after).Magnitude()
        if jump * total > 0.02 and jump > 0.02 * max(bend_before.Magnitude(), bend_after.Magnitude()):
            joined.append(piece)
        else:   # curvature runs on: one piece
            joined[-1] = [before[0] + piece[0], before[1] + piece[1], before[2], piece[3]]
    spare = count - 4 - 2 * (len(joined) - 1)
    if len(joined) < 2 or spare < 0:
        return None
    parts = [1] * len(joined)
    for _ in range(spare):
        # A cubic span misses an arc by about its length times the fifth power of its angle.
        worst = max(range(len(joined)), key=lambda index: joined[index][0] / parts[index]
                    * ((joined[index][1] / parts[index]) ** 5 + 1e-9))
        parts[worst] += 1
    knots, multiplicities, stations = [0.0], [4], [0.0]
    for (length, turning, _, _), number in zip(joined, parts):
        quarter = turning / number / 4
        # A cubic arc runs at an even speed over a slightly longer parameter span than its length.
        stretch = math.tan(quarter) / quarter if 1e-9 < quarter < 1.0 else 1.0
        for index in range(number):
            knots.append(knots[-1] + length / number * stretch)
            stations.append(stations[-1] + length / number)
            multiplicities.append(2 if index == number - 1 else 1)
    multiplicities[-1] = 4
    scale = (count - 3) / knots[-1]   # the range evenly spaced knots have
    return [value * scale for value in knots], multiplicities, [value / stations[-1] for value in stations]


def fit_control_points(targets, parameters, knots, multiplicities, degree, count, closed):
    """(poles, largest distance) of the B-spline on these knots nearest to `targets`, by least squares with
    parameter correction. `parameters` are the targets' first guesses."""
    from OCP.Geom import Geom_BSplineCurve
    from OCP.GeomAPI import GeomAPI_ProjectPointOnCurve
    from OCP.gp import gp_Pnt

    samples, size = len(targets), count + degree if closed else count
    parameters = list(parameters)
    knot_array, multiplicity_array = collection_type("real_array")(1, len(knots)), collection_type("int_array")(1, len(knots))
    for index, (value, times) in enumerate(zip(knots, multiplicities), 1):
        knot_array.SetValue(index, float(value))
        multiplicity_array.SetValue(index, times)

    def spline(poles):
        array = collection_type("point_array")(1, size)
        for index, point in enumerate(poles, 1):
            array.SetValue(index, gp_Pnt(*point))
        return Geom_BSplineCurve(array, knot_array, multiplicity_array, degree)

    def basis(pole):
        """Weight of free pole `pole` at every sample (a closed spline repeats its first `degree` poles)."""
        poles = [[0.0, 0.0, 0.0] for _ in range(size)]
        poles[pole][0] = 1.0
        if closed and pole < degree:
            poles[pole + count][0] = 1.0
        shape = spline(poles)
        return [shape.Value(t).X() for t in parameters]

    def fit():
        columns = [basis(pole) for pole in range(count)]
        free = list(range(count)) if closed else list(range(1, count - 1))
        solution = {} if closed else {0: targets[0], count - 1: targets[-1]}
        fixed = dict(solution)
        if free:
            # Normal equations A^T A x = A^T (b - fixed part), solved for x, y and z together.
            n = len(free)
            matrix = [[sum(a * b for a, b in zip(columns[i], columns[j])) for j in free] for i in free]
            residual = [[target[axis] - sum(columns[pole][k] * point[axis] for pole, point in fixed.items())
                         for axis in range(3)] for k, target in enumerate(targets)]
            right = [[sum(columns[i][k] * residual[k][axis] for k in range(samples)) for axis in range(3)]
                     for i in free]
            for column in range(n):
                pivot = max(range(column, n), key=lambda row: abs(matrix[row][column]))
                if abs(matrix[pivot][column]) < 1e-12:
                    raise ValueError("Too many control points for this curve. Use fewer points.")
                matrix[column], matrix[pivot] = matrix[pivot], matrix[column]
                right[column], right[pivot] = right[pivot], right[column]
                for row in range(n):
                    if row != column and matrix[row][column]:
                        factor = matrix[row][column] / matrix[column][column]
                        matrix[row] = [a - factor * b for a, b in zip(matrix[row], matrix[column])]
                        right[row] = [a - factor * b for a, b in zip(right[row], right[column])]
            for row, pole in enumerate(free):
                solution[pole] = [value / matrix[row][row] for value in right[row]]
        poles = [solution[pole] for pole in range(count)]
        return poles, spline(poles + poles[:degree] if closed else poles)

    def deviation_of(shape):
        return max(shape.Value(t).Distance(gp_Pnt(*target)) for t, target in zip(parameters, targets))

    best = None
    for _ in range(6):
        poles, fitted = fit()
        deviation = deviation_of(fitted)
        if best is None or deviation < best[1] - 1e-12:
            best = poles, deviation
        else:
            break
        # Parameter correction: move each sample's parameter to its foot on the fitted spline, then refit.
        moved = []
        for index, (t, target) in enumerate(zip(parameters, targets)):
            if not closed and index in (0, samples - 1):
                moved.append(t)
                continue
            projection = GeomAPI_ProjectPointOnCurve(gp_Pnt(*target), fitted)
            moved.append(min((projection.Parameter(k) for k in range(1, projection.NbPoints() + 1)),
                             key=lambda u: abs(u - t), default=t))
        parameters[:] = moved
    return best


def trim_curve(request, *, probe=False):
    from OCP.BOPAlgo import BOPAlgo_Splitter
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.ShapeAnalysis import ShapeAnalysis_FreeBounds
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.gp import gp_Pnt

    edges = unique_shapes(make_wire(request["profile"]), TopAbs_EDGE)
    picked = request["edge"]
    if not 1 <= picked <= len(edges):
        raise ValueError("Select a curve segment to trim.")
    target = edges[picked - 1]
    segments = [target]
    tools = [placed_shape(item) for item in request["cutters"]]
    if tools:
        splitter = BOPAlgo_Splitter()
        splitter.SetFuzzyValue(0.0001)
        splitter.AddArgument(target)
        for tool in tools:
            splitter.AddTool(tool)
        splitter.Perform()
        if splitter.HasErrors():
            raise ValueError("Open CASCADE could not intersect the trim curves.")
        split = list(splitter.Modified(target))
        if len(split) > 1:
            segments = split
    if len(segments) == 1 and len(edges) == 1:
        contacts = [BRepExtrema_DistShapeShape(target, tool) for tool in tools]
        if not any(contact.IsDone() and contact.Value() <= 0.0001 for contact in contacts):
            if probe:
                return {"eligible": False}
            raise ValueError("The picked curve does not meet another sketch curve.")
    if probe:
        return {"eligible": True}
    hit = BRepBuilderAPI_MakeVertex(gp_Pnt(*request["point"])).Vertex()
    def distance(segment):
        proximity = BRepExtrema_DistShapeShape(hit, segment)
        return proximity.Value() if proximity.IsDone() else math.inf
    removed = min(segments, key=distance)
    remaining, wires = collection_type("shape_sequence")(), collection_type("shape_sequence")()
    for edge in [*edges[:picked - 1], *edges[picked:], *(segment for segment in segments if segment is not removed)]:
        remaining.Append(edge)
    ShapeAnalysis_FreeBounds.ConnectEdgesToWires_s(remaining, 1e-6, False, wires)
    results = []
    for index in range(1, wires.Length() + 1):
        wire = shape_cast("Wire")(wires.Value(index))
        properties = GProp_GProps()
        BRepGProp.LinearProperties_s(wire, properties)
        results.append((properties.Mass(), {"kind": "WIRE", "closed": wire.Closed(), "brep": pack_shape(wire)}))
    return {"wires": [wire for _, wire in sorted(results, key=lambda item: item[0], reverse=True)]}


def closest_face(request):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.gp import gp_Pnt

    point = BRepBuilderAPI_MakeVertex(gp_Pnt(*request["point"])).Vertex()
    distances = []
    for index, face in enumerate(shape_faces(placed_shape(request["target"])), 1):
        distance = BRepExtrema_DistShapeShape(point, face)
        if distance.IsDone():
            distances.append((distance.Value(), index))
    if not distances:
        raise ValueError("No CAD face was found at the picked point.")
    return {"face": min(distances)[1]}


def curve_samples(item, count):
    from bisect import bisect_left
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.GCPnts import GCPnts_AbscissaPoint
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.gp import gp_Pnt, gp_Vec

    explorer = BRepTools_WireExplorer(shape_cast("Wire")(placed_shape(item)))
    edges, cumulative = [], []
    total = 0.0
    while explorer.More():
        edge = explorer.Current()
        curve = BRepAdaptor_Curve(edge)
        length = GCPnts_AbscissaPoint.Length_s(curve, 1e-7)
        if length > 1e-7:
            total += length
            edges.append((curve, edge.Orientation() == TopAbs_REVERSED))
            cumulative.append(total)
        explorer.Next()
    if not cumulative:
        raise ValueError("The array path has no usable length.")

    divisor = count if item["profile"]["closed"] else max(count - 1, 1)
    for index in range(count):
        distance = total * (index / divisor if count > 1 else 0.5)
        edge_index = min(bisect_left(cumulative, distance), len(edges) - 1)
        curve, reversed_edge = edges[edge_index]
        previous = cumulative[edge_index - 1] if edge_index else 0.0
        remaining = distance - previous
        start, end = curve.FirstParameter(), curve.LastParameter()
        if reversed_edge:
            start, end = end, start
        if remaining < 1e-7:
            parameter = start
        elif cumulative[edge_index] - distance < 1e-7:
            parameter = end
        else:
            signed_distance = -remaining if reversed_edge else remaining
            solved = GCPnts_AbscissaPoint(1e-7, curve, signed_distance, start)
            if not solved.IsDone():
                raise ValueError("Could not calculate an equal-distance position on the path.")
            parameter = solved.Parameter()
        point, tangent = gp_Pnt(), gp_Vec()
        curve.D1(parameter, point, tangent)
        yield point, tangent.Reversed() if reversed_edge else tangent


def surface_samples(item, settings):
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.BRepTools import BRepTools
    from OCP.TopAbs import TopAbs_IN, TopAbs_ON, TopAbs_REVERSED
    from OCP.gp import gp_Pnt, gp_Pnt2d, gp_Vec

    face_number, columns, rows = (settings[key] for key in ("face", "columns", "rows"))
    faces = list(shape_faces(placed_shape(item)))
    if not 1 <= face_number <= len(faces):
        raise ValueError(f"Face {face_number} is unavailable. The target has {len(faces)} faces.")
    face = faces[face_number - 1]
    surface = BRepAdaptor_Surface(face)
    u_min, u_max, v_min, v_max = BRepTools.UVBounds_s(face)
    u_margin = (u_max - u_min) * settings.get("margin_u", 0) / 100
    v_margin = (v_max - v_min) * settings.get("margin_v", 0) / 100
    offset = settings.get("normal_offset", 0)
    u_start, u_span = u_min + u_margin, u_max - u_min - 2 * u_margin
    v_start, v_span = v_min + v_margin, v_max - v_min - 2 * v_margin
    for row in range(rows):
        v = v_start + v_span * (row + 0.5) / rows
        for column in range(columns):
            u = u_start + u_span * (column + 0.5) / columns
            if BRepClass_FaceClassifier(face, gp_Pnt2d(u, v), 1e-7).State() not in {TopAbs_IN, TopAbs_ON}:
                continue
            point, tangent_u, tangent_v = gp_Pnt(), gp_Vec(), gp_Vec()
            surface.D1(u, v, point, tangent_u, tangent_v)
            normal = tangent_u.Crossed(tangent_v)
            if face.Orientation() == TopAbs_REVERSED:
                normal.Reverse()
            if offset and normal.SquareMagnitude() > 1e-16:
                point.Translate(normal.Normalized().Multiplied(offset))
            yield point, normal


def make_array(request):
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.TopoDS import TopoDS_Compound
    from OCP.gp import gp_Quaternion, gp_Trsf, gp_Vec

    source = request["source"]
    matrix = source["matrix"]
    template = movable(placed_shape({**source, "matrix": [row[:3] + [0.0] for row in matrix]}))
    settings, target = request["settings"], request["target"]
    action = request["action"]
    if action in {"RADIAL_ARRAY", "RECTANGULAR_ARRAY"}:
        return spatial_array(request)
    on_surface = action == "SURFACE_ARRAY"
    if on_surface:
        if settings["columns"] * settings["rows"] > 200:
            raise ValueError("Use at most 200 surface array positions.")
        for axis in ("margin_u", "margin_v"):
            if not 0 <= settings.get(axis, 0) < 50:
                raise ValueError("Surface array margins must be below 50 percent.")
        samples = surface_samples(target, settings)
    else:
        samples = curve_samples(target, settings["count"])
    source_axis = gp_Vec(*(row[2 if on_surface else 0] for row in matrix))

    builder = BRep_Builder()
    compound = TopoDS_Compound()
    builder.MakeCompound(compound)
    count = 0
    for point, direction in samples:
        transform = gp_Trsf()
        if settings["align"] and direction.SquareMagnitude() > 1e-16:
            transform.SetRotation(gp_Quaternion(source_axis, direction))
        transform.SetTranslationPart(gp_Vec(point.X(), point.Y(), point.Z()))
        builder.Add(compound, BRepBuilderAPI_Transform(template, transform, True).Shape())
        count += 1
    if not count:
        raise ValueError("No array positions fall inside the selected face.")
    return compound


def off_axis(shape, center, normal):
    """Whether the middle of `shape` lies off the axis: such a body turns into separate copies even when its origin
    is on the axis (a blade drawn from the hub's center)."""
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.gp import gp_Vec

    properties = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape, properties)
    return gp_Vec(center, properties.CentreOfMass()).Crossed(normal).Magnitude() > 1e-3


def movable(shape):
    """`shape` with a hair more vertex and edge tolerance, so that its turned copies stay valid.

    A curve's end can lie off its vertex by exactly the vertex tolerance (0.8 mm on a pushed blade drawn from a joined
    curve). Turning a copy rounds the coordinates, the gap outgrows the tolerance by 1e-13 mm and BRepCheck refuses
    the whole array.
    """
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_VERTEX

    builder = BRep_Builder()
    for kind, name, update in ((TopAbs_EDGE, "Edge", builder.UpdateEdge),
                               (TopAbs_VERTEX, "Vertex", builder.UpdateVertex)):
        for item in unique_shapes(shape, kind):
            item = shape_cast(name)(item)
            update(item, BRep_Tool.Tolerance_s(item) * (1 + 1e-6) + 1e-8)
    return shape


def spatial_array(request):
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.TopoDS import TopoDS_Compound
    from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Quaternion, gp_Trsf, gp_Vec

    settings = request["settings"]
    source = request["source"]
    pivot = gp_Pnt(*(row[3] for row in source["matrix"]))
    template = movable(placed_shape(source))
    builder, compound = BRep_Builder(), TopoDS_Compound()
    builder.MakeCompound(compound)
    added = []

    def add(move):
        # With instances the original stays a body of its own, so the copy that would sit on it is left out.
        if settings.get("instances") and move.TranslationPart().Modulus() < 1e-6 and \
                abs(abs(move.GetRotation().W()) - 1) < 1e-9:
            return
        builder.Add(compound, BRepBuilderAPI_Transform(template, move, True).Shape())
        added.append(move)

    def finished():
        if not added:
            raise ValueError("Instances need at least one copy besides the original.")
        return compound
    if settings["kind"] == "RECTANGULAR":
        columns, rows = settings["columns"], settings["rows"]
        if columns * rows > 200:
            raise ValueError("Use at most 200 array positions.")
        first, second = (gp_Vec(*settings[key]) for key in ("direction_u", "direction_v"))
        for vector, count in ((first, columns), (second, rows)):
            if count > 1 and vector.SquareMagnitude() < 1e-16:
                raise ValueError("Enter a direction for each repeated axis.")
        if min(columns, rows) > 1 and first.IsParallel(second, 1e-6):
            raise ValueError("The two array directions must differ.")
        for vector, count, key in ((first, columns, "distance_u"), (second, rows, "distance_v")):
            if count > 1:
                step = settings[key] / (count - 1) if settings["distribution"] == "TOTAL" else settings[key]
                if abs(step) < 1e-6:
                    raise ValueError("Enter a nonzero spacing for each repeated axis.")
                vector.Normalize()
                vector.Multiply(step)
        for j in range(rows):
            for i in range(columns):
                move = gp_Trsf()
                move.SetTranslation(first.Multiplied(i).Added(second.Multiplied(j)))
                add(move)
        return finished()

    center = gp_Pnt(*settings["center"])
    normal = gp_Vec(*(float(axis == settings["radial_axis"]) for axis in "XYZ"))
    face = None
    if request["target"] is not None:
        face = face_at(placed_shape(request["target"]), settings["face"])
        contact = projected_surface_point(face, center)
        if contact is None:
            raise ValueError("Pick a center on the selected CAD face.")
        center, normal = contact
    radial = gp_Vec(center, pivot)
    radial.Subtract(normal.Multiplied(radial.Dot(normal)))
    radius = settings.get("radial_radius", 0)
    if radial.SquareMagnitude() < 1e-16 and radius:
        radial = normal.Crossed(gp_Vec(0, 0, 1) if abs(normal.Z()) < .9 else gp_Vec(0, 1, 0))
    if radial.SquareMagnitude() < 1e-16 and not (settings["align"] and off_axis(template, center, normal)):
        raise ValueError("Set a radius or choose a center away from the source origin.")
    if radius:
        radial = radial.Normalized().Multiplied(radius)
    count, angle = settings["count"], math.radians(settings["angle"])
    full = math.isclose(abs(angle), math.tau, abs_tol=1e-8)
    step = angle / (count if full else max(1, count - 1)) if settings["distribution"] == "TOTAL" else angle
    if count > 1 and (abs(step) < 1e-9 or (count - 1) * abs(step) >= math.tau - 1e-9):
        raise ValueError("The angular spacing would place copies on top of each other.")
    base = center.Translated(radial)
    if face is None:
        base.Translate(normal.Multiplied(gp_Vec(center, pivot).Dot(normal)))
    axis = gp_Ax1(center, gp_Dir(normal))
    source_z = gp_Vec(*(row[2] for row in source["matrix"]))
    for i in range(count):
        rotation = gp_Trsf()
        rotation.SetRotation(axis, i * step)
        at = base.Transformed(rotation)
        if face is not None:
            hit = projected_surface_point(face, at)
            if hit is None:
                raise ValueError("An array position falls outside the selected face. Reduce its radius or angle.")
            at, sample_normal = hit
        move = gp_Trsf()
        if settings["align"]:
            turn = rotation.GetRotation()
            if face is not None:
                turn = gp_Quaternion(source_z.Transformed(rotation), sample_normal) * turn
            move.SetRotation(turn)
        move.SetTranslationPart(gp_Vec(pivot.Transformed(move), at))
        add(move)
    return finished()


def read_step(path):
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader

    reader = STEPControl_Reader()
    # Open CASCADE receives a simple, local filename from Blender.
    if reader.ReadFile(path) != IFSelect_RetDone or not reader.TransferRoots():
        raise ValueError("The STEP file contains no readable CAD geometry.")
    return reader.OneShape()


def write_step(request):
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    writer = STEPControl_Writer()
    for item in request["objects"]:
        if writer.Transfer(placed_shape(item), STEPControl_AsIs) != IFSelect_RetDone:
            raise ValueError("Open CASCADE could not transfer a solid to STEP.")
    if writer.Write(request["path"]) != IFSelect_RetDone:
        raise ValueError("Open CASCADE could not write the STEP file.")
    return {}


def round_preview_deflection(deflection, angular_deflection, radius):
    # Bound the viewport chord error relative to the round part, even for a very long capsule.
    return max(deflection, radius * angular_deflection / 100)


PREVIEW_TRIANGLE_BUDGET = 400_000   # largest viewport mesh per CAD body (High); see CLAUDE.md "Preview density"


# x angular deflection: Low 5.5e-4, Medium 2.5e-4, High 1e-4 of the body diagonal. The angle still sets the
# segments round small holes and rounds; this only stops big surfaces asking for sub-millimetre chords (a 3 m ball
# fused to a cylinder came out at 50k triangles on Medium with 1.6e-4, 8k now, its outline still smooth).
PREVIEW_SIZE_FRACTION = 1e-3
_custom_density = False   # the request's Preview Quality is Custom (set by run()): no size floors
_draft_mesh = False   # a preview sent while a size is dragged (set by run()): no relax_faces


def triangle_budget(angular_deflection):
    """Triangle budget for the scene's Preview Quality, recognised by its angle: Low 0.55, Medium 0.25, High 0.10."""
    return 60_000 if angular_deflection >= .4 else 150_000 if angular_deflection >= .2 else PREVIEW_TRIANGLE_BUDGET


def mesh_preview(shape, deflection, angular_deflection, surface_control=True):
    from OCP.BRepMesh import BRepMesh_IncrementalMesh

    if surface_control:
        mesher = BRepMesh_IncrementalMesh(shape, deflection, False, angular_deflection, True)
    else:
        # Long swept B-spline surfaces (pipes along spirals) get millions of triangles when OCCT
        # refines every patch against the surface deflection; edge and angle limits are enough there.
        from OCP.IMeshTools import IMeshTools_Parameters

        parameters = IMeshTools_Parameters()
        parameters.Deflection, parameters.Angle, parameters.InParallel = deflection, angular_deflection, True
        parameters.ControlSurfaceDeflection = False
        mesher = BRepMesh_IncrementalMesh(shape, parameters)
    if not mesher.IsDone():
        raise ValueError("Open CASCADE could not generate the Blender preview.")


def triangle_count(shape):
    from OCP.BRep import BRep_Tool
    from OCP.TopLoc import TopLoc_Location

    total = 0
    for face in shape_faces(shape):
        triangulation = BRep_Tool.Triangulation_s(face, TopLoc_Location())
        total += triangulation.NbTriangles() if triangulation is not None else 0
    return total


RELAX_SURFACES = ("Plane", "Cylinder", "Cone")
RELAX_LENGTH = 3.0      # x the median boundary segment of the face: longest inner edge after relax_faces
RELAX_SIZE = 0.012      # x the body diagonal x (angle / Medium angle, not below Medium): shortest inner edge target
RELAX_FACE_NODES = 1500   # most points added to one face
RELAX_PLANE_SIZE = 0.1    # x the longest boundary segment: inner edge size a flat face may keep
RELAX_SPLIT = 1.4    # an inner edge is split when longer than this x the size wanted at its middle
RELAX_MIN_SIZE = 0.08   # x the face's target length: the smallest size a boundary node asks for
RELAX_GRADE = 0.5    # how fast the wanted size grows with the distance from a dense boundary


def relax_faces(shape, angular_deflection, budget, skip=None):
    """BRepMesh puts no inner points on a plane (and few on a gently curved cylinder or cone), so a face
    whose boundary is dense (a panel between filleted holes) becomes long thin fans from its edges to far
    corners. Split its long inner edges and flip it to a Delaunay mesh in the face's (metric-scaled) UV:
    the boundary nodes, and so the seams with the neighbouring faces, stay as they are."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.gp import gp_Pnt, gp_Vec

    bounds = Bnd_Box()
    BRepBndLib.Add_s(shape, bounds, True)
    if bounds.IsVoid():
        return
    # Flat faces need no density for shading: High keeps Medium's inner size.
    floor = math.sqrt(bounds.SquareExtent()) * RELAX_SIZE * max(angular_deflection, 0.25) / 0.25
    room = max(0, budget - triangle_count(shape)) // 2
    edits = _MeshEdits()
    try:
        for face in shape_faces(shape):
            if room <= 0:
                break
            if skip is not None and skip.Contains(face):
                continue
            adaptor = BRepAdaptor_Surface(face, False)
            if adaptor.GetType().name.removeprefix("GeomAbs_") not in RELAX_SURFACES:
                continue
            state = edits.state(face, TopLoc_Location_kind()())
            if state is None or len(state["triangles"]) < 2:
                continue
            added = _relax_face(state, adaptor, floor, room, gp_Pnt, gp_Vec)
            room -= added
    finally:
        edits.flush()


def _relax_face(state, adaptor, floor, limit, gp_Pnt, gp_Vec):
    mesh, count = state["mesh"], state["count"]
    triangles = state["triangles"]
    uv = [None] + [(mesh.UVNode(index).X(), mesh.UVNode(index).Y()) for index in range(1, count + 1)]
    # Metric scale of u and v at the middle of the face: a cylinder's u is an angle.
    u0, v0 = (adaptor.FirstUParameter() + adaptor.LastUParameter()) / 2, (adaptor.FirstVParameter() + adaptor.LastVParameter()) / 2
    point, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    adaptor.D1(u0, v0, point, du, dv)
    su, sv = max(du.Magnitude(), 1e-12), max(dv.Magnitude(), 1e-12)
    xy = [None] + [(u * su, v * sv) for u, v in uv[1:]]

    fixed = set()
    for _, keys, _, _ in state["polygons"].values():
        for a, b in zip(keys, keys[1:]):
            fixed.add((a, b))
            fixed.add((b, a))
    owner = {}
    for number, (a, b, c) in enumerate(triangles):
        owner[a, b] = owner[b, c] = owner[c, a] = number

    def area(a, b, c):
        (ax, ay), (bx, by), (cx, cy) = xy[a], xy[b], xy[c]
        return (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)

    flips = [0]
    sign = 1.0 if sum(area(*triangle) for triangle in triangles) >= 0 else -1.0
    boundary = [math.dist(xy[a], xy[b]) for (a, b) in fixed if a < b]
    if not boundary:
        return 0
    boundary.sort()
    target = max(boundary[len(boundary) // 2] * RELAX_LENGTH, floor)
    if adaptor.GetType().name == "GeomAbs_Plane":
        # A flat face needs no fine inner mesh for shading: at the floor size a 1 m box side next to one 10 mm
        # round got 3000 triangles (0.25 s of this pure Python); a tenth of its longest side gives ~600.
        target = max(target, RELAX_PLANE_SIZE * boundary[-1])
    # Size field: a boundary node wants its own segment length, the size grows away from it (RELAX_GRADE
    # per unit of distance), so dense rims fade into the face instead of fanning out.
    size = [target] * (count + 1)
    rim = {}
    for a, b in fixed:
        if a < b:
            length = math.dist(xy[a], xy[b])
            for node in (a, b):
                rim.setdefault(node, []).append(length)
    for node, lengths in rim.items():
        # A tiny boundary segment (next to a vertex) must not pull a chain of ever closer points into the face.
        size[node] = min(target, max(sum(lengths) / len(lengths), target * RELAX_MIN_SIZE))
    # `limit` is the room left in the triangle budget; a face with many holes may add more points.
    limit = min(limit, max(RELAX_FACE_NODES, min(3 * len(rim), 4 * RELAX_FACE_NODES)))

    def wanted(a, b, length):
        # The size the field gives at the edge's middle, grown from its finer end.
        return min(target, RELAX_SPLIT * (min(size[a], size[b]) + RELAX_GRADE * length / 2))

    def opposite(number, a, b):
        return sum(triangles[number]) - a - b

    def settle(stack):
        """Lawson flips: an inner edge a-b whose far node d lies in the circumcircle of (a, b, c) becomes c-d;
        the four outer sides of the new pair are checked again."""
        guard = 0
        while stack and guard < 200000:
            guard += 1
            a, b = stack.pop()
            t1, t2 = owner.get((a, b)), owner.get((b, a))
            if t1 is None or t2 is None or (a, b) in fixed:
                continue
            c, d = sum(triangles[t1]) - a - b, sum(triangles[t2]) - a - b
            (ax, ay), (bx, by), (cx, cy), (dx, dy) = xy[a], xy[b], xy[c], xy[d]
            # convex quad: both new triangles keep the mesh's orientation
            if (sign * ((dx - ax) * (cy - ay) - (cx - ax) * (dy - ay)) <= 1e-12
                    or sign * ((bx - dx) * (cy - dy) - (cx - dx) * (by - dy)) <= 1e-12):
                continue
            ax, ay, bx, by, cx, cy = ax - dx, ay - dy, bx - dx, by - dy, cx - dx, cy - dy
            incircle = ((ax * ax + ay * ay) * (bx * cy - cx * by) - (bx * bx + by * by) * (ax * cy - cx * ay)
                        + (cx * cx + cy * cy) * (ax * by - bx * ay))
            reach = ax * ax + ay * ay + bx * bx + by * by + cx * cx + cy * cy
            if sign * incircle <= 1e-9 * reach * reach:
                continue   # inside by a clear margin only: four nearly cocircular nodes would flip back and forth
            for key in ((a, b), (b, c), (c, a), (b, a), (a, d), (d, b)):
                owner.pop(key, None)
            triangles[t1], triangles[t2] = (a, d, c), (d, b, c)
            owner[a, d] = owner[d, c] = owner[c, a] = t1
            owner[d, b] = owner[b, c] = owner[c, d] = t2
            flips[0] += 1
            stack.extend(((a, d), (d, b), (b, c), (c, a)))

    settle([(a, b) for (a, b) in owner if a < b and (a, b) not in fixed])
    added = 0
    new_nodes = state["new_nodes"]
    for _ in range(16):
        # Worst first, measured against the size wanted there: the fans at a dense rim before long edges
        # in the open middle.
        long_edges = sorted((item for item in ((math.dist(xy[a], xy[b]), a, b) for (a, b) in owner
                                               if a < b and (a, b) not in fixed and (b, a) in owner)
                             if item[0] > wanted(item[1], item[2], item[0])),
                            key=lambda item: item[0] / wanted(item[1], item[2], item[0]), reverse=True)
        if not long_edges or added >= limit:
            break
        for length, a, b in long_edges:
            if added >= limit:
                break
            if (a, b) not in owner or (b, a) not in owner:
                continue   # changed by an earlier split this round
            length = math.dist(xy[a], xy[b])
            if length <= wanted(a, b, length):
                continue
            t1, t2 = owner[a, b], owner[b, a]
            c, d = opposite(t1, a, b), opposite(t2, b, a)
            u, v = (uv[a][0] + uv[b][0]) / 2, (uv[a][1] + uv[b][1]) / 2
            middle = (u * su, v * sv)
            if min(math.dist(middle, xy[c]), math.dist(middle, xy[d])) < 0.3 * length:
                continue   # a sliver's long side: its middle would land next to the far node
            m = count + len(new_nodes) + 1
            new_nodes.append(None)   # placed on the surface once smoothing has moved it
            uv.append((u, v))
            xy.append((u * su, v * sv))
            size.append(min(target, min(size[a], size[b]) + RELAX_GRADE * length / 2))
            for x, y in ((a, b), (b, c), (c, a), (b, a), (a, d), (d, b)):
                owner.pop((x, y), None)
            triangles[t1], triangles[t2] = [a, m, c], [m, b, c]
            triangles.extend(([b, m, d], [m, a, d]))
            for number in (t1, t2, len(triangles) - 2, len(triangles) - 1):
                x, y, z = triangles[number]
                owner[x, y] = owner[y, z] = owner[z, x] = number
            added += 1
            settle([(a, c), (c, b), (b, d), (d, a)])
    if added:
        _smooth_new_nodes(count, triangles, owner, xy, uv, su, sv, sign)
        settle([(a, b) for (a, b) in owner if a < b and (a, b) not in fixed])
        for index in range(len(new_nodes)):
            u, v = uv[count + 1 + index]
            new_nodes[index] = adaptor.Value(u, v), _uv_point(u, v)
    if added or flips[0]:
        state["changed"] = True
    return added


def _smooth_new_nodes(count, triangles, owner, xy, uv, su, sv, sign, rounds=3):
    """Move each added point towards the middle of its neighbours (in the scaled UV), as far as every
    triangle round it keeps its orientation: midpoint splits leave uneven, sometimes thin triangles."""
    neighbours, around = {}, {}
    for (a, b), number in owner.items():
        if a > count:
            neighbours.setdefault(a, set()).add(b)
            around.setdefault(a, set()).add(number)
    for _ in range(rounds):
        for node, near in neighbours.items():
            x = sum(xy[other][0] for other in near) / len(near)
            y = sum(xy[other][1] for other in near) / len(near)
            old = xy[node]
            for step in (1.0, 0.5):
                xy[node] = old[0] + (x - old[0]) * step, old[1] + (y - old[1]) * step
                good = True
                for number in around[node]:
                    (ax, ay), (bx, by), (cx, cy) = (xy[corner] for corner in triangles[number])
                    if sign * ((bx - ax) * (cy - ay) - (cx - ax) * (by - ay)) <= 0:
                        good = False
                        break
                if good:
                    break
            else:
                xy[node] = old
            uv[node] = xy[node][0] / su, xy[node][1] / sv


def _uv_point(u, v):
    from OCP.gp import gp_Pnt2d

    return gp_Pnt2d(u, v)


def pipe_deflection(deflection, extent, angular_deflection=.25):
    # A pipe's chord error follows its profile size (and the Preview Quality), not a fixed millimeter tolerance.
    return max(deflection, extent * angular_deflection * .16)


def grid_sweep_faces(shape, deflection, angular_deflection, budget):
    """Mesh a swept tube's side faces as a regular (u, v) grid. BRepMesh can fan a long, coarse swept B-spline
    face into triangles that cut across the tube (holes and spikes in the preview) where the path tightens;
    a grid that follows the profile around and the path along cannot do that. Only untrimmed faces closed
    around the profile are replaced; the B-rep is unchanged."""
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepTools import BRepTools
    from OCP.GCPnts import GCPnts_TangentialDeflection
    from OCP.GeomAbs import GeomAbs_BSplineSurface
    from OCP.GeomAdaptor import GeomAdaptor_Curve
    from OCP.Poly import Poly_Triangle, Poly_Triangulation
    from OCP.TopLoc import TopLoc_Location
    from OCP.gp import gp_Pnt2d

    faces = [face for face in shape_faces(shape) if BRepAdaptor_Surface(face).GetType() == GeomAbs_BSplineSurface]
    for face in faces:
        adaptor = BRepAdaptor_Surface(face)
        surface = BRep_Tool.Surface_s(face)
        u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
        s0, s1, t0, t1 = surface.Bounds()
        closed_u = surface.IsUClosed() and abs(u0 - s0) < 1e-7 and abs(u1 - s1) < 1e-7
        if not closed_u or abs(v0 - t0) > 1e-7 or abs(v1 - t1) > 1e-7 or len(unique_shapes(face, TopAbs_EDGE_kind())) > 4:
            continue
        around = max(8, math.ceil(math.tau / max(angular_deflection, 0.05)))
        candidates = []
        for step in range(4):
            iso = GeomAdaptor_Curve(surface.UIso(u0 + (u1 - u0) * step / 4), v0, v1)
            # The turn angle sets the spacing along the path, as it does around the profile; the chord
            # tolerance only matters for very long straight runs.
            points = GCPnts_TangentialDeflection(iso, angular_deflection, max(deflection, 1e-6) * 20)
            candidates.append(sorted({points.Parameter(index) for index in range(1, points.NbPoints() + 1)} | {v0, v1}))
        along = max(candidates, key=len)   # the side of the tube that bends most sets the spacing
        limit = max(4, budget // max(1, 2 * around * len(faces)))
        if len(along) > limit:
            along = [along[round(index * (len(along) - 1) / (limit - 1))] for index in range(limit)]
        rows, columns = len(along), around + 1
        mesh = Poly_Triangulation(rows * columns, 2 * (rows - 1) * around, True)
        for row, v in enumerate(along):
            for column in range(columns):
                u = u0 + (u1 - u0) * column / around
                node = row * columns + column + 1
                mesh.SetNode(node, surface.Value(u, v))
                mesh.SetUVNode(node, gp_Pnt2d(u, v))
        triangle = 1
        for row in range(rows - 1):
            for column in range(around):
                a = row * columns + column + 1
                b, c, d = a + 1, a + columns, a + columns + 1
                mesh.SetTriangle(triangle, Poly_Triangle(a, b, d))
                mesh.SetTriangle(triangle + 1, Poly_Triangle(a, d, c))
                triangle += 2
        BRep_Builder().UpdateFace(face, mesh)


BAND_DEFLECTION = 0.1   # x band width x Preview Quality angle: Low 5.5 %, Medium 2.5 %, High 1 % of the width
# x Preview Quality angle: the largest turn between two segments of a band's edge (Medium 3.6 deg, High 1.4 deg;
# BRepMesh alone leaves ~7 deg at Medium, visibly polygonal on a large fillet). Low (and drag previews) keep
# BRepMesh's edges: 120 cutout fillets at Medium 12k -> 25k triangles.
BAND_TURN = 0.25
_GRID_LOG = None   # a list collects (reason, grid lines, BRepMesh triangles) of every grid given up (tests)
# A grid of up to this many triangles is always kept: a fillet ring round a hole meshed by BRepMesh in 676
# scattered triangles became a 1320-triangle grid, and the 1.25x rule (meant for big Loft/Patch sheets)
# left the scattered mesh with a knot at its seam.
GRID_SMALL_FACE = 3000
BAND_TURN_MAX_ANGLE = 0.4   # Preview Quality angles from this up (Low) skip the turn limit
GRID_CELL_ASPECT = 4.0   # longest sheet grid cell, x the median cell across it
GRID_GRADE = 2.0   # neighbouring sheet grid rows differ at most this much in width
GRID_SHEET_RATIO = 2.5   # an open sheet keeps its grid up to this x the BRepMesh triangles (other faces 1.25)
GRID_FACE_NODES = 6000   # largest structured mesh per face; bigger faces keep the BRepMesh triangulation
GRID_CORNER_ANGLE = math.radians(35)   # a boundary turn at least this sharp is a corner of a four-sided face


def _quad_boundary(face, triangulation, location):
    """The boundary of a face mesh as one closed loop of node numbers, cut at its four corners, or None.
    Corners are taken only at edge ends and must turn clearly more than any other edge end. A band closed
    around a hole (a seam edge) opens along its seam: the two seam copies become two of the four sides."""
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE

    links, ends, polygons, seamed = {}, set(), [], False
    for item in unique_shapes(face, TopAbs_EDGE):
        edge = shape_cast("Edge")(item)
        if BRep_Tool.Degenerated_s(edge):
            return None   # a pole: not a band
        if BRep_Tool.IsClosed_s(edge, face):
            seamed = True   # its two polygons are rebuilt from the triangulation below; it is not drawn
            continue
        polygon = BRep_Tool.PolygonOnTriangulation_s(edge, triangulation, location)
        if polygon is None or polygon.NbNodes() < 2:
            return None
        nodes = [polygon.Node(index) for index in range(1, polygon.NbNodes() + 1)]
        polygons.append((edge, polygon))
        ends.update((nodes[0], nodes[-1]))
        for a, b in zip(nodes, nodes[1:]):
            if a != b:
                links.setdefault(a, []).append(b)
                links.setdefault(b, []).append(a)
    if seamed:
        # The open boundary of the mesh in UV runs along both copies of the seam.
        counts = {}
        for index in range(1, triangulation.NbTriangles() + 1):
            a, b, c = triangulation.Triangle(index).Get()
            for pair in ((a, b), (b, c), (c, a)):
                key = min(pair), max(pair)
                counts[key] = counts.get(key, 0) + 1
        links = {}
        for (a, b), number in counts.items():
            if number == 1:
                links.setdefault(a, []).append(b)
                links.setdefault(b, []).append(a)
        if not ends.issubset(links):
            return None
    if not links or any(len(neighbours) != 2 for neighbours in links.values()):
        return None
    start = next(iter(ends))
    loop, previous, current = [start], None, start
    while True:
        following = links[current][0] if links[current][0] != previous else links[current][1]
        if following == start:
            break
        loop.append(following)
        previous, current = current, following
        if len(loop) > len(links):
            return None
    if len(loop) != len(links):
        return None   # more than one wire
    # Walk counter-clockwise in UV (the surface's own orientation).
    area = 0.0
    for a, b in zip(loop, loop[1:] + loop[:1]):
        pa, pb = triangulation.UVNode(a), triangulation.UVNode(b)
        area += pa.X() * pb.Y() - pb.X() * pa.Y()
    if area < 0:
        loop.reverse()
    count = len(loop)
    turns = []
    for position, node in enumerate(loop):
        if node not in ends:
            continue
        a, b, c = (triangulation.Node(loop[(position + offset) % count]) for offset in (-1, 0, 1))
        incoming = (b.X() - a.X(), b.Y() - a.Y(), b.Z() - a.Z())
        outgoing = (c.X() - b.X(), c.Y() - b.Y(), c.Z() - b.Z())
        lengths = math.dist(incoming, (0, 0, 0)) * math.dist(outgoing, (0, 0, 0))
        if lengths <= 0:
            return None
        cosine = sum(x * y for x, y in zip(incoming, outgoing)) / lengths
        turns.append((math.acos(max(-1.0, min(1.0, cosine))), position))
    turns.sort(reverse=True)
    if not seamed and len(polygons) == 4 and len(turns) == 4:
        pass   # exactly four edges (a Loft or Patch sheet): their ends are the corners, however gently they turn
    elif len(turns) < 4 or turns[3][0] < GRID_CORNER_ANGLE or (len(turns) > 4 and turns[4][0] > turns[3][0] * 0.6):
        return None
    corners = sorted(position for _, position in turns[:4])
    sides = []
    for index in range(4):
        first, last = corners[index], corners[(index + 1) % 4]
        span = (last - first) % count
        sides.append([loop[(first + step) % count] for step in range(span + 1)])
    return sides, polygons


def _polygon_on_triangulation(nodes, params=None):
    from OCP.Poly import Poly_PolygonOnTriangulation

    array = collection_type("int_array")(1, len(nodes))
    for index, node in enumerate(nodes, 1):
        array.SetValue(index, node)
    if params is None:
        return Poly_PolygonOnTriangulation(array)
    values = collection_type("real_array")(1, len(params))
    for index, value in enumerate(params, 1):
        values.SetValue(index, value)
    return Poly_PolygonOnTriangulation(array, values)


class _MeshEdits:
    """Neighbouring faces' meshes being split by grid_quad_faces, kept as Python lists and written back once.

    A face next to many bands (the panel holding 120 rounded cutouts) used to be copied into a new
    Poly_Triangulation for every band edge split into it: 0.17 s of 0.37 s on that body. Each face is now read
    once, edited in place, and written back by flush() (before grid_quad_faces reads that face again, and at
    its end)."""

    def __init__(self):
        self.index = collection_type("shape_index")()
        self.states = {}

    def state(self, face, location):
        """The editable mesh of `face`, or None when it cannot take new edge points."""
        from OCP.BRep import BRep_Tool
        from OCP.TopAbs import TopAbs_EDGE
        from OCP.TopLoc import TopLoc_Location

        number = self.index.Add(face)
        if number in self.states:
            return self.states[number]
        other_location = TopLoc_Location()
        mesh = BRep_Tool.Triangulation_s(face, other_location)
        state = None
        if mesh is not None and mesh.HasUVNodes() and other_location.IsEqual(location):
            edges = [shape_cast("Edge")(item) for item in unique_shapes(face, TopAbs_EDGE)]
            polygons = {}
            if not any(BRep_Tool.IsClosed_s(item, face) for item in edges):
                for item in edges:
                    polygon = BRep_Tool.PolygonOnTriangulation_s(item, mesh, other_location)
                    if polygon is None:
                        if BRep_Tool.Degenerated_s(item):
                            continue
                        polygons = None
                        break
                    keys = [polygon.Node(index) for index in range(1, polygon.NbNodes() + 1)]
                    params = [polygon.Parameter(index) for index in range(1, polygon.NbNodes() + 1)] \
                        if polygon.HasParameters() else None
                    polygons[self.index.Add(item)] = [item, keys, params, polygon.Deflection()]
                if polygons is not None:
                    triangles = [list(mesh.Triangle(index).Get()) for index in range(1, mesh.NbTriangles() + 1)]
                    by_side = {}
                    for number_, (a, b, c) in enumerate(triangles):
                        by_side[a, b] = by_side[b, c] = by_side[c, a] = number_
                    state = {"face": face, "location": other_location, "mesh": mesh, "count": mesh.NbNodes(),
                             "new_nodes": [], "triangles": triangles, "by_side": by_side, "polygons": polygons,
                             "changed": False}
        self.states[number] = state
        return state

    def flush(self, face=None):
        """Write the edited meshes back: all of them, or only `face`'s."""
        from OCP.BRep import BRep_Builder
        from OCP.Poly import Poly_Triangle, Poly_Triangulation
        from OCP.gp import gp_Pnt2d

        if face is not None:
            number = self.index.FindIndex(face)
            numbers = [number] if number in self.states else []
        else:
            numbers = list(self.states)
        builder = BRep_Builder()
        for number in numbers:
            state = self.states.pop(number)
            if state is None or not state["changed"]:
                continue
            mesh, count, new_nodes = state["mesh"], state["count"], state["new_nodes"]
            triangles = [triangle for triangle in state["triangles"] if triangle is not None]
            updated = Poly_Triangulation(count + len(new_nodes), len(triangles), True)
            for index in range(1, count + 1):
                updated.SetNode(index, mesh.Node(index))
                updated.SetUVNode(index, mesh.UVNode(index))
            for index, (point, uv) in enumerate(new_nodes, count + 1):
                updated.SetNode(index, point)
                updated.SetUVNode(index, gp_Pnt2d(uv.X(), uv.Y()))
            for index, triangle in enumerate(triangles, 1):
                updated.SetTriangle(index, Poly_Triangle(*triangle))
            updated.Deflection(mesh.Deflection())
            builder.UpdateFace(state["face"], updated)
            for item, keys, params, deflection in state["polygons"].values():
                replacement = _polygon_on_triangulation(keys, params)
                replacement.Deflection(deflection)
                builder.UpdateEdge(item, replacement, updated, state["location"])


def _split_neighbours(neighbours, edge, face, location, additions, edits, *, own=False):
    """Insert the new edge points (segment index, parameter, point, _) into the other face along `edge`:
    each split segment's triangle becomes a fan. False (and nothing changed) when that face cannot take
    them (a seam, another frame, a polygon that does not match). The change lands in `edits`.
    own=True fans them into `face` itself: a band whose grid was given up after its edges were split."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve2d

    if own:
        others = [face]
    elif not neighbours.Contains(edge):
        return False
    else:
        others = [shape_cast("Face")(item) for item in neighbours.FindFromKey(edge) if not item.IsSame(face)]
    if len(others) > 1:
        return False
    plans = []
    for other in others:
        state = edits.state(other, location)
        if state is None:
            return False
        own = state["polygons"].get(edits.index.FindIndex(edge))
        if own is None or own[2] is None:
            return False
        keys, params = own[1], own[2]
        triangles, by_side = state["triangles"], state["by_side"]
        curve = BRepAdaptor_Curve2d(edge, other)
        count = state["count"] + len(state["new_nodes"])
        new_nodes, new_keys, new_params, replaced, extra = [], [keys[0]], [params[0]], set(), []
        groups = {}
        for index, t, point, _ in additions:
            # The same parameters, unless this face's polygon was split differently: place by parameter.
            segment = min(max(bisect.bisect_right(params, t) - 1, 0), len(params) - 2)
            groups.setdefault(segment, []).append((t, point))
        for segment in range(len(keys) - 1):
            inside = []
            for t, point in sorted(groups.get(segment, ()), key=lambda item: item[0]):
                uv = curve.Value(t)
                new_nodes.append((point, uv))
                inside.append(count + len(new_nodes))
                new_keys.append(inside[-1])
                new_params.append(t)
            new_keys.append(keys[segment + 1])
            new_params.append(params[segment + 1])
            if not inside:
                continue
            a, b = keys[segment], keys[segment + 1]
            if (a, b) in by_side:
                number, chain = by_side[a, b], [a] + inside + [b]
            elif (b, a) in by_side:
                number, chain = by_side[b, a], [b] + inside[::-1] + [a]
            else:
                return False
            if number in replaced or triangles[number] is None:
                return False
            corner = next(node for node in triangles[number] if node not in (a, b))
            replaced.add(number)
            extra += [(first, second, corner) for first, second in zip(chain, chain[1:])]
        plans.append((state, own, new_nodes, new_keys, new_params, replaced, extra))
    for state, own, new_nodes, new_keys, new_params, replaced, extra in plans:
        triangles, by_side = state["triangles"], state["by_side"]
        for number in replaced:
            a, b, c = triangles[number]
            for side in ((a, b), (b, c), (c, a)):
                if by_side.get(side) == number:
                    del by_side[side]
            triangles[number] = None
        for a, b, c in extra:
            number = len(triangles)
            triangles.append([a, b, c])
            by_side[a, b] = by_side[b, c] = by_side[c, a] = number
        state["new_nodes"].extend(new_nodes)
        own[1], own[2] = new_keys, new_params
        state["changed"] = True
    return True


def grid_quad_faces(shape, deflection, angular_deflection, skip=None):
    """Re-mesh four-sided B-spline faces (fillet and chamfer bands, blends, Loft/Patch sheets) as a structured
    grid, the way Plasticity draws them: when BRepMesh checks the surface deflection it scatters hundreds of
    random points over a fillet band, and without that check it leaves long fans across it. The grid runs
    between the face's four sides (a Coons map in UV, so a band whose contact curves are not isolines works
    too), keeps the boundary nodes BRepMesh shared with the neighbouring faces, and is refined until every
    cell meets the chord deflection and the Preview Quality angle. Other faces keep their BRepMesh mesh."""
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve2d, BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_BezierSurface, GeomAbs_BSplineSurface
    from OCP.Poly import Poly_Triangle, Poly_Triangulation
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_WIRE
    from OCP.TopExp import TopExp
    from OCP.TopLoc import TopLoc_Location
    from OCP.gp import gp_Pnt, gp_Pnt2d, gp_Vec

    builder = BRep_Builder()
    changed = []
    neighbours = collection_type("shape_adjacency")()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, neighbours)
    edits = _MeshEdits()
    try:
        _grid_faces(shape, deflection, angular_deflection, skip, builder, changed, neighbours, edits)
    finally:
        edits.flush()
    return changed


def _grid_faces(shape, deflection, angular_deflection, skip, builder, changed, neighbours, edits):
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve2d, BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_BezierSurface, GeomAbs_BSplineSurface
    from OCP.Poly import Poly_Triangle, Poly_Triangulation
    from OCP.TopAbs import TopAbs_WIRE
    from OCP.TopLoc import TopLoc_Location
    from OCP.gp import gp_Pnt, gp_Pnt2d, gp_Vec

    # The denser mesh drawn while Zebra is on (angle 0.08) has 3x the lines: a big Loft face gridded there beats
    # the 60 000 long thin BRepMesh triangles it would keep (zebra edges came out jagged at a sewn joint).
    dense = angular_deflection <= ANALYSIS_ANGLE + 1e-9
    node_cap = GRID_FACE_NODES * (3 if dense else 1)
    sheet_cap = node_cap * 9 // 10 if dense else GRID_FACE_NODES // 2   # nodes a sheet may grow to for cell shape / grading

    def density(face):
        mesh = BRep_Tool.Triangulation_s(face, TopLoc_Location())
        return -(mesh.NbTriangles() if mesh is not None else 0)

    # Densest faces first: a face sharing an edge with one gridded before it follows that face's lines there
    # (joined sheets meet node for node), so the face that needs the most lines sets them.
    for face in sorted(shape_faces(shape), key=density):
        if skip is not None and skip.Contains(face):
            continue   # already a grid: a face the operation kept from its pre-meshed source
        if BRepAdaptor_Surface(face, False).GetType() not in (GeomAbs_BSplineSurface, GeomAbs_BezierSurface):
            continue
        if len(unique_shapes(face, TopAbs_WIRE)) != 1:
            continue
        edits.flush(face)   # its mesh may hold points split in from a band next to it
        location = TopLoc_Location()
        old = BRep_Tool.Triangulation_s(face, location)
        if old is None or not old.HasUVNodes():
            continue
        found = _quad_boundary(face, old, location)
        if found is None:
            continue
        sides, polygons = found
        surface = BRep_Tool.Surface_s(face, TopLoc_Location())
        middle = sides[0][len(sides[0]) // 2]
        uv = old.UVNode(middle)
        if surface.Value(uv.X(), uv.Y()).Distance(old.Node(middle)) > max(deflection, 1e-6) * 0.5:
            continue   # the stored mesh is not in the surface's frame: leave it
        node_position = {node: old.Node(node) for side in sides for node in side}
        node_uv = {node: (old.UVNode(node).X(), old.UVNode(node).Y()) for node in node_position}

        def side_length(nodes):
            return sum(node_position[a].Distance(node_position[b]) for a, b in zip(nodes, nodes[1:]))

        # The chord error follows the band, not the body: a fillet band 40 mm wide on a body metres long
        # would otherwise be cut flat between few rows and stick out past its neighbours.
        width = min(side_length(sides[0]) + side_length(sides[2]), side_length(sides[1]) + side_length(sides[3])) / 2
        limit = min(deflection, max(width, 1e-6) * angular_deflection * BAND_DEFLECTION)
        # sagitta = length x turn / 8, and the test below halves its bound
        band_turn = angular_deflection * BAND_TURN / 4 if angular_deflection < BAND_TURN_MAX_ANGLE else math.inf
        # The band's own edges were split for the whole body; split them finer where they bend more than
        # the band allows, in the neighbouring face too, so the two still meet node for node.
        edge_nodes, inserted, fanned = {}, {}, []

        def keep_mesh(reason=""):
            if _GRID_LOG is not None:
                _GRID_LOG.append((reason, len(aa), len(bb), old.NbTriangles()))
            # No grid after all: the points split into the neighbours go into this face's own mesh too.
            for split_edge, split_points in fanned:
                _split_neighbours(neighbours, split_edge, face, location, split_points, edits, own=True)
        for edge, polygon in polygons:
            keys = [polygon.Node(index) for index in range(1, polygon.NbNodes() + 1)]
            params = [polygon.Parameter(index) for index in range(1, polygon.NbNodes() + 1)] \
                if polygon.HasParameters() else None
            edge_nodes[id(edge)] = keys, params
            if params is None:
                continue
            curve = BRepAdaptor_Curve2d(edge, face)
            additions = []   # (segment index, parameter, point, band uv)

            def split(index, t0, t1, p0, p1, depth):
                t = (t0 + t1) / 2
                uv = curve.Value(t)
                point = surface.Value(uv.X(), uv.Y())
                chord = gp_Pnt((p0.X() + p1.X()) / 2, (p0.Y() + p1.Y()) / 2, (p0.Z() + p1.Z()) / 2)
                # Besides the chord error, a segment may turn at most half the Preview Quality angle: on a
                # large blend a band-sized chord error still leaves the long contact edges visibly polygonal.
                if depth >= 5 or point.Distance(chord) <= min(limit, p0.Distance(p1) * band_turn) * 0.5:
                    return
                split(index, t0, t, p0, point, depth + 1)
                additions.append((index, t, point, (uv.X(), uv.Y())))
                split(index, t, t1, point, p1, depth + 1)

            for index in range(len(keys) - 1):
                split(index, params[index], params[index + 1], node_position[keys[index]],
                      node_position[keys[index + 1]], 0)
            if not additions or not _split_neighbours(neighbours, edge, face, location, additions, edits):
                continue
            fanned.append((edge, additions))
            new_keys, new_params, cursor = [keys[0]], [params[0]], 0
            for index in range(len(keys) - 1):
                while cursor < len(additions) and additions[cursor][0] == index:
                    _, t, point, uv = additions[cursor]
                    key = -(len(node_position) + 1)
                    node_position[key], node_uv[key] = point, uv
                    new_keys.append(key)
                    new_params.append(t)
                    cursor += 1
                new_keys.append(keys[index + 1])
                new_params.append(params[index + 1])
            edge_nodes[id(edge)] = new_keys, new_params
            for first, second in zip(keys, keys[1:]):
                inside = new_keys[new_keys.index(first) + 1:new_keys.index(second)]
                inserted[first, second], inserted[second, first] = inside, inside[::-1]
        if inserted:
            sides = [[side[0]] + [key for a, b in zip(side, side[1:]) for key in inserted.get((a, b), []) + [b]]
                     for side in sides]

        def polyline(nodes):
            """UV points and normalised 3D arc length of one side."""
            points = [node_uv[node] for node in nodes]
            lengths = [0.0]
            for a, b in zip(nodes, nodes[1:]):
                lengths.append(lengths[-1] + node_position[a].Distance(node_position[b]))
            total = lengths[-1] or 1.0
            return points, [length / total for length in lengths]

        bottom, right = polyline(sides[0]), polyline(sides[1])
        top, left = polyline(sides[2][::-1]), polyline(sides[3][::-1])   # both run from the c0 / c1 side

        def along(side, t):
            points, params = side
            index = min(max(bisect.bisect_left(params, t), 1), len(params) - 1)
            span = params[index] - params[index - 1]
            f = (t - params[index - 1]) / span if span > 0 else 0.0
            (ua, va), (ub, vb) = points[index - 1], points[index]
            return ua + (ub - ua) * f, va + (vb - va) * f

        c0, c1, c2, c3 = bottom[0][0], bottom[0][-1], top[0][-1], top[0][0]

        mapped = {}

        def coons(a, b):
            if (a, b) in mapped:
                return mapped[a, b]
            s0, s2, s3, s1 = along(bottom, a), along(top, a), along(left, b), along(right, b)
            mapped[a, b] = uv = tuple((1 - b) * s0[k] + b * s2[k] + (1 - a) * s3[k] + a * s1[k]
                         - ((1 - a) * (1 - b) * c0[k] + a * (1 - b) * c1[k] + a * b * c2[k] + (1 - a) * b * c3[k])
                         for k in (0, 1))
            return uv

        evaluated = {}

        def point(a, b):
            if (a, b) not in evaluated:
                u, v = coons(a, b)
                p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
                surface.D1(u, v, p, du, dv)
                normal = du.Crossed(dv)
                evaluated[a, b] = p, normal if normal.Magnitude() > 1e-12 else None
            return evaluated[a, b]

        tested = {}

        def needs_split(x, y, cross, first):
            # refine() passes over the same unsplit intervals again and again: test each one once.
            key = x, y, first, tuple(cross)
            if key not in tested:
                tested[key] = split_test(x, y, cross, first)
            return tested[key]

        def split_test(x, y, cross, first):
            for c in cross:
                (pa, na), (pb, nb) = (point(x, c), point(y, c)) if first else (point(c, x), point(c, y))
                pm, _ = point((x + y) / 2, c) if first else point(c, (x + y) / 2)
                mid = gp_Pnt((pa.X() + pb.X()) / 2, (pa.Y() + pb.Y()) / 2, (pa.Z() + pb.Z()) / 2)
                if pm.Distance(mid) > limit * 0.5 or (na is not None and nb is not None
                                                     and na.Angle(nb) > angular_deflection):
                    return True
            return False

        def refine(values, cross, first):
            for _ in range(8):
                result, split = [values[0]], False
                for x, y in zip(values, values[1:]):
                    if needs_split(x, y, cross, first):
                        result.append((x + y) / 2)
                        split = True
                    result.append(y)
                values = result
                if not split or len(values) * len(cross) > node_cap:
                    break
            return values

        def coarsen(values, cross, first):
            """Drop lines the surface does not need (a side can be split finer than the face bends)."""
            # At most every other line goes: the zipper to the boundary then fans no more than two
            # boundary segments onto one grid cell, which would otherwise show as flat facets.
            kept, dropped = [values[0]], False
            for index in range(1, len(values) - 1):
                if dropped or needs_split(kept[-1], values[index + 1], cross, first):
                    kept.append(values[index])
                    dropped = False
                else:
                    dropped = True
            return kept + [values[-1]]

        def samples(values):
            return values if len(values) <= 16 else values[::len(values) // 12] + [values[-1]]

        # An open sheet (a Loft or Patch on its own, or a face on the body's free boundary): a grid up to
        # GRID_SHEET_RATIO x the BRepMesh count, and its free sides are re-sampled on the grid lines (below).
        sheet = any(neighbours.FindFromKey(edge).Extent() == 1 for edge, _ in polygons)
        free_sides = {}
        if sheet:
            for number, side in enumerate(sides):
                owner = [(edge, polygon) for edge, polygon in polygons
                         if set(edge_nodes[id(edge)][0]) == set(side) and neighbours.FindFromKey(edge).Extent() == 1]
                if len(owner) == 1:
                    free_sides[number] = owner[0]
        aa = min(bottom[1], top[1], key=len)
        bb = min(left[1], right[1], key=len)
        # A side shared with a face gridded before this one (two joined sheets) carries that face's grid lines:
        # follow them, so the two grids meet node for node across the joint.
        followed = set()
        for first_side, second_side, axis in ((0, 2, "a"), (1, 3, "b")) if sheet else ():
            candidates = []
            for number, line in ((first_side, (bottom, right)[first_side]), (second_side, (top, left)[second_side - 2])):
                edges_here = [edge for edge, _ in polygons if set(edge_nodes[id(edge)][0]) == set(sides[number])]
                if len(edges_here) == 1 and number not in free_sides and neighbours.FindFromKey(edges_here[0]).Extent() == 2 \
                        and any(other.IsSame(done) for other in neighbours.FindFromKey(edges_here[0]) for done in changed):
                    candidates.append(line[1])
            if candidates:
                chosen = max(candidates, key=len)
                if axis == "a":
                    aa = chosen
                else:
                    bb = chosen
                followed.add(axis)
        aa, bb = [0.0] + list(aa[1:-1]) + [1.0], [0.0] + list(bb[1:-1]) + [1.0]
        # Between two free sides the lines need not follow BRepMesh's nodes at all (the sides are re-sampled
        # on them below): drop every line the surface does not need, not only every other one.
        for _ in range(0 if "a" in followed else 6 if 0 in free_sides and 2 in free_sides else 1):
            before = len(aa)
            aa = coarsen(aa, samples(bb), True)
            if len(aa) == before:
                break
        for _ in range(0 if "b" in followed else 6 if 1 in free_sides and 3 in free_sides else 1):
            before = len(bb)
            bb = coarsen(bb, samples(aa), False)
            if len(bb) == before:
                break
        for _ in range(2):
            aa = refine(aa, samples(bb), True)
            bb = refine(bb, samples(aa), False)
        for values in (aa, bb):   # at least two inner lines each way: the inner ring is a real rectangle
            while len(values) < 4:
                gap = max(range(len(values) - 1), key=lambda index: values[index + 1] - values[index])
                values.insert(gap + 1, (values[gap] + values[gap + 1]) / 2)
        if sheet:
            # Long thin cells on a sheet that bends across them (a Loft round a fillet) shade as a sawtooth
            # along their diagonals: keep every cell within GRID_CELL_ASPECT of the typical cell across it.
            lengths = ((side_length(sides[0]) + side_length(sides[2])) / 2,
                       (side_length(sides[1]) + side_length(sides[3])) / 2)
            for values, length, other, other_length in ((aa, lengths[0], bb, lengths[1]),
                                                        (bb, lengths[1], aa, lengths[0])):
                gaps = sorted(y - x for x, y in zip(other, other[1:]))
                limit = GRID_CELL_ASPECT * other_length * gaps[len(gaps) // 2]
                while len(values) * len(other) < sheet_cap:
                    gap = max(range(len(values) - 1), key=lambda index: values[index + 1] - values[index])
                    if length * (values[gap + 1] - values[gap]) <= limit:
                        break
                    values.insert(gap + 1, (values[gap] + values[gap + 1]) / 2)
            # Where a fine curved strip meets a flat part (a G1 Loft over a fillet: plane, round, plane in one
            # surface), the curvature changes within the first big cell and smears as a zigzag over its
            # diagonals: let neighbouring rows grow by at most GRID_GRADE.
            for values, other in ((aa, bb), (bb, aa)):
                for _ in range(64):
                    if len(values) * len(other) >= sheet_cap:
                        break
                    gaps = [y - x for x, y in zip(values, values[1:])]
                    worst = max(range(len(gaps)), key=lambda i: gaps[i] / min(
                        gaps[j] for j in (i - 1, i + 1) if 0 <= j < len(gaps)) if len(gaps) > 1 else 0.0)
                    if len(gaps) < 2 or gaps[worst] <= GRID_GRADE * min(
                            gaps[j] for j in (worst - 1, worst + 1) if 0 <= j < len(gaps)):
                        break
                    values.insert(worst + 1, (values[worst] + values[worst + 1]) / 2)
        # Points split into this face's sides are already in its neighbours: count them as BRepMesh would
        # have, or a skipped grid leaves this face without them and the mesh open.
        split_in = sum(len(inside) for inside in inserted.values()) // 2
        if len(aa) * len(bb) > node_cap or (not sheet and min(len(aa), len(bb)) > 10 and 2 * (len(aa) - 1) * (len(bb) - 1)
                                                  > max((GRID_SHEET_RATIO if sheet else 1.25)
                                                        * (old.NbTriangles() + 2 * split_in), GRID_SMALL_FACE)):
            keep_mesh("size")
            continue   # a grid refined everywhere for one curved spot: BRepMesh adapts better on this face

        ni, nj = len(aa) - 2, len(bb) - 2
        # A free side (one edge bordering no other face) need not keep the nodes BRepMesh put on it: its nodes
        # move onto the grid lines, so the strip to the inner ring is one row of quads. Otherwise several
        # edge segments fan onto one grid cell and the sheet's edge shows spikes and flat facets.
        free_params, late = {}, set()   # late: corners of a free side, zipped after the inner-ring corner
        if sheet:
            ends_of = {0: lambda i: (aa[i], 0.0), 1: lambda j: (1.0, bb[j]), 2: lambda i: (aa[i], 1.0),
                       3: lambda j: (0.0, bb[j])}
            for number, side in enumerate(sides):
                if number not in free_sides:
                    continue
                edge, polygon = free_sides[number]
                keys, params = edge_nodes[id(edge)]
                count_inner = ni if number in (0, 2) else nj
                lines = list(range(1, count_inner + 1))
                if number >= 2:
                    lines.reverse()   # sides 2 and 3 run back towards c3 / c0
                new_side = [side[0]]
                for line in lines:
                    u, v = coons(*ends_of[number](line))
                    key = -(len(node_position) + 1)
                    node_position[key], node_uv[key] = surface.Value(u, v), (u, v)
                    new_side.append(key)
                new_side.append(side[-1])
                # The edge's polygon parameters, spread by arc length between its ends.
                lengths = [0.0]
                for a, b in zip(new_side, new_side[1:]):
                    lengths.append(lengths[-1] + node_position[a].Distance(node_position[b]))
                forward = keys[0] == side[0]
                first_param, last_param = (params[0], params[-1]) if params else (None, None)
                if not forward:
                    first_param, last_param = last_param, first_param
                new_params = None if params is None else [
                    first_param + (last_param - first_param) * length / (lengths[-1] or 1.0) for length in lengths]
                edge_nodes[id(edge)] = (new_side, new_params) if forward else (new_side[::-1], new_params[::-1]
                                                                               if new_params else None)
                sides[number] = new_side
                # Zipper parameters that match the inner ring's, node for node.
                values = aa if number in (0, 2) else bb
                low, high = values[1], values[len(values) - 2]
                # Nudged a hair inside the side, so each node pairs with its own inner-ring node, never the corner's.
                free_params[number] = [0.0] + [1e-6 + (1 - 2e-6) * (values[line] - low) / (high - low)
                                               for line in range(1, count_inner + 1)] + [1.0]
                late.update((side[0], side[-1]))

        # A side shared with another face (a Join of two sheets) that BRepMesh left with fewer nodes than this
        # grid has lines (a straight edge gets just its two ends): split it at the grid lines, in the neighbour
        # too, so both faces meet the edge row by row instead of fanning to its ends.
        for number, side in enumerate(sides if sheet else ()):
            if number in free_sides:
                continue
            values = aa if number in (0, 2) else bb
            side_set = set(side)
            # A side can be several edges (a Loft from a plane-fillet-plane chain is one face): split each of
            # them at the grid lines that fall inside it, or the long straight parts fan onto the ring.
            owners = [edge for edge, _ in polygons
                      if len(edge_nodes[id(edge)][0]) >= 2 and set(edge_nodes[id(edge)][0]) <= side_set]
            if not owners:
                continue
            along_side = [0.0]
            for a, b in zip(side, side[1:]):
                along_side.append(along_side[-1] + node_position[a].Distance(node_position[b]))
            side_total = along_side[-1] or 1.0
            along_side = [length / side_total for length in along_side]
            gap = min(y - x for x, y in zip(values, values[1:]))
            pieces = {}
            for edge in owners:
                keys, params = edge_nodes[id(edge)]
                if params is None:
                    continue
                first, last = side.index(keys[0]), side.index(keys[-1])
                forward = first < last
                low_index, high_index = (first, last) if forward else (last, first)
                if side[low_index:high_index + 1] != (keys if forward else keys[::-1]):
                    continue
                low, high = along_side[low_index], along_side[high_index]
                if high - low <= 1e-9:
                    continue
                lengths = [0.0]
                for a, b in zip(keys, keys[1:]):
                    lengths.append(lengths[-1] + node_position[a].Distance(node_position[b]))
                total = lengths[-1] or 1.0
                fractions = [length / total for length in lengths]   # along the edge's own polygon
                curve = BRepAdaptor_Curve2d(edge, face)
                additions = []
                for value in values[1:-1]:
                    on_side = value if number in (0, 1) else 1 - value   # fraction along the side's node order
                    if not low + 1e-9 < on_side < high - 1e-9:
                        continue
                    on_edge = (on_side - low) / (high - low)
                    f = on_edge if forward else 1 - on_edge
                    if any(abs(f - known) < 0.35 * gap / (high - low) for known in fractions):
                        continue
                    index = min(max(bisect.bisect_right(fractions, f) - 1, 0), len(keys) - 2)
                    span = fractions[index + 1] - fractions[index]
                    w = (f - fractions[index]) / span if span > 0 else 0.0
                    t = params[index] + (params[index + 1] - params[index]) * w
                    uv = curve.Value(t)
                    additions.append((index, t, surface.Value(uv.X(), uv.Y()), (uv.X(), uv.Y())))
                additions.sort(key=lambda item: (item[0], item[1]))
                if not additions or not _split_neighbours(neighbours, edge, face, location, additions, edits):
                    continue
                new_keys, new_params, cursor = [keys[0]], [params[0]], 0
                for index in range(len(keys) - 1):
                    while cursor < len(additions) and additions[cursor][0] == index:
                        _, t, point, uv = additions[cursor]
                        key = -(len(node_position) + 1)
                        node_position[key], node_uv[key] = point, uv
                        new_keys.append(key)
                        new_params.append(t)
                        cursor += 1
                    new_keys.append(keys[index + 1])
                    new_params.append(params[index + 1])
                edge_nodes[id(edge)] = new_keys, new_params
                pieces[low_index] = high_index, new_keys if forward else new_keys[::-1]
            if not pieces:
                continue
            side, cursor = [], 0
            old_side = sides[number]
            while cursor < len(old_side):
                if cursor in pieces:
                    end, nodes = pieces[cursor]
                    side += nodes[:-1]
                    cursor = end
                else:
                    side.append(old_side[cursor])
                    cursor += 1
            sides[number] = side
            # Zipper parameters on the inner ring's scale (see the free sides above).
            lengths = [0.0]
            for a, b in zip(side, side[1:]):
                lengths.append(lengths[-1] + node_position[a].Distance(node_position[b]))
            total = lengths[-1] or 1.0
            coordinate = [length / total if number in (0, 1) else 1 - length / total for length in lengths]
            if number >= 2:
                coordinate = coordinate[::-1]
            low, high = values[1], values[len(values) - 2]
            free_params[number] = [0.0] + [min(max((c - low) / (high - low), 1e-6), 1 - 1e-6)
                                           for c in coordinate[1:-1]] + [1.0]
            late.update((side[0], side[-1]))

        boundary = sorted({node for side in sides for node in side})
        index_of = {node: number for number, node in enumerate(boundary, 1)}
        positions = [node_position[node] for node in boundary]
        uvs = [node_uv[node] for node in boundary]
        ni, nj = len(aa) - 2, len(bb) - 2
        grid = {}
        for j in range(1, nj + 1):
            for i in range(1, ni + 1):
                u, v = coons(aa[i], bb[j])
                positions.append(surface.Value(u, v))
                uvs.append((u, v))
                grid[i, j] = len(positions)

        def signed(a, b, c):
            (ua, va), (ub, vb), (uc, vc) = uvs[a - 1], uvs[b - 1], uvs[c - 1]
            return (ub - ua) * (vc - va) - (uc - ua) * (vb - va)

        triangles, folded = [], False
        for j in range(1, nj):
            for i in range(1, ni):
                a, b, c, d = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
                pair = ((a, b, c), (a, c, d)) if positions[a - 1].Distance(positions[c - 1]) <= \
                    positions[b - 1].Distance(positions[d - 1]) else ((a, b, d), (b, c, d))
                for triangle in pair:
                    if signed(*triangle) <= 0:
                        folded = True
                    triangles.append(triangle)
        if folded:
            keep_mesh("fold")
            continue   # the Coons map folds over on this face: keep the BRepMesh mesh

        # Zip the boundary loop to the inner ring. Both run counter-clockwise from corner c0 and are
        # parametrised side by side (0..4), so the strip between them cannot cross itself.
        outer = []
        for side, (nodes, (_, params)) in enumerate(zip(sides, (bottom, right, top, left))):
            if side in free_params:
                params = free_params[side]
            if side >= 2:
                params = [1 - t for t in params[::-1]]
            outer += [(side + t, index_of[node], node in late) for node, t in zip(nodes[:-1], params[:-1])]
        a0, a1, b0, b1 = aa[1], aa[ni], bb[1], bb[nj]
        inner = ([((aa[i] - a0) / (a1 - a0), grid[i, 1]) for i in range(1, ni)]
                 + [(1 + (bb[j] - b0) / (b1 - b0), grid[ni, j]) for j in range(1, nj)]
                 + [(2 + (a1 - aa[i]) / (a1 - a0), grid[i, nj]) for i in range(ni, 1, -1)]
                 + [(3 + (b1 - bb[j]) / (b1 - b0), grid[1, j]) for j in range(nj, 1, -1)])
        outer.append((4.0, outer[0][1], False))
        inner.append((4.0, inner[0][1]))
        o = k = 0
        while o < len(outer) - 1 or k < len(inner) - 1:
            if k == len(inner) - 1 or (o < len(outer) - 1 and (
                    outer[o + 1][0] < inner[k + 1][0] or (outer[o + 1][0] == inner[k + 1][0] and not outer[o + 1][2]))):
                triangle = outer[o][1], outer[o + 1][1], inner[k][1]
                o += 1
            else:
                triangle = outer[o][1], inner[k + 1][1], inner[k][1]
                k += 1
            area = signed(*triangle)
            if area < 0:
                folded = True
            if area != 0:
                triangles.append(triangle)
        if folded:
            keep_mesh("zip")
            continue

        mesh = Poly_Triangulation(len(positions), len(triangles), True)
        for number, (position, (u, v)) in enumerate(zip(positions, uvs), 1):
            mesh.SetNode(number, position)
            mesh.SetUVNode(number, gp_Pnt2d(u, v))
        for number, triangle in enumerate(triangles, 1):
            mesh.SetTriangle(number, Poly_Triangle(*triangle))
        mesh.Deflection(old.Deflection())
        builder.UpdateFace(face, mesh)
        for edge, polygon in polygons:
            keys, params = edge_nodes[id(edge)]
            replacement = _polygon_on_triangulation([index_of[key] for key in keys], params)
            replacement.Deflection(polygon.Deflection())
            builder.UpdateEdge(edge, replacement, mesh, location)
        changed.append(face)


def TopAbs_EDGE_kind():
    from OCP.TopAbs import TopAbs_EDGE

    return TopAbs_EDGE


def preview(shape, deflection, angular_deflection=0.25, *, relative_limit=0, shading=True, surface_control=True,
            grid_sweeps=False, normals=None, reuse=None, curvature=False):
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepLib import BRepLib_ToolTriangulatedShape
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_REVERSED
    from OCP.TopLoc import TopLoc_Location

    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    normals = shading if normals is None else normals
    bounds = Bnd_Box()
    BRepBndLib.Add_s(shape, bounds, False)
    if not bounds.IsVoid() and not bounds.IsOpen() and not _custom_density:
        # Custom Preview Quality: the user's chord and angle are taken as they are (the triangle budget
        # below still guards Blender).
        size = math.sqrt(bounds.SquareExtent())
        if relative_limit:
            # A fixed millimeter tolerance can produce an oversized viewport mesh on large blends and lofts.
            deflection = max(deflection, size * angular_deflection / relative_limit)
        if shading:
            # Every feature: the viewport chord error never drops below a fraction of the body size
            # for the scene's Preview Quality, so a large body cannot ask OCCT for millions of triangles.
            deflection = max(deflection, size * PREVIEW_SIZE_FRACTION * angular_deflection)
    skip = None
    if reuse is not None:
        # The faces kept from the pre-meshed source carry their mesh at the source's density: mesh the
        # rest at that density too (a finer request would make BRepMesh redo every face).
        deflection, skip = max(deflection, reuse[0]), reuse[1]
    mesh_preview(shape, deflection, angular_deflection, surface_control)
    # A Mesh Copy (shading=False) is the user's real mesh and keeps the requested density.
    budget = PREVIEW_TRIANGLE_BUDGET if _custom_density else triangle_budget(angular_deflection)
    if shading and (count := triangle_count(shape)) > budget:
        # Safety net for any feature: a viewport mesh this dense stalls Blender, so coarsen it
        # until it fits the budget. The B-rep itself stays exact.
        from OCP.BRepTools import BRepTools

        def remesh(size):
            BRepTools.Clean_s(shape)
            mesh_preview(shape, size, angular_deflection, False)
            return triangle_count(shape)

        skip = None
        for step in range(4):
            before = count
            deflection *= max(2.0, count / budget)
            if (count := remesh(deflection)) <= budget:
                break
            if step == 0 and count == before:
                # The angle, not the chord error, sets the density here (many small rounds). Try the coarsest
                # step at once: the same count there means the steps between change nothing either.
                coarsest = deflection
                for _ in range(3):
                    coarsest *= max(2.0, count / budget)
                if remesh(coarsest) == count:
                    deflection = coarsest
                    break
    # Fillet bands and other four-sided B-spline faces become structured grids (see grid_quad_faces).
    gridded = grid_quad_faces(shape, deflection, angular_deflection, skip)
    if reuse is not None and len(reuse) > 2:
        reuse[2].extend(gridded)
    if grid_sweeps:
        grid_sweep_faces(shape, deflection, angular_deflection, budget)
    # Planes and gentle cylinders/cones between dense boundaries: inner points instead of long fans.
    if not _draft_mesh:
        relax_faces(shape, angular_deflection, budget if shading else PREVIEW_TRIANGLE_BUDGET * 4,
                    skip=None if reuse is None else reuse[1])

    vertices, triangles, vertex_indices = [], [], {}
    face_indices, surface_types, face_edges, surface_normals = [], [], [], []
    surface_curvatures = []
    edge_index = shape_index(shape, TopAbs_EDGE)
    edge_polygons, seams = {}, set()
    faces = list(shape_faces(shape))
    for face_index, face in enumerate(faces, 1):
        surface_type = BRepAdaptor_Surface(face).GetType()
        surface_types.append(surface_type.name.removeprefix("GeomAbs_"))
        boundary = unique_shapes(face, TopAbs_EDGE)
        face_edges.append([edge_index.FindIndex(edge) for edge in boundary])
        location = TopLoc_Location()
        triangulation = BRep_Tool.Triangulation_s(face, location)
        if triangulation is not None:
            # The hot loop of every preview (tens of thousands of nodes): plain calls, no generators.
            transform = location.Transformation()
            placed = not location.IsIdentity()
            indices = []
            node_at, add = triangulation.Node, indices.append
            for index in range(1, triangulation.NbNodes() + 1):
                point = node_at(index)
                if placed:
                    point = point.Transformed(transform)
                x, y, z = point.X(), point.Y(), point.Z()
                key = round(x, 7), round(y, 7), round(z, 7)
                vertex = vertex_indices.get(key)
                if vertex is None:
                    vertex = vertex_indices[key] = len(vertices)
                    vertices.append((x, y, z))
                add(vertex)
            reverse = face.Orientation() == TopAbs_REVERSED
            triangle_at = triangulation.Triangle
            for index in range(1, triangulation.NbTriangles() + 1):
                first, second, third = triangle_at(index).Get()
                a, b, c = indices[first - 1], indices[second - 1], indices[third - 1]
                if a != b and b != c and a != c:
                    triangles.append((a, c, b) if reverse else (a, b, c))
                    face_indices.append(face_index)
            if normals:
                face_normals = {}
                try:
                    BRepLib_ToolTriangulatedShape.ComputeNormals_s(face, triangulation)
                    if triangulation.HasNormals():
                        normal_at, sign = triangulation.Normal, -1.0 if reverse else 1.0
                        for node, vertex in enumerate(indices, 1):
                            if vertex in face_normals:
                                continue
                            direction = normal_at(node)
                            if placed:
                                direction = direction.Transformed(transform)
                            face_normals[vertex] = [round(sign * direction.X(), 6), round(sign * direction.Y(), 6),
                                                    round(sign * direction.Z(), 6)]
                except RuntimeError:
                    pass
                surface_normals.append(list(face_normals.items()))
            if curvature:
                surface_curvatures.append(face_curvatures(face, triangulation, indices, transform if placed else None))
            for item in boundary:
                edge = shape_cast("Edge")(item)
                number = edge_index.FindIndex(edge)
                if BRep_Tool.IsClosed_s(edge, face):
                    seams.add(number)
                if number in edge_polygons or BRep_Tool.Degenerated_s(edge):
                    continue
                polygon = BRep_Tool.PolygonOnTriangulation_s(edge, triangulation, location)
                if polygon is not None and polygon.NbNodes() >= 2:
                    edge_polygons[number] = [
                        vertices[indices[polygon.Node(node) - 1]]
                        for node in range(1, polygon.NbNodes() + 1)
                    ]
        else:
            if normals:
                surface_normals.append([])
            if curvature:
                surface_curvatures.append([])
    if not triangles:
        raise ValueError("The CAD result has no faces to display.")
    edges = [
        edge_polygons[index] if index in edge_polygons else edge_polyline(shape_cast("Edge")(edge_index.FindKey(index)), deflection)
        for index in range(1, edge_index.Extent() + 1)
    ]
    topology = solid_topology(shape)
    hidden_seams = seams.difference(topology["fillet_edges"])
    try:
        hidden_seams |= split_surface_edges(shape, edge_index)
    except Exception:   # display extra only: never lose the preview over it
        pass
    dimensions = cylinder_from_faces(faces) if topology["solid_count"] == 1 else None
    cylinder_data = {}
    if dimensions is not None:
        side, cylinder, base, height = dimensions
        axis = cylinder.Axis().Direction()
        cylinder_data["cylinder"] = {
            "face": side, "axis": [axis.X(), axis.Y(), axis.Z()],
            "base": [base.X(), base.Y(), base.Z()], "radius": cylinder.Radius(), "height": height,
        }
    return {
        "vertices": vertices, "triangles": triangles, "face_indices": face_indices,
        "preview_deflection": deflection,
        "surface_types": surface_types, "face_edges": face_edges,
        "boundary_loops": open_boundary_loops(shape, edge_index, face_edges, seams),
        "inner_loops": inner_wire_loops(shape, edge_index, seams),
        **({"surface_normals": surface_normals} if normals else {}),
        **({"surface_curvatures": surface_curvatures} if curvature else {}),
        "seam_edges": sorted(hidden_seams), "edge_links": tangent_links(shape, hidden_seams),
        **topology_preview(shape, deflection, edges), **topology, **cylinder_data,
    }


ANALYSIS_ANGLE = 0.08        # angular deflection of the denser mesh drawn while Zebra is on (High is 0.10)
ANALYSIS_DEFLECTION = 0.3    # x the scene's chord deflection for that mesh


def _regular_point(adaptor, u, v):
    """False where a surface's two first derivatives are (nearly) parallel or vanish: normals and curvatures
    computed from them there are noise."""
    from OCP.gp import gp_Pnt, gp_Vec

    point, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    adaptor.D1(u, v, point, du, dv)
    scale = du.Magnitude() * dv.Magnitude()
    if scale <= 1e-30 or du.Crossed(dv).Magnitude() <= 1e-4 * scale:
        return False
    # One parameter direction pinched (its speed far below the other's, as the domain sizes go): the normal
    # is still fine but the curvature (a ratio of two vanishing numbers) is not.
    reach_u = du.Magnitude() * (adaptor.LastUParameter() - adaptor.FirstUParameter())
    reach_v = dv.Magnitude() * (adaptor.LastVParameter() - adaptor.FirstVParameter())
    return min(reach_u, reach_v) > 5e-3 * max(reach_u, reach_v)


def face_curvatures(face, triangulation, indices, transform=None):
    """Principal curvatures [vertex, k_min, k_max] (1/mm) of the exact surface at each node of a face's mesh,
    for the Diagnostics curvature map. Positive is convex (the surface bends away from its outward normal,
    a ball or a fillet on an outer edge), negative concave (a hole, an inner fillet)."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepLProp import BRepLProp_SLProps
    from OCP.GeomAbs import GeomAbs_Plane
    from OCP.ShapeAnalysis import ShapeAnalysis_Surface
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.BRep import BRep_Tool
    from OCP.gp import gp_Pnt

    adaptor = BRepAdaptor_Surface(face)
    seen, result = set(), []
    if adaptor.GetType() == GeomAbs_Plane:
        return [[vertex, 0.0, 0.0] for vertex in dict.fromkeys(indices)]
    # OCCT's curvature is signed against the surface normal (D1u x D1v); the second derivative of a convex
    # surface points inward, so it comes out negative there. A reversed face flips the outward side.
    sign = 1.0 if face.Orientation() == TopAbs_REVERSED else -1.0
    props = BRepLProp_SLProps(adaptor, 2, 1e-9)
    uv_nodes = triangulation.HasUVNodes()
    projector = None
    for node, vertex in enumerate(indices, 1):
        if vertex in seen:
            continue
        seen.add(vertex)
        if uv_nodes:
            uv = triangulation.UVNode(node)
            u, v = uv.X(), uv.Y()
        else:
            if projector is None:
                projector = ShapeAnalysis_Surface(BRep_Tool.Surface_s(face))
            point = triangulation.Node(node)
            if transform is not None:
                point = point.Transformed(transform)
            uv = projector.ValueOfUV(gp_Pnt(point.X(), point.Y(), point.Z()), 1e-6)
            u, v = uv.X(), uv.Y()
        try:
            # A Loft's G1 edge can have a vanishing cross-derivative (its B-spline parametrisation pinches
            # there): the curvature at that very point is 0/0 noise (1e28 /mm, a blue or red spot on a flat
            # part). Read it a hair inside the face instead.
            if not _regular_point(adaptor, u, v):
                middle_u = (adaptor.FirstUParameter() + adaptor.LastUParameter()) / 2
                middle_v = (adaptor.FirstVParameter() + adaptor.LastVParameter()) / 2
                for step in (1e-3, 4e-3, 1.6e-2, 6e-2, 0.2):
                    inner_u, inner_v = u + (middle_u - u) * step, v + (middle_v - v) * step
                    if _regular_point(adaptor, inner_u, inner_v):
                        u, v = inner_u, inner_v
                        break
            props.SetParameters(u, v)
            if not props.IsCurvatureDefined():
                # A pole (a sphere's) has no normal of its own: read the curvature a hair inside the face.
                middle_u = (adaptor.FirstUParameter() + adaptor.LastUParameter()) / 2
                middle_v = (adaptor.FirstVParameter() + adaptor.LastVParameter()) / 2
                props.SetParameters(u + (middle_u - u) * 1e-3, v + (middle_v - v) * 1e-3)
            if not props.IsCurvatureDefined():
                result.append([vertex, 0.0, 0.0])
                continue
            first, second = sign * props.MinCurvature(), sign * props.MaxCurvature()
        except Exception:   # a singular point (a cone's apex): show it flat rather than lose the map
            result.append([vertex, 0.0, 0.0])
            continue
        low, high = (first, second) if first <= second else (second, first)
        result.append([vertex, round(low, 9), round(high, 9)])
    return result


BRIDGE_TENSION_RANGE = (0.05, 5.0)


def _vec(a):
    return [a.X(), a.Y(), a.Z()]


def _add(a, b, scale=1.0):
    return [x + scale * y for x, y in zip(a, b)]


def _sub(a, b):
    return [x - y for x, y in zip(a, b)]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _norm(a):
    return math.sqrt(_dot(a, a))


def _unit(a):
    length = _norm(a)
    return [x / length for x in a] if length > 1e-12 else None


def bridge_source(item):
    """The curve (a whole wire) or body edge one bridge end sits on, in world millimetres: (shape, edge or None,
    adaptor, first, last, length, closed)."""
    from OCP.BRepAdaptor import BRepAdaptor_CompCurve, BRepAdaptor_Curve
    from OCP.GCPnts import GCPnts_AbscissaPoint
    from OCP.TopAbs import TopAbs_EDGE

    shape = placed_shape(item)
    edge = None
    if item.get("edge"):
        edges = shape_index(shape, TopAbs_EDGE)
        if not 1 <= item["edge"] <= edges.Extent():
            raise ValueError("A bridge edge is no longer available.")
        edge = shape_cast("Edge")(edges.FindKey(item["edge"]))
        adaptor = BRepAdaptor_Curve(edge)
        closed = adaptor.IsClosed()
    else:
        wire = shape_cast("Wire")(shape)
        edges = unique_shapes(wire, TopAbs_EDGE)
        if len(edges) == 1:
            adaptor = BRepAdaptor_Curve(shape_cast("Edge")(edges[0]))
            closed = adaptor.IsClosed()
        else:
            adaptor = BRepAdaptor_CompCurve(wire)
            closed = wire.Closed()
    first, last = adaptor.FirstParameter(), adaptor.LastParameter()
    length = GCPnts_AbscissaPoint.Length_s(adaptor)
    if length <= 1e-7:
        raise ValueError("A bridge source curve has no length.")
    return shape, edge, adaptor, first, last, length, closed


def bridge_parameter(source, position):
    from OCP.GCPnts import GCPnts_AbscissaPoint

    _, _, adaptor, first, last, length, _ = source
    position = min(max(position, 0.0), 1.0)
    if position <= 1e-9:
        return first
    if position >= 1 - 1e-9:
        return last
    return GCPnts_AbscissaPoint(adaptor, length * position, first).Parameter()


def bridge_point(source, parameter):
    from OCP.gp import gp_Pnt, gp_Vec

    point, first_derivative, second_derivative = gp_Pnt(), gp_Vec(), gp_Vec()
    source[2].D2(parameter, point, first_derivative, second_derivative)
    return _vec(point), _vec(first_derivative), _vec(second_derivative)


def bridge_samples(source, count=96):
    return [bridge_point(source, bridge_parameter(source, index / count))[0] for index in range(count + 1)]


def bridge_face_frame(shape, edge, parameter, along, toward):
    """Across a body edge in its face: the unit direction that leaves the face at the edge (in the face's
    tangent plane, square to the edge) and the surface's normal curvature vector in that direction. With two
    faces on the edge, the one whose outward direction heads more toward `toward` is used."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.TopAbs import TopAbs_IN, TopAbs_REVERSED
    from OCP.gp import gp_Pnt, gp_Pnt2d, gp_Vec

    adjacency = edge_adjacency(shape)
    index = adjacency.FindIndex(edge)
    if not index:
        return None
    candidates = []
    for face in adjacency.FindFromIndex(index):
        face = shape_cast("Face")(face)
        try:
            pcurve = BRep_Tool.CurveOnSurface_s(edge, face, 0.0, 0.0)
        except Exception:
            continue
        if pcurve is None:
            continue
        uv = pcurve.Value(parameter)
        surface = BRepAdaptor_Surface(face)
        point = gp_Pnt()
        su, sv, suu, svv, suv = (gp_Vec() for _ in range(5))
        surface.D2(uv.X(), uv.Y(), point, su, sv, suu, svv, suv)
        su, sv, suu, svv, suv = map(_vec, (su, sv, suu, svv, suv))
        normal = _unit(_cross(su, sv))
        if normal is None:
            continue
        if face.Orientation() == TopAbs_REVERSED:
            normal = [-x for x in normal]
        direction = _unit(_cross(normal, along))
        if direction is None:
            continue
        # The direction in the face's (u, v): solve direction = a su + b sv in the least-squares sense.
        e, f, g = _dot(su, su), _dot(su, sv), _dot(sv, sv)
        det = e * g - f * f
        if abs(det) <= 1e-18:
            continue
        p, q = _dot(direction, su), _dot(direction, sv)
        a, b = (g * p - f * q) / det, (e * q - f * p) / det
        step = 1e-3 * max(1.0, _norm(_sub(toward, _vec(point))) * 1e-2)
        probe = BRepClass_FaceClassifier(face, gp_Pnt2d(uv.X() + a * step, uv.Y() + b * step), 1e-9).State()
        if probe == TopAbs_IN:
            direction, a, b = [-x for x in direction], -a, -b
        curvature = a * a * _dot(suu, normal) + 2 * a * b * _dot(suv, normal) + b * b * _dot(svv, normal)
        reach = _dot(direction, _sub(toward, _vec(point)))
        candidates.append((reach, direction, [curvature * x for x in normal]))
    if not candidates:
        return None
    _, direction, curvature = max(candidates, key=lambda item: item[0])
    return direction, curvature


def bridge_end(source, item, position, toward):
    """Point, outward unit tangent and curvature vector where the bridge leaves one source."""
    shape, edge, _, first, last, _, closed = source
    parameter = bridge_parameter(source, position)
    point, d1, d2 = bridge_point(source, parameter)
    speed = _norm(d1)
    if speed <= 1e-12:
        raise ValueError("A bridge end sits on a degenerate point of its curve.")
    along = [x / speed for x in d1]
    curvature = [(x - _dot(d2, along) * t) / (speed * speed) for x, t in zip(d2, along)]
    tangent = along
    if item.get("tangent") == "FACE" and edge is not None:
        frame = bridge_face_frame(shape, edge, parameter, along, toward)
        if frame is not None:
            tangent, curvature = frame
    else:
        at_start = not closed and position <= 1e-6
        at_end = not closed and position >= 1 - 1e-6
        # Off an open end the bridge continues the curve; inside it, it heads toward the other end.
        if at_start or (not at_end and _dot(along, _sub(toward, point)) < 0):
            tangent = [-x for x in along]
    if item.get("flip"):
        tangent = [-x for x in tangent]
    return point, tangent, curvature


def bridge_tension(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 1.0
    return min(max(value, BRIDGE_TENSION_RANGE[0]), BRIDGE_TENSION_RANGE[1]) if math.isfinite(value) else 1.0


def bridge_poles(start, end, orders, tensions):
    """Bezier poles from start to end. `orders` (0, 1, 2) say how many derivatives each end matches, so the
    degree is the sum plus one (G0-G0 a line, G1-G1 a cubic, G2-G2 a quintic). Tension scales the end speed:
    1 makes it the chord length."""
    (a, ta, ka), (b, tb, kb) = start, end
    chord = _norm(_sub(b, a))
    if chord <= 1e-6:
        raise ValueError("The bridge ends coincide. Pick other ends or positions.")
    degree = orders[0] + orders[1] + 1
    head, tail = [a], [b]
    for (base, tangent, curvature, order, tension, side) in (
            (a, ta, ka, orders[0], tensions[0], head), (b, tb, kb, orders[1], tensions[1], tail)):
        speed = tension * chord
        if order >= 1:
            side.append(_add(base, tangent, speed / degree))
        if order >= 2:
            second = [2 * p - q for p, q in zip(side[1], base)]
            side.append(_add(second, curvature, speed * speed / (degree * (degree - 1))))
    return [*head, *reversed(tail)], degree, chord


BRIDGE_MAX_POINTS = 16


def bridge_inner_points(poles, orders, count, offsets):
    """Refine the bridge Bezier into a B-spline with `count` free poles between the ones the end continuity
    fixes, and move those by `offsets` (mm). The curve is unchanged before the offsets, and the first and last
    order + 1 poles with the end knots keep each end's point, tangent and curvature. Returns poles (mm),
    degree, knots, multiplicities and the indices of the free poles."""
    from OCP.Geom import Geom_BezierCurve
    from OCP.GeomConvert import GeomConvert
    from OCP.gp import gp_Pnt

    degree = len(poles) - 1
    count = max(0, min(int(count or 0), BRIDGE_MAX_POINTS))
    if not count:
        return poles, degree, [0.0, 1.0], [degree + 1, degree + 1], []
    fixed = orders[0] + orders[1] + 2
    target = min(max(3, fixed - 1), fixed + count - 1)
    spans = fixed + count - target
    array = collection_type("point_array")(1, len(poles))
    for index, point in enumerate(poles, 1):
        array.SetValue(index, gp_Pnt(*point))
    spline = GeomConvert.CurveToBSplineCurve_s(Geom_BezierCurve(array))
    if target > spline.Degree():
        spline.IncreaseDegree(target)
    for step in range(1, spans):
        spline.InsertKnot(step / spans, 1, 1e-9)
    refined = [[spline.Pole(index).X(), spline.Pole(index).Y(), spline.Pole(index).Z()]
               for index in range(1, spline.NbPoles() + 1)]
    inner = list(range(orders[0] + 1, len(refined) - orders[1] - 1))
    for index, offset in zip(inner, offsets):
        if len(offset) == 3 and all(math.isfinite(value) for value in offset):
            refined[index] = _add(refined[index], offset)
    knots = [spline.Knot(index) for index in range(1, spline.NbKnots() + 1)]
    multiplicities = [spline.Multiplicity(index) for index in range(1, spline.NbKnots() + 1)]
    return refined, spline.Degree(), knots, multiplicities, inner


def bridge_curve(request):
    items = request["ends"]
    if len(items) != 2:
        raise ValueError("Bridge needs two curves or edges.")
    sources = [bridge_source(item) for item in items]
    positions = [item.get("position") for item in items]
    if any(position is None for position in positions):
        # Start from the closest pair of ends (open sources) or nearest points (closed ones).
        choices = [[0.0, 1.0] if not source[6] else [index / 64 for index in range(64)] for source in sources]
        if positions[0] is not None:
            choices[0] = [positions[0]]
        if positions[1] is not None:
            choices[1] = [positions[1]]
        points = [{value: bridge_point(source, bridge_parameter(source, value))[0] for value in values}
                  for source, values in zip(sources, choices)]
        positions = list(min(((u, v) for u in choices[0] for v in choices[1]),
                             key=lambda pair: _norm(_sub(points[0][pair[0]], points[1][pair[1]]))))
    anchors = [bridge_point(source, bridge_parameter(source, position))[0]
               for source, position in zip(sources, positions)]
    ends = [bridge_end(sources[0], items[0], positions[0], anchors[1]),
            bridge_end(sources[1], items[1], positions[1], anchors[0])]
    orders = [{"G0": 0, "G1": 1, "G2": 2}.get(item.get("continuity", "G1"), 1) for item in items]
    tensions = [bridge_tension(item.get("tension", 1.0)) for item in items]
    poles, degree, chord = bridge_poles(*ends, orders, tensions)
    poles, degree, knots, multiplicities, inner = bridge_inner_points(
        poles, orders, request.get("points", 0), request.get("offsets") or [])
    frame = request.get("frame")
    local = poles
    if frame is not None:
        local = [[sum(row[column] * point[column] for column in range(3)) + row[3] for row in frame[:3]]
                 for point in poles]
    profile = {"kind": "BSPLINE", "closed": False, "degree": degree, "knots": knots,
               "multiplicities": multiplicities, "poles": local}
    wire = make_wire(profile)
    return {**topology_preview(wire, request["deflection"]), "profile": profile,
            "positions": positions, "degree": degree, "chord": chord,
            "bridge_ends": [{"point": point, "tangent": tangent} for point, tangent, _ in ends],
            "control_polygon": poles, "inner_points": [poles[index] for index in inner],
            "samples": [bridge_samples(source) for source in sources] if request.get("samples") else []}


# ---------------------------------------------------------------------------------------------------------------
# Move Edge / Move Vertex (Plasticity-style direct editing of a solid's edges and vertices)
# ---------------------------------------------------------------------------------------------------------------

MOVE_MIN_EDGE = 1e-4   # mm: an edge shorter than this after the move has collapsed


# ---------------------------------------------------------------- Bridge Surface
#
# A ball rolls along the two sheets: at each station it touches both, its contacts stand Width apart. The two
# contact lines (rails) are where the sheets are trimmed; the bridge joins them, tangent and with the sheets' own
# curvature (G2), or straight (Chamfer).

BRIDGE_SHAPES = {"G2", "CHAMFER"}
BRIDGE_ENDS = {"BOTH", "SHORT", "LONG", "NONE"}
BRIDGE_MAX_STATIONS = 1500
BRIDGE_MAX_SECTIONS = 480


def _dot3(a, b):   # written out: the ball's Newton steps call these by the hundred thousand
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _add3(a, b, scale=1.0):
    return a[0] + b[0] * scale, a[1] + b[1] * scale, a[2] + b[2] * scale


def _sub3(a, b):
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def _cross3(a, b):
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


def _unit3(a):
    length = math.sqrt(_dot3(a, a))
    return _times(a, 1 / length) if length > 1e-12 else None


def _times(a, scale):
    return a[0] * scale, a[1] * scale, a[2] * scale


def _in_plane(vector, normal):
    """Unit direction of `vector` in the plane across `normal`, or None."""
    return _unit3(_add3(vector, normal, -_dot3(vector, normal)))


def _solve_linear(rows):
    """Solve a small dense system given as augmented rows, or None when it is singular."""
    count = len(rows)
    rows = [list(row) for row in rows]
    for column in range(count):
        pivot = max(range(column, count), key=lambda index: abs(rows[index][column]))
        if abs(rows[pivot][column]) < 1e-14:
            return None
        rows[column], rows[pivot] = rows[pivot], rows[column]
        for index in range(column + 1, count):
            factor = rows[index][column] / rows[column][column]
            if factor:
                for item in range(column, count + 1):
                    rows[index][item] -= factor * rows[column][item]
    result = [0.0] * count
    for index in reversed(range(count)):
        rest = sum(rows[index][item] * result[item] for item in range(index + 1, count))
        result[index] = (rows[index][count] - rest) / rows[index][index]
    return result


class BridgeSpot:
    """A point of a sheet: its face number, parameters, position, first and second derivatives and the unit normal
    on the side the bridge is on, with the normal's derivatives."""

    __slots__ = ("face", "u", "v", "point", "du", "dv", "duu", "dvv", "duv", "normal", "nu", "nv")

    def moved(self, step):
        """Parameters after a move of `step` (mm) in the tangent plane."""
        e, f, g = _dot3(self.du, self.du), _dot3(self.du, self.dv), _dot3(self.dv, self.dv)
        det = e * g - f * f
        if det <= 1e-18 * max(e * g, 1e-30):
            return None
        x, y = _dot3(step, self.du), _dot3(step, self.dv)
        return self.u + (g * x - f * y) / det, self.v + (e * y - f * x) / det

    def bend(self, direction):
        """Normal curvature vector of the sheet in a unit tangent `direction`."""
        u, v = self.moved(direction)
        a, b = u - self.u, v - self.v
        second = (_dot3(self.duu, self.normal) * a * a + 2 * _dot3(self.duv, self.normal) * a * b
                  + _dot3(self.dvv, self.normal) * b * b)
        return _times(self.normal, second)


class BridgeSheet:
    """One of the two surfaces of a Bridge Surface: evaluated on its faces and a little past their borders."""

    def __init__(self, shape, sense):
        from OCP.BRep import BRep_Tool
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.IntTools import IntTools_FClass2d
        from OCP.GeomAbs import GeomAbs_BezierSurface, GeomAbs_BSplineSurface, GeomAbs_OffsetSurface
        from OCP.ShapeAnalysis import ShapeAnalysis_Surface
        from OCP.TopAbs import TopAbs_REVERSED

        self.shape = shape
        self.size = shape_size(shape)
        self.sense = 1.0 if sense else -1.0
        self.faces = [shape_cast("Face")(face) for face in shape_faces(shape)]
        self.surfaces, self.signs, self.classifiers, self.projectors, self.limits = [], [], [], [], []
        for face in self.faces:
            surface = BRep_Tool.Surface_s(face)
            while hasattr(surface, "BasisSurface") and type(surface).__name__ == "Geom_RectangularTrimmedSurface":
                surface = surface.BasisSurface()
            self.surfaces.append(surface)
            self.signs.append(-1.0 if face.Orientation() == TopAbs_REVERSED else 1.0)
            self.classifiers.append(IntTools_FClass2d(face, 1e-7))
            self.projectors.append(ShapeAnalysis_Surface(surface))
            # Splines run away soon past their ends, so they go on straight there; the others go on as they are.
            spline = BRepAdaptor_Surface(face).GetType() in {
                GeomAbs_BezierSurface, GeomAbs_BSplineSurface, GeomAbs_OffsetSurface}
            u0, u1, v0, v1 = surface.Bounds()
            self.limits.append(((-math.inf, math.inf) if not spline or surface.IsUPeriodic() else (u0, u1),
                                (-math.inf, math.inf) if not spline or surface.IsVPeriodic() else (v0, v1)))

    def spot(self, face, u, v):
        from OCP.gp import gp_Pnt, gp_Vec

        point, vectors = gp_Pnt(), [gp_Vec() for _ in range(5)]
        surface, ((u0, u1), (v0, v1)) = self.surfaces[face], self.limits[face]
        at_u, at_v = min(max(u, u0), u1), min(max(v, v0), v1)
        surface.D2(at_u, at_v, point, *vectors)
        if at_u != u or at_v != v:
            # Past the end the surface goes on straight along its end tangents.
            du, dv, duu, dvv, duv = vectors
            out_u, out_v = u - at_u, v - at_v
            point.Translate(du.Multiplied(out_u).Added(dv.Multiplied(out_v)).Added(duv.Multiplied(out_u * out_v)))
            duuv, duvv = (surface.DN(at_u, at_v, *order) for order in ((2, 1), (1, 2)))
            vectors = [du.Added(duv.Multiplied(out_v)), dv.Added(duv.Multiplied(out_u)),
                       gp_Vec() if out_u else duu.Added(duuv.Multiplied(out_v)),
                       gp_Vec() if out_v else dvv.Added(duvv.Multiplied(out_u)), duv]
        spot = BridgeSpot()
        spot.face, spot.u, spot.v = face, u, v
        spot.point = point.X(), point.Y(), point.Z()
        spot.du, spot.dv, spot.duu, spot.dvv, spot.duv = ((item.X(), item.Y(), item.Z()) for item in vectors)
        across = _cross3(spot.du, spot.dv)
        length = math.sqrt(_dot3(across, across))
        if not length > 1e-14:
            return None
        normal = _times(across, 1 / length)
        turned = []
        for first, second in ((_cross3(spot.duu, spot.dv), _cross3(spot.du, spot.duv)),
                              (_cross3(spot.duv, spot.dv), _cross3(spot.du, spot.dvv))):
            change = _times(_add3(first, second), 1 / length)
            turned.append(_add3(change, normal, -_dot3(change, normal)))
        sign = self.signs[face] * self.sense
        spot.normal, spot.nu, spot.nv = _times(normal, sign), _times(turned[0], sign), _times(turned[1], sign)
        return spot

    def inside(self, spot):
        from OCP.TopAbs import TopAbs_OUT
        from OCP.gp import gp_Pnt2d

        return self.classifiers[spot.face].Perform(gp_Pnt2d(spot.u, spot.v)) != TopAbs_OUT

    def locate(self, point, reach, skip=None):
        """The spot of the sheet nearest to `point` within `reach`, on a face that holds it, or None."""
        from OCP.gp import gp_Pnt

        best = None
        for face, projector in enumerate(self.projectors):
            if face == skip:
                continue
            uv = projector.ValueOfUV(gp_Pnt(*point), 1e-7)
            gap = projector.Gap()
            if gap > reach or best is not None and gap >= best[0]:
                continue
            spot = self.spot(face, uv.X(), uv.Y())
            if spot is not None and self.inside(spot):
                best = gap, spot
        return None if best is None else best[1]

    def extent(self, spot, direction, limit, other):
        """How far the sheet goes on from `spot` along a tangent `direction`, up to `limit`; half the way where it
        meets the `other` sheet again (inside a tube), so the bridges of both walls have room."""
        step, gone = limit / 40, 0.0
        while gone < limit:
            along = _in_plane(direction, spot.normal)
            if along is None:
                break
            following = self.locate(_add3(spot.point, along, step), step)
            if following is None:
                break
            travelled = _sub3(following.point, spot.point)
            if _dot3(travelled, travelled) < 0.04 * step * step:
                break
            direction, spot = travelled, following
            gone += step
            if gone > 3 * step and other.locate(spot.point, 0.5 * step) is not None:
                return gone / 2
        return gone


class BridgeStation:
    """The ball at one place: its contacts on both sheets, whether each lies on its sheet, and its plane."""

    __slots__ = ("spots", "radius", "inside", "middle", "along", "s")


def bridge_directions(first, second):
    """Unit directions along each sheet from their corner to the ball's contacts, or None where the sheets run
    parallel."""
    return _in_plane(second.normal, first.normal), _in_plane(first.normal, second.normal)


def bridge_contacts(sheets, spots, radius, width, origin, along):
    """Newton: the ball touching both sheets from the given guess, contacts `width` apart, their middle in the
    plane through `origin` across `along`. Returns (spots, radius) or None."""
    first, second = spots
    limit = 0.5 * width
    for _ in range(30):
        a, b = first.normal, second.normal
        chord = _sub3(second.point, first.point)
        gap = _add3(_sub3(first.point, second.point), _sub3(a, b), radius)
        middle = _times(_add3(first.point, second.point), 0.5)
        errors = (*gap, (_dot3(chord, chord) - width * width) / (2 * width), _dot3(_sub3(middle, origin), along))
        if max(map(abs, errors)) < 1e-9 * max(1.0, width):
            return (first, second), radius
        columns = []
        for spot, side in ((first, 1.0), (second, -1.0)):
            for tangent, turn in ((spot.du, spot.nu), (spot.dv, spot.nv)):
                moved = _times(_add3(tangent, turn, radius), side)
                columns.append((*moved, -side * _dot3(chord, tangent) / width, 0.5 * _dot3(tangent, along)))
        columns.append((*_sub3(a, b), 0.0, 0.0))
        scales = [math.sqrt(sum(value * value for value in column)) for column in columns]
        if min(scales) < 1e-14:
            return None
        step = _solve_linear([[column[row] / scale for column, scale in zip(columns, scales)] + [-errors[row]]
                              for row in range(5)])
        if step is None:
            return None
        step = [value / scale for value, scale in zip(step, scales)]
        reach = max(math.sqrt(_dot3(move, move)) for move in (
            _add3(_times(spot.du, du), spot.dv, dv) for spot, du, dv in ((first, *step[:2]), (second, *step[2:4]))))
        if not math.isfinite(reach):
            return None
        damping = min(1.0, limit / reach) if reach else 1.0
        first = sheets[0].spot(first.face, first.u + damping * step[0], first.v + damping * step[1])
        second = sheets[1].spot(second.face, second.u + damping * step[2], second.v + damping * step[3])
        if first is None or second is None:
            return None
        radius += damping * step[4]
    return None


def bridge_station(sheets, spots, radius, width, origin, along):
    """The station in the plane through `origin` across `along`, moved on to a neighbouring face of a sheet where
    a contact leaves its own; None when no ball fits there."""
    for _ in range(4):
        found = bridge_contacts(sheets, spots, radius, width, origin, along)
        if found is None or found[1] <= 0:
            return None
        spots, radius = found
        inside = [sheet.inside(spot) for sheet, spot in zip(sheets, spots)]
        changed = list(spots)
        for index, sheet in enumerate(sheets):
            if not inside[index] and len(sheet.faces) > 1:
                other = sheet.locate(spots[index].point, 0.1 * width, skip=spots[index].face)
                if other is not None and _dot3(other.normal, spots[index].normal) > 0.9:
                    changed[index] = other
        if all(new is old for new, old in zip(changed, spots)):
            break
        spots = tuple(changed)
    station = BridgeStation()
    station.spots, station.radius, station.inside = spots, radius, inside
    station.middle = _times(_add3(spots[0].point, spots[1].point), 0.5)
    station.along, station.s = along, 0.0
    return station


_bridge_places = {}   # places of the last few pairs of surfaces: a width drag asks for the same ones again


def bridge_places_of(request, sheets):
    import hashlib

    key = hashlib.blake2b(json.dumps([request["surfaces"][index] for index in range(2)]).encode(), digest_size=20).digest()
    found = _bridge_places.get(key)
    if found is None:
        found = bridge_places(sheets)
        while len(_bridge_places) >= 8:
            _bridge_places.pop(next(iter(_bridge_places)))
        _bridge_places[key] = found
    return found


def bridge_places(sheets):
    """Pairs of points to start from, best first: along the line where the sheets cross, else where they are
    nearest. Also returns how long that line is (0 for sheets that do not meet)."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Section
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.GCPnts import GCPnts_AbscissaPoint
    from OCP.TopAbs import TopAbs_EDGE

    section = BRepAlgoAPI_Section(sheets[0].shape, sheets[1].shape, False)
    section.Build()
    lines = []
    if section.IsDone() and not section.Shape().IsNull():
        for edge in unique_shapes(section.Shape(), TopAbs_EDGE):
            curve = BRepAdaptor_Curve(shape_cast("Edge")(edge))
            lines.append((GCPnts_AbscissaPoint.Length_s(curve), curve))
    lines = sorted((line for line in lines if line[0] > SURFACE_TOLERANCE), key=lambda line: -line[0])
    places = []
    for fraction in (0.5, 0.3, 0.7, 0.12, 0.88):
        for _, curve in lines[:6]:
            low, high = curve.FirstParameter(), curve.LastParameter()
            places.append((curve.Value(low + fraction * (high - low)).Coord(),) * 2)
    if places:
        return places, sum(length for length, _ in lines)
    distance = BRepExtrema_DistShapeShape(sheets[0].shape, sheets[1].shape)
    if not distance.IsDone() or not distance.NbSolution():
        raise ValueError("Could not measure the distance between the two surfaces.")
    count = distance.NbSolution()
    for index in sorted({(count + 1) // 2, 1, count}):
        places.append((distance.PointOnShape1(index).Coord(), distance.PointOnShape2(index).Coord()))
    return places, 0.0


def bridge_place_spots(sheets, place):
    spots = [sheet.locate(point, max(1e-3, 1e-5 * sheet.size)) for sheet, point in zip(sheets, place)]
    return None if None in spots else spots


def bridge_start(sheets, width, places):
    """The first station: a ball of the asked width near one of the `places`, touching both sheets."""
    fallback = None
    for place in places:
        spots = bridge_place_spots(sheets, place)
        if spots is None:
            continue
        along = _unit3(_cross3(spots[0].normal, spots[1].normal))
        first, second = bridge_directions(*spots)
        if along is None or first is None or second is None:
            continue
        origin = _times(_add3(spots[0].point, spots[1].point), 0.5)
        half = math.sqrt(max(0.0, (1 - _dot3(first, second)) / 2))   # sine of half the angle between the sheets
        leg = width / (2 * max(half, 0.05))
        for part in (1.0, 0.7, 0.4, 0.15, 1.5):
            guess = []
            for sheet, spot, direction in zip(sheets, spots, (first, second)):
                target = _add3(spot.point, direction, part * leg)
                moved = sheet.locate(target, 0.5 * leg)
                if moved is None:
                    uv = spot.moved(_times(direction, part * leg))
                    moved = uv and sheet.spot(spot.face, *uv)
                guess.append(moved)
            if None in guess:
                continue
            chord, across = _sub3(guess[1].point, guess[0].point), _sub3(guess[0].normal, guess[1].normal)
            square = _dot3(across, across)
            if square < 1e-12:
                continue
            station = bridge_station(sheets, tuple(guess), abs(_dot3(chord, across)) / square, width, origin, along)
            if station is None or _dot3(station.spots[0].normal, spots[0].normal) < -0.5:
                continue
            if all(station.inside):
                return station
            fallback = fallback or station
    if fallback is not None:
        raise ValueError("The bridge would touch a surface outside its border. Try another Width or Sense.")
    raise ValueError("No bridge of this Width fits between the surfaces on this side. Try another Width or Sense.")


def bridge_walk(sheets, start, width, step, past):
    """Stations from `start` one way (step > 0 along start.along) until the ball is `past` (mm) both sheets or fits
    no more, and whether it came back round to the start."""
    found, current = [], start
    direction = 1.0 if step > 0 else -1.0
    heading = _times(start.along, direction)
    full = size = abs(step)
    outside = [0.0, 0.0]
    while len(found) < BRIDGE_MAX_STATIONS:
        origin = _add3(current.middle, heading, size)
        spots = []
        for sheet, spot in zip(sheets, current.spots):
            uv = spot.moved(_add3(_times(heading, size), spot.normal, -size * _dot3(heading, spot.normal)))
            spots.append(uv and sheet.spot(spot.face, *uv))
        following = None if None in spots else bridge_station(sheets, tuple(spots), current.radius, width, origin, heading)
        if following is not None:
            moves = [_sub3(new.point, old.point) for new, old in zip(following.spots, current.spots)]
            # A jump is another solution (or a sharp edge of the sheet), not the next one.
            if any(_dot3(move, move) > (3 * size + 0.02 * width) ** 2 for move in moves):
                following = None
        if following is None:
            size /= 2
            if size < full / 40:
                break
            continue
        travelled = _sub3(following.middle, start.middle)
        if len(found) > 4 and _dot3(travelled, travelled) < (1.5 * full) ** 2 and _dot3(heading, start.along) * direction > 0.5:
            if _dot3(travelled, start.along) * direction > -0.35 * full:
                return found, True
        following.along = _times(heading, direction)
        heading = _unit3(_sub3(following.middle, current.middle)) or heading
        for index in range(2):
            outside[index] = 0.0 if following.inside[index] else outside[index] + size
        found.append(following)
        current = following
        size = min(full, size * 2)
        if min(outside) > past:
            break
    return found, False


def bridge_exit(sheets, inner, outer, side, width):
    """The station between two neighbours where the contact on sheet `side` crosses the sheet's border."""
    low, high, best = 0.0, 1.0, inner
    for _ in range(40):
        part = (low + high) / 2
        station = bridge_between(sheets, inner, outer, part, width)
        if station is None:
            return best
        if station.inside[side]:
            low, best = part, station
        else:
            high = part
        if (high - low) * abs(outer.s - inner.s) < 1e-7 * max(1.0, width):
            break
    return best


def bridge_between(sheets, first, second, part, width):
    """The station at a fraction between two neighbouring ones."""
    near = first if part < 0.5 else second
    origin = _add3(_times(first.middle, 1 - part), second.middle, part)
    along = _unit3(_add3(_times(first.along, 1 - part), second.along, part)) or first.along
    station = bridge_station(sheets, near.spots, near.radius, width, origin, along)
    if station is not None:
        station.s = first.s + part * (second.s - first.s)
    return station


class BridgeTrack:
    """All stations in order, read at any length `s` along the bridge."""

    def __init__(self, sheets, stations, width, closed):
        self.sheets, self.width, self.closed = sheets, width, closed
        self.stations = stations
        self.measure()

    def measure(self):
        total = 0.0
        for index, station in enumerate(self.stations):
            if index:
                total += math.dist(station.middle, self.stations[index - 1].middle)
            station.s = total
        self.length = total + (math.dist(self.stations[-1].middle, self.stations[0].middle) if self.closed else 0.0)

    def at(self, s):
        stations = self.stations
        if self.closed and s >= stations[-1].s:
            first, second = stations[-1], stations[0]
            span = self.length - first.s
            station = None
            if s - first.s < 1e-9 * self.length:
                return first
            if self.length - s < 1e-9 * self.length:
                return second
            held, second.s = second.s, self.length
            try:
                station = bridge_between(self.sheets, first, second, (s - first.s) / span, self.width)
            finally:
                second.s = held
        else:
            index = min(max(bisect.bisect_left(stations, s, key=lambda station: station.s), 1), len(stations) - 1)
            first, second = stations[index - 1], stations[index]
            part = min(max((s - first.s) / (second.s - first.s), 0.0), 1.0)
            if part < 1e-9:
                return first
            if part > 1 - 1e-9:
                return second
            station = bridge_between(self.sheets, first, second, part, self.width)
        if station is None:
            raise ValueError("The bridge breaks off along the surfaces. Try a smaller Width.")
        return station


def bridge_track(sheets, width, found, past=0.0):
    """The rolled ball's track and, per sheet, the (first, last) lengths between which its contact is on the
    sheet; None in their place for a bridge that closes on itself."""
    places, crossing = found
    start = bridge_start(sheets, width, places)
    reach = crossing or min(sheet.size for sheet in sheets)
    step = max(min(width / 3, reach / 24), reach / 500)
    ahead, closed = bridge_walk(sheets, start, width, step, past)
    if closed:
        stations = [start, *ahead]
        if all(all(station.inside) for station in stations):
            return BridgeTrack(sheets, stations, width, True), None
        # Off a sheet part of the way round: an open bridge that starts there.
        cut = next(index for index, station in enumerate(stations) if not all(station.inside))
        stations = stations[cut:] + stations[:cut + 1]
        stations[-1] = bridge_copy(stations[-1])
    else:
        behind, _ = bridge_walk(sheets, start, width, -step, past)
        stations = [*reversed(behind), start, *ahead]
    track = BridgeTrack(sheets, stations, width, False)
    anchor = next((index for index, station in enumerate(stations) if station is start), None)
    if anchor is None or len(stations) < 3:
        raise ValueError("No bridge of this Width runs along the surfaces. Try a smaller Width.")
    ranges = []
    for side in range(2):
        ends = []
        for way in (-1, 1):
            index = anchor
            while 0 <= index + way < len(stations) and stations[index + way].inside[side]:
                index += way
            if 0 <= index + way < len(stations):
                ends.append(bridge_exit(sheets, stations[index], stations[index + way], side, width).s)
            else:
                ends.append(way * math.inf)   # the ball stopped before the sheet's border
        ranges.append(tuple(ends))
    return track, ranges


def bridge_copy(station):
    copy = BridgeStation()
    for name in BridgeStation.__slots__:
        setattr(copy, name, getattr(station, name))
    return copy


def bridge_border_turn(sheet, spot, leave):
    """How far to turn `leave` about the normal so that the bridge's end goes on along the sheet's own border."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.GeomAPI import GeomAPI_ProjectPointOnCurve
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.gp import gp_Pnt, gp_Vec

    point = gp_Pnt(*spot.point)
    vertex = BRepBuilderAPI_MakeVertex(point).Vertex()
    best = None
    for edge in unique_shapes(sheet.faces[spot.face], TopAbs_EDGE):
        edge = shape_cast("Edge")(edge)
        if BRep_Tool.Degenerated_s(edge):
            continue
        gap = BRepExtrema_DistShapeShape(vertex, edge).Value()
        if best is None or gap < best[0]:
            best = gap, edge
    if best is None or best[0] > max(1e-3, 1e-5 * sheet.size):
        return 0.0
    curve = BRep_Tool.Curve_s(best[1], 0.0, 0.0)
    projection = GeomAPI_ProjectPointOnCurve(point, curve)
    if not projection.NbPoints():
        return 0.0
    position, tangent = gp_Pnt(), gp_Vec()
    curve.D1(projection.LowerDistanceParameter(), position, tangent)
    border = _in_plane((tangent.X(), tangent.Y(), tangent.Z()), spot.normal)
    if border is None:
        return 0.0
    if _dot3(border, leave) < 0:
        border = _times(border, -1)
    angle = math.atan2(_dot3(_cross3(leave, border), spot.normal), _dot3(leave, border))
    return angle if abs(angle) < math.radians(80) else 0.0


def bridge_section(first, second, turns, shape, tension):
    """Poles of one cross curve of the bridge, from sheet to sheet."""
    if shape == "CHAMFER":
        return [first.point, second.point]
    chord = _sub3(second.point, first.point)
    width = math.sqrt(_dot3(chord, chord))
    leaves = []
    for spot, toward, turn in ((first, chord, turns[0]), (second, _times(chord, -1), turns[1])):
        leave = _in_plane(toward, spot.normal)
        if leave is None:
            raise ValueError("The surfaces face each other squarely there. Try another Width or Sense.")
        if turn:
            leave = _add3(_times(leave, math.cos(turn)), _cross3(spot.normal, leave), math.sin(turn))
        leaves.append(leave)
    # Sized as the round arc between the same tangents would run, so Tension 1 is close to a plain fillet.
    bend = math.acos(min(max(-_dot3(*leaves), -1.0), 1.0)) / 2
    speed = tension * width * (bend / math.sin(bend) if bend > 1e-6 else 1.0)
    sides = []
    for spot, leave in zip((first, second), leaves):
        step = _times(leave, speed / 5)
        # Quintic: P''(0) = 20 (P2 - 2 P1 + P0), and its normal part is the sheet's curvature x speed^2.
        sides.append([spot.point, _add3(spot.point, step),
                      _add3(_add3(spot.point, step, 2), spot.bend(leave), speed * speed / 20)])
    return sides[0] + sides[1][::-1]


def bridge_skin(sections, closed):
    """One B-spline surface through cross curves given by their poles, cubic along the bridge."""
    from OCP.Geom import Geom_BSplineSurface
    from OCP.GeomAPI import GeomAPI_Interpolate
    from OCP.collections import Array1_double, Array1_int, Array2_gp_Pnt, HArray1_double, HArray1_gp_Pnt
    from OCP.gp import gp_Pnt

    count, rows = len(sections), len(sections[0])
    lengths = [0.0]
    for index in range(1, count + closed):
        before, here = sections[index - 1], sections[index % count]
        lengths.append(lengths[-1] + max(1e-9, (math.dist(before[0], here[0]) + math.dist(before[-1], here[-1])) / 2))
    params = HArray1_double(1, len(lengths))
    for index, value in enumerate(lengths, 1):
        params.SetValue(index, value / lengths[-1])
    lines = []
    for row in range(rows):
        points = HArray1_gp_Pnt(1, count)
        for index, section in enumerate(sections, 1):
            points.SetValue(index, gp_Pnt(*section[row]))
        interpolate = GeomAPI_Interpolate(points, params, bool(closed), 1e-9)
        interpolate.Perform()
        if not interpolate.IsDone():
            raise ValueError("Could not build the bridge surface.")
        lines.append(interpolate.Curve())
    line = lines[0]
    poles = Array2_gp_Pnt(1, line.NbPoles(), 1, rows)
    for column, item in enumerate(lines, 1):
        for index in range(1, line.NbPoles() + 1):
            poles.SetValue(index, column, item.Pole(index))
    knots, multiplicities = Array1_double(1, line.NbKnots()), Array1_int(1, line.NbKnots())
    for index in range(1, line.NbKnots() + 1):
        knots.SetValue(index, line.Knot(index))
        multiplicities.SetValue(index, line.Multiplicity(index))
    ends, end_counts = Array1_double(1, 2), Array1_int(1, 2)
    for index in (1, 2):
        ends.SetValue(index, float(index - 1))
        end_counts.SetValue(index, rows)
    surface = Geom_BSplineSurface(poles, knots, ends, multiplicities, end_counts, line.Degree(), rows - 1,
                                  bool(closed), False)
    return surface, [value / lengths[-1] for value in lengths]


def bridge_face(surface):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace

    maker = BRepBuilderAPI_MakeFace(surface, 1e-7)
    if not maker.IsDone():
        raise ValueError("Could not build the bridge surface.")
    return maker.Face()


def bridge_trim(sheet, side, rail, tails, width, closed):
    """The part of the sheet on the far side of its rail. `rail` are (spot, direction into the bridge) along the
    bridge, `tails` the spots before and after it, up to the sheet's border and past it. A strip standing on the
    sheet along the rail cuts it: the bridge itself only touches the sheet, which no Boolean cuts by."""
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Splitter
    from OCP.IntTools import IntTools_FClass2d
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_IN
    from OCP.TopoDS import TopoDS_Compound
    from OCP.gp import gp_Pnt2d

    height = 0.04 * width
    strips = []

    def stand(points):
        strips.append(bridge_face(bridge_skin([(_add3(point, normal, -height), _add3(point, normal, height))
                                               for point, normal in points], closed)[0]))

    middle = [(spot.point, spot.normal) for spot, _ in rail]
    before, after = tails
    # Where the bridge ends inside the sheet the strip is split, so the cut has a corner to sew the bridge to.
    # At the sheet's border it runs on in one piece: a joint there would touch the border.
    for part, interior, first in ((before, before and before[0], True), (after, after and after[0], False)):
        if not part or not part[1]:
            continue
        points = part[1]
        if interior:
            stand([*points, middle[0]] if first else [middle[-1], *points])
        elif first:
            middle = [*points, *middle]
        else:
            middle = [*middle, *points]
    stand(middle)
    arguments, tools = collection_type("shape_list")(), collection_type("shape_list")()
    arguments.Append(sheet.shape)
    for strip in strips:
        tools.Append(strip)
    splitter = BRepAlgoAPI_Splitter()
    splitter.SetArguments(arguments)
    splitter.SetTools(tools)
    splitter.Build()
    if not splitter.IsDone():
        raise ValueError(f"Could not trim surface {side + 1} along the bridge.")
    faces = [shape_cast("Face")(face) for face in shape_faces(splitter.Shape())]
    numbers_of, cuts = collection_type("shape_index")(), collection_type("shape_map")()
    for face in faces:
        numbers_of.Add(face)
    for edge in splitter.SectionEdges():
        cuts.Add(edge)
    pieces = []   # per face of the sheet: (number, classifier) of what it was cut into, in the same parameters
    for face in sheet.faces:
        parts = [numbers_of.FindIndex(part) - 1 for part in splitter.Modified(face)] or [numbers_of.FindIndex(face) - 1]
        pieces.append([(number, IntTools_FClass2d(faces[number], 1e-7)) for number in parts if number >= 0])
    builder = BRep_Builder()

    edges, users = collection_type("shape_index")(), {}
    for number, face in enumerate(faces):
        for edge in unique_shapes(face, TopAbs_EDGE):
            edge = shape_cast("Edge")(edge)
            if not BRep_Tool.Degenerated_s(edge):
                users.setdefault(edges.Add(edge), []).append(number)
    links = [set() for _ in faces]
    for key, numbers in users.items():
        if len(numbers) > 1 and not cuts.Contains(edges.FindKey(key)):
            for number in numbers:
                links[number].update(numbers)

    held = [item for item in rail if sheet.inside(item[0])]   # the bridge can run on past the sheet
    if not held:
        raise ValueError(f"The bridge does not touch surface {side + 1}. Try another Width or Sense.")

    def side_faces(way):
        found = set()
        for part in (0.5, 0.2, 0.35, 0.65, 0.8):
            spot, leave = held[int(part * (len(held) - 1))]
            uv = gp_Pnt2d(*spot.moved(_times(leave, way * 0.01 * width)))
            found.update(number for number, classifier in pieces[spot.face] if classifier.Perform(uv) == TopAbs_IN)
        queue = list(found)
        while queue:
            for other in links[queue.pop()]:
                if other not in found:
                    found.add(other)
                    queue.append(other)
        return found

    kept, dropped = side_faces(-1), side_faces(1)
    if kept & dropped or not kept or not dropped:
        raise ValueError(f"The bridge does not cut surface {side + 1} all the way across. Try another Width, "
                         "or turn Trim Surfaces off.")
    result = TopoDS_Compound()
    builder.MakeCompound(result)
    for number, face in enumerate(faces):
        if number not in dropped:
            builder.Add(result, face)
    return result


def bridge_tail(track, side, s, way, border, across):
    """How the cut in one sheet goes on past the bridge's end at `s`: (does that end lie inside the sheet, points
    in order along the bridge), running a little past the sheet's border. From an end inside the sheet it turns
    `across` the rail: what lies beyond the bridge's end stays."""
    width = track.width
    if way * (s - border) > 0.05 * width:
        return False, []   # the bridge itself runs out over the border
    interior = way * (border - s) > 1e-6 * width
    marched = [] if interior else [
        station for station in track.stations
        if way * (station.s - s) > 0.05 * width and way * (station.s - border) < 0.5 * width]
    if way < 0:
        marched.reverse()
    points = [(station.spots[side].point, station.spots[side].normal) for station in marched]
    end = track.at(s).spots[side]
    past = bool(marched) and not marched[-1].inside[side]
    if not past:
        # The ball could not follow the sheet to its border: go straight on along it.
        sheet = track.sheets[side]
        inner = track.at(s - way * min(0.2 * width, 0.2 * track.length)).spots[side]
        spot = marched[-1].spots[side] if marched else end
        before = marched[-2].spots[side] if len(marched) > 1 else end if marched else inner
        heading = across if interior else _unit3(_sub3(spot.point, before.point))
        step = max(0.3 * width, sheet.size / 200)
        gone = 0.0
        while heading is not None:
            gone += step
            if gone > 1.5 * sheet.size:   # round and round a tube: its border never comes
                raise ValueError(f"The other surface ends part of the way round surface {side + 1}, so the bridge "
                                 "cannot trim it. Try another Width or Sense, or turn Trim Surfaces off.")
            target = _add3(spot.point, heading, step)
            following = sheet.locate(target, step)
            along = following and _in_plane(_sub3(following.point, target), following.normal)
            if following is None or along and abs(_dot3(_sub3(following.point, target), along)) > 1e-3 * step:
                points.append((target, spot.normal))   # past the border
                break
            points.append((following.point, following.normal))
            heading, spot = _unit3(_sub3(following.point, spot.point)), following
    return interior, points if way > 0 else points[::-1]


def bridge_sewn(pieces, bridge, surface, stretches):
    """The sheets sewn to the bridge at the tightest of sew_shapes' first two tolerances that leaves no rail open,
    or None. (sew_shapes tries every tolerance on an open result: it cannot tell the rails from the sheets' own
    borders.)"""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing
    from OCP.ShapeAnalysis import ShapeAnalysis_Surface
    from OCP.TopAbs import TopAbs_SHELL

    projector = ShapeAnalysis_Surface(surface)

    def open_rail(edge):
        curve = BRepAdaptor_Curve(edge)
        uv = projector.ValueOfUV(curve.Value((curve.FirstParameter() + curve.LastParameter()) / 2), 1e-7)
        return projector.Gap() < 20 * SURFACE_TOLERANCE and any(
            abs(uv.Y() - rail) < 1e-3 and low + 1e-3 < uv.X() < high - 1e-3
            for rail, (low, high) in enumerate(stretches))

    for tolerance in (SURFACE_TOLERANCE, 4 * SURFACE_TOLERANCE):
        sewing = BRepBuilderAPI_Sewing(tolerance)
        for shape in (*pieces, bridge):
            sewing.Add(shape)
        sewing.Perform()
        shape = sewing.SewedShape()
        if shape.IsNull() or shape.ShapeType() != TopAbs_SHELL or sewing.NbMultipleEdges():
            continue
        if not sewing.NbFreeEdges():
            return None   # closed results become solids in sew_shapes
        if not any(open_rail(sewing.FreeEdge(index)) for index in range(1, sewing.NbFreeEdges() + 1)):
            return shape_cast("Shell")(shape)
    return None


def bridge_settings(request):
    width, tension = request.get("width", 0), request.get("tension", 1.0)
    if not math.isfinite(width) or width <= 1e-3:
        raise ValueError("Enter a bridge width above zero.")
    shape, ends = request.get("shape", "G2"), request.get("ends", "BOTH")
    if shape not in BRIDGE_SHAPES or ends not in BRIDGE_ENDS:
        raise ValueError("Unknown bridge setting.")
    return width, min(max(tension, 0.05), 3.0), shape, ends, bool(request.get("trim", True))


def bridge_surface(request):
    """A surface joining two open sheets that cross or stand apart, the sheets trimmed behind it and sewn to it."""
    width, tension, shape, ends, trimmed = bridge_settings(request)
    sheets = [BridgeSheet(placed_shape(item), sense) for item, sense in zip(request["surfaces"], request["senses"])]
    track, ranges = bridge_track(sheets, width, bridge_places_of(request, sheets),
                                 past=width if ends == "NONE" else 0.0)
    closed = ranges is None
    if closed:
        spans = ((0.0, track.length),) * 2
    else:
        spans = [[0.0, 0.0], [0.0, 0.0]]
        for end, inner, outer, way in ((0, max, min, -1), (1, min, max, 1)):
            # How the bridge ends (Plasticity's Trim walls): BOTH runs from the border of one sheet to the border
            # of the other, SHORT and LONG stop square where the first or the last of them ends, NONE runs past.
            values = ranges[0][end], ranges[1][end]
            known = [value for value in values if math.isfinite(value)]
            if ends != "BOTH" or len(known) < 2:
                value = inner(values) if ends in {"BOTH", "SHORT"} else outer(known or values)
                if ends == "NONE":
                    value += way * width
                values = (min(max(value, 0.0), track.length),) * 2
            spans[0][end], spans[1][end] = values
        if min(high - low for low, high in spans) < 0.05 * width:
            raise ValueError("The surfaces are too short along the bridge for this Width.")
    # Where both sheets are there the sections stand square; towards an end each side goes on to its own border.
    base = max(low for low, _ in spans), min(high for _, high in spans)
    if base[1] - base[0] < 0.05 * width:
        raise ValueError("The surfaces are too short along the bridge for this Width.")
    reaches = [min(1.0, max(2 * width, 3 * max(abs(span[end] - base[end]) for span in spans)) / (base[1] - base[0]))
               for end in range(2)]

    def ending(part, end):
        """How much of the bridge's end is in the section at `part`: 1 at that end, fading to 0 along it."""
        return max(0.0, 1 - (part if end == 0 else 1 - part) / reaches[end]) ** 3

    length = max(high - low for low, high in spans)
    count = int(min(max(length / (width / 4), 16), BRIDGE_MAX_SECTIONS / 2))
    turns = [(0.0, 0.0), (0.0, 0.0)]
    if not closed and shape != "CHAMFER":
        for side in range(2):
            found = []
            for end in range(2):
                spots = [track.at(spans[index][end]).spots[index] for index in range(2)]
                chord = _sub3(spots[1 - side].point, spots[side].point)
                leave = _in_plane(chord, spots[side].normal)
                level = abs(spans[side][end] - ranges[side][end]) < 1e-6 * width
                found.append(bridge_border_turn(sheets[side], spots[side], leave) if level and leave else 0.0)
            turns[side] = tuple(found)

    def pair(part):
        spots = []
        for side, span in enumerate(spans):
            s = base[0] + part * (base[1] - base[0])
            for end in range(2):
                s += (span[end] - base[end]) * ending(part, end)
            spots.append(track.at(min(max(s, span[0]), span[1])).spots[side])
        return spots

    def section(spots, part):
        return bridge_section(*spots, [sum(turn * ending(part, end) for end, turn in enumerate(both)) for both in turns], shape, tension)

    parts = [index / count for index in range(count + (not closed))]
    pairs = {part: pair(part) for part in parts}
    allowed = max(1e-4, 1e-6 * max(sheet.size for sheet in sheets))
    checked = {}   # halfway between two sections -> the contacts there
    while True:
        surface, params = bridge_skin([section(pairs[part], part) for part in parts], closed)
        # Halfway between the sections both borders must still lie on the sheets; where they do not (at a joint
        # inside a sheet, say), more sections go in there and beside it, not along the whole bridge.
        following = [*parts[1:], *([1.0] if closed else ())]
        halves = [(first + second) / 2 for first, second in zip(parts, following)]
        coarse = set()
        for index, part in enumerate(halves):
            if part not in checked:
                checked[part] = pair(part)
            at = (params[index] + params[index + 1]) / 2
            if max(abs(_dot3(_sub3(surface.Value(at, float(side)).Coord(), spot.point), spot.normal))
                   for side, spot in enumerate(checked[part])) > allowed:
                coarse.update(near for near in (index - 1, index, index + 1) if 0 <= near < len(halves))
        if not coarse or len(parts) + len(coarse) > BRIDGE_MAX_SECTIONS:
            break
        # Neighbouring steps stay within a factor of two, or the interpolated surface ripples.
        steps = [second - first for first, second in zip(parts, following)]
        grown = True
        while grown:
            sizes = [step / 2 if index in coarse else step for index, step in enumerate(steps)]
            extra = {index for index in range(len(steps)) if index not in coarse and any(
                0 <= near < len(steps) and sizes[index] > 2.01 * sizes[near] for near in (index - 1, index + 1))}
            coarse |= extra
            grown = bool(extra)
        pairs.update((halves[index], checked[halves[index]]) for index in coarse)
        parts = sorted(pairs)
    bridge = bridge_face(surface)
    if not trimmed:
        return bridge
    pieces = []
    for side, sheet in enumerate(sheets):
        rail = []
        for part in parts:
            spots = pairs[part]
            leave = _in_plane(_sub3(spots[1 - side].point, spots[side].point), spots[side].normal)
            if leave is None:
                raise ValueError("The surfaces face each other squarely there. Try another Width or Sense.")
            rail.append((spots[side], leave))
        tails = None, None
        if not closed:
            tails = tuple(bridge_tail(track, side, spans[side][end], (-1, 1)[end], ranges[side][end], rail[-end][1])
                          for end in range(2))
        pieces.append(bridge_trim(sheet, side, rail, tails, width, closed))
    # Where along the bridge each sheet is there to be sewn to it.
    stretches = []
    for side, sheet in enumerate(sheets):
        there = [params[index] for index, part in enumerate(parts) if sheet.inside(pairs[part][side])]
        stretches.append((min(there), max(there)))
    joined = bridge_sewn(pieces, bridge, surface, stretches)
    if joined is not None:
        return joined
    try:
        return sew_shapes([*pieces, bridge])
    except ValueError as error:
        raise ValueError("The trimmed surfaces do not join up with the bridge. Try another Width or Sense, "
                         "or turn Trim Surfaces off.") from error


def bridge_surface_guess(request):
    """Settings to start with: the sides of the sheets that face the viewer (`toward`) and have room for a bridge,
    and a width that takes about a third of the room there."""
    sheets = [BridgeSheet(placed_shape(item), True) for item in request["surfaces"]]
    toward = _unit3(tuple(request.get("toward", (0, 0, 1)))) or (0, 0, 1)
    places, _ = bridge_places_of(request, sheets)
    limit = min(sheet.size for sheet in sheets)
    best, rooms = None, []
    found = [spots for spots in (bridge_place_spots(sheets, place) for place in places[:5]) if spots]
    # How each sheet faces the viewer over all the places; about 0 round a tube, which shows no side of its own.
    views = [sum(_dot3(spots[index].normal, toward) for spots in found) / max(len(found), 1) for index in range(2)]
    for spots in found:
        first, second = bridge_directions(*spots)
        if first is None or second is None:
            continue
        if best is not None:
            # The rails must stay on the sheets at the other places too.
            a, b = (1 if sense else -1 for sense in best[2])
            rooms.append(min(sheets[0].extent(spots[0], _times(first, b), limit, sheets[1]),
                             sheets[1].extent(spots[1], _times(second, a), limit, sheets[0])))
            continue
        # The side of one sheet decides which way the bridge goes along the other.
        ways = [{way: sheet.extent(spot, _times(direction, way), limit, other) for way in (1, -1)}
                for sheet, other, spot, direction in zip(sheets, sheets[::-1], spots, (first, second))]
        widest = max(min(ways[0][b], ways[1][a]) for a in (1, -1) for b in (1, -1))
        if widest <= 0:
            continue
        for a in (1, -1):
            for b in (1, -1):
                room = min(ways[0][b], ways[1][a])
                if room < 0.15 * widest:
                    continue
                facing = sum(abs(view) > 0.15 and way * view > 0 for way, view in zip((a, b), views))
                corners = [_add3(spots[0].point, first, b * room / 3), _add3(spots[1].point, second, a * room / 3)]
                item = facing, round(room, 6), [a > 0, b > 0], math.dist(*corners)
                if best is None or item[:2] > best[:2]:
                    best = item
    if best is None:
        raise ValueError("These surfaces run parallel or have no room for a bridge. To join two edges, use Loft.")
    room = best[1]
    # A place right at the corner of a sheet says little: never less than 0.3 of the middle's width.
    width = best[3] * min(1.0, max(0.3, min(rooms, default=room) / room))
    if width > 0:
        digits = 1 - math.floor(math.log10(width))
        width = round(width, digits)
    return {"senses": best[2], "width": width}


def move_topology(request, metadata=None):
    """Move edges and/or vertices of a solid by `offset` (mm) and rebuild the faces around them.

    Every vertex of a picked edge moves with it. Edges that touch a moved vertex are rebuilt: both ends
    moved, the edge is translated; one end moved, a line stays a line and a curve is bent (its poles follow
    the ends by parameter). Faces that hold a moved vertex are rebuilt from their new boundary: translated
    when all their vertices move, a plane when the boundary is still flat, a ruled surface between two
    opposite sides when the other two are straight (or a seam), otherwise a filling surface. The faces are
    sewn back into a solid. A move that would turn a face over, collapse an edge or make the body cut
    through itself is refused.
    """
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SOLID, TopAbs_VERTEX
    from OCP.TopExp import TopExp
    from OCP.gp import gp_Pnt, gp_Vec

    shape = read_shape(request["brep"])
    offset = gp_Vec(*request["offset"])
    solids = unique_shapes(shape, TopAbs_SOLID)
    if len(solids) != 1:
        raise ValueError("Move Edge and Move Vertex work on a single solid.")
    if offset.Magnitude() < 1e-7:
        return shape
    size = shape_size(shape)
    tolerance = max(1e-6, 1e-7 * size)
    edge_index, vertex_index = shape_index(shape, TopAbs_EDGE), shape_index(shape, TopAbs_VERTEX)
    face_index = shape_index(shape, TopAbs_FACE)

    def point(vertex):
        return BRep_Tool.Pnt_s(shape_cast("Vertex")(vertex))

    moved = set()   # 1-based vertex indices
    for number in request.get("edges") or ():
        if not 1 <= number <= edge_index.Extent():
            raise ValueError("A selected edge is no longer on the body.")
        edge = shape_cast("Edge")(edge_index.FindKey(number))
        if BRep_Tool.Degenerated_s(edge):
            continue
        for vertex in unique_shapes(edge, TopAbs_VERTEX):
            moved.add(vertex_index.FindIndex(vertex))
    points = request.get("vertex_points") or []
    reach = 1e-4 * max(1.0, size)
    picked_points = []
    for position, number in enumerate(request.get("vertices") or ()):
        wanted = gp_Pnt(*points[position]) if position < len(points) else None
        found = None
        if wanted is not None:
            # The vertex where it was picked wins: an upstream edit can renumber the vertices.
            nearest = min(range(1, vertex_index.Extent() + 1),
                          key=lambda item: point(vertex_index.FindKey(item)).Distance(wanted))
            if point(vertex_index.FindKey(nearest)).Distance(wanted) <= reach:
                found = nearest
        if found is None and 1 <= number <= vertex_index.Extent():
            found = number   # the body changed shape upstream: keep the vertex by its number
        if found is None:
            raise ValueError("A selected vertex is no longer on the body.")
        moved.add(found)
        spot = point(vertex_index.FindKey(found))
        picked_points.append([spot.X(), spot.Y(), spot.Z()])
    if not moved:
        raise ValueError("Select edges or vertices of the solid to move.")

    vertex_edges = collection_type("shape_adjacency")()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_VERTEX, TopAbs_EDGE, vertex_edges)
    edge_faces = collection_type("shape_adjacency")()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, edge_faces)

    changed_edges = set()
    for number in moved:
        for edge in vertex_edges.FindFromKey(vertex_index.FindKey(number)):
            changed_edges.add(edge_index.FindIndex(edge))
    changed_faces = set()
    for number in changed_edges:
        for face in edge_faces.FindFromKey(edge_index.FindKey(number)):
            changed_faces.add(face_index.FindIndex(face))

    moved_points = [point(vertex_index.FindKey(number)) for number in moved]
    new_edges = {number: _moved_edge(shape_cast("Edge")(edge_index.FindKey(number)), moved_points, offset, tolerance)
                 for number in changed_edges}

    faces = []
    for number in range(1, face_index.Extent() + 1):
        face = shape_cast("Face")(face_index.FindKey(number))
        if number not in changed_faces:
            faces.append(face)
            continue
        vertices = {vertex_index.FindIndex(vertex) for vertex in unique_shapes(face, TopAbs_VERTEX)}
        faces.append(_moved_face(face, vertices <= moved, edge_index, new_edges, offset, tolerance, size))

    # The self-intersection check costs far more than the move itself: a drag skips it, the result runs it.
    result = _sew_moved_faces(faces, size, len(faces), check=not request.get("drag"))
    if metadata is not None:
        metadata["moved_edges"] = _moved_edge_numbers(shape, result, request.get("edges") or (), offset, size)
        metadata["moved_vertices"] = _moved_vertex_numbers(result, moved_points, offset, size)
        if picked_points:
            metadata["vertex_points"] = picked_points
    return result


def _moved_edge(edge, moved_points, offset, tolerance):
    """The edge after the move, as (new edge, kind): kind is 'same', 'translated' or 'rebuilt'."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_Transform
    from OCP.GeomAbs import GeomAbs_Line
    from OCP.gp import gp_Trsf, gp_Vec

    curve = BRepAdaptor_Curve(edge)
    first, last = curve.FirstParameter(), curve.LastParameter()
    start, end = curve.Value(first), curve.Value(last)
    tol = max(tolerance * 10, BRep_Tool.Tolerance_s(edge) * 2)

    def is_moved(spot):
        return any(spot.Distance(item) <= tol for item in moved_points)

    start_moved, end_moved = is_moved(start), is_moved(end)
    if start_moved and end_moved:
        transform = gp_Trsf()
        transform.SetTranslation(offset)
        return shape_cast("Edge")(BRepBuilderAPI_Transform(edge, transform, True).Shape()), "translated"
    shift_start = offset if start_moved else gp_Vec(0, 0, 0)
    shift_end = offset if end_moved else gp_Vec(0, 0, 0)
    new_start, new_end = start.Translated(shift_start), end.Translated(shift_end)
    if new_start.Distance(new_end) < MOVE_MIN_EDGE:
        raise ValueError("The move would collapse an edge to a point. Try a smaller distance.")
    if curve.GetType() == GeomAbs_Line:
        made = BRepBuilderAPI_MakeEdge(new_start, new_end)
    else:
        made = BRepBuilderAPI_MakeEdge(_bent_curve(edge, first, last, shift_start, shift_end))
    if not made.IsDone():
        raise ValueError("Could not rebuild an edge after the move.")
    return made.Edge(), "rebuilt"


def _bent_curve(edge, first, last, shift_start, shift_end):
    """The edge's curve as a B-spline whose poles follow the two end shifts, blended by parameter."""
    from OCP.BRep import BRep_Tool
    from OCP.Geom import Geom_TrimmedCurve
    from OCP.GeomConvert import GeomConvert

    curve = BRep_Tool.Curve_s(edge, 0.0, 1.0)
    spline = GeomConvert.CurveToBSplineCurve_s(Geom_TrimmedCurve(curve, first, last))
    degree = spline.Degree()
    knots = [spline.Knot(i) for i in range(1, spline.NbKnots() + 1)]
    flat = [knot for i, knot in enumerate(knots, 1) for _ in range(spline.Multiplicity(i))]
    low, high = spline.FirstParameter(), spline.LastParameter()
    span = high - low if high > low else 1.0
    for pole in range(1, spline.NbPoles() + 1):
        # Greville abscissa of the pole: where it acts most along the curve.
        greville = sum(flat[pole:pole + degree]) / degree if degree else flat[pole - 1]
        s = min(1.0, max(0.0, (greville - low) / span))
        shift = shift_start.Multiplied(1.0 - s).Added(shift_end.Multiplied(s))
        spline.SetPole(pole, spline.Pole(pole).Translated(shift))
    return spline


def _wire_newell(wire, face, replaced=None):
    """Area vector of a face's wire, walked in face order (its direction is the face's outward side)."""
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.gp import gp_Vec

    samples = []
    explorer = BRepTools_WireExplorer(wire, face)
    while explorer.More():
        edge = explorer.Current()
        reversed_edge = edge.Orientation() == TopAbs_REVERSED
        if replaced is not None:
            edge = replaced(edge)
        points = _edge_samples(edge)
        samples.extend(points[::-1] if reversed_edge else points)
        explorer.Next()
    area = gp_Vec(0, 0, 0)
    for a, b in zip(samples, samples[1:] + samples[:1]):
        area.Add(gp_Vec((a.Y() - b.Y()) * (a.Z() + b.Z()), (a.Z() - b.Z()) * (a.X() + b.X()),
                        (a.X() - b.X()) * (a.Y() + b.Y())))
    return area.Multiplied(0.5)


def _edge_samples(edge, count=8):
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve

    if BRep_Tool.Degenerated_s(edge):
        return []
    curve = BRepAdaptor_Curve(edge)
    first, last = curve.FirstParameter(), curve.LastParameter()
    return [curve.Value(first + (last - first) * i / count) for i in range(count)]


def _face_wires(face):
    from OCP.BRepTools import BRepTools
    from OCP.TopAbs import TopAbs_WIRE
    from OCP.TopExp import TopExp_Explorer

    outer = BRepTools.OuterWire_s(face)
    inner = []
    explorer = TopExp_Explorer(face, TopAbs_WIRE)
    while explorer.More():
        wire = shape_cast("Wire")(explorer.Current())
        if not wire.IsSame(outer):
            inner.append(wire)
        explorer.Next()
    return outer, inner


def _moved_face(face, translate, edge_index, new_edges, offset, tolerance, size):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.gp import gp_Trsf

    if translate:
        transform = gp_Trsf()
        transform.SetTranslation(offset)
        return shape_cast("Face")(BRepBuilderAPI_Transform(face, transform, True).Shape())

    def replaced(edge):
        found = new_edges.get(edge_index.FindIndex(edge))
        if found is None:
            return edge
        made = found[0]
        return shape_cast("Edge")(made.Oriented(edge.Orientation()))

    outer, inner = _face_wires(face)
    before = _wire_newell(outer, face)
    after = _wire_newell(outer, face, replaced)
    for wire in inner:
        before.Add(_wire_newell(wire, face))
        after.Add(_wire_newell(wire, face, replaced))
    area = before.Magnitude()
    if area > 1e-12 and (after.Magnitude() < 1e-3 * area or after.Dot(before) <= 0.05 * area * after.Magnitude()):
        raise ValueError("The move would turn a neighbouring face inside out. Try a smaller distance.")

    def new_wire(wire):
        explorer = BRepTools_WireExplorer(wire, face)
        edges = []
        while explorer.More():
            edges.append(replaced(explorer.Current()))
            explorer.Next()
        return edges

    outer_edges = new_wire(outer)
    inner_edges = [new_wire(wire) for wire in inner]

    planar = _planar_face(outer_edges, inner_edges, after, tolerance)
    if planar is not None:
        return planar
    if inner_edges:
        raise ValueError("A face with holes would have to bend. Move the edges so that it stays flat.")
    ruled = _ruled_face(face, outer_edges, edge_index, tolerance)
    if ruled is not None:
        return ruled
    coons = _coons_face(outer_edges, size)
    if coons is not None:
        return coons
    return _filled_face(face, outer_edges, size)


def _coons_face(outer_edges, size):
    """A Coons patch on the new boundary, cut into four sides at its sharpest corners: it holds the boundary
    curves exactly, so the edges it shares with the neighbouring faces stay tight."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Geom import Geom_TrimmedCurve
    from OCP.GeomConvert import GeomConvert, GeomConvert_CompCurveToBSplineCurve
    from OCP.GeomFill import GeomFill_BSplineCurves, GeomFill_CoonsStyle
    from OCP.ShapeFix import ShapeFix_Face
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.gp import gp_Pnt, gp_Vec

    edges = [edge for edge in outer_edges if not BRep_Tool.Degenerated_s(edge)]
    if not 3 <= len(edges) <= 16:
        return None
    curves = []
    for edge in edges:
        curve = BRep_Tool.Curve_s(edge, 0.0, 1.0)
        adaptor = BRepAdaptor_Curve(edge)
        first, last = adaptor.FirstParameter(), adaptor.LastParameter()
        spline = GeomConvert.CurveToBSplineCurve_s(Geom_TrimmedCurve(curve, first, last))
        if edge.Orientation() == TopAbs_REVERSED:
            spline.Reverse()
        curves.append(spline)

    def tangent(curve, at_end):
        spot, direction = gp_Pnt(), gp_Vec()
        curve.D1(curve.LastParameter() if at_end else curve.FirstParameter(), spot, direction)
        return direction

    turns = []
    for index, curve in enumerate(curves):
        incoming, outgoing = tangent(curve, True), tangent(curves[(index + 1) % len(curves)], False)
        angle = incoming.Angle(outgoing) if incoming.Magnitude() > 1e-12 and outgoing.Magnitude() > 1e-12 else math.pi
        turns.append((angle, index))
    sides_wanted = 4 if len(curves) >= 4 else 3
    corners = sorted(index for _, index in sorted(turns, reverse=True)[:sides_wanted])
    sides = []
    for position, corner in enumerate(corners):
        end = corners[(position + 1) % len(corners)]
        chain = []
        index = (corner + 1) % len(curves)
        while True:
            chain.append(curves[index])
            if index == end:
                break
            index = (index + 1) % len(curves)
        if len(chain) == 1:
            sides.append(chain[0])
            continue
        joined = GeomConvert_CompCurveToBSplineCurve(chain[0])
        for item in chain[1:]:
            if not joined.Add(item, max(1e-6, 1e-7 * size), True):
                return None
        sides.append(joined.BSplineCurve())
    for side in sides:
        if side.Degree() < 3:
            side.IncreaseDegree(3)   # a Coons patch wants at least four poles a side
    try:
        filling = GeomFill_BSplineCurves(*sides, GeomFill_CoonsStyle)
        patch = filling.Surface()
    except Exception:   # noqa: BLE001 - OCCT raises Standard_Failure subclasses
        return None
    wire = _make_wire(outer_edges)
    if wire is None:
        return None
    maker = BRepBuilderAPI_MakeFace(patch, wire, True)
    if not maker.IsDone():
        return None
    fix = ShapeFix_Face(maker.Face())
    fix.Perform()
    made = shape_cast("Face")(fix.Face())
    from OCP.TopAbs import TopAbs_EDGE


    if any(BRep_Tool.Tolerance_s(shape_cast("Edge")(edge)) > max(1e-5, 1e-6 * size)
           for edge in unique_shapes(made, TopAbs_EDGE)):
        return None
    return made


def _make_wire(edges):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeWire

    maker = BRepBuilderAPI_MakeWire()
    for edge in edges:
        maker.Add(edge)
        if not maker.IsDone():
            return None
    return maker.Wire()


def _planar_face(outer_edges, inner_edges, normal, tolerance):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepLib import BRepLib_FindSurface
    from OCP.GeomAbs import GeomAbs_Plane
    from OCP.ShapeFix import ShapeFix_Face
    from OCP.gp import gp_Dir, gp_Pln, gp_Vec

    if normal.Magnitude() < 1e-12:
        return None
    samples = [point for edge in outer_edges for point in _edge_samples(edge, 12)]
    samples += [point for edges in inner_edges for edge in edges for point in _edge_samples(edge, 12)]
    if len(samples) < 3:
        return None
    center = gp_Vec(0, 0, 0)
    for spot in samples:
        center.Add(gp_Vec(spot.XYZ()))
    center.Divide(len(samples))
    direction = gp_Dir(normal)
    origin = center.XYZ()
    flat = max(tolerance * 10, 1e-6)
    if any(abs(gp_Vec(spot.XYZ().Subtracted(origin)).Dot(gp_Vec(direction))) > flat for spot in samples):
        # The Newell normal is exact for a polygon only: fit the plane through the boundary as well.
        wire = _make_wire(outer_edges)
        if wire is None:
            return None
        finder = BRepLib_FindSurface(wire, flat, True)
        if not finder.Found():
            return None
        plane = finder.Surface()
        from OCP.GeomAdaptor import GeomAdaptor_Surface

        adaptor = GeomAdaptor_Surface(plane)
        if adaptor.GetType() != GeomAbs_Plane:
            return None
        found = adaptor.Plane().Axis().Direction()
        direction = found if found.Dot(direction) > 0 else found.Reversed()
        origin = adaptor.Plane().Location().XYZ()
        if any(abs(gp_Vec(spot.XYZ().Subtracted(origin)).Dot(gp_Vec(direction))) > flat for spot in samples):
            return None
    from OCP.gp import gp_Pnt

    outer = _make_wire(outer_edges)
    if outer is None:
        return None
    maker = BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(origin), direction), outer, True)
    if not maker.IsDone():
        return None
    for edges in inner_edges:
        wire = _make_wire(edges)
        if wire is None:
            return None
        maker.Add(wire)
    fix = ShapeFix_Face(maker.Face())
    fix.Perform()
    return shape_cast("Face")(fix.Face())


def _ruled_face(face, outer_edges, edge_index, tolerance):
    """A ruled surface between two opposite sides when the other two are straight lines or a seam."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepFill import BRepFill
    from OCP.GeomAbs import GeomAbs_Line

    edges = [edge for edge in outer_edges if not BRep_Tool.Degenerated_s(edge)]

    def straight(edge):
        return BRepAdaptor_Curve(edge).GetType() == GeomAbs_Line

    seams = [edge for edge in edges if BRep_Tool.IsClosed_s(edge, face)]
    if seams and len(edges) == 4:
        # A closed band (cylinder side): two rails and the seam walked both ways.
        rails = [edge for edge in edges if not any(edge.IsSame(seam) for seam in seams)]
        pairs = [rails] if len(rails) == 2 else []
    elif len(edges) == 4:
        pairs = [(edges[0], edges[2])] if straight(edges[1]) and straight(edges[3]) else []
        if straight(edges[0]) and straight(edges[2]):
            pairs.append((edges[1], edges[3]))
    elif len(edges) == 3:
        return None
    else:
        return None
    for first, second in pairs:
        try:
            # Opposite sides run opposite ways around the face: turn one so the rulings do not cross.
            ruled = BRepFill.Face_s(first, shape_cast("Edge")(second.Reversed()))
        except Exception:   # noqa: BLE001 - OCCT raises Standard_Failure subclasses
            continue
        if not ruled.IsNull():
            return ruled
    return None


def _filled_face(face, outer_edges, size):
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeFilling
    from OCP.GeomAbs import GeomAbs_C0

    filling = BRepOffsetAPI_MakeFilling()
    # Start from the face's own surface: the filling then only bends it as far as the new boundary needs.
    filling.LoadInitSurface(face)
    for edge in outer_edges:
        filling.Add(edge, GeomAbs_C0)
    try:
        filling.Build()
    except Exception as error:   # noqa: BLE001
        raise ValueError("Could not rebuild a curved face after the move.") from error
    if not filling.IsDone():
        raise ValueError("Could not rebuild a curved face after the move.")
    return shape_cast("Face")(filling.Shape())


def _sew_moved_faces(faces, size, count, *, check=True):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
    from OCP.BRepLib import BRepLib
    from OCP.ShapeFix import ShapeFix_Solid
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL

    sewing = BRepBuilderAPI_Sewing(max(1e-6, 1e-6 * size))
    for face in faces:
        sewing.Add(face)
    sewing.Perform()
    sewn = sewing.SewedShape()
    if sewn.IsNull() or sewn.ShapeType() != TopAbs_SHELL or sewing.NbFreeEdges() or sewing.NbMultipleEdges():
        raise ValueError("The moved faces did not close up into a solid.")
    shell = shape_cast("Shell")(sewn)
    shell.Closed(True)
    solid = BRepBuilderAPI_MakeSolid(shell).Solid()
    if not BRepLib.OrientClosedSolid_s(solid):
        raise ValueError("The moved faces did not close up into a solid.")
    if len(unique_shapes(solid, TopAbs_FACE)) != count:
        raise ValueError("The move merged or split faces. Try a smaller distance.")
    if not is_valid(solid):
        fix = ShapeFix_Solid(solid)
        fix.Perform()
        solid = fix.Solid()
        if not is_valid(solid):
            raise ValueError("The move gives invalid geometry. Try a smaller distance.")
    if check and count <= MOVE_SELF_CHECK_FACES and _self_intersects(solid):
        raise ValueError("The move would make the body cut through itself. Try a smaller distance.")
    return solid


MOVE_SELF_CHECK_FACES = 400


def _self_intersects(solid):
    from OCP.BOPAlgo import BOPAlgo_CheckerSI

    arguments = collection_type("shape_list")()
    arguments.Append(solid)
    checker = BOPAlgo_CheckerSI()
    checker.SetArguments(arguments)
    checker.SetNonDestructive(True)
    checker.Perform()
    return checker.HasErrors()


def _moved_edge_numbers(before, after, picked, offset, size):
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.TopAbs import TopAbs_EDGE

    if not picked:
        return []
    old_edges = unique_shapes(before, TopAbs_EDGE)
    new_edges = unique_shapes(after, TopAbs_EDGE)

    def middle(edge):
        curve = BRepAdaptor_Curve(shape_cast("Edge")(edge))
        return curve.Value((curve.FirstParameter() + curve.LastParameter()) / 2)

    middles = [middle(edge) for edge in new_edges]
    found = []
    for number in picked:
        target = middle(old_edges[number - 1]).Translated(offset)
        best = min(range(len(middles)), key=lambda i: middles[i].Distance(target))
        if middles[best].Distance(target) <= 1e-5 * max(1.0, size):
            found.append(best + 1)
    return found


def _moved_vertex_numbers(after, moved_points, offset, size):
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_VERTEX

    points = [BRep_Tool.Pnt_s(shape_cast("Vertex")(vertex)) for vertex in unique_shapes(after, TopAbs_VERTEX)]
    found = []
    for spot in moved_points:
        target = spot.Translated(offset)
        best = min(range(len(points)), key=lambda i: points[i].Distance(target))
        if points[best].Distance(target) <= 1e-5 * max(1.0, size):
            found.append(best + 1)
    return sorted(found)


def run(request):
    import OCP
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer

    global _custom_density, _draft_mesh
    action = request["action"]
    _custom_density = bool(request.get("preview_custom"))
    _draft_mesh = bool(request.get("draft_mesh"))
    parallel_booleans()
    if action == "CHECK":
        return {"version": getattr(OCP, "__version__", "ready")}
    if action == "EXPORT":
        return write_step(request)
    if action == "PICK_FACE":
        return closest_face(request)
    if action == "SURFACE_CONTROL_NET":
        return deform_surface(request, control_net=True)
    if action in {"PREVIEW", "MESH_COPY"}:
        shape = read_shape(request["brep"])
        round_radius = request.get("round_radius", 0) if action == "PREVIEW" else 0
        if action == "MESH_COPY" or request.get("adaptive") or round_radius:
            from OCP.BRepTools import BRepTools

            # A saved B-rep can carry a finer triangulation that OCCT would otherwise reuse.
            BRepTools.Clean_s(shape)
        resolution_limit = 0
        if action == "PREVIEW":
            resolution_limit = BLEND_PREVIEW_LIMIT if request.get("adaptive") else 240 if request.get("loft") else 0
        angle = request.get("angular_deflection", 0.25)
        base_deflection = request["deflection"]
        dense = action == "PREVIEW" and bool(request.get("analysis_mesh"))
        if dense:
            # Zebra: the viewport blends normals linearly across each triangle, so the stripes break at
            # triangle edges by the normal error, which falls with the square of the triangle size.
            angle = min(angle, ANALYSIS_ANGLE)
            base_deflection *= ANALYSIS_DEFLECTION
        deflection = round_preview_deflection(base_deflection, angle, round_radius)
        if pipe_extent := request.get("pipe_extent"):
            deflection = pipe_deflection(deflection, pipe_extent, angle)
        # Mesh Copy also returns the exact surface normals: they become the copy's custom normals.
        result = preview(shape, deflection, angle, relative_limit=resolution_limit, shading=action == "PREVIEW",
                         surface_control=not request.get("pipe"), normals=True,
                         curvature=bool(request.get("curvature")) and action == "PREVIEW")
        if dense:
            result["analysis_mesh"] = True
        return result
    if action == "WIRE_PREVIEW":
        wire = make_wire(request["profile"])
        return {**topology_preview(wire, request["deflection"]), "edge_links": tangent_links(wire, ())}
    if action == "BRIDGE_CURVE":
        return bridge_curve(request)
    if action == "BRIDGE_SURFACE_GUESS":
        return bridge_surface_guess(request)
    if action == "TRIM":
        return trim_curve(request)
    if action == "JOIN_CURVES":
        return join_curves(request)
    if action == "REBUILD_CURVE":
        return rebuild_curve(request)
    if action == "CENTER_WIRE":
        return center_wire(request)
    if action == "WIRE_SKETCH":
        return wire_sketch(request)
    if action == "CENTER_BODY":
        return center_body(request)
    if action == "DUPLICATE_CURVES":
        return duplicate_curves(request)
    if action == "SPLIT_CURVE":
        return split_curve(request)
    if action == "TRIM_PICK":
        return trim_curve(request, probe=True)
    if action == "SNAP_POINT":
        return snap_point(request)
    if action == "SNAP_SURFACE":
        return snap_surface(request)
    if action == "LOOP_PREVIEW":
        return loop_preview(request)
    if action == "REMAP_TOPOLOGY":
        return remap_topology(request)
    if action == "MATCH_TOPOLOGY":
        return {"indices": topology_matches(request)}
    if action == "CURVE_CUT" and request["mode"] == "IMPRINT":
        piece = curve_imprint(request)
        solid = bool(unique_shapes(piece, TopAbs_SOLID_kind()))
        return {"pieces": [{"brep": pack_shape(piece), "solid": solid,
                            **preview(piece, request["deflection"], request.get("angular_deflection", 0.25),
                                      relative_limit=240)}]}
    if action == "SPLIT_BODY":
        return {"pieces": [
            {"brep": pack_shape(piece), "solid": bool(unique_shapes(piece, TopAbs_SOLID_kind())),
             **preview(piece, request["deflection"], request.get("angular_deflection", 0.25), relative_limit=240)}
            for piece in split_body(request)
        ]}
    if action == "CURVE_CUT":
        return {"pieces": [
            {"brep": pack_shape(piece), "solid": bool(unique_shapes(piece, TopAbs_SOLID_kind())),
             **preview(piece, request["deflection"], request.get("angular_deflection", 0.25), relative_limit=240)}
            for piece in curve_cut(request)
        ]}

    metadata = {}
    reuse = None
    if action == "PRIMITIVE":
        shape = make_primitive(request)
    elif action == "MIRROR":
        shape = mirror_shape(request, metadata)
    elif action == "BOOLEAN":
        shape, junctions = make_boolean(request, metadata=metadata)
        if request["kind"] == "FUSE":
            metadata["junction_edges"] = junctions
    elif action == "IMPORT":
        shape = read_step(request["path"])
    elif action == "EXTRUDE":
        shape = make_extrusion(request)
    elif action == "OFFSET_CURVE":
        shape = offset_curve(request, metadata)
        if isinstance(shape, dict):
            return shape
    elif action == "PIPE":
        shape = make_pipe(request, metadata)
    elif action == "THICKEN":
        shape = thicken_surface(request, metadata)
    elif action == "SHELL":
        shape = for_each_solid(shell_solid, request, metadata)
    elif action == "REVOLVE":
        shape = revolve_profile(request)
    elif action in {"CHAMFER", "FILLET"}:
        global _source_override
        if _worker_mode and not request.get("brep_only"):
            reuse = meshed_source(request["brep"], request["deflection"], request.get("angular_deflection", 0.25))
        if reuse is not None:
            _source_override = request["brep"], reuse[0]
        try:
            shape, faces = modify_edge(request, metadata)
        finally:
            _source_override = None
        if action == "FILLET":
            metadata["fillet_faces"] = faces
        else:
            metadata["history_faces"] = faces
    elif action == "PUSH_FACE":
        shape = for_each_solid(push_face, request, metadata)
    elif action == "MOVE_TOPOLOGY":
        shape = for_each_solid(move_topology, request, metadata)
    elif action == "REGIONS":
        shape = make_regions(request)
        if shape is None:
            return {"empty": True}
    elif action == "EXTRUDE_FACE":
        shape = extrude_face(request)
    elif action == "SPLIT_FACE":
        shape, metadata["split_plane"] = split_face(request)
    elif action == "REMOVE_FACE":
        shape = dissolve_edges(request) if request.get("dissolve") else remove_face(request)
    elif action == "LOFT":
        shape = loft_surface(request)
    elif action == "PATCH":
        shape = patch_surface(request)
    elif action == "EDIT_SURFACE":
        shape = deform_surface(request)
    elif action == "SEW":
        shape = sew_surfaces(request)
    elif action == "BRIDGE_SURFACE":
        shape = bridge_surface(request)
    elif action in {"CURVE_ARRAY", "SURFACE_ARRAY", "RADIAL_ARRAY", "RECTANGULAR_ARRAY"}:
        shape = make_array(request)
    else:
        raise ValueError(f"Unknown CAD operation: {action}")

    if shape.IsNull() or not TopExp_Explorer(shape, TopAbs_FACE).More():
        raise ValueError("The operation did not produce a surface or solid.")
    solid = TopExp_Explorer(shape, TopAbs_SOLID).More()
    open_body = metadata.pop("open_body", False)   # a Boolean on an open body leaves it open
    if not solid and not open_body and (action in {"PRIMITIVE", "BOOLEAN", "PUSH_FACE", "MOVE_TOPOLOGY"} or (
        action == "EXTRUDE" and request["profile"]["closed"]
    )):
        raise ValueError("The operation did not produce a solid.")
    if not solid and action in {"CHAMFER", "FILLET"} and TopExp_Explorer(read_shape(request["brep"]), TopAbs_SOLID).More():
        raise ValueError("The edge feature did not preserve the solid.")
    checked_cut = action == "BOOLEAN" and request["kind"] == "CUT"
    if not checked_cut and "applied_distance" not in metadata and not is_valid(shape):
        raise ValueError("Open CASCADE reported invalid geometry.")
    if origin := request.get("body_origin"):
        # A step made of placed bodies is computed in the world and kept from its object's own origin.
        shape = body_from_origin(shape, origin)
    blend_preview = action in {"CHAMFER", "FILLET", "REMOVE_FACE", "PATCH"}
    if blend_preview and reuse is None:
        from OCP.BRepTools import BRepTools

        BRepTools.Clean_s(shape)
    encoded = pack_shape(shape) if reuse is None else None
    if request.get("brep_only"):
        metadata.pop("pipe_extent", None)
        return {"brep": encoded, "solid": solid, **metadata}   # a hidden History step: no viewport mesh
    # Sew Surfaces joins Lofts and Patches: it keeps their (Loft-relative) preview density, or the joined sheet
    # meshes some 25x finer and its big faces lose their grid.
    # Push Face rebuilds rounds too: meshed like the Fillet it came from (a pushed ball with its round came out
    # some 20x denser than the same body straight from Fillet).
    resolution_limit = BLEND_PREVIEW_LIMIT if blend_preview or action == "PUSH_FACE" else 240 if action in {
        "LOFT", "REVOLVE", "SPLIT_FACE", "EDIT_SURFACE", "SEW", "BRIDGE_SURFACE",
    } else 0
    deflection, angle = request["deflection"], request.get("angular_deflection", 0.25)
    if extent := metadata.pop("pipe_extent", 0):
        deflection = pipe_deflection(deflection, extent, angle)
    if action == "PRIMITIVE" and request["primitive"] in {"CAPSULE", "SPHERE"}:
        deflection = round_preview_deflection(deflection, angle, request["dimensions"][0])
    if encoded is not None:
        flags = None
    else:
        from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE

        flags = [(item, item.Modified(), item.Checked())
                 for kind in (TopAbs_FACE, TopAbs_EDGE) for item in unique_shapes(shape, kind)]
    mesh = preview(shape, deflection, angle, relative_limit=resolution_limit, surface_control=action != "PIPE",
                   grid_sweeps=action == "PIPE", reuse=None if reuse is None else reuse[1:])
    if encoded is None:
        # Meshed on its source's mesh: written after the preview, with the mesh cleaned off and the shape
        # flags the mesh changed put back, so the B-rep text is the one a fresh build gives (History compares
        # B-reps to skip unchanged steps).
        from OCP.BRepTools import BRepTools

        BRepTools.Clean_s(shape)
        for item, modified, checked in flags:
            item.Modified(modified)
            item.Checked(checked)
        encoded = pack_shape(shape)
    return {"brep": encoded, "solid": solid, **metadata, **mesh}


# Dragging a fillet or chamfer size sends the same source B-rep again and again, and on a body with many
# blended cutouts nearly all of the preview time went into meshing faces the edit does not touch. The warm
# worker keeps the source meshed (grids included); each request works on a copy that carries that mesh, and
# only the faces the edit makes are meshed. A source is meshed on its second request, so a one-off edit
# costs nothing extra.
_worker_mode = False
_source_override = None
_meshed_sources = {}   # (source hash, deflection, angle) -> (meshed shape, deflection used, gridded faces)
_seen_sources = []


def meshed_source(encoded, deflection, angle):
    """(the source read afresh with the cached mesh attached, its preview deflection, gridded faces), or None.

    The mesh is moved onto a fresh read of the B-rep (same text, so the same faces and edges by index), not
    onto a copy: the operation then sees exactly the shape it always sees and writes the same B-rep."""
    import hashlib
    from OCP.BRep import BRep_Builder
    from OCP.BRepTools import BRepTools
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE

    key = hashlib.blake2b(encoded.encode("ascii"), digest_size=16).digest(), deflection, angle, _custom_density
    entry = _meshed_sources.get(key)
    if entry is None:
        if key not in _seen_sources:
            _seen_sources.append(key)
            del _seen_sources[:-8]
            return None
        source = read_shape(encoded)
        BRepTools.Clean_s(source)
        made = []
        try:
            meshed = preview(source, deflection, angle, relative_limit=BLEND_PREVIEW_LIMIT, reuse=(0.0, None, made))
        except ValueError:
            return None
        entry = mesh_snapshot(source, made), meshed["preview_deflection"]
        while len(_meshed_sources) >= 2:
            _meshed_sources.pop(next(iter(_meshed_sources)))
        _meshed_sources[key] = entry
    (faces, gridded), used = entry
    shape = read_shape(encoded)
    face_list = unique_shapes(shape, TopAbs_FACE)
    edge_list = unique_shapes(shape, TopAbs_EDGE)
    builder = BRep_Builder()
    skip = collection_type("shape_map")()
    location = TopLoc_Location_kind()()

    def keeping_flags(item, update):
        # Attaching a mesh marks the shape modified and unchecked, and those flags are written to the B-rep.
        modified, checked = item.Modified(), item.Checked()
        update()
        item.Modified(modified)
        item.Checked(checked)

    for number, triangulation, polygons in faces:
        face = shape_cast("Face")(face_list[number])
        keeping_flags(face, lambda: builder.UpdateFace(face, triangulation))
        for edge_number, polygon in polygons:
            edge = shape_cast("Edge")(edge_list[edge_number])
            keeping_flags(edge, lambda: builder.UpdateEdge(edge, polygon, triangulation, location))
        # Every kept face, not only the grids: relax_faces leaves the source's planes as they were meshed.
        skip.Add(face)
    return shape, used, skip


def TopLoc_Location_kind():
    from OCP.TopLoc import TopLoc_Location

    return TopLoc_Location


def mesh_snapshot(shape, gridded_faces):
    """Each meshed face as (face index, triangulation, [(edge index, polygon on it)]), 0-based indices, and
    the indices of the grid faces. Faces with a seam or a placed mesh are left out: BRepMesh redoes them."""
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopLoc import TopLoc_Location

    face_index, edge_index = shape_index(shape, TopAbs_FACE), shape_index(shape, TopAbs_EDGE)
    faces = []
    for face in shape_faces(shape):
        location = TopLoc_Location()
        triangulation = BRep_Tool.Triangulation_s(face, location)
        if triangulation is None or not location.IsIdentity():
            continue
        polygons = []
        for item in unique_shapes(face, TopAbs_EDGE):
            edge = shape_cast("Edge")(item)
            if BRep_Tool.IsClosed_s(edge, face):
                polygons = None
                break
            polygon = BRep_Tool.PolygonOnTriangulation_s(edge, triangulation, location)
            if polygon is None:
                if BRep_Tool.Degenerated_s(edge):
                    continue
                polygons = None
                break
            polygons.append((edge_index.FindIndex(edge) - 1, polygon))
        if polygons is not None:
            faces.append((face_index.FindIndex(face) - 1, triangulation, polygons))
    kept = {number for number, _, _ in faces}
    gridded = {face_index.FindIndex(face) - 1 for face in gridded_faces} & kept
    return faces, gridded


class ResultCache:
    """Responses of the warm worker by request text, newest last, up to a memory budget.

    History rebuilds, a drag that returns to an earlier size, a dialog confirming the size its preview
    already computed, undo then redo of the same edit: the same request comes again and is answered at once.
    """

    LIMIT = 384 * 1024 * 1024  # characters of response text kept
    SKIP = {"CHECK", "EXPORT", "IMPORT"}  # file actions, or nothing to save

    def __init__(self):
        from collections import OrderedDict

        self.entries, self.size = OrderedDict(), 0

    @staticmethod
    def key(data):
        import hashlib

        return hashlib.blake2b(data.encode("utf-8"), digest_size=20).digest()

    def get(self, key):
        text = self.entries.get(key)
        if text is not None:
            self.entries.move_to_end(key)
        return text

    def put(self, key, text):
        if len(text) > self.LIMIT // 4:
            return
        self.entries[key] = text
        self.size += len(text)
        while self.size > self.LIMIT:
            _, dropped = self.entries.popitem(last=False)
            self.size -= len(dropped)


def error_message(error):
    """Readable text for a failed request. An Open CASCADE exception carries only its source
    (e.g. "TopOpeBRepDS_DataStructure::Point"), which means nothing to the user."""
    text = str(error) or type(error).__name__
    if occt_error(error):
        return f"Open CASCADE could not build this shape ({type(error).__name__}: {text}). Try other sizes or input."
    return text


def execute_request(source, destination, reusable=False, cache=None):
    text = key = None
    try:
        for attempt in range(100):
            try:
                data = source.read_text(encoding="utf-8")
                if reusable:
                    source.unlink()
                break
            except PermissionError:
                # Windows briefly locks the file while Blender moves the next request into place.
                if attempt == 99:
                    raise
                time.sleep(0.01)
        if cache is not None:
            key = cache.key(data)
            text = cache.get(key)
        if text is None:
            request = json.loads(data)
            text = json.dumps(run(request))
            if key is not None and request.get("action") not in cache.SKIP:
                cache.put(key, text)
    except ModuleNotFoundError as error:
        text = json.dumps({"error": f"CAD engine dependency missing: {error.name}."})
    except Exception as error:
        text = json.dumps({"error": error_message(error)})
    staged = destination.with_suffix(".tmp")
    staged.write_text(text, encoding="utf-8")
    staged.replace(destination)


def exit_with_parent():
    """End this process as soon as its parent ends (Windows only). False when it cannot watch the parent."""
    if os.name != "nt":
        return False
    import ctypes

    kernel = ctypes.windll.kernel32
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
    handle = kernel.OpenProcess(0x00100000, False, os.getppid())   # SYNCHRONIZE
    if not handle:
        return False

    def watch():
        kernel.WaitForSingleObject(handle, 0xFFFFFFFF)
        os._exit(0)

    Thread(target=watch, daemon=True).start()
    return True


def main():
    if sys.argv[1:] != ["--worker"]:
        execute_request(*map(Path, sys.argv[1:]))
        return

    # Wait on the parent's process handle, not on a read from stdin: on Windows a pending read on the stdin pipe
    # blocks every process this one starts (the zone helpers) inside their start-up, until that read returns.
    if not exit_with_parent():
        def watch_stdin():
            sys.stdin.buffer.read(1)
            os._exit(0)

        Thread(target=watch_stdin, daemon=True).start()
    import OCP  # Load the native CAD modules before the first request.

    parallel_booleans()
    global _worker_mode
    _worker_mode = True
    cache = ResultCache()
    Path("ready").touch()  # the parallel pool sends work only to processes that loaded OCP
    source, destination = Path("request.json"), Path("response.json")
    while True:
        if source.is_file():
            execute_request(source, destination, reusable=True, cache=cache)
        else:
            time.sleep(0.008)


if __name__ == "__main__":
    main()
