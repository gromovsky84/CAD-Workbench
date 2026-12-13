"""Fast geometry tests that call engine.py directly (no Blender).

Usage: vendor/runtime/python.exe tests/test_engine.py
Exit code 0 when every case passes.
"""
import math
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "cad_workbench"))
import engine  # noqa: E402

RES = {"deflection": 0.05, "angular_deflection": 0.25}
results = []


TIME_BUDGET = 5.0   # seconds per engine call, mesh included


def call(request):
    """Every case also checks the preview budget, so a new feature cannot ship an over-dense preview."""
    started = time.perf_counter()
    result = engine.run({**RES, **request})
    seconds = time.perf_counter() - started
    triangles = len(result.get("triangles", ()))
    assert triangles <= engine.triangle_budget(RES["angular_deflection"]), f"{request['action']}: {triangles} preview triangles"
    assert seconds <= TIME_BUDGET, f"{request['action']}: {seconds:.1f} s"
    return result


# Words after the script name pick cases whose name contains any of them (case-insensitive): the quick check
# after a change, e.g. `test_engine.py spiral pipe`.
FILTER = [word.lower() for word in sys.argv[1:]]


def case(name):
    def wrap(fn):
        if FILTER and not any(word in name.lower() for word in FILTER):
            return fn
        try:
            info = fn()
            results.append(("PASS", name, info or ""))
        except Exception as error:
            results.append(("FAIL", name, f"{type(error).__name__}: {error}"))
            traceback.print_exc()
        return fn
    return wrap


def box(l=12, w=10, h=5):
    return call({"action": "PRIMITIVE", "primitive": "BOX", "dimensions": [l, w, h],
                 "start_mm": 0.0, "centered": False})


def summary(result):
    assert result.get("brep"), "no B-rep returned"
    assert result.get("triangles"), "no preview triangles"
    return f"solid={result['solid']} tris={len(result['triangles'])}"



def wavy_section(x, z, bend, lift=0):
    """An open smooth curve of three Bezier segments; `lift` raises its middle into an arch."""
    pts = [(x, -40, z), (x + bend, 0, z + lift), (x - 5, 40, z), (x + 10, 55, z)]
    # Smooth (Catmull-Rom) handles, like a Fit Points spline.
    tangents = [[(pts[min(k + 1, 3)][i] - pts[max(k - 1, 0)][i]) / (6 if 0 < k < 3 else 3) for i in range(3)]
                for k in range(4)]
    segments = [[list(pts[k]), [pts[k][i] + tangents[k][i] for i in range(3)],
                 [pts[k + 1][i] - tangents[k + 1][i] for i in range(3)], list(pts[k + 1])] for k in range(3)]
    return {"profile": {"kind": "BEZIER", "closed": False, "segments": segments},
            "matrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]}


@case("Loft continues from a whole multi-edge sheet side with G1, at large size")
def loft_sheet_side_g1():
    scale = 10   # metre-sized sheet
    IDENTITY = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
    def scaled(item):
        item["profile"]["segments"] = [[[v * scale for v in p] for p in seg] for seg in item["profile"]["segments"]]
        return item
    sheet = call({"action": "LOFT", "sections": [scaled(wavy_section(x, z, b)) for x, z, b in
                                                 ((-60, 0, 20), (0, 10, 35), (60, 0, 10))]})
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp

    def edge_faces(brep, index):
        shape = engine.read_shape(brep)
        edge = engine.shape_index(shape, TopAbs_EDGE).FindKey(index)
        return engine.edge_adjacency(shape).FindFromKey(edge).Extent()

    def side_edges(brep, x):
        edges = engine.shape_index(engine.read_shape(brep), TopAbs_EDGE)
        found = []
        for i in range(1, edges.Extent() + 1):
            edge = engine.shape_cast("Edge")(edges.FindKey(i))
            a, b = BRep_Tool.Pnt_s(TopExp.FirstVertex_s(edge)), BRep_Tool.Pnt_s(TopExp.LastVertex_s(edge))
            if min(a.X(), b.X()) > x - 350 and a.Distance(b) > 1 and edge_faces(brep, i) == 1:
                found.append(i)
        return found

    # Lofting on from the first sheet's side splits the new sheet into a face per section segment.
    first = side_edges(sheet["brep"], 600)
    edge_item = {"brep": sheet["brep"], "matrix": IDENTITY, "edge": first[0]}
    sheet = call({"action": "LOFT", "sections": [edge_item, scaled(wavy_section(120, 10, 15)),
                                                 scaled(wavy_section(180, 0, 25))]})
    side = side_edges(sheet["brep"], 1800)
    assert len(side) >= 2, f"the sheet side should have several edges, got {side}"
    item = {"brep": sheet["brep"], "matrix": IDENTITY, "edge": side[len(side) // 2], "chain": True}
    result = call({"action": "LOFT", "sections": [item, scaled(wavy_section(240, 10, 10)), scaled(wavy_section(300, 0, 20))],
                   "continuity": ["G1", "G0"]})
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    joined = engine.read_shape(result["brep"])
    edges = engine.shape_index(engine.read_shape(sheet["brep"]), TopAbs_EDGE)
    for index in side:   # every piece of the side lies on the new Loft
        piece = edges.FindKey(index)
        assert BRepExtrema_DistShapeShape(TopExp.FirstVertex_s(engine.shape_cast("Edge")(piece)), joined).Value() < 0.01,             f"the new Loft misses side edge {index}"
    return summary(result)



@case("Loft from the joined sides of a Loft and the Loft built on from it to a curve beside them, at large size")
def loft_joined_sides():
    k = 20   # metre-sized sheets
    identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp

    def line(a, b):
        return {"profile": {"kind": "POLY", "closed": False, "segments": [[[v * k for v in a], [v * k for v in b]]]},
                "matrix": identity}

    def edge_between(brep, a, b):
        edges = engine.shape_index(engine.read_shape(brep), TopAbs_EDGE)
        for i in range(1, edges.Extent() + 1):
            edge = engine.shape_cast("Edge")(edges.FindKey(i))
            ends = {tuple(round(v / k, 3) for v in BRep_Tool.Pnt_s(vertex).Coord())
                    for vertex in (TopExp.FirstVertex_s(edge), TopExp.LastVertex_s(edge))}
            if ends == {a, b}:
                return i
        raise AssertionError(f"no edge from {a} to {b}")

    first = call({"action": "LOFT", "sections": [line((0, 0, 0), (100, 0, 0)), line((0, 100, 0), (100, 100, 0))]})
    top = edge_between(first["brep"], (0, 100, 0), (100, 100, 0))
    second = call({"action": "LOFT", "sections": [{"brep": first["brep"], "matrix": identity, "edge": top},
                                                  line((0, 150, -30), (100, 150, -30))]})
    side_a = edge_between(first["brep"], (100, 0, 0), (100, 100, 0))
    side_b = edge_between(second["brep"], (100, 100, 0), (100, 150, -30))
    result = call({"action": "LOFT", "sections": [
        {"brep": second["brep"], "matrix": identity, "edge": side_b, "chain": True},
        line((200, 0, 0), (200, 150, -30)),
        {"brep": first["brep"], "matrix": identity, "edge": side_a, "chain": True},
    ]})
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(engine.read_shape(result["brep"]), props)
    expected = 100 * (100 + math.hypot(50, 30)) * k * k
    assert abs(props.Mass() - expected) < expected * 0.05, f"area {props.Mass():.0f}, expected about {expected:.0f}"
    return summary(result)


def joined_sheets(k, second_continuity):
    """A flat sheet, a sheet lofted on from its far edge down to a line (with the given continuity at that edge),
    and the side items of both sheets at x = 100 k, which continue each other."""
    identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp

    def line(a, b):
        return {"profile": {"kind": "POLY", "closed": False, "segments": [[[v * k for v in a], [v * k for v in b]]]},
                "matrix": identity}

    def edge_between(brep, a, b):
        edges = engine.shape_index(engine.read_shape(brep), TopAbs_EDGE)
        for i in range(1, edges.Extent() + 1):
            edge = engine.shape_cast("Edge")(edges.FindKey(i))
            ends = {tuple(round(v / k, 3) for v in BRep_Tool.Pnt_s(vertex).Coord())
                    for vertex in (TopExp.FirstVertex_s(edge), TopExp.LastVertex_s(edge))}
            if ends == {a, b}:
                return i
        raise AssertionError(f"no edge from {a} to {b}")

    first = call({"action": "LOFT", "sections": [line((0, 0, 0), (100, 0, 0)), line((0, 100, 0), (100, 100, 0))]})
    top = edge_between(first["brep"], (0, 100, 0), (100, 100, 0))
    second = call({"action": "LOFT", "continuity": [second_continuity, "G0"],
                   "sections": [{"brep": first["brep"], "matrix": identity, "edge": top},
                                line((0, 150, -30), (100, 150, -30))]})
    side_a = {"brep": first["brep"], "matrix": identity, "edge": edge_between(first["brep"], (100, 0, 0), (100, 100, 0)),
              "chain": True}
    side_b = {"brep": second["brep"], "matrix": identity,
              "edge": edge_between(second["brep"], (100, 100, 0), (100, 150, -30)), "chain": True}
    return side_a, side_b, line


@case("G1 and G2 Loft from the joined sides of a Loft and the Loft built on from it with G1, at large size")
def loft_joined_sides_tangent():
    k = 20
    side_a, side_b, line = joined_sheets(k, "G1")
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_FACE
    out = []
    for mode in ("G1", "G2"):
        try:
            result = call({"action": "LOFT", "continuity": [mode, "G0"],
                           "sections": [side_b, line((200, 0, 30), (200, 150, 0)), side_a]})
        except Exception as error:
            if mode == "G2" and "G2" in str(error):
                out.append(f"G2 refused: {error}")
                continue
            raise
        shape = engine.read_shape(result["brep"])
        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(shape, props)
        # One sheet across both sides: about 100 k wide and as long as the joined side.
        assert props.Mass() > 100 * 150 * k * k * 0.9, f"{mode}: area {props.Mass():.0f} is too small"
        out.append(f"{mode}: {summary(result)}")
    return "; ".join(out)


@case("G1 Loft from joined sides that meet at a crease is refused with a clear message")
def loft_joined_sides_crease():
    side_a, side_b, line = joined_sheets(20, "G0")
    try:
        engine.run({"action": "LOFT", "continuity": ["G1", "G0"],
                    "sections": [side_b, line((200, 0, 30), (200, 150, 0)), side_a]})
    except ValueError as error:
        assert "joined sides" in str(error), str(error)
        return str(error)
    raise AssertionError("a G1 Loft across a crease was built")


@case("Loft through a curve network between edges of two bodies (sections + guides), at large size")
def loft_network_between_bodies():
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp

    k = 10.0   # large size
    identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]

    def vertical_edge(brep, x, y):
        edges = engine.shape_index(engine.read_shape(brep), TopAbs_EDGE)
        for i in range(1, edges.Extent() + 1):
            e = engine.shape_cast("Edge")(edges.FindKey(i))
            a, b = BRep_Tool.Pnt_s(TopExp.FirstVertex_s(e)), BRep_Tool.Pnt_s(TopExp.LastVertex_s(e))
            if max(abs(a.X() - x), abs(b.X() - x), abs(a.Y() - y), abs(b.Y() - y)) < 1e-6:
                return i

    def through(*points):
        n = len(points)

        def tangent(i):
            a, b = points[max(i - 1, 0)], points[min(i + 1, n - 1)]
            return [(q - p) / (2 if 0 < i < n - 1 else 1) / 3 for p, q in zip(a, b)]
        segments = [[list(points[i]), [p + t for p, t in zip(points[i], tangent(i))],
                     [p - t for p, t in zip(points[i + 1], tangent(i + 1))], list(points[i + 1])] for i in range(n - 1)]
        return {"profile": {"kind": "BEZIER", "closed": False, "segments": segments}, "matrix": identity}

    big, small = box(40 * k, 40 * k, 40 * k), box(20 * k, 20 * k, 20 * k)
    moved = [[1, 0, 0, 80 * k], [0, 1, 0, 0], [0, 0, 1, 0]]
    middle = {"profile": {"kind": "BEZIER", "closed": False, "segments": [
        [[60 * k, 30 * k, 40 * k], [55 * k, 30 * k, 25 * k], [65 * k, 30 * k, 15 * k], [60 * k, 30 * k, 0]]]},
        "matrix": identity}
    sections = [{"brep": big["brep"], "matrix": identity, "edge": vertical_edge(big["brep"], 40 * k, 40 * k)}, middle,
                {"brep": small["brep"], "matrix": moved, "edge": vertical_edge(small["brep"], 0, 20 * k)}]
    guides = [through((40 * k, 40 * k, 40 * k), (60 * k, 30 * k, 40 * k), (80 * k, 20 * k, 20 * k)),
              through((40 * k, 40 * k, 0), (60 * k, 30 * k, 0), (80 * k, 20 * k, 0)),
              through((40 * k, 40 * k, 20 * k), (60 * k, 30 * k, 20 * k), (80 * k, 20 * k, 10 * k))]
    result = call({"action": "LOFT", "sections": sections, "guides": guides, "continuity": ["G0", "G0"]})
    return summary(result)


@case("G1 Loft from a three-face sheet side to a spline, from a user's scene: no ripple bands at the face joints")
def loft_joint_ripple():
    from OCP.BRep import BRep_Tool
    from OCP.GeomLProp import GeomLProp_SLProps

    import json

    request = json.loads((ROOT / "tests" / "data" / "loft_joint_ripple.json").read_text())
    result = call(request)
    surface = BRep_Tool.Surface_s(next(iter(engine.shape_faces(engine.read_shape(result["brep"])))))
    u0, u1, v0, v1 = surface.Bounds()
    worst = 0.0
    for v in (0.25, 0.5, 0.75):
        for k in range(401):
            props = GeomLProp_SLProps(surface, u0 + (u1 - u0) * k / 400, v0 + (v1 - v0) * v, 2, 1e-9)
            if props.IsCurvatureDefined():
                worst = max(worst, abs(props.MaxCurvature()))
    # Two samples 0.1 % of the length apart at each joint made bands of curvature 0.03-0.09 /mm (radius ~10 mm
    # on a 20 m surface); the side faces turning at different rates across their seams left dents of 2e-3 /mm.
    # Smoothed, the surface stays below 1e-3.
    assert worst < 1e-3, f"curvature spike {worst:.2e} /mm"
    return f"{summary(result)} max curvature {worst:.1e}"


@case("G1 Loft from a three-face side walked backwards, from a user's scene: no crease at the seams, Seam Smoothing 0")
def loft_seam_crease():
    import json
    from OCP.BRep import BRep_Tool
    from OCP.GeomLProp import GeomLProp_SLProps

    request = json.loads((ROOT / "tests" / "data" / "loft_seam_crease.json").read_text())
    out = []
    for smoothing in (None, 0.0):
        if smoothing is not None:
            request["seam_smoothing"] = smoothing
        result = call(request)
        surface = BRep_Tool.Surface_s(next(iter(engine.shape_faces(engine.read_shape(result["brep"])))))
        u0, u1, v0, v1 = surface.Bounds()
        worst = 0.0
        for v in (0.3, 0.5, 0.7):
            for k in range(401):
                props = GeomLProp_SLProps(surface, u0 + (u1 - u0) * k / 400, v0 + (v1 - v0) * v, 2, 1e-9)
                if props.IsCurvatureDefined():
                    worst = max(worst, abs(props.MaxCurvature()), abs(props.MinCurvature()))
        # The side's joints were placed as if it ran forwards (0.47 instead of 0.53) and OCCT sized the end
        # tangents unevenly there: a crease of 4e-3 /mm across the middle. Smooth, it stays near 1e-3.
        assert worst < 1.5e-3, f"curvature spike {worst:.2e} /mm (smoothing {smoothing})"
        out.append(f"{smoothing}: {summary(result)} max curvature {worst:.1e}")
    return "; ".join(out)


@case("Loft G1 from a sheet side to very different sections (plate fails, interpolated surface)")
def loft_sheet_side_g1_hard():
    import math
    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GeomLProp import GeomLProp_SLProps
    from OCP.ShapeAnalysis import ShapeAnalysis_Surface
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp
    from OCP.gp import gp_Vec

    identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
    sheet = call({"action": "LOFT", "sections": [wavy_section(x, z, b) for x, z, b in
                                                 ((-60, 0, 20), (0, 10, 35), (60, 0, 10))]})
    shape = engine.read_shape(sheet["brep"])
    edges = engine.shape_index(shape, TopAbs_EDGE)
    adjacency = engine.edge_adjacency(shape)
    side = [i for i in range(1, edges.Extent() + 1)
            if adjacency.FindFromKey(edges.FindKey(i)).Extent() == 1
            and min(BRep_Tool.Pnt_s(TopExp.FirstVertex_s(engine.shape_cast("Edge")(edges.FindKey(i)))).X(),
                    BRep_Tool.Pnt_s(TopExp.LastVertex_s(engine.shape_cast("Edge")(edges.FindKey(i)))).X()) > 55]
    item = {"brep": sheet["brep"], "matrix": identity, "edge": side[0], "chain": True}
    sections = [item, wavy_section(120, 40, -40, lift=30), wavy_section(210, -20, 60)]
    result = call({"action": "LOFT", "sections": sections, "continuity": ["G1", "G0"]})
    joined = list(engine.shape_faces(engine.read_shape(result["brep"])))
    faces = list(engine.shape_faces(shape))

    def normal(candidates, point):
        vertex = BRepBuilderAPI_MakeVertex(point).Vertex()
        face = min(candidates, key=lambda f: BRepExtrema_DistShapeShape(vertex, f).Value())
        surface = BRep_Tool.Surface_s(face)
        uv = ShapeAnalysis_Surface(surface).ValueOfUV(point, 1e-7)
        return gp_Vec(GeomLProp_SLProps(surface, uv.X(), uv.Y(), 1, 1e-9).Normal())

    worst = 0.0
    for index in side:
        curve = BRepAdaptor_Curve(engine.shape_cast("Edge")(edges.FindKey(index)))
        for k in range(1, 6):
            point = curve.Value(curve.FirstParameter() + (curve.LastParameter() - curve.FirstParameter()) * k / 6)
            angle = math.degrees(normal(faces, point).Angle(normal(joined, point)))
            worst = max(worst, min(angle, 180 - angle))
    assert worst < 1.0, f"the seam is not tangent: {worst:.2f} degrees"
    try:
        call({"action": "LOFT", "sections": sections, "continuity": ["G2", "G0"]})
    except Exception as error:
        assert "Use G1" in str(error) or "G2" in str(error), error
    return summary(result) + f" seam {worst:.2f} deg"


IDENTITY = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]


def arch(x, z, lift, k=1):
    """One Bezier segment across y = -40..40 at x, bulging `lift` in z: a sheet side that is a single edge."""
    points = [(x, -40, z), (x + lift / 3, -15, z + lift), (x - lift / 3, 15, z + lift), (x, 40, z)]
    return {"profile": {"kind": "BEZIER", "closed": False, "segments": [[[v * k for v in p] for p in points]]},
            "matrix": IDENTITY}


def line_profile(a, b):
    third = [(q - p) / 3 for p, q in zip(a, b)]
    return {"profile": {"kind": "BEZIER", "closed": False, "segments": [
        [list(a), [p + t for p, t in zip(a, third)], [q - t for q, t in zip(b, third)], list(b)]]},
        "matrix": IDENTITY}


def sheet_side(brep, x_min):
    """Open (one-face) edges of a sheet that lie beyond x_min: the sheet's side there."""
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp

    shape = engine.read_shape(brep)
    edges = engine.shape_index(shape, TopAbs_EDGE)
    adjacency = engine.edge_adjacency(shape)
    found = []
    for i in range(1, edges.Extent() + 1):
        edge = engine.shape_cast("Edge")(edges.FindKey(i))
        a, b = BRep_Tool.Pnt_s(TopExp.FirstVertex_s(edge)), BRep_Tool.Pnt_s(TopExp.LastVertex_s(edge))
        if adjacency.FindFromKey(edge).Extent() == 1 and min(a.X(), b.X()) > x_min and a.Distance(b) > 1e-3:
            found.append(i)
    return found


def tangent_gap(sheet_brep, edge_index, result_brep, depth):
    """Distance from a point `depth` past the middle of a sheet edge, along the sheet's tangent plane, to the new
    surface: it shrinks as the join's tension grows (the surface stays on the tangent plane longer)."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.gp import gp_Pnt, gp_Vec

    shape = engine.read_shape(sheet_brep)
    edge = engine.shape_cast("Edge")(engine.shape_index(shape, TopAbs_EDGE).FindKey(edge_index))
    face = next(f for f in engine.shape_faces(shape) if engine.shape_index(f, TopAbs_EDGE).Contains(edge))
    curve = BRepAdaptor_Curve(edge)
    point, tangent = gp_Pnt(), gp_Vec()
    curve.D1((curve.FirstParameter() + curve.LastParameter()) / 2, point, tangent)
    surface = BRep_Tool.Surface_s(face)
    u, v = GeomAPI_ProjectPointOnSurf(point, surface).LowerDistanceParameters()
    du, dv = gp_Vec(), gp_Vec()
    surface.D1(u, v, gp_Pnt(), du, dv)
    across = du.Crossed(dv).Crossed(tangent).Normalized()
    result = engine.read_shape(result_brep)
    gaps = []
    for sign in (1, -1):
        target = BRepBuilderAPI_MakeVertex(point.Translated(across.Multiplied(sign * depth))).Vertex()
        gaps.append((BRepExtrema_DistShapeShape(target, face).Value(),
                     BRepExtrema_DistShapeShape(target, result).Value()))
    # The side whose point is away from the sheet itself is the new surface's side.
    return max(gaps)[1]


@case("Loft between two body edges with side guides that miss the corners by float noise, at large size")
def loft_guides_near_miss():
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp

    k = 10.0

    def vertical_edge(brep, x, y):
        edges = engine.shape_index(engine.read_shape(brep), TopAbs_EDGE)
        for i in range(1, edges.Extent() + 1):
            e = engine.shape_cast("Edge")(edges.FindKey(i))
            a, b = BRep_Tool.Pnt_s(TopExp.FirstVertex_s(e)), BRep_Tool.Pnt_s(TopExp.LastVertex_s(e))
            if max(abs(a.X() - x), abs(b.X() - x), abs(a.Y() - y), abs(b.Y() - y)) < 1e-6:
                return i

    def bezier(p0, p1, p2, p3, u):
        return [(1 - u) ** 3 * a + 3 * (1 - u) ** 2 * u * b + 3 * (1 - u) * u * u * c + u ** 3 * d
                for a, b, c, d in zip(p0, p1, p2, p3)]

    first, second = box(40 * k, 40 * k, 40 * k), box(40 * k, 40 * k, 40 * k)
    moved = [[1, 0, 0, 100 * k], [0, 1, 0, -30 * k], [0, 0, 1, 0]]
    top = [[40 * k, 40 * k, 40 * k - .02], [70 * k, 45 * k, 45 * k], [90 * k, 20 * k, 45 * k], [100 * k, 10 * k, 40 * k]]
    low = [[40 * k, 40 * k, .03], [65 * k, 35 * k, -5 * k], [95 * k, 15 * k, -5 * k], [100 * k, 10 * k + .01, 0]]
    a, b = bezier(*top, .5), bezier(*low, .5)
    a[1] += .02   # the middle curve was snapped to the guides' drawn polyline, a few microns off
    middle = {"profile": {"kind": "BEZIER", "closed": False, "segments": [
        [a, [a[0] - 15 * k, a[1], a[2] - 10 * k], [b[0] - 15 * k, b[1], b[2] + 10 * k], b]]}, "matrix": IDENTITY}
    sections = [{"brep": first["brep"], "matrix": IDENTITY, "edge": vertical_edge(first["brep"], 40 * k, 40 * k)}, middle,
                {"brep": second["brep"], "matrix": moved, "edge": vertical_edge(second["brep"], 0, 40 * k)}]
    guides = [{"profile": {"kind": "BEZIER", "closed": False, "segments": [g]}, "matrix": IDENTITY} for g in (top, low)]
    return summary(call({"action": "LOFT", "sections": sections, "guides": guides, "continuity": ["G0", "G0"]}))


@case("Loft G1 between open boxes with side guides: flat guides with tension build, rising guides explain why not")
def loft_g1_guides():
    from OCP.BRep import BRep_Tool
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp

    k = 10.0

    def open_box(x):
        brep = box(40 * k, 40 * k, 40 * k)["brep"]
        for index, face in enumerate(engine.shape_faces(engine.read_shape(brep)), 1):
            props = GProp_GProps()
            BRepGProp.SurfaceProperties_s(face, props)
            if abs(props.CentreOfMass().X() - x) < 1e-6:
                return call({"action": "REMOVE_FACE", "brep": brep, "face": index})["brep"]

    def top_edge(brep, x):
        edges = engine.shape_index(engine.read_shape(brep), TopAbs_EDGE)
        for i in range(1, edges.Extent() + 1):
            e = engine.shape_cast("Edge")(edges.FindKey(i))
            a, b = BRep_Tool.Pnt_s(TopExp.FirstVertex_s(e)), BRep_Tool.Pnt_s(TopExp.LastVertex_s(e))
            if max(abs(a.X() - x), abs(b.X() - x), abs(a.Z() - 40 * k), abs(b.Z() - 40 * k)) < 1e-6:
                return i

    def curve(*points):
        return {"profile": {"kind": "BEZIER", "closed": False, "segments": [[list(p) for p in points]]},
                "matrix": IDENTITY}

    def bezier(points, u):
        return [(1 - u) ** 3 * a + 3 * (1 - u) ** 2 * u * b + 3 * (1 - u) * u * u * c + u ** 3 * d
                for a, b, c, d in zip(*points)]

    first, second = open_box(40 * k), open_box(0)
    moved = [[1, 0, 0, 100 * k], [0, 1, 0, -10 * k], [0, 0, 1, 0]]
    outcome = []
    for rise in (0, 30 * k):
        g0 = [(40 * k, 0, 40 * k), (55 * k, -5 * k, 40 * k + rise), (85 * k, -10 * k, 40 * k + rise), (100 * k, -10 * k, 40 * k)]
        g1 = [(40 * k, 40 * k, 40 * k), (55 * k, 45 * k, 40 * k + rise), (85 * k, 35 * k, 40 * k + rise), (100 * k, 30 * k, 40 * k)]
        a, b = bezier(g0, .5), bezier(g1, .5)
        middle = curve(a, (a[0], a[1] + 10 * k, a[2] + 15 * k), (b[0], b[1] - 10 * k, b[2] + 15 * k), b)
        sections = [{"brep": first, "matrix": IDENTITY, "edge": top_edge(first, 40 * k)}, middle,
                    {"brep": second, "matrix": moved, "edge": top_edge(second, 0)}]
        request = {"action": "LOFT", "sections": sections, "guides": [curve(*g0), curve(*g1)],
                   "continuity": ["G1", "G1"], "tension": [1.5, 1.0]}
        if rise == 0:
            outcome.append(summary(call(request)))
            continue
        try:
            call(request)
        except ValueError as error:
            assert "tangent to the face" in str(error), error
            outcome.append("rising guides explained")
        else:
            raise AssertionError("G1 with guides leaving the face at 60 degrees was accepted")
        outcome.append(summary(call({**request, "continuity": ["G0", "G0"]})))
    return "; ".join(outcome)


@case("Loft between two open boxes with two guides, from a user's scene (guide ends 0.2 microns off the corners)")
def loft_guides_scene():
    import json
    import json

    request = json.loads((ROOT / "tests" / "data" / "loft_guides_scene.json").read_text(encoding="utf-8"))
    out = [summary(call(request))]
    try:
        call({**request, "continuity": ["G1", "G1"]})
    except ValueError as error:
        assert "tangent to the face" in str(error), error
        out.append("G1 explained")
    return "; ".join(out)


@case("Loft G1 around whole box openings with corners: one tangent surface per side, creased at the corners")
def loft_g1_openings():
    import math
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.GeomLProp import GeomLProp_SLProps
    from OCP.ShapeAnalysis import ShapeAnalysis_Surface
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp

    k = 10.0

    def open_box(size, x):
        brep = box(*size)["brep"]
        for index, face in enumerate(engine.shape_faces(engine.read_shape(brep)), 1):
            props = GProp_GProps()
            BRepGProp.SurfaceProperties_s(face, props)
            if abs(props.CentreOfMass().X() - x) < 1e-6:
                return call({"action": "REMOVE_FACE", "brep": brep, "face": index})["brep"]

    def opening_edge(brep, x):
        shape = engine.read_shape(brep)
        edges = engine.shape_index(shape, TopAbs_EDGE)
        adjacency = engine.edge_adjacency(shape)
        for i in range(1, edges.Extent() + 1):
            e = engine.shape_cast("Edge")(edges.FindKey(i))
            a, b = BRep_Tool.Pnt_s(TopExp.FirstVertex_s(e)), BRep_Tool.Pnt_s(TopExp.LastVertex_s(e))
            if adjacency.FindFromKey(e).Extent() == 1 and abs(a.X() - x) < 1e-6 and abs(b.X() - x) < 1e-6:
                return i

    first = open_box((40 * k, 40 * k, 30 * k), 40 * k)
    second = open_box((40 * k, 30 * k, 20 * k), 0)
    moved = [[1, 0, 0, 100 * k], [0, 1, 0, 10 * k], [0, 0, 1, 15 * k]]
    sections = [{"brep": first, "matrix": IDENTITY, "edge": opening_edge(first, 40 * k), "chain": True},
                {"brep": second, "matrix": moved, "edge": opening_edge(second, 0), "chain": True}]
    out = []
    for modes in (["G1", "G1"], ["G1", "G0"]):
        result = call({"action": "LOFT", "sections": sections, "continuity": modes, "tension": [1.2, 0.8]})
        shape = engine.read_shape(result["brep"])
        faces = list(engine.shape_faces(shape))
        assert len(faces) == 4, f"one face per side of the opening, got {len(faces)}"
        # Every wall of the first box continues tangentially into its side of the Loft.
        walls = list(engine.shape_faces(engine.read_shape(first)))
        worst = 0.0
        for wall in walls:
            for edge in engine.unique_shapes(wall, TopAbs_EDGE):
                curve = BRepAdaptor_Curve(engine.shape_cast("Edge")(edge))
                point = curve.Value((curve.FirstParameter() + curve.LastParameter()) / 2)
                if abs(point.X() - 40 * k) > 1e-6:
                    continue
                vertex = BRepBuilderAPI_MakeVertex(point).Vertex()
                side = min(faces, key=lambda f: BRepExtrema_DistShapeShape(vertex, f).Value())
                normals = []
                for face in (wall, side):
                    surface = BRep_Tool.Surface_s(face)
                    uv = ShapeAnalysis_Surface(surface).ValueOfUV(point, 1e-7)
                    normals.append(GeomLProp_SLProps(surface, uv.X(), uv.Y(), 1, 1e-9).Normal())
                angle = math.degrees(normals[0].Angle(normals[1]))
                worst = max(worst, min(angle, 180 - angle))
        assert worst < 1.0, f"{modes}: a side is not tangent to its wall: {worst:.2f} degrees"
        out.append(f"{modes[1]} {summary(result)} seam {worst:.2f} deg")
    return "; ".join(out)


@case("Loft G1 tension from a sheet edge (plate, two sections), at large size")
def loft_tension_plate():
    k = 10
    def scaled(item):
        item["profile"]["segments"] = [[[v * k for v in p] for p in seg] for seg in item["profile"]["segments"]]
        return item
    sheet = call({"action": "LOFT", "sections": [scaled(wavy_section(x, z, b)) for x, z, b in
                                                 ((-60, 0, 20), (0, 10, 35), (60, 0, 10))]})
    side = sheet_side(sheet["brep"], 55 * k)
    edge = {"brep": sheet["brep"], "matrix": IDENTITY, "edge": side[0], "chain": True}
    gaps = []
    for tension in (0.5, 1.0, 2.0):
        result = call({"action": "LOFT", "sections": [edge, scaled(wavy_section(130, 40, -10))],
                       "continuity": ["G1", "G0"], "tension": [tension, 1.0]})
        gaps.append(tangent_gap(sheet["brep"], side[len(side) // 2], result["brep"], 12 * k))
    assert gaps[0] > gaps[1] > gaps[2], f"higher tension should hug the tangent plane longer: {gaps}"
    return summary(result) + " gaps " + ", ".join(f"{g:.2f}" for g in gaps)


@case("Loft G1 tension through several sections (interpolated)")
def loft_tension_interpolated():
    sheet = call({"action": "LOFT", "sections": [wavy_section(x, z, b) for x, z, b in
                                                 ((-60, 0, 20), (0, 10, 35), (60, 0, 10))]})
    side = sheet_side(sheet["brep"], 55)
    edge = {"brep": sheet["brep"], "matrix": IDENTITY, "edge": side[0], "chain": True}
    gaps = []
    for tension in (0.5, 1.0, 2.0):
        result = call({"action": "LOFT", "sections": [edge, wavy_section(120, 40, -40, lift=30), wavy_section(210, -20, 60)],
                       "continuity": ["G1", "G0"], "tension": [tension, 1.0]})
        gaps.append(tangent_gap(sheet["brep"], side[0], result["brep"], 15))
    assert gaps[0] > gaps[1] > gaps[2], f"higher tension should hug the tangent plane longer: {gaps}"
    try:
        call({"action": "LOFT", "sections": [edge, wavy_section(130, 40, -10)], "continuity": ["G1", "G0"],
              "tension": [5.0, 1.0]})
    except ValueError as error:
        assert "Tension" in str(error), error
    else:
        raise AssertionError("Tension 5 was accepted")
    return summary(result) + " gaps " + ", ".join(f"{g:.2f}" for g in gaps)


@case("Patch G1 tension on a sheet edge (plate), at large size")
def patch_tension_plate():
    k = 10
    def scaled(item):
        item["profile"]["segments"] = [[[v * k for v in p] for p in seg] for seg in item["profile"]["segments"]]
        return item
    # An arched sheet running along x, so straight rails along x leave its side in its tangent plane.
    sheet = call({"action": "LOFT", "sections": [arch(-60, 0, 25, k), arch(60, 0, 25, k)]})
    side = sheet_side(sheet["brep"], 55 * k)
    assert len(side) == 1, side
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp
    edge = engine.shape_cast("Edge")(engine.shape_index(engine.read_shape(sheet["brep"]), TopAbs_EDGE).FindKey(side[0]))
    a, b = (BRep_Tool.Pnt_s(v) for v in (TopExp.FirstVertex_s(edge), TopExp.LastVertex_s(edge)))
    far = arch(140, 0, -10, k)
    ends = [far["profile"]["segments"][0][0], far["profile"]["segments"][-1][-1]]
    low, high = (a, b) if a.Y() < b.Y() else (b, a)
    rails = [line_profile((low.X(), low.Y(), low.Z()), ends[0]), line_profile((high.X(), high.Y(), high.Z()), ends[1])]
    gaps = []
    for tension in (0.6, 1.0, 1.8):
        curves = [{"brep": sheet["brep"], "matrix": IDENTITY, "edge": side[0], "body": 0, "continuity": "G1",
                   "tension": tension}, rails[0], far, rails[1]]
        result = call({"action": "PATCH", "curves": curves})
        gaps.append(tangent_gap(sheet["brep"], side[0], result["brep"], 12 * k))
    assert gaps[0] > gaps[1] > gaps[2], f"higher tension should hug the tangent plane longer: {gaps}"
    return summary(result) + " gaps " + ", ".join(f"{g:.2f}" for g in gaps)


@case("Patch G1 tension on an open box (rounded cap)")
def patch_tension_box():
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    opened = call({"action": "REMOVE_FACE", "brep": box(40, 40, 20)["brep"], "face": 6})
    side = [i for i in sheet_side(opened["brep"], -1)]
    heights = []
    for tension in (0.5, 1.0, 2.0):
        curves = [{"brep": opened["brep"], "matrix": IDENTITY, "edge": i, "body": 0, "continuity": "G1",
                   "tension": tension} for i in side]
        result = call({"action": "PATCH", "curves": curves})
        bounds = Bnd_Box()
        BRepBndLib.Add_s(engine.read_shape(result["brep"]), bounds)
        heights.append(bounds.CornerMax().Z())
    assert heights[0] < heights[1] < heights[2], f"tension should raise the cap: {heights}"
    return summary(result) + " tops " + ", ".join(f"{h:.1f}" for h in heights)


def bezier_profile(*points, matrix=IDENTITY):
    return {"profile": {"kind": "BEZIER", "closed": False, "segments": [[list(p) for p in points]]}, "matrix": matrix}


def guide_gap(result_brep, guide):
    """The largest distance from points along a guide curve to the patch."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.TopAbs import TopAbs_EDGE

    patch = engine.read_shape(result_brep)
    worst = 0.0
    for edge in engine.unique_shapes(engine.placed_shape(guide), TopAbs_EDGE):
        curve = BRepAdaptor_Curve(engine.shape_cast("Edge")(edge))
        start, end = curve.FirstParameter(), curve.LastParameter()
        for k in range(1, 12):
            vertex = BRepBuilderAPI_MakeVertex(curve.Value(start + (end - start) * k / 12)).Vertex()
            worst = max(worst, BRepExtrema_DistShapeShape(vertex, patch).Value())
    return worst


def shape_bounds(brep):
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    bounds = Bnd_Box()
    BRepBndLib.AddOptimal_s(engine.read_shape(brep), bounds, False, False)
    low, high = bounds.CornerMin(), bounds.CornerMax()
    return (low.X(), low.Y(), low.Z()), (high.X(), high.Y(), high.Z())


def valid(brep):
    from OCP.BRepCheck import BRepCheck_Analyzer
    return BRepCheck_Analyzer(engine.read_shape(brep)).IsValid()


@case("Patch through guide curves: one arch, two crossing arches, at large size")
def patch_guides_square():
    size = 1000
    corners = [(0, 0, 0), (size, 0, 0), (size, size, 0), (0, size, 0)]
    boundary = [line_profile(corners[i], corners[(i + 1) % 4]) for i in range(4)]
    h, m = 0.4 * size, size / 2
    across = bezier_profile((0, m, 0), (size / 3, m, h), (2 * size / 3, m, h), (size, m, 0))
    along = bezier_profile((m, 0, 0), (m, size / 3, h), (m, 2 * size / 3, h), (m, size, 0))
    out = []
    for guides in ([across], [across, along]):
        result = call({"action": "PATCH", "curves": boundary, "guides": guides})
        gaps = [guide_gap(result["brep"], guide) for guide in guides]
        top = shape_bounds(result["brep"])[1][2]
        assert valid(result["brep"]), "invalid patch"
        assert max(gaps) < 1e-3 * size, f"the patch misses its guides by {gaps}"
        assert abs(top - 0.3 * size) < 0.02 * size, f"the guides should lift the patch to {0.3 * size}: {top}"
        out.append(f"{len(guides)} guide(s) gap {max(gaps):.4f} top {top:.0f}")
    plain = call({"action": "PATCH", "curves": boundary})
    assert shape_bounds(plain["brep"])[1][2] < 1e-3, "without guides the square stays flat"
    return "; ".join(out)


def open_edges_at(brep, test, matrix=IDENTITY):
    """1-based indices of a body's open (one-face) edges whose middle passes `test(x, y, z)`."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.TopAbs import TopAbs_EDGE

    shape = engine.read_shape(brep)
    edges = engine.shape_index(shape, TopAbs_EDGE)
    adjacency = engine.edge_adjacency(shape)
    found = []
    for i in range(1, edges.Extent() + 1):
        edge = edges.FindKey(i)
        if adjacency.FindFromKey(edge).Extent() != 1:
            continue
        curve = BRepAdaptor_Curve(engine.shape_cast("Edge")(edge))
        p = curve.Value((curve.FirstParameter() + curve.LastParameter()) / 2)
        x, y, z = (sum(row[j] * c for j, c in enumerate((p.X(), p.Y(), p.Z()))) + row[3] for row in matrix)
        if test(x, y, z):
            found.append(i)
    return found


@case("Patch G1 from a sheet edge through a guide curve, at large size")
def patch_guide_sheet():
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp
    k = 10
    sheet = call({"action": "LOFT", "sections": [arch(-60, 0, 25, k), arch(60, 0, 25, k)]})
    side = sheet_side(sheet["brep"], 55 * k)
    edge = engine.shape_cast("Edge")(engine.shape_index(engine.read_shape(sheet["brep"]), TopAbs_EDGE).FindKey(side[0]))
    a, b = (BRep_Tool.Pnt_s(v) for v in (TopExp.FirstVertex_s(edge), TopExp.LastVertex_s(edge)))
    far = arch(140, 0, -10, k)
    ends = [far["profile"]["segments"][0][0], far["profile"]["segments"][-1][-1]]
    low, high = (a, b) if a.Y() < b.Y() else (b, a)
    rails = [line_profile((low.X(), low.Y(), low.Z()), ends[0]), line_profile((high.X(), high.Y(), high.Z()), ends[1])]
    curves = [{"brep": sheet["brep"], "matrix": IDENTITY, "edge": side[0], "body": 0, "continuity": "G1"},
              rails[0], far, rails[1]]
    # From the middle of the sheet's side (leaving along the sheet, as G1 asks) to the middle of the far arch,
    # bulging up on the way.
    start, finish = (60 * k, 0, 18.75 * k), (140 * k, 0, -7.5 * k)
    guide = bezier_profile(start, (90 * k, 0, 18.75 * k), (115 * k, 0, 15 * k), finish)
    plain = call({"action": "PATCH", "curves": curves})
    result = call({"action": "PATCH", "curves": curves, "guides": [guide]})
    gap, before = guide_gap(result["brep"], guide), guide_gap(plain["brep"], guide)
    assert valid(result["brep"]), "invalid patch"
    assert gap < 1e-3 * 1000 * k / 10 and before > 10 * gap, f"the patch should follow the guide: {gap} (was {before})"
    return summary(result) + f" gap {gap:.3f} (without guide {before:.1f})"


@case("Patch quad sided between two offset open boxes (G2), every side mode, at large size")
def patch_quad_sided():
    k = 10
    lower = call({"action": "REMOVE_FACE", "brep": box(40 * k, 40 * k, 20 * k)["brep"], "face": 6})
    upper = call({"action": "REMOVE_FACE", "brep": box(40 * k, 40 * k, 20 * k)["brep"], "face": 5})
    raised = [[1, 0, 0, 0], [0, 1, 0, 15 * k], [0, 0, 1, 50 * k]]
    low = open_edges_at(lower["brep"], lambda x, y, z: z > 19.9 * k and y < 0.1 * k)
    high = open_edges_at(upper["brep"], lambda x, y, z: z < 50.1 * k and y < 15.1 * k, raised)
    assert len(low) == len(high) == 1, (low, high)
    curves = [{"brep": lower["brep"], "matrix": IDENTITY, "edge": low[0], "body": 0, "continuity": "G2"},
              {"brep": upper["brep"], "matrix": raised, "edge": high[0], "body": 1, "continuity": "G2"}]
    out = []
    for mode in ("NATURAL", "NORMAL", "NEXT", "ADJACENT"):
        result = call({"action": "PATCH", "curves": curves, "sides": mode})
        assert valid(result["brep"]), f"{mode}: invalid patch"
        (x0, y0, z0), (x1, y1, z1) = shape_bounds(result["brep"])
        assert z0 > 19.9 * k and z1 < 50.1 * k, f"{mode}: the patch leaves the gap: {z0}, {z1}"
        if mode in ("NORMAL", "NEXT", "ADJACENT"):
            # The walls beside both edges are the planes x = 0 and x = 40: those sides stay flush with them.
            assert x0 > -0.01 * k and x1 < 40.01 * k, f"{mode}: the sides leave the walls: {x0}, {x1}"
        out.append(f"{mode} x {x0:.1f}..{x1:.1f}")
    joined = call({"action": "PATCH", "curves": curves, "sides": "ADJACENT", "join": True})
    assert valid(joined["brep"]), "invalid joined quad patch"
    return "; ".join(out)


@case("Remove Face on a Patch joined between two bodies leaves both bodies (two shells)")
def remove_joined_patch():
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_BSplineSurface
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL
    k = 10
    lower = call({"action": "REMOVE_FACE", "brep": box(40 * k, 40 * k, 20 * k)["brep"], "face": 6})
    upper = call({"action": "REMOVE_FACE", "brep": box(40 * k, 40 * k, 20 * k)["brep"], "face": 5})
    raised = [[1, 0, 0, 0], [0, 1, 0, 15 * k], [0, 0, 1, 50 * k]]
    low = open_edges_at(lower["brep"], lambda x, y, z: z > 19.9 * k and y < 0.1 * k)
    high = open_edges_at(upper["brep"], lambda x, y, z: z < 50.1 * k and y < 15.1 * k, raised)
    curves = [{"brep": lower["brep"], "matrix": IDENTITY, "edge": low[0], "body": 0, "continuity": "G1"},
              {"brep": upper["brep"], "matrix": raised, "edge": high[0], "body": 1, "continuity": "G1"}]
    joined = call({"action": "PATCH", "curves": curves, "sides": "ADJACENT", "join": True})
    shape = engine.read_shape(joined["brep"])
    faces = engine.shape_index(shape, TopAbs_FACE)
    patch = [i for i in range(1, faces.Extent() + 1)
             if BRepAdaptor_Surface(engine.shape_cast("Face")(faces.FindKey(i))).GetType() == GeomAbs_BSplineSurface]
    assert len(patch) == 1, patch
    result = call({"action": "REMOVE_FACE", "brep": joined["brep"], "face": patch[0]})
    left = engine.read_shape(result["brep"])
    shells = len(engine.unique_shapes(left, TopAbs_SHELL))
    count = engine.shape_index(left, TopAbs_FACE).Extent()
    assert valid(result["brep"]) and shells == 2 and count == faces.Extent() - 1, (shells, count)
    return summary(result) + f" shells {shells}"


@case("Patch quad sided round a body: two whole box openings, G2 when the walls line up, G1 to a narrower box")
def patch_quad_openings():
    k = 10
    lower = call({"action": "REMOVE_FACE", "brep": box(40 * k, 40 * k, 20 * k)["brep"], "face": 6})
    low = open_edges_at(lower["brep"], lambda x, y, z: z > 19.9 * k)
    out = []
    for size, mode in ((40, "G2"), (30, "G1")):
        upper = call({"action": "REMOVE_FACE", "brep": box(size * k, size * k, 20 * k)["brep"], "face": 5})
        shift = (40 - size) / 2 * k
        raised = [[1, 0, 0, shift], [0, 1, 0, shift], [0, 0, 1, 50 * k]]
        high = open_edges_at(upper["brep"], lambda x, y, z: z < 50.1 * k, raised)
        assert len(low) == len(high) == 4, (low, high)
        curves = ([{"brep": lower["brep"], "matrix": IDENTITY, "edge": i, "body": 0, "continuity": mode} for i in low]
                  + [{"brep": upper["brep"], "matrix": raised, "edge": i, "body": 1, "continuity": mode} for i in high])
        result = call({"action": "PATCH", "curves": curves, "join": True})
        assert valid(result["brep"]), f"{mode}: invalid surface between the openings"
        (x0, y0, z0), (x1, y1, z1) = shape_bounds(result["brep"])
        assert z0 < 1 and z1 > 69.9 * k, f"{mode}: the surface should join both boxes: {z0}..{z1}"
        out.append(f"{mode} {summary(result)}")
    return "; ".join(out)


@case("Patch G0 on a curved three-edge opening between a box and a sewn Loft sheet (metre size), with Join")
def patch_curved_triangle():
    # A user's scene: a vertical box edge, a Loft sheet edge sewn at ~1 mm tolerance and a Bezier floor edge
    # bowing out of plane. OCCT's default filling left an invalid face here, a finer plate ballooned 100 m out.
    brep = (Path(__file__).with_name("data") / "patch_curved_triangle.brep64").read_text()
    out = []
    body = shape_bounds(brep)
    # The openings on both sides of the sheet, each bowing about 0.5 m across in y.
    for sides, (y0, y1) in (((6, 13, 17), (-5481, -5000)), ((9, 15, 16), (1500, 1981))):
        curves = [{"brep": brep, "matrix": IDENTITY, "edge": i, "body": 0, "continuity": "G0"} for i in sides]
        for join in (False, True):
            result = call({"action": "PATCH", "curves": curves, "join": join})
            assert valid(result["brep"]), f"{sides} join={join}: invalid patch"
            low, high = shape_bounds(result["brep"])
            if join:
                assert all(low[k] > body[0][k] - 1 and high[k] < body[1][k] + 1 for k in range(3)), \
                    f"{sides}: the joined patch bulges out of the body to {low}..{high}"
            else:
                assert low[1] > y0 - 1 and high[1] < y1 + 1, f"{sides}: the patch bulges to y {low[1]:.0f}..{high[1]:.0f}"
            out.append(summary(result))
    return "; ".join(out)


@case("CHECK")
def _():
    return call({"action": "CHECK"})["version"]


@case("PRIMITIVE box/cylinder/sphere")
def _():
    out = [summary(box())]
    out.append(summary(call({"action": "PRIMITIVE", "primitive": "CYLINDER", "dimensions": [2, 8],
                             "start_mm": 0.0, "centered": False})))
    out.append(summary(call({"action": "PRIMITIVE", "primitive": "SPHERE", "dimensions": [3],
                             "start_mm": 0.0, "centered": False})))
    return "; ".join(out)


@case("FILLET edge 1, r=1")
def _():
    return summary(call({"action": "FILLET", "brep": box()["brep"], "edge": 1, "distance": 1.0}))


@case("CHAMFER edge 1, d=1")
def _():
    return summary(call({"action": "CHAMFER", "brep": box()["brep"], "edge": 1, "distance": 1.0}))


@case("PUSH_FACE face 1, +2")
def _():
    return summary(call({"action": "PUSH_FACE", "brep": box()["brep"], "face": 1, "distance": 2.0}))


@case("FILLET too large is rejected")
def _():
    try:
        call({"action": "FILLET", "brep": box()["brep"], "edge": 1, "distance": 50.0})
    except Exception as error:
        return f"rejected: {error}"
    raise AssertionError("50 mm fillet on a 5 mm box was accepted")


@case("FILLET: an Open CASCADE exception inside the fillet reads as a size error, and Clamp Size goes past it")
def _():
    from OCP.Standard import Standard_NoSuchObject

    original = engine.edge_feature_shape

    def failing(request, *args, **kwargs):
        # TopOpeBRepDS raises Standard_NoSuchObject, which is not a RuntimeError in OCP.
        if request["distance"] > 1.0:
            raise Standard_NoSuchObject("TopOpeBRepDS_DataStructure::Point")
        return original(request, *args, **kwargs)

    engine.edge_feature_shape = failing
    try:
        request = {"action": "FILLET", "brep": box()["brep"], "edge": 1, "distance": 2.0}
        try:
            call(request)
        except engine.EdgeSizeError as error:
            message = str(error)
        else:
            raise AssertionError("the failing fillet was accepted")
        assert "TopOpeBRepDS" not in message and "2.000 mm" in message, message
        clamped = call({**request, "clamp_size": True})
        assert clamped.get("clamped") and 0.9 < clamped["applied_distance"] <= 1.0, clamped.get("applied_distance")
    finally:
        engine.edge_feature_shape = original
    readable = engine.error_message(Standard_NoSuchObject("TopOpeBRepDS_DataStructure::Point"))
    assert readable.startswith("Open CASCADE could not build"), readable
    return f"{message} | clamped to {clamped['applied_distance']:.3f} mm"


CUTOUT_ARRAY = Path(__file__).with_name("data") / "cutout_array.brep64"   # 30 square pockets on a curved face


def cutout_edges(brep):
    """Edge numbers of every pocket opening (the inner wires of the curved face), 4 per pocket."""
    from OCP.BRepTools import BRepTools
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_WIRE

    body = engine.read_shape(brep)
    edges = engine.shape_index(body, TopAbs_EDGE)
    face = next(face for face in engine.shape_faces(body) if len(engine.unique_shapes(face, TopAbs_WIRE)) > 1)
    outer = BRepTools.OuterWire_s(face)
    return [sorted(edges.FindIndex(edge) for edge in engine.unique_shapes(wire, TopAbs_EDGE))
            for wire in engine.unique_shapes(face, TopAbs_WIRE) if not wire.IsSame(outer)]


def polyline_turns(points):
    """Degrees between neighbouring segments of a polyline."""
    turns = []
    for a, b, c in zip(points, points[1:], points[2:]):
        u, v = [b[i] - a[i] for i in range(3)], [c[i] - b[i] for i in range(3)]
        nu, nv = math.sqrt(sum(x * x for x in u)), math.sqrt(sum(x * x for x in v))
        if nu > 1e-9 and nv > 1e-9:
            turns.append(math.degrees(math.acos(max(-1.0, min(1.0, sum(x * y for x, y in zip(u, v)) / nu / nv)))))
    return turns


@case("FILLET mesh: large fillet band edges turn at most ~3.6 deg at Medium, not BRepMesh's ~7 deg, at large size")
def _():
    brep = CUTOUT_ARRAY.read_text()
    loop = cutout_edges(brep)[0]
    result = call({"action": "FILLET", "brep": brep, "edge": loop[0], "edges": loop, "profile": "ROUND",
                   "simplify_cut": True, "distance": 90.0})
    bands = set(result["fillet_faces"])
    band_edges = {edge for face in bands for edge in result["face_edges"][face - 1]}
    worst = max(max(polyline_turns(result["edges"][edge - 1]), default=0) for edge in band_edges)
    assert worst < 5.0, f"band edge turns {worst:.1f} deg"   # BRepMesh alone: 7.1 deg
    low = call({**RES, "action": "FILLET", "brep": brep, "edge": loop[0], "edges": loop, "profile": "ROUND",
                "simplify_cut": True, "distance": 90.0, "deflection": 0.5, "angular_deflection": 0.55})
    assert len(low["triangles"]) < len(result["triangles"]) / 1.4, (len(low["triangles"]), len(result["triangles"]))
    return f"max band edge turn {worst:.1f} deg, {len(result['triangles'])} tris (Low {len(low['triangles'])})"


def min_angles(result, faces):
    """Smallest angle (degrees) of every preview triangle of the given faces."""
    vertices, out = result["vertices"], []
    for (a, b, c), face in zip(result["triangles"], result["face_indices"]):
        if face not in faces:
            continue
        corners = vertices[a], vertices[b], vertices[c]
        angles = []
        for k in range(3):
            p, q, r = corners[k], corners[(k + 1) % 3], corners[(k + 2) % 3]
            u, w = [q[i] - p[i] for i in range(3)], [r[i] - p[i] for i in range(3)]
            nu, nw = math.sqrt(sum(x * x for x in u)), math.sqrt(sum(x * x for x in w))
            angles.append(math.degrees(math.acos(max(-1.0, min(1.0, sum(x * y for x, y in zip(u, w)) / nu / nw))))
                          if nu > 0 and nw > 0 else 0.0)
        out.append(min(angles))
    return sorted(out)


@case("PREVIEW plate with filleted holes: rings are grids at Low and Medium, the plate has no long fans, at large size")
def _():
    from collections import Counter

    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GeomAbs import GeomAbs_Circle
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    k = 10
    plate = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 1000 * k, 1000 * k, 100 * k).Shape()
    for i in range(3):
        for j in range(3):
            hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt((200 + 300 * i) * k, (200 + 300 * j) * k, 40 * k),
                                                   gp_Dir(0, 0, 1)), 80 * k, 200 * k).Shape()
            plate = BRepAlgoAPI_Cut(plate, hole).Shape()
    fillet = BRepFilletAPI_MakeFillet(plate)
    for item in engine.unique_shapes(plate, TopAbs_EDGE):
        curve = BRepAdaptor_Curve(engine.shape_cast("Edge")(item))
        if curve.GetType() == GeomAbs_Circle and curve.Value(curve.FirstParameter()).Z() > 99 * k:
            fillet.Add(25.0 * k, engine.shape_cast("Edge")(item))
    brep = engine.pack_shape(fillet.Shape())
    report = []
    for quality, (deflection, angle, least) in {"Low": (0.5, 0.55, 7), "Medium": (0.1, 0.25, 15)}.items():
        engine._GRID_LOG = []
        try:
            started = time.perf_counter()
            result = engine.run({"action": "PREVIEW", "brep": brep, "adaptive": True, "deflection": deflection,
                                 "angular_deflection": angle})
            seconds = time.perf_counter() - started
            given_up = list(engine._GRID_LOG)
        finally:
            engine._GRID_LOG = None
        assert not given_up, (quality, given_up)   # the 1.25x rule used to drop every ring at Medium
        links = Counter(tuple(sorted(pair)) for a, b, c in result["triangles"] for pair in ((a, b), (b, c), (c, a)))
        assert all(count == 2 for count in links.values()), (quality, "open mesh")
        top = {face for face, kind in enumerate(result["surface_types"], 1) if kind == "Plane"
               and all(result["vertices"][v][2] > 99.9 * k for (a, b, c), f in zip(result["triangles"], result["face_indices"])
                       if f == face for v in (a, b, c))}
        angles = min_angles(result, top)
        p5 = angles[len(angles) // 20]
        # BRepMesh alone: long fans from the ring edges (Low: 5 % of the triangles under 1.8 deg).
        assert p5 > least and seconds < TIME_BUDGET, (quality, p5, seconds)
        assert len(result["triangles"]) <= engine.triangle_budget(angle), (quality, len(result["triangles"]))
        report.append(f"{quality} {len(result['triangles'])} tris, top plate 5% angle {p5:.0f} deg, {seconds:.2f} s")
    return "; ".join(report)


@case("PREVIEW Custom quality: no body-size floor on the chord error, still under the triangle budget")
def _():
    brep = CUTOUT_ARRAY.read_text()   # 13.6 m body: the Medium floor alone is 0.54 mm
    started = time.perf_counter()
    custom = engine.run({"action": "PREVIEW", "brep": brep, "adaptive": True, "deflection": 0.3,
                         "angular_deflection": 0.2, "preview_custom": True})
    seconds = time.perf_counter() - started
    standard = engine.run({"action": "PREVIEW", "brep": brep, "adaptive": True, "deflection": 0.3,
                           "angular_deflection": 0.2})
    assert custom["preview_deflection"] < standard["preview_deflection"], (custom["preview_deflection"],
                                                                           standard["preview_deflection"])
    assert len(custom["triangles"]) <= engine.PREVIEW_TRIANGLE_BUDGET and seconds < TIME_BUDGET, seconds
    return (f"chord {custom['preview_deflection']:.2f} mm vs {standard['preview_deflection']:.2f} mm, "
            f"{len(custom['triangles'])} tris in {seconds:.1f} s")


@case("FILLET 120 cutout edges with Clamp Size finds the limit on one cutout, at large size")
def _():
    brep = CUTOUT_ARRAY.read_text()
    edges = [edge for loop in cutout_edges(brep) for edge in loop]
    assert len(edges) == 120, len(edges)
    request = {"action": "FILLET", "brep": brep, "edge": edges[0], "edges": edges, "profile": "ROUND",
               "simplify_cut": True, "clamp_size": True, "clamp_seed": 0.0}
    # Open CASCADE needs ~3 s for 120 edges by itself, so these calls get their own time budget.
    started = time.perf_counter()
    fitted = engine.run({**RES, **request, "distance": 50.0})
    fitted_time = time.perf_counter() - started
    assert fitted_time < 6, f"fillet took {fitted_time:.1f} s"
    assert len(fitted["triangles"]) <= engine.triangle_budget(RES["angular_deflection"]), len(fitted["triangles"])
    assert "clamped" not in fitted and len(fitted["fillet_faces"]) >= 120, fitted.get("fillet_faces")
    started = time.perf_counter()
    clamped = engine.run({**RES, **request, "distance": 2000.0})
    clamped_time = time.perf_counter() - started
    assert clamped_time < 5, f"clamp search took {clamped_time:.1f} s"   # sizes probed side by side: ~2.5 s
    # The pockets are 500 mm wide: the limit is about 186 mm. The old whole-body search took ~15 s
    # and stopped at 100 mm.
    assert clamped.get("clamped") and 150 < clamped["applied_distance"] < 250, clamped.get("applied_distance")
    return f"r=50 {fitted_time:.1f} s; r=2000 clamped to {clamped['applied_distance']:.1f} mm in {clamped_time:.1f} s"


@case("CHAMFER 120 cutout edges with Clamp Size searches one cutout too, at large size")
def _():
    brep = CUTOUT_ARRAY.read_text()
    edges = [edge for loop in cutout_edges(brep) for edge in loop]
    started = time.perf_counter()
    clamped = engine.run({**RES, "action": "CHAMFER", "brep": brep, "edge": edges[0], "edges": edges,
                          "clamp_size": True, "clamp_seed": 0.0, "distance": 250.0})
    seconds = time.perf_counter() - started
    # The whole-body search stopped at 125 mm in ~15 s.
    assert seconds < 7, f"chamfer clamp search took {seconds:.1f} s"
    assert clamped.get("clamped") and 150 < clamped["applied_distance"] < 250, clamped.get("applied_distance")
    return f"d=250 clamped to {clamped['applied_distance']:.1f} mm in {seconds:.1f} s"


def solid_volume(brep):
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(engine.read_shape(brep), props)
    return props.Mass()


@case("FILLET and CHAMFER on 120 cutout edges run by zones in parallel and match the whole-body result")
def _():
    brep = CUTOUT_ARRAY.read_text()
    edges = [edge for loop in cutout_edges(brep) for edge in loop]
    if engine.zone_workers() < 2:
        return "skipped: one CPU core"
    zoned_runs = []
    original = engine.split_blend

    def counted(*args):
        result = original(*args)
        zoned_runs.append(result is not None)
        return result

    out = []
    engine.split_blend = counted
    try:
        for action, distance in (("FILLET", 30.0), ("CHAMFER", 30.0)):
            request = {**RES, "action": action, "brep": brep, "edge": edges[0], "edges": edges,
                       "profile": "ROUND", "distance": distance}
            engine.run(request)   # warms the helper processes
            started = time.perf_counter()
            zoned = engine.run(request)
            zoned_time = time.perf_counter() - started
            assert zoned_runs and zoned_runs[-1], f"{action}: zones were not used"
            minimum, engine.ZONE_MIN_EDGES = engine.ZONE_MIN_EDGES, 10 ** 9
            try:
                started = time.perf_counter()
                whole = engine.run(request)
                whole_time = time.perf_counter() - started
            finally:
                engine.ZONE_MIN_EDGES = minimum
            assert valid(zoned["brep"])
            faces_of = lambda result: len(list(engine.shape_faces(engine.read_shape(result["brep"]))))
            assert faces_of(zoned) == faces_of(whole), (action, faces_of(zoned), faces_of(whole))
            a, b = solid_volume(zoned["brep"]), solid_volume(whole["brep"])
            assert abs(a - b) <= 1e-6 * abs(b), (action, a, b)
            key = "fillet_faces" if action == "FILLET" else "chamfer_faces"
            if key in whole:
                assert len(zoned[key]) == len(whole[key]), (action, len(zoned[key]), len(whole[key]))
            assert len(zoned["triangles"]) <= engine.triangle_budget(RES["angular_deflection"])
            out.append(f"{action} {zoned_time:.1f} s vs {whole_time:.1f} s whole")
        # At this radius one zone fails inside Open CASCADE while the whole body builds: the zone's failure
        # must not reject the size (no Clamp Size, no fallbacks), the whole-body fillet runs instead.
        odd = engine.run({**RES, "action": "FILLET", "brep": brep, "edge": edges[0], "edges": edges,
                          "profile": "ROUND", "distance": 186.04938271604937})
        assert len(odd["fillet_faces"]) >= 120, len(odd["fillet_faces"])
        out.append("r=186.049 zone failure falls back to the whole body")
    finally:
        engine.split_blend = original
    return "; ".join(out)


@case("A large fillet whose end rolls onto a face full of filleted cutouts builds on the part of the body it reaches")
def _():
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GeomAbs import GeomAbs_Line
    from OCP.TopAbs import TopAbs_EDGE

    brep = CUTOUT_ARRAY.read_text()
    edges = [edge for loop in cutout_edges(brep) for edge in loop]
    body = engine.run({**RES, "action": "FILLET", "brep": brep, "edge": edges[0], "edges": edges, "distance": 30.0,
                       "brep_only": True})["brep"]

    def top_edge(text):
        # The long top edge of the block (x = -3000, z = 7500): its front end meets the curved face.
        for number, item in enumerate(engine.unique_shapes(engine.read_shape(text), TopAbs_EDGE), 1):
            curve = BRepAdaptor_Curve(engine.shape_cast("Edge")(item))
            ends = curve.Value(curve.FirstParameter()), curve.Value(curve.LastParameter())
            if curve.GetType() == GeomAbs_Line and all(abs(p.X() + 3000) < 1 and abs(p.Z() - 7500) < 1 for p in ends):
                return number
        raise AssertionError("top edge not found")

    edge = top_edge(body)
    started = time.perf_counter()
    big = engine.run({**RES, "action": "FILLET", "brep": body, "edge": edge, "distance": 1500.0})
    big_time = time.perf_counter() - started
    # The same fillet on the block before its cutouts were rounded builds on the whole body: same volume.
    plain = engine.run({**RES, "action": "FILLET", "brep": brep, "edge": top_edge(brep), "distance": 1500.0,
                        "isolate": False, "brep_only": True})
    removed = solid_volume(body) - solid_volume(big["brep"])
    expected = solid_volume(brep) - solid_volume(plain["brep"])
    assert abs(removed - expected) <= 1e-6 * expected, (removed, expected)
    started = time.perf_counter()
    clamped = engine.run({**RES, "action": "FILLET", "brep": body, "edge": edge, "distance": 3000.0, "clamp_size": True})
    clamp_time = time.perf_counter() - started
    assert clamped["applied_distance"] > 2000, clamped["applied_distance"]
    assert big_time < 2.5 and clamp_time < 5, (big_time, clamp_time)
    return f"r=1500 in {big_time:.2f} s; Clamp Size from 3000: {clamped['applied_distance']:.1f} mm in {clamp_time:.1f} s"


@case("A large FILLET on 120 cutout edges, close to the gap between cutouts, still runs by zones")
def _():
    brep = CUTOUT_ARRAY.read_text()
    edges = [edge for loop in cutout_edges(brep) for edge in loop]
    clusters = []
    real = engine.zone_cuts

    def watch(found, workers):
        clusters.append(len(found))
        return real(found, workers)

    engine.zone_cuts = watch
    try:
        started = time.perf_counter()
        engine.run({**RES, "action": "FILLET", "brep": brep, "edge": edges[0], "edges": edges, "distance": 180.0,
                    "brep_only": True})
        seconds = time.perf_counter() - started
    finally:
        engine.zone_cuts = real
    # Each cutout is its own cluster: blends 180 mm wide do not reach the next cutout, so zones stay small.
    assert clusters == [30], clusters
    assert seconds < 2.5, f"{seconds:.1f} s"
    return f"r=180: {clusters[0]} clusters, {seconds:.2f} s"


@case("Overdrive: a FILLET or CHAMFER too large for the holes next to its edge cuts through them, at large size")
def _():
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    scale = 100.0   # 10 m block: sizes far above the usual
    box = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 100 * scale, 100 * scale, 50 * scale).Shape()
    holes = engine.compound_of([BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt((15 + 20 * i) * scale, 93 * scale, 20 * scale), gp_Dir(0, 0, 1)), 6 * scale, 40 * scale).Shape()
        for i in range(4)])
    body = engine.boolean_operation("CUT", box, holes).Shape()

    def edge_near(shape, point):
        edges = engine.unique_shapes(shape, TopAbs_EDGE)

        def gap(item):
            curve = BRepAdaptor_Curve(engine.shape_cast("Edge")(item))
            return curve.Value((curve.FirstParameter() + curve.LastParameter()) / 2).Distance(point)
        return min(range(len(edges)), key=lambda index: gap(edges[index])) + 1

    top_back = gp_Pnt(50 * scale, 100 * scale, 50 * scale)
    number = edge_near(body, top_back)
    brep = engine.pack_shape(body)
    results = []
    for action, size in (("FILLET", 20 * scale), ("CHAMFER", 20 * scale), ("FILLET", 45 * scale)):
        request = {**RES, "action": action, "brep": brep, "edge": number, "distance": size}
        started = time.perf_counter()
        result = call({**request, "overdrive": True})
        seconds = time.perf_counter() - started
        # Expected: the block without holes, blended, then the holes cut from it.
        plain = engine.read_shape(engine.pack_shape(box))
        edge = engine.shape_cast("Edge")(engine.unique_shapes(plain, TopAbs_EDGE)[edge_near(plain, top_back) - 1])
        blended = (engine.fillet_shape(plain, [(edge, size)], [edge]) if action == "FILLET"
                   else engine.chamfer_shape(plain, [edge], size))[0]
        expected = engine.solid_volume(engine.boolean_operation("CUT", blended, holes).Shape())
        volume = engine.solid_volume(engine.read_shape(result["brep"]))
        assert abs(volume - expected) < 1e-6 * expected, (action, size, volume, expected)
        assert result.get("fillet_faces" if action == "FILLET" else "history_faces"), result.keys()
        assert seconds < 3, f"{action} {seconds:.1f} s"
        results.append(f"{action} {size:.0f} mm {seconds:.2f} s")
    # A concave edge gets the material the blend adds.
    step = engine.boolean_operation("CUT", BRepPrimAPI_MakeBox(100 * scale, 100 * scale, 100 * scale).Shape(),
                                    BRepPrimAPI_MakeBox(gp_Pnt(50 * scale, -scale, 50 * scale), 60 * scale,
                                                        102 * scale, 60 * scale).Shape()).Shape()
    inner = edge_near(step, gp_Pnt(50 * scale, 50 * scale, 50 * scale))
    added = call({**RES, "action": "FILLET", "brep": engine.pack_shape(step), "edge": inner, "distance": 10 * scale,
                  "overdrive": True})
    gain = engine.solid_volume(engine.read_shape(added["brep"])) - engine.solid_volume(step)
    expected_gain = 100 * scale * (10 * scale) ** 2 * (1 - math.pi / 4)
    assert abs(gain - expected_gain) < 1e-6 * expected_gain, (gain, expected_gain)
    return "; ".join(results) + "; concave edge adds the right volume"


def _try(request):
    try:
        return engine.run(request)
    except Exception as error:   # noqa: BLE001
        return {"error": str(error)}


@case("Fillet round a rectangle extruded from a side face of a 9.5 m box (float32 placement), plain and Overdrive")
def fillet_face_rectangle():
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.gp import gp_Pnt

    big = call({"action": "PRIMITIVE", "primitive": "BOX", "dimensions": [9500, 8500, 7500], "start_mm": 0.0,
                "centered": True})
    polygon = BRepBuilderAPI_MakePolygon()
    for x, y in ((0, 0), (2373.13, 0), (2373.13, -2175.016), (0, -2175.016)):
        polygon.Add(gp_Pnt(x, y, 0))
    polygon.Close()
    region = engine.pack_shape(BRepBuilderAPI_MakeFace(polygon.Wire(), True).Face())
    # The sketch frame on the box's +X face, as Blender's float32 matrices give it: tilted ~4e-7, microns off.
    noise = 4.33e-7
    base = {"brep": big["brep"], "matrix": [[0, 1, noise, 2275.0], [noise, 0, 1, -1412.731],
                                            [1, -noise, noise, -4750.005]]}
    body = call({"action": "EXTRUDE_FACE", "brep": region, "face": 1, "distance": 6534.82, "join": True, "base": base})
    shape = engine.read_shape(body["brep"])
    volume = engine.solid_volume(shape)
    junction = []
    for index, edge in enumerate(engine.unique_shapes(shape, TopAbs_EDGE), 1):
        curve = BRepAdaptor_Curve(engine.shape_cast("Edge")(edge))
        ends = curve.Value(curve.FirstParameter()), curve.Value(curve.LastParameter())
        if all(abs(p.Z()) < 1 and -1 < p.X() < 2374 and -2176 < p.Y() < 1 for p in ends):
            junction.append(index)
            tolerance = BRep_Tool.Tolerance_s(engine.shape_cast("Edge")(edge))
            assert tolerance < 1e-4, f"junction edge {index} tolerance {tolerance}"
    assert len(junction) == 4, junction
    out, plain = [], {}
    for overdrive in (False, True):
        for size in (150.0, 300.0, 371.0, 600.0, 1365.0):
            result = call({"action": "FILLET", "brep": body["brep"], "edge": junction[0], "edges": junction,
                           "distance": size, "overdrive": overdrive})
            gain = engine.solid_volume(engine.read_shape(result["brep"])) - volume
            # Concave fillets add about perimeter x r^2 x (1 - pi/4); Overdrive must keep the body.
            expected = 2 * (2373.13 + 2175.016) * size ** 2 * (1 - math.pi / 4)
            if size <= 600:   # at 1365 mm the mitred corners add a third on top of the straight runs
                assert 0.9 * expected < gain < 1.25 * expected, (overdrive, size, gain, expected)
            if overdrive:
                # Overdrive's corners meet in the plain fillet's mitre (square ends left a notch and a fin).
                assert abs(gain - plain[size]) < 0.002 * plain[size], (size, gain, plain[size])
            else:
                plain[size] = gain
        out.append(("overdrive " if overdrive else "") + "150-1365 mm")
    return ", ".join(out)


@case("Dragging a FILLET past its limit without Clamp Size: a larger size than one that failed fails at once")
def _():
    brep = CUTOUT_ARRAY.read_text()
    edges = [edge for loop in cutout_edges(brep) for edge in loop]
    request = {**RES, "action": "FILLET", "brep": brep, "edge": edges[0], "edges": edges, "brep_only": True}
    engine._worker_mode, engine._failed_sizes = True, {}
    try:
        started = time.perf_counter()
        first = _try({**request, "distance": 400.0})
        first_time = time.perf_counter() - started
        started = time.perf_counter()
        second = _try({**request, "distance": 450.0})
        second_time = time.perf_counter() - started
        smaller = _try({**request, "distance": 20.0})
        # With Clamp Size the limit is searched once; a larger size then gets the clamped result at once.
        clamp = {**request, "clamp_size": True}
        started = time.perf_counter()
        limit = _try({**clamp, "distance": 2000.0})
        search_time = time.perf_counter() - started
        started = time.perf_counter()
        again = _try({**clamp, "distance": 1500.0})
        again_time = time.perf_counter() - started
    finally:
        engine._worker_mode, engine._failed_sizes = False, {}
    assert "error" in first and "error" in second and "450.000 mm" in second["error"], (first, second)
    assert second_time < 0.05, f"{second_time:.2f} s"
    assert "error" not in smaller, smaller
    assert limit.get("clamped") and again.get("applied_distance") == limit["applied_distance"], (limit, again)
    assert again_time < 0.2, f"{again_time:.2f} s"
    return (f"400 mm failed in {first_time:.2f} s, 450 mm in {second_time * 1000:.1f} ms; 20 mm still builds; "
            f"Clamp Size: {limit['applied_distance']:.1f} mm searched in {search_time:.1f} s, "
            f"again from 1500 mm in {again_time:.2f} s")


@case("Dragging a fillet or chamfer on a body with 120 chamfered cutouts reuses the body's mesh: same B-rep, closed mesh")
def _():
    import collections

    brep = CUTOUT_ARRAY.read_text()
    edges = [edge for loop in cutout_edges(brep) for edge in loop]
    body = engine.run({**RES, "action": "CHAMFER", "brep": brep, "edge": edges[0], "edges": edges, "distance": 30.0,
                       "brep_only": True})["brep"]
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.GCPnts import GCPnts_AbscissaPoint
    from OCP.BRepAdaptor import BRepAdaptor_Curve

    shape = engine.read_shape(body)
    # The longest edge of the body: a single-edge blend far from the cutouts.
    lengths = [(GCPnts_AbscissaPoint.Length_s(BRepAdaptor_Curve(engine.shape_cast("Edge")(edge))), number)
               for number, edge in enumerate(engine.unique_shapes(shape, TopAbs_EDGE), 1)]

    def closed(result):
        sides = collections.Counter(tuple(sorted(pair)) for a, b, c in result["triangles"]
                                    for pair in ((a, b), (b, c), (c, a)))
        return all(count == 2 for count in sides.values())

    out = []
    try:
        for action, sizes in (("FILLET", (400.0, 410.0, 420.0)), ("CHAMFER", (100.0, 110.0, 120.0))):
            edge = next(number for _, number in sorted(lengths, reverse=True)
                        if "error" not in _try({**RES, "action": action, "brep": body, "edge": number,
                                                           "distance": sizes[0], "brep_only": True}))
            plain = {}
            for size in sizes:
                started = time.perf_counter()
                plain[size] = engine.run({**RES, "action": action, "brep": body, "edge": edge, "distance": size})
                plain_time = time.perf_counter() - started
            engine._worker_mode = True
            for size in sizes:
                started = time.perf_counter()
                dragged = engine.run({**RES, "action": action, "brep": body, "edge": edge, "distance": size})
                drag_time = time.perf_counter() - started
                assert dragged["brep"] == plain[size]["brep"], (action, size, "the reused mesh changed the B-rep")
                # The kept faces carry the source's relaxed mesh (relax_faces), a fresh build relaxes them
                # after the new blend's edge points: close, not equal.
                assert abs(len(dragged["triangles"]) - len(plain[size]["triangles"])) <= 0.08 * len(
                    plain[size]["triangles"]), (action, size, len(dragged["triangles"]), len(plain[size]["triangles"]))
                assert closed(dragged), (action, size, "open mesh")
            engine._worker_mode = False
            # The third request of the drag runs on the kept mesh: the faces of 120 chamfers are not meshed again.
            assert drag_time < plain_time * 0.8, (action, drag_time, plain_time)
            out.append(f"{action} edge {edge}: {plain_time:.2f} -> {drag_time:.2f} s")
    finally:
        engine._worker_mode = False
        engine._meshed_sources.clear()
        engine._seen_sources.clear()
    return "; ".join(out)


@case("Similar Edges on a cutout array: one edge, and the same edge group on every cutout")
def _():
    brep = CUTOUT_ARRAY.read_text()
    loops = cutout_edges(brep)
    first = loops[0]

    def similar(edges):
        return set(engine.run({"action": "MATCH_TOPOLOGY", "brep": brep, "mode": "SIMILAR_EDGES",
                               "index": edges[0], "edges": edges})["indices"])

    one = similar([first[0]])
    # Two sides of each square opening run along the cylinder, two around it.
    assert len(one) == 60 and one <= {edge for loop in loops for edge in loop}, sorted(one)
    pair = similar(first[:2])
    assert len(pair) == 60 and all(len(pair & set(loop)) == 2 for loop in loops), sorted(pair)
    # An opening edge together with an edge inside the same pocket: exactly two per pocket.
    profiles, _ = engine.edge_profiles(engine.read_shape(brep))
    wall = next(face for face in profiles[first[0]]["faces"]
                if not any(face in profiles[edge]["faces"] for edge in first[1:]))
    inside = next(number for number, profile in profiles.items()
                  if wall in profile["faces"] and number not in first)
    mixed = similar([first[0], inside])
    assert len(mixed) == 60 and len(mixed & one) == 30 and len(mixed - one) == 30, (len(mixed), len(mixed & one))
    return f"one edge -> {len(one)}, opening pair -> {len(pair)}, opening + pocket edge -> {len(mixed)}"


@case("Preview lists cutout contours for Alt-click loop selection")
def _():
    brep = CUTOUT_ARRAY.read_text()
    result = call({"action": "PREVIEW", "brep": brep})
    loops = {tuple(loop) for loop in result["inner_loops"]}
    assert loops == {tuple(loop) for loop in cutout_edges(brep)}, len(loops)
    return f"{len(loops)} cutout loops"


@case("Preview meshes fillet bands on cutouts as a watertight grid, at large size and High quality")
def _():
    from collections import Counter

    brep = CUTOUT_ARRAY.read_text()
    edges = [edge for loop in cutout_edges(brep) for edge in loop]
    filleted = engine.run({**RES, "action": "FILLET", "brep": brep, "edge": edges[0], "edges": edges,
                           "profile": "ROUND", "distance": 50.0})["brep"]
    report = []
    # Band edges turn at most 3.6 deg (Medium) / 1.4 deg (High), BAND_TURN: Medium ~23k, High ~70k.
    for quality, (deflection, angle, limit) in {"Medium": (0.1, 0.25, 27_000), "High": (0.02, 0.10, 95_000)}.items():
        started = time.perf_counter()
        result = engine.run({"action": "PREVIEW", "brep": filleted, "deflection": deflection,
                             "angular_deflection": angle, "adaptive": True})
        seconds = time.perf_counter() - started
        links = Counter()
        for triangle in result["triangles"]:
            for a, b in ((triangle[0], triangle[1]), (triangle[1], triangle[2]), (triangle[2], triangle[0])):
                links[min(a, b), max(a, b)] += 1
        open_edges = sum(count != 2 for count in links.values())
        # BRepMesh scattered random points over every band: 24k triangles at Medium, 280k at High.
        assert len(result["triangles"]) < limit, (quality, len(result["triangles"]))
        assert open_edges == 0, (quality, open_edges)
        assert seconds < TIME_BUDGET, (quality, seconds)
        report.append(f"{quality} {len(result['triangles'])} tris {seconds:.1f} s")
    return ", ".join(report) + ", closed"


@case("Preview meshes a fillet ring around a round hole in a curved panel as a grid across its seam")
def _():
    from collections import Counter

    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.GeomAbs import GeomAbs_Line
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    k = 10   # a metre-sized panel
    outer = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, -150 * k, 0), gp_Dir(0, 1, 0)), 1000 * k, 300 * k).Shape()
    inner = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, -200 * k, 0), gp_Dir(0, 1, 0)), 980 * k, 400 * k).Shape()
    block = BRepPrimAPI_MakeBox(gp_Pnt(-300 * k, -150 * k, 800 * k), 600 * k, 300 * k, 300 * k).Shape()
    panel = BRepAlgoAPI_Common(BRepAlgoAPI_Cut(outer, inner).Shape(), block).Shape()
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(120 * k, 0, 900 * k), gp_Dir(0, 0, 1)), 50 * k, 200 * k).Shape()
    panel = BRepAlgoAPI_Cut(panel, hole).Shape()
    fillet = BRepFilletAPI_MakeFillet(panel)
    for item in engine.unique_shapes(panel, TopAbs_EDGE):
        edge = engine.shape_cast("Edge")(item)
        curve = BRepAdaptor_Curve(edge)
        middle = curve.Value((curve.FirstParameter() + curve.LastParameter()) / 2)
        if curve.GetType() != GeomAbs_Line and abs(middle.X() - 120 * k) < 60 * k and middle.Z() > 980 * k:
            fillet.Add(15.0 * k, edge)
    request = {"action": "PREVIEW", "brep": engine.pack_shape(fillet.Shape()), "adaptive": True}
    gridded = call(request)
    keep = engine.grid_quad_faces
    engine.grid_quad_faces = lambda *args, **kwargs: []
    try:
        plain = call(request)
    finally:
        engine.grid_quad_faces = keep
    ring = gridded["surface_types"].index("BSplineSurface") + 1
    links = Counter()
    for triangle in gridded["triangles"]:
        for a, b in ((triangle[0], triangle[1]), (triangle[1], triangle[2]), (triangle[2], triangle[0])):
            links[min(a, b), max(a, b)] += 1
    assert all(count == 2 for count in links.values()), "open preview edges"
    counts = [sum(face == ring for face in result["face_indices"]) for result in (gridded, plain)]
    assert counts[0] < counts[1], counts
    return f"ring {counts[1]} -> {counts[0]} tris, closed"


IDENTITY = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]


def offset(brep, **settings):
    return call({"action": "OFFSET_CURVE", "kind": "OFFSET_CURVE", "brep": brep, "matrix": IDENTITY,
                 "inverse": IDENTITY, "normal": [0, 0, 1], "corners": "ROUND", **settings})


def faces(result):
    return len(set(result["face_indices"]))


@case("OFFSET In Face: inset box face, round and sharp")
def _():
    brep = box(20, 20, 10)["brep"]
    counts = [faces(offset(brep, face=6, mode="FACE", distance=-2, corners=c)) for c in ("ROUND", "SHARP")]
    assert counts == [7, 7], counts
    return f"faces {counts}"


@case("OFFSET Along Body: split box at shifted section")
def _():
    result = offset(box(20, 20, 10)["brep"], face=6, mode="SECTION", distance=-2)
    assert faces(result) == 10, faces(result)
    return f"faces {faces(result)}"


@case("OFFSET Along Body both ways: -2 section, +2 inset in face")
def _():
    brep = box(20, 20, 10)["brep"]
    out = []
    for distance, expected in ((-2, 10), (2, 7)):
        result = offset(brep, face=6, mode="SECTION", distance=distance)
        assert faces(result) == expected, (distance, faces(result))
        out.append(f"{distance:+}: faces {faces(result)}")
    # cylinder caps used to need opposite signs for an inset; both caps must inset at +2 now
    cylinder = call({"action": "PRIMITIVE", "primitive": "CYLINDER", "dimensions": [10, 10],
                     "start_mm": 0.0, "centered": False})["brep"]
    for cap in (2, 3):
        assert faces(offset(cylinder, face=cap, mode="SECTION", distance=2)) == 4
    return "; ".join(out) + "; cylinder caps OK"


@case("BOOLEAN Cut by a cylinder flush with a box face leaves no sliver, at small and large size")
def _():
    from OCP.TopAbs import TopAbs_FACE

    out = []
    for size in (20, 2000):
        base = box(size, size, size / 2)["brep"]
        cylinder = call({"action": "PRIMITIVE", "primitive": "CYLINDER", "dimensions": [size * .4, size * 2],
                         "start_mm": 0.0, "centered": False})["brep"]
        identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
        counts = []
        # The cylinder's end sits on the box's y = 0 face, a float32 step inside, exactly on it, or outside.
        for gap in (size * 1e-7, 0.0, -size * 1e-7, size * 6e-8):
            placed = [[1, 0, 0, size], [0, 0, 1, gap], [0, -1, 0, size / 2]]
            result = call({"action": "BOOLEAN", "kind": "CUT", "check_cut_overlap": True, "cut_phase": 0.0,
                           "operands": [{"brep": base, "matrix": identity},
                                        {"brep": cylinder, "matrix": placed, "cylinder": True}]})
            counts.append(engine.shape_index(engine.read_shape(result["brep"]), TopAbs_FACE).Extent())
        assert len(set(counts)) == 1 and counts[0] == 7, (size, counts)
        out.append(f"{size} mm: {counts[0]} faces")
    return "; ".join(out)


@case("BOOLEAN Cut by a Surface Array of 20 cylinders sunk into a large filleted body cuts every hole")
def _():
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cylinder

    # A user's 10 m body with a concave scoop (face 7). A blanket fuzzy value of 1e-6 x the coordinates
    # (8e-3 mm here) made OCCT keep 7 of the 20 holes.
    body = (Path(__file__).with_name("data") / "fillet_scoop.brep64").read_text()
    identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
    cylinder = call({"action": "PRIMITIVE", "primitive": "CYLINDER", "dimensions": [300, 1500],
                     "start_mm": 0.0, "centered": False})["brep"]
    array = call({"action": "SURFACE_ARRAY", "source": {"brep": cylinder, "matrix": identity},
                  "target": {"brep": body, "matrix": identity},
                  "settings": {"kind": "SURFACE", "face": 7, "columns": 5, "rows": 4, "align": True,
                               "normal_offset": -400, "margin_u": 10, "margin_v": 10}})["brep"]
    result = call({"action": "BOOLEAN", "kind": "CUT", "check_cut_overlap": True, "cut_phase": 0.0,
                   "operands": [{"brep": body, "matrix": identity}, {"brep": array, "matrix": identity}]})
    holes = sum(BRepAdaptor_Surface(face).GetType() == GeomAbs_Cylinder
                for face in engine.shape_faces(engine.read_shape(result["brep"]))) - 1
    assert holes == 20, holes
    return f"{holes} holes"


@case("OFFSET In Face: closed edge chain")
def _():
    result = offset(box(20, 20, 10)["brep"], edges=[1, 2, 3, 4], edge=1, mode="FACE", distance=-2)
    return f"faces {faces(result)}"


@case("OFFSET too large is rejected")
def _():
    try:
        offset(box(20, 20, 10)["brep"], face=6, mode="FACE", distance=-30)
    except Exception as error:
        return f"rejected: {error}"
    raise AssertionError("30 mm inset on a 20 mm face was accepted")


def open_box_shell():
    """20 x 20 x 10 mm box without its top face, as a packed open shell."""
    from OCP.BRep import BRep_Builder
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.GProp import GProp_GProps
    from OCP.TopoDS import TopoDS_Shell

    def centre_z(face):
        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, props)
        return props.CentreOfMass().Z()

    faces = list(engine.shape_faces(BRepPrimAPI_MakeBox(20, 20, 10).Shape()))
    top = max(map(centre_z, faces))
    builder, shell = BRep_Builder(), TopoDS_Shell()
    builder.MakeShell(shell)
    for face in faces:
        if abs(centre_z(face) - top) > 1e-6:
            builder.Add(shell, face)
    return engine.pack_shape(shell)


@case("THICKEN open box keeps exact wall thickness both ways")
def _():
    brep, out = open_box_shell(), []
    # exact volumes: outward 24x24x12 - 20x20x10, inward 20x20x10 - 16x16x8
    for distance, expected in ((2, 2912.0), (-2, 1952.0)):
        shape = engine.thicken_surface({"brep": brep, "matrix": IDENTITY, "inverse": IDENTITY, "distance": distance})
        volume = engine.solid_volume(shape)
        assert abs(volume - expected) < 0.5, (distance, volume, expected)
        out.append(f"{distance:+}: {volume:.1f} mm3")
    return "; ".join(out)


@case("SPIRAL preview is a helix, not a straight line (whole turns)")
def _():
    result = call({"action": "WIRE_PREVIEW", "profile": {"kind": "HELIX", "closed": False,
                                                        "radius": 25, "length": 100, "turns": 4}})
    points = result["edges"][0]
    radii = [(x * x + y * y) ** 0.5 for x, y, _ in points]
    assert len(points) > 50 and min(radii) > 24.9, (len(points), min(radii))
    xs = [x for x, _, _ in points]
    assert max(xs) - min(xs) > 49, "the polyline does not go around the axis"
    return f"{len(points)} points"


def polyline(points, closed):
    count = len(points) if closed else len(points) - 1
    return {"kind": "POLY", "closed": closed,
            "segments": [[points[i], points[(i + 1) % len(points)]] for i in range(count)]}


def pipe(profile, **settings):
    request = {"action": "PIPE", "kind": "PIPE", "profile": profile, "matrix": IDENTITY, "inverse": IDENTITY,
               "normal": [0, 0, 1], "distance": 2.0, **settings}
    return engine.make_pipe(request, {})


LINE = polyline([[0, 0, 0], [0, 0, 50]], False)
SQUARE = {"profile": polyline([[-2, -2, 0], [2, -2, 0], [2, 2, 0], [-2, 2, 0]], True),   # 16 mm2, away from path
          "matrix": [[1, 0, 0, 30], [0, 1, 0, 10], [0, 0, 1, 5]]}


@case("PIPE round / triangle volumes along a line")
def _():
    round_volume = engine.solid_volume(pipe(LINE))
    triangle = engine.solid_volume(pipe(LINE, sides=3))
    assert abs(round_volume - math.pi * 4 * 50) < 0.5, round_volume
    assert abs(triangle - 3 * math.sqrt(3) / 4 * 4 * 50) < 0.5, triangle
    return f"round {round_volume:.1f}, triangle {triangle:.1f} mm3"


@case("PIPE custom closed profile is moved onto the path and twisted")
def _():
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_VERTEX

    def top_corners(shape):
        points = {tuple(round(c, 2) for c in BRep_Tool.Pnt_s(engine.shape_cast("Vertex")(v)).Coord())
                  for v in engine.unique_shapes(shape, TopAbs_VERTEX)}
        return sorted(p for p in points if abs(p[2] - 50) < 1e-6)

    straight = pipe(LINE, shape="CUSTOM", section=SQUARE)
    twisted = pipe(LINE, shape="CUSTOM", section=SQUARE, twist=45)
    for shape in (straight, twisted):
        assert abs(engine.solid_volume(shape) - 800) < 0.5, engine.solid_volume(shape)
    assert top_corners(straight) == [(-2, -2, 50), (-2, 2, 50), (2, -2, 50), (2, 2, 50)], top_corners(straight)
    assert top_corners(twisted) == [(-2.83, 0, 50), (0, -2.83, 50), (0, 2.83, 50), (2.83, 0, 50)], top_corners(twisted)
    helix = {"kind": "HELIX", "closed": False, "radius": 20, "length": 60, "turns": 3}
    swept = engine.solid_volume(pipe(helix, shape="CUSTOM", section=SQUARE, rotation=15, twist=360))
    expected = 16 * 3 * math.hypot(math.tau * 20, 20)
    assert abs(swept - expected) < expected * 0.01, (swept, expected)
    return f"800 mm3 straight and twisted; helix {swept:.0f} mm3"


@case("PIPE custom profile must be closed")
def _():
    try:
        pipe(LINE, shape="CUSTOM", section={"profile": polyline([[0, 0, 0], [3, 0, 0], [3, 3, 0]], False),
                                            "matrix": IDENTITY})
    except ValueError as error:
        return f"rejected: {error}"
    raise AssertionError("an open custom profile was accepted")


def coil_sections(shape):
    """Width x height of the pipe's cut by the half plane y=0, x>0, one entry per coil."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Section
    from OCP.BRepBndLib import BRepBndLib
    from OCP.Bnd import Bnd_Box
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.gp import gp_Dir, gp_Pln, gp_Pnt

    cut = BRepAlgoAPI_Section(shape, gp_Pln(gp_Pnt(0, 0, 0), gp_Dir(0, 1, 0))).Shape()
    coils = {}
    for edge in engine.unique_shapes(cut, TopAbs_EDGE):
        bounds = Bnd_Box()
        BRepBndLib.Add_s(edge, bounds)
        low, high = bounds.CornerMin().Coord(), bounds.CornerMax().Coord()
        if low[0] > 0:
            coils.setdefault(round((low[2] + high[2]) / 40), []).extend((low, high))
    return [tuple(round(max(p[i] for p in points) - min(p[i] for p in points), 1) for i in (0, 2))
            for _, points in sorted(coils.items())][1:-1]   # the first and last coil are cut by the ends


@case("PIPE on a long spiral keeps the profile facing the axis on every coil")
def _():
    helix = {"kind": "HELIX", "closed": False, "radius": 40, "length": 260, "turns": 13}
    ribbon = {"profile": polyline([[-4, -.5, 0], [4, -.5, 0], [4, .5, 0], [-4, .5, 0]], True),
              "matrix": [[1, 0, 0, 50], [0, 1, 0, 0], [0, 0, 1, 0]]}
    out = []
    for name, settings in (("ribbon", {"shape": "CUSTOM", "section": ribbon}),
                           ("square", {"shape": "POLYGON", "sides": 4})):
        sections = coil_sections(pipe(helix, **settings))
        assert len(sections) >= 10 and len(set(sections)) == 1, (name, sections)
        out.append(f"{name} {sections[0][0]} x {sections[0][1]} on {len(sections)} coils")
    twisted = coil_sections(pipe(helix, shape="CUSTOM", section=ribbon, twist=90 * 13))
    assert len(set(twisted)) > 1, twisted   # twist still turns it
    return "; ".join(out)


@case("SPIRAL tapered: even cone is exact, partial taper and widening stay smooth (no start loop)")
def _():
    from OCP.BRepAdaptor import BRepAdaptor_CompCurve

    out = []
    for end, taper in ((1, 0), (1, 8), (1, 3.2), (120, 8), (120, 2)):
        profile = {"radius": 50, "end_radius": end, "taper_turns": taper, "length": 200, "turns": 8}
        curve = BRepAdaptor_CompCurve(engine.make_helix(profile))
        first, last = curve.FirstParameter(), curve.LastParameter()
        worst = 0.0
        for index in range(2001):
            point = curve.Value(first + (last - first) * index / 2000)
            expected = engine.helix_radius(profile, min(max(point.Z() / 200, 0), 1))
            worst = max(worst, abs(math.hypot(point.X(), point.Y()) - expected))
        assert worst < .01, (end, taper, worst)
        out.append(f"{end}/{taper}: {worst:.4f} mm")
    return "; ".join(out)


@case("CURVE_CUT Imprint: a curve draws edges on the near faces only, body stays whole")
def _():
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE

    body = engine.pack_shape(BRepPrimAPI_MakeBox(100, 100, 100).Shape())
    facing = [[1, 0, 0, 0], [0, 0, -1, -20], [0, 1, 0, 0]]   # sketch plane in front of the y = 0 face
    out = []
    for label, profile, faces, edges in (
            ("line across", {"kind": "POLY", "closed": False, "segments": [[[-10, 50, 0], [110, 50, 0]]]}, 7, 15),
            ("short line", {"kind": "POLY", "closed": False, "segments": [[[20, 20, 0], [60, 50, 0]]]}, 6, 13),
            ("circle", {"kind": "CIRCLE", "radius": 30}, 7, 15)):
        result = call({"action": "CURVE_CUT", "mode": "IMPRINT", "brep": body,
                       "cutter": {"profile": profile, "matrix": facing}})
        assert len(result["pieces"]) == 1 and result["pieces"][0]["solid"]
        shape = engine.read_shape(result["pieces"][0]["brep"])
        got = len(engine.unique_shapes(shape, TopAbs_FACE)), len(engine.unique_shapes(shape, TopAbs_EDGE))
        assert got == (faces, edges), (label, got)
        out.append(f"{label}: {got[0]} faces, {got[1]} edges")
    return "; ".join(out)


def face_area(face):
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    return props.Mass()


@case("EXTRUDE_FACE on a curved face imprinted on a cylinder: boss outward, pocket inward, new body")
def _():
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.TopAbs import TopAbs_FACE
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    # A 1000 mm long cylinder of radius 300 along X, with a circle imprinted on its top (+Z) side.
    body = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0)), 300, 1000).Shape()
    result = call({"action": "CURVE_CUT", "mode": "IMPRINT", "brep": engine.pack_shape(body),
                   "cutter": {"profile": {"kind": "CIRCLE", "radius": 120},
                              "matrix": [[1, 0, 0, 500], [0, 1, 0, 0], [0, 0, 1, 400]]}})
    brep = result["pieces"][0]["brep"]
    shape = engine.read_shape(brep)
    volume = engine.solid_volume(shape)
    patch = min(range(1, len(engine.unique_shapes(shape, TopAbs_FACE)) + 1),
                key=lambda index: face_area(engine.face_at(shape, index)))
    normal = engine.extrusion_normal(engine.face_at(shape, patch))
    assert normal.Z() > 0.999, (normal.X(), normal.Y(), normal.Z())
    boss = engine.solid_volume(engine.read_shape(call({"action": "EXTRUDE_FACE", "brep": brep, "face": patch,
                                                       "distance": 80, "along_normal": True, "join": True})["brep"]))
    pocket = engine.solid_volume(engine.read_shape(call({"action": "EXTRUDE_FACE", "brep": brep, "face": patch,
                                                         "distance": -60, "along_normal": True, "join": True})["brep"]))
    alone = call({"action": "EXTRUDE_FACE", "brep": brep, "face": patch, "distance": 50, "along_normal": True})
    assert boss > volume and pocket < volume and engine.solid_volume(engine.read_shape(alone["brep"])) > 0
    return f"normal +Z, boss +{boss - volume:,.0f}, pocket -{volume - pocket:,.0f} mm3"


@case("CURVE_CUT on an open surface: split into pieces, hole by a closed curve, imprint")
def _():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Geom import Geom_CylindricalSurface
    from OCP.TopAbs import TopAbs_FACE
    from OCP.gp import gp_Ax3, gp_Dir, gp_Pnt

    sheet = Geom_CylindricalSurface(gp_Ax3(gp_Pnt(0, 0, -60), gp_Dir(1, 0, 0), gp_Dir(0, 0, 1)), 100)
    body = engine.pack_shape(BRepBuilderAPI_MakeFace(sheet, -0.8, 0.8, 0, 100, 1e-6).Face())

    def cut(mode, profile, x=0):
        result = call({"action": "CURVE_CUT", "mode": mode, "brep": body,
                       "cutter": {"profile": profile, "matrix": [[1, 0, 0, x], [0, 1, 0, 0], [0, 0, 1, 80]]}})
        assert not any(piece["solid"] for piece in result["pieces"])
        return [len(engine.unique_shapes(engine.read_shape(piece["brep"]), TopAbs_FACE)) for piece in result["pieces"]]

    split = cut("SPLIT", {"kind": "POLY", "closed": False, "segments": [[[50, -100, 0], [50, 100, 0]]]})
    hole = cut("CUT", {"kind": "CIRCLE", "radius": 20}, x=50)
    imprint = cut("IMPRINT", {"kind": "POLY", "closed": False, "segments": [[[20, -10, 0], [70, 30, 0]]]})
    assert split == [1, 1] and hole == [1] and imprint == [1], (split, hole, imprint)
    return f"split {split}, hole {hole}, imprint {imprint}"


@case("PIPE on partly tapered spirals (narrowing and widening) builds up to the clamp limit")
def _():
    out = []
    for end, taper in ((25, 5), (90, 4.8), (2, 3)):
        profile = {"kind": "HELIX", "radius": 70, "end_radius": end, "turns": 10, "taper_turns": taper, "length": 400}
        result = call({"action": "PIPE", "profile": profile, "matrix": IDENTITY, "inverse": IDENTITY,
                       "distance": 500, "clamp": True})
        assert result.get("brep"), end
        out.append(f"{end} mm end: {result['applied_distance']:.3g} mm")
    return "; ".join(out)


@case("SPLIT_CURVE cuts open curves in two, at corners too, and opens a closed curve")
def _():
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    def lengths(profile, point):
        result = []
        for wire in call({"action": "SPLIT_CURVE", "profile": profile, "point": point})["wires"]:
            props = GProp_GProps()
            BRepGProp.LinearProperties_s(engine.read_shape(wire["brep"]), props)
            result.append(round(props.Mass(), 2))
        return result

    corner = {"kind": "POLY", "closed": False, "segments": [[[0, 0, 0], [100, 0, 0]], [[100, 0, 0], [100, 50, 0]]]}
    assert lengths(corner, [30, 1, 0]) == [120.0, 30.0]
    assert lengths(corner, [100, 0, 0]) == [100.0, 50.0]
    assert lengths({"kind": "CIRCLE", "radius": 10, "closed": True}, [0, 10, 0]) == [62.83]
    try:
        lengths(corner, [0, 0, 0])
    except ValueError:
        pass
    else:
        raise AssertionError("a split at the end must be refused")
    return "line 120 + 30, corner 100 + 50, circle opened, end refused"


@case("PREVIEW budget: big spiral pipe and a too-fine tolerance stay light")
def _():
    helix = {"kind": "HELIX", "closed": False, "radius": 1379, "length": 1227, "turns": 10}
    big = call({"action": "PIPE", "kind": "PIPE", "profile": helix, "matrix": IDENTITY, "inverse": IDENTITY,
                "normal": [0, 0, 1], "distance": 50.0})
    # Before the budget, this sphere at 0.001 mm made a multi-million-triangle preview.
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeSphere

    out = [f"pipe {len(big['triangles'])} tris"]
    for quality, angle in (("Low", .55), ("Medium", .25), ("High", .10)):
        started = time.perf_counter()
        fine = engine.preview(BRepPrimAPI_MakeSphere(500).Shape(), 0.001, angle)
        seconds = time.perf_counter() - started
        assert len(fine["triangles"]) <= engine.triangle_budget(angle), (quality, len(fine["triangles"]))
        assert seconds <= TIME_BUDGET, (quality, seconds)
        out.append(f"{quality} 0.001 mm sphere {len(fine['triangles'])} tris {seconds:.1f} s")
    return "; ".join(out)


def scaled_section(section, factor):
    segments = [[[value * factor for value in point] for point in segment] for segment in section["profile"]["segments"]]
    return {**section, "profile": {**section["profile"], "segments": segments}}


def refit_net(brep, face, refit):
    return engine.run({"action": "SURFACE_CONTROL_NET", "brep": brep, "face": face, "refit": refit})


def refit_edit(brep, face, refit, offsets=()):
    net = refit_net(brep, face, refit)
    size = [len(net["poles"]), len(net["poles"][0])]
    return net, call({"action": "EDIT_SURFACE", "brep": brep, "face": face, "refit": refit, "size": size,
                      "offsets": list(offsets)})


@case("Edit Surface refit: sheet, box top and fillet face with Degree/Spans/Continuity/Flatness/Weight")
def _():
    out = []
    sheet = call({"action": "LOFT", "sections": [wavy_section(x, z, b) for x, z, b in
                                                  ((-60, 0, 20), (0, 10, 35), (60, 0, 10))]})
    faces = len(list(engine.shape_faces(engine.read_shape(sheet["brep"]))))
    original = engine.run({"action": "SURFACE_CONTROL_NET", "brep": sheet["brep"], "face": 1})
    for continuity in ("FREE", "G0", "G1", "G2"):
        refit = {"continuity": continuity, "degree": [3, 4], "spans": [5, 3], "flatness": 0.0, "weight": 1.0}
        net, result = refit_edit(sheet["brep"], 1, refit, [(2, 2, (0, 0, 5))])
        assert (len(net["poles"]), len(net["poles"][0])) == (8, 7), continuity
        assert not result["solid"]
    # Corners are exact with G0, and Free is the plain least-squares fit.
    corners = lambda poles: [poles[0][0], poles[0][-1], poles[-1][0], poles[-1][-1]]
    g0 = refit_net(sheet["brep"], 1, {"continuity": "G0", "degree": [3, 3], "spans": [6, 6]})
    for a, b in zip(corners(g0["poles"]), corners(original["poles"])):
        assert math.dist(a, b) < 1e-6, (a, b)
    # Flatness pulls the inner poles toward a fairer net: their second differences shrink.
    def bend(poles):
        return sum(math.dist([2 * b - a - c for a, b, c in zip(*row[i:i + 3])], [0, 0, 0])
                   for row in poles[1:-1] for i in range(len(row) - 2))
    flat = refit_net(sheet["brep"], 1, {"continuity": "G0", "degree": [3, 3], "spans": [6, 6], "flatness": 1.0})
    assert bend(flat["poles"]) < bend(g0["poles"]) * 0.8, (bend(flat["poles"]), bend(g0["poles"]))
    out.append(f"sheet ({faces} face) 8x7 net all continuities, flatness bend {bend(flat['poles']):.0f} < "
               f"{bend(g0['poles']):.0f}")

    # Box top: refit to several spans and move a corner; the side walls must follow the multi-span edges.
    solid = box(12, 10, 5)
    net, result = refit_edit(solid["brep"], 1, {"continuity": "G0", "degree": [3, 3], "spans": [3, 4]},
                             [(0, 0, (0, 0, 2)), (2, 3, (0, 0, -1))])
    assert result["solid"], "box top refit opened the solid"
    _, weighted = refit_edit(solid["brep"], 1, {"degree": [3, 3], "spans": [2, 2], "weight": 3.0},
                             [(2, 2, (0, 0, 2))])
    assert weighted["solid"]
    # Many spans (more poles than a Bezier wall could take) still close the box.
    _, dense = refit_edit(solid["brep"], 1, {"degree": [3, 3], "spans": [30, 30]}, [(15, 15, (0, 0, 1))])
    assert dense["solid"]
    out.append("box top 6x7 corner moved, weighted, 33x33 solid")

    # A fillet face sits between other faces: a fine refit sews back, a too-coarse one is refused.
    fillet = call({"action": "FILLET", "brep": box()["brep"], "edge": 1, "distance": 2.0})
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cylinder

    curved = next(index for index, face in enumerate(engine.shape_faces(engine.read_shape(fillet["brep"])), 1)
                  if BRepAdaptor_Surface(face).GetType() == GeomAbs_Cylinder)
    net, result = refit_edit(fillet["brep"], curved, {"continuity": "G1", "degree": [3, 3], "spans": [4, 4]},
                             [(3, 3, (0.1, 0.1, 0.1))])
    assert result["solid"] and net["keep_boundary"], "the refit fillet face did not sew back into the solid"
    try:
        refit_edit(fillet["brep"], curved, {"continuity": "G1", "degree": [3, 3], "spans": [1, 1]})
    except ValueError as error:
        assert "spans" in str(error), error
    else:
        raise AssertionError("a refit far off the neighbouring faces was accepted")
    out.append(f"fillet face {curved} G1 4x4 spans sewn (edges within {net['deviation']:.1e} mm)")

    # Large size: a metre-sized sheet refit to a dense net stays within the preview budget.
    big = call({"action": "LOFT", "sections": [scaled_section(wavy_section(x, z, b), 10) for x, z, b in
                                                ((-60, 0, 20), (0, 10, 35), (60, 0, 10))]})
    started = time.perf_counter()
    _, dense = refit_edit(big["brep"], 1, {"continuity": "G2", "degree": [5, 5], "spans": [32, 32]},
                          [(18, 18, (0, 0, 200))])
    out.append(f"big sheet 37x37 G2 {len(dense['triangles'])} tris {time.perf_counter() - started:.1f} s")
    return "; ".join(out)


IDENTITY3 = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]


def line_curve(a, b):
    return {"profile": {"kind": "POLY", "closed": False, "segments": [[list(a), list(b)]]}, "matrix": IDENTITY3}


def bridge(first, second, **ends):
    """`ends` holds per-end settings as pairs, e.g. continuity=("G1", "G2")."""
    items = [dict(first), dict(second)]
    for key, values in ends.items():
        for item, value in zip(items, values):
            item[key] = value
    return call({"action": "BRIDGE_CURVE", "ends": items, "samples": True})


def bridge_derivatives(result, at):
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.gp import gp_Pnt, gp_Vec

    wire = engine.make_wire(result["profile"])
    curve = BRepAdaptor_Curve(engine.shape_cast("Edge")(engine.unique_shapes(wire, TopAbs_EDGE)[0]))
    point, d1, d2 = gp_Pnt(), gp_Vec(), gp_Vec()
    curve.D2(curve.FirstParameter() if at == 0 else curve.LastParameter(), point, d1, d2)
    return [point.X(), point.Y(), point.Z()], [d1.X(), d1.Y(), d1.Z()], [d2.X(), d2.Y(), d2.Z()]


def curvature(d1, d2):
    return engine._norm(engine._cross(d1, d2)) / engine._norm(d1) ** 3


@case("Bridge curve G0/G1/G2 between curve ends, tension and flip")
def bridge_curve_ends():
    out = []
    a, b = line_curve((0, 0, 0), (10, 0, 0)), line_curve((20, 10, 5), (30, 10, 5))
    result = bridge(a, b)
    assert result["positions"] == [1.0, 0.0], result["positions"]
    assert result["degree"] == 3
    point, d1, _ = bridge_derivatives(result, 0)
    assert engine._norm(engine._sub(point, [10, 0, 0])) < 1e-6
    assert engine._unit(d1)[0] > 0.999999, d1   # continues line A along +X
    point, d1, _ = bridge_derivatives(result, 1)
    assert engine._norm(engine._sub(point, [20, 10, 5])) < 1e-6
    assert engine._unit(d1)[0] > 0.999999, d1   # arrives into line B along +X
    out.append("G1-G1 cubic tangent both ends")
    assert bridge(a, b, continuity=("G0", "G0"))["degree"] == 1
    assert bridge(a, b, continuity=("G2", "G0"))["degree"] == 3
    # Tension pushes the inner pole out along the tangent.
    near = bridge(a, b, tension=(0.5, 1.0))["profile"]["poles"][1]
    far = bridge(a, b, tension=(2.0, 1.0))["profile"]["poles"][1]
    assert far[0] > near[0] > 10, (near, far)
    flipped = bridge(a, b, flip=(True, False))
    assert engine._unit(bridge_derivatives(flipped, 0)[1])[0] < -0.999999
    # Picked positions are kept; a point inside a curve heads toward the other end.
    middle = bridge(a, b, position=(0.5, 0.0))
    assert engine._norm(engine._sub(bridge_derivatives(middle, 0)[0], [5, 0, 0])) < 1e-6
    out.append("G0 line, tension, flip, inner position")

    # G2: an arc's curvature carries into the bridge.
    radius = 20.0
    arc = {"profile": {"kind": "ARC", "closed": False, "segments": [[
        [radius, 0, 0], [radius * math.cos(math.pi / 4), radius * math.sin(math.pi / 4), 0], [0, radius, 0]]]},
        "matrix": IDENTITY3}
    target = line_curve((-30, 40, 0), (-40, 40, 0))
    result = bridge(arc, target, continuity=("G2", "G2"))
    assert result["degree"] == 5
    at = 0 if result["positions"][0] else 1
    point, d1, d2 = bridge_derivatives(result, 0)
    assert abs(curvature(d1, d2) - 1 / radius) < 1e-6, curvature(d1, d2)
    _, d1, d2 = bridge_derivatives(result, 1)
    assert curvature(d1, d2) < 1e-6, "a line end must leave the G2 bridge straight"
    out.append(f"G2 arc curvature 1/{radius:g} kept")
    assert len(result["samples"]) == 2 and len(result["samples"][0]) > 10
    return "; ".join(out)


@case("Bridge curve inner points keep G0/G1/G2 ends and tension")
def bridge_inner_points():
    out = []
    a, b = line_curve((0, 0, 0), (10, 0, 0)), line_curve((20, 10, 5), (30, 10, 5))
    for modes in (("G0", "G0"), ("G1", "G0"), ("G1", "G1"), ("G2", "G2"), ("G2", "G1")):
        plain = bridge(a, b, continuity=modes, tension=(1.5, 0.7))
        for count in (1, 2, 5):
            same = call({"action": "BRIDGE_CURVE", "points": count, "ends": [
                {**a, "continuity": modes[0], "tension": 1.5}, {**b, "continuity": modes[1], "tension": 0.7}]})
            assert len(same["inner_points"]) == count, (modes, count, len(same["inner_points"]))
            # Unmoved inner points leave the curve as it was.
            for at in (0, 1):
                p0, d0, s0 = bridge_derivatives(plain, at)
                p1, d1, s1 = bridge_derivatives(same, at)
                assert engine._norm(engine._sub(p0, p1)) < 1e-7
            offsets = [[0, 0, 4 * (index + 1)] for index in range(count)]
            moved = call({"action": "BRIDGE_CURVE", "points": count, "offsets": offsets, "ends": [
                {**a, "continuity": modes[0], "tension": 1.5}, {**b, "continuity": modes[1], "tension": 0.7}]})
            assert moved["profile"]["poles"] != same["profile"]["poles"]
            for at, mode in zip((0, 1), modes):
                p0, d0, s0 = bridge_derivatives(plain, at)
                p1, d1, s1 = bridge_derivatives(moved, at)
                assert engine._norm(engine._sub(p0, p1)) < 1e-7, "an end moved"
                if mode != "G0":
                    assert engine._norm(engine._cross(engine._unit(d0), engine._unit(d1))) < 1e-7, (modes, count, "tangent")
                    assert engine._dot(d0, d1) > 0
                if mode == "G2":
                    assert abs(curvature(d0, s0) - curvature(d1, s1)) < 1e-7, (modes, count, "curvature")
        out.append("-".join(modes))
    return "ends kept with 1/2/5 moved points: " + ", ".join(out)


@case("Bridge curve leaves a surface edge across its face, at large size")
def bridge_surface_edge():
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.TopAbs import TopAbs_EDGE

    out = []
    for scale in (1, 1000):
        sheet = call({"action": "EXTRUDE", "profile": {"kind": "POLY", "closed": False,
                                                        "segments": [[[0, 0, 0], [10 * scale, 0, 0]]]},
                      "distance": 10 * scale, "direction": [0, 0, 1]})
        shape = engine.read_shape(sheet["brep"])
        edges = engine.shape_index(shape, TopAbs_EDGE)
        top = next(index for index in range(1, edges.Extent() + 1) if all(
            abs(BRepAdaptor_Curve(engine.shape_cast("Edge")(edges.FindKey(index))).Value(t).Z() - 10 * scale) < 1e-6
            for t in (BRepAdaptor_Curve(engine.shape_cast("Edge")(edges.FindKey(index))).FirstParameter(),
                      BRepAdaptor_Curve(engine.shape_cast("Edge")(edges.FindKey(index))).LastParameter())))
        source = {"brep": sheet["brep"], "matrix": IDENTITY3, "edge": top}
        other = line_curve((5 * scale, 10 * scale, 20 * scale), (5 * scale, 20 * scale, 20 * scale))
        result = bridge(source, other, tangent=("FACE", "EDGE"), position=(0.5, 0.0), continuity=("G2", "G1"))
        _, d1, _ = bridge_derivatives(result, 0)
        assert engine._unit(d1)[2] > 0.999999, d1   # leaves the sheet straight up, in its plane
        along = bridge(source, other, tangent=("EDGE", "EDGE"), position=(1.0, 0.0))
        assert abs(engine._unit(bridge_derivatives(along, 0)[1])[2]) < 1e-9
        out.append(f"x{scale}: across face +Z, along edge flat, {len(result['edges'][0])} pts")
    return "; ".join(out)


print("\n===== ENGINE RESULTS")
for row in results:
    print(*row, sep=" | ")
sys.exit(any(row[0] == "FAIL" for row in results))
