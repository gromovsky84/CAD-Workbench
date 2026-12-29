"""Fast geometry tests that call engine.py directly (no Blender).

Usage: vendor/runtime/python.exe tests/test_engine.py
Exit code 0 when every case passes.
"""
import json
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


def hump_sheet(k=10):
    """A Loft through three single-span humps laid along an arc in plan (a user's scene), metre-sized."""
    identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]

    def section(angle, height, tail):
        c, s = math.cos(angle), math.sin(angle)
        points = [(100, 0), (100, height), (100 + tail * 0.4, height * 0.9), (100 + tail, 0)]
        return {"profile": {"kind": "BEZIER", "closed": False,
                            "segments": [[[r * c * k, r * s * k, z * k] for r, z in points]]}, "matrix": identity}
    return call({"action": "LOFT", "sections": [section(0, 30, 90), section(0.5, 25, 70), section(1.0, 35, 50)]})


@case("G2 Loft from the side of a Loft through three curves to an arc, from a user's scene: curvature matches, fast")
def loft_side_g2():
    k = 10
    identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
    from OCP.BRep import BRep_Tool
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.GeomLProp import GeomLProp_SLProps
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp
    from OCP.gp import gp_Pnt, gp_Vec

    def one(points):
        return {"profile": {"kind": "BEZIER", "closed": False, "segments": [[[v * k for v in p] for p in points]]},
                "matrix": identity}
    sheet = call({"action": "LOFT", "sections": [one([(0, 0, 0), (0, 10, 40), (0, 50, 30), (0, 80, 0)]),
                                                 one([(60, 0, 0), (60, 20, 30), (60, 60, 30), (60, 80, 0)]),
                                                 one([(120, 0, 0), (120, 30, 50), (120, 70, 20), (120, 80, 0)])]})
    shape = engine.read_shape(sheet["brep"])
    edges = engine.shape_index(shape, TopAbs_EDGE)
    side = next(i for i in range(1, edges.Extent() + 1)
                if all(abs(BRep_Tool.Pnt_s(v).Y()) < 1 and abs(BRep_Tool.Pnt_s(v).Z()) < 1 for v in
                       (TopExp.FirstVertex_s(engine.shape_cast("Edge")(edges.FindKey(i))),
                        TopExp.LastVertex_s(engine.shape_cast("Edge")(edges.FindKey(i)))))
                and BRep_Tool.Pnt_s(TopExp.FirstVertex_s(engine.shape_cast("Edge")(edges.FindKey(i)))).Distance(
                    BRep_Tool.Pnt_s(TopExp.LastVertex_s(engine.shape_cast("Edge")(edges.FindKey(i))))) > 100)
    arc = one([(0, -80, 0), (40, -80, 20), (90, -80, 15), (120, -80, 0)])
    (old,) = engine.shape_faces(shape)

    def at(face, point):
        surface = BRep_Tool.Surface_s(face)
        u, v = GeomAPI_ProjectPointOnSurf(point, surface).LowerDistanceParameters()
        return GeomLProp_SLProps(surface, u, v, 2, 1e-9)
    out = []
    for tension in (1.0, 0.35):
        started = time.perf_counter()
        result = call({"action": "LOFT", "continuity": ["G2", "G0"], "tension": [tension, 1.0],
                       "sections": [{"brep": sheet["brep"], "matrix": identity, "edge": side}, arc]})
        seconds = time.perf_counter() - started
        assert seconds < 1.5, f"G2 Loft took {seconds:.1f} s"
        (new,) = engine.shape_faces(engine.read_shape(result["brep"]))
        worst_angle = worst_bend = 0.0
        for step in range(1, 20):
            point = gp_Pnt(1200 * step / 20, 0, 0)
            a, b = at(old, point), at(new, point)
            normal = gp_Vec(a.Normal())
            angle = math.degrees(normal.Angle(gp_Vec(b.Normal())))
            worst_angle = max(worst_angle, min(angle, 180 - angle))
            across = normal.Crossed(gp_Vec(1, 0, 0))
            across.Normalize()
            bend_a, bend_b = engine.normal_curvature(a, normal, across), engine.normal_curvature(b, normal, across)
            worst_bend = max(worst_bend, abs(bend_a - bend_b) / max(abs(bend_a), 1e-9))
        assert worst_angle < 0.05, f"tension {tension}: seam turns {worst_angle:.3f} deg"
        assert worst_bend < 0.02, f"tension {tension}: curvature differs by {worst_bend:.1%} across the seam"
        out.append(f"tension {tension}: {seconds:.2f} s, curvature within {worst_bend:.1%}")
    return "; ".join(out)


@case("Loft sheet preview: free edges meet the grid node for node (no fans), at every Preview Quality")
def loft_sheet_edge_grid():
    from collections import Counter
    out = []
    for angle in (0.55, 0.25, 0.10):
        saved = dict(RES)
        RES["angular_deflection"] = angle
        try:
            result = hump_sheet()
        finally:
            RES.clear()
            RES.update(saved)
        triangles = result["triangles"]
        uses = Counter()
        for t in triangles:
            for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                uses[min(a, b), max(a, b)] += 1
        boundary = {edge for edge, count in uses.items() if count == 1}
        on_boundary = {vertex for edge in boundary for vertex in edge}
        fans = Counter()
        for t in triangles:
            for i in range(3):
                a, b, c = t[i], t[(i + 1) % 3], t[(i + 2) % 3]
                if c not in on_boundary and (min(a, b), max(a, b)) in boundary:
                    fans[c] += 1
        assert max(fans.values()) <= 2, f"angle {angle}: an inner node fans onto {max(fans.values())} edge segments"
        out.append(f"{angle}: {len(triangles)} tris")
    return ", ".join(out)


def arc_side_lofts(mode="G1"):
    """A Loft through three humps and a Loft from its straight side to an arc whose ends leave almost along
    the sides (a user's scene: the four corners turn gently), metre-sized."""
    identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp

    def one(points):
        return {"profile": {"kind": "BEZIER", "closed": False, "segments": [[[v * 10 for v in p] for p in points]]},
                "matrix": identity}
    first = call({"action": "LOFT", "sections": [one([(0, 0, 0), (0, 10, 40), (0, 50, 30), (0, 80, 0)]),
                                                 one([(60, 0, 0), (60, 20, 30), (60, 60, 30), (60, 80, 0)]),
                                                 one([(120, 0, 0), (120, 30, 50), (120, 70, 20), (120, 80, 0)])]})
    edges = engine.shape_index(engine.read_shape(first["brep"]), TopAbs_EDGE)
    side = next(i for i in range(1, edges.Extent() + 1) if all(
        abs(BRep_Tool.Pnt_s(v).Y()) < 1 for v in (TopExp.FirstVertex_s(engine.shape_cast("Edge")(edges.FindKey(i))),
                                                  TopExp.LastVertex_s(engine.shape_cast("Edge")(edges.FindKey(i))))))
    arc = one([(0, -80, 0), (0, -120, 15), (120, -120, 15), (120, -80, 0)])
    second = call({"action": "LOFT", "continuity": ["G0", mode], "tension": [1.0, 1.25],
                   "sections": [arc, {"brep": first["brep"], "matrix": identity, "edge": side}]})
    return first, second


@case("G1 Loft to an arc with gently turning corners is meshed as a grid, alone and joined node for node")
def loft_gentle_corners_grid():
    identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
    first, second = arc_side_lofts()
    made = []
    original = engine.grid_quad_faces

    def counted(shape, *args, **kwargs):
        result = original(shape, *args, **kwargs)
        made.append((len(result), len(list(engine.shape_faces(shape)))))
        return result
    engine.grid_quad_faces = counted
    try:
        call({"action": "PREVIEW", "brep": second["brep"], "loft": True})
        alone = made[-1]
        sewn = call({"action": "SEW", "surfaces": [{"brep": first["brep"], "matrix": identity},
                                                   {"brep": second["brep"], "matrix": identity}]})
        joined = made[-1]
    finally:
        engine.grid_quad_faces = original
    assert alone == (1, 1), f"the G1 Loft is not a grid: {alone}"
    assert joined == (2, 2), f"joined faces not both grids: {joined}"
    # Along the joint (y = 0, z = 0) every node is used by both faces' triangles: no fans onto the edge ends.
    vertices, faces = sewn["vertices"], {}
    on_joint = {i for i, v in enumerate(vertices) if abs(v[1]) < 1e-3 and abs(v[2]) < 1e-3}
    for triangle, face in zip(sewn["triangles"], sewn["face_indices"]):
        for vertex in triangle:
            if vertex in on_joint:
                faces.setdefault(vertex, set()).add(face)
    lonely = [v for v, owners in faces.items() if len(owners) < 2]
    assert len(on_joint) > 8 and not lonely, f"{len(on_joint)} joint nodes, {len(lonely)} used by one face only"
    return f"joint {len(on_joint)} nodes, sewn {len(sewn['triangles'])} tris"


@case("G1 Loft from a plane-fillet-plane edge chain: grid rows grow gradually from the round onto the flat parts")
def g1_loft_fillet_grading():
    # One B-spline over plane, round and plane: its curvature changes where the round meets the flat parts.
    # A big flat cell right next to the round's fine rows smeared that change into a zigzag (curvature map,
    # shading) along the Loft.
    identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]

    def profile(x):
        p = lambda y, z: [x, y * 10, z * 10]
        return {"kind": "POLY", "closed": False, "segments": [[p(400, 0), p(100, 0)],
                [p(100, 0), p(29.289, 29.289), p(0, 100)], [p(0, 100), p(0, 400)]]}
    sheet = call({"action": "EXTRUDE", "profile": profile(0), "distance": 3000, "direction": [1, 0, 0]})
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp
    edges = engine.shape_index(engine.read_shape(sheet["brep"]), TopAbs_EDGE)
    end = [i for i in range(1, edges.Extent() + 1)
           if all(abs(BRep_Tool.Pnt_s(v).X()) < 1e-6 for v in (TopExp.FirstVertex_s(engine.shape_cast("Edge")(
               edges.FindKey(i))), TopExp.LastVertex_s(engine.shape_cast("Edge")(edges.FindKey(i)))))]
    loft = call({"action": "LOFT", "continuity": ["G0", "G1"],
                 "sections": [{"profile": profile(-3000), "matrix": identity},
                              {"brep": sheet["brep"], "matrix": identity, "edge": end[1], "chain": True}]})
    row = [v for v in loft["vertices"] if abs(v[0] + 3000) < 1e-3]
    path = sorted(row, key=lambda v: v[2] - v[1])   # along the profile: flat part, round, flat part
    gaps = [math.dist(a, b) for a, b in zip(path, path[1:]) if math.dist(a, b) > 1e-6]
    worst = max(b / a for a, b in zip(gaps, gaps[1:]))
    assert worst <= 2.05, f"rows grow {worst:.1f}x from the round onto the flat part: {[round(g) for g in gaps]}"
    return f"{len(loft['triangles'])} tris, rows {[round(g) for g in gaps]}"


@case("G1 Loft over plane-fillet-plane sewn to its source: no fans along the joint, sane curvature map")
def g1_loft_sewn_joint():
    # One B-spline face along a three-edge side: the joint edges (two straight, one round) must be split at the
    # grid lines edge by edge; before, only a one-edge side was, and the long straight edges fanned onto the
    # ring (aspect 260). The pinched G1 edge also gave curvature 1e28 /mm at its nodes (a blue spot on a flat part).
    identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]

    def profile(x):
        p = lambda y, z: [x, y * 10, z * 10]
        return {"kind": "POLY", "closed": False, "segments": [[p(400, 0), p(100, 0)],
                [p(100, 0), p(29.289, 29.289), p(0, 100)], [p(0, 100), p(0, 400)]]}
    sheet = call({"action": "EXTRUDE", "profile": profile(0), "distance": 3000, "direction": [1, 0, 0]})
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp
    edges = engine.shape_index(engine.read_shape(sheet["brep"]), TopAbs_EDGE)
    end = [i for i in range(1, edges.Extent() + 1)
           if all(abs(BRep_Tool.Pnt_s(v).X()) < 1e-6 for v in (TopExp.FirstVertex_s(engine.shape_cast(
               "Edge")(edges.FindKey(i))), TopExp.LastVertex_s(engine.shape_cast("Edge")(edges.FindKey(i)))))]
    loft = call({"action": "LOFT", "continuity": ["G0", "G1"],
                 "sections": [{"profile": profile(-3000), "matrix": identity},
                              {"brep": sheet["brep"], "matrix": identity, "edge": end[1], "chain": True}]})
    sewn = call({"action": "SEW", "surfaces": [{"brep": sheet["brep"], "matrix": identity},
                                               {"brep": loft["brep"], "matrix": identity}]})
    vertices, triangles = sewn["vertices"], sewn["triangles"]
    worst = 0.0
    for a, b, c in triangles:
        sides = sorted(math.dist(vertices[i], vertices[j]) for i, j in ((a, b), (b, c), (c, a)))
        s = sum(sides) / 2
        area = max(s * (s - sides[0]) * (s - sides[1]) * (s - sides[2]), 1e-18) ** 0.5
        if max(vertices[i][0] for i in (a, b, c)) > 1e-6:
            continue   # only the Loft side: the body's own fillet ring beside the now closed joint is flat and has exact normals
        worst = max(worst, sides[2] ** 2 / (2 * area))
    assert worst < 40, f"long thin triangles after Sew: aspect {worst:.0f}"
    shown = call({"action": "PREVIEW", "brep": loft["brep"], "curvature": True})
    biggest = max(abs(k) for face in shown["surface_curvatures"] for _, low, high in face for k in (low, high))
    assert biggest < 0.01, f"curvature map noise {biggest:.1e} /mm"
    return f"aspect {worst:.0f}, curvature max {biggest:.1e}"


@case("Sew Surfaces of two Lofts keeps the Loft preview density and grids")
def sew_lofts_density():
    identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
    sheet = hump_sheet()
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp
    edges = engine.shape_index(engine.read_shape(sheet["brep"]), TopAbs_EDGE)
    side = None
    for i in range(1, edges.Extent() + 1):
        edge = engine.shape_cast("Edge")(edges.FindKey(i))
        ends = [BRep_Tool.Pnt_s(v) for v in (TopExp.FirstVertex_s(edge), TopExp.LastVertex_s(edge))]
        if all(abs(p.Z()) < 1e-3 for p in ends) and all(math.hypot(p.X(), p.Y()) < 1001 for p in ends):
            side = i
    assert side, "no inner ground edge"
    arc = {"profile": {"kind": "BEZIER", "closed": False, "segments": [[[600, -300, 0], [700, -300, 300],
                                                                     [400, 500, 300], [300, 600, 0]]]},
           "matrix": identity}
    second = call({"action": "LOFT", "continuity": ["G1", "G0"],
                   "sections": [{"brep": sheet["brep"], "matrix": identity, "edge": side}, arc]})
    engine._GRID_LOG = []
    try:
        sewn = call({"action": "SEW", "surfaces": [{"brep": sheet["brep"], "matrix": identity},
                                                   {"brep": second["brep"], "matrix": identity}]})
        given_up = list(engine._GRID_LOG)
    finally:
        engine._GRID_LOG = None
    parts = len(sheet["triangles"]) + len(second["triangles"])
    assert len(sewn["triangles"]) < 3 * parts, f"sewn {len(sewn['triangles'])} tris, the two Lofts {parts}"
    assert not given_up, f"faces lost their grid: {given_up}"
    return f"sewn {len(sewn['triangles'])} tris (Lofts {parts})"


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


@case("G1 Loft from a two-Loft side: exactly tangent away from the joint, Seam Smoothing only near it")
def loft_seam_smoothing_local():
    # Seam Smoothing used to lean the whole Loft up to its 1 deg off the side faces, so zebra stripes broke
    # all along a G1 seam (0.4.22). Now it is used only near the side's joints, and by default within 0.3 deg.
    identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
    from OCP.BRep import BRep_Tool
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.GeomLProp import GeomLProp_SLProps
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp
    from OCP.gp import gp_Pnt, gp_Vec

    def one(points):
        return {"profile": {"kind": "BEZIER", "closed": False, "segments": [[[v * 10 for v in p] for p in points]]},
                "matrix": identity}

    def edges_where(brep, test):
        index = engine.shape_index(engine.read_shape(brep), TopAbs_EDGE)
        for i in range(1, index.Extent() + 1):
            edge = engine.shape_cast("Edge")(index.FindKey(i))
            if test([BRep_Tool.Pnt_s(v) for v in (TopExp.FirstVertex_s(edge), TopExp.LastVertex_s(edge))]):
                yield i
    first = call({"action": "LOFT", "sections": [one([(0, 0, 0), (0, 10, 40), (0, 50, 30), (0, 80, 0)]),
                                                 one([(60, 0, 0), (60, 20, 30), (60, 60, 30), (60, 80, 0)])]})
    far = next(edges_where(first["brep"], lambda ends: all(abs(p.X() - 600) < 1e-3 for p in ends)))
    second = call({"action": "LOFT", "continuity": ["G1", "G0"],
                   "sections": [{"brep": first["brep"], "matrix": identity, "edge": far},
                                one([(120, 0, 0), (120, 30, 50), (120, 70, 20), (120, 80, 0)])]})
    sewn = call({"action": "SEW", "surfaces": [{"brep": first["brep"], "matrix": identity},
                                               {"brep": second["brep"], "matrix": identity}]})
    ground = next(edges_where(sewn["brep"], lambda ends: all(abs(p.Y()) < 1e-3 and abs(p.Z()) < 1e-3 for p in ends)))
    arc = one([(0, -80, 0), (40, -80, 20), (90, -80, 15), (120, -80, 0)])
    faces = list(engine.shape_faces(engine.read_shape(sewn["brep"])))

    def at(face, point):
        surface = BRep_Tool.Surface_s(face)
        u, v = GeomAPI_ProjectPointOnSurf(point, surface).LowerDistanceParameters()
        return GeomLProp_SLProps(surface, u, v, 1, 1e-9)
    report = []
    for smoothing in (None, 1.0):
        request = {"action": "LOFT", "continuity": ["G1", "G0"],
                   "sections": [{"brep": sewn["brep"], "matrix": identity, "edge": ground, "chain": True}, arc]}
        if smoothing is not None:
            request["seam_smoothing"] = smoothing
        (loft,) = engine.shape_faces(engine.read_shape(call(request)["brep"]))
        near = away = 0.0
        for step in range(1, 80):
            point = gp_Pnt(1200 * step / 80, 0, 0)
            a = min((at(face, point) for face in faces), key=lambda p: p.Value().Distance(point))
            angle = math.degrees(gp_Vec(a.Normal()).Angle(gp_Vec(at(loft, point).Normal())))
            angle = min(angle, 180 - angle)
            if abs(step / 80 - 0.5) > engine.JOINT_SMOOTHING_SPAN:
                away = max(away, angle)
            else:
                near = max(near, angle)
        limit = engine.JOINT_SMOOTHING if smoothing is None else smoothing
        assert away < 0.05, f"Seam Smoothing {smoothing}: {away:.3f} deg off the faces away from the joint"
        assert near < limit + 0.05, f"Seam Smoothing {smoothing}: {near:.3f} deg off the faces at the joint"
        report.append(f"{smoothing}: away {away:.3f} deg, joint {near:.2f} deg")
    return "; ".join(report)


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
        # (Exact G1, smoothing 0: the border now follows the edges within ~0.02 mm, so the faces' own kink shows, ~2e-3.)
        assert worst < 3e-3, f"curvature spike {worst:.2e} /mm (smoothing {smoothing})"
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


@case("Remove several faces at once (Shift+X on a multi-face pick)")
def remove_several_faces():
    from OCP.TopAbs import TopAbs_SHELL
    source = box(40, 40, 20)["brep"]
    one = call({"action": "REMOVE_FACE", "brep": source, "face": 6})
    two = call({"action": "REMOVE_FACE", "brep": source, "face": 6, "faces": [5]})
    count = lambda brep: len(list(engine.shape_faces(engine.read_shape(brep))))
    assert count(one["brep"]) == 5 and count(two["brep"]) == 4, (count(one["brep"]), count(two["brep"]))
    # Top and bottom gone: the four sides still form one connected open shell.
    shells = engine.unique_shapes(engine.read_shape(two["brep"]), TopAbs_SHELL)
    assert len(shells) == 1, f"expected one shell, got {len(shells)}"
    try:
        call({"action": "REMOVE_FACE", "brep": source, "face": 1, "faces": [2, 3, 4, 5, 6]})
    except Exception as error:
        assert "no surface" in str(error), error
    else:
        raise AssertionError("removing every face should fail")
    return summary(two)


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


@case("Overdrive Fillet/Chamfer on 80 cutout edges goes the ordinary way (rounded corners, no freeze), at large size")
def _():
    brep = CUTOUT_ARRAY.read_text()
    edges = [e for loop in cutout_edges(brep)[:20] for e in loop]
    report = []
    for action in ("FILLET", "CHAMFER"):
        start = time.perf_counter()
        result = call({**RES, "action": action, "brep": brep, "edge": edges[0], "edges": edges,
                       "distance": 150.0, "overdrive": True})
        seconds = time.perf_counter() - start
        # Overdrive mitred each edge on its own (corners left sharp) and took 33 s of booleans here.
        assert not result.get("overdrive") and seconds < 8, (result.get("overdrive"), seconds)
        report.append(f"{action} {seconds:.1f} s")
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


@case("FILLET and CHAMFER by zones: a piece of the body without edges goes back as it is, and the next size reuses the split")
def _():
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GeomAbs import GeomAbs_Circle
    from OCP.TopAbs import TopAbs_EDGE

    body = box(120, 120, 10)["brep"]
    for x, y in ((30, 30), (90, 30), (30, 90)):   # nothing in the fourth quarter
        tool = call({"action": "PRIMITIVE", "primitive": "CYLINDER", "dimensions": [8, 40], "start_mm": -20.0, "centered": False})
        body = call({"action": "BOOLEAN", "kind": "CUT", "operands": [
            {"brep": body, "matrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]},
            {"brep": tool["brep"], "matrix": [[1, 0, 0, x], [0, 1, 0, y], [0, 0, 1, 0]]}]})["brep"]
    shape = engine.read_shape(body)
    edges = [engine.shape_cast("Edge")(edge) for edge in engine.unique_shapes(shape, TopAbs_EDGE)]
    rims = [edge for edge in edges if BRepAdaptor_Curve(edge).GetType() == GeomAbs_Circle]
    engine._split_bodies.clear()
    for kind in ("FILLET", "CHAMFER"):
        for size in (1.0, 2.0):
            made = engine.blend_in_pieces(kind, shape, rims, size, [(0, 60.0), (1, 60.0)])
            whole = engine.blend_or_none(kind, shape, rims, size)
            assert made is not None, (kind, size)
            assert len(made[1]) == len(whole[1]) == 6 and engine.is_valid(made[0])
            assert math.isclose(engine.solid_volume(made[0]), engine.solid_volume(whole[0]), rel_tol=1e-9)
    assert len(engine._split_bodies) == 1
    return "4 pieces, one without edges"


@case("FILLET helpers: a job stuck inside Open CASCADE is given up soon after the others are done")
def _():
    if engine.zone_workers() < 2:
        return "skipped: no helpers"
    engine.zone_pool()
    started = time.perf_counter()
    answers = engine.zone_run(time.sleep, [0.01, 60])
    seconds = time.perf_counter() - started
    assert answers == [None, engine.HUNG] and seconds < 5, (answers, seconds)
    assert engine.zone_run(abs, [-1, -2]) == [1, 2]   # the helpers are back
    return f"{seconds:.1f} s"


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


@case("Overdrive on the edge where a sketch extrusion (spline side face) meets a box, at large size")
def _():
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakePrism
    from OCP.BRep import BRep_Tool
    from OCP.BRepBndLib import BRepBndLib
    from OCP.Bnd import Bnd_Box
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.Geom import Geom_Circle, Geom_TrimmedCurve
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.TopLoc import TopLoc_Location
    from OCP.GeomConvert import GeomConvert
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Vec

    box = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 6000, 6000, 6000).Shape()
    # The sketch circle comes in two spline arcs (300 and 60 degrees), as a seam or a stray vertex leaves it.
    circle = Geom_Circle(gp_Ax2(gp_Pnt(0, 3000, 3000), gp_Dir(-1, 0, 0)), 1000)
    wire = BRepBuilderAPI_MakeWire()
    for start, end in ((0.0, 5.2), (5.2, 2 * math.pi)):
        wire.Add(BRepBuilderAPI_MakeEdge(GeomConvert.CurveToBSplineCurve_s(Geom_TrimmedCurve(circle, start, end))).Edge())
    disc = BRepBuilderAPI_MakeFace(wire.Wire()).Face()
    body = engine.boolean_operation("FUSE", box, BRepPrimAPI_MakePrism(disc, gp_Vec(-5000, 0, 0)).Shape()).Shape()
    edges = engine.unique_shapes(body, TopAbs_EDGE)

    def mesh_volume(shape):
        shape = engine.read_shape(engine.pack_shape(shape))
        BRepMesh_IncrementalMesh(shape, 1.0, False, 0.1, False)
        total = 0.0
        for face in engine.shape_faces(shape):
            location = TopLoc_Location()
            mesh = BRep_Tool.Triangulation_s(face, location)
            moved = location.Transformation()
            nodes = [mesh.Node(index).Transformed(moved) for index in range(1, mesh.NbNodes() + 1)]
            for index in range(1, mesh.NbTriangles() + 1):
                a, b, c = mesh.Triangle(index).Get()
                if face.Orientation() == TopAbs_REVERSED:
                    b, c = c, b
                p, q, r = nodes[a - 1], nodes[b - 1], nodes[c - 1]
                total += (p.X() * (q.Y() * r.Z() - q.Z() * r.Y()) - p.Y() * (q.X() * r.Z() - q.Z() * r.X())
                          + p.Z() * (q.X() * r.Y() - q.Y() * r.X())) / 6
        return total

    def at_box(item):
        curve = BRepAdaptor_Curve(engine.shape_cast("Edge")(item))
        return curve.GetType().name == "GeomAbs_BSplineCurve" and abs(curve.Value(curve.FirstParameter()).X()) < 1
    numbers = [index for index, item in enumerate(edges, 1) if at_box(item)]
    assert len(numbers) == 2, numbers
    brep = engine.pack_shape(body)
    results = []
    for action, size, number in (("CHAMFER", 1196.0, numbers[0]), ("FILLET", 1196.0, numbers[0]),
                                 ("CHAMFER", 200.0, numbers[1])):
        started = time.perf_counter()
        result = call({**RES, "action": action, "brep": brep, "edge": number, "distance": size, "overdrive": True})
        seconds = time.perf_counter() - started
        assert result.get("overdrive"), result.keys()
        shape = engine.read_shape(result["brep"])
        assert engine.is_valid(shape)
        if action == "CHAMFER":
            # The whole ring, either arc picked: a triangle of legs `size` swept round the axis at its centroid.
            # Measured on a fine mesh: VolumeProperties is off by several % on these spline faces.
            expected = 2 * math.pi * (1000 + size / 3) * size * size / 2
            gained = mesh_volume(shape) - mesh_volume(body)
            assert abs(gained - expected) < 0.01 * expected, (action, size, gained, expected)
        assert seconds < 3, f"{action} {seconds:.1f} s"
        results.append(f"{action} {size:.0f} mm {seconds:.2f} s")
    # Past the wall's edges the fill is trimmed by the wall's outline: a 2500 mm chamfer (ring out to
    # 3500 mm from the axis, 3000 mm to the box's sides) stays inside the box's square.
    result = call({**RES, "action": "CHAMFER", "brep": brep, "edge": numbers[0], "distance": 2500.0, "overdrive": True})
    bounds = Bnd_Box()
    BRepBndLib.AddOptimal_s(engine.read_shape(result["brep"]), bounds, False, False)
    low, high = bounds.CornerMin(), bounds.CornerMax()
    assert min(low.Y(), low.Z()) > -1 and max(high.Y(), high.Z()) < 6001, (low.Coord(), high.Coord())
    results.append("2500 mm trimmed to the wall")
    # Without Overdrive a chamfer goes on past the wall's edge the way a fillet rolls over (Open CASCADE's
    # chamfer stops there); Clamp Size still finds the plain limit.
    beyond = call({**RES, "action": "CHAMFER", "brep": brep, "edge": numbers[0], "distance": 2500.0})
    assert beyond.get("overdrive"), beyond.keys()
    clamped = call({**RES, "action": "CHAMFER", "brep": brep, "edge": numbers[0], "distance": 4000.0,
                    "clamp_size": True})
    assert clamped.get("applied_distance", 4000.0) < 4000.0, clamped.get("applied_distance")
    results.append(f"plain 2500 mm builds, Clamp Size {clamped['applied_distance']:.0f} mm")
    return "; ".join(results)


@case("Conic, G2 and Chordal on the circle where a shaft meets a wall (filled) and on its end cap (cut), sketch circle in two spline arcs too, at large size")
def _():
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism
    from OCP.Geom import Geom_Circle, Geom_TrimmedCurve
    from OCP.GeomConvert import GeomConvert
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Vec

    box = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 3000, 3000, 3000).Shape()
    axis = gp_Ax2(gp_Pnt(0, 1500, 1500), gp_Dir(-1, 0, 0))
    circle = Geom_Circle(axis, 1000)
    wire = BRepBuilderAPI_MakeWire()
    for start, end in ((0.0, 5.2), (5.2, 2 * math.pi)):
        wire.Add(BRepBuilderAPI_MakeEdge(GeomConvert.CurveToBSplineCurve_s(Geom_TrimmedCurve(circle, start, end))).Edge())
    shafts = {"exact": BRepPrimAPI_MakeCylinder(axis, 1000, 5000).Shape(),
              "spline arcs": BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(wire.Wire()).Face(), gp_Vec(-5000, 0, 0)).Shape()}
    results = []
    for name, shaft in shafts.items():
        body = engine.boolean_operation("FUSE", box, shaft).Shape()
        before = engine.solid_volume(body)
        edges = engine.unique_shapes(body, TopAbs_EDGE)

        def rim_at(x):
            for index, item in enumerate(edges, 1):
                curve = BRepAdaptor_Curve(engine.shape_cast("Edge")(item))
                if curve.GetType().name != "GeomAbs_Line" and abs(curve.Value(curve.FirstParameter()).X() - x) < 1:
                    return index
            raise AssertionError(f"no rim at x={x}")

        brep = engine.pack_shape(body)
        for x, grows in ((0, True), (-5000, False)):
            for profile in ("CONIC", "G2", "CHORDAL"):
                started = time.perf_counter()
                result = call({**RES, "action": "FILLET", "brep": brep, "edge": rim_at(x), "distance": 300.0,
                               "profile": profile, "tension": 0.5})
                seconds = time.perf_counter() - started
                shape = engine.read_shape(result["brep"])
                assert engine.is_valid(shape), (name, x, profile)
                change = engine.solid_volume(shape) - before
                # A filled wall rim adds material, a cut end cap removes it: a ring of the profile's section.
                assert (change > 0) == grows and 1e7 < abs(change) < 2e8, (name, x, profile, change)
                assert len(result.get("fillet_faces", [])) == 1, (name, x, profile, result.get("fillet_faces"))
                assert seconds < 3, f"{name} {profile} {seconds:.1f} s"
        results.append(f"{name}: wall and end cap")
    return "; ".join(results)


@case("Conic, G2, Chordal and Variable fillets along a smooth chain: straight, arc, straight round a box side, at large size")
def _():
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.TopAbs import TopAbs_EDGE

    size, bend = 1000.0, 500.0

    def middles(shape):
        for number, item in enumerate(engine.unique_shapes(shape, TopAbs_EDGE), 1):
            edge = engine.shape_cast("Edge")(item)
            curve = BRepAdaptor_Curve(edge)
            yield number, edge, curve.Value((curve.FirstParameter() + curve.LastParameter()) / 2)

    box = BRepPrimAPI_MakeBox(size, size, size).Shape()
    maker = BRepFilletAPI_MakeFillet(box)
    maker.Add(bend, next(edge for _, edge, point in middles(box) if point.X() < 1 and point.Z() > size - 1))
    body = maker.Shape()
    chain = [number for number, _, point in middles(body)
             if point.Y() < 1 and point.Z() > 1 and point.X() < size - 1]
    assert len(chain) == 3, chain
    brep, before = engine.pack_shape(body), engine.solid_volume(body)

    def removed(edges, distance, profile, **more):
        result = call({**RES, "action": "FILLET", "brep": brep, "edge": edges[0], "edges": edges, "distance": distance,
                       "profile": profile, "tension": 0.5, **more})
        shape = engine.read_shape(result["brep"])
        assert engine.is_valid(shape) and len(result["fillet_faces"]) == 3, (profile, distance, result["fillet_faces"])
        return before - engine.solid_volume(shape)

    out = []
    # 505 and 700: more than the radius of the arc, the tools of the straight edges run through each other.
    for distance in (100.0, 428.0, 500.0, 505.0, 700.0):
        conic, g2, chordal = (removed(chain, distance, profile) for profile in ("CONIC", "G2", "CHORDAL"))
        assert 0 < chordal < g2 < conic, (distance, chordal, g2, conic)
        if distance <= bend:   # a conic of tension 0.5 is the circle
            round_volume = removed(chain, distance, "ROUND")
            assert abs(conic - round_volume) < 1e-4 * round_volume, (distance, conic, round_volume)
        out.append(f"{distance:.0f}: {g2:.0f}")
    assert abs(removed(chain[:1], 300.0, "G2") - removed(chain, 300.0, "G2")) < 1, "one edge stands for its chain"
    tapered = removed(chain, 300.0, "VARIABLE", end_radius=2.0)
    assert removed(chain, 2.0, "ROUND") < tapered < removed(chain, 300.0, "ROUND"), tapered
    assert abs(removed(chain[1:] + chain[:1], 300.0, "VARIABLE", end_radius=2.0) - tapered) < 1e-6 * tapered
    return "; ".join(out)


@case("Conic, G2, Chordal and Variable fillets between curved faces: two crossed rod ends (16 edges round) and the rim of a hole across a cylinder")
def _():
    operands = json.loads((ROOT / "tests" / "data" / "crossed_rod_ends.json").read_text())
    brep = call({"action": "BOOLEAN", "kind": "COMMON", "check_cut_overlap": True, "operands": operands})["brep"]
    body = engine.read_shape(brep)
    before = engine.solid_volume(body)
    outline, rim = [1], [12]   # one edge stands for its closed chain

    def removed(picked, distance, profile, **more):
        result = call({**RES, "action": "FILLET", "brep": brep, "edge": picked[0], "edges": picked,
                       "distance": distance, "profile": profile, "tension": 0.5, **more})
        shape = engine.read_shape(result["brep"])
        faces, number = list(engine.shape_faces(shape)), {tuple(outline): 8, tuple(rim): 1}[tuple(picked)]
        assert engine.is_valid(shape), (profile, distance)
        # A Round names only the faces of the edges that were asked for.
        assert profile == "ROUND" or len(result["fillet_faces"]) == number, (profile, distance)
        # Tangent to the faces beside it, all along its borders.
        around = engine.edge_adjacency(shape)
        blends = [faces[index - 1] for index in result["fillet_faces"]]
        for blend in blends:
            for edge in engine.face_edges(blend):
                other = [engine.shape_cast("Face")(face) for face in around.FindFromKey(edge) if not face.IsSame(blend)]
                assert engine.smooth_across(edge, blend, *(other or [blend]), limit=1 - math.cos(math.radians(1.2))), (profile, distance)
        return before - engine.solid_volume(shape)

    out = []
    for picked, distance in ((outline, 100.0), (outline, 256.0), (rim, 31.195), (rim, 256.0)):
        conic, g2, chordal = (removed(picked, distance, profile) for profile in ("CONIC", "G2", "CHORDAL"))
        assert 0 < chordal < g2 < conic, (distance, chordal, g2, conic)
        out.append(f"{len(picked)} at {distance:.0f}: {g2 / 1e6:.1f}")
    for picked in (outline, rim):
        small, large = (removed(picked, size, "ROUND") for size in (100.0, 300.0))
        assert small < removed(picked, 100.0, "VARIABLE", end_radius=300.0) < large
        joints = engine.run({"action": "FILLET_JOINTS", "brep": brep, "edge": picked[0], "edges": picked})
        count = len(joints["joints"])
        assert joints["closed"] and count == (12 if picked is outline else 2), count   # 4 of 16 edges are 5 mm long
        level = removed(picked, 100.0, "VARIABLE", end_radius=1.0, joint_shares=[1.0] * count)
        assert abs(level - small) < 0.02 * small, (level, small)
        assert small < removed(picked, 100.0, "VARIABLE", end_radius=1.0, joint_shares=[1.0, 3.0] * (count // 2)) < large
    # Level stretches beside changing ones: these sets failed from every edge Open CASCADE could start on.
    for radii in ([27.64, 50, 84.01, 50, 32.02, 50, 29.96, 50, 50, 15.92, 50, 50],
                  [300, 300, 524.47, 300, 300, 286.27, 300, 187.64, 300, 151.19, 300, 133.85],
                  [22.96, 50, 50, 58.08, 50, 50, 50, 50, 50, 50, 50, 89.78],
                  [206, 206, 206, 206, 206, 206, 206, 206, 133.1, 206, 298.39, 132.38]):
        size = max(radii)
        assert removed(outline, size, "VARIABLE", end_radius=1.0, joint_shares=[radius / size for radius in radii]) > 0
    try:
        removed(outline, 206.0, "VARIABLE", end_radius=1.0, joint_shares=[1.0] * 10 + [17.0, 1.0])
    except ValueError as error:
        assert "joint 11 " in str(error), error
    else:
        raise AssertionError("a radius of 3.5 m was accepted")
    return "; ".join(out)


@case("Conic and G2 fillets at a high Tension are meshed in whole rows: the blended normals follow the surface, no ragged highlight")
def _():
    from collections import Counter

    from OCP.BRep import BRep_Tool
    from OCP.TopLoc import TopLoc_Location
    from OCP.gp import gp_Pnt, gp_Vec

    operands = json.loads((ROOT / "tests" / "data" / "crossed_rod_ends.json").read_text())
    brep = call({"action": "BOOLEAN", "kind": "COMMON", "check_cut_overlap": True, "operands": operands})["brep"]
    out = []
    for edge, distance, profile, tension in ((1, 111.52, "CONIC", 1.0), (1, 111.52, "G2", 1.0), (1, 111.52, "G2", 0.0),
                                             (12, 60.0, "CONIC", 1.0), (12, 60.0, "G2", 1.0)):
        result = engine.run({**RES, "action": "FILLET", "brep": brep, "edge": edge, "edges": [edge],
                             "distance": distance, "profile": profile, "tension": tension})
        shape = engine.read_shape(result["brep"])
        mesh = engine.preview(shape, RES["deflection"], 0.25, relative_limit=240)
        sides = Counter(tuple(sorted((t[i], t[i - 1]))) for t in mesh["triangles"] for i in range(3))
        assert set(sides.values()) == {2}, (profile, tension, "open mesh")
        worst = 0.0
        faces = list(engine.shape_faces(shape))
        for number in result["fillet_faces"]:
            triangulation = BRep_Tool.Triangulation_s(faces[number - 1], TopLoc_Location())
            surface = BRep_Tool.Surface_s(faces[number - 1])

            def normal(u, v):
                along_u, along_v = gp_Vec(), gp_Vec()
                surface.D1(u, v, gp_Pnt(), along_u, along_v)
                return along_u.Crossed(along_v).Normalized()

            for index in range(1, triangulation.NbTriangles() + 1):
                places = [triangulation.UVNode(node) for node in triangulation.Triangle(index).Get()]
                blended = gp_Vec()
                for place in places:
                    blended.Add(normal(place.X(), place.Y()))
                middle = normal(sum(place.X() for place in places) / 3, sum(place.Y() for place in places) / 3)
                worst = max(worst, math.degrees(blended.Angle(middle)))
        # BRepMesh's scattered triangles were up to 8 degrees off here.
        assert worst < 0.3, (profile, tension, worst)
        assert len(mesh["triangles"]) < 60_000, (profile, tension, len(mesh["triangles"]))
        out.append(f"{profile} {tension:g}: {worst:.2f} deg, {len(mesh['triangles'])} triangles")
    return "; ".join(out)


@case("Overdrive chamfers on two edges meeting at a corner cut each other the same together and one after another, at large size")
def _():
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.gp import gp_Pnt

    size = 3000.0
    box = BRepPrimAPI_MakeBox(size, size, size).Shape()

    def edge_near(shape, point):
        edges = engine.unique_shapes(shape, TopAbs_EDGE)

        def gap(item):
            curve = BRepAdaptor_Curve(engine.shape_cast("Edge")(item))
            return curve.Value((curve.FirstParameter() + curve.LastParameter()) / 2).Distance(point)
        return min(range(len(edges)), key=lambda index: gap(edges[index])) + 1

    along_x, along_y = gp_Pnt(size / 2, 0, size), gp_Pnt(0, size / 2, size)
    brep = engine.pack_shape(box)
    out = []
    for fraction in (0.6, 0.9):
        d = fraction * size
        # Two wedges of legs d, overlapping in a pyramid of d^3 / 3.
        expected = size ** 3 - (d * d * size - d ** 3 / 3)
        both = call({**RES, "action": "CHAMFER", "brep": brep, "edge": edge_near(box, along_x),
                     "edges": [edge_near(box, along_x), edge_near(box, along_y)], "distance": d, "overdrive": True})
        first = call({**RES, "action": "CHAMFER", "brep": brep, "edge": edge_near(box, along_x), "distance": d,
                      "overdrive": True})
        shape = engine.read_shape(first["brep"])
        second = call({**RES, "action": "CHAMFER", "brep": first["brep"], "edge": edge_near(shape, along_y),
                       "distance": d, "overdrive": True})
        for label, result in (("together", both), ("one after another", second)):
            volume = engine.solid_volume(engine.read_shape(result["brep"]))
            assert abs(volume - expected) < 1e-6 * size ** 3, (label, d, volume, expected)
        out.append(f"{d:.0f} mm")
    return ", ".join(out)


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


@case("Clamp Size: a size Open CASCADE fails at by itself is not taken for the limit of larger ones")
def _():
    brep = box(40, 40, 20)["brep"]
    build, tried = engine.build_edge_feature, []

    def failing(request, *args, **kwargs):
        size = request["distance"]
        tried.append(size)
        if 1.95 < size < 2.05 or size > 9:
            raise engine.EdgeSizeError(f"Cannot chamfer at {size:.3f} mm.")
        return build(request, *args, **kwargs)

    def applied(size):
        tried.clear()
        return engine.run({**RES, "action": "CHAMFER", "brep": brep, "edge": 1, "distance": size,
                           "clamp_size": True})["applied_distance"]

    engine._worker_mode, engine.build_edge_feature = True, failing
    engine._clamped_results.clear()
    try:
        assert 1 < applied(2.0) <= 1.95
        assert applied(3.0) == 3.0
        limit = applied(10.0)
        assert 8 < limit <= 9, limit
        for size in (11.0, 12.0):   # two larger sizes are tried once each, without another search
            assert applied(size) == limit and tried == [size], (size, tried)
        assert applied(13.0) == limit and not tried, tried
    finally:
        engine._worker_mode, engine.build_edge_feature = False, build
        engine._clamped_results.clear()
    return f"limit {limit:.3f} mm"


@case("Without Clamp Size a size that fails by itself does not block the larger ones, and a real limit does")
def _():
    brep = box(40, 40, 20)["brep"]
    build, tried = engine.build_edge_feature, []

    def failing(request, *args, **kwargs):
        size = request["distance"]
        tried.append(size)
        if 1.95 < size < 2.05 or size > 9:
            raise engine.EdgeSizeError(f"Cannot chamfer at {size:.3f} mm.")
        return build(request, *args, **kwargs)

    def builds(size):
        tried.clear()
        try:
            engine.run({**RES, "action": "CHAMFER", "brep": brep, "edge": 1, "distance": size})
        except engine.EdgeSizeError as error:
            assert f"{size:.3f} mm" in str(error), error
            return False
        return True

    engine._worker_mode, engine.build_edge_feature = True, failing
    engine._failed_sizes.clear()
    try:
        assert not builds(2.0) and builds(2.2) and builds(2.4)
        assert not builds(10.0) and not builds(10.5) and not builds(11.0) and tried == [11.0]
        assert not builds(11.5) and not tried, tried   # two larger sizes failed too: this one is not tried
    finally:
        engine._worker_mode, engine.build_edge_feature = False, build
        engine._failed_sizes.clear()


@case("FILLET and CHAMFER contour by contour: the foot and the rim of a boss come out as all at once, at every precision")
def _():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_SOLID
    from OCP.gp import gp_Trsf, gp_Vec

    plate = box(60, 40, 10)["brep"]
    boss = call({"action": "PRIMITIVE", "primitive": "CYLINDER", "dimensions": [6, 30], "start_mm": 0.0, "centered": False})
    solid = engine.read_shape(plate)
    middle = gp_Trsf()
    middle.SetTranslation(gp_Vec(30, 20, 0))
    tool = BRepBuilderAPI_Transform(engine.read_shape(boss["brep"]), middle, True).Shape()
    joined = engine.unique_shapes(engine.boolean_operation("FUSE", solid, [tool]).Shape(), TopAbs_SOLID)[0]
    edges = [engine.shape_cast("Edge")(edge) for edge in engine.unique_shapes(joined, TopAbs_EDGE)]
    foot = [edge for edge in edges if engine.convex_edge(joined, edge) is False
            and abs(engine.edge_bounds([edge], 0)[0][2] - 10) < 1e-6]
    rims = [edge for edge in edges if engine.convex_edge(joined, edge) is True and engine.edge_bounds([edge], 0)[1][2] > 25]
    groups = engine.connected_edge_groups(foot) + engine.connected_edge_groups(rims)
    assert len(groups) == 2, len(groups)
    for kind in ("FILLET", "CHAMFER"):
        whole = engine.checked_try(kind, joined, groups, 1.0, engine.BlendTry(None))
        volume = engine.solid_volume(whole[0])
        for way in engine.BLEND_TRIES:
            if way.precision == engine.FINEST_BLEND and kind == "CHAMFER" and not way.order:
                continue
            made = (engine.contours_in_turn if way.order else engine.checked_try)(kind, joined, groups, 1.0, way)
            assert made is not None, (kind, way)
            assert abs(engine.solid_volume(made[0]) - volume) < 1e-3 and len(made[1]) == len(whole[1]), (kind, way)


@case("Dragging a FILLET past its limit without Clamp Size: a size larger than three that failed fails at once")
def _():
    brep = CUTOUT_ARRAY.read_text()
    edges = [edge for loop in cutout_edges(brep) for edge in loop]
    request = {**RES, "action": "FILLET", "brep": brep, "edge": edges[0], "edges": edges, "brep_only": True}
    engine._worker_mode, engine._failed_sizes = True, {}
    try:
        started = time.perf_counter()
        first = _try({**request, "distance": 400.0})
        first_time = time.perf_counter() - started
        for size in (410.0, 420.0):   # two larger sizes are tried before the limit is taken for the real one
            assert "error" in _try({**request, "distance": size}), size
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


@case("Similar Edges and Repeat Cutout Edges on cutouts that run from a flat face onto the round beside it")
def _():
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.gp import gp_Pnt

    block = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 100, 200, 500).Shape()
    rounding = BRepFilletAPI_MakeFillet(block)
    for edge in engine.unique_shapes(block, TopAbs_EDGE):
        rounding.Add(24, engine.shape_cast("Edge")(edge))
    body = rounding.Shape()
    # Through cutouts across the border at y = 176; the lowest one also reaches the round at the bottom.
    for level in range(4):
        body = BRepAlgoAPI_Cut(body, BRepPrimAPI_MakeBox(gp_Pnt(-20, 140, 8 + 110 * level), 140, 45, 70).Shape()).Shape()
    brep = engine.pack_shape(body)
    profiles, _ = engine.edge_profiles(engine.read_shape(brep))
    rims = [rim["edges"] for rim in engine.cutout_rims(profiles) if rim["normal"].X() < 0]
    rims.sort(key=lambda rim: sum(profiles[edge]["point"].Z() for edge in rim) / len(rim))
    assert [len(rim) for rim in rims] == [8, 6, 6, 6], [len(rim) for rim in rims]

    def matched(mode, edges):
        return set(engine.run({"action": "MATCH_TOPOLOGY", "brep": brep, "mode": mode,
                               "index": edges[0], "edges": edges})["indices"])

    whole = {edge for rim in rims[1:] for edge in rim}
    for picked in (rims[1], rims[1] + rims[3]):   # one contour, and two of the three
        assert matched("SIMILAR_EDGES", picked) == whole
        assert matched("REPEAT_CUTOUT_EDGES", picked) == whole | set(rims[0])
    single = matched("REPEAT_CUTOUT_EDGES", rims[1][:1])
    assert all(len(single & set(rim)) == 1 for rim in rims[1:]), sorted(single)
    return "3 equal contours and the one over the bottom round"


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


@case("OFFSET Curve: gap fill, contours that fall apart, circles")
def _():
    def loop(points):
        ends = [[*point, 0.0] for point in points]
        return {"kind": "POLY", "closed": True, "segments": [list(pair) for pair in zip(ends, ends[1:] + ends[:1])]}

    def run(profile, distance, corners):
        return call({"action": "OFFSET_CURVE", "kind": "OFFSET_CURVE", "mode": "CURVE", "profile": profile,
                     "matrix": IDENTITY, "inverse": IDENTITY, "normal": [0, 0, 1], "distance": distance,
                     "corners": corners})

    h_shape = loop([(0, 0), (40, 0), (40, 30), (80, 30), (80, 0), (120, 0),
                    (120, 80), (80, 80), (80, 50), (40, 50), (40, 80), (0, 80)])
    # Out past half the notch it is a plain rectangle; in past half the bridge it is two.
    for distance, corners, pieces, edges in ((10, "ROUND", 1, 20), (10, "LINEAR", 1, 12), (21, "LINEAR", 1, 4),
                                             (-12, "NATURAL", 2, 8), (-12, "ROUND", 2, 14)):
        result = run(h_shape, distance, corners)
        assert (len(result["profiles"]), len(result["edges"])) == (pieces, edges), (distance, corners, len(result["edges"]))
    dome = {"kind": "BEZIER", "closed": True, "segments": [
        [[0, 0, 0], [0, 60, 0], [100, 60, 0], [100, 0, 0]], [[100, 0, 0], [66, 0, 0], [33, 0, 0], [0, 0, 0]]]}
    for corners in ("LINEAR", "NATURAL"):
        result = run(dome, 10, corners)
        assert len(result["edges"]) == 9 and "warning" not in result, corners
    circle = run({"kind": "CIRCLE", "closed": True, "radius": 4500.0}, -500, "LINEAR")
    assert math.isclose(circle["radius"], 4000, rel_tol=1e-9)
    return "H, dome, circle"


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


@case("OFFSET Along Body flows over faces both ways, clamps and previews curves only")
def _():
    from OCP.BRepTools import BRepTools
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE

    # A 100 mm box shelled 10 mm with its y = 0 face open; offset the rim's outer loop.
    body = box(100, 100, 100)["brep"]
    front = next(index for index, face in enumerate(engine.unique_shapes(engine.read_shape(body), TopAbs_FACE), 1)
                 if engine.face_plane(engine.shape_cast("Face")(face))[1].Y() < -.9)
    shell = call({"action": "SHELL", "kind": "SHELL", "brep": body, "matrix": IDENTITY, "inverse": IDENTITY,
                  "distance": -10, "face": front, "faces": [front]})["brep"]
    shape = engine.read_shape(shell)
    edges = engine.shape_index(shape, TopAbs_EDGE)
    rim = next(face for face in engine.shape_faces(shape)
               if engine.flow_plane(face) and abs(engine.face_plane(face)[0].Y()) < 1e-6
               and abs(engine.face_plane(face)[1].Y()) > .9)
    loop = [edges.FindIndex(edge) for edge in engine.unique_shapes(BRepTools.OuterWire_s(rim), TopAbs_EDGE)]
    out = []
    # +30: across the 10 mm rim onto the inner walls (y = 20); -30: back along the outer walls (y = 30).
    for distance, depth in ((30, 20), (-30, 30)):
        lines = offset(shell, edges=loop, edge=loop[0], mode="SECTION", flow=True, distance=distance,
                       preview_only=True)
        assert "triangles" not in lines and len(lines["edges"]) == 4, lines.keys()
        assert all(abs(point[1] - depth) < 1e-4 for edge in lines["edges"] for point in edge), (distance, lines["edges"])
        # The slide limits stop each point at its face's border: the outer walls end at y = 0 and y = 100,
        # the inner walls at y = 0 (rim) and y = 90 (bottom).
        span = (30, 70) if distance < 0 else (20, 70)
        for edge, limits in zip(lines["edges"], lines["edge_limits"]):
            assert len(limits) == len(edge), (len(limits), len(edge))
            reach = sorted(abs(value) for value in limits[0])
            assert all(abs(a - b) < .5 for a, b in zip(reach, sorted(span))), (distance, limits)
        result = offset(shell, edges=loop, edge=loop[0], mode="SECTION", flow=True, distance=distance)
        assert faces(result) == 15, (distance, faces(result))
        out.append(f"{distance:+}: y={depth}, faces 15")
    try:
        offset(shell, edges=loop, edge=loop[0], mode="SECTION", flow=True, distance=-500, preview_only=True)
        raise AssertionError("an offset past the body was accepted")
    except ValueError:
        pass
    clamped = offset(shell, edges=loop, edge=loop[0], mode="SECTION", flow=True, distance=-500, clamp=True,
                     preview_only=True)
    assert 149 < -clamped["applied_offset"] < 150 and clamped["model_size"] > 170, clamped["applied_offset"]
    out.append(f"clamp -500 -> {clamped['applied_offset']:.2f}")
    return "; ".join(out)

@case("OFFSET Along Body lines survive a later Push Face and Extrude Face")
def _():
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_EDGE

    def area(face):
        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, props)
        return props.Mass()

    # Two offsets of a 100 mm box's top front edge: -30 along the top face, +30 down the front face.
    brep = box(100, 100, 100)["brep"]
    shape = engine.read_shape(brep)
    edges = engine.shape_index(shape, TopAbs_EDGE)
    edge = next(index for index in range(1, edges.Extent() + 1)
                if all(abs(value - target) < 1e-6 for value, target in zip(
                    engine.flow_edge_frame(engine.shape_cast("Edge")(edges.FindKey(index)))[1].Coord(), (50, 0, 100))))
    for distance in (-30, 30):
        brep = offset(brep, edges=[edge], edge=edge, mode="SECTION", flow=True, distance=distance)["brep"]
    marks = len(engine.imprinted_edges(engine.read_shape(brep)))
    assert marks == 2, marks
    shape = engine.read_shape(brep)
    # The larger piece of the top face (y > 30) moves up / grows a boss; both drawn lines must stay.
    top = max((index for index, face in enumerate(engine.unique_shapes(shape, engine.TopAbs_FACE_kind()), 1)
               if abs(engine.face_plane(engine.shape_cast("Face")(face))[0].Z() - 100) < 1e-6
               and engine.face_plane(engine.shape_cast("Face")(face))[1].Z() > .9),
              key=lambda index: area(engine.face_at(shape, index)))
    out = []
    for name, request in (("push", {"action": "PUSH_FACE", "face": top, "distance": 20.0}),
                          ("extrude", {"action": "EXTRUDE_FACE", "face": top, "distance": 20, "along_normal": True,
                                       "join": True})):
        result = engine.read_shape(call({**request, "brep": brep})["brep"])
        kept = len(engine.imprinted_edges(result))
        assert kept >= 1, (name, kept)
        out.append(f"{name}: {kept} drawn line(s) kept")
    return "; ".join(out)

@case("OFFSET Along Body flows over a fillet onto the next faces")
def _():
    from OCP.TopAbs import TopAbs_EDGE

    def middles(shape):
        edges = engine.shape_index(shape, TopAbs_EDGE)
        return edges, {index: engine.flow_edge_frame(engine.shape_cast("Edge")(edges.FindKey(index)))[1].Coord()
                       for index in range(1, edges.Extent() + 1)}

    brep = box(100, 100, 200)["brep"]
    _, centre = middles(engine.read_shape(brep))
    top = next(index for index, point in centre.items() if abs(point[1]) < 1e-6 and abs(point[2] - 200) < 1e-6)
    brep = call({"action": "FILLET", "kind": "FILLET", "brep": brep, "edges": [top], "edge": top, "distance": 30,
                 "matrix": IDENTITY, "inverse": IDENTITY})["brep"]
    _, centre = middles(engine.read_shape(brep))
    # The x = 100 side's outline at the front: vertical edge, fillet arc, top edge.
    chain = [index for index, point in centre.items() if abs(point[0] - 100) < 1e-6
             and point[1] < 99 and point[2] > 1]
    lines = offset(brep, edges=chain, edge=chain[0], mode="SECTION", flow=True, distance=-20, preview_only=True)
    assert len(lines["edges"]) == 3 and not lines.get("warning"), lines["edges"]
    # The piece on the fillet is drawn along the arc, not as a chord through the body.
    arc = max(lines["edges"], key=len)
    assert len(arc) > 10 and all(abs(math.hypot(p[1] - 30, p[2] - 170) - 30) < .05 for p in arc), len(arc)
    assert all(abs(point[0] - 80) < 1e-3 for edge in lines["edges"] for point in edge), lines["edges"]
    assert faces(offset(brep, edges=chain, edge=chain[0], mode="SECTION", flow=True, distance=-20)) == 10
    # From the bottom front edge up the front face (170 mm), over the 30 mm fillet (47.1 mm) onto the top.
    bottom = next(index for index, point in centre.items() if abs(point[1]) < 1e-6 and abs(point[2]) < 1e-6)
    lines = offset(brep, edges=[bottom], edge=bottom, mode="SECTION", flow=True, distance=220, preview_only=True)
    y = lines["edges"][0][0][1]
    assert abs(y - (30 + 220 - 170 - 15 * math.pi)) < 1e-3, y
    return f"side chain: 3 lines at x=80; 220 mm from the bottom edge: top at y={y:.2f}"

@case("OFFSET Along Body at distance 0 always hands over the arrow, even where no side previews")
def _():
    from OCP.TopAbs import TopAbs_EDGE

    brep = box(100, 100, 200)["brep"]
    count = engine.shape_index(engine.read_shape(brep), TopAbs_EDGE).Extent()
    brep = call({"action": "FILLET", "kind": "FILLET", "brep": brep, "edges": list(range(1, count + 1)),
                 "edge": 1, "distance": 15, "matrix": IDENTITY, "inverse": IDENTITY})["brep"]
    total = engine.shape_index(engine.read_shape(brep), TopAbs_EDGE).Extent()
    for edge in range(1, total + 1):
        result = offset(brep, edges=[edge], edge=edge, mode="SECTION", flow=True, distance=.01, zero_probe=True,
                        preview_only=True)
        assert result.get("offset_handle"), edge
    return f"{total} edges of a rounded box all have the arrow"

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


@case("BOOLEAN Cut and Union with a rotated cylinder whose cap is flush with a box face keep no overlapping faces")
def _():
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    # A cylinder turned 90 degrees in Blender: float32 sin/cos give -4.37e-8 terms, so its cap, centred
    # exactly on the box's y = 0 face, is tilted by that angle. The near-contact check measured only the
    # cap centre (gap 0), ran the Boolean exact and kept the box face and the cap overlapping.
    tilt = -4.371139e-08
    out = []
    for size in (20, 2000):
        base = box(size, size, size)["brep"]
        cylinder = call({"action": "PRIMITIVE", "primitive": "CYLINDER", "dimensions": [size * .4, size * .7],
                         "start_mm": 0.0, "centered": False})["brep"]
        identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
        for kind, side in (("CUT", 1), ("FUSE", -1)):
            # Local +Z runs into the box for Cut, out of it for Union; the cylinder hangs over the x = size side.
            placed = [[1, 0, 0, size * .9], [0, tilt, side, 0.0], [0, -side, tilt, size / 2]]
            result = call({"action": "BOOLEAN", "kind": kind, "check_cut_overlap": True, "cut_phase": 0.0,
                           "operands": [{"brep": base, "matrix": identity},
                                        {"brep": cylinder, "matrix": placed, "cylinder": kind == "CUT"}]})
            front = 0.0
            for face in engine.shape_faces(engine.read_shape(result["brep"])):
                props = GProp_GProps()
                BRepGProp.SurfaceProperties_s(face, props)
                if abs(props.CentreOfMass().Y()) < size * 1e-6:
                    front += props.Mass()
            # Faces on y = 0: the box face minus the part of the disc on it, and after Union also the cap's
            # overhang beyond x = size. Both faces kept whole add the disc again (the flickering patch).
            r = size * .4
            overhang = r * r * (math.acos(.25) - .25 * math.sqrt(1 - .0625))   # cap part beyond x = size
            expected = size * size - (math.pi * r * r - overhang) + (overhang if kind == "FUSE" else 0.0)
            assert abs(front - expected) <= expected * 1e-6, (size, kind, front, expected)
        out.append(f"{size} mm: no overlap")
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


def face_towards(brep, axis, sign):
    """1-based number of the face whose centre lies furthest along `axis` (0 x, 1 y, 2 z) in direction `sign`."""
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    def centre(face):
        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, props)
        return props.CentreOfMass().Coord()[axis] * sign

    faces = list(engine.shape_faces(engine.read_shape(brep)))
    return max(range(len(faces)), key=lambda index: centre(faces[index])) + 1


def shell(brep, distance, faces=(), scale=1):
    matrix = [[scale if i == j else 0 for j in range(4)] for i in range(3)]
    inverse = [[1 / scale if i == j else 0 for j in range(4)] for i in range(3)]
    config = {"faces": list(faces), "face": faces[0]} if faces else {}
    return call({"action": "SHELL", "kind": "SHELL", "brep": brep, "matrix": matrix, "inverse": inverse,
                 "distance": distance, **config})


@case("SHELL box: open top inside and outside, closed hollow, two open faces")
def _():
    body = box(20, 20, 10)["brep"]
    top, front = face_towards(body, 2, 1), face_towards(body, 1, -1)
    out = []
    # exact volumes: inside 20x20x10 - 16x16x8; outside 24x24x12 - 20x20x10; closed 20x20x10 - 16x16x6
    for distance, faces, expected in ((-2, [top], 1952.0), (2, [top], 2912.0), (-2, [], 2464.0),
                                      (-2, [top, front], 4000 - 16 * 18 * 8)):
        result = shell(body, distance, faces)
        volume = engine.solid_volume(engine.read_shape(result["brep"]))
        assert result["solid"] and abs(volume - expected) < 0.5, (distance, faces, volume, expected)
        handle = result["offset_handle"]
        assert handle and handle["value"] == distance, handle
        out.append(f"{distance:+}/{len(faces)} open: {volume:.0f} mm3")
    return "; ".join(out)


@case("SHELL filleted cylinder at large size keeps the wall and the mesh budget")
def _():
    from OCP.TopAbs import TopAbs_EDGE

    body = call({"action": "PRIMITIVE", "primitive": "CYLINDER", "dimensions": [1000, 1500],
                 "start_mm": 0.0, "centered": False})
    top = face_towards(body["brep"], 2, 1)
    edges = engine.shape_index(engine.read_shape(body["brep"]), TopAbs_EDGE)
    bottom_edge = next(index for index in range(1, edges.Extent() + 1) if all(
        abs(point[2]) < 1e-6 for point in engine.edge_polyline(engine.shape_cast("Edge")(edges.FindKey(index)), 1)))
    rounded = call({"action": "FILLET", "brep": body["brep"], "edge": bottom_edge, "edges": [bottom_edge],
                    "distance": 200})
    top = face_towards(rounded["brep"], 2, 1)
    result = shell(rounded["brep"], -20, [top])
    volume = engine.solid_volume(engine.read_shape(result["brep"]))
    full = engine.solid_volume(engine.read_shape(rounded["brep"]))
    assert result["solid"] and 0 < volume < full * 0.2, (volume, full)
    return f"wall volume {volume / full:.1%} of the body, tris={len(result['triangles'])}"


@case("SHELL fully filleted box, fillets thinner and thicker than the wall, both ways")
def _():
    from OCP.TopAbs import TopAbs_EDGE

    out = []
    for radius, distance in ((3, -1), (3, 1), (1, -2), (1, 2)):
        body = box(40, 30, 20)["brep"]
        count = engine.shape_index(engine.read_shape(body), TopAbs_EDGE).Extent()
        rounded = call({"action": "FILLET", "brep": body, "edge": 1, "edges": list(range(1, count + 1)),
                        "distance": radius})
        result = shell(rounded["brep"], distance, [face_towards(rounded["brep"], 2, 1)])
        shape = engine.read_shape(result["brep"])
        volume, full = engine.solid_volume(shape), engine.solid_volume(engine.read_shape(rounded["brep"]))
        assert result["solid"] and 0 < volume and (distance > 0 or volume < full * .5), (radius, distance, volume)
        out.append(f"r{radius} {distance:+}: {volume:.0f}")
    return "; ".join(out)


@case("SHELL scaled body: thickness in world millimetres")
def _():
    body = box(20, 20, 10)["brep"]
    top = face_towards(body, 2, 1)
    result = shell(body, -2, [top], scale=2)   # world 40x40x20, 2 mm walls -> local 1 mm
    volume = engine.solid_volume(engine.read_shape(result["brep"]))
    expected = 4000 - 18 * 18 * 9
    assert abs(volume - expected) < 0.5, (volume, expected)
    return f"{volume:.0f} mm3 local"


@case("SHELL rejects open surfaces and all faces open")
def _():
    errors = []
    for brep, faces in ((open_box_shell(), []), (box()["brep"], [1, 2, 3, 4, 5, 6])):
        try:
            shell(brep, -1, faces)
        except ValueError as error:
            errors.append(str(error))
    assert len(errors) == 2, errors
    return " / ".join(errors)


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


@case("EXTRUDE and EXTRUDE_FACE to both sides: symmetric and with a second length of its own")
def _():
    from OCP.gp import gp_Vec

    brep = box()["brep"]   # 12 x 10 x 5
    shape = engine.read_shape(brep)
    top = next(index for index, face in enumerate(engine.shape_faces(shape), 1)
               if engine.face_plane(face)[1].Normalized().IsEqual(gp_Vec(0, 0, 1), 1e-6, 1e-6))

    def volume(**extra):
        result = call({"action": "EXTRUDE_FACE", "brep": brep, "face": top, "along_normal": True, **extra})
        return engine.solid_volume(engine.read_shape(result["brep"])), result

    both, result = volume(distance=3, back=3)
    assert math.isclose(both, 720, abs_tol=1e-6), both
    assert len(list(engine.shape_faces(engine.read_shape(result["brep"])))) == 6   # no edge at the profile
    uneven, _ = volume(distance=-3, back=1)
    assert math.isclose(uneven, 480, abs_tol=1e-6), uneven
    through, _ = volume(distance=2, back=8, join=True)
    assert math.isclose(through, 1200, abs_tol=1e-6), through    # 2 above the box and 3 below it
    tapered, _ = volume(distance=2, back=2, taper=45)
    assert math.isclose(tapered, 2 * 2 / 6 * (120 + 48 + 4 * 80), abs_tol=1e-4), tapered
    profile = {"kind": "POLY", "closed": True,
               "segments": [[[0, 0, 0], [4, 0, 0]], [[4, 0, 0], [4, 4, 0]], [[4, 4, 0], [0, 4, 0]], [[0, 4, 0], [0, 0, 0]]]}
    curve = call({"action": "EXTRUDE", "profile": profile, "distance": 5, "back": 2, "direction": [0, 0, 1]})
    assert math.isclose(engine.solid_volume(engine.read_shape(curve["brep"])), 112, abs_tol=1e-6)


@case("regions from separate lines whose ends miss each other by float32 rounding far from the scene's origin")
def _():
    def line(first, last):
        return {"profile": {"kind": "POLY", "closed": False, "segments": [[[*first, 0], [*last, 0]]]},
                "matrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]}

    gap = 0.01   # mm: what placements some 20 m away are rounded by
    curves = [line((0, 0), (200, 0)), line((200, gap), (200, 200)), line((200 - gap, 200), (0, 200)),
              line((0, 200 - gap), (gap, gap)), line((gap, 0), (200, 200))]
    assert engine.run({**RES, "action": "REGIONS", "allow_empty": True, "curves": curves[:4]}).get("empty")
    result = call({"action": "REGIONS", "rounding": 0.02, "curves": curves})
    assert len(result["surface_types"]) == 2, result["surface_types"]


@case("regions between a circle and curves leaving it tangentially")
def _():
    unit = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
    radius, square = 1580.0, [[5000, -500, 0], [6000, -500, 0], [6000, 500, 0], [5000, 500, 0]]
    for skew in (0.0, 0.05, -0.05, -0.01, 1.0):   # degrees off the tangent; below zero the curve dips into the circle
        for shift in (0.0, 1e-5, 1e-4):           # mm, the rounding of an object's place
            angle = math.radians(73)
            start = (radius * math.cos(angle), radius * math.sin(angle))
            turn = angle + math.radians(skew)
            bends = [start, (start[0] + 1500 * math.sin(turn), start[1] - 1500 * math.cos(turn)), (3500, 500), (5000, 500)]
            curves = [{"kind": "CIRCLE", "closed": True, "radius": radius}, {"kind": "CIRCLE", "closed": True, "radius": 800},
                      {"kind": "RECT", "closed": True, "segments": [[a, b] for a, b in zip(square, square[1:] + square[:1])]}]
            curves += [{"kind": "BEZIER", "closed": False, "segments": [[[x, side * y, 0] for x, y in bends]]}
                       for side in (1, -1)]
            placed = [{"profile": curve, "matrix": [[1, 0, 0, shift * (index % 3 - 1)], [0, 1, 0, shift * (index % 2)], unit[2]]}
                      for index, curve in enumerate(curves)]
            result = call({"action": "REGIONS", "curves": placed})
            areas = [engine.face_area(face) for face in engine.shape_faces(engine.read_shape(result["brep"]))]
            large = sorted(area for area in areas if area > 1e4)
            assert len(large) == 4, f"skew {skew}, shift {shift}: areas {large}"
            ring = math.pi * (radius ** 2 - 800 ** 2)
            assert any(abs(area - ring) < 1e-3 * ring for area in large), f"skew {skew}, shift {shift}: no ring"


@case("EXTRUDE_FACE region along normals: adjacent box faces share mitred walls (Blender Extrude Along Normals)")
def _():
    from OCP.gp import gp_Vec

    brep = box()["brep"]
    shape = engine.read_shape(brep)

    def facing(x, y, z):
        return next(index for index, face in enumerate(engine.shape_faces(shape), 1)
                    if engine.face_plane(face)[1].Normalized().IsEqual(gp_Vec(x, y, z), 1e-6, 1e-6))

    top, right, back = facing(0, 0, 1), facing(1, 0, 0), facing(0, 1, 0)

    def grown(faces, distance, **extra):
        result = call({"action": "EXTRUDE_FACE", "brep": brep, "face": faces[0], "faces": faces, "along_normal": True,
                       "distance": distance, "join": True, **extra})
        return engine.solid_volume(engine.read_shape(result["brep"])) - 600, result

    separate, _ = grown([top, right], 2)
    assert math.isclose(separate, 340, abs_tol=1e-6), separate     # old mode: two blocks, gap at the corner
    two, _ = grown([top, right], 2, region=True)
    assert math.isclose(two, 380, abs_tol=1e-6), two                # + the 2x2x10 mitred corner
    three, result = grown([top, right, back], 2, region=True)
    assert math.isclose(three, 576, abs_tol=1e-6), three            # 14x12x7 box minus the 12x10x5 one
    assert len(list(engine.shape_faces(engine.read_shape(result["brep"])))) == 6
    cut, _ = grown([top, right], -1, region=True)
    assert math.isclose(cut, -160, abs_tol=1e-6), cut
    alone = call({"action": "EXTRUDE_FACE", "brep": brep, "face": top, "faces": [top, right], "along_normal": True,
                  "distance": 2, "region": True})
    assert math.isclose(engine.solid_volume(engine.read_shape(alone["brep"])), 380, abs_tol=1e-6)
    # Extrude Region extras: own length per face, Inset (ledge), Taper (walls lean in).
    per_face, _ = grown([top, right], 2, region=True, face_distances=[2, 1])
    assert math.isclose(per_face, 310, abs_tol=1e-6), per_face           # 12x2 + 1x5 + 1x2 corner, x10
    inset, _ = grown([top], 2, inset=1)
    assert math.isclose(inset, 160, abs_tol=1e-6), inset                 # 10x8 foot, 2 high
    tapered, _ = grown([top], 2, taper=45)
    assert math.isclose(tapered, 2 / 6 * (120 + 48 + 4 * 80), abs_tol=1e-4), tapered   # 12x10 -> 8x6 frustum
    pocket, _ = grown([top], -2, taper=20)
    narrow = 2 * math.tan(math.radians(20))
    assert math.isclose(pocket, -2 / 6 * (120 + (12 - 2 * narrow) * (10 - 2 * narrow)
                                          + 4 * (12 - narrow) * (10 - narrow)), abs_tol=1e-4), pocket
    ring, _ = grown([top, right], 2, region=True, inset=1)
    assert math.isclose(ring, 272, abs_tol=1e-6), ring                   # (11x2 + 2x4 + 2x2) x 8
    # One Direction: both faces slide along their area-weighted mean normal (50 x + 120 z) / 130 as one block.
    straight, result = grown([top, right], 2, region="DIRECTION")
    assert math.isclose(straight, (12 * 240 / 130 + 5 * 100 / 130) * 10, abs_tol=1e-6), straight
    assert len(list(engine.shape_faces(engine.read_shape(result["brep"])))) == 8
    return f"separate +{separate:.0f}, region +{two:.0f} / +{three:.0f}, cut {cut:.0f} mm3"


@case("EXTRUDE_FACE region along normals over a fillet: flat + rounded + flat faces grow as one piece")
def _():
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.GeomAbs import GeomAbs_Plane
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.gp import gp_Pnt, gp_Vec

    block = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 12, 10, 5).Shape()
    fillet = BRepFilletAPI_MakeFillet(block)
    for edge in engine.unique_shapes(block, TopAbs_EDGE):
        curve = BRepAdaptor_Curve(engine.shape_cast("Edge")(edge))
        middle = curve.Value((curve.FirstParameter() + curve.LastParameter()) / 2)
        if abs(middle.X() - 12) < 1e-6 and abs(middle.Z() - 5) < 1e-6:
            fillet.Add(2.0, engine.shape_cast("Edge")(edge))     # R2 round between the top and the +X side
    brep = engine.pack_shape(fillet.Shape())
    shape = engine.read_shape(brep)
    picked = [index for index, face in enumerate(engine.shape_faces(shape), 1)
              if BRepAdaptor_Surface(face).GetType() != GeomAbs_Plane
              or any(engine.face_plane(face)[1].IsEqual(gp_Vec(*n), 1e-6, 1e-6) for n in ((0, 0, 1), (1, 0, 0)))]
    assert len(picked) == 3, picked
    volume = engine.solid_volume(shape)
    grown = {}
    for distance in (1, -1):
        result = call({"action": "EXTRUDE_FACE", "brep": brep, "face": picked[0], "faces": picked, "distance": distance,
                       "along_normal": True, "join": True, "region": True})
        grown[distance] = engine.solid_volume(engine.read_shape(result["brep"])) - volume
    # Top 10x10 + side 3x10 slabs and the round's ring between R2 and R2±1, 10 long.
    assert math.isclose(grown[1], 130 + math.pi / 4 * 5 * 10, abs_tol=1e-4), grown
    assert math.isclose(grown[-1], -(130 + math.pi / 4 * 3 * 10), abs_tol=1e-4), grown
    # Per-face lengths over the round (set in Direction, then Normals): the region grows by the shortest length,
    # the top face 1 mm more on top of it.
    top = next(index for index, face in enumerate(engine.shape_faces(shape), 1)
               if BRepAdaptor_Surface(face).GetType() == GeomAbs_Plane
               and engine.face_plane(face)[1].IsEqual(gp_Vec(0, 0, 1), 1e-6, 1e-6))
    stepped = call({"action": "EXTRUDE_FACE", "brep": brep, "face": picked[0], "faces": picked, "distance": 1,
                    "along_normal": True, "join": True, "region": True,
                    "face_distances": [2 if index == top else 1 for index in picked]})
    assert math.isclose(engine.solid_volume(engine.read_shape(stepped["brep"])) - volume, grown[1] + 100,
                        abs_tol=1e-4)
    try:
        call({"action": "EXTRUDE_FACE", "brep": brep, "face": picked[0], "faces": picked, "distance": 1,
              "along_normal": True, "join": True, "region": True, "taper": 10})
        raise AssertionError("Taper over a fillet should ask for flat faces")
    except ValueError as error:
        assert "flat faces" in str(error), error
    return f"+{grown[1]:.2f} / {grown[-1]:.2f} mm3"


@case("EXTRUDE_FACE joined to an open surface: same shape as on the closed solid, in every mode")
def extrude_joined_sheet():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing

    def made(faces_of, distance, mode, keep):
        shape = engine.read_shape(faces_of)
        faces = list(engine.shape_faces(shape))
        picked = [index for index, face in enumerate(faces, 1) if keep(engine.extrusion_normal(face))]
        result = call({"action": "EXTRUDE_FACE", "brep": faces_of, "face": picked[0], "faces": picked, "join": True,
                       "along_normal": True, "distance": distance, "region": mode})
        return result, engine.read_shape(result["brep"])

    size = 5000.0
    body = call({"action": "PRIMITIVE", "primitive": "BOX", "dimensions": [size, size * .6, size * .4],
                 "start_mm": 0.0})["brep"]
    sewing = BRepBuilderAPI_Sewing(1e-6)
    for face in engine.shape_faces(engine.read_shape(body)):
        if engine.extrusion_normal(face).X() > -.9:   # the end at x = 0 stays open
            sewing.Add(face)
    sewing.Perform()
    sheet = engine.pack_shape(sewing.SewedShape())
    out = []
    for mode in (False, True, "DIRECTION"):
        for distance in (400.0, -400.0):
            keep = lambda normal: normal.Z() > .9 or normal.Y() < -.9  # noqa: E731
            solid, closed = made(body, distance, mode, keep)
            result, opened = made(sheet, distance, mode, keep)
            assert solid["solid"] and not result["solid"] and engine.is_valid(opened)
            end = sum(engine.face_area(face) for face in engine.shape_faces(closed)
                      if engine.face_sense(face)[1].X() < -.9 and abs(engine.face_sense(face)[0].X()) < 1e-6)
            if distance > 0:
                end = size * .6 * size * .4   # outward the new end walls close, only the old opening stays
            gap = engine.face_area(closed) - end - engine.face_area(opened)
            assert abs(gap) < 1e-3 * size, f"{mode} {distance}: area differs by {gap:.1f}"
            top = max(engine.shape_faces(opened), key=lambda face: engine.face_sense(face)[0].Z())
            assert engine.face_sense(top)[1].Z() > .5, "the surface turned inside out"
            out.append(f"{len(list(engine.shape_faces(opened)))}")
    return "faces " + "/".join(out)


@case("EXTRUDE_FACE on a band round a cylinder: a ring outward, a groove inward, new or same body")
def extrude_cylinder_band():
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    radius, low, band, high = 3000.0, 1000.0, 2500.0, 1500.0
    body, start = None, 0.0
    for height in (low, band, high):
        part = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, start), gp_Dir(0, 0, 1)), radius, height).Shape()
        body, start = part if body is None else BRepAlgoAPI_Fuse(body, part).Shape(), start + height
    volume = engine.solid_volume(body)
    middle = next(index for index, face in enumerate(engine.shape_faces(body), 1)
                  if engine.is_band(face) and low < engine.face_sense(face)[0].Z() < low + band)
    for distance in (500.0, 9000.0, -500.0, -2900.0):
        ring = math.pi * band * ((radius + distance) ** 2 - radius ** 2)
        for join in (False, True):
            result = call({"action": "EXTRUDE_FACE", "brep": engine.pack_shape(body), "face": middle, "join": join,
                           "along_normal": True, "distance": distance})
            made = engine.solid_volume(engine.read_shape(result["brep"]))
            expected = volume + ring if join else abs(ring)
            assert result["solid"] and math.isclose(made, expected, rel_tol=1e-6), f"{distance} {join}: {made}"
    try:
        call({"action": "EXTRUDE_FACE", "brep": engine.pack_shape(body), "face": middle, "join": True,
              "along_normal": True, "distance": -radius - 100})
    except ValueError as error:
        assert "shorter distance" in str(error), str(error)
    else:
        raise AssertionError("a groove past the axis was accepted")
    return "+500, +9000, -500, -2900 mm exact"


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


@case("SPLIT_BODY by a plane, a body and an extended surface; imprint keeps one body; surfaces split too")
def _():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Geom import Geom_CylindricalSurface
    from OCP.TopAbs import TopAbs_FACE
    from OCP.gp import gp_Ax3, gp_Dir, gp_Pln, gp_Pnt

    body = box(20, 10, 10)["brep"]

    def split(tool, mode="SPLIT", brep=body):
        pieces = call({"action": "SPLIT_BODY", "mode": mode, "brep": brep, "tool": tool})["pieces"]
        shapes = [engine.read_shape(piece["brep"]) for piece in pieces]
        if all(piece["solid"] for piece in pieces):
            return [round(engine.solid_volume(shape), 3) for shape in shapes]
        return [len(engine.unique_shapes(shape, TopAbs_FACE)) for shape in shapes]

    plane = split({"kind": "PLANE", "plane": [[5, 0, 0], [1, 0, 0]]})
    assert plane == [500.0, 1500.0], plane
    imprint = call({"action": "SPLIT_BODY", "mode": "CUT", "brep": body,
                    "tool": {"kind": "PLANE", "plane": [[5, 0, 0], [1, 0, 0]]}})["pieces"]
    assert len(imprint) == 1 and len(engine.unique_shapes(engine.read_shape(imprint[0]["brep"]), TopAbs_FACE)) == 10
    rod = call({"action": "PRIMITIVE", "primitive": "CYLINDER", "dimensions": [4, 30], "start_mm": 0.0,
                "centered": False})["brep"]
    tool_body = split({"kind": "SHAPE", "brep": rod, "matrix": [[1, 0, 0, 10], [0, 1, 0, 5], [0, 0, 1, -5]]})
    assert len(tool_body) == 2 and abs(min(tool_body) - math.pi * 16 * 10) < 1e-3, tool_body
    small = engine.pack_shape(BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 0, 3, 0, 3).Face())
    lifted = [[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 4]]
    try:
        split({"kind": "SHAPE", "brep": small, "matrix": lifted})
        raise AssertionError("a surface inside the body split it without Extend")
    except ValueError:
        pass
    extended = split({"kind": "SHAPE", "brep": small, "matrix": lifted, "extend": True})
    assert extended == [800.0, 1200.0], extended
    sheet = engine.pack_shape(BRepBuilderAPI_MakeFace(Geom_CylindricalSurface(
        gp_Ax3(gp_Pnt(10, 5, -20), gp_Dir(0, 1, 0), gp_Dir(1, 0, 0)), 22), 0.3, 0.6, -2, 2, 1e-6).Face())
    curved = split({"kind": "SHAPE", "brep": sheet, "matrix": IDENTITY, "extend": True})
    assert len(curved) == 2 and math.isclose(sum(curved), 2000, rel_tol=1e-7), curved
    surface = split({"kind": "PLANE", "plane": [[29.5, 0, 0], [1, 0, 0]]}, brep=sheet)
    assert surface == [1, 1], surface
    return f"plane {plane}, body {tool_body}, extended {extended}, curved {curved}, surface {surface}"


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


@case("Edit Surface edge points: neighbours follow on a sloped block and a smooth Loft body, also large")
def _():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Pnt, gp_Vec

    def outline(points):
        maker = BRepBuilderAPI_MakePolygon()
        for point in points:
            maker.Add(gp_Pnt(*point))
        maker.Close()
        return maker.Wire()

    def edges_moved(shape, spot, offsets):
        faces = list(engine.shape_faces(shape))
        face = 1 + min(range(len(faces)), key=lambda i: center(faces[i]).Distance(gp_Pnt(*spot)))
        brep = engine.pack_shape(shape)
        net = engine.run({"action": "SURFACE_CONTROL_NET", "brep": brep, "face": face})
        size = [len(net["poles"]), len(net["poles"][0])]
        assert net["keep_boundary"] and not net["fixed"], net["fixed"]
        result = call({"action": "EDIT_SURFACE", "brep": brep, "face": face, "size": size,
                       "offsets": [(u % size[0], v % size[1], move) for u, v, move in offsets]})
        assert result["solid"]
        assert len(list(engine.shape_faces(engine.read_shape(result["brep"])))) == len(faces)

    def center(face):
        from OCP.BRepGProp import BRepGProp
        from OCP.GProp import GProp_GProps

        properties = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, properties)
        return properties.CentreOfMass()

    for k in (1.0, 20.0):
        block = BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(outline(
            [(0, 0, 0), (0, 100 * k, 0), (0, 100 * k, 80 * k), (0, 35 * k, 80 * k), (0, 0, 40 * k)])).Face(),
            gp_Vec(100 * k, 0, 0)).Shape()
        sections = BRepOffsetAPI_ThruSections(True, False)
        for x, y, z in ((30, 20, 0), (45, 30, 30), (25, 15, 70)):
            sections.AddWire(outline([(a * x * k, b * y * k, z * k) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]))
        sections.Build()
        move = (4 * k, -8 * k, 6 * k)
        for point in ((-1, 1), (1, -1), (-1, -1)):   # inside two sides, and a corner
            edges_moved(block, (50 * k, 67 * k, 80 * k), [(*point, move)])
            edges_moved(sections.Shape(), (0, -28 * k, 35 * k), [(*point, move)])
    return "sloped block and Loft: side and corner points, 100 mm and 2 m"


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


@case("MIRROR live copy, picked-face plane with offset handle, and MERGE into one seamless solid")
def _():
    from OCP.TopAbs import TopAbs_FACE

    body = box(10, 6, 4)   # x 0..10
    source = {"brep": body["brep"], "matrix": IDENTITY}
    copy = call({"action": "MIRROR", "source": source, "plane": "YZ", "origin": [0, 0, 0], "mode": "LIVE"})
    assert abs(solid_volume(copy["brep"]) - 240) < 1e-6
    handle = copy["offset_handle"]
    assert handle["direction"] == [1.0, 0.0, 0.0] and abs(handle["point"][1] - 3) < 1e-9, handle
    # A face picked in the viewport (float32 noise) snaps to the exact side face x = 10, then the offset moves it.
    picked = call({"action": "MIRROR", "source": source, "plane": "CUSTOM", "origin": [10.0000004, 2, 1],
                   "normal": [1, 0.0000002, 0], "offset": 1.5, "mode": "LIVE"})
    assert abs(picked["mirror_plane"][0][0] - 11.5) < 1e-9 and picked["mirror_plane"][1] == [1.0, 0.0, 0.0], picked["mirror_plane"]
    assert picked["offset_handle"]["value"] == 1.5
    # MERGE about the touching face: one 20 x 6 x 4 block with 6 faces, no seam.
    merged = call({"action": "MIRROR", "source": source, "plane": "CUSTOM", "origin": [10, 3, 2],
                   "normal": [1, 0, 0], "mode": "MERGE"})
    faces = engine.shape_index(engine.read_shape(merged["brep"]), TopAbs_FACE).Extent()
    assert faces == 6 and abs(solid_volume(merged["brep"]) - 480) < 1e-6, (faces, solid_volume(merged["brep"]))
    assert merged["solid"] and "warning" not in merged
    apart = call({"action": "MIRROR", "source": source, "plane": "YZ", "origin": [-5, 0, 0], "mode": "MERGE"})
    assert "warning" in apart and abs(solid_volume(apart["brep"]) - 480) < 1e-6
    # Settings saved before Live Mirror (no mode, no offset) still build a plain copy.
    old = call({"action": "MIRROR", "source": source, "plane": "XY", "origin": [0, 0, 0]})
    assert abs(solid_volume(old["brep"]) - 240) < 1e-6
    return f"merged {faces} faces"


@case("Loft from a chain of picked rim edges of an open box to an open curve (Whole Side and Picked Edges), at large size")
def loft_picked_chain():
    from OCP.BRep import BRep_Builder
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopoDS import TopoDS_Shell

    size = 2000.0
    faces = list(engine.shape_faces(BRepPrimAPI_MakeBox(size, size, size / 2).Shape()))
    builder, shell = BRep_Builder(), TopoDS_Shell()
    builder.MakeShell(shell)
    for face in faces:
        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, props)
        if props.CentreOfMass().Z() < size / 2 - 1e-6:   # every face but the top
            builder.Add(shell, face)
    brep = engine.pack_shape(shell)
    rim = {}
    for index, edge in enumerate(engine.unique_shapes(engine.read_shape(brep), TopAbs_EDGE), 1):
        curve = BRepAdaptor_Curve(engine.shape_cast("Edge")(edge))
        a, b = curve.Value(curve.FirstParameter()), curve.Value(curve.LastParameter())
        if abs(a.Z() - size / 2) < 1e-6 and abs(b.Z() - size / 2) < 1e-6:
            if abs(a.Y()) < 1e-6 and abs(b.Y()) < 1e-6:
                rim["front"] = index
            elif abs(a.X() - size) < 1e-6 and abs(b.X() - size) < 1e-6:
                rim["right"] = index
    assert len(rim) == 2, rim
    curve = line_curve((-0.2 * size, -1.2 * size, size), (2.2 * size, 1.2 * size, size))
    out = []
    for chain in (True, False):
        item = {"brep": brep, "matrix": IDENTITY3, "edge": rim["front"], "edges": [rim["front"], rim["right"]]}
        if chain:
            item["chain"] = True   # the whole opening is closed: the open curve takes the picked chain
        result = call({"action": "LOFT", "sections": [item, curve]})
        shape = engine.read_shape(result["brep"])
        faces = len(list(engine.shape_faces(shape)))
        assert not result["solid"] and faces >= 1, (chain, faces)
        # The surface spans both picked edges: it reaches the box's far right corner (x = size, y = size).
        from OCP.BRepExtrema import BRepExtrema_DistShapeShape
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
        from OCP.gp import gp_Pnt
        corner = BRepBuilderAPI_MakeVertex(gp_Pnt(size, size, size / 2)).Vertex()
        gap = BRepExtrema_DistShapeShape(corner, shape).Value()
        assert gap < 1e-3, (chain, gap)
        out.append(f"{'Whole Side' if chain else 'Picked'}: {summary(result)}")
    return "; ".join(out)


@case("CENTER_WIRE moves a far-away curve's origin to the middle of its bounds and keeps its shape")
def _():
    far = {"kind": "BSPLINE", "closed": False, "degree": 3, "knots": [0, 1], "multiplicities": [4, 4],
           "poles": [[9000, 400, 0], [9020, 440, 0], [9060, 440, 0], [9080, 400, 0]]}
    result = call({"action": "CENTER_WIRE", "profile": far})
    assert abs(result["offset"][0] - 9040) < 1.0 and abs(result["offset"][1] - 420) < 25, result["offset"]
    wire = result["profile"]
    assert wire["kind"] == "WIRE"
    before = call({"action": "WIRE_PREVIEW", "profile": far})
    after = call({"action": "WIRE_PREVIEW", "profile": wire})
    first, last = before["edges"][0][0], before["edges"][0][-1]
    moved_first, moved_last = after["edges"][0][0], after["edges"][0][-1]
    for a, b in ((first, moved_first), (last, moved_last)):
        for axis in range(3):
            assert abs(a[axis] - b[axis] - result["offset"][axis]) < 1e-6, (a, b, result["offset"])
    again = call({"action": "CENTER_WIRE", "profile": wire})
    assert max(abs(v) for v in again["offset"]) < 1e-3, again["offset"]


@case("DUPLICATE_CURVES copies picked edges and face outlines as joined, independent curves")
def duplicate_curves():
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_VERTEX
    from OCP.TopExp import TopExp

    body = box(12, 10, 5)
    shape = engine.read_shape(body["brep"])
    edges = engine.unique_shapes(shape, TopAbs_EDGE)

    def ends(number):
        edge = engine.shape_cast("Edge")(edges[number - 1])
        return [BRep_Tool.Pnt_s(vertex) for vertex in (TopExp.FirstVertex_s(edge), TopExp.LastVertex_s(edge))]

    def corners(wire):
        """Wire vertices back in body space, rounded."""
        shape, frame = engine.make_wire(wire["profile"]), wire["frame"]
        assert engine.is_valid(shape)
        points = set()
        for vertex in engine.unique_shapes(shape, TopAbs_VERTEX):
            p = BRep_Tool.Pnt_s(engine.shape_cast("Vertex")(vertex))
            local = (p.X(), p.Y(), p.Z())
            if frame:
                local = [sum(frame[r][k] * local[k] for k in range(3)) + frame[r][3] for r in range(3)]
            points.add(tuple(round(value, 6) + 0 for value in local))
        return points, len(engine.unique_shapes(shape, TopAbs_EDGE))

    faces = list(engine.shape_faces(shape))
    top = next(n for n, face in enumerate(faces, 1)
               if all(abs(p.Z() - 5) < 1e-9 for e in engine.unique_shapes(face, TopAbs_EDGE)
                      for p in ends(engine.shape_index(shape, TopAbs_EDGE).FindIndex(e))))
    # A face: its closed outline, framed on the face with Z along the outward normal.
    wires = call({"action": "DUPLICATE_CURVES", "brep": body["brep"], "faces": [top]})["wires"]
    assert len(wires) == 1 and wires[0]["profile"]["closed"], wires
    frame = wires[0]["frame"]
    assert [round(frame[r][2], 9) for r in range(3)] == [0, 0, 1] and [round(frame[r][3], 9) for r in range(3)] == [6, 5, 5], frame
    points, count = corners(wires[0])
    assert count == 4 and points == {(0, 0, 5), (12, 0, 5), (0, 10, 5), (12, 10, 5)}, points
    # Three touching top edges join into one open curve; two separate vertical edges stay two curves.
    tops = [n for n in range(1, len(edges) + 1) if all(abs(p.Z() - 5) < 1e-9 for p in ends(n))]
    chain = [tops[0]]
    while len(chain) < 3:
        chain.append(next(n for n in tops if n not in chain and any(
            p.Distance(q) < 1e-9 for p in ends(chain[-1]) for q in ends(n))))
    wires = call({"action": "DUPLICATE_CURVES", "brep": body["brep"], "edges": [chain[2], chain[0], chain[1]]})["wires"]
    assert len(wires) == 1 and not wires[0]["profile"]["closed"] and corners(wires[0])[1] == 3, wires
    risers = [n for n in range(1, len(edges) + 1) if sorted(round(p.Z()) for p in ends(n)) == [0, 5]]
    apart = [risers[0], next(n for n in risers[1:] if all(p.Distance(q) > 11 for p in ends(risers[0]) for q in ends(n)))]
    wires = call({"action": "DUPLICATE_CURVES", "brep": body["brep"], "edges": apart})["wires"]
    assert len(wires) == 2 and all(wire["frame"] is None for wire in wires), wires
    # Two neighbouring faces: the shared edge is inside, so one closed 6-edge outline (not flat, no frame).
    side = next(n for n, face in enumerate(faces, 1) if n != top and any(
        edge.IsSame(other) for edge in engine.unique_shapes(face, TopAbs_EDGE)
        for other in engine.unique_shapes(faces[top - 1], TopAbs_EDGE)))
    wires = call({"action": "DUPLICATE_CURVES", "brep": body["brep"], "faces": [top, side]})["wires"]
    assert len(wires) == 1 and wires[0]["profile"]["closed"] and wires[0]["frame"] is None, wires
    assert corners(wires[0])[1] == 6
    # A cylinder's side: its seam is dropped, the two circles come out as closed, flat curves.
    cylinder = call({"action": "PRIMITIVE", "primitive": "CYLINDER", "dimensions": [4, 6],
                     "start_mm": 0.0, "centered": False})
    sides = [n for n, face in enumerate(engine.shape_faces(engine.read_shape(cylinder["brep"])), 1)
             if len(engine.unique_shapes(face, TopAbs_EDGE)) == 3]
    wires = call({"action": "DUPLICATE_CURVES", "brep": cylinder["brep"], "faces": sides})["wires"]
    assert len(wires) == 2 and all(w["profile"]["closed"] and w["frame"] for w in wires), wires
    # A copied face outline is a working profile: it extrudes along its own Z into a 12 x 10 x 3 solid.
    outline = call({"action": "DUPLICATE_CURVES", "brep": body["brep"], "faces": [top]})["wires"][0]
    solid = call({"action": "EXTRUDE", "profile": outline["profile"], "distance": 3, "direction": [0, 0, 1]})
    assert solid["solid"] and abs(solid_volume(solid["brep"]) - 360) < 1e-6, solid_volume(solid["brep"])
    # A body whose B-rep carries a location (moved copy, array item): copies land on its edges, not offset twice.
    from OCP.TopLoc import TopLoc_Location
    from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf
    turn = gp_Trsf()
    turn.SetRotation(gp_Ax1(gp_Pnt(3, 0, 0), gp_Dir(0, 0, 1)), math.pi / 2)
    moved = engine.pack_shape(shape.Moved(TopLoc_Location(turn)))
    wires = call({"action": "DUPLICATE_CURVES", "brep": moved, "faces": [top]})["wires"]
    assert corners(wires[0])[0] == {(3, -3, 5), (3, 9, 5), (-7, -3, 5), (-7, 9, 5)}, corners(wires[0])[0]
    try:
        call({"action": "DUPLICATE_CURVES", "brep": body["brep"]})
        raise AssertionError("an empty pick must fail")
    except ValueError:
        pass
    return "outlines, chains, cylinder, located body"


@case("Move Cutout slides holes and pockets over a body and closes their old places, at large size")
def move_cutout():
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    def cylinder(point, direction, radius, height):
        return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*point), gp_Dir(*direction)), radius, height).Solid()

    def without(body, *cutters):
        cut = engine.boolean_operation("CUT", body, list(cutters)).Shape()
        return engine.unique_shapes(cut, TopAbs_SOLID)[0]

    def wall(body, radius):
        """The number of the cylinder face of this radius."""
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.GeomAbs import GeomAbs_Cylinder

        for number, face in enumerate(engine.unique_shapes(body, TopAbs_FACE), 1):
            surface = BRepAdaptor_Surface(engine.shape_cast("Face")(face))
            if surface.GetType() == GeomAbs_Cylinder and abs(surface.Cylinder().Radius() - radius) < 1e-6 * radius:
                return number
        raise AssertionError("no such face")

    def move(body, face, offset):
        return call({"action": "MOVE_TOPOLOGY", "brep": engine.pack_shape(body), "face": face, "faces": [face],
                     "offset": list(offset)})

    def gained(body, result):
        return engine.solid_volume(engine.read_shape(result["brep"])) - engine.solid_volume(body)

    def refused(body, face, offset, words):
        try:
            move(body, face, offset)
        except ValueError as error:
            assert words in str(error), error
            return
        raise AssertionError("the move must be refused")

    for scale in (1, 100):
        size, small = scale ** 3, 1e-5 * scale ** 3
        block = BRepPrimAPI_MakeBox(100.0 * scale, 60.0 * scale, 50.0 * scale).Solid()
        area = math.pi * (10 * scale) ** 2
        blind = without(block, cylinder((45 * scale, 30 * scale, 41 * scale), (0, 0, 1), 10 * scale, 20 * scale))
        face, count = wall(blind, 10 * scale), len(engine.unique_shapes(blind, TopAbs_FACE))
        slid = move(blind, face, (20 * scale, 5 * scale, 0))
        assert abs(gained(blind, slid)) < small and slid["moved_faces"], gained(blind, slid)
        assert len(engine.unique_shapes(engine.read_shape(slid["brep"]), TopAbs_FACE)) == count
        found = engine.run({"action": "FIND_CUTOUT", "brep": slid["brep"], "faces": slid["moved_faces"]})
        assert math.dist(found["pivot"], (65 * scale, 35 * scale, 50 * scale)) < 1e-6 * scale, found
        deeper = move(blind, face, (0, 0, -5 * scale))
        assert abs(gained(blind, deeper) + 5 * scale * area) < 1e-6 * size * 1e3, gained(blind, deeper)
        refused(blind, face, (500 * scale, 0, 0), "leave the body")

        # Over a round face the walls run on up to the surface, in their own cylinder.
        rod = cylinder((0, 0, 0), (0, 0, 1), 40 * scale, 100 * scale)
        pipe = without(rod, cylinder((0, 0, -scale), (0, 0, 1), 34 * scale, 110 * scale))
        holed = without(pipe, cylinder((0, 0, 50 * scale), (-1, 0, 0), 8 * scale, 60 * scale))
        moved = move(holed, wall(holed, 8 * scale), (0, 15 * scale, 0))
        assert len(engine.unique_shapes(engine.read_shape(moved["brep"]), TopAbs_FACE)) == 5
        assert gained(holed, moved) < 0

    plain = engine.pack_shape(block)
    assert not engine.run({"action": "FIND_CUTOUT", "brep": plain, "faces": [1]})["faces"]


@case("Move Edge and Move Vertex rebuild the faces around them, Fillet/Chamfer still build, at large size")
def move_edge_vertex():
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GeomAbs import GeomAbs_Circle
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE

    def volume(result):
        return engine.solid_volume(engine.read_shape(result["brep"]))

    def edges(result):
        return [engine.shape_cast("Edge")(edge)
                for edge in engine.unique_shapes(engine.read_shape(result["brep"]), TopAbs_EDGE)]

    def middle(edge):
        curve = BRepAdaptor_Curve(edge)
        spot = curve.Value((curve.FirstParameter() + curve.LastParameter()) / 2)
        return round(spot.X(), 3), round(spot.Y(), 3), round(spot.Z(), 3)

    def move(result, offset, edges=(), vertices=()):
        return call({"action": "MOVE_TOPOLOGY", "brep": result["brep"], "edges": list(edges),
                     "vertices": list(vertices), "offset": list(offset)})

    def refused(result, offset, edges=(), vertices=(), words=""):
        try:
            move(result, offset, edges, vertices)
        except ValueError as error:
            assert words in str(error), error
            return
        raise AssertionError("the move must be refused")

    for scale in (1, 100):
        body = box(12 * scale, 10 * scale, 5 * scale)
        front_top = next(n for n, edge in enumerate(edges(body), 1) if middle(edge) == (6 * scale, 0, 5 * scale))
        # The front top edge up: the front stays flat (taller), the top tilts into one plane, 600 + 180.
        lifted = move(body, (0, 0, 3 * scale), edges=[front_top])
        assert lifted["solid"] and abs(volume(lifted) - 780 * scale ** 3) < 1e-6 * scale ** 3, volume(lifted)
        assert lifted["moved_edges"] and len(lifted["moved_vertices"]) == 2, lifted
        # Out over the front: the sides stay flat.
        out = move(body, (0, -3 * scale, 0), edges=[front_top])
        assert abs(volume(out) - 690 * scale ** 3) < 1e-6 * scale ** 3, volume(out)
        # One corner up: the top becomes a twisted (ruled) face, +1/4 of the lift over the top's area.
        corner = move(body, (0, 0, 2 * scale), vertices=[1])
        assert abs(volume(corner) - 660 * scale ** 3) < 1e-6 * scale ** 3, volume(corner)
        # Through the body: the top would turn over.
        refused(body, (0, 0, -6 * scale), edges=[front_top], words="inside out")
        refused(body, (0, 12 * scale, 0), edges=[front_top], words="inside out")
        # Fillet and Chamfer build on the moved edge and on every edge beside it.
        for kind in ("FILLET", "CHAMFER"):
            for edge in range(1, len(edges(lifted)) + 1):
                made = call({"action": kind, "brep": lifted["brep"], "edge": edge, "edges": [edge],
                             "distance": 0.8 * scale, "profile": "ROUND"})
                assert made["solid"], (kind, edge)

    # A cylinder's top circle moved aside: an oblique cylinder of the same volume; up: taller.
    cylinder = call({"action": "PRIMITIVE", "primitive": "CYLINDER", "dimensions": [4, 6],
                     "start_mm": 0.0, "centered": False})
    top = next(n for n, edge in enumerate(edges(cylinder), 1)
               if BRepAdaptor_Curve(edge).GetType() == GeomAbs_Circle and middle(edge)[2] == 6)
    leaning = move(cylinder, (2, 0, 0), edges=[top])
    assert abs(volume(leaning) - math.pi * 16 * 6) < 1e-6, volume(leaning)
    assert abs(volume(move(cylinder, (0, 0, 2), edges=[top])) - math.pi * 16 * 8) < 1e-6
    refused(cylinder, (0, 0, -7), edges=[top], words="inside out")

    # A rounded corner (an arc on the top) lifted: the top bends into a Coons patch that holds its edges
    # exactly, the fillet face becomes ruled, and Fillet/Chamfer still build on the arc and its neighbours.
    body = box()
    vertical = next(n for n, edge in enumerate(edges(body), 1) if middle(edge) == (0, 0, 2.5))
    rounded = call({"action": "FILLET", "brep": body["brep"], "edge": vertical, "edges": [vertical],
                    "distance": 3.0, "profile": "ROUND"})
    arc = next(n for n, edge in enumerate(edges(rounded), 1)
               if BRepAdaptor_Curve(edge).GetType() == GeomAbs_Circle and middle(edge)[2] == 5)
    bent = move(rounded, (0, 0, 2), edges=[arc])
    shape = engine.read_shape(bent["brep"])
    assert len(engine.unique_shapes(shape, TopAbs_FACE)) == 7
    from OCP.BRep import BRep_Tool
    assert max(BRep_Tool.Tolerance_s(edge) for edge in edges(bent)) < 1e-5, "loose edges on the bent face"
    moved_arc = bent["moved_edges"][0]
    for kind in ("FILLET", "CHAMFER"):
        made = call({"action": kind, "brep": bent["brep"], "edge": moved_arc, "edges": [moved_arc],
                     "distance": 1.0, "profile": "ROUND"})
        assert made["solid"]
        # Every edge but the two where the fillet face runs smoothly into the sides (never blendable).
        smooth = 0
        for edge in range(1, len(edges(bent)) + 1):
            try:
                call({"action": kind, "brep": bent["brep"], "edge": edge, "edges": [edge],
                      "distance": 0.5, "profile": "ROUND"})
            except ValueError:
                smooth += 1
        assert smooth == 2, (kind, smooth)

    # A vertex picked by number moves with its saved position when the numbering changed upstream.
    shifted = call({"action": "MOVE_TOPOLOGY", "brep": body["brep"], "vertices": [99],
                    "vertex_points": [[0, 0, 0]], "offset": [0, 0, -1]})
    assert abs(volume(shifted) - 630) < 1e-6, volume(shifted)
    return "edges, vertices, cylinder, bent top, blends"


@case("REBUILD_CURVE gives fit points or fitted control points for any curve")
def rebuild_curve_points():
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox

    bend = {"kind": "BEZIER", "closed": False, "segments": [[[0, 0, 0], [10, 0, 0], [20, 10, 0], [30, 30, 5]]]}
    fit = call({"action": "REBUILD_CURVE", "profile": bend, "count": 7, "mode": "FIT"})
    assert len(fit["points"]) == 7 and not fit["closed"]
    assert fit["points"][0] == [0, 0, 0] and [round(v, 9) for v in fit["points"][-1]] == [30, 30, 5], fit["points"]
    control = call({"action": "REBUILD_CURVE", "profile": bend, "count": 12, "mode": "CONTROL"})
    assert len(control["points"]) == 12 and control["degree"] == 3 and control["deviation"] < 0.01, control["deviation"]
    circle = call({"action": "REBUILD_CURVE", "profile": {"kind": "CIRCLE", "closed": True, "radius": 10},
                   "count": 12, "mode": "CONTROL"})
    assert circle["closed"] and len(circle["points"]) == 12 and circle["deviation"] < 0.01, circle["deviation"]
    # A face outline copied from a body (a WIRE of four lines) becomes editable points around it.
    box_shape = engine.pack_shape(BRepPrimAPI_MakeBox(20, 10, 5).Shape())
    outline = call({"action": "DUPLICATE_CURVES", "brep": box_shape, "faces": [1]})["wires"][0]["profile"]
    loop = call({"action": "REBUILD_CURVE", "profile": outline, "count": 6, "mode": "FIT"})
    assert loop["closed"] and len(loop["points"]) == 6
    for mode, count in (("FIT", 1), ("CONTROL", 600)):
        try:
            call({"action": "REBUILD_CURVE", "profile": bend, "count": count, "mode": mode})
            raise AssertionError(f"{count} points must fail")
        except ValueError:
            pass
    return f"control dev {control['deviation']:.4f}, circle {circle['deviation']:.4f}"


def _loop_faces(brep):
    return len(list(engine.shape_faces(engine.read_shape(brep))))


def _ring_edge(brep, faces):
    """The first edge whose loop crosses `faces` faces and closes."""
    from OCP.TopAbs import TopAbs_EDGE

    count = engine.shape_index(engine.read_shape(brep), TopAbs_EDGE).Extent()
    for edge in range(1, count + 1):
        try:
            ring = call({"action": "LOOP_PREVIEW", "brep": brep, "edge": edge, "rows": 5})
        except ValueError:
            continue
        if ring["faces"] == faces and ring["closed"]:
            return edge, ring
    raise AssertionError(f"no closed loop over {faces} faces")


@case("Loop split (Ctrl+R) runs round a filleted box, at large size")
def loop_split_filleted_box():
    scale = 100
    box_ = call({"action": "PRIMITIVE", "primitive": "BOX", "dimensions": [12 * scale, 10 * scale, 5 * scale],
                 "start_mm": 0.0, "centered": False})
    filleted = call({"action": "FILLET", "brep": box_["brep"], "edge": 1, "distance": 2.0 * scale})
    before = _loop_faces(filleted["brep"])
    edge, ring = _ring_edge(filleted["brep"], 5)   # round the fillet and the four flat faces it joins
    assert len(ring["rows"]) == 5 and len(ring["rows"][0]) == 5, ring
    assert any(len(line) == engine.LOOP_PREVIEW_POINTS for line in ring["rows"][0]), "fillet cut not sampled"
    assert len(ring["row_faces"][0]) == 5 and edge in ring["edges"] and len(ring["edges"]) == 5, ring["edges"]
    one = call({"action": "SPLIT_FACE", "brep": filleted["brep"], "loop": True, "edge": edge, "fractions": [0.3]})
    assert one["solid"] and _loop_faces(one["brep"]) == before + 5
    three = call({"action": "SPLIT_FACE", "brep": filleted["brep"], "loop": True, "edge": edge,
                  "fractions": [0.25, 0.5, 0.75]})
    assert three["solid"] and _loop_faces(three["brep"]) == before + 15
    # The fillet is split into two cylinder faces (an exact arc cut, not a B-spline patch).
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cylinder
    shape = engine.read_shape(one["brep"])
    cylinders = [face for face in engine.shape_faces(shape) if BRepAdaptor_Surface(face).GetType() == GeomAbs_Cylinder]
    assert len(cylinders) == 2, len(cylinders)
    for bad in ([0.0], [1.0]):
        try:
            call({"action": "SPLIT_FACE", "brep": filleted["brep"], "loop": True, "edge": edge, "fractions": bad})
            raise AssertionError("a loop on a corner must fail")
        except ValueError:
            pass
    return f"edge {edge}, {before} -> {_loop_faces(three['brep'])} faces"


@case("Loop split limited to selected faces")
def loop_split_selected_faces():
    filleted = call({"action": "FILLET", "brep": box()["brep"], "edge": 1, "distance": 2.0})
    before = _loop_faces(filleted["brep"])
    edge, _ = _ring_edge(filleted["brep"], 5)
    shape = engine.read_shape(filleted["brep"])
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp
    adjacency = engine.collection_type("shape_adjacency")()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, adjacency)
    faces = list(engine.shape_faces(shape))
    hovered = engine.shape_index(shape, TopAbs_EDGE).FindKey(edge)
    touching = sorted({next(n for n, face in enumerate(faces, 1) if face.IsSame(item))
                       for item in adjacency.FindFromKey(hovered)})
    limited = call({"action": "SPLIT_FACE", "brep": filleted["brep"], "loop": True, "edge": edge,
                    "fractions": [0.5], "faces": touching})
    assert _loop_faces(limited["brep"]) == before + len(touching) == before + 2, touching
    preview = call({"action": "LOOP_PREVIEW", "brep": filleted["brep"], "edge": edge, "faces": touching[:1]})
    assert preview["faces"] == 1 and not preview["closed"]
    return f"faces {touching}"


@case("Loop split runs on past an earlier cut that ends at its edge (T-junction)")
def loop_split_t_junction():
    from OCP.TopAbs import TopAbs_EDGE
    plain = box()["brep"]
    # Split one face only (Selected Faces): its cut ends on the neighbouring faces' edges.
    first = call({"action": "SPLIT_FACE", "brep": plain, "loop": True, "edge": 1, "fractions": [0.5], "faces": [1]})
    base = _loop_faces(first["brep"])
    assert base == 7, base
    best = 0
    count = engine.shape_index(engine.read_shape(first["brep"]), TopAbs_EDGE).Extent()
    for edge in range(1, count + 1):
        try:
            result = call({"action": "SPLIT_FACE", "brep": first["brep"], "loop": True, "edge": edge,
                           "fractions": [0.3]})
        except ValueError:
            continue
        best = max(best, _loop_faces(result["brep"]) - base)
    # A loop across the split face's halves goes on round all four faces of its ring.
    assert best >= 4, best
    return f"best loop splits {best} faces"


@case("A contour imprinted on a smooth Loft keeps its line; the seams that cut a round in two stay hidden")
def imprint_line_on_loft():
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse, BRepAlgoAPI_Splitter
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.GeomAbs import GeomAbs_Cylinder
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    def side(shape):
        return next(face for face in engine.shape_faces(shape)
                    if BRepAdaptor_Surface(face).GetType() == GeomAbs_Cylinder)

    loft = call({"action": "LOFT", "sections": [wavy_section(0, 0, 8), wavy_section(60, 0, -8)],
                 "continuity": ["G0", "G0"]})
    cutter = side(BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(30, 0, -50), gp_Dir(0, 0, 1)), 8.0, 100.0).Shape())
    split = BRepAlgoAPI_Splitter()
    arguments, tools = engine.collection_type("shape_list")(), engine.collection_type("shape_list")()
    arguments.Append(engine.read_shape(loft["brep"]))
    tools.Append(cutter)
    split.SetArguments(arguments)
    split.SetTools(tools)
    split.Build()
    result = call({"action": "PREVIEW", "brep": engine.pack_shape(split.Shape())})
    assert len(result["face_edges"]) == 2, f"{len(result['face_edges'])} faces"
    assert not result["seam_edges"], f"hidden lines {result['seam_edges']}"

    pipe = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(-40, 0, 0), gp_Dir(1, 0, 0)), 20.0, 80.0).Shape()
    branch = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 8.0, 50.0).Shape()
    body = BRepAlgoAPI_Fuse(pipe, branch).Shape()
    adjacency, edges = engine.edge_adjacency(body), engine.unique_shapes(body, TopAbs_EDGE)
    junction = []
    for number, edge in enumerate(edges, 1):
        surfaces = [BRepAdaptor_Surface(engine.shape_cast("Face")(face)) for face in adjacency.FindFromKey(edge)]
        if len(surfaces) == 2 and all(surface.GetType() == GeomAbs_Cylinder for surface in surfaces):
            if abs(surfaces[0].Cylinder().Radius() - surfaces[1].Cylinder().Radius()) > 1:
                junction.append(number)
    rounded = call({"action": "FILLET", "brep": engine.pack_shape(body), "edge": junction[0], "edges": junction,
                    "distance": 3.0, "radius": 3.0})
    assert len(rounded["seam_edges"]) >= 2, "the seams across the round are drawn"
    return f"{len(result['edges'])} lines drawn, {len(rounded['seam_edges'])} seams hidden on the round"


@case("A round hole through a ball with a rounded rim: Push Face, Move Cutout, and the rim after its cutter changed")
def _():
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt

    size = 1945.0
    ball = call({"action": "PRIMITIVE", "primitive": "SPHERE", "dimensions": [17000], "start_mm": 0.0, "centered": False})

    def bored(radius, x=0.0, z=0.0):
        cutter = call({"action": "PRIMITIVE", "primitive": "CYLINDER", "dimensions": [radius, 40000],
                       "start_mm": 0.0, "centered": False})
        # The hole runs along X, so the seam of the ball crosses its rim.
        place = [[0, 0, 1, x - 20000], [0, 1, 0, 0], [-1, 0, 0, z]]
        return call({"action": "BOOLEAN", "kind": "CUT", "operands": [
            {"brep": ball["brep"], "matrix": IDENTITY3}, {"brep": cutter["brep"], "matrix": place, "cylinder": True}]})

    def rims(brep, z=0.0):
        """The edge numbers of the two rims of the hole."""
        shape = engine.read_shape(brep)
        numbers = engine.shape_index(shape, TopAbs_EDGE)
        axis = gp_Ax1(gp_Pnt(0, 0, z), gp_Dir(1, 0, 0))
        return [[numbers.FindIndex(edge) for edge in rim] for rim in engine.edge_rims(shape, lambda *_: True, axis)]

    def wall(brep):
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.GeomAbs import GeomAbs_Cylinder

        surfaces = [(number, BRepAdaptor_Surface(face))
                    for number, face in enumerate(engine.shape_faces(engine.read_shape(brep)), 1)]
        (number, surface), = [item for item in surfaces if item[1].GetType() == GeomAbs_Cylinder]
        return number, surface.Cylinder()

    body = bored(5103.158)
    edges = rims(body["brep"])[-1]
    rounded = call({"action": "FILLET", "brep": body["brep"], "edge": edges[0], "edges": edges, "distance": size})
    face, _ = wall(rounded["brep"])
    for distance in (788.46, -600.0):
        pushed = call({"action": "PUSH_FACE", "brep": rounded["brep"], "face": face, "faces": [face],
                       "distance": distance, "round_sizes": [size]})
        assert abs(wall(pushed["brep"])[1].Radius() - (5103.158 - distance)) < 1e-3, distance
        assert pushed["solid"]
    for offset in ((0, 0, 5000), (1500, 0, -1000)):
        moved = call({"action": "MOVE_TOPOLOGY", "brep": rounded["brep"], "face": face, "faces": [face],
                      "offset": offset, "round_sizes": [size]})
        assert moved["solid"] and abs(wall(moved["brep"])[1].Location().Z() - offset[2]) < 1e-3, offset

    for radius, x, z in ((4300, 0, 0), (5900, 0, 0), (5103.158, 1500, -1000), (4300, 1500, -1000)):
        new = bored(radius, x, z)
        found = call({"action": "REMAP_TOPOLOGY", "old": body["brep"], "new": new["brep"], "shift": (x, 0, z),
                      "edges": edges})["edges"]
        assert set(found) <= set(rims(new["brep"], z)[-1]), (radius, x, z, found)
        again = call({"action": "FILLET", "brep": new["brep"], "edge": found[0], "edges": sorted(set(found)),
                      "distance": size})
        assert call({"action": "REMAP_TOPOLOGY", "old": rounded["brep"], "new": again["brep"], "shift": (x, 0, z),
                     "face": face})["face"] == wall(again["brep"])[0]
    return summary(moved)


@case("Loop split round a cylinder crosses its seam")
def loop_split_cylinder():
    cylinder = call({"action": "PRIMITIVE", "primitive": "CYLINDER", "dimensions": [5, 10], "start_mm": 0.0})
    before = _loop_faces(cylinder["brep"])
    for edge in (1, 2, 3):   # rim circles and the seam all give the ring round the side
        result = call({"action": "SPLIT_FACE", "brep": cylinder["brep"], "loop": True, "edge": edge,
                       "fractions": [0.4]})
        assert result["solid"] and _loop_faces(result["brep"]) == before + 1
    return f"{before} -> {before + 1} faces"


@case("Split Face along the surface between two boundary points")
def split_face_on_surface():
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cylinder
    filleted = call({"action": "FILLET", "brep": box()["brep"], "edge": 1, "distance": 2.0})
    faces = list(engine.shape_faces(engine.read_shape(filleted["brep"])))
    face = next(n for n, item in enumerate(faces, 1) if BRepAdaptor_Surface(item).GetType() == GeomAbs_Cylinder)
    # The fillet runs up the box edge at x = y = 0 between the lines (0, 2, z) and (2, 0, z): a slanted cut.
    result = call({"action": "SPLIT_FACE", "brep": filleted["brep"], "face": face, "surface": True,
                   "endpoints": [[0, [0, 2, 0.5]], [0, [2, 0, 4.5]]]})
    assert result["solid"] and _loop_faces(result["brep"]) == len(faces) + 1
    return f"face {face} split"


@case("Diagnostics curvature map: convex fillet and sphere positive, planes zero")
def diagnostics_curvature():
    filleted = call({"action": "FILLET", "brep": box()["brep"], "edge": 1, "distance": 2.0})
    result = call({"action": "PREVIEW", "brep": filleted["brep"], "curvature": True})
    rows = result["surface_curvatures"]
    assert len(rows) == len(result["surface_types"])
    by_type = {}
    for kind, face in zip(result["surface_types"], rows):
        by_type.setdefault(kind, []).extend(face)
    assert all(k1 == 0 and k2 == 0 for _, k1, k2 in by_type["Plane"])
    assert all(abs(k1) < 1e-6 and abs(k2 - 0.5) < 1e-4 for _, k1, k2 in by_type["Cylinder"]), "fillet r2 -> +0.5"
    covered = {vertex for face in rows for vertex, _, _ in face}
    assert covered == set(range(len(result["vertices"])))
    plain = call({"action": "PREVIEW", "brep": filleted["brep"]})
    assert "surface_curvatures" not in plain and plain["vertices"] == result["vertices"]
    sphere = engine.preview(engine.read_shape(call({"action": "PRIMITIVE", "primitive": "SPHERE", "dimensions": [10],
                                                  "start_mm": 0.0})["brep"]), 0.05, 0.25, curvature=True)
    values = [k for face in sphere["surface_curvatures"] for _, *pair in face for k in pair]
    assert all(abs(k - 0.1) < 1e-4 for k in values), "sphere r10 -> +0.1 everywhere, poles included"
    return f"{len(covered)} vertices"


@case("Diagnostics zebra mesh is denser and flagged")
def diagnostics_zebra_mesh():
    filleted = call({"action": "FILLET", "brep": box()["brep"], "edge": 1, "distance": 2.0})
    plain = call({"action": "PREVIEW", "brep": filleted["brep"]})
    dense = call({"action": "PREVIEW", "brep": filleted["brep"], "analysis_mesh": True})
    assert dense.get("analysis_mesh") and "analysis_mesh" not in plain
    assert len(dense["triangles"]) > 2 * len(plain["triangles"])
    return f"{len(plain['triangles'])} -> {len(dense['triangles'])} triangles"


def flat_sheet(point, normal, half_u, half_v):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.gp import gp_Dir, gp_Pln, gp_Pnt

    face = BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(*point), gp_Dir(*normal)), -half_u, half_u, -half_v, half_v).Face()
    return {"brep": engine.pack_shape(face), "matrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]}


@case("Bridge Surface: crossing sheets trimmed and joined, ends on a short wall, no trim, tube, errors")
def bridge_surface():
    floor, wall = flat_sheet((0, 0, 0), (0, 0, 1), 3000, 3000), flat_sheet((0, 0, 0), (0, 1, 0), 3000, 3000)
    guess = call({"action": "BRIDGE_SURFACE_GUESS", "surfaces": [floor, wall], "toward": [1, -1, 1]})
    assert guess["senses"] == [True, False] and 500 < guess["width"] < 3000, guess
    step = {"action": "BRIDGE_SURFACE", "surfaces": [floor, wall], "senses": [True, False], "width": 1000}
    joined = call(step)
    points = joined["vertices"]
    leg = 1000 / math.sqrt(2)
    assert not joined["solid"] and _loop_faces(joined["brep"]) == 3
    assert max(y for _, y, _ in points) < 1e-3 and min(z for _, _, z in points) > -1e-3, "the far sides are cut off"
    assert not any(y > -leg + 1 and z < 1e-3 for _, y, z in points), "the floor starts at the rail"
    assert _loop_faces(call({**step, "trim": False})["brep"]) == 1
    assert _loop_faces(call({**step, "shape": "CHAMFER"})["brep"]) == 3
    short = flat_sheet((0, 0, 0), (0, 1, 0), 1000, 1000)
    for ends in ("BOTH", "SHORT", "LONG", "NONE"):
        ended = call({**step, "surfaces": [floor, short], "ends": ends})
        assert _loop_faces(ended["brep"]) == 3, ends
        # Only Short leaves the floor behind the bridge, beyond the ends of the short wall.
        behind = max(y for _, y, z in ended["vertices"] if abs(z) < 1e-3)
        assert (behind > 100) == (ends == "SHORT"), (ends, behind)
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    tube = next(iter(engine.shape_faces(BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(0, 0, -900), gp_Dir(0, 0, 1)), 800, 1800).Shape())))
    ring = call({**step, "surfaces": [floor, {**floor, "brep": engine.pack_shape(tube)}], "senses": [True, True],
                 "width": 500})
    assert _loop_faces(ring["brep"]) == 3
    for bad in ({"width": 9000}, {"surfaces": [floor, flat_sheet((0, 0, 50), (0, 0, 1), 3000, 3000)]}):
        try:
            call({**step, **bad})
        except ValueError:
            continue
        raise AssertionError(f"no error for {list(bad)}")
    return summary(joined)


@case("MIRROR MERGE of a boss with a stepped bore cut along its axis: whole rounds, no lines, no inner faces")
def _():
    def cylinder(radius, height):
        return call({"action": "PRIMITIVE", "primitive": "CYLINDER", "dimensions": [radius, height]})["brep"]

    def at(x, y, z):
        return [[1, 0, 0, x], [0, 1, 0, y], [0, 0, 1, z]]

    # A 120 x 70 x 12 plate, a boss on it and a bore with a wider step, all round one axis; the cut runs along it.
    body, matrix = box(120, 70, 12)["brep"], at(-60, -35, 0)
    for kind, radius, height, z in (("FUSE", 25, 45, 0), ("CUT", 15, 60, -5), ("CUT", 20, 20, 35)):
        body = call({"action": "BOOLEAN", "kind": kind, "operands": [
            {"brep": body, "matrix": matrix}, {"brep": cylinder(radius, height), "matrix": at(0, 0, z)}]})["brep"]
        matrix = IDENTITY
    volume = solid_volume(body)
    halves = engine.split_body({"brep": body, "mode": "SPLIT", "tool": {"kind": "PLANE", "plane": [[0, 0, 0], [1, 0, 0]]}})
    assert len(halves) == 2
    for half in halves:
        source = {"brep": engine.pack_shape(half), "matrix": IDENTITY}
        request = {"action": "MIRROR", "source": source, "plane": "YZ", "origin": [0, 0, 0], "mode": "MERGE"}
        merged = call({**request, "rounds": True})
        shape = engine.read_shape(merged["brep"])
        faces = len(list(engine.shape_faces(shape)))
        # 6 of the plate, the boss's side and top, two bores and the step between them.
        assert merged["solid"] and engine.is_sound(shape) and faces == 11, faces
        assert abs(solid_volume(merged["brep"]) - volume) < 1e-3
        assert call(request)["solid"]   # a step saved before whole rounds
    # A ball cut through its poles: Open CASCADE alone never came back from joining it.
    ball = call({"action": "PRIMITIVE", "primitive": "SPHERE", "dimensions": [20]})["brep"]
    for half in engine.split_body({"brep": ball, "mode": "SPLIT", "tool": {"kind": "PLANE", "plane": [[0, 0, 20], [1, 0, 0]]}}):
        merged = call({"action": "MIRROR", "source": {"brep": engine.pack_shape(half), "matrix": IDENTITY},
                       "plane": "YZ", "origin": [0, 0, 0], "mode": "MERGE", "rounds": True})
        assert len(list(engine.shape_faces(engine.read_shape(merged["brep"])))) == 1
        assert abs(solid_volume(merged["brep"]) / solid_volume(ball) - 1) < 1e-6
    return f"{faces} faces"


@case("MIRROR MERGE of a half bracket with slots, holes, a rib and stray 1e-6 mm edges, also about a slanted plane")
def _():
    brep = (ROOT / "tests" / "data" / "mirror_slots.brep64").read_text()   # the half on +X, cut at x = 0
    half = solid_volume(brep)
    turn = math.radians(33)
    cos, sin = math.cos(turn), math.sin(turn)
    counts = []
    for matrix, plane in ((IDENTITY, {"plane": "YZ"}),
                          ([[cos, -sin, 0, 0], [sin, cos, 0, 0], [0, 0, 1, 0]], {"plane": "CUSTOM", "normal": [cos, sin, 0]})):
        merged = call({"action": "MIRROR", "source": {"brep": brep, "matrix": matrix}, "origin": [0, 0, 0],
                       "mode": "MERGE", "rounds": True, **plane})
        shape = engine.read_shape(merged["brep"])
        assert merged["solid"] and "warning" not in merged and engine.is_sound(shape)
        assert abs(solid_volume(merged["brep"]) / half - 2) < 1e-6
        assert not engine.round_groups(shape)   # no line left across a round
        counts.append(len(list(engine.shape_faces(shape))))
    assert counts == [47, 47], counts
    return f"{counts[0]} faces"


@case("BOOLEAN on an open half: Union, Cut and Intersection keep it open, MIRROR MERGE closes it")
def open_half_boolean():
    k = 100
    source = box(40 * k, 40 * k, 20 * k)["brep"]
    # The half's opening is the box side at x = 0.
    side = next(number for number, face in enumerate(engine.unique_shapes(
        engine.read_shape(source), engine.TopAbs_FACE_kind()), 1)
        if abs(engine.outward_plane(engine.shape_cast("Face")(face))[1].X() + 1) < 1e-9)
    half = call({"action": "REMOVE_FACE", "brep": source, "face": side})
    assert not half["solid"]
    low = min(x for x, _, _ in half["vertices"])

    def at(x, y, z):
        return [[1, 0, 0, x], [0, 1, 0, y], [0, 0, 1, z]]

    middle = [sum(point[axis] for point in half["vertices"]) / len(half["vertices"]) for axis in range(3)]
    cylinder = call({"action": "PRIMITIVE", "primitive": "CYLINDER", "dimensions": [5 * k, 60 * k]})["brep"]
    for x, crossing in ((low + 20 * k, False), (low, True)):
        for kind in ("FUSE", "CUT", "COMMON"):
            result = call({"action": "BOOLEAN", "kind": kind, "operands": [
                {"brep": half["brep"], "matrix": at(0, 0, 0)},
                {"brep": cylinder, "matrix": at(x, middle[1], middle[2] - 30 * k)}]})
            assert result["solid"] == (kind == "COMMON" and not crossing), (kind, crossing)
            merged = call({"action": "MIRROR", "source": {"brep": result["brep"], "matrix": at(0, 0, 0)},
                           "plane": "YZ", "origin": [low, 0, 0], "mode": "MERGE"})
            assert merged["solid"], (kind, crossing)
    return summary(merged)


@case("BOOLEAN with several bodies at once: Union, Cut and Intersection of a hub with four blades")
def several_body_boolean():
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Plane

    k = 100

    def at(x, y, z, turn=0):
        cos, sin = ((1, 0), (0, 1), (-1, 0), (0, -1))[turn]
        return [[cos, -sin, 0, x], [sin, cos, 0, y], [0, 0, 1, z]]

    def volume(result):
        return engine.solid_volume(engine.read_shape(result["brep"]))

    # The tops of the blades lie in the plane of the hub's top, and their inner ends reach into the hub.
    hub = call({"action": "PRIMITIVE", "primitive": "CYLINDER", "dimensions": [10 * k, 10 * k]})["brep"]
    blade = call({"action": "PRIMITIVE", "primitive": "BOX", "dimensions": [30 * k, 6 * k, 4 * k],
                  "centered": True})["brep"]
    places = [at(22 * k * x, 22 * k * y, 8 * k, turn) for turn, (x, y) in enumerate(((1, 0), (0, 1), (-1, 0), (0, -1)))]
    blades = [{"brep": blade, "matrix": place} for place in places]
    base = {"brep": hub, "matrix": at(0, 0, 0)}
    bodies, solids = {}, {}
    for kind in ("FUSE", "CUT", "COMMON"):
        result = call({"action": "BOOLEAN", "kind": kind, "check_cut_overlap": True, "operands": [base, *blades]})
        bodies[kind] = volume(result)
        solids[kind] = len(engine.unique_shapes(engine.read_shape(result["brep"]), engine.TopAbs_SOLID_kind()))
    whole, tools = math.pi * (10 * k) ** 2 * 10 * k, 4 * 30 * 6 * 4 * k ** 3
    assert solids == {"FUSE": 1, "CUT": 1, "COMMON": 4}, solids
    assert math.isclose(bodies["CUT"] + bodies["COMMON"], whole, rel_tol=1e-4), bodies
    assert math.isclose(bodies["FUSE"], whole + tools - bodies["COMMON"], rel_tol=1e-4), bodies
    # The flush tops become one face, also when the bodies stand a float32 step off flush.
    for gap in (0, 3e-5):
        shifted = [{**item, "matrix": [*item["matrix"][:2], [0, 0, 1, 8 * k + gap * (number % 2)]]}
                   for number, item in enumerate(blades)]
        result = call({"action": "BOOLEAN", "kind": "FUSE", "operands": [base, *shifted]})
        tops = 0
        for face in engine.shape_faces(engine.read_shape(result["brep"])):
            if BRepAdaptor_Surface(face).GetType() == GeomAbs_Plane:
                point, normal = engine.outward_plane(face)
                tops += normal.Z() > 0.99 and abs(point.Z() - 10 * k) < 0.01
        assert tops == 1, (gap, tops)
    # Blades that also overlap each other, as separate bodies: the common part comes out in one piece.
    crossing = [{"brep": blade, "matrix": at(0, 0, 8 * k, turn)} for turn in (0, 1)]
    result = call({"action": "BOOLEAN", "kind": "COMMON", "operands": [base, *crossing]})
    assert len(engine.unique_shapes(engine.read_shape(result["brep"]), engine.TopAbs_SOLID_kind())) == 1
    return summary(result)


@case("BOOLEAN of two rod ends crossed at 90 degrees: the flat end of each only touches the round of the other")
def crossed_rod_ends():
    operands = json.loads((ROOT / "tests" / "data" / "crossed_rod_ends.json").read_text())
    whole = solid_volume(operands[0]["brep"])
    for order in (operands, operands[::-1]):
        volumes, solids = {}, {}
        for kind in ("COMMON", "FUSE", "CUT"):
            result = call({"action": "BOOLEAN", "kind": kind, "check_cut_overlap": True, "operands": order})
            shape = engine.read_shape(result["brep"])
            volumes[kind] = engine.solid_volume(shape)
            solids[kind] = len(engine.unique_shapes(shape, engine.TopAbs_SOLID_kind()))
        assert solids == {"COMMON": 1, "FUSE": 1, "CUT": 2}, solids
        assert math.isclose(volumes["COMMON"] / whole, 0.3309, abs_tol=1e-3), volumes
        assert math.isclose(volumes["CUT"] + volumes["COMMON"], whole, rel_tol=1e-4), volumes
        assert math.isclose(volumes["FUSE"], 2 * whole - volumes["COMMON"], rel_tol=1e-4), volumes
    apart = [operands[0], {**operands[1], "matrix": [[*row[:3], row[3] + 1e5] for row in operands[1]["matrix"]]}]
    try:
        call({"action": "BOOLEAN", "kind": "COMMON", "operands": apart})
    except ValueError as error:
        assert "do not overlap" in str(error), error
    else:
        raise AssertionError("bodies apart")
    return f"common part {volumes['COMMON'] / whole:.4f} of a body"


@case("FILLET and CHAMFER on a Union of a ring and three round-ended blades: all edges, a tangent chain, part of a corner")
def _():
    from OCP.TopAbs import TopAbs_SOLID

    # Float32 placement left the blades' round ends 0.0002 mm past their flat sides: no radius built, 1 mm included.
    brep = (ROOT / "tests" / "data" / "union_blades.brep64").read_text()
    whole = solid_volume(brep)
    chain, everything = [20, 17, 1], list(range(1, 40))
    for action, edges, size, faces in (
            ("FILLET", chain, 1, 18), ("FILLET", chain, 706, 18), ("FILLET", everything, 100, 59),
            ("FILLET", everything, 1300, 59), ("CHAMFER", everything, 300, 59),
            # ring edge and the concave edges at its ends, the blades' edges left sharp: teeth and wrong volumes
            ("CHAMFER", [19, 21, 22], 267, 18), ("CHAMFER", [21, 36], 50, 19), ("FILLET", [23, 33], 50, 19)):
        result = call({"action": action, "brep": brep, "edge": edges[0], "edges": edges, "distance": size})
        shape = engine.read_shape(result["brep"])
        label = action, edges[:3], size
        assert engine.is_valid(shape) and len(engine.unique_shapes(shape, TopAbs_SOLID)) == 1, label
        assert len(list(engine.shape_faces(shape))) == faces, (label, len(list(engine.shape_faces(shape))))
        assert solid_volume(result["brep"]) < whole, label
    clamped = call({"action": "FILLET", "brep": brep, "edge": 20, "edges": chain, "distance": 1600, "clamp_size": True})
    assert 1490 <= clamped["applied_distance"] <= 1500.01, clamped["applied_distance"]
    return summary(clamped)


@case("Overdrive FILLET on three edges at a corner, rounds overlapping on the narrow side: one closed body with a ball")
def _():
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Sphere
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_SOLID

    def picked(brep, wanted):
        found = []
        for number, item in enumerate(engine.unique_shapes(engine.read_shape(brep), TopAbs_EDGE), 1):
            curve = BRepAdaptor_Curve(engine.shape_cast("Edge")(item))
            middle = curve.Value((curve.FirstParameter() + curve.LastParameter()) / 2)
            if wanted(middle.X(), middle.Y(), middle.Z()):
                found.append(number)
        return found

    block = box(4000, 4600, 7000)["brep"]
    side = picked(block, lambda x, y, z: x < 1 and z > 6999)
    block = call({"action": "FILLET", "brep": block, "edge": side[0], "distance": 2500})["brep"]
    edges = picked(block, lambda x, y, z: (x > 3999) + (y < 1) + (z > 6999) >= 2)
    assert len(edges) == 3, edges
    result = call({"action": "FILLET", "brep": block, "edge": edges[0], "edges": edges, "distance": 2158,
                   "overdrive": True})
    shape = engine.read_shape(result["brep"])
    assert engine.is_valid(shape) and len(engine.unique_shapes(shape, TopAbs_SOLID)) == 1
    assert any(BRepAdaptor_Surface(face).GetType() == GeomAbs_Sphere for face in engine.shape_faces(shape))
    sides = {}
    for a, b, c in result["triangles"]:
        for pair in ((a, b), (b, c), (c, a)):
            sides[frozenset(pair)] = sides.get(frozenset(pair), 0) + 1
    assert set(sides.values()) == {2}, "the mesh has a hole"
    return summary(result)


@case("Overdrive FILLET and CHAMFER round the whole outline of a flat face, wider than its rounded corners and half the face")
def _():
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.TopAbs import TopAbs_EDGE

    def picked(brep, wanted):
        found = []
        for number, item in enumerate(engine.unique_shapes(engine.read_shape(brep), TopAbs_EDGE), 1):
            curve = BRepAdaptor_Curve(engine.shape_cast("Edge")(item))
            middle = curve.Value((curve.FirstParameter() + curve.LastParameter()) / 2)
            if wanted(middle.X(), middle.Y(), middle.Z()):
                found.append(number)
        return found

    width, height, corner = 148, 600, 45
    block = box(width, 150, height)["brep"]
    x0, x1 = min(v[0] for v in box(width, 150, height)["vertices"]), max(v[0] for v in box(width, 150, height)["vertices"])
    z0, z1 = (pick(v[2] for v in box(width, 150, height)["vertices"]) for pick in (min, max))
    y0 = min(v[1] for v in box(width, 150, height)["vertices"])
    along = picked(block, lambda x, y, z: min(x - x0, x1 - x) < 1e-6 and min(z - z0, z1 - z) < 1e-6)
    assert len(along) == 4, along
    block = call({"action": "FILLET", "brep": block, "edge": along[0], "edges": along, "distance": corner})["brep"]
    outline = picked(block, lambda x, y, z: y - y0 < 1e-6)
    assert len(outline) == 8, outline
    whole = solid_volume(block)

    def removed(size, drop):
        """The blend goes down by `drop` of the distance to the outline: integrated over the face."""
        step, total = 0.5, 0.0
        for i in range(int(width / step)):
            for k in range(int(height / step)):
                x, z = (i + 0.5) * step, (k + 0.5) * step
                x, z = min(x, width - x), min(z, height - z)
                depth = min(x, z)
                if x < corner and z < corner:
                    depth = corner - math.hypot(corner - x, corner - z)
                if 0 < depth < size:
                    total += drop(depth, size) * step * step
        return total

    result = None
    for action, size, drop in (("FILLET", 75.0, lambda d, r: r - math.sqrt(r * r - (r - d) ** 2)),
                               ("FILLET", 100.0, lambda d, r: r - math.sqrt(r * r - (r - d) ** 2)),
                               ("CHAMFER", 75.0, lambda d, r: r - d)):
        expected = removed(size, drop)
        for edges in (outline, outline[:1]):
            result = call({"action": action, "brep": block, "edge": edges[0], "edges": edges, "distance": size,
                           "overdrive": True})
            assert engine.is_valid(engine.read_shape(result["brep"])), (action, size)
            taken = whole - solid_volume(result["brep"])
            # A fillet closes the corners with smooth patches, which take a little more than the ball's own round.
            assert -2e-3 * expected < taken - expected < (0.04 if action == "FILLET" else 2e-3) * expected, (
                action, size, len(edges), taken, expected)
    for size in (24.0, 60.0):
        plain, over = (solid_volume(call({"action": "FILLET", "brep": block, "edge": outline[0], "edges": outline,
                                          "distance": size, "overdrive": flag})["brep"]) for flag in (False, True))
        assert abs(plain - over) < 1e-6 * whole, (size, plain, over)
    return summary(result)


@case("FILLET and CHAMFER on edges of several bodies: one size, Clamp Size on all, the failing body is named")
def group_blend():
    def cylinder(radius):
        return call({"action": "PRIMITIVE", "primitive": "CYLINDER", "dimensions": [radius, 60], "start_mm": 0.0,
                     "centered": False})

    bodies = [cylinder(radius) for radius in (10, 6, 10)]
    rims = [body["fillet_edges"] for body in bodies]

    def group(action, size, **extra):
        requests = [{"action": action, "brep": body["brep"], "edge": edges[0], "edges": edges, "distance": size}
                    for body, edges in zip(bodies, rims)]
        return call({**requests[0], **extra, "peers": requests[1:], "peer_names": ["A", "B", "C"]})

    for action in ("FILLET", "CHAMFER"):
        result = group(action, 2.0)
        made = [result, *result["peers"]]
        assert "group_error" not in result and len(made) == 3
        for item, body, edges in zip(made, bodies, rims):
            alone = call({"action": action, "brep": body["brep"], "edge": edges[0], "edges": edges, "distance": 2.0})
            assert item["brep"] == alone["brep"], action

    result = group("FILLET", 8.0)   # B is 6 mm in radius
    assert result["group_error"].startswith("B: "), result["group_error"]
    assert "error" in result["peers"][0] and result["peers"][1]["brep"] == result["brep"]

    bodies.insert(0, bodies.pop(1))   # the leading body fails: it is shown as it is, the others with the blend
    rims.insert(0, rims.pop(1))
    result = group("FILLET", 8.0)
    assert result["group_error"].startswith("A: ") and result["brep"] == bodies[0]["brep"] and result["triangles"]
    assert all("error" not in item for item in result["peers"])

    result = group("FILLET", 8.0, clamp_size=True)
    sizes = {item["applied_distance"] for item in (result, *result["peers"])}
    assert "group_error" not in result and result["clamped"] and len(sizes) == 1 and 4 < sizes.pop() < 6.001, sizes

    try:
        group("FILLET", 40.0)
    except ValueError as error:
        assert "A" not in str(error).split(":")[0], error   # the size fits none of them: no list of names
    else:
        raise AssertionError("40 mm fits a 10 mm cylinder")
    return summary(result)



@case("FILLET on the rims of cutouts in a round face: the rounds cross in every corner, no patches, scaled cutter too")
def _():
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    radius = 3000.0
    block = BRepPrimAPI_MakeBox(gp_Pnt(-2900, -900, -1500), gp_Pnt(2900, 900, 1600)).Shape()
    round_tool = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, -2000, radius), gp_Dir(0, 1, 0)), radius, 4000).Shape()
    block = BRepAlgoAPI_Cut(block, round_tool).Shape()

    def on_rim(edge):
        curve = BRepAdaptor_Curve(engine.shape_cast("Edge")(edge))
        first, last = curve.FirstParameter(), curve.LastParameter()
        points = [curve.Value(first + (last - first) * step / 8) for step in range(9)]
        return all(abs(math.hypot(point.X(), point.Z() - radius) - radius) < 0.5 and abs(point.X()) < 2600
                   and abs(point.Y()) < 800 for point in points)

    for scale in (1.0, 2.0):
        for angle in (-28, -14, 0, 14, 28):
            shift = radius * math.sin(math.radians(angle)), radius - radius * math.cos(math.radians(angle))
            cutter = engine.transform_shape(
                BRepPrimAPI_MakeBox(gp_Pnt(-200 / scale, -200, -500), gp_Pnt(200 / scale, 200, 900)).Shape(),
                [[scale, 0, 0, shift[0]], [0, 1, 0, 0], [0, 0, 1, shift[1]]])
            body = BRepAlgoAPI_Cut(block, cutter).Shape()
            rim = [number for number, edge in enumerate(engine.unique_shapes(body, TopAbs_EDGE), 1) if on_rim(edge)]
            result = call({"action": "FILLET", "brep": engine.pack_shape(body), "edge": rim[0], "edges": rim,
                           "distance": 114.0})
            added = len(engine.unique_shapes(engine.read_shape(result["brep"]), TopAbs_FACE)) - len(
                engine.unique_shapes(body, TopAbs_FACE))
            assert len(rim) == 4 and added == 4, (scale, angle, len(rim), added)
    return "10 cutouts"


@case("FILLET round a hub and its ribs builds at every size: no edge wound round a cylinder seam, no hang")
def _():
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE

    # Sizes between ones that build: 1.61 mm never came back from meshing, the others gave an invalid body.
    brep = (ROOT / "tests" / "data" / "fillet_seam.brep64").read_text()
    edges = [10, 15, 20, 25, 34, 37, 41, 42, 49, 53, 56, 61, 65, 66, 73, 74]
    volumes, sharp = [], len(list(engine.shape_faces(engine.read_shape(brep))))
    for size in (0.62, 0.63, 1.6, 1.61, 1.62, 1.81, 1.86, 1.88, 1.89, 1.9, 1.91, 1.95, 1.99):
        result = call({"action": "FILLET", "brep": brep, "edge": edges[0], "edges": edges, "distance": size})
        shape = engine.read_shape(result["brep"])
        assert engine.is_valid(shape) and BRep_Tool.MaxTolerance_s(shape, TopAbs_EDGE) < 0.01, size
        assert len(list(engine.shape_faces(shape))) == sharp + len(edges), (size, len(list(engine.shape_faces(shape))))
        volumes.append(solid_volume(result["brep"]))
    assert volumes == sorted(volumes) and volumes[0] > solid_volume(brep), volumes   # concave edges: material is added


@case("REMAP_WITHOUT_STEP finds faces and edges again when a Fillet before them is gone")
def _():
    from OCP.TopAbs import TopAbs_EDGE

    brep = (ROOT / "tests" / "data" / "fillet_seam.brep64").read_text()
    edges = [10, 15, 20, 25, 34, 37, 41, 42, 49, 53, 56, 61, 65, 66, 73, 74]
    result = call({"action": "FILLET", "brep": brep, "edge": edges[0], "edges": edges, "distance": 2.0})
    shape, sharp = engine.read_shape(result["brep"]), engine.read_shape(brep)
    faces, rounds = list(engine.shape_faces(shape)), set(result["fillet_faces"])
    found = call({"action": "REMAP_WITHOUT_STEP", "old": result["brep"], "new": brep,
                  "faces": list(range(1, len(faces) + 1)),
                  "edges": list(range(1, len(engine.unique_shapes(shape, TopAbs_EDGE)) + 1))})
    kept = {int(number): places for number, places in found["faces"].items() if int(number) not in rounds}
    assert not any(found["faces"][str(number)] for number in rounds)
    assert sorted(places[0] for places in kept.values()) == list(range(1, len(list(engine.shape_faces(sharp))) + 1))
    assert all(len(places) == 1 for places in kept.values())
    # An edge no round touched is the same curve on the sharp body; an edge of a round is gone.
    before, after = (engine.unique_shapes(item, TopAbs_EDGE) for item in (shape, sharp))
    same = gone = 0
    for number, places in found["edges"].items():
        samples = engine.edge_samples(engine.shape_cast("Edge")(before[int(number) - 1]))
        equal = [index for index, edge in enumerate(after, 1)
                 if engine.equal_samples(samples, engine.edge_samples(engine.shape_cast("Edge")(edge)))]
        assert not equal or places == equal, (number, places, equal)
        same, gone = same + bool(equal), gone + (not places)
    assert same > 40 and gone >= len(edges), (same, gone)
    return f"{len(kept)} faces, {same} edges kept, {gone} gone"


@case("CURVE_CUT and SPLIT_BODY through the middle of a plate with a boss, ribs and holes a float32 step off the line")
def _():
    # In the first plate the edges' slack shows in the volume; from the second an exact split loses a half.
    counts = []
    for name in ("split_plate_volume", "split_plate_piece"):
        brep = (ROOT / "tests" / "data" / f"{name}.brep64").read_text()
        cutter = json.loads((ROOT / "tests" / "data" / f"{name}.json").read_text())   # the line, as Blender sends it
        volume = solid_volume(brep)
        for mode, wanted in (("SPLIT", 2), ("CUT", 1)):
            pieces = call({"action": "CURVE_CUT", "mode": mode, "brep": brep,
                           "cutter": cutter})["pieces"]
            shapes = [engine.read_shape(piece["brep"]) for piece in pieces]
            assert len(shapes) == wanted and all(map(engine.is_sound, shapes)), (name, mode, len(shapes))
            assert abs(sum(map(engine.solid_volume, shapes)) / volume - 1) < 1e-6
            if mode == "SPLIT":   # both halves, not a half and a sliver
                assert min(map(engine.solid_volume, shapes)) > 0.45 * volume
                counts.append([len(list(engine.shape_faces(shape))) for shape in shapes])
        pieces = call({"action": "SPLIT_BODY", "mode": "SPLIT", "brep": brep,
                       "tool": {"kind": "PLANE", "plane": [[0, 0, 0], [1, 0, 0]]}})["pieces"]
        assert len(pieces) == 2, (name, "plane", len(pieces))
    return f"faces {counts}"


@case("Loft along a center line: star to tilted ellipse, an elbow, a round contour of uneven speed, at large size")
def _():
    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.gp import gp_Pnt

    k = 20
    identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
    c, s = math.cos(0.45), math.sin(0.45)

    def curve(segments, closed=False, matrix=identity):
        return {"profile": {"kind": "BEZIER", "closed": closed,
                            "segments": [[[v * k for v in p] for p in segment] for segment in segments]}, "matrix": matrix}

    def circle(radius, matrix):
        return {"profile": {"kind": "CIRCLE", "closed": True, "radius": radius * k},
                "matrix": [[*row[:3], row[3] * k] for row in matrix]}

    star = []
    for index in range(5):
        a, b = (2 * math.pi * (index + end) / 5 for end in (0, 1))
        first, last = ([50 * math.cos(t), 50 * math.sin(t), 0] for t in (a, b))
        dent = [15 * math.cos((a + b) / 2), 15 * math.sin((a + b) / 2), 0]
        star.append([first, dent, dent, last])
    line = curve([[[0, 0, 0], [0, 0, 60], [-10, 0, 110], [-60, 0, 170]]])
    ellipse = circle(1, [[60 * c, 0, -s, -60], [0, 45, 0, 0], [60 * s, 0, c, 170]])
    result = call({"action": "LOFT", "sections": [ellipse, curve(star, True)], "center_line": line})
    shape = engine.read_shape(result["brep"])
    assert len(list(engine.shape_faces(shape))) == 5 and engine.is_valid(shape)

    def off(point):
        return BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(gp_Pnt(*(v * k for v in point))).Vertex(), shape).Value()

    assert max(off(segment[0]) for segment in star) < 1e-3   # the corners of the star
    assert max(off((-60 + 60 * c * math.cos(t), 45 * math.sin(t), 170 + 60 * s * math.cos(t)))
               for t in (0.1, 1, 2, 3, 4, 5, 6)) < 1e-3

    # Round an elbow the tube keeps its thickness.
    bend = 100 * 0.5522847
    elbow = curve([[[0, 0, 0], [0, 0, bend], [100 - bend, 0, 100], [100, 0, 100]]])
    turned = [[0, 0, 1, 100], [0, 1, 0, 0], [-1, 0, 0, 100]]
    flat = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
    result = call({"action": "LOFT", "sections": [circle(30, flat), circle(30, turned)], "center_line": elbow})
    shape = engine.read_shape(result["brep"])
    middle = 100 - 100 * math.sqrt(0.5), 0, 100 * math.sqrt(0.5)
    assert abs(off(middle) - 30 * k) < 0.02 * k, off(middle)
    try:
        call({"action": "LOFT", "sections": [circle(130, flat), circle(130, turned)], "center_line": elbow})
    except ValueError as error:
        assert "bends more tightly" in str(error)
    else:
        raise AssertionError("a Loft folded over itself was accepted")

    # A smooth contour that passes its start at two speeds must not leave a crease along the Loft.
    loop = curve([[[40, 0, 0], [40, 20, 0], [10, 40, 0], [-10, 40, 0]], [[-10, 40, 0], [-50, 40, 0], [-40, -30, 0], [0, -30, 0]],
                  [[0, -30, 0], [30, -30, 0], [40, -40, 0], [40, 0, 0]]], True)
    result = call({"action": "LOFT", "sections": [loop, ellipse], "center_line": line})
    faces = list(engine.shape_faces(engine.read_shape(result["brep"])))
    crease = engine.sibling("loft_center").crease(BRep_Tool.Surface_s(faces[0]))
    assert len(faces) == 1 and crease < 1e-4, (len(faces), crease)
    return "5 faces, elbow and seam checked"


@case("MEASURE reads sizes, distances and angles of a turned metre-sized body and of two shafts")
def _():
    turn = math.radians(30)
    turned = [[math.cos(turn), -math.sin(turn), 0, 100], [math.sin(turn), math.cos(turn), 0, 0], [0, 0, 1, 0]]
    block, shaft = box(3000, 2000, 500), call({"action": "PRIMITIVE", "primitive": "CYLINDER", "dimensions": [10, 40]})

    def measured(*items):
        found = call({"action": "MEASURE", "items": [
            {"brep": body["brep"], "matrix": matrix, "kind": kind, "index": index} for body, matrix, kind, index in items]})
        return {label: value for label, value, _ in found["rows"]}

    sizes = measured((block, turned, "BODY", 0))
    for label, value in (("Size X", 3000), ("Size Y", 2000), ("Size Z", 500), ("Volume", 3e9), ("Surface Area", 17e6)):
        assert math.isclose(sizes[label], value, rel_tol=1e-9), sizes
    opposite = [measured((block, turned, "FACE", 1), (block, turned, "FACE", index)) for index in range(2, 7)]
    assert sorted(round(rows["Distance"], 6) for rows in opposite) == [0, 0, 0, 0, 3000], opposite
    assert sorted(round(rows["Angle"], 6) for rows in opposite) == [0, 90, 90, 90, 90], opposite
    straight = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
    away = [[1, 0, 0, 60], [0, 1, 0, 80], [0, 0, 1, 5]]
    wall = next(index for index in (1, 2, 3) if "Radius" in measured((shaft, straight, "FACE", index)))
    apart = measured((shaft, straight, "FACE", wall), (shaft, away, "FACE", wall))
    assert math.isclose(apart["Center Distance"], 100) and math.isclose(apart["Distance"], 80, rel_tol=1e-7), apart
    return "sizes, faces and shafts checked"


print("\n===== ENGINE RESULTS")
for row in results:
    print(*row, sep=" | ")
sys.exit(any(row[0] == "FAIL" for row in results))
