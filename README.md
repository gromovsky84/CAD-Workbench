# CAD Workbench for Blender

A hybrid CAD add-on for Blender built on **Open CASCADE (OCCT)**: direct modeling (drag edges and faces, fillets, push/pull) combined with a parametric **History** you can edit at any time. Exact B-rep geometry, STEP import/export, live previews. UX inspired by Plasticity.

> 🇷🇺 Гибридный CAD-аддон для Blender на ядре Open CASCADE: прямое моделирование и параметрическая история. Руководство на русском: [docs/USER_GUIDE.ru.md](docs/USER_GUIDE.ru.md).

## Features

- **Primitives:** box, cylinder, sphere drawn with the mouse, with vertex/edge/face snapping.
- **Sketches & curves:** line, rectangle, circle, arc, spline, polyline, spiral, trim, offset (also along a body), bridge curves (G0/G1/G2), regions, extrude. Typed input while drawing (length, angle, radius, expressions) with direction hints. Rebuild Curve to editable splines, Edges to Curves, Center Origin.
- **Direct editing:** fillet (round, conic, G2, chordal, variable, Overdrive), chamfer, push face, change diameter, Move Edges / Vertices, Shell, remove face (several at once), control-point surface editing with refit.
- **Splitting:** Loop Split (Ctrl+R), Split Face (Surface / View / Section modes), cut by curve, Cut / Split Body by curve, plane, surface or body.
- **Surfaces:** loft (with guides, and G1/G2 from body edges), revolve, patch (G0/G1/G2, guides, quad sided), sew, thicken, pipe.
- **Subdivision to CAD:** an exact body from a mesh with a Subdivision Surface modifier, linked to it for live editing.
- **Bodies:** union / cut / intersection, Live Mirror (the copy follows the original), align, Extrude Region (separate / normals / direction, taper, inset), arrays (along curve, on surface, radial, rectangular).
- **Exact transforms:** move and rotate by numbers (Transform CAD), also for curve points.
- **Measure:** exact sizes, distances, angles, areas and volumes.
- **Diagnostics:** zebra stripes, curvature maps (mean, Gaussian, min, max) and draft analysis on the exact surfaces.
- **History:** edit any step and dependent steps rebuild; freeze, delete or accept history.
- **Exchange:** STEP import/export, mesh copies for rendering.

## Requirements

- Windows x64
- Blender 5.3 (5.2 should work but is not tested)
- [Microsoft Visual C++ Redistributable 2015–2022 (x64)](https://aka.ms/vs/17/release/vc_redist.x64.exe)

## Installation

1. Download the ZIP from [Releases](../../releases).
2. If an older version is installed, remove it first (**Edit → Preferences → Add-ons → CAD Workbench → Uninstall**) and restart Blender.
3. **Edit → Preferences → Get Extensions → ▾ → Install from Disk**, select the ZIP (do not unpack it). Python and OCCT are bundled; no internet connection is needed.
4. Click **CAD** in the 3D Viewport header to enter the workspace.

## Documentation

- User guide: [English](docs/USER_GUIDE.md), [Russian](docs/USER_GUIDE.ru.md)
- Detailed feature notes: [src/cad_workbench/README.md](src/cad_workbench/README.md)

## Building from source

The release ZIP bundles a portable Python 3.12 runtime with OCP in `vendor/runtime` (not stored in this repository). With it in place:

```
vendor\runtime\python.exe tools\build.py
```

## License

CAD Workbench is licensed under **GPL-3.0-or-later** (see [LICENSE](LICENSE)).

The release ZIP bundles third-party components under their own licenses (texts included in `runtime/LICENSE.txt`, `runtime/licenses` and `runtime/openclare/LICENSE`). OCP with Open CASCADE is the published package, unmodified; in Python only the module search path is set; openclare is a modified build:

- [Open CASCADE Technology 8.0.1](https://github.com/Open-Cascade-SAS/OCCT): LGPL-2.1 with the OCCT exception
- [CadQuery OCP 8.0.1.1](https://github.com/CadQuery/OCP): Apache-2.0
- [CPython 3.12](https://www.python.org/): PSF License
- [openclare 1.0.0-beta.4](https://github.com/marcgardent/openclare): GPL-3.0-or-later. The quad remeshing engine behind **Quad Topology** in **Create Mesh Copy**. Built from commit [`a9bd2bc`](https://github.com/marcgardent/openclare/tree/a9bd2bc09448765c8213a9a1b85d1eeadc03e68c) with our changes: the patch, the license and build notes are in [third_party/openclare](third_party/openclare).
