# CAD Workbench 0.4.76: User Guide

🇷🇺 [Русская версия](USER_GUIDE.ru.md)

An add-on for solid and surface modeling inside Blender, built on the Open CASCADE (OCCT) kernel. Its workflow takes cues from Plasticity. All dimensions are in millimeters.

## 1. Installation

**Requirements:** Windows x64, **Blender 5.3** (other versions are not currently checked) and the **Microsoft Visual C++ Redistributable 2015–2022 (x64)**. The OCCT kernel does not start without it. Download: https://aka.ms/vs/17/release/vc_redist.x64.exe

1. **Remove the old version.** In Blender, open **Edit → Preferences → Add-ons**, find **CAD Workbench**, then choose ▾ → **Uninstall**. Restart Blender (otherwise the old version's kernel process may stay in memory).
2. Open **Edit → Preferences → Get Extensions**, then ▾ at the top right → **Install from Disk**, and select the whole ZIP (do not unpack it). Python and OCCT are bundled; no internet connection is needed.
3. To check the installation, press **Check CAD Engine** in the **CAD → Settings** tab. It should report the kernel (OCP) version.
4. Set the unit scale of your scene before you start.

## 2. Interface

- The **CAD** button in the 3D Viewport header turns on the CAD workspace (blue frame). Press it again to go back.
- **Bottom bar:** the **Primitives**, **Curves**, **Modify**, **Select**, **STEP** and **Display** menus and the **Measure** button (see section 3). Commands are grouped under headings: **Create** and **Edit** in **Curves**; three columns in **Modify** (**Edges & Faces** and **Solid**; **Surfaces** and **Curves**; **Transform**, **Boolean** and **Array**); **Selection Mode** and **Select Related** in **Select**.
- **Top left:** the selection modes **Auto** (the **`` ` ``** key, left of **1**), **Vertices (1)**, **Edges (2)**, **Surfaces (3)** and **Objects (4)**, and the **Solid / Transparent / Wireframe** views.
- **Right-click** in the viewport opens a menu of commands for the current selection.
- **Right sidebar → CAD tab:** **History** (the steps of a body), **Settings** (engine, preview quality, panel colors, grid) and **Diagnostics** (surface analysis, see section 10).
- **NumPad .** frames the selected CAD object. **Ctrl+Z** undoes.
- New bodies go to the **CAD Primitives** collection, curves and regions to **CAD Sketches** (hide it with the eye icon in the Outliner). CAD objects show no axes at their origin, so outside the CAD workspace Blender's box selection does not catch them: pick them in the **Outliner**.

In all panels, **Enter / right-click / OK** apply and **Esc** or **Cancel** cancels. Change the settings of a finished operation in **History**.

## 3. Selection

| Action | How |
|---|---|
| Add or remove an edge or face | **Shift + left-click** (edges also on other bodies) |
| Edge chain, cutout outline, surface border, a whole cut round the body (**Loop Split**) | **Alt + left-click** (add **Shift** to extend the selection) |
| Whole body | double-click in **Auto** mode |
| Several elements at once | drag a box with the left button, or press **B** |
| Similar faces or edges | **Select → Similar Faces / Parallel Faces / Same Surface Type / Similar Edges** |
| Outline of the selected faces | **Select → Face Boundary Edges** |
| The same edges on other matching cutouts | **Select → Repeat Cutout Edges** |

**Box selection** follows the current mode: vertices or sketch points, edges, faces or objects. In **Auto** it takes the edges of bodies, or whole curves if there are no bodies in the box.

- Dragged left to right (blue), the box takes only what lies wholly inside it; right to left (green), also what it touches. **Shift** adds, **Ctrl** removes.
- A body that lies wholly in the box also gives its edges, faces and vertices at the back. Otherwise hidden elements are taken only in **Transparent** and **Wireframe**.
- Faces and vertices are selected on one body at a time. Smooth joints between faces are skipped, since there is nothing to fillet there.
- While the **Fillet** or **Chamfer** panel is open, the box changes the set of edges it works on.

Clicking empty space closes the settings of a History step and discards a preview that was not applied.

### Measure

**Measure** (the button in the bottom bar, or **Shift+M**) shows exact sizes taken from the CAD geometry, not from the preview mesh. It changes nothing in the model. With ordinary Blender objects selected, **Shift+M** keeps its Blender meaning.

- Click a vertex, edge or face: the panel at the bottom left shows its coordinates, its length, its radius and diameter, or its area. A double-click (or **Objects** mode, **4**) measures a whole body: its size along its own axes, with dimension lines, its volume and its surface area.
- Click a second element for the distance between them, its **X / Y / Z** parts and the angle. For holes, shafts, arcs and balls the distance between centers or axes (**Center Distance**) comes first. Parallel faces and edges that do not face each other also show the distance square to them (**Perpendicular**).
- **Shift + click** goes on adding elements and sums up their lengths, areas and volumes. A third plain click starts again, a click on empty space clears.
- Sketch curves and points are measured the same way, also while a sketch is open. Everything is in millimeters with up to three decimals; large areas and volumes are in m², cm³ and m³.
- **Ctrl+C** copies the numbers. The **`` ` ``** and **1-4** keys change the selection mode. **Esc**, **right-click** or **Enter** ends the tool.

## 4. Primitives

- **Box:** press the left button at the first corner, drag out the base, release, set the height with the mouse, then click or press **Enter**. **Triangle** (a triangular prism) works the same way.
- **Cylinder:** drag from the center (radius), then set the height. **Sphere:** drag from the center to the radius. **Capsule:** drag the radius from the bottom point, then set the height.
- Snapping is set in the CAD sidebar under **Views**: the **Snapping** button (the whole magnet) and the **Grid**, **Vertex**, **Edge**, **Middle** and **Face** switches. A snap that is off never triggers. Clicking a face aligns the base to its normal (**Align to Surface**). **Alt** turns snapping off temporarily.
- Blender's **3D cursor** also snaps to CAD bodies and curves: use the **Cursor** tool or **Shift + right-click** in any tool. It takes vertices, edge midpoints, centers of circles and holes, edges, face centers and faces, whatever the **Snapping** button says. Hold the button to drag it; **Alt** places it freely, **Esc** puts it back. In the CAD workspace the cursor stays visible over the bodies.
- **Shift + S** opens the same menu as in Blender, but **Cursor to Selected** places the 3D cursor on the picked CAD vertices, edges and faces: a vertex, the middle of an edge, the center of a circle or a face, the axis of a hole; for several elements, the middle between them. **Cursor to Active** takes the element picked last.
- While you set the height, it snaps to vertices and edges of other bodies and to the grid, but not to the faces under the pointer.
- A panel with dimensions and position opens as soon as the primitive is drawn. Later, change them in **History**. While the panel is open, dimension lines with their values stand beside the body: drag the arrowheads at their ends to size it: the opposite side stays in place. **Shift** slows the drag, **Ctrl** toggles snapping. **OK** keeps the primitive, **Cancel** or **Esc** removes it.

## 5. Sketches and curves (Curves)

- **Edit Sketch** opens a work plane and switches selection to **Auto** (a click picks a point, a curve or a closed region; the previous mode returns after **Done Sketch**); **Top / Front / Right** (or **NumPad 7 / 1 / 3**) set the plane through the 3D cursor. **Sketch on Face** draws on the selected flat face (the sketch follows the body); with nothing selected it asks for a click on a face of a body or a polygon mesh. **Done Sketch** or a click on empty space finishes the sketch.
- Tools: **Line, Polyline, Rectangle, Circle, Arc, Spline, Tangent Arc, Spiral**. **C** closes the contour, **Enter** finishes an open curve.
- **Arc:** choose the mode in the panel. **3 Points:** the two ends, then the bend. **Center:** the center, the start (it sets the radius), then the end; the arc follows the mouse round the circle, and **F** takes the other side.
- **Tangent Arc:** two clicks. If a point is on the end of a curve or on a corner of a contour, the arc is tangent there, and at both ends when that is possible. With no curve at either point it becomes a three-point arc. **T** switches between **Arc** (3 Points) and **Tangent Arc** before the second point.
- **Tangent points:** when a line, spline or Tangent Arc comes near a circle or an arc, lilac marks show where the curve would touch it. Near a mark the pointer snaps to it (**Tangent Point**). The **Edge** snap must be on; **T** turns the marks off for a spline, **Alt** places the point freely.
- **Spline series:** **Shift+Enter** or **Shift+right-click** finishes a spline and starts the next one at once. A plain **Enter** or **right-click** at the end opens one **Spline Type** panel for the whole series; **Cancel** discards the whole series.
- A **Circle** or **Rectangle** started on a body's face gets its own sketch on that face: a circle is filled at once, can be pulled with the blue arrow and joins the body by default. In empty space the shape lies on the floor again.
- On an ordinary polygon mesh a curve also lies on the surface under the pointer, however dense the mesh is. **Box** and the other primitives stand on it the same way. **Alt** starts on the floor.
- **Spiral:** axis, **Radius**, **Turns**, **End Radius** and **Taper Turns** (taper); drag the length and radius handles in the viewport. **Edit Spiral** edits a finished one.
- **Trim (T):** click to remove pieces up to the nearest intersections. **Split Curve** divides a curve, **Spline Type** changes the type of a spline. The points of a trimmed, joined or copied curve can still be moved if it consists only of straight segments, one arc or one spline. For a contour of lines and arcs use **Rebuild Curve**.
- **Join Curves (J):** joins the selected curves with matching ends into one. A closed flat contour is filled at once and can be extruded with **E**. A contour that is not flat has no fill; cover it with **Patch (F)**.
- **Mirror (M):** mirrors the selected curves. **X**, **Y**, **Z** pick the axis; the arrow or **Offset** moves the plane, and a click on a flat face puts the plane there. The copies are ordinary curves of the same sketch. Both halves stay selected, so **J** joins them.
- **Close Curve (F):** closes an open curve. Select its two ends with **Shift**, or the whole curve. A polyline gets a straight side; a spline continues smoothly, so its shape near the ends changes a little. The ends of two different curves, of an arc or of a joined curve are connected with a separate straight line. A closed flat contour is filled at once. With no open curve selected, **F** starts **Patch**.
- **Bevel Corner (Ctrl+B):** rounds (**Fillet**) or chamfers (**Chamfer**) the selected corners of a polyline or rectangle.
- **Bridge Curve:** a smooth bridge between two curves or edges. Each end has a **G0/G1/G2** switch, **Tension**, **Position** and **Flip**; **Points** adds free points in the middle. The bridge is recomputed when its source curves change.
- **Offset Curve (O):** a parallel curve: select a curve or a filled region and drag the arrow (**Distance**; the sign picks the side). Corners: **Round** with an arc, **Linear** with the sides run straight on, **Natural** with the sides carried on with their own bend. A closed result is filled at once. On a flat face it makes an inset, and it can also run along a body's surface.
- **Exact input:** after the first point, type a number (segment length); **Tab** locks it and moves to the next field (angle, height, radius); **Enter** places the point. The length is shown along the line and the angle at an arc: from the X axis for the first segment, from the previous segment for the next ones of a polyline (180° is straight on). For splines and arcs the angle appears only after **Tab**. Expressions such as `25+5` or `100/3` work. Direction hints cover horizontal, vertical, extension, perpendicular, parallel and alignment with curve ends; **Shift** gives 15° steps, **Alt** turns the hints off. **Esc** clears the typed value first, then cancels the tool.
- **Fit Points:** a spline through the placed points with continuous curvature, so zebra stripes on a Loft run smoothly. Curves from earlier versions keep their shape as **Fit Points (G1)**, where only the tangent is shared at the points. To smooth one, open **Spline Settings** in **History** and choose **Fit Points**: the points stay, the shape between them changes slightly.
- **Rebuild Curve:** rebuilds any CAD curve as an editable spline through **Fit Points** or with **Control Points**. **Point Count** sets their number and the result is shown at once. For a chain of lines and rounds in **Control Points** mode, use at least 4 points plus 2 for each joint (line, round, line: 8 or more), so that the spline follows it without waves.
- **Edges to Curves:** copies the selected edges or face outlines of a body as independent curves (you can extrude them or use them in Loft). The body does not change.
- **Center Origin** (also in **Modify**)**:** moves the origin of the selected curves and bodies to the center of their bounds; the objects stay where they are. It works on any body, primitives and bodies with a history included: the History steps stay in place and can still be edited. Curves that bodies are built from can be centered too, and the bodies stay where they are; only the profile of a **Revolve** about the **Profile** axis and Bridge Curves are skipped. After you move a curve's points, its origin returns to the center by itself. New curves, Loft, Patch, Sew Surfaces, Bridge Surface, Boolean results, arrays, mirrors and imported STEP bodies get a centered origin from the start.
- **Editing points:** in mode **1**, drag a point or press **G** (+ **X/Y/Z**). **S** scales several points. With **Grid** on, points land on the visible grid: the sketch's own, or Blender's grid in an orthographic Top, Front or Right view. A move along an axis also ends on a grid line, even if the point was off the grid before. For an exact move, type the distance in mm after **X/Y/Z** (`0.005`) and press **Enter**. For a line without an axis, type the length, **Tab**, the angle; for a rectangle its width and height, for a circle its radius. **Shift** steps the angle by 15°.
- Closed regions of a sketch, including those between crossing curves, are filled automatically. To fill existing curves outside a sketch, select them (they must lie in one plane) and press **Edit Sketch**, then **Done Sketch**.
- If you move all the curves of a sketch off its plane, the plane, the fill and the body extruded from it follow. If you move only some of them, those get a sketch of their own. **Delete** removes a selected curve, unless a body is built from a region it bounds.
- **E** (Extrude) extrudes a region or curve: a closed profile gives a solid, an open one a surface. **Shift+click** picks several regions of a sketch, and they extrude together: adjacent ones become one body. The green arrow can be dragged with the mouse. **Symmetric** and **Second Side (mm)** extrude to both sides (see **Extrude Face**).

## 6. Editing bodies (Modify: Edges & Faces, Solid)

- **Fillet Edge / Chamfer Edge:** select edges and drag the edge arrow outward (fillet) or inward (chamfer), or use the menu. The panel has:
  - the profiles **Round** (radius), **Conic** and **G2** (setback + **Tension**), **Chordal** (chord width) and **Variable** (a radius that changes along the edge). They work between flat and curved faces; where several edges between curved faces meet in one corner, use **Round**. All of them also work on a smooth chain of edges, for example straight, arc, straight: one picked edge brings the whole chain. **Variable** has two modes. **End to End**: **Start Radius** at one end of the chain and **End Radius** at the other; on a closed contour the start is in the middle of the picked edge and the end is opposite it. **At Joints**: a radius of its own at every joint of the edges. Drag the numbers in the viewport sideways, click one to type a value, or use the fields in the panel; **All Radii** scales them together;
  - a **Fillet | Chamfer** switch that keeps the panel open;
  - **Clamp Size**: if a size cannot be built, the largest possible one is found;
  - **Overdrive**: as in Plasticity, the fillet is built on the extended faces and cuts away whatever it runs into. Where two selected edges meet in a corner, the fillets meet along the bisector of the angle. Large rounds that overlap meet in an edge, and a corner of three selected edges between flat faces is closed with a ball of the same radius. The smooth outline of a flat face with rounded corners is treated as a whole, even if one of its edges is selected; there the radius may be larger than the rounded corners.

  You can select all the edges of a body at once: smooth joints are skipped. If only the rim of a cutout is rounded and the vertical edges in its corners stay sharp, the fillets meet in a clean edge there; for a smooth corner, round the vertical edges first.

  Select the surface of a finished fillet to resize it with the arrow (**Resize Fillet**); **0 mm** brings the edge back. Dragging the arrow while the panel is open keeps the panel and gives it the new size on release. The arrow stays where you release it: further from the edge is larger, closer is smaller.

  Edges can be selected on several bodies at once: one size for all of them, with a preview on each. The bodies stay separate, each with its own step in **History**. If the size does not fit one of the bodies, the panel names it.
- **Push Face:** drag the arrow of a solid's face. The arrow stays on the moved face, and dragging it again continues in the same panel. You can also push curved faces (along their normals) and several faces at once. Rounds next to the face are rebuilt with the same radius. If a distance cannot be built, the body stays as it was. On the side of a separate cylinder the arrow (or **Change Diameter**) changes the diameter.
- **Extrude Face (E):** extrudes a face. **J** or the buttons in the panel choose the result: **New Body** (a separate body) or **Same Body** (part of the body it starts from; dragged inward, it cuts a pocket). It works on solids and on open surfaces; a solid starts with **Same Body**. You can change the choice later in **History**, as long as no later step uses the original body. A face that closes on itself (a band round a cylinder, the wall of a hole) extrudes along its normals: a ring outward, a groove inward. If the result cannot be built, the panel shows the reason.
  - **Two sides:** **Tab** while extruding turns on **Symmetric** (the same distance both ways); **Tab** again returns to one side. For a different length, enter **Second Side (mm)** in the panel. Both work for faces, sketch regions and curves and can be changed in **History**. **Same Body** on an open surface extrudes one way only.
- With several faces (**Extrude Region**), **R** switches the mode: **Separate**, **Normals** (shared walls, each face along its own normal) and **Direction** (one block). There are also **Taper (°)** and **Inset (mm)**, and the orange arrow on a face gives that face its own length.
- **Split Face:** two clicks near opposite edges of a face divide it in two. **P** switches the mode: **Surface** (a line along the surface itself), **View** (projected from the camera) and **Section** (a plane).
- **Loop Split (Ctrl+R):** like Loop Cut in Blender, the loop crosses the face under the pointer and runs on around the ring of four-sided faces. Near the middle of the edges the loop snaps to it (marked **Edge Midpoint**, or **Evenly Spaced** with several cuts). The wheel or **PgUp/PgDn** change the number of cuts, **Ctrl** moves in 5 % steps without snapping to the middle, **Tab** switches between **Loop** and **Selected Faces**. Position and number of cuts can be changed in **History**.
- **Remove Cut (X** or **Delete):** removes the selected cut edges (**Split Face**, **Loop Split**): the two parts of one surface become one face again and the body keeps its shape. An edge between different surfaces or an open border cannot be removed this way.
- **Move Edges / Vertices:** moves the selected edges or vertices of a body, and the neighboring faces are rebuilt to the new border. Drag vertices with the X/Y/Z arrows or the mouse; for edges press **G**, then **X/Y/Z** or a number. **Ctrl** snaps to geometry, and along an axis it lines up with a vertex, including one of the same body. A move that would make the body invalid is not applied; the reason is shown in the header.
- **Move Cutout (G):** moves a hole, pocket or slot over the body and closes its old place; neither the sketch nor the cutter is needed. Pick any face of the cutout and press **G**: it slides along the face it opens in, with its rounds and steps. With a face of the cutout picked, move arrows and a ring show at once in the middle of its rim; the arrow at the wall still changes the radius. A cutout that runs over an edge of a complex body shows no arrows: press **G** there. **X/Y/Z**, a number and **Ctrl** work as above, **Shift** adds faces of further cutouts. Moving it deeper changes the depth of a blind hole; a cutout with a rounded rim moves along its face only. A round cutout in a ball moves the same way, and **Push Face** changes its radius even with a rounded rim. On any other face **G** still moves the whole body.
- **Shell:** hollows a body. Select the faces to leave open (with none, the body stays closed and becomes hollow inside) and set **Thickness** with the arrow or a number: negative grows inward, positive outward.
- **Cut / Split Body:** cuts a body or surface with a curve, plane, surface or another body. **Split Body** gives separate pieces, **Cut in Body** keeps one body with new edges, **Extend Tool** extends a cutting surface, **Swap Body and Tool** swaps the roles.
- **Remove Face (Shift+X):** removes a face (or several selected ones) and leaves an open border.
- **Edit Surface:** the control point net of a four-sided face (a flat one may be a trapezoid or turned). Drag points with the mouse or **G**; select with a box or **Shift**, **A** selects all. Edge and corner points move too: the neighbouring faces of a body or a Loft follow. A neighbour with holes cannot bend, so move its edge within its plane. **Refit** rebuilds the face (**Spans**, **Degree**, **Continuity Free/G0/G1/G2**, **Flatness**). **OK**, **Enter** or **right-click** apply, **Cancel** or **Esc** cancels.

## 7. Surfaces (Modify: Surfaces)

- **Loft (Shift+L):** a surface or solid through two or more sections (curves, regions, open borders of bodies). **Order**, **Ruled**, and **G0/G1/G2** joints with **Tension** on body borders. Curves running across the sections become guides automatically; **Shift+click** on a curve adds or removes it while the panel is open.
  - A section can be a body border (**Whole Side** or **Picked Edges**), with a **G0/G1/G2** badge and **Tension** on it.
  - The border may consist of several edges (**Whole Side** takes the whole side). Sides of two bodies that continue each other (for example, the border of a Loft and of another Loft built from it) become one section, also with **G1/G2**.
  - **Center Line:** select closed sections and one open curve that runs through the middle of them. The sections travel along the curve and the sides bend with it. **Center** in the panel changes the role of a curve (switch it on by hand for open sections). The line must be smooth and must not bend more tightly than the sections are wide. It does not combine with guides, **Ruled** or **G1/G2** borders.
  - **Seam Smoothing** (degrees, 1 by default) smooths the tangent at the seams between the faces of such a border, so that the surface has no creases; 0 gives exact tangency.
  - The curves that a Loft or Patch is built from are drawn as a thin dark blue line over the edges.
- **Revolve:** revolves a profile. **Angle**, **Axis From** (a world axis or a selected line), **Axis Origin**, **Close to Axis** (closes an open profile to the axis to make a solid).
- **Patch (F):** fills a closed contour of curves and/or body edges, with **G1/G2** + **Tension** on edges. **Shift+click** on a curve adds a guide. **Quad Sided** works on two opposite borders, with the **Boundary** modes Natural / Normal / Next / Adjacent.
- **Sew Surfaces (J):** sews surfaces along matching borders; a closed shell becomes a solid. If curves are selected, **J** joins them instead (**Join Curves**).
- **Bridge Surface:** a smooth transition between two open surfaces that cross or stand apart. Select both as whole bodies (the second with **Shift**) and run the command.
  - **Width** sets the distance between the two contact lines, **Tension** how sharply the bridge turns (1 is close to a round fillet).
  - **Sense 1 / Sense 2** choose the side of each surface the bridge is on; it starts with the sides facing you.
  - **G2** continues the curvature of both surfaces, **Chamfer** joins them with a straight chamfer.
  - **Trim Walls** sets where the bridge ends when the surfaces differ in length: **Both** (runs smoothly from the border of one to the border of the other), **Short** (ends with the shorter one), **Long** (goes on to the end of the longer one), **None** (goes past the ends of both).
  - **Trim Surfaces** cuts both surfaces off behind the bridge and sews everything into one body; without it they stay whole and the bridge is a separate body.
  - Reopen the settings with **History → Bridge Settings**. Editing a source surface recomputes the bridge. Closed solids are not supported.
- **Subdivision to CAD:** turns a mesh with a **Subdivision Surface** modifier into an exact CAD body. Select the mesh and run the command from **Modify** or the context menu. A closed mesh gives a solid, an open one a surface.
  - Creases are kept: 1.0 gives a sharp edge, partial creases a soft one. Modifiers above Subdivision Surface (Mirror, for example) are included, those below it are not. The **Simple** type and edges with more than two faces are not supported.
  - The mesh stays in the scene, hidden, and is linked to the body. **Edit Mesh** in **History** (or in the context menu) shows it as lines over the body in Edit Mode: the body and the steps after it (Fillet, Boolean and others) are recomputed. **Tab** goes back to the body.
  - In **Edit Mesh** the points of the mesh are drawn over the body, and the smooth surface follows the mouse at once: drag a point or use the arrows. The exact body is computed when you go back with **Tab**; if later steps are built on it, also when you pause. While you drag, the surface is shown without those steps.
  - A vertex or an edge picked on the body itself can be dragged too (or press **G**): the add-on goes to **Edit Mesh** and moves the mesh points behind it, so the surface stays smooth.
  - While such a body is picked, or its mesh is open, two buttons stand in the lower right corner of the view: **Live** and **Edit Mesh** (**Back to Body** in the mesh). **Tab** does the same as the second one. With **Live** off the body stays as it is while you edit the mesh; switched on again, it catches up with all the edits.
  - Each face of the mesh gives one face of the body, with lines around it. Neighbouring faces are joined where they lie in one plane, and in meshes of more than 2000 faces.
  - If an edit adds or removes faces, later steps find their edges and faces by place. If a step cannot follow, the body stays as it was and **History** shows why; go on editing the mesh or undo.
- **Thicken:** gives an open surface thickness (**Thickness**; the sign picks the side).
- **Pipe:** sweeps a round, polygonal (**Sides**) or custom profile along a curve: **Radius**, **Rotation**, twist along the length, and a radius limit that keeps the turns from intersecting.

## 8. Body operations (Modify: Transform, Boolean, Array)

- **Union / Cut / Intersection:** select two or more bodies, the main one last (with **Shift**). **Union** joins them all, **Cut** subtracts all the others from the main body, **Intersection** keeps the parts of the main body that lie in at least one of the others. While the panel is open, the original bodies are shown see-through over the result: with **Intersection** and **Union** the first body is green and the others blue, with **Cut** the bodies being subtracted are red. It is one step in **History**. With two bodies, **Swap Bodies** swaps them; with more, **Base Body** picks the main one for Cut and Intersection (1 is the active body). The result is shown before you press **OK**. Faces of different bodies in one plane or on one cylinder merge without a line; lines made with **Split Face** or **Loop Split** stay. Bodies may be open (half of a mirrored part, a body after **Remove Face**) if their openings are flat: the body stays open where it was. Close a curved opening with **Patch** first.
- **Mirror (M):** a mirrored copy across **XY / XZ / YZ** (keys **Z / Y / X**) through the 3D cursor or across a flat face (click one while the panel is open), with an **Offset**. A translucent rectangle shows the plane. While you drag its arrow, the plane snaps to vertices, edge midpoints and parallel flat faces, and sticks to the end of the original so that the halves meet without a gap; **Ctrl** turns snapping on or off, **Shift** and **Alt** move freely. Modes: **Live** (the copy follows every step of the original and shows its previews and moves before **OK**), **Copy** (a copy of the current shape) and **Merge** (one body without a seam: bosses, holes and rounds cut along their axis become whole again; two open halves that meet on the plane become a solid). **Apply Mirror** turns a Live or Copy mirror into Merge: select either half and press **J**, or right-click it. Halves with a gap between them stay two bodies on **J**. Live and Copy mirrors are listed at the top of the original's **History**, where **Mirror Settings** and **Apply Mirror** can be opened.
- **Align by Surface:** aligns a body to the selected face.
- **Move CAD (G)** with **X/Y/Z** and snapping to vertices, edges and faces. After **X/Y/Z** you can type the distance in mm. The axes follow **Transform Orientation** in the header: with **Local** the arrows turn with the body, on a flat curve **Z** is the normal of its plane, on a straight line **X** runs along it, and curve points move along the same axes; the same **X/Y/Z** key again switches between Global and Local; **Duplicate CAD (Shift+D)**: press **R** while placing the copy to rotate it, with **X/Y/Z** for the axis, a typed angle in degrees and **Ctrl** for steps; **G** goes back to moving. **Rotate CAD (R)** turns finished bodies the same way, with the angle shown at the mouse; curves and ordinary Blender objects are rotated by Blender itself. The pivot is **Transform Pivot Point** in the header. **N** during **G**, **R** or **Shift+D** opens the **Transform CAD** panel with exact numbers: the move along **X/Y/Z** in mm and the rotation in degrees, **Tab** goes to the next field. The numbers are a shift from the starting place, not coordinates, and take decimals (`0.005`). For curve points and whole curves the same panel sets the move (**G**, then **N**, or **Move by Numbers** in the menu).
- **Arrays:**
  - **Array Along Curve:** select the object, then the curve with Shift. **Copies**, **Align X to Path**.
  - **Array on Surface:** select the object, then the target body with Shift, and click a face. **U/V** copies, **Margin**, **Normal Offset**, **Align Z to Surface Normal**.
  - **Radial Array:** a click sets the center. It snaps to vertices, edges and their midpoints, centers of circles and holes (**Circle Center**), the middle of a face (**Face Center**) and, in empty space and on flat faces, to the grid. **Alt** turns the grid off, **Enter** takes the 3D cursor. The copied object itself does not get in the way. **Copies**, **Axis**, **Radius** (0 = current distance), angle (total or step), **Rotate Copies**. To place copies on a surface, select the object, click a face of another body, then run the command: the panel then offers **Free / On Surface**.
  - **Rectangular Array:** number of copies (**Count 1/2/3**), direction and length in up to three directions (X, Y and Z by default; a count of 1 means no copies that way, and **Count 3** starts at 1); **Total** sets the full length, **Spacing** the step. Stretch the array with the arrows in the viewport; **Shift** slows the drag.
  - **Make Instances** (all arrays): the original stays a body of its own and the copies follow all its later edits. A **Push Face**, **Fillet** or **Chamfer** made on a copy moves to the original and appears on every copy.
  - **Separate Bodies** (all arrays): every copy becomes a body of its own, to move and edit apart from the others. Turn it on in the array's panel, or run **Modify → Separate Bodies** (also in the right-click menu and in **History**) on an array made earlier. It works on any body of several solids too. The array's settings are then no longer in **History**. Without it the copies are one object, and a change to the original in **History** changes them all.

## 9. History

- Select a step: its settings open below the list, and the faces it made or changed are highlighted on the finished body (where they can be determined). Change the values; **Apply** recomputes the dependent steps. If a step becomes impossible, the previous geometry stays.
- A primitive's dimensions and position can be changed with **X/Y/Z**, the gizmo, the **G** key or **Position in Viewport**. The cylinder that cut a hole moves the same way; then press **Apply**. A fillet on the rim of the hole is rebuilt by itself.
- The trash icon deletes a step. With **Also Delete Dependent Steps** the steps built on it go too (their number is shown); without it they are rebuilt from the previous shape where possible and find their faces and edges by their place on the body. If some of those went with the deleted step, Blender names the steps concerned.
- **Accept History** bakes the body: the shape stays, history and links are removed (**Ctrl+Z** undoes it).

## 10. Display and quality

- **Z** opens a pie menu with the header's display buttons: **Wireframe**, **Solid**, **Transparent** and **Show CAD Edges**, plus the **Studio** / **MatCap** lighting switch (**MatCap** uses the one chosen last; pick another in Blender's **Viewport Shading → Lighting**). Outside the CAD workspace and in Edit Mode, **Z** opens Blender's own menu. While you move or rotate, **Z** is still the axis.
- **Diagnostics** (a tab in the sidebar) analyzes the exact surfaces of CAD bodies: **Zebra** (reflection stripes: a break shows G0, a sharp turn G1, a smooth flow G2), **Curvature** (**Mean**, **Gaussian**, **Min**, **Max**, **Auto Range** or **Radius (mm)**) and **Draft** (the tilt of faces against the **X/Y/Z** pull direction: green is enough, yellow is too little, red is reversed).
- **Settings → Preview: Low / Medium / High / Custom.** Custom has **Small Rounds (Angle)** for small fillets and holes and **Large Rounds (Chord, mm)** for large ones. While you drag an arrow, the preview is one level coarser; the exact one comes on release.
- CAD bodies follow the viewport's **Solid** shading: **Studio**, **Flat**, the chosen **MatCap** (with its specular layer, as in Blender) and **Cavity** (**World Space** darkens recesses and contact areas, **Screen Space** stresses edges; **Distance** sets the width of the shading).
- **Display:** **Show CAD Edges** (black lines on the faces), **Show Hidden Curves** (sketch curves show faintly through bodies), **Show Engine Mesh** (the kernel's triangles).
- **Settings → Workplane Grid:** **Fixed Step** and **Snap Step (mm)** (also the step for changing a fillet radius). **Auto Collections** turns the automatic sorting into collections on or off.

## 11. Exchange and meshes

- **STEP → Import STEP / Export STEP.** STEP stores the final exact geometry without history. The .blend file keeps both geometry and history.
- **Create Mesh Copy:** a regular Blender mesh for rendering and editing. **Coarse / Standard / Fine** adapt to the size of the body. **Custom** offers **Tris / Quads / Ngons**, **Density**, polygon widths, and tolerances for edges and faces. Quads and Ngons run in rows along the CAD faces; Ngons keeps each flat face as one polygon. **CAD Rows** makes a light mesh along the CAD faces: even rows on cylinders and fillets, one polygon for each flat face. Set them with **Segments per Turn** and **Rows per Fillet**. Click a face of the body to give it its own **U / V** segments, also when cutouts interrupt its borders (**Edge Numbers** shows the numbers on its edges); **Sync Loops** carries them through the strip of faces next to it. **Quad Topology** makes an even mesh of quads: **Quads** sets their number (or **Sizes** their lengths), **Adaptive Size** makes them smaller where the body bends and at holes and rounded borders (raise **Quads** if small holes or chamfers still look uneven), **Symmetry** mirrors them, **Edges Follow** the edges they run along, and **Relax** evens out the lines without changing the shape (turn off **Keep Smooth Borders** for a freer flow). The mesh is previewed on the body while you change the settings. The quads of **Quad Topology** are made by the [openclare](https://github.com/marcgardent/openclare) engine (GPL-3.0-or-later).
- **Upgrade Legacy CAD Bodies** converts old projects to CAD bodies.

## 12. Troubleshooting

- The kernel does not start: check the VC++ Redistributable x64 and **Settings → Check CAD Engine**, then restart Blender.
- A fillet cannot be built: turn on **Clamp Size** or try **Overdrive**.
- The viewport is slow: set **Preview → Low** or increase **Large Rounds (Chord)** in Custom.
- Detailed notes on every feature (in Russian) are in [`src/cad_workbench/README.md`](../src/cad_workbench/README.md).
