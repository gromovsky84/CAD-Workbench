# openclare in CAD Workbench

[openclare](https://github.com/marcgardent/openclare) 1.0.0-beta.4 (GPL-3.0-or-later, see [LICENSE](LICENSE)) makes the quads of **Quad Topology** in **Create Mesh Copy**. The release ZIP contains a modified build of its C library, `runtime/openclare/openclare_capi.dll`.

- **Base commit:** [`a9bd2bc09448765c8213a9a1b85d1eeadc03e68c`](https://github.com/marcgardent/openclare/tree/a9bd2bc09448765c8213a9a1b85d1eeadc03e68c)
- **Our changes:** [cad-workbench.patch](cad-workbench.patch). It lets go of guide lines first only round the few corners that spoil a patch, such as the tip of a fillet that thins out to nothing, and makes the remaining attempts side by side, so complex bodies take less time. It also keeps a traced line from going back and forth between two triangles for ever. Where lines are to be followed, it also lays the body out without cancelling singularities and takes the layout that keeps more of the lines, and it keeps two lines, such as the rim of a hole and its chamfer, from running into one.

To build the library, apply the patch to the base commit in a clone of openclare:

```
git checkout a9bd2bc09448765c8213a9a1b85d1eeadc03e68c
git apply path/to/cad-workbench.patch
cargo build --release --target x86_64-pc-windows-gnu -p openclare-capi
```
