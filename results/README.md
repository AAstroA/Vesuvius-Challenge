# Results and inspection guide

[Project overview](../README.md) · [Method and coordinates](../docs/method.md) · [Offline viewer](inspect.html) · [All decisions](tables/decisions.csv)

## Wider reconstruction

The first row shows a five-voxel CT slab rendered with identical settings on each surface. The original trace crosses a gap, leaving a dark band through the fibers. The second row maps absolute distance to a separate reconstruction of the intended sheet. Darker pixels indicate closer agreement.

![Matched renderings of PHerc. 139 followed by ray error maps. The retained patch spans 50.68 square millimeters.](figures/surface.png)

This export covers **50.68 mm²**. Across the 22,528 retained nodes, the number of grid edges whose nearest reference turn changes fell from 518 to 5. Three repaired nodes remained closer to another turn. This test measures consistency with an automated reconstruction and can be affected by errors in that reference. [Compare the physical XY slices](figures/crossings.png).

## All eight windows

The four exported folders contain a metadata file and three coordinate TIFFs. Keep each folder intact when inspecting it. All four use PHerc. 139 volume `20250728140407`, in level-0 XYZ voxels.

| Scan and case | Decision | Export or explanation |
|---|---|---|
| PHerc. 139 · [cross](cases/cross.json) | Full candidate | [cross.tifxyz](meshes/cross.tifxyz/) · 2,401 nodes |
| PHerc. 139 · [test](cases/test.json) | Full candidate | [test.tifxyz](meshes/test.tifxyz/) · 1,681 nodes |
| PHerc. 139 · [bend](cases/bend.json) | Partial candidate | [bend.tifxyz](meshes/bend.tifxyz/) · 858 nodes |
| PHerc. 139 · [field](cases/field.json) | Partial candidate | [field.tifxyz](meshes/field.tifxyz/) · 22,528 nodes |
| PHerc. 139 · [inner](cases/inner.json) | Keep | Control region left unchanged |
| PHerc. 1447 · [plain](cases/plain.json) | Keep | Control region left unchanged |
| PHerc. 1447 · [field2](cases/field2.json) | Keep | Wider control overlapping the previous region |
| PHerc. 1447 · [gap](cases/gap.json) | Review | Insufficient support near (4656, 3713, 13626). No output mesh |

The benchmark uses selected problem locations. The wider field overlaps the first crossing. The bend and first crossing belong to the same broad defect. These samples therefore cannot establish a success rate across the scroll collection.

## What contributed to the improvement?

Values are mean absolute error in voxels on the exported nodes. For both nearest-surface baselines, the radius is in voxels. The baseline is an independent implementation of a community method on the same sampling rays. The original tool is designed for local adjustments.

| Case | Original | Nearest ±15 | Nearest ±56 | Anchor tracking only | After graph cut and smoothing |
|---|---:|---:|---:|---:|---:|
| cross | 10.37 | 10.27 | 10.27 | 1.36 | **1.35** |
| test | 12.42 | 11.23 | 11.23 | **1.37** | 1.40 |
| bend | 14.63 | 14.42 | 14.12 | 2.38 | **1.87** |
| field | 4.74 | 4.12 | 4.12 | 0.99 | **0.96** |

Most of the gain comes from following the anchored layer. Refinement helped on the two partial exports and slightly increased error on the second complete crossing.

## Reading the evidence

- [Ray scores](tables/ray_scores.csv) · `export_evaluation` compares identical retained locations. `evaluation` scores the whole comparable region. The `output` row leaves excluded positions unchanged. `proposal` includes unchecked positions. `other_turn` is a fraction. `switches` counts neighboring pairs assigned different closest reference turns.
- [Controlled deformations](tables/displacements.csv) · Sixteen injected shifts on two real meshes yielded mean displacement errors of 6.57 voxels before correction, 7.51 with nearest ±15 and 2.74 after repair. This measures recovery of the original trace in an artificial perturbation experiment.
- [Starting point sensitivity](tables/sensitivity.csv) · Nine nearby starts at each complete crossing preserved turn identity. Starting on the opposite side of the second crossing selected the wrong sheet. A second trusted point vetoed that export by detecting a 21.4-voxel disagreement.
- [Decisions](tables/decisions.csv) · Timings measure the repair stage only. Input loading, comparisons and rendering are excluded. The zero retained fraction for a control means that no replacement mesh was written.
- [Interactive viewer](inspect.html) · Use GitHub’s **Download raw file** button and open the HTML locally. The two groups of 61 slices and all overlays are embedded.

## Attribution

The figures and viewer crop and resample [PHerc. 139](https://scrollprize.org/data_browser/PHerc0139) CT data and overlay geometry. The example meshes are local modifications to the public w046 trace. These derivatives use [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). [Full data credits](../docs/method.md#research-and-attribution).
