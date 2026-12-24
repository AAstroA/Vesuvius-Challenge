# Repair a papyrus patch

[Project overview](../README.md) · [Results and inspection guide](../results/README.md) · [Method](method.md)

## Try a known crossing

Complete the [installation](../README.md#reproduce-the-results) from the repository root. The smaller run, `python reproduce.py --fetch`, downloads the data needed here. If you already ran the full benchmark, you can go straight to the example.

This command selects a 13 × 13 rectangle from the w046 trace of PHerc. 139. It follows the layer at row 74, column 63 and checks the result at the next column. Use a fresh output directory for each attempt.

```bash
python -m foldrepair.repair_patch \
  --mesh data/s3/PHerc0139/segments/20260325000000-w046_20260325/mesh/20260325000000-on-20250728140407-9.362um-t2.tifxyz \
  --ct data/s3/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0 \
  --pred data/s3/PHerc0139/representations/predictions/surfaces/20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr/0 \
  --box 68 62 80 74 --anchor 74 63 --check 74 64 0 --out my-crossing
```

Look for `"status": "candidate"` in `my-crossing/decision.json` and a 49 × 49 grid in `my-crossing/repair.tifxyz/`. Compare it with the [published crossing](../results/meshes/cross.tifxyz/). Keep the three coordinate TIFFs and metadata together. The original mesh remains untouched.

## Select another patch

| Argument | What to provide |
|---|---|
| `--mesh` | Path to a dense region's source `tifxyz` folder, with isotropic scale and level-0 XYZ coordinates. |
| `--ct` and `--pred` | Matching CT and surface prediction arrays. Give the paths to their level-0 folders. |
| `--box R0 C0 R1 C1` | Inclusive, zero-based **mesh row and column** bounds. Avoid holes and folds that reverse the local projection. |
| `--anchor ROW COL` | A point on the desired sheet inside the box. |
| `--offset` | Signed displacement in voxels from the anchor along the sampling direction. The adjusted point should lie within six voxels of the chosen ridge. Defaults to zero. |
| `--check ROW COL OFFSET` | Optional second trusted location. An unsupported point or a discrepancy above six voxels blocks export. |
| `--factor` | Number of subdivisions per original edge. Four produces about five voxels between rays on the example meshes. |
| `--out` | A directory that does not yet exist. |

The CT and prediction inputs must be aligned, unsharded uint8 Zarr v2 arrays in C-order ZYX with no filters. The command reads the entire intersecting bounding region. A cache prepared for one experiment can lack chunks elsewhere. Reduce the box size or supply the missing chunks if needed.

The sampling direction is the normalized cross product of increasing row and increasing column, estimated from full-width chords through the center. Check the direction in `decision.json` before using offsets on another scan. The example assumes it points toward the writing side of the m7 surface predictions.

## Interpret the decision

| Status | Next step |
|---|---|
| `candidate` | Inspect the complete proposed grid against neighboring CT slices. |
| `partial` | Inspect the smaller exported grid. The inclusive `export_rc` rectangle is relative to the upsampled chart. |
| `keep` | Retain the original input. No replacement is written. |
| `review` | Check the sheet identity, supporting evidence and anchor manually. No replacement is written. |

All four decisions include `decision.json` and `diagnostics.npz` with proposed offsets and a support mask. Only the first two produce a `repair.tifxyz` folder. A trusted second point can veto a candidate. It does not change the optimized surface.

For the benchmark examples, open `runs/inspect.html` in a browser. It contains fixed slices from the two published crossings. Custom patches require separate inspection against the corresponding scan. VC3D import and text legibility have not been independently validated.
