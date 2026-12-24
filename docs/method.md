# How the repair works

## Data

| Source | Volume | Trace | Role |
|---|---|---|---|
| [PHerc. 139](https://scrollprize.org/data_browser/PHerc0139) | 20250728140407, 9.362 µm | 20260325000000-w046_20260325, t2 | Documented jumps, larger field and a control |
| [PHerc. 1447](https://scrollprize.org/data_browser/PHerc1447) | 20250521151220, 8.640 µm | 20260928183143-w058 | Gap, control and larger field |
| [PHerc. 139 unrolled](https://github.com/AndreasHad04/pherc139-unrolled/tree/4474a2ef239bfb6dd4ae689ea37e5498a93306d0) | Same 139 volume | t041 to t044 | External geometric comparison only |

CT and m7 L0 predictions (20260413222639) are streamed from the [Vesuvius Challenge open data](https://scrollprize.org/data) using the exact paths in [the input manifest](../benchmarks/inputs.json). The current tool operates on the standard small-chunk Zarr format. No model is fitted and no ink predictions, ink labels, text or reference surfaces enter the optimizer.

The [community issue and discussion](https://github.com/ScrollPrize/villa/issues/3076) identified problem coordinates and the transition between turns 42 and 43. The reported first crossing and fold lie in the same broad defect. The upper crossing near z = 7390 is a second location. The experiment is a targeted repair task with a human choice of sheet. It does not estimate the frequency of defects.

| Case | Grid center (row, column) | Half-width in source cells | Anchor on source mesh |
|---|---|---:|---|
| cross | 74, 68 | 6 | 74, 63 |
| test | 253, 64 | 5 | 253, 60 |
| bend | 55, 142 | 5 | 51, 142 |
| field | 72, 72 | 24 | 74, 63 |
| inner | 112, 72 | 6 | 112, 67 |
| plain | 161, 62 | 6 | 161, 57 |
| gap | 164, 275 | 6 | 161, 275 |
| field2 | 160, 63 | 16 | 161, 62 |

The first five cases use 139. The remaining three use 1447. Two wide cases overlap smaller ones. All anchors have zero initial offset. The JSON files store anchor coordinates in the fourfold subdivided local chart, relative to its top-left corner.

## Optimization

1. **Parallel rays.** Interpolate the supplied grid cubically and sample the CT and m7 volume trilinearly at 113 integer offsets from −56 to +56. All rays use the same direction. This keeps them parallel even when the input crosses a sheet. A surface that folds back along this direction requires a different chart.
2. **Candidate bands.** Each run of m7 response at or above 0.2 yields one candidate at the center. Exclude bands clipped by a ray endpoint or wider than ten samples. Follow the candidate closest to the human seed within a six-voxel tolerance.
3. **Sheet identity.** Connect candidates across adjacent grid nodes if they are mutually nearest along the depth axis and at most six voxels apart. Each edge has cost 1 + 0.1 times the squared depth change. Dijkstra distances choose among alternative paths. If a connected component returns to another depth on the same ray, attempt to break thin spurious links. Retain edges with depth change up to three, erode nodes missing an expected neighbor and regrow from a component close to the seed. [morph.py](../foldrepair/morph.py) specifies the finite search and abstention thresholds.
4. **Residual optimization.** Fill unseen depths from the nearest seen node, then smooth the depth map at σ = 0.95 grid cells. For each node consider 17 residual labels from −8 to +8 voxels relative to this guide. A candidate at depth z with residual u has unary cost

   `−1.5 M(z) − 0.38 C(z−1) + 0.015 |u| + 0.04 min(|z−t|, 6)`

   Here M is the m7 profile smoothed along depth with σ = 1.05. C is CT clipped and rescaled between the patch's 15th and 85th percentiles and smoothed along depth with σ = 1.3. The final term uses the tracked depth t where available. This weighting is a local engineering choice. It does not assume CT brightness is ink.
5. **Spatial regularity.** Add 0.095 times the sum of absolute differences of neighboring residuals, constrain those differences to at most three, and fix the seed label to the rounded guide correction. A layered minimum cut solves the quantized objective with SciPy's integer maximum flow. [flow.py](../foldrepair/flow.py) scales capacities to avoid 32-bit overflow. Only the discrete residual optimization has this exactness guarantee. A final σ = 0.53 smoothing step operates outside the cut.
6. **Export.** Require at least 85% tracked nodes, at most 5% ambiguous rays, at least 78% supported estimates and at most seven voxels of offset change per edge for a whole-patch candidate. A supported estimate must also have smoothed m7 above 0.25. A patch with fewer than 2% of its offsets exceeding 11 voxels is normally left alone. Reversals or normals changing sign block the full export.
7. **Partial recovery.** For a failed full export, require at least 60% support and at most 5% ambiguity. Find the largest rectangle containing the seed with all points within 1.5 grid units of support and without endpoints of offset changes above five. Require both sides to span at least eight nodes and the rectangle to retain at least one quarter of the chart. Recheck both triangles in every cell. These gates are heuristics, not probabilities. They do not prove global injectivity or correct sheet identity.

## Comparisons

The nearest-band comparison independently implements the approach described in the [PHerc. 343 release](https://github.com/Nieuwlaar/pherc343-first-letters/blob/main/mesh/README.md) and [Scrolls snap documentation](https://github.com/ChaseHendrick/Scrolls/blob/main/docs/tools/snap.md). It uses the same rays, a nearest band center with local peak refinement, 5 × 5 median rejection above six voxels and Gaussian smoothing. The primary condition uses ±15 and normalized threshold 0.2. The table also includes ±56. The CSV includes a one-raw-unit threshold check. This comparison shares our chart and sampling. It is not a run of the upstream application, and that tool documents large switches as outside its intended range.

For each query, intersect the ray with triangles of the external reconstruction within ±80 voxels, retaining the nearest hit per turn. Use the rays intersecting both 42 and 43 as the common evaluation set. Score the absolute difference from the turn 42 intersection. Report mean, 95th percentile, fraction within five voxels and fraction nearest another available turn. The edge count compares adjacent nearest-turn assignments. Nearby sample points are highly correlated. Avoid treating them as independent observations. A small distance difference between neighboring turns can change the nearest label.

In the CSV, `evaluation` includes the whole comparable area and `export_evaluation` restricts every method to the exported rectangle. For partial cases `proposal` is the unchecked field and `output` counts excluded positions unchanged. Only the retained rectangle is written to disk as a candidate. The controlled trials inject smooth steps and islands at signed amplitudes of 15 and 20 voxels into two meshes. Rays are resampled from the same real profiles with ±35 voxels of range. In this experiment a result with no full candidate is counted unchanged.

## Research and attribution

- Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. [Vesuvius Challenge – CT Scans of Herculaneum Papyri](https://scrollprize.org/data). Original scans, surface estimates and w046/w058 traces. The comparison panels crop and resample the scans, add traces and error maps, and are shared under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The source data and contributor meshes retain their own licenses.
- [AndreasHad04, PHerc. 139 unrolled](https://github.com/AndreasHad04/pherc139-unrolled). Separate reconstruction of the same volume used only for evaluation. This reference is imperfect and may share upstream evidence with the method.
- [Ishikawa, Exact Optimization for Markov Random Fields with Convex Priors](https://doi.org/10.1109/TPAMI.2003.1233908), 2003. Basis for the ordered threshold graph with a convex neighbor term.
- [Petersen et al., Optimal graph based segmentation using flow lines](https://pubmed.ncbi.nlm.nih.gov/21761645/), 2011. Motivation for avoiding crossing search columns. This implementation uses local parallel lines.
- [Henderson, Virtually Unrolling the Herculaneum Papyri by Diffeomorphic Spiral Fitting](https://arxiv.org/abs/2512.04927). Motivation for evaluating winding identity alongside geometric distance.
- [Complete virtual unwrapping and reading of a rolled Herculaneum papyrus](https://arxiv.org/abs/2606.29085). Context for validating surfaces against physical scan sections and papyrus fibers.
