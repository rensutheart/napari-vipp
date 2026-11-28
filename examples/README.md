# VIPP Example Workflows

For user-facing tours, use the [manual's example index](https://rensutheart.github.io/vipp-mkdocs/stable/reference/example-workflows/).
This file documents fixture filenames, launcher IDs, and developer acceptance
checks beside the executable examples; do not maintain a second tutorial here.

These workflows are checked into the repository as small, deterministic review
graphs. They are intended for regression testing, manual UI review, and future
documentation screenshots.

Check presentation after changing a fixture with
`python scripts/check_example_layouts.py <filename-stem> --output-dir .cache/example-layout-review`.
This renders real Qt cards, tunnels and notes before and after illustrative
ready-result expansion, without executing analysis or reading input files.
Inspect the PNGs as well as the collision diagnostics; layout regression tests
cover the full catalogue. Scientific golden hashes remain separate from layout.

Launch one of the named review workflows with:

```bash
python scripts/launch_vipp_intensity_workflow.py <name>
```

Current launcher IDs (run the launcher with `--list` for the authoritative
registry):

- `review-channels-2d`
- `review-mask-3d`
- `review-labels-time-series`
- `review-rgb-index-3d`
- `registration-translation`
- `registration-rigid-3d`
- `registration-time-series`
- `template-detection-2d`
- `template-detection-3d`
- `tracking-spots-2d`
- `tracking-labels-3d`
- `exhaustive-inspector`
- `graph-authoring`
- `responsive-crop`
- `safe-node-bypass`
- `general-node-bypass`
- `batch-provenance`
- `label-cleanup`
- `separate-overlapping-objects`
- `gpu-segmentation`
- `object-intensity`
- `merged-measurements`
- `summary-table`
- `derived-morphology`
- `plot-morphology`
- `mesh-morphology`
- `mesh-objects`
- `per-label-skeleton`
- `skeleton-qc`
- `advanced-skeleton`
- `racc-colocalization`
- `colocalization-overlap`
- `object-colocalization`
- `deconvolution-2d`
- `deconvolution-3d`
- `deconvolution-3d-compare`

The older aliases `intensity`, `merged`, `morphology`, `mesh`, `object-coloc`,
and `deconvolution` remain accepted for compatibility.

In the interactive widget, use `Open example...`; it presents these checked-in
workflows as a grouped, searchable template list and opens them with their
sample `Image Source` nodes already configured. Use `Load workflow...` for
custom or external workflow JSON files.

The exhaustive inspector showcase is available directly from **Open
example...**. Its actively maintained source also remains under
[`manual/`](manual/README.md) for focused manual-QA notes.

| Workflow | Input sample | Purpose |
| --- | --- | --- |
| `synthetic-image-review-channels-2d.json` | `VIPP review 2D red intensity` and `green intensity` | Unreleased: independent scalar contrast, selectable pane composition and additive overlay without quantitative colocalization inference. Open as `review-channels-2d`. |
| `synthetic-image-review-mask-3d.json` | `VIPP review 3D intensity` and `mask` | Unreleased: read-only physical-sphere intensity/mask review on an anisotropic grid with shared slices, optional linked viewpoints and transparent mask background. Open as `review-mask-3d`. |
| `synthetic-image-review-labels-time-series.json` | `VIPP review time-series intensity` and `labels` | Unreleased: four timepoints, constructed IDs 7/42, linked time/slice/camera navigation and categorical display. This is not tracking validation. Open as `review-labels-time-series`. |
| `synthetic-image-review-rgb-index-3d.json` | `VIPP review 3D RGB composite` and `synthetic index` | Unreleased: explicit RGB metadata paired with a constructed numeric 0–1 index, fixed colour scale and independent hide-below setting. Starts in 2D; 3D RGB is a labelled display MIP adapter. The index is not RACC. Open as `review-rgb-index-3d`. |
| `synthetic-tracking-spots-2d.json` | `VIPP synthetic 2D spot tracking` | Unreleased after 0.16.0a2: explicitly select C=1 while retaining all seven T frames, detect 24 spots and link four tracks. Includes an empty frame, known speeds and an ambiguous crossing requiring review. Original observations and a separate summary branch remain available. Open as `tracking-spots-2d`. |
| `synthetic-tracking-labels-3d.json` | `VIPP synthetic 3D label tracking` | Unreleased after 0.16.0a2: threshold and label complete anisotropic 3D volumes independently at each T, measure centroids and link 14 observations into three tracks using calibrated distance/time. Includes a missed observation, an appearing object and changing local label IDs. The visible relabeling step preserves geometry, not supplied label numbers. Open as `tracking-labels-3d`. |
| `synthetic-template-detection-2d.json` | `VIPP synthetic 2D template detection` | Unreleased after 0.16.0a2: select T=1/C=1, crop a 13×11 asymmetric pattern, match it and find five known source-index centers. Includes variable amplitudes, noise, a nearby pair, a clipped border copy and an absent site. Table-first result and descriptive score histogram; no labels or automatic files. Open as `template-detection-2d`. |
| `synthetic-template-detection-3d.json` | `VIPP synthetic 3D template detection` | Unreleased after 0.16.0a2: select T=1/C=1, crop a 7×9×11 volume, match four known patterns at anisotropic spacing (1.5,0.5,0.4) micrometres and use physical-distance suppression. Nonzero origin, noise, nearby/border/absent cases, coordinate table and score histogram. Open as `template-detection-3d`. |
| `synthetic-registration-translation.json` | `VIPP registration 2D translation reference` and `moving` | Known subpixel shift with an intensity gain, offset and light noise. Estimates and applies a reusable translation, then compares before/after on the same valid-coverage mask with an explicit intensity range of 1. Open as `registration-translation`. |
| `synthetic-registration-rigid-3d.json` | `VIPP registration 3D rigid reference` and `moving` | True 3D physical rotation and translation with unequal Z/Y/X spacing and nonzero origin. Checks rigid alignment, valid support and same-region comparison; no slice-by-slice registration. Open as `registration-rigid-3d`. |
| `synthetic-registration-time-series.json` | `VIPP registration XYZ drift time series` and `labels` | Six timepoints with two channels sharing whole-volume XYZ drift. One estimated transform per timepoint is reused across both channels and companion labels, with nearest-neighbour label resampling and separate coverage outputs. Open as `registration-time-series`. |
| `exhaustive-inspector-showcase.json` | Twelve bundled VIPP synthetic samples | Twelve-lane comprehensive review graph covering palette operations except **Table Source**, which requires a separately saved batch measurement dataset and has dedicated collection/reopen tests. Includes label-preserving skeleton analysis beside the original object-label lane, plus 2D CellProfiler Propagation, compartment-profile and known-motion registration lanes, representative connections and tunnels, canvas notes, and saved inspector display settings. The detection lane explicitly selects T/C, crops a fixed template, and returns five known centers through valid-score-masked Find Peaks. The registration lane estimates a reusable transform, applies it once, and compares the aligned image using valid coverage. The tracking lane selects C=1 while preserving T, detects 24 spots and links four trajectories with missing-frame/crossing review and a separate summary branch. **Save Image** is disabled, so opening or calculating the workflow cannot write an image unexpectedly. Open it as `exhaustive-inspector`. |
| `graph-authoring-acceptance.json` | `VIPP synthetic object morphology` | Numbered, on-canvas acceptance recipe for inserting a node before a shared tunnel, copying settings between matching nodes, copying and moving a connected node group, pasting at a chosen location, checking one-step undo/redo, and using **Add conversion** to make a `uint16` Gaussian input GPU eligible on a qualified GPU setup. It opens with Auto compute intent so that qualified systems can show the real tip; CPU-only systems continue normally without it. Open it as `graph-authoring`. |
| `responsive-volume-crop-acceptance.json` | `VIPP synthetic time-lapse multichannel` | Numbered acceptance path for the responsive TCZYX Crop Stack. It verifies explicit-Z controls, an immediate constant-size crop box and current-slice outline during rapid slider movement, one committed calculation and undo after release or idle, exact T/C preservation and physical-origin shifts, draft flushing before calculation/save/export/batch/tab/close boundaries, inferred-QYX rejection, and the explained CPU assignment under Prefer GPU. The authored margins crop `(5, 3, 12, 96, 128)` to `(5, 3, 9, 87, 115)`. Open it as `responsive-crop`. |
| `safe-node-bypass-acceptance.json` | `VIPP synthetic volume` | Focused Crop Stack acceptance path for the exact scientific alias, would-run card thumbnail, bypass styling, undo/save/export, GPU-neutral status, and batch Run/Bypass profile. Open it as `safe-node-bypass`. |
| `general-node-bypass-acceptance.json` | `VIPP synthetic deconvolution image` plus `VIPP synthetic measured PSF` | Generalized bypass acceptance path with a unary Gaussian and a three-iteration RL-TV node. RL-TV forwards only its Image/intensity input at port 0 while its connected PSF is retained but scientifically ignored; the graph demonstrates terminal, source, and incompatible image-to-mask exclusions, while its notes explain multi-output and publication boundaries. Open it as `general-node-bypass`. |
| `synthetic-batch-provenance.json` | Ready-to-run paired NumPy demo | End-to-end batch validation with three deterministic sorted-position pairs, explicit NPY/TIFF/TSV outputs, known overlap labels and measurements, portable config/runner files, and full manifest provenance. Select it through `Open example...`, click `Open batch demo...`, choose a working-copy location, use the representative slider or preview-table rows to inspect all three paired fields throughout the graph, then click `Run demo batch` and inspect retained progress and validation in the batch workspace. |
| `otsu-red-channel-labels.json` | `VIPP synthetic multichannel volume` | Label-cleanup review path: split the red/TRITC-like channel, blur, Otsu threshold, fill holes, connected components, clear border objects, and volume filtering. |
| `synthetic-separate-overlapping-objects.json` | `VIPP synthetic volume` | Authored cross-cutting workflow: separate the rounded object and curved band using intensity masks and XOR, reconstruct the band with OR and morphology, create and measure two meshes, then combine without union and colour by object ID. Six canvas notes explain the sample-specific choices. Save Image nodes are off; Calculate all writes no files. Open as `separate-overlapping-objects`. |
| `synthetic-gpu-segmentation-bridge.json` | `VIPP synthetic GPU segmentation cleanup` | Portable, annotated Prefer-GPU path through Extract Channel, an exact float32 Preserve conversion, Gaussian Blur, a fixed threshold with a safe sample-specific margin, boolean Remove Small Objects and Fill Holes cleanup, and 3D Connected Components. The 22-voxel cutoff visibly removes one isolated 19-voxel speck, then Fill Holes restores 31 enclosed cavity voxels. Its notes distinguish GPU eligibility from a guarantee, explain host-first extraction versus a resident no-copy view, and limit the one-round-trip expectation to a single retained terminal output. Open it as `gpu-segmentation`; unsupported regions visibly fall back to CPU. |
| `red-channel-object-intensity-measurements.json` | `VIPP synthetic multichannel volume` | Named multi-input table node review: filtered labels plus matching intensity image, carried through a `Red intensity` tunnel, into `Measure Objects + Intensity`. |
| `red-channel-merged-measurement-table.json` | `VIPP synthetic multichannel volume` | PCA-oriented table assembly path: object morphology, object intensity via `Red intensity` tunnel, table merge, and metadata columns. |
| `synthetic-measurement-summary.json` | `VIPP synthetic measurement summary` | Grouped measurement summaries with known timepoint object counts and areas. |
| `synthetic-derived-object-morphology.json` | `VIPP synthetic object morphology` | Derived 2D morphology, circularity, perimeter/area ratio, Hu moments, and checklist-based column selection. |
| `synthetic-measurement-plots.json` | `VIPP synthetic measurement plots` | One calibrated 2D image with 60 separated synthetic ellipses. Threshold and label, join morphology/intensity tables, annotate image identity, then review histogram, scatter, points and cumulative Plot Results branches. Four canvas notes distinguish designed size/signal association from biological evidence. No output files are written by calculation. Open as `plot-morphology`. |
| `synthetic-3d-mesh-morphology.json` | `VIPP synthetic 3D mesh morphology` | True-3D mesh morphology on anisotropic objects, including surface area, mesh volume, convex hull metrics, sphericity, and tiny-object status reporting. |
| `synthetic-mesh-objects.json` | `VIPP synthetic 3D mesh morphology` | Saved interactive workflow: split a single mesh into five objects, colour by triangle count with Turbo, filter and combine, smooth at 2 iterations/strength 1, then simplify at 10%/aggressiveness 4. Retains layout and inspector profiles; no automatic file output. Open as `mesh-objects`; see the [mesh guide](https://rensutheart.github.io/vipp-mkdocs/nightly/workflows/mask-to-mesh/). |
| `synthetic-per-label-skeleton.json` | `VIPP synthetic skeleton network` | Unreleased after 0.16.0a1: label and filter three objects, retain original IDs during skeletonization, inspect per-label summaries and component details, and join to morphology before plotting volume against skeleton length. The sample retains its isolated voxel at a minimum volume of 1 and has 0.45 micrometer spacing. Calculation writes no files. Open as `per-label-skeleton`. |
| `synthetic-skeleton-qc.json` | `VIPP synthetic skeleton network` | Compact skeleton QC path using a `Skeleton mask` tunnel: keypoint masks, component/branch labels, pruning, branch tables, graph tables, and overall network summaries. |
| `synthetic-advanced-skeleton-network.json` | `VIPP synthetic advanced skeleton network` | Stress test using a `Skeleton mask` tunnel for time-indexed 3D skeleton/network analysis with loops, disconnected fragments, pruning, graph overlays, branch summaries, and anisotropic physical calibration. |
| `synthetic-colocalization-racc.json` | `VIPP synthetic colocalization` | Focused whole-image and ROI-masked RACC review: manual thresholds 43,970.51 / 48,073.03, 30,000 red-channel ROI, Magma index views, threshold/scatter review, and notes explaining the method, theta and source paper. Open as `racc-colocalization`. |
| `synthetic-colocalization-overlap.json` | `VIPP synthetic colocalization` | Whole-image and ROI-masked Costes overlays and Pearson/Manders metrics, plus a Boolean overlap-mask → 3D face-connected cleanup (20 voxels) → labeling → object-measurement branch. No RACC nodes; open as `colocalization-overlap`. |
| `synthetic-object-colocalization-association.json` | `VIPP synthetic colocalization` | Object-aware colocalization and association review path using named red/green channel tunnels: thresholded channel labels, object colocalization rows, label overlap, nearest-object distances, event localization, and merged morphology/colocalization tables. |
| `synthetic-deconvolution-rl-tv.json` | `VIPP synthetic deconvolution image` plus `VIPP synthetic measured PSF` | PSF-aware restoration review path with ordinary RL and RL-TV side by side at 25 iterations. RL-TV uses the conservative production-like `0.002` regularization; compare with zero before increasing it. |
| `synthetic-3d-deconvolution-rl-tv.json` | `VIPP synthetic fluorescence cells` plus `VIPP synthetic fluorescence PSF` | `deconvolution-3d`: restore the blurred, noisy cell-like structures using the known synthetic PSF. Ten 3D RL-TV iterations precede per-plane background subtraction and Gaussian smoothing. No external images, saved device timings or GPU required. |
| `synthetic-3d-rl-tv-comparison.json` | `VIPP synthetic 3D deconvolution volume` plus `VIPP synthetic 3D measured PSF` | `deconvolution-3d-compare`: the original compact comparison. A shared `float32` Preserve conversion feeds matched 25-iteration RL/RL-TV branches; filter epsilon is `1e-12` and TV regularization is `0.002`. |

## Validation Expectations

Tracking fixtures independently author moving spot positions and object geometry.
`test_tracking_examples.py` checks exact coordinates, frame populations, known
calibrated motion, gap accounting, crossing review, source immutability and
generated-Python output equality. The
[synthetic tracking record](../docs/tracking-synthetic-evidence.md) distinguishes
known unambiguous identities from deliberately ambiguous crossings.
`scripts/smoke_tracking_install.py` checks both packaged workflows without the
test suite or GUI, plus analytical previous-frame registration on both sides of
a middle anchor. These examples do not establish acquired-microscopy accuracy.

Detection fixtures are directly planted seeded patterns; construction coordinates
are stored in sample `detection_ground_truth` metadata before any matching.
`test_detection_examples.py` checks exact retained coordinates, missing/border
exclusion, calibrated positions, nearby-pair suppression, reproducible seeds,
round-trip/export execution and no automatic files. Regenerate paired JSON with
`scripts/generate_detection_examples.py`; the template's own match is not an
independent detection validation. User instructions live in the
[nightly detection guide](https://rensutheart.github.io/vipp-mkdocs/nightly/how-to/detect-patterns/).

The registration fixtures are independently evaluated continuous phantoms, not
images manufactured by the registration resampler. Their known physical
landmarks, measured errors and qualification limits are recorded in the
[synthetic registration evidence](../docs/registration-synthetic-qualification.md).
`test_registration_examples.py` exercises all three packaged graphs and
generated-Python execution; `scripts/generate_registration_examples.py`
regenerates both repository and packaged JSON copies. Calculating the examples
does not automatically save output files.

The standalone [validation/seeded-3d-watershed.json](validation/seeded-3d-watershed.json)
uses the bundled `VIPP synthetic volume` for the seeded 3D watershed acceptance
path. Open this file directly; it is separate from the packaged example chooser.
Its focused acceptance tests check volumetric execution and exported-Python
equality. The associated [validation record](../docs/evidence/seeded-segmentation/README.md)
also covers an analytical phantom and acquired mitochondrial volumes.

`synthetic-mesh-objects.json` is the manually authored **Mesh Objects, Colours &
Refinement** example (`mesh-objects`, under **3D Meshes**). It
retains the interactive node parameters and inspector profiles:
single-object extraction followed by splitting, Turbo triangle-count colours,
two smoothing iterations at strength 1, and a 10% simplification target at
aggressiveness 4. Its regression tests check the saved settings, five object IDs,
calibration and absence of automatic output files. Preserve its authored analysis
and display profiles when improving layout; the previous generator was removed.

The repository test suite loads and runs every workflow above. When adding a new
example workflow, also add:

- a deterministic bundled sample or a clearly documented existing sample;
- a row in this file;
- a focused assertion in `test_example_workflow.py` that checks the expected
  output type and at least one biologically meaningful invariant;
- a launcher shortcut when the workflow is meant for frequent manual review.

## Measurement Phase Examples

The current measurement/morphology phase is represented by:

- `red-channel-object-intensity-measurements.json`;
- `red-channel-merged-measurement-table.json`;
- `synthetic-measurement-summary.json`;
- `synthetic-derived-object-morphology.json`;
- `synthetic-3d-mesh-morphology.json`;
- `synthetic-skeleton-qc.json`;
- `synthetic-advanced-skeleton-network.json`;
- `synthetic-colocalization-racc.json`;
- `synthetic-colocalization-overlap.json`;
- `synthetic-object-colocalization-association.json`;
- `synthetic-deconvolution-rl-tv.json`;
- `synthetic-3d-deconvolution-rl-tv.json`;
- `synthetic-3d-rl-tv-comparison.json`;
- `synthetic-batch-provenance.json`.

Together these cover object morphology, intensity per object, table merging,
metadata annotation, grouped summaries, skeleton/network measurements, 3D mesh
morphology, first-pass pixel colocalization/RACC outputs with ROI-masked
variants, named channel tunnels, object-aware colocalization/association
tables, and 2D/3D PSF-aware Richardson-Lucy/RL-TV restoration.

The batch example is different from the layer-backed examples. VIPP generates
a portable directory containing two input collections, the workflow, config,
thin runner, exact ground truth, and an empty results folder. The input names
intentionally differ between folders to prove that pairing follows sorted
position. Its expected overlap object counts are 1, 2, and 0 across the three
items.

Graph tunnels in these examples are used as readability aids for reused sources:
`Red intensity` avoids long back-reference wires from a split channel, while
`Skeleton mask` avoids a dense fan-out from one binary skeleton mask into many
QC and measurement nodes. Dense examples also include saved graph notes and
selected-inspector metadata so manual review opens on a meaningful node.
