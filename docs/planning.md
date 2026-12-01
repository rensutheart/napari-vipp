# napari-vipp Active Roadmap

Last reviewed: 2026-09-30

This document is the concise source of truth for active product priorities and
release order. Delivered chronology and old qualification detail are preserved
in the [0.13 planning archive](planning-history-0.13.md) and
[changelog](../CHANGELOG.md). Concepts that are worth retaining but are not
committed to a release belong in [product ideas](product-ideas.md).

The batch variability, volume-crop, and large-image work below incorporates
early tester feedback from Tom Naber on
[pull request 13](https://github.com/rensutheart/napari-vipp/pull/13).

## Product Direction

[Feedback-driven microscopy acquisition](product-ideas.md#feedback-driven-microscopy-acquisition)
is a proposed research prototype. It would use a saved VIPP workflow to guide
the next microscope capture. First confirm the lab's ZEISS model and whether
it runs ZEN Black or Blue. Evident and Nikon are follow-up targets. The
prototype has no assigned release.

Approved 2026-10-24 follow-up adds true changed-package in-place updates;
Automatic may prefer an authenticated older managed installation without a
mandatory preliminary copy. Require no-copy first-use startup exclusion,
installed-aware dependency resolution, exact changed-file rollback/recovery,
closed-app warnings and disposable Windows tests. Replacement retains the
separate dependency-copy behavior; Fresh resolves an independent environment. See
[in-place implementation](inplace-installer-plan.md). No public release or
mutation of current installations is implied by private qualification.

Approved development, 2026-10-23: [incremental installer](incremental-installer-plan.md)
with incremental/fresh choice, lightweight initial checks and verified reusable
downloads (issue 85). Qualify both paths in disposable roots before building a
local development installer. No release/publication is authorized by this work;
preserve unfinished AI work and all existing installations during testing.
Include an explicit, backed-up Windows registration repair review for verified
same-installation stale entries; do not silently bypass update ownership checks.
The approved 2026-10-24 follow-up isolates **Open VIPP** from caller/frozen DLL
search state generically, without persistent PATH changes or GPU reinstallation;
qualify the rebuilt private installer against an already-owned disposable runtime.
Current UI follow-up presents separate Review/Installing stages and precise
dependency/cache wording; package-selection and explicit approval remain unchanged.
Follow-up polish adds a bordered stage strip and a stable method selector with
quiet read-only check feedback; it does not remove exact-selection rechecks.
The registration-only confirmation now separates concise scope/version facts
from full expandable technical changes, with cancellation as the default.
The next private progress follow-up shows six transactional phases separately
from true file/package/check counts, with a collapsed diagnostic log and no
fabricated subprocess percentage or time estimate. Keep copy/hash/rollback
semantics and installed environments unchanged during isolated qualification.
Follow-up UX work adds controller-recorded total elapsed time, a non-tab setup
breadcrumb and naturally ordered phase list, plus a larger manual-refresh
diagnostic snapshot so progress updates cannot move the reader's position.
Current follow-up unifies setup font/color/spacing roles and clear step arrows,
and fixes numeric development-version ordering without weakening downgrade or
ownership protection. Qualify privately without changing current installations.

Approved patch, 2026-10-23: publish **0.16.0a7** with only initial/open/recovery
source loading and the relative/absolute workflow-path setting. Keep unfinished
AI work separate. Follow the [a7 release plan](release-0.16.0a7-plan.md), normal
exact-main CI and changed-journey checks; use periodic follow-ups rather than
repeatedly polling long-running builds.

Previous approved release, 2026-10-22: the focused **0.16.0a6 performance alpha**
with responsive startup feedback, prepared splash lettering, post-interface
reader-library warming and bounded Windows installer file-lock retries.
Scientific algorithms, source interpretation, schemas and dependency pins stay
unchanged. Follow the [release plan](release-0.16.0a6-plan.md) and carry forward
only qualification whose inputs are unchanged; do not promise a fixed launch
time or a controlled cross-computer speedup.

Approved continuation, 2026-09-29: implement previous-frame registration,
time-aware detection and basic one-to-one object/spot tracking with read-only
trajectory review. Work is isolated on `feat/time-series-tracking`; local
Windows qualification is recorded, but this is not a release. See
[tracking implementation](tracking-implementation.md),
[time-series detection](time-detection-implementation.md) and
[issue 71](https://github.com/rensutheart/napari-vipp/issues/71).
Masked registration remains conditional on a concrete dataset need. Deformable
registration, lineage/division/fusion, editable points and GPU tracking remain
outside this approved slice.

Tracking scope decision, 2026-09-30: the current capability is sufficient for
now; do not expand this release into a TrackMate-style tracking package.
[Richer tracking and mitochondrial analysis](product-ideas.md#richer-tracking-and-mitochondrial-analysis)
preserves the future interest in morphology- and motion-aware linking,
trajectory/velocity analysis and organelle dynamics, without assigning a release
or authorizing further implementation.

Development update, 2026-09-28: registration, Apply Transform and Compare Images
shipped in 0.16.0a2. The next approved slice, **Template Match → Find Peaks**, is
implemented with a clean local Windows full-suite pass,
with fixed supplied template size/orientation, scalar YX/ZYX inputs, calibrated
source-centre coordinates, valid-score masks and read-only image/table inspection.
Find Peaks also accepts ordinary scalar intensity images. Native Linux/macOS,
minimum dependencies, large-volume memory/performance and acquired microscopy
accuracy remain unqualified; this is not a published release. See the
[detection contract](detection-implementation.md) and
[tracking issue](https://github.com/rensutheart/napari-vipp/issues/70).
Rotation/scale template banks, editable point workflows, new registration models
and inferential statistics are not part of this slice. Registration contracts and
analytical evidence remain in [implementation](registration-implementation.md)
and [qualification](registration-synthetic-qualification.md).

VIPP is a napari-native visual workflow builder for reproducible bioimage
analysis. The graph is the primary work surface: a user should be able to build,
inspect, tune, batch-run, export, and publish a workflow without losing the
relationship between pixels, source identity, semantic axes, calibration,
acquisition metadata, tables, and provenance.

The product is organized around complete scientific workflows rather than node
count or accelerator badges. A workflow should:

- retain the same scientific meaning across interactive, batch, generated
  Python/CLI, and export execution;
- run portably on CPU and use qualified accelerators only where their exact
  scientific and operational contracts pass;
- make source selection, analysis resolution, parameters, automatic decisions,
  fallbacks, and outputs reviewable; and
- produce enough structured evidence for another person to reproduce or audit
  the run.

The planned **0.16** scope combines
[registration, image comparison, and template matching](registration-and-template-matching-plan.md)
with [measurement plots and statistics](measurement-plots-and-statistics-plan.md).
The latter adds a focused results workflow, not a general statistical package:
two configurable nodes, explicit object/image/sample aggregation, batch-table
collection, editable plot pop-outs, and reproducible figure export. Statistics
stops at descriptive summaries: inferential tests, p-values, ANOVA,
significance labels and confidence intervals are outside 0.16 scope.
Model-backed segmentation, stitching,
advanced lineage tracking, AI-assisted graph authoring, and custom code remain possible future
directions. The [AI authoring plan](ai-assisted-authoring-plan.md) connects
description-driven workflows, AI-assisted custom-node creation with VIPP-owned
boilerplate, and eventual image-guided iterative tuning. It is future planning,
not an addition to the committed 0.16 scope. These ideas are recorded
in [product ideas](product-ideas.md) and do not displace the active source,
scale, interactivity, and reproducibility foundations below.

The proposed **0.17** direction is
[reproducibility and publication support](#planned-017-reproducibility-and-publication-support).
VIPP is intended for an eventual journal paper: retain primary references and
the evidence supporting each claim in the
[research and publication record](research-and-publication.md). Additional
study documentation must remain optional so simple analyses stay accessible.

## Current Baseline

### Post-0.16.0a1 CPU acceleration work

The [SimpleITK CPU qualification](simpleitk-cpu-qualification.md) is locally
complete. Exact CPU Median Filter acceleration and the independently qualified
registration implementation are integrated for 0.16.0a2. Existing GPU choices
remain unchanged. Rolling-ball background is not a median-based method, and
Gaussian/deconvolution changes require separate scientific review. See the
[combined readiness record](release-readiness-0.16.0a2.md) for remaining release gates.

The following baseline text records the earlier 0.15 planning context:

The published `0.15.0a5` is the released baseline. Its official
[GitHub prerelease](https://github.com/rensutheart/napari-vipp/releases/tag/v0.15.0a5),
checksum sidecars, [PyPI package](https://pypi.org/project/napari-vipp/0.15.0a5/),
and [numbered manual](https://rensutheart.github.io/vipp-mkdocs/0.15.0a5/)
identify that release. Batch measurement collection, Table Source, Plot Results
and the versioned descriptive Statistics work below are **unreleased after
0.15.0a5**, not capabilities of its numbered package. Affected evidence and
bounded carry-forward rules are recorded in the
[qualification baseline](release-qualification-baseline.md); a version change
alone does not qualify or invalidate a domain. The current line provides:

- SourceItem v1 through workflow schema 6, batch config 6, and manifest schema 6
  in a3/a4/a5 (manifest schema 5 in a2),
  with stable selected-item identity, reader evidence, source revision, axes,
  metadata, checkpoints, manifests, and exact implementation provenance;
- shared execution across interactive, batch, generated Python/CLI, and export;
- truthful contracts for the qualified ND2, LIF, CZI, OIR/OIB, VSI/IMS, and LSM
  reader routes, including actionable optional-reader failures;
- local OME-Zarr 0.4/0.5 lower-level presentation preview with level-0 analysis
  kept unchanged, plus one exact verified level-0 source-window path for a sole
  direct Crop Stack;
- reviewed numeric per-SourceItem batch overrides and retained Batch-workspace
  restore, activity, and overwrite-confirmation behavior;
- a four-stage batch workflow with per-item keep/overwrite choices, background
  checks, explicit preview, and readable result/failure reports;
- responsive connected-input inspection, sortable/exportable measurement
  tables, scalar/multichannel Intensity Histogram, and interactive plot pop-outs;
- decoded-memory preflight, truthful source-load progress and cancellation, and
  Windows setup capacity, phase, heartbeat, and log presentation;
- native CPU-only Apple Silicon and Intel installers, plus PySide6/PyQt6
  compatibility across napari 0.6 through 0.9 in the normal application UI;
- responsive Z/Y/X Crop Stack interaction, topology-aware Safe Node Bypass,
  and explicit batch Run/Bypass profiles;
- PSF/restoration, segmentation and cleanup, measurement, skeleton,
  colocalization, and spatial-association workflows; and
- a deliberately bounded CuPy/CuPyX CUDA catalogue, including binary Remove
  Outliers, basic object measurements, hybrid 3D mesh morphology, and
  already-skeletonized boolean skeleton analysis through the normal CUDA
  installation, with CPU as the portable scientific reference and fallback.

Important remaining limits are:

- scientific graph execution remains eager except for one strictly eligible
  direct local OME-Zarr Image Source to Crop Stack path, which can materialize
  only its exact verified level-0 window; lower pyramid levels remain
  presentation-only;
- presentation preview is limited to local OME-Zarr 0.4/0.5 image and label
  groups; remote stores, HCS traversal, and IMS pyramid preview remain deferred;
- native LIF, CZI, OIR, OIB, and LSM pixels remain eager, and Bio-Formats-backed
  VSI/IMS still requires optional Java and codec prerequisites;
- per-sample overrides are numeric scalars rather than expressions, selectors,
  topology changes, or semantic-axis iteration;
- accelerator qualification remains limited to the exact published runtime,
  device, operation, dtype, dimensionality, and parameter regions; and
- validation and platform qualification remain uneven outside the exact
  published CPU and reviewed CUDA regions.

## Active Release Order

The **0.16.0a1** candidate delivers measurement collection, descriptive Statistics,
Plot Results and Results Workspace, together with the qualified, bounded
CellProfiler compartment/Propagation implementations. It includes descriptive
node names and cross-workflow results navigation. Registration, image comparison
and template matching remain later 0.16 slices, not prerequisites for this alpha.
The candidate is not published: installer/native compatibility, final-main CI,
immutable artifact checks and user acceptance still gate publication.

The released `0.15.0a1` consolidates the batch, inspector, measurement, and
workflow-interface overhaul. The released `0.15.0a2` adds batteries-included
readers, quiet update discovery, clearer display/search/inspector controls,
threshold ranges, explicit intensity inversion, convex hulls and object-aware
3D mesh workflows. The released `0.15.0a3` adds verified batch resume, reviewed
reproducibility packages and original-input checks, label boundaries and filter
diagnostics, broader RL GPU execution with advisories, and desktop/workflow
presentation fixes. The narrow `0.15.0a4` release improves wire routing and
histogram overlap visibility. Released `0.15.0a5` adds guided examples,
Colocalization Mask, single-launcher desktop/update changes and presentation
repairs; see the [changelog](../CHANGELOG.md).
Qualification and publication follow the iterative-alpha
[release runbook](release-runbook.md), with the complete tag-to-tag delta and
unchanged-domain carry-forward declared in the
[qualification baseline](release-qualification-baseline.md).

User acceptance of a3's end-to-end workflow and startup presentation remains
historical evidence, not an independent output-equivalence claim. Each release
still requires passing exact-final-main CI and its own immutable artifact
identities. The a4 presentation-only scope does not require replaying unchanged
GPU or installer lifecycle matrices.

The next planned feature series is **0.16: alignment and measurement results**.
See the [registration/comparison/detection scope](#planned-016-registration-image-comparison-and-template-matching)
and the [measurement plots/statistics scope](#planned-016-measurement-plots-and-statistics).
Collection, initial plotting and descriptive Statistics are implemented but
unreleased. The approved Results Workspace combines their interfaces while
keeping the descriptive-only boundary. This is not a version bump
or a release date. Existing correctness and qualification gates remain mandatory. The
implementation records below retain their original 0.14 and 0.13 versions.

After 0.16, tentatively target the reproducibility and publication additions
below for **0.17**. This is a planning direction, not an implemented capability,
release date, or requirement to expand 0.16.

### Delivered in 0.15.0a2: 3D surface output

The **3D Meshes** category includes mask/label surface
creation, object IDs and measurement colours, combine/split/filter controls,
explicit smoothing/simplification, and calibrated OBJ/3MF publication through
the inspector, batch and generated Python. **Measure 3D Mesh Morphology**
measures supplied triangles per object without remeshing. The bundled
**Mesh Objects, Colours & Refinement** workflow exercises the connected path.
See the [implementation contract](object-mesh-morphology-plan.md#object-aware-mesh-workflow-unreleased).
Geometric union, external measurement-table colouring, repair and print
qualification remain separate future work; input geometry is never changed.

### Delivered in 0.15.0a2: batteries-included file readers

- [x] Include native CZI, Leica, ND2/legacy codecs and Olympus readers in base
  plugin dependencies and the managed desktop recipes.
- [x] Put collapsed reader checks and missing-reader setup in Image Source,
  with explicit package review and close-before-install handling.
- [x] Record native installed-PKG qualification on Apple Silicon and Intel for
  a2, including pinned reader pixels/metadata, mesh export and startup; see the
  [a2 evidence](release-qualification-baseline.md#refreshed-behavioral-evidence).
  This does not qualify a3's changed desktop launch and installer presentation.

The [reader implementation and qualification record](update-and-reader-plan.md)
defines the exact packages, optional Bio-Formats boundary and safety limits.

### Delivered Record: `0.13.0a9` Correctness Rollup

The released a9 alpha closed four urgent correctness and diagnostics gaps found
with real 0.13 workflows: immediate QYX-to-ZYX Gaussian inspector propagation
([#43](https://github.com/rensutheart/napari-vipp/issues/43)), explicit verified
volumetric skeletonization
([#44](https://github.com/rensutheart/napari-vipp/issues/44)), actionable GPU
VRAM admission errors
([#45](https://github.com/rensutheart/napari-vipp/issues/45)), and stable sibling
measurement caches for Merge Tables
([#46](https://github.com/rensutheart/napari-vipp/issues/46)). These repairs were
release-blocking because they affect scientific dimensionality, graph
executability, or users' ability to act safely on a failed calculation. The
release also preserved reviewed downstream GPU eligibility across intervening
CPU-only nodes when Prefer GPU is selected. These fixes did not expand the
SourceItem feature scope described below.

Small changes should land as independent, reviewable pull requests. A release
does not wait for every item in a cycle when a coherent, useful subset is ready.
Unchanged installer, GPU, schema, and UI evidence carries forward according to
the [qualification baseline](release-qualification-baseline.md).

### Delivered Record: `0.13.0a8` Interactive GPU And Correctness Stabilization

The a8 work closes the thumbnail-integrity, responsive-parameter-tuning,
truthful GPU/optimizer, named-axis, and contained correctness slices below.
Their detailed contracts remain here as the delivered record. Final a8
qualification covered their union; new source-loading and installer feature work
moves to `0.14.0a1`, with security or data-loss defects remaining exceptions.

Delivered dependency order:

1. concise thumbnail presentation and backend provenance;
2. atomic final-thumbnail publication;
3. interaction telemetry, device selection, and presentation scheduling;
4. bounded host-input float32 GPU thumbnail statistics, followed by measured
   resident-output reuse through a shared execution seam; and
5. evidence-justified cross-run scientific residency.

Optimizer fixes `#31` then `#32` and Rescale Axes `#33` are included in a8.
Responsive Volume Crop did not ship and is retained as a post-a1 follow-up; it
must not delay SourceItem work merely because it remains useful.

Items with disjoint ownership may proceed in parallel, but later work must use
the generation, provenance, and measurement contracts established earlier.

#### 0.13-A. Thumbnail Presentation Integrity ([#28](https://github.com/rensutheart/napari-vipp/issues/28), [#30](https://github.com/rensutheart/napari-vipp/issues/30))

Goal: a preview update must never show a provisional white/intermediate image or
fill the application status bar with technical provenance.

Implementation contract:

- keep the last complete thumbnail until a replacement image and its final
  contrast limits are both ready;
- use a per-node generation keyed by output identity and render settings, and
  publish exactly once only if that generation is still current;
- show an intentional loading state only when a node has no prior thumbnail;
- retain the old image on cancellation, failure, or stale completion;
- separate a short badge, a bounded one-sentence status summary, structured full
  details, and complete accessibility text;
- put only the summary in the one-line status bar and keep wrapped technical
  detail in an inspector/details surface; and
- identify this as **thumbnail contrast** computation, not the scientific node
  backend. Show Auto crossover information only when it actually selected the
  backend.

Acceptance:

- delayed, failed, cancelled, and out-of-order statistics jobs never replace a
  newer or previously valid thumbnail;
- first-load and cached-result states are visually and accessibly distinct;
- the longest ordinary summary remains readable in a narrow normal window; and
- CPU, Prefer GPU, scan-free masks, cached-policy mismatch, and actual fallback
  states have concise truthful labels.

Ordinary cross-platform Qt tests are sufficient; no real-GPU gate is required
unless accelerator behavior itself changes.

#### 0.13-B. Predictable GPU Tuning And Device Control ([#27](https://github.com/rensutheart/napari-vipp/issues/27))

Goal: repeated parameter edits should have explainable latency and use the
selected qualifying GPU consistently when that is beneficial.

Current evidence found the same underlying parameter-specialization pattern in
the originally reported Subtract Background Ball-size path and in Gaussian and
Median tuning. The historical Subtract Background provider compiled a new
CuPyX erosion specialization for each unseen footprint radius; Gaussian and
Median likewise specialized on radius or footprint size. The promoted
radius/size-independent kernels remove those repeated compile cliffs while
preserving their reviewed result contracts. The remaining evidence-led
residency decision is complete below; measured transfer time did not justify
cross-run scientific GPU residency.
The released a8 slice carries provider-neutral device observations
through detached pipeline results and adds explicit, bounded interaction
reports for standard scientific parameter controls. Those reports distinguish
invalidation, the actual debounce, worker queue and result-delivery delay,
scientific execution, thumbnail-statistics queue and execution, rendering,
final publication, and superseded generations. Pre-device observations now
separate graph restoration, cache preparation, workload preparation,
accelerator setup, runtime/library probing, compute planning, and device-plan
construction. They retain run-correlated runtime, device, implementation,
transfer, and synchronization spans without entering workflow or scientific
identity.

The final single-device RTX 5090 evidence matrix is now complete for the
standard scientific-control path. A per-workflow-session selector carries one
explicit qualified runtime/device through scientific and thumbnail requests
without entering workflow JSON. Device plans are fingerprint-bound to that
request, explicit devices must be reported by the provider, supplied
capability snapshots must describe the same device, and every completed GPU
observation now records terminal private-pool memory while the exact device
lease is still held. Specialized composite/source/presentation controls remain
outside the interaction reporter until their commit boundaries can be timed
exactly. Provider-internal compilation remains honestly included in operation
time when the provider exposes no separate boundary. A protected non-default
multi-GPU run remains conditional on access to a host with two qualified CUDA
devices; the single-GPU path fails closed rather than silently retargeting.

Ordered parameter-specialization follow-up:

1. **Completed:** Rolling-Ball Background and Subtract Background now share a
   radius-independent CuPy kernel whose compiled program does not change for
   each authored radius;
2. **Completed:** Median Filter now uses a size-independent CuPy radix kernel
   whose compiled program does not change for each supported odd kernel size;
3. **Completed:** a manifest-locked production sweep now varies and revisits
   every authored parameter or admitted branch across 14 directly executable
   GPU implementations, delegates RL and RL-TV to their multi-input sweep, and
   records the two fixed-profile measurement implementations explicitly. The
   2026-08-20 RTX 5090 run completed 122 production steps with the exact
   requested backends, full cleanup, no fallback, and no parameter-specific
   cliff signal;
4. **Completed:** the dedicated Richardson-Lucy and Richardson-Lucy TV sweep
   now varies and revisits PSF dimensions in 2D and 3D, changes iteration and
   TV-strength parameters, and pairs every GPU result with the authoritative
   CPU parity gate. The 2026-08-20 RTX 5090 run passed all four groups with no
   fallback, cleanup failure, parity failure, or avoidable PSF-shape stall; and
5. **Completed bounded host-input slice:** float32 Percentile and Min-max
   thumbnail statistics now use exact fixed-workspace CuPy radix reductions;
   the resident-output reuse slice remains in 0.13-C.

All five items shipped in `0.13.0a8`.
Parameter-sweep timing remains machine-local diagnostic evidence rather than a
new per-release performance gate.

Implementation proceeds in measured phases:

1. **Implemented for standard scientific controls:** record invalidation,
   debounce, graph/cache/workload preparation, accelerator setup,
   runtime/library probing, compute planning, device-plan construction,
   scientific and presentation queueing, host-to-device transfer, compute,
   synchronization, device-to-host transfer, thumbnail work, rendering,
   publication, and discarded-generation time;
2. **Implemented:** a new scientific edit pre-empts queued presentation work,
   cancels obsolete work once, and publishes only the newest generation;
3. **Implemented, non-default multi-GPU hardware validation conditional:** enumerate
   qualifying devices, allow explicit per-workflow-session selection through
   the existing `device_id` contract, and display requested provider/device,
   actual per-node backend/device, and host/device boundaries; and
4. **Completed evidence decision:** do not add cross-run scientific residency;
   synchronized revisits measured only about 0.015-0.016 s of combined
   scientific transfer, while exact owned-revision source-context reuse removes
   the repeated preparation hash safely.

Fake clocks, two-device adapters, request fingerprints, and transfer counters
cover ordinary CI. The 2026-08-21 protected RTX 5090 matrix used an explicit
`cuda:0` selection and retained these machine-local artifacts:

- historical provider comparison:
  `D:\Temp\vipp-issue27-historical-radius-compile-baseline-20260821.json`
  (`SHA-256 49542130A12DC1C1567E6843A482BBC1AD404B6C6ED4332E23F30A9F1EEA9ED8`);
- exact bundled sample:
  `D:\Temp\vipp-issue27-ui-exact-owned-revision-final-20260821.json`
  (`SHA-256 6B5C3C3293CB4D592AA2386C9749A6C3284EFC8CD875C5DFC916184A43B5B21D`);
- 108 MiB bounded stack:
  `D:\Temp\vipp-issue27-ui-bounded-owned-revision-final-20260821.json`
  (`SHA-256 F20D81E824A08AD2C6FB45474C5AA2AEA8AA69B6C16CC0B23D877D2BDAAA1BE3`);
- 432 MiB resident-thumbnail stack:
  `D:\Temp\vipp-issue27-ui-resident-owned-revision-final-20260821.json`
  (`SHA-256 575C3E68433F5DFB8DC3BD35D53553965EC56A31A45E70EBAB13DA03E40BA206`);
  and
- separately synchronized 108 MiB diagnostic:
  `D:\Temp\vipp-issue27-ui-bounded-synchronized-owned-revision-final-20260821.json`
  (`SHA-256 F908BC86AE46B8CE7EAE8DB318601EB8DECB08EF39AC3C9F79ECD0DA58739B09`).

Every accepted GPU run selected `cuda-cupy/cuda:0`, retained exact CPU
dtype/shape/byte parity, used known-byte H2D and D2H with no fallback, and
reported zero terminal live/reserved private-pool bytes. Each fresh artifact
records all 137 production package Python files plus the harness, policy,
workflow, and project anchors (141 files total) under source-tree digest
`5cb9a53ffee8efa15f502d39df0e2fbbebf4eb3a3ccc2855b19d9fdd53cf6b9f`.
The evidence distinguishes explicit `cuda:0` affinity from real multi-device
validation, which was not performed on this one-GPU host. The large profiles
also superseded a signalled target-node execution, observed typed clean
cancellation, and immediately published a successful reuse run. Warm medians
were about 0.491 s for the small sample (CPU 0.387 s), 0.927 s for the 108 MiB
stack (CPU 5.773 s), and 1.728 s for the 432 MiB resident stack (CPU 11.390 s).
The resident path returned six exact thumbnail-statistics observations with
zero logical input upload. Synchronized 108 MiB evidence measured about
0.117-0.134 s of target device operation and 0.0151-0.0157 s of combined
scientific H2D and D2H on representative revisits, so cross-run scientific
residency is not justified by the measured transfer saving. Exact source
scientific-context reuse removes the repeated source-byte hash only for the
same accepted, read-only, VIPP-owned revision and cached output object. From
the second same-process warm edit onward, after the reusable source output was
accepted, later Prefer-GPU preparation measured roughly 0.02-0.04 s.
Any revision, source binding, metadata, state, mutability, or provenance
mismatch fails closed to a fresh exact hash. External Task Manager or
integrated-GPU activity remains compositor evidence, not a VIPP execution
claim.

The historical comparison uses the genuine pre-fix provider source from
commit `91a05a9`, the same bundled Subtract Background input, and separate
empty CuPy disk caches. Previously unseen Ball radii took a median 1.287 s in
the provider while revisits took 0.0155 s, reproducing an 83x intermittent
specialization cliff before any UI overhead. The current radius-independent
provider took 0.0133 s for both unseen values and revisits (96.8x faster for
unseen radii), with identical output hashes at every compared radius. This
provider-only baseline is paired with the complete current edit-to-publication
matrix above; it is not mislabeled as a historical UI trace that did not exist.

#### 0.13-C. Policy-Accurate Float32 Thumbnail Statistics ([#29](https://github.com/rensutheart/napari-vipp/issues/29))

Goal: common `float32` image outputs can use qualified GPU thumbnail statistics
under Prefer GPU without stale CPU decisions being presented as current.

Current status: the host-input and measured resident-output slices are
implemented and qualified. The ordinary worker continues to record its one
logical host-to-device upload. Under Prefer GPU, one warm, selected, retained
`float32` image output of at least 128 MiB can instead be scanned through a
synchronous non-retaining hook before its existing scientific device scope is
released. Small, cold, CPU, fallback, unretained, and non-selected outputs stay
on the established asynchronous and pre-emptible worker path.

Implementation contract:

- separate the current requested policy from the policy, runtime, provider,
  device, and algorithm that produced reusable cached limits;
- reuse exact numeric limits where safe, but label a policy-mismatched cached
  result as cached rather than as a fresh fallback;
- add bounded CuPy percentile and min/max paths for `float32`, matching the CPU
  contract for finite/non-finite values, channel axes, interpolation, empty and
  constant inputs, signed zero, and extreme values;
- add a synchronous, non-retaining execution hook that can consume a compatible
  resident GPU output without a device-to-host then host-to-device round trip;
- measure the host-only path explicitly when no resident allocation is
  available, rather than assuming a new upload is interactively beneficial;
- define workspace estimates, memory caps, cancellation boundaries, fallback,
  and zero-residue pool cleanup; and
- benchmark cold and warm behavior before changing Auto crossover policy.

Acceptance uses CPU golden cases and fake adapters in ordinary CI. Qualified
hardware must record parity, cold/warm timing, transfer bytes, cancellation, and
terminal cleanup for the startup workflow and a representative
Convert Dtype -> Subtract Background -> Gaussian -> Otsu workflow. The mode
matrix proves CPU labels fresh results as CPU rather than fallback, Prefer GPU
uses the qualified GPU path for the three compatible float outputs, and Otsu is
reported as scan-free. Thumbnail statistics must never change scientific arrays
or results.

The 2026-08-20 RTX 5090 host-input qualification passed all 26 protected
provider cases after cancellation cleanup, with exact CPU parity and zero
terminal private allocations. Fresh-process calibration at 2, 32, and 128 MiB
kept exact parity; cold calls were about 1.0-1.1 seconds while warm calls were
about 0.008, 0.024, and 0.079 seconds. The measured warm crossover was 32 MiB,
so the existing 512 MiB cold and 32 MiB warm Auto thresholds remain unchanged.
The exact 576 KiB Convert Dtype -> Subtract Background -> Gaussian -> Otsu
workflow then reported GPU float32 statistics for all three image outputs with
no fallback, while the boolean Otsu mask remained correctly scan-free.

The resident comparison then measured the same exact Percentile contract at 2,
32, 128, and 512 MiB. Avoiding the redundant upload saved about 0.6, 5.1, 24.8,
and 92.0 ms respectively (roughly 18-27% of the host-input provider body).
This supports a conservative 128 MiB resident threshold; it does not change
the 32 MiB warm Auto-selection threshold. The hook runs after the required
scientific device-to-host result transfer, returns only immutable host limits
and bounded transfer facts, and is excluded from scientific timing history.
Recoverable presentation failures remain soft misses, cancellation propagates,
and any scratch-cleanup failure is fatal and quarantines accelerator work. The
resident provider matrix proves zero logical input upload, bitwise CPU parity,
no borrowed alias or release, and zero terminal residue on every healthy exit.
These results complete the technical acceptance for #29 without claiming that
VIPP keeps scientific arrays resident between separate calculations.

#### 0.13-D. Optimizer Integrity ([#31](https://github.com/rensutheart/napari-vipp/issues/31), [#32](https://github.com/rensutheart/napari-vipp/issues/32))

Goal: Find fastest can optimize the scientific graph without executing output
writers and never treats CPU execution as proof for a requested GPU assignment.

Retained writer handling is complete for #31:

- requested retained IDs remain in optimizer identity and staleness checks;
- private execution and validation derive an effective scientific retention
  set containing only safe nodes;
- connected and disconnected Batch Output or Save Image nodes remain in the
  live workflow but stay outside the detached benchmark graph;
- during benchmark, cancellation, failure, or a no-change result, writers never
  execute or create artifacts, and the optimizer does not mutate the live
  graph, cached outputs, parameters, compute preferences, or provenance;
- an explicit accepted **Apply** action continues to change only the intended
  compute preferences and leaves scientific parameters and topology unchanged;
  and
- unknown-node validation occurs before writer filtering rather than silently
  filtering malformed requests.

Assignment integrity and review handling are implemented for #32:

- exact same-shape/same-dtype planning projections for Rescale Intensity and
  Unsharp Mask close the two host-operation gaps in the reported
  Gaussian/Otsu/Remove Small Objects workflow without executing either CPU
  kernel during planning;
- every private validation run attests requested, planned, device-segment, and
  actual implementation identity before any numerical comparison;
- a non-current, unlocked implementation that cannot execute as requested is
  excluded once and the remaining graph is solved again under the original
  deadline, allowing unrelated improvements to continue;
- current or locked assignment mismatches remain fatal, and strict provenance
  means a CPU result can never validate a requested GPU implementation;
- after exact backend attestation, a genuine small numerical difference can be
  offered for expert review: discrete outputs require at most 0.1% differing
  values, while floating outputs require both normalized RMSE and normalized
  maximum error at or below 0.1%; comparison metrics use bounded chunks for
  large or strided outputs; and
- review is never automatic. The dialog reports per-output counts and errors,
  requires an explicit acceptance checkbox, binds that acceptance to the exact
  proposal digest, and rechecks the normal workflow/input identity before
  Apply. Structural, dtype, shape, non-finite-class, and larger differences
  remain hard failures. Review does not promote a provider, relax its declared
  parity policy, or authorize CPU/GPU cache sharing.

User-facing failure text distinguishes assignment/planning disagreement from a
numerical parity failure and identifies the stage that diverged. Native
`uint16` Otsu must not receive an unnecessary dtype-conversion suggestion.

Tests cover connected and disconnected writers, every cache-retention mode,
absence of output files, cancellation/failure atomicity, fresh/cached/opaque
upstream states, staged assignment divergence, bounded re-solving, conservative
near-parity review, and the multi-node Gaussian/Otsu/morphology chain. Native
`uint16` Otsu receives no unnecessary dtype-conversion suggestion. `#32` also
has qualified real-GPU coverage for the reported Subtract Background → Rescale
Intensity → Convert float32 → Gaussian → Unsharp → Otsu → Remove Small Objects
corridor: the exact Gaussian/Otsu/Remove GPU identities were planned and
executed without fallback, Gaussian passed its production tolerance, both masks
were bitwise exact, and private GPU memory cleaned successfully.

#### 0.13-E. Named-Axis Correction ([#33](https://github.com/rensutheart/napari-vipp/issues/33))

Goal: common named Y/X inputs work safely in Rescale Axes without weakening the
axis contract for ambiguous data.

**Implemented:** Rescale Axes now resolves unique carried Y/X names at inferred
confidence under one persistent inspector warning. When either output size
changes, the reviewed inferred Y/X plane is recorded explicitly in output
provenance, while Q/T/C and inferred Z remain untouched. Nontrivial inferred or
missing Z requests still require an explicit declaration, and exact no-ops
preserve every confidence value.

- accept carried, unambiguous named Y/X axes with inferred confidence under one
  visible warning;
- leave an unknown leading axis such as Q untouched;
- require an explicit mapping before nontrivial unresolved Z scaling;
- allow a true identity/no-op without an axis error; and
- do not promote unrelated inferred metadata merely because shape changed.

Tests cover QYX, ZYX, TCZYX, reordered axes, images/masks/labels, metadata
confidence/history, workflow restore, export, and batch. This contained bug fix
shipped independently of the optional crop follow-up.

#### Delivered `0.13.0a8` Qualification Boundary

- Run focused ordinary CI for presentation, optimizer-writer, and axis/crop
  changes.
- Run protected real-GPU evidence only when GPU selection, implementations,
  transfers, residency, or strict assignment validation changes.
- Do not repeat installer lifecycle qualification when installer code and its
  dependencies are unchanged.
- Run the complete cross-platform suite once on the integrated release
  candidate rather than after every small documentation or UI pull request.
- Describe measured performance as machine-local unless more than one reviewed
  hardware class supports a broader claim.

### Delivered Record: `0.14.0a2` macOS Installer And Cross-Qt Compatibility

This focused alpha gives non-command-line macOS users separate offline Apple
Silicon and Intel PKGs. Each package installs a current-user CPU environment
and creates a normal `VIPP.app`. The release also corrects PySide6 compatibility
in dialogs, rendered previews, menu lifetime, and delayed Qt callbacks while
retaining PyQt6 behavior. Both the Windows executable and macOS packages remain
explicitly unsigned convenience installers with checksum-first instructions.

The scientific, source, workflow/schema, and GPU contracts are unchanged from
`0.14.0a1`. Qualification therefore focuses on PyQt6/PySide6 behavior, native
Cocoa launch and clean shutdown, exact-wheel offline packaging, and install/
launch checks on both Mac architectures. Existing scientific and Windows
transactional-lifecycle evidence carries forward under the release baseline.

### Delivered Record: `0.14.0a1` Source-Aware Loading And Per-Sample Batch Alpha

The first 0.14 alpha targets three connected source-aware outcomes:

1. durable SourceItem identity;
2. pyramid-aware source loading and presentation preview;
3. typed per-sample batch parameters.

Release scope:

- SourceItem v1 is implemented across interactive persistence, workflow schema
  5, batch config/manifest schema 4, generated execution, replay, export,
  checkpoints, and provenance, with legacy-read and deterministic migration
  coverage;
- claimed microscope readers share their bounded inspection/read metadata,
  Olympus OIB now passes its authoritative CZYX contract, multifile VSI/ETS and
  OIF companion trees participate in source revision, and optional Java/
  Bio-Formats failures are actionable;
- local OME-Zarr 0.4/0.5 lower-level presentation preview is implemented with
  exact level labelling, label semantics, requested-axis/region slicing,
  observable I/O, cancellation, and unchanged level-0 analysis;
- typed numeric per-SourceItem batch overrides are implemented with visible
  inheritance, detached effective workflows, strict preflight, and shared
  execution/provenance resolution; and
- source loads have decoded-memory preflight, truthful progress, cooperative
  cancellation, and stale-generation protection.

Release qualification covers the integrated suite, the strict verified-cache
corpus profile in the qualified optional-reader environment, final
version/documentation consistency, and exact-tag packages plus the
release-specific installer. This roadmap records the required scope without
asserting an external gate result.

The shared acceptance inputs are frozen in the
[public data corpus](public-data-corpus.md). Its manifest predeclares the
formats, dtypes, axes, item structures, licences, hashes, and objective
per-sample cases used below; ordinary CI remains network-free.

Corpus revision `0.14.0a1-v4` extends the focused vendor tier across Nikon ND2,
Leica LIF, Zeiss CZI/LSM, Olympus OIR/OIB/VSI, and Imaris IMS. Every original is
explicitly licensed, hash-pinned, and opened through VIPP only from a verified
opt-in cache. The new files reach native `oirfile`, `oiffile`, and `tifffile`
paths as well as the Java/Bio-Formats fallback and a multifile VSI/ETS layout.
The audit exposed requirements beyond metadata. The release preserves the
bounded scientific subset, preflights Bio-Formats/Java failures, keeps OIB
pixels and ImageState on authoritative CZYX, binds multifile companions into
source revision, records eager/large-reader capabilities truthfully, and
resolves the same item across execution surfaces. The detailed implementation,
format matrix, qualification gates, and deferrals are in the
[`0.14.0a1` Source-Aware Loading Record](source-aware-loading-0.14.0a1.md).
Revision v4 preserves v3 byte-for-byte and corrects one predeclared LIF
expectation: the reader's ALEXA dye-coordinate names are channel identity,
while Green/Red/Blue in the Leica XML are display LUT colors.

The source-aware outcomes form one coherent user story: select a scientific item
once, see a useful preview before the exact full-resolution snapshot is ready,
and apply reviewed item-specific batch parameters. The a1 preview improves time
to first display; exact background
verification and level-0 materialization still complete before scientific
execution.

Delivered implementation sequence:

1. define SourceItem v1, canonical identity, reader adapters, legacy migration,
   and compatibility goldens;
2. propagate the record through interactive persistence, batch planning/naming,
   manifests, generated execution, replay, export, and provenance;
3. add the OME-Zarr early presentation-preview worker on the stable identity and
   generation contracts established by SourceItem and 0.13-A;
4. add the typed batch-override schema, resolver, execution/provenance path, and
   workspace table on the propagated identity;
5. finish with one integration example containing multiple source items, two
   effective thresholds, and a pyramid preview whose level differs visibly from
   the unchanged full-resolution analysis level.

Installer issue [#42](https://github.com/rensutheart/napari-vipp/issues/42) is
integrated into `0.14.0a1` as a focused final package. It does not alter the
source-aware dependency order; focused presentation acceptance is part of the
a1 qualification scope.

#### 0.14-A. Immutable SourceItem Identity

Goal: distinguish the source container from the scientific item selected inside
it, and carry that same identity through every execution surface.

The first supported item kinds are ordinary images, series/scenes, NPZ members,
and OME-Zarr image or label groups. Plate/well/field and semantic-axis iteration
remain later extensions. Level 0 is the explicit scientific analysis selection
for a1; a presentation pyramid level is recorded separately and never changes
the SourceItem's scientific selection.

Implementation contract:

- define a frozen, serializable logical selector and resolved identity with
  separate container URI/format, item key/index/name/kind, and observed content-
  revision proof; changing bytes invalidates the proof without silently
  retargeting the authored logical selector;
- record deterministic reader key, shape, dtype, axes, scale, and available
  level/capability metadata without materializing pixels during inspection;
- resolve saved selection by stable key with a documented legacy-index fallback;
  missing, duplicate, or mismatched items fail visibly rather than silently
  selecting a replacement;
- use the same canonical item document in interactive Image Source,
  `SourcePayload`, batch rows, names, collision handling, manifests,
  checkpoints, generated runners, replay, export, and provenance;
- keep public identities privacy-safe and keep container revision separate from
  item selection; and
- migrate existing workflow and batch documents without inventing scene, group,
  axis, or calibration meaning. Preserve compatibility properties during the
  transition.

SourceItem owns schema v1. The expected integration bumps are workflow schema 5,
batch config 4, and manifest/item record 4. Continue reading immutable workflow
v4, batch v1-v3, and manifest v3 fixtures; migrate legacy `series_index`
deterministically, reject unknown future versions, and write only the new
canonical representation.

Acceptance:

- two items in one container always receive different stable identities;
- save/reopen selects the same item when inspection order changes;
- source revision invalidates stale identity and cache proof;
- old schemas remain CPU-safe, save/reopen/re-save deterministically, and retain
  scientific hash behavior where meaning is unchanged;
- TIFF/NPZ/OME-Zarr multi-item fixtures agree across inspector, interactive,
  batch, generated execution, filenames, manifests, and provenance; and
- inspection remains pixel-lazy, optional readers remain optional imports, and
  public provenance contains no private absolute path.

#### 0.14-B. Pyramid-Aware Loading And Preview

Goal: show a useful large-image preview quickly while keeping scientific
analysis resolution explicit and unchanged.

Implementation contract:

- attach reader capabilities to SourceItem inspection, including declared
  levels, scale transforms, chunk shape, preview-level reads, exact region
  reads, and lazy support;
- model presentation preview separately from the canonical analysis payload;
- start with local OME-Zarr and select the coarsest declared level that still
  satisfies the requested display detail, slicing required T/Z/C and Y/X chunks
  before compute;
- label the result `Preview level N - analysis remains full resolution` and
  never place a lossy preview into the graph, scientific cache, full-stack
  statistics, or output provenance as analysis data;
- generation-key and cancel preview/refinement work, retain the previous valid
  preview until replacement, and close tasks/handles on source change, tab
  close, or cancellation;
- give exact verification and level-0 materialization the same generation and
  cancellation ownership, so a superseded source stops I/O, releases handles
  and buffers, and cannot continue consuming full-source RAM in the background;
- permit a display-only provisional preview while exact container verification
  completes, but publish the scientific source only after identity/revision
  checks pass; and
- add IMS pyramid support only after its adapter proves level enumeration,
  transforms, and cheap reads on controlled real files.

Acceptance measures time to first preview, bytes read, peak RAM, cancellation,
stale-source rejection, cache bounds, and analysis-result parity. Preview level
and analysis level must remain visibly and structurally distinct. Record initial
preview I/O separately from the still-required complete verification and level-0
load. Fixtures prove that a lower OME-Zarr level is read without computing level
0 for the preview, its coordinate transform is applied correctly, a label-group
preview keeps label semantics without intensity-statistics leakage, and a
single-level or unsupported reader falls back without making a false pyramid or
region-read claim.

Direct full-resolution Crop ROI pushdown is the committed follow-up specified
below, not hidden a1 scope.

#### 0.14-C. Per-Sample Batch Parameters

Goal: let a saved batch use reviewed parameter values for individual SourceItems
without mutating the base workflow or encoding scientific decisions in filename
expressions.

First coherent slice:

- rows use a stable composite batch-item key made from each varying source node
  ID and its logical SourceItem selector, never the revision-bound proof,
  ordinal batch ID, filename alone, or series display name; every observed
  source revision is bound separately to the plan and item evidence;
- columns are explicitly selected authored scientific scalar parameters and a
  blank cell inherits the saved workflow value. Exclude Image Source paths and
  item selectors, Save/Batch Output destinations, `_vipp_` or derived fields,
  compute/manual/cache controls, and topology;
- store exact typed values and validate them through the target node's normal
  workflow/scientific parameter contract before any item runs; UI range hints
  do not silently become a stricter second execution contract;
- begin with numeric scalar parameters needed for cases such as per-sample
  manual thresholds; exclude Python expressions, substring rules, topology
  changes, and arbitrary code;
- reject missing nodes/parameters, duplicate override rows, and an authored row
  that resolves to zero or multiple planned items. A newly discovered item with
  no override row visibly inherits workflow defaults; removed, renamed, or
  re-paired items leave a stale authored row and stop preflight;
- resolve each item against a detached effective workflow without mutating the
  live or saved base workflow;
- use the same resolver in representative preview, full batch, saved batch
  runner, and its CLI execution; and
- store the normalized authored override table and config hash in the batch
  config. During planning derive each effective workflow digest and record it
  with requested/effective overrides and observed source revisions in the plan,
  manifest, checkpoint, and item provenance. Those facts become the refusal
  boundary when verified automatic resume is implemented later.

Acceptance covers standalone files, multiple series in one container, and rows
with multiple varying source bindings; reorder, added-item default inheritance,
removed/renamed stale rows, and changed multi-source pairing; distinct
thresholds producing distinct expected outputs; preview/batch/saved-runner/CLI
parity; config and effective hash changes; checkpoint evidence; and unchanged
base-workflow state. CSV import/export may follow after the typed core and UI are
stable.

#### 0.14-D. Installer Capacity And Activity ([#42](https://github.com/rensutheart/napari-vipp/issues/42))

Goal: keep a healthy long Windows installation visibly active and make its
storage requirements plain and actionable. This is the canonical scope that
absorbed the older wording-only draft in
[pull request #25](https://github.com/rensutheart/napari-vipp/pull/25).

Status: implemented in `0.14.0a1`; focused installer-presentation checks are
part of the release qualification scope.

- Before confirmation, show route-specific approximate download, installed, and
  peak temporary-disk requirements. State the CUDA safety minimum as at least
  15 GiB of free disk space on the installation drive, without referring to
  VRAM, and retain the separate temporary-files/installer-record requirement.
- During apply, show the named phase, elapsed time, and byte progress only when
  trustworthy; otherwise use indeterminate activity plus periodic still-working
  updates.
- Keep the latest concrete activity and detailed log easy to reach, and
  distinguish slow progress from a stalled or failed operation.
- Preserve transactional install, rollback, repair, cancellation, and recovery
  behavior.

Acceptance covers size formatting, CPU/CUDA estimates, phase transitions,
indeterminate progress, stale-activity/stall messaging, direct readiness
wording, and unchanged transactional behavior.

#### 0.14.0a1 Release Boundary And Non-Goals

The release contains the truthful reader contract, SourceItem identity,
pyramid-aware OME-Zarr presentation, and numeric per-sample parameters. Its
qualification scope includes focused package acceptance, integrated
compatibility, and the strict cached-corpus gates. This milestone does not imply
completion of:

- arbitrary conditional branches or filename expressions;
- full operation-level lazy/chunked execution;
- remote stores, plate/well/field traversal, or semantic-axis batch iteration;
- scientific progressive outputs;
- arbitrary per-node or per-item topology changes; or
- general branch-aware ROI-union planning; or
- a general toolbar, inspector, or Batch-workspace density redesign, retained
  as an exploratory [product idea](product-ideas.md#workspace-density-and-action-hierarchy).

Those items require later evidence or remain in [product ideas](product-ideas.md).

### Delivered In `0.14.0a3`

#### napari 0.9 Viewer-Model Compatibility — Delivered In `0.14.0a3`

Goal: adopt napari 0.9's public viewer organization and automatic dimension
labels without dropping the declared `napari>=0.6` support range or allowing
presentation-only layers to change the viewer's semantic context.

This compatibility milestone ships in `0.14.0a3`. The audit found no reason
for a broad ViewerModel rewrite, so it uses small
feature-detected seams rather than napari-version branches:

- CI now qualifies the oldest declared boundary (`napari==0.6.0`), exact
  `napari==0.9.0`, and the latest resolvable supported napari. Each lane
  validates the manifest and runs import/start-close plus focused real-viewer
  integration. This is a bounded boundary matrix rather than an expensive full
  version × OS × Qt product.
- PyQt6 is exercised on Windows/Linux, while the native macOS route exercises
  PySide6, matching napari's macOS packaging direction. The normal UI remains
  binding-neutral through `qtpy`; the declared `napari>=0.6` and `npe2` lower
  bounds are unchanged.
- Documentation capture now prefers `viewer.scene.camera` and falls back to
  `viewer.camera`. Native Qt-window discovery prefers parent traversal from an
  owned widget or napari's exposed Qt viewer, with one bounded legacy fallback
  retained solely for older supported napari versions.
- Newly created and reused generated Image and Labels layers receive
  VIPP-carried axis names when napari supports them. Label count matches the
  displayed layer rank, a trailing RGB/RGBA component axis is excluded, and
  the selected scientific presentation layer controls viewer labels. Hidden or
  provisional source previews cannot win that priority.
- Focused coverage includes scalar Image/Labels creation and reuse, RGB/RGBA,
  split-channel presentation, hidden source previews, camera preservation, the
  feature-detected Qt-window seam, and application start/close under the
  qualified bindings.

All axis-label propagation is presentation-only. This milestone changes no
workflow schema, scientific result, provenance, installer scientific payload,
or CPU/GPU contract.

#### Responsive Volume Crop — Delivered In `0.14.0a3`

Implementation for [issue #50](https://github.com/rensutheart/napari-vipp/issues/50)
ships in `0.14.0a3`. It remains independent of `#33`. Crop Stack is now a
discoverable volume ROI tool without recalculating
on every drag event:

- The existing operation and old workflows are preserved while persisted
  nonnegative `z_start` and `z_end` crop margins remove samples from the leading
  and trailing ends of an explicitly named Z axis.
- Old workflows default both new parameters to zero.
- The controls appear only when metadata contains explicit Z or the user has
  authored an exact axis mapping; inferred QYX is never treated as Z.
- T/C axes remain intact, every cropped axis retains at least one sample, and
  physical origins, history, and output-size summaries update together.
- Dragging draws an immediate constant-size full-rank crop box and current-slice
  outline over the cached display rather than constructing a zero-filled image.
- Draft values remain presentation-only during interaction, then commit as one
  undoable scientific edit on release or after roughly 300-500 ms idle.
- A pending draft flushes before Calculate, Calculate all, any Run or execution
  snapshot, save, export, batch start, tab change, or close.

Automated coverage includes ZYX, TCZYX, noncanonical explicit layouts, rejection
of inferred QYX, images/masks/labels, physical origins, old-workflow migration,
save/reopen/export/batch parity, rapid drag events, one committed calculation,
undo/redo, durable-boundary flushing, and stale/cancelled completion. The
bundled `responsive-crop` workflow supplies the numbered manual acceptance path.

#### Safe Node Bypass And Batch Execution Profiles — Delivered In `0.14.0a3`

The first complete slice ships in `0.14.0a3`. It lets users compare workflows and omit
preview-only preparation without deleting or rewiring nodes or hiding a
scientific change.

- Authored **Run / Bypass** is now inherited topology-aware behavior rather than
  a per-operation allow-list. A callable node with one fixed output may splice
  its actual input port 0 to every current consumer when all consumer input
  contracts accept that type. This live compatibility proof, rather than a
  generic type-preservation flag, also handles normally type-changing nodes.
- Multi-input operations forward only their named first/main input; RL and RL-TV
  therefore forward intensity and ignore PSF. Exclude sources, Save/Batch
  Output, multi/dynamic-output operations (including Split Channels), unsafe
  downstream splices, and unused terminal nodes from entering Bypass. Retain a
  way to clear an existing bypass even after topology changes.
- Bypass state is persisted and scientifically hashed, is undoable, and invalidates
  the node and descendants when changed.
- Input data, metadata, and device residency are aliased to output without calling the
  operation or forcing a host transfer. Record `bypassed` provenance and exclude
  the node from optimizer timing.
- Keep behavior identical across interactive, batch, generated Python/CLI,
  export, CPU, and supported-GPU execution surfaces.
- Keep the interactive control compact: reviewed nodes expose one **Bypass
  node** checkbox alongside the existing inspector checkboxes, with the exact
  alias contract explained by its tooltip. A bypassed card retains its
  **Bypassed** badge, fades behind active nodes, gains a prominent dotted
  outline, and shows a subtle non-interactive input-to-output line. These cues
  make the transparent execution path recognizable without adding inspector
  clutter. The same checkable **Bypass node** action is available from the
  node's context menu.
- Keep bypassed cards useful for authoring: when the normal inputs are available,
  the image thumbnail is a presentation-only **would-run** result using the
  stored parameters. Crop keeps its bounded lightweight evaluator; other nodes
  reuse their reviewed operation path. Preview absence or failure is non-fatal.
  Every hypothetical preview remains outside scientific outputs, cache identity,
  timing, provenance, export, and batch execution. Card shape, axes, dtype, and
  other output metadata continue to describe the real forwarded main input.

The Batch workspace now supplies an explicit whole-batch execution-profile
override with **Use workflow / Run / Bypass**. It is persisted separately,
applied to detached effective workflows, and recorded in item/manifest
provenance without mutating authored graph intent. Per-item bypass may later
reuse the typed per-sample resolver; batch-only behavior must never be an
invisible intrinsic node setting.

The current batch contract deliberately keeps every authored Image Source in
sample pairing even when an effective multi-input bypass ignores that source
scientifically. A later optimization may avoid decoding pixels for an inactive
secondary binding and label it explicitly in the manifest, but it must retain
source identity/revision evidence and must not silently change pairing, batch
IDs, or the behavior of a profile returned to Run.

#### Exact Source-Window Pushdown And Low-RAM Crop Repair — Delivered In `0.14.0a3`

The first exact direct-Crop slice ships in `0.14.0a3`. It avoids decoding pixels that a visible
Crop Stack will discard while keeping the authored graph and Crop result
equivalent to eager execution.

- The local OME-Zarr 0.4/0.5 reader can slice an exact level-0 region before
  materialization. Pushdown is used only for one ordinary output-0 to input-0
  `Image Source -> Crop Stack` edge when Crop is the source's sole consumer and
  sole input, neither endpoint is connected through a tunnel, Crop is not
  bypassed, and its nonzero geometry is fixed by explicit Y/X and optional Z
  semantics. Every T, C, and other non-cropped axis remains complete.
- Image Source retains the complete logical source shape and immutable
  SourceItem identity. Crop consumes the reader-verified window, remains a
  visible authored node, and preserves the same output bytes, ImageState,
  shifted physical origin, operation history, scientific/cache identity, and
  provenance as the eager `full read -> Crop Stack` path.
- The read identity binds source revision, SourceItem, series/item selector,
  full source shape and dtype, exact bounds, axis declaration, reader key and
  reader version. Source and item evidence is verified before and after the
  read; a stale ROI or identity cannot be coerced into a full image.
- Pushdown saves level-0 pixel decoding and allocation, not the current pinned
  SourceItem safety pass: VIPP still hashes/verifies the complete local
  container before and after the read, with progress. Very large stores may
  therefore remain I/O-bound even when their retained pixel window is small.
- Interactive execution, batch execution, and generated Python/export use the
  same strict planner and record the exact source-window identity. When any
  proof is missing, stale, branched, tunneled, bypassed, ambiguous, or
  unsupported, VIPP uses the ordinary complete read only if its normal memory
  preflight permits it. It never advertises a partial result as a complete
  source.
- If a complete source does not fit the safe host-RAM budget and an exact local
  read can be proven, Image Source explains the decoded requirement and offers
  **Add fitted Crop Stack** (or **Fit existing Crop Stack**). Accepting the
  action inserts or updates one visible Crop Stack as one undoable edit, using
  a conservative centred, full-rank starting window that retains every time and
  channel position. The proposal is deliberately content-agnostic, must be
  reviewed scientifically, and does not promise that downstream operations
  will fit. VIPP does not modify the graph without that explicit action.
- Automatic repair is disabled when a branch or output tunnel still requires
  the full source, when the existing Crop is bypassed, when the reader lacks an
  exact-region contract, or when axis/source evidence is insufficient. In an
  unsafe fallback case VIPP returns to actionable RAM preflight rather than
  attempting a hidden full allocation.

Automated parity covers the reader contract, planner refusals, ordinary and
windowed execution, batch manifests, generated execution, metadata, and source
identity. For manual acceptance, run
[`scripts/generate_source_window_acceptance.py`](../scripts/generate_source_window_acceptance.py)
to create `build/manual-acceptance/source-window-pushdown/`. Its crop-free
workflow and sparse OME-Zarr advertise a 64 GiB decoded ZYX source while keeping
the on-disk fixture small; the four workflow notes test the RAM hint, one-click
graph repair, exact pixels, persistence, Undo, and unsafe-topology refusal.

IMS, BioIO, TIFF, remote stores, branch-aware ROI unions, content-aware crop
selection, and general lazy/chunked operation execution remain outside this
slice. Those readers need controlled real-file evidence before VIPP can claim
exact scientific region reads.

#### Selective Lazy And Chunked Scientific Execution

- Declare each operation as combinations of view-only, lazy-safe, blockwise,
  halo/boundary-dependent, global-reduction, eager-only, memory-heavy, and
  scale-aware.
- Start with exact slice/channel/crop/reorder views and simple pointwise
  operations. Filters require halo parity; thresholds may require a global pass;
  connected components, watershed, and similar operations remain global until
  an exact chunk-boundary contract exists.
- Explain estimated materialization before an eager-only node allocates a very
  large source.
- Reuse batch cancellation/checkpoint semantics for source and chunk workers,
  and require deterministic fingerprints, bounded caches, atomic writes, and
  truthful CPU/GPU transfer accounting.

#### Reproducibility, Resume, And Validation Packs

- Implemented first version, unreleased after 0.15.0a2:
  [reviewed reproducibility-package export](reproducibility-package.md) combines
  a readable report, portable workflow/batch settings, shared-executor runner,
  software records and redacted evidence views. Source images and result files
  are excluded; sharing review is required. Refinement of report wording and
  presentation remains open to user feedback. This is not environment recreation
  or a cross-machine batch-resume mechanism.
- Implemented, unreleased after 0.15.0a2: [verified interrupted-batch resume](verified-batch-resume.md)
  checks schemas, effective per-item intent, exact input/output contents,
  software/runtime and destinations before reusing whole completed items.
  Partial-item recovery, relocated runs and cross-version resume remain deferred.
- Maintain compatibility goldens for released workflow, batch, manifest,
  provenance, and generated-runner schemas.
- Continue publication-grade validation packs for watershed, colocalization,
  object association, skeleton/network topology, real PSFs/deconvolution,
  microscope metadata, interrupted batch, and OME-Zarr round-tripping.

## Planned 0.16: Registration, Image Comparison, And Template Matching

**Superseded delivery order (2026-09-22):** reusable transforms, pairwise and
whole-volume fixed-reference time-series translation, rigid, affine, and Compare
Images are implemented in development. Final validation remains a release gate.
Template/detection nodes, previous-frame chaining and nonrigid work are deferred.
The following original proposal is retained as historical planning context;
[registration implementation](registration-implementation.md) is authoritative.

The [detailed implementation proposal](registration-and-template-matching-plan.md)
defines the alignment/detection part of **0.16**. The goal is to align images, assess
the result, and find template-like structures in explicit 2D/3D data. This is
planning only; no implementation or alpha release date is claimed.

Core delivery order:

1. A versioned transform output and coordinate/grid contract, then **Estimate
   Translation** and **Apply Transform** for reviewable 2D/3D alignment.
2. **Compare Images** with SSIM, correlation, RMSE, and optional PSNR in an
   exportable metrics table. Before/after measurements use the same valid
   region and settings; similarity is supporting evidence, not registration
   confidence. See the [metric contract](registration-and-template-matching-plan.md#compare-images-similarity-and-quality-evidence).
3. **Template Match** and **Find Peaks** for score maps, detection tables,
   and inspector overlays, separate from registration and segmentation.

**Not core release gates:** Estimate Drift is a stretch candidate. Rigid/affine
estimators, mutual-information comparisons, mask/landmark validation metrics,
and full SSIM maps are follow-ups. Non-rigid registration, stitching, and
tracking remain separate longer-horizon work.

The core uses existing SciPy/scikit-image dependencies. Alpha milestones may
ship complete workflows incrementally, with explicit spatial axes, label-safe
interpolation, truthful diagnostics, headless/batch/export parity, known-answer
2D/3D examples, and concise illustrated vipp-mkdocs tutorials. Next action:
confirm representative alignment/detection data and open an implementation
issue before coding. Source, memory, and reproducibility priorities still apply.

## Planned 0.16: Measurement Plots And Statistics

The [approved results scope](measurement-plots-and-statistics-plan.md) provides
a self-contained way to explore measurements and export figures. It
complements the alignment scope above. The
[measurement collection foundation](measurement-collection.md) and initial
Plot Results implementation and descriptive Statistics are unreleased after
0.15.0a5. The [Statistics contract](statistics.md) fixes the versioned
calculation and migration behavior. The approved Results Workspace combines
their existing controls without introducing new analysis methods. This is
not a version bump.

- **Plot Results:** table input, configurable plot families/fields, a preview,
  and an editable nonmodal pop-out sharing the inspector's saved settings.
  Export PNG/TIFF and SVG/PDF at explicit dimensions, with headless parity.
  Numeric axes offer Auto or custom major tick intervals, with matching grid
  spacing and count-axis integer safeguards.
- **Statistics:** expand **Summarize Measurements** in place, keeping operation
  ID `summarize_measurements`. Summarize objects, image means or sample means
  with explicit equal-image/equal-object weighting. Version 2 records counts,
  exclusions and methods; version 1 preserves saved and direct-call behavior
  until explicit upgrade. Keep both nodes under **Measurements -> Tables**.
- **Results Workspace:** one nonmodal Data/Summary/Plots window opened from
  an existing table or results node. Keep controls beside their current table
  or figure, with explicit original-measurement versus summary-table plot
  inputs. Adding a summary or plot creates an ordinary graph node; editing
  the same node in any view stays synchronized. Opening or browsing creates
  no hidden analysis, and different nodes retain independent recipes. Keep
  source merging/collection upstream, view-only search/column visibility
  separate from analysis, and existing table/figure export contracts intact.
- **Across-image results:** explicitly collect and annotate batch measurement
  tables with image, condition, and independent-sample identities. Existing
  Merge Tables is not a batch-row collector. Per-image and post-batch analyses
  must remain distinguishable and reproducible. The initial implementation
  verifies recorded table outputs, reviews missing/excluded/empty items, and
  exports CSV/TSV or an Excel workbook directly, with image-summary records.
  Saving a typed `.vipp-results.json` dataset and opening it through **Table
  Source** are separate, optional steps that reuse existing table tools
  without adding plots or inference.
- **Scientific guardrails:** never confuse cell counts with independent
  replicates; declare aggregation, retain units, expose exclusions, and keep
  missing/empty observations distinct from zero. No inferential tests,
  p-values, ANOVA, significance labels or confidence intervals in 0.16.

Stop at the approved descriptive boundary. Any later inference discussion
requires a deliberate new decision; no test-menu phase is promised. No new
heavyweight statistics library is needed. Review the selectors and qualify
interactive, batch, workflow-reopen, generated-Python and export behavior.

## Planned 0.17: Reproducibility And Publication Support

Planning decision: 2026-09-17. Tentatively target these additions for 0.17,
building on the 0.16 collection, descriptive Statistics and Plot Results work.
The intended outcome is better documented and independently checkable analysis
with a straightforward path for users who only need simple processing.

The motivating reference is Marcotti, Gerontogianni, Kelly and Barry (2026),
*Practical statistics for bioimage analysis - a guide to experimental design
and data interpretation*, [doi:10.1242/jcs.264367](https://doi.org/10.1242/jcs.264367),
and its [companion repository](https://github.com/FrancisCrickInstitute/Enhancing-Reproducibility).
The [publication record](research-and-publication.md) retains the full citation,
reviewed code revision, interpretation and limits for the eventual VIPP paper.
Cite the primary work for its concepts and the exact software/data revisions
when adapting examples; external references do not validate VIPP's outputs.

### Optional documentation must not block processing

Experimental context, control descriptions, exclusion reasons, reviewer details
and publication notes are optional. Users must be able to run simple analyses,
collect results, save workflows and export tables, figures or reproducibility
packages without completing a study-design form or supplying these explanations.
Missing optional information must not introduce a blocking dialog, mandatory
acknowledgement, disabled action or requirement to invent a justification.

Record an omission explicitly and neutrally as **"User did not specify"** in
the relevant report or inventory field, for example **"Exclusion reason: User
did not specify"**. Preserve the actual inclusion/exclusion decision and all
automatically available execution evidence. Do not infer a reason, replace an
unknown with "none", or treat missing documentation as a processing failure.
Offer unobtrusive opportunities to add context later; completeness is descriptive,
not a pass/fail score or a prerequisite for successful processing.

This optionality concerns explanatory documentation. Inputs mathematically
required by a selected calculation still apply: sample aggregation needs a
sample identity, while ordinary object-level analysis does not. Do not invent
identities or silently change the requested calculation. Existing input-integrity,
type, axis, numerical and file-publication checks retain their normal meaning;
an omitted explanation must not be confused with an invalid calculation.

### Proposed additions

- **Optional experimental context:** extend existing annotations with what a
  sample represents, image-to-sample relationships, experimental repeat or
  acquisition batch, control roles and the primary measurement. Distinguish
  experimental batches from VIPP processing runs. Authored labels document a
  design; they do not establish biological independence.
- **Optional exclusion rationale:** add per-item scientific reasons and optional
  criterion references or decision details to the existing collection inventory.
  Retain missing, failed, empty and deliberately excluded items as distinct.
  A reason may remain unspecified without preventing collection or export.
- **Descriptive superplots:** show individual observations with sample summaries,
  stable authored repeat identities and explicit object/image/sample counts.
  Record aggregation and weighting; do not imply that cells are independent
  experimental repeats or that matching colours establish pairing.
- **Worked external-analysis handoff:** provide a reviewed example carrying VIPP
  measurements, units, identities, inventory and recipe references into an
  adapted companion notebook. Keep exploratory sampling-stability work external
  initially; document sampling units, actual counts, seeds and band definitions.
- **Independent rerun evidence:** prepare a public frozen workflow/data example,
  reconstructable environment and original outputs for another person to rerun
  on a second machine. Define exact comparisons and numerical tolerances before
  comparison, record deviations and cite the resulting evidence. This is a
  project/publication evaluation, not a prerequisite for ordinary user runs.

These additions preserve the descriptive scope. Inferential tests, automatic
test selection, confidence intervals and statistical adequacy thresholds are
not implied by assigning this work to 0.17. Keep recipe preservation, verified
inputs, recorded execution, demonstrated output agreement and biological
validation as separate claims, each tied to its actual evidence.

Acceptance should include a workflow with every optional documentation field
left blank that still processes and exports successfully, preserving omissions
as unspecified. Also verify that adding explanatory notes does not change
calculations, identities used for aggregation or inclusion decisions; authored
context and omissions survive save/reopen and relevant exports. A selected
calculation that lacks an essential input must still explain that specific
problem without demanding unrelated study documentation.

## Proposed execution interoperability with Nextflow

Prototype an optional Nextflow wrapper for a saved VIPP workflow. Author and
inspect the graph in VIPP, then use its version-matched headless Python export
to execute one complete graph per independent sample. Use a small segmentation
and measurement example with a pinned CPU environment. A sample can be one
stack or an explicitly paired set of inputs, such as a light/electron microscopy
pair. Bind inputs by stable sample ID and declare masks or labels, measurement
tables, and VIPP provenance as task outputs. Keep Nextflow's task trace beside
VIPP's scientific execution record.

Compare the wrapper's outputs with VIPP Batch on the same fixtures. Verify
that resuming after interruption reuses completed tasks and that changing one
sample invalidates its task and any dependent summaries. Qualify one Linux
local run first. Add a Slurm profile and assess GPU scheduling if a real
cluster workload needs them. Keep each VIPP graph in one task so it can retain
intermediate arrays and eligible GPU stages within its own executor.

VIPP Batch remains the built-in route for workstation runs. Nextflow is an
optional external runner for scheduling independent samples across workers and
combining VIPP with other command-line tools. Each task still needs enough
memory for its sample. If the example proves useful, package it for WorkflowHub
alongside the editable VIPP graph. The pilot has no assigned release.

- [Nextflow task execution](https://docs.seqera.io/nextflow/executor)
- [Nextflow caching and resume](https://docs.seqera.io/nextflow/cache-and-resume)
- [WorkflowHub registration](https://about.workflowhub.eu/docs/registering_workflows/adding-files/)

## Future Direction: AI-Assisted Nodes And Workflows

The [staged proposal](ai-assisted-authoring-plan.md) records the 2026-09-10
request to let users describe workflows and create their own nodes without
hand-writing VIPP integration code. Users could supply natural-language goals,
example snippets, inputs/outputs, and parameters; a cloud model drafts the
operation while VIPP supplies trusted templates, validation, and a reviewable
node-installation flow.

Begin by assembling existing nodes, then introduce reusable custom-node
packages after their trust/runtime contracts are ready. Later stages inspect
selected images and measurements, adjust parameters, add/reconnect nodes,
and arrange layouts. The long-term aim is a bounded self-iteration loop with
user-approved objectives, data access, budgets, checkpoints, and stop rules.

Generated code is not automatically trustworthy, and visual improvement is
not proof of scientific correctness. Require cloud opt-in, isolated validation,
reversible edits, and exact saved implementations/decisions so accepted
workflows can be rerun without the model. This remains a longer-horizon product
direction with no release assignment; it does not displace current 0.16 work.

## 0.15 Correctness Follow-Ups

### Binary Threshold: Cutoff And Range Selection

- [x] Implemented locally after `0.15.0a1`: Binary Threshold exposes
  **Foreground: Above / Below**. Above uses strict `>` and remains the default
  for old workflows; Below uses strict `<`. Equality and NaN are background in
  both modes. The inspector explains the comparison and retains the draggable
  cutoff. The authored choice participates in scientific identity and follows
  the shared workflow, batch, generated Python, and supported GPU paths.
  Regression coverage includes threshold equality, signed zero, non-finite
  pixels, explicit RGB luma, old-workflow defaults, persistence, and undo/redo.
- [x] Added **In range / Outside range** with finite ordered low/high limits,
  paired sliders and histogram guides. In range includes endpoints; Outside
  range excludes them; both keep NaN as background. CPU/CuPy parity, range GPU
  workspace, workflow/export/batch behavior, and mode-dependent inspector
  controls have regression coverage.

## Continuous Product And Release Gates

These gates apply proportionately to every change:

- **Scientific meaning:** exact inputs, parameters, axes, calibration, output
  type, metadata, and tolerances are declared. A convenience or performance
  feature cannot silently change analysis resolution or population.
- **Compatibility:** persisted behavior has migration and immutable old-schema
  coverage. A migration must not invent source items, axes, calibration, or
  parameters.
- **Execution truth:** planned and actual CPU/GPU decisions, fallback, transfer,
  cancellation, cleanup, and provenance agree across interactive, batch,
  generated, and export routes.
- **Responsive publication:** asynchronous work is generation-owned; stale,
  cancelled, provisional, or failed work cannot replace a newer valid result.
- **Privacy and recovery:** identities and support artifacts avoid private
  absolute paths; writes are bounded, atomic where practical, and recoverable.
- **Impact-based qualification:** focused tests run for every change; protected
  GPU, installer lifecycle, schema migration, or extensive UI evidence reruns
  only when that domain changes. A complete cross-platform suite runs once on a
  release candidate.

Accelerator convenience remains conservative. VIPP may offer **Add conversion**
only for the reviewed `uint8`/`uint16` to `float32` conversion with
`Scaling = Preserve`. The visible result says **GPU eligible**, not that GPU use
is a guarantee. VIPP must never silently insert casts, reorder pixels, rewrite
scientific parameters, or manufacture axis/calibration meaning to enter an
accelerator region.

## Beta And 1.0 Readiness

A beta candidate should have:

- stable SourceItem, workflow, batch, manifest, and provenance migration;
- a named CPU/GPU/platform support matrix and clean installation evidence;
- canonical workflows with publication-facing validation packs;
- predictable cancellation, checkpoint recovery, and automatic batch resume;
- explicit large-data preview, analysis-resolution, and materialization
  behavior;
- reproducibility-package export; and
- novice-facing workflow health that remains transparent about every scientific
  assumption or persisted automatic change.

## Governing References

- [architecture.md](architecture.md): runtime, data model, persistence, and
  known seams.
- [Public manual](https://rensutheart.github.io/vipp-mkdocs/nightly/): user-facing
  tasks and reference; [documentation ownership](documentation.md) defines the split.
- [OME architecture](ome-io-plan.md), the manual's
  [I/O reference](https://rensutheart.github.io/vipp-mkdocs/nightly/reference/import-export/),
  and [memory reference](https://rensutheart.github.io/vipp-mkdocs/nightly/reference/cache-memory/):
  source, I/O, and eager/lazy boundaries.
- [gpu-production-implementation-plan.md](gpu-production-implementation-plan.md)
  and [durable-gpu-execution.md](durable-gpu-execution.md): detailed accelerator
  admission and cross-surface execution contracts.
- [desktop-startup-and-installer-plan.md](desktop-startup-and-installer-plan.md):
  installer and launcher architecture.
- [Node roadmap](node-roadmap.md) lists future nodes in implementation order.
- [research-and-publication.md](research-and-publication.md) and validation
  reports: evidence boundaries and publication-facing results.

## Planning Rules

- Prefer a complete, documented, tested workflow over isolated nodes.
- Measure GPU value by end-to-end behavior, not raw kernel speed or badge count.
- Keep source identity, semantic axes, calibration, analysis resolution, and
  acquisition metadata explicit.
- Keep graph and batch behavior serializable, migratable, and reproducible.
- Present one actionable problem at a time and explain every persisted automatic
  change.
- Put completed engineering detail in release notes or implementation records,
  not back into this active roadmap.
- Put uncommitted possibilities in [product ideas](product-ideas.md) until they
  have a user outcome, owner, dependency boundary, and acceptance contract.
