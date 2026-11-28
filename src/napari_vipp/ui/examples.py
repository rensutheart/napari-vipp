"""Example workflow registry and resource lookup helpers."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from .example_guidance import EXAMPLE_GUIDANCE_BY_ID, ExampleGuidance

# The synthetic inspector graph cannot manufacture an authored batch-results
# file. This source is covered by dedicated collection/save/reopen tests instead.
EXHAUSTIVE_EXTERNAL_SOURCE_IDS = frozenset({"table_source"})


@dataclass(frozen=True)
class ExampleWorkflowSpec:
    id: str
    category: str
    title: str
    filename: str
    samples: tuple[str, ...]
    description: str
    generated_batch_demo: bool = False
    guidance: ExampleGuidance | None = None


EXAMPLE_WORKFLOWS: tuple[ExampleWorkflowSpec, ...] = (
    ExampleWorkflowSpec(
        "review-channels-2d",
        "Image Review",
        "Linked Red and Green Channel Review",
        "synthetic-image-review-channels-2d.json",
        ("VIPP review 2D red intensity", "VIPP review 2D green intensity"),
        "Compare aligned scalar channels in linked panes or an additive overlay; "
        "adjust their display contrast independently without changing pixels.",
    ),
    ExampleWorkflowSpec(
        "review-mask-3d",
        "Image Review",
        "3D Intensity and Mask Review",
        "synthetic-image-review-mask-3d.json",
        ("VIPP review 3D intensity", "VIPP review 3D mask"),
        "Review a calibrated anisotropic volume beside its Boolean construction "
        "mask; compare intensity alone with intensity plus transparent overlay.",
    ),
    ExampleWorkflowSpec(
        "review-labels-time-series",
        "Image Review",
        "Time-series Intensity and Label Review",
        "synthetic-image-review-labels-time-series.json",
        ("VIPP review time-series intensity", "VIPP review time-series labels"),
        "Navigate four aligned labelled volumes with synchronized time, slices "
        "and camera while retaining categorical object IDs.",
    ),
    ExampleWorkflowSpec(
        "review-rgb-index-3d",
        "Image Review",
        "3D RGB and Synthetic Index Review",
        "synthetic-image-review-rgb-index-3d.json",
        ("VIPP review 3D RGB composite", "VIPP review 3D synthetic index"),
        "Compare an explicitly declared RGB volume with a colour-mapped 0–1 "
        "phantom index. The index is synthetic and is not a RACC calculation.",
    ),
    ExampleWorkflowSpec(
        "tracking-spots-2d",
        "Tracking",
        "2D Spots, Missing Frame and Crossing Review",
        "synthetic-tracking-spots-2d.json",
        ("VIPP synthetic 2D spot tracking",),
        "Detect four moving spots across seven frames, retain an empty frame, "
        "and review a crossing where position alone cannot establish identity.",
    ),
    ExampleWorkflowSpec(
        "tracking-labels-3d",
        "Tracking",
        "Anisotropic 3D Object Trajectories",
        "synthetic-tracking-labels-3d.json",
        ("VIPP synthetic 3D label tracking",),
        "Segment each synthetic frame, measure frame-local label IDs and link "
        "three known centroids with a gap, a new appearance and physical units.",
    ),
    ExampleWorkflowSpec(
        "template-detection-2d",
        "Detection & Peaks",
        "Repeated 2D Pattern Detection",
        "synthetic-template-detection-2d.json",
        ("VIPP synthetic 2D template detection",),
        "Crop one asymmetric pattern, match its fixed size and orientation, "
        "then inspect five known detection centers and their correlation scores.",
    ),
    ExampleWorkflowSpec(
        "template-detection-3d",
        "Detection & Peaks",
        "Anisotropic 3D Pattern Detection",
        "synthetic-template-detection-3d.json",
        ("VIPP synthetic 3D template detection",),
        "Find four known volumetric patterns with unequal Z/Y/X spacing; "
        "compare physical separation, clipped borders and an absent site.",
    ),
    ExampleWorkflowSpec(
        "registration-translation",
        "Registration & Alignment",
        "Subpixel 2D Registration",
        "synthetic-registration-translation.json",
        (
            "VIPP registration 2D translation reference",
            "VIPP registration 2D translation moving",
        ),
        "Recover a known fractional-pixel displacement, apply the reusable "
        "transform, and inspect the valid coverage mask and alignment diagnostics.",
    ),
    ExampleWorkflowSpec(
        "registration-rigid-3d",
        "Registration & Alignment",
        "Anisotropic 3D Rigid Registration",
        "synthetic-registration-rigid-3d.json",
        (
            "VIPP registration 3D rigid reference",
            "VIPP registration 3D rigid moving",
        ),
        "Align a true 3D volume with rotation and translation in physical space. "
        "The synthetic voxels have unequal Z, Y and X spacing and a nonzero origin.",
    ),
    ExampleWorkflowSpec(
        "registration-time-series",
        "Registration & Alignment",
        "Whole-volume XYZ Drift Correction",
        "synthetic-registration-time-series.json",
        (
            "VIPP registration XYZ drift time series",
            "VIPP registration XYZ drift labels",
        ),
        "Estimate one XYZ transform for each of six timepoints from one channel, "
        "then apply the same motion to both channels and companion object labels.",
    ),
    ExampleWorkflowSpec(
        "exhaustive-inspector",
        "Comprehensive Review",
        "Exhaustive Inspector Showcase",
        "exhaustive-inspector-showcase.json",
        (
            "VIPP synthetic time-lapse multichannel",
            "VIPP synthetic volume",
            "VIPP synthetic colocalization",
            "VIPP synthetic threshold gallery",
            "VIPP synthetic skeleton network",
            "VIPP synthetic 3D deconvolution volume",
            "VIPP synthetic 3D measured PSF",
            "VIPP synthetic deconvolution image",
            "VIPP registration 2D translation moving",
            "VIPP registration 2D translation reference",
            "VIPP synthetic 2D template detection",
            "VIPP synthetic 2D spot tracking",
        ),
        "Inspect image and measurement tools in one twelve-lane workflow with "
        "representative synthetic inputs, curated tunnels, canvas notes, "
        "and saved inspector display settings. Table Source is reviewed "
        "separately using collected batch measurements.",
    ),
    ExampleWorkflowSpec(
        "graph-authoring",
        "Graph Authoring & Editing",
        "Graph Editing Acceptance Check",
        "graph-authoring-acceptance.json",
        ("VIPP synthetic object morphology",),
        "Follow numbered canvas notes to check inserting a node before a shared "
        "tunnel, copying settings, copying a connected node group, group movement, "
        "one-step undo/redo, and a qualified GPU dtype repair.",
    ),
    ExampleWorkflowSpec(
        "responsive-crop",
        "Axes & Regions",
        "Responsive Volumetric Crop Acceptance",
        "responsive-volume-crop-acceptance.json",
        ("VIPP synthetic time-lapse multichannel",),
        "Follow numbered canvas notes to review an explicit TCZYX volume crop, "
        "immediate draft ROI feedback, one calculation and undo per completed "
        "interaction, physical-origin updates, durable-boundary flushing, QYX "
        "safety, and the truthful CPU assignment under Prefer GPU.",
    ),
    ExampleWorkflowSpec(
        "safe-node-bypass",
        "Graph Authoring & Editing",
        "Safe Node Bypass Acceptance",
        "safe-node-bypass-acceptance.json",
        ("VIPP synthetic volume",),
        "Follow numbered canvas notes to verify explicit Run/Bypass intent, "
        "exact value and metadata aliasing, localized undo/redo, neutral GPU "
        "residency, persistence/export, and whole-batch behavior.",
    ),
    ExampleWorkflowSpec(
        "general-node-bypass",
        "Graph Authoring & Editing",
        "General Node Bypass Acceptance",
        "general-node-bypass-acceptance.json",
        (
            "VIPP synthetic deconvolution image",
            "VIPP synthetic measured PSF",
        ),
        "Follow numbered canvas notes to verify generalized unary and "
        "multi-input bypass, including RL-TV forwarding Image port 0 while "
        "retaining but scientifically ignoring its connected PSF.",
    ),
    ExampleWorkflowSpec(
        "batch-provenance",
        "Batch & Reproducibility",
        "Deterministic Batch & Provenance",
        "synthetic-batch-provenance.json",
        ("Ready-to-run paired .npy demo",),
        "Open a ready-to-run three-item batch demo with paired sources, "
        "collision-aware preview, explicit image/label/table outputs, saved "
        "config and runner files, manifests, archives, per-item provenance, "
        "and automatic ground-truth validation.",
        generated_batch_demo=True,
    ),
    ExampleWorkflowSpec(
        "label-cleanup",
        "Segmentation & Labels",
        "Red-Channel Label Cleanup",
        "otsu-red-channel-labels.json",
        ("VIPP synthetic multichannel volume",),
        "Split the red/TRITC-like channel, blur, threshold, fill holes, "
        "label objects, clear borders, and filter labels by volume.",
    ),
    ExampleWorkflowSpec(
        "separate-overlapping-objects",
        "Segmentation & Labels",
        "Separate Overlapping Objects",
        "synthetic-separate-overlapping-objects.json",
        ("VIPP synthetic volume",),
        "Separate a rounded object and curved band from one synthetic image: "
        "compare threshold masks, use XOR and OR to reconstruct the curve, "
        "then create, measure and colour two separate meshes. Follow six "
        "canvas notes; saved sample-specific settings and layout are retained.",
    ),
    ExampleWorkflowSpec(
        "gpu-segmentation",
        "Segmentation & Labels",
        "Portable GPU Segmentation Bridge",
        "synthetic-gpu-segmentation-bridge.json",
        ("VIPP synthetic GPU segmentation cleanup",),
        "Follow annotated checks through channel extraction, an exact float32 "
        "conversion, filtering, fixed thresholding, boolean cleanup, and 3D "
        "connected components. Prefer GPU remains portable because every "
        "fallback is visible.",
    ),
    ExampleWorkflowSpec(
        "object-intensity",
        "Measurements & Tables",
        "Object Intensity Measurements",
        "red-channel-object-intensity-measurements.json",
        ("VIPP synthetic multichannel volume",),
        "Measure cleaned object labels together with matching red-channel "
        "intensity values.",
    ),
    ExampleWorkflowSpec(
        "merged-measurements",
        "Measurements & Tables",
        "Merged Measurement Table",
        "red-channel-merged-measurement-table.json",
        ("VIPP synthetic multichannel volume",),
        "Build a PCA-oriented table from object morphology, object intensity, "
        "and metadata columns.",
    ),
    ExampleWorkflowSpec(
        "summary-table",
        "Measurements & Tables",
        "Grouped Measurement Summary",
        "synthetic-measurement-summary.json",
        ("VIPP synthetic measurement summary",),
        "Summarize known object counts and areas across timepoints.",
    ),
    ExampleWorkflowSpec(
        "derived-morphology",
        "Measurements & Tables",
        "Derived 2D Object Morphology",
        "synthetic-derived-object-morphology.json",
        ("VIPP synthetic object morphology",),
        "Calculate 2D morphology, circularity, perimeter-area ratio, and Hu moments.",
    ),
    ExampleWorkflowSpec(
        "plot-morphology",
        "Measurements & Tables",
        "Morphology & Intensity Plots",
        "synthetic-measurement-plots.json",
        ("VIPP synthetic measurement plots",),
        "Segment 60 separated synthetic objects in one calibrated image, "
        "join shape and intensity measurements, and explore area histograms, "
        "size-intensity scatter, elongation points and circularity distributions. "
        "Open editable plot windows and export figures without a batch run.",
    ),
    ExampleWorkflowSpec(
        "mesh-morphology",
        "Measurements & Tables",
        "3D Mesh Morphology",
        "synthetic-3d-mesh-morphology.json",
        ("VIPP synthetic 3D mesh morphology",),
        "Measure anisotropic 3D objects with surface area, mesh volume, convex "
        "hull metrics, and sphericity.",
    ),
    ExampleWorkflowSpec(
        "per-label-skeleton",
        "Skeletons & Networks",
        "Per-label Skeleton & Morphology",
        "synthetic-per-label-skeleton.json",
        ("VIPP synthetic skeleton network",),
        "Keep each object's label through skeletonization, inspect component "
        "and isolate counts, and join skeleton measurements to morphology "
        "before plotting volume against skeleton length.",
    ),
    ExampleWorkflowSpec(
        "skeleton-qc",
        "Skeletons & Networks",
        "Skeleton QC",
        "synthetic-skeleton-qc.json",
        ("VIPP synthetic skeleton network",),
        "Inspect skeleton keypoints, components, branches, pruning, graph "
        "tables, and network summaries.",
    ),
    ExampleWorkflowSpec(
        "mesh-objects",
        "3D Meshes",
        "Mesh Objects, Colours & Refinement",
        "synthetic-mesh-objects.json",
        ("VIPP synthetic 3D mesh morphology",),
        "Saved interactive workflow: split a single mesh into five objects, "
        "colour by triangle count with Turbo, filter and recombine. Compare "
        "two smoothing iterations at strength 1 with 10% simplification at "
        "aggressiveness 4; retain the saved layout and inspector settings.",
    ),
    ExampleWorkflowSpec(
        "advanced-skeleton",
        "Skeletons & Networks",
        "Advanced Skeleton Network",
        "synthetic-advanced-skeleton-network.json",
        ("VIPP synthetic advanced skeleton network",),
        "Review time-indexed 3D skeleton/network analysis with loops, fragments, "
        "spurs, and anisotropic calibration.",
    ),
    ExampleWorkflowSpec(
        "racc-colocalization",
        "Colocalization & Association",
        "RACC Colocalization",
        "synthetic-colocalization-racc.json",
        ("VIPP synthetic colocalization",),
        "Explore Regression adjusted colocalisation colour mapping (RACC): "
        "compare whole-image and ROI-restricted index maps using the saved "
        "manual thresholds. Follow notes on the intensity relationship, "
        "theta and Magma display, with the original method reference.",
    ),
    ExampleWorkflowSpec(
        "colocalization-overlap",
        "Colocalization & Association",
        "Colocalization, Overlap & Object Counts",
        "synthetic-colocalization-overlap.json",
        ("VIPP synthetic colocalization",),
        "Compare whole-image and ROI-restricted Pearson/Manders metrics and "
        "white overlap views with Costes thresholds. Extract the Boolean "
        "overlap mask, remove small 3D regions, label them, and measure the "
        "retained regions. RACC colour mapping is a separate example.",
    ),
    ExampleWorkflowSpec(
        "object-colocalization",
        "Colocalization & Association",
        "Object Colocalization Association",
        "synthetic-object-colocalization-association.json",
        ("VIPP synthetic colocalization",),
        "Combine thresholded channel labels, object colocalization rows, label "
        "overlap, nearest distances, and event localization.",
    ),
    ExampleWorkflowSpec(
        "deconvolution-2d",
        "Restoration & PSF",
        "2D Richardson-Lucy / TV Deconvolution",
        "synthetic-deconvolution-rl-tv.json",
        ("VIPP synthetic deconvolution image", "VIPP synthetic measured PSF"),
        "Prepare a measured PSF and compare ordinary Richardson-Lucy with "
        "Richardson-Lucy TV restoration.",
    ),
    ExampleWorkflowSpec(
        "deconvolution-3d",
        "Restoration & PSF",
        "Restore synthetic fluorescence cells (3D RL-TV)",
        "synthetic-3d-deconvolution-rl-tv.json",
        ("VIPP synthetic fluorescence cells", "VIPP synthetic fluorescence PSF"),
        "Follow a blurred cell phantom from its matched PSF through 3D restoration, "
        "background subtraction and smoothing.",
    ),
    ExampleWorkflowSpec(
        "deconvolution-3d-compare",
        "Restoration & PSF",
        "Compare 3D RL and RL-TV on beads",
        "synthetic-3d-rl-tv-comparison.json",
        (
            "VIPP synthetic 3D deconvolution volume",
            "VIPP synthetic 3D measured PSF",
        ),
        "Run volumetric PSF-aware restoration with matched 3D image and PSF sources.",
    ),
)

EXAMPLE_WORKFLOWS = tuple(
    replace(spec, guidance=EXAMPLE_GUIDANCE_BY_ID[spec.id])
    for spec in EXAMPLE_WORKFLOWS
)


def _example_workflow_by_id(example_id: str) -> ExampleWorkflowSpec | None:
    for spec in EXAMPLE_WORKFLOWS:
        if spec.id == example_id:
            return spec
    return None


def _example_workflow_dir() -> Path:
    candidates = (
        Path(__file__).resolve().parents[1] / "examples",
        Path(__file__).resolve().parents[3] / "examples",
    )
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return candidates[-1]


def _example_workflow_path(spec: ExampleWorkflowSpec) -> Path:
    return _example_workflow_dir() / spec.filename


__all__ = [
    "EXAMPLE_WORKFLOWS",
    "ExampleWorkflowSpec",
    "_example_workflow_by_id",
    "_example_workflow_dir",
    "_example_workflow_path",
]
