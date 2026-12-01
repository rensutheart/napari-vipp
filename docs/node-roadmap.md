# VIPP Node Roadmap

Reviewed 2026-12-01 against the 0.16.0a11 release and the current development checkout.

Build the nodes below in order. Items that depend on representative data can
wait while the next ready item proceeds. [Planning](planning.md) governs release
scope and qualification. [Node roadmap history](node-roadmap-history.md)
preserves the previous inventory and design decisions.

## 1. Materials microscopy and segmentation

Use a calibrated SEM particle or inclusion example to exercise the existing
segmentation, measurement, and batch nodes. Use a polished cross-section with
reference annotations to develop the phase-fraction example. Review overlays
and per-field results on representative images before promoting either workflow.

| Order | Node | First implementation |
| --- | --- | --- |
| 1 | **Measure Phase Fraction** | Boolean phase mask with an optional same-grid valid-region mask. Write one row per field or spatial block with foreground count inside the region, valid count, and percentage. Report area fraction for a 2D section and volume fraction for true 3D. Include physical areas or volumes when calibrated. Zero foreground in a valid region yields 0%. An empty valid region yields an explicit undefined result. Preserve both counts and calibrated sizes for pooling fields with different valid areas or sampling scales. |
| 2 | **Multi-Otsu Classes** | Scalar intensity image to intensity-ordered class IDs. Define the histogram and threshold scope, finite-value handling, and class numbering explicitly. Provide a way to select a class as a Boolean mask for Measure Phase Fraction. Keep class identity distinct from connected-object identity and retain the thresholds in provenance. Build when reference images show distinct intensity bands. |
| 3 | **Grayscale Morphology** | Start with white top-hat and black top-hat for bright inclusions and dark features on uneven backgrounds. Expose footprint size, boundary handling, and 2D versus volumetric scope. Add other grayscale modes when a workflow needs them. Use the reference images to decide whether this should precede Multi-Otsu. |
| 4 | **Color Labels by Measurement** | Join a named numeric table column to label ID and spatial block identity for an overlay with a legend and explicit handling of missing measurements. Keep the original label IDs available downstream. Start with particle size and circularity review. |

## 2. Geometry and object workflows

| Order | Node | First implementation |
| --- | --- | --- |
| 5 | **Resample to Physical Spacing** | Set the target physical grid explicitly. Record resulting spacing, origin, shape, and interpolation. Use nearest-neighbour for masks and labels. This covers isotropic resampling as a use case. Follow with **Pad to Shape** and **Flip / Rotate by 90°** when a named workflow needs them. |
| 6 | **Measure Spots** and **Count Spots per Label** | Reuse the existing detection tables. Start with an explicit intensity sampling region and calibrated spot coordinates. Join detections to a same-grid label image by position and include zero-count objects. Add scale-aware LoG/DoG detection when examples show that the existing peak and template methods miss the required spots. |
| 7 | **Watershed Marker QC** | Compare marker and result labels on the same grid and report counts, unseeded regions, and markers whose regions were excluded or merged. Qualify on known split and merge cases before deciding whether this belongs in the watershed inspector or a reusable QC node. |

## 3. Specialist measurements and optional nodes

Advance these in order as reference data and a concrete workflow become available.

| Order | Node | What is needed before implementation |
| --- | --- | --- |
| 8 | **Measure Local Thickness** | Select a defined thickness algorithm and validate calibrated widths on known shapes, including anisotropic sampling. Start with one pore, fibre, or coating workflow. Evaluate fibre orientation maps separately if object orientation measurements are insufficient for overlapping fibres. |
| 9 | **Measure Grain Intercepts** | Obtain representative etched micrographs and reference counts. Specify the test lines, boundary intersections, edge rules, and sampling before implementing. Assess any standards claim against the chosen method and edition, including [ASTM E1382](https://store.astm.org/standards/e1382) where applicable. Evaluate planimetric sizing as a follow-up. |
| 10 | **Wavelet Denoise** and **Estimate Noise Sigma** | Compare on measured or known noise with an existing denoising workflow. Define dtype, intensity-range, and channel handling. Keep total-variation denoising and Wiener deconvolution queued for a demonstrated restoration need. |

Add calibrated label filtering, label-safe erosion, arbitrary rotations,
mosaics, non-rigid registration, and richer tracking when a specific workflow
justifies them. The [tracking backlog](product-ideas.md#richer-tracking-and-mitochondrial-analysis)
holds the candidates for motion-aware linking and lineage. Revisit
[Random Walker](seeded-segmentation.md) when annotated examples show where it
could improve on the existing seeded workflows.

## Interoperability with segmentation plugins

See the [napari plugin interoperability plan](plugin-interoperability-plan.md)
for the cross-workflow pilot order and evaluation criteria.

Use [U-Net Assistant](https://napari-hub.org/plugins/napari-unet-assistant.html)
for supervised training and prediction, and
[SAM3 Assistant](https://napari-hub.org/plugins/napari-sam3-assistant.html) for
prompt-based segmentation and annotation. Evaluate
[Training Assistant](https://napari-hub.org/plugins/napari-training-assistant.html)
when a workflow uses SAM3-assisted annotations as U-Net training data. Keep
model installation, training, and interactive prompting in the external tools.

Include [napari AI Lab](https://true-north-intelligent-algorithms.github.io/napari-ai-lab/)
as a pre-alpha pilot candidate for 2D instance segmentation. Start with one
Cellpose or StarDist prediction and compare the shared napari Labels layer with
the saved prediction imported through VIPP Batch. Check object IDs, grid
alignment and calibration through both routes.

1. Qualify and document the existing handoff with one representative microscopy
   dataset. Test shared napari layers in a disposable compatible Python
   environment, and file-based interchange for separate environments and
   repeatable batch runs. Validate the original image grid against the imported
   mask or labels, including axes, spacing, units, origin, and crop offsets.
   Check that class IDs and instance IDs are handled according to their declared
   meaning. Record which workflow and model run produced the imported result.
2. Fix gaps in the generic source or export paths that the pilot exposes. If
   repeated use calls for a shortcut, add a generic action to use a selected
   napari Labels layer as a VIPP source. Keep that action independent of the
   plugin that produced the layer.
3. Consider an optional inference adapter if a real workflow requires model
   execution inside VIPP Batch or Python export. First verify a supported
   upstream headless API or CLI. Record the model and weights, preprocessing,
   inference settings and device. Keep model runtimes optional and preserve the
   file-based handoff when environments differ. Evaluate AI Lab's scikit-ops
   approach to isolated model environments before choosing any plugin-specific
   inference adapter.

## Implementation checks

Follow the [scientific behavior requirements](../CONTRIBUTING.md#scientific-behavior-requirements).
Define data types, axes, spatial scope, units, grid alignment, and edge cases.
Verify analytical inputs and a representative workflow through normal execution,
batch, and Python export. Keep public instructions in
[vipp-mkdocs](documentation.md).
