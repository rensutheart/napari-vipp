# napari Plugin Interoperability Plan

VIPP focuses on building, inspecting and repeating bioimage analyses.
Use the following pilots to decide whether a workflow needs a documented
handoff, an optional adapter, or a native implementation. These are
investigations with no assigned release. [Active planning](planning.md)
governs release scope, and the [node roadmap](node-roadmap.md) governs the
order of proposed scientific nodes.

## Investigation order

| Order | Pilot | Candidates and decision |
| --- | --- | --- |
| 1 | Segmentation and annotation handoff | Qualify [µSAM](https://pypi.org/project/micro-sam/) and [Cellpose-SAM](https://pypi.org/project/napari-cellposesam/) first. Compare a shared napari Labels layer with a saved prediction imported through VIPP Batch. Extend the same test to U-Net Assistant, SAM3 Assistant, Training Assistant and AI Lab as described in the [segmentation interoperability plan](node-roadmap.md#interoperability-with-segmentation-plugins). Use [nD Annotator](https://pypi.org/project/napari-nD-annotator/) or [Annotation Project](https://pypi.org/project/napari-annotation-project/) to check user-corrected labels and cropped training pairs. Use [ConvPaint](https://pypi.org/project/napari-convpaint/), [FeatureForest](https://pypi.org/project/featureforest/) or [ilastik-napari](https://pypi.org/project/ilastik-napari/) as a class-label case. Prefer generic source and export fixes. |
| 2 | CLEM landmarks and point transfer | Compare [affinder](https://pypi.org/project/affinder/) with a small calibrated 2D LM/EM pair. Verify axis order, units, transform direction, and physical error at held-out landmarks before considering a converter. Use [CLEM-Reg](https://pubmed.ncbi.nlm.nih.gov/40931193/) as a 3D comparison and [Apply Transforms](https://pypi.org/project/napari-apply-transforms/) as a reference for point-coordinate export. Reuse VIPP's [transform contract](registration-implementation.md) for any native landmark or point operations. |
| 3 | Out-of-core label measurements | Pair [Zarpaint](https://pypi.org/project/zarpaint/) with [Chunked Regionprops](https://pypi.org/project/napari-chunked-regionprops/). Compare the available metrics with Measure Objects on known 2D and anisotropic 3D fixtures, including large label IDs and objects crossing chunks. Measure peak memory and I/O. Use the external tool alongside VIPP initially, then consider a shared backend or a bounded native equivalent for metrics that agree. |
| 4 | Headless model and task execution | Review the Crick's [AI OnDemand and Segment-Flow](https://franciscrickinstitute.github.io/aiod_docs/) alongside the [Nextflow pilot](planning.md#proposed-execution-interoperability-with-nextflow). Compare [scikit-ops/Appose](https://github.com/apposed/scikit-ops) for isolated operations and [Fractal Tasks](https://pypi.org/project/napari-fractal-tasks/) for independently packaged OME-Zarr tasks. Check version pinning, clean failure and cancellation, data transfer, and replay without a viewer before selecting an adapter. |
| 5 | Microscope acquisition | Test [ZEN API Streaming](https://pypi.org/project/napari-zenapi-streaming/) as an acquisition source where ZEN Blue and its API are available. Start with a completed acquisition written to OME-Zarr and verify calibration, axes and source identity in VIPP. Keep ZEN Black and Evident FV5000 on the [hardware-specific acquisition plan](product-ideas.md#feedback-driven-microscopy-acquisition). Use [napari-micromanager](https://pypi.org/project/napari-micromanager/) as a reference for supported Micro-Manager hardware. |
| 6 | Stitching and image sources | Test [napari-stitcher](https://pypi.org/project/napari-stitcher/) and its underlying multiview-stitcher on one calibrated mosaic. Check the fused output grid and source identity before considering a backend. Test representative EM files with [RosettaSciIO](https://pypi.org/project/napari-rosettasciio/) and plate, well, field and ROI identities with [OME-Zarr Navigator](https://pypi.org/project/napari-ome-zarr-navigator/). Evaluate [napari-ome-zarr](https://pypi.org/project/napari-ome-zarr/) and [napari-omero](https://pypi.org/project/napari-omero/) as viewing and source-selection companions. Large or remote viewer layers may require a bounded export for VIPP analysis. |

## Workflow-driven follow-ups

- **Puncta and tracking.** Compare [Spotiflow](https://pypi.org/project/napari-spotiflow/)
  and [Point Proofread](https://pypi.org/project/napari-point-proofread/) against the
  planned spot and point contracts. Check point IDs, units and axis order on import.
  For advanced tracking, evaluate exchanging segmentation and track data with
  [Motile Tracker](https://pypi.org/project/motile-tracker/),
  [Ultrack](https://pypi.org/project/ultrack/) and
  [Trackastra](https://pypi.org/project/napari-trackastra/). Use
  [Nellie](https://pypi.org/project/nellie/) as a reference for organelle
  morphology, features and tracking when a mitochondrial workflow needs it.
- **Restoration and instrument QC.** Test how images and PSF evidence from
  [BaSiCPy](https://pypi.org/project/napari-basicpy/),
  [PSF Analysis](https://pypi.org/project/napari-psf-analysis/),
  [Microscopy Metrics](https://pypi.org/project/napari-microscopy-metrics/) and
  [CAREamics](https://pypi.org/project/careamics-napari/) can enter an existing
  VIPP workflow. Evaluate [LSFM Destripe](https://pypi.org/project/lsfm-destripe-napari/)
  and [LSFM Fusion](https://pypi.org/project/lsfm-fusion-napari/) on a light-sheet
  example before considering native preprocessing.
- **Specialist segmentation.** Use [Empanada](https://pypi.org/project/empanada-napari/),
  [nnInteractive](https://pypi.org/project/napari-nninteractive/) and
  [SPROUT](https://github.com/EchanHe/SPROUT) as external baselines when
  CLEM or volumetric examples need interactive corrections or instance labels.
  Use [ImageGrains](https://pypi.org/project/napari-imagegrains/) only when a
  materials particle example would benefit from a reference workflow.
- **Colocalization.** Use [napari-racc](https://pypi.org/project/napari-racc/) to
  check representative results and decide whether a standalone handoff or a
  shared numerical core would be useful. See the
  [RACC planning record](colocalization-racc-plan.md).

## Pilot evidence and implementation choices

Start with a small, representative dataset, an exact plugin/software version,
and the expected scientific outputs. Compare axes, calibration, origins,
crop offsets, label or point identities, and units at the handoff. Check both
the interactive route and a replayable file route when both make sense. Record
the model or tool version and relevant settings alongside the accepted input
and output.

Start with documentation or a generic handoff when existing tools already
complete the task. Consider a versioned optional adapter when repeated use
calls for invocation inside VIPP. Consider native reimplementation when a
required scientific, packaging or execution contract cannot be met through a
maintainable upstream interface and a representative workflow justifies the
work. Confirm numerical conventions and compare against an independent
reference before making equivalence claims.
