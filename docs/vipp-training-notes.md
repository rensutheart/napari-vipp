# VIPP Training Notes: Companion napari Plugins

Instructor planning notes. Discovery window 1 December 2024 to 1 December
2026, including plugins released or updated in that period. The shortlist
came from the [napari registry](https://api.napari.org/), package metadata and
upstream documentation. Compatibility with a pinned VIPP workshop environment
needs a rehearsal. Published participant instructions belong in
[vipp-mkdocs](https://github.com/rensutheart/vipp-mkdocs).

## Core workshop

**VIPP plus µSAM** is the core exercise. Use one non-sensitive fluorescence
image with clearly separated and touching objects. Start with a VIPP
threshold-and-watershed workflow, then generate and correct a second
segmentation in µSAM. Feed both results through the same downstream VIPP
measurement graph. Compare overlays, counts and size distributions. Keep a
saved prediction with calibration for the exercise and rehearse import in the
exact operating system and environment used in the workshop.

Show what the IDs mean before measuring. An instance label identifies a
particular object. A semantic label identifies a class that may contain
several disconnected objects. Confirm what each plugin produces and whether
connected-component labelling is needed before measuring it.

| Workshop slot | Plugin | Teaching use |
| --- | --- | --- |
| Core live demo | [µSAM](https://pypi.org/project/micro-sam/) | Prompt or correct a microscopy segmentation and send its labels through VIPP. |
| Second segmentation option | [Cellpose-SAM](https://pypi.org/project/napari-cellposesam/) | Compare an instance model on the same cells or nuclei. |
| Scribble-based classification | [ConvPaint](https://pypi.org/project/napari-convpaint/), [FeatureForest](https://pypi.org/project/featureforest/), [ilastik-napari](https://pypi.org/project/ilastik-napari/) | Pick one tool for foreground and background examples. Discuss class labels and object counts. |
| Manual annotation and training pairs | [nD Annotator](https://pypi.org/project/napari-nD-annotator/), [Annotation Project](https://pypi.org/project/napari-annotation-project/) | Interpolate 3D labels or prepare matched image/label crops. |
| Training and prompt-based segmentation | [U-Net Assistant](https://napari-hub.org/plugins/napari-unet-assistant.html), [SAM3 Assistant](https://napari-hub.org/plugins/napari-sam3-assistant.html), [Training Assistant](https://napari-hub.org/plugins/napari-training-assistant.html), [AI Lab](https://true-north-intelligent-algorithms.github.io/napari-ai-lab/) | Show a menu rather than installing every tool. U-Net Assistant uses paired images and masks. SAM3 Assistant uses prompts. Training Assistant connects SAM3-assisted annotation with U-Net training. AI Lab is a pre-alpha option for Cellpose or StarDist fine-tuning. |
| Restoration | [BaSiCPy](https://pypi.org/project/napari-basicpy/), [PSF Analysis](https://pypi.org/project/napari-psf-analysis/), [CAREamics](https://pypi.org/project/careamics-napari/) | Compare illumination correction, bead-based PSF characterization for an RL-TV example, and learned denoising. |
| Puncta and smFISH | [Spotiflow](https://pypi.org/project/napari-spotiflow/), [Point Proofread](https://pypi.org/project/napari-point-proofread/) | Detect and inspect spots before counting or associating them with objects. |
| Time-lapse | [Motile Tracker](https://pypi.org/project/motile-tracker/), [Ultrack](https://pypi.org/project/ultrack/), [Trackastra](https://pypi.org/project/napari-trackastra/) | Show one advanced tracking workflow. Check the documented Trackastra Windows environment requirements before offering it live. |

## Specialist sessions and handout candidates

| Audience | Companion tools |
| --- | --- |
| CLEM and volume EM | [affinder](https://pypi.org/project/affinder/) for 2D landmarks, [CLEM-Reg](https://pubmed.ncbi.nlm.nih.gov/40931193/) for volume correlation, [Empanada](https://pypi.org/project/empanada-napari/) for EM instances, [nnInteractive](https://pypi.org/project/napari-nninteractive/) for 3D prompting, and [SPROUT](https://github.com/EchanHe/SPROUT) for seeded segmentation. |
| Organelles and fluorescence | [Nellie](https://pypi.org/project/nellie/) for organelle dynamics, [RACC](https://pypi.org/project/napari-racc/) for standalone colocalization visualization, and [MolTrack](https://pypi.org/project/napari-moltrack/) for single-molecule localization and tracking. |
| Light-sheet and instrument QC | [LSFM Destripe](https://pypi.org/project/lsfm-destripe-napari/), [LSFM Fusion](https://pypi.org/project/lsfm-fusion-napari/) and [Microscopy Metrics](https://pypi.org/project/napari-microscopy-metrics/). |
| Imaging facilities and spatial omics | [napari-spatialdata](https://pypi.org/project/napari-spatialdata/), [Harpy](https://pypi.org/project/napari-harpy/), [OMERO](https://pypi.org/project/napari-omero/), [napari-ome-zarr](https://pypi.org/project/napari-ome-zarr/) and [OME-Zarr Navigator](https://pypi.org/project/napari-ome-zarr-navigator/). |
| FLIM, spectral and materials | [napari-phasors](https://pypi.org/project/napari-phasors/) for phasor analysis, [ND2 Spectral OME-Zarr](https://pypi.org/project/napari-nd2-spectral-ome-zarr/) for spectral fluorescence and [ImageGrains](https://pypi.org/project/napari-imagegrains/) for a materials particle example. |
| Large mosaics or label volumes | [napari-stitcher](https://pypi.org/project/napari-stitcher/), [Zarpaint](https://pypi.org/project/zarpaint/) and [Chunked Regionprops](https://pypi.org/project/napari-chunked-regionprops/). |

For an advanced infrastructure discussion, mention the Crick's
[AI OnDemand](https://franciscrickinstitute.github.io/aiod_docs/) as a
napari-to-Nextflow example and [Fractal Tasks](https://pypi.org/project/napari-fractal-tasks/)
for separately packaged OME-Zarr tasks. Use the
[interoperability plan](plugin-interoperability-plan.md) for integration status
and acceptance checks.
