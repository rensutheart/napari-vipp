# VIPP 0.16.0a12

VIPP 0.16.0a12 improves calibrated image navigation and adds explicit time-point extraction. It builds on 0.16.0a11; AI workflow authoring and custom nodes remain excluded for 0.17.

## Browse calibrated samples without skipped slices

- Open **VIPP synthetic 3D volume** from napari's **File → Open Sample** menu on its authored Z/Y/X calibration, centered with a single Z slider.
- Move through every physical slice from either VIPP's view-dimension controls or napari's sliders, including when other open layers extend the shared slider range.
- Keep slice indices aligned when the inspected image uses different spacing, origins or compatible physical units.
- Open registration, tracking and image-review samples in compatible groups rather than combining unrelated grids into one initial view.
- The registration menu separates 2D translation pairs, 3D rigid pairs, XYZ drift time series and drift labels.
- The tracking menu separates 2D spots and 3D labels; image review separates channels, volumes, time series and RGB/index comparisons.
- Aligned companion layers start hidden so the primary sample remains clear.
- Reframe a newly opened source when its displayed field of view changes, including 3D and non-default 2D orientations.
- Preserve hand-set pan and zoom when only an undisplayed slice extent changes, while keeping the selected slice within the new bounds.

## Extract one time point

- Add **Extract Time Point** from **Image Data → Axes & Regions** to select a zero-based frame on a uniquely declared time axis.
- Select time even when T is not the first array dimension; the node does not guess that a Z stack is a time series.
- Keep the selected frame's values and data type exactly, including masks and large label IDs, without changing the source.
- Drop only T while retaining the remaining axis calibration, channel metadata and selected-time history.
- Use the operation in saved workflows, batch processing and exported Python.
- Explore the new time-point branch in the exhaustive inspector showcase alongside the existing Select Axis Slice branch.
- Receive clear errors for missing or ambiguous time axes, noninteger selections and indices outside the available time points.

## Scientific and release boundaries

The synthetic samples demonstrate behavior, not biological accuracy. Calibrated navigation and time-axis handling change; GPU provider algorithms, workflow/batch schema versions, dependency pins and installer engines do not. This release does not claim broader GPU or microscopy validation.

Windows x86_64 and separate macOS arm64/x86_64 installers are **unsigned alpha builds**; macOS packages remain unnotarized and CPU-only. See the [0.16.0a12 manual](https://rensutheart.github.io/vipp-mkdocs/0.16.0a12/) and [release qualification plan](https://github.com/rensutheart/napari-vipp/blob/v0.16.0a12/docs/release-0.16.0a12-plan.md).

[Full source comparison: 0.16.0a11 → 0.16.0a12](https://github.com/rensutheart/napari-vipp/compare/v0.16.0a11...v0.16.0a12)
