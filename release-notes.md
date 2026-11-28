# VIPP 0.16.0a11

VIPP 0.16.0a11 is a small non-AI alpha update with a more informative bundled fluorescence-restoration example. It builds on 0.16.0a10; all AI workflow-authoring and custom-node work remains excluded for 0.17.

## Restore synthetic fluorescence cells

- In **Open example…**, search for **fluorescence cells** to open **Restore synthetic fluorescence cells (3D RL-TV)**.
- Explore a simulated 16 × 512 × 512 cell volume with curved filaments, dark centres and small rings, without downloading microscopy data.
- The image and its known synthetic PSF use matching calibrated Z/Y/X sampling of 0.30 × 0.10 × 0.10 µm.
- Follow the graph through PSF preparation and ten-iteration 3D Richardson–Lucy TV deconvolution.
- Inspect the later background-subtracted and Gaussian-smoothed outputs separately: those two cleanup steps run per XY plane, not as volumetric restoration.
- The guidance explains what to inspect and how to compare the same slice or projection with matching contrast limits.
- On a supported GPU installation, **Compute → Custom → Find fastest** can compare execution routes on your machine; it does not choose scientifically better parameters.

## Keep the compact comparison and reuse the samples

- The original bead-volume example remains available as **Compare 3D RL and RL-TV on beads**, with launcher ID `deconvolution-3d-compare`.
- Its ordinary RL and RL-TV branches retain their shared input, PSF and 25 iterations; the familiar `deconvolution-3d` ID now opens the fluorescence-cell example.
- Choose **VIPP synthetic fluorescence cells** or **VIPP synthetic fluorescence PSF** independently in Image Source, or open their pair through **File → Open Sample → VIPP synthetic fluorescence restoration**.
- The larger new samples are generated only when requested and retained through the normal immutable source-cache binding.
- The example chooser, bundled resources, sample catalogue, README workspace image and matching manual describe the new workflow and the retained comparison.

## Scientific and release boundaries

These are deterministic synthetic demonstrations, not acquired microscopy, an experimentally measured PSF, or evidence of biological accuracy. Sharper or cleaner output alone does not establish a scientifically valid restoration. Real bead-PSF and representative microscopy validation remain separate work.

Scientific kernels, CUDA providers, workflow/batch schemas, runtime dependency pins and installer engines are unchanged. This release changes sample generation, example resources, sample entry points and their user-interface guidance; it does not introduce a new restoration algorithm or wider GPU qualification.

Windows x86_64 and separate macOS arm64/x86_64 installers are **unsigned alpha builds**; macOS packages are also unnotarized and CPU-only. Use the matching checksum files, the [0.16.0a11 manual](https://rensutheart.github.io/vipp-mkdocs/0.16.0a11/), and the [release plan and qualification boundaries](https://github.com/rensutheart/napari-vipp/blob/v0.16.0a11/docs/release-0.16.0a11-plan.md).

[Full source comparison: 0.16.0a10 → 0.16.0a11](https://github.com/rensutheart/napari-vipp/compare/v0.16.0a10...v0.16.0a11)
