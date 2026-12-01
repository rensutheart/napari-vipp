"""Sample data for the VIPP prototype."""

from __future__ import annotations

import numpy as np

RESTORATION_SAMPLE_NAMES = (
    "VIPP synthetic fluorescence cells",
    "VIPP synthetic fluorescence PSF",
)


def make_restoration_sample(name: str):
    """Resolve one input; listing samples must not render the phantom."""
    from . import _restoration_phantom as phantom

    if name == RESTORATION_SAMPLE_NAMES[0]:
        data = phantom.fluorescence_observation()
        description = (
            "Three synthetic cell-like shapes with filaments and small rings, "
            "blurred using the companion PSF, with uneven background and "
            "simulated shot and read noise. Not an acquired image."
        )
    elif name == RESTORATION_SAMPLE_NAMES[1]:
        data = phantom.fluorescence_psf()
        description = (
            "Known centred, normalized anisotropic Gaussian PSF used to blur "
            "the synthetic fluorescence cells. Not a measured PSF."
        )
    else:
        raise KeyError(name)

    ome = _ome_image_metadata("ZYX", data.shape)
    ome["ome"]["multiscales"][0]["datasets"][0]["coordinateTransformations"][0][
        "scale"
    ] = list(phantom.SPACING)
    return (
        data,
        {
            "name": name,
            "scale": phantom.SPACING,
            "units": ("µm", "µm", "µm"),
            "visible": name == RESTORATION_SAMPLE_NAMES[0],
            "metadata": {
                **ome,
                "napari_vipp_sample": True,
                "napari_vipp_preferred_input": False,
                "description": description,
            },
        },
        "image",
    )


def make_restoration_sample_data():
    """Independent napari sample command for the larger fluorescence demo."""
    return [make_restoration_sample(name) for name in RESTORATION_SAMPLE_NAMES]


_MICROSCOPY_SAMPLE_SHAPE = (12, 96, 128)


def make_volume_sample_data():
    """Open one calibrated ZYX image from napari's sample menu."""
    z, y, x = np.indices(_MICROSCOPY_SAMPLE_SHAPE, dtype=np.float32)
    rng = np.random.default_rng(42)
    return [_synthetic_volume_sample(z, y, x, rng, visible=True)]


def open_registration_translation_samples():
    return _sample_menu_layers(
        make_registration_sample_data(),
        "VIPP registration 2D translation reference",
        "VIPP registration 2D translation moving",
    )


def open_registration_rigid_samples():
    return _sample_menu_layers(
        make_registration_sample_data(),
        "VIPP registration 3D rigid reference",
        "VIPP registration 3D rigid moving",
    )


def open_registration_drift_series():
    return _sample_menu_layers(
        make_registration_sample_data(), "VIPP registration XYZ drift time series"
    )


def open_registration_drift_labels():
    return _sample_menu_layers(
        make_registration_sample_data(), "VIPP registration XYZ drift labels"
    )


def open_tracking_spots():
    return _sample_menu_layers(
        make_tracking_sample_data(), "VIPP synthetic 2D spot tracking"
    )


def open_tracking_labels():
    return _sample_menu_layers(
        make_tracking_sample_data(), "VIPP synthetic 3D label tracking"
    )


def open_review_channels():
    return _sample_menu_layers(
        make_image_review_sample_data(),
        "VIPP review 2D red intensity",
        "VIPP review 2D green intensity",
    )


def open_review_volume():
    return _sample_menu_layers(
        make_image_review_sample_data(),
        "VIPP review 3D intensity",
        "VIPP review 3D mask",
    )


def open_review_time_series():
    return _sample_menu_layers(
        make_image_review_sample_data(),
        "VIPP review time-series intensity",
        "VIPP review time-series labels",
    )


def open_review_rgb_index():
    return _sample_menu_layers(
        make_image_review_sample_data(),
        "VIPP review 3D RGB composite",
        "VIPP review 3D synthetic index",
    )


def _sample_menu_layers(samples, *names):
    """Open a sample and its aligned companions on their authored grid."""
    catalog = {kwargs["name"]: (data, kwargs, kind) for data, kwargs, kind in samples}
    layers = []
    for index, name in enumerate(names):
        data, raw_kwargs, kind = catalog[name]
        kwargs = {**raw_kwargs, "visible": index == 0}
        if kind == "image":
            kwargs.setdefault("rgb", False)
        metadata = kwargs["metadata"]
        multiscale = metadata["ome"]["multiscales"][0]
        transformations = multiscale["datasets"][0]["coordinateTransformations"]
        ndim = data.ndim - int(kwargs.get("rgb", False))
        kwargs["scale"] = tuple(transformations[0]["scale"][:ndim])
        kwargs["translate"] = tuple(transformations[1]["translation"][:ndim])
        kwargs["axis_labels"] = tuple(metadata["vipp_axis_order"][:ndim])
        layers.append((data, kwargs, kind))
    return layers


def make_sample_data():
    """Return synthetic fluorescence samples covering Z, C, and T axes."""
    z, y, x = np.indices(_MICROSCOPY_SAMPLE_SHAPE, dtype=np.float32)
    rng = np.random.default_rng(42)
    return [
        _synthetic_volume_sample(z, y, x, rng),
        _multichannel_volume_sample(z, y, x, rng),
        _time_lapse_sample(z, y, x, rng),
        _measurement_summary_sample(),
        _object_morphology_sample(),
        _mesh_morphology_sample(),
        _skeleton_network_sample(),
        _advanced_skeleton_network_sample(),
        _colocalization_sample(rng),
        _deconvolution_image_sample(),
        _measured_psf_sample(),
        _deconvolution_volume_sample(),
        _measured_psf_3d_sample(),
        _gpu_segmentation_cleanup_sample(),
        _threshold_gallery_sample(),
        _measurement_plot_sample(),
        *make_registration_sample_data(),
        *make_detection_sample_data(),
        *make_tracking_sample_data(),
        *make_image_review_sample_data(),
    ]


def _synthetic_volume_sample(z, y, x, rng, *, visible=False):
    sphere = _sphere(z, y, x)
    tube = _tube(y, x)
    gradient = (x / x.max()) * 0.25
    noise = rng.normal(0, 0.035, size=sphere.shape)
    data = np.clip(sphere * 0.75 + tube * 0.45 + gradient + noise, 0, 1)
    data = (data * 255).astype(np.uint8)

    metadata = _ome_image_metadata("ZYX", data.shape)
    dataset = metadata["ome"]["multiscales"][0]["datasets"][0]
    return (
        data,
        {
            "name": "VIPP synthetic volume",
            "visible": visible,
            "rgb": False,
            "scale": tuple(dataset["coordinateTransformations"][0]["scale"]),
            "axis_labels": ("Z", "Y", "X"),
            "metadata": {
                "napari_vipp_sample": True,
                "napari_vipp_preferred_input": False,
                **metadata,
            },
        },
        "image",
    )


def make_image_review_sample_data():
    """Return aligned, deterministic inputs for presentation-only review.

    The index phantom is constructed directly, not computed by RACC or any
    colocalization method. RGB is explicitly declared, never inferred from a
    dimension of length three. Label IDs and all physical grids are authored.
    """
    from dataclasses import replace

    from .core.metadata import AxisMetadata, SourceMetadata, image_state_from_array

    samples = []

    def add(
        data,
        name,
        axis_order,
        scale,
        origin,
        description,
        *,
        kind=None,
        rgb=False,
        geometry=None,
    ):
        metadata = _ome_image_metadata(axis_order, data.shape)
        axes = tuple(
            AxisMetadata(
                name="rgb" if rgb and index == len(axis_order) - 1 else char.lower(),
                type="channel" if char == "C" else "time" if char == "T" else "space",
                unit=None if char == "C" else "second" if char == "T" else "micrometer",
                scale=scale[index],
                translation=origin[index],
                source_axis=index,
            )
            for index, char in enumerate(axis_order)
        )
        multiscale = metadata["ome"]["multiscales"][0]
        multiscale["axes"] = [axis.to_dict() for axis in axes]
        multiscale["datasets"][0]["coordinateTransformations"] = [
            {"type": "scale", "scale": list(scale)},
            {"type": "translation", "translation": list(origin)},
        ]
        metadata.update(
            napari_vipp_sample=True,
            napari_vipp_preferred_input=False,
            description=description,
            image_review_ground_truth={
                "schema_version": 1,
                "synthetic": True,
                "racc_computed": False,
                "axis_order": axis_order,
                "spacing": list(scale),
                "origin": list(origin),
                **(geometry or {}),
            },
        )
        state = image_state_from_array(
            data,
            axes=axes,
            source_name=name,
            metadata_source="explicit synthetic image-review fixture",
            source=SourceMetadata(
                uri=f"vipp-synthetic:{name}", format="analytical phantom"
            ),
            defer_statistics=True,
        )
        if kind:
            state = replace(state, kind=kind)
        metadata["vipp_image_state"] = state.to_dict()
        kwargs = {
            "name": name,
            "visible": False,
            "metadata": metadata,
            "scale": tuple(scale[:-1] if rgb else scale),
            "translate": tuple(origin[:-1] if rgb else origin),
        }
        if rgb:
            kwargs["rgb"] = True
        if kind == "label image":
            layer_type = "labels"
        else:
            layer_type = "image"
            if not rgb:
                kwargs["rgb"] = False
        samples.append((data, kwargs, layer_type))

    y, x = np.indices((80, 104), dtype=np.float32)
    red = np.exp(-((y - 29) ** 2 / 110 + (x - 35) ** 2 / 180))
    green = np.exp(-((y - 34) ** 2 / 110 + (x - 45) ** 2 / 180))
    red = (red + 0.4 * np.exp(-((y - 57) ** 2 + (x - 76) ** 2) / 38)).astype(np.float32)
    green = (green + 0.6 * np.exp(-((y - 59) ** 2 + (x - 70) ** 2) / 38)).astype(
        np.float32
    )
    for data, color in ((red, "red"), (green, "green")):
        add(
            data,
            f"VIPP review 2D {color} intensity",
            "YX",
            (0.5, 0.4),
            (4.0, -3.0),
            "Aligned synthetic scalar channel with partially overlapping structures; "
            "display colour does not imply quantitative colocalization.",
        )

    # Integer 0.1-micrometre ticks make the authored sphere boundary exact.
    # This is a better-sampled demonstration, not smoothing a segmentation.
    z, y, x = np.indices((48, 64, 80), dtype=np.int32)
    distance_a = (6 * (z - 15)) ** 2 + (5 * (y - 21)) ** 2 + (4 * (x - 23)) ** 2
    distance_b = (6 * (z - 32)) ** 2 + (5 * (y - 44)) ** 2 + (4 * (x - 57)) ** 2
    sphere_a = distance_a / 54**2
    sphere_b = distance_b / 50**2
    volume = (np.exp(-sphere_a) + 0.75 * np.exp(-sphere_b)).astype(np.float32)
    mask = (distance_a <= 54**2) | (distance_b <= 50**2)
    sphere_geometry = {
        "construction_geometry": "analytical physical spheres",
        "coordinate_tick_um": 0.1,
        "centres_zyx_um": [[7.0, 14.5, 17.2], [17.2, 26.0, 30.8]],
        "radii_um": [5.4, 5.0],
        "intensity_definition": "exp(-(distance/radius)^2), amplitudes 1 and 0.75",
        "mask_definition": "distance <= radius; exact integer coordinate ticks",
    }
    for data, suffix in ((volume, "intensity"), (mask, "mask")):
        add(
            data,
            f"VIPP review 3D {suffix}",
            "ZYX",
            (0.6, 0.5, 0.4),
            (-2.0, 4.0, 8.0),
            "Two analytical physical spheres, radii 5.4 and 5.0 micrometres, "
            "on one aligned anisotropic physical grid. "
            "The Boolean mask is construction geometry, not inferred segmentation.",
            geometry=sphere_geometry,
        )

    labels = np.zeros((4, 12, 40, 48), dtype=np.uint16)
    intensities = np.zeros(labels.shape, dtype=np.float32)
    z, y, x = np.indices(labels.shape[1:], dtype=np.float32)
    for frame in range(4):
        first = (z - 4) ** 2 / 4 + (y - 12) ** 2 / 18 + (x - 10 - 3 * frame) ** 2 / 22
        second = (z - 8) ** 2 / 3 + (y - 28) ** 2 / 14 + (x - 35 + 2 * frame) ** 2 / 18
        labels[frame][first <= 1] = 7
        labels[frame][second <= 1] = 42
        intensities[frame] = np.exp(-first) + 0.65 * np.exp(-second)
    for data, suffix in ((intensities, "intensity"), (labels, "labels")):
        add(
            data,
            f"VIPP review time-series {suffix}",
            "TZYX",
            (2.0, 1.2, 0.5, 0.4),
            (6.0, -1.0, 2.0, 5.0),
            "Four aligned timepoints with constructed IDs 7 and 42. This is a "
            "display fixture, not detection, tracking or identity validation.",
            kind="label image" if suffix == "labels" else None,
        )

    rgb = np.stack((volume, 0.75 * np.roll(volume, 3, axis=2), 0.15 * volume), axis=-1)
    rgb = np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    index_x = np.indices(volume.shape, dtype=np.float32)[2]
    index = np.where(mask, index_x / (volume.shape[-1] - 1), 0).astype(np.float32)
    add(
        rgb,
        "VIPP review 3D RGB composite",
        "ZYXC",
        (0.6, 0.5, 0.4, 1.0),
        (-2.0, 4.0, 8.0, 0.0),
        "Explicit 8-bit RGB volume: original colours are retained for review.",
        rgb=True,
        geometry=sphere_geometry,
    )
    add(
        index,
        "VIPP review 3D synthetic index",
        "ZYX",
        (0.6, 0.5, 0.4),
        (-2.0, 4.0, 8.0),
        "Constructed 0–1 spatial colour-scale test, NOT a computed RACC index "
        "or colocalization result. Background is exactly zero.",
        geometry=sphere_geometry,
    )
    return samples


def make_tracking_sample_data(*, seed=20260929):
    """Return seeded spot and label series with independent construction truth.

    Trajectories are authored here without invoking detection or linking. The
    crossing pair deliberately does not claim recoverable biological identity.
    Label IDs change every frame to demonstrate why they are not track IDs.
    """
    from dataclasses import replace

    from .core.metadata import SourceMetadata, image_state_from_array

    samples = []

    def add(data, name, axes, scale, origin, truth, description, *, labels=False):
        metadata = _ome_image_metadata(axes, data.shape)
        metadata["ome"]["multiscales"][0]["datasets"][0][
            "coordinateTransformations"
        ] = [
            {"type": "scale", "scale": list(scale)},
            {"type": "translation", "translation": list(origin)},
        ]
        metadata.update(
            napari_vipp_sample=True,
            napari_vipp_preferred_input=False,
            description=description,
            tracking_ground_truth={"schema_version": 1, **truth},
        )
        if "C" in axes:
            metadata["channel_names"] = ["Independent noise control", "Moving spots"]
        carried = image_state_from_array(
            data,
            layer_metadata=metadata,
            source_name=name,
            defer_statistics=True,
            source=SourceMetadata(
                uri=f"vipp-synthetic:tracking-{'labels' if labels else 'spots'}-v1",
                format="analytical phantom",
                source_uuid=f"vipp-tracking-{'labels' if labels else 'spots'}-v1",
            ),
        )
        if labels:
            carried = replace(carried, kind="label image")
        metadata["vipp_image_state"] = carried.to_dict()
        samples.append(
            (
                data,
                {"name": name, "visible": False, "metadata": metadata},
                "labels" if labels else "image",
            )
        )

    rng = np.random.default_rng(seed)
    spots = rng.normal(0.02, 0.005, (7, 2, 72, 96))
    y, x = np.indices(spots.shape[-2:], dtype=float)
    spot_truth = []
    for frame in range(7):
        if frame == 3:
            continue  # An entire missing frame, not four zero-valued observations.
        for name, center, amplitude, track_id in (
            ("isolated_a", (12, 12 + 3 * frame), 1.0, 1),
            ("isolated_b", (28, 18 + 2 * frame), 0.85, 2),
            ("crossing_c", (48, 30 + 6 * frame), 0.70, None),
            ("crossing_d", (52, 66 - 6 * frame), 0.55, None),
        ):
            spots[frame, 1] += amplitude * np.exp(
                -((y - center[0]) ** 2 + (x - center[1]) ** 2) / (2 * 0.75**2)
            )
            spot_truth.append(
                {
                    "construction_identity": name,
                    "t_index": frame,
                    "center": list(center),
                    "unambiguous_track_id": track_id,
                }
            )
    add(
        spots.astype(np.float32),
        "VIPP synthetic 2D spot tracking",
        "TCYX",
        (0.5, 1.0, 0.5, 0.4),
        (2.0, 0.0, 4.0, 11.0),
        {
            "seed": seed,
            "channel_index": 1,
            "spatial_axis_order": "YX",
            "frame_count": 7,
            "frame_counts": [4, 4, 4, 0, 4, 4, 4],
            "observations": spot_truth,
            "expected_track_count": 4,
            "review_construction_identities": ["crossing_c", "crossing_d"],
            "spacing": [0.5, 0.4],
            "origin": [4.0, 11.0],
            "time_scale": 0.5,
            "time_origin": 2.0,
        },
        "Seeded synthetic moving spots: select Moving spots (C=1). Four spots "
        "are absent at T=3. Two isolated trajectories have known associations; "
        "a crossing pair across the gap demonstrates position-only ambiguity. "
        "Review flags are not probabilities or biological identity validation.",
    )

    labels = np.zeros((6, 16, 32, 40), dtype=np.uint16)
    label_truth = []
    for frame in range(6):
        objects = [("moving_a", (3 + frame, 6, 7 + frame), 10 + frame, 1)]
        if frame != 2:
            objects.append(("moving_b", (10, 20, 28 - frame), 30 + frame, 2))
        if frame >= 3:
            objects.append(("new_c", (5, 24, 10), 50 + frame, 3))
        for name, center, label, track_id in objects:
            labels[(frame, *(slice(value - 1, value + 2) for value in center))] = label
            label_truth.append(
                {
                    "construction_identity": name,
                    "t_index": frame,
                    "center": list(center),
                    "source_label_id": label,
                    # Independent connected components are enumerated in voxel
                    # order: after C appears, its smaller Z puts it before A/B.
                    "label_id": (1 if name == "new_c" else track_id + (frame >= 3)),
                    "unambiguous_track_id": track_id,
                }
            )
    add(
        labels,
        "VIPP synthetic 3D label tracking",
        "TZYX",
        (2.5, 1.5, 0.5, 0.4),
        (11.0, -2.0, 4.0, 8.0),
        {
            "spatial_axis_order": "ZYX",
            "frame_count": 6,
            "frame_counts": [2, 2, 1, 3, 3, 3],
            "observations": label_truth,
            "expected_track_count": 3,
            "spacing": [1.5, 0.5, 0.4],
            "origin": [-2.0, 4.0, 8.0],
            "time_scale": 2.5,
            "time_origin": 11.0,
        },
        "Analytical anisotropic 3D label trajectories. Label IDs change every "
        "frame; object B is absent at T=2 and object C first appears at T=3. "
        "The example explicitly thresholds nonzero voxels and labels connected "
        "components separately per frame before measuring cube centroids. "
        "Source label numbers are not preserved by this explicit segmentation. "
        "Synthetic evidence only: no division, fusion or biological inference.",
        labels=True,
    )
    return samples


def make_detection_sample_data(*, seed=20260928):
    """Plant fixed asymmetric patterns; record construction truth before matching.

    T=1/C=1 is the authored example input. T=0 and the independent control
    channel are intentional decoys that require explicit axis/channel selection.
    Patterns, noise, clipped border copies and absent sites are constructed
    directly, without calling Template Match or Find Peaks.
    """
    samples = []
    for (
        dimensions,
        shape,
        template_shape,
        centers,
        border,
        missing,
        spacing,
        origin,
    ) in (
        (
            2,
            (88, 112),
            (13, 11),
            ((20, 20), (20, 65), (47, 34), (47, 46), (72, 80)),
            (1, 99),
            (70, 18),
            (0.5, 0.4),
            (4.0, 11.0),
        ),
        (
            3,
            (23, 64, 80),
            (7, 9, 11),
            ((5, 14, 15), (5, 14, 31), (12, 40, 24), (16, 44, 61)),
            (0, 30, 60),
            (14, 15, 59),
            (1.5, 0.5, 0.4),
            (-3.0, 4.0, 11.0),
        ),
    ):
        rng = np.random.default_rng(seed + dimensions)
        coordinates = np.indices(template_shape, dtype=np.float64)
        center = (np.asarray(template_shape) - 1) / 2
        widths = (1.0, 1.35, 1.5)[-dimensions:]
        main = sum(
            ((axis - mid) / width) ** 2
            for axis, mid, width in zip(coordinates, center, widths, strict=True)
        )
        offset = (-1, 2, -2)[-dimensions:]
        lobe = sum(
            ((axis - mid - shift) / (width * 0.65)) ** 2
            for axis, mid, shift, width in zip(
                coordinates, center, offset, widths, strict=True
            )
        )
        pattern = np.exp(-main / 2) + 0.65 * np.exp(-lobe / 2)
        signal = np.zeros(shape, dtype=np.float64)

        def plant(location, amplitude, *, signal=signal, pattern=pattern):
            shape, template_shape = signal.shape, pattern.shape
            starts = np.asarray(location) - np.asarray(template_shape) // 2
            stops = starts + template_shape
            target = tuple(
                slice(max(0, a), min(n, b))
                for a, b, n in zip(starts, stops, shape, strict=True)
            )
            source = tuple(
                slice(max(0, -a), min(k, n - a))
                for a, k, n in zip(starts, template_shape, shape, strict=True)
            )
            signal[target] += amplitude * pattern[source]

        for index, location in enumerate(centers):
            plant(location, 1.0 - index * 0.09)
        plant(border, 0.95)
        # The missing location is deliberately not planted.
        data = rng.normal(0.08, 0.015, (2, 2, *shape))
        data[1, 1] += signal
        # A different timepoint cannot accidentally reproduce the answer.
        data[0, 1] += np.flip(signal, axis=-1) * 0.8
        data = data.astype(np.float32)
        axes = "TC" + "ZYX"[-dimensions:]
        metadata = _ome_image_metadata(axes, data.shape)
        metadata["ome"]["multiscales"][0]["datasets"][0][
            "coordinateTransformations"
        ] = [
            {"type": "scale", "scale": [2.0, 1.0, *spacing]},
            {"type": "translation", "translation": [0.0, 0.0, *origin]},
        ]
        metadata.update(
            napari_vipp_sample=True,
            napari_vipp_preferred_input=False,
            channel_names=["Independent noise control", "Repeated pattern"],
            description=(
                "Seeded asymmetric fixed-orientation patterns, a nearby pair, "
                "a clipped border copy, an absent site and independent noise. "
                "Select T=1 and Repeated pattern (C=1); synthetic, not biological data."
            ),
            detection_ground_truth={
                "schema_version": 1,
                "seed": seed + dimensions,
                "time_index": 1,
                "channel_index": 1,
                "spatial_axis_order": "ZYX"[-dimensions:],
                "centers": [list(location) for location in centers],
                "border_center": list(border),
                "missing_center": list(missing),
                "template_shape": list(template_shape),
                "template_center": list(centers[0]),
                "spacing": list(spacing),
                "origin": list(origin),
                "unit": "micrometer",
            },
        )
        samples.append(
            (
                data,
                {
                    "name": f"VIPP synthetic {dimensions}D template detection",
                    "visible": False,
                    "metadata": metadata,
                },
                "image",
            )
        )
    return samples


def make_registration_sample_data():
    """Return analytical registration pairs and whole-volume time-lapse data."""
    from dataclasses import replace

    from .core.metadata import SourceMetadata, image_state_from_array
    from .core.registration_samples import (
        drift_series,
        rigid_volume_pair,
        translation_pair,
    )

    samples = []

    def add(phantom, data, name, axes, *, reference=False, labels=False):
        spacing = {
            key: value
            for key, value in zip(
                "ZYX"[-len(phantom.spacing) :], phantom.spacing, strict=True
            )
        }
        origins = {
            key: value
            for key, value in zip(
                "ZYX"[-len(phantom.origin) :], phantom.origin, strict=True
            )
        }
        scale = [spacing.get(axis, 2.0 if axis == "T" else 1.0) for axis in axes]
        translation = [origins.get(axis, 0.0) for axis in axes]
        metadata = _ome_image_metadata(axes, data.shape)
        metadata["ome"]["multiscales"][0]["datasets"][0][
            "coordinateTransformations"
        ] = [
            {"type": "scale", "scale": scale},
            {"type": "translation", "translation": translation},
        ]
        metadata.update(
            napari_vipp_sample=True,
            napari_vipp_preferred_input=False,
            description=phantom.description,
            registration_ground_truth={
                "schema_version": 1,
                "matrix_direction": "moving to reference",
                "spatial_axis_order": "ZYX"[-len(phantom.spacing) :],
                "unit": "micrometer",
                "matrices": phantom.moving_to_reference,
                "reference_landmarks": phantom.reference_landmarks,
                "moving_landmarks": phantom.moving_landmarks,
            },
        )
        state = image_state_from_array(
            data,
            layer_metadata=metadata,
            source_name=name,
            # The source selector also creates these payloads when listing names.
            # Carry calibration now; calculate display statistics on execution.
            defer_statistics=True,
            source=SourceMetadata(
                uri=f"vipp-synthetic:{phantom.name}",
                format="analytical phantom",
                source_uuid=(
                    f"vipp-registration-{phantom.name}-"
                    f"{'reference' if reference else 'moving'}-v1"
                ),
            ),
        )
        if labels:
            state = replace(state, kind="label image")
        metadata["vipp_image_state"] = state.to_dict()
        if "C" in axes:
            metadata["channel_names"] = ["Registration channel", "Independent reporter"]
        samples.append(
            (
                data,
                {"name": name, "visible": False, "metadata": metadata},
                "labels" if labels else "image",
            )
        )

    for phantom, title in (
        (translation_pair(), "2D translation"),
        (rigid_volume_pair(), "3D rigid"),
    ):
        add(
            phantom,
            phantom.reference,
            f"VIPP registration {title} reference",
            phantom.axes,
            reference=True,
        )
        add(phantom, phantom.moving, f"VIPP registration {title} moving", phantom.axes)
    phantom = drift_series()
    add(phantom, phantom.moving, "VIPP registration XYZ drift time series", "TCZYX")
    add(
        phantom,
        phantom.labels,
        "VIPP registration XYZ drift labels",
        "TZYX",
        labels=True,
    )
    return samples


def _multichannel_volume_sample(z, y, x, rng):
    nuclei = _sphere(z, y, x, center=(6, 48, 62), radii=(15, 420, 520))
    neurite = _tube(y, x, center_y=42, amplitude=9, period=12, width=45)
    puncta = _puncta(z, y, x)
    channels = [
        np.clip(nuclei * 0.85 + rng.normal(0, 0.025, nuclei.shape), 0, 1),
        np.clip(neurite * 0.75 + rng.normal(0, 0.025, nuclei.shape), 0, 1),
        np.clip(puncta * 0.9 + rng.normal(0, 0.02, nuclei.shape), 0, 1),
    ]
    data = (np.stack(channels, axis=0) * 65535).astype(np.uint16)
    metadata = {
        "name": "VIPP synthetic multichannel volume",
        "visible": False,
        "metadata": {
            "napari_vipp_sample": True,
            "napari_vipp_preferred_input": False,
            "channel_names": [
                "DAPI-like nuclei",
                "FITC-like neurites",
                "TRITC-like puncta",
            ],
            **_ome_image_metadata("CZYX", data.shape),
        },
    }
    return data, metadata, "image"


def _gpu_segmentation_cleanup_sample():
    """Return four 3D objects plus one speck and one enclosed cavity."""

    z, y, x = np.indices((12, 96, 128), dtype=np.float32)
    cleanup = np.zeros((12, 96, 128), dtype=np.float32)

    def ellipsoid(center, radii):
        return (
            ((z - center[0]) / radii[0]) ** 2
            + ((y - center[1]) / radii[1]) ** 2
            + ((x - center[2]) / radii[2]) ** 2
            <= 1
        )

    for center, radii, intensity in (
        ((3, 22, 24), (2.5, 7, 8), 42_000),
        ((8, 24, 76), (2.5, 8, 7), 38_000),
        ((4, 66, 44), (2.5, 7, 7), 46_000),
        ((8, 68, 96), (2.5, 8, 8), 40_000),
    ):
        cleanup[ellipsoid(center, radii)] = intensity

    # The first object has one robust enclosed cavity after Gaussian filtering.
    cleanup[ellipsoid((3, 22, 24), (1.2, 3.5, 3.5))] = 0
    # This 19-voxel source sphere remains a 19-voxel isolated mask component
    # at the example threshold, just below its authored 22-voxel cutoff.
    cleanup[ellipsoid((6, 45, 112), (1.5, 1.5, 1.5))] = 65_535

    data = np.stack(
        (
            np.zeros_like(cleanup),
            np.zeros_like(cleanup),
            cleanup,
        ),
        axis=0,
    ).astype(np.uint16)
    metadata = {
        "name": "VIPP synthetic GPU segmentation cleanup",
        "visible": False,
        "metadata": {
            "napari_vipp_sample": True,
            "napari_vipp_preferred_input": False,
            "description": (
                "Deterministic four-object volume with one removable speck "
                "and one fillable cavity for the GPU segmentation example."
            ),
            "channel_names": ["Empty control 1", "Empty control 2", "Cleanup mask"],
            **_ome_image_metadata("CZYX", data.shape),
        },
    }
    return data, metadata, "image"


def _threshold_gallery_sample():
    """Return a compact, clearly bimodal 3D fluorescence phantom."""

    z, y, x = np.indices((8, 64, 80), dtype=np.float32)
    foreground = (
        ((z - 3.5) / 2.8) ** 2
        + ((y - 24) / 16.0) ** 2
        + ((x - 26) / 18.0) ** 2
        <= 1
    ) | (
        ((z - 4.5) / 2.2) ** 2
        + ((y - 44) / 13.0) ** 2
        + ((x - 58) / 14.0) ** 2
        <= 1
    )
    rng = np.random.default_rng(20260903)
    data = rng.normal(35.0, 6.0, foreground.shape)
    data[foreground] = rng.normal(170.0, 9.0, int(foreground.sum()))
    data = np.clip(data, 0, 255).astype(np.uint8)

    metadata = {
        "name": "VIPP synthetic threshold gallery",
        "visible": False,
        "metadata": {
            "napari_vipp_sample": True,
            "napari_vipp_preferred_input": False,
            "description": (
                "Compact noisy ZYX phantom with separated background and "
                "foreground intensity populations for comparing global and "
                "local threshold inspectors, including Minimum threshold."
            ),
            **_ome_image_metadata("ZYX", data.shape),
        },
    }
    return data, metadata, "image"


def _time_lapse_sample(z, y, x, rng):
    frames = []
    for time_index in range(5):
        shift = time_index * 4
        nuclei = _sphere(
            z,
            y,
            x,
            center=(6, 46 + time_index, 52 + shift),
            radii=(15, 360, 430),
        )
        neurite = _tube(
            y,
            x,
            center_y=38 + time_index * 2,
            amplitude=8 + time_index,
            period=11,
            width=44,
        )
        reporter = np.exp(-((x - 82 + shift) ** 2 + (y - 58) ** 2) / 340)
        channels = [
            np.clip(nuclei * 0.8 + rng.normal(0, 0.025, nuclei.shape), 0, 1),
            np.clip(neurite * 0.65 + rng.normal(0, 0.025, nuclei.shape), 0, 1),
            np.clip(reporter * 0.75 + rng.normal(0, 0.02, nuclei.shape), 0, 1),
        ]
        frames.append(np.stack(channels, axis=0))
    data = (np.stack(frames, axis=0) * 65535).astype(np.uint16)
    metadata = {
        "name": "VIPP synthetic time-lapse multichannel",
        "metadata": {
            "napari_vipp_sample": True,
            "napari_vipp_preferred_input": True,
            "channel_names": [
                "DAPI-like nuclei",
                "FITC-like neurites",
                "mCherry-like reporter",
            ],
            **_ome_image_metadata("TCZYX", data.shape),
        },
    }
    return data, metadata, "image"


def _measurement_summary_sample():
    """Return a small time series with deterministic object areas."""
    data = np.zeros((3, 64, 64), dtype=np.uint16)
    # Areas per timepoint are:
    # t0: 24, 30
    # t1: 12, 20, 28
    # t2: 40
    objects = (
        ((0, slice(8, 12), slice(8, 14)), 24_000),
        ((0, slice(30, 36), slice(20, 25)), 26_000),
        ((1, slice(8, 11), slice(8, 12)), 28_000),
        ((1, slice(24, 28), slice(24, 29)), 30_000),
        ((1, slice(42, 46), slice(40, 47)), 32_000),
        ((2, slice(18, 23), slice(18, 26)), 34_000),
    )
    for index, value in objects:
        data[index] = value

    yy, xx = np.indices(data.shape[-2:], dtype=np.uint16)
    background = ((yy + xx) % 32).astype(np.uint16)
    data += background[None, :, :]

    metadata = {
        "name": "VIPP synthetic measurement summary",
        "visible": False,
        "metadata": {
            "napari_vipp_sample": True,
            "napari_vipp_preferred_input": False,
            "description": (
                "Time-series object sample with known per-timepoint object "
                "counts and areas for validating measurement summaries."
            ),
            **_ome_image_metadata("TYX", data.shape),
        },
    }
    return data, metadata, "image"


def _object_morphology_sample():
    """Return separated 2D objects with varied shapes for morphology metrics."""
    yy, xx = np.indices((80, 104), dtype=np.float32)
    data = np.zeros((80, 104), dtype=np.uint16)

    circle = (yy - 20) ** 2 + (xx - 20) ** 2 <= 8**2
    ellipse = ((yy - 20) / 6) ** 2 + ((xx - 62) / 15) ** 2 <= 1
    rectangle = (yy >= 46) & (yy < 64) & (xx >= 10) & (xx < 31)
    concave = ((yy >= 43) & (yy < 68) & (xx >= 58) & (xx < 65)) | (
        (yy >= 61) & (yy < 68) & (xx >= 58) & (xx < 88)
    )

    data[circle] = 36_000
    data[ellipse] = 42_000
    data[rectangle] = 48_000
    data[concave] = 54_000
    background = ((yy + xx) % 64).astype(np.uint16)
    data += background

    metadata = {
        "name": "VIPP synthetic object morphology",
        "visible": False,
        "metadata": {
            "napari_vipp_sample": True,
            "napari_vipp_preferred_input": False,
            "description": (
                "Separated 2D circle, ellipse, rectangle, and concave objects "
                "for validating derived object morphology, circularity, and Hu "
                "moment measurements."
            ),
            **_ome_image_metadata("YX", data.shape),
        },
    }
    return data, metadata, "image"


def _measurement_plot_sample(
    *, seed=20260915, object_count=60, size_factor=1.0, intensity_factor=1.0
):
    """Return 60 isolated ellipses with deliberately varied shape and signal.

    This is a deterministic illustration, not biological observations. Larger
    ellipses are deliberately brighter so area/intensity plots have an easily
    checkable relationship; orientation and elongation vary independently.
    """
    if not 1 <= object_count <= 60 or not 0.5 <= size_factor <= 1.12:
        raise ValueError("Plot sample requires 1–60 objects and size factor 0.5–1.12.")
    if not 0.5 <= intensity_factor <= 1.3:
        raise ValueError("Plot sample intensity factor must be 0.5–1.3.")
    yy, xx = np.indices((384, 640), dtype=np.float32)
    rng = np.random.default_rng(seed)
    data = rng.integers(80, 240, size=yy.shape, dtype=np.uint16)
    for index in range(object_count):
        row, column = divmod(index, 10)
        cy = 32 + row * 64 + rng.uniform(-3, 3)
        cx = 32 + column * 64 + rng.uniform(-3, 3)
        # Two overlapping size populations, mixed throughout the same image.
        major_radius = rng.uniform(10, 15) if index % 2 else rng.uniform(18, 25)
        major_radius *= size_factor
        aspect_ratio = rng.uniform(1.05, 2.65)
        minor_radius = major_radius / aspect_ratio
        angle = rng.uniform(0, np.pi)
        dx, dy = xx - cx, yy - cy
        along = dx * np.cos(angle) + dy * np.sin(angle)
        across = -dx * np.sin(angle) + dy * np.cos(angle)
        radius_squared = (along / major_radius) ** 2 + (across / minor_radius) ** 2
        mask = radius_squared <= 1
        # Positive size/signal association is built in, not a fitted discovery.
        level = (11_000 + 14 * np.pi * major_radius * minor_radius) * intensity_factor
        texture = rng.normal(0, 320, int(mask.sum()))
        data[mask] = np.rint(
            level + 1500 * (1 - radius_squared[mask]) + texture
        ).astype(np.uint16)
    metadata = _ome_image_metadata("YX", data.shape)
    metadata["ome"]["multiscales"][0]["datasets"][0][
        "coordinateTransformations"
    ][0]["scale"] = [0.5, 0.5]
    return data, {
        "name": "VIPP synthetic measurement plots",
        "visible": False,
        "metadata": {
            "napari_vipp_sample": True,
            "napari_vipp_preferred_input": False,
            "description": (
                f"One synthetic 2D image containing {object_count} separated "
                "ellipses at "
                "0.5 micrometer/pixel. Size, elongation and orientation vary; "
                "larger objects are deliberately brighter. Not biological data "
                "or independent experimental replicates."
            ),
            **metadata,
        },
    }, "image"


def _mesh_morphology_sample():
    """Return separated 3D objects for mesh/surface morphology validation."""
    z, y, x = np.indices((24, 84, 104), dtype=np.float32)
    data = np.zeros((24, 84, 104), dtype=np.uint16)

    sphere = ((z - 7) / 3.0) ** 2 + ((y - 22) / 10.0) ** 2 + (
        (x - 22) / 10.0
    ) ** 2 <= 1
    ellipsoid = ((z - 13) / 5.0) ** 2 + ((y - 22) / 7.0) ** 2 + (
        (x - 68) / 15.0
    ) ** 2 <= 1
    cuboid = (
        (z >= 5)
        & (z < 12)
        & (y >= 50)
        & (y < 68)
        & (x >= 10)
        & (x < 36)
    )
    lobe_left = ((z - 16) / 3.0) ** 2 + ((y - 56) / 9.0) ** 2 + (
        (x - 62) / 9.0
    ) ** 2 <= 1
    lobe_right = ((z - 16) / 3.0) ** 2 + ((y - 56) / 9.0) ** 2 + (
        (x - 82) / 9.0
    ) ** 2 <= 1
    bridge = (
        (z >= 14)
        & (z <= 18)
        & (y >= 52)
        & (y <= 60)
        & (x >= 62)
        & (x <= 82)
    )

    data[sphere] = 34_000
    data[ellipsoid] = 40_000
    data[cuboid] = 46_000
    data[lobe_left | lobe_right | bridge] = 52_000
    data[2, 78, 96] = 58_000
    data[2, 78, 97] = 58_000

    foreground_texture = ((z * 3 + y + x) % 96).astype(np.uint16)
    data += foreground_texture * (data > 0)

    metadata_block = _ome_image_metadata("ZYX", data.shape)
    metadata_block["ome"]["multiscales"][0]["datasets"][0][
        "coordinateTransformations"
    ][0]["scale"] = [2.0, 0.5, 0.5]
    metadata = {
        "name": "VIPP synthetic 3D mesh morphology",
        "visible": False,
        "metadata": {
            "napari_vipp_sample": True,
            "napari_vipp_preferred_input": False,
            "description": (
                "Separated 3D sphere-like, ellipsoid, cuboid, concave dumbbell, "
                "and tiny objects with anisotropic Z/Y/X scale for validating "
                "mesh surface, volume, convex hull, and sphericity metrics."
            ),
            **metadata_block,
        },
    }
    return data, metadata, "image"


def _skeleton_network_sample():
    """Return a sparse 3D network with known endpoints, branches, and spur."""
    data = np.zeros((11, 64, 64), dtype=np.uint16)
    signal = np.uint16(48_000)

    center = (5, 32, 32)
    data[center[0], center[1], 14:51] = signal
    data[center[0], 12:45, center[2]] = signal
    data[2:6, center[1], center[2]] = signal
    data[6, center[1], center[2]] = signal  # short terminal spur

    data[8, 50, 45:52] = signal  # separate linear component
    data[9, 10, 10] = signal  # isolated skeleton voxel

    metadata = {
        "name": "VIPP synthetic skeleton network",
        "visible": False,
        "metadata": {
            "napari_vipp_sample": True,
            "napari_vipp_preferred_input": False,
            "description": (
                "Sparse 3D skeleton-style network with a junction, terminal "
                "branches, a short spur, a separate component, and an isolated "
                "voxel for validating skeleton QC and pruning nodes."
            ),
            **_ome_image_metadata("ZYX", data.shape),
        },
    }
    return data, metadata, "image"


def _advanced_skeleton_network_sample():
    """Return a multi-timepoint 3D skeleton with loops, branches, and fragments."""
    data = np.zeros((2, 17, 96, 96), dtype=np.uint16)
    signal = np.uint16(52_000)

    # Frame 0: a connected loop/cross network with 3D branches, a separate
    # Y-shaped fragment, a pure cycle, short spurs, and an isolated voxel.
    _draw_rectangle_zyx(data[0], z=8, y0=22, y1=66, x0=22, x1=72, value=signal)
    _draw_line_zyx(data[0], (8, 22, 47), (8, 66, 47), signal)
    _draw_line_zyx(data[0], (8, 44, 22), (8, 44, 72), signal)
    _draw_line_zyx(data[0], (3, 44, 47), (13, 44, 47), signal)
    _draw_line_zyx(data[0], (8, 44, 47), (3, 33, 34), signal)
    _draw_line_zyx(data[0], (8, 44, 47), (13, 58, 64), signal)
    _draw_line_zyx(data[0], (8, 22, 47), (8, 14, 47), signal)
    _draw_line_zyx(data[0], (8, 66, 72), (8, 70, 76), signal)

    _draw_line_zyx(data[0], (5, 76, 12), (5, 76, 34), signal)
    _draw_line_zyx(data[0], (5, 76, 23), (5, 66, 18), signal)
    _draw_line_zyx(data[0], (5, 76, 23), (9, 83, 29), signal)
    _draw_rectangle_zyx(data[0], z=13, y0=10, y1=22, x0=76, x1=88, value=signal)
    _draw_line_zyx(data[0], (2, 88, 6), (2, 88, 15), signal)
    _draw_line_zyx(data[0], (2, 88, 11), (4, 92, 11), signal)
    _draw_line_zyx(data[0], (1, 5, 5), (1, 5, 13), signal)
    _draw_line_zyx(data[0], (1, 5, 9), (1, 10, 9), signal)
    data[0, 15, 88, 88] = signal

    # Frame 1: a shifted, more fragmented version with two looped components,
    # a long 3D trunk, several terminal branches, and isolated noise voxels.
    _draw_rectangle_zyx(data[1], z=7, y0=18, y1=58, x0=18, x1=58, value=signal)
    _draw_line_zyx(data[1], (7, 38, 18), (7, 38, 58), signal)
    _draw_line_zyx(data[1], (2, 38, 38), (14, 38, 38), signal)
    _draw_line_zyx(data[1], (7, 38, 38), (2, 24, 24), signal)
    _draw_line_zyx(data[1], (7, 38, 38), (12, 52, 54), signal)
    _draw_line_zyx(data[1], (7, 18, 38), (7, 10, 32), signal)
    _draw_line_zyx(data[1], (7, 58, 58), (7, 64, 66), signal)

    _draw_rectangle_zyx(data[1], z=11, y0=58, y1=78, x0=64, x1=84, value=signal)
    _draw_line_zyx(data[1], (11, 68, 64), (11, 68, 84), signal)
    _draw_line_zyx(data[1], (11, 68, 74), (15, 84, 74), signal)
    _draw_line_zyx(data[1], (3, 78, 18), (3, 88, 18), signal)
    data[1, 1, 88, 88] = signal
    data[1, 15, 8, 86] = signal

    metadata_block = _ome_image_metadata("TZYX", data.shape)
    metadata_block["ome"]["multiscales"][0]["datasets"][0][
        "coordinateTransformations"
    ][0]["scale"] = [1.0, 1.2, 0.25, 0.25]
    metadata = {
        "name": "VIPP synthetic advanced skeleton network",
        "visible": False,
        "metadata": {
            "napari_vipp_sample": True,
            "napari_vipp_preferred_input": False,
            "description": (
                "Two-timepoint sparse 3D skeleton-style network with loops, "
                "junction-rich grid components, 3D terminal branches, separate "
                "fragments, short spurs, isolated voxels, and anisotropic "
                "spatial calibration for stress-testing skeleton graph outputs."
            ),
            **metadata_block,
        },
    }
    return data, metadata, "image"


def _colocalization_sample(rng):
    """Return two-channel 3D structures with known partial colocalization."""
    z, y, x = np.indices((10, 80, 96), dtype=np.float32)
    data = np.zeros((2, 10, 80, 96), dtype=np.float32)

    channel_1_shared = (
        ((z - 4.5) / 2.4) ** 2
        + ((y - 39) / 13.0) ** 2
        + ((x - 42) / 15.0) ** 2
        <= 1
    )
    channel_2_shared = (
        ((z - 4.5) / 2.4) ** 2
        + ((y - 41) / 13.0) ** 2
        + ((x - 50) / 15.0) ** 2
        <= 1
    )
    channel_1_only = (
        ((z - 3.0) / 1.8) ** 2
        + ((y - 20) / 7.0) ** 2
        + ((x - 24) / 7.0) ** 2
        <= 1
    )
    channel_2_only = (
        ((z - 6.5) / 2.0) ** 2
        + ((y - 58) / 8.0) ** 2
        + ((x - 72) / 9.0) ** 2
        <= 1
    )
    channel_1_puncta = (
        ((z - 7) / 1.1) ** 2
        + ((y - 24) / 3.0) ** 2
        + ((x - 70) / 3.0) ** 2
        <= 1
    )
    channel_2_puncta = (
        ((z - 7) / 1.1) ** 2
        + ((y - 27) / 3.0) ** 2
        + ((x - 73) / 3.0) ** 2
        <= 1
    )

    data[0, channel_1_shared] = 0.72
    data[1, channel_2_shared] = 0.78
    data[0, channel_1_only] = 0.86
    data[1, channel_2_only] = 0.82
    data[0, channel_1_puncta] = 0.95
    data[1, channel_2_puncta] = 0.90

    gradient = (x / max(float(x.max()), 1.0)) * 0.05
    data[0] += gradient
    data[1] += np.flip(gradient, axis=-1)
    data += rng.normal(0.0, 0.018, size=data.shape)
    data = (np.clip(data, 0.0, 1.0) * 65535).astype(np.uint16)

    metadata_block = _ome_image_metadata("CZYX", data.shape)
    metadata_block["ome"]["multiscales"][0]["datasets"][0][
        "coordinateTransformations"
    ][0]["scale"] = [1.0, 1.0, 0.35, 0.35]
    metadata = {
        "name": "VIPP synthetic colocalization",
        "visible": False,
        "metadata": {
            "napari_vipp_sample": True,
            "napari_vipp_preferred_input": False,
            "channel_names": [
                "Channel 1 partial-overlap objects",
                "Channel 2 partial-overlap objects",
            ],
            "description": (
                "Two-channel 3D fluorescence sample with one partially "
                "overlapping object pair, single-channel-only objects, offset "
                "puncta, background gradients, and noise for validating "
                "colocalization thresholds, overlays, scatter plots, and RACC."
            ),
            **metadata_block,
        },
    }
    return data, metadata, "image"


def _deconvolution_image_sample():
    """Return a blurred/noisy 2D image for PSF-aware restoration review."""
    yy, xx = np.indices((96, 96), dtype=np.float32)
    clean = np.zeros((96, 96), dtype=np.float32)
    objects = (
        (28.0, 28.0, 4.5, 1.00),
        (34.0, 62.0, 6.0, 0.85),
        (62.0, 38.0, 5.0, 0.75),
        (68.0, 70.0, 3.5, 0.95),
    )
    for cy, cx, radius, intensity in objects:
        clean += intensity * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / radius**2)
    clean += 0.08 * (xx / max(float(xx.max()), 1.0))
    psf = _synthetic_deconvolution_psf()
    blurred = _convolve_same_reflect(clean, psf)
    rng = np.random.default_rng(123)
    noisy = np.clip(
        blurred + rng.normal(0.0, 0.018, size=blurred.shape).astype(np.float32),
        0.0,
        None,
    )
    data = (noisy / max(float(noisy.max()), 1e-6) * 65535).astype(np.uint16)
    metadata = {
        "name": "VIPP synthetic deconvolution image",
        "visible": False,
        "metadata": {
            "napari_vipp_sample": True,
            "napari_vipp_preferred_input": False,
            "description": (
                "Blurred and noisy 2D bead/object image for reviewing "
                "Richardson-Lucy and Richardson-Lucy TV deconvolution with a "
                "separate measured PSF sample."
            ),
            **_ome_image_metadata("YX", data.shape),
        },
    }
    metadata["metadata"]["ome"]["multiscales"][0]["datasets"][0][
        "coordinateTransformations"
    ][0]["scale"] = [0.12, 0.12]
    return data, metadata, "image"


def _measured_psf_sample():
    """Return a compact measured-PSF-like kernel with mild background error."""
    clean = _synthetic_deconvolution_psf(size=15, sigma=1.45)
    yy, xx = np.indices(clean.shape, dtype=np.float32)
    ring = 0.004 * np.sin(xx * 0.9) - 0.003 * np.cos(yy * 0.7)
    measured = (clean + ring).astype(np.float32)
    metadata = {
        "name": "VIPP synthetic measured PSF",
        "visible": False,
        "metadata": {
            "napari_vipp_sample": True,
            "napari_vipp_preferred_input": False,
            "description": (
                "Compact 2D measured-PSF-style kernel with small background "
                "offsets so Prepare / Validate PSF can clip, center, and "
                "normalize it before deconvolution."
            ),
            **_ome_image_metadata("YX", measured.shape),
        },
    }
    metadata["metadata"]["ome"]["multiscales"][0]["datasets"][0][
        "coordinateTransformations"
    ][0]["scale"] = [0.12, 0.12]
    return measured.astype(np.float32, copy=False), metadata, "image"


def _deconvolution_volume_sample():
    """Return a blurred/noisy 3D volume for PSF-aware restoration review."""
    z, y, x = np.indices((9, 48, 56), dtype=np.float32)
    clean = np.zeros((9, 48, 56), dtype=np.float32)
    objects = (
        (3.0, 17.0, 18.0, 1.5, 4.5, 4.0, 1.00),
        (5.0, 30.0, 34.0, 1.8, 5.0, 6.0, 0.85),
        (6.0, 18.0, 42.0, 1.3, 3.5, 3.5, 0.70),
    )
    for cz, cy, cx, rz, ry, rx, intensity in objects:
        clean += intensity * np.exp(
            -(
                ((z - cz) ** 2) / max(rz**2, 1e-6)
                + ((y - cy) ** 2) / max(ry**2, 1e-6)
                + ((x - cx) ** 2) / max(rx**2, 1e-6)
            )
        )
    clean += 0.05 * (x / max(float(x.max()), 1.0))
    clean += 0.03 * (z / max(float(z.max()), 1.0))
    psf = _synthetic_deconvolution_psf_3d()
    blurred = _convolve_same_reflect(clean, psf)
    rng = np.random.default_rng(321)
    noisy = np.clip(
        blurred + rng.normal(0.0, 0.014, size=blurred.shape).astype(np.float32),
        0.0,
        None,
    )
    data = (noisy / max(float(noisy.max()), 1e-6) * 65535).astype(np.uint16)
    metadata_block = _ome_image_metadata("ZYX", data.shape)
    metadata_block["ome"]["multiscales"][0]["datasets"][0][
        "coordinateTransformations"
    ][0]["scale"] = [0.35, 0.12, 0.12]
    metadata = {
        "name": "VIPP synthetic 3D deconvolution volume",
        "visible": False,
        "metadata": {
            "napari_vipp_sample": True,
            "napari_vipp_preferred_input": False,
            "description": (
                "Small blurred and noisy ZYX volume with anisotropic Z/Y/X "
                "scale for reviewing volumetric Richardson-Lucy and "
                "Richardson-Lucy TV deconvolution."
            ),
            **metadata_block,
        },
    }
    return data, metadata, "image"


def _measured_psf_3d_sample():
    """Return a compact 3D measured-PSF-like kernel with mild background error."""
    clean = _synthetic_deconvolution_psf_3d(
        z_size=5,
        xy_size=9,
        sigma_z=0.95,
        sigma_xy=1.35,
    )
    z, y, x = np.indices(clean.shape, dtype=np.float32)
    ripple = 0.0025 * np.sin(x * 1.1) - 0.002 * np.cos(y * 0.8)
    ripple += 0.0015 * (z - z.mean())
    measured = (clean + ripple).astype(np.float32)
    metadata_block = _ome_image_metadata("ZYX", measured.shape)
    metadata_block["ome"]["multiscales"][0]["datasets"][0][
        "coordinateTransformations"
    ][0]["scale"] = [0.35, 0.12, 0.12]
    metadata = {
        "name": "VIPP synthetic 3D measured PSF",
        "visible": False,
        "metadata": {
            "napari_vipp_sample": True,
            "napari_vipp_preferred_input": False,
            "description": (
                "Compact ZYX measured-PSF-style kernel with slight background "
                "offsets for validating 3D PSF preparation and deconvolution."
            ),
            **metadata_block,
        },
    }
    return measured.astype(np.float32, copy=False), metadata, "image"


def _synthetic_deconvolution_psf(
    *,
    size: int = 15,
    sigma: float = 1.7,
) -> np.ndarray:
    coords = np.arange(size, dtype=np.float32) - size // 2
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    psf = np.exp(-(yy**2 + xx**2) / (2.0 * float(sigma) ** 2))
    psf += 0.03 * np.exp(-(yy**2 + xx**2) / (2.0 * (float(sigma) * 2.2) ** 2))
    psf = np.maximum(psf, 0.0)
    return (psf / psf.sum(dtype=np.float64)).astype(np.float32)


def _synthetic_deconvolution_psf_3d(
    *,
    z_size: int = 5,
    xy_size: int = 9,
    sigma_z: float = 1.15,
    sigma_xy: float = 1.55,
) -> np.ndarray:
    z_coords = np.arange(z_size, dtype=np.float32) - z_size // 2
    xy_coords = np.arange(xy_size, dtype=np.float32) - xy_size // 2
    zz, yy, xx = np.meshgrid(z_coords, xy_coords, xy_coords, indexing="ij")
    psf = np.exp(
        -(
            (zz**2) / (2.0 * float(sigma_z) ** 2)
            + (yy**2 + xx**2) / (2.0 * float(sigma_xy) ** 2)
        )
    )
    psf += 0.025 * np.exp(
        -(
            (zz**2) / (2.0 * (float(sigma_z) * 1.8) ** 2)
            + (yy**2 + xx**2) / (2.0 * (float(sigma_xy) * 2.2) ** 2)
        )
    )
    psf = np.maximum(psf, 0.0)
    return (psf / psf.sum(dtype=np.float64)).astype(np.float32)


def _convolve_same_reflect(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    image = np.asarray(image, dtype=np.float32)
    kernel = np.asarray(kernel, dtype=np.float32)
    pad_width = tuple((size // 2, size // 2) for size in kernel.shape)
    padded = np.pad(image, pad_width, mode="reflect")
    output = np.zeros_like(image, dtype=np.float32)
    base_slices = tuple(slice(0, size) for size in image.shape)
    for kernel_index in np.ndindex(kernel.shape):
        slices = tuple(
            slice(offset, offset + base_slice.stop)
            for offset, base_slice in zip(kernel_index, base_slices, strict=True)
        )
        output += kernel[kernel_index] * padded[slices]
    return output


def _draw_line_zyx(
    target: np.ndarray,
    start: tuple[int, int, int],
    end: tuple[int, int, int],
    value: np.uint16,
) -> None:
    start_array = np.asarray(start, dtype=np.float32)
    end_array = np.asarray(end, dtype=np.float32)
    steps = int(np.max(np.abs(end_array - start_array))) + 1
    for point in np.linspace(start_array, end_array, steps):
        z_index, y_index, x_index = np.rint(point).astype(int)
        target[z_index, y_index, x_index] = value


def _draw_rectangle_zyx(
    target: np.ndarray,
    *,
    z: int,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    value: np.uint16,
) -> None:
    _draw_line_zyx(target, (z, y0, x0), (z, y0, x1), value)
    _draw_line_zyx(target, (z, y1, x0), (z, y1, x1), value)
    _draw_line_zyx(target, (z, y0, x0), (z, y1, x0), value)
    _draw_line_zyx(target, (z, y0, x1), (z, y1, x1), value)


def _ome_image_metadata(axis_order: str, shape: tuple[int, ...]) -> dict:
    axes = [_axis_metadata(name) for name in axis_order]
    scale = [
        1.0 if axis["type"] in {"time", "channel"} else 0.45
        for axis in axes
    ]
    return {
        "ome": {
            "version": "0.5",
            "multiscales": [
                {
                    "name": axis_order,
                    "axes": axes,
                    "datasets": [
                        {
                            "path": "0",
                            "coordinateTransformations": [
                                {"type": "scale", "scale": scale}
                            ],
                        }
                    ],
                }
            ],
        },
        "vipp_axis_order": axis_order,
        "vipp_shape": tuple(int(size) for size in shape),
    }


def _axis_metadata(name: str) -> dict[str, str]:
    normalized = name.lower()
    if normalized == "t":
        return {"name": "t", "type": "time", "unit": "second"}
    if normalized == "c":
        return {"name": "c", "type": "channel"}
    return {"name": normalized, "type": "space", "unit": "micrometer"}


def _sphere(z, y, x, center=(6, 48, 62), radii=(15, 420, 520)):
    cz, cy, cx = center
    rz, ry, rx = radii
    return ((z - cz) ** 2 / rz + (y - cy) ** 2 / ry + (x - cx) ** 2 / rx) < 1


def _tube(y, x, center_y=42, amplitude=9, period=12, width=45):
    return np.exp(-((y - center_y - amplitude * np.sin(x / period)) ** 2) / width)


def _puncta(z, y, x):
    centers = [
        (4, 35, 48, 1.0, 3.0, 46.0, 46.0),
        (7, 58, 76, 1.0, 3.0, 46.0, 46.0),
        (8, 46, 92, 1.0, 3.0, 46.0, 46.0),
        (5, 67, 56, 0.8, 1.0, 8.0, 8.0),
        (6, 48, 2, 0.9, 3.0, 46.0, 46.0),
    ]
    signal = np.zeros_like(z, dtype=np.float32)
    for cz, cy, cx, amplitude, z_width, y_width, x_width in centers:
        signal += amplitude * np.exp(
            -(
                (z - cz) ** 2 / z_width
                + (y - cy) ** 2 / y_width
                + (x - cx) ** 2 / x_width
            )
        )
    return np.clip(signal, 0, 1)
