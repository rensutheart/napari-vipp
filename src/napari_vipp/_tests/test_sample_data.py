from __future__ import annotations

from skimage.filters import threshold_minimum

from napari_vipp._sample_data import make_sample_data


def test_fluorescence_restoration_inputs_are_deterministic_and_calibrated():
    import numpy as np

    from napari_vipp._sample_data import (
        RESTORATION_SAMPLE_NAMES,
        make_restoration_sample,
        make_restoration_sample_data,
    )
    from napari_vipp.core.metadata import image_state_from_array

    samples = make_restoration_sample_data()
    image, psf = [data for data, _, _ in samples]
    assert image.shape == (16, 512, 512) and psf.shape == (9, 17, 17)
    for name, (data, kwargs, kind) in zip(
        RESTORATION_SAMPLE_NAMES, samples, strict=True
    ):
        assert kind == "image" and kwargs["name"] == name
        assert data.dtype == np.float32 and np.isfinite(data).all() and data.min() >= 0
        np.testing.assert_array_equal(data, make_restoration_sample(name)[0])
        state = image_state_from_array(data, layer_metadata=kwargs["metadata"])
        assert state.axis_order == "ZYX" and state.spatial_axes_explicit
        assert (
            tuple(a.scale for a in state.axes) == kwargs["scale"] == (0.30, 0.10, 0.10)
        )
        assert all(a.unit == "micrometer" for a in state.axes)
    np.testing.assert_allclose(np.sum(psf, dtype=np.float64), 1.0, atol=1e-7)
    np.testing.assert_array_equal(psf, psf[::-1, ::-1, ::-1])
    assert np.unravel_index(psf.argmax(), psf.shape) == (4, 8, 8)

    # Each of the three cell areas is distinctly brighter than empty background.
    mip = image.max(axis=0)
    bg = np.percentile(mip[:48, :48], 95)
    for region in (mip[95:190, 95:215], mip[170:270, 310:400], mip[315:428, 130:250]):
        assert np.median(region) > 2 * bg


def test_source_menu_lists_restoration_without_building_unrequested_arrays(
    qtbot, monkeypatch
):
    from napari_vipp import _widget
    from napari_vipp._sample_data import (
        RESTORATION_SAMPLE_NAMES,
        make_restoration_sample,
    )
    from napari_vipp._tests.test_widget import _Viewer

    observed, psf = RESTORATION_SAMPLE_NAMES
    calls = []

    def load(name):
        assert name == psf
        calls.append(name)
        return make_restoration_sample(name)

    monkeypatch.setattr(_widget, "make_restoration_sample", load)
    editor = _widget.VippWidget(_Viewer(), defer_initial_run=True)
    qtbot.addWidget(editor)
    names = editor._sample_names()
    assert tuple(names[-2:]) == RESTORATION_SAMPLE_NAMES
    assert "VIPP synthetic volume" in editor._sample_payloads("VIPP synthetic volume")
    assert not calls
    kernel = editor._sample_payloads(psf)[psf]
    assert editor._sample_payloads(psf)[psf] is kernel
    assert not kernel.data.flags.writeable
    assert observed not in editor._sample_payloads()
    assert editor._sample_names() == names
    assert calls == [psf]


def test_sample_data_includes_grayscale_multichannel_and_timelapse():
    samples = make_sample_data()

    names = [metadata["name"] for _data, metadata, _layer_type in samples]
    shapes = [data.shape for data, _metadata, _layer_type in samples]
    axis_orders = [
        metadata["metadata"]["vipp_axis_order"]
        for _data, metadata, _layer_type in samples
    ]
    preferred_flags = [
        metadata["metadata"].get("napari_vipp_preferred_input", False)
        for _data, metadata, _layer_type in samples
    ]

    assert names == [
        "VIPP synthetic volume",
        "VIPP synthetic multichannel volume",
        "VIPP synthetic time-lapse multichannel",
        "VIPP synthetic measurement summary",
        "VIPP synthetic object morphology",
        "VIPP synthetic 3D mesh morphology",
        "VIPP synthetic skeleton network",
        "VIPP synthetic advanced skeleton network",
        "VIPP synthetic colocalization",
        "VIPP synthetic deconvolution image",
        "VIPP synthetic measured PSF",
        "VIPP synthetic 3D deconvolution volume",
        "VIPP synthetic 3D measured PSF",
        "VIPP synthetic GPU segmentation cleanup",
        "VIPP synthetic threshold gallery",
        "VIPP synthetic measurement plots",
        "VIPP registration 2D translation reference",
        "VIPP registration 2D translation moving",
        "VIPP registration 3D rigid reference",
        "VIPP registration 3D rigid moving",
        "VIPP registration XYZ drift time series",
        "VIPP registration XYZ drift labels",
        "VIPP synthetic 2D template detection",
        "VIPP synthetic 3D template detection",
        "VIPP synthetic 2D spot tracking",
        "VIPP synthetic 3D label tracking",
        "VIPP review 2D red intensity",
        "VIPP review 2D green intensity",
        "VIPP review 3D intensity",
        "VIPP review 3D mask",
        "VIPP review time-series intensity",
        "VIPP review time-series labels",
        "VIPP review 3D RGB composite",
        "VIPP review 3D synthetic index",
    ]
    assert shapes[0] == (12, 96, 128)
    assert shapes[1] == (3, 12, 96, 128)
    assert shapes[2] == (5, 3, 12, 96, 128)
    assert shapes[3] == (3, 64, 64)
    assert shapes[4] == (80, 104)
    assert shapes[5] == (24, 84, 104)
    assert shapes[6] == (11, 64, 64)
    assert shapes[7] == (2, 17, 96, 96)
    assert shapes[8] == (2, 10, 80, 96)
    assert shapes[9] == (96, 96)
    assert shapes[10] == (15, 15)
    assert shapes[11] == (9, 48, 56)
    assert shapes[12] == (5, 9, 9)
    assert shapes[13] == (3, 12, 96, 128)
    assert shapes[14] == (8, 64, 80)
    assert shapes[15] == (384, 640)
    assert axis_orders == [
        "ZYX",
        "CZYX",
        "TCZYX",
        "TYX",
        "YX",
        "ZYX",
        "ZYX",
        "TZYX",
        "CZYX",
        "YX",
        "YX",
        "ZYX",
        "ZYX",
        "CZYX",
        "ZYX",
        "YX",
        "YX",
        "YX",
        "ZYX",
        "ZYX",
        "TCZYX",
        "TZYX",
        "TCYX",
        "TCZYX",
        "TCYX",
        "TZYX",
        "YX",
        "YX",
        "ZYX",
        "ZYX",
        "TZYX",
        "TZYX",
        "ZYXC",
        "ZYX",
    ]
    assert preferred_flags == [
        False,
        False,
        True,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    ] + [False] * 18
    assert samples[0][1]["visible"] is False
    assert samples[1][1]["visible"] is False

    mesh_metadata = samples[5][1]["metadata"]
    mesh_scale = mesh_metadata["ome"]["multiscales"][0]["datasets"][0][
        "coordinateTransformations"
    ][0]["scale"]
    assert mesh_scale == [2.0, 0.5, 0.5]

    advanced_metadata = samples[7][1]["metadata"]
    advanced_scale = advanced_metadata["ome"]["multiscales"][0]["datasets"][0][
        "coordinateTransformations"
    ][0]["scale"]
    assert advanced_scale == [1.0, 1.2, 0.25, 0.25]

    deconvolution_metadata = samples[9][1]["metadata"]
    deconvolution_scale = deconvolution_metadata["ome"]["multiscales"][0]["datasets"][
        0
    ]["coordinateTransformations"][0]["scale"]
    assert deconvolution_scale == [0.12, 0.12]

    deconvolution_3d_metadata = samples[11][1]["metadata"]
    deconvolution_3d_scale = deconvolution_3d_metadata["ome"]["multiscales"][0][
        "datasets"
    ][0]["coordinateTransformations"][0]["scale"]
    assert deconvolution_3d_scale == [0.35, 0.12, 0.12]


def test_mesh_morphology_sample_empty_slices_have_empty_background():
    data, _metadata, _layer_type = next(
        sample
        for sample in make_sample_data()
        if sample[1]["name"] == "VIPP synthetic 3D mesh morphology"
    )

    assert data[0].max() == 0
    assert data[1].max() == 0
    assert data[-1].max() == 0
    assert data.max() > 50_000


def test_threshold_gallery_sample_has_stable_minimum_threshold():
    data, _metadata, _layer_type = next(
        sample
        for sample in make_sample_data()
        if sample[1]["name"] == "VIPP synthetic threshold gallery"
    )

    threshold = float(threshold_minimum(data, nbins=256, max_num_iter=512))

    assert 60.0 < threshold < 140.0
