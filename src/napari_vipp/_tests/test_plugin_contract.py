from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from napari.components import ViewerModel
from napari.plugins import _npe2
from npe2 import PluginManager, PluginManifest
from npe2.manifest.utils import import_python_name

from napari_vipp import _sample_data
from napari_vipp._startup_widget import VippStartupWidget
from napari_vipp.ui.napari_compat import viewer_camera

MANIFEST_PATH = Path(__file__).resolve().parents[1] / "napari.yaml"


def test_manifest_resolves_lightweight_startup_widget():
    manifest = PluginManifest.from_file(MANIFEST_PATH)
    commands = {command.id: command for command in manifest.contributions.commands}
    widgets = manifest.contributions.widgets or []

    assert [widget.command for widget in widgets] == ["napari-vipp.make_widget"]
    command = commands["napari-vipp.make_widget"]
    assert (
        command.python_name
        == "napari_vipp._startup_widget:VippStartupWidget"
    )
    assert import_python_name(command.python_name) is VippStartupWidget


def test_startup_widget_import_does_not_import_composition_root():
    code = (
        "import sys; import napari_vipp._startup_widget; "
        "raise SystemExit(int('napari_vipp._widget' in sys.modules))"
    )

    completed = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr


def test_manifest_resolves_sample_data_contribution():
    manifest = PluginManifest.from_file(MANIFEST_PATH)
    commands = {command.id: command for command in manifest.contributions.commands}
    sample_data = manifest.contributions.sample_data or []

    expected = {
        "sample_data": _sample_data.make_volume_sample_data,
        "registration_sample_data": _sample_data.open_registration_rigid_samples,
        "registration_translation_sample_data": (
            _sample_data.open_registration_translation_samples
        ),
        "registration_drift_sample_data": _sample_data.open_registration_drift_series,
        "registration_drift_labels_sample_data": (
            _sample_data.open_registration_drift_labels
        ),
        "tracking_sample_data": _sample_data.open_tracking_labels,
        "tracking_spots_sample_data": _sample_data.open_tracking_spots,
        "image_review_sample_data": _sample_data.open_review_volume,
        "image_review_channels_sample_data": _sample_data.open_review_channels,
        "image_review_time_series_sample_data": _sample_data.open_review_time_series,
        "image_review_rgb_index_sample_data": _sample_data.open_review_rgb_index,
        "restoration_sample_data": _sample_data.make_restoration_sample_data,
    }
    assert [sample.command for sample in sample_data] == [
        f"napari-vipp.{name}" for name in expected
    ]
    assert len({sample.key for sample in sample_data}) == len(expected)
    assert len({sample.display_name for sample in sample_data}) == len(expected)
    for name, factory in expected.items():
        command = commands[f"napari-vipp.{name}"]
        assert command.python_name == f"napari_vipp._sample_data:{factory.__name__}"
        assert import_python_name(command.python_name) is factory


def test_manifest_sample_commands_supply_safe_distinct_synthetic_inputs(monkeypatch):
    from napari_vipp.core import registration
    from napari_vipp.core.metadata import image_state_from_array

    def forbidden(*_args, **_kwargs):
        raise AssertionError("Sample creation must not run registration or resampling.")

    monkeypatch.setattr(registration, "estimate_registration", forbidden)
    monkeypatch.setattr(registration, "apply_transform", forbidden)
    manifest = PluginManifest.from_file(MANIFEST_PATH)
    commands = {command.id: command for command in manifest.contributions.commands}
    catalogs = {}
    for sample in manifest.contributions.sample_data:
        factory = import_python_name(commands[sample.command].python_name)
        layers = factory()
        names = [kwargs["name"] for _data, kwargs, _kind in layers]
        assert layers and len(names) == len(set(names))
        catalog = {}
        for data, kwargs, kind in layers:
            assert isinstance(data, np.ndarray) and data.size
            assert np.isfinite(data).all()
            assert kind in {"image", "labels"}
            axes = kwargs["metadata"]["vipp_axis_order"]
            assert len(axes) == data.ndim and len(set(axes)) == data.ndim
            catalog[kwargs["name"]] = (data, kwargs, kind)
        catalogs[sample.command] = catalog

    catalog = {
        kwargs["name"]: (data, kwargs, kind)
        for data, kwargs, kind in _sample_data.make_sample_data()
    }
    registration_samples = {
        name: layer
        for command, layers in catalogs.items()
        if command.startswith("napari-vipp.registration_")
        for name, layer in layers.items()
    }
    assert len(registration_samples) == 6
    assert registration_samples.keys() < catalog.keys()
    states = {}
    for name, (data, kwargs, kind) in registration_samples.items():
        assert not data.flags.writeable
        assert not kwargs["metadata"].get("napari_vipp_preferred_input", False)
        combined_data, combined_kwargs, combined_kind = catalog[name]
        assert not combined_kwargs["visible"]
        np.testing.assert_array_equal(data, combined_data)
        assert combined_kind == kind
        assert kwargs is not combined_kwargs
        assert kwargs["metadata"] is not combined_kwargs["metadata"]
        states[name] = image_state_from_array(data, layer_metadata=kwargs["metadata"])
        assert states[name].axes_explicit and states[name].source.source_uuid
    for pair in ("2D translation", "3D rigid"):
        reference = f"VIPP registration {pair} reference"
        moving = f"VIPP registration {pair} moving"
        assert states[reference].source.source_uuid != states[moving].source.source_uuid
        assert not np.shares_memory(
            registration_samples[reference][0], registration_samples[moving][0]
        )
        assert not np.array_equal(
            registration_samples[reference][0], registration_samples[moving][0]
        )
    assert (
        states["VIPP registration XYZ drift time series"].source.source_uuid
        == states["VIPP registration XYZ drift labels"].source.source_uuid
    )
    assert states["VIPP registration XYZ drift labels"].kind == "label image"


@pytest.mark.parametrize(
    ("key", "axes", "layer_count"),
    [
        ("registration", "ZYX", 2),
        ("registration_translation", "YX", 2),
        ("registration_drift", "TCZYX", 1),
        ("registration_drift_labels", "TZYX", 1),
        ("tracking", "TZYX", 1),
        ("tracking_spots", "TCYX", 1),
        ("image_review", "ZYX", 2),
        ("image_review_channels", "YX", 2),
        ("image_review_time_series", "TZYX", 2),
        ("image_review_rgb_index", "ZYX", 2),
    ],
)
def test_sample_menu_opens_aligned_calibrated_layers(
    monkeypatch, key, axes, layer_count
):
    manager = PluginManager()
    manager.register(PluginManifest.from_file(MANIFEST_PATH))
    monkeypatch.setattr(_npe2, "pm", manager)
    monkeypatch.setattr(PluginManager, "instance", classmethod(lambda cls: manager))

    viewer = ViewerModel()
    layers = viewer.open_sample("napari-vipp", f"vipp_synthetic_{key}")
    primary = layers[0]
    ndim = len(axes)
    assert len(layers) == layer_count
    assert [layer.visible for layer in layers] == [True] + [False] * (layer_count - 1)
    assert viewer.dims.not_displayed == tuple(range(ndim - 2))
    expected_range = np.column_stack((*primary.extent.world, primary.scale))
    np.testing.assert_allclose(viewer.dims.range, expected_range)
    np.testing.assert_allclose(
        viewer_camera(viewer).center[-2:], np.mean(primary.extent.world, axis=0)[-2:]
    )
    for layer in layers:
        multiscale = layer.metadata["ome"]["multiscales"][0]
        transformations = multiscale["datasets"][0]["coordinateTransformations"]
        assert tuple(layer.axis_labels) == tuple(axes)
        np.testing.assert_allclose(layer.scale, transformations[0]["scale"][:ndim])
        np.testing.assert_allclose(
            layer.translate, transformations[1]["translation"][:ndim]
        )
        np.testing.assert_allclose(layer.extent.world, primary.extent.world)

    if "Z" in axes:
        z_axis = axes.index("Z")
        leading_indices = list(viewer.dims.current_step[:ndim - 2])
        for plane in range(primary.data.shape[z_axis]):
            viewer.dims.set_point(
                z_axis, primary.translate[z_axis] + plane * primary.scale[z_axis]
            )
            leading_indices[z_axis] = plane
            np.testing.assert_array_equal(
                primary._data_view, primary.data[tuple(leading_indices)]
            )
    viewer.layers.clear()


def test_open_volume_sample_centers_and_steps_one_plane_at_a_time(qtbot, monkeypatch):
    from napari_vipp._widget import VippWidget

    manager = PluginManager()
    manager.register(PluginManifest.from_file(MANIFEST_PATH))
    monkeypatch.setattr(_npe2, "pm", manager)
    monkeypatch.setattr(PluginManager, "instance", classmethod(lambda cls: manager))

    viewer = ViewerModel()
    widget = VippWidget(viewer)
    qtbot.addWidget(widget)
    monkeypatch.setattr(
        widget, "_should_run_pipeline_in_background", lambda *_args, **_kwargs: False
    )
    (sample,) = viewer.open_sample("napari-vipp", "vipp_synthetic_volume")
    assert any(layer.visible for layer in viewer.layers)
    assert viewer.dims.not_displayed == (0,)
    assert viewer.dims.nsteps[0] == sample.data.shape[0]
    expected_center = np.mean(sample.extent.world, axis=0)[-2:]
    np.testing.assert_allclose(viewer_camera(viewer).center[-2:], expected_center)

    widget.run_pipeline(force_sync=True)
    widget.graph_view.select_node("input")
    widget.follow_dims_checkbox.setChecked(True)
    qtbot.waitUntil(lambda: "VIPP Inspect" in viewer.layers)
    inspect = viewer.layers["VIPP Inspect"]
    assert inspect.visible
    assert tuple(inspect.scale) == tuple(sample.scale)
    assert viewer.dims.not_displayed == (0,)
    assert viewer.dims.nsteps[0] == sample.data.shape[0]
    np.testing.assert_allclose(viewer_camera(viewer).center[-2:], expected_center)

    (z_axis,) = widget._view_dim_axes()
    assert z_axis.label == "Z"
    for plane in range(sample.data.shape[0]):
        widget._on_view_dim_changed(z_axis.step_axis, plane)
        assert viewer.dims.current_step[0] == plane
        np.testing.assert_array_equal(inspect._data_view, sample.data[plane])

    viewer.dims.set_current_step(0, 1)
    assert widget._view_dim_axes()[0].value == 1
    viewer.layers.clear()
