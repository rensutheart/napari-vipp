"""Scientific axis semantics, rather than storage order, drive 3D display."""

from __future__ import annotations

import numpy as np
import pytest
from napari.components import ViewerModel

from napari_vipp._tests.test_ui_inspector_widget_integration import (
    _publish_array_output,
)
from napari_vipp._widget import VippWidget, _sync_viewer_spatial_order_from_layer
from napari_vipp.core.metadata import image_state_from_array


@pytest.mark.parametrize("display_kind", ("image", "labels"))
def test_generated_layer_installs_cursor_guard_without_touching_user_layer(
    qtbot, display_kind
):
    viewer = ViewerModel()
    data = np.ones((4, 6, 8), dtype=np.uint16)
    add_layer = viewer.add_image if display_kind == "image" else viewer.add_labels
    user_layer = add_layer(data)
    ray = user_layer._get_value_ray
    if "slice_shape" not in ray.__func__.__code__.co_varnames:
        pytest.skip("This napari version does not use the affected 3D ray path.")
    widget = VippWidget(viewer, defer_initial_run=True)
    qtbot.addWidget(widget)
    with widget._suspend_viewer_layer_change_handling():
        inspect = widget._add_image_or_labels(
            "VIPP Inspect",
            data,
            {
                "napari_vipp_kind": "inspect",
                "display_kind": display_kind,
                "data_kind": display_kind,
            },
        )

    assert getattr(inspect._get_value_ray, "_vipp_safe_cursor_ray", False)
    assert user_layer._get_value_ray == ray
    assert not inspect.data.flags.writeable
    np.testing.assert_array_equal(inspect.data, data)
    with widget._suspend_viewer_layer_change_handling():
        viewer.layers.clear()


@pytest.mark.parametrize(
    ("switch_workflow", "origin", "mixed_units"),
    (
        (False, 1.0, False),
        (True, 1.0, False),
        (False, 1.125, False),
        (False, 1.125, True),
    ),
    ids=(
        "selected-layer",
        "workflow-switch",
        "origin-between-native-ticks",
        "mixed-units",
    ),
)
def test_linked_z_steps_use_selected_layer_grid(
    qtbot, monkeypatch, switch_workflow, origin, mixed_units,
):
    viewer = ViewerModel()
    if mixed_units and not hasattr(viewer.dims, "units"):
        pytest.skip("This napari viewer has no shared scene units.")
    native_factor = 1000 if mixed_units else 1
    other = viewer.add_image(
        np.zeros((3, 34, 8, 9), dtype=np.uint8),
        name="Earlier time series",
        rgb=False,
        visible=False,
        scale=(1, 0.25 * native_factor, native_factor, native_factor),
        translate=(0, -2 * native_factor, 0, 0),
        metadata={"axes": "TZYX"},
        **({"units": ("s", "nm", "nm", "nm")} if mixed_units else {}),
    )
    data = np.broadcast_to(np.arange(1, 7)[:, None, None], (6, 8, 9)).copy()
    source = viewer.add_image(
        data,
        name="Selected volume",
        rgb=False,
        scale=(0.5, 1, 1),
        translate=(origin, 0, 0),
        metadata={"axes": "ZYX"},
        **({"units": ("um", "um", "um")} if mixed_units else {}),
    )
    widget = VippWidget(viewer, defer_initial_run=True)
    qtbot.addWidget(widget)
    monkeypatch.setattr(
        widget, "_should_run_pipeline_in_background", lambda *args, **kwargs: False
    )

    def inspect_source(layer):
        widget.pipeline.nodes["input"].params.update(
            source_mode="napari layer", layer_name=layer.name,
        )
        widget.run_pipeline(force_sync=True)
        widget.graph_view.select_node("input")
        qtbot.waitUntil(lambda: "VIPP Inspect" in viewer.layers)
        return viewer.layers["VIPP Inspect"]

    if switch_workflow:
        outgoing = inspect_source(other)
        new_workflow = widget._workflow_tabs.create_blank(make_current=False)
        new_index = widget._workflow_tabs.index_of(new_workflow.session_id)
        assert widget._activate_workflow_tab(new_index, check_safety=False)
        assert all(layer is not outgoing for layer in viewer.layers)

    inspect = inspect_source(source)
    if mixed_units:
        # Exercise linking when the scene converts a calibrated Inspect layer
        # from micrometres to the resident layer's nanometres.
        inspect.units = ("um", "um", "um")
    widget.follow_dims_checkbox.setChecked(True)
    assert other in viewer.layers and not other.visible
    assert viewer.dims.nsteps[:2] == (3, 34)
    assert tuple(viewer.dims.not_displayed) == (0, 1)
    (z,) = widget._view_dim_axes()
    assert z.label == "Z"
    scene_factor = (
        (1.0 * inspect.units[0]).to(viewer.dims.units[1]).magnitude
        if mixed_units else 1
    )

    for index in range(len(data)):
        widget._on_view_dim_changed(z.step_axis, index)
        assert viewer.dims.point[1] == pytest.approx(
            (origin + 0.5 * index) * scene_factor
        )
        np.testing.assert_array_equal(inspect._data_view, data[index])
        assert widget._view_dim_axes()[0].value == index

    viewer.dims.set_current_step(1, 16)  # This grid position rounds to local slice 2.
    assert widget._view_dim_axes()[0].value == 2
    np.testing.assert_array_equal(inspect._data_view, data[2])
    viewer.layers.clear()


def test_linked_z_steps_use_replacement_file_grid(qtbot, monkeypatch, tmp_path):
    from tifffile import imwrite

    viewer = ViewerModel()
    other = viewer.add_image(
        np.zeros((3, 34, 8, 9), dtype=np.uint16),
        name="Resident time series",
        rgb=False,
        visible=False,
        scale=(1, 0.25, 1, 1),
        translate=(0, -2, 0, 0),
    )
    widget = VippWidget(viewer, defer_initial_run=True)
    qtbot.addWidget(widget)
    monkeypatch.setattr(
        widget, "_should_run_pipeline_in_background", lambda *args, **kwargs: False
    )
    widget.graph_view.select_node("input")
    widget.follow_dims_checkbox.setChecked(True)
    first = np.ones((12, 18, 20), dtype=np.uint16)
    second = np.broadcast_to(
        np.arange(1, 7, dtype=np.uint16)[:, None, None], (6, 8, 9),
    ).copy()
    for name, stack, spacing in (("first", first, 0.75), ("second", second, 0.5)):
        path = tmp_path / f"{name}.ome.tif"
        imwrite(
            path,
            stack,
            photometric="minisblack",
            metadata={"axes": "ZYX", "PhysicalSizeZ": spacing},
        )
        assert widget._open_image_path_on_source_node(
            widget.pipeline.nodes["input"], str(path)
        )
        qtbot.waitUntil(
            lambda expected_shape=stack.shape: "VIPP Inspect" in viewer.layers
            and viewer.layers["VIPP Inspect"].data.shape == expected_shape,
            timeout=10_000,
        )

    (z,) = widget._view_dim_axes()
    assert z.label == "Z"
    inspect = viewer.layers["VIPP Inspect"]
    assert len(viewer.layers) == 2
    assert other in viewer.layers and not other.visible
    assert viewer.dims.nsteps[:2] == (3, 34)
    for index in range(len(second)):
        widget._on_view_dim_changed(z.step_axis, index)
        assert viewer.dims.point[1] == pytest.approx(0.5 * index)
        np.testing.assert_array_equal(inspect._data_view, second[index])

    viewer.layers.clear()


@pytest.mark.parametrize("initial_3d", (False, True))
def test_zcyx_inspect_volume_retains_channel_slider_and_syncs_both_ways(
    qtbot, initial_3d,
):
    # Match native Olympus OIR's Z,C,Y,X layout, with visibly different channels.
    data = np.zeros((5, 2, 8, 9), dtype=np.uint16)
    data[:, 0] = np.arange(5)[:, None, None] + 10
    data[:, 1] = np.arange(5)[:, None, None] + 100
    before = data.copy()
    viewer = ViewerModel()
    viewer.add_image(
        data, rgb=False, name="OIR-style source", metadata={"axes": "ZCYX"}
    )
    if initial_3d:
        viewer.dims.ndisplay = 3
    widget = VippWidget(viewer)
    qtbot.addWidget(widget)
    widget._should_run_pipeline_in_background = lambda *_args, **_kwargs: False
    widget.run_pipeline(force_sync=True)
    widget.graph_view.select_node("input")
    widget.follow_dims_checkbox.setChecked(True)
    inspect = viewer.layers["VIPP Inspect"]
    scientific_state = widget.pipeline.output_states["input"].to_dict()
    viewer.dims.ndisplay = 3

    assert tuple(viewer.dims.axis_labels[i] for i in viewer.dims.displayed) == (
        "Z", "Y", "X",
    )
    assert tuple(
        viewer.dims.axis_labels[i] for i in viewer.dims.not_displayed
    ) == ("C",)
    assert inspect._data_view.shape == (5, 8, 9)
    channel = next(axis for axis in widget.view_dims_bar._axes if axis.label == "C")
    widget._on_view_dim_changed(channel.step_axis, 1)
    assert viewer.dims.current_step[1] == 1
    np.testing.assert_array_equal(inspect._data_view, data[:, 1])

    viewer.dims.set_current_step(1, 0)
    values = {axis.label: axis.value for axis in widget.view_dims_bar._axes}
    assert values["C"] == 0
    np.testing.assert_array_equal(inspect._data_view, data[:, 0])
    viewer.dims.ndisplay = 2
    assert set(
        viewer.dims.axis_labels[i] for i in viewer.dims.not_displayed
    ) == {"Z", "C"}
    viewer.dims.set_current_step(0, 3)
    values = {axis.label: axis.value for axis in widget.view_dims_bar._axes}
    assert values["Z"] == 3
    np.testing.assert_array_equal(inspect._data_view, data[3, 0])
    assert widget.pipeline.output_states["input"].to_dict() == scientific_state
    np.testing.assert_array_equal(data, before)
    assert inspect.data.shape == data.shape
    viewer.layers.clear()


def _select_cached_subtract_background(widget, data):
    node = widget.pipeline.add_node("subtract_background")
    widget.graph_view.add_node(node, widget.graph_view.suggest_append_position("input"))
    _publish_array_output(widget, node.id, data, axes="ZYX")
    widget.graph_view.select_node(node.id)
    return node


def test_cached_scalar_inspect_keeps_existing_channel_label_and_displays_zyx(qtbot):
    data = np.arange(4 * 7 * 8 * 9, dtype=np.uint16).reshape(4, 7, 8, 9)
    viewer = ViewerModel()
    source = viewer.add_image(data, rgb=False, axis_labels=tuple("CZYX"))
    viewer.dims.ndisplay = 3
    viewer.dims.set_current_step(0, 2)
    widget = VippWidget(viewer, defer_initial_run=True)
    qtbot.addWidget(widget)
    result = data[1].copy()
    node = _select_cached_subtract_background(widget, result)
    inspect = viewer.layers["VIPP Inspect"]

    assert viewer.layers.selection.active is inspect
    assert inspect.metadata["node_id"] == node.id
    assert inspect.ndim == 3 and viewer.dims.ndim == 4
    assert tuple(viewer.dims.axis_labels) == tuple("CZYX")
    assert tuple(viewer.dims.displayed) == (1, 2, 3)
    assert tuple(viewer.dims.not_displayed) == (0,)
    assert viewer.dims.current_step[0] == 2
    np.testing.assert_array_equal(inspect._data_view, result)
    assert source in viewer.layers
    assert source.data is data
    assert source.axis_labels == tuple("CZYX")
    assert source.visible


def test_rank_reduction_keeps_trailing_depth_step_in_2d(qtbot):
    data = np.arange(4 * 7 * 8 * 9, dtype=np.uint16).reshape(4, 7, 8, 9)
    viewer = ViewerModel()
    widget = VippWidget(viewer, defer_initial_run=True)
    qtbot.addWidget(widget)
    _publish_array_output(widget, "input", data, axes="CZYX")
    widget.inspect_node("input")
    source_inspect = viewer.layers["VIPP Inspect"]
    assert viewer.dims.ndim == 4 and viewer.dims.ndisplay == 2
    viewer.dims.set_current_step(0, 1)
    viewer.dims.set_current_step(1, 5)
    np.testing.assert_array_equal(source_inspect._data_view, data[1, 5])

    result = data[1].copy()
    _select_cached_subtract_background(widget, result)
    inspect = viewer.layers["VIPP Inspect"]

    assert inspect is not source_inspect
    assert len(viewer.layers) == 1 and viewer.dims.ndim == 3
    assert viewer.dims.ndisplay == 2
    assert tuple(viewer.dims.axis_labels) == tuple("ZYX")
    assert tuple(viewer.dims.displayed) == (1, 2)
    assert viewer.dims.current_step[0] == 5
    np.testing.assert_array_equal(inspect._data_view, result[5])


def _managed_layer(viewer, axes, *, explicit=True, kind="inspect"):
    data = np.zeros(tuple({"Y": 8, "X": 9}.get(axis, 2) for axis in axes))
    state = image_state_from_array(
        data, layer_metadata={"axes": axes} if explicit else {},
    )
    metadata = {
        "napari_vipp_kind": kind,
        "vipp_image_state": state.to_dict(),
        "display_ndim": data.ndim,
        "display_shape": data.shape,
        "display_rgb": False,
    }
    return viewer.add_image(
        data, rgb=False, metadata=metadata,
        axis_labels=tuple(axis.short_label for axis in state.axes),
        scale=tuple(axis.scale for axis in state.axes),
    )


@pytest.mark.parametrize("axes", ("ZCYX", "ZTCYX", "TCZYX", "CTZYX", "ZYXC"))
@pytest.mark.parametrize("kind", ("inspect", "pinned", "source_preview"))
def test_managed_spatial_order_supports_interleaved_axes_and_viewer_offsets(
    axes, kind,
):
    viewer = ViewerModel()
    viewer.add_image(np.zeros((2,) * 6), rgb=False)
    layer = _managed_layer(viewer, axes, kind=kind)
    viewer.dims.ndisplay = 3
    before_data, before_metadata = layer.data, layer.metadata.copy()
    _sync_viewer_spatial_order_from_layer(viewer, layer)
    offset = viewer.dims.ndim - layer.ndim
    assert tuple(axis - offset for axis in viewer.dims.displayed) == tuple(
        axes.index(name) for name in "ZYX"
    )
    assert layer.data is before_data
    assert layer.metadata == before_metadata
    # A second sync is a no-op, not a stream of recursive display events.
    assert not _sync_viewer_spatial_order_from_layer(viewer, layer)
    viewer.layers.clear()


@pytest.mark.parametrize(
    ("axes", "explicit", "kind", "order"),
    (
        ("ZCYX", True, "unmanaged", (0, 1, 2, 3)),
        ("ZCYX", False, "inspect", (0, 1, 2, 3)),
        ("TCYX", True, "inspect", (0, 1, 2, 3)),
        ("ZCYX", True, "inspect", (1, 2, 0, 3)),
    ),
)
def test_spatial_order_preserves_user_layers_unknown_axes_and_valid_orientation(
    axes, explicit, kind, order,
):
    viewer = ViewerModel()
    layer = _managed_layer(viewer, axes, explicit=explicit, kind=kind)
    viewer.dims.ndisplay = 3
    viewer.dims.order = order
    assert not _sync_viewer_spatial_order_from_layer(viewer, layer)
    assert viewer.dims.order == order
    viewer.layers.clear()
