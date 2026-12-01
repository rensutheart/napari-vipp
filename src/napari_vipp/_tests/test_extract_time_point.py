"""Extract one authored frame through the ordinary workflow entry points."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from napari_vipp.core.export import export_pipeline_to_python
from napari_vipp.core.metadata import (
    AxisMetadata,
    ChannelMetadata,
    image_state_from_array,
)
from napari_vipp.core.operations import extract_time_point
from napari_vipp.core.pipeline import PrototypePipeline, SourcePayload
from napari_vipp.core.workflow import load_workflow, save_workflow


def _workflow(time_point):
    pipeline = PrototypePipeline()
    pipeline.reset_empty_graph()
    extract = pipeline.add_node("extract_time_point")
    pipeline.set_param(extract.id, "time_point", time_point)
    pipeline.connect("input", extract.id)
    return pipeline, extract.id


def test_extract_time_point_keeps_nonleading_axes_calibration_and_export_parity():
    data = np.arange(3 * 4 * 2 * 5 * 6, dtype=np.uint16).reshape(3, 4, 2, 5, 6)
    data.setflags(write=False)
    source = image_state_from_array(
        data,
        axes=(
            AxisMetadata("z", "space", "micrometer", 1.8, 5.0),
            AxisMetadata("t", "time", "second", 2.0, 6.0),
            AxisMetadata("c", "channel"),
            AxisMetadata("y", "space", "micrometer", 0.2, -2.0),
            AxisMetadata("x", "space", "micrometer", 0.3, 4.0),
        ),
        channels=(ChannelMetadata(name="Nuclei"), ChannelMetadata(name="Reporter")),
    )
    metadata = {"vipp_image_state": source.to_dict()}
    pipeline, node_id = _workflow(2)
    pipeline.preflight_axis_contract({"input": SourcePayload(data, metadata)})
    output = pipeline.run(data, input_metadata=metadata)[node_id]
    state = pipeline.output_states[node_id]

    np.testing.assert_array_equal(output, data[:, 2])
    assert output.dtype == data.dtype
    assert not np.shares_memory(output, data)
    assert not data.flags.writeable
    assert state.axis_order == "ZCYX"
    assert state.axes == source.axes[:1] + source.axes[2:]
    assert state.channels == source.channels
    assert state.history[-1] == "Extract Time Point: selected time point 2 (10 second)"

    namespace = {"__name__": "exported_time_point"}
    exec(compile(export_pipeline_to_python(pipeline), "<exported>", "exec"), namespace)
    results = namespace["run_pipeline"](data, input_metadata=metadata)
    np.testing.assert_array_equal(results[node_id], output)
    assert results.image_states[node_id].axes == state.axes
    assert results.image_states[node_id].history == state.history


def test_extract_time_point_saved_nonleading_time_reopens_exactly(tmp_path):
    data = np.arange(3 * 4 * 5 * 6, dtype=np.int16).reshape(3, 4, 5, 6)
    source = image_state_from_array(
        data,
        axes=(
            AxisMetadata("z", "space", "micrometer", 1.8, 5.0),
            AxisMetadata("t", "time", "second", 2.0, 6.0),
            AxisMetadata("y", "space", "micrometer", 0.2, -2.0),
            AxisMetadata("x", "space", "micrometer", 0.3, 4.0),
        ),
    )
    pipeline, node_id = _workflow(2)
    path = save_workflow(tmp_path / "time-point.vipp.json", pipeline)
    saved = load_workflow(path)
    restored = PrototypePipeline()
    restored.restore_graph(
        saved["nodes"], saved["connections"], saved["output_tunnels"]
    )
    metadata = {"vipp_image_state": source.to_dict()}
    output = restored.run(data, input_metadata=metadata)[node_id]
    np.testing.assert_array_equal(output, data[:, 2])
    assert output.dtype == data.dtype
    assert restored.output_states[node_id].axes == source.axes[:1] + source.axes[2:]
    assert restored.output_states[node_id].history[-1].endswith("2 (10 second)")


@pytest.mark.parametrize(
    ("dtype", "kind", "value"),
    [(np.bool_, "binary mask", True), (np.uint64, "label image", 2**63 + 1)],
)
def test_extract_time_point_preserves_masks_and_label_ids(dtype, kind, value):
    data = np.zeros((1, 4, 5), dtype=dtype)
    data[0, 1, 2] = value
    data.setflags(write=False)
    state = replace(
        image_state_from_array(data, layer_metadata={"axes": "TYX"}), kind=kind
    )
    pipeline, node_id = _workflow(0)
    result = pipeline.run(
        data, input_metadata={"vipp_image_state": state.to_dict()}
    )[node_id]

    np.testing.assert_array_equal(result, data[0])
    assert result.dtype == data.dtype
    assert pipeline.output_states[node_id].axis_order == "YX"
    assert pipeline.output_states[node_id].kind == kind


@pytest.mark.parametrize("index", [-1, 2, True, 1.25])
def test_extract_time_point_rejects_invalid_indices(index):
    with pytest.raises(ValueError, match="range|integer"):
        extract_time_point(np.zeros((2, 3, 4)), index, time_axis=0)


def test_extract_time_point_preserves_nonfinite_and_signed_values():
    data = np.array([[[1, 2], [3, 4]], [[-3, np.nan], [np.inf, -np.inf]]])
    data.setflags(write=False)
    result = extract_time_point(data, 1, time_axis=0)
    np.testing.assert_array_equal(result, data[1])
    assert result.dtype == data.dtype


def test_extract_time_point_does_not_treat_z_as_time():
    pipeline, _node_id = _workflow(0)
    data = np.zeros((2, 4, 5), dtype=np.float32)
    metadata = {"axes": "ZYX"}
    with pytest.raises(ValueError, match="(?i)explicit.*time axis"):
        pipeline.preflight_axis_contract({"input": SourcePayload(data, metadata)})
    with pytest.raises(ValueError, match="(?i)explicit.*time axis"):
        pipeline.run(data, input_metadata=metadata)


def test_extract_time_point_checks_frame_count_in_axis_preflight():
    pipeline, _node_id = _workflow(2)
    data = np.zeros((2, 4, 5), dtype=np.float32)
    metadata = {"axes": "TYX"}
    with pytest.raises(ValueError, match="index 2 is out of range for 2 time points"):
        pipeline.preflight_axis_contract({"input": SourcePayload(data, metadata)})


def test_extract_time_point_rejects_two_declared_time_axes():
    data = np.zeros((2, 2, 4, 5), dtype=np.uint8)
    state = image_state_from_array(
        data,
        axes=(
            AxisMetadata("t", "time"),
            AxisMetadata("frame", "time"),
            AxisMetadata("y", "space"),
            AxisMetadata("x", "space"),
        ),
    )
    pipeline, _node_id = _workflow(0)
    with pytest.raises(ValueError, match="exactly one explicit time axis"):
        pipeline.run(data, input_metadata={"vipp_image_state": state.to_dict()})
