"""Editable prototype graph model and executor."""

from __future__ import annotations

import inspect
import math
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from numbers import Integral, Real
from typing import Any

import numpy as np

from napari_vipp.core import metadata as _metadata
from napari_vipp.core import operations as _operations
from napari_vipp.core.cellprofiler_compartments import (
    cellprofiler_cytoplasm,
    cellprofiler_finish_cells,
    cellprofiler_primary_objects,
    cellprofiler_propagation_seeds,
    cellprofiler_smooth,
    cellprofiler_threshold,
)
from napari_vipp.core.cellprofiler_contracts import CELLPROFILER_2D_OPERATION_IDS
from napari_vipp.core.compute_cache import CachedNodeComputeProvenance
from napari_vipp.core.detection_nodes import (
    DETECTION_RUNTIME_KEYWORDS,
    detection_node_specs,
)
from napari_vipp.core.grid import (
    validate_aligned_image_states,
    validate_mask_broadcast_image_states,
    validate_psf_image_states,
)
from napari_vipp.core.imagej_gaussian import imagej_gaussian_blur
from napari_vipp.core.label_skeleton import (
    analyze_skeleton_per_label,
    skeletonize_labels,
)
from napari_vipp.core.mesh_objects import (
    color_mesh_objects,
    combine_meshes,
    filter_mesh_objects,
    split_mesh_objects,
)
from napari_vipp.core.mesh_refinement import simplify_mesh, smooth_mesh
from napari_vipp.core.meshes import (
    MeshState,
    is_mesh_data,
    labels_to_3d_mesh,
    mask_mesh_axes,
    mask_to_3d_mesh,
)
from napari_vipp.core.metadata import (
    DEFERRED_VALUE_RANGE,
    AmbiguousAxisError,
    ImageState,
    image_state_from_array,
    transform_image_state,
    transform_multi_input_image_state,
    transform_split_output_state,
    with_channel_colors,
)
from napari_vipp.core.node_execution import (
    DEFAULT_CPU_NODE_EXECUTOR,
    NodeCallExecutor,
    PreparedNodeCall,
    execute_prepared_node_call,
)
from napari_vipp.core.operations import (
    BORN_WOLF_PSF_AUTO_PARAMETERS,
    COMPOSITE_RGB_AUTO,
    COMPOSITE_RGB_MANUAL,
    COMPOSITE_RGB_PERCENTILE_1_99,
    COMPOSITE_RGB_PRESERVE_VALUES,
    adaptive_gaussian_threshold,
    adaptive_mean_threshold,
    add_images,
    add_metadata_columns,
    analyze_skeleton,
    assign_channel_colors,
    auto_watershed_from_mask,
    average_blur,
    batch_output,
    bilateral_filter,
    binary_threshold,
    black_hat,
    born_wolf_psf_outputs,
    calculate_weighted_image,
    canny_edges,
    cellprofiler_propagation,
    clear_border_objects,
    clip_intensity,
    closing,
    colocalization_costes_threshold_result,
    colocalization_mask,
    colocalization_metrics,
    colocalization_scatter_plot,
    colocalized_voxels,
    combine_channels,
    composite_to_rgb,
    convert_dtype,
    convex_hull,
    crop_stack,
    difference_of_gaussians_filter,
    dilate,
    erode,
    euclidean_distance_transform,
    event_localization,
    expand_labels_image,
    extract_channel,
    extract_time_point,
    fill_holes,
    filter_labels_by_property,
    filter_labels_by_volume,
    find_label_boundaries,
    gamma_correction,
    gaussian_blur,
    gaussian_blur_3d,
    h_maxima_markers,
    hysteresis_threshold,
    imagej_auto_threshold,
    intensity_histogram,
    invert,
    isodata_threshold,
    label_connected_components,
    label_overlap_association,
    label_skeleton_branches,
    label_skeleton_components,
    laplace_filter,
    li_threshold,
    linear_scale_offset,
    logical_and,
    logical_or,
    logical_xor,
    marker_controlled_watershed,
    mask_image,
    max_intensity_projection,
    measure_3d_mesh_morphology,
    measure_objects,
    measure_objects_with_intensity,
    measure_overall_skeleton_network,
    measure_skeleton_branches,
    median_filter,
    merge_tables,
    minimum_threshold,
    morphological_gradient,
    nearest_object_distance,
    niblack_threshold,
    non_local_means_filter,
    normalize_image,
    object_colocalization_costes_threshold_result,
    object_colocalization_metrics,
    opening,
    orthogonal_projection,
    otsu_threshold,
    prepare_validate_psf,
    project_image,
    prune_skeleton_branches,
    racc_index,
    ratio_image,
    relabel_sequential,
    remove_binary_outliers,
    remove_small_objects,
    reorder_axes,
    rescale_axes,
    rescale_intensity,
    resolve_born_wolf_psf_parameters,
    richardson_lucy_deconvolution,
    richardson_lucy_tv_deconvolution,
    rolling_ball_background,
    sauvola_threshold,
    save_output,
    select_axis_slice,
    select_table_columns,
    set_microscope_metadata,
    set_pixel_size,
    sigma_filter,
    skeleton_graph_overlay,
    skeleton_graph_tables,
    skeleton_keypoints,
    skeletonize_mask,
    sobel_filter,
    split_axis,
    split_channels,
    subtract_background,
    subtract_images,
    summarize_measurements,
    summarize_skeleton_branches,
    top_hat,
    triangle_threshold,
    unsharp_mask_filter,
    yen_threshold,
)
from napari_vipp.core.progress import ProgressContext
from napari_vipp.core.registration_nodes import (
    REGISTRATION_RUNTIME_KEYWORDS,
    registration_node_specs,
)
from napari_vipp.core.result_plots import PlotState, plot_results, plot_state_from_data
from napari_vipp.core.source_items import SourceItem
from napari_vipp.core.source_window import ExactSourceWindowData
from napari_vipp.core.tables import TableState, table_state_from_data
from napari_vipp.core.time_detection_nodes import (
    TIME_DETECTION_RUNTIME_KEYWORDS,
    time_detection_node_specs,
)
from napari_vipp.core.tracking_nodes import tracking_node_specs


@dataclass(frozen=True)
class ParameterSpec:
    name: str
    label: str
    kind: str
    default: float | int | str | bool
    minimum: float | int
    maximum: float | int
    step: float | int
    decimals: int = 0
    choices: tuple[str, ...] = ()
    choice_labels: tuple[str, ...] = ()
    dynamic_choices: bool = False
    dynamic_choice_kind: str = ""
    tooltip: str = ""
    visibility: str = "always"
    visibility_parameter: str = ""
    visibility_values: tuple[Any, ...] = ()
    visibility_ports: tuple[str, ...] = ()
    slider_minimum: float | int | None = None
    slider_maximum: float | int | None = None
    data_dependent_bounds: bool = False
    odd_only: bool = False

    def __post_init__(self) -> None:
        """Validate an optional ergonomic slider window.

        ``minimum`` and ``maximum`` remain the accepted numeric-entry range
        unless ``data_dependent_bounds`` says the connected image determines
        that range. A narrower slider window is presentation-only and must
        stay inside the declared range.
        """
        if self.odd_only and (self.kind != "int" or self.step != 2):
            raise ValueError(
                "Odd-only controls require an integer parameter with step 2."
            )
        if not isinstance(self.data_dependent_bounds, bool):
            raise TypeError(
                f"Parameter {self.name!r} data_dependent_bounds must be Boolean."
            )
        if self.data_dependent_bounds and self.kind not in {"int", "float"}:
            raise ValueError(
                f"Parameter {self.name!r} can use data-dependent bounds only "
                "for numeric controls."
            )
        if self.slider_minimum is None and self.slider_maximum is None:
            return
        if self.kind not in {"int", "float"}:
            raise ValueError(
                f"Parameter {self.name!r} can declare slider bounds only for "
                "numeric controls."
            )
        slider_minimum = (
            self.minimum if self.slider_minimum is None else self.slider_minimum
        )
        slider_maximum = (
            self.maximum if self.slider_maximum is None else self.slider_maximum
        )
        try:
            slider_minimum_number = float(slider_minimum)
            slider_maximum_number = float(slider_maximum)
            entry_minimum_number = float(self.minimum)
            entry_maximum_number = float(self.maximum)
            finite = all(
                math.isfinite(value)
                for value in (
                    slider_minimum_number,
                    slider_maximum_number,
                    entry_minimum_number,
                    entry_maximum_number,
                )
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"Parameter {self.name!r} slider bounds must be finite numbers."
            ) from exc
        if not finite:
            raise ValueError(
                f"Parameter {self.name!r} slider bounds must be finite numbers."
            )
        if self.kind == "int" and (
            not slider_minimum_number.is_integer()
            or not slider_maximum_number.is_integer()
        ):
            raise ValueError(
                f"Parameter {self.name!r} integer slider bounds must be whole "
                "numbers."
            )
        if slider_minimum_number > slider_maximum_number:
            raise ValueError(
                f"Parameter {self.name!r} slider minimum must not exceed its "
                "slider maximum."
            )
        if (
            slider_minimum_number < entry_minimum_number
            or slider_maximum_number > entry_maximum_number
        ):
            raise ValueError(
                f"Parameter {self.name!r} slider bounds must stay within its "
                "numeric-entry range."
            )


PARAMETER_VISIBILITY_ALWAYS = "always"
PARAMETER_VISIBILITY_FLOATING_INPUT = "floating_input"
PARAMETER_VISIBILITY_NEGATIVE_VALUES_POSSIBLE = "negative_values_possible"
PARAMETER_VISIBILITY_RGB_OR_RGBA_INPUT = "rgb_or_rgba_input"
PARAMETER_VISIBILITY_MULTICHANNEL_INPUT = "multichannel_input"
PARAMETER_VISIBILITY_CROP_CHANNEL_OVERRIDE = "crop_channel_override"
PARAMETER_VISIBILITY_SPATIAL_MODE_RELEVANT = "spatial_mode_relevant"
PARAMETER_VISIBILITY_STACK_SCOPE_RELEVANT = "stack_scope_relevant"
PARAMETER_VISIBILITY_THREE_SPATIAL_DIMENSIONS = "three_spatial_dimensions"
PARAMETER_VISIBILITY_EXPLICIT_Z_AXIS = "explicit_z_axis"
PARAMETER_VISIBILITY_TWO_DIMENSIONAL_PROCESSING = "two_dimensional_processing"
PARAMETER_VISIBILITY_AT_LEAST_TWO_SPATIAL_DIMENSIONS = "at_least_two_spatial_dimensions"
PARAMETER_VISIBILITY_PARAMETER_IN = "parameter_in"
PARAMETER_VISIBILITY_PARAMETER_NOT_IN = "parameter_not_in"
PARAMETER_VISIBILITY_CONNECTED_INPUT_PORT = "connected_input_port"
PARAMETER_VISIBILITY_MULTIPLE_INPUTS_OR_OUTPUTS = "multiple_inputs_or_outputs"
_PARAMETER_VISIBILITY_VALUES = {
    PARAMETER_VISIBILITY_ALWAYS,
    PARAMETER_VISIBILITY_FLOATING_INPUT,
    PARAMETER_VISIBILITY_NEGATIVE_VALUES_POSSIBLE,
    PARAMETER_VISIBILITY_RGB_OR_RGBA_INPUT,
    PARAMETER_VISIBILITY_MULTICHANNEL_INPUT,
    PARAMETER_VISIBILITY_CROP_CHANNEL_OVERRIDE,
    PARAMETER_VISIBILITY_SPATIAL_MODE_RELEVANT,
    PARAMETER_VISIBILITY_STACK_SCOPE_RELEVANT,
    PARAMETER_VISIBILITY_THREE_SPATIAL_DIMENSIONS,
    PARAMETER_VISIBILITY_EXPLICIT_Z_AXIS,
    PARAMETER_VISIBILITY_TWO_DIMENSIONAL_PROCESSING,
    PARAMETER_VISIBILITY_AT_LEAST_TWO_SPATIAL_DIMENSIONS,
    PARAMETER_VISIBILITY_PARAMETER_IN,
    PARAMETER_VISIBILITY_PARAMETER_NOT_IN,
    PARAMETER_VISIBILITY_CONNECTED_INPUT_PORT,
    PARAMETER_VISIBILITY_MULTIPLE_INPUTS_OR_OUTPUTS,
}


@dataclass(frozen=True)
class ParameterVisibility:
    """Resolved inspector visibility without a dependency on Qt."""

    visible: bool
    reason: str = ""


@dataclass(frozen=True)
class ParameterVisibilityContext:
    """Qt-free scientific and graph context used by visibility rules.

    The mappings use declared input-port names, not widget or graph-label
    objects.  Missing data/state remains distinguishable from a disconnected
    port so rules can default to keeping a control available.
    """

    operation_id: str = ""
    parameter_values: Mapping[str, Any] = field(default_factory=dict)
    input_data_by_port: Mapping[str, Any] = field(default_factory=dict)
    input_state_by_port: Mapping[str, ImageState | None] = field(default_factory=dict)
    declared_input_ports: tuple[str, ...] = ()
    connected_input_ports: frozenset[str] = frozenset()
    used_output_ports: frozenset[int] = frozenset()

    @property
    def primary_input_port(self) -> str:
        if self.declared_input_ports:
            return self.declared_input_ports[0]
        if self.input_data_by_port:
            return next(iter(self.input_data_by_port))
        if self.input_state_by_port:
            return next(iter(self.input_state_by_port))
        return "in"

    @property
    def primary_input_data(self) -> Any:
        return self.input_data_by_port.get(self.primary_input_port)

    @property
    def primary_input_state(self) -> ImageState | None:
        state = self.input_state_by_port.get(self.primary_input_port)
        return state if isinstance(state, ImageState) else None


def resolve_parameter_visibility(
    spec: ParameterSpec,
    *,
    context: ParameterVisibilityContext | None = None,
    input_data: Any = None,
    input_state: ImageState | None = None,
) -> ParameterVisibility:
    """Resolve a declarative parameter visibility rule conservatively.

    Missing dtype or axis information keeps the control visible so the user can
    resolve an input manually. RGB/RGBA relevance is based only on explicit
    carried axis semantics; an axis length of three or four is never evidence
    of encoded colour by itself.
    """
    validate_parameter_visibility_spec(spec)
    visibility = str(spec.visibility or PARAMETER_VISIBILITY_ALWAYS)
    if context is None:
        connected = input_data is not None or input_state is not None
        context = ParameterVisibilityContext(
            input_data_by_port={"in": input_data},
            input_state_by_port={"in": input_state},
            declared_input_ports=("in",),
            connected_input_ports=frozenset({"in"}) if connected else frozenset(),
        )
    if visibility == PARAMETER_VISIBILITY_ALWAYS:
        return ParameterVisibility(True)
    if visibility == PARAMETER_VISIBILITY_FLOATING_INPUT:
        dtype = _parameter_input_dtype(
            context.primary_input_data,
            context.primary_input_state,
        )
        if dtype is None:
            return ParameterVisibility(True, "Input dtype is unresolved.")
        if np.issubdtype(dtype, np.floating):
            return ParameterVisibility(True)
        return ParameterVisibility(False, "The resolved input is not floating-point.")

    if visibility == PARAMETER_VISIBILITY_NEGATIVE_VALUES_POSSIBLE:
        dtype = _parameter_input_dtype(
            context.primary_input_data,
            context.primary_input_state,
        )
        if dtype is None:
            return ParameterVisibility(True, "Input dtype is unresolved.")
        relevant = np.issubdtype(dtype, np.signedinteger) or np.issubdtype(
            dtype,
            np.floating,
        )
        return ParameterVisibility(
            relevant,
            "The resolved unsigned or boolean input cannot contain negatives."
            if not relevant
            else "",
        )

    if visibility == PARAMETER_VISIBILITY_RGB_OR_RGBA_INPUT:
        stored_axis = context.parameter_values.get(spec.name, spec.default)
        if (
            spec.name == "channel_axis"
            and isinstance(stored_axis, Integral)
            and not isinstance(stored_axis, (bool, np.bool_))
            and int(stored_axis) >= 0
        ):
            return ParameterVisibility(
                True,
                "A saved manual channel-axis override remains active.",
            )
        state = context.primary_input_state
        if not _visibility_axes_resolved(state):
            return ParameterVisibility(
                True,
                "Input encoded-colour axis semantics are unresolved.",
            )
        assert state is not None
        if any(axis.name.strip().casefold() in {"rgb", "rgba"} for axis in state.axes):
            return ParameterVisibility(True)
        return ParameterVisibility(
            False,
            "The resolved input has no encoded RGB/RGBA axis.",
        )

    if visibility == PARAMETER_VISIBILITY_MULTICHANNEL_INPUT:
        stored_axis = context.parameter_values.get(spec.name, spec.default)
        if (
            spec.name == "channel_axis"
            and isinstance(stored_axis, Integral)
            and not isinstance(stored_axis, (bool, np.bool_))
            and int(stored_axis) >= 0
        ):
            return ParameterVisibility(
                True,
                "A saved manual channel-axis override remains active.",
            )
        state = context.primary_input_state
        if not _visibility_axes_resolved(state):
            return ParameterVisibility(
                True,
                "Input channel-axis semantics are unresolved.",
            )
        assert state is not None
        if any(
            axis.type.strip().casefold() == "channel"
            or axis.name.strip().casefold() in {"c", "channel", "rgb", "rgba"}
            for axis in state.axes
        ):
            return ParameterVisibility(True)
        return ParameterVisibility(False, "The resolved input is explicitly scalar.")

    if visibility == PARAMETER_VISIBILITY_CROP_CHANNEL_OVERRIDE:
        stored_axis = context.parameter_values.get(spec.name, spec.default)
        if (
            isinstance(stored_axis, Integral)
            and not isinstance(stored_axis, (bool, np.bool_))
            and int(stored_axis) >= 0
        ):
            return ParameterVisibility(
                True,
                "A saved manual channel-axis override remains active.",
            )
        state = context.primary_input_state
        if state is None:
            return ParameterVisibility(
                True,
                "Input channel-axis semantics are unresolved.",
            )
        channel_axis = _explicit_crop_channel_axis_index(state)
        if channel_axis is not None:
            axis_name = state.axes[channel_axis].name
            return ParameterVisibility(
                False,
                f"Input metadata identifies channel axis {axis_name!r} at index "
                f"{channel_axis}; Crop Stack preserves it automatically.",
            )
        if _visibility_axes_resolved(state) and not any(
            axis.type.strip().casefold() == "channel"
            or axis.name.strip().casefold() in {"c", "channel", "rgb", "rgba"}
            for axis in state.axes
        ):
            return ParameterVisibility(
                False,
                "The resolved input is explicitly scalar; Crop Stack has no "
                "channel axis to protect.",
            )
        return ParameterVisibility(
            True,
            "Input channel-axis semantics are unresolved or ambiguous.",
        )

    if visibility == PARAMETER_VISIBILITY_SPATIAL_MODE_RELEVANT:
        states = _visibility_relevant_input_states(context, spec, all_ports=True)
        if states is None:
            return ParameterVisibility(
                True,
                "Input spatial-axis semantics are unresolved.",
            )
        for state in states:
            spatial_count = sum(
                axis.type.strip().casefold() == "space" for axis in state.axes
            )
            has_non_spatial = any(
                axis.type.strip().casefold() != "space" for axis in state.axes
            )
            is_scalar_yx = (
                spatial_count == 2
                and not has_non_spatial
                and {axis.name.strip().casefold() for axis in state.axes} == {"x", "y"}
            )
            if not is_scalar_yx:
                return ParameterVisibility(True)
        if spec.name == "spatial_mode":
            selected_mode = str(context.parameter_values.get(spec.name, "")).casefold()
            if selected_mode and not (
                selected_mode.startswith("auto") or selected_mode.startswith("2d")
            ):
                return ParameterVisibility(
                    True,
                    "The stored spatial mode is not equivalent to scalar YX "
                    "processing.",
                )
        return ParameterVisibility(
            False,
            "Every resolved input is a scalar 2D spatial image.",
        )

    if visibility == PARAMETER_VISIBILITY_STACK_SCOPE_RELEVANT:
        return _stack_scope_parameter_visibility(context)

    if visibility == PARAMETER_VISIBILITY_EXPLICIT_Z_AXIS:
        state = context.primary_input_state
        if state is None:
            return ParameterVisibility(
                False,
                "An explicit Z axis has not been resolved yet.",
            )
        named_z_axes = tuple(
            index
            for index, axis in enumerate(state.axes)
            if axis.name.strip().casefold() == "z"
        )
        has_exact_explicit_z = bool(
            len(named_z_axes) == 1
            and state.axes[named_z_axes[0]].type.strip().casefold() == "space"
            and state.axes[named_z_axes[0]].is_explicit
            and int(context.parameter_values.get("channel_axis", -1))
            != named_z_axes[0]
        )
        return ParameterVisibility(
            has_exact_explicit_z,
            "The resolved input does not have one explicitly declared Z "
            "spatial axis."
            if not has_exact_explicit_z
            else "",
        )

    if visibility in {
        PARAMETER_VISIBILITY_THREE_SPATIAL_DIMENSIONS,
        PARAMETER_VISIBILITY_TWO_DIMENSIONAL_PROCESSING,
        PARAMETER_VISIBILITY_AT_LEAST_TWO_SPATIAL_DIMENSIONS,
    }:
        states = _visibility_relevant_input_states(context, spec, all_ports=False)
        if states is None:
            return ParameterVisibility(
                True,
                "Input spatial-axis semantics are unresolved.",
            )
        state = states[0]
        spatial_count = sum(
            axis.type.strip().casefold() == "space" for axis in state.axes
        )
        if visibility == PARAMETER_VISIBILITY_THREE_SPATIAL_DIMENSIONS:
            has_z = any(
                axis.type.strip().casefold() == "space"
                and axis.name.strip().casefold() == "z"
                for axis in state.axes
            )
            return ParameterVisibility(
                has_z or spatial_count >= 3,
                "The resolved input has no Z spatial axis."
                if not has_z and spatial_count < 3
                else "",
            )
        if visibility == PARAMETER_VISIBILITY_AT_LEAST_TWO_SPATIAL_DIMENSIONS:
            return ParameterVisibility(
                spatial_count >= 2,
                "The resolved input has fewer than two spatial dimensions."
                if spatial_count < 2
                else "",
            )
        selected_mode = str(
            context.parameter_values.get("spatial_mode", "Auto from axes")
        ).casefold()
        if selected_mode.startswith("2d"):
            is_two_dimensional = True
        elif selected_mode.startswith("3d"):
            is_two_dimensional = False
        else:
            is_two_dimensional = spatial_count < 3
        return ParameterVisibility(
            is_two_dimensional,
            "The resolved input uses volumetric spatial processing."
            if not is_two_dimensional
            else "",
        )

    if visibility in {
        PARAMETER_VISIBILITY_PARAMETER_IN,
        PARAMETER_VISIBILITY_PARAMETER_NOT_IN,
    }:
        if spec.visibility_parameter not in context.parameter_values:
            return ParameterVisibility(
                True,
                f"Parameter {spec.visibility_parameter!r} is unresolved.",
            )
        matches = context.parameter_values[spec.visibility_parameter] in (
            spec.visibility_values
        )
        if visibility == PARAMETER_VISIBILITY_PARAMETER_NOT_IN:
            matches = not matches
        return ParameterVisibility(
            matches,
            "This setting has no effect for the selected mode." if not matches else "",
        )

    if visibility == PARAMETER_VISIBILITY_CONNECTED_INPUT_PORT:
        port = spec.visibility_ports[0]
        return ParameterVisibility(
            port in context.connected_input_ports,
            f"Input port {port!r} is not connected."
            if port not in context.connected_input_ports
            else "",
        )

    if visibility == PARAMETER_VISIBILITY_MULTIPLE_INPUTS_OR_OUTPUTS:
        relevant = (
            len(context.connected_input_ports) > 1 or len(context.used_output_ports) > 1
        )
        if not context.declared_input_ports:
            return ParameterVisibility(
                True,
                "Graph port usage is unresolved.",
            )
        return ParameterVisibility(
            relevant,
            "Only one input and output are currently in use." if not relevant else "",
        )

    # Validation above makes this unreachable, while retaining an explicit
    # failure if a future branch is declared but not implemented.
    raise ValueError(f"Visibility rule {visibility!r} has no resolver.")


def validate_parameter_visibility_spec(spec: ParameterSpec) -> None:
    """Fail clearly for unknown or incompletely declared visibility rules."""
    visibility = str(spec.visibility or PARAMETER_VISIBILITY_ALWAYS)
    if visibility not in _PARAMETER_VISIBILITY_VALUES:
        raise ValueError(
            f"Parameter {spec.name!r} has unknown visibility rule {visibility!r}."
        )
    if visibility in {
        PARAMETER_VISIBILITY_PARAMETER_IN,
        PARAMETER_VISIBILITY_PARAMETER_NOT_IN,
    } and (not spec.visibility_parameter or not spec.visibility_values):
        raise ValueError(
            f"Parameter {spec.name!r} visibility rule {visibility!r} requires "
            "visibility_parameter and visibility_values."
        )
    if (
        visibility == PARAMETER_VISIBILITY_CONNECTED_INPUT_PORT
        and len(spec.visibility_ports) != 1
    ):
        raise ValueError(
            f"Parameter {spec.name!r} connected-port visibility requires exactly "
            "one visibility_ports entry."
        )


def _visibility_axes_resolved(state: ImageState | None) -> bool:
    return bool(
        state is not None
        and state.axes
        and all(axis.is_explicit for axis in state.axes)
    )


def _visibility_relevant_input_states(
    context: ParameterVisibilityContext,
    spec: ParameterSpec,
    *,
    all_ports: bool,
) -> tuple[ImageState, ...] | None:
    ports = spec.visibility_ports
    if not ports:
        ports = (
            context.declared_input_ports if all_ports else (context.primary_input_port,)
        )
    if not ports:
        return None
    states: list[ImageState] = []
    for port in ports:
        if port not in context.connected_input_ports:
            return None
        state = context.input_state_by_port.get(port)
        if not isinstance(state, ImageState) or not _visibility_axes_resolved(state):
            return None
        states.append(state)
    return tuple(states) if states else None


def _stack_scope_parameter_visibility(
    context: ParameterVisibilityContext,
) -> ParameterVisibility:
    data = context.primary_input_data
    state = context.primary_input_state
    shape = getattr(data, "shape", None)
    if shape is None and state is not None:
        shape = state.shape
    try:
        shape = tuple(int(size) for size in shape)
    except (TypeError, ValueError):
        return ParameterVisibility(True, "Input dimensionality is unresolved.")
    if not _visibility_axes_resolved(state) or len(state.axes) != len(shape):
        return ParameterVisibility(True, "Input stack-axis semantics are unresolved.")
    for axis, size in zip(state.axes, shape, strict=True):
        if size <= 1:
            continue
        name = axis.name.strip().casefold()
        if name in {"x", "y"} or axis.type.strip().casefold() == "channel":
            continue
        if name in {"c", "channel", "rgb", "rgba"}:
            continue
        return ParameterVisibility(True)
    return ParameterVisibility(False, "The resolved input has no stack axis.")


def _parameter_input_dtype(
    input_data: Any,
    input_state: ImageState | None,
) -> np.dtype | None:
    candidate = getattr(input_data, "dtype", None)
    if candidate is None and input_state is not None:
        candidate = input_state.dtype
    if candidate in {None, ""}:
        return None
    try:
        return np.dtype(candidate)
    except (TypeError, ValueError):
        return None


_RESOLVED_SPATIAL_NDIM_PARAMETER = ParameterSpec(
    "resolved_spatial_ndim",
    "Resolved spatial dimensions",
    "int",
    2,
    1,
    3,
    1,
)

# Manual measurement nodes persist this private execution preference alongside
# their authored parameters.  Keeping a real ParameterSpec for it makes saved
# workflows reject malformed values instead of treating strings such as
# ``"false"`` as truthy at runtime.
MANUAL_AUTO_RECALCULATE_PARAM = "_vipp_auto_recalculate"
_MANUAL_AUTO_RECALCULATE_PARAMETER = ParameterSpec(
    MANUAL_AUTO_RECALCULATE_PARAM,
    "Auto recalculate",
    "bool",
    False,
    0,
    1,
    1,
)
_MANUAL_AUTO_RECALCULATE_DEFAULT_OPERATION_IDS = frozenset(
    {"intensity_histogram"}
)

CROP_ROI_LINE_WIDTH_SCALE_PARAMETER = ParameterSpec(
    "_vipp_crop_roi_line_width_scale",
    "Line thickness",
    "float",
    1.0,
    0.05,
    100.0,
    0.05,
    decimals=2,
    tooltip=(
        "Viewer-only thickness of the Crop ROI outline in both 2D and 3D; "
        "1× is the default. This does not change cropped pixels, processing, "
        "or export."
    ),
    slider_minimum=0.1,
    slider_maximum=8.0,
)

_OPTIONAL_PERSISTED_PARAMETER_SPECS: dict[str, tuple[ParameterSpec, ...]] = {
    "input": (
        ParameterSpec(
            "axis_declaration",
            "Image stack",
            "text",
            "",
            0,
            0,
            1,
        ),
    ),
    "crop_stack": (CROP_ROI_LINE_WIDTH_SCALE_PARAMETER,),
    # ``method`` used to be an authored dropdown on ImageJ Auto Threshold.
    # Keep both saved values executable for scientific compatibility, but do
    # not expose either as a current control: newly authored nodes are always
    # ImageJ Default and legacy Triangle nodes remain fixed to Triangle.
    "imagej_auto_threshold": (
        ParameterSpec(
            "method",
            "ImageJ method",
            "choice",
            "Default",
            0,
            0,
            1,
            choices=("Default", "Triangle"),
        ),
    ),
    "select_axis_slice": (
        ParameterSpec("axes", "Selected axes", "text", "", 0, 0, 1),
        ParameterSpec("indices", "Selected indices", "text", "", 0, 0, 1),
        ParameterSpec("ranges", "Selected ranges", "text", "", 0, 0, 1),
        ParameterSpec("range_mode", "Use ranges", "bool", True, 0, 1, 1),
        ParameterSpec("remove_axes", "Removed axes", "text", "", 0, 0, 1),
        ParameterSpec(
            "remove_indices",
            "Removed indices",
            "text",
            "",
            0,
            0,
            1,
        ),
    ),
    "rescale_axes": (
        ParameterSpec(
            "resize_mode",
            "Resize mode",
            "choice",
            "Scale factor",
            0,
            0,
            1,
            choices=("Scale factor", "Output size"),
        ),
        ParameterSpec("x_size", "X output size", "int", 1, 1, 2**31 - 1, 1),
        ParameterSpec("y_size", "Y output size", "int", 1, 1, 2**31 - 1, 1),
        ParameterSpec("z_size", "Z output size", "int", 1, 1, 2**31 - 1, 1),
    ),
    "combine_channels": (
        ParameterSpec("channel_axis", "Channel axis", "int", -1, -1, 64, 1),
        ParameterSpec("channel_colors", "Channel colours", "text", "", 0, 0, 1),
    ),
    "composite_to_rgb": (
        ParameterSpec(
            "channel_axis_mode",
            "Channel axis mode",
            "choice",
            COMPOSITE_RGB_AUTO,
            0,
            0,
            1,
            choices=(COMPOSITE_RGB_AUTO, COMPOSITE_RGB_MANUAL),
        ),
        ParameterSpec(
            "mapping_mode",
            "Channel mapping",
            "choice",
            COMPOSITE_RGB_AUTO,
            0,
            0,
            1,
            choices=(COMPOSITE_RGB_AUTO, COMPOSITE_RGB_MANUAL),
        ),
        ParameterSpec(
            "channel_colors",
            "Channel assignments",
            "text",
            "",
            0,
            0,
            1,
        ),
    ),
}

# Optional persisted parameters remain optional when loading older workflows,
# but newly created nodes can opt into explicit defaults so their saved intent
# is self-describing.  Keep this allowlisted: many optional parameters encode
# derived or legacy UI state and must not be initialized generically.
_NEW_NODE_OPTIONAL_DEFAULTS: dict[str, dict[str, Any]] = {
    "input": {"axis_declaration": ""},
    "imagej_auto_threshold": {"method": "Default"},
    "select_axis_slice": {
        "axes": "",
        "indices": "",
        "ranges": "",
        "range_mode": True,
        "remove_axes": "",
        "remove_indices": "",
    },
    "intensity_histogram": {MANUAL_AUTO_RECALCULATE_PARAM: True},
    "composite_to_rgb": {
        "channel_axis_mode": COMPOSITE_RGB_AUTO,
        "mapping_mode": COMPOSITE_RGB_AUTO,
    },
}


def optional_persisted_parameter_spec(
    operation_spec: OperationSpec,
    name: object,
) -> ParameterSpec | None:
    """Return an explicitly supported, non-required serialized parameter."""
    if not isinstance(name, str):
        return None
    if name == MANUAL_AUTO_RECALCULATE_PARAM:
        return (
            _MANUAL_AUTO_RECALCULATE_PARAMETER
            if operation_spec.execution_policy == "manual"
            else None
        )
    if name == "resolved_spatial_ndim":
        if operation_spec.id in _RESOLVED_SPATIAL_PARAMETER_OPERATION_IDS:
            return _RESOLVED_SPATIAL_NDIM_PARAMETER
        return None
    return next(
        (
            parameter
            for parameter in _OPTIONAL_PERSISTED_PARAMETER_SPECS.get(
                operation_spec.id,
                (),
            )
            if parameter.name == name
        ),
        None,
    )


def validate_optional_persisted_parameter(
    operation_spec: OperationSpec,
    parameter: ParameterSpec,
    value: Any,
    *,
    context: str,
) -> None:
    """Validate saved UI/derived state that is not a required node control."""
    validate_parameter_value(parameter, value, context=context)
    label = f"{context} {parameter.name!r}"
    if parameter.name == "resolved_spatial_ndim" and int(value) not in {1, 2, 3}:
        raise ValueError(f"{label} must be 1, 2, or 3.")
    if operation_spec.id == "rescale_axes" and parameter.name.endswith("_size"):
        if int(value) < 1:
            raise ValueError(f"{label} must be a positive integer.")
    if parameter.name == CROP_ROI_LINE_WIDTH_SCALE_PARAMETER.name and not (
        parameter.minimum <= float(value) <= parameter.maximum
    ):
        raise ValueError(
            f"{label} must be between {parameter.minimum:g} and "
            f"{parameter.maximum:g}."
        )
    if operation_spec.id == "input" and parameter.name == "axis_declaration":
        try:
            _metadata.AxisDeclaration.from_value(value)
        except ValueError as exc:
            raise ValueError(f"{label} is invalid: {exc}") from exc


def validate_parameter_value(
    spec: ParameterSpec,
    value: Any,
    *,
    context: str = "Parameter",
) -> None:
    """Reject malformed persisted or programmatic parameter values.

    UI bounds remain presentation hints for most numeric parameters because
    several controls intentionally expand to the connected data range. Choice
    membership, scalar type, finiteness, and the scientific histogram-bin
    range are invariant and are therefore validated centrally.
    """
    label = f"{context} {spec.name!r}"
    if spec.kind == "choice":
        if spec.dynamic_choices:
            _validate_dynamic_choice_value(spec, value, label=label)
            return
        if value not in spec.choices:
            choices = ", ".join(repr(choice) for choice in spec.choices)
            raise ValueError(f"{label} must be one of: {choices}.")
        return
    if spec.kind == "bool":
        if not isinstance(value, bool):
            raise ValueError(f"{label} must be a boolean.")
        return
    if spec.kind == "int":
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError(f"{label} must be an integer.")
        if spec.name in {"bin_count", "histogram_bins", "max_iterations"} and not (
            spec.minimum <= value <= spec.maximum
        ):
            raise ValueError(
                f"{label} must be between {int(spec.minimum):,} and "
                f"{int(spec.maximum):,}."
            )
        return
    if spec.kind == "float":
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"{label} must be a finite number.")
        if not math.isfinite(float(value)):
            raise ValueError(f"{label} must be a finite number.")
        return
    if spec.kind == "text" and not isinstance(value, str):
        raise ValueError(f"{label} must be text.")


def _validate_dynamic_choice_value(
    spec: ParameterSpec,
    value: Any,
    *,
    label: str,
) -> None:
    """Validate the persisted grammar behind a context-populated choice."""
    text = value.strip() if isinstance(value, str) else ""
    if spec.dynamic_choice_kind == "spatial_mode":
        contextual_choices = (
            "2D per XY slice (advanced)",
            "3D ZYX volume",
        )
        allowed = (*spec.choices, *contextual_choices)
        if text not in allowed:
            choices = ", ".join(repr(choice) for choice in allowed)
            raise ValueError(f"{label} must be one of: {choices}.")
        return
    if spec.dynamic_choice_kind == "axis_index":
        if re.fullmatch(r"axis:[+-]?\d+", text) is None:
            raise ValueError(f"{label} must use axis:N with an integer N.")
        return
    if spec.dynamic_choice_kind == "projection_axes":
        is_axis_index = re.fullmatch(r"axis:[+-]?\d+", text) is not None
        is_axis_name = re.fullmatch(r"name:[A-Za-z][A-Za-z0-9_.-]*", text) is not None
        if text not in spec.choices and not is_axis_index and not is_axis_name:
            raise ValueError(
                f"{label} must use auto, non_yx_spatial, axis:N, or name:axis."
            )
        return
    raise ValueError(f"{label} has no declared validator for its dynamic choices.")


@dataclass(frozen=True)
class OutputSpec:
    name: str
    output_type: str
    title: str = ""

    @property
    def label(self) -> str:
        return self.title or self.name


@dataclass(frozen=True)
class InputSpec:
    name: str
    input_type: str
    title: str = ""

    @property
    def label(self) -> str:
        return self.title or self.name


SAFE_BYPASS_BOUNDARY_OPERATION_IDS = frozenset(
    {
        "input",
        "save_output",
        "batch_output",
        "mask_to_3d_mesh",
        "labels_to_3d_mesh",
        "plot_results",
    }
)


@dataclass(frozen=True)
class OperationSpec:
    id: str
    title: str
    category: str
    input_type: str | None
    output_type: str
    parameters: tuple[ParameterSpec, ...] = ()
    function: Callable[..., Any] | None = None
    max_inputs: int | None = 1
    subcategory: str = ""
    outputs: tuple[OutputSpec, ...] = ()
    output_factory: Callable[[int], tuple[OutputSpec, ...]] | None = None
    inputs: tuple[InputSpec, ...] = ()
    preserves_input_type: bool = False
    stack_processing_note: str = ""
    execution_policy: str = "auto"
    presentation_only: bool = False

    @property
    def has_input(self) -> bool:
        return self.input_type is not None or bool(self.inputs)

    @property
    def input_ports(self) -> tuple[InputSpec, ...]:
        if self.inputs:
            return self.inputs
        if self.input_type is None:
            return ()
        return (InputSpec("in", self.input_type, "Input"),)

    @property
    def is_multi_output(self) -> bool:
        """Whether this node can produce more than one output port."""
        return bool(self.outputs) or self.output_factory is not None

    @property
    def output_ports(self) -> tuple[OutputSpec, ...]:
        """Return declared static output ports, or a single default port.

        Nodes with a dynamic ``output_factory`` resolve their ports per node
        instance via ``PrototypePipeline.output_ports`` instead.
        """
        if self.presentation_only:
            return ()
        if self.outputs:
            return self.outputs
        return (OutputSpec("out", self.output_type),)

    @property
    def materializes_table_from_non_table(self) -> bool:
        """Whether running this operation crosses into the table domain."""

        ports = self.input_ports
        return bool(
            self.output_factory is None
            and len(self.output_ports) == 1
            and self.output_ports[0].output_type == "table"
            and ports
            and ports[0].input_type != "table"
        )

    @property
    def bypass_primary_input(self) -> InputSpec | None:
        """Return the schema-defined pass-through input, when one exists.

        Safe Node Bypass is a graph splice rather than an operation-specific
        implementation.  Any ordinary operation with a static single output
        can therefore be a candidate; the live graph performs the stricter
        source/consumer type check before Bypass can be authored.  Sources,
        writers, dynamically/multiply-output operations, and operations that
        materialize a table from a non-table input are boundaries and
        deliberately never expose the contract.  Table-to-table transforms
        remain valid pass-through candidates.
        """

        if (
            self.id in SAFE_BYPASS_BOUNDARY_OPERATION_IDS
            or self.function is None
            or not self.has_input
            or self.output_factory is not None
            or len(self.output_ports) != 1
        ):
            return None
        ports = self.input_ports
        if not ports:
            return None
        primary = ports[0]
        if self.materializes_table_from_non_table:
            return None
        return primary

    @property
    def supports_bypass(self) -> bool:
        """Whether this operation schema can participate in a safe splice."""

        return self.bypass_primary_input is not None


@dataclass(frozen=True)
class SourcePayload:
    data: Any
    metadata: dict | None = None
    name: str = ""
    image_state: ImageState | TableState | None = None
    revision_token: object | None = None
    axis_semantics_resolved: bool = False
    source_item: SourceItem | None = None


@dataclass
class GraphNode:
    id: str
    operation_id: str
    title: str
    category: str
    input_type: str | None
    output_type: str
    params: dict[str, Any] = field(default_factory=dict)
    max_inputs: int | None = 1
    execution_mode: str = "run"

    @property
    def has_input(self) -> bool:
        return self.input_type is not None


@dataclass(frozen=True)
class GraphConnection:
    source_id: str
    target_id: str
    target_port: int = 0
    source_port: int = 0
    tunnel_name: str = ""


@dataclass(frozen=True)
class OutputTunnel:
    name: str
    source_id: str
    source_port: int = 0


@dataclass(frozen=True)
class ConnectionResult:
    success: bool
    message: str
    removed: tuple[GraphConnection, ...] = ()
    connection: GraphConnection | None = None


@dataclass(frozen=True)
class OutputTunnelSpliceResult:
    """Immutable record of one node inserted before an output tunnel."""

    previous_tunnel: OutputTunnel
    tunnel: OutputTunnel
    upstream_connection: GraphConnection
    subscriber_connections: tuple[GraphConnection, ...]


@dataclass(frozen=True)
class PipelineExecutionPlan:
    """Read-only partition of one requested interactive graph execution."""

    dirty_node_ids: frozenset[str] | None
    candidate_node_ids: frozenset[str]
    barrier_node_ids: frozenset[str]
    blocked_node_ids: frozenset[str]
    runnable_node_ids: frozenset[str]
    target_node_ids: frozenset[str] | None = None


@dataclass
class PipelineRunState:
    """Mutable bookkeeping for one prepared graph execution.

    The graph and cache initialization is shared by the established CPU loop
    and the transactional device runner.  Values are committed separately so
    a device segment can finish before any result becomes caller-visible.
    """

    execution_plan: PipelineExecutionPlan
    remaining_node_ids: set[str]
    completed_node_ids: set[str]
    retained_node_ids: set[str]
    prune_unretained: bool = False


@dataclass(frozen=True)
class _ColocalizationCostesCacheEntry:
    """One fit plus strong ownership of its exact analysis inputs."""

    inputs: tuple[Any, ...]
    result: dict[str, float]

    def matches(self, inputs: Iterable[Any]) -> bool:
        candidate = tuple(inputs)
        return len(candidate) == len(self.inputs) and all(
            current is cached
            for current, cached in zip(candidate, self.inputs, strict=True)
        )


EXECUTION_READY = "ready"
EXECUTION_RUNNING = "running"
EXECUTION_STALE = "stale"
EXECUTION_BLOCKED = "blocked"
EXECUTION_ERROR = "error"
EXECUTION_NOT_CALCULATED = "not_calculated"
EXECUTION_POLICIES = {"auto", "manual"}
NODE_EXECUTION_RUN = "run"
NODE_EXECUTION_BYPASS = "bypass"
NODE_EXECUTION_MODES = frozenset({NODE_EXECUTION_RUN, NODE_EXECUTION_BYPASS})
MANUAL_RUN_CALCULATE = "calculate"
MANUAL_RUN_SKIP = "skip"
IMAGE_DATA_CATEGORY = "Image Data"
INTENSITY_CONTRAST_CATEGORY = "Intensity & Contrast"
SOURCE_OUTPUT_GROUP = "Source & Output"
AXES_REGIONS_GROUP = "Axes & Regions"
CHANNELS_COMPOSITES_GROUP = "Channels & Composites"
UTILITIES_GROUP = "Utilities"
MATH_LOGIC_GROUP = "Math & Logic"
LABEL_OPERATIONS_CATEGORY = "Label Operations"
MEASUREMENTS_CATEGORY = "Measurements"
SKELETON_NETWORK_GROUP = "Skeleton / Network QC"
COLOCALIZATION_CATEGORY = "Colocalization & Spatial Analysis"
FILTERING_CATEGORY = "Filtering"
SEGMENTATION_CATEGORY = "Segmentation"
SMOOTHING_DENOISING_GROUP = "Smoothing & Denoising"
EDGE_DETAIL_GROUP = "Edge & Detail"
BACKGROUND_CORRECTION_GROUP = "Background Correction"
RESTORATION_PSF_GROUP = "Restoration & PSF"
GLOBAL_THRESHOLDS_GROUP = "Global Thresholds"
LOCAL_THRESHOLDS_GROUP = "Local Thresholds"
OBJECT_SEPARATION_GROUP = "Object Separation"
IMAGEJ_DEFAULT_THRESHOLD_TITLE = "ImageJ Default Threshold (8-bit)"
IMAGEJ_LEGACY_TRIANGLE_THRESHOLD_TITLE = (
    "ImageJ Triangle Threshold (8-bit, legacy)"
)
MEASUREMENT_SHAPE_DESCRIPTORS_TOOLTIP = (
    "Add bounding-box and filled area or volume columns. For 2D objects this "
    "also adds convex area, solidity, and maximum Feret diameter. Calibrated "
    "physical-value columns are included when spatial calibration is available."
)
MEASUREMENT_AXIS_DESCRIPTORS_TOOLTIP = (
    "Add major- and minor-axis lengths plus inertia-tensor eigenvalues. For 2D "
    "objects this also adds eccentricity and orientation. Calibrated "
    "physical-value columns are included when spatial calibration is available."
)
MEASUREMENT_2D_BOUNDARY_DESCRIPTORS_TOOLTIP = (
    "For 2D objects, add perimeter and Crofton-perimeter columns. Physical "
    "perimeters are included when suitable isotropic calibration is available."
)
MEASUREMENT_DERIVED_SHAPE_RATIOS_TOOLTIP = (
    "Add major/minor-axis ratio, bounding-box side lengths and axis ratios, "
    "bounding-box fill fraction, and inertia-eigenvalue ratios."
)
MEASUREMENT_2D_SHAPE_MOMENTS_TOOLTIP = (
    "For 2D objects, add circularity, perimeter-to-area ratio, and all seven Hu "
    "moments."
)
SLICE_WISE_STACK_NOTICE = (
    "2D processing — each YX slice is handled independently."
)
DEFAULT_SLICE_WISE_STACK_NOTICE = (
    "Default: 2D processing — each YX slice is handled independently."
)
GLOBAL_THRESHOLD_OPERATIONS = {
    "otsu_threshold",
    "triangle_threshold",
    "imagej_auto_threshold",
    "li_threshold",
    "yen_threshold",
    "isodata_threshold",
    "minimum_threshold",
}
COLOCALIZATION_THRESHOLD_OPERATIONS = {
    "colocalization_mask",
    "colocalization_metrics",
    "masked_colocalization_metrics",
    "colocalization_scatter_plot",
    "masked_colocalization_scatter_plot",
    "colocalized_voxels",
    "masked_colocalized_voxels",
    "racc_index",
    "masked_racc_index",
    "object_colocalization_metrics",
}
LABEL_METADATA_MULTI_INPUT_OPERATIONS = {
    "analyze_skeleton_per_label",
    "event_localization",
    "label_overlap_association",
    "measure_objects_intensity",
    "nearest_object_distance",
    "object_colocalization_metrics",
}
SAME_SHAPE_GRID_OPERATIONS = {
    "analyze_skeleton_per_label",
    "cellprofiler_cytoplasm",
    "cellprofiler_finish_cells",
    "cellprofiler_propagation_seeds",
    "cellprofiler_propagation",
    "add_images",
    "calculate_weighted_image",
    "colocalization_mask",
    "colocalization_metrics",
    "colocalization_scatter_plot",
    "colocalized_voxels",
    "combine_channels",
    "event_localization",
    "label_overlap_association",
    "logical_and",
    "logical_or",
    "logical_xor",
    "marker_controlled_watershed",
    "mask_image",
    "masked_colocalization_metrics",
    "masked_colocalization_scatter_plot",
    "masked_colocalized_voxels",
    "masked_racc_index",
    "measure_objects_intensity",
    "nearest_object_distance",
    "object_colocalization_metrics",
    "racc_index",
    "ratio_image",
    "subtract_images",
}
PSF_SAMPLING_GRID_OPERATIONS = {
    "richardson_lucy_deconvolution",
    "richardson_lucy_tv_deconvolution",
}

SOURCE_PARAMETERS = (
    ParameterSpec(
        "source_mode",
        "Source",
        "choice",
        "napari layer",
        0,
        0,
        1,
        choices=("napari layer", "file path", "sample"),
    ),
    ParameterSpec("layer_name", "Napari layer", "text", "", 0, 0, 1),
    ParameterSpec("file_path", "File path", "text", "", 0, 0, 1),
    ParameterSpec("sample_name", "Sample", "text", "", 0, 0, 1),
    ParameterSpec("series_index", "Series", "int", 0, 0, 100000, 1),
    ParameterSpec("channel_colors", "Channel colours", "text", "", 0, 0, 1),
    ParameterSpec(
        "binding_mode",
        "Binding",
        "choice",
        "single item",
        0,
        0,
        1,
        choices=("single item", "collection"),
    ),
)

SPATIAL_MODE_PARAMETER = ParameterSpec(
    "spatial_mode",
    "Spatial processing",
    "choice",
    "Auto from axes",
    0,
    0,
    1,
    choices=("Auto from axes", "2D YX", "3D ZYX"),
    dynamic_choices=True,
    dynamic_choice_kind="spatial_mode",
    visibility=PARAMETER_VISIBILITY_SPATIAL_MODE_RELEVANT,
    tooltip=(
        "Plane-wise and volumetric choices stay available until all relevant "
        "input axes are explicit. The control is hidden only for a resolved "
        "scalar YX input, where the available choices are equivalent."
    ),
)

FILL_HOLES_SPATIAL_MODE_PARAMETER = replace(
    SPATIAL_MODE_PARAMETER,
    tooltip=(
        "Auto uses 3D ZYX when explicit Z, Y, and X axes are present; otherwise "
        "it uses 2D YX. In 3D, a cavity must be enclosed throughout the complete "
        "volume. In 2D, each YX slice is filled independently."
    ),
)

# A 3D-only measurement must continue to explain its dimensional requirement;
# hiding its only mode on 2D input would conceal a validation error.
VOLUMETRIC_SPATIAL_MODE_PARAMETER = replace(
    SPATIAL_MODE_PARAMETER,
    visibility=PARAMETER_VISIBILITY_ALWAYS,
    tooltip=(
        "This node is 3D-only. Auto follows resolved spatial-axis metadata; "
        "choose 3D ZYX only when the spatial axes are known to be Z, Y, and X. "
        "Physical lengths, areas, and volumes use the per-axis voxel spacing, "
        "including anisotropic spacing; unspecified spacing defaults to 1."
    ),
)

BACKGROUND_SPATIAL_MODE_PARAMETER = ParameterSpec(
    "spatial_mode",
    "Spatial processing",
    "choice",
    "2D YX",
    0,
    0,
    1,
    choices=("2D YX", "3D ZYX", "Auto from axes"),
    dynamic_choices=True,
    dynamic_choice_kind="spatial_mode",
    visibility=PARAMETER_VISIBILITY_SPATIAL_MODE_RELEVANT,
    tooltip=(
        "Plane-wise and volumetric choices stay available until all relevant "
        "input axes are explicit. The control is hidden only for a resolved "
        "scalar YX input, where the available choices are equivalent."
    ),
)

THRESHOLD_SCOPE_PARAMETER = ParameterSpec(
    "threshold_scope",
    "Histogram scope",
    "choice",
    "Stack histogram",
    0,
    0,
    1,
    choices=("Stack histogram", "Slice histogram"),
    visibility=PARAMETER_VISIBILITY_STACK_SCOPE_RELEVANT,
    tooltip=(
        "Stack histogram calculates one threshold from the complete input and "
        "applies it everywhere. Slice histogram calculates a separate "
        "threshold for each trailing YX plane. This changes threshold "
        "estimation only; it does not smooth image pixels."
    ),
)
HISTOGRAM_BINS_PARAMETER = ParameterSpec(
    "histogram_bins",
    "Float histogram bins",
    "int",
    256,
    2,
    65_536,
    1,
    visibility=PARAMETER_VISIBILITY_FLOATING_INPUT,
    slider_minimum=2,
    slider_maximum=4_096,
)

SCALAR_LUMA_CHANNEL_AXIS_PARAMETER = ParameterSpec(
    "channel_axis",
    "RGB/RGBA channel axis (-1 = scalar)",
    "int",
    -1,
    -1,
    64,
    1,
    tooltip=(
        "Select the axis containing encoded RGB or RGBA channels so the "
        "operation can reduce colour to luminance. Leave at -1 for scalar "
        "images. For encoded colour, choose the axis identified as RGB or "
        "RGBA in the input metadata; select it manually when those semantics "
        "are unresolved."
    ),
    visibility=PARAMETER_VISIBILITY_RGB_OR_RGBA_INPUT,
)

SCALAR_CHANNEL_AXIS_PARAMETER = ParameterSpec(
    "channel_axis",
    "Channel axis (-1 = scalar)",
    "int",
    -1,
    -1,
    64,
    1,
    tooltip=(
        "Select an explicitly identified fluorescence or encoded-colour "
        "channel axis. Leave at -1 for scalar images; unresolved metadata "
        "keeps this control available for a deliberate manual choice."
    ),
    visibility=PARAMETER_VISIBILITY_MULTICHANNEL_INPUT,
)

CROP_CHANNEL_AXIS_PARAMETER = replace(
    SCALAR_CHANNEL_AXIS_PARAMETER,
    label="Channel axis override (-1 = automatic)",
    tooltip=(
        "This does not crop channels. The chosen axis is protected while Crop "
        "Stack resolves the Y/X crop plane. Leave at -1 to use explicit "
        "channel metadata automatically; choose an axis only when channel "
        "semantics are unresolved."
    ),
    visibility=PARAMETER_VISIBILITY_CROP_CHANNEL_OVERRIDE,
)

OPTIONAL_CHANNEL_AXIS_PARAMETER = replace(
    SCALAR_CHANNEL_AXIS_PARAMETER,
    label="Channel axis (-1 = none)",
)

SPATIAL_OPERATIONS = {
    "analyze_skeleton_per_label",
    "skeletonize_labels",
    "auto_watershed_from_mask",
    "born_wolf_psf",
    "clear_border_objects",
    "convex_hull",
    "euclidean_distance_transform",
    "expand_labels",
    "event_localization",
    "find_label_boundaries",
    "fill_holes",
    "hysteresis_threshold",
    "h_maxima_markers",
    "label_overlap_association",
    "label_skeleton_branches",
    "label_skeleton_components",
    "measure_skeleton_branches",
    "skeleton_graph_tables",
    "measure_overall_skeleton_network",
    "measure_3d_mesh_morphology",
    "nearest_object_distance",
    "object_colocalization_metrics",
    "label_connected_components",
    "marker_controlled_watershed",
    "filter_labels_by_property",
    "filter_labels_by_volume",
    "analyze_skeleton",
    "measure_objects",
    "relabel_sequential",
    "remove_small_objects",
    "richardson_lucy_deconvolution",
    "richardson_lucy_tv_deconvolution",
    "rolling_ball_background",
    "prune_skeleton_branches",
    "subtract_background",
    "skeletonize",
    "skeleton_graph_overlay",
    "skeleton_keypoints",
}

_EXPLICIT_AXIS_METADATA_OPERATIONS = {
    "orthogonal_projection",
    "set_pixel_size",
}
_EXPLICIT_CHANNEL_AXIS_OPERATIONS = {
    "assign_channel_colors",
    "extract_channel",
    "split_channels",
}
_POSITIONAL_YX_OPERATIONS = frozenset(
    {
        "average_blur",
        "gaussian_blur",
        "imagej_gaussian_blur",
        "median_filter",
        "sigma_filter",
        "difference_of_gaussians",
        "bilateral_filter",
        "unsharp_mask",
        "non_local_means_filter",
        "sobel_filter",
        "laplace_filter",
        "canny_edges",
        "adaptive_mean_threshold",
        "adaptive_gaussian_threshold",
        "sauvola_threshold",
        "niblack_threshold",
        "imagej_auto_threshold",
        "dilate",
        "erode",
        "opening",
        "closing",
        "top_hat",
        "black_hat",
        "morphological_gradient",
        "remove_binary_outliers",
    }
)
_SLICE_HISTOGRAM_POSITIONAL_OPERATIONS = frozenset(
    {
        "otsu_threshold",
        "triangle_threshold",
        "li_threshold",
        "yen_threshold",
        "isodata_threshold",
        "minimum_threshold",
    }
)
_POSITIONAL_RESOLVED_SPATIAL_OPERATIONS = frozenset(
    {
        "convex_hull",
        "richardson_lucy_deconvolution",
        "richardson_lucy_tv_deconvolution",
        "rolling_ball_background",
        "subtract_background",
        "hysteresis_threshold",
        "fill_holes",
        "clear_border_objects",
        "find_label_boundaries",
        "remove_small_objects",
        "label_connected_components",
        "euclidean_distance_transform",
        "h_maxima_markers",
        "auto_watershed_from_mask",
        "marker_controlled_watershed",
        "expand_labels",
        "filter_labels_by_volume",
        "relabel_sequential",
        "skeletonize",
        "skeleton_keypoints",
        "label_skeleton_components",
        "label_skeleton_branches",
        "skeleton_graph_overlay",
        "prune_skeleton_branches",
    }
)
_EXACT_AXIS_CONTRACT_OPERATIONS = frozenset(
    {
        "born_wolf_psf",
        "combine_channels",
        "composite_to_rgb",
        "crop_stack",
        "extract_channel",
        "extract_time_point",
        "mip",
        "orthogonal_projection",
        "project_image",
        "reorder_axes",
        "rescale_axes",
        "select_axis_slice",
        "set_pixel_size",
        "skeleton_graph_overlay",
        "skeleton_keypoints",
        "split_axis",
        "split_channels",
    }
)
SCALAR_DEFAULT_CHANNEL_AXIS_OPERATIONS = frozenset(
    {
        "adaptive_gaussian_threshold",
        "adaptive_mean_threshold",
        "average_blur",
        "bilateral_filter",
        "binary_threshold",
        "canny_edges",
        "crop_stack",
        "difference_of_gaussians",
        "gaussian_blur",
        "gaussian_blur_3d",
        "hysteresis_threshold",
        "imagej_auto_threshold",
        "isodata_threshold",
        "laplace_filter",
        "li_threshold",
        "minimum_threshold",
        "median_filter",
        "sigma_filter",
        "niblack_threshold",
        "non_local_means_filter",
        "otsu_threshold",
        "rolling_ball_background",
        "sauvola_threshold",
        "sobel_filter",
        "subtract_background",
        "triangle_threshold",
        "unsharp_mask",
        "yen_threshold",
    }
)


def operation_call_parameter_value(
    operation_id: str,
    name: str,
    value: Any,
) -> Any:
    """Translate persisted UI sentinels to the direct operation API contract."""
    if (
        operation_id in SCALAR_DEFAULT_CHANNEL_AXIS_OPERATIONS
        and name == "channel_axis"
        and isinstance(value, Integral)
        and not isinstance(value, bool)
        and int(value) == -1
    ):
        return None
    return value


DEFAULT_DYNAMIC_OUTPUT_PORTS = 3
DYNAMIC_OUTPUT_COUNT_PARAM = "_vipp_dynamic_output_count"


COLOCALIZATION_SCATTER_PARAMETERS = (
    ParameterSpec(
        "threshold_mode",
        "Thresholds",
        "choice",
        "Manual",
        0,
        0,
        1,
        choices=("Manual", "Costes auto"),
    ),
    ParameterSpec(
        "channel_1_threshold",
        "Channel 1 threshold (native intensity)",
        "float",
        25.0,
        -1_000_000_000.0,
        1_000_000_000.0,
        1.0,
        2,
        visibility=PARAMETER_VISIBILITY_PARAMETER_IN,
        visibility_parameter="threshold_mode",
        visibility_values=("Manual",),
    ),
    ParameterSpec(
        "channel_2_threshold",
        "Channel 2 threshold (native intensity)",
        "float",
        25.0,
        -1_000_000_000.0,
        1_000_000_000.0,
        1.0,
        2,
        visibility=PARAMETER_VISIBILITY_PARAMETER_IN,
        visibility_parameter="threshold_mode",
        visibility_values=("Manual",),
    ),
    ParameterSpec(
        "bins",
        "Histogram bins per axis",
        "int",
        128,
        32,
        4_096,
        1,
        tooltip=(
            "Controls density detail independently of the exported raster size. "
            "Large values require proportionally more memory."
        ),
    ),
    ParameterSpec(
        "output_size",
        "Output size (pixels)",
        "int",
        512,
        64,
        4_096,
        64,
        tooltip="Width and height of the square RGB output image.",
    ),
    ParameterSpec(
        "range_percentile",
        "Populated range percentile",
        "float",
        100.0,
        50.0,
        100.0,
        0.1,
        1,
        tooltip=(
            "100 uses the exact ROI min/max independently on each axis. Lower "
            "values symmetrically clip sparse intensity outliers."
        ),
    ),
    ParameterSpec(
        "log_counts",
        "Log density",
        "bool",
        True,
        0,
        1,
        1,
    ),
)


def _split_channels_outputs(count: int) -> tuple[OutputSpec, ...]:
    """Build the output ports for a Split Channels node.

    ``count`` is the number of channels discovered when the node last ran; the
    pipeline supplies the default port count for a node that has not yet
    processed an image.
    """
    count = max(int(count), 0)
    return tuple(
        OutputSpec(f"channel_{index + 1}", "image", f"Ch {index + 1}")
        for index in range(count)
    )


def _split_axis_outputs(count: int) -> tuple[OutputSpec, ...]:
    count = max(int(count), 0)
    return tuple(
        OutputSpec(f"slice_{index + 1}", "image", f"Slice {index + 1}")
        for index in range(count)
    )


def _born_wolf_psf_outputs(count: int) -> tuple[OutputSpec, ...]:
    count = max(int(count), 0)
    return tuple(
        OutputSpec(f"channel_{index + 1}_psf", "image", f"Channel {index + 1} PSF")
        for index in range(count)
    )


def _analyze_label_skeleton_inputs(
    inputs,
    spatial_mode="Auto from axes",
    method="Auto",
    resolved_spatial_ndim=None,
    axis_names=None,
    axis_types=None,
    axis_scales=None,
    axis_units=None,
    source_name="",
    progress=None,
):
    """Adapt the graph's ordered original-label and optional skeleton ports."""
    if len(inputs) not in {1, 2}:
        raise ValueError(
            "Analyze Skeleton per Label needs original labels and an optional "
            "labeled skeleton."
        )
    return analyze_skeleton_per_label(
        inputs[0],
        inputs[1] if len(inputs) == 2 else None,
        spatial_mode=spatial_mode,
        method=method,
        resolved_spatial_ndim=resolved_spatial_ndim,
        axis_names=axis_names,
        axis_types=axis_types,
        axis_scales=axis_scales,
        axis_units=axis_units,
        source_name=source_name,
        progress=progress,
    )


NODE_LIBRARY: tuple[OperationSpec, ...] = (
    OperationSpec(
        "review_images",
        "Review Images",
        IMAGE_DATA_CATEGORY,
        "array",
        "none",
        max_inputs=2,
        subcategory="Review",
        inputs=(InputSpec("a", "array", "Image A"), InputSpec("b", "array", "Image B")),
        presentation_only=True,
        stack_processing_note=(
            "Read-only linked review of calculated images, RGB/RGBA, masks or labels. "
            "Display settings do not change pixels or calculations. "
            "Image B is optional."
        ),
    ),
    *registration_node_specs(),
    *detection_node_specs(),
    *time_detection_node_specs(),
    *tracking_node_specs(),
    OperationSpec(
        "input",
        "Image Source",
        IMAGE_DATA_CATEGORY,
        None,
        "image",
        SOURCE_PARAMETERS,
        subcategory=SOURCE_OUTPUT_GROUP,
    ),
    OperationSpec(
        "crop_stack",
        "Crop Stack",
        IMAGE_DATA_CATEGORY,
        "array",
        "image",
        (
            ParameterSpec(
                "z_start",
                "Z start",
                "int",
                0,
                0,
                256,
                1,
                visibility=PARAMETER_VISIBILITY_EXPLICIT_Z_AXIS,
                tooltip=(
                    "Samples removed from the beginning of the explicitly "
                    "declared Z axis. Generic Q axes are never treated as Z."
                ),
            ),
            ParameterSpec(
                "z_end",
                "Z end",
                "int",
                0,
                0,
                256,
                1,
                visibility=PARAMETER_VISIBILITY_EXPLICIT_Z_AXIS,
                tooltip=(
                    "Samples removed from the end of the explicitly declared "
                    "Z axis. At least one Z sample is always retained."
                ),
            ),
            ParameterSpec("top", "Top", "int", 0, 0, 256, 1),
            ParameterSpec("bottom", "Bottom", "int", 0, 0, 256, 1),
            ParameterSpec("left", "Left", "int", 0, 0, 256, 1),
            ParameterSpec("right", "Right", "int", 0, 0, 256, 1),
            CROP_CHANNEL_AXIS_PARAMETER,
        ),
        crop_stack,
        subcategory=AXES_REGIONS_GROUP,
        preserves_input_type=True,
    ),
    OperationSpec(
        "linear_scale_offset",
        "Linear Scale + Offset",
        INTENSITY_CONTRAST_CATEGORY,
        "array",
        "image",
        (
            ParameterSpec(
                "alpha",
                "Scale",
                "float",
                3.0,
                0.0,
                1000.0,
                0.0001,
                4,
                tooltip="Multiplier in Output = Input x Scale + Offset.",
            ),
            ParameterSpec(
                "beta",
                "Offset",
                "float",
                1.0,
                -100000.0,
                100000.0,
                1.0,
                2,
                tooltip=(
                    "Value added after scaling in Output = Input x Scale + Offset. "
                    "Integer results are rounded and limited to the input data "
                    "type's range."
                ),
            ),
        ),
        linear_scale_offset,
    ),
    OperationSpec(
        "gamma_correction",
        "Gamma Correction",
        INTENSITY_CONTRAST_CATEGORY,
        "array",
        "image",
        (ParameterSpec("gamma", "Gamma", "float", 0.5, 0.01, 5.0, 0.01, 3),),
        gamma_correction,
    ),
    OperationSpec(
        "average_blur",
        "Average Blur",
        FILTERING_CATEGORY,
        "array",
        "image",
        (
            ParameterSpec("size", "Kernel size", "int", 5, 1, 51, 1),
            SCALAR_CHANNEL_AXIS_PARAMETER,
        ),
        average_blur,
        subcategory=SMOOTHING_DENOISING_GROUP,
        stack_processing_note=SLICE_WISE_STACK_NOTICE,
    ),
    OperationSpec(
        "gaussian_blur",
        "Gaussian Blur",
        FILTERING_CATEGORY,
        "array",
        "image",
        (
            ParameterSpec("sigma", "Sigma", "float", 1.2, 0.0, 12.0, 0.1, 2),
            SCALAR_CHANNEL_AXIS_PARAMETER,
        ),
        gaussian_blur,
        subcategory=SMOOTHING_DENOISING_GROUP,
        stack_processing_note=SLICE_WISE_STACK_NOTICE,
    ),
    OperationSpec(
        "imagej_gaussian_blur",
        "ImageJ Gaussian Blur",
        FILTERING_CATEGORY,
        "array",
        "image",
        (
            ParameterSpec(
                "sigma", "Sigma (pixels)", "float", 1.5, 0.0, 8.5, 0.1, 2,
                tooltip=(
                    "Gaussian standard deviation in pixels, applied separately "
                    "to each XY slice. The supported ImageJ direct-filter "
                    "range is 0–8.5 pixels."
                ),
            ),
        ),
        imagej_gaussian_blur,
        subcategory=SMOOTHING_DENOISING_GROUP,
        stack_processing_note=SLICE_WISE_STACK_NOTICE,
    ),
    OperationSpec(
        "gaussian_blur_3d",
        "Gaussian Blur 3D",
        FILTERING_CATEGORY,
        "array",
        "image",
        (
            ParameterSpec(
                "sigma_z",
                "Sigma Z",
                "float",
                2.0,
                0.0,
                12.0,
                0.1,
                2,
                visibility=PARAMETER_VISIBILITY_THREE_SPATIAL_DIMENSIONS,
            ),
            ParameterSpec("sigma_y", "Sigma Y", "float", 2.0, 0.0, 12.0, 0.1, 2),
            ParameterSpec("sigma_x", "Sigma X", "float", 2.0, 0.0, 12.0, 0.1, 2),
            ParameterSpec("lock_xy", "Lock X/Y sigma", "bool", True, 0, 1, 1),
            SCALAR_CHANNEL_AXIS_PARAMETER,
        ),
        gaussian_blur_3d,
        subcategory=SMOOTHING_DENOISING_GROUP,
    ),
    OperationSpec(
        "born_wolf_psf",
        "Born-Wolf PSF",
        FILTERING_CATEGORY,
        "array",
        "image",
        (
            replace(
                SPATIAL_MODE_PARAMETER,
                visibility=PARAMETER_VISIBILITY_ALWAYS,
                tooltip=(
                    "Choose 2D or 3D PSF generation explicitly. A connected YX "
                    "image can still provide metadata for a manually configured "
                    "3D PSF, so this control remains available."
                ),
            ),
            ParameterSpec(
                "auto_parameters",
                "Auto from metadata",
                "bool",
                True,
                0,
                1,
                1,
            ),
            ParameterSpec(
                "wavelength_nm",
                "Emission wavelength nm",
                "float",
                0.0,
                0.0,
                2000.0,
                1.0,
                1,
            ),
            ParameterSpec(
                "numerical_aperture",
                "Numerical aperture",
                "float",
                0.0,
                0.0,
                2.0,
                0.01,
                3,
            ),
            ParameterSpec(
                "refractive_index",
                "Refractive index",
                "float",
                0.0,
                0.0,
                2.0,
                0.001,
                4,
            ),
            ParameterSpec(
                "pixel_size_xy_um",
                "XY pixel size um",
                "float",
                0.0,
                0.0,
                10.0,
                0.001,
                4,
            ),
            ParameterSpec(
                "z_step_um",
                "Z step um",
                "float",
                0.0,
                0.0,
                20.0,
                0.001,
                4,
            ),
            ParameterSpec(
                "xy_size",
                "PSF XY support (samples)",
                "int",
                65,
                9,
                1025,
                2,
                odd_only=True,
                tooltip=(
                    "Odd Y/X width of the generated PSF kernel. This controls "
                    "the finite support window, not the physical sampling "
                    "interval. Start with the default, calculate the PSF, and "
                    "increase this value if the tail-containment check identifies "
                    "Y or X. Larger support costs more time and memory."
                ),
            ),
            ParameterSpec(
                "z_size",
                "PSF Z support (samples)",
                "int",
                33,
                1,
                1025,
                2,
                odd_only=True,
                tooltip=(
                    "Odd Z depth of the generated PSF kernel. This controls the "
                    "finite support window, not the physical Z sampling interval. "
                    "Start with the default, calculate the PSF, and increase this "
                    "value if the tail-containment check identifies Z. Larger "
                    "support costs more time and memory."
                ),
            ),
            ParameterSpec("channel", "Channel", "int", -1, -1, 64, 1),
            ParameterSpec(
                "pupil_samples",
                "Pupil samples",
                "int",
                256,
                16,
                2048,
                16,
                tooltip=(
                    "Quadrature samples used for the optical pupil integral. "
                    "This controls numerical integration accuracy, not spatial "
                    "sampling or support. Increase it only when a convergence "
                    "check justifies the additional generation time."
                ),
            ),
            ParameterSpec(
                "normalize",
                "Normalize sum to 1",
                "bool",
                True,
                0,
                1,
                1,
                tooltip=(
                    "Scale the generated PSF to sum to one. This is normally "
                    "enabled for Richardson-Lucy deconvolution."
                ),
            ),
        ),
        born_wolf_psf_outputs,
        subcategory=RESTORATION_PSF_GROUP,
        output_factory=_born_wolf_psf_outputs,
    ),
    OperationSpec(
        "prepare_validate_psf",
        "Prepare / Validate PSF",
        FILTERING_CATEGORY,
        "array",
        "image",
        (
            ParameterSpec(
                "center_mode",
                "Center mode",
                "choice",
                "Peak",
                0,
                0,
                1,
                choices=("None", "Peak", "Centroid"),
            ),
            ParameterSpec(
                "clip_negatives",
                "Clip negatives",
                "bool",
                True,
                0,
                1,
                1,
                visibility=PARAMETER_VISIBILITY_NEGATIVE_VALUES_POSSIBLE,
            ),
            ParameterSpec("normalize_sum", "Normalize sum", "bool", True, 0, 1, 1),
            ParameterSpec(
                "minimum_valid_sum",
                "Minimum valid sum",
                "float",
                1e-12,
                0.0,
                1.0,
                1e-12,
                12,
                slider_minimum=0.0,
                slider_maximum=1e-9,
            ),
            ParameterSpec("force_odd_shape", "Force odd shape", "bool", True, 0, 1, 1),
            ParameterSpec(
                "crop_empty_border",
                "Crop empty border",
                "bool",
                False,
                0,
                1,
                1,
            ),
        ),
        prepare_validate_psf,
        subcategory=RESTORATION_PSF_GROUP,
    ),
    OperationSpec(
        "richardson_lucy_deconvolution",
        "Richardson-Lucy Deconvolution",
        FILTERING_CATEGORY,
        "image",
        "image",
        (
            replace(
                SPATIAL_MODE_PARAMETER,
                tooltip=(
                    "Restore each YX plane independently or restore a ZYX volume "
                    "in 3D. The PSF rank must match, and its physical sampling "
                    "and centering must be valid; more iterations cannot repair a "
                    "miscentered or incorrectly sampled PSF."
                ),
            ),
            ParameterSpec(
                "iterations",
                "Iterations",
                "int",
                25,
                1,
                500,
                1,
                tooltip=(
                    "Few iterations may leave the reconstruction under-converged. "
                    "Increasing iterations can recover detail, but can also "
                    "amplify noise, ringing, boundaries, or PSF-mismatch artifacts; "
                    "higher is not always scientifically better."
                ),
            ),
            ParameterSpec(
                "normalize_psf",
                "Normalize PSF",
                "bool",
                True,
                0,
                1,
                1,
                tooltip=(
                    "Scale the PSF sum to one before deconvolution. Keep this on "
                    "for normal microscopy PSFs. Normalization does not correct "
                    "PSF rank, sampling, centering, or insufficient support."
                ),
            ),
            ParameterSpec(
                "clip_negative_input",
                "Clip negative input",
                "bool",
                True,
                0,
                1,
                1,
                visibility=PARAMETER_VISIBILITY_NEGATIVE_VALUES_POSSIBLE,
                tooltip=(
                    "Replace negative observed intensities with zero before RL "
                    "updates. This is normally appropriate because RL assumes "
                    "non-negative photon intensities."
                ),
            ),
            ParameterSpec(
                "clip_output_negative",
                "Clip output negative",
                "bool",
                True,
                0,
                1,
                1,
                tooltip=(
                    "Clamp negative output samples to zero after restoring the "
                    "input scale. This is normally a safety setting."
                ),
            ),
            ParameterSpec(
                "preserve_input_scale",
                "Preserve input scale",
                "bool",
                True,
                0,
                1,
                1,
                tooltip=(
                    "Normalize each processed block internally and restore its "
                    "positive input scale in the output."
                ),
            ),
            ParameterSpec(
                "filter_epsilon",
                "Filter epsilon",
                "float",
                1e-12,
                0.0,
                1.0,
                1e-12,
                12,
                tooltip=(
                    "Advanced numerical guard for ratio updates where predicted "
                    "blur is extremely small. Normally leave it at 1e-12; changing "
                    "guards should not be the first response to structure loss."
                ),
                slider_minimum=0.0,
                slider_maximum=1e-9,
            ),
        ),
        richardson_lucy_deconvolution,
        max_inputs=2,
        subcategory=RESTORATION_PSF_GROUP,
        inputs=(
            InputSpec("image", "image", "Image"),
            InputSpec("psf", "image", "PSF"),
        ),
        execution_policy="manual",
    ),
    OperationSpec(
        "richardson_lucy_tv_deconvolution",
        "Richardson-Lucy TV Deconvolution",
        FILTERING_CATEGORY,
        "image",
        "image",
        (
            replace(
                SPATIAL_MODE_PARAMETER,
                tooltip=(
                    "Choose whether each YX plane is restored independently or "
                    "a ZYX volume is restored in 3D. The connected PSF must have "
                    "the same spatial dimensionality and matching physical "
                    "sampling. More iterations cannot repair a miscentered or "
                    "incorrectly sampled PSF. Auto uses axis metadata."
                ),
            ),
            ParameterSpec(
                "iterations",
                "Iterations",
                "int",
                25,
                1,
                100,
                1,
                tooltip=(
                    "Few iterations may leave the reconstruction under-converged. "
                    "Increasing iterations can recover detail, but can also "
                    "amplify noise, ringing, boundaries, and PSF-mismatch artifacts; "
                    "higher is not always scientifically better."
                ),
            ),
            ParameterSpec(
                "tv_regularization",
                "TV regularization",
                "float",
                0.002,
                0.0,
                0.1,
                0.0001,
                6,
                tooltip=(
                    "Start at zero or a very small value and increase only as "
                    "needed for noise. The conservative production default is "
                    "0.002; values around 0.008-0.012 are comparatively strong and "
                    "may erase real dim or fine structures. Zero gives ordinary RL."
                ),
            ),
            ParameterSpec(
                "tv_epsilon",
                "TV epsilon",
                "float",
                1e-6,
                1e-12,
                1e-2,
                1e-7,
                12,
                tooltip=(
                    "Advanced numerical guard that smooths the TV gradient norm "
                    "near zero. Usually leave it at 1e-6; it should not be the first "
                    "parameter changed in response to missing structure."
                ),
                visibility=PARAMETER_VISIBILITY_PARAMETER_NOT_IN,
                visibility_parameter="tv_regularization",
                visibility_values=(0, 0.0),
            ),
            ParameterSpec(
                "normalize_psf",
                "Normalize PSF",
                "bool",
                True,
                0,
                1,
                1,
                tooltip=(
                    "Scale the PSF sum to one before deconvolution. Keep this on "
                    "for normal microscopy PSFs. Normalization does not correct "
                    "PSF rank, sampling, centering, or insufficient support."
                ),
            ),
            ParameterSpec(
                "clip_negative_input",
                "Clip negative input",
                "bool",
                True,
                0,
                1,
                1,
                visibility=PARAMETER_VISIBILITY_NEGATIVE_VALUES_POSSIBLE,
                tooltip=(
                    "Replace negative observed intensities with zero before the RL "
                    "updates. This is normally appropriate because RL assumes "
                    "non-negative photon intensities; disabling it can destabilize "
                    "background-subtracted data."
                ),
            ),
            ParameterSpec(
                "clip_output_negative",
                "Clip output negative",
                "bool",
                True,
                0,
                1,
                1,
                tooltip=(
                    "Apply a final zero clamp after restoring the input scale. The "
                    "RL-TV iterations already keep their estimate non-negative, so "
                    "this is normally a safety setting with no visible effect."
                ),
            ),
            ParameterSpec(
                "preserve_input_scale",
                "Preserve input scale",
                "bool",
                True,
                0,
                1,
                1,
                tooltip=(
                    "Normalize each processed block by its positive maximum "
                    "internally, then restore that scale in the output. This makes "
                    "numerical guards more comparable across different intensity "
                    "ranges."
                ),
            ),
            ParameterSpec(
                "filter_epsilon",
                "Filter epsilon",
                "float",
                1e-12,
                0.0,
                1e-3,
                1e-12,
                15,
                tooltip=(
                    "Advanced guard for RL ratio updates where predicted blur is "
                    "extremely small. Normally leave it at 1e-12; changing numerical "
                    "guards should not be the first response to structure loss."
                ),
            ),
            ParameterSpec(
                "denominator_floor",
                "Denominator floor",
                "float",
                0.05,
                1e-6,
                1.0,
                0.01,
                6,
                tooltip=(
                    "Advanced lower bound for the TV update denominator. Keep the "
                    "default 0.05 unless diagnosing a demonstrated instability; this "
                    "guard is not a first response to blurred or missing structure."
                ),
                visibility=PARAMETER_VISIBILITY_PARAMETER_NOT_IN,
                visibility_parameter="tv_regularization",
                visibility_values=(0, 0.0),
            ),
        ),
        richardson_lucy_tv_deconvolution,
        max_inputs=2,
        subcategory=RESTORATION_PSF_GROUP,
        inputs=(
            InputSpec("image", "image", "Image"),
            InputSpec("psf", "image", "PSF"),
        ),
        execution_policy="manual",
    ),
    OperationSpec(
        "median_filter",
        "Median Filter",
        FILTERING_CATEGORY,
        "array",
        "image",
        (
            ParameterSpec("size", "Kernel size", "int", 5, 1, 51, 2, odd_only=True),
            SCALAR_CHANNEL_AXIS_PARAMETER,
        ),
        median_filter,
        subcategory=SMOOTHING_DENOISING_GROUP,
        stack_processing_note=SLICE_WISE_STACK_NOTICE,
    ),
    OperationSpec(
        "sigma_filter",
        "Sigma Filter",
        FILTERING_CATEGORY,
        "array",
        "image",
        (
            ParameterSpec(
                "radius",
                "Radius",
                "float",
                2.0,
                0.5,
                10.0,
                0.05,
                2,
                tooltip=(
                    "Radius of Fiji Sigma Filter Plus' circular YX footprint. "
                    "The documented 1.5–1.75 and 2.5–2.85 footprint plateaus "
                    "are reproduced exactly."
                ),
            ),
            ParameterSpec(
                "sigma_width",
                "Sigma width",
                "float",
                2.0,
                0.0,
                1_000_000.0,
                0.1,
                3,
                tooltip=(
                    "Keep neighborhood samples inside center ± this many "
                    "population standard deviations. The interval is inclusive."
                ),
                slider_minimum=0.0,
                slider_maximum=10.0,
            ),
            ParameterSpec(
                "minimum_pixel_fraction",
                "Minimum pixel fraction",
                "float",
                0.2,
                0.0,
                1.0,
                0.01,
                3,
                tooltip=(
                    "Required selected-sample fraction. If too few pixels pass, "
                    "the configured fallback is used."
                ),
            ),
            ParameterSpec(
                "outlier_aware",
                "Exclude center in fallback",
                "bool",
                True,
                0,
                1,
                1,
                tooltip=(
                    "When too few samples pass, average the full footprint "
                    "without the center pixel. Turn off to use the full mean."
                ),
            ),
            SCALAR_CHANNEL_AXIS_PARAMETER,
        ),
        sigma_filter,
        subcategory=SMOOTHING_DENOISING_GROUP,
        stack_processing_note=SLICE_WISE_STACK_NOTICE,
    ),
    OperationSpec(
        "bilateral_filter",
        "Bilateral Filtering",
        FILTERING_CATEGORY,
        "array",
        "image",
        (
            ParameterSpec("diameter", "Diameter", "int", 5, 3, 31, 2, odd_only=True),
            ParameterSpec(
                "sigma_color",
                "Sigma color",
                "float",
                5.0,
                0.1,
                50.0,
                0.1,
                2,
            ),
            ParameterSpec(
                "sigma_space",
                "Sigma space",
                "float",
                5.0,
                0.1,
                50.0,
                0.1,
                2,
            ),
            OPTIONAL_CHANNEL_AXIS_PARAMETER,
        ),
        bilateral_filter,
        subcategory=SMOOTHING_DENOISING_GROUP,
        stack_processing_note=SLICE_WISE_STACK_NOTICE,
    ),
    OperationSpec(
        "non_local_means_filter",
        "Non-Local Means",
        FILTERING_CATEGORY,
        "array",
        "image",
        (
            ParameterSpec(
                "patch_size", "Patch size", "int", 5, 3, 15, 2, odd_only=True
            ),
            ParameterSpec("patch_distance", "Patch distance", "int", 6, 1, 20, 1),
            ParameterSpec("h", "Filter strength", "float", 0.08, 0.0, 1.0, 0.01, 3),
            ParameterSpec("fast_mode", "Fast mode", "bool", True, 0, 1, 1),
            OPTIONAL_CHANNEL_AXIS_PARAMETER,
        ),
        non_local_means_filter,
        subcategory=SMOOTHING_DENOISING_GROUP,
        stack_processing_note=SLICE_WISE_STACK_NOTICE,
    ),
    OperationSpec(
        "rolling_ball_background",
        "Rolling-Ball Background",
        FILTERING_CATEGORY,
        "array",
        "image",
        (
            ParameterSpec("radius", "Radius (px)", "float", 50.0, 1.0, 500.0, 1.0, 1),
            ParameterSpec(
                "light_background",
                "Light background",
                "bool",
                False,
                0,
                1,
                1,
            ),
            ParameterSpec(
                "disable_smoothing",
                "Disable smoothing",
                "bool",
                False,
                0,
                1,
                1,
            ),
            BACKGROUND_SPATIAL_MODE_PARAMETER,
            SCALAR_CHANNEL_AXIS_PARAMETER,
        ),
        rolling_ball_background,
        subcategory=BACKGROUND_CORRECTION_GROUP,
        stack_processing_note=DEFAULT_SLICE_WISE_STACK_NOTICE,
    ),
    OperationSpec(
        "subtract_background",
        "Subtract Background",
        FILTERING_CATEGORY,
        "array",
        "image",
        (
            ParameterSpec("radius", "Radius (px)", "float", 50.0, 1.0, 500.0, 1.0, 1),
            ParameterSpec(
                "light_background",
                "Light background",
                "bool",
                False,
                0,
                1,
                1,
            ),
            ParameterSpec(
                "disable_smoothing",
                "Disable smoothing",
                "bool",
                False,
                0,
                1,
                1,
            ),
            ParameterSpec(
                "clip_negative",
                "Clip negative values",
                "bool",
                True,
                0,
                1,
                1,
            ),
            BACKGROUND_SPATIAL_MODE_PARAMETER,
            SCALAR_CHANNEL_AXIS_PARAMETER,
        ),
        subtract_background,
        subcategory=BACKGROUND_CORRECTION_GROUP,
        stack_processing_note=DEFAULT_SLICE_WISE_STACK_NOTICE,
    ),
    OperationSpec(
        "difference_of_gaussians",
        "Difference of Gaussians",
        FILTERING_CATEGORY,
        "array",
        "image",
        (
            ParameterSpec("low_sigma", "Low sigma", "float", 1.0, 0.0, 50.0, 0.1, 2),
            ParameterSpec("high_sigma", "High sigma", "float", 3.0, 0.0, 50.0, 0.1, 2),
            SCALAR_CHANNEL_AXIS_PARAMETER,
        ),
        difference_of_gaussians_filter,
        subcategory=EDGE_DETAIL_GROUP,
        stack_processing_note=SLICE_WISE_STACK_NOTICE,
    ),
    OperationSpec(
        "unsharp_mask",
        "Unsharp Mask",
        FILTERING_CATEGORY,
        "array",
        "image",
        (
            ParameterSpec("radius", "Radius", "float", 1.0, 0.0, 50.0, 0.1, 2),
            ParameterSpec("amount", "Amount", "float", 1.0, 0.0, 10.0, 0.1, 2),
            OPTIONAL_CHANNEL_AXIS_PARAMETER,
        ),
        unsharp_mask_filter,
        subcategory=EDGE_DETAIL_GROUP,
        stack_processing_note=SLICE_WISE_STACK_NOTICE,
    ),
    OperationSpec(
        "sobel_filter",
        "Sobel Edges",
        FILTERING_CATEGORY,
        "array",
        "image",
        (SCALAR_LUMA_CHANNEL_AXIS_PARAMETER,),
        sobel_filter,
        subcategory=EDGE_DETAIL_GROUP,
        stack_processing_note=SLICE_WISE_STACK_NOTICE,
    ),
    OperationSpec(
        "canny_edges",
        "Canny Edges",
        FILTERING_CATEGORY,
        "array",
        "mask",
        (
            ParameterSpec("sigma", "Sigma", "float", 1.0, 0.0, 12.0, 0.1, 2),
            ParameterSpec(
                "low_quantile",
                "Low quantile",
                "float",
                0.1,
                0.0,
                1.0,
                0.01,
                3,
            ),
            ParameterSpec(
                "high_quantile",
                "High quantile",
                "float",
                0.2,
                0.0,
                1.0,
                0.01,
                3,
            ),
            SCALAR_LUMA_CHANNEL_AXIS_PARAMETER,
        ),
        canny_edges,
        subcategory=EDGE_DETAIL_GROUP,
        stack_processing_note=SLICE_WISE_STACK_NOTICE,
    ),
    OperationSpec(
        "laplace_filter",
        "Laplace Filter",
        FILTERING_CATEGORY,
        "array",
        "image",
        (
            ParameterSpec(
                "kernel_size", "Kernel size", "int", 3, 3, 15, 2, odd_only=True
            ),
            SCALAR_LUMA_CHANNEL_AXIS_PARAMETER,
        ),
        laplace_filter,
        subcategory=EDGE_DETAIL_GROUP,
        stack_processing_note=SLICE_WISE_STACK_NOTICE,
    ),
    OperationSpec(
        "mip",
        "Maximum Projection",
        "Projection",
        "array",
        "image",
        (ParameterSpec("axis", "Axis", "int", 0, 0, 5, 1),),
        max_intensity_projection,
    ),
    OperationSpec(
        "project_image",
        "Project Image",
        "Projection",
        "array",
        "image",
        (
            ParameterSpec(
                "axes",
                "Project axis / axes",
                "choice",
                "auto",
                0,
                0,
                1,
                choices=(
                    "auto",
                    "non_yx_spatial",
                ),
                choice_labels=(
                    "Auto (Z if present)",
                    "All non-YX spatial axes",
                ),
                dynamic_choices=True,
                dynamic_choice_kind="projection_axes",
            ),
            ParameterSpec(
                "method",
                "Projection method",
                "choice",
                "Maximum",
                0,
                0,
                1,
                choices=(
                    "Maximum",
                    "Mean",
                    "Minimum",
                    "Median",
                    "Sum",
                    "Standard deviation",
                ),
            ),
        ),
        project_image,
    ),
    OperationSpec(
        "orthogonal_projection",
        "Orthogonal Projection",
        "Projection",
        "array",
        "image",
        (
            ParameterSpec(
                "method",
                "Projection method",
                "choice",
                "Maximum",
                0,
                0,
                1,
                choices=(
                    "Maximum",
                    "Mean",
                    "Minimum",
                    "Median",
                    "Sum",
                    "Standard deviation",
                ),
            ),
            ParameterSpec(
                "use_physical_scale",
                "Use physical pixel size",
                "bool",
                True,
                0,
                1,
                1,
            ),
        ),
        orthogonal_projection,
    ),
    OperationSpec(
        "select_axis_slice",
        "Select Axis Slice",
        IMAGE_DATA_CATEGORY,
        "array",
        "any",
        (
            ParameterSpec("axis", "Axis", "int", 0, 0, 5, 1),
            ParameterSpec("index", "Index", "int", 0, 0, 1024, 1),
        ),
        select_axis_slice,
        subcategory=AXES_REGIONS_GROUP,
        preserves_input_type=True,
    ),
    OperationSpec(
        "extract_time_point",
        "Extract Time Point",
        IMAGE_DATA_CATEGORY,
        "array",
        "array",
        (
            ParameterSpec(
                "time_point",
                "Time point",
                "int",
                0,
                0,
                0,
                1,
                tooltip="Zero-based index on the declared time axis.",
            ),
        ),
        extract_time_point,
        subcategory=AXES_REGIONS_GROUP,
        preserves_input_type=True,
    ),
    OperationSpec(
        "split_axis",
        "Split Axis",
        IMAGE_DATA_CATEGORY,
        "array",
        "image",
        (
            ParameterSpec(
                "axis",
                "Axis to split",
                "choice",
                "axis:0",
                0,
                0,
                1,
                choices=("axis:0",),
                choice_labels=("Axis 0",),
                dynamic_choices=True,
                dynamic_choice_kind="axis_index",
            ),
        ),
        split_axis,
        subcategory=AXES_REGIONS_GROUP,
        output_factory=_split_axis_outputs,
        preserves_input_type=True,
    ),
    OperationSpec(
        "reorder_axes",
        "Reorder Axes",
        IMAGE_DATA_CATEGORY,
        "array",
        "any",
        (
            ParameterSpec(
                "order",
                "Output axis order",
                "text",
                "",
                0,
                0,
                1,
            ),
        ),
        reorder_axes,
        subcategory=AXES_REGIONS_GROUP,
        preserves_input_type=True,
    ),
    OperationSpec(
        "set_microscope_metadata",
        "Set Microscope Metadata",
        IMAGE_DATA_CATEGORY,
        "array",
        "image",
        (
            ParameterSpec(
                "channel_1_wavelength_nm",
                "Channel 1 emission wavelength (nm)",
                "float",
                0.0,
                0.0,
                2000.0,
                1.0,
                1,
            ),
            ParameterSpec(
                "channel_2_wavelength_nm",
                "Channel 2 emission wavelength (nm)",
                "float",
                0.0,
                0.0,
                2000.0,
                1.0,
                1,
            ),
            ParameterSpec(
                "channel_3_wavelength_nm",
                "Channel 3 emission wavelength (nm)",
                "float",
                0.0,
                0.0,
                2000.0,
                1.0,
                1,
            ),
            ParameterSpec(
                "numerical_aperture",
                "Objective numerical aperture",
                "float",
                0.0,
                0.0,
                2.0,
                0.01,
                3,
            ),
            ParameterSpec(
                "refractive_index",
                "Immersion refractive index",
                "float",
                0.0,
                0.0,
                2.0,
                0.001,
                4,
            ),
        ),
        set_microscope_metadata,
        subcategory=AXES_REGIONS_GROUP,
        preserves_input_type=True,
    ),
    OperationSpec(
        "set_pixel_size",
        "Set Pixel Size / Units",
        IMAGE_DATA_CATEGORY,
        "array",
        "image",
        (
            ParameterSpec(
                "x_size",
                "X pixel size",
                "float",
                1.0,
                0.0001,
                10000.0,
                0.01,
                4,
            ),
            ParameterSpec(
                "y_size",
                "Y pixel size",
                "float",
                1.0,
                0.0001,
                10000.0,
                0.01,
                4,
            ),
            ParameterSpec(
                "z_size",
                "Z step size",
                "float",
                1.0,
                0.0001,
                10000.0,
                0.01,
                4,
                visibility=PARAMETER_VISIBILITY_THREE_SPATIAL_DIMENSIONS,
                tooltip=(
                    "Shown when explicit metadata identifies a Z spatial axis; "
                    "unresolved axis metadata keeps it available."
                ),
            ),
            ParameterSpec(
                "unit",
                "Unit",
                "choice",
                "micrometer",
                0,
                0,
                1,
                choices=(
                    "micrometer",
                    "nanometer",
                    "millimeter",
                    "meter",
                    "pixel",
                ),
            ),
        ),
        set_pixel_size,
        subcategory=AXES_REGIONS_GROUP,
        preserves_input_type=True,
    ),
    OperationSpec(
        "rescale_axes",
        "Rescale Axes",
        IMAGE_DATA_CATEGORY,
        "array",
        "image",
        (
            ParameterSpec(
                "x_scale",
                "X scale factor",
                "float",
                1.0,
                0.01,
                20.0,
                0.01,
                3,
            ),
            ParameterSpec(
                "y_scale",
                "Y scale factor",
                "float",
                1.0,
                0.01,
                20.0,
                0.01,
                3,
            ),
            ParameterSpec(
                "z_scale",
                "Z scale factor",
                "float",
                1.0,
                0.01,
                20.0,
                0.01,
                3,
                visibility=PARAMETER_VISIBILITY_THREE_SPATIAL_DIMENSIONS,
                tooltip=(
                    "Shown when explicit metadata identifies a Z spatial axis; "
                    "unresolved axis metadata keeps it available."
                ),
            ),
            ParameterSpec(
                "lock_xy",
                "Lock X/Y aspect ratio",
                "bool",
                True,
                0,
                1,
                1,
            ),
            ParameterSpec(
                "interpolation",
                "Interpolation",
                "choice",
                "Auto",
                0,
                0,
                1,
                choices=(
                    "Auto",
                    "Nearest neighbor",
                    "Linear (bilinear/trilinear)",
                    "Cubic (bicubic/tricubic)",
                    "Quadratic spline",
                    "Quartic spline",
                    "Quintic spline",
                ),
            ),
            ParameterSpec(
                "anti_aliasing",
                "Anti-alias downsampling",
                "bool",
                True,
                0,
                1,
                1,
            ),
        ),
        rescale_axes,
        subcategory=AXES_REGIONS_GROUP,
        preserves_input_type=True,
    ),
    OperationSpec(
        "otsu_threshold",
        "Otsu Threshold",
        SEGMENTATION_CATEGORY,
        "array",
        "mask",
        (
            THRESHOLD_SCOPE_PARAMETER,
            HISTOGRAM_BINS_PARAMETER,
            SCALAR_LUMA_CHANNEL_AXIS_PARAMETER,
        ),
        otsu_threshold,
        subcategory=GLOBAL_THRESHOLDS_GROUP,
    ),
    OperationSpec(
        "triangle_threshold",
        "Triangle Threshold",
        SEGMENTATION_CATEGORY,
        "array",
        "mask",
        (
            THRESHOLD_SCOPE_PARAMETER,
            HISTOGRAM_BINS_PARAMETER,
            SCALAR_LUMA_CHANNEL_AXIS_PARAMETER,
        ),
        triangle_threshold,
        subcategory=GLOBAL_THRESHOLDS_GROUP,
    ),
    OperationSpec(
        "imagej_auto_threshold",
        IMAGEJ_DEFAULT_THRESHOLD_TITLE,
        SEGMENTATION_CATEGORY,
        "array",
        "mask",
        (SCALAR_LUMA_CHANNEL_AXIS_PARAMETER,),
        imagej_auto_threshold,
        subcategory=GLOBAL_THRESHOLDS_GROUP,
        stack_processing_note=SLICE_WISE_STACK_NOTICE,
    ),
    OperationSpec(
        "li_threshold",
        "Li Threshold",
        SEGMENTATION_CATEGORY,
        "array",
        "mask",
        (THRESHOLD_SCOPE_PARAMETER, SCALAR_LUMA_CHANNEL_AXIS_PARAMETER),
        li_threshold,
        subcategory=GLOBAL_THRESHOLDS_GROUP,
    ),
    OperationSpec(
        "yen_threshold",
        "Yen Threshold",
        SEGMENTATION_CATEGORY,
        "array",
        "mask",
        (
            THRESHOLD_SCOPE_PARAMETER,
            HISTOGRAM_BINS_PARAMETER,
            SCALAR_LUMA_CHANNEL_AXIS_PARAMETER,
        ),
        yen_threshold,
        subcategory=GLOBAL_THRESHOLDS_GROUP,
    ),
    OperationSpec(
        "isodata_threshold",
        "Isodata Threshold",
        SEGMENTATION_CATEGORY,
        "array",
        "mask",
        (
            THRESHOLD_SCOPE_PARAMETER,
            HISTOGRAM_BINS_PARAMETER,
            SCALAR_LUMA_CHANNEL_AXIS_PARAMETER,
        ),
        isodata_threshold,
        subcategory=GLOBAL_THRESHOLDS_GROUP,
    ),
    OperationSpec(
        "minimum_threshold",
        "Minimum Threshold",
        SEGMENTATION_CATEGORY,
        "array",
        "mask",
        (
            THRESHOLD_SCOPE_PARAMETER,
            HISTOGRAM_BINS_PARAMETER,
            ParameterSpec(
                "max_iterations",
                "Histogram smoothing pass limit",
                "int",
                10_000,
                1,
                10_000,
                25,
                tooltip=(
                    "Safety limit, not a fixed amount of smoothing. Each pass "
                    "applies a 3-bin moving average to the intensity histogram, "
                    "never to the image. Smoothing stops when fewer than three "
                    "peaks remain; calculation succeeds only if exactly two "
                    "peaks remain, then uses the lowest valley between them as the "
                    "threshold. If no two-peak solution is found "
                    "before this limit, calculation reports an error instead "
                    "of switching methods."
                ),
            ),
            SCALAR_LUMA_CHANNEL_AXIS_PARAMETER,
        ),
        minimum_threshold,
        subcategory=GLOBAL_THRESHOLDS_GROUP,
    ),
    OperationSpec(
        "binary_threshold",
        "Binary Threshold",
        SEGMENTATION_CATEGORY,
        "array",
        "mask",
        (
            ParameterSpec(
                "foreground",
                "Foreground",
                "choice",
                "Above",
                0,
                0,
                1,
                choices=("Above", "Below", "In range", "Outside range"),
                tooltip=(
                    "Above/Below select values strictly above/below the threshold. "
                    "In range includes both low and high limits; Outside range "
                    "selects values below low or above high. Equal values belong "
                    "to In range, not Outside range. NaN always stays background."
                ),
            ),
            ParameterSpec(
                "threshold",
                "Threshold",
                "float",
                0.5,
                0.0,
                1.0,
                0.01,
                3,
                data_dependent_bounds=True,
                visibility=PARAMETER_VISIBILITY_PARAMETER_IN,
                visibility_parameter="foreground",
                visibility_values=("Above", "Below"),
            ),
            ParameterSpec(
                "low_threshold",
                "Low threshold",
                "float",
                0.25,
                0.0,
                1.0,
                0.01,
                3,
                data_dependent_bounds=True,
                visibility=PARAMETER_VISIBILITY_PARAMETER_IN,
                visibility_parameter="foreground",
                visibility_values=("In range", "Outside range"),
                tooltip=(
                    "Lower intensity limit. Included by In range; "
                    "excluded by Outside range."
                ),
            ),
            ParameterSpec(
                "high_threshold",
                "High threshold",
                "float",
                0.75,
                0.0,
                1.0,
                0.01,
                3,
                data_dependent_bounds=True,
                visibility=PARAMETER_VISIBILITY_PARAMETER_IN,
                visibility_parameter="foreground",
                visibility_values=("In range", "Outside range"),
                tooltip=(
                    "Upper intensity limit. Included by In range; "
                    "excluded by Outside range."
                ),
            ),
            SCALAR_LUMA_CHANNEL_AXIS_PARAMETER,
        ),
        binary_threshold,
        subcategory=GLOBAL_THRESHOLDS_GROUP,
    ),
    OperationSpec(
        "hysteresis_threshold",
        "Hysteresis Threshold",
        SEGMENTATION_CATEGORY,
        "array",
        "mask",
        (
            ParameterSpec(
                "low_threshold",
                "Low threshold",
                "float",
                0.25,
                0.0,
                1.0,
                0.01,
                3,
                data_dependent_bounds=True,
            ),
            ParameterSpec(
                "high_threshold",
                "High threshold",
                "float",
                0.7,
                0.0,
                1.0,
                0.01,
                3,
                data_dependent_bounds=True,
            ),
            SPATIAL_MODE_PARAMETER,
            SCALAR_LUMA_CHANNEL_AXIS_PARAMETER,
        ),
        hysteresis_threshold,
        subcategory=GLOBAL_THRESHOLDS_GROUP,
    ),
    OperationSpec(
        "adaptive_mean_threshold",
        "Adaptive Mean Threshold",
        SEGMENTATION_CATEGORY,
        "array",
        "mask",
        (
            ParameterSpec(
                "block_size", "Block size", "int", 11, 3, 101, 2, odd_only=True
            ),
            ParameterSpec("c", "C", "float", 2.0, -50.0, 50.0, 0.1, 2),
            SCALAR_LUMA_CHANNEL_AXIS_PARAMETER,
        ),
        adaptive_mean_threshold,
        subcategory=LOCAL_THRESHOLDS_GROUP,
        stack_processing_note=SLICE_WISE_STACK_NOTICE,
    ),
    OperationSpec(
        "adaptive_gaussian_threshold",
        "Adaptive Gaussian Threshold",
        SEGMENTATION_CATEGORY,
        "array",
        "mask",
        (
            ParameterSpec(
                "block_size", "Block size", "int", 11, 3, 101, 2, odd_only=True
            ),
            ParameterSpec("c", "C", "float", 2.0, -50.0, 50.0, 0.1, 2),
            SCALAR_LUMA_CHANNEL_AXIS_PARAMETER,
        ),
        adaptive_gaussian_threshold,
        subcategory=LOCAL_THRESHOLDS_GROUP,
        stack_processing_note=SLICE_WISE_STACK_NOTICE,
    ),
    OperationSpec(
        "sauvola_threshold",
        "Sauvola Threshold",
        SEGMENTATION_CATEGORY,
        "array",
        "mask",
        (
            ParameterSpec(
                "window_size", "Window size", "int", 15, 3, 151, 2, odd_only=True
            ),
            ParameterSpec("k", "k", "float", 0.2, -2.0, 2.0, 0.01, 3),
            ParameterSpec(
                "dynamic_range",
                "Dynamic range (0 auto)",
                "float",
                0.0,
                0.0,
                1_000_000.0,
                0.1,
                3,
                slider_minimum=0.0,
                slider_maximum=255.0,
            ),
            SCALAR_LUMA_CHANNEL_AXIS_PARAMETER,
        ),
        sauvola_threshold,
        subcategory=LOCAL_THRESHOLDS_GROUP,
        stack_processing_note=SLICE_WISE_STACK_NOTICE,
    ),
    OperationSpec(
        "niblack_threshold",
        "Niblack Threshold",
        SEGMENTATION_CATEGORY,
        "array",
        "mask",
        (
            ParameterSpec(
                "window_size", "Window size", "int", 15, 3, 151, 2, odd_only=True
            ),
            ParameterSpec("k", "k", "float", 0.2, -2.0, 2.0, 0.01, 3),
            SCALAR_LUMA_CHANNEL_AXIS_PARAMETER,
        ),
        niblack_threshold,
        subcategory=LOCAL_THRESHOLDS_GROUP,
        stack_processing_note=SLICE_WISE_STACK_NOTICE,
    ),
    OperationSpec(
        "auto_watershed_from_mask",
        "Auto Watershed From Mask",
        SEGMENTATION_CATEGORY,
        "array",
        "labels",
        (
            ParameterSpec(
                "h",
                "H / prominence in px/voxels (0 = local maxima)",
                "float",
                1.0,
                0.0,
                5.0,
                0.1,
                3,
            ),
            ParameterSpec(
                "connectivity",
                "Marker connectivity",
                "choice",
                "Full connectivity",
                0,
                0,
                1,
                choices=("Face connected", "Full connectivity"),
            ),
            ParameterSpec(
                "image_mode",
                "Image meaning",
                "choice",
                "Distance map (invert)",
                0,
                0,
                1,
                choices=("Distance map (invert)", "Elevation image"),
            ),
            ParameterSpec(
                "compactness",
                "Compactness",
                "float",
                0.0,
                0.0,
                100.0,
                0.1,
                3,
            ),
            ParameterSpec(
                "watershed_line",
                "Watershed line",
                "bool",
                False,
                0,
                1,
                1,
            ),
            SPATIAL_MODE_PARAMETER,
        ),
        auto_watershed_from_mask,
        subcategory=OBJECT_SEPARATION_GROUP,
    ),
    OperationSpec(
        "euclidean_distance_transform",
        "Euclidean Distance Transform",
        SEGMENTATION_CATEGORY,
        "array",
        "image",
        (SPATIAL_MODE_PARAMETER,),
        euclidean_distance_transform,
        subcategory=OBJECT_SEPARATION_GROUP,
    ),
    OperationSpec(
        "h_maxima_markers",
        "H-Maxima Markers",
        SEGMENTATION_CATEGORY,
        "array",
        "labels",
        (
            ParameterSpec(
                "h",
                "H / prominence in px/voxels (0 = local maxima)",
                "float",
                1.0,
                0.0,
                5.0,
                0.1,
                3,
            ),
            SPATIAL_MODE_PARAMETER,
            ParameterSpec(
                "connectivity",
                "Marker connectivity",
                "choice",
                "Full connectivity",
                0,
                0,
                1,
                choices=("Face connected", "Full connectivity"),
            ),
        ),
        h_maxima_markers,
        subcategory=OBJECT_SEPARATION_GROUP,
    ),
    OperationSpec(
        "marker_controlled_watershed",
        "Marker-Controlled Watershed",
        SEGMENTATION_CATEGORY,
        "array",
        "labels",
        (
            ParameterSpec(
                "image_mode",
                "Image meaning",
                "choice",
                "Distance map (invert)",
                0,
                0,
                1,
                choices=("Distance map (invert)", "Elevation image"),
            ),
            ParameterSpec(
                "compactness",
                "Compactness",
                "float",
                0.0,
                0.0,
                100.0,
                0.1,
                3,
            ),
            ParameterSpec(
                "watershed_line",
                "Watershed line",
                "bool",
                False,
                0,
                1,
                1,
            ),
            SPATIAL_MODE_PARAMETER,
        ),
        marker_controlled_watershed,
        max_inputs=3,
        inputs=(
            InputSpec("image", "array", "Image / distance"),
            InputSpec("markers", "labels", "Markers"),
            InputSpec("mask", "array", "Mask"),
        ),
        subcategory=OBJECT_SEPARATION_GROUP,
    ),
    OperationSpec(
        "cellprofiler_propagation",
        "Grow Regions from Seeds — CellProfiler Propagation",
        SEGMENTATION_CATEGORY,
        "array",
        "labels",
        (
            ParameterSpec(
                "regularization",
                "Distance regularization",
                "float",
                0.05,
                0.0,
                1000000.0,
                0.01,
                5,
                slider_minimum=0.0,
                slider_maximum=1.0,
                tooltip=(
                    "Balances travel distance against local intensity differences. "
                    "Larger values make growth more dependent on distance. "
                    "The guidance image is not normalized: its intensity scale "
                    "affects this balance. Zero uses intensity differences alone."
                ),
            ),
        ),
        cellprofiler_propagation,
        max_inputs=3,
        inputs=(
            InputSpec("image", "array", "Guidance image"),
            InputSpec("seeds", "labels", "Seed labels"),
            InputSpec("mask", "mask", "Foreground mask"),
        ),
        execution_policy="manual",
        subcategory=OBJECT_SEPARATION_GROUP,
        stack_processing_note=(
            "CPU, one 2D YX image only. Select a plane and channel explicitly "
            "before connecting a stack. Uses the CellProfiler Centrosome kernel "
            "with unchanged intensities and pixel distances. Seed labels outside "
            "the mask remain in the output but do not grow. Cancellation is "
            "checked before and after the native calculation."
        ),
    ),
    OperationSpec(
        "cellprofiler_smooth",
        "Smooth — CellProfiler Gaussian",
        "Filtering",
        "array",
        "image",
        (
            ParameterSpec(
                "artifact_diameter",
                "Artifact diameter (pixels)",
                "float",
                2.0,
                0.0,
                100.0,
                0.1,
                4,
            ),
        ),
        cellprofiler_smooth,
        stack_processing_note=(
            "One 2D YX float32 image in 0–1. CellProfiler 4.2.6 Gaussian: "
            "sigma = diameter / 2.35, normalized constant borders; float32 output. "
            "Convert and scale original intensities explicitly before this node."
        ),
    ),
    OperationSpec(
        "cellprofiler_threshold",
        "Threshold — CellProfiler Minimum Cross-Entropy",
        SEGMENTATION_CATEGORY,
        "array",
        "mask",
        (
            ParameterSpec(
                "smoothing_scale",
                "Threshold smoothing scale",
                "float",
                0.0,
                0.0,
                100.0,
                0.1,
                4,
            ),
        ),
        cellprofiler_threshold,
        subcategory=GLOBAL_THRESHOLDS_GROUP,
        stack_processing_note=(
            "One 2D YX float32 image in 0–1. Global Li threshold is computed "
            "before smoothing and applied with >= after normalized Gaussian "
            "smoothing (sigma = scale / 1.3488). Correction 1, bounds 0–1, no log."
        ),
    ),
    OperationSpec(
        "cellprofiler_primary_objects",
        "Segment Nuclei — CellProfiler Shape",
        SEGMENTATION_CATEGORY,
        "array",
        "labels",
        (
            ParameterSpec(
                "min_diameter", "Minimum diameter (pixels)", "int", 15, 1, 1000, 1
            ),
            ParameterSpec(
                "max_diameter", "Maximum diameter (pixels)", "int", 50, 1, 10000, 1
            ),
            ParameterSpec(
                "threshold_smoothing",
                "Threshold smoothing scale",
                "float",
                1.3488,
                0.0,
                100.0,
                0.1,
                4,
            ),
        ),
        cellprofiler_primary_objects,
        outputs=(
            OutputSpec("retained", "labels", "Retained nuclei"),
            OutputSpec("unedited", "labels", "Before filtering"),
        ),
        execution_policy="manual",
        subcategory=OBJECT_SEPARATION_GROUP,
        stack_processing_note=(
            "CellProfiler 4.2.6 shape/shape profile on one 2D YX float32 image "
            "in 0–1: global Li, automatic maxima suppression, reduced-resolution "
            "maxima, hole filling, size and image-border exclusion. Local fixed "
            "random seed 0. Keep both outputs for faithful cell propagation."
        ),
    ),
    OperationSpec(
        "cellprofiler_propagation_seeds",
        "Prepare Seeds — CellProfiler Propagation",
        SEGMENTATION_CATEGORY,
        "labels",
        "labels",
        (),
        cellprofiler_propagation_seeds,
        max_inputs=2,
        inputs=(
            InputSpec("unedited", "labels", "Before filtering"),
            InputSpec("retained", "labels", "Retained nuclei"),
        ),
        subcategory=OBJECT_SEPARATION_GROUP,
        stack_processing_note=(
            "One aligned 2D YX grid. Retains unedited nuclei touching the image "
            "border as competing seeds. Removes excluded interior nuclei. "
            "Use the paired outputs of Segment Nuclei — CellProfiler Shape."
        ),
    ),
    OperationSpec(
        "cellprofiler_finish_cells",
        "Finish Cell Regions — CellProfiler",
        LABEL_OPERATIONS_CATEGORY,
        "labels",
        "labels",
        (ParameterSpec("fill_holes", "Fill labelled holes", "bool", True, 0, 1, 1),),
        cellprofiler_finish_cells,
        max_inputs=2,
        inputs=(
            InputSpec("grown", "labels", "Grown regions"),
            InputSpec("retained", "labels", "Retained nuclei"),
        ),
        stack_processing_note=(
            "One aligned 2D YX grid. Fills labelled holes with Centrosome, then "
            "maps regions to their retained nucleus IDs. Regions grown solely "
            "from excluded border nuclei are removed; other border cells remain."
        ),
    ),
    OperationSpec(
        "cellprofiler_cytoplasm",
        "Extract Cytoplasm — CellProfiler",
        LABEL_OPERATIONS_CATEGORY,
        "labels",
        "labels",
        (
            ParameterSpec(
                "shrink_nuclei",
                "Shrink nuclei before subtraction",
                "bool",
                True,
                0,
                1,
                1,
            ),
        ),
        cellprofiler_cytoplasm,
        max_inputs=2,
        inputs=(
            InputSpec("cells", "labels", "Cell labels"),
            InputSpec("nuclei", "labels", "Nucleus labels"),
        ),
        stack_processing_note=(
            "One aligned 2D YX grid. CellProfiler tertiary-object subtraction "
            "preserves cell IDs. Shrinking keeps the one-pixel Centrosome nuclear "
            "outline in cytoplasm; disabling it removes every nuclear pixel."
        ),
    ),
    OperationSpec(
        "expand_labels",
        "Expand Labels",
        SEGMENTATION_CATEGORY,
        "labels",
        "labels",
        (
            ParameterSpec(
                "distance",
                "Distance (pixels/voxels)",
                "float",
                5.0,
                0.0,
                10_000.0,
                0.1,
                2,
                slider_minimum=0.0,
                slider_maximum=100.0,
            ),
            SPATIAL_MODE_PARAMETER,
        ),
        expand_labels_image,
        subcategory=OBJECT_SEPARATION_GROUP,
    ),
    OperationSpec(
        "dilate",
        "Dilation",
        "Morphology",
        "array",
        "mask",
        (
            ParameterSpec("size", "Kernel size", "int", 10, 1, 101, 1),
            ParameterSpec("iterations", "Iterations", "int", 1, 1, 25, 1),
        ),
        dilate,
        stack_processing_note=SLICE_WISE_STACK_NOTICE,
    ),
    OperationSpec(
        "erode",
        "Erosion",
        "Morphology",
        "array",
        "mask",
        (
            ParameterSpec("size", "Kernel size", "int", 10, 1, 101, 1),
            ParameterSpec("iterations", "Iterations", "int", 1, 1, 25, 1),
        ),
        erode,
        stack_processing_note=SLICE_WISE_STACK_NOTICE,
    ),
    OperationSpec(
        "mask_to_3d_mesh",
        "Mask to 3D Mesh",
        "3D Meshes",
        "mask",
        "mesh",
        (
            ParameterSpec(
                "object_mode",
                "Objects",
                "choice",
                "Single object",
                0,
                0,
                1,
                choices=("Single object", "Connected objects"),
                tooltip=(
                    "Single object retains the entire foreground as one mesh. "
                    "Connected objects gives face-connected foreground components "
                    "separate IDs and colours, keeping each object's cavity walls."
                ),
            ),
            ParameterSpec(
                "boundary",
                "Image border",
                "choice",
                "Close at image border",
                0,
                0,
                1,
                choices=("Close at image border", "Leave open at image border"),
                tooltip=(
                    "Close assumes background just outside the image and caps "
                    "objects cut by its border. Leave open makes no assumption "
                    "outside the acquired volume. Full-resolution marching "
                    "cubes; no geometry smoothing."
                ),
            ),
        ),
        mask_to_3d_mesh,
        subcategory="Create surfaces",
        execution_policy="manual",
        stack_processing_note=(
            "One Z/Y/X volume only. Select a channel/time point upstream. "
            "CPU; full-resolution mesh."
        ),
    ),
    OperationSpec(
        "labels_to_3d_mesh",
        "Labels to 3D Mesh",
        "3D Meshes",
        "labels",
        "mesh",
        (
            ParameterSpec(
                "boundary",
                "Image border",
                "choice",
                "Close at image border",
                0,
                0,
                1,
                choices=("Close at image border", "Leave open at image border"),
                tooltip="Close caps objects at the image edge; Leave open does not.",
            ),
        ),
        labels_to_3d_mesh,
        subcategory="Create surfaces",
        execution_policy="manual",
        stack_processing_note=(
            "One Z/Y/X label volume. Each positive label retains its ID and gets "
            "a distinct colour; zero is background. No smoothing or union."
        ),
    ),
    OperationSpec(
        "color_mesh_objects",
        "Colour Mesh Objects",
        "3D Meshes",
        "mesh",
        "mesh",
        (
            ParameterSpec(
                "color_by",
                "Colour by",
                "choice",
                "Object ID",
                0,
                0,
                1,
                choices=(
                    "Object ID",
                    "mesh_volume_physical",
                    "mesh_surface_area_physical",
                    "sphericity",
                    "triangle_count",
                ),
                choice_labels=(
                    "Object ID",
                    "Volume",
                    "Surface area",
                    "Sphericity",
                    "Triangle count",
                ),
                tooltip=(
                    "Distinct object colours, or a gradient based on freshly "
                    "measured geometry. Missing measurements are shown in grey. "
                    "Only colour changes; the geometry remains unchanged."
                ),
            ),
            ParameterSpec(
                "color_map",
                "Colour map",
                "choice",
                "viridis",
                0,
                0,
                1,
                choices=("viridis", "plasma", "magma", "turbo"),
                choice_labels=("Viridis", "Plasma", "Magma", "Turbo"),
            ),
        ),
        color_mesh_objects,
        subcategory="Objects & colours",
        execution_policy="manual",
    ),
    OperationSpec(
        "combine_meshes",
        "Combine Meshes",
        "3D Meshes",
        "mesh",
        "mesh",
        (ParameterSpec("input_count", "Input meshes", "int", 2, 2, 16, 1),),
        combine_meshes,
        max_inputs=16,
        subcategory="Objects & colours",
        execution_policy="manual",
        stack_processing_note=(
            "Collect objects without welding or geometric union. Retains colours "
            "and positions; converts compatible units to the first input's frame. "
            "Overlapping objects remain separate. This is not registration."
        ),
    ),
    OperationSpec(
        "split_mesh_objects",
        "Split Mesh Objects",
        "3D Meshes",
        "mesh",
        "mesh",
        (),
        split_mesh_objects,
        subcategory="Objects & colours",
        execution_policy="manual",
        stack_processing_note=(
            "Separate edge-connected surface components within each object. "
            "Cavity walls become separate shells; use Connected objects during "
            "mask extraction to keep cavity walls with their foreground object."
        ),
    ),
    OperationSpec(
        "filter_mesh_objects",
        "Filter Mesh Objects",
        "3D Meshes",
        "mesh",
        "mesh",
        (
            ParameterSpec(
                "property_name",
                "Measure",
                "choice",
                "mesh_volume_physical",
                0,
                0,
                1,
                choices=(
                    "mesh_volume_physical",
                    "mesh_surface_area_physical",
                    "sphericity",
                    "triangle_count",
                    "mesh_id",
                ),
                choice_labels=(
                    "Volume",
                    "Surface area",
                    "Sphericity",
                    "Triangle count",
                    "Object ID",
                ),
                tooltip=(
                    "Measure each current object, then keep the chosen range. "
                    "Volume requires a closed valid surface. Missing measurements "
                    "are excluded, including in Outside range mode."
                ),
            ),
            ParameterSpec(
                "minimum", "Minimum", "float", 0.0, 0, 1e12, 0.01, decimals=6
            ),
            ParameterSpec(
                "maximum", "Maximum", "float", 1e12, 0, 1e12, 0.01, decimals=6
            ),
            ParameterSpec(
                "keep",
                "Keep objects",
                "choice",
                "In range",
                0,
                0,
                1,
                choices=("In range", "Outside range"),
                tooltip="In range includes both bounds. Outside range excludes them.",
            ),
        ),
        filter_mesh_objects,
        subcategory="Objects & colours",
        execution_policy="manual",
    ),
    OperationSpec(
        "smooth_mesh",
        "Smooth Mesh",
        "3D Meshes",
        "mesh",
        "mesh",
        (
            ParameterSpec("iterations", "Iterations", "int", 10, 1, 1000, 1),
            ParameterSpec(
                "strength",
                "Strength",
                "float",
                0.5,
                0,
                1,
                0.01,
                decimals=2,
                tooltip=(
                    "How strongly each iteration smooths the surface (0 to 1, "
                    "in steps of 0.01). 0 leaves geometry unchanged; 0.5 is the "
                    "default; higher values smooth more strongly. Iterations "
                    "repeat this effect. Shape and volume can change; strength "
                    "is not a percentage of volume reduction."
                ),
            ),
            ParameterSpec(
                "preserve_boundary",
                "Keep open boundaries fixed",
                "bool",
                True,
                0,
                1,
                1,
            ),
        ),
        smooth_mesh,
        subcategory="Refine geometry",
        execution_policy="manual",
        stack_processing_note=(
            "Taubin-style smoothing in physical coordinates. Creates new geometry; "
            "input meshes are unchanged. Shape, volume and measurements can change. "
            "No repair or topology guarantee."
        ),
    ),
    OperationSpec(
        "simplify_mesh",
        "Simplify Mesh",
        "3D Meshes",
        "mesh",
        "mesh",
        (
            ParameterSpec(
                "target_percent",
                "Triangles to keep (%)",
                "float",
                50.0,
                0.01,
                100,
                0.1,
                decimals=2,
                tooltip=(
                    "Approximate target per surface component; "
                    "actual counts may differ. Lower percentages remove more "
                    "triangles. A safe minimum depends on the mesh, not just the "
                    "slider range. If the simplified result is invalid, increase "
                    "this value and recalculate; VIPP does not delete invalid "
                    "faces or repair the mesh automatically."
                ),
            ),
            ParameterSpec(
                "aggressiveness",
                "Aggressiveness",
                "float",
                7.0,
                0,
                10,
                0.1,
                decimals=1,
                tooltip=(
                    "Higher values favour faster reduction over geometric fidelity."
                ),
            ),
            ParameterSpec(
                "preserve_boundary",
                "Keep open boundaries fixed",
                "bool",
                True,
                0,
                1,
                1,
            ),
        ),
        simplify_mesh,
        subcategory="Refine geometry",
        execution_policy="manual",
        stack_processing_note=(
            "Approximate quadric-error triangle reduction, independently per object "
            "and component. Input geometry is unchanged. Inspect the result before "
            "measuring: shape and volume can change."
        ),
    ),
    OperationSpec(
        "convex_hull",
        "Convex Hull",
        "Morphology",
        "mask",
        "mask",
        (
            replace(
                SPATIAL_MODE_PARAMETER,
                tooltip=(
                    "One hull around all foreground in each plane or volume; "
                    "separate objects can be joined. Auto uses declared axes. "
                    "2D YX treats each slice independently; 3D ZYX fills a "
                    "volume hull. Time points and channels stay separate. "
                    "Requires a Boolean mask (for example, a threshold output)."
                ),
            ),
        ),
        convex_hull,
    ),
    OperationSpec(
        "opening",
        "Opening",
        "Morphology",
        "array",
        "mask",
        (ParameterSpec("size", "Kernel size", "int", 2, 1, 101, 1),),
        opening,
        stack_processing_note=SLICE_WISE_STACK_NOTICE,
    ),
    OperationSpec(
        "closing",
        "Closing",
        "Morphology",
        "array",
        "mask",
        (ParameterSpec("size", "Kernel size", "int", 2, 1, 101, 1),),
        closing,
        stack_processing_note=SLICE_WISE_STACK_NOTICE,
    ),
    OperationSpec(
        "top_hat",
        "Top Hat",
        "Morphology",
        "array",
        "mask",
        (ParameterSpec("size", "Kernel size", "int", 2, 1, 101, 1),),
        top_hat,
        stack_processing_note=SLICE_WISE_STACK_NOTICE,
    ),
    OperationSpec(
        "black_hat",
        "Black Hat",
        "Morphology",
        "array",
        "mask",
        (ParameterSpec("size", "Kernel size", "int", 2, 1, 101, 1),),
        black_hat,
        stack_processing_note=SLICE_WISE_STACK_NOTICE,
    ),
    OperationSpec(
        "morphological_gradient",
        "Morphological Gradient",
        "Morphology",
        "array",
        "mask",
        (ParameterSpec("size", "Kernel size", "int", 2, 1, 101, 1),),
        morphological_gradient,
        stack_processing_note=SLICE_WISE_STACK_NOTICE,
    ),
    OperationSpec(
        "remove_binary_outliers",
        "Remove Outliers (Binary)",
        "Morphology",
        "mask",
        "mask",
        (
            ParameterSpec(
                "radius",
                "Neighborhood radius (pixels)",
                "float",
                2.0,
                0.5,
                25.0,
                0.1,
                1,
                tooltip=(
                    "ImageJ-compatible circular YX neighbourhood radius. "
                    "Large radii take longer and can remove thin or real "
                    "structures, so review the result against the input."
                ),
            ),
            ParameterSpec(
                "which_outliers",
                "Which outliers",
                "choice",
                "Foreground (remove)",
                0,
                0,
                1,
                choices=("Foreground (remove)", "Background (fill)"),
                tooltip=(
                    "Foreground applies Fiji's Bright-outlier direction to "
                    "logical foreground; Background applies Dark to logical "
                    "background. Fiji's threshold is omitted because below "
                    "full binary contrast it has no graded effect."
                ),
            ),
        ),
        remove_binary_outliers,
        stack_processing_note=SLICE_WISE_STACK_NOTICE,
    ),
    OperationSpec(
        "fill_holes",
        "Fill Holes",
        "Morphology",
        "mask",
        "mask",
        (
            ParameterSpec(
                "max_hole_size",
                "Maximum hole size (0 = fill all)",
                "int",
                0,
                0,
                1_000_000_000,
                1,
                tooltip=(
                    "0 fills every enclosed hole. A positive value fills only "
                    "holes at or below that area in pixels (2D) or volume in "
                    "voxels (3D)."
                ),
            ),
            FILL_HOLES_SPATIAL_MODE_PARAMETER,
            ParameterSpec(
                "connectivity",
                "Hole connectivity",
                "choice",
                "Face connected",
                0,
                0,
                1,
                choices=("Face connected", "Full connectivity"),
                tooltip=(
                    "Controls which background neighbours form a path to the "
                    "image boundary. Face connected uses only side-sharing "
                    "neighbours (4 in 2D; 6 in 3D). Full connectivity also "
                    "includes diagonal edge/corner neighbours (8 in 2D; 26 in "
                    "3D), so a diagonal opening can keep a cavity unfilled."
                ),
            ),
        ),
        fill_holes,
    ),
    OperationSpec(
        "remove_small_objects",
        "Remove Small Objects",
        "Morphology",
        "mask_or_labels",
        "mask",
        (
            ParameterSpec(
                "min_size",
                "Minimum object size (pixels/voxels)",
                "int",
                10,
                0,
                1_000_000_000,
                1,
            ),
            SPATIAL_MODE_PARAMETER,
            ParameterSpec(
                "connectivity",
                "Mask connectivity",
                "choice",
                "Face connected",
                0,
                0,
                1,
                choices=("Face connected", "Full connectivity"),
            ),
        ),
        remove_small_objects,
        preserves_input_type=True,
    ),
    OperationSpec(
        "skeletonize",
        "Skeletonize",
        "Morphology",
        "mask",
        "mask",
        (
            SPATIAL_MODE_PARAMETER,
            ParameterSpec(
                "method",
                "Method",
                "choice",
                "Auto",
                0,
                0,
                1,
                choices=("Auto", "Lee", "Zhang 2D"),
            ),
        ),
        skeletonize_mask,
        subcategory=SKELETON_NETWORK_GROUP,
    ),
    OperationSpec(
        "skeletonize_labels",
        "Skeletonize Labels",
        "Morphology",
        "labels",
        "labels",
        (
            SPATIAL_MODE_PARAMETER,
            ParameterSpec(
                "method", "Method", "choice", "Auto", 0, 0, 1,
                choices=("Auto", "Lee", "Zhang 2D"),
                tooltip=(
                    "Thin each original label independently; Auto uses Lee "
                    "in 3D and Zhang in 2D."
                ),
            ),
        ),
        skeletonize_labels,
        subcategory=SKELETON_NETWORK_GROUP,
        stack_processing_note=(
            "Skeletonizes each label independently within each spatial block, "
            "preserving original IDs and calibration. Connect original labels "
            "as well as this skeleton to Analyze Skeleton per Label to retain "
            "objects whose skeleton becomes empty."
        ),
    ),
    OperationSpec(
        "label_connected_components",
        "Label Connected Components",
        LABEL_OPERATIONS_CATEGORY,
        "mask",
        "labels",
        (
            SPATIAL_MODE_PARAMETER,
            ParameterSpec(
                "connectivity",
                "Connectivity",
                "choice",
                "Full connectivity",
                0,
                0,
                1,
                choices=("Face connected", "Full connectivity"),
            ),
        ),
        label_connected_components,
    ),
    OperationSpec(
        "clear_border_objects",
        "Clear Border Objects",
        LABEL_OPERATIONS_CATEGORY,
        "mask_or_labels",
        "mask",
        (
            ParameterSpec(
                "border_buffer",
                "Border buffer (pixels/voxels)",
                "int",
                0,
                0,
                10_000,
                1,
            ),
            ParameterSpec(
                "boundary_mode",
                "Boundaries",
                "choice",
                "All spatial borders",
                0,
                0,
                1,
                choices=(
                    "All spatial borders",
                    "Lateral borders only (YX)",
                ),
                visibility=PARAMETER_VISIBILITY_SPATIAL_MODE_RELEVANT,
                tooltip=(
                    "Lateral-only and all-spatial borders differ for volumetric "
                    "or leading-axis data. Unresolved axes keep both choices "
                    "available."
                ),
            ),
        ),
        clear_border_objects,
        preserves_input_type=True,
    ),
    OperationSpec(
        "find_label_boundaries",
        "Find Label Boundaries",
        LABEL_OPERATIONS_CATEGORY,
        "mask_or_labels",
        "mask",
        (
            ParameterSpec(
                "boundary_placement",
                "Boundary placement",
                "choice",
                "Inside objects",
                0,
                0,
                1,
                choices=("Inside objects", "Outside objects", "Both sides"),
                tooltip=(
                    "Inside marks object-side boundary pixels/voxels. Outside "
                    "marks surrounding background and also the interfaces "
                    "between touching labels. Both sides marks both sides of "
                    "each label transition. Zero is background; no boundary "
                    "is invented beyond the image edge."
                ),
            ),
            SPATIAL_MODE_PARAMETER,
            ParameterSpec(
                "connectivity",
                "Connectivity",
                "choice",
                "Face connected",
                0,
                0,
                1,
                choices=("Face connected", "Full connectivity"),
                tooltip=(
                    "Face connected compares edge-sharing pixels in 2D or "
                    "face-sharing voxels in 3D. Full connectivity also compares "
                    "diagonal neighbours."
                ),
            ),
        ),
        find_label_boundaries,
        stack_processing_note=(
            "Outlines existing labels or a binary mask; does not detect edges "
            "in raw intensity images. Outputs a separate boundary mask on the "
            "original grid. Keep the original labels for object measurements."
        ),
    ),
    OperationSpec(
        "filter_labels_by_volume",
        "Filter Labels By Volume",
        LABEL_OPERATIONS_CATEGORY,
        "labels",
        "labels",
        (
            ParameterSpec(
                "min_volume",
                "Minimum volume (pixels/voxels)",
                "int",
                10,
                0,
                1_000_000_000,
                1,
            ),
            ParameterSpec(
                "max_volume",
                "Maximum volume (0 = none)",
                "int",
                0,
                0,
                1_000_000_000,
                1,
            ),
            SPATIAL_MODE_PARAMETER,
        ),
        filter_labels_by_volume,
    ),
    OperationSpec(
        "filter_labels_by_property",
        "Filter Labels By Property",
        LABEL_OPERATIONS_CATEGORY,
        "labels",
        "labels",
        (
            ParameterSpec(
                "property_column",
                "Property column (auto or name)",
                "text",
                "auto",
                0,
                0,
                1,
            ),
            ParameterSpec(
                "min_value",
                "Minimum value",
                "float",
                0.0,
                -1_000_000_000.0,
                1_000_000_000.0,
                1.0,
                3,
                slider_minimum=-1_000.0,
                slider_maximum=1_000.0,
            ),
            ParameterSpec(
                "max_value",
                "Maximum value (0 = none)",
                "float",
                0.0,
                -1_000_000_000.0,
                1_000_000_000.0,
                1.0,
                3,
                slider_minimum=-1_000.0,
                slider_maximum=1_000.0,
            ),
            ParameterSpec(
                "keep_mode",
                "Action",
                "choice",
                "Keep inside range",
                0,
                0,
                1,
                choices=("Keep inside range", "Remove inside range"),
            ),
            ParameterSpec(
                "unmatched_labels",
                "Labels without table row",
                "choice",
                "Remove unmatched labels",
                0,
                0,
                1,
                choices=("Remove unmatched labels", "Keep unmatched labels"),
            ),
            SPATIAL_MODE_PARAMETER,
        ),
        filter_labels_by_property,
        max_inputs=2,
        inputs=(
            InputSpec("labels", "labels", "Labels"),
            InputSpec("table", "table", "Measurements table"),
        ),
    ),
    OperationSpec(
        "relabel_sequential",
        "Relabel Sequential",
        LABEL_OPERATIONS_CATEGORY,
        "labels",
        "labels",
        (SPATIAL_MODE_PARAMETER,),
        relabel_sequential,
    ),
    OperationSpec(
        "intensity_histogram",
        "Intensity Histogram",
        MEASUREMENTS_CATEGORY,
        "array",
        "table",
        (
            ParameterSpec(
                "bin_count",
                "Number of bins",
                "int",
                256,
                2,
                65_536,
                1,
                slider_minimum=2,
                slider_maximum=4_096,
                tooltip=(
                    "Number of intervals spanning the effective intensity range. "
                    "Every eligible value from the complete input is counted; "
                    "the calculation is not sampled from the current viewer slice."
                ),
            ),
            ParameterSpec(
                "range_mode",
                "Histogram range",
                "choice",
                "Data range",
                0,
                0,
                1,
                choices=("Data range", "Custom range"),
                tooltip=(
                    "Data range uses the minimum and maximum eligible input "
                    "values. Custom range counts values below and above its "
                    "bounds as underflow and overflow."
                ),
            ),
            ParameterSpec(
                "custom_min",
                "Custom minimum",
                "float",
                0.0,
                -1.0e300,
                1.0e300,
                1.0,
                6,
                visibility=PARAMETER_VISIBILITY_PARAMETER_IN,
                visibility_parameter="range_mode",
                visibility_values=("Custom range",),
                tooltip=(
                    "Inclusive lower edge of a custom histogram range. It must "
                    "be greater than zero for logarithmic bins."
                ),
            ),
            ParameterSpec(
                "custom_max",
                "Custom maximum",
                "float",
                1.0,
                -1.0e300,
                1.0e300,
                1.0,
                6,
                visibility=PARAMETER_VISIBILITY_PARAMETER_IN,
                visibility_parameter="range_mode",
                visibility_values=("Custom range",),
                tooltip="Inclusive upper edge of a custom histogram range.",
            ),
            ParameterSpec(
                "bin_spacing",
                "Bin spacing",
                "choice",
                "Linear",
                0,
                0,
                1,
                choices=("Linear", "Logarithmic"),
                tooltip=(
                    "Linear uses equal intensity widths. Logarithmic uses equal "
                    "intervals in log intensity and excludes finite values less "
                    "than or equal to zero while reporting their exact count."
                ),
            ),
        ),
        intensity_histogram,
        execution_policy="manual",
    ),
    OperationSpec(
        "measure_objects",
        "Measure Objects",
        MEASUREMENTS_CATEGORY,
        "labels",
        "table",
        (
            SPATIAL_MODE_PARAMETER,
            ParameterSpec(
                "include_shape_descriptors",
                "Shape descriptors",
                "bool",
                False,
                0,
                1,
                1,
                tooltip=MEASUREMENT_SHAPE_DESCRIPTORS_TOOLTIP,
            ),
            ParameterSpec(
                "include_axis_descriptors",
                "Axis/inertia descriptors",
                "bool",
                False,
                0,
                1,
                1,
                tooltip=MEASUREMENT_AXIS_DESCRIPTORS_TOOLTIP,
                visibility=PARAMETER_VISIBILITY_AT_LEAST_TWO_SPATIAL_DIMENSIONS,
            ),
            ParameterSpec(
                "include_2d_boundary_descriptors",
                "2D boundary descriptors",
                "bool",
                False,
                0,
                1,
                1,
                tooltip=MEASUREMENT_2D_BOUNDARY_DESCRIPTORS_TOOLTIP,
                visibility=PARAMETER_VISIBILITY_TWO_DIMENSIONAL_PROCESSING,
            ),
            ParameterSpec(
                "include_derived_shape_ratios",
                "Derived shape ratios",
                "bool",
                False,
                0,
                1,
                1,
                tooltip=MEASUREMENT_DERIVED_SHAPE_RATIOS_TOOLTIP,
                visibility=PARAMETER_VISIBILITY_AT_LEAST_TWO_SPATIAL_DIMENSIONS,
            ),
            ParameterSpec(
                "include_2d_shape_moments",
                "2D shape moments",
                "bool",
                False,
                0,
                1,
                1,
                tooltip=MEASUREMENT_2D_SHAPE_MOMENTS_TOOLTIP,
                visibility=PARAMETER_VISIBILITY_TWO_DIMENSIONAL_PROCESSING,
            ),
        ),
        measure_objects,
        execution_policy="manual",
    ),
    OperationSpec(
        "measure_objects_intensity",
        "Measure Objects + Intensity",
        MEASUREMENTS_CATEGORY,
        "labels",
        "table",
        (
            SPATIAL_MODE_PARAMETER,
            ParameterSpec(
                "include_shape_descriptors",
                "Shape descriptors",
                "bool",
                False,
                0,
                1,
                1,
                tooltip=MEASUREMENT_SHAPE_DESCRIPTORS_TOOLTIP,
            ),
            ParameterSpec(
                "include_axis_descriptors",
                "Axis/inertia descriptors",
                "bool",
                False,
                0,
                1,
                1,
                tooltip=MEASUREMENT_AXIS_DESCRIPTORS_TOOLTIP,
                visibility=PARAMETER_VISIBILITY_AT_LEAST_TWO_SPATIAL_DIMENSIONS,
            ),
            ParameterSpec(
                "include_2d_boundary_descriptors",
                "2D boundary descriptors",
                "bool",
                False,
                0,
                1,
                1,
                tooltip=MEASUREMENT_2D_BOUNDARY_DESCRIPTORS_TOOLTIP,
                visibility=PARAMETER_VISIBILITY_TWO_DIMENSIONAL_PROCESSING,
            ),
            ParameterSpec(
                "include_derived_shape_ratios",
                "Derived shape ratios",
                "bool",
                False,
                0,
                1,
                1,
                tooltip=MEASUREMENT_DERIVED_SHAPE_RATIOS_TOOLTIP,
                visibility=PARAMETER_VISIBILITY_AT_LEAST_TWO_SPATIAL_DIMENSIONS,
            ),
            ParameterSpec(
                "include_2d_shape_moments",
                "2D shape moments",
                "bool",
                False,
                0,
                1,
                1,
                tooltip=MEASUREMENT_2D_SHAPE_MOMENTS_TOOLTIP,
                visibility=PARAMETER_VISIBILITY_TWO_DIMENSIONAL_PROCESSING,
            ),
        ),
        measure_objects_with_intensity,
        max_inputs=2,
        inputs=(
            InputSpec("labels", "labels", "Labels"),
            InputSpec("intensity", "image", "Intensity image"),
        ),
        execution_policy="manual",
    ),
    OperationSpec(
        "measure_3d_mesh_morphology",
        "Measure 3D Mesh Morphology",
        MEASUREMENTS_CATEGORY,
        "mask_or_labels_or_mesh",
        "table",
        (
            VOLUMETRIC_SPATIAL_MODE_PARAMETER,
            ParameterSpec(
                "minimum_voxel_count",
                "Minimum voxel count",
                "int",
                16,
                1,
                100000,
                1,
                slider_minimum=1,
                slider_maximum=1_000,
                tooltip=(
                    "For mask/label inputs only. Existing meshes are measured "
                    "directly without voxel filtering. Objects with fewer "
                    "labeled voxels than this are not "
                    "meshed. They remain in the results table; mesh-derived "
                    "fields are NaN, and mesh_status identifies them as "
                    "skipped_too_few_voxels. This setting does not remove or "
                    "relabel objects."
                ),
            ),
            ParameterSpec(
                "include_convex_hull_metrics",
                "Convex hull metrics",
                "bool",
                True,
                0,
                1,
                1,
                tooltip=(
                    "Builds the smallest convex 3D polyhedron enclosing each "
                    "object's surface mesh. Adds convex-hull volume and surface "
                    "area, 3D solidity (mesh volume divided by hull volume), and "
                    "a mesh-to-hull surface-area ratio. Values near 1 indicate "
                    "a convex, smooth object; lower solidity or a larger area "
                    "ratio indicates concavity or surface roughness. If a hull "
                    "cannot be formed, its hull fields are NaN while the base "
                    "mesh metrics remain available."
                ),
            ),
        ),
        measure_3d_mesh_morphology,
        execution_policy="manual",
        stack_processing_note=(
            "Mask/labels: reconstruct surfaces using Z/Y/X spacing. Mesh: measure "
            "one row per object from its supplied geometry; "
            "no remeshing or voxel filtering."
        ),
    ),
    OperationSpec(
        "analyze_skeleton",
        "Analyze Skeleton",
        MEASUREMENTS_CATEGORY,
        "mask",
        "table",
        (
            SPATIAL_MODE_PARAMETER,
            ParameterSpec(
                "input_mode",
                "Input",
                "choice",
                "Already skeletonized",
                0,
                0,
                1,
                choices=("Already skeletonized", "Skeletonize first"),
            ),
        ),
        analyze_skeleton,
        subcategory=SKELETON_NETWORK_GROUP,
        execution_policy="manual",
    ),
    OperationSpec(
        "analyze_skeleton_per_label",
        "Analyze Skeleton per Label",
        MEASUREMENTS_CATEGORY,
        "labels",
        "table",
        (
            SPATIAL_MODE_PARAMETER,
            ParameterSpec(
                "method", "Thinning method", "choice", "Auto", 0, 0, 1,
                choices=("Auto", "Lee", "Zhang 2D"),
                tooltip=(
                    "Used when the optional Skeleton input is unconnected. "
                    "A connected labeled skeleton is analyzed as supplied."
                ),
            ),
        ),
        _analyze_label_skeleton_inputs,
        max_inputs=2,
        inputs=(
            InputSpec("labels", "labels", "Original labels"),
            InputSpec("skeleton", "labels", "Skeleton (optional)"),
        ),
        outputs=(
            OutputSpec("out", "table", "Objects"),
            OutputSpec("components", "table", "Skeleton components"),
        ),
        subcategory=SKELETON_NETWORK_GROUP,
        execution_policy="manual",
        stack_processing_note=(
            "One summary row per original label plus component details. "
            "Retains empty skeletons in the object table. An optional labeled "
            "skeleton must occupy the same physical grid and preserve original "
            "IDs. When Skeleton is unconnected, each label is skeletonized "
            "internally. "
            "Join morphology using image identity, axis indices and label_id."
        ),
    ),
    OperationSpec(
        "measure_skeleton_branches",
        "Measure Skeleton Branches",
        MEASUREMENTS_CATEGORY,
        "mask",
        "table",
        (
            SPATIAL_MODE_PARAMETER,
            ParameterSpec(
                "input_mode",
                "Input",
                "choice",
                "Already skeletonized",
                0,
                0,
                1,
                choices=("Already skeletonized", "Skeletonize first"),
            ),
        ),
        measure_skeleton_branches,
        subcategory=SKELETON_NETWORK_GROUP,
        execution_policy="manual",
    ),
    OperationSpec(
        "summarize_skeleton_branches",
        "Summarize Skeleton Branches",
        MEASUREMENTS_CATEGORY,
        "table",
        "table",
        (
            ParameterSpec(
                "group_by",
                "Group by columns (auto or comma-separated)",
                "text",
                "auto",
                0,
                0,
                1,
            ),
            ParameterSpec(
                "statistics",
                "Length/tortuosity statistics",
                "text",
                "mean,median,std,min,max,q25,q75",
                0,
                0,
                1,
            ),
        ),
        summarize_skeleton_branches,
        subcategory=SKELETON_NETWORK_GROUP,
    ),
    OperationSpec(
        "skeleton_graph_tables",
        "Skeleton Graph Tables",
        MEASUREMENTS_CATEGORY,
        "mask",
        "table",
        (
            SPATIAL_MODE_PARAMETER,
            ParameterSpec(
                "input_mode",
                "Input",
                "choice",
                "Already skeletonized",
                0,
                0,
                1,
                choices=("Already skeletonized", "Skeletonize first"),
            ),
        ),
        skeleton_graph_tables,
        subcategory=SKELETON_NETWORK_GROUP,
        outputs=(
            OutputSpec("nodes", "table", "Graph nodes"),
            OutputSpec("edges", "table", "Graph edges"),
        ),
        execution_policy="manual",
    ),
    OperationSpec(
        "measure_overall_skeleton_network",
        "Measure Overall Skeleton Network",
        MEASUREMENTS_CATEGORY,
        "mask",
        "table",
        (
            SPATIAL_MODE_PARAMETER,
            ParameterSpec(
                "input_mode",
                "Input",
                "choice",
                "Already skeletonized",
                0,
                0,
                1,
                choices=("Already skeletonized", "Skeletonize first"),
            ),
        ),
        measure_overall_skeleton_network,
        subcategory=SKELETON_NETWORK_GROUP,
        execution_policy="manual",
    ),
    OperationSpec(
        "skeleton_keypoints",
        "Skeleton Keypoints",
        "Morphology",
        "mask",
        "mask",
        (SPATIAL_MODE_PARAMETER,),
        skeleton_keypoints,
        subcategory=SKELETON_NETWORK_GROUP,
        outputs=(
            OutputSpec("endpoints", "mask", "Endpoints"),
            OutputSpec("junctions", "mask", "Junctions"),
            OutputSpec("isolated", "mask", "Isolated nodes"),
        ),
    ),
    OperationSpec(
        "skeleton_graph_overlay",
        "Skeleton Graph Overlay",
        "Morphology",
        "mask",
        "image",
        (
            SPATIAL_MODE_PARAMETER,
            ParameterSpec(
                "display_mode",
                "Display mode",
                "choice",
                "Colored edges + colored nodes",
                0,
                0,
                1,
                choices=(
                    "Colored edges + colored nodes",
                    "Colored edges",
                    "White edges + colored nodes",
                ),
            ),
            ParameterSpec(
                "node_size",
                "Node size",
                "int",
                1,
                1,
                5,
                1,
                visibility=PARAMETER_VISIBILITY_PARAMETER_NOT_IN,
                visibility_parameter="display_mode",
                visibility_values=("Colored edges",),
            ),
        ),
        skeleton_graph_overlay,
        subcategory=SKELETON_NETWORK_GROUP,
    ),
    OperationSpec(
        "label_skeleton_components",
        "Label Skeleton Components",
        LABEL_OPERATIONS_CATEGORY,
        "mask",
        "labels",
        (SPATIAL_MODE_PARAMETER,),
        label_skeleton_components,
        subcategory=SKELETON_NETWORK_GROUP,
    ),
    OperationSpec(
        "label_skeleton_branches",
        "Label Skeleton Branches",
        LABEL_OPERATIONS_CATEGORY,
        "mask",
        "labels",
        (SPATIAL_MODE_PARAMETER,),
        label_skeleton_branches,
        subcategory=SKELETON_NETWORK_GROUP,
    ),
    OperationSpec(
        "prune_skeleton_branches",
        "Prune Skeleton Branches",
        "Morphology",
        "mask",
        "mask",
        (
            ParameterSpec(
                "min_branch_length",
                "Minimum terminal branch length",
                "float",
                3.0,
                0.0,
                100_000.0,
                1.0,
                decimals=1,
                slider_minimum=0.0,
                slider_maximum=100.0,
            ),
            ParameterSpec(
                "length_units",
                "Length units",
                "choice",
                "Pixels/voxels",
                0,
                0,
                1,
                choices=("Pixels/voxels", "Physical units"),
            ),
            ParameterSpec(
                "iterations",
                "Pruning passes",
                "int",
                1,
                1,
                100,
                1,
            ),
            ParameterSpec(
                "remove_isolated",
                "Remove isolated skeleton voxels",
                "bool",
                True,
                0,
                1,
                1,
            ),
            SPATIAL_MODE_PARAMETER,
        ),
        prune_skeleton_branches,
        subcategory=SKELETON_NETWORK_GROUP,
    ),
    OperationSpec(
        "colocalization_metrics",
        "Colocalization Metrics",
        COLOCALIZATION_CATEGORY,
        "array",
        "table",
        (
            ParameterSpec(
                "threshold_mode",
                "Thresholds",
                "choice",
                "Manual",
                0,
                0,
                1,
                choices=("Manual", "Costes auto"),
            ),
            ParameterSpec(
                "channel_1_threshold",
                "Channel 1 threshold (native intensity)",
                "float",
                25.0,
                -1_000_000_000.0,
                1_000_000_000.0,
                1.0,
                2,
                visibility=PARAMETER_VISIBILITY_PARAMETER_IN,
                visibility_parameter="threshold_mode",
                visibility_values=("Manual",),
            ),
            ParameterSpec(
                "channel_2_threshold",
                "Channel 2 threshold (native intensity)",
                "float",
                25.0,
                -1_000_000_000.0,
                1_000_000_000.0,
                1.0,
                2,
                visibility=PARAMETER_VISIBILITY_PARAMETER_IN,
                visibility_parameter="threshold_mode",
                visibility_values=("Manual",),
            ),
        ),
        colocalization_metrics,
        max_inputs=2,
        inputs=(
            InputSpec("channel_1", "array", "Channel 1 image"),
            InputSpec("channel_2", "array", "Channel 2 image"),
        ),
        execution_policy="manual",
    ),
    OperationSpec(
        "masked_colocalization_metrics",
        "Masked Colocalization Metrics",
        COLOCALIZATION_CATEGORY,
        "array",
        "table",
        (
            ParameterSpec(
                "threshold_mode",
                "Thresholds",
                "choice",
                "Manual",
                0,
                0,
                1,
                choices=("Manual", "Costes auto"),
            ),
            ParameterSpec(
                "channel_1_threshold",
                "Channel 1 threshold (native intensity)",
                "float",
                25.0,
                -1_000_000_000.0,
                1_000_000_000.0,
                1.0,
                2,
                visibility=PARAMETER_VISIBILITY_PARAMETER_IN,
                visibility_parameter="threshold_mode",
                visibility_values=("Manual",),
            ),
            ParameterSpec(
                "channel_2_threshold",
                "Channel 2 threshold (native intensity)",
                "float",
                25.0,
                -1_000_000_000.0,
                1_000_000_000.0,
                1.0,
                2,
                visibility=PARAMETER_VISIBILITY_PARAMETER_IN,
                visibility_parameter="threshold_mode",
                visibility_values=("Manual",),
            ),
        ),
        colocalization_metrics,
        max_inputs=3,
        inputs=(
            InputSpec("channel_1", "array", "Channel 1 image"),
            InputSpec("channel_2", "array", "Channel 2 image"),
            InputSpec("roi_mask", "mask_or_labels", "ROI mask"),
        ),
        execution_policy="manual",
    ),
    OperationSpec(
        "colocalization_scatter_plot",
        "Colocalization Scatter Plot",
        COLOCALIZATION_CATEGORY,
        "array",
        "image",
        COLOCALIZATION_SCATTER_PARAMETERS,
        colocalization_scatter_plot,
        max_inputs=2,
        inputs=(
            InputSpec("channel_1", "array", "Channel 1 image"),
            InputSpec("channel_2", "array", "Channel 2 image"),
        ),
        execution_policy="manual",
    ),
    OperationSpec(
        "masked_colocalization_scatter_plot",
        "Masked Colocalization Scatter Plot",
        COLOCALIZATION_CATEGORY,
        "array",
        "image",
        COLOCALIZATION_SCATTER_PARAMETERS,
        colocalization_scatter_plot,
        max_inputs=3,
        inputs=(
            InputSpec("channel_1", "array", "Channel 1 image"),
            InputSpec("channel_2", "array", "Channel 2 image"),
            InputSpec("roi_mask", "mask_or_labels", "ROI mask"),
        ),
        execution_policy="manual",
    ),
    OperationSpec(
        "colocalization_mask",
        "Colocalization Mask",
        COLOCALIZATION_CATEGORY,
        "array",
        "mask",
        (
            ParameterSpec(
                "threshold_mode",
                "Thresholds",
                "choice",
                "Manual",
                0,
                0,
                1,
                choices=("Manual", "Costes auto"),
                tooltip=(
                    "Keep voxels at or above both channel thresholds. Manual "
                    "uses native intensity values; Costes auto calculates one "
                    "threshold pair over the complete input images."
                ),
            ),
            ParameterSpec(
                "channel_1_threshold",
                "Channel 1 threshold (native intensity)",
                "float",
                25.0,
                -1_000_000_000.0,
                1_000_000_000.0,
                1.0,
                2,
                visibility=PARAMETER_VISIBILITY_PARAMETER_IN,
                visibility_parameter="threshold_mode",
                visibility_values=("Manual",),
                tooltip=(
                    "Channel 1 must be at or above this value, and channel 2 "
                    "must also meet its threshold. Values are not rescaled."
                ),
            ),
            ParameterSpec(
                "channel_2_threshold",
                "Channel 2 threshold (native intensity)",
                "float",
                25.0,
                -1_000_000_000.0,
                1_000_000_000.0,
                1.0,
                2,
                visibility=PARAMETER_VISIBILITY_PARAMETER_IN,
                visibility_parameter="threshold_mode",
                visibility_values=("Manual",),
                tooltip=(
                    "Channel 2 must be at or above this value, and channel 1 "
                    "must also meet its threshold. Values are not rescaled."
                ),
            ),
        ),
        colocalization_mask,
        max_inputs=2,
        inputs=(
            InputSpec("channel_1", "array", "Channel 1 image"),
            InputSpec("channel_2", "array", "Channel 2 image"),
        ),
    ),
    OperationSpec(
        "colocalized_voxels",
        "Colocalized Voxels",
        COLOCALIZATION_CATEGORY,
        "array",
        "image",
        (
            ParameterSpec(
                "threshold_mode",
                "Thresholds",
                "choice",
                "Manual",
                0,
                0,
                1,
                choices=("Manual", "Costes auto"),
            ),
            ParameterSpec(
                "channel_1_threshold",
                "Channel 1 threshold (native intensity)",
                "float",
                25.0,
                -1_000_000_000.0,
                1_000_000_000.0,
                1.0,
                2,
                visibility=PARAMETER_VISIBILITY_PARAMETER_IN,
                visibility_parameter="threshold_mode",
                visibility_values=("Manual",),
            ),
            ParameterSpec(
                "channel_2_threshold",
                "Channel 2 threshold (native intensity)",
                "float",
                25.0,
                -1_000_000_000.0,
                1_000_000_000.0,
                1.0,
                2,
                visibility=PARAMETER_VISIBILITY_PARAMETER_IN,
                visibility_parameter="threshold_mode",
                visibility_values=("Manual",),
            ),
            ParameterSpec(
                "display_mode",
                "Display mode",
                "choice",
                "White overlay on channels",
                0,
                0,
                1,
                choices=(
                    "White overlay on channels",
                    "White on black",
                    "Channel colors only",
                ),
            ),
            ParameterSpec(
                "channel_1_color",
                "Channel 1 colour",
                "choice",
                "Red",
                0,
                0,
                1,
                choices=("Red", "Green", "Blue", "Magenta", "Cyan", "Yellow"),
                visibility=PARAMETER_VISIBILITY_PARAMETER_NOT_IN,
                visibility_parameter="display_mode",
                visibility_values=("White on black",),
            ),
            ParameterSpec(
                "channel_2_color",
                "Channel 2 colour",
                "choice",
                "Green",
                0,
                0,
                1,
                choices=("Red", "Green", "Blue", "Magenta", "Cyan", "Yellow"),
                visibility=PARAMETER_VISIBILITY_PARAMETER_NOT_IN,
                visibility_parameter="display_mode",
                visibility_values=("White on black",),
            ),
        ),
        colocalized_voxels,
        max_inputs=2,
        inputs=(
            InputSpec("channel_1", "array", "Channel 1 image"),
            InputSpec("channel_2", "array", "Channel 2 image"),
        ),
    ),
    OperationSpec(
        "masked_colocalized_voxels",
        "Masked Colocalized Voxels",
        COLOCALIZATION_CATEGORY,
        "array",
        "image",
        (
            ParameterSpec(
                "threshold_mode",
                "Thresholds",
                "choice",
                "Manual",
                0,
                0,
                1,
                choices=("Manual", "Costes auto"),
            ),
            ParameterSpec(
                "channel_1_threshold",
                "Channel 1 threshold (native intensity)",
                "float",
                25.0,
                -1_000_000_000.0,
                1_000_000_000.0,
                1.0,
                2,
                visibility=PARAMETER_VISIBILITY_PARAMETER_IN,
                visibility_parameter="threshold_mode",
                visibility_values=("Manual",),
            ),
            ParameterSpec(
                "channel_2_threshold",
                "Channel 2 threshold (native intensity)",
                "float",
                25.0,
                -1_000_000_000.0,
                1_000_000_000.0,
                1.0,
                2,
                visibility=PARAMETER_VISIBILITY_PARAMETER_IN,
                visibility_parameter="threshold_mode",
                visibility_values=("Manual",),
            ),
            ParameterSpec(
                "display_mode",
                "Display mode",
                "choice",
                "White overlay on channels",
                0,
                0,
                1,
                choices=(
                    "White overlay on channels",
                    "White on black",
                    "Channel colors only",
                ),
            ),
            ParameterSpec(
                "channel_1_color",
                "Channel 1 colour",
                "choice",
                "Red",
                0,
                0,
                1,
                choices=("Red", "Green", "Blue", "Magenta", "Cyan", "Yellow"),
                visibility=PARAMETER_VISIBILITY_PARAMETER_NOT_IN,
                visibility_parameter="display_mode",
                visibility_values=("White on black",),
            ),
            ParameterSpec(
                "channel_2_color",
                "Channel 2 colour",
                "choice",
                "Green",
                0,
                0,
                1,
                choices=("Red", "Green", "Blue", "Magenta", "Cyan", "Yellow"),
                visibility=PARAMETER_VISIBILITY_PARAMETER_NOT_IN,
                visibility_parameter="display_mode",
                visibility_values=("White on black",),
            ),
        ),
        colocalized_voxels,
        max_inputs=3,
        inputs=(
            InputSpec("channel_1", "array", "Channel 1 image"),
            InputSpec("channel_2", "array", "Channel 2 image"),
            InputSpec("roi_mask", "mask_or_labels", "ROI mask"),
        ),
    ),
    OperationSpec(
        "racc_index",
        "RACC Index",
        COLOCALIZATION_CATEGORY,
        "array",
        "image",
        (
            ParameterSpec(
                "threshold_mode",
                "Thresholds",
                "choice",
                "Manual",
                0,
                0,
                1,
                choices=("Manual", "Costes auto"),
            ),
            ParameterSpec(
                "channel_1_threshold",
                "Channel 1 threshold (native intensity)",
                "float",
                25.0,
                -1_000_000_000.0,
                1_000_000_000.0,
                1.0,
                2,
                visibility=PARAMETER_VISIBILITY_PARAMETER_IN,
                visibility_parameter="threshold_mode",
                visibility_values=("Manual",),
            ),
            ParameterSpec(
                "channel_2_threshold",
                "Channel 2 threshold (native intensity)",
                "float",
                25.0,
                -1_000_000_000.0,
                1_000_000_000.0,
                1.0,
                2,
                visibility=PARAMETER_VISIBILITY_PARAMETER_IN,
                visibility_parameter="threshold_mode",
                visibility_values=("Manual",),
            ),
            ParameterSpec(
                "theta_degrees",
                "Theta (degrees)",
                "float",
                45.0,
                0.0,
                89.0,
                1.0,
                2,
            ),
            ParameterSpec(
                "include_percentile",
                "Included percentile",
                "float",
                99.0,
                1.0,
                100.0,
                0.5,
                2,
            ),
            ParameterSpec(
                "output_dtype",
                "Output dtype",
                "choice",
                "float32",
                0,
                0,
                1,
                choices=("float32", "uint8"),
            ),
        ),
        racc_index,
        max_inputs=2,
        inputs=(
            InputSpec("channel_1", "array", "Channel 1 image"),
            InputSpec("channel_2", "array", "Channel 2 image"),
        ),
        execution_policy="manual",
    ),
    OperationSpec(
        "masked_racc_index",
        "Masked RACC Index",
        COLOCALIZATION_CATEGORY,
        "array",
        "image",
        (
            ParameterSpec(
                "threshold_mode",
                "Thresholds",
                "choice",
                "Manual",
                0,
                0,
                1,
                choices=("Manual", "Costes auto"),
            ),
            ParameterSpec(
                "channel_1_threshold",
                "Channel 1 threshold (native intensity)",
                "float",
                25.0,
                -1_000_000_000.0,
                1_000_000_000.0,
                1.0,
                2,
                visibility=PARAMETER_VISIBILITY_PARAMETER_IN,
                visibility_parameter="threshold_mode",
                visibility_values=("Manual",),
            ),
            ParameterSpec(
                "channel_2_threshold",
                "Channel 2 threshold (native intensity)",
                "float",
                25.0,
                -1_000_000_000.0,
                1_000_000_000.0,
                1.0,
                2,
                visibility=PARAMETER_VISIBILITY_PARAMETER_IN,
                visibility_parameter="threshold_mode",
                visibility_values=("Manual",),
            ),
            ParameterSpec(
                "theta_degrees",
                "Theta (degrees)",
                "float",
                45.0,
                0.0,
                89.0,
                1.0,
                2,
            ),
            ParameterSpec(
                "include_percentile",
                "Included percentile",
                "float",
                99.0,
                1.0,
                100.0,
                0.5,
                2,
            ),
            ParameterSpec(
                "output_dtype",
                "Output dtype",
                "choice",
                "float32",
                0,
                0,
                1,
                choices=("float32", "uint8"),
            ),
        ),
        racc_index,
        max_inputs=3,
        inputs=(
            InputSpec("channel_1", "array", "Channel 1 image"),
            InputSpec("channel_2", "array", "Channel 2 image"),
            InputSpec("roi_mask", "mask_or_labels", "ROI mask"),
        ),
        execution_policy="manual",
    ),
    OperationSpec(
        "object_colocalization_metrics",
        "Object Colocalization Metrics",
        COLOCALIZATION_CATEGORY,
        "array",
        "table",
        (
            SPATIAL_MODE_PARAMETER,
            ParameterSpec(
                "threshold_mode",
                "Thresholds",
                "choice",
                "Manual",
                0,
                0,
                1,
                choices=("Manual", "Costes auto"),
            ),
            ParameterSpec(
                "channel_1_threshold",
                "Channel 1 threshold (native intensity)",
                "float",
                25.0,
                -1_000_000_000.0,
                1_000_000_000.0,
                1.0,
                2,
                visibility=PARAMETER_VISIBILITY_PARAMETER_IN,
                visibility_parameter="threshold_mode",
                visibility_values=("Manual",),
            ),
            ParameterSpec(
                "channel_2_threshold",
                "Channel 2 threshold (native intensity)",
                "float",
                25.0,
                -1_000_000_000.0,
                1_000_000_000.0,
                1.0,
                2,
                visibility=PARAMETER_VISIBILITY_PARAMETER_IN,
                visibility_parameter="threshold_mode",
                visibility_values=("Manual",),
            ),
        ),
        object_colocalization_metrics,
        max_inputs=3,
        inputs=(
            InputSpec("labels", "mask_or_labels", "Object labels"),
            InputSpec("channel_1", "array", "Channel 1 image"),
            InputSpec("channel_2", "array", "Channel 2 image"),
        ),
        execution_policy="manual",
    ),
    OperationSpec(
        "label_overlap_association",
        "Label Overlap Association",
        COLOCALIZATION_CATEGORY,
        "mask_or_labels",
        "table",
        (SPATIAL_MODE_PARAMETER,),
        label_overlap_association,
        max_inputs=2,
        inputs=(
            InputSpec("reference", "mask_or_labels", "Reference labels"),
            InputSpec("target", "mask_or_labels", "Target labels"),
        ),
        execution_policy="manual",
    ),
    OperationSpec(
        "nearest_object_distance",
        "Nearest Object Distance",
        COLOCALIZATION_CATEGORY,
        "mask_or_labels",
        "table",
        (SPATIAL_MODE_PARAMETER,),
        nearest_object_distance,
        max_inputs=2,
        inputs=(
            InputSpec("reference", "mask_or_labels", "Reference labels"),
            InputSpec("target", "mask_or_labels", "Target labels"),
        ),
        execution_policy="manual",
    ),
    OperationSpec(
        "event_localization",
        "Event Localization",
        COLOCALIZATION_CATEGORY,
        "mask_or_labels",
        "table",
        (SPATIAL_MODE_PARAMETER,),
        event_localization,
        max_inputs=2,
        inputs=(
            InputSpec("events", "mask_or_labels", "Events / puncta"),
            InputSpec("regions", "mask_or_labels", "Regions / ROIs"),
        ),
        execution_policy="manual",
    ),
    OperationSpec(
        "table_source",
        "Table Source",
        MEASUREMENTS_CATEGORY,
        None,
        "table",
        (
            ParameterSpec(
                "dataset_path",
                "Results dataset",
                "text",
                "",
                0,
                0,
                1,
                tooltip="Open a collected .vipp-results.json measurement dataset.",
            ),
            ParameterSpec(
                "dataset_sha256",
                "Expected dataset SHA-256",
                "text",
                "",
                0,
                0,
                1,
                tooltip=(
                    "Recorded when you choose the dataset. Changed files require "
                    "explicit review; workflow JSON never embeds measurement rows."
                ),
            ),
        ),
        subcategory="Tables",
    ),
    OperationSpec(
        "plot_results",
        "Plot Results",
        MEASUREMENTS_CATEGORY,
        "table",
        "plot",
        (
            ParameterSpec("recipe_version", "Recipe version", "int", 1, 1, 1, 1),
            ParameterSpec(
                "plot_type",
                "Plot type",
                "choice",
                "Compare groups",
                0,
                0,
                1,
                choices=("Compare groups", "Distribution", "Scatter"),
            ),
            ParameterSpec("y_column", "Measurement (Y)", "text", "auto", 0, 0, 1),
            ParameterSpec("x_column", "Measurement (X)", "text", "auto", 0, 0, 1),
            ParameterSpec("group_column", "Group by", "text", "", 0, 0, 1),
            ParameterSpec(
                "point_unit",
                "Each point represents",
                "choice",
                "Objects",
                0,
                0,
                1,
                choices=("Objects", "Mean per image"),
            ),
            ParameterSpec("image_column", "Image identity", "text", "", 0, 0, 1),
            ParameterSpec(
                "summary",
                "Summary",
                "choice",
                "Mean",
                0,
                0,
                1,
                choices=("Mean", "Median", "None"),
            ),
            ParameterSpec(
                "distribution",
                "Distribution",
                "choice",
                "Histogram",
                0,
                0,
                1,
                choices=("Histogram", "Cumulative"),
            ),
            ParameterSpec("bins", "Histogram bins", "int", 20, 2, 512, 1),
            ParameterSpec(
                "normalization",
                "Histogram Y",
                "choice",
                "Count",
                0,
                0,
                1,
                choices=("Count", "Percent"),
            ),
            ParameterSpec("log_x", "Logarithmic X", "bool", False, 0, 1, 1),
            ParameterSpec("log_y", "Logarithmic Y", "bool", False, 0, 1, 1),
            ParameterSpec("title", "Plot title", "text", "", 0, 0, 1),
            ParameterSpec(
                "point_size", "Point size", "float", 5.0, 1.0, 20.0, 0.5, decimals=1
            ),
            ParameterSpec("show_grid", "Show grid", "bool", True, 0, 1, 1),
            ParameterSpec(
                "x_tick_interval",
                "X axis label interval",
                "text",
                "Auto",
                0,
                0,
                1,
                tooltip="Auto or a positive numeric interval on a linear X axis.",
            ),
            ParameterSpec(
                "y_tick_interval",
                "Y axis label interval",
                "text",
                "Auto",
                0,
                0,
                1,
                tooltip=(
                    "Auto or a positive numeric interval; counts need whole numbers."
                ),
            ),
        ),
        plot_results,
        subcategory="Tables",
    ),
    OperationSpec(
        "merge_tables",
        "Merge Tables",
        MEASUREMENTS_CATEGORY,
        "table",
        "table",
        (
            ParameterSpec("input_count", "Input tables", "int", 2, 2, 8, 1),
            ParameterSpec(
                "join_mode",
                "Join mode",
                "choice",
                "Left join",
                0,
                0,
                1,
                choices=("Left join", "Inner join", "Outer join"),
            ),
            ParameterSpec(
                "join_keys",
                "Join keys (auto or comma-separated)",
                "text",
                "auto",
                0,
                0,
                1,
            ),
        ),
        merge_tables,
        max_inputs=8,
        subcategory="Tables",
    ),
    OperationSpec(
        "add_metadata_columns",
        "Add Metadata Columns",
        MEASUREMENTS_CATEGORY,
        "table",
        "table",
        (
            ParameterSpec(
                "metadata_columns",
                "Metadata (name=value, ...)",
                "text",
                "condition=control",
                0,
                0,
                1,
            ),
            ParameterSpec(
                "overwrite",
                "Overwrite existing columns",
                "choice",
                "no",
                0,
                0,
                1,
                choices=("no", "yes"),
            ),
        ),
        add_metadata_columns,
        subcategory="Tables",
    ),
    OperationSpec(
        "select_table_columns",
        "Select Table Columns",
        MEASUREMENTS_CATEGORY,
        "table",
        "table",
        (
            ParameterSpec(
                "columns",
                "Columns (comma-separated, auto = all)",
                "text",
                "auto",
                0,
                0,
                1,
            ),
        ),
        select_table_columns,
        subcategory="Tables",
    ),
    OperationSpec(
        "summarize_measurements",
        "Statistics",
        MEASUREMENTS_CATEGORY,
        "table",
        "table",
        (
            ParameterSpec("summary_version", "Summary version", "int", 2, 1, 2, 1),
            ParameterSpec(
                "group_by",
                "Show separate results for",
                "text",
                "",
                0,
                0,
                1,
            ),
            ParameterSpec(
                "value_columns",
                "Value columns (auto or comma-separated)",
                "text",
                "auto",
                0,
                0,
                1,
            ),
            ParameterSpec(
                "statistics",
                "Statistics",
                "text",
                "count,mean,std",
                0,
                0,
                1,
            ),
            ParameterSpec(
                "summary_level",
                "Summarize using",
                "choice",
                "Objects",
                0,
                0,
                1,
                choices=("Objects", "Image averages", "Sample averages"),
            ),
            ParameterSpec("image_column", "Image identity", "text", "", 0, 0, 1),
            ParameterSpec("sample_column", "Sample identity", "text", "", 0, 0, 1),
            ParameterSpec(
                "sample_weighting",
                "Within each sample",
                "choice",
                "Equal images",
                0,
                0,
                1,
                choices=("Equal images", "Equal objects"),
            ),
            ParameterSpec(
                "missing_policy",
                "Missing or invalid measurements",
                "choice",
                "Exclude and report",
                0,
                0,
                1,
                choices=("Exclude and report", "Stop and review"),
            ),
        ),
        summarize_measurements,
        subcategory="Tables",
    ),
    OperationSpec(
        "extract_channel",
        "Extract Channel",
        IMAGE_DATA_CATEGORY,
        "array",
        "image",
        (ParameterSpec("channel", "Channel", "int", 0, 0, 5, 1),),
        extract_channel,
        subcategory=CHANNELS_COMPOSITES_GROUP,
    ),
    OperationSpec(
        "combine_channels",
        "Combine Channels",
        IMAGE_DATA_CATEGORY,
        "array",
        "image",
        (ParameterSpec("input_count", "Input channels", "int", 2, 2, 12, 1),),
        combine_channels,
        max_inputs=12,
        subcategory=CHANNELS_COMPOSITES_GROUP,
    ),
    OperationSpec(
        "calculate_weighted_image",
        "Calculate New Image",
        IMAGE_DATA_CATEGORY,
        "array",
        "image",
        (
            ParameterSpec(
                "input_count",
                "Inputs",
                "int",
                2,
                2,
                12,
                1,
                tooltip=(
                    "Number of active image inputs. The weight list must contain "
                    "exactly one coefficient for every active input."
                ),
            ),
            ParameterSpec(
                "weights",
                "Weights",
                "text",
                "1,1",
                0,
                0,
                1,
                tooltip=(
                    "Comma-separated coefficients in numbered input order. "
                    "Coefficients are not normalized; the Calculation preview "
                    "shows the exact weighted sum."
                ),
            ),
            ParameterSpec(
                "offset",
                "Offset",
                "float",
                0.0,
                -100000.0,
                100000.0,
                1.0,
                3,
                slider_minimum=-1_000.0,
                slider_maximum=1_000.0,
                tooltip=(
                    "Constant added to every output pixel after the weighted "
                    "inputs have been summed."
                ),
            ),
        ),
        calculate_weighted_image,
        max_inputs=12,
        subcategory=MATH_LOGIC_GROUP,
    ),
    OperationSpec(
        "add_images",
        "Add",
        IMAGE_DATA_CATEGORY,
        "array",
        "image",
        (ParameterSpec("input_count", "Inputs", "int", 2, 2, 12, 1),),
        add_images,
        max_inputs=12,
        subcategory=MATH_LOGIC_GROUP,
    ),
    OperationSpec(
        "subtract_images",
        "Subtract",
        IMAGE_DATA_CATEGORY,
        "array",
        "image",
        (ParameterSpec("input_count", "Inputs", "int", 2, 2, 12, 1),),
        subtract_images,
        max_inputs=12,
        subcategory=MATH_LOGIC_GROUP,
    ),
    OperationSpec(
        "ratio_image",
        "Ratio",
        IMAGE_DATA_CATEGORY,
        "array",
        "image",
        (
            ParameterSpec("input_count", "Inputs", "int", 2, 2, 2, 1),
            ParameterSpec(
                "epsilon",
                "Epsilon",
                "float",
                1e-6,
                0.0,
                1.0,
                1e-6,
                6,
                slider_minimum=0.0,
                slider_maximum=1e-4,
            ),
        ),
        ratio_image,
        max_inputs=2,
        subcategory=MATH_LOGIC_GROUP,
    ),
    OperationSpec(
        "mask_image",
        "Mask Image",
        IMAGE_DATA_CATEGORY,
        "image",
        "image",
        (
            ParameterSpec(
                "outside_value",
                "Outside value",
                "float",
                0.0,
                -100000.0,
                100000.0,
                1.0,
                3,
            ),
            ParameterSpec(
                "invert_mask",
                "Invert mask",
                "choice",
                "no",
                0,
                0,
                1,
                choices=("no", "yes"),
            ),
        ),
        mask_image,
        max_inputs=2,
        inputs=(
            InputSpec("image", "image", "Image"),
            InputSpec("mask", "mask_or_labels", "Mask"),
        ),
        subcategory=MATH_LOGIC_GROUP,
    ),
    OperationSpec(
        "logical_and",
        "Logical AND",
        IMAGE_DATA_CATEGORY,
        "array",
        "mask",
        (ParameterSpec("input_count", "Inputs", "int", 2, 2, 12, 1),),
        logical_and,
        max_inputs=12,
        subcategory=MATH_LOGIC_GROUP,
    ),
    OperationSpec(
        "logical_or",
        "Logical OR",
        IMAGE_DATA_CATEGORY,
        "array",
        "mask",
        (ParameterSpec("input_count", "Inputs", "int", 2, 2, 12, 1),),
        logical_or,
        max_inputs=12,
        subcategory=MATH_LOGIC_GROUP,
    ),
    OperationSpec(
        "logical_xor",
        "Logical XOR",
        IMAGE_DATA_CATEGORY,
        "array",
        "mask",
        (ParameterSpec("input_count", "Inputs", "int", 2, 2, 12, 1),),
        logical_xor,
        max_inputs=12,
        subcategory=MATH_LOGIC_GROUP,
    ),
    OperationSpec(
        "split_channels",
        "Split Channels",
        IMAGE_DATA_CATEGORY,
        "array",
        "image",
        (
            ParameterSpec(
                "preview_channel",
                "Thumbnail channel",
                "int",
                0,
                0,
                15,
                1,
            ),
        ),
        split_channels,
        subcategory=CHANNELS_COMPOSITES_GROUP,
        output_factory=_split_channels_outputs,
        preserves_input_type=True,
    ),
    OperationSpec(
        "composite_to_rgb",
        "Composite \u2192 RGB",
        IMAGE_DATA_CATEGORY,
        "array",
        "image",
        (
            ParameterSpec(
                "channel_axis",
                "Channel axis (-1 from metadata)",
                "int",
                -1,
                -1,
                64,
                1,
            ),
            ParameterSpec("red_channel", "Red channel (-1 auto)", "int", -1, -1, 15, 1),
            ParameterSpec(
                "green_channel", "Green channel (-1 auto)", "int", -1, -1, 15, 1
            ),
            ParameterSpec(
                "blue_channel", "Blue channel (-1 auto)", "int", -1, -1, 15, 1
            ),
            ParameterSpec(
                "intensity_mapping",
                "Intensity mapping",
                "choice",
                COMPOSITE_RGB_PRESERVE_VALUES,
                0,
                0,
                1,
                choices=(
                    COMPOSITE_RGB_PRESERVE_VALUES,
                    COMPOSITE_RGB_PERCENTILE_1_99,
                ),
            ),
        ),
        composite_to_rgb,
        subcategory=CHANNELS_COMPOSITES_GROUP,
    ),
    OperationSpec(
        "assign_channel_colors",
        "Assign Channel Colors",
        IMAGE_DATA_CATEGORY,
        "array",
        "image",
        (
            ParameterSpec(
                "channel_colors",
                "Channel colours",
                "text",
                "",
                0,
                0,
                1,
            ),
        ),
        assign_channel_colors,
        subcategory=CHANNELS_COMPOSITES_GROUP,
        preserves_input_type=True,
    ),
    OperationSpec(
        "rescale_intensity",
        "Rescale Intensity",
        INTENSITY_CONTRAST_CATEGORY,
        "array",
        "image",
        (
            ParameterSpec(
                "cutoff_mode",
                "Input cutoffs",
                "choice",
                "Percentiles",
                0,
                0,
                1,
                choices=("Percentiles", "Values"),
                choice_labels=("Percentiles (exact)", "Explicit values"),
                tooltip=(
                    "Exact interior percentiles inspect every finite voxel and "
                    "can take time on large volumes. Cutoffs at 0 and 100 use "
                    "the exact finite minimum and maximum directly. Explicit "
                    "values avoid percentile calculation when scientifically "
                    "appropriate."
                ),
            ),
            ParameterSpec(
                "in_low_value",
                "Low value",
                "float",
                0.0,
                -100000.0,
                100000.0,
                0.01,
                3,
                visibility=PARAMETER_VISIBILITY_PARAMETER_IN,
                visibility_parameter="cutoff_mode",
                visibility_values=("Values",),
            ),
            ParameterSpec(
                "in_high_value",
                "High value",
                "float",
                1.0,
                -100000.0,
                100000.0,
                0.01,
                3,
                visibility=PARAMETER_VISIBILITY_PARAMETER_IN,
                visibility_parameter="cutoff_mode",
                visibility_values=("Values",),
            ),
            ParameterSpec(
                "in_low_percentile",
                "Low percentile",
                "float",
                0.0,
                0.0,
                100.0,
                0.1,
                2,
                visibility=PARAMETER_VISIBILITY_PARAMETER_IN,
                visibility_parameter="cutoff_mode",
                visibility_values=("Percentiles",),
            ),
            ParameterSpec(
                "in_high_percentile",
                "High percentile",
                "float",
                100.0,
                0.0,
                100.0,
                0.1,
                2,
                visibility=PARAMETER_VISIBILITY_PARAMETER_IN,
                visibility_parameter="cutoff_mode",
                visibility_values=("Percentiles",),
            ),
            ParameterSpec(
                "out_min",
                "Output min",
                "float",
                0.0,
                -100000.0,
                100000.0,
                0.01,
                3,
                tooltip=(
                    "Lower output bound. Must not exceed Output max. "
                    "Use Invert intensity to reverse the mapping."
                ),
            ),
            ParameterSpec(
                "out_max",
                "Output max",
                "float",
                1.0,
                -100000.0,
                100000.0,
                0.01,
                3,
                tooltip=(
                    "Upper output bound. Must not be below Output min. "
                    "Equal output bounds produce a constant numeric image."
                ),
            ),
            ParameterSpec(
                "invert_intensity",
                "Invert intensity",
                "bool",
                False,
                0,
                1,
                1,
                tooltip=(
                    "Map the low input cutoff to Output max and the high "
                    "cutoff to Output min. Output bounds stay ordered. "
                    "Equal input cutoffs fill Output max when inverted, or "
                    "Output min otherwise. Boolean masks use logical NOT; "
                    "their output bounds do not rescale mask values."
                ),
            ),
        ),
        rescale_intensity,
    ),
    OperationSpec(
        "normalize_image",
        "Normalize",
        INTENSITY_CONTRAST_CATEGORY,
        "array",
        "image",
        (
            ParameterSpec(
                "method",
                "Method",
                "choice",
                "min-max",
                0,
                0,
                1,
                choices=(
                    "min-max",
                    "z-score",
                    "robust-z-score",
                    "maximum-absolute",
                    "reference-z-score",
                    "percentile",
                ),
                choice_labels=(
                    "Min–max (0–1)",
                    "Z-score (mean/SD; signed)",
                    "Robust z-score (median/MAD; signed)",
                    "Maximum absolute value",
                    "Reference mean/SD (signed)",
                    "Percentile (0–1)",
                ),
                tooltip=(
                    "Choose the output numeric domain. Signed methods can produce "
                    "negative values; non-negative Min–max and Percentile modes "
                    "produce values from 0 to 1. Robust z-score cannot normalize "
                    "varied data when its median absolute deviation is zero. "
                    "Input-fitted statistics use the complete input array; split "
                    "channels first when each channel needs independent normalization."
                ),
            ),
            ParameterSpec(
                "low_percentile",
                "Low percentile",
                "float",
                1.0,
                0.0,
                100.0,
                0.1,
                2,
                visibility=PARAMETER_VISIBILITY_PARAMETER_IN,
                visibility_parameter="method",
                visibility_values=("percentile",),
                tooltip=(
                    "Exact finite-value percentile mapped to 0. Values below it "
                    "are clipped to 0."
                ),
            ),
            ParameterSpec(
                "high_percentile",
                "High percentile",
                "float",
                99.0,
                0.0,
                100.0,
                0.1,
                2,
                visibility=PARAMETER_VISIBILITY_PARAMETER_IN,
                visibility_parameter="method",
                visibility_values=("percentile",),
                tooltip=(
                    "Exact finite-value percentile mapped to 1. Values above it "
                    "are clipped to 1."
                ),
            ),
            ParameterSpec(
                "reference_mean",
                "Reference mean",
                "float",
                0.0,
                -1_000_000_000_000.0,
                1_000_000_000_000.0,
                0.01,
                6,
                visibility=PARAMETER_VISIBILITY_PARAMETER_IN,
                visibility_parameter="method",
                visibility_values=("reference-z-score",),
                tooltip=(
                    "Saved mean applied unchanged across inputs or samples. Values "
                    "below this reference become negative."
                ),
            ),
            ParameterSpec(
                "reference_standard_deviation",
                "Reference SD",
                "float",
                1.0,
                0.000000000001,
                1_000_000_000_000.0,
                0.01,
                12,
                visibility=PARAMETER_VISIBILITY_PARAMETER_IN,
                visibility_parameter="method",
                visibility_values=("reference-z-score",),
                tooltip=(
                    "Saved positive standard deviation applied unchanged across "
                    "inputs or samples. It must be greater than zero."
                ),
            ),
        ),
        normalize_image,
    ),
    OperationSpec(
        "clip_intensity",
        "Clamp Intensity",
        INTENSITY_CONTRAST_CATEGORY,
        "array",
        "image",
        (
            ParameterSpec(
                "cutoff_mode",
                "Input cutoffs",
                "choice",
                "Data range",
                0,
                0,
                1,
                choices=("Data range", "Values"),
                choice_labels=("Full data range", "Explicit values"),
                tooltip=(
                    "Clamping preserves values inside the selected range. Values "
                    "below Minimum become Minimum, and values above Maximum become "
                    "Maximum; this does not remove background or rescale the "
                    "remaining intensities."
                ),
            ),
            ParameterSpec(
                "minimum",
                "Minimum",
                "float",
                0.0,
                -100000.0,
                100000.0,
                1.0,
                3,
                visibility=PARAMETER_VISIBILITY_PARAMETER_IN,
                visibility_parameter="cutoff_mode",
                visibility_values=("Values",),
                tooltip=(
                    "Values below this bound are set to the bound itself, not to "
                    "zero. Values at or above it remain unchanged unless they "
                    "exceed Maximum."
                ),
            ),
            ParameterSpec(
                "maximum",
                "Maximum",
                "float",
                255.0,
                -100000.0,
                100000.0,
                1.0,
                3,
                visibility=PARAMETER_VISIBILITY_PARAMETER_IN,
                visibility_parameter="cutoff_mode",
                visibility_values=("Values",),
                tooltip=(
                    "Values above this bound are set to the bound itself. Values "
                    "at or below it remain unchanged unless they fall below "
                    "Minimum."
                ),
            ),
        ),
        clip_intensity,
    ),
    OperationSpec(
        "save_output",
        "Save Image",
        IMAGE_DATA_CATEGORY,
        "array_or_mesh",
        "any",
        (
            ParameterSpec(
                "enabled",
                "Auto-save on update",
                "choice",
                "off",
                0,
                0,
                1,
                choices=("off", "on"),
            ),
            ParameterSpec("path", "Path", "text", "", 0, 0, 1),
            ParameterSpec(
                "format",
                "Format",
                "choice",
                "auto",
                0,
                0,
                1,
                choices=(
                    "auto",
                    "ome-zarr",
                    "ome-zarr-0.5",
                    "ome-tiff",
                    "imagej-tiff",
                    "tiff",
                    "npy",
                    "png",
                    "jpeg",
                    "bmp",
                    "gif",
                    "webp",
                    "tga",
                    "pnm",
                    "obj",
                    "3mf",
                ),
            ),
            ParameterSpec(
                "overwrite",
                "Overwrite",
                "choice",
                "no",
                0,
                0,
                1,
                choices=("no", "yes"),
            ),
        ),
        save_output,
        subcategory=SOURCE_OUTPUT_GROUP,
        preserves_input_type=True,
        stack_processing_note=(
            "Save images or 3D meshes and pass the result downstream unchanged. "
            "Mesh formats: OBJ (geometry/object groups) or 3MF (objects, colours "
            "and physical units). 3MF requires physical calibration."
        ),
    ),
    OperationSpec(
        "batch_output",
        "Batch Output",
        IMAGE_DATA_CATEGORY,
        "any",
        "any",
        (
            ParameterSpec("tag", "Tag", "text", "output", 0, 0, 1),
            ParameterSpec(
                "format",
                "Format",
                "choice",
                "batch default",
                0,
                0,
                1,
                choices=(
                    "batch default",
                    "ome-tiff",
                    "imagej-tiff",
                    "tiff",
                    "npy",
                    "csv",
                    "tsv",
                    "obj",
                    "3mf",
                    "png",
                    "svg",
                    "pdf",
                    "json",
                ),
            ),
            ParameterSpec("subfolder", "Subfolder", "text", "", 0, 0, 1),
            ParameterSpec(
                "filename_template",
                "Filename template",
                "text",
                "{source_stem}__{tag}",
                0,
                0,
                1,
            ),
            ParameterSpec(
                "overwrite",
                "Overwrite",
                "choice",
                "batch default",
                0,
                0,
                1,
                choices=("batch default", "yes", "no"),
            ),
        ),
        batch_output,
        subcategory=SOURCE_OUTPUT_GROUP,
        preserves_input_type=True,
    ),
    OperationSpec(
        "convert_dtype",
        "Convert Dtype",
        IMAGE_DATA_CATEGORY,
        "array",
        "any",
        (
            ParameterSpec(
                "output_dtype",
                "Output dtype",
                "choice",
                "uint8",
                0,
                0,
                1,
                choices=("uint8", "uint16", "float32", "bool"),
            ),
            ParameterSpec(
                "scaling",
                "Scaling",
                "choice",
                "rescale",
                0,
                0,
                1,
                choices=("rescale", "clip", "preserve"),
                visibility=PARAMETER_VISIBILITY_PARAMETER_NOT_IN,
                visibility_parameter="output_dtype",
                visibility_values=("bool",),
            ),
        ),
        convert_dtype,
        subcategory=UTILITIES_GROUP,
    ),
    OperationSpec(
        "invert",
        "Invert",
        IMAGE_DATA_CATEGORY,
        "any",
        "any",
        (),
        invert,
        subcategory=MATH_LOGIC_GROUP,
    ),
)

NODE_LIBRARY_BY_ID = {spec.id: spec for spec in NODE_LIBRARY}
_LUMA_CHANNEL_AXIS_OPERATION_IDS = frozenset(
    spec.id
    for spec in NODE_LIBRARY
    if any(
        parameter is SCALAR_LUMA_CHANNEL_AXIS_PARAMETER
        for parameter in spec.parameters
    )
)
_RESOLVED_SPATIAL_PARAMETER_OPERATION_IDS = frozenset(
    spec.id
    for spec in NODE_LIBRARY
    if spec.function is not None
    and "resolved_spatial_ndim" in inspect.signature(spec.function).parameters
)
PALETTE_HIDDEN_OPERATION_IDS = frozenset(
    {
        # Interactive scatter review and export now live on the corresponding
        # metric nodes.  Keep these raster-producing operations registered so
        # existing workflows and headless callers remain reproducible.
        "colocalization_scatter_plot",
        "masked_colocalization_scatter_plot",
    }
)
PALETTE_NODE_LIBRARY = tuple(
    spec for spec in NODE_LIBRARY if spec.id not in PALETTE_HIDDEN_OPERATION_IDS
)


def validate_node_execution_mode(
    operation: OperationSpec,
    value: object,
    *,
    context: str = "Node",
) -> str:
    """Return one reviewed authored execution mode or fail closed."""

    if not isinstance(operation, OperationSpec):
        raise TypeError("operation must be an OperationSpec.")
    if not isinstance(value, str):
        raise ValueError(f"{context} execution_mode must be text.")
    mode = value.strip().casefold()
    if mode not in NODE_EXECUTION_MODES:
        choices = ", ".join(sorted(NODE_EXECUTION_MODES))
        raise ValueError(
            f"{context} execution_mode must be one of: {choices}."
        )
    if mode == NODE_EXECUTION_BYPASS and not operation.supports_bypass:
        if operation.materializes_table_from_non_table:
            primary = operation.input_ports[0]
            raise ValueError(
                f"{context} operation {operation.id!r} materializes a table "
                f"from {primary.input_type} data and cannot be bypassed."
            )
        raise ValueError(
            f"{context} operation {operation.id!r} is a source, writer, or "
            "multi-output boundary and cannot be bypassed."
        )
    return mode


def graph_node_from_persisted_params(
    node_id: object,
    operation_id: object,
    saved_params: object,
    *,
    index: int,
    execution_mode: object = NODE_EXECUTION_RUN,
) -> GraphNode:
    """Build one graph node using current-schema parameter validation rules."""
    context = f"Node {index}"
    if not isinstance(operation_id, str) or not operation_id.strip():
        raise ValueError(f"{context} requires non-empty 'operation_id'.")
    spec = NODE_LIBRARY_BY_ID.get(operation_id)
    if spec is None:
        raise ValueError(f"Node {index} uses unknown operation {operation_id!r}.")
    if not isinstance(node_id, str) or not node_id.strip():
        raise ValueError(f"{context} requires non-empty 'id'.")
    if not isinstance(saved_params, dict):
        raise ValueError(f"Parameters for node {node_id!r} must be an object.")
    if operation_id == "table_source":
        from napari_vipp.core.table_source import validate_table_source_reference

        validate_table_source_reference(saved_params)
    # The former public dropdown offered ImageJ Triangle. Keep that exact
    # serialized calculation loadable and visibly label it as legacy, while
    # preventing new nodes from authoring it through the Default-only spec.
    legacy_imagej_triangle = bool(
        operation_id == "imagej_auto_threshold"
        and saved_params.get("method") == "Triangle"
    )
    normalized_execution_mode = validate_node_execution_mode(
        spec,
        execution_mode,
        context=f"Node {node_id!r}",
    )

    # Crop Stack gained explicit Z margins without a workflow schema bump.
    # Centralize the no-op defaults here so workflows, history snapshots,
    # graph fragments, and every other persisted-node restore path agree.
    if operation_id == "crop_stack":
        saved_params = dict(saved_params)
        saved_params.setdefault("z_start", 0)
        saved_params.setdefault("z_end", 0)
    # Fixed thresholding originally supported strict Above only. Supply its
    # exact old behavior at the shared restore boundary, including undo and
    # generated/batch snapshots, without repairing explicitly invalid choices.
    elif operation_id == "binary_threshold":
        saved_params = dict(saved_params)
        saved_params.setdefault("foreground", "Above")
        saved_params.setdefault("low_threshold", 0.25)
        saved_params.setdefault("high_threshold", 0.75)
    elif operation_id == "rescale_intensity":
        saved_params = dict(saved_params)
        saved_params.setdefault("invert_intensity", False)
        # Preserve authored endpoints, including old reversed bounds. The
        # kernel requests an explicit correction instead of silently changing
        # a scientific result (old boolean rescaling was a pass-through).
    # Select Axis Slice originally persisted only ``axis``/``index`` (and,
    # later, ``axes``/``indices``). The modern range/removal control explicitly
    # saves ``range_mode=True``. Missing range_mode must therefore retain the
    # legacy removal semantics instead of becoming the modern no-op default.
    elif operation_id == "select_axis_slice" and "range_mode" not in saved_params:
        saved_params = dict(saved_params)
        saved_params["range_mode"] = False
    # Normalize originally persisted only its method. Preserve those workflows
    # while making the newly mode-specific controls ordinary saved parameters.
    elif operation_id == "normalize_image":
        saved_params = dict(saved_params)
        saved_params.setdefault("low_percentile", 1.0)
        saved_params.setdefault("high_percentile", 99.0)
        saved_params.setdefault("reference_mean", 0.0)
        saved_params.setdefault("reference_standard_deviation", 1.0)
    elif operation_id == "plot_results":
        # Axis spacing was originally automatic. Old workflows, history,
        # generated execution and batch restores keep exactly that default.
        saved_params = dict(saved_params)
        saved_params.setdefault("x_tick_interval", "Auto")
        saved_params.setdefault("y_tick_interval", "Auto")
    elif operation_id == "summarize_measurements":
        # V2 makes aggregation/exclusions explicit and leaves singleton SD
        # undefined. Old workflows must not silently acquire those semantics.
        saved_params = dict(saved_params)
        legacy_summary = (
            "summary_version" not in saved_params
            or saved_params.get("summary_version") == 1
        )
        if legacy_summary:
            saved_params.setdefault("summary_version", 1)
            saved_params.setdefault("summary_level", "Objects")
            saved_params.setdefault("image_column", "")
            saved_params.setdefault("sample_column", "")
            saved_params.setdefault("sample_weighting", "Equal images")
            saved_params.setdefault("missing_policy", "Exclude and report")
        version = saved_params.get("summary_version")
        if (
            isinstance(version, bool)
            or not isinstance(version, Integral)
            or version not in (1, 2)
        ):
            raise ValueError(f"Node {node_id!r} has an unsupported Statistics version.")

    required_params = {parameter.name for parameter in spec.parameters}
    if spec.presentation_only and saved_params:
        raise ValueError(
            f"Node {node_id!r} is presentation-only and has no operation parameters. "
            "Store its display recipe in workflow inspector metadata."
        )
    missing_params = required_params - saved_params.keys()
    if operation_id == "estimate_registration":
        # Missing strategy fields retain the original fixed-reference contract.
        # Do not insert defaults into old workflows: their saved identity and
        # batch resume fingerprint must remain unchanged.
        missing_params -= {"time_strategy", "cumulative_quality_policy"}
    if missing_params:
        missing = ", ".join(sorted(missing_params))
        raise ValueError(f"Node {node_id!r} is missing required parameters: {missing}.")
    unknown_params = [
        name
        for name in saved_params
        if not isinstance(name, str)
        or (
            name not in required_params
            and not name.startswith("_vipp_")
            and optional_persisted_parameter_spec(spec, name) is None
        )
    ]
    if unknown_params:
        unknown = ", ".join(repr(name) for name in sorted(unknown_params, key=str))
        raise ValueError(f"Node {node_id!r} has unknown parameters: {unknown}.")

    # Keep this shallow copy for the established deserializer contract. Runtime
    # snapshots pass a defensive deep copy into this shared validator.
    params = dict(saved_params)
    for parameter in spec.parameters:
        if operation_id == "estimate_registration" and parameter.name not in params:
            continue
        validate_parameter_value(
            parameter,
            params[parameter.name],
            context=f"Node {node_id!r} parameter",
        )
        if spec.id == "crop_stack" and parameter.name in {"z_start", "z_end"}:
            _operations._crop_margin_values(params[parameter.name], 0)
    for name, value in params.items():
        optional_spec = optional_persisted_parameter_spec(spec, name)
        if optional_spec is not None:
            validate_optional_persisted_parameter(
                spec,
                optional_spec,
                value,
                context=f"Node {node_id!r} parameter",
            )
    return GraphNode(
        node_id,
        spec.id,
        (
            IMAGEJ_LEGACY_TRIANGLE_THRESHOLD_TITLE
            if legacy_imagej_triangle
            else spec.title
        ),
        spec.category,
        spec.input_type,
        spec.output_type,
        params,
        spec.max_inputs,
        normalized_execution_mode,
    )


PROTOTYPE_NODES = [
    GraphNode(
        "input",
        "input",
        "Image Source",
        IMAGE_DATA_CATEGORY,
        None,
        "image",
        {param.name: param.default for param in SOURCE_PARAMETERS},
    ),
    GraphNode(
        "gaussian",
        "gaussian_blur",
        "Gaussian Blur",
        "Filtering",
        "array",
        "image",
        {"sigma": 1.2, "channel_axis": -1},
    ),
    GraphNode(
        "threshold",
        "otsu_threshold",
        "Otsu Threshold",
        "Segmentation",
        "image",
        "mask",
        {
            "threshold_scope": "Stack histogram",
            "histogram_bins": 256,
            "channel_axis": -1,
        },
    ),
]
PROTOTYPE_CONNECTIONS = [
    GraphConnection("input", "gaussian"),
    GraphConnection("gaussian", "threshold"),
]


class PrototypePipeline:
    """A small executable single-input graph for the interaction prototype."""

    def __init__(self) -> None:
        self.nodes: dict[str, GraphNode] = {}
        self.connections: list[GraphConnection] = []
        self.outputs: dict[str, Any] = {}
        self.output_states: dict[
            str, ImageState | TableState | MeshState | PlotState | None
        ] = {}
        self.node_outputs: dict[str, list[Any]] = {}
        self.node_output_states: dict[
            str, list[ImageState | TableState | MeshState | PlotState | None]
        ] = {}
        self.output_tunnels: dict[str, OutputTunnel] = {}
        self.completed_node_ids: set[str] = set()
        self.node_compute_provenance: dict[str, CachedNodeComputeProvenance] = {}
        self.node_cache_lineage: dict[str, CachedNodeComputeProvenance] = {}
        self.node_execution_states: dict[str, str] = {}
        self.node_execution_messages: dict[str, str] = {}
        self._colocalization_costes_cache: dict[
            tuple,
            _ColocalizationCostesCacheEntry,
        ] = {}
        self._counters: Counter[str] = Counter()
        self.reset_starter_graph()

    def reset_starter_graph(self) -> None:
        self.nodes = {node.id: _clone_node(node) for node in PROTOTYPE_NODES}
        self.connections = list(PROTOTYPE_CONNECTIONS)
        self.outputs = {}
        self.output_states = {}
        self.node_outputs = {}
        self.node_output_states = {}
        self.output_tunnels = {}
        self.completed_node_ids = set()
        self.node_compute_provenance = {}
        self.node_cache_lineage = {}
        self.node_execution_states = {
            node_id: EXECUTION_NOT_CALCULATED for node_id in self.nodes
        }
        self.node_execution_messages = {node_id: "" for node_id in self.nodes}
        self._colocalization_costes_cache = {}
        self._counters = Counter()
        for node in self.nodes.values():
            self._counters[node.operation_id] += 1

    def reset_empty_graph(self) -> None:
        """Reset to one unbound Image Source node."""
        input_node = _clone_node(PROTOTYPE_NODES[0])
        input_node.params.update(
            {
                "source_mode": "file path",
                "layer_name": "",
                "file_path": "",
                "sample_name": "",
                "series_index": 0,
                "binding_mode": "single item",
                "channel_colors": "",
                "axis_declaration": "",
            }
        )
        self.nodes = {input_node.id: input_node}
        self.connections = []
        self.outputs = {}
        self.output_states = {}
        self.node_outputs = {}
        self.node_output_states = {}
        self.output_tunnels = {}
        self.completed_node_ids = set()
        self.node_compute_provenance = {}
        self.node_cache_lineage = {}
        self.node_execution_states = {
            node_id: EXECUTION_NOT_CALCULATED for node_id in self.nodes
        }
        self.node_execution_messages = {node_id: "" for node_id in self.nodes}
        self._colocalization_costes_cache = {}
        self._counters = Counter({input_node.operation_id: 1})

    def restore_graph(
        self,
        nodes: Iterable[GraphNode],
        connections: Iterable[GraphConnection],
        output_tunnels: Iterable[OutputTunnel] | None = None,
        *,
        atomic_bypass_profile: bool = False,
    ) -> None:
        """Replace the current graph with deserialized nodes and connections.

        ``atomic_bypass_profile`` is reserved for detached batch profiles whose
        entire Run/Bypass directive set is applied and reset as one unit.  Normal
        interactive and persisted workflow restoration must keep the stricter
        one-step-clearability contract.
        """

        if not isinstance(atomic_bypass_profile, bool):
            raise TypeError("atomic_bypass_profile must be a boolean.")
        node_list = list(nodes)
        connection_list = list(connections)
        tunnel_list = list(output_tunnels or ())
        restored = object.__new__(type(self))
        restored.nodes = {}
        for index, node in enumerate(node_list):
            validated = graph_node_from_persisted_params(
                node.id,
                node.operation_id,
                node.params,
                index=index,
                execution_mode=node.execution_mode,
            )
            restored.nodes[validated.id] = validated
        if len(restored.nodes) != len(node_list):
            raise ValueError("Cannot restore a graph with duplicate node ids.")
        valid = set(restored.nodes)
        restored.connections = connection_list
        restored.outputs = {node_id: None for node_id in restored.nodes}
        restored.output_states = {node_id: None for node_id in restored.nodes}
        restored.node_outputs = {node_id: [] for node_id in restored.nodes}
        restored.node_output_states = {node_id: [] for node_id in restored.nodes}
        restored.output_tunnels = {}
        restored.completed_node_ids = set()
        restored.node_compute_provenance = {}
        restored.node_cache_lineage = {}
        restored.node_execution_states = {
            node_id: EXECUTION_NOT_CALCULATED for node_id in restored.nodes
        }
        restored.node_execution_messages = {node_id: "" for node_id in restored.nodes}
        restored._counters = Counter()

        occupied_inputs: set[tuple[str, int]] = set()
        for connection in restored.connections:
            if connection.source_id not in valid or connection.target_id not in valid:
                raise ValueError(
                    "Cannot restore a connection that references a missing node: "
                    f"{connection.source_id!r} -> {connection.target_id!r}."
                )
            if connection.source_id == connection.target_id:
                raise ValueError("Cannot restore a connection from a node to itself.")
            if any(
                isinstance(port, bool) or not isinstance(port, int)
                for port in (connection.target_port, connection.source_port)
            ):
                raise ValueError("Cannot restore a connection with a non-integer port.")
            if connection.target_port < 0 or connection.source_port < 0:
                raise ValueError("Cannot restore a connection with a negative port.")
            target_slot = (connection.target_id, connection.target_port)
            if target_slot in occupied_inputs:
                raise ValueError(
                    "Cannot restore multiple connections to "
                    f"{connection.target_id!r} input {connection.target_port}."
                )
            occupied_inputs.add(target_slot)
        cyclic_nodes = restored._cyclic_node_ids()
        if cyclic_nodes:
            names = ", ".join(repr(node_id) for node_id in cyclic_nodes)
            raise ValueError(f"Cannot restore a graph containing a cycle: {names}.")

        for tunnel in tunnel_list:
            if isinstance(tunnel.source_port, bool) or not isinstance(
                tunnel.source_port,
                int,
            ):
                raise ValueError(
                    f"Tunnel '{tunnel.name}' references a non-integer output port."
                )
            if tunnel.source_port < 0:
                raise ValueError(
                    f"Tunnel '{tunnel.name}' references a negative output port."
                )

        restored._ensure_dynamic_output_hints(connection_list, tunnel_list)
        for tunnel in tunnel_list:
            restored._restore_output_tunnel(tunnel)
        canonical_connections: list[GraphConnection] = []
        for connection in restored.connections:
            restored._validate_restored_connection(
                connection,
                atomic_bypass_profile=atomic_bypass_profile,
            )
            if connection.tunnel_name:
                declared_tunnel = restored.output_tunnel(connection.tunnel_name)
                connection = replace(
                    connection,
                    tunnel_name=declared_tunnel.name,
                )
            canonical_connections.append(connection)
        restored.connections = canonical_connections
        if atomic_bypass_profile:
            restored._validate_atomic_bypass_profile()
        else:
            restored._validate_graph_type_invariants()

        for node in restored.nodes.values():
            restored._counters[node.operation_id] += 1
        self.nodes = restored.nodes
        self.connections = restored.connections
        self.outputs = restored.outputs
        self.output_states = restored.output_states
        self.node_outputs = restored.node_outputs
        self.node_output_states = restored.node_output_states
        self.output_tunnels = restored.output_tunnels
        self.completed_node_ids = restored.completed_node_ids
        self.node_compute_provenance = restored.node_compute_provenance
        self.node_cache_lineage = restored.node_cache_lineage
        self.node_execution_states = restored.node_execution_states
        self.node_execution_messages = restored.node_execution_messages
        self._colocalization_costes_cache = {}
        self._counters = restored._counters

    def topological_order(self) -> list[str]:
        """Return node ids in dependency order (sources first).

        Declaration order is preserved among nodes whose inputs are ready.
        Any nodes left in a cycle are appended in declaration order so the
        result always contains every node exactly once.
        """
        order: list[str] = []
        done: set[str] = set()
        remaining = list(self.nodes)
        while remaining:
            progressed = False
            for node_id in list(remaining):
                if all(src in done for src in self._input_sources(node_id)):
                    order.append(node_id)
                    done.add(node_id)
                    remaining.remove(node_id)
                    progressed = True
            if not progressed:
                order.extend(remaining)
                break
        return order

    def scientific_node_ids(self) -> set[str]:
        """Nodes with scientific outputs/execution, excluding presentation sinks."""
        return {
            node_id
            for node_id, node in self.nodes.items()
            if not self.operation_spec(node.operation_id).presentation_only
        }

    def scientific_terminal_node_ids(self) -> list[str]:
        """Terminal scientific values, ignoring edges into display-only sinks."""
        scientific = self.scientific_node_ids()
        order = [
            node_id for node_id in self.topological_order() if node_id in scientific
        ]
        consumed = {
            connection.source_id
            for connection in self.connections
            if connection.target_id in scientific
        }
        return [node_id for node_id in order if node_id not in consumed] or order

    def add_node(self, operation_id: str) -> GraphNode:
        spec = self.operation_spec(operation_id)
        self._counters[operation_id] += 1
        node_id = _node_id(operation_id, self._counters[operation_id])
        while node_id in self.nodes:
            self._counters[operation_id] += 1
            node_id = _node_id(operation_id, self._counters[operation_id])

        params = {param.name: param.default for param in spec.parameters}
        params.update(_NEW_NODE_OPTIONAL_DEFAULTS.get(spec.id, {}))
        node = GraphNode(
            node_id,
            spec.id,
            spec.title,
            spec.category,
            spec.input_type,
            spec.output_type,
            params,
            spec.max_inputs,
        )
        self.nodes[node.id] = node
        self.outputs[node.id] = None
        self.output_states[node.id] = None
        self.node_outputs[node.id] = []
        self.node_output_states[node.id] = []
        self.node_execution_states[node.id] = EXECUTION_NOT_CALCULATED
        self.node_execution_messages[node.id] = ""
        return node

    def remove_node(self, node_id: str) -> bool:
        if node_id not in self.nodes:
            return False
        removed_tunnels = {
            tunnel.name
            for tunnel in self.output_tunnels.values()
            if tunnel.source_id == node_id
        }
        del self.nodes[node_id]
        self.outputs.pop(node_id, None)
        self.output_states.pop(node_id, None)
        self.node_outputs.pop(node_id, None)
        self.node_output_states.pop(node_id, None)
        self.node_compute_provenance.pop(node_id, None)
        self.node_cache_lineage.pop(node_id, None)
        self.node_execution_states.pop(node_id, None)
        self.node_execution_messages.pop(node_id, None)
        for tunnel_name in removed_tunnels:
            self.output_tunnels.pop(_tunnel_key(tunnel_name), None)
        self.connections = [
            connection
            for connection in self.connections
            if connection.source_id != node_id
            and connection.target_id != node_id
            and connection.tunnel_name not in removed_tunnels
        ]
        return True

    def node_has_graph_bindings(self, node_id: str) -> bool:
        """Return whether a node participates in any graph-level binding.

        Connections include both ordinary visible wires and tunnel-backed
        subscriber wires.  A tunnel declaration is itself a binding even when
        it currently has no subscribers, because moving that node would also
        move a named public output of the workflow.
        """
        if node_id not in self.nodes:
            return False
        return any(
            connection.source_id == node_id or connection.target_id == node_id
            for connection in self.connections
        ) or any(
            tunnel.source_id == node_id for tunnel in self.output_tunnels.values()
        )

    def node_has_output_use(self, node_id: str) -> bool:
        """Whether a node output currently feeds a wire or public tunnel."""

        if node_id not in self.nodes:
            return False
        return any(
            connection.source_id == node_id for connection in self.connections
        ) or any(
            tunnel.source_id == node_id for tunnel in self.output_tunnels.values()
        )

    def connect(
        self,
        source_id: str,
        target_id: str,
        target_port: int | None = None,
        source_port: int = 0,
        tunnel_name: str = "",
    ) -> ConnectionResult:
        if source_id not in self.nodes or target_id not in self.nodes:
            return ConnectionResult(False, "Cannot connect missing nodes.")
        if source_id == target_id:
            return ConnectionResult(False, "Cannot connect a node to itself.")

        target = self.nodes[target_id]
        if not target.has_input:
            return ConnectionResult(False, "That node does not accept an input.")
        source_ports = self.output_ports(source_id)
        if not 0 <= source_port < len(source_ports):
            return ConnectionResult(False, "That node does not have that output.")
        source_output_type = source_ports[source_port].output_type
        normal_source_output_type = (
            self._normal_output_type(source_id, source_port)
            if self.node_is_bypassed(source_id)
            else source_output_type
        )
        tunnel_name = _clean_tunnel_name(tunnel_name)
        if tunnel_name:
            tunnel = self.output_tunnel(tunnel_name)
            if tunnel is None:
                return ConnectionResult(False, f"Unknown tunnel '{tunnel_name}'.")
            if tunnel.source_id != source_id or tunnel.source_port != source_port:
                return ConnectionResult(
                    False,
                    (f"Tunnel '{tunnel.name}' is not assigned to that output port."),
                )
        if self._would_create_cycle(source_id, target_id):
            return ConnectionResult(False, "Cannot connect nodes in a cycle.")

        original_connections = list(self.connections)
        existing_targets = [
            existing for existing in self.connections if existing.target_id == target_id
        ]
        removed: tuple[GraphConnection, ...] = ()
        if self._node_accepts_multiple_inputs(target):
            maximum = self._max_inputs_for(target)
            port = self._target_port_for_connection(
                target,
                existing_targets,
                target_port,
                source_output_type,
            )
            if port is None:
                if target_port is not None:
                    expected_type = self._input_type_for_port(target, target_port)
                    return ConnectionResult(
                        False,
                        (
                            f"Cannot connect {source_output_type} output to "
                            f"{expected_type} input."
                        ),
                    )
                return ConnectionResult(
                    False,
                    f"That node already has {maximum} connected inputs.",
                )
            expected_type = self._input_type_for_port(target, port)
            if not self._types_compatible(normal_source_output_type, expected_type):
                return ConnectionResult(
                    False,
                    (
                        f"Cannot connect while {self.nodes[source_id].title} is "
                        f"bypassed: its normal {normal_source_output_type} output "
                        f"cannot feed this {expected_type} input."
                    ),
                )
            if port == 0 and self.node_is_bypassed(target_id):
                bypass_reason = self._bypass_consumer_block_reason(
                    target_id,
                    source_output_type,
                )
                if bypass_reason:
                    return ConnectionResult(False, bypass_reason)
            removed = tuple(
                existing
                for existing in existing_targets
                if existing.target_port == port
            )
            self.connections = [
                existing
                for existing in self.connections
                if not (
                    existing.target_id == target_id and existing.target_port == port
                )
            ]
        else:
            port = 0
            expected_type = self._input_type_for_port(target, port)
            if not self._types_compatible(
                source_output_type,
                expected_type,
            ) or not self._types_compatible(
                normal_source_output_type,
                expected_type,
            ):
                source_description = f"{source_output_type} output"
                if normal_source_output_type != source_output_type:
                    source_description += (
                        f" (normal output {normal_source_output_type})"
                    )
                return ConnectionResult(
                    False,
                    (
                        f"Cannot connect {source_description} to "
                        f"{expected_type} input."
                    ),
                )
            if self.node_is_bypassed(target_id):
                bypass_reason = self._bypass_consumer_block_reason(
                    target_id,
                    source_output_type,
                )
                if bypass_reason:
                    return ConnectionResult(False, bypass_reason)
            removed = tuple(existing_targets)
            self.connections = [
                existing
                for existing in self.connections
                if existing.target_id != target_id
            ]
        connection = GraphConnection(
            source_id,
            target_id,
            port,
            source_port,
            tunnel_name,
        )
        if connection in self.connections:
            return ConnectionResult(
                True,
                "Those nodes are already connected.",
                connection=connection,
            )
        self.connections.append(connection)
        try:
            self._validate_graph_type_invariants()
        except ValueError as exc:
            self.connections = original_connections
            return ConnectionResult(False, str(exc))
        return ConnectionResult(
            True,
            f"Connected input to tunnel '{tunnel_name}'."
            if tunnel_name
            else "Connected nodes.",
            removed,
            connection,
        )

    def add_output_tunnel(
        self,
        name: str,
        source_id: str,
        source_port: int = 0,
    ) -> OutputTunnel:
        tunnel = OutputTunnel(_clean_tunnel_name(name), source_id, int(source_port))
        self._validate_new_output_tunnel(tunnel)
        self.output_tunnels[_tunnel_key(tunnel.name)] = tunnel
        return tunnel

    def rename_output_tunnel(self, old_name: str, new_name: str) -> OutputTunnel:
        old_key = _tunnel_key(old_name)
        current = self.output_tunnels.get(old_key)
        if current is None:
            raise ValueError(f"Unknown tunnel '{_clean_tunnel_name(old_name)}'.")
        renamed = OutputTunnel(
            _clean_tunnel_name(new_name),
            current.source_id,
            current.source_port,
        )
        self._validate_new_output_tunnel(renamed, allow_replace_key=old_key)
        self.output_tunnels.pop(old_key, None)
        self.output_tunnels[_tunnel_key(renamed.name)] = renamed
        self.connections = [
            replace(connection, tunnel_name=renamed.name)
            if connection.tunnel_name == current.name
            else connection
            for connection in self.connections
        ]
        return renamed

    def reroute_output_tunnel(
        self,
        name: str,
        source_id: str,
        source_port: int = 0,
    ) -> OutputTunnel:
        """Move a tunnel and all of its subscribers to another output.

        The update is atomic: every existing subscriber must accept the new
        output without introducing a cycle.  If validation fails, both the
        tunnel declaration and its connections are restored unchanged.
        """
        rerouted = self.validate_output_tunnel_reroute(
            name,
            source_id,
            source_port,
        )
        key = _tunnel_key(name)
        current = self.output_tunnels[key]
        if rerouted == current:
            return current
        original_connections = list(self.connections)
        original_tunnels = dict(self.output_tunnels)
        try:
            self.output_tunnels[key] = rerouted
            self.connections = [
                replace(
                    connection,
                    source_id=rerouted.source_id,
                    source_port=rerouted.source_port,
                )
                if connection.tunnel_name == current.name
                else connection
                for connection in self.connections
            ]
            self._validate_graph_type_invariants()
        except Exception:
            self.connections = original_connections
            self.output_tunnels = original_tunnels
            raise
        return rerouted

    def splice_node_before_output_tunnel(
        self,
        name: str,
        inserted_node_id: str,
        *,
        inserted_input_port: int = 0,
        inserted_output_port: int = 0,
    ) -> OutputTunnelSpliceResult:
        """Insert one loose existing node immediately before a tunnel.

        The old tunnel source is connected to ``inserted_input_port`` and the
        named tunnel, including all of its subscribers, is then moved to
        ``inserted_output_port``.  Connecting the upstream edge first is
        intentional: type-preserving and dynamic-output nodes can only expose
        their authoritative output types and port count once their input is
        known.

        The graph update is atomic.  Any validation or reroute failure restores
        the original connections and tunnel declarations exactly.  Ordinary
        wires from the old tunnel source are not part of the reroute and remain
        untouched.
        """
        key = _tunnel_key(name)
        current = self.output_tunnels.get(key)
        if current is None:
            raise ValueError(f"Unknown tunnel '{_clean_tunnel_name(name)}'.")
        node = self.nodes.get(inserted_node_id)
        if node is None:
            raise ValueError(
                f"Cannot insert missing node {inserted_node_id!r} before "
                f"tunnel '{current.name}'."
            )
        if self.node_has_graph_bindings(inserted_node_id):
            raise ValueError(
                f"Cannot insert '{node.title}' before tunnel '{current.name}': "
                "disconnect the node from all wires and tunnels first."
            )

        input_port = self._validated_splice_port(
            inserted_input_port,
            label="input",
            tunnel_name=current.name,
        )
        output_port = self._validated_splice_port(
            inserted_output_port,
            label="output",
            tunnel_name=current.name,
        )
        input_count = self.input_port_count(inserted_node_id)
        if input_count <= 0:
            raise ValueError(
                f"Cannot insert '{node.title}' before tunnel '{current.name}': "
                "the node does not accept an input."
            )
        if input_port >= input_count:
            raise ValueError(
                f"Cannot insert '{node.title}' before tunnel '{current.name}': "
                f"input {input_port} does not exist; the node has "
                f"{input_count} input port(s)."
            )

        original_connections = list(self.connections)
        original_tunnels = dict(self.output_tunnels)
        try:
            connected = self.connect(
                current.source_id,
                inserted_node_id,
                target_port=input_port,
                source_port=current.source_port,
            )
            if not connected.success or connected.connection is None:
                raise ValueError(
                    f"Cannot insert '{node.title}' before tunnel "
                    f"'{current.name}': {connected.message}"
                )

            rerouted = self.reroute_output_tunnel(
                current.name,
                inserted_node_id,
                output_port,
            )
            subscribers = tuple(
                connection
                for connection in self.connections
                if connection.tunnel_name == rerouted.name
            )
            return OutputTunnelSpliceResult(
                previous_tunnel=current,
                tunnel=rerouted,
                upstream_connection=connected.connection,
                subscriber_connections=subscribers,
            )
        except Exception:
            self.connections = original_connections
            self.output_tunnels = original_tunnels
            raise

    def validate_output_tunnel_reroute(
        self,
        name: str,
        source_id: str,
        source_port: int = 0,
    ) -> OutputTunnel:
        """Return the proposed tunnel or raise without changing graph state."""
        key = _tunnel_key(name)
        current = self.output_tunnels.get(key)
        if current is None:
            raise ValueError(f"Unknown tunnel '{_clean_tunnel_name(name)}'.")
        rerouted = OutputTunnel(current.name, source_id, int(source_port))
        if rerouted == current:
            return current
        self._validate_new_output_tunnel(rerouted, allow_replace_key=key)

        source_type = self.output_ports(rerouted.source_id)[
            rerouted.source_port
        ].output_type
        normal_source_type = self._normal_output_type(
            rerouted.source_id,
            rerouted.source_port,
        )
        candidate_connections: list[GraphConnection] = []
        for connection in self.connections:
            if connection.tunnel_name != current.name:
                candidate_connections.append(connection)
                continue
            if rerouted.source_id == connection.target_id:
                raise ValueError(
                    f"Cannot reroute tunnel '{rerouted.name}': "
                    "Cannot connect a node to itself."
                )
            target = self.nodes[connection.target_id]
            expected_type = self._input_type_for_port(
                target,
                connection.target_port,
            )
            if not self._types_compatible(source_type, expected_type):
                raise ValueError(
                    f"Cannot reroute tunnel '{rerouted.name}': Cannot connect "
                    f"{source_type} output to {expected_type} input."
                )
            if not self._types_compatible(normal_source_type, expected_type):
                raise ValueError(
                    f"Cannot reroute tunnel '{rerouted.name}': Cannot connect "
                    f"normal {normal_source_type} output to {expected_type} "
                    "input; clearing Bypass must remain valid."
                )
            candidate_connections.append(
                replace(
                    connection,
                    source_id=rerouted.source_id,
                    source_port=rerouted.source_port,
                )
            )
        if self._connections_contain_cycle(candidate_connections):
            raise ValueError(
                f"Cannot reroute tunnel '{rerouted.name}': "
                "Cannot connect nodes in a cycle."
            )
        return rerouted

    def remove_output_tunnel(self, name: str) -> tuple[GraphConnection, ...]:
        key = _tunnel_key(name)
        tunnel = self.output_tunnels.pop(key, None)
        if tunnel is None:
            return ()
        removed = tuple(
            connection
            for connection in self.connections
            if connection.tunnel_name == tunnel.name
        )
        if removed:
            self.connections = [
                connection
                for connection in self.connections
                if connection not in removed
            ]
        return removed

    def connect_to_tunnel(
        self,
        name: str,
        target_id: str,
        target_port: int | None = None,
    ) -> ConnectionResult:
        tunnel = self.output_tunnel(name)
        if tunnel is None:
            return ConnectionResult(False, f"Unknown tunnel '{name}'.")
        return self.connect(
            tunnel.source_id,
            target_id,
            target_port,
            tunnel.source_port,
            tunnel.name,
        )

    def output_tunnel(self, name: str) -> OutputTunnel | None:
        return self.output_tunnels.get(_tunnel_key(name))

    def output_tunnel_for_port(
        self,
        source_id: str,
        source_port: int = 0,
    ) -> OutputTunnel | None:
        for tunnel in self.output_tunnels.values():
            if tunnel.source_id == source_id and tunnel.source_port == int(source_port):
                return tunnel
        return None

    def output_tunnel_list(self) -> tuple[OutputTunnel, ...]:
        return tuple(sorted(self.output_tunnels.values(), key=lambda item: item.name))

    def tunnel_connection_for_input(
        self,
        target_id: str,
        target_port: int = 0,
    ) -> GraphConnection | None:
        for connection in self.connections:
            if (
                connection.target_id == target_id
                and connection.target_port == int(target_port)
                and connection.tunnel_name
            ):
                return connection
        return None

    def compatible_output_tunnels(
        self,
        target_id: str,
        target_port: int = 0,
    ) -> tuple[OutputTunnel, ...]:
        target = self.nodes.get(target_id)
        if target is None or not target.has_input:
            return ()
        target_type = self._input_type_for_port(target, int(target_port))
        compatible: list[OutputTunnel] = []
        for tunnel in self.output_tunnel_list():
            if tunnel.source_id == target_id:
                continue
            source_ports = self.output_ports(tunnel.source_id)
            if not 0 <= tunnel.source_port < len(source_ports):
                continue
            source_type = source_ports[tunnel.source_port].output_type
            normal_source_type = self._normal_output_type(
                tunnel.source_id,
                tunnel.source_port,
            )
            if self._types_compatible(
                source_type,
                target_type,
            ) and self._types_compatible(normal_source_type, target_type):
                compatible.append(tunnel)
        return tuple(compatible)

    def disconnect(
        self,
        source_id: str,
        target_id: str,
        target_port: int | None = None,
    ) -> bool:
        before = len(self.connections)
        self.connections = [
            connection
            for connection in self.connections
            if not (
                connection.source_id == source_id
                and connection.target_id == target_id
                and (target_port is None or connection.target_port == int(target_port))
            )
        ]
        return len(self.connections) != before

    def trim_invalid_connections(self, node_id: str) -> tuple[GraphConnection, ...]:
        node = self.nodes.get(node_id)
        if node is None:
            return ()
        count = self.input_port_count(node_id)
        removed = tuple(
            connection
            for connection in self.connections
            if connection.target_id == node_id and connection.target_port >= count
        )
        if removed:
            self.connections = [
                connection
                for connection in self.connections
                if connection not in removed
            ]
        return removed

    def trim_invalid_output_connections(
        self, node_id: str
    ) -> tuple[GraphConnection, ...]:
        """Drop edges whose source port no longer exists on ``node_id``.

        Used when a dynamic multi-output node (e.g. Split Channels) produces
        fewer ports than before, so downstream wires to removed ports are
        cleaned up rather than silently falling back to port 0.
        """
        if node_id not in self.nodes:
            return ()
        count = len(self.output_ports(node_id))
        removed = tuple(
            connection
            for connection in self.connections
            if connection.source_id == node_id and connection.source_port >= count
        )
        removed_tunnels = tuple(
            tunnel
            for tunnel in self.output_tunnels.values()
            if tunnel.source_id == node_id and tunnel.source_port >= count
        )
        if removed_tunnels:
            removed_tunnel_names = {tunnel.name for tunnel in removed_tunnels}
            removed = removed + tuple(
                connection
                for connection in self.connections
                if connection.tunnel_name in removed_tunnel_names
                and connection not in removed
            )
            for tunnel in removed_tunnels:
                self.output_tunnels.pop(_tunnel_key(tunnel.name), None)
        if removed:
            self.connections = [
                connection
                for connection in self.connections
                if connection not in removed
            ]
        return removed

    def set_param(self, node_id: str, name: str, value: Any) -> None:
        node = self.nodes[node_id]
        if (
            node.operation_id == "imagej_auto_threshold"
            and name == "method"
            and value != node.params.get("method", "Default")
        ):
            raise ValueError(
                "ImageJ threshold method is fixed by the node: new nodes use "
                "Default and restored legacy Triangle nodes remain Triangle."
            )
        spec = next(
            (
                parameter
                for parameter in self.operation_spec(node.operation_id).parameters
                if parameter.name == name
            ),
            None,
        )
        if spec is None:
            operation_spec = self.operation_spec(node.operation_id)
            optional_spec = optional_persisted_parameter_spec(
                operation_spec,
                name,
            )
            if optional_spec is not None:
                validate_optional_persisted_parameter(
                    operation_spec,
                    optional_spec,
                    value,
                    context=f"Node {node_id!r} parameter",
                )
            elif not isinstance(name, str) or not name.startswith("_vipp_"):
                raise ValueError(f"Node {node_id!r} has no public parameter {name!r}.")
        else:
            validate_parameter_value(
                spec,
                value,
                context=f"Node {node_id!r} parameter",
            )
            if node.operation_id == "crop_stack" and name in {
                "z_start",
                "z_end",
            }:
                _operations._crop_margin_values(value, 0)
        node.params[name] = value
        if (node.operation_id, name) in {
            ("estimate_registration", "mode"),
            ("compare_images", "use_mask"),
            ("find_peaks", "use_mask"),
            ("detect_spots_per_frame", "mode"),
        }:
            self.trim_invalid_connections(node_id)

    def node_auto_recalculate(self, node_id: str) -> bool:
        node = self.nodes.get(node_id)
        if node is None or not self.is_manual_node(node_id):
            return False
        return bool(
            node.params.get(
                MANUAL_AUTO_RECALCULATE_PARAM,
                node.operation_id
                in _MANUAL_AUTO_RECALCULATE_DEFAULT_OPERATION_IDS,
            )
        )

    def set_node_auto_recalculate(self, node_id: str, enabled: bool) -> None:
        if node_id not in self.nodes or not self.is_manual_node(node_id):
            return
        self.nodes[node_id].params[MANUAL_AUTO_RECALCULATE_PARAM] = bool(enabled)

    def _validate_restored_connection(
        self,
        connection: GraphConnection,
        *,
        atomic_bypass_profile: bool = False,
    ) -> None:
        target = self.nodes[connection.target_id]
        if connection.source_id == connection.target_id:
            raise ValueError("Cannot restore a connection from a node to itself.")
        if connection.target_port < 0 or connection.source_port < 0:
            raise ValueError("Cannot restore a connection with a negative port.")
        if not target.has_input:
            raise ValueError(
                f"Cannot restore a connection to source node {connection.target_id!r}."
            )
        input_count = self.input_port_count(connection.target_id)
        if connection.target_port >= input_count:
            raise ValueError(
                f"Cannot restore connection to {connection.target_id!r} input "
                f"{connection.target_port}; node has {input_count} input port(s)."
            )
        source_ports = self.output_ports(connection.source_id)
        if connection.source_port >= len(source_ports):
            raise ValueError(
                f"Cannot restore connection from {connection.source_id!r} output "
                f"{connection.source_port}; node has {len(source_ports)} output "
                "port(s)."
            )
        source_type = source_ports[connection.source_port].output_type
        normal_source_type = (
            self._normal_output_type(connection.source_id, connection.source_port)
            if self.node_is_bypassed(connection.source_id)
            else source_type
        )
        target_type = self._input_type_for_port(target, connection.target_port)
        if atomic_bypass_profile and self.node_is_bypassed(connection.target_id):
            incompatible = False
        elif atomic_bypass_profile:
            incompatible = not self._types_compatible(source_type, target_type)
        else:
            incompatible = not self._types_compatible(
                source_type,
                target_type,
            ) or not self._types_compatible(normal_source_type, target_type)
        if incompatible and not self._scientific_output_lineage_is_unresolved(
            connection.source_id
        ):
            type_label = (
                source_type
                if normal_source_type == source_type
                else f"{source_type} (normal {normal_source_type})"
            )
            raise ValueError(
                f"Cannot restore {type_label} output to {target_type} input: "
                f"{connection.source_id!r} -> {connection.target_id!r}."
            )
        if connection.tunnel_name:
            tunnel = self.output_tunnel(connection.tunnel_name)
            if tunnel is None:
                raise ValueError(
                    f"Connection references unknown tunnel {connection.tunnel_name!r}."
                )
            if (
                tunnel.source_id != connection.source_id
                or tunnel.source_port != connection.source_port
            ):
                raise ValueError(
                    f"Connection tunnel {connection.tunnel_name!r} does not match "
                    "its declared source output."
                )

    def _ensure_dynamic_output_hints(
        self,
        connections: Iterable[GraphConnection],
        output_tunnels: Iterable[OutputTunnel],
    ) -> None:
        """Keep referenced dynamic ports available until source data is loaded."""
        required_counts: dict[str, int] = {}
        for item in (*tuple(connections), *tuple(output_tunnels)):
            source_id = item.source_id
            source_port = int(item.source_port)
            if source_id not in self.nodes or source_port < 0:
                continue
            required_counts[source_id] = max(
                required_counts.get(source_id, 0),
                source_port + 1,
            )
        for source_id, required in required_counts.items():
            node = self.nodes[source_id]
            spec = self.operation_spec(node.operation_id)
            if spec.output_factory is None:
                continue
            current = _dynamic_output_count_hint(node.params)
            if required > max(current or 0, DEFAULT_DYNAMIC_OUTPUT_PORTS):
                node.params[DYNAMIC_OUTPUT_COUNT_PARAM] = required

    def _cyclic_node_ids(self) -> tuple[str, ...]:
        return self._cyclic_node_ids_for_connections(self.connections)

    def _connections_contain_cycle(
        self,
        connections: Iterable[GraphConnection],
    ) -> bool:
        return bool(self._cyclic_node_ids_for_connections(connections))

    def _cyclic_node_ids_for_connections(
        self,
        connections: Iterable[GraphConnection],
    ) -> tuple[str, ...]:
        indegree = {node_id: 0 for node_id in self.nodes}
        downstream: dict[str, list[str]] = {node_id: [] for node_id in self.nodes}
        for connection in connections:
            indegree[connection.target_id] += 1
            downstream[connection.source_id].append(connection.target_id)
        ready = [node_id for node_id in self.nodes if indegree[node_id] == 0]
        visited: set[str] = set()
        while ready:
            node_id = ready.pop()
            visited.add(node_id)
            for target_id in downstream[node_id]:
                indegree[target_id] -= 1
                if indegree[target_id] == 0:
                    ready.append(target_id)
        return tuple(node_id for node_id in self.nodes if node_id not in visited)

    def _restore_output_tunnel(self, tunnel: OutputTunnel) -> None:
        restored = OutputTunnel(
            _clean_tunnel_name(tunnel.name),
            tunnel.source_id,
            tunnel.source_port,
        )
        self._validate_new_output_tunnel(restored)
        self.output_tunnels[_tunnel_key(restored.name)] = restored

    def _validate_new_output_tunnel(
        self,
        tunnel: OutputTunnel,
        *,
        allow_replace_key: str | None = None,
    ) -> None:
        if not tunnel.name:
            raise ValueError("Tunnel name cannot be blank.")
        key = _tunnel_key(tunnel.name)
        if key in self.output_tunnels and key != allow_replace_key:
            raise ValueError(f"Tunnel '{tunnel.name}' already exists.")
        if tunnel.source_id not in self.nodes:
            raise ValueError(
                f"Tunnel '{tunnel.name}' references missing source "
                f"{tunnel.source_id!r}."
            )
        source_ports = self.output_ports(tunnel.source_id)
        if not 0 <= tunnel.source_port < len(source_ports):
            raise ValueError(
                f"Tunnel '{tunnel.name}' references output {tunnel.source_port}, "
                f"but {tunnel.source_id!r} has {len(source_ports)} output port(s)."
            )
        for existing_key, existing in self.output_tunnels.items():
            if existing_key == allow_replace_key:
                continue
            if (
                existing.source_id == tunnel.source_id
                and existing.source_port == tunnel.source_port
            ):
                raise ValueError(
                    f"Output {tunnel.source_id!r} port {tunnel.source_port} "
                    f"already has tunnel '{existing.name}'."
                )

    @staticmethod
    def _validated_splice_port(
        value: int,
        *,
        label: str,
        tunnel_name: str,
    ) -> int:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError(
                f"Cannot insert before tunnel '{tunnel_name}': {label} port "
                "must be an integer."
            )
        port = int(value)
        if port < 0:
            raise ValueError(
                f"Cannot insert before tunnel '{tunnel_name}': {label} port "
                "cannot be negative."
            )
        return port

    def operation_spec(self, operation_id: str) -> OperationSpec:
        return NODE_LIBRARY_BY_ID[operation_id]

    def output_ports(self, node_id: str) -> tuple[OutputSpec, ...]:
        node = self.nodes.get(node_id)
        if node is None:
            return ()
        spec = self.operation_spec(node.operation_id)
        if spec.output_factory is not None:
            inferred = self._inferred_dynamic_output_count_for_node(node_id, spec)
            if inferred is None:
                count = len(self.node_outputs.get(node_id, ()))
                if count <= 0:
                    count = (
                        _dynamic_output_count_hint(node.params)
                        or DEFAULT_DYNAMIC_OUTPUT_PORTS
                    )
            else:
                count = inferred
            ports = spec.output_factory(count)
        else:
            ports = spec.output_ports
        if spec.id == "split_axis":
            ports = self._labeled_split_axis_ports(node_id, ports)
        if spec.id == "born_wolf_psf":
            ports = self._labeled_born_wolf_psf_ports(node_id, ports)
        return self._resolved_output_port_types(node_id, ports)

    def _normal_output_type(self, node_id: str, port_index: int) -> str:
        """Return the port type exposed when authored execution is Run."""

        node = self.nodes[node_id]
        spec = self.operation_spec(node.operation_id)
        ports = spec.output_ports
        if not 0 <= port_index < len(ports):
            return node.output_type
        if not spec.preserves_input_type:
            return ports[port_index].output_type
        primary = self._bypass_primary_connection(node_id)
        if primary is None:
            return ports[port_index].output_type
        source_ports = self.output_ports(primary.source_id)
        if not 0 <= primary.source_port < len(source_ports):
            return ports[port_index].output_type
        return source_ports[primary.source_port].output_type

    def inferred_dynamic_output_count(
        self,
        operation_id: str,
        source_id: str,
        source_port: int = 0,
        params: dict[str, Any] | None = None,
    ) -> int | None:
        spec = self.operation_spec(operation_id)
        if spec.output_factory is None:
            return None
        if operation_id == "split_channels":
            return self._split_channel_output_count(source_id, source_port)
        if operation_id == "split_axis":
            return self._split_axis_output_count(source_id, source_port, params or {})
        if operation_id == "born_wolf_psf":
            return self._born_wolf_psf_output_count(
                source_id,
                source_port,
                params or {},
            )
        return None

    def input_ports(self, node_id: str) -> tuple[InputSpec, ...]:
        node = self.nodes.get(node_id)
        if node is None or not node.has_input:
            return ()
        spec = self.operation_spec(node.operation_id)
        if node.operation_id in {
            "estimate_registration",
            "compare_images",
            "find_peaks",
            "detect_spots_per_frame",
        }:
            return spec.input_ports[: self._required_inputs_for(node)]
        if spec.inputs:
            return spec.input_ports
        count = self.input_port_count(node_id)
        input_type = node.input_type or "any"
        return tuple(
            InputSpec(f"input_{index + 1}", input_type, f"Input {index + 1}")
            for index in range(count)
        )

    def _resolved_output_port_types(
        self,
        node_id: str,
        ports: tuple[OutputSpec, ...],
    ) -> tuple[OutputSpec, ...]:
        spec = self.operation_spec(self.nodes[node_id].operation_id)
        node = self.nodes[node_id]
        if node.operation_id == "apply_transform":
            source = self._bypass_primary_connection(node_id)
            if source is not None:
                source_ports = self.output_ports(source.source_id)
                if 0 <= source.source_port < len(source_ports):
                    return (
                        replace(
                            ports[0],
                            output_type=source_ports[source.source_port].output_type,
                        ),
                        *ports[1:],
                    )
        resolve_primary_type = spec.preserves_input_type or (
            node.execution_mode == NODE_EXECUTION_BYPASS
            and spec.supports_bypass
            and len(ports) == 1
        )
        if not resolve_primary_type:
            return ports
        source = self._bypass_primary_connection(node_id)
        if source is None:
            if (
                node.execution_mode == NODE_EXECUTION_BYPASS
                and spec.supports_bypass
                and len(ports) == 1
            ):
                # A persisted bypass may temporarily lose its primary binding.
                # Its scientific output is then unresolved, not the operation's
                # normal declared output.  Propagate that uncertainty through
                # downstream bypass chains until a compatible source reconnects.
                return (replace(ports[0], output_type="any"),)
            return ports
        source_ports = self.output_ports(source.source_id)
        if not 0 <= source.source_port < len(source_ports):
            return ports
        output_type = source_ports[source.source_port].output_type
        return tuple(replace(port, output_type=output_type) for port in ports)

    def _inferred_dynamic_output_count_for_node(
        self,
        node_id: str,
        spec: OperationSpec,
    ) -> int | None:
        connections = self._input_connections(node_id)
        if not connections:
            return None
        source = connections[0]
        if spec.id == "split_channels":
            return self._split_channel_output_count(
                source.source_id,
                source.source_port,
            )
        if spec.id == "split_axis":
            node = self.nodes.get(node_id)
            return self._split_axis_output_count(
                source.source_id,
                source.source_port,
                self._public_params(node.params) if node is not None else {},
            )
        if spec.id == "born_wolf_psf":
            node = self.nodes.get(node_id)
            return self._born_wolf_psf_output_count(
                source.source_id,
                source.source_port,
                self._public_params(node.params) if node is not None else {},
            )
        return None

    def _split_channel_output_count(
        self,
        source_id: str,
        source_port: int,
    ) -> int | None:
        shape = self._resolved_output_shape(source_id, source_port)
        if not shape:
            return None
        state = self._resolved_output_state(source_id, source_port)
        axis = _strict_channel_axis_for_shape(shape, state)
        if axis is None:
            return 0
        try:
            return max(int(shape[axis]), 0)
        except (TypeError, ValueError, IndexError):
            return None

    def _split_axis_output_count(
        self,
        source_id: str,
        source_port: int,
        params: dict[str, Any],
    ) -> int | None:
        shape = self._resolved_output_shape(source_id, source_port)
        if not shape:
            return None
        axis = _split_axis_index_from_params(params, len(shape))
        try:
            return max(int(shape[axis]), 0)
        except (TypeError, ValueError, IndexError):
            return None

    def _born_wolf_psf_output_count(
        self,
        source_id: str,
        source_port: int,
        params: dict[str, Any],
    ) -> int | None:
        if not bool(params.get("auto_parameters", True)):
            return 1
        try:
            requested = int(params.get("channel", -1))
        except Exception:
            requested = -1
        if requested >= 0:
            return 1
        state = self._resolved_output_state(source_id, source_port)
        shape = self._resolved_output_shape(source_id, source_port)
        count = _state_channel_count(state, shape)
        return max(count, 1) if count is not None else None

    def _labeled_split_axis_ports(
        self,
        node_id: str,
        ports: tuple[OutputSpec, ...],
    ) -> tuple[OutputSpec, ...]:
        connections = self._input_connections(node_id)
        if not connections:
            return ports
        source = connections[0]
        shape = self._resolved_output_shape(source.source_id, source.source_port)
        if not shape:
            return ports
        node = self.nodes.get(node_id)
        axis_index = _split_axis_index_from_params(
            self._public_params(node.params) if node is not None else {},
            len(shape),
        )
        label = _split_axis_label(
            self._resolved_output_state(source.source_id, source.source_port),
            axis_index,
        )
        return tuple(
            replace(
                port,
                name=f"{label.lower()}_{index + 1}",
                title=f"{label} {index + 1}",
            )
            for index, port in enumerate(ports)
        )

    def _labeled_born_wolf_psf_ports(
        self,
        node_id: str,
        ports: tuple[OutputSpec, ...],
    ) -> tuple[OutputSpec, ...]:
        connections = self._input_connections(node_id)
        if not connections:
            return ports
        node = self.nodes.get(node_id)
        if node is None:
            return ports
        source = connections[0]
        state = self._resolved_output_state(source.source_id, source.source_port)
        channels = tuple(getattr(state, "channels", ()) or ())
        try:
            requested = int(node.params.get("channel", -1))
        except Exception:
            requested = -1
        labels = (
            [_born_wolf_psf_channel_label(channels, requested)]
            if requested >= 0
            else [
                _born_wolf_psf_channel_label(channels, index)
                for index in range(len(ports))
            ]
        )
        return tuple(
            replace(
                port,
                name=f"channel_{index + 1}_psf",
                title=f"{labels[index]} PSF",
            )
            for index, port in enumerate(ports)
            if index < len(labels)
        )

    def _resolved_output_shape(
        self,
        source_id: str,
        source_port: int,
    ) -> tuple[int, ...] | None:
        output = self._resolved_output(source_id, source_port)
        shape = getattr(output, "shape", None)
        if shape is None:
            state = self._resolved_output_state(source_id, source_port)
            shape = getattr(state, "shape", None)
        if shape is None:
            return None
        try:
            return tuple(int(size) for size in shape)
        except (TypeError, ValueError):
            return None

    def _resolved_output(self, source_id: str, source_port: int):
        outputs = self.node_outputs.get(source_id)
        if outputs:
            if 0 <= source_port < len(outputs):
                return outputs[source_port]
            return None
        return self.outputs.get(source_id)

    def _resolved_output_state(
        self, source_id: str, source_port: int
    ) -> ImageState | TableState | None:
        states = self.node_output_states.get(source_id)
        if states:
            if 0 <= source_port < len(states):
                return states[source_port]
            return None
        return self.output_states.get(source_id)

    def node_parameter_specs(self, node_id: str) -> tuple[ParameterSpec, ...]:
        node = self.nodes[node_id]
        return self.operation_spec(node.operation_id).parameters

    def input_data_for_node(self, node_id: str):
        connections = self._input_connections(node_id)
        if not connections:
            return None
        primary = connections[0]
        return self._resolved_output(primary.source_id, primary.source_port)

    def input_data_by_port_for_node(self, node_id: str) -> dict[int, Any]:
        return {
            int(connection.target_port): self._resolved_output(
                connection.source_id,
                connection.source_port,
            )
            for connection in self._input_connections(node_id)
        }

    def input_states_by_port_for_node(
        self,
        node_id: str,
    ) -> dict[int, ImageState | None]:
        """Return carried input metadata keyed by the target port index."""
        return {
            int(connection.target_port): self._resolved_output_state(
                connection.source_id,
                connection.source_port,
            )
            for connection in self._input_connections(node_id)
        }

    def input_state_for_node(self, node_id: str) -> ImageState | None:
        connections = self._input_connections(node_id)
        if not connections:
            return None
        primary = connections[0]
        return self._resolved_output_state(primary.source_id, primary.source_port)

    def parameter_visibility_context(
        self,
        node_id: str,
    ) -> ParameterVisibilityContext:
        """Return immutable-by-convention graph facts for parameter rendering."""
        node = self.nodes[node_id]
        port_names = tuple(port.name for port in self.input_ports(node_id))
        data_by_port: dict[str, Any] = {}
        state_by_port: dict[str, ImageState | None] = {}
        connected_ports: set[str] = set()
        for connection in self._input_connections(node_id):
            if not 0 <= connection.target_port < len(port_names):
                continue
            port_name = port_names[connection.target_port]
            connected_ports.add(port_name)
            data_by_port[port_name] = self._resolved_output(
                connection.source_id,
                connection.source_port,
            )
            state = self._resolved_output_state(
                connection.source_id,
                connection.source_port,
            )
            state_by_port[port_name] = state if isinstance(state, ImageState) else None
        used_output_ports = {
            int(connection.source_port)
            for connection in self.connections
            if connection.source_id == node_id
        }
        used_output_ports.update(
            int(tunnel.source_port)
            for tunnel in self.output_tunnels.values()
            if tunnel.source_id == node_id
        )
        return ParameterVisibilityContext(
            operation_id=node.operation_id,
            parameter_values=dict(node.params),
            input_data_by_port=data_by_port,
            input_state_by_port=state_by_port,
            declared_input_ports=port_names,
            connected_input_ports=frozenset(connected_ports),
            used_output_ports=frozenset(used_output_ports),
        )

    def is_manual_node(self, node_id: str) -> bool:
        node = self.nodes.get(node_id)
        if node is None or self.node_is_bypassed(node_id):
            return False
        return self.operation_spec(node.operation_id).execution_policy == "manual"

    def node_is_bypassed(self, node_id: str) -> bool:
        """Whether ``node_id`` is authored to forward its exact input."""

        node = self.nodes.get(node_id)
        return bool(
            node is not None and node.execution_mode == NODE_EXECUTION_BYPASS
        )

    def node_bypass_block_reason(self, node_id: str) -> str:
        """Explain why the live graph cannot safely splice ``node_id``.

        The operation schema establishes only candidacy.  A live bypass also
        needs a connected primary input (target port 0), one resolved output,
        and an exact upstream output type that every current consumer accepts.
        Secondary inputs are deliberately irrelevant to this scientific path.
        """

        reason = self._direct_bypass_block_reason(node_id)
        if reason or self.node_is_bypassed(node_id):
            return reason

        # A locally compatible splice may still change the effective type seen
        # through an already-bypassed downstream chain.  Model the candidate
        # mode without publishing it so inspector preflight agrees with the
        # atomic validation performed by ``set_node_execution_mode``.
        node = self.nodes[node_id]
        previous = node.execution_mode
        node.execution_mode = NODE_EXECUTION_BYPASS
        try:
            for candidate_id in self.topological_order():
                if not self.node_is_bypassed(candidate_id):
                    continue
                candidate_reason = self._direct_bypass_block_reason(candidate_id)
                if candidate_reason:
                    if self._bypass_primary_connection(candidate_id) is None:
                        # Existing disconnected bypasses are a permitted editing
                        # state and remain unresolved until explicitly rebound.
                        continue
                    if candidate_id == node_id:
                        return candidate_reason
                    return (
                        f"Bypassing {node.title} would invalidate the existing "
                        f"Bypass on {self.nodes[candidate_id].title}: "
                        f"{candidate_reason}"
                    )
            graph_reason = self._graph_type_invariant_reason()
            if graph_reason:
                return (
                    f"Bypassing {node.title} would make the graph unsafe: "
                    f"{graph_reason}"
                )
        finally:
            node.execution_mode = previous
        return ""

    def _direct_bypass_block_reason(self, node_id: str) -> str:
        """Validate one splice against the graph's current effective types."""

        node = self.nodes.get(node_id)
        if node is None:
            return f"Unknown node {node_id!r}."
        operation = self.operation_spec(node.operation_id)
        primary_spec = operation.bypass_primary_input
        if primary_spec is None:
            if operation.materializes_table_from_non_table:
                primary = operation.input_ports[0]
                return (
                    f"{node.title} materializes a table from "
                    f"{primary.input_type} data and cannot be bypassed."
                )
            return (
                f"{node.title} is a source, writer, or multi-output boundary "
                "and cannot be bypassed."
            )
        if len(operation.output_ports) != 1:
            return f"{node.title} does not have exactly one output."
        primary = self._bypass_primary_connection(node_id)
        if primary is None:
            return (
                f"Connect {node.title}'s primary input ({primary_spec.label}) "
                "before bypassing it."
            )
        source_ports = self.output_ports(primary.source_id)
        if not 0 <= primary.source_port < len(source_ports):
            return f"{node.title}'s primary input references an unavailable output."
        forwarded_type = source_ports[primary.source_port].output_type
        return self._bypass_consumer_block_reason(node_id, forwarded_type)

    def _bypass_consumer_block_reason(
        self,
        node_id: str,
        forwarded_type: str,
    ) -> str:
        """Validate one prospective exact type against current consumers."""

        node = self.nodes[node_id]
        operation = self.operation_spec(node.operation_id)
        normal_type = (
            forwarded_type
            if operation.preserves_input_type
            else self._normal_output_type(node_id, 0)
        )
        for connection in self.connections:
            if connection.source_id != node_id or connection.source_port != 0:
                continue
            target = self.nodes.get(connection.target_id)
            if target is None:
                return f"{node.title} has a downstream connection to a missing node."
            target_type = self._input_type_for_port(target, connection.target_port)
            if not self._types_compatible(forwarded_type, target_type):
                return (
                    f"Bypassing {node.title} would forward {forwarded_type} data, "
                    f"but {target.title} input {connection.target_port + 1} "
                    f"requires {target_type}."
                )
            if not self._types_compatible(normal_type, target_type):
                return (
                    f"{target.title} input {connection.target_port + 1} would "
                    f"reject {node.title}'s normal {normal_type} output, so this "
                    "connection would make Bypass impossible to clear safely."
                )
        return ""

    def node_supports_bypass(self, node_id: str) -> bool:
        """Whether the current graph can safely splice ``node_id`` now."""

        return not self.node_bypass_block_reason(node_id)

    def _validate_bypass_graph(
        self,
        node_id: str,
        *,
        allow_disconnected: bool = False,
    ) -> None:
        reason = self.node_bypass_block_reason(node_id)
        if not reason:
            return
        if allow_disconnected and self._scientific_output_lineage_is_unresolved(
            node_id
        ):
            return
        raise ValueError(reason)

    def _validate_all_bypass_graphs(self) -> None:
        """Fail when any authored splice is incompatible with current lineage."""

        for candidate_id in self.topological_order():
            if self.node_is_bypassed(candidate_id):
                self._validate_bypass_graph(
                    candidate_id,
                    allow_disconnected=True,
                )

    def _current_connection_type_block_reason(self) -> str:
        """Return the first incompatible effective edge in the live graph."""

        for connection in self.connections:
            source = self.nodes.get(connection.source_id)
            target = self.nodes.get(connection.target_id)
            if source is None or target is None:
                return "A connection references a missing node."
            source_ports = self.output_ports(connection.source_id)
            if not 0 <= connection.source_port < len(source_ports):
                return (
                    f"{source.title} output {connection.source_port + 1} "
                    "is unavailable."
                )
            source_type = source_ports[connection.source_port].output_type
            target_type = self._input_type_for_port(target, connection.target_port)
            if not self._types_compatible(source_type, target_type):
                if self._scientific_output_lineage_is_unresolved(
                    connection.source_id
                ):
                    # Loose/disconnected nodes are an intentional graph-editing
                    # state.  Their concrete propagated type is checked when a
                    # required upstream edge is rebound.
                    continue
                return (
                    f"{source.title} exposes {source_type} data, but {target.title} "
                    f"input {connection.target_port + 1} requires {target_type}."
                )
        return ""

    def _scientific_output_lineage_is_unresolved(
        self,
        node_id: str,
        _visited: set[str] | None = None,
    ) -> bool:
        """Whether an output depends on a currently unbound required input."""

        node = self.nodes.get(node_id)
        if node is None:
            return True
        operation = self.operation_spec(node.operation_id)
        if not operation.has_input:
            return False
        visited = set() if _visited is None else set(_visited)
        if node_id in visited:
            return True
        visited.add(node_id)
        required = self._required_input_connections(node_id)
        if required is None:
            return True
        return any(
            self._scientific_output_lineage_is_unresolved(
                connection.source_id,
                visited,
            )
            for connection in required
        )

    def _graph_type_invariant_reason(self) -> str:
        """Validate effective types and one-step clearability of live splices."""

        current_reason = self._current_connection_type_block_reason()
        if current_reason:
            return current_reason
        for node_id in self.topological_order():
            if not self.node_is_bypassed(node_id):
                continue
            if self._bypass_forwarding_is_unresolved(node_id):
                # Persisted disconnected bypasses are a deliberate editing
                # state.  Their forwarded type remains unresolved until an
                # atomic reconnect makes the lineage concrete again.
                continue
            node = self.nodes[node_id]
            previous = node.execution_mode
            node.execution_mode = NODE_EXECUTION_RUN
            try:
                reason = self._current_connection_type_block_reason()
            finally:
                node.execution_mode = previous
            if reason:
                return (
                    f"Clearing Bypass on {node.title} would make a connection "
                    f"incompatible: {reason}"
                )
        return ""

    def _bypass_forwarding_is_unresolved(
        self,
        node_id: str,
        _visited: set[str] | None = None,
    ) -> bool:
        """Whether a bypass chain currently has no bound primary root."""

        if not self.node_is_bypassed(node_id):
            return False
        visited = set() if _visited is None else set(_visited)
        if node_id in visited:
            return True
        visited.add(node_id)
        primary = self._bypass_primary_connection(node_id)
        if primary is None:
            return True
        if not self.node_is_bypassed(primary.source_id):
            return False
        return self._bypass_forwarding_is_unresolved(primary.source_id, visited)

    def _validate_graph_type_invariants(self) -> None:
        """Fail closed unless all exact splices and edge types are reversible."""

        self._validate_all_bypass_graphs()
        reason = self._graph_type_invariant_reason()
        if reason:
            raise ValueError(reason)

    def _validate_atomic_bypass_profile(self) -> None:
        """Validate one detached batch profile as an inseparable mode set."""

        for node_id in self.topological_order():
            if not self.node_is_bypassed(node_id):
                continue
            node = self.nodes[node_id]
            operation = self.operation_spec(node.operation_id)
            validate_node_execution_mode(
                operation,
                node.execution_mode,
                context=f"Atomic batch node {node_id!r}",
            )
            if self._bypass_primary_connection(node_id) is None:
                raise ValueError(
                    f"Atomic batch Bypass for {node.title} requires connected "
                    "primary input port 0."
                )
            if len(self.output_ports(node_id)) != 1:
                raise ValueError(
                    f"Atomic batch Bypass for {node.title} requires one output."
                )
        for connection in self.connections:
            if self.node_is_bypassed(connection.target_id):
                # Port 0 is the contracted splice edge; secondary ports are
                # presentation-only.  Neither participates in final science.
                continue
            source = self.nodes[connection.source_id]
            target = self.nodes[connection.target_id]
            source_ports = self.output_ports(connection.source_id)
            if not 0 <= connection.source_port < len(source_ports):
                raise ValueError(
                    f"Atomic batch profile references unavailable output "
                    f"{connection.source_port + 1} on {source.title}."
                )
            source_type = source_ports[connection.source_port].output_type
            target_type = self._input_type_for_port(target, connection.target_port)
            if not self._types_compatible(source_type, target_type):
                raise ValueError(
                    f"Atomic batch profile forwards {source_type} data from "
                    f"{source.title}, but {target.title} input "
                    f"{connection.target_port + 1} requires {target_type}."
                )

    def set_node_execution_mode(self, node_id: str, mode: object) -> bool:
        """Set reviewed authored Run/Bypass intent and invalidate its branch."""

        try:
            node = self.nodes[node_id]
        except KeyError as exc:
            raise KeyError(f"Unknown node {node_id!r}.") from exc
        normalized = validate_node_execution_mode(
            self.operation_spec(node.operation_id),
            mode,
            context=f"Node {node_id!r}",
        )
        if normalized == node.execution_mode:
            return False
        if normalized == NODE_EXECUTION_BYPASS:
            self._validate_bypass_graph(node_id)
        previous = node.execution_mode
        node.execution_mode = normalized
        try:
            self._validate_graph_type_invariants()
        except ValueError as exc:
            node.execution_mode = previous
            action = (
                "Clearing Bypass on"
                if previous == NODE_EXECUTION_BYPASS
                else "Bypassing"
            )
            raise ValueError(f"{action} {node.title} is unsafe: {exc}") from exc
        affected = self.descendants_inclusive({node_id})
        self.completed_node_ids.difference_update(affected)
        for affected_node_id in affected:
            self.node_compute_provenance.pop(affected_node_id, None)
            self.node_cache_lineage.pop(affected_node_id, None)
        self.mark_nodes_stale(
            affected,
            message=(
                f"'{node.title}' execution changed to "
                f"{normalized.capitalize()}. Recalculate to refresh this branch."
            ),
        )
        return True

    def restore_node_execution_mode(self, node_id: str, mode: object) -> bool:
        """Materialize trusted persisted mode intent during disconnected staging.

        Unlike the user-facing setter, this permits a validated Bypass intent
        while its primary input lineage is temporarily unbound (for graph
        restore, fragment paste, duplicate, or undo staging).  Any connected
        graph still has to satisfy the full effective-type and one-step-clear
        invariants atomically.  Callers must not use this to bypass interactive
        eligibility checks.
        """

        return bool(self.restore_node_execution_modes({node_id: mode}))

    def restore_node_execution_modes(
        self,
        modes: Mapping[str, object],
    ) -> frozenset[str]:
        """Atomically materialize multiple trusted persisted mode intents.

        Validation occurs once against the completed staged profile, avoiding
        order-dependent transient failures while a pasted fragment is loose.
        The returned IDs are exactly those whose mode changed.
        """

        if not isinstance(modes, Mapping):
            raise TypeError("Restored node execution modes must be a mapping.")
        normalized_modes: dict[str, str] = {}
        for raw_node_id, mode in modes.items():
            node_id = str(raw_node_id).strip()
            if not node_id or node_id not in self.nodes:
                raise KeyError(f"Unknown node {node_id!r}.")
            node = self.nodes[node_id]
            normalized_modes[node_id] = validate_node_execution_mode(
                self.operation_spec(node.operation_id),
                mode,
                context=f"Restored node {node_id!r}",
            )
        changed = frozenset(
            node_id
            for node_id, mode in normalized_modes.items()
            if self.nodes[node_id].execution_mode != mode
        )
        if not changed:
            return frozenset()
        previous = {
            node_id: self.nodes[node_id].execution_mode for node_id in changed
        }
        for node_id in changed:
            self.nodes[node_id].execution_mode = normalized_modes[node_id]
        try:
            self._validate_graph_type_invariants()
        except ValueError:
            for node_id, mode in previous.items():
                self.nodes[node_id].execution_mode = mode
            raise
        affected = self.descendants_inclusive(changed)
        self.completed_node_ids.difference_update(affected)
        for affected_node_id in affected:
            self.node_compute_provenance.pop(affected_node_id, None)
            self.node_cache_lineage.pop(affected_node_id, None)
        self.mark_nodes_stale(
            affected,
            message=(
                "Restored node execution modes changed. Recalculate to refresh "
                "this branch."
            ),
        )
        return changed

    def apply_atomic_node_execution_profile(
        self,
        modes: Mapping[str, object],
    ) -> frozenset[str]:
        """Apply a detached batch mode profile and validate only its final graph.

        This is intentionally not an interactive setter.  The whole profile is
        reset as one unit, so intermediate modes and individual checkbox
        clearability are outside its contract.
        """

        if not isinstance(modes, Mapping):
            raise TypeError("Atomic node execution profile must be a mapping.")
        normalized_modes: dict[str, str] = {}
        for raw_node_id, mode in modes.items():
            node_id = str(raw_node_id).strip()
            if not node_id or node_id not in self.nodes:
                raise KeyError(f"Unknown node {node_id!r}.")
            node = self.nodes[node_id]
            normalized_modes[node_id] = validate_node_execution_mode(
                self.operation_spec(node.operation_id),
                mode,
                context=f"Atomic batch node {node_id!r}",
            )
        changed = frozenset(
            node_id
            for node_id, mode in normalized_modes.items()
            if self.nodes[node_id].execution_mode != mode
        )
        if not changed:
            self._validate_atomic_bypass_profile()
            return frozenset()
        previous = {
            node_id: self.nodes[node_id].execution_mode for node_id in changed
        }
        for node_id in changed:
            self.nodes[node_id].execution_mode = normalized_modes[node_id]
        try:
            self._validate_atomic_bypass_profile()
        except ValueError:
            for node_id, mode in previous.items():
                self.nodes[node_id].execution_mode = mode
            raise
        return changed

    def bypass_node_results(
        self,
        node_id: str,
        inputs: tuple[Any, ...] | None = None,
        input_states: tuple[ImageState | TableState | None, ...] | None = None,
    ) -> list[tuple[Any, ImageState | TableState | None]]:
        """Alias one exact input value/state to an approved bypass output."""

        node = self.nodes[node_id]
        spec = self.operation_spec(node.operation_id)
        validate_node_execution_mode(
            spec,
            node.execution_mode,
            context=f"Node {node_id!r}",
        )
        if node.execution_mode != NODE_EXECUTION_BYPASS:
            raise ValueError(f"Node {node_id!r} is not bypassed.")
        primary = self._bypass_primary_connection(node_id)
        if primary is None or len(self.output_ports(node_id)) != 1:
            raise ValueError(
                f"Bypassed node {node_id!r} requires connected primary input "
                "port 0 and exactly one output."
            )
        if inputs is None:
            values = self.node_outputs.get(primary.source_id, ())
            states = self.node_output_states.get(primary.source_id, ())
            if primary.source_port >= len(values):
                return [(None, None)]
            primary_value = values[primary.source_port]
            primary_state = (
                states[primary.source_port]
                if primary.source_port < len(states)
                else None
            )
        else:
            inputs = tuple(inputs)
            connections = self._input_connections(node_id)
            primary_index = next(
                (
                    index
                    for index, connection in enumerate(connections)
                    if connection.target_port == 0
                ),
                None,
            )
            if len(inputs) == 1:
                primary_index = 0
            if primary_index is None or primary_index >= len(inputs):
                raise ValueError(
                    f"Bypassed node {node_id!r} did not receive primary input port 0."
                )
            primary_value = inputs[primary_index]
            if input_states is None:
                primary_state = None
            else:
                input_states = tuple(input_states)
                if len(input_states) not in {1, len(inputs)}:
                    raise ValueError(
                        f"Bypassed node {node_id!r} received mismatched input states."
                    )
                state_index = 0 if len(input_states) == 1 else primary_index
                primary_state = input_states[state_index]
        return [(primary_value, primary_state)]

    def prepare_bypass_call(
        self,
        node_id: str,
        inputs: tuple[Any, ...] | None = None,
        input_states: tuple[ImageState | TableState | None, ...] | None = None,
    ) -> PreparedNodeCall:
        """Describe an approved alias without validating inactive parameters."""

        node = self.nodes[node_id]
        spec = self.operation_spec(node.operation_id)
        validate_node_execution_mode(
            spec,
            node.execution_mode,
            context=f"Node {node_id!r}",
        )
        if node.execution_mode != NODE_EXECUTION_BYPASS:
            raise ValueError(f"Node {node_id!r} is not bypassed.")
        primary = self._bypass_primary_connection(node_id)
        if primary is None or len(self.output_ports(node_id)) != 1:
            raise ValueError(
                f"Bypassed node {node_id!r} requires connected primary input "
                "port 0 and exactly one output."
            )
        if inputs is None:
            results = self.bypass_node_results(node_id)
            primary_input = results[0][0]
            primary_state = results[0][1]
        else:
            results = self.bypass_node_results(
                node_id,
                tuple(inputs),
                None if input_states is None else tuple(input_states),
            )
            primary_input = results[0][0]
            primary_state = results[0][1]
        return PreparedNodeCall(
            node_id=node_id,
            operation_id=node.operation_id,
            cpu_function=_bypass_identity,
            inputs=(primary_input,),
            input_states=(primary_state,),
            kwargs={},
            multiple_inputs=False,
            output_port_count=1,
        )

    def manual_node_ids(self) -> set[str]:
        return {node_id for node_id in self.nodes if self.is_manual_node(node_id)}

    def auto_recalculate_node_ids(self) -> set[str]:
        return {
            node_id
            for node_id in self.manual_node_ids()
            if self.node_auto_recalculate(node_id)
        }

    def set_node_execution_error(self, node_id: str | None, message: str) -> None:
        if node_id is None or node_id not in self.nodes:
            return
        self.node_execution_states[node_id] = EXECUTION_ERROR
        self.node_execution_messages[node_id] = str(message)

    def mark_manual_descendants_stale(self, node_ids: Iterable[str]) -> set[str]:
        """Mark stale manual barriers and their waiting descendants."""
        affected = self.descendants_inclusive(node_ids)
        affected_manual_nodes = self.manual_node_ids() & affected
        barriers, blocked = self._manual_barrier_partition(
            affected,
            affected_manual_nodes,
        )
        for node_id in affected_manual_nodes:
            self.completed_node_ids.discard(node_id)
        for node_id in barriers:
            if self._has_cached_output(node_id):
                self.node_execution_states[node_id] = EXECUTION_STALE
                self.node_execution_messages[node_id] = (
                    "Upstream data or parameters changed. Recalculate to refresh "
                    "this cached result."
                )
            else:
                self.node_execution_states[node_id] = EXECUTION_NOT_CALCULATED
                self.node_execution_messages[node_id] = (
                    "This manual node has no result yet."
                )
        self._mark_nodes_blocked_by_manual_barrier(blocked)
        return barriers | blocked

    def mark_nodes_stale(
        self,
        node_ids: Iterable[str],
        *,
        message: str,
    ) -> set[str]:
        """Mark explicit automatic or manual nodes stale without clearing outputs."""
        stale_node_ids = {node_id for node_id in node_ids if node_id in self.nodes}
        for node_id in stale_node_ids:
            self.completed_node_ids.discard(node_id)
            self.node_execution_states[node_id] = EXECUTION_STALE
            self.node_execution_messages[node_id] = str(message)
        return stale_node_ids

    def mark_nodes_blocked(
        self,
        node_ids: Iterable[str],
        *,
        message: str | None = None,
    ) -> set[str]:
        """Mark nodes as waiting on an upstream execution frontier.

        Existing outputs and completion records are retained so callers can
        continue to present the last coherent result while making it clear
        that the node is not the actionable source of the stale branch.
        """
        blocked_node_ids = {node_id for node_id in node_ids if node_id in self.nodes}
        for node_id in blocked_node_ids:
            self.node_execution_states[node_id] = EXECUTION_BLOCKED
            if message is not None:
                self.node_execution_messages[node_id] = str(message)
            elif self._has_cached_output(node_id):
                self.node_execution_messages[node_id] = (
                    "Downstream result is stale; waiting for an upstream manual "
                    "node to be recalculated. The last coherent cached result "
                    "is retained."
                )
            else:
                self.node_execution_messages[node_id] = (
                    "Downstream result is unavailable; waiting for an upstream "
                    "manual node to be calculated."
                )
        return blocked_node_ids

    def _has_cached_output(self, node_id: str) -> bool:
        if self.outputs.get(node_id) is not None:
            return True
        return any(output is not None for output in self.node_outputs.get(node_id, ()))

    def _manual_nodes_to_skip(
        self,
        candidates: Iterable[str],
        manual_mode: str,
        manual_node_ids: Iterable[str] | None,
    ) -> set[str]:
        if manual_mode not in {MANUAL_RUN_CALCULATE, MANUAL_RUN_SKIP}:
            raise ValueError(f"Unknown manual execution mode: {manual_mode!r}.")
        manual_nodes = self.manual_node_ids() & set(candidates)
        if manual_mode == MANUAL_RUN_SKIP:
            selected = set(manual_node_ids or ())
            return manual_nodes - selected
        if manual_node_ids is None:
            return set()
        return manual_nodes - set(manual_node_ids)

    def _manual_barrier_partition(
        self,
        candidates: Iterable[str],
        skipped_manual_nodes: Iterable[str],
    ) -> tuple[set[str], set[str]]:
        """Return first skipped barriers and all descendants waiting on them."""
        candidate_set = set(candidates)
        skipped = set(skipped_manual_nodes) & candidate_set
        barriers: set[str] = set()
        blocked: set[str] = set()
        for node_id in self.topological_order():
            if node_id not in skipped or node_id in blocked:
                continue
            barriers.add(node_id)
            blocked.update(
                (self.descendants_inclusive({node_id}) & candidate_set) - {node_id}
            )
        return barriers, blocked

    def plan_execution(
        self,
        dirty_node_ids: Iterable[str] | None = None,
        *,
        manual_mode: str = MANUAL_RUN_CALCULATE,
        manual_node_ids: Iterable[str] | None = None,
        target_node_ids: Iterable[str] | None = None,
    ) -> PipelineExecutionPlan:
        """Plan runnable nodes and manual barriers without mutating caches."""
        targets = (
            None
            if target_node_ids is None
            else {node_id for node_id in target_node_ids if node_id in self.nodes}
        )
        if targets == set():
            return PipelineExecutionPlan(
                dirty_node_ids=frozenset(),
                candidate_node_ids=frozenset(),
                barrier_node_ids=frozenset(),
                blocked_node_ids=frozenset(),
                runnable_node_ids=frozenset(),
                target_node_ids=frozenset(),
            )
        required_nodes = None if targets is None else self.ancestors_inclusive(targets)
        requested_dirty_node_ids = (
            targets if dirty_node_ids is None and targets else dirty_node_ids
        )
        requested_dirty_nodes = (
            None
            if requested_dirty_node_ids is None
            else {
                node_id
                for node_id in requested_dirty_node_ids
                if node_id in self.nodes
            }
        )
        dirty_nodes = self._validated_dirty_nodes(
            requested_dirty_nodes,
            candidate_node_ids=required_nodes,
        )
        if dirty_nodes is None:
            candidates = set(self.nodes)
        else:
            # ``_validated_dirty_nodes`` also adds pruned upstream caches that
            # must be recomputed to supply the requested dirty branch.  Those
            # are support nodes, not new scientific dirty roots: expanding all
            # of their descendants would incorrectly stale an unchanged cached
            # sibling (and its merge) in Low-memory mode.
            requested_descendants = self.descendants_inclusive(
                requested_dirty_nodes or (),
            )
            if required_nodes is not None:
                requested_descendants.intersection_update(required_nodes)
            support_nodes = dirty_nodes - (requested_dirty_nodes or set())
            candidates = requested_descendants | support_nodes
        if required_nodes is not None:
            candidates.intersection_update(required_nodes)
        # A presentation sink has no kernel, outputs, compute provenance or
        # reusable scientific cache. Its upstream results are reviewed by the
        # application; including it in execution would invent a pseudo-result.
        candidates.intersection_update(self.scientific_node_ids())
        candidates = self._nodes_with_available_input_chains(candidates)
        skipped = self._manual_nodes_to_skip(
            candidates,
            manual_mode,
            manual_node_ids,
        )
        barriers, blocked = self._manual_barrier_partition(candidates, skipped)
        return PipelineExecutionPlan(
            dirty_node_ids=(None if dirty_nodes is None else frozenset(dirty_nodes)),
            candidate_node_ids=frozenset(candidates),
            barrier_node_ids=frozenset(barriers),
            blocked_node_ids=frozenset(blocked),
            runnable_node_ids=frozenset(candidates - barriers - blocked),
            target_node_ids=(None if targets is None else frozenset(targets)),
        )

    def _has_required_input_connections(self, node_id: str) -> bool:
        """Return whether a node has every structurally required input edge."""

        return self._required_input_connections(node_id) is not None

    def _required_input_connections(
        self,
        node_id: str,
    ) -> tuple[GraphConnection, ...] | None:
        """Return the ordered required edges, or ``None`` when incomplete."""

        node = self.nodes[node_id]
        if not self.operation_spec(node.operation_id).has_input:
            return ()
        connections = self._input_connections(node_id)
        if not connections:
            return None
        if self.node_is_bypassed(node_id):
            primary = self._bypass_primary_connection(node_id)
            return None if primary is None else (primary,)
        if not self._node_accepts_multiple_inputs(node):
            return (connections[0],)
        connected_ports = {
            connection.target_port: connection for connection in connections
        }
        required = self._required_inputs_for(node)
        if any(port not in connected_ports for port in range(required)):
            return None
        return tuple(connected_ports[port] for port in range(required))

    def _nodes_with_available_input_chains(
        self,
        candidate_node_ids: Iterable[str],
    ) -> set[str]:
        """Exclude fragments whose upstream chain cannot produce a value.

        A node with an immediate input edge is not necessarily executable: that
        edge may begin at another loose processing node. Incremental execution
        may still consume a completed cached node outside the candidate set.
        """

        candidates = set(candidate_node_ids) & set(self.nodes)
        available = {
            node_id
            for node_id in set(self.nodes) - candidates
            if node_id in self.completed_node_ids and self._has_cached_output(node_id)
        }
        runnable: set[str] = set()
        for node_id in self.topological_order():
            if node_id not in candidates:
                continue
            connections = self._required_input_connections(node_id)
            if connections is None:
                continue
            if connections and any(
                connection.source_id not in available
                for connection in connections
            ):
                continue
            runnable.add(node_id)
            available.add(node_id)
        return runnable

    def _mark_nodes_blocked_by_manual_barrier(
        self,
        node_ids: Iterable[str],
    ) -> None:
        """Mark downstream nodes as stale but non-actionable at this frontier."""
        self.mark_nodes_blocked(node_ids)

    def _mark_skipped_manual_node(self, node_id: str, *, dirty: bool) -> bool:
        """Return whether a skipped manual node can satisfy downstream inputs."""
        has_cached_output = self._has_cached_output(node_id)
        if has_cached_output:
            self.node_execution_states[node_id] = (
                EXECUTION_STALE
                if dirty
                else self.node_execution_states.get(
                    node_id,
                    EXECUTION_READY,
                )
            )
            if self.node_execution_states[node_id] == EXECUTION_STALE:
                self.node_execution_messages[node_id] = (
                    "Cached result is stale. Recalculate to refresh this node "
                    "and resume downstream nodes."
                )
            else:
                self.node_execution_messages[node_id] = ""
            return self.node_execution_states[node_id] == EXECUTION_READY
        self.node_execution_states[node_id] = EXECUTION_NOT_CALCULATED
        self.node_execution_messages[node_id] = (
            "Click Calculate to produce this result."
        )
        return False

    @staticmethod
    def _public_params(params: dict[str, Any]) -> dict[str, Any]:
        return {
            key: value for key, value in params.items() if not key.startswith("_vipp_")
        }

    def _operation_kwargs(self, node: GraphNode) -> dict[str, Any]:
        kwargs = self._public_params(node.params)
        operation_spec = self.operation_spec(node.operation_id)
        required_specs = {
            parameter.name: parameter for parameter in operation_spec.parameters
        }
        for name, value in kwargs.items():
            parameter = required_specs.get(name)
            if parameter is not None:
                validate_parameter_value(
                    parameter,
                    value,
                    context=f"Node {node.id!r} parameter",
                )
                continue
            parameter = optional_persisted_parameter_spec(operation_spec, name)
            if parameter is None:
                raise ValueError(f"Node {node.id!r} has no public parameter {name!r}.")
            validate_optional_persisted_parameter(
                operation_spec,
                parameter,
                value,
                context=f"Node {node.id!r} parameter",
            )
        return {
            name: operation_call_parameter_value(
                node.operation_id,
                name,
                value,
            )
            for name, value in kwargs.items()
        }

    def _sync_born_wolf_psf_resolution(
        self,
        node: GraphNode,
        source_output: Any,
        kwargs: dict[str, Any],
    ) -> None:
        shape = getattr(source_output, "shape", ())
        channel_indices = _born_wolf_psf_output_channel_indices(kwargs)
        resolutions = [
            resolve_born_wolf_psf_parameters(
                shape,
                kwargs.get("spatial_mode", "Auto from axes"),
                auto_parameters=bool(kwargs.get("auto_parameters", True)),
                wavelength_nm=kwargs.get("wavelength_nm", 0.0),
                numerical_aperture=kwargs.get("numerical_aperture", 0.0),
                refractive_index=kwargs.get("refractive_index", 0.0),
                pixel_size_xy_um=kwargs.get("pixel_size_xy_um", 0.0),
                z_step_um=kwargs.get("z_step_um", 0.0),
                channel=channel_index,
                resolved_spatial_ndim=kwargs.get("resolved_spatial_ndim"),
                axis_types=kwargs.get("axis_types", ()),
                axis_names=kwargs.get("axis_names", ()),
                axis_scales=kwargs.get("axis_scales", ()),
                axis_units=kwargs.get("axis_units", ()),
                channel_emission_wavelengths=kwargs.get(
                    "channel_emission_wavelengths",
                    (),
                ),
                channel_emission_wavelength_units=kwargs.get(
                    "channel_emission_wavelength_units",
                    (),
                ),
                channel_excitation_wavelengths=kwargs.get(
                    "channel_excitation_wavelengths",
                    (),
                ),
                channel_excitation_wavelength_units=kwargs.get(
                    "channel_excitation_wavelength_units",
                    (),
                ),
                objective_lens_na=kwargs.get("objective_lens_na"),
                objective_refractive_index=kwargs.get("objective_refractive_index"),
            )
            for channel_index in channel_indices
        ]
        resolution = resolutions[0]
        node.params["_vipp_psf_resolution"] = {
            name: {
                "value": result.value,
                "source": result.source,
                "message": result.message,
                "required": result.required,
            }
            for name, result in resolution.parameters.items()
        }
        node.params["_vipp_psf_channel_resolutions"] = [
            {
                "values": dict(item.values),
                "unresolved": list(item.unresolved),
                "parameters": {
                    name: {
                        "value": result.value,
                        "source": result.source,
                        "message": result.message,
                        "required": result.required,
                    }
                    for name, result in item.parameters.items()
                },
            }
            for item in resolutions
        ]
        unresolved_by_channel = [
            (index, item.unresolved)
            for index, item in enumerate(resolutions)
            if item.unresolved
        ]
        node.params["_vipp_psf_unresolved_parameters"] = sorted(
            {
                name
                for _index, unresolved in unresolved_by_channel
                for name in unresolved
            }
        )
        if unresolved_by_channel:
            unresolved = "; ".join(
                f"channel {index + 1}: {', '.join(unresolved)}"
                for index, unresolved in unresolved_by_channel
            )
            mode = "auto" if bool(kwargs.get("auto_parameters", True)) else "manual"
            raise ValueError(
                f"Cannot generate Born-Wolf PSF in {mode} mode; unresolved "
                f"parameter(s): {unresolved}."
            )
        if len(channel_indices) > 1:
            return
        for name in (*BORN_WOLF_PSF_AUTO_PARAMETERS, "channel"):
            if name in resolution.values:
                kwargs[name] = resolution.values[name]

    def _sync_colocalization_costes_thresholds(
        self,
        node: GraphNode,
        inputs: list[Any],
        kwargs: dict[str, Any],
    ) -> None:
        if node.operation_id not in COLOCALIZATION_THRESHOLD_OPERATIONS:
            return
        if not str(kwargs.get("threshold_mode", "Manual")).lower().startswith("costes"):
            return
        intensity_max = float(kwargs.get("intensity_max", 255.0))
        cache_key = self._colocalization_costes_cache_key(
            inputs,
            intensity_max=intensity_max,
            analysis_kind=(
                "object"
                if node.operation_id == "object_colocalization_metrics"
                else "pixel"
            ),
        )
        progress = kwargs.get("progress")
        if progress is not None:
            progress.check_cancelled()
        cached = self._colocalization_costes_cache.get(cache_key)
        costes = (
            cached.result
            if cached is not None and cached.matches(inputs)
            else None
        )
        if costes is None:
            costes = (
                object_colocalization_costes_threshold_result(
                    inputs,
                    intensity_max=intensity_max,
                    progress=progress,
                )
                if node.operation_id == "object_colocalization_metrics"
                else colocalization_costes_threshold_result(
                    inputs,
                    intensity_max=intensity_max,
                    progress=progress,
                )
            )
            if costes is None:
                return
            self._colocalization_costes_cache[cache_key] = (
                _ColocalizationCostesCacheEntry(tuple(inputs), costes)
            )
        threshold_1 = float(costes["threshold_1"])
        threshold_2 = float(costes["threshold_2"])
        kwargs["channel_1_threshold"] = float(threshold_1)
        kwargs["channel_2_threshold"] = float(threshold_2)
        kwargs["_vipp_resolved_costes"] = costes
        node.params["channel_1_threshold"] = float(threshold_1)
        node.params["channel_2_threshold"] = float(threshold_2)

    @staticmethod
    def _colocalization_costes_cache_key(
        inputs: list[Any],
        *,
        intensity_max: float,
        analysis_kind: str = "pixel",
    ) -> tuple:
        """Identify one run-local Costes analysis domain by input objects."""
        return (
            str(analysis_kind),
            tuple(
                (
                    id(value),
                    tuple(getattr(value, "shape", ())),
                    str(getattr(value, "dtype", "")),
                )
                for value in inputs
            ),
            float(intensity_max),
        )

    def prepare_execution(
        self,
        dirty_node_ids: Iterable[str] | None = None,
        *,
        manual_mode: str = MANUAL_RUN_CALCULATE,
        manual_node_ids: Iterable[str] | None = None,
        target_node_ids: Iterable[str] | None = None,
        retain_node_ids: Iterable[str] | None = None,
        prune_unretained: bool = False,
    ) -> PipelineRunState:
        """Initialize graph/cache state without executing a scientific node."""
        # Costes fits are safe to share among sibling nodes within this execution.
        # Clear at the execution boundary so in-place source edits can never reuse
        # a fit derived from an earlier run merely because object identities match.
        self._colocalization_costes_cache.clear()
        retained_nodes = {
            node_id for node_id in (retain_node_ids or ()) if node_id in self.nodes
        }
        execution_plan = self.plan_execution(
            dirty_node_ids,
            manual_mode=manual_mode,
            manual_node_ids=manual_node_ids,
            target_node_ids=target_node_ids,
        )
        dirty_nodes = (
            None
            if execution_plan.dirty_node_ids is None
            else set(execution_plan.dirty_node_ids)
        )
        candidates = set(execution_plan.candidate_node_ids)
        barriers = set(execution_plan.barrier_node_ids)
        blocked = set(execution_plan.blocked_node_ids)
        if dirty_nodes is None:
            prior_outputs = dict(self.outputs)
            prior_output_states = dict(self.output_states)
            prior_node_outputs = {
                node_id: list(outputs) for node_id, outputs in self.node_outputs.items()
            }
            prior_node_output_states = {
                node_id: list(states)
                for node_id, states in self.node_output_states.items()
            }
            prior_execution_states = dict(self.node_execution_states)
            prior_execution_messages = dict(self.node_execution_messages)
            prior_compute_provenance = dict(self.node_compute_provenance)
            self.outputs = {node_id: None for node_id in self.nodes}
            self.output_states = {node_id: None for node_id in self.nodes}
            self.node_outputs = {node_id: [] for node_id in self.nodes}
            self.node_output_states = {node_id: [] for node_id in self.nodes}
            self.node_execution_states = {
                node_id: EXECUTION_NOT_CALCULATED for node_id in self.nodes
            }
            self.node_execution_messages = {node_id: "" for node_id in self.nodes}
            self.node_compute_provenance = {}
            self.node_cache_lineage = {}
            preserved = barriers | blocked
            remaining = candidates - preserved
            completed: set[str] = set()
            self.completed_node_ids = set()
            retained_nodes.update(preserved)
            for node_id in preserved:
                if node_id not in prior_outputs:
                    continue
                self.outputs[node_id] = prior_outputs[node_id]
                self.output_states[node_id] = prior_output_states.get(node_id)
                self.node_outputs[node_id] = prior_node_outputs.get(node_id, [])
                self.node_output_states[node_id] = prior_node_output_states.get(
                    node_id,
                    [],
                )
                self.node_execution_states[node_id] = prior_execution_states.get(
                    node_id,
                    EXECUTION_NOT_CALCULATED,
                )
                self.node_execution_messages[node_id] = prior_execution_messages.get(
                    node_id,
                    "",
                )
                provenance = prior_compute_provenance.get(node_id)
                if provenance is not None:
                    self.node_compute_provenance[node_id] = provenance
            for node_id in blocked:
                if self._has_cached_output(node_id) and not self.is_manual_node(
                    node_id
                ):
                    self.completed_node_ids.add(node_id)
            for node_id in barriers:
                self._mark_skipped_manual_node(
                    node_id,
                    dirty=self._has_cached_output(node_id),
                )
            self._mark_nodes_blocked_by_manual_barrier(blocked)
        else:
            preserved = barriers | blocked
            remaining = candidates - preserved
            retained_nodes.update(preserved)
            blocked_manual_nodes = blocked & self.manual_node_ids()
            self.completed_node_ids.difference_update(
                remaining | barriers | blocked_manual_nodes
            )
            for node_id in candidates:
                self.node_cache_lineage.pop(node_id, None)
            for node_id in remaining:
                self.outputs[node_id] = None
                self.output_states[node_id] = None
                self.node_outputs[node_id] = []
                self.node_output_states[node_id] = []
                self.node_execution_states[node_id] = EXECUTION_NOT_CALCULATED
                self.node_execution_messages[node_id] = ""
                self.node_compute_provenance.pop(node_id, None)
            for node_id in barriers:
                self._mark_skipped_manual_node(node_id, dirty=True)
            self._mark_nodes_blocked_by_manual_barrier(blocked)
            completed = set(self.nodes) - remaining - barriers - blocked_manual_nodes

        return PipelineRunState(
            execution_plan,
            remaining,
            completed,
            retained_nodes,
            bool(prune_unretained),
        )

    def commit_node_results(
        self,
        execution: PipelineRunState,
        node_id: str,
        results: list[tuple[Any, ImageState | TableState | None]],
    ) -> None:
        """Commit one finalized node result into a prepared execution."""
        if node_id not in execution.remaining_node_ids:
            raise ValueError(f"Node {node_id!r} is not pending in this execution.")
        if not results:
            raise ValueError("A node commit requires at least one output result.")
        self.node_outputs[node_id] = [data for data, _state in results]
        self.node_output_states[node_id] = [state for _data, state in results]
        primary_output, primary_state = results[0]
        self.outputs[node_id] = primary_output
        self.output_states[node_id] = primary_state
        self.node_execution_states[node_id] = (
            EXECUTION_READY if primary_output is not None else EXECUTION_NOT_CALCULATED
        )
        self.node_execution_messages[node_id] = ""
        self.node_compute_provenance.pop(node_id, None)
        self.node_cache_lineage.pop(node_id, None)
        execution.remaining_node_ids.remove(node_id)
        execution.completed_node_ids.add(node_id)
        self.completed_node_ids.add(node_id)
        if execution.prune_unretained:
            self._prune_completed_outputs(
                execution.completed_node_ids,
                execution.remaining_node_ids,
                execution.retained_node_ids,
            )

    def commit_uncached_node(
        self,
        execution: PipelineRunState,
        node_id: str,
    ) -> None:
        """Record successful execution when no host cache value was requested."""
        if node_id not in execution.remaining_node_ids:
            raise ValueError(f"Node {node_id!r} is not pending in this execution.")
        output_count = len(self.output_ports(node_id))
        self.outputs[node_id] = None
        self.output_states[node_id] = None
        self.node_outputs[node_id] = [None] * output_count
        self.node_output_states[node_id] = [None] * output_count
        self.node_execution_states[node_id] = EXECUTION_READY
        self.node_execution_messages[node_id] = ""
        self.node_compute_provenance.pop(node_id, None)
        self.node_cache_lineage.pop(node_id, None)
        execution.remaining_node_ids.remove(node_id)
        # An unmaterialized device value is no longer a reusable host result.
        self.completed_node_ids.discard(node_id)

    def finish_execution(
        self, execution: PipelineRunState, *, cancel_callback=None,
    ) -> dict[str, Any]:
        """Apply final cache retention after all runnable nodes were committed."""
        for node_id in self.completed_node_ids:
            node = self.nodes[node_id]
            if node.operation_id == "table_source":
                from napari_vipp.core.table_source import resolve_table_source

                try:
                    resolve_table_source(node.params, cancellation=cancel_callback)
                except Exception as exc:
                    self.set_node_execution_error(node_id, str(exc))
                    raise
        if execution.prune_unretained:
            self.prune_cached_outputs(execution.retained_node_ids)
        return self.outputs

    def run(
        self,
        input_data,
        input_metadata: dict | None = None,
        input_name: str = "",
        source_payloads: dict[str, SourcePayload] | None = None,
        dirty_node_ids: Iterable[str] | None = None,
        node_started_callback: Callable[[str], None] | None = None,
        node_finished_callback: Callable[[str], None] | None = None,
        progress_callback: Callable[[str, int, int, str], None] | None = None,
        cancel_callback: Callable[[], bool] | None = None,
        manual_mode: str = MANUAL_RUN_CALCULATE,
        manual_node_ids: Iterable[str] | None = None,
        target_node_ids: Iterable[str] | None = None,
        retain_node_ids: Iterable[str] | None = None,
        prune_unretained: bool = False,
        node_executor: NodeCallExecutor | None = None,
    ) -> dict[str, Any]:
        resolved_node_executor = (
            DEFAULT_CPU_NODE_EXECUTOR if node_executor is None else node_executor
        )
        execution = self.prepare_execution(
            dirty_node_ids,
            manual_mode=manual_mode,
            manual_node_ids=manual_node_ids,
            target_node_ids=target_node_ids,
            retain_node_ids=retain_node_ids,
            prune_unretained=prune_unretained,
        )
        remaining = execution.remaining_node_ids
        completed = execution.completed_node_ids
        execution_order = self.topological_order()
        while remaining:
            runnable = [
                node_id
                for node_id in execution_order
                if node_id in remaining
                and all(
                    source in completed for source in self._input_sources(node_id)
                )
            ]
            if not runnable:
                break

            for node_id in runnable:
                if node_started_callback is not None:
                    node_started_callback(node_id)
                self.node_execution_states[node_id] = EXECUTION_RUNNING
                self.node_execution_messages[node_id] = ""
                try:
                    results = self._run_node(
                        node_id,
                        input_data,
                        input_metadata,
                        input_name,
                        source_payloads or {},
                        progress_callback,
                        cancel_callback,
                        resolved_node_executor,
                    )
                except Exception as exc:
                    self.set_node_execution_error(node_id, str(exc))
                    raise
                self.commit_node_results(execution, node_id, results)
                if node_finished_callback is not None:
                    node_finished_callback(node_id)
        return self.finish_execution(execution, cancel_callback=cancel_callback)

    def preflight_axis_contract(
        self,
        source_payloads: Mapping[str, SourcePayload],
        *,
        target_node_ids: Iterable[str] | None = None,
    ) -> None:
        """Validate deterministic source/axis contracts without pixel kernels.

        The walk uses the same node preparation and axis guards as CPU and GPU
        execution. Axis-preserving image nodes carry metadata forward lazily,
        and deterministic axis/rank transforms update only zero-copy proxies plus
        their axis records. A branch stops conservatively only when an image
        contract cannot be derived without pixel values (for example, after a
        table-producing node).
        """
        execution = self.prepare_execution(
            manual_node_ids=self.manual_node_ids(),
            target_node_ids=target_node_ids,
        )
        remaining = execution.remaining_node_ids
        completed = execution.completed_node_ids
        while remaining:
            runnable = [
                node_id
                for node_id in self.topological_order()
                if node_id in remaining
                and all(source in completed for source in self._input_sources(node_id))
            ]
            if not runnable:
                break
            for node_id in runnable:
                node = self.nodes[node_id]
                spec = self.operation_spec(node.operation_id)
                try:
                    if not spec.has_input:
                        results = self.source_node_results(
                            node_id,
                            None,
                            None,
                            "",
                            source_payloads,
                            defer_statistics=True,
                            metadata_only=True,
                        )
                    elif self.node_is_bypassed(node_id):
                        results = self.bypass_node_results(node_id)
                    else:
                        call = self.prepare_node_call(
                            node_id,
                            axis_contract_only=True,
                        )
                        results = self._axis_contract_preflight_results(call)
                except Exception as exc:
                    # Preserve the original public exception and message while
                    # attaching the exact graph boundary for detached/UI error
                    # attribution.  AmbiguousAxisError already carries this in
                    # most paths; ordinary bounds validation errors do not.
                    if not str(getattr(exc, "failing_node_id", "") or ""):
                        try:
                            exc.failing_node_id = node_id
                        except Exception:
                            pass
                    raise
                self.commit_node_results(execution, node_id, results)

    def _axis_contract_preflight_results(
        self,
        call: PreparedNodeCall | None,
    ) -> list[tuple[Any, ImageState | TableState | None]]:
        if call is None:
            return [(None, None)]
        node = self.nodes[call.node_id]
        spec = self.operation_spec(node.operation_id)
        if node.operation_id == "batch_output":
            state = call.input_states[0] if call.input_states else None
            return [(call.inputs[0], state)]
        transformed = self._axis_contract_transform_results(call)
        if transformed is not None:
            return transformed
        # Compute planning and scientific preflight must publish one identical
        # theorem for host-only output shape, dtype, and metadata. Import the
        # execution-owned projector lazily to avoid a module import cycle.
        from napari_vipp.core.execution import (
            _project_host_planning_outputs,
            _shape_and_dtype,
        )

        input_descriptors = tuple(
            _shape_and_dtype(value, state)
            for value, state in zip(call.inputs, call.input_states, strict=True)
        )
        projected = _project_host_planning_outputs(
            self,
            node.operation_id,
            call,
            tuple(shape for shape, _dtype in input_descriptors),
            tuple(dtype for _shape, dtype in input_descriptors),
        )
        if projected is not None:
            return list(projected)
        if spec.is_multi_output:
            ports = self.output_ports(node.id)
            if any(port.output_type != "table" for port in ports):
                raise ValueError(
                    "Scientific axis preflight cannot safely propagate "
                    f"unhandled multi-output image operation {node.title!r}."
                )
            return [(None, None)] * max(call.output_port_count, 1)
        if spec.output_type in {"table", "mesh", "plot"}:
            return [(None, None)] * max(call.output_port_count, 1)
        try:
            dtype_policies = (
                (f"fixed:{call.kwargs.get('output_dtype', 'uint8')}",)
                if node.operation_id == "convert_dtype"
                else ("dtype-same-v1",)
            )
            predicted = self.predict_shape_preserving_node_states(
                call,
                output_dtype_policy_ids=dtype_policies,
            )
        except (TypeError, ValueError):
            return [(None, None)] * max(call.output_port_count, 1)
        proxy = call.inputs[0] if call.inputs else None
        return [(proxy, state) for state in predicted]

    def _axis_contract_transform_results(
        self,
        call: PreparedNodeCall,
    ) -> list[tuple[Any, ImageState | TableState | None]] | None:
        """Project deterministic image shape/axis transforms without kernels."""
        from napari_vipp.core.detection_planning import project_detection_outputs
        from napari_vipp.core.registration_planning import project_registration_outputs

        detection_outputs = project_detection_outputs(self, call)
        if detection_outputs is not None:
            return list(detection_outputs)
        registration_outputs = project_registration_outputs(self, call)
        if registration_outputs is not None:
            return list(registration_outputs)
        node = self.nodes[call.node_id]
        operation_id = call.operation_id
        input_state = call.input_states[0] if call.input_states else None
        if operation_id == "cellprofiler_primary_objects":
            if not isinstance(input_state, ImageState):
                return [(None, None)] * call.output_port_count
            # Both label ports preserve the sampled grid. Predict them without
            # executing segmentation or inspecting a proxy's pixel values.
            dtype = np.dtype(np.int32)
            proxy = self._axis_contract_proxy(input_state.shape, dtype)
            return [
                (
                    proxy,
                    self._axis_contract_replaced_state(
                        input_state,
                        input_state.shape,
                        input_state.axes,
                        dtype,
                        operation_id=operation_id,
                        history_item=_metadata._operation_history(
                            input_state,
                            operation_id,
                            f"{node.title} ({port.label})",
                            self._public_params(node.params),
                        ),
                        channels=input_state.channels,
                    ),
                )
                for port in self.output_ports(node.id)
            ]
        channel_collapse = (
            operation_id in _metadata.CHANNEL_COLLAPSE_OPERATIONS
            and call.kwargs.get("channel_axis") is not None
        )
        if (
            operation_id not in _EXACT_AXIS_CONTRACT_OPERATIONS
            and not channel_collapse
        ):
            return None
        if operation_id == "combine_channels":
            return self._axis_contract_combine_channels_results(call)
        if not isinstance(input_state, ImageState):
            return [(None, None)] * max(call.output_port_count, 1)

        shape = tuple(int(size) for size in input_state.shape)
        params = dict(call.kwargs)
        dtype = np.dtype(input_state.dtype)
        if call.inputs:
            # ImageState intentionally exposes a user-facing dtype name without
            # byte order.  Axis transforms operate on the concrete input dtype,
            # so retain that exact descriptor whenever planning has one.
            concrete_dtype = getattr(call.inputs[0], "dtype", None)
            if concrete_dtype is not None:
                dtype = np.dtype(concrete_dtype)
        output_shape = shape
        output_dtype = dtype
        output_axes = None
        output_channels = None

        if operation_id == "crop_stack":
            channel_axis = _operations._validated_filter_channel_axis(
                params.get("channel_axis"),
                len(shape),
                operation="Crop stack",
            )
            if len(shape) < 2:
                if any(
                    params.get(name, 0) != 0
                    for name in ("top", "bottom", "left", "right")
                ):
                    raise ValueError("Crop stack requires at least two spatial axes.")
            else:
                y_axis, x_axis = _operations._xy_axes(
                    self._axis_contract_proxy(shape, dtype),
                    channel_axis=channel_axis,
                    axis_names=tuple(params.get("axis_names", ())),
                )
                top, bottom = _operations._crop_pair(
                    params.get("top", 0),
                    params.get("bottom", 0),
                    shape[y_axis],
                )
                left, right = _operations._crop_pair(
                    params.get("left", 0),
                    params.get("right", 0),
                    shape[x_axis],
                )
                z_start, z_end = _operations._crop_margin_values(
                    params.get("z_start", 0),
                    params.get("z_end", 0),
                )
                cropped_shape = list(shape)
                cropped_shape[y_axis] -= top + bottom
                cropped_shape[x_axis] -= left + right
                if z_start != 0 or z_end != 0:
                    z_axis = _explicit_crop_z_axis_index(
                        input_state,
                        channel_axis=channel_axis,
                    )
                    if z_axis is None:
                        raise ValueError(
                            "Z cropping requires exactly one explicitly declared "
                            "Z axis. If a generic leading axis is depth, record "
                            "an exact mapping such as QYX -> ZYX first."
                        )
                    z_start, z_end = _operations._crop_pair(
                        z_start,
                        z_end,
                        shape[z_axis],
                    )
                    cropped_shape[z_axis] -= z_start + z_end
                output_shape = tuple(cropped_shape)
        elif operation_id == "reorder_axes":
            indices = _metadata._axis_order_indices(
                params.get("order", ""),
                len(input_state.axes),
                [axis.name for axis in input_state.axes],
            )
            if indices is None:
                raise ValueError(
                    "Reorder Axes order must be a complete numeric permutation "
                    "or a complete set of declared axis names."
                )
            output_shape = tuple(shape[index] for index in indices)
            output_axes = tuple(input_state.axes[index] for index in indices)
        elif operation_id == "rescale_axes":
            output_shape = _rescale_axes_target_shape_from_state(input_state, params)
        elif operation_id == "select_axis_slice":
            if not shape:
                return self._axis_contract_unary_result(
                    call,
                    output_shape,
                    params=params,
                    output_dtype=output_dtype,
                )
            input_proxy = self._axis_contract_proxy(shape, dtype)
            if bool(params.get("range_mode", False)):
                ranges = _operations._parse_axis_ranges(
                    params.get("ranges", ""),
                    shape,
                )
                ranged_shape = list(shape)
                for axis, (start, end) in ranges.items():
                    ranged_shape[axis] = end - start + 1
                ranged_proxy = self._axis_contract_proxy(tuple(ranged_shape), dtype)
                selections = _operations._slice_selections(
                    ranged_proxy,
                    0,
                    0,
                    params.get("remove_axes", ""),
                    params.get("remove_indices", ""),
                    use_default=False,
                )
                output_shape = tuple(
                    size
                    for index, size in enumerate(ranged_shape)
                    if index not in selections
                )
            else:
                selections = _operations._slice_selections(
                    input_proxy,
                    params.get("axis", 0),
                    params.get("index", 0),
                    params.get("axes", ""),
                    params.get("indices", ""),
                )
                output_shape = tuple(
                    size
                    for index, size in enumerate(shape)
                    if index not in selections
                )
        elif operation_id == "extract_time_point":
            axis = call.kwargs["time_axis"]
            _operations.validate_time_point(params.get("time_point", 0), shape[axis])
            output_shape = shape[:axis] + shape[axis + 1 :]
        elif operation_id == "mip":
            axis = _operations._validated_axis_index(
                params.get("axis", 0),
                len(shape),
                operation="Maximum Projection",
            )
            if len(shape) > 2:
                # NumPy reductions normalize non-native byte order. The <=2D
                # no-op branch returns an exact copy and keeps byte order.
                output_dtype = np.dtype(dtype.name)
                output_shape = tuple(
                    size for index, size in enumerate(shape) if index != axis
                )
        elif operation_id == "project_image":
            projected = _operations._projection_axis_indices(
                len(shape),
                params.get("axes", "auto"),
                axis_names=tuple(axis.name for axis in input_state.axes),
                axis_types=tuple(axis.type for axis in input_state.axes),
                shape=shape,
            )
            output_shape = tuple(
                size for index, size in enumerate(shape) if index not in projected
            )
            output_axes = tuple(
                axis
                for index, axis in enumerate(input_state.axes)
                if index not in projected
            )
            channel_axis = _image_state_channel_axis(input_state)
            output_channels = (
                ()
                if channel_axis is not None and channel_axis in projected
                else input_state.channels
            )
            method = _operations._normalized_projection_method(
                params.get("method", "Maximum")
            )
            if method not in {"maximum", "max", "minimum", "min"} and not np.issubdtype(
                dtype,
                np.floating,
            ):
                output_dtype = np.dtype(np.float32)
        elif operation_id == "orthogonal_projection":
            spatial_axes = _operations._orthogonal_spatial_axis_indices(
                len(shape),
                axis_names=tuple(axis.name for axis in input_state.axes),
                axis_types=tuple(axis.type for axis in input_state.axes),
                shape=shape,
            )
            if len(spatial_axes) >= 3:
                # The projection and montage stack normalize non-native arrays.
                # The lower-rank no-op path returns an exact copy.
                output_dtype = np.dtype(dtype.name)
                z_axis, y_axis, x_axis = spatial_axes[-3:]
                display_scales = _operations._orthogonal_display_scales(
                    spatial_axes[-3:],
                    use_physical_scale=bool(params.get("use_physical_scale", True)),
                    axis_scales=tuple(axis.scale for axis in input_state.axes),
                    axis_units=tuple(axis.unit for axis in input_state.axes),
                )
                display_z_y, display_z_x, display_y, display_x = (
                    _operations._orthogonal_display_sizes(
                        (shape[z_axis], shape[y_axis], shape[x_axis]),
                        display_scales,
                    )
                )
                spatial_set = set(spatial_axes)
                first_spatial = min(spatial_axes)
                projected_shape: list[int] = []
                inserted = False
                for index, size in enumerate(shape):
                    if index in spatial_set:
                        if not inserted and index == first_spatial:
                            projected_shape.extend(
                                (display_y + display_z_y, display_x + display_z_x)
                            )
                            inserted = True
                        continue
                    projected_shape.append(size)
                if not inserted:
                    projected_shape.extend(
                        (display_y + display_z_y, display_x + display_z_x)
                    )
                output_shape = tuple(projected_shape)
                method = _operations._normalized_projection_method(
                    params.get("method", "Maximum")
                )
                if method not in {
                    "maximum",
                    "max",
                    "minimum",
                    "min",
                } and not np.issubdtype(dtype, np.floating):
                    output_dtype = np.dtype(np.float32)
        elif operation_id == "extract_channel":
            channel_axis = _image_state_channel_axis(input_state)
            if channel_axis is None:
                raise ValueError(
                    "Extract Channel requires an explicitly declared channel axis."
                )
            channel = params.get("channel", 0)
            if isinstance(channel, (bool, np.bool_)) or not isinstance(
                channel,
                Integral,
            ):
                raise ValueError("Extract Channel channel index must be an integer.")
            channel = int(channel)
            channel_count = int(shape[channel_axis])
            if channel < 0:
                channel += channel_count
            if channel < 0 or channel >= channel_count:
                raise ValueError(
                    f"Extract Channel channel index {channel!r} is out of range "
                    f"for {channel_count} channels."
                )
            output_shape = tuple(
                size
                for index, size in enumerate(shape)
                if index != channel_axis
            )
        elif operation_id == "composite_to_rgb":
            channel_axis_mode = _resolved_composite_channel_axis_mode(params)
            if channel_axis_mode == COMPOSITE_RGB_AUTO:
                channel_axis = _image_state_channel_axis(input_state)
            else:
                channel_axis = params.get("channel_axis", -1)
            channel_axis = _operations._validated_composite_channel_axis(
                channel_axis,
                len(shape),
            )
            if shape[channel_axis] < 1:
                raise ValueError("Composite → RGB channel axis must not be empty.")
            params["resolved_channel_axis"] = channel_axis
            output_shape = tuple(
                size
                for index, size in enumerate(shape)
                if index != channel_axis
            ) + (3,)
            mapping = _operations._validated_composite_intensity_mapping(
                params.get("intensity_mapping", COMPOSITE_RGB_PRESERVE_VALUES)
            )
            output_dtype = _operations._composite_output_dtype(
                self._axis_contract_proxy(shape, dtype),
                mapping,
            )
            mapping_mode = _resolved_composite_mapping_mode(params)
            count = int(shape[channel_axis])
            true_rgb = _operations._is_true_rgb_channel_axis(
                count,
                channel_axis_semantics=str(params.get("channel_axis_semantics", "")),
            )
            color_table = None
            if mapping_mode == COMPOSITE_RGB_AUTO and count == 1:
                color_table = None
            elif mapping_mode == COMPOSITE_RGB_AUTO and not true_rgb:
                color_table = _operations._validated_composite_auto_color_table(
                    params.get("channel_colors", ""),
                    count,
                )
            elif mapping_mode == COMPOSITE_RGB_MANUAL:
                serialized_colors = params.get("channel_colors", "")
                if _operations._composite_has_serialized_channel_assignments(
                    serialized_colors
                ):
                    color_table = _operations._validated_composite_manual_color_table(
                        serialized_colors,
                        count,
                    )
                else:
                    selections = _operations._validated_composite_channel_selections(
                        tuple(
                            params.get(name, -1)
                            for name in (
                                "red_channel",
                                "green_channel",
                                "blue_channel",
                            )
                        ),
                        count=count,
                    )
                    color_table = _operations._legacy_composite_selection_color_table(
                        selections,
                        count,
                    )
            if (
                mapping == COMPOSITE_RGB_PRESERVE_VALUES
                and color_table is not None
                and bool(np.any(np.count_nonzero(color_table[:, :3], axis=0) > 1))
            ):
                output_dtype = np.dtype(np.result_type(output_dtype, np.float64))
        elif operation_id == "skeleton_graph_overlay":
            output_shape = shape + (3,)
            output_dtype = np.dtype(np.float32)
        elif operation_id == "set_pixel_size":
            # Shape and dtype are unchanged; _axis_contract_unary_result applies
            # the authoritative axis scale/unit transform below.
            pass
        elif operation_id in {
            "split_axis",
            "split_channels",
            "born_wolf_psf",
            "skeleton_keypoints",
        }:
            return self._axis_contract_split_results(call, input_state)
        elif channel_collapse:
            channel_axis = _operations._validated_luma_channel_axis(
                self._axis_contract_proxy(shape, dtype),
                call.kwargs.get("channel_axis"),
                operation=node.title,
            )
            assert channel_axis is not None
            output_shape = tuple(
                size
                for index, size in enumerate(shape)
                if index != channel_axis
            )
            output_axes = tuple(
                axis
                for index, axis in enumerate(input_state.axes)
                if index != channel_axis
            )
            output_channels = ()
            if operation_id == "sobel_filter":
                output_dtype = dtype
            elif operation_id == "laplace_filter":
                output_dtype = (
                    dtype
                    if np.issubdtype(dtype, np.floating)
                    else np.dtype(np.float32)
                )
            else:
                output_dtype = np.dtype(bool)
        else:
            return [(None, None)] * max(call.output_port_count, 1)

        return self._axis_contract_unary_result(
            call,
            output_shape,
            params=params,
            output_dtype=output_dtype,
            output_axes=output_axes,
            output_channels=output_channels,
        )

    @staticmethod
    def _axis_contract_proxy(
        shape: tuple[int, ...],
        dtype: np.dtype,
    ) -> np.ndarray:
        """Return an exact-shape, constant-memory array used only for metadata."""
        if not shape:
            return np.empty((), dtype=dtype)
        base = np.empty((1,), dtype=dtype)
        return np.lib.stride_tricks.as_strided(
            base,
            shape=shape,
            strides=(0,) * len(shape),
            writeable=False,
        )

    def _axis_contract_unary_result(
        self,
        call: PreparedNodeCall,
        output_shape: tuple[int, ...],
        *,
        params: dict[str, Any],
        output_dtype: np.dtype,
        output_axes: tuple[Any, ...] | None = None,
        output_channels: tuple[Any, ...] | None = None,
    ) -> list[tuple[Any, ImageState | None]]:
        input_state = call.input_states[0] if call.input_states else None
        if not isinstance(input_state, ImageState):
            return [(None, None)]
        node = self.nodes[call.node_id]
        output = self._axis_contract_proxy(output_shape, output_dtype)
        axes = (
            output_axes
            if output_axes is not None
            else _metadata._transformed_axes(
                input_state,
                output,
                operation_id=node.operation_id,
                params=params,
            )
        )
        channels = (
            output_channels
            if output_channels is not None
            else _metadata._transformed_channels(
                input_state,
                node.operation_id,
                params,
            )
        )
        history_item = _metadata._operation_history(
            input_state,
            node.operation_id,
            node.title,
            params,
        )
        if node.operation_id == "rescale_axes":
            history_item = _metadata._rescale_axis_confidence_history(
                history_item,
                input_state.axes,
                axes,
            )
        state = self._axis_contract_replaced_state(
            input_state,
            output_shape,
            axes,
            output_dtype,
            operation_id=node.operation_id,
            history_item=history_item,
            channels=channels,
        )
        return [(output, state)]

    def _axis_contract_split_results(
        self,
        call: PreparedNodeCall,
        input_state: ImageState,
    ) -> list[tuple[Any, ImageState | None]]:
        node = self.nodes[call.node_id]
        operation_id = node.operation_id
        input_shape = tuple(int(size) for size in input_state.shape)
        output_dtype = np.dtype(input_state.dtype)
        if call.inputs:
            # Split operations preserve the concrete array dtype, including
            # non-native byte order. Fixed-dtype split operations override this
            # value below.
            concrete_dtype = getattr(call.inputs[0], "dtype", None)
            if concrete_dtype is not None:
                output_dtype = np.dtype(concrete_dtype)
        params = dict(call.kwargs)
        if operation_id == "split_axis":
            axis = _operations._axis_index_from_token(
                params.get("axis", "axis:0"),
                len(input_shape),
            )
            output_shape = tuple(
                size for index, size in enumerate(input_shape) if index != axis
            )
            expected_count = input_shape[axis]
        elif operation_id == "split_channels":
            channel_axis = _image_state_channel_axis(input_state)
            if channel_axis is None:
                raise ValueError("Split Channels needs an explicit channel axis.")
            output_shape = tuple(
                size
                for index, size in enumerate(input_shape)
                if index != channel_axis
            )
            expected_count = input_shape[channel_axis]
        elif operation_id == "skeleton_keypoints":
            output_shape = input_shape
            output_dtype = np.dtype(bool)
            expected_count = 3
        else:
            resolved_ndim = int(params.get("resolved_spatial_ndim", 2))
            xy_size = _operations._odd_size(
                params.get("xy_size", 65),
                minimum=9,
                maximum=1025,
            )
            z_size = _operations._odd_size(
                params.get("z_size", 33),
                minimum=1,
                maximum=1025,
            )
            output_shape = (
                (z_size, xy_size, xy_size)
                if resolved_ndim >= 3
                else (xy_size, xy_size)
            )
            output_dtype = np.dtype(np.float32)
            expected_count = call.output_port_count

        if expected_count != call.output_port_count:
            raise ValueError(
                f"{node.title} metadata predicts {expected_count} output(s), "
                f"but the graph exposes {call.output_port_count}."
            )
        ports = self.output_ports(node.id)
        results: list[tuple[Any, ImageState | None]] = []
        for index in range(call.output_port_count):
            port_name = (
                ports[index].label
                if index < len(ports)
                else f"Output {index + 1}"
            )
            output_params = (
                self._born_wolf_output_transform_params(node, index)
                if operation_id == "born_wolf_psf"
                else self._public_params(node.params)
            )
            if operation_id == "born_wolf_psf":
                output_params = {**params, **output_params}
            output = self._axis_contract_proxy(output_shape, output_dtype)
            axes = _metadata._split_output_axes(
                input_state.axes,
                len(output_shape),
                operation_id=operation_id,
                params=output_params,
            )
            channels = _metadata._split_output_channels(
                input_state.axes,
                input_state.channels,
                operation_id,
                output_params,
                port_name,
            )
            history_item = (
                _metadata._operation_history(
                    input_state,
                    operation_id,
                    f"{node.title} ({port_name})",
                    output_params,
                )
                if operation_id == "born_wolf_psf"
                else f"{node.title} ({port_name}): extracted {port_name}"
            )
            state = self._axis_contract_replaced_state(
                input_state,
                output_shape,
                axes,
                output_dtype,
                operation_id=operation_id,
                history_item=history_item,
                channels=channels,
            )
            results.append((output, state))
        return results

    def _axis_contract_combine_channels_results(
        self,
        call: PreparedNodeCall,
    ) -> list[tuple[Any, ImageState | None]]:
        states = [
            state for state in call.input_states if isinstance(state, ImageState)
        ]
        if len(states) != len(call.inputs) or not states:
            return [(None, None)]
        first = states[0]
        if any(state.shape != first.shape for state in states[1:]):
            raise ValueError("Combine Channels inputs must have matching shapes.")
        node = self.nodes[call.node_id]
        params = dict(call.kwargs)
        channel_axis = _default_combined_channel_axis(first)
        params["channel_axis"] = channel_axis
        output_shape = list(first.shape)
        output_shape.insert(channel_axis, len(states))
        output_shape_tuple = tuple(output_shape)
        concrete_dtypes = tuple(getattr(value, "dtype", None) for value in call.inputs)
        dtype_inputs = (
            concrete_dtypes
            if all(dtype is not None for dtype in concrete_dtypes)
            else tuple(state.dtype for state in states)
        )
        output_dtype = np.dtype(np.result_type(*dtype_inputs))
        output = self._axis_contract_proxy(output_shape_tuple, output_dtype)
        axes = _metadata._multi_input_axes(
            first.axes,
            output,
            operation_id=node.operation_id,
            params=params,
        )
        channels = _metadata._multi_input_channels(
            states,
            node.operation_id,
            params,
        )
        history_item = _metadata._multi_input_history(
            states,
            node.operation_id,
            node.title,
            params,
        )
        state = self._axis_contract_replaced_state(
            first,
            output_shape_tuple,
            axes,
            output_dtype,
            operation_id=node.operation_id,
            history_item=history_item,
            channels=channels,
        )
        return [(output, state)]

    @staticmethod
    def _axis_contract_replaced_state(
        input_state: ImageState,
        output_shape: tuple[int, ...],
        output_axes: tuple[Any, ...],
        output_dtype: np.dtype,
        *,
        operation_id: str,
        history_item: str,
        channels: tuple[Any, ...],
    ) -> ImageState:
        if len(output_axes) != len(output_shape):
            raise ValueError(
                f"{operation_id} metadata produced {len(output_axes)} axes for "
                f"a {len(output_shape)}D output."
            )
        if output_axes and all(axis.source_axis is None for axis in output_axes):
            output_axes = _metadata._with_default_source_axes(output_axes)
        kind = _metadata._lazy_kind_label(
            output_dtype,
            output_shape,
            output_axes,
        )
        state = replace(
            input_state,
            shape=output_shape,
            dtype=output_dtype.name,
            kind=kind,
            axes=output_axes,
            bit_depth=_metadata._bit_depth_label(output_dtype),
            value_range=DEFERRED_VALUE_RANGE,
            value_pattern="",
            memory=_metadata._memory_label(
                int(np.prod(output_shape, dtype=np.int64)) * output_dtype.itemsize
            ),
            history=input_state.history + (history_item,),
            channels=channels,
        )
        if operation_id in _metadata.KIND_PRESERVING_OPERATIONS:
            state = replace(state, kind=input_state.kind)
        return _metadata._with_operation_kind(state, operation_id)

    def prune_cached_outputs(self, retain_node_ids: Iterable[str]) -> None:
        """Drop cached output data for nodes outside ``retain_node_ids``."""
        retained = {node_id for node_id in retain_node_ids if node_id in self.nodes}
        for node_id in list(self.nodes):
            if node_id not in retained:
                self._clear_cached_output(node_id)

    def discard_cached_results(self, node_ids: Iterable[str]) -> set[str]:
        """Forget cached scientific results that are no longer compatible.

        Unlike ordinary stale marking, this removes the arrays as well as their
        provenance.  Callers use it when a previous result cannot truthfully be
        presented as belonging to the current source generation.
        """

        discarded = {node_id for node_id in node_ids if node_id in self.nodes}
        for node_id in discarded:
            self._clear_cached_output(node_id)
            self.node_cache_lineage.pop(node_id, None)
            self.node_execution_states[node_id] = EXECUTION_NOT_CALCULATED
            self.node_execution_messages[node_id] = ""
        return discarded

    def _prune_completed_outputs(
        self,
        completed: set[str],
        remaining: set[str],
        retain_node_ids: set[str],
    ) -> None:
        needed_sources = {
            source_id
            for node_id in remaining
            for source_id in self._input_sources(node_id)
        }
        for node_id in list(completed):
            if node_id in retain_node_ids or node_id in needed_sources:
                continue
            self._clear_cached_output(node_id)
            completed.discard(node_id)

    def _clear_cached_output(self, node_id: str) -> None:
        if node_id not in self.nodes:
            return
        output_count = len(self.node_outputs.get(node_id, ()))
        state_count = len(self.node_output_states.get(node_id, ()))
        self.outputs[node_id] = None
        self.output_states[node_id] = None
        self.node_outputs[node_id] = [None] * output_count
        self.node_output_states[node_id] = [None] * state_count
        self.completed_node_ids.discard(node_id)
        self.node_compute_provenance.pop(node_id, None)

    def descendants_inclusive(self, node_ids: Iterable[str]) -> set[str]:
        """Return scientific descendants, excluding ignored bypass inputs."""

        return self._descendants_inclusive(
            node_ids,
            include_bypass_secondary_inputs=False,
        )

    def presentation_descendants_inclusive(
        self,
        node_ids: Iterable[str],
    ) -> set[str]:
        """Return authored descendants including presentation-only inputs.

        Secondary inputs of a bypassed multi-input node do not affect its
        scientific alias or downstream results, but they do affect the card's
        would-run presentation shadow.
        """

        return self._descendants_inclusive(
            node_ids,
            include_bypass_secondary_inputs=True,
        )

    def presentation_shadow_nodes_affected_by(
        self,
        node_ids: Iterable[str],
    ) -> set[str]:
        """Return bypass cards whose would-run inputs depend on ``node_ids``.

        A change entering a bypass through primary port 0 also changes its exact
        scientific alias, so traversal continues downstream.  A change entering
        only through a secondary port changes that node's presentation shadow
        but stops there because the shadow is never published downstream.
        """

        roots = {node_id for node_id in node_ids if node_id in self.nodes}
        shadows = {node_id for node_id in roots if self.node_is_bypassed(node_id)}
        pending = list(roots)
        visited = set(roots)
        while pending:
            source_id = pending.pop(0)
            for connection in self.connections:
                if connection.source_id != source_id:
                    continue
                target_id = connection.target_id
                if self.node_is_bypassed(target_id):
                    shadows.add(target_id)
                    if connection.target_port != 0:
                        continue
                if target_id not in visited:
                    visited.add(target_id)
                    pending.append(target_id)
        return shadows

    def _descendants_inclusive(
        self,
        node_ids: Iterable[str],
        *,
        include_bypass_secondary_inputs: bool,
    ) -> set[str]:
        targets = {node_id for node_id in node_ids if node_id in self.nodes}
        if not targets:
            return set()
        descendants = set(targets)
        changed = True
        while changed:
            changed = False
            for connection in self.connections:
                if (
                    not include_bypass_secondary_inputs
                    and self.node_is_bypassed(connection.target_id)
                    and connection.target_port != 0
                ):
                    continue
                if (
                    connection.source_id in descendants
                    and connection.target_id not in descendants
                ):
                    descendants.add(connection.target_id)
                    changed = True
        return descendants

    def ancestors_inclusive(self, node_ids: Iterable[str]) -> set[str]:
        sources = {node_id for node_id in node_ids if node_id in self.nodes}
        if not sources:
            return set()
        ancestors = set(sources)
        changed = True
        while changed:
            changed = False
            for connection in self.connections:
                if (
                    self.node_is_bypassed(connection.target_id)
                    and connection.target_port != 0
                ):
                    continue
                if (
                    connection.target_id in ancestors
                    and connection.source_id not in ancestors
                ):
                    ancestors.add(connection.source_id)
                    changed = True
        return ancestors

    def _validated_dirty_nodes(
        self,
        dirty_node_ids: Iterable[str] | None,
        *,
        candidate_node_ids: Iterable[str] | None = None,
    ) -> set[str] | None:
        if dirty_node_ids is None:
            return None
        dirty_nodes = {node_id for node_id in dirty_node_ids if node_id in self.nodes}
        if not dirty_nodes:
            return None
        if set(self.outputs) != set(self.nodes):
            return None
        if set(self.output_states) != set(self.nodes):
            return None
        if set(self.node_outputs) != set(self.nodes):
            return None
        if set(self.node_output_states) != set(self.nodes):
            return None
        if set(self.node_execution_states) != set(self.nodes):
            return None
        if set(self.node_execution_messages) != set(self.nodes):
            return None
        cached_nodes = {
            node_id
            for node_id in self.completed_node_ids & set(self.nodes)
            if self._has_cached_output(node_id)
        }
        candidate_nodes = (
            None
            if candidate_node_ids is None
            else set(candidate_node_ids) & set(self.nodes)
        )
        nodes_to_run = self.descendants_inclusive(dirty_nodes)
        if candidate_nodes is not None:
            nodes_to_run.intersection_update(candidate_nodes)
        while True:
            required_cached_sources = {
                source_id
                for node_id in nodes_to_run
                for source_id in self._input_sources(node_id)
                if source_id not in nodes_to_run
            }
            missing_upstream = required_cached_sources - cached_nodes
            if not missing_upstream:
                break
            dirty_nodes.update(missing_upstream)
            # Missing cached ancestors are execution support, not additional
            # scientific dirty roots. Recompute only those ancestors and their
            # own missing inputs; expanding their descendants here would pull
            # unchanged sibling branches into the dirty scope.
            nodes_to_run.update(missing_upstream)
        return dirty_nodes

    def _run_node(
        self,
        node_id: str,
        input_data,
        input_metadata: dict | None,
        input_name: str,
        source_payloads: dict[str, SourcePayload],
        progress_callback: Callable[[str, int, int, str], None] | None = None,
        cancel_callback: Callable[[], bool] | None = None,
        node_executor: NodeCallExecutor = DEFAULT_CPU_NODE_EXECUTOR,
    ) -> list[tuple[Any, ImageState | TableState | None]]:
        """Prepare, execute, and finalize one node through the shared seams."""
        node = self.nodes[node_id]
        spec = self.operation_spec(node.operation_id)
        port_count = len(self.output_ports(node_id))
        if not spec.has_input:
            return self.source_node_results(
                node_id,
                input_data,
                input_metadata,
                input_name,
                source_payloads,
                cancellation=cancel_callback,
            )

        if self.node_is_bypassed(node_id):
            return self.bypass_node_results(node_id)

        call = self.prepare_node_call(
            node_id,
            progress_callback=progress_callback,
            cancel_callback=cancel_callback,
        )
        if call is None:
            return [(None, None)] * port_count
        output = execute_prepared_node_call(call, node_executor)
        return self.finalize_node_call(call, output)

    def source_node_results(
        self,
        node_id: str,
        input_data: Any,
        input_metadata: dict | None,
        input_name: str,
        source_payloads: Mapping[str, SourcePayload],
        *,
        defer_statistics: bool = False,
        cancellation=None,
        metadata_only: bool = False,
    ) -> list[tuple[Any, ImageState | TableState | None]]:
        """Resolve one source boundary without invoking an operation callable."""
        node = self.nodes[node_id]
        spec = self.operation_spec(node.operation_id)
        if spec.has_input:
            raise ValueError(f"Node {node_id!r} is not a source boundary.")
        if node.operation_id == "table_source":
            from napari_vipp.core.table_source import resolve_table_source

            return resolve_table_source(
                node.params,
                source_payloads.get(node_id),
                metadata_only=defer_statistics,
                cancellation=cancellation,
            )
        payload = source_payloads.get(node_id)
        if payload is None:
            payload = SourcePayload(input_data, input_metadata, input_name)
        state = payload.image_state
        prior_kind = getattr(state, "kind", "")
        exact_window = isinstance(payload.data, ExactSourceWindowData)
        if state is None or (
            state.value_range == DEFERRED_VALUE_RANGE and not exact_window
        ):
            state = image_state_from_array(
                payload.data,
                layer_metadata=payload.metadata,
                source_name=payload.name,
                axes=(state.axes if state is not None else None),
                metadata_source=(state.metadata_source if state is not None else None),
                history=(state.history if state is not None else ()),
                channels=(state.channels if state is not None else None),
                acquisition=(state.acquisition if state is not None else None),
                source=(state.source if state is not None else None),
                defer_statistics=defer_statistics,
            )
        if state is not None and prior_kind == "label image":
            dtype = np.dtype(state.dtype)
            if dtype.kind not in "iu":
                raise ValueError("Label image source requires integer label IDs.")
            state = replace(state, kind=prior_kind)
        if not payload.axis_semantics_resolved:
            declaration = _metadata.AxisDeclaration.from_value(
                node.params.get("axis_declaration")
            )
            if declaration is not None:
                state = _metadata.apply_axis_declaration(
                    state,
                    declaration,
                    declaration_source="Image Source",
                )
        state = with_channel_colors(state, node.params.get("channel_colors", ""))
        if isinstance(state, ImageState) and any(
            self.nodes[descendant].operation_id
            in {"estimate_registration", "apply_transform"}
            for descendant in self.descendants_inclusive({node_id})
        ):
            from napari_vipp.core.registration_nodes import registration_source_frame

            if metadata_only and not (state.source.source_uuid or state.source.uri):
                state = replace(
                    state,
                    source=replace(
                        state.source, source_uuid=f"vipp-planning-frame:{node_id}"
                    ),
                )
            else:
                state = registration_source_frame(
                    state, payload.data, node_id, cancellation
                )
        return [(payload.data, state)]

    def prepare_node_call(
        self,
        node_id: str,
        inputs: tuple[Any, ...] | None = None,
        input_states: tuple[ImageState | TableState | None, ...] | None = None,
        *,
        progress_callback: Callable[[str, int, int, str], None] | None = None,
        cancel_callback: Callable[[], bool] | None = None,
        axis_contract_only: bool = False,
    ) -> PreparedNodeCall | None:
        """Build the canonical Qt-free call used by CPU and device execution.

        When ``inputs`` are supplied they must already be ordered by target
        port.  This permits a device executor to keep values resident while
        reusing the authoritative parameter and metadata validation path.
        """
        node = self.nodes[node_id]
        spec = self.operation_spec(node.operation_id)
        if not spec.has_input:
            raise ValueError(f"Node {node_id!r} is a source boundary.")
        if spec.function is None:
            return None

        connections = self._input_connections(node_id)
        if not connections:
            return None
        multiple_inputs = self._node_accepts_multiple_inputs(node)
        if multiple_inputs:
            required = self._required_inputs_for(node)
            input_connections = {
                connection.target_port: connection for connection in connections
            }
            if any(port not in input_connections for port in range(required)):
                return None
            ordered = tuple(input_connections[port] for port in range(required))
        else:
            required = 1
            ordered = (connections[0],)

        if inputs is None:
            resolved_inputs = tuple(
                self._resolved_output(connection.source_id, connection.source_port)
                for connection in ordered
            )
        else:
            resolved_inputs = tuple(inputs)
            if len(resolved_inputs) != required:
                raise ValueError(
                    f"Node {node_id!r} requires {required} ordered input(s), "
                    f"received {len(resolved_inputs)}."
                )
        if any(value is None for value in resolved_inputs):
            return None

        if input_states is None:
            resolved_states = tuple(
                self._resolved_output_state(
                    connection.source_id,
                    connection.source_port,
                )
                for connection in ordered
            )
        else:
            resolved_states = tuple(input_states)
            if len(resolved_states) != required:
                raise ValueError(
                    f"Node {node_id!r} requires {required} input state(s), "
                    f"received {len(resolved_states)}."
                )

        kwargs = self._operation_kwargs(node)
        primary_state = resolved_states[0] if resolved_states else None
        primary_input = resolved_inputs[0]
        if node.operation_id in CELLPROFILER_2D_OPERATION_IDS:
            for state in resolved_states:
                if (
                    not isinstance(state, ImageState)
                    or len(state.shape) != 2
                    or len(state.axes) != 2
                    or tuple(axis.name.casefold() for axis in state.axes) != ("y", "x")
                    or any(axis.type != "space" for axis in state.axes)
                ):
                    raise ValueError(
                        f"{node.title} requires one 2D YX image on every input. "
                        "Use Select Axis Slice / Extract Channel to select a "
                        "plane explicitly; use Reorder Axes for non-YX input. "
                        "For volumetric growth use Marker-Controlled Watershed."
                    )
        if node.operation_id == "colocalization_mask":
            _validate_colocalization_mask_scalar_inputs(node, resolved_states)
            if not axis_contract_only:
                for value in resolved_inputs:
                    if isinstance(value, np.ndarray):
                        _operations._validate_colocalization_mask_integer_range(value)
        if node.operation_id in {"mask_to_3d_mesh", "labels_to_3d_mesh"}:
            mask_mesh_axes(getattr(primary_input, "shape", ()), primary_state)
        _validate_operation_axis_semantics(node, primary_state, kwargs)
        self._inject_progress_context(
            spec,
            kwargs,
            node_id,
            progress_callback,
            cancel_callback,
        )
        if node.operation_id in SPATIAL_OPERATIONS and not (
            node.operation_id == "measure_3d_mesh_morphology"
            and isinstance(primary_state, MeshState)
        ):
            spatial_mode = kwargs.get("spatial_mode", "Auto from axes")
            if node.operation_id == "clear_border_objects":
                spatial_mode = "Auto from axes"
            if node.operation_id in {
                "skeletonize", "skeletonize_labels", "analyze_skeleton_per_label"
            }:
                _validate_skeletonize_auto_axes(
                    node,
                    primary_state,
                    spatial_mode,
                )
            resolved_spatial_ndim = _resolved_spatial_ndim(
                primary_state,
                primary_input,
                spatial_mode,
                operation_title=node.title,
            )
            kwargs["resolved_spatial_ndim"] = resolved_spatial_ndim
            node.params["resolved_spatial_ndim"] = resolved_spatial_ndim
        _validate_positional_spatial_layout(node, primary_state, kwargs)
        if node.operation_id == "extract_time_point":
            axis = (
                _metadata.explicit_time_axis_index(primary_state)
                if isinstance(primary_state, ImageState)
                else None
            )
            if axis is None:
                raise ValueError(
                    "Extract Time Point requires exactly one explicit time axis. "
                    "Declare the T axis in Image Source or Reorder Axes."
                )
            kwargs["time_axis"] = axis
        if node.operation_id in {"skeletonize", "skeletonize_labels"} or (
            node.operation_id == "analyze_skeleton_per_label" and required == 1
        ):
            _operations._skeletonize_method(
                kwargs.get("method", "Auto"),
                spatial_ndim=int(kwargs["resolved_spatial_ndim"]),
            )

        if axis_contract_only:
            if multiple_inputs:
                self._validate_multi_input_grids(
                    node,
                    list(resolved_states),
                    kwargs,
                )
            if node.operation_id == "born_wolf_psf" and isinstance(
                primary_state,
                ImageState,
            ):
                kwargs["axis_names"] = tuple(
                    axis.name for axis in primary_state.axes
                )
                kwargs["axis_types"] = tuple(
                    axis.type for axis in primary_state.axes
                )
                kwargs["axis_scales"] = tuple(
                    axis.scale for axis in primary_state.axes
                )
                kwargs["axis_units"] = tuple(
                    axis.unit for axis in primary_state.axes
                )
                kwargs["channel_emission_wavelengths"] = tuple(
                    channel.emission_wavelength for channel in primary_state.channels
                )
                kwargs["channel_emission_wavelength_units"] = tuple(
                    channel.emission_wavelength_unit
                    for channel in primary_state.channels
                )
                kwargs["channel_excitation_wavelengths"] = tuple(
                    channel.excitation_wavelength
                    for channel in primary_state.channels
                )
                kwargs["channel_excitation_wavelength_units"] = tuple(
                    channel.excitation_wavelength_unit
                    for channel in primary_state.channels
                )
                kwargs["objective_lens_na"] = primary_state.acquisition.objective_na
                kwargs["objective_refractive_index"] = (
                    primary_state.acquisition.refractive_index
                )
                self._sync_born_wolf_psf_resolution(node, primary_input, kwargs)
            if node.operation_id == "reorder_axes" and isinstance(
                primary_state,
                ImageState,
            ):
                kwargs["axis_names"] = tuple(
                    axis.name for axis in primary_state.axes
                )
            return PreparedNodeCall(
                node_id=node_id,
                operation_id=node.operation_id,
                cpu_function=spec.function,
                inputs=resolved_inputs,
                input_states=resolved_states,
                kwargs=kwargs,
                multiple_inputs=multiple_inputs,
                output_port_count=len(self.output_ports(node_id)),
            )

        if multiple_inputs:
            self._prepare_multi_input_kwargs(
                node,
                list(resolved_inputs),
                list(resolved_states),
                kwargs,
            )
        else:
            self._prepare_single_input_kwargs(
                node,
                primary_input,
                primary_state,
                kwargs,
            )

        return PreparedNodeCall(
            node_id=node_id,
            operation_id=node.operation_id,
            cpu_function=spec.function,
            inputs=resolved_inputs,
            input_states=resolved_states,
            kwargs=kwargs,
            multiple_inputs=multiple_inputs,
            output_port_count=len(self.output_ports(node_id)),
        )

    def _prepare_multi_input_kwargs(
        self,
        node: GraphNode,
        source_outputs: list[Any],
        input_states: list[ImageState | TableState | None],
        kwargs: dict[str, Any],
    ) -> None:
        if "input_states" in (
            REGISTRATION_RUNTIME_KEYWORDS.get(node.operation_id, ())
            or DETECTION_RUNTIME_KEYWORDS.get(node.operation_id, ())
            or TIME_DETECTION_RUNTIME_KEYWORDS.get(node.operation_id, ())
        ):
            kwargs["input_states"] = tuple(input_states)
        if (
            node.operation_id == "intensity_histogram"
            and input_states
            and isinstance(input_states[0], ImageState)
        ):
            input_state = input_states[0]
            kwargs["source_name"] = input_state.source_name
            channel_axis = _explicit_image_state_channel_axis(input_state)
            if channel_axis is not None:
                kwargs["channel_axis"] = channel_axis
                kwargs["channel_axis_name"] = input_state.axes[channel_axis].name
                kwargs["channel_names"] = tuple(
                    channel.name for channel in input_state.channels
                )
                kwargs["channel_colors"] = tuple(
                    channel.color if channel.color is not None else ""
                    for channel in input_state.channels
                )
        if node.operation_id == "combine_channels":
            derived_axis = _default_combined_channel_axis(input_states[0])
            kwargs["channel_axis"] = derived_axis
            node.params["channel_axis"] = derived_axis
        if node.operation_id in LABEL_METADATA_MULTI_INPUT_OPERATIONS:
            labels_state = input_states[0]
            spatial_mode = kwargs.get("spatial_mode", "Auto from axes")
            resolved_spatial_ndim = _resolved_spatial_ndim(
                labels_state,
                source_outputs[0],
                spatial_mode,
                operation_title=node.title,
            )
            kwargs["resolved_spatial_ndim"] = resolved_spatial_ndim
            node.params["resolved_spatial_ndim"] = resolved_spatial_ndim
            if isinstance(labels_state, ImageState):
                kwargs["axis_names"] = tuple(axis.name for axis in labels_state.axes)
                kwargs["axis_types"] = tuple(axis.type for axis in labels_state.axes)
                kwargs["axis_scales"] = tuple(axis.scale for axis in labels_state.axes)
                kwargs["axis_units"] = tuple(axis.unit for axis in labels_state.axes)
                kwargs["source_name"] = labels_state.source_name
        if node.operation_id == "filter_labels_by_property":
            labels_state = input_states[0]
            spatial_mode = kwargs.get("spatial_mode", "Auto from axes")
            resolved_spatial_ndim = _resolved_spatial_ndim(
                labels_state,
                source_outputs[0],
                spatial_mode,
                operation_title=node.title,
            )
            kwargs["resolved_spatial_ndim"] = resolved_spatial_ndim
            node.params["resolved_spatial_ndim"] = resolved_spatial_ndim
            if isinstance(labels_state, ImageState):
                kwargs["axis_names"] = tuple(axis.name for axis in labels_state.axes)
                kwargs["axis_types"] = tuple(axis.type for axis in labels_state.axes)
        self._validate_multi_input_grids(node, input_states, kwargs)
        self._sync_colocalization_costes_thresholds(node, source_outputs, kwargs)

    def _prepare_single_input_kwargs(
        self,
        node: GraphNode,
        source_output: Any,
        input_state: ImageState | TableState | None,
        kwargs: dict[str, Any],
    ) -> None:
        if node.operation_id == "skeletonize_labels" and isinstance(
            input_state, ImageState
        ):
            kwargs["axis_names"] = tuple(axis.name for axis in input_state.axes)
            kwargs["axis_types"] = tuple(axis.type for axis in input_state.axes)
        if node.operation_id in {"save_output", "mask_to_3d_mesh", "labels_to_3d_mesh"}:
            kwargs["image_state"] = input_state
        if node.operation_id in {
            "measure_objects",
            "analyze_skeleton",
            "measure_skeleton_branches",
            "skeleton_graph_tables",
            "measure_overall_skeleton_network",
            "measure_3d_mesh_morphology",
        } and isinstance(input_state, ImageState):
            kwargs["axis_names"] = tuple(axis.name for axis in input_state.axes)
            kwargs["axis_types"] = tuple(axis.type for axis in input_state.axes)
            kwargs["axis_scales"] = tuple(axis.scale for axis in input_state.axes)
            kwargs["axis_units"] = tuple(axis.unit for axis in input_state.axes)
            kwargs["source_name"] = input_state.source_name
        if node.operation_id == "intensity_histogram" and isinstance(
            input_state,
            ImageState,
        ):
            kwargs["source_name"] = input_state.source_name
            channel_axis = _explicit_image_state_channel_axis(input_state)
            if channel_axis is not None:
                kwargs["channel_axis"] = channel_axis
                kwargs["channel_axis_name"] = input_state.axes[channel_axis].name
                kwargs["channel_names"] = tuple(
                    channel.name for channel in input_state.channels
                )
                kwargs["channel_colors"] = tuple(
                    channel.color if channel.color is not None else ""
                    for channel in input_state.channels
                )
        if node.operation_id == "prune_skeleton_branches" and isinstance(
            input_state,
            ImageState,
        ):
            kwargs["axis_scales"] = tuple(axis.scale for axis in input_state.axes)
            kwargs["axis_units"] = tuple(axis.unit for axis in input_state.axes)
        if node.operation_id == "reorder_axes" and isinstance(input_state, ImageState):
            kwargs["axis_names"] = tuple(axis.name for axis in input_state.axes)
        if node.operation_id == "crop_stack" and isinstance(input_state, ImageState):
            channel_axis = _operations._validated_filter_channel_axis(
                kwargs.get("channel_axis"),
                len(input_state.shape),
                operation="Crop stack",
            )
            if channel_axis is None:
                channel_axis = _explicit_crop_channel_axis_index(input_state)
                if channel_axis is not None:
                    kwargs["channel_axis"] = channel_axis
            xy_axis_indices = _crop_runtime_xy_axis_indices(
                input_state,
                channel_axis=channel_axis,
            )
            if xy_axis_indices is None and len(input_state.shape) >= 2:
                raise ValueError(
                    "Crop stack cannot resolve two safe Y/X axes. Declare an "
                    "exact Y/X mapping or choose a channel axis explicitly."
                )
            kwargs["axis_names"] = _crop_runtime_axis_names(
                input_state,
                xy_axis_indices=xy_axis_indices,
            )
            kwargs["z_axis_explicit"] = (
                _explicit_crop_z_axis_index(
                    input_state,
                    channel_axis=channel_axis,
                )
                is not None
            )
        if node.operation_id in {
            "project_image",
            "orthogonal_projection",
            "rescale_axes",
            "split_axis",
            "split_channels",
            "extract_channel",
        } and isinstance(input_state, ImageState):
            kwargs["axis_names"] = tuple(axis.name for axis in input_state.axes)
            kwargs["axis_types"] = tuple(axis.type for axis in input_state.axes)
            if node.operation_id == "orthogonal_projection":
                kwargs["axis_scales"] = tuple(axis.scale for axis in input_state.axes)
                kwargs["axis_units"] = tuple(axis.unit for axis in input_state.axes)
            if node.operation_id == "rescale_axes":
                kwargs["input_kind"] = input_state.kind
        if node.operation_id == "born_wolf_psf" and isinstance(
            input_state,
            ImageState,
        ):
            kwargs["axis_names"] = tuple(axis.name for axis in input_state.axes)
            kwargs["axis_types"] = tuple(axis.type for axis in input_state.axes)
            kwargs["axis_scales"] = tuple(axis.scale for axis in input_state.axes)
            kwargs["axis_units"] = tuple(axis.unit for axis in input_state.axes)
            kwargs["channel_emission_wavelengths"] = tuple(
                channel.emission_wavelength for channel in input_state.channels
            )
            kwargs["channel_emission_wavelength_units"] = tuple(
                channel.emission_wavelength_unit for channel in input_state.channels
            )
            kwargs["channel_excitation_wavelengths"] = tuple(
                channel.excitation_wavelength for channel in input_state.channels
            )
            kwargs["channel_excitation_wavelength_units"] = tuple(
                channel.excitation_wavelength_unit for channel in input_state.channels
            )
            kwargs["objective_lens_na"] = input_state.acquisition.objective_na
            kwargs["objective_refractive_index"] = (
                input_state.acquisition.refractive_index
            )
        if node.operation_id == "born_wolf_psf":
            self._sync_born_wolf_psf_resolution(node, source_output, kwargs)
        if node.operation_id == "composite_to_rgb" and isinstance(
            input_state,
            ImageState,
        ):
            channel_axis_mode = _resolved_composite_channel_axis_mode(kwargs)
            kwargs["channel_axis_mode"] = channel_axis_mode
            if channel_axis_mode == COMPOSITE_RGB_AUTO:
                channel_axis = _image_state_channel_axis(input_state)
                if channel_axis is not None:
                    kwargs["channel_axis"] = channel_axis
            try:
                resolved_channel_axis = int(kwargs.get("channel_axis", -1))
            except Exception:
                resolved_channel_axis = -1
            if 0 <= resolved_channel_axis < len(input_state.axes):
                kwargs["channel_axis_semantics"] = input_state.axes[
                    resolved_channel_axis
                ].name
            mapping_mode = _resolved_composite_mapping_mode(kwargs)
            kwargs["mapping_mode"] = mapping_mode
            declared_channel_axis = _image_state_channel_axis(input_state)
            if (
                mapping_mode == COMPOSITE_RGB_AUTO
                and input_state.channels
                and declared_channel_axis is not None
                and resolved_channel_axis == declared_channel_axis
            ):
                kwargs["channel_colors"] = tuple(
                    channel.color if channel.color is not None else ""
                    for channel in input_state.channels
                )
            elif mapping_mode == COMPOSITE_RGB_AUTO:
                kwargs["channel_colors"] = ()

    def finalize_node_call(
        self,
        call: PreparedNodeCall,
        output: Any,
    ) -> list[tuple[Any, ImageState | TableState | None]]:
        """Apply the authoritative host metadata transform to a raw result."""
        node = self.nodes[call.node_id]
        if call.operation_id != node.operation_id:
            raise ValueError(
                f"Prepared call operation {call.operation_id!r} does not match "
                f"node {call.node_id!r}."
            )
        spec = self.operation_spec(node.operation_id)
        input_states = list(call.input_states)
        if node.operation_id in {"measure_objects", "measure_objects_intensity"}:
            from napari_vipp.core.observation_series import (
                OBJECT_OBSERVATION_REVISION_KEY,
                attach_object_observations,
            )

            output = attach_object_observations(
                output,
                call.inputs[0],
                input_states[0],
                progress_context=call.kwargs.get("progress"),
                source_revision=call.kwargs.get(OBJECT_OBSERVATION_REVISION_KEY),
            )
        if node.operation_id == "build_tracks":
            return [
                (table, table_state_from_data(
                    table,
                    history=_table_history(input_states, node.title, table),
                    source_name=_combined_source_name(input_states),
                ))
                for table in output
            ]
        if node.operation_id == "template_match":
            from napari_vipp.core.detection import template_match_states_from_outputs

            scores, valid = output
            score_state, mask_state = template_match_states_from_outputs(
                call.inputs[0],
                call.inputs[1],
                input_states[0],
                input_states[1],
                scores,
                valid,
                progress_context=call.kwargs.get("progress"),
            )
            history = _combined_history(input_states)
            return [
                (scores, replace(score_state, history=history + score_state.history)),
                (valid, replace(mask_state, history=history + mask_state.history)),
            ]
        if node.operation_id == "estimate_registration":
            transform, diagnostics = output
            return [
                (transform, transform.state),
                (
                    diagnostics,
                    table_state_from_data(
                        diagnostics,
                        history=_table_history(input_states, node.title, diagnostics),
                        source_name=_combined_source_name(input_states),
                    ),
                ),
            ]
        if node.operation_id == "apply_transform":
            from napari_vipp.core.transforms import apply_transform_output_state

            return [
                (
                    data,
                    apply_transform_output_state(
                        input_states[0],
                        call.inputs[1],
                        data,
                        mask=index == 1,
                    ),
                )
                for index, data in enumerate(output)
            ]
        if spec.output_type == "plot":
            history = _combined_history(input_states) + (
                f"{node.title}: {output.recipe.plot_type}; "
                f"{output.counts.plotted_points} points; "
                f"{output.counts.excluded_rows} excluded input rows; "
                f"{output.recipe.point_unit}",
            )
            return [(output, plot_state_from_data(output, history=history))]
        if spec.output_type == "mesh" or (
            node.operation_id == "save_output" and is_mesh_data(output)
        ):
            return [(output, output.state)]
        if node.operation_id == "analyze_skeleton_per_label":
            if not isinstance(output, (tuple, list)) or len(output) != 2:
                raise ValueError(
                    "Analyze Skeleton per Label must return object "
                    "and component tables."
                )
            results = []
            for port, table in zip(spec.output_ports, output, strict=True):
                history = _table_history(
                    input_states, f"{node.title} ({port.label})", table
                )
                if len(call.inputs) == 1:
                    history += (
                        _metadata._skeletonize_history(node.title, dict(call.kwargs))
                        + "; independent original labels; preserved label_id",
                    )
                else:
                    history += (
                        f"{node.title}: analyzed supplied labeled skeleton; "
                        "preserved label_id",
                    )
                history += (
                    "Skeleton graph: full-neighborhood components within each "
                    "original label; "
                    "physical edge lengths require explicit compatible spatial units",
                )
                state = table_state_from_data(
                    table,
                    history=history,
                    source_name=getattr(input_states[0], "source_name", ""),
                )
                results.append((table, state))
            return results
        if call.multiple_inputs:
            if spec.output_type == "table":
                history = _table_history(input_states, node.title, output)
                state = table_state_from_data(
                    output,
                    history=history,
                    source_name=_combined_source_name(input_states),
                )
                return [(output, state)]
            state = transform_multi_input_image_state(
                output,
                input_states,
                operation_id=node.operation_id,
                operation_title=node.title,
                params=self._public_params(dict(call.kwargs)),
            )
            return [(output, state)]

        input_state = input_states[0] if input_states else None
        if spec.is_multi_output:
            return self._split_node_outputs(node, spec, output, input_state)
        if node.operation_id == "batch_output":
            return [(output, input_state)]
        if spec.output_type == "table":
            history = _table_history(input_state, node.title, output)
            state = table_state_from_data(
                output,
                history=history,
                source_name=getattr(input_state, "source_name", ""),
            )
            return [(output, state)]
        keyword_arguments = dict(call.kwargs)
        transform_params = self._public_params(node.params)
        if node.operation_id == "born_wolf_psf":
            transform_params = {
                **transform_params,
                **{
                    name: keyword_arguments.get(name, transform_params.get(name))
                    for name in BORN_WOLF_PSF_AUTO_PARAMETERS
                },
                "channel": keyword_arguments.get(
                    "channel",
                    transform_params.get("channel"),
                ),
            }
        if node.operation_id == "composite_to_rgb":
            transform_params = {
                **transform_params,
                "resolved_channel_axis": keyword_arguments.get("channel_axis"),
                "channel_axis_semantics": keyword_arguments.get(
                    "channel_axis_semantics",
                    "",
                ),
                "resolved_channel_axis_mode": keyword_arguments.get(
                    "channel_axis_mode"
                ),
                "resolved_mapping_mode": keyword_arguments.get("mapping_mode"),
                "resolved_channel_colors": keyword_arguments.get(
                    "channel_colors",
                    (),
                ),
                "output_dtype": str(getattr(output, "dtype", "floating RGB")),
            }
        if node.operation_id == "crop_stack":
            transform_params = {
                **transform_params,
                "axis_names": keyword_arguments.get("axis_names", ()),
            }
        state = transform_image_state(
            output,
            input_state,
            operation_id=node.operation_id,
            operation_title=node.title,
            params=transform_params,
        )
        return [(output, state)]

    def predict_shape_preserving_node_states(
        self,
        call: PreparedNodeCall,
        *,
        output_dtype_policy_ids: tuple[str, ...] = ("dtype-same-v1",),
    ) -> tuple[ImageState | None, ...]:
        """Carry preparation metadata through a resident device operation.

        This prediction never inspects the device value.  It is intentionally
        limited to one-output, shape-preserving image declarations with a
        static output dtype policy. Callers must finalize any materialized host
        output with :meth:`finalize_node_call` before committing it to the cache.
        """
        if call.output_port_count != 1 or len(output_dtype_policy_ids) != 1:
            raise ValueError(
                "Resident metadata prediction currently requires one output."
            )
        input_state = call.input_states[0] if call.input_states else None
        if input_state is None:
            return (None,)
        if not isinstance(input_state, ImageState):
            raise TypeError("Resident image metadata requires an ImageState input.")
        node = self.nodes[call.node_id]
        dtype_policy = str(output_dtype_policy_ids[0]).strip()
        if dtype_policy == "dtype-same-v1":
            output_dtype = np.dtype(input_state.dtype)
        elif dtype_policy.startswith("fixed:"):
            output_dtype = np.dtype(dtype_policy.partition(":")[2])
        else:
            raise ValueError(
                f"Resident metadata cannot project output dtype policy "
                f"{dtype_policy!r}."
            )
        if call.multiple_inputs:
            image_states = [
                state for state in call.input_states if isinstance(state, ImageState)
            ]
            history_item = _metadata._multi_input_history(
                image_states,
                node.operation_id,
                node.title,
                dict(call.kwargs),
            )
            channels = _metadata._multi_input_channels(
                image_states,
                node.operation_id,
                dict(call.kwargs),
            )
        else:
            history_item = _metadata._operation_history(
                input_state,
                node.operation_id,
                node.title,
                self._public_params(node.params),
            )
            channels = _metadata._transformed_channels(
                input_state,
                node.operation_id,
                self._public_params(node.params),
            )
        kind = _metadata._lazy_kind_label(
            output_dtype,
            input_state.shape,
            input_state.axes,
        )
        return (
            _metadata._with_operation_kind(
                replace(
                    input_state,
                    dtype=output_dtype.name,
                    kind=kind,
                    bit_depth=_metadata._bit_depth_label(output_dtype),
                    memory=_metadata._memory_label(
                        int(np.prod(input_state.shape, dtype=np.int64))
                        * output_dtype.itemsize
                    ),
                    history=input_state.history + (history_item,),
                    channels=channels,
                    acquisition=_metadata._transformed_acquisition(
                        input_state,
                        node.operation_id,
                        self._public_params(node.params),
                    ),
                    value_range=DEFERRED_VALUE_RANGE,
                    value_pattern="",
                ),
                node.operation_id,
            ),
        )

    def _predict_exact_multi_input_image_state(
        self,
        call: PreparedNodeCall,
        *,
        output_shape: tuple[int, ...],
        output_dtype: np.dtype,
    ) -> ImageState | None:
        """Project reviewed multi-input metadata without scanning output pixels."""

        image_states = [
            state for state in call.input_states if isinstance(state, ImageState)
        ]
        if not image_states:
            return None
        first = image_states[0]
        node = self.nodes[call.node_id]
        params = dict(call.kwargs)
        output = self._axis_contract_proxy(output_shape, output_dtype)
        axes = _metadata._multi_input_axes(
            first.axes,
            output,
            operation_id=node.operation_id,
            params=params,
        )
        channels = _metadata._multi_input_channels(
            image_states,
            node.operation_id,
            params,
        )
        history_item = _metadata._multi_input_history(
            image_states,
            node.operation_id,
            node.title,
            params,
        )
        state = self._axis_contract_replaced_state(
            first,
            output_shape,
            axes,
            output_dtype,
            operation_id=node.operation_id,
            history_item=history_item,
            channels=channels,
        )
        if node.operation_id in {
            "colocalization_scatter_plot",
            "masked_colocalization_scatter_plot",
        }:
            state = replace(
                state,
                axes=tuple(replace(axis, source_axis=None) for axis in state.axes),
            )
        return state

    def _validate_multi_input_grids(
        self,
        node: GraphNode,
        input_states: list[ImageState | TableState | None],
        kwargs: dict[str, Any],
    ) -> None:
        """Enforce explicit physical-grid contracts before array operations."""
        if node.operation_id == "mask_image":
            if (
                len(input_states) >= 2
                and isinstance(input_states[0], ImageState)
                and isinstance(input_states[1], ImageState)
            ):
                kwargs["mask_axis_mapping"] = validate_mask_broadcast_image_states(
                    input_states[0],
                    input_states[1],
                    operation_title=node.title,
                )
            return

        if node.operation_id in PSF_SAMPLING_GRID_OPERATIONS:
            if (
                len(input_states) >= 2
                and isinstance(input_states[0], ImageState)
                and isinstance(input_states[1], ImageState)
            ):
                validate_psf_image_states(
                    input_states[0],
                    input_states[1],
                    spatial_ndim=int(kwargs["resolved_spatial_ndim"]),
                    operation_title=node.title,
                )
            return

        if node.operation_id not in SAME_SHAPE_GRID_OPERATIONS:
            return
        ports = self.input_ports(node.id)
        image_inputs = [
            (state, ports[index].label if index < len(ports) else f"Input {index + 1}")
            for index, state in enumerate(input_states)
            if isinstance(state, ImageState)
        ]
        if len(image_inputs) < 2:
            return

        # Some operations intentionally support a projected/broadcast mask or
        # RGB reduction.  Their operation-level shape checks remain authoritative;
        # this contract covers every group that claims the same sampled shape.
        shape_groups: dict[
            tuple[int, ...],
            list[tuple[ImageState, str]],
        ] = {}
        for state, label in image_inputs:
            shape_groups.setdefault(state.shape, []).append((state, label))
        for same_shape_inputs in shape_groups.values():
            validate_aligned_image_states(
                tuple(state for state, _label in same_shape_inputs),
                input_labels=tuple(label for _state, label in same_shape_inputs),
                operation_title=node.title,
            )

    def _inject_progress_context(
        self,
        spec: OperationSpec,
        kwargs: dict[str, Any],
        node_id: str,
        progress_callback: Callable[[str, int, int, str], None] | None,
        cancel_callback: Callable[[], bool] | None,
    ) -> None:
        if spec.function is None:
            return
        if "progress" not in inspect.signature(spec.function).parameters:
            return
        kwargs["progress"] = ProgressContext(
            cancelled=cancel_callback,
            reporter=(
                None
                if progress_callback is None
                else lambda update: progress_callback(
                    node_id,
                    update.current,
                    update.total,
                    update.message,
                )
            ),
        )

    def _split_node_outputs(
        self,
        node: GraphNode,
        spec: OperationSpec,
        outputs_seq: Any,
        input_state: ImageState | None,
    ) -> list[tuple[Any, ImageState | TableState | None]]:
        arrays = list(outputs_seq)
        if spec.output_factory is not None:
            ports: tuple[OutputSpec, ...] = spec.output_factory(len(arrays))
        else:
            ports = spec.output_ports
        if node.operation_id == "born_wolf_psf":
            ports = self._labeled_born_wolf_psf_ports(node.id, ports)
        ports = self._resolved_output_port_types(node.id, ports)
        results: list[tuple[Any, ImageState | None]] = []
        for index, port in enumerate(ports):
            data = arrays[index] if index < len(arrays) else None
            if data is None:
                results.append((None, None))
                continue
            if port.output_type == "table" or spec.output_type == "table":
                label = f"{node.title} ({port.label})"
                state = table_state_from_data(
                    data,
                    history=_table_history(input_state, label, data),
                    source_name=getattr(input_state, "source_name", ""),
                )
                results.append((data, state))
                continue
            params = self._public_params(node.params)
            if node.operation_id == "born_wolf_psf":
                params = self._born_wolf_output_transform_params(node, index)
            if node.operation_id == "cellprofiler_primary_objects":
                state = transform_image_state(
                    data,
                    input_state,
                    operation_id=node.operation_id,
                    operation_title=f"{node.title} ({port.label})",
                    params=params,
                )
            else:
                state = transform_split_output_state(
                    data,
                    input_state,
                    operation_id=node.operation_id,
                    operation_title=node.title,
                    port_name=port.label,
                    params=params,
                )
            results.append((data, state))
        return results

    def _born_wolf_output_transform_params(
        self,
        node: GraphNode,
        index: int,
    ) -> dict[str, Any]:
        params = self._public_params(node.params)
        channel_resolutions = node.params.get("_vipp_psf_channel_resolutions")
        if not isinstance(channel_resolutions, list):
            return params
        if not 0 <= index < len(channel_resolutions):
            return params
        item = channel_resolutions[index]
        if not isinstance(item, dict):
            return params
        values = item.get("values")
        if not isinstance(values, dict):
            return params
        return {
            **params,
            **{
                name: values[name]
                for name in (*BORN_WOLF_PSF_AUTO_PARAMETERS, "channel")
                if name in values
            },
        }

    def _input_sources(self, node_id: str) -> list[str]:
        return [
            connection.source_id
            for connection in self._scientific_input_connections(node_id)
        ]

    def _input_connections(self, node_id: str) -> list[GraphConnection]:
        return sorted(
            (
                connection
                for connection in self.connections
                if connection.target_id == node_id
            ),
            key=lambda connection: connection.target_port,
        )

    def _bypass_primary_connection(
        self,
        node_id: str,
    ) -> GraphConnection | None:
        """Return the unique target-port-0 connection for a bypass splice."""

        primary = tuple(
            connection
            for connection in self.connections
            if connection.target_id == node_id and connection.target_port == 0
        )
        return primary[0] if len(primary) == 1 else None

    def _scientific_input_connections(
        self,
        node_id: str,
    ) -> list[GraphConnection]:
        """Return inputs that contribute to the authored scientific result."""

        connections = self._input_connections(node_id)
        if not self.node_is_bypassed(node_id):
            return connections
        return [
            connection for connection in connections if connection.target_port == 0
        ]

    def input_port_count(self, node_id: str) -> int:
        node = self.nodes.get(node_id)
        if node is None or not node.has_input:
            return 0
        spec = self.operation_spec(node.operation_id)
        if node.operation_id in {
            "estimate_registration",
            "compare_images",
            "find_peaks",
            "detect_spots_per_frame",
        }:
            return self._required_inputs_for(node)
        if spec.inputs:
            return len(spec.inputs)
        if self._node_accepts_multiple_inputs(node):
            return self._required_inputs_for(node)
        return 1

    def _node_accepts_multiple_inputs(self, node: GraphNode) -> bool:
        spec = self.operation_spec(node.operation_id)
        return bool(spec.inputs) or node.max_inputs is None or node.max_inputs != 1

    def _max_inputs_for(self, node: GraphNode) -> int | None:
        if node.operation_id in {
            "estimate_registration",
            "compare_images",
            "find_peaks",
            "detect_spots_per_frame",
        }:
            return self._required_inputs_for(node)
        if node.max_inputs is None:
            return None
        return max(int(node.max_inputs), 1)

    def _required_inputs_for(self, node: GraphNode) -> int:
        if node.operation_id == "review_images":
            # Both ports stay visible, but Image B is an optional comparison.
            return 1
        if node.operation_id == "estimate_registration":
            return 1 if node.params.get("mode") == "Time series" else 2
        if node.operation_id == "compare_images":
            return 3 if node.params.get("use_mask", False) else 2
        if node.operation_id == "find_peaks":
            return 2 if node.params.get("use_mask", False) else 1
        if node.operation_id == "detect_spots_per_frame":
            return 2 if node.params.get("mode") == "Template match" else 1
        spec = self.operation_spec(node.operation_id)
        if node.operation_id == "analyze_skeleton_per_label":
            return 2 if any(
                connection.target_port == 1
                for connection in self._input_connections(node.id)
            ) else 1
        if spec.inputs:
            return len(spec.inputs)
        if "input_count" in node.params:
            maximum = self._max_inputs_for(node)
            requested = max(int(node.params.get("input_count", 1)), 1)
            return min(requested, maximum) if maximum is not None else requested
        return 1

    def _target_port_for_connection(
        self,
        target: GraphNode,
        existing_targets: list[GraphConnection],
        requested_port: int | None,
        source_output_type: str,
    ) -> int | None:
        maximum = self._max_inputs_for(target)
        if requested_port is not None:
            port = int(requested_port)
            if port < 0:
                return None
            if maximum is not None and port >= maximum:
                return None
            if not self._types_compatible(
                source_output_type,
                self._input_type_for_port(target, port),
            ):
                return None
            return port

        used = {connection.target_port for connection in existing_targets}
        limit = maximum if maximum is not None else len(used) + 1
        for port in range(limit):
            if port not in used and self._types_compatible(
                source_output_type,
                self._input_type_for_port(target, port),
            ):
                return port
        return None

    def _input_type_for_port(self, node: GraphNode, port: int | None) -> str | None:
        spec = self.operation_spec(node.operation_id)
        port_index = 0 if port is None else int(port)
        if spec.inputs and 0 <= port_index < len(spec.inputs):
            return spec.inputs[port_index].input_type
        return node.input_type

    def _would_create_cycle(self, source_id: str, target_id: str) -> bool:
        downstream = {target_id}
        frontier = [target_id]
        while frontier:
            current = frontier.pop()
            for connection in self.connections:
                if connection.source_id != current:
                    continue
                if connection.target_id == source_id:
                    return True
                if connection.target_id not in downstream:
                    downstream.add(connection.target_id)
                    frontier.append(connection.target_id)
        return False

    def _types_compatible(self, output_type: str, input_type: str | None) -> bool:
        if input_type is None or input_type == "any" or output_type == "any":
            return True
        if input_type == "array":
            return output_type in {"array", "image", "mask", "labels"}
        if input_type == "array_or_mesh":
            return output_type in {"array", "image", "mask", "labels", "mesh"}
        if input_type == "mask_or_labels":
            return output_type in {"mask", "labels"}
        if input_type == "mask_or_labels_or_mesh":
            return output_type in {"mask", "labels", "mesh"}
        if input_type == "table":
            return output_type == "table"
        return output_type == input_type


def _table_history(input_states, operation_title: str, table) -> tuple[str, ...]:
    if isinstance(input_states, (list, tuple)):
        states = input_states
    else:
        states = (input_states,)
    prior = _combined_history(states)
    row_count = getattr(table, "row_count", 0)
    table_kind = str(getattr(table, "table_kind", "")).lower()
    if table_kind == "3d mesh morphology" and any(
        isinstance(state, MeshState) for state in states
    ):
        return prior + (
            f"{operation_title}: measured supplied mesh geometry as {row_count} row; "
            "no remeshing or voxel filtering",
        )
    if table_kind == "skeleton per-label summary":
        noun = "original label" if row_count == 1 else "original labels"
        action = "analyzed"
    elif "histogram" in table_kind:
        noun = "bin" if row_count == 1 else "bins"
        action = "binned"
    elif "graph node" in table_kind:
        noun = "node" if row_count == 1 else "nodes"
        action = "exported"
    elif "graph edge" in table_kind:
        noun = "edge" if row_count == 1 else "edges"
        action = "exported"
    elif "branch summary" in table_kind:
        noun = "group" if row_count == 1 else "groups"
        action = "summarized"
    elif "summary" in table_kind:
        if "skeleton" in table_kind or "network" in table_kind:
            noun = "block" if row_count == 1 else "blocks"
        else:
            noun = "group" if row_count == 1 else "groups"
        action = "summarized"
    elif "overall skeleton network" in table_kind:
        noun = "block" if row_count == 1 else "blocks"
        action = "measured"
    elif "branch" in table_kind:
        noun = "branch" if row_count == 1 else "branches"
        action = "measured"
    elif "skeleton" in table_kind:
        noun = "component" if row_count == 1 else "components"
        action = "analyzed"
    elif "column selection" in table_kind:
        column_count = getattr(table, "column_count", 0)
        noun = "column" if column_count == 1 else "columns"
        return prior + (f"{operation_title}: selected {column_count} {noun}",)
    elif "metadata" in table_kind:
        noun = "row" if row_count == 1 else "rows"
        action = "annotated"
    elif "merge" in table_kind:
        noun = "row" if row_count == 1 else "rows"
        action = "merged"
    else:
        noun = "object" if row_count == 1 else "objects"
        action = "measured"
    return prior + (f"{operation_title}: {action} {row_count} {noun}",)


def _combined_history(states) -> tuple[str, ...]:
    history: list[str] = []
    seen: set[str] = set()
    for state in states:
        for item in tuple(getattr(state, "history", ()) or ()):
            if item in seen:
                continue
            history.append(item)
            seen.add(item)
    return tuple(history)


def _combined_source_name(states) -> str:
    names: list[str] = []
    seen: set[str] = set()
    for state in states:
        name = str(getattr(state, "source_name", "") or "").strip()
        if not name or name in seen:
            continue
        names.append(name)
        seen.add(name)
    return ", ".join(names)


def grouped_palette_specs() -> dict[str, dict[str, list[OperationSpec]]]:
    groups: dict[str, dict[str, list[OperationSpec]]] = {}
    for spec in PALETTE_NODE_LIBRARY:
        subcategory = spec.subcategory or ""
        groups.setdefault(spec.category, {}).setdefault(subcategory, []).append(spec)
    return groups


def _validated_composite_mode(value: Any, *, label: str) -> str:
    if value not in {COMPOSITE_RGB_AUTO, COMPOSITE_RGB_MANUAL}:
        raise ValueError(
            f"Composite → RGB {label} must be {COMPOSITE_RGB_AUTO!r} or "
            f"{COMPOSITE_RGB_MANUAL!r}."
        )
    return str(value)


def _resolved_composite_channel_axis_mode(params: dict[str, Any]) -> str:
    value = params.get("channel_axis_mode")
    if value is not None:
        return _validated_composite_mode(value, label="channel-axis mode")
    channel_axis = params.get("channel_axis", -1)
    if (
        isinstance(channel_axis, Integral)
        and not isinstance(channel_axis, bool)
        and int(channel_axis) >= 0
    ):
        return COMPOSITE_RGB_MANUAL
    return COMPOSITE_RGB_AUTO


def _resolved_composite_mapping_mode(params: dict[str, Any]) -> str:
    value = params.get("mapping_mode")
    if value is not None:
        return _validated_composite_mode(value, label="mapping mode")
    selections = tuple(
        params.get(name, -1)
        for name in ("red_channel", "green_channel", "blue_channel")
    )
    if all(
        isinstance(selection, Integral)
        and not isinstance(selection, bool)
        and int(selection) == -1
        for selection in selections
    ):
        return COMPOSITE_RGB_AUTO
    return COMPOSITE_RGB_MANUAL


def _validate_operation_axis_semantics(
    node: GraphNode,
    state: ImageState | TableState | None,
    kwargs: dict[str, Any],
) -> None:
    image_state = state if isinstance(state, ImageState) else None
    if (
        node.operation_id == "find_label_boundaries"
        and str(kwargs.get("spatial_mode", "Auto from axes")).strip().casefold()
        == "auto from axes"
        and image_state is not None
        and len(image_state.axes) > 2
        and any(
            not axis.is_explicit or axis.type not in {"space", "time", "channel"}
            for axis in image_state.axes
        )
    ):
        raise AmbiguousAxisError(
            f"{node.title} cannot resolve 'Auto from axes' for "
            f"{image_state.axis_order}: every stack axis must have an explicit "
            "spatial, time, or channel meaning. Review the axes at Image Source "
            "(for example, declare Q as Z for depth), or deliberately select "
            "2D YX / 3D ZYX processing.",
            code="ambiguous_label_boundary_axes",
            detected_axes=image_state.axis_order,
            failing_node_id=node.id,
        )
    if node.operation_id in _LUMA_CHANNEL_AXIS_OPERATION_IDS:
        _validate_luma_channel_axis_semantics(node, image_state, kwargs)
    if node.operation_id == "crop_stack":
        _validate_crop_stack_semantics(
            image_state,
            kwargs,
            operation_title=node.title,
            failing_node_id=node.id,
        )
        return
    if node.operation_id == "rescale_axes":
        _validate_rescale_axes_semantics(
            image_state,
            kwargs,
            operation_title=node.title,
            failing_node_id=node.id,
        )
        return
    if node.operation_id in _EXPLICIT_AXIS_METADATA_OPERATIONS:
        _require_explicit_spatial_axes(
            image_state,
            operation_title=node.title,
            purpose="interpret named spatial axes",
            minimum_count=(3 if node.operation_id == "orthogonal_projection" else 1),
        )
        return
    if node.operation_id in _EXPLICIT_CHANNEL_AXIS_OPERATIONS:
        _require_explicit_channel_axis(
            image_state,
            operation_title=node.title,
        )
        return
    if node.operation_id == "composite_to_rgb":
        channel_axis_mode = _resolved_composite_channel_axis_mode(kwargs)
        if channel_axis_mode == COMPOSITE_RGB_MANUAL:
            return
        _require_explicit_channel_axis(
            image_state,
            operation_title=node.title,
        )
        return
    if node.operation_id == "project_image" and not (
        _projection_uses_only_axis_indices(kwargs.get("axes"))
    ):
        _require_explicit_axes(
            image_state,
            operation_title=node.title,
            purpose="choose projection axes automatically or by name",
        )
        return
    if node.operation_id == "born_wolf_psf" and bool(
        kwargs.get("auto_parameters", True)
    ):
        _require_explicit_axes(
            image_state,
            operation_title=node.title,
            purpose="derive PSF sampling and channel parameters",
        )


def _validate_luma_channel_axis_semantics(
    node: GraphNode,
    state: ImageState | None,
    kwargs: Mapping[str, Any],
) -> None:
    """Require luma reduction when metadata declares encoded colour."""
    if state is None or kwargs.get("channel_axis") is not None:
        return

    encoded_axes = tuple(
        (index, axis)
        for index, axis in enumerate(state.axes)
        if axis.is_explicit
        and axis.name.strip().casefold() in {"rgb", "rgba"}
    )
    if not encoded_axes:
        return

    if len(encoded_axes) == 1:
        index, axis = encoded_axes[0]
        declaration = f"encoded {axis.name.strip().upper()} on axis {index}"
        guidance = (
            f"Set RGB/RGBA channel axis to {index} to reduce it to luminance"
        )
    else:
        declaration = "encoded colour on axes " + ", ".join(
            str(index) for index, _axis in encoded_axes
        )
        guidance = "Select the intended RGB/RGBA channel axis"

    raise AmbiguousAxisError(
        f"{node.title} input metadata declares {declaration}, but RGB/RGBA "
        f"channel axis is -1 (scalar). {guidance}, or correct the input axis "
        "metadata.",
        code="encoded_color_requires_channel_axis",
        detected_axes=state.axis_order,
        failing_node_id=node.id,
    )


def _validate_crop_stack_semantics(
    state: ImageState | None,
    kwargs: Mapping[str, Any],
    *,
    operation_title: str,
    failing_node_id: str,
) -> None:
    """Reject positional Z cropping while preserving the established YX crop."""
    z_start, z_end = _operations._crop_margin_values(
        kwargs.get("z_start", 0),
        kwargs.get("z_end", 0),
    )
    if z_start == 0 and z_end == 0:
        return
    channel_axis = (
        None
        if state is None
        else _operations._validated_filter_channel_axis(
            kwargs.get("channel_axis"),
            len(state.shape),
            operation="Crop stack",
        )
    )
    if state is not None and _explicit_crop_z_axis_index(
        state,
        channel_axis=channel_axis,
    ) is not None:
        return
    detected = state.axis_order if state is not None else "unresolved"
    confidence = state.axis_confidence if state is not None else "unknown"
    raise AmbiguousAxisError(
        f"{operation_title} cannot crop Z from {detected} axes with "
        f"{confidence} confidence. Z margins require exactly one explicit Z "
        "spatial axis. If a generic leading axis is truly depth, record an "
        "exact declaration such as QYX -> ZYX first.",
        code="positional_spatial_layout",
        detected_axes=detected,
        required_axes="ZYX",
        failing_node_id=failing_node_id,
    )


def _explicit_crop_z_axis_index(
    state: ImageState,
    *,
    channel_axis: int | None,
) -> int | None:
    """Return Crop Stack's one exact Z axis, never a positional inference."""
    named_z_axes = tuple(
        index
        for index, axis in enumerate(state.axes)
        if axis.name.strip().casefold() == "z"
    )
    if len(named_z_axes) != 1:
        return None
    index = named_z_axes[0]
    axis = state.axes[index]
    if (
        axis.type.strip().casefold() != "space"
        or not axis.is_explicit
        or channel_axis == index
    ):
        return None
    return index


def _explicit_crop_channel_axis_index(state: ImageState) -> int | None:
    """Return Crop Stack's one explicit channel axis, if unambiguous."""
    candidates = tuple(
        index
        for index, axis in enumerate(state.axes)
        if axis.is_explicit
        and (
            axis.type.strip().casefold() == "channel"
            or axis.name.strip().casefold() in {"c", "channel", "rgb", "rgba"}
        )
    )
    return candidates[0] if len(candidates) == 1 else None


def _crop_runtime_axis_names(
    state: ImageState,
    *,
    xy_axis_indices: tuple[int, int] | None,
) -> tuple[str, ...]:
    """Build safe full-rank names for Crop Stack's resolved runtime axes."""
    y_axis, x_axis = xy_axis_indices or (-1, -1)
    names: list[str] = []
    for index, axis in enumerate(state.axes):
        if index == y_axis:
            names.append("y")
        elif index == x_axis:
            names.append("x")
        elif axis.is_explicit:
            names.append(axis.name)
        else:
            names.append(f"axis:{index}")
    return tuple(names)


def _crop_runtime_xy_axis_indices(
    state: ImageState,
    *,
    channel_axis: int | None,
) -> tuple[int, int] | None:
    """Resolve explicit roles, then fill missing roles from inferred axes."""
    if any(
        axis.is_explicit
        and axis.name.strip().casefold() in {"y", "x"}
        and (
            index == channel_axis
            or axis.type.strip().casefold() != "space"
        )
        for index, axis in enumerate(state.axes)
    ):
        return None
    explicit_roles: dict[str, int | None] = {}
    for role in ("y", "x"):
        matches = tuple(
            index
            for index, axis in enumerate(state.axes)
            if index != channel_axis
            and axis.is_explicit
            and axis.type.strip().casefold() == "space"
            and axis.name.strip().casefold() == role
        )
        if len(matches) > 1:
            return None
        explicit_roles[role] = matches[0] if matches else None

    protected = {
        index
        for index, axis in enumerate(state.axes)
        if axis.is_explicit and index not in explicit_roles.values()
    }
    unresolved = tuple(
        index
        for index in range(len(state.axes))
        if index != channel_axis
        and index not in protected
        and index not in explicit_roles.values()
    )
    y_axis = explicit_roles["y"]
    x_axis = explicit_roles["x"]
    if y_axis is None and x_axis is None:
        if len(unresolved) < 2:
            return None
        return unresolved[-2], unresolved[-1]
    if y_axis is None:
        if not unresolved:
            return None
        y_axis = unresolved[-1]
    if x_axis is None:
        if not unresolved:
            return None
        x_axis = unresolved[-1]
    if y_axis == x_axis:
        return None
    return y_axis, x_axis


def _validate_rescale_axes_semantics(
    state: ImageState | None,
    kwargs: dict[str, Any],
    *,
    operation_title: str,
    failing_node_id: str,
) -> None:
    """Permit a reviewed inferred Y/X plane without inferring a Z volume."""
    if state is None:
        if _rescale_request_is_identity_without_shape(kwargs):
            return
        raise AmbiguousAxisError(
            f"{operation_title} cannot resize named axes without image-axis "
            "metadata. Supply explicit metadata or run an identity/no-op.",
            failing_node_id=failing_node_id,
        )

    shape = tuple(int(size) for size in state.shape)
    axis_names = tuple(axis.name for axis in state.axes)
    axis_types = tuple(axis.type for axis in state.axes)
    axis_map = _operations._xyz_axis_indices(
        len(shape),
        axis_names=axis_names,
        axis_types=axis_types,
        shape=shape,
    )
    z_index = axis_map.get("z")
    if _rescale_z_request_is_nontrivial(state, kwargs, z_index) and (
        z_index is None or not _rescale_axis_is_explicit_spatial(state, z_index)
    ):
        _raise_rescale_z_axis_error(
            state,
            operation_title=operation_title,
            failing_node_id=failing_node_id,
        )

    try:
        target_shape = _rescale_axes_target_shape_from_state(state, kwargs)
    except ValueError as exc:
        if "Z spatial mapping" not in str(exc):
            raise
        _raise_rescale_z_axis_error(
            state,
            operation_title=operation_title,
            failing_node_id=failing_node_id,
        )

    if target_shape == shape:
        return
    named_xy = {
        role: tuple(
            index
            for index, axis in enumerate(state.axes)
            if axis.name.strip().casefold() == role and axis.type == "space"
        )
        for role in ("x", "y")
    }
    has_unique_named_xy_pair = all(len(indices) == 1 for indices in named_xy.values())
    for role in ("x", "y"):
        axis_index = axis_map.get(role)
        if axis_index is None or target_shape[axis_index] == shape[axis_index]:
            continue
        axis = state.axes[axis_index]
        explicit_spatial = axis.is_explicit and axis.type == "space"
        inferred_named_role = bool(
            has_unique_named_xy_pair and named_xy[role] == (axis_index,)
        )
        if explicit_spatial or inferred_named_role:
            continue
        detail = f"{state.axis_order} axes with {state.axis_confidence} confidence"
        raise AmbiguousAxisError(
            f"{operation_title} cannot resize {role.upper()} from {detail}. "
            "An inferred plane is accepted only when it carries one unique "
            "space axis named Y and one unique space axis named X; otherwise "
            "supply explicit axis metadata.",
            failing_node_id=failing_node_id,
        )


def _rescale_axes_target_shape_from_state(
    state: ImageState,
    kwargs: Mapping[str, Any],
) -> tuple[int, ...]:
    return _operations._rescale_axes_target_shape(
        state.shape,
        x_scale=kwargs.get("x_scale", 1.0),
        y_scale=kwargs.get("y_scale", 1.0),
        z_scale=kwargs.get("z_scale", 1.0),
        lock_xy=bool(kwargs.get("lock_xy", True)),
        resize_mode=kwargs.get("resize_mode", "Scale factor"),
        x_size=kwargs.get("x_size", 0),
        y_size=kwargs.get("y_size", 0),
        z_size=kwargs.get("z_size", 0),
        axis_names=tuple(axis.name for axis in state.axes),
        axis_types=tuple(axis.type for axis in state.axes),
    )


def _rescale_request_is_identity_without_shape(kwargs: Mapping[str, Any]) -> bool:
    if str(kwargs.get("resize_mode", "Scale factor")).strip().lower().startswith(
        "output"
    ):
        return all(
            _operations._positive_int(kwargs.get(f"{role}_size", 0), 0) == 0
            for role in ("x", "y", "z")
        )
    x_scale = _operations._positive_float(kwargs.get("x_scale", 1.0), 1.0)
    y_scale = (
        x_scale
        if bool(kwargs.get("lock_xy", True))
        else _operations._positive_float(kwargs.get("y_scale", 1.0), 1.0)
    )
    z_scale = _operations._positive_float(kwargs.get("z_scale", 1.0), 1.0)
    return x_scale == y_scale == z_scale == 1.0


def _rescale_z_request_is_nontrivial(
    state: ImageState,
    kwargs: Mapping[str, Any],
    z_index: int | None,
) -> bool:
    if str(kwargs.get("resize_mode", "Scale factor")).strip().lower().startswith(
        "output"
    ):
        current_size = (
            int(state.shape[z_index])
            if z_index is not None
            else int(state.shape[-3])
            if len(state.shape) >= 3
            else 1
        )
        requested_size = _operations._positive_int(
            kwargs.get("z_size", 0),
            current_size,
        )
        return requested_size != current_size
    return (
        _operations._positive_float(kwargs.get("z_scale", 1.0), 1.0) != 1.0
    )


def _rescale_axis_is_explicit_spatial(
    state: ImageState,
    axis_index: int,
) -> bool:
    axis = state.axes[axis_index]
    return bool(axis.is_explicit and axis.type == "space")


def _raise_rescale_z_axis_error(
    state: ImageState,
    *,
    operation_title: str,
    failing_node_id: str,
) -> None:
    detected = state.axis_order or "scalar"
    raise AmbiguousAxisError(
        f"{operation_title} cannot change Z from {detected} axes with "
        f"{state.axis_confidence} confidence. Nontrivial Z resizing requires "
        "an explicit Z spatial mapping. If a generic leading axis is truly "
        "depth, record an explicit declaration such as QYX -> ZYX first.",
        code="positional_spatial_layout",
        detected_axes=detected,
        required_axes="ZYX",
        failing_node_id=failing_node_id,
    )


def _validate_positional_spatial_layout(
    node: GraphNode,
    state: ImageState | TableState | None,
    kwargs: dict[str, Any],
) -> None:
    """Reject explicit layouts that a positional kernel would misinterpret."""
    if not isinstance(state, ImageState) or not state.spatial_axes_explicit:
        return
    required_rank = _positional_spatial_rank(node.operation_id, kwargs)
    if required_rank is None:
        return

    effective_axes = list(state.axes)
    channel_axis = kwargs.get("channel_axis")
    if (
        isinstance(channel_axis, Integral)
        and not isinstance(channel_axis, bool)
        and 0 <= int(channel_axis) < len(effective_axes)
    ):
        selected = effective_axes[int(channel_axis)]
        if selected.is_explicit and not (
            selected.type == "channel"
            or selected.name.strip().casefold() in {"c", "channel", "rgb", "rgba"}
        ):
            raise AmbiguousAxisError(
                f"{node.title} channel axis {int(channel_axis)} "
                f"({selected.name}) conflicts with its explicit "
                f"{selected.type or 'unknown'} axis semantics."
            )
        effective_axes.pop(int(channel_axis))

    required_names = ("z", "y", "x")[-required_rank:]
    if _matches_positional_spatial_layout(effective_axes, required_names):
        return

    detected = "".join(axis.short_label for axis in effective_axes) or "scalar"
    required = "".join(name.upper() for name in required_names)
    channel_hint = None
    if (
        channel_axis is None
        and node.operation_id in SCALAR_DEFAULT_CHANNEL_AXIS_OPERATIONS
    ):
        channel_hint = _unselected_positional_channel_axis(
            effective_axes,
            required_names,
        )
    if channel_hint is not None:
        channel_index, channel = channel_hint
        guidance = (
            f" Set Channel axis to {channel_index} ({channel.short_label}) so "
            "the operation excludes it from the spatial layout. If that axis "
            "metadata is incorrect, correct it at the source; use Declare axes "
            "for batch sources."
        )
    else:
        guidance = (
            " Use Reorder Axes when the axis names are correct but out of "
            "order. If an axis is named incorrectly, correct it at the source; "
            "use Declare axes for batch sources."
        )
    raise AmbiguousAxisError(
        f"{node.title} uses positional {required} processing, but the explicit "
        f"effective axis order is {detected}.{guidance}",
        code="positional_spatial_layout",
        detected_axes=detected,
        required_axes=required,
        failing_node_id=node.id,
    )


def _matches_positional_spatial_layout(
    effective_axes: list[Any],
    required_names: tuple[str, ...],
) -> bool:
    required_rank = len(required_names)
    suffix = effective_axes[-required_rank:]
    suffix_names = tuple(axis.name.strip().casefold() for axis in suffix)
    suffix_is_spatial = all(axis.type == "space" for axis in suffix)
    extra_leading_space = required_rank == 3 and any(
        axis.type == "space" for axis in effective_axes[:-required_rank]
    )
    return (
        len(suffix) == required_rank
        and suffix_names == required_names
        and suffix_is_spatial
        and not extra_leading_space
    )


def _unselected_positional_channel_axis(
    effective_axes: list[Any],
    required_names: tuple[str, ...],
) -> tuple[int, Any] | None:
    candidates = []
    for index, axis in enumerate(effective_axes):
        if not axis.is_explicit or not (
            axis.type == "channel"
            or axis.name.strip().casefold() in {"c", "channel", "rgb", "rgba"}
        ):
            continue
        without_channel = effective_axes[:index] + effective_axes[index + 1 :]
        if _matches_positional_spatial_layout(without_channel, required_names):
            candidates.append((index, axis))
    return candidates[0] if len(candidates) == 1 else None


def _positional_spatial_rank(
    operation_id: str,
    kwargs: dict[str, Any],
) -> int | None:
    if operation_id in _POSITIONAL_YX_OPERATIONS:
        return 2
    if operation_id == "gaussian_blur_3d":
        return 3
    if operation_id in _SLICE_HISTOGRAM_POSITIONAL_OPERATIONS:
        return 2 if kwargs.get("threshold_scope") == "Slice histogram" else None
    if operation_id in _POSITIONAL_RESOLVED_SPATIAL_OPERATIONS:
        value = kwargs.get("resolved_spatial_ndim")
        return int(value) if value in {2, 3} else None
    return None


def _projection_uses_only_axis_indices(value) -> bool:
    if isinstance(value, (list, tuple)):
        values = value
    else:
        values = (value,)
    if not values:
        return False
    for item in values:
        if isinstance(item, Integral) and not isinstance(item, bool):
            continue
        text = str(item or "").strip().casefold()
        if not text.startswith("axis:"):
            return False
        try:
            int(text.removeprefix("axis:"))
        except ValueError:
            return False
    return True


def _require_explicit_axes(
    state: ImageState | None,
    *,
    operation_title: str,
    purpose: str,
) -> None:
    if state is not None and state.axes_explicit:
        return
    detail = (
        "no axis metadata"
        if state is None
        else f"{state.axis_order} axes with {state.axis_confidence} confidence"
    )
    raise AmbiguousAxisError(
        f"{operation_title} cannot {purpose} from {detail}. Supply explicit "
        "OME or layer axis metadata, or choose explicit axis indices where "
        "the operation supports them."
    )


def _require_explicit_spatial_axes(
    state: ImageState | None,
    *,
    operation_title: str,
    purpose: str,
    minimum_count: int = 1,
) -> None:
    if state is not None:
        spatial_axes = tuple(axis for axis in state.axes if axis.type == "space")
        if len(spatial_axes) >= minimum_count and all(
            axis.is_explicit for axis in spatial_axes
        ):
            return
    detail = (
        "no axis metadata"
        if state is None
        else f"{state.axis_order} axes with {state.axis_confidence} confidence"
    )
    required = (
        "an explicit spatial axis"
        if minimum_count == 1
        else f"at least {minimum_count} explicit spatial axes"
    )
    raise AmbiguousAxisError(
        f"{operation_title} cannot {purpose} from {detail}; it requires "
        f"{required}. Supply explicit OME or layer axis metadata, or choose "
        "2D YX or 3D ZYX explicitly where the operation supports that choice."
    )


def _require_explicit_channel_axis(
    state: ImageState | None,
    *,
    operation_title: str,
) -> None:
    if state is not None:
        channel_axes = _image_state_channel_axes(state)
        if len(channel_axes) == 1 and state.axes[channel_axes[0]].is_explicit:
            return
    detail = (
        "no axis metadata"
        if state is None
        else f"{state.axis_order} axes with {state.axis_confidence} confidence"
    )
    raise AmbiguousAxisError(
        f"{operation_title} requires exactly one explicit channel axis; "
        f"{detail} does not establish one unambiguously. Supply explicit OME "
        "or layer axis metadata with one channel axis."
    )


def _node_id(operation_id: str, index: int) -> str:
    if operation_id == "gaussian_blur" and index == 1:
        return "gaussian"
    if operation_id == "otsu_threshold" and index == 1:
        return "threshold"
    return f"{operation_id}_{index}"


def _resolved_spatial_ndim(
    state: ImageState | None,
    data,
    spatial_mode,
    *,
    operation_title: str,
) -> int:
    try:
        ndim = max(int(getattr(data, "ndim", 0)), 1)
    except Exception:
        ndim = 1
    mode = str(spatial_mode).strip().lower()
    if mode.startswith("2d"):
        requested = 2
    elif mode.startswith("3d"):
        requested = 3
    elif ndim <= 2:
        # A scalar/line/plane has no competing channel, time, or volume axis
        # interpretation for a trailing 2D spatial operation. Ambiguity begins
        # at three dimensions, where shape alone cannot distinguish Z, C, or T.
        requested = 2
    else:
        _require_explicit_spatial_axes(
            state,
            operation_title=operation_title,
            purpose="resolve 'Auto from axes' spatial processing",
        )
        assert state is not None
        spatial_count = sum(axis.type == "space" for axis in state.axes)
        if spatial_count >= 3:
            requested = 3
        elif spatial_count >= 2:
            requested = 2
        else:
            raise AmbiguousAxisError(
                f"{operation_title} cannot resolve 'Auto from axes': explicit "
                "metadata does not identify at least two spatial axes. Choose "
                "2D YX or 3D ZYX explicitly."
            )
    if requested > ndim:
        raise ValueError(
            f"{operation_title} requested {requested}D spatial processing "
            f"for a {ndim}D input."
        )
    return requested


def _validate_skeletonize_auto_axes(
    node: GraphNode,
    state: ImageState | TableState | None,
    spatial_mode: object,
) -> None:
    """Reject an unresolved trailing QYX layout in automatic mode."""
    if not str(spatial_mode).strip().casefold().startswith("auto"):
        return
    mapping = _ambiguous_qyx_suffix_mapping(state)
    if mapping is None:
        return
    detected_axes, required_axes = mapping
    raise AmbiguousAxisError(
        f"{node.title} cannot resolve 'Auto from axes' for {detected_axes} "
        "because its trailing Q has "
        "unknown spatial meaning. If Q contains depth slices, declare "
        f"{detected_axes} -> {required_axes} at Image Source. If Q is "
        "deliberately non-spatial, choose 2D YX explicitly.",
        code="ambiguous_skeletonize_qyx",
        detected_axes=detected_axes,
        required_axes=required_axes,
        failing_node_id=node.id,
    )


def _ambiguous_qyx_suffix_mapping(
    state: ImageState | TableState | None,
) -> tuple[str, str] | None:
    """Return the explicit declaration needed for an unknown trailing QYX."""
    if not isinstance(state, ImageState) or len(state.axes) < 3:
        return None
    suffix = state.axes[-3:]
    names = tuple(axis.name.strip().casefold() for axis in suffix)
    types = tuple(axis.type.strip().casefold() for axis in suffix)
    if names != ("q", "y", "x") or types != ("unknown", "space", "space"):
        return None
    detected_axes = "".join(axis.short_label for axis in state.axes)
    required_axes = f"{detected_axes[:-3]}ZYX"
    return detected_axes, required_axes


def _clone_node(node: GraphNode) -> GraphNode:
    return GraphNode(
        node.id,
        node.operation_id,
        node.title,
        node.category,
        node.input_type,
        node.output_type,
        dict(node.params),
        node.max_inputs,
        node.execution_mode,
    )


def _bypass_identity(value: Any) -> Any:
    """CPU fallback seam for an already validated bypass alias."""

    return value


def _clean_tunnel_name(name: str) -> str:
    return re.sub(r"\s+", " ", str(name or "").strip())


def _tunnel_key(name: str) -> str:
    return _clean_tunnel_name(name).casefold()


def _dynamic_output_count_hint(params: dict[str, Any]) -> int | None:
    value = params.get(DYNAMIC_OUTPUT_COUNT_PARAM)
    if isinstance(value, bool):
        return None
    try:
        count = int(value)
    except (TypeError, ValueError):
        return None
    return count if count >= 0 else None


def _default_combined_channel_axis(input_state: ImageState | None) -> int:
    if input_state is None:
        return 0
    for index, axis in enumerate(input_state.axes):
        if axis.type == "space":
            return index
    return 0


def _strict_channel_axis_for_shape(
    shape: tuple[int, ...],
    state: ImageState | TableState | None,
) -> int | None:
    if isinstance(state, ImageState):
        axis = _image_state_channel_axis(state)
        if axis is not None and 0 <= axis < len(shape) and state.axes[axis].is_explicit:
            return axis
    return None


def _state_channel_count(
    state: ImageState | TableState | None,
    shape: tuple[int, ...] | None,
) -> int | None:
    if isinstance(state, ImageState) and state.channels:
        return len(state.channels)
    if shape:
        axis = _strict_channel_axis_for_shape(shape, state)
        if axis is not None and 0 <= axis < len(shape):
            return int(shape[axis])
    return None


def _born_wolf_psf_output_channel_indices(kwargs: dict[str, Any]) -> tuple[int, ...]:
    try:
        requested = int(kwargs.get("channel", -1))
    except Exception:
        requested = -1
    count = max(
        len(tuple(kwargs.get("channel_emission_wavelengths", ()) or ())),
        len(tuple(kwargs.get("channel_excitation_wavelengths", ()) or ())),
    )
    if bool(kwargs.get("auto_parameters", True)) and requested < 0 and count > 1:
        return tuple(range(count))
    return (requested,)


def _born_wolf_psf_channel_label(
    channels: tuple[Any, ...],
    index: int,
) -> str:
    if 0 <= index < len(channels):
        name = str(getattr(channels[index], "name", "") or "").strip()
        if name:
            return name
    return f"Channel {index + 1}"


def _split_axis_index_from_params(params: dict[str, Any], ndim: int) -> int:
    value = params.get("axis")
    if not isinstance(value, str) or re.fullmatch(r"axis:[+-]?\d+", value) is None:
        raise ValueError("Split Axis axis parameter must use axis:N with an integer N.")
    axis = int(value.removeprefix("axis:"))
    if ndim <= 0:
        raise ValueError("Split Axis cannot select an axis from 0D input.")
    if axis < 0:
        axis += ndim
    if axis < 0 or axis >= ndim:
        raise ValueError(
            f"Split Axis axis {value.removeprefix('axis:')} is out of range "
            f"for {ndim}D input."
        )
    return axis


def _split_axis_label(
    state: ImageState | TableState | None,
    axis_index: int,
) -> str:
    if isinstance(state, ImageState) and 0 <= axis_index < len(state.axes):
        name = str(state.axes[axis_index].name or "").strip()
        if name:
            return name.upper() if len(name) == 1 else name
    return f"Axis {axis_index}"


def _validate_colocalization_mask_scalar_inputs(
    node: GraphNode,
    states: tuple[ImageState | TableState | None, ...],
) -> None:
    """Avoid interpreting channel or encoded-colour dimensions as scalar space."""
    for input_index, state in enumerate(states):
        if not isinstance(state, ImageState):
            continue
        multichannel = any(
            axis.is_explicit
            and (
                axis.name.strip().casefold() in {"rgb", "rgba"}
                or (index < len(state.shape) and state.shape[index] > 1)
            )
            for index, axis in enumerate(state.axes)
            if index in _image_state_channel_axes(state)
        )
        if multichannel or state.kind in {"RGB image", "RGBA image"}:
            raise AmbiguousAxisError(
                f"{node.title} requires one scalar image per input; "
                f"Channel {input_index + 1} contains multiple channels or "
                "encoded RGB/RGBA colour. Use Split Channels or Extract Channel "
                "first, then connect one channel to each input.",
                code="colocalization_mask_requires_scalar_inputs",
                detected_axes=state.axis_order,
                failing_node_id=node.id,
            )


def _image_state_channel_axis(input_state: ImageState) -> int | None:
    axes = _image_state_channel_axes(input_state)
    return axes[0] if len(axes) == 1 else None


def _explicit_image_state_channel_axis(input_state: ImageState) -> int | None:
    axes = tuple(
        index
        for index in _image_state_channel_axes(input_state)
        if input_state.axes[index].is_explicit
    )
    return axes[0] if len(axes) == 1 else None


def _image_state_channel_axes(input_state: ImageState) -> tuple[int, ...]:
    return tuple(
        index
        for index, axis in enumerate(input_state.axes)
        if axis.type == "channel"
        or axis.name.strip().casefold() in {"c", "channel", "rgb", "rgba"}
    )


def connection_pairs(connections: Iterable[GraphConnection]) -> set[tuple[str, str]]:
    return {(connection.source_id, connection.target_id) for connection in connections}
