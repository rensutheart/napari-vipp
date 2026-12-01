"""OME-NGFF-inspired image state metadata for graph execution."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from napari_vipp.core.cellprofiler_contracts import (
    CELLPROFILER_COMPARTMENT_OPERATION_IDS,
)
from napari_vipp.core.channel_colors import (
    DEFAULT_CHANNEL_COLOR_NAMES,
    channel_color_int,
    channel_color_names,
)
from napari_vipp.core.detection_metadata import TemplateMatchMetadata
from napari_vipp.core.tables import (
    TableData,
    TableQuality,
    TableState,
    is_table_data,
    table_quality_from_data,
    table_state_from_data,
)

RGB_CHANNELS = (3, 4)
AXIS_CONFIDENCE_EXPLICIT = "explicit"
AXIS_CONFIDENCE_INFERRED = "shape-inferred"
AXIS_CONFIDENCE_MIXED = "mixed"
_LEGACY_EXPLICIT_AXIS_SOURCES = {
    "ome-ngff multiscales",
    "ome-xml",
    "napari layer axes metadata",
}
_METADATA_CHUNK_ELEMENTS = 1_048_576
DEFERRED_VALUE_RANGE = "pending exact background calculation"
CHANNEL_COLLAPSE_OPERATIONS = {
    "otsu_threshold",
    "triangle_threshold",
    "imagej_auto_threshold",
    "li_threshold",
    "yen_threshold",
    "isodata_threshold",
    "minimum_threshold",
    "binary_threshold",
    "hysteresis_threshold",
    "canny_edges",
    "laplace_filter",
    "sobel_filter",
    "adaptive_mean_threshold",
    "adaptive_gaussian_threshold",
    "sauvola_threshold",
    "niblack_threshold",
}
HISTOGRAM_THRESHOLD_OPERATIONS = {
    "otsu_threshold",
    "triangle_threshold",
    "imagej_auto_threshold",
    "yen_threshold",
    "isodata_threshold",
    "minimum_threshold",
}
LABEL_OPERATIONS = {
    "skeletonize_labels",
    "cellprofiler_primary_objects",
    "cellprofiler_propagation_seeds",
    "cellprofiler_finish_cells",
    "cellprofiler_cytoplasm",
    "cellprofiler_propagation",
    "auto_watershed_from_mask",
    "expand_labels",
    "h_maxima_markers",
    "label_connected_components",
    "label_skeleton_branches",
    "label_skeleton_components",
    "filter_labels_by_property",
    "filter_labels_by_volume",
    "marker_controlled_watershed",
    "relabel_sequential",
}
KIND_PRESERVING_OPERATIONS = {
    "crop_stack",
    "extract_time_point",
    "rescale_axes",
    "clear_border_objects",
    "remove_small_objects",
    "select_axis_slice",
    "set_microscope_metadata",
    "set_pixel_size",
}


class AmbiguousAxisError(ValueError):
    """Raised when an operation needs semantics supplied only by a shape guess."""

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        detected_axes: str | None = None,
        required_axes: str | None = None,
        failing_node_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.detected_axes = detected_axes
        self.required_axes = required_axes
        self.failing_node_id = failing_node_id


@dataclass(frozen=True)
class AxisMetadata:
    """Single array axis with OME-NGFF-like semantics."""

    name: str
    type: str
    unit: str | None = None
    scale: float = 1.0
    translation: float = 0.0
    source_axis: int | None = None
    confidence: str = AXIS_CONFIDENCE_EXPLICIT

    def __post_init__(self) -> None:
        """Reject calibration that would corrupt physical measurements."""
        context = f"Axis {self.name!r}"
        object.__setattr__(
            self,
            "scale",
            _validated_axis_scale(self.scale, context=context),
        )
        object.__setattr__(
            self,
            "translation",
            _validated_axis_translation(self.translation, context=context),
        )

    @property
    def is_explicit(self) -> bool:
        """Whether this semantic axis came from metadata or an explicit action."""
        return self.confidence == AXIS_CONFIDENCE_EXPLICIT

    @property
    def short_label(self) -> str:
        return self.name.upper() if len(self.name) == 1 else self.name

    def to_dict(self) -> dict[str, object]:
        data: dict[str, object] = {
            "name": self.name,
            "type": self.type,
            "scale": self.scale,
            "translation": self.translation,
            "confidence": self.confidence,
        }
        if self.unit:
            data["unit"] = self.unit
        if self.source_axis is not None:
            data["source_axis"] = self.source_axis
        return data

    @classmethod
    def from_dict(
        cls,
        data: dict[str, object],
        *,
        default_confidence: str = AXIS_CONFIDENCE_EXPLICIT,
    ) -> AxisMetadata:
        name = str(data.get("name", "d"))
        return cls(
            name=name,
            type=str(data.get("type", _axis_type_for_name(name))),
            unit=str(data["unit"]) if data.get("unit") else None,
            scale=_validated_axis_scale(
                data.get("scale", 1.0),
                context=f"Axis {name!r}",
            ),
            translation=_validated_axis_translation(
                data.get("translation", 0.0),
                context=f"Axis {name!r}",
            ),
            source_axis=_optional_int(data.get("source_axis")),
            confidence=_normalized_axis_confidence(
                data.get("confidence"),
                default=default_confidence,
            ),
        )


@dataclass(frozen=True)
class AxisDeclaration:
    """Reviewed positional reinterpretation of one source axis order."""

    source_axes: str
    effective_axes: str

    def __post_init__(self) -> None:
        source = normalize_axis_declaration(self.source_axes)
        effective = normalize_axis_declaration(self.effective_axes)
        if not source or not effective:
            raise ValueError(
                "An axis declaration needs both source and effective axes, "
                "for example QYX -> ZYX."
            )
        if len(_split_axis_order(source)) != len(_split_axis_order(effective)):
            raise ValueError(
                "Axis declaration source and effective orders must have the "
                "same number of dimensions."
            )
        object.__setattr__(self, "source_axes", source)
        object.__setattr__(self, "effective_axes", effective)

    def to_dict(self) -> dict[str, str]:
        return {
            "source_axes": self.source_axes,
            "effective_axes": self.effective_axes,
        }

    @classmethod
    def from_value(cls, value: object) -> AxisDeclaration | None:
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        if isinstance(value, cls):
            return value
        if isinstance(value, dict):
            unknown = set(value) - {"source_axes", "effective_axes"}
            if unknown:
                raise ValueError(
                    "Axis declaration contains unknown fields: "
                    + ", ".join(sorted(str(key) for key in unknown))
                    + "."
                )
            return cls(
                source_axes=str(value.get("source_axes", "")),
                effective_axes=str(value.get("effective_axes", "")),
            )
        text = str(value).strip()
        match = re.fullmatch(r"(.+?)\s*(?:->|→)\s*(.+)", text)
        if match is None:
            raise ValueError(
                "Declare batch axes as a reviewed mapping such as QYX -> ZYX."
            )
        return cls(match.group(1), match.group(2))

    @property
    def display_text(self) -> str:
        return f"{self.source_axes} -> {self.effective_axes}"

    @property
    def source_axis_names(self) -> tuple[str, ...]:
        return tuple(_split_axis_order(self.source_axes))

    @property
    def effective_axis_names(self) -> tuple[str, ...]:
        return tuple(_split_axis_order(self.effective_axes))


@dataclass(frozen=True)
class ChannelMetadata:
    """Normalized metadata for one acquisition channel."""

    name: str = ""
    color: int | None = None
    fluor: str = ""
    excitation_wavelength: float | None = None
    excitation_wavelength_unit: str = ""
    emission_wavelength: float | None = None
    emission_wavelength_unit: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            key: value
            for key, value in {
                "name": self.name,
                "color": self.color,
                "fluor": self.fluor,
                "excitation_wavelength": self.excitation_wavelength,
                "excitation_wavelength_unit": self.excitation_wavelength_unit,
                "emission_wavelength": self.emission_wavelength,
                "emission_wavelength_unit": self.emission_wavelength_unit,
            }.items()
            if value not in {"", None}
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> ChannelMetadata:
        return cls(
            name=str(data.get("name", "")),
            color=_optional_int(data.get("color")),
            fluor=str(data.get("fluor", "")),
            excitation_wavelength=_optional_float(data.get("excitation_wavelength")),
            excitation_wavelength_unit=str(data.get("excitation_wavelength_unit", "")),
            emission_wavelength=_optional_float(data.get("emission_wavelength")),
            emission_wavelength_unit=str(data.get("emission_wavelength_unit", "")),
        )


@dataclass(frozen=True)
class AcquisitionMetadata:
    """Acquisition facts that remain meaningful after image processing."""

    description: str = ""
    acquisition_date: str = ""
    objective: str = ""
    instrument: str = ""
    detector: str = ""
    objective_na: float | None = None
    objective_magnification: float | None = None
    objective_immersion: str = ""
    refractive_index: float | None = None
    deconvolution_applied: bool | None = None
    deconvolution_method: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            key: value
            for key, value in {
                "description": self.description,
                "acquisition_date": self.acquisition_date,
                "objective": self.objective,
                "instrument": self.instrument,
                "detector": self.detector,
                "objective_na": self.objective_na,
                "objective_magnification": self.objective_magnification,
                "objective_immersion": self.objective_immersion,
                "refractive_index": self.refractive_index,
                "deconvolution_applied": self.deconvolution_applied,
                "deconvolution_method": self.deconvolution_method,
            }.items()
            if value not in {"", None}
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> AcquisitionMetadata:
        return cls(
            description=str(data.get("description", "")),
            acquisition_date=str(data.get("acquisition_date", "")),
            objective=str(data.get("objective", "")),
            instrument=str(data.get("instrument", "")),
            detector=str(data.get("detector", "")),
            objective_na=_optional_float(data.get("objective_na")),
            objective_magnification=_optional_float(
                data.get("objective_magnification")
            ),
            objective_immersion=str(data.get("objective_immersion", "")),
            refractive_index=_optional_float(data.get("refractive_index")),
            deconvolution_applied=_optional_bool(data.get("deconvolution_applied")),
            deconvolution_method=str(data.get("deconvolution_method", "")),
        )


@dataclass(frozen=True)
class SourceMetadata:
    """Stable identity and format information for the imported source item."""

    uri: str = ""
    format: str = ""
    series_index: int = 0
    series_name: str = ""
    source_uuid: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            key: value
            for key, value in {
                "uri": self.uri,
                "format": self.format,
                "series_index": self.series_index,
                "series_name": self.series_name,
                "source_uuid": self.source_uuid,
            }.items()
            if value not in {"", None}
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> SourceMetadata:
        return cls(
            uri=str(data.get("uri", "")),
            format=str(data.get("format", "")),
            series_index=int(data.get("series_index", 0)),
            series_name=str(data.get("series_name", "")),
            source_uuid=str(data.get("source_uuid", "")),
        )


@dataclass(frozen=True)
class ImageState:
    """Array metadata carried alongside every pipeline node output."""

    shape: tuple[int, ...]
    dtype: str
    kind: str
    axes: tuple[AxisMetadata, ...]
    bit_depth: str
    value_range: str
    value_pattern: str
    memory: str
    metadata_source: str
    source_name: str = ""
    history: tuple[str, ...] = ()
    channels: tuple[ChannelMetadata, ...] = ()
    acquisition: AcquisitionMetadata = AcquisitionMetadata()
    source: SourceMetadata = SourceMetadata()
    template_match_metadata: TemplateMatchMetadata | None = None

    @property
    def axis_confidence(self) -> str:
        """Aggregate confidence while retaining per-axis provenance."""
        confidences = {axis.confidence for axis in self.axes}
        if not confidences or confidences == {AXIS_CONFIDENCE_EXPLICIT}:
            return AXIS_CONFIDENCE_EXPLICIT
        if confidences == {AXIS_CONFIDENCE_INFERRED}:
            return AXIS_CONFIDENCE_INFERRED
        return AXIS_CONFIDENCE_MIXED

    @property
    def axes_explicit(self) -> bool:
        """Whether every carried axis has non-inferred semantics."""
        return all(axis.is_explicit for axis in self.axes)

    @property
    def spatial_axes_explicit(self) -> bool:
        """Whether every spatial axis is explicit and at least one exists."""
        spatial = tuple(axis for axis in self.axes if axis.type == "space")
        return bool(spatial) and all(axis.is_explicit for axis in spatial)

    @property
    def axis_order(self) -> str:
        if not self.axes:
            return "scalar"
        labels = [axis.short_label for axis in self.axes]
        if all(len(label) == 1 for label in labels):
            return "".join(labels)
        return ",".join(labels)

    def to_dict(self) -> dict[str, object]:
        return {
            "shape": list(self.shape),
            "dtype": self.dtype,
            "kind": self.kind,
            "axes": [axis.to_dict() for axis in self.axes],
            "axis_confidence": self.axis_confidence,
            "bit_depth": self.bit_depth,
            "value_range": self.value_range,
            "value_pattern": self.value_pattern,
            "memory": self.memory,
            "metadata_source": self.metadata_source,
            "source_name": self.source_name,
            "history": list(self.history),
            "channels": [channel.to_dict() for channel in self.channels],
            "acquisition": self.acquisition.to_dict(),
            "source": self.source.to_dict(),
            **(
                {"template_match_metadata": self.template_match_metadata.to_dict()}
                if self.template_match_metadata is not None
                else {}
            ),
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> ImageState | None:
        axes_data = data.get("axes")
        if not isinstance(axes_data, list):
            return None
        try:
            metadata_source = str(data.get("metadata_source", "VIPP carried state"))
            default_axis_confidence = _persisted_axis_confidence(
                data.get("axis_confidence"),
                metadata_source=metadata_source,
            )
            axes = tuple(
                AxisMetadata.from_dict(
                    axis,
                    default_confidence=default_axis_confidence,
                )
                for axis in axes_data
                if isinstance(axis, dict)
            )
            channels_data = data.get("channels", ())
            channels = tuple(
                ChannelMetadata.from_dict(channel)
                for channel in channels_data
                if isinstance(channel, dict)
            )
            acquisition_data = data.get("acquisition")
            acquisition = (
                AcquisitionMetadata.from_dict(acquisition_data)
                if isinstance(acquisition_data, dict)
                else AcquisitionMetadata()
            )
            source_data = data.get("source")
            source = (
                SourceMetadata.from_dict(source_data)
                if isinstance(source_data, dict)
                else SourceMetadata()
            )
            return cls(
                shape=tuple(int(value) for value in data.get("shape", ())),
                dtype=str(data.get("dtype", "")),
                kind=str(data.get("kind", "")),
                axes=axes,
                bit_depth=str(data.get("bit_depth", "")),
                value_range=str(data.get("value_range", "")),
                value_pattern=str(data.get("value_pattern", "")),
                memory=str(data.get("memory", "")),
                metadata_source=metadata_source,
                source_name=str(data.get("source_name", "")),
                history=tuple(str(step) for step in data.get("history", ())),
                channels=channels,
                acquisition=acquisition,
                source=source,
                template_match_metadata=(
                    TemplateMatchMetadata.from_dict(data["template_match_metadata"])
                    if data.get("template_match_metadata") is not None
                    else None
                ),
            )
        except Exception:
            return None


@dataclass(frozen=True)
class MetadataRow:
    label: str
    value: str


def image_state_from_array(
    data,
    *,
    layer_metadata: dict | None = None,
    source_name: str = "",
    axes: tuple[AxisMetadata, ...] | None = None,
    metadata_source: str | None = None,
    history: tuple[str, ...] = (),
    channels: tuple[ChannelMetadata, ...] | None = None,
    acquisition: AcquisitionMetadata | None = None,
    source: SourceMetadata | None = None,
    template_match_metadata: TemplateMatchMetadata | None = None,
    defer_statistics: bool = False,
) -> ImageState | None:
    """Create a carried image state from array data and optional metadata."""
    if data is None:
        return None

    assign_default_source_axes = axes is not None and all(
        axis.source_axis is None for axis in axes
    )
    lazy = _is_lazy_array(data)
    if lazy:
        shape = tuple(int(size) for size in data.shape)
        dtype = np.dtype(data.dtype)
        arr = None
    else:
        arr = np.asarray(data)
        shape = tuple(int(size) for size in arr.shape)
        dtype = arr.dtype
    carried_state = _carried_image_state(layer_metadata)
    if carried_state is not None and carried_state.shape != shape:
        raise ValueError(
            "Live VIPP image metadata shape does not match the array: "
            f"{carried_state.shape!r} versus {shape!r}."
        )
    if axes is None:
        axes, parsed_source, parsed_history = _axes_from_layer_metadata(
            layer_metadata,
            shape,
        )
        assign_default_source_axes = parsed_source != "VIPP carried state"
        if parsed_history:
            history = parsed_history + history
        metadata_source = metadata_source or parsed_source
    else:
        metadata_source = metadata_source or "VIPP transformed metadata"

    if len(axes) != len(shape):
        raise ValueError(
            "Axis metadata rank does not match the array: "
            f"{len(axes)} axes for {len(shape)} dimensions."
        )
    if assign_default_source_axes:
        axes = _with_default_source_axes(axes)

    if carried_state is not None:
        channels = channels if channels is not None else carried_state.channels
        acquisition = acquisition or carried_state.acquisition
        source = source or carried_state.source

    kind = _lazy_kind_label(dtype, shape, axes) if lazy else _kind_label(arr, axes)
    if carried_state is not None and carried_state.kind == "label image":
        if dtype.kind not in "iu" or (arr is not None and arr.size and arr.min() < 0):
            raise ValueError(
                "Carried label-image metadata requires non-negative integer label IDs."
            )
        kind = "label image"

    return ImageState(
        shape=shape,
        dtype=dtype.name,
        kind=kind,
        axes=axes,
        bit_depth=_bit_depth_label(dtype),
        value_range=(
            "not computed (lazy)"
            if lazy
            else DEFERRED_VALUE_RANGE
            if defer_statistics
            else _value_range_label(arr)
        ),
        value_pattern="" if lazy or defer_statistics else _value_pattern_label(arr),
        memory=_memory_label(int(np.prod(shape, dtype=np.int64)) * dtype.itemsize),
        metadata_source=metadata_source or "inferred from array shape",
        source_name=source_name,
        history=history,
        channels=channels or (),
        acquisition=acquisition or AcquisitionMetadata(),
        source=source or SourceMetadata(),
        template_match_metadata=(
            template_match_metadata
            if template_match_metadata is not None
            else carried_state.template_match_metadata
            if carried_state is not None
            else None
        ),
    )


def transform_image_state(
    data,
    input_state: ImageState | None,
    *,
    operation_id: str,
    operation_title: str,
    params: dict[str, Any],
) -> ImageState | None:
    """Transform carried metadata after an operation has produced output data."""
    if data is None:
        return None
    if input_state is None:
        state = image_state_from_array(
            data,
            metadata_source=f"inferred after {operation_title}",
            history=(f"{operation_title}: metadata reconstructed from output shape",),
        )
        return _with_operation_kind(state, operation_id)

    arr = np.asarray(data)
    axes = _transformed_axes(
        input_state,
        arr,
        operation_id=operation_id,
        params=params,
    )
    metadata_source = input_state.metadata_source
    if len(axes) != arr.ndim:
        raise ValueError(
            f"{operation_title} produced {arr.ndim}D data but its metadata "
            f"transform produced {len(axes)} axes."
        )

    history_item = _operation_history(
        input_state,
        operation_id,
        operation_title,
        params,
    )
    if operation_id == "rescale_axes":
        history_item = _rescale_axis_confidence_history(
            history_item,
            input_state.axes,
            axes,
        )
    state = image_state_from_array(
        arr,
        axes=axes,
        metadata_source=metadata_source,
        source_name=input_state.source_name,
        history=input_state.history + (history_item,),
        channels=_transformed_channels(input_state, operation_id, params),
        acquisition=_transformed_acquisition(input_state, operation_id, params),
        source=input_state.source,
        template_match_metadata=input_state.template_match_metadata,
    )
    if operation_id in KIND_PRESERVING_OPERATIONS:
        state = replace(state, kind=input_state.kind)
    return _with_operation_kind(state, operation_id)


def transform_multi_input_image_state(
    data,
    input_states: list[ImageState | None],
    *,
    operation_id: str,
    operation_title: str,
    params: dict[str, Any],
) -> ImageState | None:
    """Transform metadata for operations that consume several upstream images."""
    if data is None:
        return None
    states = [state for state in input_states if state is not None]
    if not states:
        return image_state_from_array(
            data,
            metadata_source=f"inferred after {operation_title}",
            history=(f"{operation_title}: metadata reconstructed from output shape",),
        )

    arr = np.asarray(data)
    first = states[0]
    axes = _multi_input_axes(first.axes, arr, operation_id=operation_id, params=params)
    metadata_source = first.metadata_source
    if len(axes) != arr.ndim:
        raise ValueError(
            f"{operation_title} produced {arr.ndim}D data but its metadata "
            f"transform produced {len(axes)} axes."
        )

    state = image_state_from_array(
        arr,
        axes=axes,
        metadata_source=metadata_source,
        source_name=first.source_name,
        history=(
            tuple(dict.fromkeys(item for state in states for item in state.history))
            if operation_id
            in CELLPROFILER_COMPARTMENT_OPERATION_IDS | {"cellprofiler_propagation"}
            else first.history
        )
        + (_multi_input_history(states, operation_id, operation_title, params),),
        channels=_multi_input_channels(states, operation_id, params),
        acquisition=first.acquisition,
        source=first.source,
        template_match_metadata=next(
            (
                s.template_match_metadata
                for s in states
                if isinstance(s, ImageState) and s.template_match_metadata is not None
            ),
            None,
        ),
    )
    if operation_id in {
        "colocalization_scatter_plot",
        "masked_colocalization_scatter_plot",
    }:
        state = replace(
            state,
            axes=tuple(replace(axis, source_axis=None) for axis in state.axes),
        )
    return _with_operation_kind(state, operation_id)


def transform_split_output_state(
    data,
    input_state: ImageState | None,
    *,
    operation_id: str,
    operation_title: str,
    port_name: str,
    params: dict[str, Any],
) -> ImageState | None:
    """Transform metadata for a single output port of a channel-splitting node."""
    if data is None:
        return None
    label = f"{operation_title} ({port_name})"
    if input_state is None:
        return image_state_from_array(
            data,
            metadata_source=f"inferred after {label}",
            history=(f"{label}: metadata reconstructed from output shape",),
        )

    arr = np.asarray(data)
    axes = _split_output_axes(
        input_state.axes,
        arr.ndim,
        operation_id=operation_id,
        params=params,
    )
    metadata_source = input_state.metadata_source
    if len(axes) != arr.ndim:
        raise ValueError(
            f"{label} produced {arr.ndim}D data but its metadata transform "
            f"produced {len(axes)} axes."
        )

    return image_state_from_array(
        arr,
        axes=axes,
        metadata_source=metadata_source,
        source_name=input_state.source_name,
        history=input_state.history
        + (
            _operation_history(input_state, operation_id, label, params)
            if operation_id == "born_wolf_psf"
            else f"{label}: extracted {port_name}",
        ),
        channels=_split_output_channels(
            input_state.axes,
            input_state.channels,
            operation_id,
            params,
            port_name,
        ),
        acquisition=input_state.acquisition,
        source=input_state.source,
        template_match_metadata=input_state.template_match_metadata,
    )


def format_compact_metadata(state_or_data) -> str:
    """Two-line metadata summary suitable for a small graph node."""
    transform_state = _coerce_transform_state(state_or_data)
    if transform_state is not None:
        return (
            f"TRANSFORM: {transform_state.transform_count} · {transform_state.model}\n"
            f"{''.join(transform_state.spatial_axes).upper()} moving → reference"
        )
    plot_state = _coerce_plot_state(state_or_data)
    if plot_state is not None:
        return (
            f"PLOT: {plot_state.point_count:,} points\n"
            f"{plot_state.plot_type} | {plot_state.excluded_row_count:,} excluded rows"
        )
    mesh_state = _coerce_mesh_state(state_or_data)
    if mesh_state is not None:
        objects = mesh_state.object_count
        return (
            f"MESH: {objects:,} object{'s' if objects != 1 else ''} | "
            f"{mesh_state.vertex_count:,} vertices\n"
            f"{mesh_state.triangle_count:,} triangles | 3D surface"
        )
    table_state = _coerce_table_state(state_or_data)
    if table_state is not None:
        return (
            f"TABLE: {table_state.row_count} rows x "
            f"{table_state.column_count} columns\n{table_state.kind}"
        )

    state = _coerce_state(state_or_data)
    if state is None:
        return "No output"

    first = f"{state.axis_order}: {_dimensions_compact_label(state)} | {state.dtype}"
    second_parts = [state.kind, state.bit_depth]
    if not state.axes_explicit:
        second_parts.append("axes inferred")
    return first + "\n" + " | ".join(second_parts)


def metadata_table_rows(state_or_data) -> list[MetadataRow]:
    """Return display rows for the selected-node metadata table."""
    transform_state = _coerce_transform_state(state_or_data)
    if transform_state is not None:
        return [
            MetadataRow("Kind", "Spatial transform"),
            MetadataRow("Motion model", transform_state.model),
            MetadataRow("Transforms", str(transform_state.transform_count)),
            MetadataRow(
                "Spatial axes", " / ".join(transform_state.spatial_axes).upper()
            ),
            MetadataRow("Coordinates", transform_state.coordinate_unit),
            MetadataRow("Direction", "Moving → reference"),
            MetadataRow("Moving", transform_state.source_name),
            MetadataRow("Reference", transform_state.reference_name),
        ]
    plot_state = _coerce_plot_state(state_or_data)
    if plot_state is not None:
        return [
            MetadataRow("Kind", "Measurement plot"),
            MetadataRow("Plot type", plot_state.plot_type),
            MetadataRow("Points", f"{plot_state.point_count:,}"),
            MetadataRow("Input rows", f"{plot_state.input_row_count:,}"),
            MetadataRow("Excluded rows", f"{plot_state.excluded_row_count:,}"),
            MetadataRow("Source", plot_state.source_name or "—"),
        ]
    mesh_state = _coerce_mesh_state(state_or_data)
    if mesh_state is not None:
        return [
            MetadataRow("Kind", mesh_state.kind),
            MetadataRow("Objects", f"{mesh_state.object_count:,}"),
            MetadataRow("Vertices", f"{mesh_state.vertex_count:,}"),
            MetadataRow("Triangles", f"{mesh_state.triangle_count:,}"),
            MetadataRow(
                "Source extraction",
                "Lewiner marching cubes; level 0.5; full resolution",
            ),
            MetadataRow("Image border", mesh_state.boundary),
            MetadataRow(
                "Geometry processing",
                "; ".join(mesh_state.processing_history)
                or "None — original extracted geometry",
            ),
            MetadataRow("Coordinates", "ZYX voxel centres; carried image calibration"),
            MetadataRow(
                "Calibration",
                "; ".join(
                    f"{a.name.upper()}: scale {a.scale:g}, origin {a.translation:g} "
                    f"{a.unit or 'voxel'}"
                    for a in mesh_state.spatial_axes
                ),
            ),
            MetadataRow("Source", mesh_state.source_name or "—"),
        ]
    table_state = _coerce_table_state(state_or_data)
    if table_state is not None:
        rows = [
            MetadataRow("Kind", table_state.kind),
            MetadataRow("Rows", str(table_state.row_count)),
            MetadataRow("Fields", str(table_state.column_count)),
            MetadataRow("Measurement set", table_state.table_kind),
            MetadataRow("Field names", ", ".join(table_state.columns) or "none"),
            MetadataRow("Metadata source", table_state.metadata_source),
        ]
        if table_state.column_units:
            units = ", ".join(
                f"{column}: {unit}" for column, unit in table_state.column_units
            )
            rows.append(MetadataRow("Units", units))
        if table_state.source_name:
            rows.append(MetadataRow("Source", table_state.source_name))
        histogram = table_state.histogram_metadata
        detection = table_state.detection_metadata
        observations = table_state.observation_metadata
        tracking = table_state.tracking_metadata
        if observations is not None:
            rows.extend((
                MetadataRow("Time frames", str(observations.frame_count)),
                MetadataRow("Frame-local ID", observations.id_column),
                MetadataRow("Count limited", "Yes" if observations.truncated else "No"),
                MetadataRow(
                    "Time sampling",
                    f"{observations.time_scale:g} {observations.time_unit or 'frames'}",
                ),
            ))
        if tracking is not None:
            rows.extend((
                MetadataRow("Linking", tracking.assignment_policy),
                MetadataRow(
                    "Maximum displacement",
                    f"{tracking.maximum_displacement:g} "
                    f"{tracking.distance_units} per frame",
                ),
                MetadataRow("Maximum gap", f"{tracking.maximum_gap} missing frames"),
                MetadataRow(
                    "Interpretation",
                    "One-to-one tracks; no divisions, fusions or confidence estimates",
                ),
            ))
        if detection is not None:
            rows.extend(
                (
                    MetadataRow("Detections", f"{detection.returned_count:,}"),
                    MetadataRow("Before count limit", f"{detection.accepted_count:,}"),
                    MetadataRow(
                        "Count limited", "Yes" if detection.truncated else "No"
                    ),
                    MetadataRow(
                        "Minimum separation",
                        f"{detection.minimum_separation:g} "
                        f"{detection.separation_units}",
                    ),
                )
            )
        if histogram is not None:
            ignored_nonfinite = (
                int(histogram.nan_value_count)
                + int(histogram.positive_infinite_value_count)
                + int(histogram.negative_infinite_value_count)
            )
            rows.extend(
                [
                    MetadataRow(
                        "Histogram range",
                        (
                            f"{_format_number(histogram.effective_minimum)} to "
                            f"{_format_number(histogram.effective_maximum)}"
                            if histogram.effective_minimum is not None
                            and histogram.effective_maximum is not None
                            else "No finite range"
                        ),
                    ),
                    MetadataRow("Bin spacing", histogram.bin_spacing),
                    MetadataRow("Input values", f"{histogram.input_value_count:,}"),
                    MetadataRow("Binned values", f"{histogram.binned_value_count:,}"),
                    MetadataRow("Ignored NaN/Inf", f"{ignored_nonfinite:,}"),
                    MetadataRow("NaN input values", f"{histogram.nan_value_count:,}"),
                    MetadataRow(
                        "+Inf input values",
                        f"{histogram.positive_infinite_value_count:,}",
                    ),
                    MetadataRow(
                        "-Inf input values",
                        f"{histogram.negative_infinite_value_count:,}",
                    ),
                    MetadataRow("Below range", f"{histogram.underflow_count:,}"),
                    MetadataRow("Above range", f"{histogram.overflow_count:,}"),
                    MetadataRow(
                        "Non-positive excluded",
                        f"{histogram.nonpositive_excluded_count:,}",
                    ),
                ]
            )
        if table_state.numeric_value_count is not None:
            rows.extend(
                _table_quality_rows(
                    TableQuality(
                        numeric_values=table_state.numeric_value_count,
                        nan_values=int(table_state.nan_value_count or 0),
                        infinite_values=int(
                            table_state.infinite_value_count or 0
                        ),
                        missing_values=int(table_state.missing_value_count or 0),
                        nonfinite_rows=int(table_state.nonfinite_row_count or 0),
                        nonfinite_columns=table_state.nonfinite_columns,
                    )
                )
            )
        return rows

    state = _coerce_state(state_or_data)
    if state is None:
        return [MetadataRow("Status", "No output yet.")]

    rows = [
        MetadataRow("Kind", state.kind),
        MetadataRow("Shape", _shape_label(state.shape)),
        MetadataRow("Axes", _axes_detail_label(state)),
        MetadataRow("Axis confidence", state.axis_confidence),
        MetadataRow("Dimensions", _dimensions_label(state)),
        MetadataRow("Physical scale", _scale_label(state)),
        MetadataRow("Origin", _origin_label(state)),
        MetadataRow("Channels", _axis_count_label(state, "channel")),
        MetadataRow("Timepoints", _axis_count_label(state, "time")),
        MetadataRow("Z slices", _named_axis_count_label(state, "z")),
        MetadataRow("Dtype", state.dtype),
        MetadataRow("Bit depth", state.bit_depth),
        MetadataRow("Value range", state.value_range),
    ]
    if state.value_pattern:
        rows.append(MetadataRow("Value pattern", state.value_pattern))
    rows.extend(
        [
            MetadataRow("Memory", state.memory),
            MetadataRow("Metadata source", state.metadata_source),
        ]
    )
    if state.source_name:
        rows.append(MetadataRow("Source", state.source_name))
    if state.channels:
        names = [channel.name for channel in state.channels if channel.name]
        if names:
            rows.append(MetadataRow("Channel names", ", ".join(names)))
    for label, value in (
        ("Acquisition description", state.acquisition.description),
        ("Acquisition date", state.acquisition.acquisition_date),
        ("Objective", state.acquisition.objective),
        ("Instrument", state.acquisition.instrument),
        ("Detector", state.acquisition.detector),
    ):
        if value:
            rows.append(MetadataRow(label, value))
    if state.acquisition.objective_na:
        rows.append(
            MetadataRow("Objective NA", _format_number(state.acquisition.objective_na))
        )
    if state.acquisition.objective_magnification:
        rows.append(
            MetadataRow(
                "Objective magnification",
                _format_number(state.acquisition.objective_magnification),
            )
        )
    if state.acquisition.objective_immersion:
        rows.append(
            MetadataRow(
                "Objective immersion",
                state.acquisition.objective_immersion,
            )
        )
    if state.acquisition.refractive_index:
        rows.append(
            MetadataRow(
                "Refractive index",
                _format_number(state.acquisition.refractive_index),
            )
        )
    if state.acquisition.deconvolution_applied is not None:
        rows.append(
            MetadataRow(
                "Source deconvolved",
                "yes" if state.acquisition.deconvolution_applied else "no",
            )
        )
    if state.acquisition.deconvolution_method:
        rows.append(
            MetadataRow(
                "Source deconvolution",
                state.acquisition.deconvolution_method,
            )
        )
    if state.source.format:
        rows.append(MetadataRow("Source format", state.source.format))
    if state.source.series_name:
        rows.append(MetadataRow("Source series", state.source.series_name))
    return rows


def table_data_quality_rows(table: TableData) -> list[MetadataRow]:
    """Return exact data-quality facts for a resident table output.

    Table metadata deliberately keeps its structural state lightweight.  These
    diagnostics inspect the resident values only when the inspector has the
    actual :class:`TableData`, so an evicted or not-yet-calculated result is
    never presented as if its quality had been measured.
    """

    if not isinstance(table, TableData):
        return []

    return _table_quality_rows(table_quality_from_data(table))


def _table_quality_rows(quality: TableQuality) -> list[MetadataRow]:
    """Format exact table diagnostics without rescanning resident values."""

    affected_names = quality.nonfinite_columns
    if affected_names:
        visible_names = affected_names[:8]
        field_detail = ", ".join(visible_names)
        if len(affected_names) > len(visible_names):
            field_detail += f", +{len(affected_names) - len(visible_names)} more"
        affected_field_value = f"{len(affected_names)} ({field_detail})"
    else:
        affected_field_value = "0"

    return [
        MetadataRow("Numeric values", str(quality.numeric_values)),
        MetadataRow("NaN values", str(quality.nan_values)),
        MetadataRow("Infinite values", str(quality.infinite_values)),
        MetadataRow("Missing values", str(quality.missing_values)),
        MetadataRow("Rows with NaN/Inf", str(quality.nonfinite_rows)),
        MetadataRow("Fields with NaN/Inf", affected_field_value),
    ]


def metadata_history_items(state_or_data) -> list[str]:
    """Return operation history entries for inspector display."""
    transform_state = _coerce_transform_state(state_or_data)
    if transform_state is not None:
        return list(transform_state.history)
    plot_state = _coerce_plot_state(state_or_data)
    if plot_state is not None:
        return list(plot_state.history)
    mesh_state = _coerce_mesh_state(state_or_data)
    if mesh_state is not None:
        return list(mesh_state.history)
    table_state = _coerce_table_state(state_or_data)
    if table_state is not None:
        return list(table_state.history)

    state = _coerce_state(state_or_data)
    if state is None:
        return []
    return list(state.history)


def format_detailed_metadata(state_or_data) -> str:
    """Multi-line metadata summary for the selected node inspector."""
    if (
        _coerce_transform_state(state_or_data) is not None
        or _coerce_mesh_state(state_or_data) is not None
        or _coerce_plot_state(state_or_data) is not None
    ):
        return "\n".join(
            f"{row.label}: {row.value}" for row in metadata_table_rows(state_or_data)
        )
    table_state = _coerce_table_state(state_or_data)
    if table_state is not None:
        lines = [
            f"Kind: {table_state.kind}",
            f"Rows: {table_state.row_count}",
            f"Columns: {table_state.column_count}",
            f"Measurement set: {table_state.table_kind}",
            "Column names: " + (", ".join(table_state.columns) or "none"),
            f"Metadata source: {table_state.metadata_source}",
        ]
        if table_state.source_name:
            lines.append(f"Source: {table_state.source_name}")
        if table_state.history:
            lines.append("History: " + " -> ".join(table_state.history[-4:]))
        return "\n".join(lines)

    state = _coerce_state(state_or_data)
    if state is None:
        return "No output yet."

    lines = [
        f"Kind: {state.kind}",
        f"Shape: {_shape_label(state.shape)}",
        f"Axes: {_axes_detail_label(state)}",
        f"Axis confidence: {state.axis_confidence}",
        f"Dimensions: {_dimensions_label(state)}",
        f"Physical scale: {_scale_label(state)}",
        f"Origin: {_origin_label(state)}",
        f"Channels: {_axis_count_label(state, 'channel')}",
        f"Timepoints: {_axis_count_label(state, 'time')}",
        f"Z slices: {_named_axis_count_label(state, 'z')}",
        f"Dtype: {state.dtype}",
        f"Bit depth: {state.bit_depth}",
        f"Value range: {state.value_range}",
    ]
    if state.value_pattern:
        lines.append(f"Value pattern: {state.value_pattern}")
    lines.extend(
        [
            f"Memory: {state.memory}",
            f"Metadata source: {state.metadata_source}",
        ]
    )
    if state.source_name:
        lines.append(f"Source: {state.source_name}")
    if state.history:
        lines.append("History: " + " -> ".join(state.history[-4:]))
    return "\n".join(lines)


def infer_axis_metadata(arr: np.ndarray) -> tuple[AxisMetadata, ...]:
    """Infer common bioimage axes from shape when no explicit metadata exists."""
    names = infer_axes(arr)
    return _axis_metadata_from_order(names)


def infer_axis_metadata_from_shape(shape: tuple[int, ...]) -> tuple[AxisMetadata, ...]:
    """Infer axes from shape without allocating a same-shaped temporary array."""
    names = _infer_axes_from_shape(shape)
    return _axis_metadata_from_order(names)


def normalize_axis_declaration(value: object) -> str:
    """Return one canonical, complete axis declaration.

    Single-letter axes use the compact ``ZYX`` form. Longer names use a
    comma-separated form.  A declaration assigns semantics by position; it
    never changes array order or shape.
    """
    text = str(value or "").strip()
    if not text:
        return ""
    names = _split_axis_order(text)
    if not names or any(
        re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", name) is None for name in names
    ):
        raise ValueError(
            "An axis declaration must contain axis names such as ZYX or time,z,y,x."
        )
    normalized = tuple(name.casefold() for name in names)
    if len(set(normalized)) != len(normalized):
        raise ValueError("An axis declaration cannot contain duplicate axis names.")
    if all(len(name) == 1 for name in normalized):
        return "".join(name.upper() for name in normalized)
    return ",".join(normalized)


def apply_axis_declaration(
    state: ImageState,
    declaration: AxisDeclaration | object,
    *,
    declaration_source: str = "batch config",
) -> ImageState:
    """Apply a reviewed positional axis declaration without moving pixels.

    Existing calibration and viewer-axis provenance stay attached to their
    array dimensions. Only each record's semantic name/type/confidence changes.
    The action is appended to history so an explicit reinterpretation remains
    auditable after downstream processing.
    """
    resolved = AxisDeclaration.from_value(declaration)
    if resolved is None:
        return state
    raw_axes = normalize_axis_declaration(state.axis_order)
    if raw_axes != resolved.source_axes:
        raise ValueError(
            f"Axis declaration expects {resolved.source_axes}, but this source "
            f"reports {raw_axes}. Review the batch source declaration."
        )
    names = tuple(
        name.casefold() for name in _split_axis_order(resolved.effective_axes)
    )
    if len(names) != len(state.axes):
        raise ValueError(
            f"Axis declaration {resolved.effective_axes} describes {len(names)} "
            "dimensions, "
            f"but the source has {len(state.axes)} ({state.axis_order})."
        )
    axes = tuple(
        replace(
            axis,
            name=name,
            type=_axis_type_for_name(name),
            confidence=AXIS_CONFIDENCE_EXPLICIT,
        )
        for axis, name in zip(state.axes, names, strict=True)
    )
    source = str(declaration_source).strip() or "explicit declaration"
    metadata_source = state.metadata_source
    marker = f"explicit axis declaration from {source}"
    if marker.casefold() not in metadata_source.casefold():
        metadata_source = f"{metadata_source}; {marker}"
    has_channel_axis = any(axis.type == "channel" for axis in axes)
    kind = state.kind
    if kind in {
        "array",
        "intensity image",
        "multi-channel image",
        "RGB image",
        "RGBA image",
    }:
        kind = _lazy_kind_label(np.dtype(state.dtype), state.shape, axes)
    return replace(
        state,
        axes=axes,
        kind=kind,
        metadata_source=metadata_source,
        history=state.history
        + (
            f"Axis declaration ({source}): {raw_axes} interpreted as "
            f"{resolved.effective_axes}; data order unchanged",
        ),
        channels=state.channels if has_channel_axis else (),
    )


def _axis_metadata_from_order(names: str) -> tuple[AxisMetadata, ...]:
    if names == "scalar":
        return ()
    return tuple(
        AxisMetadata(
            name=name.lower(),
            type=_axis_type_for_name(name),
            confidence=AXIS_CONFIDENCE_INFERRED,
        )
        for name in _split_axis_order(names)
    )


def infer_axes(arr: np.ndarray) -> str:
    """Infer common bioimage axes from shape alone."""
    return _infer_axes_from_shape(tuple(arr.shape))


def _infer_axes_from_shape(shape: tuple[int, ...]) -> str:
    ndim = len(shape)
    if ndim == 0:
        return "scalar"
    if ndim == 1:
        return "X"

    has_channels = len(shape) >= 3 and shape[-1] in RGB_CHANNELS
    if has_channels:
        spatial_ndim = ndim - 1
        if spatial_ndim == 2:
            return "YXC"
        if spatial_ndim == 3:
            return "ZYXC"
        if spatial_ndim == 4:
            return "TZYXC"
        return _fallback_axis_order(spatial_ndim - 2, ("Y", "X", "C"))

    if ndim == 2:
        return "YX"
    if ndim == 3:
        return "ZYX"
    if ndim == 4:
        return "TZYX"
    return _fallback_axis_order(ndim - 2, ("Y", "X"))


def _axes_from_layer_metadata(
    layer_metadata: dict | None,
    shape: tuple[int, ...],
) -> tuple[tuple[AxisMetadata, ...], str, tuple[str, ...]]:
    if not isinstance(layer_metadata, dict):
        return infer_axis_metadata_from_shape(shape), "inferred from array shape", ()

    carried = layer_metadata.get("vipp_image_state")
    if isinstance(carried, dict):
        state = ImageState.from_dict(carried)
        if state is not None:
            return state.axes, "VIPP carried state", state.history

    ome = layer_metadata.get("ome")
    if isinstance(ome, dict) and "multiscales" in ome:
        axes = _axes_from_multiscales(ome.get("multiscales"), shape)
        return axes, "OME-NGFF multiscales", ()

    if "multiscales" in layer_metadata:
        axes = _axes_from_multiscales(layer_metadata.get("multiscales"), shape)
        return axes, "OME-NGFF multiscales", ()

    for key in ("axes", "axis_order", "vipp_axis_order"):
        if key not in layer_metadata:
            continue
        axes = _axes_from_value(layer_metadata.get(key), shape)
        if axes is None:
            raise ValueError(
                f"Layer {key!r} metadata does not describe the array's "
                f"{len(shape)} dimensions."
            )
        return axes, "napari layer axes metadata", ()

    return infer_axis_metadata_from_shape(shape), "inferred from array shape", ()


def _carried_image_state(layer_metadata: dict | None) -> ImageState | None:
    if not isinstance(layer_metadata, dict):
        return None
    carried = layer_metadata.get("vipp_image_state")
    if not isinstance(carried, dict):
        return None
    state = ImageState.from_dict(carried)
    if state is None:
        raise ValueError(
            "Live VIPP image metadata contains an invalid carried image state."
        )
    return state


def _axes_from_multiscales(value, shape: tuple[int, ...]):
    if not isinstance(value, list) or not value:
        raise ValueError("OME-NGFF multiscales metadata must be a non-empty list.")
    multiscale = value[0]
    if not isinstance(multiscale, dict):
        raise ValueError("OME-NGFF multiscales entries must be objects.")
    axes = _axes_from_value(multiscale.get("axes"), shape)
    if axes is None:
        raise ValueError(
            "OME-NGFF axes metadata does not describe the array's "
            f"{len(shape)} dimensions."
        )

    datasets = multiscale.get("datasets")
    if datasets is None:
        return axes
    if not isinstance(datasets, list) or not datasets:
        raise ValueError("OME-NGFF datasets metadata must be a non-empty list.")
    dataset = datasets[0]
    if not isinstance(dataset, dict):
        raise ValueError("OME-NGFF dataset entries must be objects.")

    scales: list[float] | None = None
    translations: list[float] | None = None
    transforms = dataset.get("coordinateTransformations")
    if transforms is not None and not isinstance(transforms, list):
        raise ValueError("OME-NGFF coordinateTransformations must be a list.")
    if isinstance(transforms, list):
        for transform in transforms:
            if not isinstance(transform, dict):
                raise ValueError(
                    "OME-NGFF coordinate transformation entries must be objects."
                )
            transform_type = transform.get("type")
            if transform_type not in {"scale", "translation"}:
                raise ValueError(
                    "OME-NGFF coordinate transformation type must be "
                    "'scale' or 'translation'."
                )
            values = transform.get("scale")
            if transform_type == "scale":
                if scales is not None:
                    raise ValueError(
                        "OME-NGFF dataset metadata contains more than one "
                        "scale transformation."
                    )
                scales = _validated_ngff_transform_values(
                    values,
                    len(axes),
                    transform_type="scale",
                )
            values = transform.get("translation")
            if transform_type == "translation":
                if translations is not None:
                    raise ValueError(
                        "OME-NGFF dataset metadata contains more than one "
                        "translation transformation."
                    )
                translations = _validated_ngff_transform_values(
                    values,
                    len(axes),
                    transform_type="translation",
                )

    if scales is None and translations is None:
        return axes
    return tuple(
        replace(
            axis,
            scale=scales[index] if scales and index < len(scales) else axis.scale,
            translation=(
                translations[index]
                if translations and index < len(translations)
                else axis.translation
            ),
        )
        for index, axis in enumerate(axes)
    )


def _validated_ngff_transform_values(
    values,
    ndim: int,
    *,
    transform_type: str,
) -> list[float]:
    if not isinstance(values, list) or len(values) != ndim:
        raise ValueError(
            f"OME-NGFF {transform_type} transform must contain exactly {ndim} values."
        )
    if transform_type == "scale":
        return [
            _validated_axis_scale(value, context="OME-NGFF axis") for value in values
        ]
    return [
        _validated_axis_translation(value, context="OME-NGFF axis") for value in values
    ]


def _axes_from_value(value, shape: tuple[int, ...]):
    if isinstance(value, str):
        names = _split_axis_order(value)
        if len(names) != len(shape):
            return None
        return tuple(
            AxisMetadata(name=name.lower(), type=_axis_type_for_name(name))
            for name in names
        )
    if isinstance(value, list):
        if len(value) != len(shape):
            return None
        axes: list[AxisMetadata] = []
        for axis in value:
            if isinstance(axis, str):
                axes.append(
                    AxisMetadata(
                        name=axis.lower(),
                        type=_axis_type_for_name(axis),
                    )
                )
            elif isinstance(axis, dict):
                axes.append(AxisMetadata.from_dict(axis))
            else:
                return None
        return tuple(axes)
    return None


def explicit_time_axis_index(state: ImageState) -> int | None:
    """Find a unique explicitly declared time axis without positional inference."""
    candidates = tuple(
        index
        for index, axis in enumerate(state.axes)
        if axis.type.strip().casefold() == "time"
        or axis.name.strip().casefold() in {"t", "time"}
    )
    if len(candidates) != 1:
        return None
    index = candidates[0]
    axis = state.axes[index]
    if not axis.is_explicit or axis.type.strip().casefold() not in {
        "time",
        "unknown",
        "",
    }:
        return None
    return index


def _with_default_source_axes(
    axes: tuple[AxisMetadata, ...],
) -> tuple[AxisMetadata, ...]:
    """Mark source axes so derived arrays can follow napari's global sliders.

    napari's viewer dimensions are shared across all layers. When a VIPP node
    removes an axis, such as Split Channels removing C from TCZYX, the remaining
    output axes still need to know their original viewer-axis positions so
    thumbnails and histograms follow the same Z/T sliders as the inspect layer.
    """
    return tuple(
        axis if axis.source_axis is not None else replace(axis, source_axis=index)
        for index, axis in enumerate(axes)
    )


def _transformed_axes(
    input_state: ImageState,
    arr: np.ndarray,
    *,
    operation_id: str,
    params: dict[str, Any],
) -> tuple[AxisMetadata, ...]:
    axes = input_state.axes
    if operation_id == "crop_stack":
        axes = _crop_shifted_axes(axes, params)
    if operation_id == "reorder_axes":
        return _reordered_axes(axes, params, arr.ndim)
    if operation_id == "composite_to_rgb":
        return _composite_to_rgb_axes(axes, arr.ndim, params=params)
    if operation_id == "skeleton_graph_overlay":
        return axes + (
            AxisMetadata(
                name="rgb",
                type="channel",
                confidence=AXIS_CONFIDENCE_EXPLICIT,
            ),
        )
    if operation_id == "orthogonal_projection":
        return _orthogonal_projection_axes(axes, arr.ndim, params)
    if operation_id == "set_pixel_size":
        return _pixel_sized_axes(axes, params)
    if operation_id == "rescale_axes":
        return _rescaled_axes(
            axes,
            params,
            input_shape=input_state.shape,
            output_shape=arr.shape,
        )
    if operation_id == "born_wolf_psf":
        return _psf_axes(axes, arr.ndim, params)

    if operation_id == "select_axis_slice" and params.get("range_mode", False):
        return _range_and_removed_axes(axes, params)

    if arr.ndim == len(axes):
        return axes

    if operation_id == "select_axis_slice":
        axis_indices = _selected_axis_indices(params, len(axes))
        if axis_indices and arr.ndim == len(axes) - len(axis_indices):
            return tuple(
                axis for index, axis in enumerate(axes) if index not in axis_indices
            )

    if operation_id == "mip" and arr.ndim == len(axes) - 1:
        axis_index = _clamped_axis(params.get("axis", 0), len(axes))
        return _remove_axis(axes, axis_index)

    if operation_id == "project_image":
        projected_axes = _projection_axis_indices_from_params(axes, params)
        if projected_axes and arr.ndim == len(axes) - len(projected_axes):
            return tuple(
                axis for index, axis in enumerate(axes) if index not in projected_axes
            )

    if operation_id == "extract_channel" and arr.ndim == len(axes) - 1:
        channel_index = _channel_axis_index(axes)
        if channel_index is not None:
            return _remove_axis(axes, channel_index)

    if operation_id == "extract_time_point" and arr.ndim == len(axes) - 1:
        time_axis = explicit_time_axis_index(input_state)
        if time_axis is not None:
            return _remove_axis(axes, time_axis)

    if operation_id in CHANNEL_COLLAPSE_OPERATIONS and arr.ndim == len(axes) - 1:
        channel_index = _explicit_channel_axis_parameter(params, len(axes))
        if channel_index is not None:
            return _remove_axis(axes, channel_index)

    if operation_id == "convert_dtype" and arr.ndim == len(axes) - 1:
        channel_index = _channel_axis_index(axes)
        if channel_index is not None:
            return _remove_axis(axes, channel_index)

    return axes


def _crop_shifted_axes(
    axes: tuple[AxisMetadata, ...],
    params: dict[str, Any],
) -> tuple[AxisMetadata, ...]:
    axis_names = tuple(
        str(name).strip().casefold()
        for name in params.get("axis_names", ())
    )
    if len(axis_names) == len(axes):
        y_indices = tuple(index for index, name in enumerate(axis_names) if name == "y")
        x_indices = tuple(index for index, name in enumerate(axis_names) if name == "x")
        if len(y_indices) != 1 or len(x_indices) != 1:
            return axes
        y_index, x_index = y_indices[0], x_indices[0]
    else:
        axis_map = _xyz_axis_map_for_metadata(axes)
        y_index = axis_map.get("y")
        x_index = axis_map.get("x")
        if y_index is None or x_index is None:
            return axes

    top = _safe_float(params.get("top"), 0.0)
    left = _safe_float(params.get("left"), 0.0)
    shifted = list(axes)
    shifted[y_index] = _translated_axis(shifted[y_index], top)
    shifted[x_index] = _translated_axis(shifted[x_index], left)
    named_z = tuple(
        index
        for index, axis in enumerate(axes)
        if axis.name.strip().casefold() == "z"
    )
    if (
        len(named_z) == 1
        and axes[named_z[0]].type.strip().casefold() == "space"
        and axes[named_z[0]].is_explicit
    ):
        shifted[named_z[0]] = _translated_axis(
            shifted[named_z[0]],
            _safe_float(params.get("z_start"), 0.0),
        )
    return tuple(shifted)


def _range_shifted_axes(
    axes: tuple[AxisMetadata, ...],
    params: dict[str, Any],
) -> tuple[AxisMetadata, ...]:
    ranges = _parse_axis_ranges(params.get("ranges"), len(axes))
    if not ranges:
        return axes
    shifted = list(axes)
    for axis_index, (start, _end) in ranges.items():
        shifted[axis_index] = _translated_axis(shifted[axis_index], start)
    return tuple(shifted)


def _range_and_removed_axes(
    axes: tuple[AxisMetadata, ...],
    params: dict[str, Any],
) -> tuple[AxisMetadata, ...]:
    shifted = _range_shifted_axes(axes, params)
    removed = _selected_axis_indices(
        params,
        len(shifted),
        axes_key="remove_axes",
        default_axis=False,
    )
    if not removed:
        return shifted
    return tuple(axis for index, axis in enumerate(shifted) if index not in removed)


def _reordered_axes(
    axes: tuple[AxisMetadata, ...],
    params: dict[str, Any],
    output_ndim: int,
) -> tuple[AxisMetadata, ...]:
    if len(axes) != output_ndim:
        return axes
    if not _axis_order_tokens(params.get("order", "")):
        return axes
    indices = _axis_order_indices(
        params.get("order", ""),
        len(axes),
        [axis.name for axis in axes],
    )
    if indices is None:
        return axes
    # Axis metadata belongs to the data dimension it describes. Transposition
    # moves that complete record; it must not relabel the moved pixels into a
    # canonical spatial order or overwrite their original viewer-axis mapping.
    return tuple(axes[index] for index in indices)


def _multi_input_axes(
    first_axes: tuple[AxisMetadata, ...],
    arr: np.ndarray,
    *,
    operation_id: str,
    params: dict[str, Any],
) -> tuple[AxisMetadata, ...]:
    if operation_id == "combine_channels":
        channel_index = _validated_insert_axis(
            params.get("channel_axis", 0),
            len(first_axes),
        )
        axes = list(first_axes)
        axes.insert(
            channel_index,
            AxisMetadata(
                name="c",
                type="channel",
                confidence=AXIS_CONFIDENCE_EXPLICIT,
            ),
        )
        return tuple(axes)
    if operation_id in {
        "colocalization_scatter_plot",
        "masked_colocalization_scatter_plot",
    }:
        return _scatter_plot_axes(arr.ndim)
    if operation_id in {
        "colocalized_voxels",
        "masked_colocalized_voxels",
    }:
        return _composite_to_rgb_axes(first_axes, arr.ndim)
    return first_axes if arr.ndim == len(first_axes) else infer_axis_metadata(arr)


def _scatter_plot_axes(output_ndim: int) -> tuple[AxisMetadata, ...]:
    """Describe plot raster coordinates without acquisition calibration."""
    if output_ndim != 3:
        raise ValueError(
            "A colocalization scatter plot must have Y, X, and RGB dimensions."
        )
    return (
        AxisMetadata(
            name="y",
            type="space",
            unit="pixel",
            confidence=AXIS_CONFIDENCE_EXPLICIT,
        ),
        AxisMetadata(
            name="x",
            type="space",
            unit="pixel",
            confidence=AXIS_CONFIDENCE_EXPLICIT,
        ),
        AxisMetadata(
            name="rgb",
            type="channel",
            confidence=AXIS_CONFIDENCE_EXPLICIT,
        ),
    )


def _composite_to_rgb_axes(
    axes: tuple[AxisMetadata, ...],
    output_ndim: int,
    *,
    params: dict[str, Any] | None = None,
) -> tuple[AxisMetadata, ...]:
    rgb_axis = AxisMetadata(
        name="rgb",
        type="channel",
        confidence=AXIS_CONFIDENCE_EXPLICIT,
    )
    params = params or {}
    selected_axis = params.get(
        "resolved_channel_axis",
        params.get("channel_axis"),
    )
    if selected_axis is not None:
        try:
            channel_index = _clamped_axis(selected_axis, len(axes))
        except ValueError:
            channel_index = None
        if channel_index is not None:
            transformed = _remove_axis(axes, channel_index) + (rgb_axis,)
            if len(transformed) == output_ndim:
                return transformed
    leading_count = max(output_ndim - 1, 0)
    spatial = [axis for axis in axes if axis.type == "space"]
    leading = spatial[-leading_count:] if leading_count else []
    if len(leading) == leading_count:
        return tuple(leading) + (rgb_axis,)
    # Fall back to a channel-axis removal when spatial axes are insufficient.
    channel_index = _channel_axis_index(axes)
    if channel_index is not None:
        return _remove_axis(axes, channel_index) + (rgb_axis,)
    return axes + (rgb_axis,)


def _split_output_axes(
    axes: tuple[AxisMetadata, ...],
    output_ndim: int,
    *,
    operation_id: str = "",
    params: dict[str, Any] | None = None,
) -> tuple[AxisMetadata, ...]:
    """Axes for one channel extracted from a multi-channel image."""
    if operation_id == "born_wolf_psf":
        return _psf_axes(axes, output_ndim, params or {})
    if operation_id == "split_axis":
        axis_index = _split_axis_index_from_params(params or {}, len(axes))
        reduced = _remove_axis(axes, axis_index)
        if len(reduced) == output_ndim:
            return reduced
    spatial = [axis for axis in axes if axis.type == "space"]
    if len(spatial) >= output_ndim:
        return tuple(spatial[-output_ndim:])
    channel_index = _channel_axis_index(axes)
    if channel_index is not None:
        reduced = _remove_axis(axes, channel_index)
        if len(reduced) == output_ndim:
            return reduced
    return axes


def _transformed_channels(
    input_state: ImageState,
    operation_id: str,
    params: dict[str, Any],
) -> tuple[ChannelMetadata, ...]:
    channels = input_state.channels
    if operation_id == "composite_to_rgb":
        return tuple(
            ChannelMetadata(name=name, color=channel_color_int(name))
            for name in ("Red", "Green", "Blue")
        )
    if operation_id == "extract_channel" and channels:
        index = int(params.get("channel", 0))
        if index < 0:
            index += len(channels)
        return (channels[index],) if 0 <= index < len(channels) else ()
    if operation_id == "born_wolf_psf":
        if not channels:
            return ()
        index = int(np.clip(int(params.get("channel", -1)), 0, len(channels) - 1))
        return (channels[index],)
    if operation_id == "mip":
        channel_index = _channel_axis_index(input_state.axes)
        if (
            len(input_state.axes) > 2
            and channel_index is not None
            and channel_index
            == _clamped_axis(params.get("axis", 0), len(input_state.axes))
        ):
            return ()
    if operation_id == "select_axis_slice":
        return _selected_axis_channels(input_state, params)
    if operation_id == "assign_channel_colors":
        return _channels_with_colors(
            channels,
            params.get("channel_colors", ""),
            count=_state_channel_count(input_state),
        )
    if operation_id == "set_microscope_metadata":
        wavelengths = tuple(
            _positive_float(params.get(f"channel_{index}_wavelength_nm"), 0.0)
            for index in range(1, 4)
        )
        supplied = tuple(index for index, value in enumerate(wavelengths) if value)
        if not supplied:
            return channels
        channel_axis = _channel_axis_index(input_state.axes)
        if supplied[-1] > 0 and (
            channel_axis is None or not input_state.axes[channel_axis].is_explicit
        ):
            raise ValueError(
                "Channel 2 or 3 wavelength requires an explicit channel axis."
            )
        channel_count = (
            int(input_state.shape[channel_axis])
            if channel_axis is not None
            else max(len(channels), 1)
        )
        if supplied[-1] >= channel_count:
            raise ValueError(
                f"Channel {supplied[-1] + 1} wavelength was supplied, but the "
                f"image contains {channel_count} channel(s)."
            )
        updated = list(channels)
        while len(updated) < channel_count:
            updated.append(ChannelMetadata(name=f"Channel {len(updated) + 1}"))
        for index in supplied:
            updated[index] = replace(
                updated[index],
                emission_wavelength=wavelengths[index],
                emission_wavelength_unit="nanometer",
            )
        return tuple(updated)
    if operation_id == "project_image":
        channel_index = _channel_axis_index(input_state.axes)
        projected_axes = _projection_axis_indices_from_params(input_state.axes, params)
        if channel_index is not None and channel_index in projected_axes:
            return ()
    if operation_id in CHANNEL_COLLAPSE_OPERATIONS and (
        _explicit_channel_axis_parameter(params, len(input_state.axes)) is not None
    ):
        return ()
    return channels


def _transformed_acquisition(
    input_state: ImageState,
    operation_id: str,
    params: dict[str, Any],
) -> AcquisitionMetadata:
    acquisition = input_state.acquisition
    if operation_id != "set_microscope_metadata":
        return acquisition
    numerical_aperture = _positive_float(
        params.get("numerical_aperture"), acquisition.objective_na or 0.0
    )
    refractive_index = _positive_float(
        params.get("refractive_index"), acquisition.refractive_index or 0.0
    )
    return replace(
        acquisition,
        objective_na=numerical_aperture or None,
        refractive_index=refractive_index or None,
    )


def _selected_axis_channels(
    input_state: ImageState,
    params: dict[str, Any],
) -> tuple[ChannelMetadata, ...]:
    """Carry only channel records retained by Select Axis Slice."""
    channels = input_state.channels
    channel_axis = _channel_axis_index(input_state.axes)
    if channel_axis is None or not channels:
        return channels

    if bool(params.get("range_mode", False)):
        retained = channels
        ranges = _parse_axis_ranges(params.get("ranges"), len(input_state.axes))
        if channel_axis in ranges:
            start, end = ranges[channel_axis]
            retained = channels[start : end + 1]
        removals = _selected_axis_index_pairs(
            input_state.axes,
            params,
            axes_key="remove_axes",
            indices_key="remove_indices",
            default_axis=False,
        )
        selected = next(
            (index for axis, index in removals if axis == channel_axis),
            None,
        )
        if selected is None:
            return retained
        return (retained[selected],) if 0 <= selected < len(retained) else ()

    selections = _selected_axis_index_pairs(input_state.axes, params)
    selected = next(
        (index for axis, index in selections if axis == channel_axis),
        None,
    )
    if selected is None:
        return channels
    return (channels[selected],) if 0 <= selected < len(channels) else ()


def _explicit_channel_axis_parameter(
    params: dict[str, Any],
    ndim: int,
) -> int | None:
    """Return a persisted, explicit channel axis; ``-1`` means scalar data."""
    value = params.get("channel_axis", -1)
    if isinstance(value, (bool, np.bool_)):
        return None
    try:
        axis = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if axis < 0 or axis >= ndim:
        return None
    return axis


def _multi_input_channels(
    states: list[ImageState],
    operation_id: str,
    params: dict[str, Any],
) -> tuple[ChannelMetadata, ...]:
    if operation_id in {
        "colocalization_mask",
        "colocalization_scatter_plot",
        "masked_colocalization_scatter_plot",
        "colocalized_voxels",
        "masked_colocalized_voxels",
    }:
        return ()
    if operation_id != "combine_channels":
        return states[0].channels
    requested = max(int(params.get("input_count", len(states))), 1)
    selected_states = states[:requested]
    channels: list[ChannelMetadata] = []
    for index, state in enumerate(selected_states):
        if state.channels:
            channels.append(state.channels[0])
        else:
            channels.append(ChannelMetadata(name=f"Channel {index + 1}"))
    return _channels_with_colors(
        tuple(channels),
        params.get("channel_colors", ""),
        count=len(selected_states),
    )


def with_channel_colors(
    state: ImageState | None,
    channel_colors: str | list[str] | tuple[str, ...],
) -> ImageState | None:
    if state is None:
        return None
    colors = channel_color_names(channel_colors)
    if not colors:
        return state
    channel_index = _channel_axis_index(state.axes)
    if channel_index is None or channel_index >= len(state.shape):
        raise ValueError(
            "Channel colours require a declared channel axis in the image metadata."
        )
    count = int(state.shape[channel_index])
    channels = _channels_with_colors(state.channels, colors, count=count)
    return replace(state, channels=channels)


def _channels_with_colors(
    channels: tuple[ChannelMetadata, ...],
    channel_colors: str | list[str] | tuple[str, ...],
    *,
    count: int | None = None,
) -> tuple[ChannelMetadata, ...]:
    colors = channel_color_names(channel_colors)
    if not colors:
        return channels
    if count is not None and (len(colors) > count or len(channels) > count):
        raise ValueError(
            f"Channel metadata describes {max(len(colors), len(channels))} "
            f"channels, but the array's channel axis contains {count}."
        )
    target_count = count if count is not None else max(len(colors), len(channels))
    updated = list(channels[:target_count])
    while len(updated) < target_count:
        updated.append(ChannelMetadata(name=f"Channel {len(updated) + 1}"))
    for index, color_name in enumerate(colors[:target_count]):
        color = channel_color_int(color_name)
        if color is not None:
            updated[index] = replace(updated[index], color=color)
    return tuple(updated)


def _state_channel_count(state: ImageState) -> int:
    channel_index = _channel_axis_index(state.axes)
    if channel_index is None or channel_index >= len(state.shape):
        return len(state.channels)
    return int(state.shape[channel_index])


def _split_output_channels(
    axes: tuple[AxisMetadata, ...],
    channels: tuple[ChannelMetadata, ...],
    operation_id: str,
    params: dict[str, Any],
    port_name: str,
) -> tuple[ChannelMetadata, ...]:
    if not channels:
        return ()
    if operation_id == "skeleton_keypoints":
        return channels
    if operation_id == "born_wolf_psf" and "channel" in params:
        index = int(np.clip(int(params.get("channel", 0)), 0, len(channels) - 1))
        return (channels[index],)
    if operation_id == "split_axis":
        axis_index = _split_axis_index_from_params(params, len(axes))
        if axis_index != _channel_axis_index(axes):
            return channels
    digits = "".join(character for character in port_name if character.isdigit())
    index = max(int(digits or "1") - 1, 0)
    index = min(index, len(channels) - 1)
    return (channels[index],)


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


def _translated_axis(axis: AxisMetadata, pixels: float) -> AxisMetadata:
    return replace(axis, translation=axis.translation + pixels * axis.scale)


def _remove_axis(
    axes: tuple[AxisMetadata, ...],
    axis_index: int,
) -> tuple[AxisMetadata, ...]:
    return tuple(axis for index, axis in enumerate(axes) if index != axis_index)


def _orthogonal_projection_axes(
    axes: tuple[AxisMetadata, ...],
    output_ndim: int,
    params: dict[str, Any],
) -> tuple[AxisMetadata, ...]:
    spatial_axes = _orthogonal_projection_spatial_axes(axes)
    if len(spatial_axes) < 3 or output_ndim != len(axes) - 1:
        return axes

    y_scale, x_scale, unit = _orthogonal_montage_axis_scales(axes, params)
    montage_confidence = (
        AXIS_CONFIDENCE_EXPLICIT
        if all(axes[index].is_explicit for index in spatial_axes)
        else AXIS_CONFIDENCE_INFERRED
    )
    montage_axes = (
        AxisMetadata(
            name="y",
            type="space",
            unit=unit,
            scale=y_scale,
            confidence=montage_confidence,
        ),
        AxisMetadata(
            name="x",
            type="space",
            unit=unit,
            scale=x_scale,
            confidence=montage_confidence,
        ),
    )
    first_spatial_axis = min(spatial_axes)
    spatial_set = set(spatial_axes)
    result: list[AxisMetadata] = []
    inserted = False
    for index, axis in enumerate(axes):
        if index in spatial_set:
            if not inserted and index == first_spatial_axis:
                result.extend(montage_axes)
                inserted = True
            continue
        result.append(axis)
    if not inserted:
        result.extend(montage_axes)
    return tuple(result) if len(result) == output_ndim else axes


def _orthogonal_projection_spatial_axes(
    axes: tuple[AxisMetadata, ...],
) -> tuple[int, ...]:
    names = [axis.name.lower() for axis in axes]
    named = [names.index(name) for name in ("z", "y", "x") if name in names]
    if len(named) == 3:
        return tuple(named)
    spatial_axes = [index for index, axis in enumerate(axes) if axis.type == "space"]
    if len(spatial_axes) >= 3:
        return tuple(spatial_axes[-3:])
    return ()


def _pixel_sized_axes(
    axes: tuple[AxisMetadata, ...],
    params: dict[str, Any],
) -> tuple[AxisMetadata, ...]:
    spatial_axes = [index for index, axis in enumerate(axes) if axis.type == "space"]
    if not spatial_axes:
        return axes

    axis_roles: dict[int, str] = {}
    for index in spatial_axes:
        name = axes[index].name.lower()
        if name in {"x", "y", "z"}:
            axis_roles[index] = name
    if len(spatial_axes) >= 1:
        axis_roles.setdefault(spatial_axes[-1], "x")
    if len(spatial_axes) >= 2:
        axis_roles.setdefault(spatial_axes[-2], "y")
    if len(spatial_axes) >= 3:
        axis_roles.setdefault(spatial_axes[-3], "z")

    unit = _metadata_unit(params.get("unit", "micrometer"))
    sizes = {
        "x": _positive_float(params.get("x_size"), 1.0),
        "y": _positive_float(params.get("y_size"), 1.0),
        "z": _positive_float(params.get("z_size"), 1.0),
    }
    return tuple(
        replace(axis, scale=sizes[axis_roles[index]], unit=unit)
        if index in axis_roles
        else axis
        for index, axis in enumerate(axes)
    )


def _rescaled_axes(
    axes: tuple[AxisMetadata, ...],
    params: dict[str, Any],
    *,
    input_shape: tuple[int, ...],
    output_shape: tuple[int, ...],
) -> tuple[AxisMetadata, ...]:
    axis_map = _xyz_axis_map_for_metadata(axes)
    z_index = axis_map.get("z")
    if (
        z_index is not None
        and axes[z_index].name.strip().casefold() != "z"
        and not axes[z_index].is_explicit
    ):
        # Inferred custom axes cannot acquire Z semantics positionally.
        axis_map.pop("z")
    if not axis_map:
        return axes
    axis_scale_factors = {}
    for axis_index in axis_map.values():
        if axis_index >= len(input_shape) or axis_index >= len(output_shape):
            continue
        input_size = max(int(input_shape[axis_index]), 1)
        output_size = max(int(output_shape[axis_index]), 1)
        axis_scale_factors[axis_index] = output_size / input_size
    xy_changed = any(
        (axis_index := axis_map.get(role)) is not None
        and axis_index < len(input_shape)
        and axis_index < len(output_shape)
        and int(input_shape[axis_index]) != int(output_shape[axis_index])
        for role in ("x", "y")
    )
    unique_named_xy = {
        role: tuple(
            index
            for index, axis in enumerate(axes)
            if axis.name.strip().casefold() == role and axis.type == "space"
        )
        for role in ("x", "y")
    }
    has_unique_named_xy_pair = all(
        len(indices) == 1 for indices in unique_named_xy.values()
    )
    promoted_indices = (
        {indices[0] for indices in unique_named_xy.values()}
        if xy_changed and has_unique_named_xy_pair
        else set()
    )
    return tuple(
        replace(
            axis,
            scale=(
                axis.scale / axis_scale_factors[index]
                if index in axis_scale_factors and axis_scale_factors[index] > 0
                else axis.scale
            ),
            confidence=(
                AXIS_CONFIDENCE_EXPLICIT
                if index in promoted_indices
                and axis.confidence == AXIS_CONFIDENCE_INFERRED
                else axis.confidence
            ),
        )
        for index, axis in enumerate(axes)
    )


def _rescale_axis_confidence_history(
    history_item: str,
    input_axes: tuple[AxisMetadata, ...],
    output_axes: tuple[AxisMetadata, ...],
) -> str:
    """Append one auditable clause for inferred named-plane handling."""
    inferred_xy = tuple(
        role.upper()
        for role in ("x", "y")
        if any(
            axis.name.strip().casefold() == role
            and axis.type == "space"
            and axis.confidence == AXIS_CONFIDENCE_INFERRED
            for axis in input_axes
        )
    )
    if not inferred_xy:
        return history_item
    promoted_xy = tuple(
        role.upper()
        for role in ("x", "y")
        if any(
            before.name.strip().casefold() == role
            and before.confidence == AXIS_CONFIDENCE_INFERRED
            and after.confidence == AXIS_CONFIDENCE_EXPLICIT
            for before, after in zip(input_axes, output_axes, strict=False)
        )
    )
    if promoted_xy:
        roles = "/".join(promoted_xy)
        clause = (
            f"confirmed inferred {roles} plane names after the plane size changed; "
            "other axis confidence preserved"
        )
    else:
        clause = "inferred Y/X plane names retained because their sizes did not change"
    return f"{history_item}; {clause}"


def _psf_axes(
    input_axes: tuple[AxisMetadata, ...],
    output_ndim: int,
    params: dict[str, Any],
) -> tuple[AxisMetadata, ...]:
    xy_size = _positive_float(
        params.get("pixel_size_xy_um"),
        _psf_xy_size_from_axes(input_axes),
    )
    wavelength_nm = _positive_float(params.get("wavelength_nm"), 520.0)
    z_size = _positive_float(
        params.get("z_step_um"),
        _psf_z_size_from_axes(input_axes) or max(xy_size, wavelength_nm / 2000.0),
    )
    axis_map = _xyz_axis_map_for_metadata(input_axes)

    def source_axis_for(name: str) -> int | None:
        index = axis_map.get(name)
        if index is None or index >= len(input_axes):
            return None
        return input_axes[index].source_axis

    y_axis = AxisMetadata(
        name="y",
        type="space",
        unit="micrometer",
        scale=xy_size,
        source_axis=source_axis_for("y"),
        confidence=AXIS_CONFIDENCE_EXPLICIT,
    )
    x_axis = AxisMetadata(
        name="x",
        type="space",
        unit="micrometer",
        scale=xy_size,
        source_axis=source_axis_for("x"),
        confidence=AXIS_CONFIDENCE_EXPLICIT,
    )
    if output_ndim <= 2:
        return (y_axis, x_axis)
    z_axis = AxisMetadata(
        name="z",
        type="space",
        unit="micrometer",
        scale=z_size,
        source_axis=source_axis_for("z"),
        confidence=AXIS_CONFIDENCE_EXPLICIT,
    )
    return (z_axis, y_axis, x_axis)


def _psf_xy_size_from_axes(axes: tuple[AxisMetadata, ...]) -> float:
    axis_map = _xyz_axis_map_for_metadata(axes)
    values = []
    for name in ("x", "y"):
        index = axis_map.get(name)
        if index is None or index >= len(axes):
            continue
        value = _axis_size_micrometer(axes[index])
        if value is not None:
            values.append(value)
    if values:
        return float(np.mean(values))
    return 0.1


def _psf_z_size_from_axes(axes: tuple[AxisMetadata, ...]) -> float | None:
    index = _xyz_axis_map_for_metadata(axes).get("z")
    if index is None or index >= len(axes):
        return None
    return _axis_size_micrometer(axes[index])


def _axis_size_micrometer(axis: AxisMetadata) -> float | None:
    unit = _normalized_physical_unit(axis.unit)
    factor = _unit_to_micrometer_factor(unit)
    if factor is None:
        return None
    size = _positive_float(axis.scale, 0.0) * factor
    return size if size > 0 else None


def _xyz_axis_map_for_metadata(
    axes: tuple[AxisMetadata, ...],
) -> dict[str, int]:
    names = [axis.name.lower() for axis in axes]
    axis_map = {name: names.index(name) for name in ("x", "y", "z") if name in names}
    spatial_axes = [index for index, axis in enumerate(axes) if axis.type == "space"]
    if spatial_axes:
        axis_map.setdefault("x", spatial_axes[-1])
    if len(spatial_axes) >= 2:
        axis_map.setdefault("y", spatial_axes[-2])
    if len(spatial_axes) >= 3:
        axis_map.setdefault("z", spatial_axes[-3])
    return axis_map


def _orthogonal_montage_axis_scales(
    axes: tuple[AxisMetadata, ...],
    params: dict[str, Any],
) -> tuple[float, float, str | None]:
    if not bool(params.get("use_physical_scale", True)):
        return 1.0, 1.0, None
    spatial_axes = _orthogonal_projection_spatial_axes(axes)
    if len(spatial_axes) < 3:
        return 1.0, 1.0, None

    spatial = [axes[index] for index in spatial_axes[-3:]]
    units = [_normalized_physical_unit(axis.unit) for axis in spatial]
    if len(set(units)) == 1:
        y_scale = _positive_float(spatial[1].scale, 1.0)
        x_scale = _positive_float(spatial[2].scale, 1.0)
        return y_scale, x_scale, _metadata_unit(units[0])

    converted: list[float] = []
    for axis, unit in zip(spatial, units, strict=True):
        factor = _unit_to_micrometer_factor(unit)
        if factor is None:
            return 1.0, 1.0, None
        converted.append(_positive_float(axis.scale, 1.0) * factor)
    return converted[1], converted[2], "micrometer"


def _metadata_unit(unit) -> str | None:
    normalized = _normalized_physical_unit(unit)
    return normalized or None


def _normalized_physical_unit(unit) -> str:
    text = str(unit or "").strip().lower()
    aliases = {
        "µm": "micrometer",
        "um": "micrometer",
        "micron": "micrometer",
        "microns": "micrometer",
        "micrometre": "micrometer",
        "micrometres": "micrometer",
        "micrometers": "micrometer",
        "nm": "nanometer",
        "nanometre": "nanometer",
        "nanometres": "nanometer",
        "nanometers": "nanometer",
        "mm": "millimeter",
        "millimetre": "millimeter",
        "millimetres": "millimeter",
        "millimeters": "millimeter",
        "m": "meter",
        "metre": "meter",
        "metres": "meter",
        "meters": "meter",
        "px": "pixel",
        "pixels": "pixel",
    }
    return aliases.get(text, text)


def _unit_to_micrometer_factor(unit: str) -> float | None:
    return {
        "nanometer": 0.001,
        "micrometer": 1.0,
        "millimeter": 1000.0,
        "meter": 1_000_000.0,
    }.get(unit)


def _positive_float(value, default: float) -> float:
    try:
        result = float(value)
    except Exception:
        return default
    if result <= 0 or not np.isfinite(result):
        return default
    return result


def _projection_axis_indices_from_params(
    axes: tuple[AxisMetadata, ...],
    params: dict[str, Any],
) -> set[int]:
    ndim = len(axes)
    tokens = _projection_axis_tokens(params.get("axes", "auto"))
    if not tokens or _projection_tokens_request_auto(tokens):
        return set(_auto_projection_axis_indices(axes))
    if _projection_tokens_request_non_yx_spatial(tokens):
        spatial_axes = [
            index for index, axis in enumerate(axes) if axis.type == "space"
        ]
        names = [axis.name.strip().casefold() for axis in axes]
        if "y" in names and "x" in names:
            yx_axes = {names.index("y"), names.index("x")}
            return {axis for axis in spatial_axes if axis not in yx_axes}
        return set(spatial_axes[:-2]) if len(spatial_axes) > 2 else set()

    aliases = {
        "time": "t",
        "channel": "c",
        "channels": "c",
        "rgb": "rgb",
        "rgba": "rgba",
    }
    axis_names = [axis.name.lower() for axis in axes]
    axis_types = [axis.type.lower() for axis in axes]
    indices: set[int] = set()
    for token in tokens:
        if token.startswith("axis:"):
            try:
                axis_index = int(token.removeprefix("axis:"))
            except ValueError:
                continue
            indices.add(_clamped_axis(axis_index, ndim))
            continue
        if not token.startswith("name:"):
            continue
        token = token.removeprefix("name:")
        name = aliases.get(token, token)
        if name in axis_names:
            indices.add(axis_names.index(name))
        elif name == "t" and "time" in axis_types:
            indices.add(axis_types.index("time"))
        elif name in {"c", "rgb", "rgba"} and "channel" in axis_types:
            indices.add(axis_types.index("channel"))
    return indices


def _projection_axis_tokens(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        values = value
    else:
        values = (value,)
    return [
        token for token in (_projection_axis_token(part) for part in values) if token
    ]


def _projection_axis_token(value) -> str:
    if isinstance(value, (int, np.integer)):
        return f"axis:{int(value)}"
    text = str(value).strip().lower()
    if text in {"", "auto", "non_yx_spatial"}:
        return text
    if text.startswith(("axis:", "name:")):
        return text
    return ""


def _projection_tokens_request_auto(tokens: tuple[str, ...] | list[str]) -> bool:
    text = " ".join(tokens).strip().lower()
    return text in {"", "auto"}


def _projection_tokens_request_non_yx_spatial(
    tokens: tuple[str, ...] | list[str],
) -> bool:
    text = " ".join(tokens).strip().lower()
    return text == "non_yx_spatial"


def _auto_projection_axis_indices(
    axes: tuple[AxisMetadata, ...],
) -> tuple[int, ...]:
    names = [axis.name.lower() for axis in axes]
    if "z" in names:
        return (names.index("z"),)
    spatial_axes = [index for index, axis in enumerate(axes) if axis.type == "space"]
    if len(spatial_axes) >= 3:
        return (spatial_axes[-3],)
    return ()


def _composite_to_rgb_history(
    input_state: ImageState,
    operation_title: str,
    params: dict[str, Any],
) -> str:
    channel_axis = _composite_history_channel_axis(input_state, params)
    axis_text = (
        _axis_label(input_state.axes, channel_axis)
        if channel_axis is not None
        else "undeclared channel axis"
    )
    count = int(input_state.shape[channel_axis]) if channel_axis is not None else 0
    semantic = str(params.get("channel_axis_semantics", "")).strip().casefold()
    selections = tuple(
        int(params.get(name, -1))
        for name in ("red_channel", "green_channel", "blue_channel")
    )
    mapping_mode = params.get(
        "resolved_mapping_mode",
        params.get("mapping_mode"),
    )
    if mapping_mode is None:
        mapping_mode = "Auto" if all(index == -1 for index in selections) else "Manual"
    manual_mapping = str(mapping_mode).strip().casefold() == "manual"
    resolved_colors = params.get(
        "resolved_channel_colors",
        params.get("channel_colors", ""),
    )
    has_color_assignments = bool(
        resolved_colors.strip() if isinstance(resolved_colors, str) else resolved_colors
    )
    if manual_mapping and has_color_assignments:
        mapping_text = _composite_manual_colour_table_history(
            resolved_colors,
            count,
        )
    elif manual_mapping:
        mapping_text = ", ".join(
            f"{plane}={'blank' if index is None else f'channel {index}'}"
            for plane, index in zip(
                "RGB",
                (None if index < 0 else index for index in selections),
                strict=True,
            )
        )
    elif semantic in {"rgb", "rgba"}:
        mapping_text = "declared encoded RGB order"
        if semantic == "rgba":
            mapping_text += "; alpha ignored"
    elif count == 1:
        mapping_text = "single channel copied to R, G, and B"
    else:
        mapping_text = _composite_colour_table_history(params, count)

    intensity_mapping = str(params.get("intensity_mapping", "Preserve numeric values"))
    if intensity_mapping == "Preserve numeric values":
        output_dtype = str(params.get("output_dtype", "floating RGB"))
        intensity_text = (
            f"native intensity scale retained in {output_dtype}; "
            "no normalization or clipping"
        )
    else:
        intensity_text = (
            "per-channel 1st-99th percentile normalization; "
            "additive mixtures clipped to [0, 1]"
        )
    return f"{operation_title}: {axis_text}; {mapping_text}; {intensity_text}"


def _composite_history_channel_axis(
    input_state: ImageState,
    params: dict[str, Any],
) -> int | None:
    value = params.get("resolved_channel_axis", params.get("channel_axis"))
    if value is not None:
        try:
            return _clamped_axis(value, len(input_state.axes))
        except ValueError:
            pass
    return _channel_axis_index(input_state.axes)


def _composite_colour_table_history(
    params: dict[str, Any],
    count: int,
) -> str:
    values = params.get("resolved_channel_colors", ())
    if isinstance(values, str):
        colors = [part.strip() for part in values.split(",")]
    elif isinstance(values, (list, tuple)):
        colors = list(values)
    else:
        colors = []
    entries = []
    for index in range(count):
        value = colors[index] if index < len(colors) else ""
        if value is None or (isinstance(value, str) and not value.strip()):
            value = DEFAULT_CHANNEL_COLOR_NAMES[
                index % len(DEFAULT_CHANNEL_COLOR_NAMES)
            ]
        encoded = channel_color_int(value)
        color = f"#{encoded:06X}" if encoded is not None else repr(value)
        entries.append(f"channel {index}={color}")
    return "additive colour table " + ", ".join(entries)


def _composite_manual_colour_table_history(
    values: Any,
    count: int,
) -> str:
    if isinstance(values, str):
        colors = [part.strip() for part in values.split(",")]
    elif isinstance(values, (list, tuple)):
        colors = list(values)
    else:
        colors = []
    entries = []
    for index in range(count):
        value = colors[index] if index < len(colors) else "Unassigned"
        if (
            value is None
            or not str(value).strip()
            or (str(value).strip().casefold() == "unassigned")
        ):
            color = "Unassigned"
        else:
            encoded = channel_color_int(value)
            color = f"#{encoded:06X}" if encoded is not None else repr(value)
        entries.append(f"channel {index}={color}")
    return "manual additive colour table " + ", ".join(entries)


_CELLPROFILER_HISTORY_PARAMETERS = {
    "cellprofiler_smooth": ("artifact_diameter",),
    "cellprofiler_threshold": ("smoothing_scale",),
    "cellprofiler_primary_objects": (
        "min_diameter",
        "max_diameter",
        "threshold_smoothing",
    ),
    "cellprofiler_propagation_seeds": (),
    "cellprofiler_finish_cells": ("fill_holes",),
    "cellprofiler_cytoplasm": ("shrink_nuclei",),
}


def _cellprofiler_compartment_history(operation_id, operation_title, params):
    from importlib.metadata import version

    # Multi-input execution also supplies runtime context and input objects.
    # Only authored scientific settings belong in stable result provenance.
    settings = ", ".join(
        f"{name}={params[name]}"
        for name in sorted(_CELLPROFILER_HISTORY_PARAMETERS[operation_id])
        if name in params
    )
    return (
        f"{operation_title}: CellProfiler 4.2.6 compartment algorithm profile; "
        f"centrosome {version('centrosome')}; 2D YX, pixel units; {settings}"
    )


def _operation_history(
    input_state: ImageState,
    operation_id: str,
    operation_title: str,
    params: dict[str, Any],
) -> str:
    if operation_id in CELLPROFILER_COMPARTMENT_OPERATION_IDS:
        return _cellprofiler_compartment_history(operation_id, operation_title, params)
    if operation_id in HISTOGRAM_THRESHOLD_OPERATIONS | {"li_threshold"}:
        return _automatic_threshold_history(
            input_state,
            operation_id,
            operation_title,
            params,
        )
    if operation_id in CHANNEL_COLLAPSE_OPERATIONS:
        channel_axis = _explicit_channel_axis_parameter(
            params,
            len(input_state.axes),
        )
        if channel_axis is not None:
            return (
                f"{operation_title}: BT.601 RGB/RGBA luma reduction from "
                f"channel axis {channel_axis}; alpha ignored"
            )
    if operation_id == "rescale_intensity":
        mode = str(params.get("cutoff_mode", "Percentiles"))
        if mode.casefold() == "percentiles":
            active = (
                "finite-value percentiles "
                f"{_format_number(params.get('in_low_percentile', 0.0))}.."
                f"{_format_number(params.get('in_high_percentile', 100.0))}"
            )
        else:
            active = (
                "explicit input values "
                f"{_format_number(params.get('in_low_value', 0.0))}.."
                f"{_format_number(params.get('in_high_value', 1.0))}"
            )
        return (
            f"{operation_title}: {active}; output "
            f"{_format_number(params.get('out_min', 0.0))}.."
            f"{_format_number(params.get('out_max', 1.0))}"
            + ("; inverted intensity" if params.get("invert_intensity", False) else "")
        )
    if operation_id == "clip_intensity":
        mode = str(params.get("cutoff_mode", "Data range"))
        if mode.casefold() == "data range":
            return f"{operation_title}: full data range preserved (no clipping)"
        return (
            f"{operation_title}: explicit values "
            f"{_format_number(params.get('minimum', 0.0))}.."
            f"{_format_number(params.get('maximum', 255.0))}"
        )
    if operation_id == "normalize_image":
        method = str(params.get("method", "min-max")).strip().casefold()
        if method == "z-score":
            detail = "finite-value mean/population SD; signed output"
        elif method == "robust-z-score":
            detail = "finite-value median/normal-consistent MAD; signed output"
        elif method == "maximum-absolute":
            detail = "finite-value maximum absolute magnitude; signed output"
        elif method == "reference-z-score":
            detail = (
                "saved reference mean "
                f"{_format_number(params.get('reference_mean', 0.0))}, SD "
                f"{_format_number(params.get('reference_standard_deviation', 1.0))}; "
                "signed output"
            )
        elif method == "percentile":
            detail = (
                "exact finite-value percentiles "
                f"{_format_number(params.get('low_percentile', 1.0))}.."
                f"{_format_number(params.get('high_percentile', 99.0))}; "
                "clipped output 0..1"
            )
        else:
            detail = "finite-value minimum/maximum; output 0..1"
        return f"{operation_title}: {detail}"
    if operation_id == "mip":
        axis = _axis_label(input_state.axes, params.get("axis", 0))
        return f"{operation_title}: projected {axis}"
    if operation_id == "project_image":
        method = str(params.get("method", "Maximum")).lower()
        projected_axes = _projection_axis_indices_from_params(input_state.axes, params)
        if projected_axes:
            axes = ", ".join(
                _axis_label(input_state.axes, index) for index in sorted(projected_axes)
            )
            return f"{operation_title}: {method} projected {axes}"
        return f"{operation_title}: {method} projection did not reduce axes"
    if operation_id == "orthogonal_projection":
        method = str(params.get("method", "Maximum")).lower()
        return f"{operation_title}: {method} XY/XZ/YZ montage"
    if operation_id == "set_pixel_size":
        unit = _metadata_unit(params.get("unit", "micrometer")) or "pixel"
        return (
            f"{operation_title}: x={_format_number(params.get('x_size', 1.0))}, "
            f"y={_format_number(params.get('y_size', 1.0))}, "
            f"z={_format_number(params.get('z_size', 1.0))} {unit}"
        )
    if operation_id == "set_microscope_metadata":
        wavelengths = ", ".join(
            f"ch{index}={_format_number(value)}"
            for index in range(1, 4)
            if (
                value := _positive_float(
                    params.get(f"channel_{index}_wavelength_nm"), 0.0
                )
            )
        )
        na = _positive_float(params.get("numerical_aperture"), 0.0)
        ri = _positive_float(params.get("refractive_index"), 0.0)
        return (
            f"{operation_title}: wavelengths {wavelengths or 'unchanged'} nm; "
            f"NA={_format_number(na) if na else 'unchanged'}; "
            f"RI={_format_number(ri) if ri else 'unchanged'}"
        )
    if operation_id == "rescale_axes":
        interpolation = params.get("interpolation", "Auto")
        if str(params.get("resize_mode", "")).lower().startswith("output"):
            dimensions = ", ".join(
                f"{role}={int(params.get(f'{role}_size', 0) or 0)}"
                for role in ("x", "y", "z")
                if f"{role}_size" in params
            )
            return f"{operation_title}: output size {dimensions} via {interpolation}"
        x_scale = _format_number(params.get("x_scale", 1.0))
        y_scale = _format_number(
            params.get("x_scale", 1.0)
            if bool(params.get("lock_xy", True))
            else params.get("y_scale", 1.0)
        )
        z_scale = _format_number(params.get("z_scale", 1.0))
        return (
            f"{operation_title}: x={x_scale}, y={y_scale}, z={z_scale} "
            f"via {interpolation}"
        )
    if operation_id == "born_wolf_psf":
        spatial_mode = str(params.get("spatial_mode", "Auto from axes"))
        auto_mode = "auto" if bool(params.get("auto_parameters", True)) else "manual"
        wavelength = _format_number(params.get("wavelength_nm", 0.0))
        na = _format_number(params.get("numerical_aperture", 0.0))
        ri = _format_number(params.get("refractive_index", 0.0))
        return (
            f"{operation_title}: scalar {spatial_mode}, {auto_mode} parameters, "
            f"wavelength {wavelength} nm, NA {na}, RI {ri}"
        )
    if operation_id == "prepare_validate_psf":
        center_mode = str(params.get("center_mode", "Peak"))
        actions = [f"center={center_mode}"]
        if bool(params.get("clip_negatives", True)):
            actions.append("clipped negatives")
        if bool(params.get("force_odd_shape", True)):
            actions.append("odd shape")
        if bool(params.get("normalize_sum", True)):
            actions.append("sum normalized")
        return f"{operation_title}: {', '.join(actions)}"
    if operation_id == "select_axis_slice":
        if params.get("range_mode", False):
            ranges = _parse_axis_ranges(params.get("ranges"), len(input_state.axes))
            range_text = ", ".join(
                f"{_axis_label(input_state.axes, axis)}[{start}..{end}]"
                for axis, (start, end) in sorted(ranges.items())
            )
            removals = _selected_axis_index_pairs(
                input_state.axes,
                params,
                axes_key="remove_axes",
                indices_key="remove_indices",
                default_axis=False,
            )
            removal_text = ", ".join(
                f"{_axis_label(input_state.axes, axis)}[{index}]"
                for axis, index in removals
            )
            parts = []
            if range_text:
                parts.append(f"kept {range_text}")
            if removal_text:
                parts.append(f"removed {removal_text}")
            if not parts:
                return f"{operation_title}: kept full input axes"
            return f"{operation_title}: {'; '.join(parts)}"
        selections = _selected_axis_index_pairs(input_state.axes, params)
        selected = ", ".join(
            f"{_axis_label(input_state.axes, axis)}[{index}]"
            for axis, index in selections
        )
        return f"{operation_title}: selected {selected}"
    if operation_id == "reorder_axes":
        if not str(params.get("order", "")).strip():
            return f"{operation_title}: kept input order"
        indices = _axis_order_indices(
            params.get("order", ""),
            len(input_state.axes),
            [axis.name for axis in input_state.axes],
        )
        if indices is None:
            return f"{operation_title}: kept input order"
        data_order = "".join(input_state.axes[index].short_label for index in indices)
        effective_axes = _reordered_axes(
            input_state.axes,
            params,
            len(input_state.axes),
        )
        effective_order = "".join(axis.short_label for axis in effective_axes)
        if effective_order != data_order:
            return (
                f"{operation_title}: transposed data to {data_order}; "
                f"effective axes {effective_order}"
            )
        return f"{operation_title}: reordered axes to {data_order}"
    if operation_id == "extract_channel":
        return f"{operation_title}: selected channel {int(params.get('channel', 0))}"
    if operation_id == "extract_time_point":
        index = int(params.get("time_point", 0))
        detail = f"{operation_title}: selected time point {index}"
        time_axis = explicit_time_axis_index(input_state)
        if time_axis is not None:
            axis = input_state.axes[time_axis]
            if axis.unit:
                time = _format_number(axis.translation + index * axis.scale)
                detail += f" ({time} {axis.unit})"
        return detail
    if operation_id == "composite_to_rgb":
        return _composite_to_rgb_history(input_state, operation_title, params)
    if operation_id == "skeletonize_labels":
        return (
            _skeletonize_history(operation_title, params)
            + "; each original label independently; original IDs preserved; "
            "other labels treated as background"
        )
    if operation_id == "skeletonize":
        return _skeletonize_history(operation_title, params)
    if operation_id == "skeleton_graph_overlay":
        return f"{operation_title}: {params.get('display_mode', 'RGB graph overlay')}"
    if operation_id == "crop_stack":
        xy_detail = (
            f"top={int(params.get('top', 0))}, "
            f"bottom={int(params.get('bottom', 0))}, "
            f"left={int(params.get('left', 0))}, "
            f"right={int(params.get('right', 0))}"
        )
        z_start = int(params.get("z_start", 0))
        z_end = int(params.get("z_end", 0))
        if z_start == 0 and z_end == 0:
            return f"{operation_title}: cropped {xy_detail}"
        return (
            f"{operation_title}: cropped Z start={z_start}, Z end={z_end}, "
            f"{xy_detail}"
        )
    if operation_id in {"rolling_ball_background", "subtract_background"}:
        radius = _format_number(params.get("radius", 50.0))
        spatial_mode = str(params.get("spatial_mode", "2D YX"))
        if bool(params.get("light_background", False)):
            polarity = ", light background"
        else:
            polarity = ""
        return f"{operation_title}: radius {radius} px{polarity}, {spatial_mode}"
    if operation_id == "imagej_gaussian_blur":
        sigma = _format_number(params.get("sigma", 1.5))
        return (
            f"{operation_title}: sigma {sigma} px, ImageJ 1.54p direct convolution, "
            "slice-wise YX, X then Y float32, nearest edges, dtype-specific "
            "kernel accuracy and final integer rounding"
        )
    if operation_id == "sigma_filter":
        radius = _format_number(params.get("radius", 2.0))
        sigma_width = _format_number(params.get("sigma_width", 2.0))
        minimum_fraction = _format_number(
            100.0 * float(params.get("minimum_pixel_fraction", 0.2))
        )
        fallback = (
            "exclude-center fallback"
            if bool(params.get("outlier_aware", True))
            else "full-mean fallback"
        )
        channel_axis = _explicit_channel_axis_parameter(
            params,
            len(input_state.axes),
        )
        channel_semantics = (
            "scalar planes"
            if channel_axis is None
            else f"independent channel axis {channel_axis}"
        )
        return (
            f"{operation_title}: radius {radius} px, sigma width {sigma_width}, "
            f"minimum {minimum_fraction}%, {fallback}, {channel_semantics}"
        )
    if operation_id == "remove_binary_outliers":
        radius = _format_number(params.get("radius", 2.0))
        polarity = str(params.get("which_outliers", "Foreground (remove)"))
        return (
            f"{operation_title}: radius {radius} px, {polarity}, "
            "ImageJ-compatible independent YX planes"
        )
    if operation_id == "euclidean_distance_transform":
        return f"{operation_title}: {params.get('spatial_mode', 'Auto from axes')}"
    if operation_id == "convex_hull":
        ndim = params.get("resolved_spatial_ndim")
        scope = {2: "2D YX planes", 3: "3D ZYX volumes"}.get(
            ndim, str(params.get("spatial_mode", "Auto from axes"))
        )
        return (
            f"{operation_title}: {scope}, one hull for all foreground per block; "
            "half-pixel axis offsets, borders included; original grid retained"
        )
    if operation_id == "h_maxima_markers":
        h_value = _format_number(params.get("h", 1.0))
        return (
            f"{operation_title}: h={h_value}, "
            f"{params.get('spatial_mode', 'Auto from axes')}"
        )
    if operation_id == "auto_watershed_from_mask":
        h_value = _format_number(params.get("h", 1.0))
        return (
            f"{operation_title}: h={h_value}, "
            f"{params.get('spatial_mode', 'Auto from axes')}"
        )
    if operation_id == "expand_labels":
        distance = _format_number(params.get("distance", 5.0))
        return (
            f"{operation_title}: distance {distance}, "
            f"{params.get('spatial_mode', 'Auto from axes')}"
        )
    if operation_id == "find_label_boundaries":
        scope = {2: "2D YX planes", 3: "3D ZYX volumes"}.get(
            params.get("resolved_spatial_ndim"),
            str(params.get("spatial_mode", "Auto from axes")),
        )
        return (
            f"{operation_title}: {params.get('boundary_placement', 'Inside objects')}, "
            f"{params.get('connectivity', 'Face connected')}, {scope}; "
            "background label 0, no exterior padding, original grid retained"
        )
    if operation_id == "binary_threshold":
        foreground = params.get("foreground", "Above")
        if foreground in {"In range", "Outside range"}:
            low = _format_number(params.get("low_threshold", 0.25))
            high = _format_number(params.get("high_threshold", 0.75))
            if foreground == "In range":
                return (
                    f"{operation_title}: Foreground In range, "
                    f"{low} <= value <= {high}; "
                    "equal endpoints are foreground; NaN is background"
                )
            return (
                f"{operation_title}: Foreground Outside range, "
                f"value < {low} or value > {high}; "
                "equal endpoints and NaN are background"
            )
        threshold = _format_number(params.get("threshold", 0.5))
        return (
            f"{operation_title}: Foreground {foreground}, strict cutoff {threshold}; "
            "equal values and NaN are background"
        )
    if operation_id == "convert_dtype":
        return (
            f"{operation_title}: {params.get('output_dtype', 'uint8')} "
            f"via {params.get('scaling', 'rescale')}"
        )
    return operation_title


def _skeletonize_history(
    operation_title: str,
    params: dict[str, Any],
) -> str:
    """Describe the resolved scientific thinning contract in image history."""
    try:
        spatial_ndim = int(params.get("resolved_spatial_ndim", 0))
    except (TypeError, ValueError):
        spatial_ndim = 0
    if spatial_ndim not in {2, 3}:
        mode = str(params.get("spatial_mode", "Auto from axes")).casefold()
        spatial_ndim = 3 if mode.startswith("3d") else 2 if mode.startswith("2d") else 0

    authored_method = str(params.get("method", "Auto")).strip()
    normalized_method = authored_method.casefold()
    if normalized_method == "auto":
        actual_method = "Lee" if spatial_ndim == 3 else "Zhang 2D"
        method_label = f"{actual_method} (Auto-resolved)"
    elif normalized_method == "lee":
        method_label = "Lee"
    else:
        method_label = "Zhang 2D"

    if spatial_ndim == 3:
        scope = "3D ZYX volumetric block per leading index"
        neighborhood = "3x3x3 neighborhood"
    else:
        scope = "2D YX block per leading index"
        neighborhood = "3x3 neighborhood"
    return (
        f"{operation_title}: method={method_label}; resolved={scope}; "
        f"connectivity-preserving thinning with {neighborhood}; "
        "outside-block boundary=background"
    )


def _automatic_threshold_history(
    input_state: ImageState,
    operation_id: str,
    operation_title: str,
    params: dict[str, Any],
) -> str:
    scope = str(params.get("threshold_scope", "Stack histogram"))
    nonfinite = "non-finite values excluded and set to background"
    try:
        dtype = np.dtype(input_state.dtype)
    except (TypeError, ValueError):
        dtype = None
    channel_axis = _explicit_channel_axis_parameter(params, len(input_state.axes))
    luma = (
        f"; BT.601 RGB/RGBA luma from channel axis {channel_axis}; alpha ignored"
        if channel_axis is not None
        else ""
    )
    if operation_id == "imagej_auto_threshold":
        method = str(params.get("method", "Default"))
        return (
            f"{operation_title}: experimental source-aligned ImageJ 1.54p "
            f"{method} target; per-YX-plane 8-bit ScaleConversions and "
            f"256-bin AutoThresholder; independent golden parity pending{luma}"
        )
    if dtype == np.dtype(bool):
        return (
            f"{operation_title}: existing boolean segmentation preserved; "
            "automatic threshold bypassed"
        )
    if operation_id == "li_threshold":
        return (
            f"{operation_title}: {scope}; raw finite-value iteration{luma}; {nonfinite}"
        )

    bins = int(params.get("histogram_bins", 256))
    if channel_axis is not None:
        mode = (
            f"{bins} equal-width float bins after BT.601 RGB/RGBA luma from "
            f"channel axis {channel_axis}; alpha ignored ({input_state.dtype} input)"
        )
    elif dtype is not None and np.issubdtype(dtype, np.integer):
        mode = f"native integer levels ({dtype.name}; Float histogram bins ignored)"
    elif dtype is not None and np.issubdtype(dtype, np.floating):
        mode = f"{bins} equal-width float bins ({dtype.name})"
    else:
        mode = f"{bins} histogram bins ({input_state.dtype or 'unknown dtype'})"
    if operation_id == "minimum_threshold":
        mode += (
            "; maximum smoothing iterations "
            f"{int(params.get('max_iterations', 10_000))}"
        )
    return f"{operation_title}: {scope}; {mode}; {nonfinite}"


def _multi_input_history(
    states: list[ImageState],
    operation_id: str,
    operation_title: str,
    params: dict[str, Any],
) -> str:
    count = len(states)
    if operation_id == "combine_channels":
        return f"{operation_title}: combined {count} inputs as channels"
    if operation_id == "calculate_weighted_image":
        weights = str(params.get("weights", "")).strip() or "1"
        offset = _safe_float(params.get("offset"), 0.0)
        return (
            f"{operation_title}: weighted {count} inputs "
            f"(weights {weights}, offset {_format_number(offset)})"
        )
    if operation_id == "mask_image":
        return f"{operation_title}: applied mask"
    if operation_id == "filter_labels_by_property":
        column = str(params.get("property_column", "auto")).strip() or "auto"
        return f"{operation_title}: filtered by {column}"
    if operation_id in CELLPROFILER_COMPARTMENT_OPERATION_IDS:
        return _cellprofiler_compartment_history(operation_id, operation_title, params)
    if operation_id == "cellprofiler_propagation":
        from importlib.metadata import version

        weight = _format_number(params.get("regularization", 0.05))
        return (
            f"{operation_title}: centrosome {version('centrosome')}, "
            f"regularization {weight}, 2D YX, 8 neighbours; "
            "unchanged guidance intensities, pixel-index distance; "
            "outside-mask seeds retained without growth, unseeded regions 0"
        )
    if operation_id == "marker_controlled_watershed":
        mode = str(params.get("image_mode", "Distance map (invert)"))
        spatial_mode = str(params.get("spatial_mode", "Auto from axes"))
        return f"{operation_title}: {mode}, {spatial_mode}"
    if operation_id == "richardson_lucy_deconvolution":
        iterations = int(params.get("iterations", 25))
        spatial_mode = str(params.get("spatial_mode", "Auto from axes"))
        return f"{operation_title}: {iterations} iterations, {spatial_mode}"
    if operation_id == "richardson_lucy_tv_deconvolution":
        iterations = int(params.get("iterations", 25))
        tv_weight = _format_number(params.get("tv_regularization", 0.002))
        spatial_mode = str(params.get("spatial_mode", "Auto from axes"))
        return (
            f"{operation_title}: {iterations} iterations, "
            f"TV {tv_weight}, {spatial_mode}"
        )
    if operation_id in {"colocalization_metrics", "masked_colocalization_metrics"}:
        mode = str(params.get("threshold_mode", "Manual"))
        return f"{operation_title}: two-channel metrics, {mode} thresholds"
    if operation_id in {
        "colocalization_scatter_plot",
        "masked_colocalization_scatter_plot",
    }:
        mode = str(params.get("threshold_mode", "Manual"))
        bins = int(params.get("bins", 128))
        size = int(params.get("output_size", 512))
        percentile = float(params.get("range_percentile", 100.0))
        return (
            f"{operation_title}: {bins} bins, {size} x {size} RGB, "
            f"{percentile:g}% populated range, {mode} thresholds"
        )
    if operation_id == "colocalization_mask":
        mode = str(params.get("threshold_mode", "Manual"))
        threshold_1 = _format_number(params.get("channel_1_threshold", 0.0))
        threshold_2 = _format_number(params.get("channel_2_threshold", 0.0))
        return (
            f"{operation_title}: binary overlap, {mode} thresholds "
            f"(channel 1 >= {threshold_1}, channel 2 >= {threshold_2})"
        )
    if operation_id in {"colocalized_voxels", "masked_colocalized_voxels"}:
        mode = str(params.get("threshold_mode", "Manual"))
        display = str(params.get("display_mode", "White overlay on channels"))
        return f"{operation_title}: {display}, {mode} thresholds"
    if operation_id in {"racc_index", "masked_racc_index"}:
        mode = str(params.get("threshold_mode", "Manual"))
        return f"{operation_title}: RACC index, {mode} thresholds"
    return f"{operation_title}: combined {count} inputs"


def _axis_label(axes: tuple[AxisMetadata, ...], axis_value) -> str:
    if not axes:
        return "axis 0"
    axis_index = _clamped_axis(axis_value, len(axes))
    axis = axes[axis_index]
    return f"{axis.name} axis ({axis_index})"


def _selected_axis_indices(
    params: dict[str, Any],
    ndim: int,
    *,
    axes_key: str = "axes",
    default_axis: bool = True,
) -> set[int]:
    axes = _parse_int_list(params.get(axes_key))
    if not axes:
        if not default_axis:
            return set()
        axes = [_clamped_axis(params.get("axis", 0), ndim)]
    return {_clamped_axis(axis, ndim) for axis in axes}


def _parse_axis_ranges(value, ndim: int) -> dict[int, tuple[int, int]]:
    if not isinstance(value, str) or not value.strip():
        return {}
    ranges: dict[int, tuple[int, int]] = {}
    for part in value.split(";"):
        pieces = [piece.strip() for piece in part.split(":")]
        if len(pieces) != 3:
            continue
        try:
            axis = _clamped_axis(int(pieces[0]), ndim)
            start = int(pieces[1])
            end = int(pieces[2])
        except ValueError:
            continue
        ranges[axis] = (start, end)
    return ranges


def _selected_axis_index_pairs(
    axes: tuple[AxisMetadata, ...],
    params: dict[str, Any],
    *,
    axes_key: str = "axes",
    indices_key: str = "indices",
    default_axis: bool = True,
) -> list[tuple[int, int]]:
    axis_values = _parse_int_list(params.get(axes_key))
    index_values = _parse_int_list(params.get(indices_key))
    if not axis_values:
        if not default_axis:
            return []
        axis_values = [params.get("axis", 0)]
        index_values = [params.get("index", 0)]
    pairs = []
    for position, axis_value in enumerate(axis_values):
        axis_index = _clamped_axis(axis_value, len(axes))
        index = index_values[position] if position < len(index_values) else 0
        pairs.append((axis_index, int(index)))
    return sorted(pairs)


def _parse_int_list(value) -> list[int]:
    if value is None:
        return []
    if isinstance(value, str):
        parts = [part.strip() for part in value.split(",") if part.strip()]
    elif isinstance(value, (list, tuple)):
        parts = list(value)
    else:
        parts = [value]
    parsed = []
    for part in parts:
        try:
            parsed.append(int(part))
        except (TypeError, ValueError):
            continue
    return parsed


def _axis_order_indices(
    order,
    ndim: int,
    axis_names: list[str],
) -> tuple[int, ...] | None:
    if ndim <= 1:
        return tuple(range(ndim))
    tokens = _axis_order_tokens(order)
    if not tokens:
        return tuple(range(ndim))
    if len(tokens) != ndim:
        return None

    indices = _numeric_axis_order(tokens, ndim)
    if indices is not None:
        return indices
    return _named_axis_order(tokens, ndim, axis_names)


def _axis_order_tokens(order) -> list[str]:
    if order is None:
        return []
    if isinstance(order, (list, tuple)):
        return [str(part).strip() for part in order if str(part).strip()]
    text = str(order).strip()
    if not text:
        return []
    if any(separator in text for separator in (",", ";", " ")):
        normalized = text.replace(";", ",").replace(" ", ",")
        return [part.strip() for part in normalized.split(",") if part.strip()]
    return list(text)


def _numeric_axis_order(tokens: list[str], ndim: int) -> tuple[int, ...] | None:
    indices: list[int] = []
    try:
        for token in tokens:
            axis = int(token)
            if axis < 0:
                axis += ndim
            indices.append(axis)
    except ValueError:
        return None
    if sorted(indices) != list(range(ndim)):
        return None
    return tuple(indices)


def _named_axis_order(
    tokens: list[str],
    ndim: int,
    axis_names: list[str],
) -> tuple[int, ...] | None:
    names = [str(name).strip().lower() for name in axis_names]
    if len(names) != ndim:
        return None
    indices: list[int] = []
    used: set[int] = set()
    for token in tokens:
        target = str(token).strip().lower()
        matches = [
            index
            for index, name in enumerate(names)
            if name == target and index not in used
        ]
        if not matches:
            return None
        index = matches[0]
        indices.append(index)
        used.add(index)
    return tuple(indices)


def _clamped_axis(value, ndim: int) -> int:
    if ndim <= 0:
        raise ValueError("Axis selection requires array data with at least one axis.")
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("Axis selection must be an integer.")
    if isinstance(value, (int, np.integer)):
        axis = int(value)
    elif isinstance(value, str):
        try:
            axis = int(value)
        except ValueError as exc:
            raise ValueError("Axis selection must be an integer.") from exc
    else:
        raise ValueError("Axis selection must be an integer.")
    if axis < 0:
        axis += ndim
    if axis < 0 or axis >= ndim:
        raise ValueError(f"Axis selection {value!r} is out of range for {ndim} axes.")
    return axis


def _validated_insert_axis(value, ndim: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (int, np.integer),
    ):
        raise ValueError("Channel insertion axis must be an integer.")
    axis = int(value)
    if axis < 0:
        axis += ndim + 1
    if axis < 0 or axis > ndim:
        raise ValueError(
            f"Channel insertion axis {value!r} is out of range for a {ndim}D input."
        )
    return axis


def _channel_axis_index(axes: tuple[AxisMetadata, ...]) -> int | None:
    for index, axis in enumerate(axes):
        if axis.type == "channel" or axis.name.lower() == "c":
            return index
    return None


def _coerce_transform_state(state_or_data):
    from napari_vipp.core.transforms import TransformData, TransformState

    if isinstance(state_or_data, TransformState):
        return state_or_data
    return state_or_data.state if isinstance(state_or_data, TransformData) else None


def _coerce_mesh_state(state_or_data):
    # Meshes depend on ImageState; lazy import keeps that dependency acyclic.
    from napari_vipp.core.meshes import MeshData, MeshState

    if isinstance(state_or_data, MeshState):
        return state_or_data
    return state_or_data.state if isinstance(state_or_data, MeshData) else None


def _coerce_plot_state(state_or_data):
    from napari_vipp.core.result_plots import PlotData, PlotState, plot_state_from_data

    if isinstance(state_or_data, PlotState):
        return state_or_data
    return (
        plot_state_from_data(state_or_data)
        if isinstance(state_or_data, PlotData)
        else None
    )


def _coerce_state(state_or_data) -> ImageState | None:
    if state_or_data is None:
        return None
    if isinstance(state_or_data, ImageState):
        return state_or_data
    return image_state_from_array(state_or_data)


def _coerce_table_state(state_or_data) -> TableState | None:
    if state_or_data is None:
        return None
    if isinstance(state_or_data, TableState):
        return state_or_data
    if is_table_data(state_or_data):
        return table_state_from_data(state_or_data)
    return None


def _with_operation_kind(
    state: ImageState | None,
    operation_id: str,
) -> ImageState | None:
    if state is not None and operation_id in LABEL_OPERATIONS:
        return replace(state, kind="label image")
    return state


def _kind_label(arr: np.ndarray, axes: tuple[AxisMetadata, ...]) -> str:
    if arr.dtype == bool:
        return "binary mask"
    channel_axis = _channel_axis_index(axes)
    if channel_axis is not None:
        channel_name = axes[channel_axis].name.strip().casefold()
        channel_count = arr.shape[channel_axis]
        if channel_name == "rgb" and channel_count == 3:
            return "RGB image"
        if channel_name == "rgba" and channel_count == 4:
            return "RGBA image"
        return "multi-channel image"
    if np.issubdtype(arr.dtype, np.number):
        return "intensity image"
    return "array"


def _shape_label(shape: tuple[int, ...]) -> str:
    return " x ".join(str(size) for size in shape) if shape else "scalar"


def _axes_detail_label(state: ImageState) -> str:
    if not state.axes:
        return "scalar"
    return ", ".join(f"{axis.name}({axis.type})" for axis in state.axes)


def _dimensions_label(state: ImageState) -> str:
    if len(state.axes) != len(state.shape):
        return _shape_label(state.shape)
    return ", ".join(
        f"{axis.name}={size}"
        for axis, size in zip(state.axes, state.shape, strict=True)
    )


def _dimensions_compact_label(state: ImageState) -> str:
    return _shape_label(state.shape)


def _scale_label(state: ImageState) -> str:
    axes = [axis for axis in state.axes if axis.type in {"space", "time"}]
    if not axes:
        return "not specified"
    return ", ".join(
        f"{axis.name}={_format_number(axis.scale)} {axis.unit or 'pixel'}"
        for axis in axes
    )


def _origin_label(state: ImageState) -> str:
    axes = [axis for axis in state.axes if axis.type in {"space", "time"}]
    if not axes:
        return "not specified"
    return ", ".join(
        f"{axis.name}={_format_number(axis.translation)} {axis.unit or 'pixel'}"
        for axis in axes
    )


def _axis_count_label(state: ImageState, axis_type: str) -> str:
    for axis, size in zip(state.axes, state.shape, strict=False):
        if axis.type == axis_type:
            return str(size)
    return "none"


def _named_axis_count_label(state: ImageState, name: str) -> str:
    for axis, size in zip(state.axes, state.shape, strict=False):
        if axis.name.lower() == name:
            return str(size)
    return "none"


def _bit_depth_label(dtype: np.dtype) -> str:
    dtype = np.dtype(dtype)
    if dtype == np.dtype(bool):
        return "1-bit logical"
    if np.issubdtype(dtype, np.integer):
        return f"{np.iinfo(dtype).bits}-bit integer"
    if np.issubdtype(dtype, np.floating):
        return f"{dtype.itemsize * 8}-bit float"
    return f"{dtype.itemsize * 8}-bit"


def _value_range_label(arr: np.ndarray) -> str:
    if arr.size == 0:
        return "empty"
    if arr.dtype == bool:
        return f"{bool(arr.min())} to {bool(arr.max())}"

    extrema = _finite_extrema(arr)
    if extrema is None:
        return "no finite values"
    minimum, maximum = extrema
    return f"{_format_number(minimum)} to {_format_number(maximum)}"


def _value_pattern_label(arr: np.ndarray) -> str:
    if arr.size == 0:
        return ""
    if arr.dtype == bool:
        return "binary values"
    if not np.issubdtype(arr.dtype, np.number):
        return ""

    unique_count = _finite_unique_count_up_to_three(arr)
    if 0 < unique_count <= 2:
        return "binary-valued"
    return ""


def _finite_extrema(arr: np.ndarray) -> tuple[int | float, int | float] | None:
    arr = np.asarray(arr)
    if np.issubdtype(arr.dtype, np.integer):
        minimum: int | None = None
        maximum: int | None = None
        for values in _finite_metadata_chunks(arr):
            if values.size == 0:
                continue
            chunk_minimum = int(values.min())
            chunk_maximum = int(values.max())
            minimum = chunk_minimum if minimum is None else min(minimum, chunk_minimum)
            maximum = chunk_maximum if maximum is None else max(maximum, chunk_maximum)
        if minimum is None or maximum is None:
            return None
        return minimum, maximum

    minimum = np.inf
    maximum = -np.inf
    found = False
    for values in _finite_metadata_chunks(arr):
        if values.size == 0:
            continue
        found = True
        minimum = min(minimum, float(values.min()))
        maximum = max(maximum, float(values.max()))
    if not found:
        return None
    return float(minimum), float(maximum)


def _finite_unique_count_up_to_three(arr: np.ndarray) -> int:
    seen: list[object] = []
    for values in _finite_metadata_chunks(arr):
        if values.size == 0:
            continue
        for value in np.unique(values):
            if any(value == prior for prior in seen):
                continue
            seen.append(value.item() if hasattr(value, "item") else value)
            if len(seen) >= 3:
                return 3
    return len(seen)


def _finite_metadata_chunks(arr: np.ndarray):
    values = np.asarray(arr)
    if not np.issubdtype(values.dtype, np.number):
        return
    iterator = np.nditer(
        values,
        flags=["buffered", "external_loop", "refs_ok", "zerosize_ok"],
        op_flags=[["readonly"]],
        order="K",
        buffersize=_METADATA_CHUNK_ELEMENTS,
    )
    for chunk in iterator:
        chunk_values = np.asarray(chunk)
        try:
            finite = np.isfinite(chunk_values)
        except TypeError:
            return
        if not finite.all():
            chunk_values = chunk_values[finite]
        yield chunk_values


def _format_number(value) -> str:
    if isinstance(value, (int, np.integer)) and not isinstance(
        value,
        (bool, np.bool_),
    ):
        return str(int(value))
    value = float(value)
    if value.is_integer():
        return str(int(value))
    return f"{value:.4g}"


def _memory_label(nbytes: int) -> str:
    value = float(nbytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            if unit == "B":
                return f"{int(value)} {unit}"
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{value:.2f} TB"


def _split_axis_order(value: str) -> list[str]:
    value = value.strip()
    if "," in value:
        return [part.strip() for part in value.split(",") if part.strip()]
    return [part for part in value if not part.isspace()]


def _axis_type_for_name(name: str) -> str:
    normalized = name.lower()
    if normalized == "t":
        return "time"
    if normalized in {"c", "channel", "rgb", "rgba"}:
        return "channel"
    if normalized in {"x", "y", "z"}:
        return "space"
    return "unknown"


def _fallback_axis_order(
    prefix_count: int,
    suffix: tuple[str, ...],
) -> str:
    """Build a rank-preserving inferred order, including multi-letter axes."""
    labels = ["P", "T", "Z"]
    if prefix_count <= 0:
        prefix: list[str] = []
    elif prefix_count <= len(labels):
        prefix = labels[-prefix_count:]
    else:
        prefix = [f"D{index}" for index in range(prefix_count - len(labels))] + labels
    names = prefix + list(suffix)
    if any(len(name) != 1 for name in names):
        return ",".join(names)
    return "".join(names)


def _has_channel_axis(arr: np.ndarray) -> bool:
    return arr.ndim >= 3 and arr.shape[-1] in RGB_CHANNELS


def _is_lazy_array(data) -> bool:
    return (
        not isinstance(data, np.ndarray)
        and hasattr(data, "shape")
        and hasattr(data, "dtype")
        and hasattr(data, "compute")
    )


def _lazy_kind_label(
    dtype: np.dtype,
    shape: tuple[int, ...],
    axes: tuple[AxisMetadata, ...],
) -> str:
    if dtype == np.dtype(bool):
        return "binary mask"
    channel_axes = [
        (index, axis) for index, axis in enumerate(axes) if axis.type == "channel"
    ]
    if channel_axes:
        index, axis = channel_axes[-1]
        channel_name = axis.name.strip().casefold()
        if channel_name == "rgb" and shape[index] == 3:
            return "RGB image"
        if channel_name == "rgba" and shape[index] == 4:
            return "RGBA image"
        return "multi-channel image"
    return "intensity image"


def _safe_float(value, default: float) -> float:
    try:
        number = float(value)
    except Exception:
        return default
    if not np.isfinite(number):
        return default
    return number


def _validated_axis_scale(value, *, context: str) -> float:
    try:
        scale = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{context} scale must be a finite positive number.") from exc
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"{context} scale must be a finite positive number.")
    return scale


def _validated_axis_translation(value, *, context: str) -> float:
    try:
        translation = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{context} translation must be finite.") from exc
    if not np.isfinite(translation):
        raise ValueError(f"{context} translation must be finite.")
    return translation


def _optional_float(value) -> float | None:
    if value in {None, ""}:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _optional_bool(value) -> bool | None:
    if value in {None, ""}:
        return None
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    return None


def _optional_int(value) -> int | None:
    if value in {None, ""}:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _normalized_axis_confidence(value, *, default: str) -> str:
    text = str(value or "").strip().lower()
    if text == AXIS_CONFIDENCE_EXPLICIT:
        return AXIS_CONFIDENCE_EXPLICIT
    if text == AXIS_CONFIDENCE_INFERRED:
        return AXIS_CONFIDENCE_INFERRED
    return default


def _persisted_axis_confidence(value, *, metadata_source: str) -> str:
    """Recover old carried states conservatively when confidence is absent."""
    if str(value or "").strip().casefold() == AXIS_CONFIDENCE_MIXED:
        return AXIS_CONFIDENCE_INFERRED
    normalized = _normalized_axis_confidence(
        value,
        default="",
    )
    if normalized:
        return normalized
    # Old documents did not record axis provenance. Only sources whose format
    # contract establishes semantic axes may be promoted. In particular,
    # "VIPP transformed metadata" and "VIPP carried state" say how metadata
    # moved, not whether its original axis labels were authoritative.
    source = metadata_source.split(";", 1)[0].strip().casefold()
    if source in _LEGACY_EXPLICIT_AXIS_SOURCES:
        return AXIS_CONFIDENCE_EXPLICIT
    if source.startswith("ome-zarr ") and source.endswith(" metadata"):
        return AXIS_CONFIDENCE_EXPLICIT
    return AXIS_CONFIDENCE_INFERRED
