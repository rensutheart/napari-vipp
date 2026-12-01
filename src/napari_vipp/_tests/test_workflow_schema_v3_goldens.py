from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from napari_vipp.core.batch import (
    scientific_workflow_document,
    scientific_workflow_hash,
)
from napari_vipp.core.pipeline import PrototypePipeline
from napari_vipp.core.workflow import (
    WORKFLOW_VERSION,
    deserialize_workflow,
    serialize_workflow,
)

EXAMPLE_WORKFLOW_SCIENTIFIC_HASHES = {
    # Independent detection and tracking lanes extend this showcase. Exact
    # branch projections below pin every preceding historical analysis.
    # The unreleased tracking rename changes only operation/node identities;
    # reversing those identities reproduces the preceding goldens exactly.
    # The independent ImageJ Gaussian branch is stripped and pinned below;
    # every earlier scientific node, parameter and edge remains unchanged.
    # The parallel Extract Time Point branch is stripped and pinned first.
    "exhaustive-inspector-showcase.json": (
        "b0b01ae9b3743b9e42526b2a3ec01e3bf24ea14b4f97169cbf30713fe084cb75"
    ),
    # This regenerated a2 example omits no-op threshold/rescale defaults, as
    # pre-a2 documents already did; authored values are unchanged.
    "general-node-bypass-acceptance.json": (
        "79b42499676ba18da66d3340d53f0328828bf129eb91bf0041bf53b2589c7f69"
    ),
    "graph-authoring-acceptance.json": (
        "bf6fc43ad7ac57f3bcc01229302c8bea38a934ba2e5cbe72f38e6c05f60dc51f"
    ),
    "responsive-volume-crop-acceptance.json": (
        "59e1bd115aa1def8a9dd8dae06e2e6fe9b14e17d6cf1a68f41c211800a21c216"
    ),
    "safe-node-bypass-acceptance.json": (
        "1df1fb60b068d1c0fd0ec93b36ddd77d865112ac61927f06a9d79a37f7d79daa"
    ),
    "otsu-red-channel-labels.json": (
        "60367b60a9657770ed7bcc2ffacc1ce0474b4d40a4610f57f46e449dfba85faf"
    ),
    "red-channel-merged-measurement-table.json": (
        "f3a951a8c3dbb33acd9ff98212412362c1fb2351bbca153078e00a245929d332"
    ),
    "red-channel-object-intensity-measurements.json": (
        "86ac0b2e1e89014922eb93e62b1221abb97db246e89b1274e69986cf040fc8a6"
    ),
    "synthetic-3d-deconvolution-rl-tv.json": (
        "a3536322e38a51e3be04600a113accdbdb8c3159ffec5cadbc9fc1b02eb79307"
    ),
    # Preserve the prior 3D bead comparison exactly as a separate worked example.
    "synthetic-3d-rl-tv-comparison.json": (
        "e8b27ed9b252f7ca625c9439a79251d57b6812b05a9525bcfe72a8e9a751ade0"
    ),
    "synthetic-3d-mesh-morphology.json": (
        "cfb8daae1aae67de8fc183179d5e6c5957a99d21763f7167217e8bd5b27571dc"
    ),
    "synthetic-advanced-skeleton-network.json": (
        "ab09296dc5f26626c032697ba09fd4559636807f8829b97a21e2b13906601091"
    ),
    "synthetic-batch-provenance.json": (
        "5d2ba1a07eab4197c41e153e52bb9ae652c3ac4634c44ac2d33de601143fba1f"
    ),
    "synthetic-colocalization-racc.json": (
        # Focus RACC in its own example; the union regression below preserves
        # every scientific node/edge of the preceding combined analysis.
        "d012cf4ee6c64b7eccd4db8ae3ba38fff11703790bf9490a45eef162b8f81e8c"
    ),
    "synthetic-colocalization-overlap.json": (
        "411dbf591228097140351f9bc1a0e94af07721b8bda5b5a5851a88d26925cf5a"
    ),
    "synthetic-deconvolution-rl-tv.json": (
        "0b71434287cdbb12204c65e64dc565adf104e7b13b1da81e175f089d7cde310f"
    ),
    "synthetic-derived-object-morphology.json": (
        "e994ba035f124802dc3d75cc9aaaaf8c1139f4e48dcf57dc0a1113b07e692bb9"
    ),
    "synthetic-gpu-segmentation-bridge.json": (
        "599f8346ce68cc92233fbd7ec3136e9d720a9c126ef17642d3c649acca29aa46"
    ),
    # Display-only Review recipes have precisely two authored sample sources.
    # The independent source-only documents below pin their scientific identity;
    # neither the Review sink/connections nor its style recipe enter the digest.
    "synthetic-image-review-channels-2d.json": (
        "6e49c72018fed4554ae2676898d0a2cf728d49738724e0901d83cd09dc45dd0b"
    ),
    "synthetic-image-review-labels-time-series.json": (
        "2b2db21c8595bf55347d32937658be1c877794dede2530e169ec13a27eb0bb3e"
    ),
    "synthetic-image-review-mask-3d.json": (
        "3e42598dff94505ed3ba84f46b2c5792ff3f5455b2d121a9882dd18855b77956"
    ),
    "synthetic-image-review-rgb-index-3d.json": (
        "095b24df04f902e44f4005000c82c8d00003e2754c2e86451a235a650e43a297"
    ),
    # Pin the already bundled four-view morphology/intensity plot example.
    # Automatic tick defaults restore explicitly without changing this hash.
    "synthetic-measurement-plots.json": (
        "05845756b6715c2d47d748c57ad26df95890791aefbb7c8f82f33310b04749ea"
    ),
    # Explicit Statistics v2 + separate original-row and summary-row plots.
    # The prior six-node scientific contract is pinned independently below.
    "synthetic-measurement-summary.json": (
        "e9165b36ff5af09e4d27d70f7f8b10451773141ce5b968d0b7575c93f959bc01"
    ),
    "synthetic-mesh-objects.json": (
        "5551e6579baa275a1b5281be67b60b4bcff0b6e2e2cebc15735820d142101479"
    ),
    "synthetic-object-colocalization-association.json": (
        "4e5c80f8fc1390efa82696b031f5e02fea1a4af5bbc4fef0ff14bb6b99ac5eae"
    ),
    "synthetic-per-label-skeleton.json": (
        "446e965ba7ad9b6e004fce28ea118f61518e791dc4e48c9302bf2b33816b139a"
    ),
    # Reviewed analytical registration recipes: the pairwise examples compare
    # before/after over identical valid support with explicit intensity range 1;
    # the time-series example reuses one XYZ transform per T across channels
    # and original labels, using nearest-neighbour label interpolation.
    "synthetic-registration-translation.json": (
        "41c635369b5768df39b7ac802345e2eba44fb13e8702ea80ca08c56a73c1d897"
    ),
    "synthetic-registration-rigid-3d.json": (
        "5134ebbcca030fbdb6dceb1266b04ddec9e4f16dee2130b94dde176c5b20d258"
    ),
    "synthetic-registration-time-series.json": (
        "4b900fcff0779b7c10742d24a5ab10bb55afdf5cfb433ec2df283f1f82cd9d41"
    ),
    "synthetic-skeleton-qc.json": (
        "4804cd14731db2d940997f26eb62fd2e5d6fddceaee1b4ddf373b7be7612fb47"
    ),
    "synthetic-separate-overlapping-objects.json": (
        "81f3a1064e759cb6b885be316df6f76668601c4b0a7a27215319dd7311e6c4ec"
    ),
    "synthetic-template-detection-2d.json": (
        "ad51412527424118ac7ff57528c03bc7689dac7d88d113abb24312d7d87126fb"
    ),
    "synthetic-template-detection-3d.json": (
        "475db021f048ff4b604afbb4babbb19d4557e47fd6987d3f509bfd0342977fb1"
    ),
    # Independent time-series recipes: explicit channel/segmentation routes,
    # calibrated one-to-one linking and a primary-result summary handoff.
    # Existing focused examples retain their hashes. The exhaustive showcase
    # adds an independent lane; its exact historical projection is pinned below.
    "synthetic-tracking-labels-3d.json": (
        "5b3bbf52da9e303bc917082267b6b5de16bd6288db148baa6d18ef98cdfd401a"
    ),
    "synthetic-tracking-spots-2d.json": (
        "9891e375fd994fec3dcacbb483014bd9c368419e75ad247397c3bba6a603b8fe"
    ),
}

_EXAMPLE_DIR = Path(__file__).resolve().parents[1] / "examples"


def _load_example(filename: str) -> dict[str, Any]:
    return json.loads((_EXAMPLE_DIR / filename).read_text(encoding="utf-8"))


def test_scientific_hash_goldens_cover_every_bundled_example():
    bundled_filenames = {path.name for path in _EXAMPLE_DIR.glob("*.json")}

    assert set(EXAMPLE_WORKFLOW_SCIENTIFIC_HASHES) == bundled_filenames


def _restore_and_reserialize(document: dict[str, Any]) -> dict[str, Any]:
    restored = deserialize_workflow(document)
    pipeline = PrototypePipeline()
    pipeline.restore_graph(
        restored["nodes"],
        restored["connections"],
        restored["output_tunnels"],
    )
    return serialize_workflow(
        pipeline,
        positions=restored["positions"],
        notes=restored["notes"],
        metadata=restored["metadata"],
        compute_request=restored["compute_request"],
    )


def _canonical_schema_v6_document(document: dict[str, Any]) -> dict[str, Any]:
    """Mirror normalization and legacy explicit-CPU migration when needed."""
    canonical = deepcopy(document)
    # ``view`` predates the current core persistence API and is intentionally
    # not part of the deserialized graph parts returned to callers.
    canonical.pop("view", None)
    # The serializer emits the optional tunnel collection explicitly and the
    # pipeline presents named tunnels in deterministic name order.
    canonical["tunnels"] = sorted(
        canonical.get("tunnels", []),
        key=lambda item: item["name"],
    )
    canonical["version"] = WORKFLOW_VERSION
    # Schema-1 display recipes acquired these explicit presentation defaults.
    # Assert the exact migration independently of the recipe validator.
    reviews = (
        canonical.get("metadata", {})
        .get("vipp", {})
        .get("inspector", {})
        .get("image_reviews", {})
    )
    for recipe in reviews.values():
        recipe.setdefault("orientation", "oblique")
        recipe.setdefault("show_axes", True)
        recipe.setdefault("show_scale_bar", True)
        for key in ("a", "b"):
            recipe[key].setdefault("rendering", "mip")
            recipe[key].setdefault("attenuation", 0.05)
            recipe[key].setdefault("iso_threshold", None)
    # These are the explicit compatibility defaults supplied by the persisted
    # node loader. Keep the old example fixtures intact and assert the exact
    # expected migration, rather than comparing the loader with itself.
    for node in canonical["nodes"]:
        if node["operation_id"] == "binary_threshold":
            node["params"].setdefault("foreground", "Above")
            node["params"].setdefault("low_threshold", 0.25)
            node["params"].setdefault("high_threshold", 0.75)
        elif node["operation_id"] == "rescale_intensity":
            node["params"].setdefault("invert_intensity", False)
        elif node["operation_id"] == "plot_results":
            node["params"].setdefault("x_tick_interval", "Auto")
            node["params"].setdefault("y_tick_interval", "Auto")
        elif (
            node["operation_id"] == "summarize_measurements"
            and node["params"].get("summary_version", 1) == 1
        ):
            node["params"].setdefault("summary_version", 1)
            node["params"].setdefault("summary_level", "Objects")
            node["params"].setdefault("image_column", "")
            node["params"].setdefault("sample_column", "")
            node["params"].setdefault("sample_weighting", "Equal images")
            node["params"].setdefault("missing_policy", "Exclude and report")
    if document["version"] == 3:
        canonical["execution"] = {
            "compute": {
                "mode": "cpu",
                "fallback_policy": "visible",
                "node_preferences": {},
                "precision_policy": "scientific-default-v1",
                "workload_policy": "vipp-best-available-v1",
            }
        }
    return canonical


@pytest.mark.parametrize(
    "filename",
    EXAMPLE_WORKFLOW_SCIENTIFIC_HASHES,
)
def test_bundled_examples_restore_to_canonical_schema_v6_structure(filename):
    document = _load_example(filename)

    reserialized = _restore_and_reserialize(document)

    assert reserialized == _canonical_schema_v6_document(document)


@pytest.mark.parametrize(
    ("filename", "legacy_version", "expected_compute_mode"),
    (
        ("otsu-red-channel-labels.json", 3, "cpu"),
        ("graph-authoring-acceptance.json", 4, "auto"),
        ("responsive-volume-crop-acceptance.json", 5, "prefer_gpu"),
    ),
)
def test_legacy_schema_examples_migrate_explicitly_to_schema_v6(
    filename: str,
    legacy_version: int,
    expected_compute_mode: str,
):
    document = _load_example(filename)

    assert document["version"] == legacy_version
    restored = deserialize_workflow(document)
    reserialized = _restore_and_reserialize(document)

    assert restored["compute_request"].mode.value == expected_compute_mode
    assert all(node.execution_mode == "run" for node in restored["nodes"])
    assert reserialized["version"] == WORKFLOW_VERSION
    assert reserialized == _canonical_schema_v6_document(document)


@pytest.mark.parametrize(
    ("filename", "expected_hash"),
    EXAMPLE_WORKFLOW_SCIENTIFIC_HASHES.items(),
)
def test_bundled_example_scientific_hashes_are_golden(filename, expected_hash):
    document = _load_example(filename)
    reserialized = _restore_and_reserialize(document)

    assert scientific_workflow_hash(document) == expected_hash
    assert scientific_workflow_hash(reserialized) == expected_hash


@pytest.mark.parametrize(
    ("suffix", "sample_a", "sample_b"),
    (
        (
            "channels-2d",
            "VIPP review 2D red intensity",
            "VIPP review 2D green intensity",
        ),
        (
            "labels-time-series",
            "VIPP review time-series intensity",
            "VIPP review time-series labels",
        ),
        ("mask-3d", "VIPP review 3D intensity", "VIPP review 3D mask"),
        (
            "rgb-index-3d",
            "VIPP review 3D RGB composite",
            "VIPP review 3D synthetic index",
        ),
    ),
)
def test_review_examples_pin_only_the_two_authored_scientific_sources(
    suffix, sample_a, sample_b,
):
    filename = f"synthetic-image-review-{suffix}.json"
    document = _load_example(filename)
    # Construct the complete expected scientific document directly. Do not
    # derive expected source identities or its digest from the fixture/loader.
    expected_nodes = [
        {
            "id": identifier,
            "operation_id": "input",
            "params": {
                "source_mode": "sample",
                "layer_name": "",
                "file_path": "",
                "sample_name": sample,
                "series_index": 0,
                "channel_colors": "",
                "binding_mode": "single item",
            },
        }
        for identifier, sample in (("image_b", sample_b), ("input", sample_a))
    ]
    expected = {
        "type": "napari-vipp-workflow",
        "version": 3,
        "nodes": expected_nodes,
        "connections": [],
        "tunnels": [],
    }
    encoded = json.dumps(
        expected, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")
    expected_hash = EXAMPLE_WORKFLOW_SCIENTIFIC_HASHES[filename]
    assert hashlib.sha256(encoded).hexdigest() == expected_hash
    assert sorted(document["nodes"], key=lambda node: node["id"]) == [
        *expected_nodes,
        {"id": "review", "operation_id": "review_images", "params": {}},
    ]
    assert document["connections"] == [
        {"source": "input", "target": "review", "source_port": 0, "target_port": 0},
        {"source": "image_b", "target": "review", "source_port": 0, "target_port": 1},
    ]
    assert document.get("tunnels", []) == []
    assert scientific_workflow_document(document) == expected

    styled = deepcopy(document)
    recipe = styled["metadata"]["vipp"]["inspector"]["image_reviews"]["review"]
    recipe["show_axes"] = False
    recipe["show_scale_bar"] = False
    recipe["a"]["opacity"] = 0.23
    recipe["b"]["colormap"] = "magma"
    assert scientific_workflow_hash(styled) == expected_hash
    source_only = {
        **expected, "positions": {}, "notes": [], "metadata": {},
    }
    assert scientific_workflow_hash(source_only) == expected_hash
    changed_source = deepcopy(document)
    changed_source["nodes"][0]["params"]["sample_name"] = sample_b
    assert scientific_workflow_hash(changed_source) != expected_hash


def test_workspace_example_preserves_the_original_measurement_analysis():
    document = _load_example("synthetic-measurement-summary.json")
    added_ids = {"plot_objects", "plot_summary"}
    document["nodes"] = [
        node for node in document["nodes"] if node["id"] not in added_ids
    ]
    document["connections"] = [
        edge
        for edge in document["connections"]
        if edge["source"] not in added_ids and edge["target"] not in added_ids
    ]
    for node_id in added_ids:
        document["positions"].pop(node_id)
    document["notes"] = [
        note for note in document["notes"] if note.get("attached_node") not in added_ids
    ]
    summary = next(
        node for node in document["nodes"] if node["id"] == "summarize_measurements_1"
    )
    assert summary["params"]["summary_version"] == 2
    assert summary["params"]["group_by"] == "condition,replicate,t_index"
    assert summary["params"]["statistics"] == "count,mean,std,min,max"
    # Restore just the intentionally upgraded summary recipe. All original
    # measurement/segmentation parameters and edges must still match exactly.
    summary["params"] = {
        "group_by": "auto",
        "value_columns": "area_pixels",
        "statistics": "count,mean,min,max",
    }
    historical_hash = "34ada05bf06ba895a6e33fcba913fa7272f3c7ba9feb50809dbc95e967db20f8"
    assert scientific_workflow_hash(document) == historical_hash
    assert (
        scientific_workflow_hash(_restore_and_reserialize(document)) == historical_hash
    )


def _without_label_skeleton_branch(document: dict[str, Any]) -> dict[str, Any]:
    document = deepcopy(document)
    added_ids = {"skeletonize_labels_1", "analyze_skeleton_per_label_1"}
    added_nodes = [node for node in document["nodes"] if node["id"] in added_ids]
    assert added_nodes == [
        {
            "id": "skeletonize_labels_1",
            "operation_id": "skeletonize_labels",
            "params": {"spatial_mode": "Auto from axes", "method": "Auto"},
        },
        {
            "id": "analyze_skeleton_per_label_1",
            "operation_id": "analyze_skeleton_per_label",
            "params": {"spatial_mode": "Auto from axes", "method": "Auto"},
        },
    ]
    added_edges = [
        edge for edge in document["connections"]
        if edge["source"] in added_ids or edge["target"] in added_ids
    ]
    assert added_edges == [
        {
            "source": "relabel_sequential_1",
            "target": "skeletonize_labels_1",
            "target_port": 0,
            "source_port": 0,
            "tunnel": "Object labels",
        },
        {
            "source": "relabel_sequential_1",
            "target": "analyze_skeleton_per_label_1",
            "target_port": 0,
            "source_port": 0,
            "tunnel": "Object labels",
        },
        {
            "source": "skeletonize_labels_1",
            "target": "analyze_skeleton_per_label_1",
            "target_port": 1,
            "source_port": 0,
        },
    ]
    # The branch subscribes to an existing tunnel; no source is rewired.
    assert not any(tunnel["source"] in added_ids for tunnel in document["tunnels"])
    document["nodes"] = [
        node for node in document["nodes"] if node["id"] not in added_ids
    ]
    document["connections"] = [
        edge for edge in document["connections"] if edge not in added_edges
    ]
    for node_id in added_ids:
        document["positions"].pop(node_id)
    document["notes"] = [
        note for note in document["notes"] if note["id"] != "label_skeleton_identity"
    ]
    return document


def _without_showcase_review_sink(document: dict[str, Any]) -> dict[str, Any]:
    document = deepcopy(document)
    identifier = "review_images_1"
    (added_node,) = [node for node in document["nodes"] if node["id"] == identifier]
    assert added_node == {
        "id": identifier, "operation_id": "review_images", "params": {},
    }
    added_edges = [
        edge for edge in document["connections"]
        if identifier in (edge["source"], edge["target"])
    ]
    assert added_edges == [
        {
            "source": "input_11", "target": identifier,
            "target_port": 0, "source_port": 0,
            "tunnel": "Registration reference image",
        },
        {
            "source": "apply_transform_1", "target": identifier,
            "target_port": 1, "source_port": 0,
            "tunnel": "Registration aligned image",
        },
    ]
    assert not any(tunnel["source"] == identifier for tunnel in document["tunnels"])
    scientific_before = scientific_workflow_document(document)
    document["nodes"].remove(added_node)
    document["connections"] = [
        edge for edge in document["connections"] if edge not in added_edges
    ]
    document["positions"].pop(identifier)
    assert scientific_workflow_document(document) == scientific_before
    return document


def test_showcase_review_sink_preserves_the_complete_scientific_document():
    original = _load_example("exhaustive-inspector-showcase.json")
    projected = _without_showcase_review_sink(original)
    expected_hash = EXAMPLE_WORKFLOW_SCIENTIFIC_HASHES[
        "exhaustive-inspector-showcase.json"
    ]
    assert scientific_workflow_hash(original) == expected_hash
    assert scientific_workflow_hash(projected) == expected_hash
    assert (
        scientific_workflow_hash(_restore_and_reserialize(projected)) == expected_hash
    )


def _without_showcase_registration_lane(document: dict[str, Any]) -> dict[str, Any]:
    # Only the exact validated presentation sink may be removed before the
    # historical scientific-lane projection. Its seven-edge contract is intact.
    document = _without_showcase_review_sink(document)
    added_ids = {
        "input_10",
        "input_11",
        "estimate_registration_1",
        "apply_transform_1",
        "compare_images_1",
    }
    assert added_ids <= {node["id"] for node in document["nodes"]}
    added_edges = [
        edge
        for edge in document["connections"]
        if edge["source"] in added_ids or edge["target"] in added_ids
    ]
    # The new lane is independent: it must not retune, replace or consume any
    # previous analysis branch to satisfy exhaustive palette coverage.
    assert len(added_edges) == 7
    assert all(
        edge["source"] in added_ids and edge["target"] in added_ids
        for edge in added_edges
    )
    document["nodes"] = [
        node for node in document["nodes"] if node["id"] not in added_ids
    ]
    document["connections"] = [
        edge for edge in document["connections"] if edge not in added_edges
    ]
    document["tunnels"] = [
        tunnel for tunnel in document["tunnels"] if tunnel["source"] not in added_ids
    ]
    for identifier in added_ids:
        document["positions"].pop(identifier)
    document["notes"] = [
        note for note in document["notes"] if note["id"] != "lane_registration"
    ]
    return document


def _without_showcase_time_point_branch(
    document: dict[str, Any],
) -> dict[str, Any]:
    document = deepcopy(document)
    identifier = "extract_time_point_1"
    (added_node,) = [node for node in document["nodes"] if node["id"] == identifier]
    assert added_node == {
        "id": identifier,
        "operation_id": "extract_time_point",
        "params": {"time_point": 2},
    }
    added_edges = [
        edge for edge in document["connections"]
        if identifier in (edge["source"], edge["target"])
    ]
    assert added_edges == [
        {
            "source": "crop_stack_1",
            "target": identifier,
            "target_port": 0,
            "source_port": 0,
        }
    ]
    assert not any(tunnel["source"] == identifier for tunnel in document["tunnels"])
    document["nodes"].remove(added_node)
    document["connections"].remove(added_edges[0])
    document["positions"].pop(identifier)
    return document


def test_showcase_time_extraction_preserves_complete_prior_analysis():
    document = _without_showcase_time_point_branch(
        _load_example("exhaustive-inspector-showcase.json")
    )
    historical_hash = "ac43f4fd8333102af760d20a8056237e20413a5ce589ac22bdae2224d613bc42"
    assert scientific_workflow_hash(document) == historical_hash
    assert (
        scientific_workflow_hash(_restore_and_reserialize(document)) == historical_hash
    )


def _without_showcase_imagej_gaussian_branch(
    document: dict[str, Any],
) -> dict[str, Any]:
    document = _without_showcase_time_point_branch(document)
    identifier = "imagej_gaussian_blur_1"
    (added_node,) = [node for node in document["nodes"] if node["id"] == identifier]
    assert added_node == {
        "id": identifier,
        "operation_id": "imagej_gaussian_blur",
        "params": {"sigma": 1.5},
    }
    added_edges = [
        edge for edge in document["connections"]
        if identifier in (edge["source"], edge["target"])
    ]
    assert added_edges == [
        {
            "source": "split_axis_1",
            "target": identifier,
            "target_port": 0,
            "source_port": 0,
            "tunnel": "Nuclear uint16",
        }
    ]
    added_tunnels = [
        tunnel for tunnel in document["tunnels"]
        if tunnel["name"] == "Nuclear uint16" or tunnel["source"] == identifier
    ]
    assert added_tunnels == [
        {"name": "Nuclear uint16", "source": "split_axis_1", "source_port": 0}
    ]
    # Only this new branch may subscribe to the new uint16 source tunnel.
    assert [
        edge for edge in document["connections"]
        if edge.get("tunnel") == "Nuclear uint16"
    ] == added_edges
    document["nodes"].remove(added_node)
    document["connections"].remove(added_edges[0])
    document["tunnels"].remove(added_tunnels[0])
    document["positions"].pop(identifier)
    return document


def test_showcase_imagej_gaussian_preserves_complete_prior_analysis():
    document = _without_showcase_imagej_gaussian_branch(
        _load_example("exhaustive-inspector-showcase.json")
    )
    # Independently compared with HEAD: every prior node/edge/parameter/tunnel
    # record is unchanged. This digest remains the previous current golden.
    historical_hash = "8d6ad9b4559389d64f154527482bfe35aef9d4c3643d4a112f8e6fc3c7ac25fb"
    assert scientific_workflow_hash(document) == historical_hash
    assert (
        scientific_workflow_hash(_restore_and_reserialize(document)) == historical_hash
    )


def _without_showcase_tracking_lane(document: dict[str, Any]) -> dict[str, Any]:
    document = _without_showcase_imagej_gaussian_branch(document)
    added_nodes = {
        "input_13": "input",
        "extract_channel_3": "extract_channel",
        "detect_spots_per_frame_1": "detect_spots_per_frame",
        "build_tracks_1": "build_tracks",
        "select_table_columns_2": "select_table_columns",
    }
    assert {
        node["id"]: node["operation_id"]
        for node in document["nodes"] if node["id"] in added_nodes
    } == added_nodes
    added_edges = [
        edge for edge in document["connections"]
        if edge["source"] in added_nodes or edge["target"] in added_nodes
    ]
    assert added_edges == [
        {"source": "input_13", "target": "extract_channel_3",
         "target_port": 0, "source_port": 0},
        {"source": "extract_channel_3", "target": "detect_spots_per_frame_1",
         "target_port": 0, "source_port": 0},
        {"source": "detect_spots_per_frame_1", "target": "build_tracks_1",
         "target_port": 0, "source_port": 0},
        {"source": "build_tracks_1", "target": "select_table_columns_2",
         "target_port": 0, "source_port": 1},
    ]
    assert not any(tunnel["source"] in added_nodes for tunnel in document["tunnels"])
    document["nodes"] = [
        node for node in document["nodes"] if node["id"] not in added_nodes
    ]
    document["connections"] = [
        edge for edge in document["connections"] if edge not in added_edges
    ]
    for identifier in added_nodes:
        document["positions"].pop(identifier)
    document["notes"] = [
        note for note in document["notes"] if note["id"] != "lane_tracking"
    ]
    return document


def test_showcase_tracking_lane_preserves_complete_eleven_lane_analysis():
    document = _without_showcase_tracking_lane(
        _load_example("exhaustive-inspector-showcase.json")
    )
    historical_hash = "f240afc98d039735deda606d7d9be963e5bb619561c56f7858c6cf9ab4a93f65"
    assert scientific_workflow_hash(document) == historical_hash
    assert (
        scientific_workflow_hash(_restore_and_reserialize(document)) == historical_hash
    )


def _without_showcase_detection_lane(document: dict[str, Any]) -> dict[str, Any]:
    document = _without_showcase_tracking_lane(document)
    added_nodes = {
        "input_12": "input",
        "select_axis_slice_2": "select_axis_slice",
        "extract_channel_2": "extract_channel",
        "crop_stack_2": "crop_stack",
        "template_match_1": "template_match",
        "find_peaks_1": "find_peaks",
    }
    assert {
        node["id"]: node["operation_id"]
        for node in document["nodes"]
        if node["id"] in added_nodes
    } == added_nodes
    added_edges = [
        edge
        for edge in document["connections"]
        if edge["source"] in added_nodes or edge["target"] in added_nodes
    ]
    # Require these exact internal edges, not arbitrary edges touching the new
    # nodes: an accidental dependency on a prior lane must fail preservation.
    assert added_edges == [
        {
            "source": "input_12",
            "target": "select_axis_slice_2",
            "target_port": 0,
            "source_port": 0,
        },
        {
            "source": "select_axis_slice_2",
            "target": "extract_channel_2",
            "target_port": 0,
            "source_port": 0,
        },
        {
            "source": "extract_channel_2",
            "target": "crop_stack_2",
            "target_port": 0,
            "source_port": 0,
        },
        {
            "source": "extract_channel_2",
            "target": "template_match_1",
            "target_port": 0,
            "source_port": 0,
            "tunnel": "Detection selected image",
        },
        {
            "source": "crop_stack_2",
            "target": "template_match_1",
            "target_port": 1,
            "source_port": 0,
        },
        {
            "source": "template_match_1",
            "target": "find_peaks_1",
            "target_port": 0,
            "source_port": 0,
        },
        {
            "source": "template_match_1",
            "target": "find_peaks_1",
            "target_port": 1,
            "source_port": 1,
            "tunnel": "Detection valid support",
        },
    ]
    added_tunnels = [
        tunnel for tunnel in document["tunnels"]
        if tunnel["source"] in added_nodes
    ]
    assert added_tunnels == [
        {
            "name": "Detection selected image",
            "source": "extract_channel_2",
            "source_port": 0,
        },
        {
            "name": "Detection valid support",
            "source": "template_match_1",
            "source_port": 1,
        },
    ]
    document["nodes"] = [
        node for node in document["nodes"] if node["id"] not in added_nodes
    ]
    document["connections"] = [
        edge for edge in document["connections"] if edge not in added_edges
    ]
    document["tunnels"] = [
        tunnel for tunnel in document["tunnels"] if tunnel not in added_tunnels
    ]
    for identifier in added_nodes:
        document["positions"].pop(identifier)
    document["notes"] = [
        note for note in document["notes"] if note["id"] != "lane_detection"
    ]
    return document


def test_showcase_detection_lane_preserves_complete_a2_analysis():
    document = _without_showcase_detection_lane(
        _load_example("exhaustive-inspector-showcase.json")
    )
    # Verified against both v0.16.0a2 and e66ea8b: all prior 152 node records,
    # 185 connection records and 13 tunnel records are exactly unchanged.
    historical_hash = "b77b9ec8e45f139b78f36e24e86e37289695730014f456b10c66bc3efe4415c4"
    assert scientific_workflow_hash(document) == historical_hash
    assert (
        scientific_workflow_hash(_restore_and_reserialize(document)) == historical_hash
    )


def test_showcase_label_skeleton_branch_preserves_registration_analysis():
    document = _without_label_skeleton_branch(
        _without_showcase_detection_lane(
            _load_example("exhaustive-inspector-showcase.json")
        )
    )
    previous_hash = "32be7bd0081212c171f3dc1aa88f1901a3c50558cb4a66785bd2c26091d1e5ba"
    assert scientific_workflow_hash(document) == previous_hash
    assert scientific_workflow_hash(_restore_and_reserialize(document)) == previous_hash


def test_showcase_registration_lane_preserves_label_skeleton_analysis():
    document = _without_showcase_registration_lane(
        _without_showcase_detection_lane(
            _load_example("exhaustive-inspector-showcase.json")
        )
    )
    previous_hash = "c13d64f69bd1818a0ae92aacc4745989282f0302d1ddd8263a25e3c236b3405c"
    assert scientific_workflow_hash(document) == previous_hash
    assert scientific_workflow_hash(_restore_and_reserialize(document)) == previous_hash


def _without_showcase_a2_additions() -> dict[str, Any]:
    return _without_label_skeleton_branch(
        _without_showcase_registration_lane(
            _without_showcase_detection_lane(
                _load_example("exhaustive-inspector-showcase.json")
            )
        )
    )


def test_showcase_a2_additions_preserve_the_prior_nine_lane_analysis():
    document = _without_showcase_a2_additions()
    historical_hash = "7f5bcf569782aaf4a89a191b28752c394227abb43ea7c716773811e1ece7e624"
    assert scientific_workflow_hash(document) == historical_hash
    assert (
        scientific_workflow_hash(_restore_and_reserialize(document)) == historical_hash
    )


def test_showcase_adds_mask_and_boundary_qc_without_changing_preexisting_analysis():
    document = _without_showcase_a2_additions()
    # The added plot consumes the existing measurement table without changing
    # it or the legacy summary recipe. Strip only that display branch before
    # checking the historical scientific graph.
    document["nodes"] = [
        node for node in document["nodes"] if node["id"] != "plot_results_1"
    ]
    document["connections"] = [
        edge for edge in document["connections"]
        if edge["target"] != "plot_results_1"
    ]
    document["positions"].pop("plot_results_1")
    compartment_lane = {
        "input_9",
        "convert_dtype_2",
        "rescale_intensity_2",
        "cellprofiler_smooth_1",
        "cellprofiler_primary_objects_1",
        "cellprofiler_threshold_1",
        "cellprofiler_propagation_seeds_1",
        "cellprofiler_propagation_2",
        "cellprofiler_finish_cells_1",
        "cellprofiler_cytoplasm_1",
    }
    document["nodes"] = [
        node for node in document["nodes"] if node["id"] not in compartment_lane
    ]
    document["connections"] = [
        edge
        for edge in document["connections"]
        if edge["source"] not in compartment_lane
        and edge["target"] not in compartment_lane
    ]
    for identifier in compartment_lane:
        document["positions"].pop(identifier)
    assert scientific_workflow_hash(document) == (
        "8ae1b99c0c19585c6e6d5b28b0a62312f65b95379caf198294d7f6f2eeea6f7d"
    )
    propagation_lane = {
        "input_8",
        "h_maxima_markers_2",
        "binary_threshold_2",
        "cellprofiler_propagation_1",
    }
    document["nodes"] = [
        node for node in document["nodes"] if node["id"] not in propagation_lane
    ]
    document["connections"] = [
        edge
        for edge in document["connections"]
        if edge["source"] not in propagation_lane
        and edge["target"] not in propagation_lane
    ]
    for identifier in propagation_lane:
        document["positions"].pop(identifier)
    assert scientific_workflow_hash(document) == (
        "73c0d4bdec149820aa62922d30d4e22b3f34b1769661e465e6b0686d75180a58"
    )
    mask_id = "colocalization_mask_1"
    document["nodes"] = [node for node in document["nodes"] if node["id"] != mask_id]
    document["connections"] = [
        edge
        for edge in document["connections"]
        if mask_id not in (edge["source"], edge["target"])
    ]
    document["positions"].pop(mask_id)
    assert scientific_workflow_hash(document) == (
        "8a6ed48c2f96869ec7e4d1ee58bea3552481c639a3e72460cb85f95700903cb3"
    )

    boundary_id = "find_label_boundaries_1"
    (boundary,) = [node for node in document["nodes"] if node["id"] == boundary_id]
    assert boundary == {
        "id": boundary_id,
        "operation_id": "find_label_boundaries",
        "params": {
            "boundary_placement": "Inside objects",
            "spatial_mode": "Auto from axes",
            "connectivity": "Face connected",
        },
    }
    edges = [
        edge
        for edge in document["connections"]
        if boundary_id in (edge["source"], edge["target"])
    ]
    assert edges == [
        {
            "source": "relabel_sequential_1",
            "target": boundary_id,
            "target_port": 0,
            "source_port": 0,
        }
    ]
    document["nodes"].remove(boundary)
    document["connections"].remove(edges[0])
    document["positions"].pop(boundary_id)
    assert scientific_workflow_hash(document) == (
        "54a9d1145c119130e8a9cf8dd7a88fa819ddf637f9d84c92c086bae829393b18"
    )


@pytest.mark.parametrize(
    ("operation_id", "parameter", "value"),
    (
        ("mask_to_3d_mesh", "object_mode", "Connected objects"),
        ("color_mesh_objects", "color_by", "mesh_volume_physical"),
        ("filter_mesh_objects", "minimum", 11.0),
        ("smooth_mesh", "strength", 0.1),
        ("simplify_mesh", "target_percent", 60.0),
    ),
)
def test_mesh_example_hash_tracks_object_and_geometry_choices(
    operation_id, parameter, value
):
    original = _load_example("synthetic-mesh-objects.json")
    changed = deepcopy(original)
    node = next(n for n in changed["nodes"] if n["operation_id"] == operation_id)
    assert node["params"][parameter] != value
    node["params"][parameter] = value
    assert scientific_workflow_hash(changed) != scientific_workflow_hash(original)
    assert scientific_workflow_hash(changed) == scientific_workflow_hash(
        _restore_and_reserialize(changed)
    )


def _reverse_mapping_key_order(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _reverse_mapping_key_order(value[key])
            for key in reversed(tuple(value))
        }
    if isinstance(value, list):
        return [_reverse_mapping_key_order(item) for item in value]
    return value


def test_schema_v3_scientific_hash_is_independent_of_record_and_mapping_order():
    document = _load_example("synthetic-colocalization-racc.json")
    reordered = _reverse_mapping_key_order(document)
    reordered["nodes"].reverse()
    reordered["connections"].reverse()
    reordered["tunnels"].reverse()

    assert scientific_workflow_hash(reordered) == scientific_workflow_hash(document)


def test_focused_racc_example_has_tuned_manual_thresholds():
    document = _load_example("synthetic-colocalization-racc.json")

    threshold_modes = {
        node["id"]: node["params"]["threshold_mode"]
        for node in document["nodes"]
        if "threshold_mode" in node["params"]
    }

    assert threshold_modes == {
        "racc_index_1": "Manual",
        "masked_racc_index_1": "Manual",
    }

    nodes = {node["id"]: node for node in document["nodes"]}
    assert nodes["binary_threshold_1"]["params"]["threshold"] == 30000
    for node_id in ("racc_index_1", "masked_racc_index_1"):
        assert nodes[node_id]["params"]["channel_1_threshold"] == 43970.51
        assert nodes[node_id]["params"]["channel_2_threshold"] == 48073.03
        assert nodes[node_id]["params"]["theta_degrees"] == 45
        assert nodes[node_id]["params"]["include_percentile"] == 99
        assert nodes[node_id]["params"]["output_dtype"] == "float32"


def test_overlap_example_keeps_costes_segmentation_separate_from_racc():
    document = _load_example("synthetic-colocalization-overlap.json")
    threshold_modes = {
        node["id"]: node["params"]["threshold_mode"]
        for node in document["nodes"]
        if "threshold_mode" in node["params"]
    }
    assert threshold_modes == {
        "colocalization_mask_1": "Costes auto",
        "colocalized_voxels_1": "Costes auto",
        "colocalization_metrics_1": "Costes auto",
        "masked_colocalized_voxels_1": "Costes auto",
        "masked_colocalization_metrics_1": "Costes auto",
    }
    assert not any("racc" in node["operation_id"] for node in document["nodes"])


def _combined_colocalization_examples() -> dict[str, Any]:
    racc = _load_example("synthetic-colocalization-racc.json")
    overlap = _load_example("synthetic-colocalization-overlap.json")
    racc_nodes = {node["id"]: node for node in racc["nodes"]}
    overlap_nodes = {node["id"]: node for node in overlap["nodes"]}
    common_ids = racc_nodes.keys() & overlap_nodes.keys()
    assert common_ids == {"input", "split_channels_1", "binary_threshold_1"}
    assert len(racc_nodes) == 5
    assert len(overlap_nodes) == 11
    for node_id in common_ids:
        assert racc_nodes[node_id] == overlap_nodes[node_id]
    combined = deepcopy(racc)
    combined["nodes"] = list((racc_nodes | overlap_nodes).values())
    for collection in ("connections", "tunnels"):
        unique = {
            json.dumps(record, sort_keys=True): record
            for record in (*racc[collection], *overlap[collection])
        }
        combined[collection] = list(unique.values())
    combined["positions"] = racc["positions"] | overlap["positions"]
    for document in (racc, overlap):
        ids = {node["id"] for node in document["nodes"]}
        assert set(document["positions"]) == ids
        assert all(
            edge["source"] in ids and edge["target"] in ids
            for edge in document["connections"]
        )
        assert all(tunnel["source"] in ids for tunnel in document["tunnels"])
    return combined


def test_split_colocalization_examples_preserve_the_complete_prior_analysis():
    # This is the exact 13-node scientific contract before the catalog split.
    # Reconstructing its union prevents accidental retuning or lost coverage.
    assert scientific_workflow_hash(_combined_colocalization_examples()) == (
        "380c53b1881b61c4173dfa6c1f48aa864ab45ecdf599e29b1b317689e235e744"
    )


@pytest.mark.parametrize(
    "filename",
    ["synthetic-colocalization-racc.json", "synthetic-colocalization-overlap.json"],
)
def test_split_colocalization_example_packaged_copy_matches_repository(filename):
    repository_file = Path(__file__).resolve().parents[3] / "examples" / filename
    assert repository_file.read_bytes() == (_EXAMPLE_DIR / filename).read_bytes()


def test_overlap_chain_preserves_the_historical_nine_node_analysis():
    document = _combined_colocalization_examples()
    added_ids = {
        "colocalization_mask_1",
        "remove_small_objects_1",
        "label_connected_components_1",
        "measure_objects_1",
    }
    document["nodes"] = [
        node for node in document["nodes"] if node["id"] not in added_ids
    ]
    document["connections"] = [
        connection
        for connection in document["connections"]
        if connection["source"] not in added_ids
        and connection["target"] not in added_ids
    ]
    document["positions"] = {
        node_id: position
        for node_id, position in document["positions"].items()
        if node_id not in added_ids
    }
    assert scientific_workflow_hash(document) == (
        "294fba5428ae41a8edaaf9d63d89d9104d6271fac0525d2544b5002ff84efc37"
    )
