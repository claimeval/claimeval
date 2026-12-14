"""Tests for category, workload, evidence, and offline routing features."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from claimeval import Rollout, RolloutSet
from claimeval.analysis.workload import (
    RoutePolicy,
    compare_categories,
    compare_workload,
    check_evidence_freshness,
    evidence_document,
    evaluate_accepted_outcomes,
    export_evidence,
    join_task_labels,
    markdown_receipt,
    recommend_configuration,
    predict_text_categories,
    sensitivity_analysis,
    suggest_followup_design,
    validate_category_policy,
    workload_tipping_points,
    train_text_classifier,
)


def _rollouts(*, clustered: bool = False, omit: tuple[str, str] | None = None) -> tuple[RolloutSet, dict[str, str]]:
    rows = []
    labels = {}
    for task_idx in range(16):
        task = f"t{task_idx:02d}"
        category = "bug" if task_idx < 8 else "refactor"
        labels[task] = category
        group = f"repo{task_idx // 2}" if clustered else task
        for config in ("a", "b"):
            if omit == (config, task):
                continue
            for seed in range(3):
                # Both systems have the same success rate, with task and seed
                # variation; b is consistently cheaper.
                success = float((task_idx + seed + (config == "b")) % 3 != 0)
                if category == "refactor" and config == "a":
                    success = float((task_idx + seed) % 4 != 0)
                cost = (0.20 if category == "bug" else 0.30) if config == "a" else (
                    0.10 if category == "bug" else 0.15
                )
                rows.append(Rollout(config, task, str(seed), success, cost, group))
    return RolloutSet(rows), labels


def test_compare_categories_reports_common_slices_support_and_unmatched_labels():
    rs, labels = _rollouts()
    labels["not-in-data"] = "bug"
    report = compare_categories(rs, labels, n_boot=80, rng=np.random.default_rng(1))

    assert report["kind"] == "category_comparison"
    assert report["unmatched_label_tasks"] == ["not-in-data"]
    assert report["unlabelled_tasks"] == []
    bug = next(row for row in report["categories"] if row["category"] == "bug")
    assert bug["tasks"] == 8
    assert bug["available"] is True
    assert {row["config"] for row in bug["configurations"]} == {"a", "b"}
    pair = bug["comparisons"][0]
    assert 0 <= pair["left_support"] <= 1
    assert len(pair["gap_interval"]) == 2


def test_compare_categories_marks_incomplete_cost_and_task_coverage():
    rs, labels = _rollouts(omit=("b", "t00"))
    report = compare_categories(rs, labels, n_boot=60, rng=np.random.default_rng(2))
    bug = next(row for row in report["categories"] if row["category"] == "bug")
    b = next(row for row in bug["configurations"] if row["config"] == "b")
    assert b["task_coverage"] == pytest.approx(7 / 8)
    assert b["cost"] is None
    assert bug["cost_comparable"] is False


def test_workload_uses_fixed_weights_and_expected_cost_per_success():
    rs, labels = _rollouts()
    report = compare_workload(
        rs, labels, {"bug": 70, "refactor": 30}, n_boot=100,
        configuration_metadata={"a": {"model": "model-a"}, "b": {"model": "model-b"}},
        rng=np.random.default_rng(3),
    )

    assert report["weights"] == {"bug": 0.7, "refactor": 0.3}
    assert report["recommendation_eligible"] is True
    assert report["cluster_draw_strategy"] == "independent_disjoint"
    assert report["configurations"]["b"]["cost"] < report["configurations"]["a"]["cost"]
    assert report["configurations"]["b"]["cost_per_expected_success"] > 0
    assert len(report["configurations"]["b"]["cost_per_expected_success_interval"]) == 2
    assert report["configurations"]["b"]["metadata"]["model"] == "model-b"


@pytest.mark.parametrize("weights", [{}, {"bug": 0, "refactor": 0}, {"bug": -1}])
def test_workload_rejects_empty_or_invalid_weights(weights):
    rs, labels = _rollouts()
    with pytest.raises(ValueError):
        compare_workload(rs, labels, weights, n_boot=20)


def test_workload_does_not_silently_fill_missing_categories_or_costs():
    rs, labels = _rollouts()
    missing = compare_workload(rs, labels, {"missing": 0.2, "bug": 0.8}, n_boot=20)
    assert missing["recommendation_eligible"] is False
    assert missing["missing_categories"] == ["missing"]

    rs_missing_cost, labels = _rollouts(omit=("b", "t00"))
    report = compare_workload(rs_missing_cost, labels, {"bug": 1.0}, n_boot=40)
    assert report["cost_comparable"] is False
    assert report["configurations"]["a"]["cost"] is None
    assert report["configurations"]["b"]["cost"] is None


def test_workload_rejects_weighted_median_cost():
    rs, labels = _rollouts()
    with pytest.raises(ValueError, match="weighted median"):
        compare_workload(rs, labels, {"bug": 1}, cost_stat="median")


def test_workload_cluster_draw_handling_shared_disjoint_and_partial():
    rs, labels = _rollouts(clustered=True)
    same_sets = {task: "both" for task in labels}
    shared = compare_workload(rs, same_sets, {"both": 1}, n_boot=40, rng=np.random.default_rng(4))
    assert shared["cluster_draw_strategy"] == "shared"
    assert shared["recommendation_eligible"] is True

    partial = {task: ("left" if task == "t00" else "right") for task in labels}
    partial_report = compare_workload(
        rs, partial, {"left": 0.5, "right": 0.5}, n_boot=40, rng=np.random.default_rng(5)
    )
    assert partial_report["cluster_draw_strategy"] == "unsupported_partial_overlap"
    assert partial_report["recommendation_eligible"] is False
    result = recommend_configuration(partial_report, RoutePolicy(default="a"))
    assert result["status"] == "abstain"


def test_recommendation_objectives_constraints_and_abstention():
    rs, labels = _rollouts()
    metadata = {
        "a": {"model": "model-a", "harness": "codex", "tools": ["python", "browser"]},
        "b": {"model": "model-b", "harness": "codex", "tools": ["python", "browser"]},
    }
    report = compare_workload(rs, labels, {"bug": 0.5, "refactor": 0.5}, n_boot=120,
                              accuracy_margin=0.1, configuration_metadata=metadata,
                              rng=np.random.default_rng(6))
    selected = recommend_configuration(report, RoutePolicy(
        default="a", accuracy_margin=0.1, minimum_support=0.8,
        objective="lowest_cost_per_expected_success", cost_cap=0.2,
        required_tools=("browser",),
    ))
    assert selected["status"] == "recommendation"
    assert selected["recommendation"] == "b"

    unavailable = recommend_configuration(report, RoutePolicy(
        default="a", available_harnesses=("claude-code",),
    ))
    assert unavailable["status"] == "abstain"

    high_target = compare_workload(rs, labels, {"bug": 1}, n_boot=40, minimum_score=0.99)
    no_route = recommend_configuration(high_target, RoutePolicy(default="a", minimum_score=0.99))
    assert no_route["status"] == "abstain"
    batch_limited = recommend_configuration(report, RoutePolicy(
        default="a", accuracy_margin=0.1, minimum_support=0.8,
        shared_budget=0.4, batch_size=3,
    ))
    assert batch_limited["status"] == "recommendation"
    assert batch_limited["alternatives"]


def test_workload_tipping_points_and_leave_one_out_sensitivity():
    rs, labels = _rollouts()
    tip = workload_tipping_points(
        rs, labels, {"bug": 1}, "refactor", configs=("a", "b"),
        points=5, n_boot=30, rng=np.random.default_rng(7),
    )
    assert len(tip["sweep"]) == 5
    assert tip["configs"] == ["a", "b"]

    sensitivity = sensitivity_analysis(rs, labels, ("a", "b"), n_boot=30,
                                       rng=np.random.default_rng(8))
    assert sensitivity["baseline"]["tasks"] == 16
    assert len(sensitivity["leave_one_category_out"]) == 2
    assert len(sensitivity["leave_one_cluster_out"]) == 16


def test_followup_variance_and_power_simulation_paths():
    rs, _ = _rollouts()
    report = suggest_followup_design(
        rs, comparison=("a", "b"), meaningful_gap=0.05,
        budget_paired_runs=4, simulations=300, n_boot=40,
        rng=np.random.default_rng(9),
    )
    assert report["kind"] == "followup_design_guidance"
    assert report["power_simulation"] is not None
    assert len(report["power_simulation"]["designs"]) == 5
    assert sum(report["power_simulation"]["best_design_by_detection_rate"][key]
               for key in ("additional_new_tasks", "additional_repeat_runs_on_existing_tasks")) == 4

    clustered, _ = _rollouts(clustered=True)
    unavailable = suggest_followup_design(clustered, n_boot=30)
    assert unavailable["available"] is False
    assert unavailable["power_simulation"] is None
    clustered_power = suggest_followup_design(
        clustered, comparison=("a", "b"), meaningful_gap=0.05,
        budget_paired_runs=2, simulations=100, n_boot=20,
        rng=np.random.default_rng(90),
    )
    assert clustered_power["available"] is True
    assert {"additional_independent_clusters", "additional_tasks_in_existing_clusters"} <= set(
        clustered_power["power_simulation"]["designs"][0]
    )


def test_heldout_validation_measures_supplied_classifier_errors():
    rs, labels = _rollouts()
    predictions = {task: ("refactor" if cat == "bug" else "bug") for task, cat in labels.items()}
    result = validate_category_policy(
        rs, labels, {"bug": 0.5, "refactor": 0.5},
        RoutePolicy(default="a", accuracy_margin=0.2, minimum_support=0.5),
        splits=8, train_fraction=0.65, n_boot=30, predicted_labels=predictions,
        rng=np.random.default_rng(10),
    )
    assert result["available"] is True
    assert result["split_unit"] == "tasks"
    assert result["completed_splits"] > 0
    assert result["classifier_error_rate_mean"] == pytest.approx(1.0)
    assert set(result["strategies"]) == {"router", "default", "best_single"}


def test_evidence_export_is_versioned_and_json_roundtrips(tmp_path: Path):
    rs, labels = _rollouts()
    document = evidence_document(
        rs, benchmark="toy", suite_version="1", labels=labels,
        configuration_metadata={"a": {"model": "model-a", "harness": "codex"}},
        n_boot=60, rng=np.random.default_rng(11),
    )
    output = export_evidence(document, tmp_path / "nested" / "evidence.json")
    saved = json.loads(output.read_text())
    assert saved["schema_version"] == 1
    assert saved["benchmark"] == "toy"
    assert saved["categories"]["bug"]["task_count"] == 8
    assert saved["configurations"]["a"]["metadata"]["model"] == "model-a"
    assert not output.with_suffix(".json.tmp").exists()
    freshness = check_evidence_freshness(
        saved, benchmark="toy", suite_version="1",
        expected_configuration_metadata={"a": {"model": "model-a"}}, max_age_days=1,
    )
    assert freshness["fresh"] is True
    stale = check_evidence_freshness(saved, benchmark="toy", suite_version="wrong")
    assert stale["fresh"] is False


def test_cli_category_and_evidence_commands(tmp_path: Path, capsys):
    from claimeval.__main__ import main

    rs, labels = _rollouts()
    records = []
    for config in rs.configs:
        for ti, task in enumerate(rs.tasks):
            ci = rs.configs.index(config)
            for seed in range(int(rs.counts[ci, ti])):
                records.append({
                    "config": config, "task": task, "seed": str(seed),
                    "success": float(rs.success[ci, ti, seed]),
                    "cost": float(rs.cost[ci, ti, seed]),
                })
    source = tmp_path / "runs.jsonl"
    source.write_text("\n".join(json.dumps(row) for row in records))
    fieldmap = tmp_path / "map.json"
    fieldmap.write_text(json.dumps({"config": "config", "task": "task", "success": "success",
                                   "cost": "cost", "seed": "seed"}))
    label_file = tmp_path / "labels.json"
    label_file.write_text(json.dumps(labels))

    assert main(["categories", str(source), str(label_file), "--map", str(fieldmap), "--boot", "20"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["kind"] == "category_comparison"

    evidence_path = tmp_path / "evidence.json"
    assert main(["export-evidence", str(source), "toy", "1", str(evidence_path), "--map",
                 str(fieldmap), "--labels", str(label_file), "--boot", "20"]) == 0
    assert json.loads(evidence_path.read_text())["benchmark"] == "toy"


def test_cli_label_classifier_receipt_and_freshness_commands(tmp_path: Path, capsys):
    from claimeval.__main__ import main
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps([{"task_id": "t1", "category": "bug"},
                                   {"task_id": "t2", "category": "refactor"}]))
    labels_file = tmp_path / "labels.json"
    assert main(["join-labels", str(metadata), "toy", "1", str(labels_file)]) == 0
    assert json.loads(labels_file.read_text()) == {"t1": "bug", "t2": "refactor"}

    texts = {"a": "fix bug trace", "b": "repair bug", "c": "bug patch", "d": "fix failing test",
             "e": "refactor module", "f": "rename module", "g": "cleanup code", "h": "reorganize code"}
    text_path = tmp_path / "texts.json"
    text_path.write_text(json.dumps(texts))
    categories = {task: ("bug" if task < "e" else "refactor") for task in texts}
    category_path = tmp_path / "categories.json"
    category_path.write_text(json.dumps(categories))
    model_path = tmp_path / "model.json"
    assert main(["train-classifier", str(text_path), str(category_path), str(model_path)]) == 0
    prediction_path = tmp_path / "predictions.json"
    assert main(["predict-categories", str(model_path), str(text_path), str(prediction_path)]) == 0
    assert json.loads(prediction_path.read_text())["a"] == "bug"

    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps({"kind": "category_comparison", "categories": [],
                                       "unlabelled_tasks": [], "unmatched_label_tasks": []}))
    receipt_path = tmp_path / "receipt.md"
    assert main(["receipt", str(report_path), "toy", "1", str(receipt_path)]) == 0
    assert "Claim Eval receipt" in receipt_path.read_text()

    evidence_path = tmp_path / "evidence.json"
    evidence_path.write_text(json.dumps({"schema_version": 1, "benchmark": "toy",
                                        "suite_version": "1", "created_utc": datetime.now(timezone.utc).isoformat(),
                                        "configurations": {}}))
    assert main(["check-evidence", str(evidence_path), "--benchmark", "toy",
                 "--suite-version", "1", "--max-age-days", "10"]) == 0


def test_versioned_metadata_join_classifier_and_markdown_receipt():
    labels = join_task_labels([
        {"benchmark": "tb", "suite_version": "2.0", "task_id": "a", "category": "bug"},
        {"benchmark": "tb", "suite_version": "1.0", "task_id": "old", "category": "bug"},
    ], benchmark="tb", suite_version="2.0")
    assert labels == {"a": "bug"}
    texts = {"a": "repair python bug traceback", "b": "fix broken code bug",
             "c": "repair failing test bug", "d": "python bug patch",
             "e": "format documentation refactor", "f": "rename module refactor",
             "g": "clean up code structure", "h": "reorganize functions"}
    train_labels = {task: ("bug" if task < "e" else "refactor") for task in texts}
    model = train_text_classifier(texts, train_labels)
    predicted = predict_text_categories(model, {"new": "repair python bug traceback"})
    assert predicted["new"] == "bug"
    receipt = markdown_receipt({"kind": "category_comparison", "categories": [],
                                "unlabelled_tasks": [], "unmatched_label_tasks": []},
                               benchmark="tb", suite_version="2.0", reproduce_command="claimeval categories ...")
    assert "tb (2.0)" in receipt
    assert "claimeval categories" in receipt


def test_rollout_extended_metrics_are_ingested_and_costed(tmp_path: Path):
    from claimeval.core.ingest import FieldMap, load
    source = tmp_path / "metrics.jsonl"
    source.write_text(json.dumps({"config": "a", "task": "t", "success": 1, "cost": 1.0,
                                  "cluster": "repo", "latency": 4.5, "class_cost": 0.1,
                                  "verify_cost": 0.2, "retry_cost": 0.3, "escalate_cost": 0.4,
                                  "accepted": True}) + "\n")
    fmap = FieldMap.from_dict({"config": "config", "task": "task", "success": "success",
                               "cost": "cost", "group": "cluster", "latency": "latency",
                               "classification_cost": "class_cost", "verification_cost": "verify_cost",
                               "retry_cost": "retry_cost", "escalation_cost": "escalate_cost",
                               "accepted": "accepted"})
    rs, dropped = load(source, fmap)
    assert dropped == {}
    assert rs.latency_seconds[0, 0, 0] == 4.5
    assert rs.total_cost()[0, 0, 0] == pytest.approx(2.0)
    assert rs.accepted[0, 0, 0] == 1


def test_accepted_outcome_cost_and_interval_with_cluster_resampling():
    rows = []
    for group in ("repo-a", "repo-b", "repo-c"):
        for task_idx in range(2):
            task = f"{group}-{task_idx}"
            for run in range(3):
                rows.append(Rollout("route", task, str(run), 1.0, 1.0, group,
                                    latency_seconds=2.0 + run,
                                    classification_cost=0.1,
                                    accepted=(run != 0)))
    report = evaluate_accepted_outcomes(RolloutSet(rows), n_boot=50,
                                       rng=np.random.default_rng(15))
    result = report["configurations"]["route"]
    assert result["available"] is True
    assert result["accepted_outcome_rate"] == pytest.approx(2 / 3)
    assert result["cost_per_accepted_outcome"] == pytest.approx(1.65)
    assert result["latency_seconds_per_rollout"] == pytest.approx(3.0)
    assert report["resampling"].startswith("cluster")
    missing_acceptance = evaluate_accepted_outcomes(
        RolloutSet([Rollout("x", "t", "0", 1, 1)]), n_boot=5)
    assert missing_acceptance["configurations"]["x"]["available"] is False


def test_heldout_router_can_train_classifier_from_task_text():
    rs, labels = _rollouts()
    texts = {task: ("repair bug traceback" if category == "bug" else "refactor rename module")
             for task, category in labels.items()}
    result = validate_category_policy(
        rs, labels, {"bug": 0.5, "refactor": 0.5},
        RoutePolicy(default="a", accuracy_margin=0.2, minimum_support=0.5),
        splits=4, train_fraction=0.65, n_boot=20, task_texts=texts,
        rng=np.random.default_rng(16),
    )
    assert result["classification_evaluation"] == "held-out text classifier"
    assert result["classifier_error_rate_mean"] == pytest.approx(0.0)
