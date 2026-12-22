import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "public_agent_audit", Path(__file__).resolve().parents[1] / "benchmarks/public_agent_audit.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_matched_tasks_and_annotation_exclusions():
    rows = [
        {"config": c, "task": t, "label": label}
        for c, t, label in [
            ("a", "shared", "Successful"), ("a", "shared", "Successful"),
            ("b", "shared", "Unsuccessful"),
            ("a", "conflict", "Successful"), ("a", "conflict", "Unsuccessful"),
            ("b", "conflict", "Successful"),
            ("a", "unsure", "Unsure"), ("b", "unsure", "Successful"),
        ]
    ]
    result = audit.audit("test", rows)
    assert result["common_tasks"] == 1
    assert result["repeated_annotation_rows"] == 2
    assert result["excluded_ambiguous_cells"] == 2
    assert result["score_summary"]["configurations"]["a"]["mean_task_score"] == 1
    assert result["pairwise_claims"][0]["bootstrap_support"] == 1


def test_no_common_tasks_rejected():
    rows = [{"config": c, "task": c, "label": "Successful"} for c in ("a", "b")]
    with pytest.raises(ValueError, match="No common"):
        audit.audit("test", rows)


def test_equal_scores_not_ordered():
    rows = [{"config": c, "task": "t", "label": "Successful"} for c in ("a", "b")]
    assert audit.audit("test", rows)["pairwise_claims"] == []
