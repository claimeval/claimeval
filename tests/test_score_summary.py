import numpy as np
import pytest

from claimeval.analysis.scores import summarize_scores
from claimeval.core.schema import Rollout, RolloutSet


def test_task_weighting_and_missing_cost():
    rows = [
        Rollout("a", "x", "1", 1, float("nan")),
        Rollout("a", "x", "2", 0, float("nan")),
        Rollout("a", "y", "1", 1, float("nan")),
    ]
    result = summarize_scores(RolloutSet(rows), n_boot=100, rng=np.random.default_rng(7))
    a = result["configurations"]["a"]
    assert a["mean_task_score"] == 0.75
    assert a["best_run_per_task_mean"] == 1
    assert a["runs_per_task"] == {"1": 1, "2": 1}
    assert a["score_interval_95"][0] <= 0.75 <= a["score_interval_95"][1]


def test_score_summary_rejects_incomplete_panels():
    rs = RolloutSet([Rollout("a", "x", "1", 1, 0), Rollout("b", "y", "1", 1, 0)])
    with pytest.raises(ValueError, match="complete task coverage"):
        summarize_scores(rs)
