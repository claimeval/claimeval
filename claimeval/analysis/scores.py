"""Task-weighted summaries for scored runs without requiring cost data."""

from __future__ import annotations

from collections import Counter

import numpy as np

from claimeval.core.schema import RolloutSet
from claimeval.stats.bootstrap import hierarchical_bootstrap


def summarize_scores(rs: RolloutSet, *, n_boot: int = 2000,
                     rng: np.random.Generator | None = None) -> dict:
    """Summarize observed task means with a paired task bootstrap.

    Each observed task has equal weight within a configuration. Missing tasks
    are excluded from the point estimate and reported through coverage.
    """
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    # Bootstrap on the common task set so missing cells cannot be counted as
    # failures by the general-purpose rollout estimator.
    if np.any(rs.counts == 0):
        raise ValueError("score summaries require complete task coverage per configuration")
    boot = hierarchical_bootstrap(rs, n_boot, "task", rng)
    output = {}
    for i, name in enumerate(rs.configs):
        counts = rs.counts[i]
        scores = [rs.success[i, j, :int(n)] for j, n in enumerate(counts)]
        means = np.array([s.mean() for s in scores])
        output[name] = {
            "tasks": len(scores),
            "runs": int(counts.sum()),
            "runs_per_task": {str(k): v for k, v in sorted(Counter(map(int, counts)).items())},
            "mean_task_score": float(means.mean()),
            "score_interval_95": [float(x) for x in np.quantile(boot.acc[:, i], [0.025, 0.975])],
            "best_run_per_task_mean": float(np.mean([s.max() for s in scores])),
            "full_score_rate_task_weighted": float(np.mean([(s == 1).mean() for s in scores])),
        }
    return {"kind": "task_score_summary", "schema_version": 1,
            "resampling": "paired task bootstrap of observed task means",
            "bootstrap_replicates": n_boot, "configurations": output}
