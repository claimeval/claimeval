"""Audit OpenGCUA's published ordering on the OSWorld v2.1 offline subset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from claimeval.analysis.claims import Claim, evaluate_claims
from claimeval.analysis.scores import summarize_scores
from claimeval.core.schema import Rollout, RolloutSet

ROOT = Path(__file__).resolve().parent / "inputs/opengcua"
SOURCE_REV = "55c33aea792b48b9c1330a514bfcc8f6d3ecc704"
TASK_REV = "325ab352e2ff7410854bf8e3324c391bc60e7526"


def prepare() -> dict:
    catalog = json.loads((ROOT / "catalog.json").read_text())
    tasks = set(json.loads((ROOT / "offline-tasks.json").read_text())["tasks"])
    if len(tasks) != 82 or len(catalog["models"]) != 8:
        raise ValueError("unexpected OSWorld offline suite or model count")
    rows = []
    counts = {}
    published = {}
    for model in catalog["models"]:
        name = model["name"]
        published[name] = model["score"] / 100
        index = json.loads((ROOT / Path(model["index"]).name).read_text())["tasks"]
        if len({t["id"] for t in index}) != len(index) or len(index) != 108:
            raise ValueError(f"invalid task index for {name}")
        if not tasks.issubset({t["id"] for t in index}):
            raise ValueError(f"incomplete offline coverage for {name}")
        all_runs = [r for t in index for r in t["runs"]]
        counts[name] = {"all_tasks": len(index), "all_runs": len(all_runs),
                        "unscored_runs": sum(r["score"] is None for r in all_runs)}
        if len(all_runs) != model["record_count"]:
            raise ValueError(f"run count mismatch for {name}")
        for task in index:
            if task["id"] not in tasks:
                continue
            evaluated = [r for r in task["runs"] if r["score"] is not None]
            # The source sorts by run ID and selects the last evaluated run.
            chosen = next(r for r in task["runs"] if r["key"] == task["default_run"])
            if not evaluated or chosen["key"] != sorted(evaluated, key=lambda r: r["id"])[-1]["key"]:
                raise ValueError(f"invalid default selection for {name} / {task['id']}")
            rows.append(Rollout(name, task["id"], chosen["key"], chosen["score"], float("nan")))
    rs = RolloutSet(rows)
    ordered = sorted(published, key=lambda name: (-published[name], name))
    claims = [Claim("top1", ordered[0], ordered[1:], id="published-leader")]
    claims += [Claim("pairwise", a, [b], id=f"published-order-{i + 1}-{j + 1}")
               for i, a in enumerate(ordered) for j, b in enumerate(ordered) if i < j]
    summary = summarize_scores(rs, n_boot=10000, rng=np.random.default_rng(6201))
    results = evaluate_claims(rs, claims, n_boot=10000, mode="task",
                              rng=np.random.default_rng(6201), thr=0.9)
    scores = summary["configurations"]
    return {
        "benchmark": "OSWorld v2.1 / OpenGCUA", "task_subset": "offline 82",
        "source": "https://github.com/Tongyi-MAI/OpenGCUA",
        "source_revision": SOURCE_REV, "task_source_revision": TASK_REV,
        "paper": "https://arxiv.org/abs/2610.22200",
        "selection": "latest evaluated attempt per task, as selected by source index",
        "bootstrap_replicates": 10000, "seed": 6201, "support_threshold": 0.9,
        "record_counts_full_108": counts,
        "score_summary": summary,
        "published_vs_reconstructed": {
            name: {"published_score": published[name],
                   "reconstructed_score": scores[name]["mean_task_score"],
                   "difference": scores[name]["mean_task_score"] - published[name]}
            for name in ordered
        },
        "claims": results,
        "limitations": [
            "Claims audit the ordering implied by the paper's OpenGCUA score table.",
            "Some reconstructed scores differ from the published table; see differences.",
            "All source attempts, including unscored attempts, remain in the input indexes.",
            "Task bootstrap is conditional on selected attempts and the offline subset.",
            "No dollar costs or paired baseline trajectories are available in these indexes.",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(prepare(), indent=2, sort_keys=True, allow_nan=False) + "\n")
