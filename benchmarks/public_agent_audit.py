"""Freeze public graded records and reproduce score-only paired task audits."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from claimeval.analysis.claims import Claim, evaluate_claims
from claimeval.analysis.scores import summarize_scores
from claimeval.core.schema import Rollout, RolloutSet

ROOT = Path(__file__).resolve().parent
ANNOTATION_URL = ("https://huggingface.co/datasets/McGill-NLP/agent-reward-bench/resolve/"
                  "b6d17e646009d6cb63d5dd7be78807b680693f61/data/annotations.csv")
ANNOTATION_HASH = "155be0e6530d190c14a056f0195aaafa081c2a45a36e8f72b922c9fdc6838367"
BFCL_REV = "cadd76a8dc62984e7bf15ecaf358f070bae745cc"
BFCL_TASK_URL = ("https://raw.githubusercontent.com/ShishirPatil/gorilla/"
                 "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/"
                 "bfcl_eval/data/BFCL_v4_simple_python.json")
BFCL_TASK_HASH = "82dd63ba502eb2520c6b5d1d9a5c4b590e03ff261565175561f6228a367d1991"
BFCL = {
    "gpt-4.1-2025-04-14-FC": "62727a112b9c637846c5cf7e2019de7e8dc8ce351d2c6e537f0b672d8d07b70d",
    "claude-sonnet-4-5-20250929-FC": "3e4762a87779c7689604ac7e1c810d899993dbc1f1477113950472f1fa6c1b59",
    "gemini-2.5-flash-FC": "122ea65aa808a1ad5ed58bd3a544c87e5e9d5c7fa6e5dddbf8d4f8cccc6dc0c3",
}
FAMILIES = {"webarena": "webarena", "workarena": "workarena",
            "assistantbench": "assistantbench", "bfcl-v4": "bfcl"}
SEED = 7311
BOOT = 2000


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fetch(url, expected):
    with urlopen(url, timeout=90) as response:
        data = response.read()
    if digest(data) != expected:
        raise ValueError(f"Source checksum mismatch: {url}")
    return data.decode("utf-8")


def freeze():
    """Download pinned sources and extract only IDs, labels and configuration names."""
    annotations = list(csv.DictReader(io.StringIO(fetch(ANNOTATION_URL, ANNOTATION_HASH))))
    out = {}
    for family in ("webarena", "workarena", "assistantbench"):
        out[family] = [
            {"task": r["task_id"], "config": r["model_name"],
             "annotator": r["annotator_name"], "label": r["trajectory_success"]}
            for r in annotations if r["benchmark"] == family
        ]
    rows = []
    tasks = [json.loads(line)["id"] for line in fetch(BFCL_TASK_URL, BFCL_TASK_HASH).splitlines() if line.strip()]
    if len(tasks) != len(set(tasks)):
        raise ValueError("Duplicate BFCL task")
    for model, sha in BFCL.items():
        url = (f"https://raw.githubusercontent.com/HuanzhiMao/BFCL-Result/{BFCL_REV}/"
               f"2025-12-16/score/{model}/non_live/BFCL_v4_simple_python_score.json")
        lines = fetch(url, sha).splitlines()
        header = json.loads(lines[0])
        records = [json.loads(line) for line in lines[1:] if line.strip()]
        # This archive stores failed cases only. Reconstruct successes from
        # the pinned task list, checking the published aggregate counts.
        failures = {r["id"] for r in records}
        if (len(failures) != len(records) or not failures.issubset(tasks)
                or any(r["valid"] is not False for r in records)
                or len(tasks) != header["total_count"]
                or len(tasks) - len(failures) != header["correct_count"]):
            raise ValueError("BFCL error list does not match summary")
        for r in records:
            if r["model_name"] != model or r["test_category"] != "simple_python" or type(r["valid"]) is not bool:
                raise ValueError("Unexpected BFCL record")
        for task in tasks:
            rows.append({"task": task, "config": model, "annotator": "BFCL grader",
                         "label": "Unsuccessful" if task in failures else "Successful"})
    out["bfcl-v4"] = rows
    return out


def encode(obj):
    return json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n"


def audit(family, records):
    # Collapse repeated annotations only when all labels agree. Exclude unsure
    # and conflicting cells, then restrict to tasks observed for every model.
    cells = defaultdict(list)
    for row in records:
        cells[row["config"], row["task"]].append(row["label"])
    configs = sorted({c for c, _ in cells})
    if len(configs) < 2:
        raise ValueError("At least two configurations required")
    valid = {}
    for key, labels in cells.items():
        if len(set(labels)) == 1 and labels[0] in ("Successful", "Unsuccessful"):
            valid[key] = float(labels[0] == "Successful")
    common = sorted(set.intersection(*[{t for c, t in valid if c == config} for config in configs]))
    if not common:
        raise ValueError("No common tasks")
    rs = RolloutSet(Rollout(c, t, "observed", valid[c, t], float("nan"))
                    for c in configs for t in common)
    summary = summarize_scores(rs, n_boot=BOOT, rng=np.random.default_rng(SEED))
    ordered = sorted(configs, key=lambda c: (-summary["configurations"][c]["mean_task_score"], c))
    means = {c: summary["configurations"][c]["mean_task_score"] for c in configs}
    claims = [Claim("pairwise", a, [b], id=f"{a} > {b}")
              for i, a in enumerate(ordered) for b in ordered[i + 1:]
              if means[a] > means[b]]
    checks = evaluate_claims(rs, claims, n_boot=BOOT, mode="task",
                             rng=np.random.default_rng(SEED), thr=0.9)
    return {"benchmark": family, "scope": "matched observed task subset",
            "seed": SEED, "bootstrap_replicates": BOOT, "support_threshold": 0.9,
            "source_rows": len(records), "unique_task_config_cells": len(cells),
            "repeated_annotation_rows": len(records) - len(cells),
            "excluded_ambiguous_cells": len(cells) - len(valid),
            "valid_cells_outside_common_tasks": len(valid) - len(common) * len(configs),
            "common_tasks": len(common), "score_summary": summary, "pairwise_claims": checks,
            "cost_and_latency": "Unavailable in the extracted graded records.",
            "limitations": [
                "Conditional on the observed matched subset; not a full leaderboard reproduction.",
                "Task bootstrap measures task-sampling variation, not repeated agent-run variation.",
                "Bootstrap support is not a posterior probability or a guarantee of future performance.",
                "Pairwise checks are unadjusted for multiple comparisons.",
                "Repeated annotations are collapsed by agreement, not independent runs.",
            ]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true", help="verify upstream hashes and compare extracted snapshots")
    p.add_argument("--write", action="store_true", help="write result files")
    p.add_argument("--freeze", action="store_true", help="write the redistributable BFCL snapshot")
    p.add_argument("--output-dir", type=Path, default=ROOT,
                   help="destination root for generated results")
    args = p.parse_args()
    upstream = freeze()  # Annotation labels are retrieved from the pinned source, never redistributed.
    for family in FAMILIES:
        folder = ROOT / family
        source = folder / "inputs" / "records.json"
        if args.freeze and family == "bfcl-v4":
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_text(encode(upstream[family]))
        records = json.loads(source.read_text()) if family == "bfcl-v4" else upstream[family]
        if records != upstream[family]:
            raise ValueError(f"Snapshot differs from pinned source: {family}")
        result = args.output_dir / family / "results" / "claim-audit.json"
        generated = encode(audit(family, records))
        if args.write:
            result.parent.mkdir(parents=True, exist_ok=True)
            result.write_text(generated)
        elif result.read_text() != generated:
            raise ValueError(f"Result differs: {family}")
        print(f"{family}: verified")


if __name__ == "__main__":
    main()
