"""Normalize the pinned public DeepSWE per-run CSV snapshots for claimeval."""

from __future__ import annotations

import csv
import json
import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def normalize(source: str, study: str, cost_field: str) -> list[dict]:
    metadata = json.loads((ROOT / "deepswe-tasks-v1.1.json").read_text())
    task_meta = {row["id"]: row for row in metadata["rows"]}
    records = []
    with (ROOT / source).open(newline="") as fh:
        for row in csv.DictReader(fh):
            task = row["task"]
            if task not in task_meta:
                raise ValueError(f"task metadata missing for {task}")
            repo = task_meta[task]["repository"]
            config = row["setup"]
            if study == "glm-opus":
                config = {
                    "opus": "Claude Opus 4.8 / Claude Code",
                    "glm-default": "GLM-5.2 max / opencode",
                    "glm-high": "GLM-5.2 high / opencode",
                    "glm-nothink": "GLM-5.2 no-think / opencode",
                }[config]
            elif study == "kimi":
                config = {
                    "k3": "Kimi K3 default / opencode",
                    "k3-high": "Kimi K3 high / opencode",
                    "k3-low": "Kimi K3 low / opencode",
                }[config]
            cost = row[cost_field]
            if not cost:
                raise ValueError(f"missing {cost_field}: {row}")
            records.append(
                {
                    "config": config,
                    "task": task,
                    "seed": row["run"],
                    "success": int(row["passed"]),
                    "cost": float(cost),
                    "group": repo,
                }
            )
    task_count = len({record["task"] for record in records})
    config_count = len({record["config"] for record in records})
    if task_count != 33 or len(records) != task_count * config_count * 4:
        raise ValueError("unexpected DeepSWE task/config/run coverage")
    return records


def write(study: str, source: str, cost_field: str, output_dir: Path) -> None:
    records = normalize(source, study, cost_field)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"deepswe-{study}-{cost_field}.jsonl"
    output.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in records))
    print(f"Wrote {len(records)} rows to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/tmp/claimeval-benchmarks"),
        help="directory for normalized JSONL files (default: /tmp/claimeval-benchmarks)",
    )
    args = parser.parse_args()
    for study, source in (
        ("glm-opus", "deepswe-glm-opus-per-run.csv"),
        ("kimi", "deepswe-kimi-per-run.csv"),
    ):
        for basis in ("billed_usd", "sole_usd"):
            write(study, source, basis, args.output_dir)
