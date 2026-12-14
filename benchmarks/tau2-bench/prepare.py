"""Normalize the frozen public τ²-Bench trajectory snapshot for claimeval."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SNAPSHOT = ROOT / "inputs" / "tau2-trials.json"


def normalize() -> tuple[list[dict], dict[str, str], dict[str, float], dict[str, float], list[str], dict, int]:
    source = json.loads(SNAPSHOT.read_text())
    runs = []
    labels: dict[str, str] = {}
    infra_errors = 0
    source_files = defaultdict(set)
    for row in source["trials"]:
        domain = row["domain"]
        task = f"{domain}:{row['task']}"
        labels[task] = domain
        # One submission directory can contain multiple agent variants. Keep
        # the no-user-operation ablation separate from the default run.
        config = row["sub"]
        if "no-user-op" in row["file"]:
            config += " [no-user-op]"
        source_files[config].add(row["file"])
        cost = row.get("agent_cost")
        reward = row.get("reward")
        if reward is None:
            if row.get("termination") != "infrastructure_error":
                raise ValueError(f"unscored run lacks an infrastructure-error marker: {row}")
            # τ²'s leaderboard convention counts infrastructure errors as
            # failed trials. Keep the outcome; its unreported cost stays NaN.
            reward = 0.0
            infra_errors += 1
        runs.append({
            "config": config,
            "task": task,
            "seed": str(row["trial"]),
            "success": float(reward),
            "cost": float(cost) if cost is not None else "NaN",
            "group": domain,
        })

    task_counts = Counter(labels.values())
    total_tasks = sum(task_counts.values())
    task_prevalence = {d: n / total_tasks for d, n in sorted(task_counts.items())}
    equal_domain = {d: 1.0 / len(task_counts) for d in sorted(task_counts)}
    full_configs = {
        config for config in source_files
        if len({r["task"] for r in runs if r["config"] == config}) == 278
    }
    if (len(runs) != 15190 or len(source_files) != 15 or len(full_configs) != 14
            or len(labels) != 278 or infra_errors != 107):
        raise ValueError("τ² snapshot does not match its pinned row/config/task/error counts")
    if set(task_counts) != {"airline", "retail", "telecom"}:
        raise ValueError(f"unexpected τ² domains: {sorted(task_counts)}")
    return runs, labels, task_prevalence, equal_domain, sorted(full_configs), source_files, infra_errors


def write(output_dir: Path) -> None:
    runs, labels, prevalence, equal, full_configs, source_files, infra_errors = normalize()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "runs.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in runs)
    )
    (output_dir / "task-labels.json").write_text(json.dumps(labels, sort_keys=True, indent=2) + "\n")
    (output_dir / "task-prevalence-weights.json").write_text(
        json.dumps(prevalence, sort_keys=True, indent=2) + "\n"
    )
    (output_dir / "equal-domain-weights.json").write_text(
        json.dumps(equal, sort_keys=True, indent=2) + "\n"
    )
    (output_dir / "telecom-only-weights.json").write_text('{"telecom": 1.0}\n')
    (output_dir / "complete-configurations.json").write_text(
        json.dumps(full_configs, indent=2) + "\n"
    )
    (output_dir / "configuration-sources.json").write_text(
        json.dumps({key: sorted(value) for key, value in sorted(source_files.items())}, indent=2) + "\n"
    )
    print(f"Verified and normalized {len(runs)} τ² runs across {len(labels)} domain-task pairs, "
          f"14 complete configurations, one telecom-only ablation, and {infra_errors} infrastructure failures.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/claimeval-benchmarks/tau2"))
    write(parser.parse_args().output_dir)
