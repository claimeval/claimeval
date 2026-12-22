"""Rebuild all checked-in benchmark result JSON from the frozen input snapshots."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="regenerate reports in a temporary directory and compare them byte-for-byte",
    )
    args = parser.parse_args()

    manifest = json.loads((ROOT / "manifest.json").read_text())
    for relative in manifest.get("reproduction_inputs", []):
        path = ROOT / relative
        expected = manifest["files"].get(relative)
        if expected is None or not path.is_file():
            raise SystemExit(f"manifest input is missing: {relative}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected["sha256"]:
            raise SystemExit(f"SHA-256 mismatch for benchmark input: {relative}")

    with tempfile.TemporaryDirectory(prefix="claimeval-reproduce-") as temp:
        temp_root = Path(temp)
        normalized = temp_root / "normalized"
        generated = temp_root / "results" if args.check else None
        (generated or ROOT).mkdir(parents=True, exist_ok=True)

        def run(command: list[str], output: Path | None = None) -> str:
            proc = subprocess.run(command, cwd=REPO, text=True, capture_output=True)
            if proc.returncode:
                sys.stderr.write(proc.stdout)
                sys.stderr.write(proc.stderr)
                raise SystemExit(proc.returncode)
            if output is not None:
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(proc.stdout)
            return proc.stdout

        def result_path(dataset: str, filename: str) -> Path:
            base = generated if generated is not None else ROOT
            return base / dataset / "results" / filename

        run([sys.executable, "benchmarks/deepswe-v1.1/prepare.py", "--output-dir", str(normalized / "deepswe")])
        run([sys.executable, "benchmarks/tau2-bench/prepare.py", "--output-dir", str(normalized / "tau2")])

        jobs = [
            ("terminal-bench-2.0", "task-prevalence.json", [
                "--seed", "1103", "workload",
                "benchmarks/terminal-bench-2.0/inputs/runs.jsonl",
                "benchmarks/terminal-bench-2.0/inputs/task-labels.json",
                "benchmarks/terminal-bench-2.0/inputs/task-prevalence-weights.json",
                "--map", "benchmarks/terminal-bench-2.0/inputs/field-map.json",
                "--boot", "1000", "--mode", "task", "--cost-stat", "mean",
            ]),
            ("terminal-bench-2.0", "equal-category.json", [
                "--seed", "1104", "workload",
                "benchmarks/terminal-bench-2.0/inputs/runs.jsonl",
                "benchmarks/terminal-bench-2.0/inputs/task-labels.json",
                "benchmarks/terminal-bench-2.0/inputs/equal-category-weights.json",
                "--map", "benchmarks/terminal-bench-2.0/inputs/field-map.json",
                "--boot", "1000", "--mode", "task", "--cost-stat", "mean",
            ]),
            ("swe-bench-verified", "task-prevalence.json", [
                "--seed", "3302", "workload",
                "benchmarks/swe-bench-verified/inputs/verified-runs.jsonl",
                "benchmarks/swe-bench-verified/inputs/repository-labels.json",
                "benchmarks/swe-bench-verified/inputs/task-prevalence-weights.json",
                "--map", "benchmarks/swe-bench-verified/inputs/field-map.json",
                "--boot", "1000", "--mode", "task", "--cost-stat", "mean",
            ]),
            ("swe-bench-verified", "equal-repository.json", [
                "--seed", "3303", "workload",
                "benchmarks/swe-bench-verified/inputs/verified-runs.jsonl",
                "benchmarks/swe-bench-verified/inputs/repository-labels.json",
                "benchmarks/swe-bench-verified/inputs/equal-repository-weights.json",
                "--map", "benchmarks/swe-bench-verified/inputs/field-map.json",
                "--boot", "1000", "--mode", "task", "--cost-stat", "mean",
            ]),
            ("swe-bench-verified", "cost-per-accepted.json", [
                "--seed", "4305", "accepted-outcomes",
                "benchmarks/swe-bench-verified/inputs/costed-runs.jsonl",
                "--map", "benchmarks/swe-bench-verified/inputs/field-map.json", "--boot", "1000",
            ]),
            ("deepswe-v1.1", "glm-opus-billed.json", [
                "workload", str(normalized / "deepswe/deepswe-glm-opus-billed_usd.jsonl"),
                "benchmarks/deepswe-v1.1/inputs/task-labels.json",
                "benchmarks/deepswe-v1.1/inputs/task-weights.json",
                "--map", "benchmarks/deepswe-v1.1/inputs/field-map.json", "--boot", "10000",
                "--mode", "cluster_t", "--cost-stat", "mean",
            ]),
            ("deepswe-v1.1", "glm-opus-solo.json", [
                "workload", str(normalized / "deepswe/deepswe-glm-opus-sole_usd.jsonl"),
                "benchmarks/deepswe-v1.1/inputs/task-labels.json",
                "benchmarks/deepswe-v1.1/inputs/task-weights.json",
                "--map", "benchmarks/deepswe-v1.1/inputs/field-map.json", "--boot", "10000",
                "--mode", "cluster_t", "--cost-stat", "mean",
            ]),
            ("deepswe-v1.1", "kimi-billed.json", [
                "workload", str(normalized / "deepswe/deepswe-kimi-billed_usd.jsonl"),
                "benchmarks/deepswe-v1.1/inputs/task-labels.json",
                "benchmarks/deepswe-v1.1/inputs/task-weights.json",
                "--map", "benchmarks/deepswe-v1.1/inputs/field-map.json", "--boot", "10000",
                "--mode", "cluster_t", "--cost-stat", "mean",
            ]),
            ("deepswe-v1.1", "kimi-solo.json", [
                "workload", str(normalized / "deepswe/deepswe-kimi-sole_usd.jsonl"),
                "benchmarks/deepswe-v1.1/inputs/task-labels.json",
                "benchmarks/deepswe-v1.1/inputs/task-weights.json",
                "--map", "benchmarks/deepswe-v1.1/inputs/field-map.json", "--boot", "10000",
                "--mode", "cluster_t", "--cost-stat", "mean",
            ]),
        ]

        tau2_config_sources = json.loads((normalized / "tau2/configuration-sources.json").read_text())
        tau2_full_configs = json.loads((normalized / "tau2/complete-configurations.json").read_text())
        tau2_ablation_configs = [
            config for config in tau2_config_sources
            if config.startswith("gpt-4-1_openai_2024-06-20")
        ]
        if len(tau2_ablation_configs) != 2:
            raise RuntimeError(f"expected the default and no-user-op τ² variants, found {tau2_ablation_configs}")
        tau2_input = str(normalized / "tau2/runs.jsonl")
        tau2_labels = str(normalized / "tau2/task-labels.json")
        tau2_field_map = "benchmarks/tau2-bench/inputs/field-map.json"
        jobs.extend([
            ("tau2-bench", "task-prevalence.json", [
                "--seed", "5401", "workload", tau2_input, tau2_labels,
                str(normalized / "tau2/task-prevalence-weights.json"),
                "--map", tau2_field_map, "--boot", "1000", "--mode", "task", "--cost-stat", "mean",
                "--configs", ",".join(tau2_full_configs),
            ]),
            ("tau2-bench", "equal-domain.json", [
                "--seed", "5402", "workload", tau2_input, tau2_labels,
                str(normalized / "tau2/equal-domain-weights.json"),
                "--map", tau2_field_map, "--boot", "1000", "--mode", "task", "--cost-stat", "mean",
                "--configs", ",".join(tau2_full_configs),
            ]),
            ("tau2-bench", "telecom-ablation.json", [
                "--seed", "5403", "workload", tau2_input, tau2_labels,
                str(normalized / "tau2/telecom-only-weights.json"),
                "--map", tau2_field_map, "--boot", "1000", "--mode", "task", "--cost-stat", "mean",
                "--configs", ",".join(tau2_ablation_configs),
            ]),
        ])

        osworld_output = result_path("osworld-v2.1", "claim-audit.json")
        run([sys.executable, "benchmarks/osworld-v2.1/prepare.py", "--output", str(osworld_output)])
        print("generated osworld-v2.1/results/claim-audit.json")

        public_command = [sys.executable, "benchmarks/public_agent_audit.py", "--write"]
        if generated is not None:
            public_command += ["--output-dir", str(generated)]
        run(public_command)
        print("generated public agent score audits")

        for dataset, filename, arguments in jobs:
            output = result_path(dataset, filename)
            run([sys.executable, "-m", "claimeval", *arguments], output)
            print(f"generated {dataset}/results/{filename}")

        if args.check:
            expected = sorted((ROOT.glob("*/results/*.json")))
            mismatches = []
            for path in expected:
                regenerated = generated / path.parent.parent.name / "results" / path.name
                if not regenerated.exists() or regenerated.read_bytes() != path.read_bytes():
                    mismatches.append(path.relative_to(ROOT).as_posix())
            if mismatches:
                print("Result files differ from regenerated output:", file=sys.stderr)
                print("\n".join(mismatches), file=sys.stderr)
                return 1
            for path in expected:
                relative = path.relative_to(ROOT).as_posix()
                manifest_hash = manifest["files"].get(relative, {}).get("sha256")
                actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
                if manifest_hash != actual_hash:
                    mismatches.append(relative)
            if mismatches:
                print("Result files do not match manifest hashes:", file=sys.stderr)
                print("\n".join(sorted(set(mismatches))), file=sys.stderr)
                return 1
            print(f"Verified {len(expected)} checked-in result files byte-for-byte.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
