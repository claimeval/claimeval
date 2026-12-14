# Reproducing the public benchmark results

The files in this directory are the normalized per-run inputs used for the headline analyses in [`BENCHMARK_RESULTS.md`](../BENCHMARK_RESULTS.md). They are snapshots of public benchmark data, not new model runs. The input snapshots, mappings, labels, and weights are pinned by SHA-256 in [`manifest.json`](manifest.json).

From the repository root, install the project and its dependencies:

```sh
python -m pip install -e .
```

## Terminal-Bench 2.0

Recreate task-prevalence and equal-category workload reports:

```sh
python -m claimeval --seed 1103 workload benchmarks/terminal-bench-2.0-runs.jsonl benchmarks/terminal-bench-2.0-labels.json benchmarks/terminal-bench-2.0-task-prevalence-weights.json --map benchmarks/terminal-bench-2.0-map.json --boot 1000 --mode task --cost-stat mean
python -m claimeval --seed 1104 workload benchmarks/terminal-bench-2.0-runs.jsonl benchmarks/terminal-bench-2.0-labels.json benchmarks/terminal-bench-2.0-equal-category-weights.json --map benchmarks/terminal-bench-2.0-map.json --boot 1000 --mode task --cost-stat mean
```

## SWE-bench Verified

Recreate task-prevalence, equal-repository, and cost-per-accepted-result reports:

```sh
python -m claimeval --seed 3302 workload benchmarks/swe-bench-verified-runs.jsonl benchmarks/swe-bench-repository-labels.json benchmarks/swe-bench-task-prevalence-weights.json --map benchmarks/swe-bench-map.json --boot 1000 --mode task --cost-stat mean
python -m claimeval --seed 3303 workload benchmarks/swe-bench-verified-runs.jsonl benchmarks/swe-bench-repository-labels.json benchmarks/swe-bench-equal-repository-weights.json --map benchmarks/swe-bench-map.json --boot 1000 --mode task --cost-stat mean
python -m claimeval --seed 4305 accepted-outcomes benchmarks/swe-bench-costed-runs.jsonl --map benchmarks/swe-bench-map.json --boot 1000
```

## DeepSWE v1.1

The public CSV snapshots and task metadata are normalized locally. The script writes temporary JSONL files to `/tmp/claimeval-benchmarks` by default; pass `--output-dir` to choose another location.

```sh
python benchmarks/prepare_deepswe.py
```

Run the four study/cost-basis reports (10,000 bootstrap replicates, repository-cluster resampling):

```sh
python -m claimeval workload /tmp/claimeval-benchmarks/deepswe-glm-opus-billed_usd.jsonl benchmarks/deepswe-labels.json benchmarks/deepswe-weights.json --map benchmarks/claimeval-map.json --boot 10000 --mode cluster_t --cost-stat mean
python -m claimeval workload /tmp/claimeval-benchmarks/deepswe-glm-opus-sole_usd.jsonl benchmarks/deepswe-labels.json benchmarks/deepswe-weights.json --map benchmarks/claimeval-map.json --boot 10000 --mode cluster_t --cost-stat mean
python -m claimeval workload /tmp/claimeval-benchmarks/deepswe-kimi-billed_usd.jsonl benchmarks/deepswe-labels.json benchmarks/deepswe-weights.json --map benchmarks/claimeval-map.json --boot 10000 --mode cluster_t --cost-stat mean
python -m claimeval workload /tmp/claimeval-benchmarks/deepswe-kimi-sole_usd.jsonl benchmarks/deepswe-labels.json benchmarks/deepswe-weights.json --map benchmarks/claimeval-map.json --boot 10000 --mode cluster_t --cost-stat mean
```

## Provenance and scope

- SWE-bench outcomes and cost records are from the public [SWE-bench Experiments](https://github.com/SWE-bench/experiments) snapshot pinned in the manifest. The broad accuracy panel and 38-configuration costed subset are separate inputs.
- Terminal-Bench outcomes are a frozen public leaderboard snapshot. Task labels come from the public Terminal-Bench 2 metadata; source revisions are recorded in the manifest.
- DeepSWE outcomes are from [coding-agent-cost-bench](https://github.com/agencyenterprise/coding-agent-cost-bench/tree/065578016d9d57f2ba006cac5056d9ebac69977a), pinned to commit `065578016d9d57f2ba006cac5056d9ebac69977a`; official task/repository metadata is included.
- Shared billed and estimated solo costs for DeepSWE are analyzed separately. They are different cost attributions and should not be combined.
- The report does not include router experiments or intermediate router outputs.
