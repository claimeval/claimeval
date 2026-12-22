# Reproducing the public benchmark results

The frozen run snapshots, task labels, workload weights, preparation scripts,
and generated analysis JSON are grouped by benchmark below. The result files are
the exact outputs summarized in [`BENCHMARK_RESULTS.md`](../BENCHMARK_RESULTS.md).
These are retrospective analyses of public run data; no new model runs or
outcomes were generated.

From the repository root, install the package and dependencies:

```sh
python -m pip install -e .
```

Regenerate every checked-in result JSON from the bundled snapshots:

```sh
python benchmarks/reproduce.py
```

Regenerate to temporary files and verify each result matches the committed
output byte-for-byte:

```sh
python benchmarks/reproduce.py --check
```

The additional annotation audits require network access to their pinned source.
The normalization scripts write intermediate files under `/tmp`; the committed
source snapshots remain unchanged. All committed benchmark inputs and reports
are listed with byte counts and SHA-256 digests in [`manifest.json`](manifest.json).

## Benchmark snapshots

| Dataset | Frozen input | Analyses |
|---|---|---|
| [Terminal-Bench 2.0](terminal-bench-2.0/) | 26,255 public leaderboard trials, 58 submissions, 89 tasks, and 16 task categories | Task-prevalence and equal-category workload results |
| [SWE-bench Verified](swe-bench-verified/) | 135 submissions over 500 tasks for accuracy; separate 38-submission costed subset | Task-prevalence, equal-repository, and cost-per-accepted-outcome results |
| [τ²-Bench](tau2-bench/) | 15,190 public S3 trial records from 43 source files; 14 configurations cover all 278 domain/task pairs, plus a telecom-only ablation | Task-prevalence, equal-domain, and telecom-ablation results |
| [OSWorld v2.1](osworld-v2.1/) | 8 OpenGCUA configurations, 82 shared offline tasks; all 108-task run indexes retained | Published ranking and pairwise claim audits |
| [DeepSWE v1.1](deepswe-v1.1/) | Public per-run CSVs and official task/repository metadata; two studies with four attempts per task/configuration | Four reports separating the two studies and two cost attributions |
| [BFCL v4](bfcl-v4/) | 400 simple Python tasks, 3 configurations | Score-only paired claim audit |
| [WebArena](webarena/) | 85 matched tasks, 4 configurations | Expert-label paired claim audit |
| [WorkArena](workarena/) | 118 matched tasks, 4 configurations | Expert-label paired claim audit |
| [AssistantBench](assistantbench/) | 33 matched tasks, 4 configurations | Expert-label paired claim audit |

See [additional public score audits](public-agent-audits.md) for source
selection, limitations and upstream verification.

## Provenance and interpretation

- **OSWorld:** [OpenGCUA task indexes](https://github.com/Tongyi-MAI/OpenGCUA/tree/55c33aea792b48b9c1330a514bfcc8f6d3ecc704/site/src/trajectory-data) and the [official offline task list](https://github.com/xlang-ai/OSWorld-V2/blob/325ab352e2ff7410854bf8e3324c391bc60e7526/evaluation_examples/test_v2_offline_no_internet.json) are pinned. The audit uses the latest evaluated attempt for each of 82 offline tasks across eight configurations. All indexed attempts remain in the snapshots. Some reconstructed scores differ from the paper's table. Costs and paired baseline runs are unavailable. See the [dataset guide](osworld-v2.1/README.md).

- **Terminal-Bench:** the run snapshot comes from the public
  [Harbor leaderboard dataset](https://huggingface.co/datasets/harborframework/terminal-bench-2-leaderboard/tree/572b2614be2c0cb2527e14f5b1e4026f1072e6c1).
  Task metadata comes from the public Terminal-Bench 2.0 dataset. Source
  revisions are recorded in the manifest.
- **SWE-bench:** task outcomes and per-task costs come from the public
  [SWE-bench Experiments](https://github.com/SWE-bench/experiments/tree/40f164d5b8f1d249bf95a6df8b74b577fd8e519d)
  snapshot. The broad accuracy panel and costed subset are separate inputs.
- **τ²-Bench:** the compacted trajectory snapshot was collected from Sierra's
  public [`sierra-tau-bench-public` S3 bucket](https://sierra-tau-bench-public.s3.amazonaws.com/).
  The official [leaderboard submission guide](https://github.com/sierra-research/tau2-bench/blob/main/docs/leaderboard-submission.md)
  documents publishing trajectories to this bucket. The bucket is mutable and
  does not provide a pinned source revision for this snapshot; the exact
  compacted snapshot used here is bundled and pinned by SHA-256. The 14
  complete configurations include 13 with four attempts per task and one with
  one attempt per task. One additional no-user-operation variant covers only
  telecom and is reported separately. The analyses use the recorded reward and
  agent cost, not full conversation transcripts. 107 runs marked
  `infrastructure_error` have no reward; these are scored as failures under the
  [τ-bench leaderboard convention](https://github.com/sierra-research/tau2-bench/releases/tag/v1.0.1).
  Agent costs are incomplete, so the full-set result does not compare cost.
  Task-bootstrap results are conditional on these three observed domains; they
  do not generalize to unseen domains. This is a historical text leaderboard
  snapshot; do not compare its scores directly with the current τ-bench 2.0
  release, whose scores are not comparable with 1.x.
- **DeepSWE:** run outcomes and costs come from the public
  [coding-agent-cost-bench](https://github.com/agencyenterprise/coding-agent-cost-bench/tree/065578016d9d57f2ba006cac5056d9ebac69977a)
  snapshot. The task/repository metadata is included and pinned. Shared billed
  and estimated solo costs are analyzed separately because they are different
  cost attributions.

Resampling settings, random seeds, counts, and source revisions are recorded in
the manifest and the generated result JSON. Intervals describe uncertainty under
the stated resampling design. They do not establish performance on new
benchmarks, newer model versions, or deployment workloads. Current public
results support reporting cost and uncertainty; they do not validate a
general-purpose model router.
