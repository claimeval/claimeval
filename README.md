<p align="center">
  <img src="https://raw.githubusercontent.com/claimeval/claimeval/main/assets/claimeval-mark.png" width="112" height="112" alt="ClaimEval logo">
</p>

# claimeval

[![PyPI version](https://img.shields.io/pypi/v/claimeval)](https://pypi.org/project/claimeval/)
[![Cost–accuracy paper DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23669068.svg)](https://doi.org/10.5281/zenodo.23669068)
[![Claim-level paper DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24214792.svg)](https://doi.org/10.5281/zenodo.24214792)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

**Uncertainty quantification for cost–accuracy claims about AI agents.**

Leaderboards, press releases, and papers declare:
* *"Agent A is #1 on SWE-bench Verified"*
* *"Model X outperforms Model Y"*
* *"System A matches System B at a fifth of the cost"*
* *"Agent A is Pareto-optimal on the cost–accuracy frontier"*

Each of these is a statement about noisy sample estimates from a finite benchmark of tasks and runs. `claimeval` reports the fraction of bootstrap replicates in which each claim holds, resampling the chosen unit of generalization. This is a bootstrap support measure, not a posterior probability that the claim is true.

---

## 🚀 Quick Start

### Installation

`claimeval` requires only **NumPy**:

```bash
pip install claimeval
```

Or install from source in editable mode:

```bash
git clone https://github.com/claimeval/claimeval.git
cd claimeval
pip install -e .
```

---

## 🔍 Test a Claim in One Command

Evaluate claims against a raw rollout log:

```bash
claimeval claims examples/runs.jsonl examples/claims.json --map examples/map.json
```

**Output:**
```
id        kind            subject                      boot freq  verdict
c1        top1            agent-E                         0.960  supported
c2        pairwise        agent-D                         0.996  supported
c3        cost_dominance  agent-D                         0.717  NOT supported
c4        frontier        agent-A                         0.993  supported
supported = bootstrap frequency >= 0.9; resampling: task
```

The displayed frequency is the fraction of bootstrap replicates in which the
claim holds. It is a bootstrap support measure, not a posterior probability
that the claim is true given the observed data.

### Claim Definitions (`claims.json`)

Define claims in testable JSON schemas:

```json
[
  {
    "id": "c1",
    "kind": "top1",
    "subject": "agent-A",
    "comparators": ["agent-B", "agent-C"]
  },
  {
    "id": "c2",
    "kind": "pairwise",
    "subject": "agent-A",
    "comparators": ["agent-B"]
  },
  {
    "id": "c3",
    "kind": "cost_dominance",
    "subject": "agent-B",
    "comparators": ["agent-D"]
  },
  {
    "id": "c4",
    "kind": "frontier",
    "subject": "agent-A",
    "comparators": ["agent-B", "agent-C", "agent-D"]
  }
]
```

Supported claim types:
* `top1`: The subject strictly leads all comparators.
* `topk`: The subject ranks within the top $k$ systems.
* `pairwise`: The subject strictly outperforms named rivals.
* `parity` (also `equivalent`): Performance difference is within a threshold ($|a_c - a_f| \le \delta$).
* `cheaper_noninferior`: Subject is cheaper than rival and accuracy is within parity margin.
* `frontier`: Subject belongs to the non-dominated Pareto frontier.
* `cost_dominance`: Subject is no more costly and at least as accurate as rival, with at least one strict improvement.

---

## 🐍 Python API

```python
from claimeval import Rollout, RolloutSet, Claim, evaluate_claims

# Ingest rollout records: (config, task_id, seed, success_bool, cost_dollars, group)
rollouts = [
    Rollout("agent-A", "task-1", seed=0, success=1.0, cost=0.15, group="repo-1"),
    Rollout("agent-B", "task-1", seed=0, success=0.0, cost=0.08, group="repo-1"),
    # ...
]
dataset = RolloutSet(rollouts)

# Test a pairwise claim
claims = [Claim("pairwise", subject="agent-A", comparators=["agent-B"])]
results = evaluate_claims(dataset, claims, threshold=0.9, n_boot=2000)

for r in results:
    print(f"Claim {r['id']}: bootstrap support = {r['bootstrap_support']:.3f} -> {r['verdict']}")
```

---

## 📊 Auditing Public Benchmarks Directly

`claimeval` provides built-in loaders for public agent benchmarks:

```bash
# SWE-bench Verified (from github.com/SWE-bench/experiments)
claimeval claims evaluation/verified claims.json --from swebench

# SWE-bench Verified cost leaderboard (mini-SWE-agent runs)
claimeval claims evaluation/verified claims.json --from swebench-cost

# Terminal-Bench 2.0 (Harbor evaluation trees)
claimeval claims submissions/terminal-bench/2.0 claims.json --from terminal-bench

# tau2-bench leaderboard trajectories
claimeval claims tau2_results/ claims.json --from tau2
```

See [public benchmark results and reproduction instructions](https://github.com/claimeval/claimeval/blob/main/BENCHMARK_RESULTS.md).

---

## 🛠️ CLI Toolkit

| Command | Purpose |
|---|---|
| `claimeval claims` | Evaluate a set of typed claims against a rollout dataset |
| `claimeval analyze` | Compute empirical Pareto frontier with membership & dominance probabilities |
| `claimeval categories` | Compare configurations within task categories on a shared task slice |
| `claimeval workload` | Compare configurations for a user-specified category mix |
| `claimeval recommend` | Select a configuration under an accuracy margin and optional cost cap, or abstain |
| `claimeval tipping-points` | Sweep a workload share and show where a pairwise lead changes |
| `claimeval sensitivity` | Check whether a pairwise result changes when one cluster or category is omitted |
| `claimeval followup` | Use the variance decomposition to guide task-versus-repeat data collection |
| `claimeval validate-router` | Compare category routing with a fixed default on held-out tasks or clusters |
| `claimeval export-evidence` | Export compact, versioned benchmark evidence JSON |
| `claimeval join-labels` | Join task metadata for a specific benchmark and suite version |
| `claimeval receipt` | Render a category/workload report as a Markdown receipt |
| `claimeval train-classifier` / `predict-categories` | Train and apply a portable text category model |
| `claimeval check-evidence` | Check evidence identity, recorded configuration versions, and age |
| `claimeval accepted-outcomes` | Estimate acceptance rate and cost per accepted result |
| `claimeval inspect` | Automatically inspect schema and statistics of an unknown evaluation dump |
| `claimeval seed-curve` | Simulate error of a $k$-run study vs. full data |
| `claimeval coverage` | Validate estimator calibration against known ground truth |
| `claimeval demo` | Run an end-to-end demonstration on synthetic benchmark data |

Version 1.2.0 adds cost-free task-score summaries and a reproducible OSWorld v2.1 ranking-claim audit. Use `claimeval.analysis.summarize_scores` with a complete `RolloutSet` to report task-weighted scores and task-bootstrap intervals when costs are unavailable.

Version 1.1.0 adds offline category and workload comparisons, supported
configuration recommendations, sensitivity and follow-up design analyses,
held-out router validation, accepted-outcome cost analysis, and portable
benchmark evidence receipts. These tools analyze saved results. See the
[public benchmark results](https://github.com/claimeval/claimeval/blob/main/BENCHMARK_RESULTS.md) and
[reproduction guide](https://github.com/claimeval/claimeval/blob/main/benchmarks/README.md) for the evidence and its limits.

### Category and workload comparisons

Provide a task-label mapping and a workload mix as JSON. Labels are keyed by
the task IDs in the rollout data:

```json
{"task-1": "bug-fix", "task-2": "refactor"}
```

```json
{"bug-fix": 0.7, "refactor": 0.3}
```

Then run:

```bash
claimeval categories runs.jsonl task-categories.json --map examples/map.json
claimeval workload runs.jsonl task-categories.json workload.json --map examples/map.json
claimeval recommend runs.jsonl task-categories.json workload.json \
  --map examples/map.json --default model-a --margin 0.02 --min-support 0.9 --min-score 0.8
claimeval export-evidence runs.jsonl my-benchmark 2.0 evidence.json \
  --map examples/map.json --labels task-categories.json --source-url https://example.org/results
claimeval sensitivity runs.jsonl task-categories.json model-a model-b --map examples/map.json
claimeval followup runs.jsonl --map examples/map.json --meaningful-gap 0.05 \
  --comparison model-a,model-b --budget-paired-runs 10
claimeval validate-router runs.jsonl task-categories.json workload.json \
  --map examples/map.json --default model-a --min-score 0.8 --splits 30
claimeval accepted-outcomes runs.jsonl --map examples/extended-map.json
claimeval join-labels task-metadata.json terminal-bench 2.0 labels.json \
  --task-field task_id --category-field category
claimeval receipt category-report.json terminal-bench 2.0 receipt.md \
  --reproduce-command 'claimeval categories ...'
```

Category comparisons keep each category's task slice fixed across
configurations and report task coverage, score intervals, pairwise bootstrap
support, and cost only when complete cost records make it comparable. Workload
weights are treated as explicit assumptions and are not silently reweighted
when a positive-weight category lacks evidence. The recommendation API is
offline and advisory: it does not launch a harness. Historical benchmark costs
are not a substitute for current prices or enforceable spend limits.
Workload bootstrap draws share cluster resamples when categories use the same
cluster set and are independent when their cluster sets are disjoint. If
categories overlap on only some clusters, the report marks inference
ineligible and the recommender abstains.
The recommendation objective can minimize expected cost per task, minimize
expected cost per successful outcome while meeting the accuracy policy, or
maximize score under the supplied expected-cost cap.

`sensitivity` labels leave-one-cluster and leave-one-category results as
checks because each omission changes the task mix. `followup` reports the
task-versus-run variance decomposition. For either clustered or unclustered
data, a comparison, meaningful gap, and paired-run budget can simulate
detection rates for adding independent tasks/clusters or repeating existing
tasks. The clustered design compares additional tasks within existing clusters
with additional independent clusters. Outputs state their empirical and
normal-approximation assumptions; they are not power guarantees.

`validate-router` splits by whole clusters when the rollout data has them,
otherwise by tasks. It compares the category policy with the fixed default and
the best single configuration chosen on each training split. It treats the
provided category labels as known by default. Pass `--task-texts
descriptions.json` to train a small text classifier on each training split and
evaluate its errors on held-out tasks, or `--predicted-labels predictions.json`
to measure supplied predictions. The generic rollout schema accepts optional
latency, acceptance, and classification/verification/retry/escalation costs;
these appear in evidence and accepted-outcome summaries when recorded. Base
`cost` should exclude the separately supplied component costs.

The evidence JSON includes benchmark and suite identifiers, aggregate scores
and intervals, coverage, category task counts, resampling settings, cost and
latency summaries, model/harness metadata, acceptance rates when recorded, and
limitations. `check-evidence` verifies benchmark/suite identity, expected
configuration metadata, and an optional maximum age. `receipt` creates a
shareable Markdown summary. These offline workflows do not execute routes or
enforce a live spending limit.

---

## 📖 Citation & Research Paper

If you use `claimeval` in your research, please cite the relevant paper:

> **Claim-Level Evaluation for AI Agents: Most Published Claims Do Not Survive Their Own Data**
> Harish Mashetty (2026)
> DOI: [10.5281/zenodo.24214792](https://doi.org/10.5281/zenodo.24214792)

```bibtex
@article{mashetty2026claimlevel,
  title   = {Claim-Level Evaluation for AI Agents: Most Published Claims Do Not Survive Their Own Data},
  author  = {Mashetty, Harish},
  year    = {2026},
  doi     = {10.5281/zenodo.24214792},
  url     = {https://doi.org/10.5281/zenodo.24214792}
}
```

For work specifically about cost–accuracy frontiers, cite:

> **Cost-Accuracy Frontiers for LLM Agents Are Estimated, Not Observed**
> Harish Mashetty (2026)
> DOI: [10.5281/zenodo.23669068](https://doi.org/10.5281/zenodo.23669068)

```bibtex
@article{mashetty2026costaccuracy,
  title   = {Cost-Accuracy Frontiers for LLM Agents Are Estimated, Not Observed},
  author  = {Mashetty, Harish},
  year    = {2026},
  doi     = {10.5281/zenodo.23669068},
  url     = {https://doi.org/10.5281/zenodo.23669068}
}
```

---

## 📄 License

MIT License. See [LICENSE](https://github.com/claimeval/claimeval/blob/main/LICENSE) for details.

## Orca Harness Advisor

The [ClaimEval Harness Advisor](https://github.com/claimeval/claimeval/blob/main/integrations/orca/README.md) compares harness success, cost and latency for a fixed model and reasoning effort using matched public benchmark trials. It can launch supported recommendations in Orca after an explicit action. Add this repository as a custom catalog in Orca Settings → Plugins.

[Open the advisor in Orca](https://orca.dev/plugins/claimeval.claimeval-harness-advisor?catalog=https%3A%2F%2Fgithub.com%2Fclaimeval%2Fclaimeval.git) · [Plugin guide](https://github.com/claimeval/claimeval/blob/main/integrations/orca/README.md)

Existing installations from the former claimeval-orca catalog or Git URL must be removed and reinstalled from this catalog to receive future updates.
