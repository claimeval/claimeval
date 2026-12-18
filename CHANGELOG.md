# Changelog

Notable changes to claimeval are recorded here.

## 1.2.0 — 2026-12-17

### Added

- Task-weighted score summaries with bootstrap intervals for rollouts without cost data.
- Reproducible OSWorld v2.1 ranking-claim audit across eight OpenGCUA configurations on 82 offline tasks.

### Scope

- OSWorld per-task dollar costs and paired baseline runs are unavailable. No cost-routing conclusions are supported.

## 1.1.0 — 2026-12-14

### Added

- Category-level and weighted-workload comparisons with task and cluster-aware uncertainty.
- Workload recommendations with explicit score margins, cost limits, model availability, and abstention reasons.
- Workload tipping-point, leave-one-category/cluster sensitivity, and task-versus-repeat/cluster follow-up analyses.
- Held-out category-routing validation with task-text classification support.
- Versioned benchmark evidence export, freshness checks, and Markdown receipts.
- Acceptance-aware outcomes and optional latency, classification, verification, retry, and escalation cost fields.
- Public benchmark result reports for Terminal-Bench 2.0, SWE-bench Verified, τ²-Bench, and DeepSWE v1.1, including an explicit recommendation to defer a general coding router.

### Changed

- Expanded the CLI and Python API for offline analysis and evidence reporting.
- Updated the README and future-enhancements roadmap to distinguish shipped offline analysis from deferred runtime/plugin execution.

### Scope

- This release does not execute model routes, enforce runtime spend caps, or include a harness plugin.
- Benchmark results are retrospective public-data analyses. Historical costs and held-out replays do not guarantee deployment performance or routing benefit.
