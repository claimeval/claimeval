# Public benchmark results

This is a retrospective analysis of published per-task agent results. No new model runs were performed and no outcomes were invented. Results across benchmarks are not a single ranking: tasks, harnesses, model versions, and cost accounting differ.

| Benchmark | Data | Finding |
|---|---|---|
| Terminal-Bench 2.0 | 58 submissions, 89 tasks, 16 categories; median 5 runs per task | The task-prevalence leader scored 89.9%. Equal category weighting changed the leader, whose score was 90.1%. Only 4 submissions had complete costs across the task mix. |
| SWE-bench Verified | 135 submissions on 500 tasks across 12 repositories; 38 submissions in the costed subset | The top task-weighted scores were 79.2%, 79.2%, and 78.8%. Equal repository weighting changed the leader. In the costed subset, the lowest observed cost per verifier-accepted result was $0.0468 at a 60.0% acceptance rate. |
| DeepSWE v1.1 | 33 tasks, 4 attempts per configuration; 2 separate public studies | Kimi K3 high had the highest Kimi-study pass rate (57.6%; 95% interval 45.6%–69.9%). Mean cost was $2.30 per attempt using shared billed cost or $16.41 using estimated solo cost. The cost bases are reported separately. |

Where shown, intervals describe uncertainty under the specified task and repository resampling designs. They do not establish performance on new benchmarks, newer model versions, or deployment workloads. The results support reporting cost and uncertainty; they do not validate a general-purpose model router.

## Reproduce

The [benchmark bundle](benchmarks/README.md) contains the normalized per-run inputs, task mappings and weights, pinned source information, SHA-256 checksums, and commands used to regenerate the headline analyses. This PR includes the workload-analysis implementation under package version 1.1.0.
