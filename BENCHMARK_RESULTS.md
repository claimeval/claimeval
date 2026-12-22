# Public benchmark results

This is a retrospective analysis of published per-task agent results. No new model runs were performed and no outcomes were invented. Results across benchmarks are not a single ranking: tasks, harnesses, model versions, and cost accounting differ.

| Benchmark | Data | Finding |
|---|---|---|
| Terminal-Bench 2.0 | 58 submissions, 89 tasks, 16 categories; median 5 runs per task | The task-prevalence leader scored 89.9%. Equal category weighting changed the leader, whose score was 90.1%. Only 4 submissions had complete costs across the task mix. |
| SWE-bench Verified | 135 submissions on 500 tasks across 12 repositories; 38 submissions in the costed subset | The top task-weighted scores were 79.2%, 79.2%, and 78.8%. Equal repository weighting changed the leader. In the costed subset, the lowest observed cost per verifier-accepted result was $0.0468 at a 60.0% acceptance rate. |
| τ²-Bench (text leaderboard snapshot) | 14 complete configurations over 278 task-domain pairs in 3 domains; one configuration has a single run per task. A separate telecom-only ablation is analyzed on its own. | Qwen3.5-397B-A17B Think leads under both task-prevalence weighting (89.4%; 95% interval 87.1%–91.8%) and equal-domain weighting (87.9%; 84.4%–91.4%). Costs are not comparable across all configurations because some are missing. Infrastructure errors are counted as failed trials. |
| OSWorld v2.1 / OpenGCUA | 8 configurations, 82 shared offline tasks; latest evaluated attempt per task | GPT-6 Astra leads the reconstructed scores at 75.74%, with 93.21% bootstrap support for top rank. 19 of 29 table-derived claims clear 0.90 support, including the top-rank claim. Several reconstructed scores differ from the paper's table. Per-task dollar costs and paired baseline results are unavailable. |
| DeepSWE v1.1 | 33 tasks, 4 attempts per configuration; 2 separate public studies | Kimi K3 high had the highest Kimi-study pass rate (57.6%; 95% interval 45.6%–69.9%). Mean cost was $2.30 per attempt using shared billed cost or $16.41 using estimated solo cost. The cost bases are reported separately. |

## Additional score-only audits

| Benchmark | Matched tasks | Highest observed score |
|---|---:|---|
| BFCL v4 simple Python | 400 | Claude Sonnet 4.5 FC, 97.75% |
| WebArena | 85 | Claude 3.7 Sonnet, 50.59% |
| WorkArena | 118 | Claude 3.7 Sonnet, 28.81% |
| AssistantBench | 33 | GPT-4o, 15.15% |

The last three use expert labels from the same AgentRewardBench sample.
These are observed subset scores, not full leaderboard scores. Costs and
latency are unavailable in the extracts. See the
[selection and reproduction guide](benchmarks/public-agent-audits.md)
and per-family reports for intervals and pairwise support.

Where shown, intervals describe uncertainty under the specified task and repository resampling designs. τ² task-bootstrap results are conditional on its three observed domains; they do not generalize to unseen domains. This is a historical text leaderboard snapshot, not a result comparable directly with τ-bench 2.0. None of these intervals establishes performance on new benchmarks, newer model versions, or deployment workloads. The results support reporting cost and uncertainty; they do not validate a general-purpose model router.

## Reproduce

The [benchmark bundle](benchmarks/README.md) contains frozen per-run inputs, task mappings and weights, preparation scripts, generated result JSON, source information, SHA-256 checksums, and a command to regenerate and byte-verify every result. The τ² snapshot includes 15,190 trials from 43 public S3 trajectory files. Its 107 infrastructure-error trials are failures under the benchmark convention; a no-user-operation telecom variant is reported separately because it lacks runs on the other domains. Version 1.2.0 adds OSWorld score-only analysis and the reusable score summary API.
