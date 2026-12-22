# Additional public score audits

Four additional benchmark families are included. They extend coverage of tool
calling, web navigation, enterprise workflows and assistant search. The last
three share an annotation source and should not be treated as independent
replications of the same finding.

| Family | Matched tasks | Configurations | Label source |
|---|---:|---:|---|
| BFCL v4, simple Python | 400 | 3 | BFCL grader, one response per model |
| WebArena | 85 | 4 | AgentRewardBench expert trajectory annotations |
| WorkArena | 118 | 4 | AgentRewardBench expert trajectory annotations |
| AssistantBench | 33 | 4 | AgentRewardBench expert trajectory annotations |

These are retrospective score-only audits. No new model runs were performed.
No comparable per-task cost or latency is included in these extracts. They
cannot establish cost-optimal harness choices or validate an Orca launch
recommendation.

## Sources and selection

- [BFCL result archive](https://github.com/HuanzhiMao/BFCL-Result/tree/cadd76a8dc62984e7bf15ecaf358f070bae745cc/2025-12-16/score)
  and [official BFCL task list](https://github.com/ShishirPatil/gorilla/blob/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval/data/BFCL_v4_simple_python.json).
  The three native function-calling configurations use the simple Python
  category only. The archive lists failed cases after the aggregate header.
  Successful cases are the complement of those IDs in the pinned task list.
  Extraction checks that the reconstructed totals match each header.
- [AgentRewardBench annotations](https://huggingface.co/datasets/McGill-NLP/agent-reward-bench/blob/b6d17e646009d6cb63d5dd7be78807b680693f61/data/annotations.csv)
  provide expert trajectory-success labels for GenericAgent configurations.
  These are human judgments on a selected trajectory sample and can differ
  from official environment rewards. Repeated task/configuration annotations
  are collapsed when labels agree. Conflicting or unsure cells are excluded.
  Only tasks with an unambiguous label for every included configuration enter
  the paired comparison. The source does not establish independent reruns for
  duplicate annotations. Selection can bias the estimates.

The AgentRewardBench dataset card does not specify a license. Confirm redistribution
terms for the extracted annotations before publishing a release containing them.
The BFCL result archive declares Apache-2.0.

Exact source hashes and extraction logic are in
[public_agent_audit.py](public_agent_audit.py). Each family has its own `results/claim-audit.json`. BFCL has a frozen
`inputs/records.json`. The three annotation audits fetch their pinned source
at reproduction time and do not redistribute individual annotations.

## Reproduce

After installing ClaimEval, run from the repository root.

```sh
python benchmarks/public_agent_audit.py
python benchmarks/public_agent_audit.py --fetch
python benchmarks/reproduce.py --check
```

Both commands download and hash the pinned upstream sources. The second
explicitly checks the BFCL snapshot against its source. To regenerate results use
`python benchmarks/public_agent_audit.py --write`.

The audits use 2,000 paired task bootstrap draws with seed 7311. Pairwise
checks report strict score differences and bootstrap support at threshold
0.90. Equal observed scores are not ordered. Checks are exploratory and
unadjusted for multiple comparisons. Intervals describe task sampling
conditional on the observed records and do not measure run-to-run variability.
