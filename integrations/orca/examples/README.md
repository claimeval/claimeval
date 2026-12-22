# Qwen DeepSWE example

This CSV is a column and cohort subset of the public [Harness Leaderboard trial export](https://huggingface.co/buckets/harness-hub/harness-leaderboard/tree/results), release 0.1.19, SHA-256 `c63b5d2e2ecf0be40b512981e3a3448843b146291535c667c966b4bca6ff7ba6`. It retains the recorded model, high reasoning effort, DeepSWE benchmark, harness, task IDs, attempts, verdicts, model costs and total trial seconds for Codex, DeepSeek Harness, Goose and Pi. Values were copied from the export. The sample excludes unrelated cohorts and metadata columns. The source dataset is by the Harness Hub contributors and is distributed under the Apache License 2.0. Its license is reproduced here.

The current export also includes the recorded provider and repository group
from the pinned DeepSWE task metadata. This avoids treating related tasks as
independent and allows the advisor to inspect provider identity. The sample
still contains infrastructure exclusions, so default advice may abstain.

Rebuild from the pinned trial archive with

```sh
.venv/bin/python benchmarks/hub-native-harness-audit/export_orca_example.py \
  /path/to/trials.csv.gz /path/to/new-example.csv
```
