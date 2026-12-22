# ClaimEval Harness Advisor

Compare coding harnesses on matched benchmark trials with a fixed model and
reasoning effort. Open **Harness Advisor**, select a public leaderboard cohort,
and analyze its success, cost and latency. The Qwen and Astra examples work
offline. Local trial files are optional.

Recommendations depend on coverage, paired success bounds and configured
cost and latency limits. The advisor can launch supported harnesses in a
local Orca worktree after an explicit action. The corresponding agent CLI and
provider configuration must already be available. Orca grants terminal access through the terminal:send capability. Some recommendations have
no supported launch adapter or lack verified provider evidence.

Public leaderboard requests fetch the selected index and trial files from
Hugging Face and verify the published file hashes. Local results stay local.
The plugin does not route individual tasks or start agents automatically.

Examples retain their attribution and licenses in `examples/`. The plugin
is MIT licensed. Use `package-checksums.json` to verify transferred files.

Claude Code launches allow Read, Edit, Write, Glob and Grep only. Bash is disabled and the task is limited to 30 turns. Codex uses workspace-write sandboxing and on-request approvals. Other harnesses remain available for comparison.
