# Claim Eval: shipped analysis and future work

## Implementation status

Implemented in the 1.1.0 offline release: versioned task-label joins, category
comparisons, workload-weighted comparisons and tipping-point sweeps,
leave-one-cluster/category sensitivity checks, coverage-aware configuration
recommendations with per-task and batch budget filters, held-out policy
validation, a dependency-free text classifier evaluated inside held-out splits,
and versioned JSON plus Markdown evidence receipts. Follow-up design simulation
now covers task, repeat-run, and independent-cluster allocations with explicit
assumptions. Rollouts and generic ingestion support latency, acceptance, and
classification, verification, retry, and escalation cost fields; accepted
outcomes can be evaluated with cluster-aware uncertainty intervals. Evidence
freshness checks cover benchmark, suite, configuration metadata, and age.

Runtime budget enforcement, live dispatch, model gateways, and host-specific
adapters remain deferred to a separate plugin/execution integration. Reproduced
public benchmark analyses and their frozen inputs are documented in
[`BENCHMARK_RESULTS.md`](BENCHMARK_RESULTS.md) and
[`benchmarks/README.md`](benchmarks/README.md). They do not support a general
coding-agent router.
A dedicated test-writing benchmark still needs an agreed evaluation dataset;
the generic accepted-outcome evaluator can analyze it once available. The
offline feature set does not execute routes or guarantee deployment savings.

Claim Eval measures how strongly per-task benchmark results support claims about accuracy, ranking, and cost. The offline 1.1.0 release makes these results useful for comparing a caller-defined workload and testing candidate routing policies. Runtime execution remains a separate research and engineering step; current public results do not justify a general coding router.

## What exists today

- The [`Rollout` schema](claimeval/core/schema.py) stores `config`, `task`, `seed`, `success`, `cost`, and `group` fields. `group` identifies a cluster (such as a repository or domain); a configuration can represent a model under a fixed harness or a complete model-and-harness pairing.
- The [claim evaluator](claimeval/analysis/claims.py) checks claims on shared bootstrap draws. The [bootstrap engine](claimeval/stats/bootstrap.py) preserves paired task comparisons and supports resampling whole clusters where appropriate.
- The [benchmark adapters](claimeval/core/adapters.py) include SWE-bench, Terminal-Bench, and τ²-Bench. Category labels and workload weights are supplied as inputs; category and workload analysis perform the task slicing internally.

## 1. Compare configurations by task category — implemented

Add a CLI and Python API option that joins run records to task labels. Start with a generic mapping keyed by benchmark, suite version, and task ID. Keep category labels independent of statistical clusters. For example, bug fixing can be a category while repository remains the cluster used for resampling within the category.

Report the number of distinct tasks, coverage by configuration, per-configuration score, score gap, and bootstrap support for each requested claim. Include cost comparisons where comparable costs are available. Surface unmatched labels, sparse categories, and coverage differences so readers can judge how much evidence each result carries. Report results for the same task slice across all configurations being compared.

Use [Terminal-Bench 2.0 task metadata](https://huggingface.co/datasets/harborframework/terminal-bench-2.0/tree/main) as the first worked example. Join published category and difficulty labels to saved outcomes from the matching suite version. τ²-Bench domains and SWE-bench repositories can serve as follow-up examples. Labels such as bug fix versus refactor would require a separate mapping when the source does not supply them.

Offer a shareable Markdown receipt with the claim, observed score gap, task count, bootstrap support, benchmark version, resampling settings, and a command to reproduce it. Show category differences when the data supports them. The same format could later summarize model, prompt, or harness changes in a pull request.

### Show what drives the result

Recalculate the score gap and claim support after leaving out one repository or category at a time. Show which omissions move the gap most or change the winner, along with how many tasks were removed. Label these as sensitivity checks, since each omission changes the task mix. Keep the full-benchmark result alongside them.

### Suggest what to test next

For a close comparison, show whether the evidence points toward adding tasks, adding independent repositories, or repeating runs. Use the existing [seed-count curve](claimeval/stats/bias.py) and [variance decomposition](claimeval/stats/bootstrap.py) as starting points. Let users specify a meaningful score gap and compare plausible follow-up designs under a run budget. Use simulation to show how often each design would detect that gap under stated assumptions. When the existing results cannot distinguish the value of more tasks from more repeats, show the missing information rather than forcing a recommendation. Include the suggested follow-up in the receipt.

## 2. Compare configurations for an expected workload — implemented

Accept a user-supplied mix such as 70% bug fixes and 30% refactors. Apply the same weights to each configuration's per-category scores on every bootstrap draw, preserving paired comparisons and shared cluster draws where relevant. Show the weighted score gap, support for the preferred configuration, and whether plausible changes in the mix change the recommendation.

Define cost metrics explicitly. For example, expected cost per task is the weighted average of per-category mean costs when those costs are available and comparable. A weighted average of category medians does not generally give the median cost of the workload. Surface any category with positive weight but missing evidence. Treat the workload mix as an input assumption and show the weights in the output.

### Find workload tipping points

Let users vary one category share while keeping the mix of the other categories in fixed proportions. Show where the leading configuration changes and where the support for either option falls below the chosen threshold. For example, report the refactor share at which the estimated lead changes hands and show the nearby range where the evidence is too close to call. If no crossover appears in the range tested, report that range.

### Check benchmark coverage against the workload

For each category, show its expected workload share, how many comparable tasks and independent clusters the benchmark provides, and which configurations have usable scores and cost records. Report how much of the proposed workload lacks usable evidence. If refactors are 30% of the workload and have little or no coverage, flag that gap in the benchmark receipt and suggest testing more refactors. Make any recommendation conditional on the categories it covers and show their share of the workload.

## 3. Recommend a model or harness for a task — offline policy implemented

Build a recommendation API and CLI around a catalog of evaluated configurations. Start with an explicit task category. Later, infer categories from task descriptions and measure how classification errors affect routing decisions. Use a stated policy, such as choosing the cheapest eligible configuration whose estimated success is within a defined margin of the default. Return the recommendation, the default, the evidence behind the choice, and the fallback reason if the category is unknown or support is weak.

### Route within spending limits

- Accept a per-task cap and, for batch work, the remaining shared budget. Filter candidates by available harnesses, required tools, and eligible models before comparing success and cost. Allow users to choose between maximizing estimated success within budget and minimizing cost subject to an accuracy target.
- Show both expected cost and the spread in past costs when the sample supports it. Include classification, tool calls, retries, and escalation in the estimate when applicable. For a hard cap, only auto-execute through adapters that can enforce or conservatively bound the full spend. Reserve budget before dispatching concurrent jobs and account for actual spend afterward.
- If nothing qualifies, return a clear reason. Keep the default only when it meets the same constraints. If a category is ambiguous, let the user confirm or override it. Make escalation from a cheap first attempt contingent on a checkable failure and enough remaining budget.
- Return a decision record with the task category, chosen configuration, alternatives, data coverage, budget assumptions, and reason for routing or abstaining. Use the same record in the CLI, the MCP tool, and a shareable receipt.

Before enabling automatic handoff, select routes using training tasks and test them on held-out tasks. Keep related tasks together across the split where possible, such as holding out entire repositories. Compare against the user's fixed default and the best single configuration selected on training data. Measure success, total cost, latency when available, and how often the router falls back. Count classifier and retry costs when relevant. Proceed to execution when routing shows a practical improvement, such as higher success at comparable cost or comparable success at lower cost.

Test several spending limits and workload mixes. Compare task-aware routing with a simple cheapest-eligible policy to see when classification adds value. Replay saved outcomes only where the routing policy's eligible choices have comparable results. Use fresh runs to test live handoff, budget enforcement, or retries when the logs do not contain the required outcomes.

## 4. Publish benchmark evidence for a lightweight router — export implemented; runtime deferred

**Offline evaluation.** Run Claim Eval wherever benchmark data and evaluation code live. Export a compact, versioned evidence file containing configuration and task category IDs, benchmark and suite versions, score and uncertainty estimates, cost and latency summaries when available, task and cluster counts, and source links. Keep benchmark records distinct so the router can prefer evidence relevant to the incoming task. Pool estimates only when the task definitions and scoring make them comparable.

**Runtime routing.** Ship a small plugin that loads a bundled or cached evidence file and can fetch updated versions. It needs the task category or enough context to infer it, the available models and harnesses, and the user's budget and speed preferences. It uses those inputs to choose among eligible routes before dispatch. Installation requires only the plugin and the evidence file. Keep the benchmark datasets, repository, and bootstrap computation on the evaluation side.

Check that evidence matches the deployed model and harness versions, and flag missing or stale coverage. Refresh evidence as new benchmark results become available. Use live pricing or enforceable spend bounds when available for budget decisions, since historical benchmark costs describe past runs. Fall back to an eligible default or abstain when the evidence or budget cannot support a choice.

## 5. Expose recommendations and add execution adapters — deferred

Expose the runtime recommendation API as an [MCP tool](https://modelcontextprotocol.io/specification/2025-11-25/server/tools). A skill can describe when to call it. For automatic routing, a wrapper or supported host integration calls the same policy before launching the chosen harness and model. Changing a model in a live session depends on what the host supports.

Add a separate adapter for each supported execution target, starting with a documented programmatic interface such as [Codex](https://developers.openai.com/blog/codex-as-a-platform) or [Claude Code](https://code.claude.com/docs/en/headless). Define what context is handed off, which tools and permissions the run gets, and how outputs and failures are returned. Verify other targets, including Antigravity, individually before advertising execution support. Record actual outcomes against the model, harness, and version so later recommendations can use fresh evidence.

Roll out the plugin in stages. First show a recommendation in the current harness. Then run in shadow mode, recording what would have been routed while the default still executes. Finally, enable dispatch for supported targets and budgets after measuring results. Keep the routing policy shared across hosts so a new integration can reuse it.

## 6. Coding cost router and model gateway — research direction on hold

The public-data assessment did not establish a robust task-aware coding router.
Do not build the plugin or gateway on the current evidence. Reopen this work
only after an independent coding evaluation with held-out repositories,
repeated runs, a preregistered success floor, and deployment-relevant cost
measurement demonstrates a reproducible cost-quality improvement. The current
recommendation and data limits are summarized in
[`BENCHMARK_RESULTS.md`](BENCHMARK_RESULTS.md) and the
[reproduction guide](benchmarks/README.md).

**Possible first plugin use case, if the evidence gate is met.** Choose a model before launching a coding task in one supported harness. Test writing was an initial candidate, but needs a dedicated evaluation dataset. Use a cheaper model only when held-out results support it at the required quality level. Verify that generated tests pass against correct code and catch known bugs or deliberately introduced faults. Count verification, retry, and escalation costs.

**Measure the whole task.** Compare dollars per accepted result against always using the default. Count the cost of classification, verification, failed attempts, retries, and escalation where applicable. Report the acceptance rate and latency alongside cost so savings can be judged at a comparable quality level. Terminal-Bench can demonstrate the evidence pipeline. A dedicated test-writing evaluation is needed to substantiate savings for that workflow.

**Possible later gateway.** If a validated routing policy exists, a gateway could give compatible harnesses one endpoint for model requests, with usage tracking and the same evidence-based policy. Shared hard spending limits require a mechanism to reserve and reconcile concurrent spend. A gateway can choose a model only when the harness exposes the necessary context and supports a compatible endpoint.

Do not start plugin or gateway implementation until the validation gate above is satisfied.
