"""CLI: claimeval {demo,inspect,analyze,claims,seed-curve,coverage}"""

from __future__ import annotations

import argparse
import glob
import os
import json
import sys

import numpy as np

from claimeval.stats.bias import seed_count_curve
from claimeval.core.ingest import FieldMap, guess_map, inspect_path, load
from claimeval.analysis.report import analyze
from claimeval.core.schema import RolloutSet
from claimeval.sim.simulate import simulate


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _load(args) -> RolloutSet:
    src = getattr(args, "source", None)
    if src:
        from claimeval.core import adapters
        if src == "tau2":
            rs, skipped = adapters.tau2(sorted(glob.glob(os.path.join(args.path, "*.json")))
                                        if os.path.isdir(args.path) else [args.path])
        elif src == "swebench-cost":
            rs, skipped = adapters.swebench(args.path, with_cost=True)
        else:
            rs, skipped = {"swebench": adapters.swebench,
                           "terminal-bench": adapters.terminal_bench}[src](args.path)
        for k, v in skipped.items():
            print(f"[skipped] {k}: {v}", file=sys.stderr)
        return rs
    if args.map:
        fmap = FieldMap.from_dict(json.loads(open(args.map).read()))
    else:
        info = inspect_path(args.path)
        fmap = info["guess"]
        print(f"[guessed mapping] {fmap}\n", file=sys.stderr)
    rs, dropped = load(args.path, fmap)
    if dropped:
        print(f"[dropped records] {dropped}\n", file=sys.stderr)
    return rs


def _print_curve(rows: list[dict]) -> None:
    print(f"\n{'k':>3}{'Jaccard vs full':>18}{'Hausdorff':>12}"
          f"{'acc inflation':>16}{'cost inflation':>16}{'|front|':>9}")
    print("-" * 74)
    for r in rows:
        print(
            f"{r['k']:>3}{r['jaccard_vs_full']:>18.3f}{r['hausdorff_vs_full']:>12.4f}"
            f"{r['acc_inflation']:>+16.4f}{r['cost_inflation']:>+16.4f}"
            f"{r['frontier_size']:>9.1f}"
        )
    print("\nacc inflation = what a k-seed study claims for its own frontier winners,")
    print("minus what the full data says about those same configs.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="claimeval")
    ap.add_argument("--seed", type=int, default=0,
                    help="random seed for bootstrap, simulation, and resampling workflows")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="end-to-end run on simulated data")
    d.add_argument("--seeds", type=int, default=20)
    d.add_argument("--tasks", type=int, default=50)
    d.add_argument("--configs", type=int, default=9)
    d.add_argument("--boot", type=int, default=2000)

    i = sub.add_parser("inspect", help="discover the schema of a results dump")
    i.add_argument("path")

    a = sub.add_parser("analyze", help="audit frontier claims in a results dump")
    a.add_argument("path")
    a.add_argument("--map", help="JSON field mapping; omit to auto-guess")
    a.add_argument("--from", dest="source", choices=["swebench", "swebench-cost", "terminal-bench", "tau2"],
                   help="read a public leaderboard release directly (see claimeval.adapters)")

    a.add_argument("--boot", type=int, default=2000)
    a.add_argument("--threshold", type=float, default=0.90)

    c = sub.add_parser("claims", help="test published claims (top1, pairwise, margin, parity, "
                                      "cost_dominance, frontier) against a results dump")
    c.add_argument("path")
    c.add_argument("claims", help="JSON list of {kind, subject, comparators, margin, id}")
    c.add_argument("--map")
    c.add_argument("--from", dest="source", choices=["swebench", "swebench-cost", "terminal-bench", "tau2"],
                   help="read a public leaderboard release directly (see claimeval.adapters)")

    c.add_argument("--boot", type=int, default=4000)
    c.add_argument("--threshold", type=float, default=0.90)
    c.add_argument("--mode", default=None,
                   choices=["task", "cluster_t"],
                   help="resampling unit; default: clusters if the data has them, else tasks")

    cat = sub.add_parser("categories", help="compare configurations by task category")
    cat.add_argument("path")
    cat.add_argument("labels", help="JSON object mapping task IDs to category names")
    cat.add_argument("--map")
    cat.add_argument("--from", dest="source", choices=["swebench", "swebench-cost", "terminal-bench", "tau2"])
    cat.add_argument("--configs", help="comma-separated config names; default: all")
    cat.add_argument("--boot", type=int, default=2000)
    cat.add_argument("--threshold", type=float, default=0.90)
    cat.add_argument("--mode", choices=["task", "cluster", "cluster_t"], default=None)
    cat.add_argument("--cost-stat", choices=["mean", "median"], default="median")
    cat.add_argument("--output", help="write JSON report to this path instead of stdout")

    wl = sub.add_parser("workload", help="compare configurations for a weighted task mix")
    wl.add_argument("path")
    wl.add_argument("labels", help="JSON object mapping task IDs to category names")
    wl.add_argument("weights", help="JSON object mapping categories to workload shares")
    wl.add_argument("--metadata", help="optional JSON config-to-model/harness/tool metadata")
    wl.add_argument("--map")
    wl.add_argument("--from", dest="source", choices=["swebench", "swebench-cost", "terminal-bench", "tau2"])
    wl.add_argument("--configs", help="comma-separated config names; default: all")
    wl.add_argument("--boot", type=int, default=2000)
    wl.add_argument("--threshold", type=float, default=0.90)
    wl.add_argument("--margin", type=float, default=0.02,
                    help="score loss accepted by the non-inferiority support calculation")
    wl.add_argument("--min-score", type=float,
                    help="optional absolute accuracy target for bootstrap support")
    wl.add_argument("--mode", choices=["task", "cluster", "cluster_t"], default=None)
    wl.add_argument("--cost-stat", choices=["mean"], default="mean",
                    help="weighted workload costs use mean per-task cost")
    wl.add_argument("--output", help="write JSON report to this path instead of stdout")

    ev = sub.add_parser("export-evidence", help="export compact versioned benchmark evidence JSON")
    ev.add_argument("path")
    ev.add_argument("benchmark")
    ev.add_argument("suite_version")
    ev.add_argument("output")
    ev.add_argument("--labels", help="optional JSON mapping task IDs to category names")
    ev.add_argument("--metadata", help="optional JSON object mapping config names to model/harness/version metadata")
    ev.add_argument("--source-url")
    ev.add_argument("--map")
    ev.add_argument("--from", dest="source", choices=["swebench", "swebench-cost", "terminal-bench", "tau2"])
    ev.add_argument("--boot", type=int, default=2000)
    ev.add_argument("--mode", choices=["task", "cluster", "cluster_t"], default=None)
    ev.add_argument("--cost-stat", choices=["mean", "median"], default="median")

    rec = sub.add_parser("recommend", help="recommend a workload configuration from bootstrap evidence")
    rec.add_argument("path")
    rec.add_argument("labels")
    rec.add_argument("weights")
    rec.add_argument("--metadata", help="optional JSON config-to-model/harness/tool metadata")
    rec.add_argument("--available-models", help="comma-separated allowed model IDs")
    rec.add_argument("--available-harnesses", help="comma-separated allowed harness IDs")
    rec.add_argument("--required-tools", help="comma-separated tools that a route must provide")
    rec.add_argument("--map")
    rec.add_argument("--from", dest="source", choices=["swebench", "swebench-cost", "terminal-bench", "tau2"])
    rec.add_argument("--default", required=True)
    rec.add_argument("--objective", choices=["cheapest_within_margin", "lowest_cost_per_expected_success",
                                              "highest_score_under_cap"],
                     default="cheapest_within_margin")
    rec.add_argument("--margin", type=float, default=0.02)
    rec.add_argument("--min-score", type=float)
    rec.add_argument("--min-support", type=float, default=0.90)
    rec.add_argument("--min-coverage", type=float, default=1.0)
    rec.add_argument("--min-units", type=int, default=2)
    rec.add_argument("--cost-cap", type=float)
    rec.add_argument("--shared-budget", type=float, help="historical cost budget for a fixed batch")
    rec.add_argument("--batch-size", type=int, help="number of tasks covered by --shared-budget")
    rec.add_argument("--boot", type=int, default=2000)
    rec.add_argument("--threshold", type=float, default=0.90)

    tip = sub.add_parser("tipping-points", help="sweep one workload share to find recommendation crossovers")
    tip.add_argument("path")
    tip.add_argument("labels")
    tip.add_argument("fixed-weights")
    tip.add_argument("variable-category")
    tip.add_argument("config_a")
    tip.add_argument("config_b")
    tip.add_argument("--map")
    tip.add_argument("--from", dest="source", choices=["swebench", "swebench-cost", "terminal-bench", "tau2"])
    tip.add_argument("--points", type=int, default=101)
    tip.add_argument("--boot", type=int, default=2000)
    tip.add_argument("--threshold", type=float, default=0.90)

    sens = sub.add_parser("sensitivity", help="leave out clusters and categories to check a comparison")
    sens.add_argument("path")
    sens.add_argument("labels")
    sens.add_argument("config_a")
    sens.add_argument("config_b")
    sens.add_argument("--map")
    sens.add_argument("--from", dest="source", choices=["swebench", "swebench-cost", "terminal-bench", "tau2"])
    sens.add_argument("--boot", type=int, default=2000)
    sens.add_argument("--threshold", type=float, default=0.90)

    follow = sub.add_parser("followup", help="diagnose whether more tasks or repeat runs are more informative")
    follow.add_argument("path")
    follow.add_argument("--map")
    follow.add_argument("--from", dest="source", choices=["swebench", "swebench-cost", "terminal-bench", "tau2"])
    follow.add_argument("--configs", help="comma-separated config names; default: all")
    follow.add_argument("--meaningful-gap", type=float)
    follow.add_argument("--comparison", help="two config names separated by a comma for power simulation")
    follow.add_argument("--budget-paired-runs", type=int,
                        help="additional run pairs to allocate between new tasks and repeats")
    follow.add_argument("--simulations", type=int, default=10000)
    follow.add_argument("--boot", type=int, default=2000)

    val = sub.add_parser("validate-router", help="evaluate category routing on held-out tasks or clusters")
    val.add_argument("path")
    val.add_argument("labels")
    val.add_argument("weights")
    val.add_argument("--predicted-labels", help="optional JSON task-to-category predictions to measure classifier errors")
    val.add_argument("--task-texts", help="optional JSON task-to-description map; trains classifier within each split")
    val.add_argument("--metadata", help="optional JSON config-to-model/harness/tool metadata")
    val.add_argument("--available-models", help="comma-separated allowed model IDs")
    val.add_argument("--available-harnesses", help="comma-separated allowed harness IDs")
    val.add_argument("--required-tools", help="comma-separated tools that a route must provide")
    val.add_argument("--map")
    val.add_argument("--from", dest="source", choices=["swebench", "swebench-cost", "terminal-bench", "tau2"])
    val.add_argument("--default", required=True)
    val.add_argument("--margin", type=float, default=0.02)
    val.add_argument("--min-score", type=float)
    val.add_argument("--min-support", type=float, default=0.90)
    val.add_argument("--min-coverage", type=float, default=1.0)
    val.add_argument("--min-units", type=int, default=2)
    val.add_argument("--cost-cap", type=float)
    val.add_argument("--shared-budget", type=float)
    val.add_argument("--batch-size", type=int)
    val.add_argument("--splits", type=int, default=30)
    val.add_argument("--train-fraction", type=float, default=0.7)
    val.add_argument("--boot", type=int, default=1000)

    s = sub.add_parser("seed-curve", help="error of a k-seed frontier vs the full data")
    s.add_argument("path")
    s.add_argument("--map")
    s.add_argument("--ks", default="1,2,3,5,10")

    cv = sub.add_parser("coverage", help="validate the estimator against known truth")
    cv.add_argument("--reps", type=int, default=200)
    cv.add_argument("--configs", type=int, default=9)
    cv.add_argument("--tasks", type=int, default=50)
    cv.add_argument("--seeds", type=int, default=5)
    cv.add_argument("--boot", type=int, default=500)
    cv.add_argument("--level", type=float, default=0.95)
    cv.add_argument("--threshold", type=float, default=0.90)
    cv.add_argument("--mode", default="task", choices=["task", "both", "seed"],
                    help="bootstrap mode; 'both' double-counts within-cell noise")

    join = sub.add_parser("join-labels", help="join task metadata for an exact benchmark suite version")
    join.add_argument("metadata", help="JSON array of task metadata records")
    join.add_argument("benchmark")
    join.add_argument("suite_version")
    join.add_argument("output")
    join.add_argument("--task-field", default="task_id")
    join.add_argument("--category-field", default="category")

    receipt = sub.add_parser("receipt", help="render a category/workload JSON report as Markdown")
    receipt.add_argument("report")
    receipt.add_argument("benchmark")
    receipt.add_argument("suite_version")
    receipt.add_argument("output")
    receipt.add_argument("--source-url")
    receipt.add_argument("--reproduce-command")

    train = sub.add_parser("train-classifier", help="train a portable text-to-category model from JSON maps")
    train.add_argument("texts", help="JSON object mapping task IDs to task descriptions")
    train.add_argument("labels", help="JSON object mapping task IDs to categories")
    train.add_argument("output")

    predict = sub.add_parser("predict-categories", help="classify task descriptions using a saved model")
    predict.add_argument("model")
    predict.add_argument("texts", help="JSON object mapping task IDs to task descriptions")
    predict.add_argument("output")

    accepted = sub.add_parser("accepted-outcomes", help="evaluate acceptance rate and cost per accepted result")
    accepted.add_argument("path")
    accepted.add_argument("--map")
    accepted.add_argument("--from", dest="source", choices=["swebench", "swebench-cost", "terminal-bench", "tau2"])
    accepted.add_argument("--configs", help="comma-separated config names; default: all")
    accepted.add_argument("--boot", type=int, default=2000)

    fresh = sub.add_parser("check-evidence", help="check evidence schema, suite, model versions, and age")
    fresh.add_argument("evidence")
    fresh.add_argument("--benchmark")
    fresh.add_argument("--suite-version")
    fresh.add_argument("--configuration-metadata", help="expected config-to-metadata JSON")
    fresh.add_argument("--max-age-days", type=float)

    args = ap.parse_args(argv)
    rng = np.random.default_rng(args.seed)

    if args.cmd == "demo":
        rolls, truth = simulate(args.configs, args.tasks, args.seeds, rng)
        rs = RolloutSet(rolls)
        report, head = analyze(rs, n_boot=args.boot, rng=rng)
        print(report)
        print("\nGround truth accuracy (simulator):")
        for c, t in zip(truth["configs"], truth["accuracy"]):
            print(f"  {c:<26}{t:.3f}")
        _print_curve(seed_count_curve(rs, (1, 2, 3, 5, 10), n_repeats=30, rng=rng))
        return 0

    if args.cmd == "coverage":
        from claimeval.sim.coverage import coverage_study, format_coverage

        res = coverage_study(
            n_reps=args.reps, n_configs=args.configs, n_tasks=args.tasks,
            n_seeds=args.seeds, n_boot=args.boot, level=args.level,
            threshold=args.threshold, boot_mode=args.mode,
        )
        print(format_coverage(res))
        return 0

    if args.cmd == "inspect":
        info = inspect_path(args.path)
        print(f"{info['n_records']} records scanned\n")
        print(f"{'field':<46}{'count':>8}  samples")
        print("-" * 78)
        for k, n in info["keys"].most_common(60):
            ex = ", ".join(str(v)[:18] for v in info["samples"].get(k, []))
            print(f"{k[:46]:<46}{n:>8}  {ex[:24]}")
        print(f"\nguessed mapping: {info['guess']}")
        print("Verify this, then pass it with --map. Wrong success/cost fields")
        print("produce a confident, meaningless frontier.")
        return 0

    if args.cmd in {"join-labels", "receipt", "train-classifier", "predict-categories", "check-evidence"}:
        from claimeval.analysis.workload import (
            check_evidence_freshness, join_task_labels, markdown_receipt,
            predict_text_categories, train_text_classifier,
        )
        read_json = lambda path: json.loads(open(path, encoding="utf-8").read())
        if args.cmd == "check-evidence":
            result = check_evidence_freshness(
                read_json(args.evidence), benchmark=args.benchmark,
                suite_version=args.suite_version,
                expected_configuration_metadata=read_json(args.configuration_metadata)
                if args.configuration_metadata else None,
                max_age_days=args.max_age_days,
            )
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0 if result["fresh"] else 1
        elif args.cmd == "join-labels":
            rows = read_json(args.metadata)
            if isinstance(rows, dict):
                rows = rows.get("records", [])
            result = join_task_labels(rows, benchmark=args.benchmark, suite_version=args.suite_version,
                                      task_field=args.task_field, category_field=args.category_field)
        elif args.cmd == "receipt":
            result = markdown_receipt(read_json(args.report), benchmark=args.benchmark,
                                      suite_version=args.suite_version, source_url=args.source_url,
                                      reproduce_command=args.reproduce_command)
        elif args.cmd == "train-classifier":
            result = train_text_classifier(read_json(args.texts), read_json(args.labels))
        else:
            result = predict_text_categories(read_json(args.model), read_json(args.texts))
        with open(args.output, "w", encoding="utf-8") as output_file:
            output_file.write(result if isinstance(result, str) else
                              json.dumps(_json_safe(result), indent=2, sort_keys=True, allow_nan=False))
            output_file.write("\n")
        print(f"Wrote {args.cmd} output to {args.output}")
        return 0

    rs = _load(args)
    if args.cmd == "accepted-outcomes":
        from claimeval.analysis.workload import evaluate_accepted_outcomes
        configs = ([x.strip() for x in args.configs.split(",") if x.strip()]
                   if args.configs else None)
        result = evaluate_accepted_outcomes(rs, configs=configs, n_boot=args.boot, rng=rng)
        print(json.dumps(_json_safe(result), indent=2, sort_keys=True, allow_nan=False))
        return 0
    if args.cmd in {"categories", "workload", "recommend", "tipping-points", "export-evidence",
                    "sensitivity", "followup", "validate-router"}:
        from claimeval.analysis.workload import (
            RoutePolicy, compare_categories, compare_workload, evidence_document,
            export_evidence, recommend_configuration, sensitivity_analysis,
            suggest_followup_design, validate_category_policy, workload_tipping_points,
        )

        read_json = lambda path: json.loads(open(path, encoding="utf-8").read())
        configs = ([x.strip() for x in args.configs.split(",") if x.strip()]
                   if getattr(args, "configs", None) else None)
        if args.cmd == "categories":
            result = compare_categories(rs, read_json(args.labels), configs=configs,
                                        n_boot=args.boot, threshold=args.threshold,
                                        mode=args.mode, cost_stat=args.cost_stat, rng=rng)
            output = args.output
        elif args.cmd == "workload":
            result = compare_workload(rs, read_json(args.labels), read_json(args.weights),
                                      configs=configs, n_boot=args.boot, threshold=args.threshold,
                                      accuracy_margin=args.margin, minimum_score=args.min_score,
                                      configuration_metadata=read_json(args.metadata) if args.metadata else None,
                                      mode=args.mode,
                                      cost_stat=args.cost_stat, rng=rng)
            output = args.output
        elif args.cmd == "recommend":
            report = compare_workload(rs, read_json(args.labels), read_json(args.weights),
                                      n_boot=args.boot, threshold=args.threshold,
                                      accuracy_margin=args.margin, minimum_score=args.min_score,
                                      configuration_metadata=read_json(args.metadata) if args.metadata else None,
                                      rng=rng)
            csv_tuple = lambda value: tuple(x.strip() for x in value.split(",") if x.strip()) if value else None
            result = recommend_configuration(report, RoutePolicy(
                default=args.default, objective=args.objective,
                accuracy_margin=args.margin, minimum_support=args.min_support,
                cost_cap=args.cost_cap, minimum_coverage=args.min_coverage,
                shared_budget=args.shared_budget, batch_size=args.batch_size,
                minimum_units=args.min_units, minimum_score=args.min_score,
                available_models=csv_tuple(args.available_models),
                available_harnesses=csv_tuple(args.available_harnesses),
                required_tools=csv_tuple(args.required_tools) or (),
            ))
            output = None
        elif args.cmd == "tipping-points":
            result = workload_tipping_points(
                rs, read_json(args.labels), read_json(args.fixed_weights), args.variable_category,
                configs=(args.config_a, args.config_b), points=args.points, n_boot=args.boot,
                threshold=args.threshold, rng=rng,
            )
            output = None
        elif args.cmd == "sensitivity":
            result = sensitivity_analysis(rs, read_json(args.labels),
                                          (args.config_a, args.config_b),
                                          n_boot=args.boot, threshold=args.threshold, rng=rng)
            output = None
        elif args.cmd == "followup":
            comparison = (tuple(x.strip() for x in args.comparison.split(","))
                          if args.comparison else None)
            if comparison is not None and len(comparison) != 2:
                ap.error("--comparison must contain exactly two comma-separated config names")
            result = suggest_followup_design(rs, configs=configs,
                                             meaningful_gap=args.meaningful_gap,
                                             comparison=comparison,
                                             budget_paired_runs=args.budget_paired_runs,
                                             simulations=args.simulations,
                                             n_boot=args.boot, rng=rng)
            output = None
        elif args.cmd == "validate-router":
            policy = RoutePolicy(default=args.default, accuracy_margin=args.margin,
                                 minimum_support=args.min_support,
                                 minimum_coverage=args.min_coverage,
                                 minimum_units=args.min_units,
                                 cost_cap=args.cost_cap,
                                 shared_budget=args.shared_budget, batch_size=args.batch_size,
                                 minimum_score=args.min_score,
                                 available_models=tuple(x.strip() for x in args.available_models.split(",") if x.strip())
                                 if args.available_models else None,
                                 available_harnesses=tuple(x.strip() for x in args.available_harnesses.split(",") if x.strip())
                                 if args.available_harnesses else None,
                                 required_tools=tuple(x.strip() for x in args.required_tools.split(",") if x.strip())
                                 if args.required_tools else ())
            result = validate_category_policy(
                rs, read_json(args.labels), read_json(args.weights), policy,
                splits=args.splits, train_fraction=args.train_fraction,
                n_boot=args.boot,
                predicted_labels=read_json(args.predicted_labels) if args.predicted_labels else None,
                task_texts=read_json(args.task_texts) if args.task_texts else None,
                configuration_metadata=read_json(args.metadata) if args.metadata else None,
                rng=rng,
            )
            output = None
        else:
            labels = read_json(args.labels) if args.labels else None
            result = evidence_document(rs, benchmark=args.benchmark, suite_version=args.suite_version,
                                       labels=labels,
                                       configuration_metadata=read_json(args.metadata) if args.metadata else None,
                                       source_url=args.source_url, n_boot=args.boot,
                                       mode=args.mode, cost_stat=args.cost_stat, rng=rng)
            export_evidence(result, args.output)
            print(f"Wrote evidence to {args.output}")
            return 0
        rendered = json.dumps(_json_safe(result), indent=2, sort_keys=True, allow_nan=False)
        if output:
            with open(output, "w", encoding="utf-8") as f:
                f.write(rendered + "\n")
            print(f"Wrote report to {output}")
        else:
            print(rendered)
        return 0
    if args.cmd == "claims":
        from claimeval.analysis.claims import Claim, evaluate_claims

        spec = json.loads(open(args.claims).read())
        cl = [Claim(x["kind"], x["subject"], x.get("comparators", []), x.get("margin", 0.0),
                    x.get("id", ""), x.get("k", 1)) for x in spec]
        res = evaluate_claims(rs, cl, n_boot=args.boot, mode=args.mode, rng=rng, thr=args.threshold)
        print(f"{'id':<10}{'kind':<16}{'subject':<28}{'boot freq':>10}  verdict")
        for r in res:
            v = "supported" if r["supported"] else (
                "NOT supported" if r["holds_at_point_estimate"] else "contradicted by point estimate")
            print(f"{r['id'][:9]:<10}{r['kind']:<16}{r['subject'][:27]:<28}{r['bootstrap_support']:>10.3f}  {v}")
        print(f"\nsupported = bootstrap frequency >= {args.threshold}; resampling: {res[0]['mode'] if res else '-'}")
        return 0
    if args.cmd == "analyze":
        report, _ = analyze(rs, n_boot=args.boot, threshold=args.threshold, rng=rng)
        print(report)
    else:
        ks = tuple(int(x) for x in args.ks.split(","))
        print(rs.describe())
        _print_curve(seed_count_curve(rs, ks, n_repeats=30, rng=rng))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
