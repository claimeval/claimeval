"""Category-aware comparisons and evidence-based configuration selection.

These APIs operate on existing rollout records. Category labels and workload
weights are caller-supplied inputs; they are never inferred from benchmark IDs.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from claimeval.core.schema import Rollout, RolloutSet
from claimeval.stats.bootstrap import Mode, auto_mode, hierarchical_bootstrap, variance_decomposition


EVIDENCE_SCHEMA = "https://github.com/claimeval/claimeval/blob/main/schemas/evidence-v1.json"


def _subset(rs: RolloutSet, tasks: Sequence[str], configs: Sequence[str] | None = None) -> RolloutSet:
    """Build a rollout set for a task slice, preserving runs and cluster IDs."""
    chosen = set(tasks)
    selected_configs = set(rs.configs if configs is None else configs)
    unknown = selected_configs.difference(rs.configs)
    if unknown:
        raise KeyError(f"unknown configurations: {sorted(unknown)}")
    rows = []
    for ci, config in enumerate(rs.configs):
        if config not in selected_configs:
            continue
        for ti, task in enumerate(rs.tasks):
            if task not in chosen:
                continue
            count = int(rs.counts[ci, ti])
            if count == 0:
                continue
            group = rs.groups[int(rs.task_group[ti])]
            for si in range(count):
                rows.append(Rollout(
                    config=config, task=task, seed=str(si),
                    success=float(rs.success[ci, ti, si]),
                    cost=float(rs.cost[ci, ti, si]), group=group,
                    latency_seconds=float(rs.latency_seconds[ci, ti, si]),
                    classification_cost=float(rs.component_costs[ci, ti, si, 0]),
                    verification_cost=float(rs.component_costs[ci, ti, si, 1]),
                    retry_cost=float(rs.component_costs[ci, ti, si, 2]),
                    escalation_cost=float(rs.component_costs[ci, ti, si, 3]),
                    accepted=(None if not np.isfinite(rs.accepted[ci, ti, si]) else
                              bool(rs.accepted[ci, ti, si])),
                ))
    # RolloutSet infers task and configuration coverage from observed rows.
    # Add placeholders for missing cells, then restore them to the schema's
    # missing-cell representation (zero count, failure score).
    placeholders: set[tuple[str, str]] = set()
    present_cells = {(row.config, row.task) for row in rows}
    for config in selected_configs:
        for task in tasks:
            if task not in rs.tasks or (config, task) in present_cells:
                continue
            group = rs.groups[int(rs.task_group[rs.tasks.index(task)])]
            rows.append(Rollout(config, task, "__claimeval_missing__", 0.0,
                                float("nan"), group))
            placeholders.add((config, task))
    if not rows:
        raise ValueError("task slice contains no observed rollouts")
    part = RolloutSet(rows)
    for config, task in placeholders:
        ci = part.configs.index(config)
        ti = part.tasks.index(task)
        part.counts[ci, ti] = 0
        part.success[ci, ti, :] = np.nan
        part.success[ci, ti, 0] = 0.0
        part.cost[ci, ti, :] = np.nan
    return part


def _serial_number(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.ndarray):
        return [_serial_number(v) for v in value.tolist()]
    if isinstance(value, dict):
        return {str(k): _serial_number(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serial_number(v) for v in value]
    return value


def _labels_by_category(labels: Mapping[str, str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for task, category in labels.items():
        if not isinstance(task, str) or not task:
            raise ValueError("task IDs in labels must be non-empty strings")
        if not isinstance(category, str) or not category.strip():
            raise ValueError(f"category for task {task!r} must be a non-empty string")
        out.setdefault(category.strip(), []).append(task)
    return out


def compare_categories(
    rs: RolloutSet,
    labels: Mapping[str, str],
    *,
    configs: Sequence[str] | None = None,
    pairs: Sequence[tuple[str, str]] | None = None,
    n_boot: int = 2000,
    threshold: float = 0.9,
    mode: Mode | None = None,
    cost_stat: str = "median",
    rng: np.random.Generator | None = None,
) -> dict:
    """Compare configurations within categories on each category's common task slice.

    Unlabelled benchmark tasks are omitted; labels for unknown task IDs are
    reported. Missing config/task outcomes remain failures through RolloutSet.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    selected = sorted(rs.configs if configs is None else configs)
    if len(selected) < 2 or len(set(selected)) != len(selected):
        raise ValueError("select at least two unique configurations")
    by_category = _labels_by_category(labels)
    unknown_labels = sorted(set(labels).difference(rs.tasks))
    rng = rng or np.random.default_rng(0)
    comparisons = []
    for category, requested_tasks in sorted(by_category.items()):
        tasks = sorted(set(requested_tasks).intersection(rs.tasks))
        if not tasks:
            continue
        part = _subset(rs, tasks, selected)
        part.cost = part.total_cost()
        if int(part.counts.sum()) == 0:
            comparisons.append({"category": category, "tasks": part.n_tasks,
                                "clusters": part.n_groups, "available": False,
                                "reason": "no selected configuration has observed rollouts"})
            continue
        acc, cost = part.point_estimates(cost_stat)
        category_mode = mode or (
            "cluster_t" if rs.is_clustered and part.n_groups >= 2 else auto_mode(part)
        )
        boot = hierarchical_bootstrap(part, n_boot, category_mode, rng, cost_stat)
        coverage = {name: float(part.coverage()[i]) for i, name in enumerate(part.configs)}
        rows = []
        for i, name in enumerate(part.configs):
            rows.append({
                "config": name,
                "score": float(acc[i]),
                "score_interval": [float(x) for x in np.quantile(boot.acc[:, i], [0.025, 0.975])],
                "cost": float(cost[i]) if part.has_complete_cost([name]) else None,
                "cost_interval": ([float(x) for x in np.quantile(boot.cost[:, i], [0.025, 0.975])]
                                  if part.has_complete_cost([name]) and np.isfinite(boot.cost[:, i]).all()
                                  else None),
                "task_coverage": coverage[name],
                "tasks_observed": int(np.count_nonzero(part.counts[i])),
            })
        wanted_pairs = list(pairs) if pairs is not None else [
            (selected[i], selected[j]) for i in range(len(selected)) for j in range(i + 1, len(selected))
        ]
        pair_rows = []
        index = {name: i for i, name in enumerate(part.configs)}
        for left, right in wanted_pairs:
            if left not in index or right not in index:
                raise KeyError(f"comparison pair contains an unknown selected config: {(left, right)}")
            a, b = index[left], index[right]
            gap = boot.acc[:, a] - boot.acc[:, b]
            row = {
                "left": left, "right": right,
                "score_gap": float(acc[a] - acc[b]),
                "gap_interval": [float(x) for x in np.quantile(gap, [0.025, 0.975])],
                "left_support": float(np.mean(gap > 0)),
                "right_support": float(np.mean(gap < 0)),
                "threshold": threshold,
                "left_supported": bool(np.mean(gap > 0) >= threshold),
                "right_supported": bool(np.mean(gap < 0) >= threshold),
            }
            if part.has_complete_cost([left, right]):
                cost_gap = boot.cost[:, a] - boot.cost[:, b]
                row["cost_gap"] = float(cost[a] - cost[b])
                row["left_cheaper_support"] = float(np.mean(cost_gap < 0))
            else:
                row["cost_gap"] = None
                row["left_cheaper_support"] = None
            pair_rows.append(row)
        comparisons.append({
            "category": category,
            "available": True,
            "tasks": part.n_tasks,
            "clusters": part.n_groups,
            "resampling": boot.mode,
            "configurations": rows,
            "comparisons": pair_rows,
            "cost_comparable": part.has_complete_cost(selected),
        })
    return {
        "schema_version": 1,
        "kind": "category_comparison",
        "threshold": threshold,
        "requested_labels": len(labels),
        "unmatched_label_tasks": unknown_labels,
        "unlabelled_tasks": sorted(set(rs.tasks).difference(labels)),
        "categories": comparisons,
    }


def compare_workload(
    rs: RolloutSet,
    labels: Mapping[str, str],
    weights: Mapping[str, float],
    *,
    configs: Sequence[str] | None = None,
    n_boot: int = 2000,
    threshold: float = 0.9,
    accuracy_margin: float = 0.02,
    configuration_metadata: Mapping[str, Mapping] | None = None,
    minimum_score: float | None = None,
    mode: Mode | None = None,
    cost_stat: str = "mean",
    rng: np.random.Generator | None = None,
) -> dict:
    """Compare configurations for a supplied category mix.

    Each category is bootstrapped within its own task stratum; draw index b is
    combined across categories with the same fixed workload weights. The report
    explicitly treats weights as assumptions and marks positive-weight
    categories that lack comparable evidence.
    """
    if not weights:
        raise ValueError("workload weights are required")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0, 1]")
    if accuracy_margin < 0 or not np.isfinite(accuracy_margin):
        raise ValueError("accuracy_margin must be finite and nonnegative")
    if minimum_score is not None and (not np.isfinite(minimum_score) or not 0 <= minimum_score <= 1):
        raise ValueError("minimum_score must be between 0 and 1")
    if cost_stat != "mean":
        raise ValueError("weighted workload cost uses mean per-task cost; a weighted median is not a workload median")
    if any(not np.isfinite(v) or v < 0 for v in weights.values()):
        raise ValueError("workload weights must be finite and nonnegative")
    total = float(sum(weights.values()))
    if total <= 0:
        raise ValueError("workload weights must sum to a positive value")
    normalized = {str(k): float(v) / total for k, v in weights.items()}
    selected = sorted(rs.configs if configs is None else configs)
    if len(selected) < 2 or len(set(selected)) != len(selected):
        raise ValueError("select at least two unique configurations")
    by_category = _labels_by_category(labels)
    unknown_labels = sorted(set(labels).difference(rs.tasks))
    rng = rng or np.random.default_rng(0)
    positive_categories = [k for k, value in normalized.items() if value > 0]
    category_group_sets = {
        category: {
            rs.groups[int(rs.task_group[rs.tasks.index(task)])]
            for task in by_category.get(category, []) if task in rs.tasks
        }
        for category in positive_categories
    }
    group_values = list(category_group_sets.values())
    any_shared_groups = any(
        group_values[i].intersection(group_values[j])
        for i in range(len(group_values)) for j in range(i + 1, len(group_values))
    )
    same_group_sets = bool(group_values) and all(g == group_values[0] for g in group_values[1:])
    partial_group_overlap = any_shared_groups and not same_group_sets
    group_draw_strategy = ("shared" if same_group_sets else
                           "independent_disjoint" if not any_shared_groups else
                           "unsupported_partial_overlap")
    shared_group_seed = int(rng.integers(0, 2**32 - 1)) if same_group_sets else None
    category_boot: dict[str, object] = {}
    category_points: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    cost_available = True
    missing_categories = []
    unobserved_categories = []
    category_rows = []
    for category, weight in normalized.items():
        tasks = sorted(set(by_category.get(category, [])).intersection(rs.tasks))
        if weight > 0 and not tasks:
            missing_categories.append(category)
            continue
        if not tasks:
            continue
        part = _subset(rs, tasks, selected)
        part.cost = part.total_cost()
        if int(part.counts.sum()) == 0:
            if weight > 0:
                unobserved_categories.append(category)
            category_rows.append({
                "category": category, "weight": weight, "tasks": part.n_tasks,
                "clusters": part.n_groups, "clustered": part.is_clustered,
                "coverage": {name: 0.0 for name in selected},
                "cost_comparable": False, "available": False,
            })
            continue
        category_mode = mode or (
            "cluster_t" if rs.is_clustered and part.n_groups >= 2 else auto_mode(part)
        )
        category_rng = (np.random.default_rng(shared_group_seed)
                        if same_group_sets and weight > 0 else rng)
        category_boot[category] = hierarchical_bootstrap(
            part, n_boot, category_mode, category_rng, cost_stat
        )
        category_points[category] = part.point_estimates(cost_stat)
        if weight > 0 and not part.has_complete_cost(selected):
            cost_available = False
        category_rows.append({
            "category": category, "weight": weight, "tasks": part.n_tasks,
            "clusters": part.n_groups, "clustered": part.is_clustered,
            "resampling": category_boot[category].mode,
            "coverage": {
                name: float(part.coverage()[i]) for i, name in enumerate(part.configs)
            }, "cost_comparable": part.has_complete_cost(selected),
        })
    if missing_categories or unobserved_categories:
        # Do not silently renormalize around missing evidence. Returning the
        # gap makes the result unsuitable for automatic selection.
        return {
            "schema_version": 1, "kind": "workload_comparison",
            "weights": normalized, "missing_categories": missing_categories,
            "unobserved_categories": unobserved_categories,
            "cluster_draw_strategy": group_draw_strategy,
            "unmatched_label_tasks": unknown_labels,
            "unlabelled_tasks": sorted(set(rs.tasks).difference(labels)),
            "categories": category_rows, "recommendation_eligible": False,
            "reason": ("positive workload category lacks observed task outcomes"
                       if unobserved_categories else "positive workload weight has no labelled benchmark tasks"),
        }
    acc = np.zeros((n_boot, len(selected)))
    cost = np.zeros_like(acc)
    point_acc = np.zeros(len(selected))
    point_cost = np.zeros(len(selected))
    for category, weight in normalized.items():
        boot = category_boot.get(category)
        if boot is None or weight == 0:
            continue
        acc += weight * boot.acc
        point_acc += weight * category_points[category][0]
        if np.isfinite(boot.cost).all():
            cost += weight * boot.cost
            point_cost += weight * category_points[category][1]
        else:
            cost_available = False
    index = {name: i for i, name in enumerate(selected)}
    pairwise = []
    for i, left in enumerate(selected):
        for right in selected[i + 1:]:
            delta = acc[:, index[left]] - acc[:, index[right]]
            left_support = float(np.mean(delta > 0))
            row = {
                "left": left, "right": right,
                "score_gap": float(point_acc[index[left]] - point_acc[index[right]]),
                "gap_interval": [float(x) for x in np.quantile(delta, [0.025, 0.975])],
                "left_support": left_support,
                "right_support": float(np.mean(delta < 0)),
                "left_within_margin_support": float(np.mean(delta >= -accuracy_margin)),
                "right_within_margin_support": float(np.mean(delta <= accuracy_margin)),
                "accuracy_margin": accuracy_margin,
                "threshold": threshold,
            }
            if cost_available:
                cdelta = cost[:, index[left]] - cost[:, index[right]]
                row["cost_gap"] = float(point_cost[index[left]] - point_cost[index[right]])
                row["left_cheaper_support"] = float(np.mean(cdelta < 0))
            else:
                row["cost_gap"] = None
                row["left_cheaper_support"] = None
            pairwise.append(row)
    return {
        "schema_version": 1, "kind": "workload_comparison",
        "weights": normalized, "categories": category_rows,
        "unmatched_label_tasks": unknown_labels,
        "unlabelled_tasks": sorted(set(rs.tasks).difference(labels)),
        "configurations": {
            name: {
                "score": float(point_acc[index[name]]),
                "score_interval": [float(x) for x in np.quantile(acc[:, index[name]], [0.025, 0.975])],
                "minimum_score_support": (float(np.mean(acc[:, index[name]] >= minimum_score))
                                          if minimum_score is not None else None),
                "cost": float(point_cost[index[name]]) if cost_available else None,
                "cost_per_expected_success": (
                    float(point_cost[index[name]] / point_acc[index[name]])
                    if cost_available and point_acc[index[name]] > 0 else None
                ),
                "cost_per_expected_success_interval": _cost_success_interval(
                    cost[:, index[name]], acc[:, index[name]], cost_available
                ),
                "cost_interval": ([float(x) for x in np.quantile(cost[:, index[name]], [0.025, 0.975])]
                                  if cost_available else None),
                "coverage": float(sum(row["weight"] * row["coverage"].get(name, 0.0)
                                      for row in category_rows)),
                "metadata": dict((configuration_metadata or {}).get(name, {})),
            } for name in selected
        },
        "comparisons": pairwise,
        "cost_stat": cost_stat,
        "cost_comparable": cost_available,
        "threshold": threshold,
        "accuracy_margin": accuracy_margin,
        "minimum_score": minimum_score,
        "recommendation_eligible": not partial_group_overlap,
        "comparisons_valid": not partial_group_overlap,
        "cluster_draw_strategy": group_draw_strategy,
        "reason": ("positive-weight categories share only some clusters; joint cluster dependence is not preserved"
                   if partial_group_overlap else None),
        "resampling": sorted({category_boot[c].mode for c in category_boot}),
    }


def _cost_success_interval(cost_draws: np.ndarray, score_draws: np.ndarray,
                           available: bool) -> list[float] | None:
    if not available or np.any(score_draws <= 0):
        return None
    ratios = cost_draws / score_draws
    if not np.isfinite(ratios).all():
        return None
    return [float(x) for x in np.quantile(ratios, [0.025, 0.975])]


@dataclass(frozen=True)
class RoutePolicy:
    """Eligibility policy for selecting a configuration from a workload report."""

    default: str
    objective: str = "cheapest_within_margin"
    accuracy_margin: float = 0.02
    minimum_support: float = 0.9
    cost_cap: float | None = None
    shared_budget: float | None = None
    batch_size: int | None = None
    minimum_coverage: float = 1.0
    minimum_units: int = 2
    minimum_score: float | None = None
    available_models: tuple[str, ...] | None = None
    available_harnesses: tuple[str, ...] | None = None
    required_tools: tuple[str, ...] = ()

    def __post_init__(self):
        if self.objective not in {"cheapest_within_margin", "lowest_cost_per_expected_success",
                                  "highest_score_under_cap"}:
            raise ValueError("unknown objective")
        if self.accuracy_margin < 0 or not np.isfinite(self.accuracy_margin):
            raise ValueError("accuracy_margin must be finite and nonnegative")
        if not 0 <= self.minimum_support <= 1:
            raise ValueError("minimum_support must be in [0, 1]")
        if not 0 <= self.minimum_coverage <= 1:
            raise ValueError("minimum_coverage must be in [0, 1]")
        if self.minimum_units < 2:
            raise ValueError("minimum_units must be at least 2")
        if self.minimum_score is not None and (not np.isfinite(self.minimum_score)
                                               or not 0 <= self.minimum_score <= 1):
            raise ValueError("minimum_score must be between 0 and 1")
        if self.cost_cap is not None and (not np.isfinite(self.cost_cap) or self.cost_cap < 0):
            raise ValueError("cost_cap must be finite and nonnegative")
        if self.shared_budget is not None and (not np.isfinite(self.shared_budget) or self.shared_budget < 0):
            raise ValueError("shared_budget must be finite and nonnegative")
        if self.batch_size is not None and self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.shared_budget is not None and self.batch_size is None:
            raise ValueError("batch_size is required when shared_budget is set")


def recommend_configuration(report: dict, policy: RoutePolicy) -> dict:
    """Choose among evaluated configurations, or abstain with an explicit reason."""
    if report.get("kind") != "workload_comparison":
        raise ValueError("recommendation requires a workload_comparison report")
    if not report.get("recommendation_eligible"):
        return {"status": "abstain", "reason": report.get("reason", "evidence is incomplete"),
                "default": policy.default, "recommendation": None}
    for category in report.get("categories", []):
        if category["weight"] <= 0:
            continue
        units = (category["clusters"] if category.get("clustered") or
                 str(category.get("resampling", "")).startswith("cluster") else category["tasks"])
        if units < policy.minimum_units:
            return {"status": "abstain", "reason": "a positive-weight category has too few independent units",
                    "category": category["category"], "observed_units": units,
                    "minimum_units": policy.minimum_units,
                    "default": policy.default, "recommendation": None,
                    "policy": asdict(policy)}
    configs = report["configurations"]
    if policy.default not in configs:
        raise KeyError(f"default configuration {policy.default!r} is absent from the report")
    if configs[policy.default].get("coverage", 0.0) < policy.minimum_coverage:
        return {"status": "abstain", "reason": "default configuration does not meet the minimum evidence coverage",
                "default": policy.default, "recommendation": None,
                "default_coverage": configs[policy.default].get("coverage", 0.0),
                "minimum_coverage": policy.minimum_coverage, "policy": asdict(policy)}
    def matches_runtime_constraints(name: str) -> bool:
        metadata = configs[name].get("metadata", {})
        if policy.available_models is not None and metadata.get("model") not in policy.available_models:
            return False
        if policy.available_harnesses is not None and metadata.get("harness") not in policy.available_harnesses:
            return False
        tools = set(metadata.get("tools", []))
        return set(policy.required_tools).issubset(tools)

    if not matches_runtime_constraints(policy.default):
        return {"status": "abstain", "reason": "the default configuration is unavailable under the supplied runtime constraints",
                "default": policy.default, "recommendation": None, "policy": asdict(policy)}
    pair_by = {}
    for p in report["comparisons"]:
        pair_by[(p["left"], p["right"])] = p
        pair_by[(p["right"], p["left"])] = {
            **p, "left": p["right"], "right": p["left"],
            "score_gap": -p["score_gap"],
            "left_support": p["right_support"], "right_support": p["left_support"],
            "left_within_margin_support": p["right_within_margin_support"],
            "right_within_margin_support": p["left_within_margin_support"],
            "cost_gap": -p["cost_gap"] if p["cost_gap"] is not None else None,
            "left_cheaper_support": (1 - p["left_cheaper_support"]
                                      if p["left_cheaper_support"] is not None else None),
        }
    default_score = configs[policy.default]["score"]
    candidates = []
    for name, data in configs.items():
        if not matches_runtime_constraints(name):
            continue
        if data.get("coverage", 0.0) < policy.minimum_coverage:
            continue
        if policy.minimum_score is not None and (
                data["score"] < policy.minimum_score or
                data.get("minimum_score_support") is None or
                data["minimum_score_support"] < policy.minimum_support):
            continue
        if policy.cost_cap is not None and (data["cost"] is None or data["cost"] > policy.cost_cap):
            continue
        if policy.shared_budget is not None and (
                data["cost"] is None or data["cost"] * policy.batch_size > policy.shared_budget):
            continue
        comparison = pair_by.get((name, policy.default)) if name != policy.default else None
        if policy.objective in {"cheapest_within_margin", "lowest_cost_per_expected_success"}:
            cost_metric = (data["cost"] if policy.objective == "cheapest_within_margin"
                           else data.get("cost_per_expected_success"))
            if cost_metric is None:
                continue
            if name != policy.default and (comparison is None or
                    comparison["score_gap"] < -policy.accuracy_margin or
                    comparison["left_within_margin_support"] < policy.minimum_support):
                continue
            candidates.append((cost_metric, -data["score"], name))
        else:
            if name != policy.default and (comparison is None or
                    comparison["score_gap"] <= 0 or
                    comparison["left_support"] < policy.minimum_support):
                continue
            candidates.append((-data["score"], data["cost"] if data["cost"] is not None else float("inf"), name))
    if not candidates:
        return {"status": "abstain", "reason": "no configuration meets the selected evidence and budget policy",
                "default": policy.default, "recommendation": None,
                "default_score": default_score, "policy": asdict(policy)}
    chosen = min(candidates)[-1]
    return {
        "status": "recommendation", "recommendation": chosen,
        "default": policy.default,
        "reason": ("lowest expected task cost among configurations supported within the accuracy margin"
                   if policy.objective == "cheapest_within_margin" else
                   "lowest expected cost per successful outcome among configurations supported within the accuracy margin"
                   if policy.objective == "lowest_cost_per_expected_success" else
                   "highest estimated score among eligible configurations"),
        "evidence": configs[chosen], "policy": asdict(policy),
        "alternatives": [
            {"configuration": name, "score": data.get("score"), "expected_cost": data.get("cost"),
             "cost_per_expected_success": data.get("cost_per_expected_success"),
             "coverage": data.get("coverage"),
             "eligible_under_budget": (
                 (policy.cost_cap is None or (data.get("cost") is not None and data["cost"] <= policy.cost_cap)) and
                 (policy.shared_budget is None or (data.get("cost") is not None and
                                                   data["cost"] * policy.batch_size <= policy.shared_budget))
             )}
            for name, data in configs.items()
        ],
        "weights": report["weights"],
        "budget_interpretation": "per-task and batch caps filter historical expected costs; they cannot enforce runtime spend",
    }


def workload_tipping_points(
    rs: RolloutSet, labels: Mapping[str, str], fixed_weights: Mapping[str, float],
    variable_category: str, *, configs: tuple[str, str], points: int = 101,
    n_boot: int = 2000, threshold: float = 0.9,
    rng: np.random.Generator | None = None,
) -> dict:
    """Sweep one category's workload share and report lead/support crossovers."""
    if not 2 <= points <= 10001:
        raise ValueError("points must be between 2 and 10001")
    fixed = dict(fixed_weights)
    fixed.pop(variable_category, None)
    if any(v < 0 or not np.isfinite(v) for v in fixed.values()) or sum(fixed.values()) <= 0:
        raise ValueError("fixed category weights must be nonnegative and sum to a positive value")
    norm = {k: v / sum(fixed.values()) for k, v in fixed.items()}
    rng = rng or np.random.default_rng(0)
    sweep = []
    for share in np.linspace(0, 1, points):
        weights = {k: (1.0 - share) * v for k, v in norm.items()}
        weights[variable_category] = float(share)
        result = compare_workload(rs, labels, weights, configs=configs, n_boot=n_boot,
                                  threshold=threshold, rng=rng)
        pair = next((p for p in result.get("comparisons", [])
                     if {p["left"], p["right"]} == set(configs)), None)
        if pair is None:
            sweep.append({"share": float(share), "status": "incomplete"})
        else:
            left_is_first = pair["left"] == configs[0]
            sweep.append({
                "share": float(share), "score_gap": pair["score_gap"] if left_is_first else -pair["score_gap"],
                "first_support": pair["left_support"] if left_is_first else pair["right_support"],
            })
    crossovers = []
    for a, b in zip(sweep, sweep[1:]):
        if "score_gap" in a and "score_gap" in b and a["score_gap"] * b["score_gap"] < 0:
            crossovers.append([a["share"], b["share"]])
    unsupported = [x["share"] for x in sweep if x.get("first_support", 1.0) < threshold]
    return {"variable_category": variable_category, "configs": list(configs),
            "threshold": threshold, "sweep": sweep, "lead_crossovers": crossovers,
            "first_config_unsupported_share_range": ([min(unsupported), max(unsupported)]
                                                      if unsupported else None)}


def sensitivity_analysis(
    rs: RolloutSet, labels: Mapping[str, str], configs: tuple[str, str], *,
    n_boot: int = 2000, threshold: float = 0.9,
    rng: np.random.Generator | None = None,
) -> dict:
    """Leave out one cluster or category at a time and measure pairwise changes.

    Omission changes the task mix, so these are sensitivity checks rather than
    alternative estimates of the same benchmark population.
    """
    left, right = configs
    if left == right or left not in rs.configs or right not in rs.configs:
        raise ValueError("configs must be two distinct names present in the rollout set")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0, 1]")
    rng = rng or np.random.default_rng(0)
    labelled = sorted(set(labels).intersection(rs.tasks))
    if len(labelled) < 2:
        raise ValueError("at least two labelled tasks are required")

    def summarize(tasks: Sequence[str]) -> dict:
        part = _subset(rs, tasks, configs)
        idx = {name: i for i, name in enumerate(part.configs)}
        boot = hierarchical_bootstrap(part, n_boot, auto_mode(part), rng)
        gap = boot.acc[:, idx[left]] - boot.acc[:, idx[right]]
        return {"tasks": part.n_tasks, "clusters": part.n_groups,
                "score_gap": float(gap.mean()),
                "gap_interval": [float(v) for v in np.quantile(gap, [0.025, 0.975])],
                "left_support": float(np.mean(gap > 0)),
                "right_support": float(np.mean(gap < 0)),
                "left_supported": bool(np.mean(gap > 0) >= threshold)}

    baseline = summarize(labelled)
    group_for_task = {t: rs.groups[int(rs.task_group[rs.tasks.index(t)])] for t in labelled}
    omitted_groups = []
    for group in sorted(set(group_for_task.values())):
        remaining = [t for t in labelled if group_for_task[t] != group]
        if remaining:
            row = summarize(remaining)
            omitted_groups.append({"omitted_cluster": group, "tasks_removed": len(labelled) - len(remaining),
                                  "gap_change": row["score_gap"] - baseline["score_gap"], **row})
    omitted_categories = []
    for category in sorted(set(labels[t] for t in labelled)):
        remaining = [t for t in labelled if labels[t] != category]
        if remaining:
            row = summarize(remaining)
            omitted_categories.append({"omitted_category": category,
                                       "tasks_removed": len(labelled) - len(remaining),
                                       "gap_change": row["score_gap"] - baseline["score_gap"], **row})
    return {
        "kind": "leave_one_out_sensitivity", "configs": [left, right],
        "threshold": threshold, "baseline": baseline,
        "leave_one_cluster_out": omitted_groups,
        "leave_one_category_out": omitted_categories,
        "interpretation": "Each omission changes the task mix; compare these checks with the full result.",
    }


def suggest_followup_design(
    rs: RolloutSet, *, configs: Sequence[str] | None = None,
    meaningful_gap: float | None = None,
    comparison: tuple[str, str] | None = None,
    budget_paired_runs: int | None = None,
    simulations: int = 10000,
    n_boot: int = 2000,
    rng: np.random.Generator | None = None,
) -> dict:
    """Use the existing variance decomposition to guide task-vs-repeat collection.

    This is an evidence diagnostic, not a power guarantee. Predicting power for
    new tasks or clusters needs an explicit sampling model and is intentionally
    reported as unavailable here.
    """
    if meaningful_gap is not None and (not np.isfinite(meaningful_gap) or meaningful_gap <= 0):
        raise ValueError("meaningful_gap must be a positive finite score difference")
    if budget_paired_runs is not None and budget_paired_runs <= 0:
        raise ValueError("budget_paired_runs must be positive")
    if simulations <= 0:
        raise ValueError("simulations must be positive")
    selected = sorted(rs.configs if configs is None else configs)
    part = _subset(rs, rs.tasks, selected)
    if part.is_clustered:
        if comparison and meaningful_gap is not None and budget_paired_runs is not None:
            if budget_paired_runs > 30:
                raise ValueError("clustered follow-up simulation budget is capped at 30 paired-run units")
            left, right = comparison
            if left == right or left not in part.configs or right not in part.configs:
                raise ValueError("comparison must name two distinct configurations in the selected data")
            li, ri = part.configs.index(left), part.configs.index(right)
            if np.any(part.counts[[li, ri]] == 0):
                return {"kind": "followup_design_guidance", "available": False,
                        "tasks": part.n_tasks, "clusters": part.n_groups,
                        "reason": "cluster simulation requires paired outcomes on every task",
                        "power_simulation": None}
            task_diff = []
            task_group = []
            run_var = []
            enough = True
            for ti in range(part.n_tasks):
                na, nb = int(part.counts[li, ti]), int(part.counts[ri, ti])
                m = min(na, nb)
                if m < 2:
                    enough = False
                    break
                diffs = part.success[li, ti, :m] - part.success[ri, ti, :m]
                task_diff.append(float(diffs.mean()))
                task_group.append(int(part.task_group[ti]))
                run_var.append(float(np.var(diffs, ddof=1)))
            if not enough:
                return {"kind": "followup_design_guidance", "available": False,
                        "tasks": part.n_tasks, "clusters": part.n_groups,
                        "reason": "cluster simulation needs at least two paired runs per task",
                        "power_simulation": None}
            task_diff = np.asarray(task_diff)
            task_group = np.asarray(task_group)
            run_var_mean = float(np.mean(run_var))
            paired_runs = sum(min(int(part.counts[li, ti]), int(part.counts[ri, ti]))
                              for ti in range(part.n_tasks))
            cluster_means = np.asarray([task_diff[task_group == g].mean()
                                        for g in np.unique(task_group)])
            cluster_var = max(float(np.var(cluster_means, ddof=1)) if len(cluster_means) > 1 else 0.0, 0.0)
            task_var = max(float(np.var(task_diff, ddof=1)) - cluster_var, 0.0)
            rng = rng or np.random.default_rng(0)
            budget = budget_paired_runs
            design_rows = []
            for repeats in range(budget + 1):
                for new_tasks in range(budget - repeats + 1):
                    new_clusters = budget - repeats - new_tasks
                    n_tasks = part.n_tasks + new_tasks + new_clusters
                    n_clusters = part.n_groups + new_clusters
                    variance = (cluster_var / max(n_clusters, 1) +
                                task_var / max(n_tasks, 1) +
                                run_var_mean / max(paired_runs + repeats + new_tasks + new_clusters, 1))
                    se = float(np.sqrt(max(variance, 0.0)))
                    draws = rng.normal(meaningful_gap, se, size=simulations)
                    design_rows.append({
                        "additional_repeat_runs_on_existing_tasks": repeats,
                        "additional_tasks_in_existing_clusters": new_tasks,
                        "additional_independent_clusters": new_clusters,
                        "paired_run_units": budget, "assumed_true_gap": meaningful_gap,
                        "estimated_standard_error": se,
                        "simulated_detection_rate": float(np.mean(draws > 1.959963984540054 * se)),
                    })
            power_result = {"comparison": [left, right], "budget_paired_runs": budget,
                            "simulations": simulations, "designs": design_rows,
                            "best_design_by_detection_rate": max(design_rows, key=lambda x: x["simulated_detection_rate"]),
                            "variance_components": {"cluster": cluster_var, "task_within_cluster": task_var,
                                                    "paired_run": run_var_mean},
                            "assumptions": [
                                "empirical cluster, within-cluster task, and paired-run variances are treated as stable",
                                "new independent clusters are exchangeable with observed clusters",
                                "new tasks within a cluster are exchangeable with observed tasks in that cluster",
                                "each budget unit is one paired run for both compared configurations",
                                "detection is a positive simulated normal 95% interval excluding zero",
                            ]}
            return {"kind": "followup_design_guidance", "available": True,
                    "meaningful_gap": meaningful_gap, "tasks": part.n_tasks,
                    "clusters": part.n_groups, "power_simulation": power_result,
                    "warning": "Clustered design power is an assumption-based planning simulation, not a guarantee."}
        return {"kind": "followup_design_guidance", "available": False,
                "meaningful_gap": meaningful_gap, "tasks": part.n_tasks,
                "clusters": part.n_groups,
                "reason": "clustered-data power needs a comparison, meaningful gap, and paired-run budget",
                "next_information_needed": "supply --comparison, --meaningful-gap, and --budget-paired-runs",
                "power_simulation": None}
    decomposition = variance_decomposition(part, n_boot=n_boot, rng=rng or np.random.default_rng(0))
    suggestions = []
    for i, config in enumerate(part.configs):
        share = float(decomposition["task_share"][i])
        if not np.isfinite(share):
            action = "insufficient_variance_information"
        elif share >= 0.65:
            action = "add_tasks_or_independent_clusters"
        elif share <= 0.35:
            action = "add_repeated_runs"
        else:
            action = "task_and_run_variance_are_both_material"
        observed = part.counts[i][part.counts[i] > 0]
        suggestions.append({
            "config": config, "task_variance_share": share,
            "task_sd": float(decomposition["sd_task"][i]),
            "run_sd": float(decomposition["sd_seed"][i]),
            "median_runs_per_task": float(np.median(observed)) if observed.size else 0.0,
            "suggestion": action,
        })
    power_result = None
    power_reason = "provide comparison, meaningful_gap, and budget_paired_runs to compare follow-up designs"
    if comparison and meaningful_gap is not None and budget_paired_runs is not None:
        left, right = comparison
        if left == right or left not in part.configs or right not in part.configs:
            raise ValueError("comparison must name two distinct configurations in the selected data")
        li, ri = part.configs.index(left), part.configs.index(right)
        if np.any(part.counts[[li, ri]] == 0):
            power_reason = "paired design simulation needs observed outcomes for both configurations on every task"
        else:
            task_diffs = []
            within_estimates = []
            per_task_run_vars = []
            enough_repeats = True
            for ti in range(part.n_tasks):
                na, nb = int(part.counts[li, ti]), int(part.counts[ri, ti])
                a = part.success[li, ti, :na]
                b = part.success[ri, ti, :nb]
                task_diffs.append(float(np.mean(a) - np.mean(b)))
                if na < 2 or nb < 2:
                    enough_repeats = False
                    continue
                va = float(np.var(a, ddof=1))
                vb = float(np.var(b, ddof=1))
                per_task_run_vars.append((va, vb))
                within_estimates.append(va / na + vb / nb)
            if not enough_repeats or len(task_diffs) < 2:
                power_reason = "power simulation needs repeated runs per task to estimate within-run variability"
            else:
                observed_task_var = float(np.var(task_diffs, ddof=1))
                within_mean_var = float(np.mean(within_estimates))
                between_task_var = max(observed_task_var - within_mean_var, 0.0)
                run_vars = np.asarray(per_task_run_vars, dtype=float)
                task_counts_a = part.counts[li].astype(int)
                task_counts_b = part.counts[ri].astype(int)
                budget = budget_paired_runs
                design_rows = []
                for new_tasks in range(budget + 1):
                    repeat_units = budget - new_tasks
                    n_existing = part.n_tasks
                    base = repeat_units // n_existing
                    extra = repeat_units % n_existing
                    repeat_allocation = np.full(n_existing, base, dtype=int)
                    repeat_allocation[:extra] += 1
                    n_total = n_existing + new_tasks
                    within_sum = 0.0
                    for ti, (va, vb) in enumerate(run_vars):
                        within_sum += (va / (task_counts_a[ti] + repeat_allocation[ti]) +
                                       vb / (task_counts_b[ti] + repeat_allocation[ti]))
                    if new_tasks:
                        new_run_var = float(np.mean(run_vars.sum(axis=1)))
                        within_sum += new_tasks * new_run_var
                    variance = between_task_var / n_total + within_sum / (n_total ** 2)
                    se = float(np.sqrt(max(variance, 0.0)))
                    simulated = rng.normal(meaningful_gap, se, size=simulations)
                    detection = float(np.mean(simulated > 1.959963984540054 * se))
                    design_rows.append({
                        "additional_new_tasks": new_tasks,
                        "additional_repeat_runs_on_existing_tasks": repeat_units,
                        "paired_run_units": budget,
                        "assumed_true_gap": meaningful_gap,
                        "estimated_standard_error": se,
                        "simulated_detection_rate": detection,
                    })
                power_result = {
                    "comparison": [left, right], "budget_paired_runs": budget,
                    "simulations": simulations, "designs": design_rows,
                    "best_design_by_detection_rate": max(
                        design_rows, key=lambda row: row["simulated_detection_rate"]
                    ),
                    "assumptions": [
                        "task effects are independent and drawn from the empirical task-difference variance",
                        "within-task run noise is estimated from observed repeated runs",
                        "the target gap is treated as the assumed true difference",
                        "detection means a simulated two-sided 95% normal interval excludes zero in the positive direction",
                        "each budget unit is one additional run for each of the two compared configurations",
                    ],
                }
                power_reason = None
    return {
        "kind": "followup_design_guidance", "meaningful_gap": meaningful_gap,
        "configurations": suggestions,
        "power_simulation": power_result,
        "power_simulation_reason": power_reason,
        "warning": "Power results depend on the listed empirical and normal-approximation assumptions; they are not guarantees.",
    }


def validate_category_policy(
    rs: RolloutSet, labels: Mapping[str, str], workload_weights: Mapping[str, float],
    policy: RoutePolicy, *, splits: int = 30, train_fraction: float = 0.7,
    n_boot: int = 1000, predicted_labels: Mapping[str, str] | None = None,
    task_texts: Mapping[str, str] | None = None,
    configuration_metadata: Mapping[str, Mapping] | None = None,
    rng: np.random.Generator | None = None,
) -> dict:
    """Evaluate category-based recommendations on held-out tasks or clusters.

    If task text is supplied, a text classifier is fitted on each training
    split and evaluated on its held-out split. Otherwise supplied predictions
    are measured, or categories are treated as oracle labels. Whole clusters
    are assigned to one side where possible to reduce leakage.
    """
    if splits <= 0:
        raise ValueError("splits must be positive")
    if not 0.5 <= train_fraction < 1.0:
        raise ValueError("train_fraction must be in [0.5, 1)")
    weights_total = sum(float(v) for v in workload_weights.values())
    if weights_total <= 0 or any(not np.isfinite(v) or v < 0 for v in workload_weights.values()):
        raise ValueError("workload weights must be finite, nonnegative, and sum to a positive value")
    weights = {str(k): float(v) / weights_total for k, v in workload_weights.items()}
    if policy.default not in rs.configs:
        raise KeyError(f"default configuration {policy.default!r} is absent")
    rng = rng or np.random.default_rng(0)
    categories = [category for category, weight in weights.items() if weight > 0]
    eligible_tasks = sorted(t for t in set(labels).intersection(rs.tasks) if labels[t] in categories)
    if len(eligible_tasks) < 2:
        raise ValueError("at least two labelled tasks in positive-weight categories are required")
    group_for_task = {t: rs.groups[int(rs.task_group[rs.tasks.index(t)])] for t in eligible_tasks}
    cluster_split = rs.is_clustered and len(set(group_for_task.values())) >= 2
    scores = {"router": [], "default": [], "best_single": []}
    costs = {"router": [], "default": [], "best_single": []}
    fallback_rates = []
    split_rows = []

    for split_id in range(splits):
        if cluster_split:
            units = np.array(sorted(set(group_for_task.values())), dtype=object)
            rng.shuffle(units)
            cut = min(max(int(round(len(units) * train_fraction)), 1), len(units) - 1)
            train_units, test_units = set(units[:cut]), set(units[cut:])
            train_tasks = [t for t in eligible_tasks if group_for_task[t] in train_units]
            test_tasks = [t for t in eligible_tasks if group_for_task[t] in test_units]
            split_unit = "clusters"
        else:
            units = np.array(eligible_tasks, dtype=object)
            rng.shuffle(units)
            cut = min(max(int(round(len(units) * train_fraction)), 1), len(units) - 1)
            train_tasks, test_tasks = list(units[:cut]), list(units[cut:])
            split_unit = "tasks"
        train = _subset(rs, train_tasks)
        # Training selection of the best single config is independent from the
        # category router and is evaluated on the same held-out tasks.
        train_acc, _ = train.point_estimates()
        train_cov = train.coverage()
        valid = [i for i, cov in enumerate(train_cov) if cov >= policy.minimum_coverage]
        if not valid:
            continue
        best_single = train.configs[max(valid, key=lambda i: train_acc[i])]

        split_predictions = predicted_labels
        if task_texts is not None and predicted_labels is None:
            try:
                model = train_text_classifier(
                    {t: task_texts[t] for t in train_tasks if t in task_texts},
                    {t: labels[t] for t in train_tasks if t in task_texts and t in labels},
                )
                split_predictions = predict_text_categories(
                    model, {t: task_texts[t] for t in test_tasks if t in task_texts}
                )
            except ValueError:
                split_predictions = {}

        route_for = {}
        fallback_categories = set()
        fallback_weight = 0.0
        for category in categories:
            cat_train = [t for t in train_tasks if labels.get(t) == category]
            if not cat_train:
                route_for[category] = policy.default
                fallback_categories.add(category)
                fallback_weight += weights[category]
                continue
            cat_labels = {t: category for t in cat_train}
            train_report = compare_workload(
                train, cat_labels, {category: 1.0}, n_boot=n_boot,
                threshold=policy.minimum_support,
                accuracy_margin=policy.accuracy_margin,
                minimum_score=policy.minimum_score,
                configuration_metadata=configuration_metadata, rng=rng,
            )
            recommendation = recommend_configuration(train_report, policy)
            if recommendation["status"] == "recommendation":
                route_for[category] = recommendation["recommendation"]
            else:
                route_for[category] = policy.default
                fallback_categories.add(category)
                fallback_weight += weights[category]

        def heldout_metric(strategy: str) -> tuple[float, float | None, float | None, float | None]:
            score = 0.0
            cost_value = 0.0
            cost_ok = True
            classifier_errors = 0
            classified = 0
            fallback_tasks = 0
            for category in categories:
                cat_tasks = [t for t in test_tasks if labels.get(t) == category]
                if not cat_tasks:
                    return float("nan"), None, None, None
                task_scores = []
                task_costs = []
                for task in cat_tasks:
                    predicted = (split_predictions.get(task)
                                 if strategy == "router" and split_predictions is not None else category)
                    if strategy == "router" and split_predictions is not None:
                        classified += 1
                        if predicted != category:
                            classifier_errors += 1
                    if strategy == "router" and (predicted is None or predicted not in route_for or
                                                  predicted in fallback_categories):
                        fallback_tasks += 1
                    config = (route_for.get(predicted, policy.default) if strategy == "router" else
                              policy.default if strategy == "default" else best_single)
                    ci = rs.configs.index(config)
                    ti = rs.tasks.index(task)
                    count = int(rs.counts[ci, ti])
                    if count:
                        task_scores.append(float(np.nanmean(rs.success[ci, ti, :count])))
                        observed_cost = rs.total_cost()[ci, ti, :count]
                        if np.isfinite(observed_cost).all():
                            task_costs.append(float(np.mean(observed_cost)))
                        else:
                            task_costs.append(float("nan"))
                    else:
                        task_scores.append(0.0)
                        task_costs.append(float("nan"))
                score += weights[category] * float(np.mean(task_scores))
                if np.isfinite(task_costs).all():
                    cost_value += weights[category] * float(np.mean(task_costs))
                else:
                    cost_ok = False
            error_rate = classifier_errors / classified if classified else None
            fallback_rate = fallback_tasks / len(test_tasks) if strategy == "router" else None
            return score, cost_value if cost_ok else None, error_rate, fallback_rate

        row = {"split": split_id, "split_unit": split_unit,
               "train_tasks": len(train_tasks), "test_tasks": len(test_tasks),
               "category_routes": route_for, "fallback_weight": fallback_weight,
               "best_single": best_single}
        valid_split = True
        router_error_rate = None
        router_fallback_rate = None
        for strategy in scores:
            score, cst, error_rate, fallback_rate = heldout_metric(strategy)
            if not np.isfinite(score):
                valid_split = False
                break
            scores[strategy].append(score)
            costs[strategy].append(cst)
            if strategy == "router":
                router_error_rate = error_rate
                router_fallback_rate = fallback_rate
            row[strategy + "_score"] = score
            row[strategy + "_cost"] = cst
        if valid_split:
            fallback_rates.append(fallback_weight)
            row["classifier_error_rate"] = router_error_rate
            row["heldout_fallback_rate"] = router_fallback_rate
            split_rows.append(row)
        else:
            for strategy in scores:
                if len(scores[strategy]) > len(split_rows):
                    scores[strategy].pop()
                    costs[strategy].pop()

    if not split_rows:
        return {"kind": "heldout_policy_validation", "available": False,
                "reason": "no split had test examples for every positive-weight category",
                "split_unit": "clusters" if cluster_split else "tasks"}
    summary = {}
    for strategy in scores:
        vals = np.asarray(scores[strategy], dtype=float)
        finite_costs = [v for v in costs[strategy] if v is not None]
        summary[strategy] = {
            "mean_score": float(vals.mean()),
            "score_split_sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            "mean_cost": float(np.mean(finite_costs)) if finite_costs and len(finite_costs) == len(vals) else None,
            "cost_coverage_splits": len(finite_costs),
        }
    return {
        "kind": "heldout_policy_validation", "available": True,
        "split_unit": "clusters" if cluster_split else "tasks",
        "category_labels": "task text classifier trained per split" if task_texts is not None else
                           "caller-supplied predictions measured" if predicted_labels is not None else
                           "provided labels treated as known",
        "workload_weights": weights, "requested_splits": splits,
        "completed_splits": len(split_rows), "fallback_weight_mean": float(np.mean(fallback_rates)),
        "classifier_error_rate_mean": (float(np.mean([r["classifier_error_rate"] for r in split_rows
                                                      if r["classifier_error_rate"] is not None]))
                                        if any(r["classifier_error_rate"] is not None for r in split_rows)
                                        else None),
        "heldout_fallback_rate_mean": float(np.mean([r["heldout_fallback_rate"] for r in split_rows])),
        "classification_evaluation": ("held-out text classifier" if task_texts is not None else
                                       "caller-supplied predictions" if predicted_labels is not None
                                       else "oracle categories; classifier error not measured"),
        "strategies": summary, "split_results": split_rows,
        "latency": {
            name: (float(np.nanmean(rs.latency_seconds[i, :, :]))
                   if np.isfinite(rs.latency_seconds[i]).any() else None)
            for i, name in enumerate(rs.configs)
        },
        "latency_unit": "seconds per rollout; mean over observed runs",
    }


def evidence_document(
    rs: RolloutSet, *, benchmark: str, suite_version: str,
    labels: Mapping[str, str] | None = None,
    source_url: str | None = None,
    configuration_metadata: Mapping[str, Mapping] | None = None,
    n_boot: int = 2000, mode: Mode | None = None,
    cost_stat: str = "median", rng: np.random.Generator | None = None,
) -> dict:
    """Create a compact, versioned evidence document for downstream consumers."""
    if not benchmark or not suite_version:
        raise ValueError("benchmark and suite_version are required")
    rng = rng or np.random.default_rng(0)
    mode = mode or auto_mode(rs)
    evidence_rs = _subset(rs, rs.tasks)
    evidence_rs.cost = evidence_rs.total_cost()
    boot = hierarchical_bootstrap(evidence_rs, n_boot, mode, rng, cost_stat)
    acc0, cost0 = evidence_rs.point_estimates(cost_stat)
    ci = boot.ci()
    configs = {}
    labels = labels or {}
    _labels_by_category(labels)
    for i, name in enumerate(rs.configs):
        cfg_tasks = [t for ti, t in enumerate(rs.tasks) if rs.counts[i, ti] > 0]
        n_runs = int(rs.counts[i].sum())
        observed = rs.counts[i] > 0
        latency_values = np.concatenate([
            rs.latency_seconds[i, ti, :int(rs.counts[i, ti])]
            for ti in range(rs.n_tasks) if rs.counts[i, ti] > 0
        ]) if n_runs else np.array([])
        accepted_values = np.concatenate([
            rs.accepted[i, ti, :int(rs.counts[i, ti])]
            for ti in range(rs.n_tasks) if rs.counts[i, ti] > 0
        ]) if n_runs else np.array([])
        component_rows = [rs.component_costs[i, ti, :int(rs.counts[i, ti]), :]
                          for ti in range(rs.n_tasks) if rs.counts[i, ti] > 0]
        components = np.concatenate(component_rows, axis=0) if component_rows else np.empty((0, 4))
        component_means = {
            key: float(components[:, j].mean()) if components.size else 0.0
            for j, key in enumerate(("classification", "verification", "retry", "escalation"))
        }
        category_counts: dict[str, int] = {}
        for task in cfg_tasks:
            if task in labels:
                category_counts[labels[task]] = category_counts.get(labels[task], 0) + 1
        configs[name] = {
            "score": float(acc0[i]),
            "score_interval": [float(ci["acc_lo"][i]), float(ci["acc_hi"][i])],
            "cost": float(cost0[i]) if evidence_rs.has_complete_cost([name]) else None,
            "component_cost_per_rollout": component_means,
            "mean_total_cost_per_rollout": (
                float(np.nanmean(rs.total_cost()[i, :, :]))
                if rs.has_complete_cost([name]) else None
            ),
            "latency_seconds_per_rollout": (
                float(np.nanmean(latency_values)) if np.isfinite(latency_values).any() else None
            ),
            "latency_coverage": (float(np.isfinite(latency_values).mean()) if n_runs else 0.0),
            "accepted_outcome_rate": (
                float(np.nanmean(accepted_values)) if np.isfinite(accepted_values).any() else None
            ),
            "cost_interval": ([float(ci["cost_lo"][i]), float(ci["cost_hi"][i])]
                              if evidence_rs.has_complete_cost([name]) and np.isfinite(ci["cost_lo"][i])
                              and np.isfinite(ci["cost_hi"][i]) else None),
            "tasks": len(cfg_tasks),
            "clusters": len({rs.groups[int(rs.task_group[rs.tasks.index(t)])] for t in cfg_tasks}),
            "coverage": float(rs.coverage()[i]),
            "category_task_counts": category_counts,
            "metadata": dict((configuration_metadata or {}).get(name, {})),
        }
    return {
        "schema": EVIDENCE_SCHEMA,
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark": benchmark,
        "suite_version": suite_version,
        "source_url": source_url,
        "estimand": {"score": "mean task success", "cost": cost_stat,
                     "resampling": boot.mode, "bootstrap_replicates": n_boot,
                     "interval": "percentile 95%"},
        "task_count": rs.n_tasks,
        "cluster_count": rs.n_groups,
        "categories": {
            category: {"task_ids": sorted(t for t, label in labels.items()
                                          if label == category and t in rs.tasks),
                       "task_count": sum(1 for t, label in labels.items()
                                         if label == category and t in rs.tasks)}
            for category in sorted(set(labels.values()))
        },
        "unmatched_label_tasks": sorted(set(labels).difference(rs.tasks)),
        "configurations": configs,
        "limitations": [
            "Historical benchmark costs may not match current prices.",
            "Evidence applies only to the recorded model, harness, task suite, and versions.",
            "Category labels are supplied by the caller and may not cover every task.",
        ],
    }


def export_evidence(document: dict, path: str | Path) -> Path:
    """Write evidence JSON atomically enough to avoid a partial output file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".tmp")
    temp.write_text(json.dumps(_serial_number(document), indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")
    temp.replace(target)
    return target


def check_evidence_freshness(document: Mapping, *, benchmark: str | None = None,
                             suite_version: str | None = None,
                             expected_configuration_metadata: Mapping[str, Mapping] | None = None,
                             max_age_days: float | None = None,
                             now: datetime | None = None) -> dict:
    """Check benchmark/configuration identity and age before consuming evidence."""
    reasons = []
    if document.get("schema_version") != 1:
        reasons.append("unsupported evidence schema version")
    if benchmark is not None and document.get("benchmark") != benchmark:
        reasons.append("benchmark identity does not match")
    if suite_version is not None and document.get("suite_version") != suite_version:
        reasons.append("suite version does not match")
    if max_age_days is not None:
        if not np.isfinite(max_age_days) or max_age_days < 0:
            raise ValueError("max_age_days must be finite and nonnegative")
        try:
            created = datetime.fromisoformat(str(document["created_utc"]).replace("Z", "+00:00"))
            current = now or datetime.now(timezone.utc)
            age_days = (current - created).total_seconds() / 86400
            if age_days < 0:
                reasons.append("evidence timestamp is in the future")
            elif age_days > max_age_days:
                reasons.append("evidence is older than the allowed maximum age")
        except (KeyError, ValueError, TypeError):
            age_days = None
            reasons.append("evidence timestamp is missing or invalid")
    else:
        age_days = None
    for config, expected in (expected_configuration_metadata or {}).items():
        actual = document.get("configurations", {}).get(config)
        if actual is None:
            reasons.append(f"configuration {config!r} is missing from evidence")
            continue
        actual_metadata = actual.get("metadata", {})
        mismatches = [key for key, value in expected.items() if actual_metadata.get(key) != value]
        if mismatches:
            reasons.append(f"configuration {config!r} metadata mismatch: {', '.join(sorted(mismatches))}")
    return {"fresh": not reasons, "benchmark": document.get("benchmark"),
            "suite_version": document.get("suite_version"), "age_days": age_days,
            "reasons": reasons}


def join_task_labels(records: Sequence[Mapping], *, benchmark: str, suite_version: str,
                     task_field: str = "task_id", category_field: str = "category") -> dict[str, str]:
    """Join a versioned task metadata table into task-id -> category labels.

    Rows may include benchmark and suite_version columns. If present, they must
    match the requested suite; this prevents accidentally mixing benchmark
    releases with reused task identifiers.
    """
    labels: dict[str, str] = {}
    for row in records:
        if row.get("benchmark") not in (None, benchmark):
            continue
        if row.get("suite_version") not in (None, suite_version):
            continue
        task, category = row.get(task_field), row.get(category_field)
        if not isinstance(task, str) or not task.strip():
            raise ValueError(f"metadata row is missing task field {task_field!r}")
        if not isinstance(category, str) or not category.strip():
            raise ValueError(f"metadata row is missing category field {category_field!r}")
        task, category = task.strip(), category.strip()
        if task in labels and labels[task] != category:
            raise ValueError(f"conflicting categories for task {task!r}")
        labels[task] = category
    return labels


def markdown_receipt(report: Mapping, *, benchmark: str, suite_version: str,
                     source_url: str | None = None, reproduce_command: str | None = None) -> str:
    """Render a concise, shareable Markdown summary of a category/workload report."""
    if report.get("kind") not in {"category_comparison", "workload_comparison"}:
        raise ValueError("receipt requires a category_comparison or workload_comparison report")
    lines = [f"# Claim Eval receipt: {benchmark} ({suite_version})", ""]
    if source_url:
        lines.extend([f"Source: {source_url}", ""])
    if report["kind"] == "workload_comparison":
        lines += ["## Workload comparison", "",
                  "Workload weights: " + ", ".join(
                      f"{k} {v:.1%}" for k, v in report.get("weights", {}).items()), ""]
        lines.append("| Configuration | Score | 95% interval | Cost/task | Cost/success | Coverage |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for name, row in report.get("configurations", {}).items():
            interval = row.get("score_interval") or [None, None]
            fmt = lambda x: "n/a" if x is None else f"{x:.3f}"
            lines.append(f"| {name} | {fmt(row.get('score'))} | {fmt(interval[0])}–{fmt(interval[1])} | "
                         f"{fmt(row.get('cost'))} | {fmt(row.get('cost_per_expected_success'))} | "
                         f"{(row.get('coverage') or 0):.1%} |")
        lines += ["", f"Recommendation eligible: {report.get('recommendation_eligible', False)}."]
        if report.get("reason"):
            lines.append(f"Evidence limitation: {report['reason']}.")
    else:
        lines += ["## Category results", "",
                  "| Category | Tasks | Clusters | Configuration | Score | Coverage |",
                  "|---|---:|---:|---|---:|---:|"]
        for category in report.get("categories", []):
            if not category.get("available"):
                lines.append(f"| {category['category']} | {category.get('tasks', 0)} | "
                             f"{category.get('clusters', 0)} | — | unavailable | — |")
                continue
            for config in category.get("configurations", []):
                lines.append(f"| {category['category']} | {category['tasks']} | {category['clusters']} | "
                             f"{config['config']} | {config['score']:.3f} | {config['task_coverage']:.1%} |")
    lines += ["", "Unlabelled tasks: " + str(len(report.get("unlabelled_tasks", []))) + ".",
              "Unmatched metadata task IDs: " + str(len(report.get("unmatched_label_tasks", []))) + "."]
    if reproduce_command:
        lines += ["", "## Reproduce", "", "```sh", reproduce_command, "```"]
    lines += ["", "Intervals and support are bootstrap summaries under the reported resampling design; they are not probabilities that a claim is true.", ""]
    return "\n".join(lines)


def _tokens(text: str) -> list[str]:
    import re
    return re.findall(r"[a-z0-9]+", text.lower())


def train_text_classifier(texts: Mapping[str, str], labels: Mapping[str, str]) -> dict:
    """Train a small portable multinomial Naive Bayes task-category model."""
    shared = sorted(set(texts).intersection(labels))
    if len(shared) < 4 or len({labels[t] for t in shared}) < 2:
        raise ValueError("classifier training needs at least four labeled texts across two categories")
    classes = sorted({labels[t] for t in shared})
    class_docs = {c: 0 for c in classes}
    word_counts = {c: {} for c in classes}
    vocabulary: set[str] = set()
    for task in shared:
        category = labels[task]
        class_docs[category] += 1
        for token in _tokens(texts[task]):
            vocabulary.add(token)
            word_counts[category][token] = word_counts[category].get(token, 0) + 1
    return {"schema_version": 1, "kind": "multinomial_naive_bayes",
            "classes": classes, "class_documents": class_docs,
            "vocabulary": sorted(vocabulary), "word_counts": word_counts,
            "training_tasks": shared}


def predict_text_categories(model: Mapping, texts: Mapping[str, str]) -> dict[str, str]:
    """Predict categories using a model from :func:`train_text_classifier`."""
    if model.get("kind") != "multinomial_naive_bayes" or model.get("schema_version") != 1:
        raise ValueError("unsupported classifier model")
    classes = model["classes"]
    vocab = set(model["vocabulary"])
    counts = model["word_counts"]
    docs = model["class_documents"]
    total_docs = sum(docs.values())
    predictions = {}
    for task, text in texts.items():
        words = [w for w in _tokens(text) if w in vocab]
        scores = {}
        for category in classes:
            total_words = sum(counts[category].values())
            score = np.log((docs[category] + 1) / (total_docs + len(classes)))
            denom = total_words + max(len(vocab), 1)
            for word in words:
                score += np.log((counts[category].get(word, 0) + 1) / denom)
            scores[category] = score
        predictions[task] = max(classes, key=lambda c: (scores[c], c))
    return predictions


def evaluate_accepted_outcomes(rs: RolloutSet, *, configs: Sequence[str] | None = None,
                               n_boot: int = 2000,
                               rng: np.random.Generator | None = None) -> dict:
    """Estimate acceptance, cost per accepted result, and latency by config.

    Acceptance must be explicitly recorded per rollout. Bootstrap draws resample
    clusters, tasks within clusters, and runs within task cells, preserving the
    experiment's nesting structure. The reported estimand gives each task equal
    weight: mean expected task cost divided by mean task acceptance probability.
    """
    if n_boot <= 0:
        raise ValueError("n_boot must be positive")
    names = list(rs.configs if configs is None else configs)
    if not names or len(set(names)) != len(names) or set(names).difference(rs.configs):
        raise ValueError("configs must be non-empty, unique, and present in the rollout set")
    rng = rng or np.random.default_rng(0)
    output = {}
    for name in names:
        ci = rs.configs.index(name)
        task_cells = [(ti, int(rs.counts[ci, ti])) for ti in range(rs.n_tasks)
                      if rs.counts[ci, ti] > 0]
        observed_accept = np.concatenate([rs.accepted[ci, ti, :n] for ti, n in task_cells])
        if not len(observed_accept) or not np.isfinite(observed_accept).all():
            output[name] = {"available": False,
                            "reason": "acceptance must be recorded for every observed rollout"}
            continue
        base_cost = rs.total_cost()[ci]
        finite_cost = all(np.isfinite(base_cost[ti, :n]).all() for ti, n in task_cells)
        cost_sum = float(sum(base_cost[ti, :n].sum() for ti, n in task_cells)) if finite_cost else None
        accepted_count = float(observed_accept.sum())
        task_accept_means = np.asarray([rs.accepted[ci, ti, :n].mean() for ti, n in task_cells])
        task_cost_means = np.asarray([base_cost[ti, :n].mean() for ti, n in task_cells])
        accepted_rate = float(task_accept_means.mean())
        mean_task_cost = float(task_cost_means.mean()) if finite_cost else None
        cost_per = (mean_task_cost / accepted_rate
                    if mean_task_cost is not None and accepted_rate > 0 else None)
        latency_vals = np.concatenate([rs.latency_seconds[ci, ti, :n] for ti, n in task_cells])
        latency = float(np.nanmean(latency_vals)) if np.isfinite(latency_vals).any() else None
        task_indices_by_group = {
            group: np.asarray([ti for ti, _ in task_cells if rs.task_group[ti] == group], dtype=int)
            for group in range(rs.n_groups)
        }
        # Bootstrap run means once per task in a vectorized block; the outer
        # loop then only resamples clusters and task IDs.
        acc_draw = np.empty((n_boot, len(task_cells)), dtype=float)
        cost_draw = np.empty_like(acc_draw)
        for j, (ti, n) in enumerate(task_cells):
            picks = rng.integers(0, n, size=(n_boot, n))
            acc_draw[:, j] = rs.accepted[ci, ti, :n][picks].mean(axis=1)
            cost_draw[:, j] = base_cost[ti, :n][picks].mean(axis=1)
        task_position = {ti: j for j, (ti, _) in enumerate(task_cells)}
        draws = np.full((n_boot, 2), np.nan)
        for b in range(n_boot):
            sampled_clusters = rng.integers(0, rs.n_groups, size=rs.n_groups)
            a_total = c_total = task_total = 0.0
            for group_id in sampled_clusters:
                task_ids = task_indices_by_group[group_id]
                if not len(task_ids):
                    continue
                chosen = rng.choice(task_ids, size=len(task_ids), replace=True)
                positions = np.fromiter((task_position[ti] for ti in chosen), dtype=int, count=len(chosen))
                a_total += float(acc_draw[b, positions].sum())
                c_total += float(cost_draw[b, positions].sum())
                task_total += len(positions)
            if task_total:
                rate = a_total / task_total
                draws[b] = (rate, c_total / task_total / rate if rate > 0 else np.nan)
        output[name] = {
            "available": True, "observed_rollouts": len(observed_accept),
            "accepted_outcome_rate": accepted_rate,
            "accepted_outcomes": int(accepted_count),
            "total_cost": cost_sum,
            "mean_expected_cost_per_task": mean_task_cost,
            "cost_per_accepted_outcome": cost_per,
            "cost_per_accepted_outcome_interval": (
                [float(x) for x in np.nanquantile(draws[:, 1], [0.025, 0.975])]
                if draws.size and np.isfinite(draws[:, 1]).any() else None
            ),
            "latency_seconds_per_rollout": latency,
            "latency_coverage": float(np.isfinite(latency_vals).mean()),
            "accepted_rate_interval": [float(x) for x in np.nanquantile(draws[:, 0], [0.025, 0.975])],
        }
    return {"kind": "accepted_outcome_evaluation", "schema_version": 1,
            "resampling": "cluster, task within cluster, then rollout within task",
            "bootstrap_replicates": n_boot, "configurations": output}
