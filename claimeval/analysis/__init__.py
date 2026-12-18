"""Claim evaluation, comparison, and reporting."""

from claimeval.stats.frontier import dominance, frontier_band, frontier_points, hausdorff, log_cost_range, pareto_mask
from .claims import Claim, evaluate_claims
from .compare import Scenario, compare, format_rows
from .baselines import METHODS, run_method
from .report import analyze, format_report, headline
from .scores import summarize_scores
from .workload import (
    EVIDENCE_SCHEMA,
    RoutePolicy,
    check_evidence_freshness,
    compare_categories,
    compare_workload,
    evaluate_accepted_outcomes,
    evidence_document,
    export_evidence,
    join_task_labels,
    markdown_receipt,
    recommend_configuration,
    predict_text_categories,
    sensitivity_analysis,
    suggest_followup_design,
    validate_category_policy,
    workload_tipping_points,
    train_text_classifier,
)

__all__ = [
    "summarize_scores",
    "Claim",
    "evaluate_claims",
    "dominance",
    "frontier_band",
    "frontier_points",
    "hausdorff",
    "log_cost_range",
    "pareto_mask",
    "Scenario",
    "compare",
    "format_rows",
    "METHODS",
    "run_method",
    "analyze",
    "format_report",
    "headline",
    "EVIDENCE_SCHEMA",
    "RoutePolicy",
    "check_evidence_freshness",
    "compare_categories",
    "compare_workload",
    "evaluate_accepted_outcomes",
    "evidence_document",
    "export_evidence",
    "join_task_labels",
    "markdown_receipt",
    "recommend_configuration",
    "predict_text_categories",
    "sensitivity_analysis",
    "suggest_followup_design",
    "validate_category_policy",
    "workload_tipping_points",
    "train_text_classifier",
]
