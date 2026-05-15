"""Stage: EVALUATION_COMPUTED.

Computes per-ticket prediction comparisons, aggregate accuracy metrics,
and a category confusion summary.

Optional TruLens answer-relevance feedback is computed when
``ENABLE_TRULENS=true`` is set in the environment. It is skipped silently
when disabled or when the ``trulens`` package is not installed.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

from schema import (
    ClassificationOutput,
    EvaluationReport,
    PredictionComparison,
    RoutingDecision,
    TicketInput,
    TriageResult,
)


def build_comparison(
    tickets: list[TicketInput],
    classifications: dict[str, ClassificationOutput | None],
    routing_decisions: list[RoutingDecision],
) -> list[PredictionComparison]:
    """Build a per-ticket ground-truth vs prediction comparison.

    Args:
        tickets: Original ticket inputs (carry expected labels).
        classifications: Mapping of ticket_id → classification (or None).
        routing_decisions: List of routing decisions.

    Returns:
        One :class:`PredictionComparison` per ticket.
    """
    routing_map: dict[str, RoutingDecision] = {d.ticket_id: d for d in routing_decisions}
    comparisons: list[PredictionComparison] = []

    for ticket in tickets:
        cls = classifications.get(ticket.ticket_id)
        routing = routing_map.get(ticket.ticket_id)
        predicted_cat: str = cls.category if cls else "unknown"
        predicted_urg: str = cls.urgency if cls else "unknown"

        comparisons.append(
            PredictionComparison(
                ticket_id=ticket.ticket_id,
                expected_category=ticket.expected_category,
                predicted_category=predicted_cat,
                category_correct=(predicted_cat == ticket.expected_category),
                expected_urgency=ticket.expected_urgency,
                predicted_urgency=predicted_urg,
                urgency_correct=(predicted_urg == ticket.expected_urgency),
                route=routing.route if routing else "unknown",
                confidence=cls.confidence if cls else 0.0,
            )
        )
    return comparisons


def compute_metrics(
    tickets: list[TicketInput],
    classifications: dict[str, ClassificationOutput | None],
    routing_decisions: list[RoutingDecision],
) -> EvaluationReport:
    """Compute aggregate evaluation metrics.

    Only tickets that have both expected_category and expected_urgency
    contribute to accuracy figures; the others are ignored for accuracy
    but counted in totals.

    Args:
        tickets: Original ticket inputs.
        classifications: Mapping of ticket_id → classification (or None).
        routing_decisions: List of routing decisions.

    Returns:
        Populated :class:`EvaluationReport`.
    """
    comparisons = build_comparison(tickets, classifications, routing_decisions)

    with_labels: list[TicketInput] = [
        t for t in tickets if t.expected_category and t.expected_urgency
    ]
    cat_correct: int = sum(
        1 for c in comparisons if c.category_correct and c.expected_category
    )
    urg_correct: int = sum(
        1 for c in comparisons if c.urgency_correct and c.expected_urgency
    )
    n: int = len(with_labels) or 1

    return EvaluationReport(
        total_tickets=len(tickets),
        category_accuracy=round(cat_correct / n, 4),
        urgency_accuracy=round(urg_correct / n, 4),
        human_review_count=sum(1 for d in routing_decisions if d.route == "human_review"),
        auto_triage_count=sum(1 for d in routing_decisions if d.route == "auto_triage"),
        parse_failure_count=sum(1 for v in classifications.values() if v is None),
        tickets_with_expected_labels=len(with_labels),
    )


def build_confusion_summary(comparisons: list[PredictionComparison]) -> dict[str, dict[str, int]]:
    """Build a confusion matrix over category predictions.

    Args:
        comparisons: Per-ticket comparison records.

    Returns:
        Nested dict ``{expected_category: {predicted_category: count}}``.
    """
    matrix: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for c in comparisons:
        if c.expected_category:
            matrix[c.expected_category][c.predicted_category] += 1
    return {k: dict(v) for k, v in matrix.items()}


def run_trulens_feedback(
    triage_results: list[TriageResult],
    tickets: list[TicketInput],
) -> dict | None:
    """Compute TruLens answer-relevance scores for auto_triage replies.

    Skipped silently when ``ENABLE_TRULENS`` != ``'true'`` or when
    the ``trulens`` package is not installed.

    Args:
        triage_results: Final triage results (replies included).
        tickets: Original tickets (source of customer messages).

    Returns:
        Dict ``{"answer_relevance": {ticket_id: score}}`` on success, else ``None``.
    """
    if os.environ.get("ENABLE_TRULENS", "false").lower() != "true":
        return None

    try:
        from trulens.core.feedback import Feedback  # type: ignore[import-untyped]
        from trulens.providers.openai import OpenAI as TruOpenAI  # type: ignore[import-untyped]
    except ImportError:
        print("[evaluator] trulens not installed — skipping feedback evaluation.")
        return None

    ticket_map: dict[str, str] = {t.ticket_id: t.customer_message for t in tickets}
    provider = TruOpenAI()
    f_relevance = Feedback(provider.relevance).on_input_output()

    scores: dict[str, float | str] = {}
    for result in triage_results:
        if result.route == "auto_triage" and result.customer_reply:
            query = ticket_map.get(result.ticket_id, "")
            try:
                score = f_relevance(query, result.customer_reply)
                scores[result.ticket_id] = float(score)
            except Exception as exc:
                scores[result.ticket_id] = f"error: {exc}"

    return {"answer_relevance": scores} if scores else None


def save_json(obj: object, path: str) -> None:
    """Serialise a Pydantic model, list of models, or plain dict to JSON.

    Args:
        obj: Object to serialise. Pydantic models use ``model_dump()``.
        path: Destination path. Parent directories are created.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if hasattr(obj, "model_dump"):
        data = obj.model_dump()
    elif isinstance(obj, list) and obj and hasattr(obj[0], "model_dump"):
        data = [item.model_dump() for item in obj]
    else:
        data = obj
    Path(path).write_text(json.dumps(data, indent=2))
