"""Unit tests for evaluation metrics and prediction comparison."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.evaluator import build_comparison, compute_metrics
from schema import ClassificationOutput, RoutingDecision, TicketInput


def _ticket(ticket_id: str, cat: str, urg: str) -> TicketInput:
    return TicketInput(
        ticket_id=ticket_id,
        customer_message="x",
        expected_category=cat,
        expected_urgency=urg,
    )


def _cls(category: str, urgency: str, confidence: float = 0.9) -> ClassificationOutput:
    return ClassificationOutput(
        category=category,
        urgency=urgency,
        confidence=confidence,
        reasoning_summary="x",
        needs_human_review=False,
    )


def _routing(ticket_id: str, route: str) -> RoutingDecision:
    return RoutingDecision(
        ticket_id=ticket_id,
        route=route,
        confidence=0.9,
        routing_reason="test",
    )


def test_perfect_accuracy() -> None:
    tickets = [_ticket("T1", "billing", "high")]
    cls = {"T1": _cls("billing", "high")}
    routing = [_routing("T1", "auto_triage")]
    report = compute_metrics(tickets, cls, routing)
    assert report.category_accuracy == 1.0
    assert report.urgency_accuracy == 1.0
    assert report.human_review_count == 0
    assert report.auto_triage_count == 1


def test_partial_accuracy() -> None:
    tickets = [_ticket("T1", "billing", "high"), _ticket("T2", "billing", "high")]
    cls = {"T1": _cls("billing", "high"), "T2": _cls("other", "low")}
    routing = [_routing("T1", "auto_triage"), _routing("T2", "human_review")]
    report = compute_metrics(tickets, cls, routing)
    assert report.category_accuracy == 0.5
    assert report.urgency_accuracy == 0.5
    assert report.human_review_count == 1


def test_parse_failure_counted() -> None:
    tickets = [_ticket("T1", "billing", "high")]
    cls: dict = {"T1": None}
    routing = [_routing("T1", "human_review")]
    report = compute_metrics(tickets, cls, routing)
    assert report.parse_failure_count == 1
    assert report.category_accuracy == 0.0


def test_build_comparison_shape() -> None:
    tickets = [_ticket("T1", "billing", "high")]
    cls = {"T1": _cls("billing", "medium")}
    routing = [_routing("T1", "auto_triage")]
    comps = build_comparison(tickets, cls, routing)
    assert len(comps) == 1
    assert comps[0].category_correct is True
    assert comps[0].urgency_correct is False
