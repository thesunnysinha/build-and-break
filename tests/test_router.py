"""Unit tests for the deterministic confidence-based router."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.router import route_all, route_ticket
from schema import ClassificationOutput


def _cls(confidence: float, needs_human_review: bool = False) -> ClassificationOutput:
    return ClassificationOutput(
        category="billing",
        urgency="high",
        confidence=confidence,
        reasoning_summary="test",
        needs_human_review=needs_human_review,
    )


def test_high_confidence_routes_auto() -> None:
    decision = route_ticket("T1", _cls(0.9), threshold=0.65)
    assert decision.route == "auto_triage"
    assert decision.confidence == 0.9


def test_low_confidence_routes_human() -> None:
    decision = route_ticket("T1", _cls(0.5), threshold=0.65)
    assert decision.route == "human_review"
    assert "confidence" in decision.routing_reason.lower()


def test_exactly_at_threshold_routes_auto() -> None:
    decision = route_ticket("T1", _cls(0.65), threshold=0.65)
    assert decision.route == "auto_triage"


def test_none_result_routes_human() -> None:
    decision = route_ticket("T2", None, threshold=0.65)
    assert decision.route == "human_review"
    assert "parse" in decision.routing_reason.lower() or "failure" in decision.routing_reason.lower()


def test_model_flags_human_review_overrides() -> None:
    decision = route_ticket("T3", _cls(0.85, needs_human_review=True), threshold=0.65)
    assert decision.route == "human_review"
    assert "flagged" in decision.routing_reason.lower()


def test_route_all_returns_one_per_ticket() -> None:
    classifications = {"T1": _cls(0.9), "T2": _cls(0.4), "T3": None}
    decisions = route_all(classifications, threshold=0.65)
    assert len(decisions) == 3
    routes = {d.ticket_id: d.route for d in decisions}
    assert routes["T1"] == "auto_triage"
    assert routes["T2"] == "human_review"
    assert routes["T3"] == "human_review"
