"""Stage: CONFIDENCE_CHECKED → ROUTED.

Deterministic routing — no LLM involved. Three conditions send a ticket
to human_review (evaluated in this order):

1. Classification is ``None`` (parse failure or model refusal).
2. The model's own ``needs_human_review`` flag is ``True``.
3. ``confidence < threshold`` (default 0.65, configurable in config.yaml).

Only when all three pass does a ticket reach auto_triage.
"""

from __future__ import annotations

import json
from pathlib import Path

from schema import ClassificationOutput, RoutingDecision


def route_ticket(
    ticket_id: str,
    classification: ClassificationOutput | None,
    threshold: float,
) -> RoutingDecision:
    """Compute the routing decision for a single ticket.

    Args:
        ticket_id: Ticket identifier.
        classification: Parsed classification, or ``None`` on parse failure.
        threshold: Minimum confidence required for auto_triage (inclusive).

    Returns:
        :class:`RoutingDecision` with the chosen route and a human-readable reason.
    """
    if classification is None:
        return RoutingDecision(
            ticket_id=ticket_id,
            route="human_review",
            confidence=0.0,
            routing_reason="Parse failure or model refusal — escalated for human review.",
        )

    if classification.needs_human_review:
        return RoutingDecision(
            ticket_id=ticket_id,
            route="human_review",
            confidence=classification.confidence,
            routing_reason="Model flagged needs_human_review=True.",
        )

    if classification.confidence < threshold:
        return RoutingDecision(
            ticket_id=ticket_id,
            route="human_review",
            confidence=classification.confidence,
            routing_reason=(
                f"Confidence {classification.confidence:.2f} is below "
                f"threshold {threshold:.2f}."
            ),
        )

    return RoutingDecision(
        ticket_id=ticket_id,
        route="auto_triage",
        confidence=classification.confidence,
        routing_reason=(
            f"Confidence {classification.confidence:.2f} meets "
            f"threshold {threshold:.2f}."
        ),
    )


def route_all(
    classifications: dict[str, ClassificationOutput | None],
    threshold: float,
) -> list[RoutingDecision]:
    """Route every ticket in ``classifications``.

    Args:
        classifications: Mapping of ticket_id → classification result (or None).
        threshold: Confidence threshold for auto_triage.

    Returns:
        List of routing decisions in the same order as the input dict.
    """
    return [
        route_ticket(ticket_id, cls, threshold)
        for ticket_id, cls in classifications.items()
    ]


def save_routing_decisions(decisions: list[RoutingDecision], output_path: str) -> None:
    """Serialise routing decisions to JSON.

    Args:
        decisions: List of routing decision records.
        output_path: Destination path. Parent directories are created.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(
        json.dumps([d.model_dump() for d in decisions], indent=2)
    )
