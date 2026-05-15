"""Schema for deterministic confidence-based routing decisions."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class RoutingDecision(BaseModel):
    """One routing record per ticket saved to routing_decisions.json."""

    ticket_id: str = Field(..., description="Ticket identifier.")
    route: Literal["auto_triage", "human_review"] = Field(
        ..., description="Routing outcome: handled automatically or escalated."
    )
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Confidence score at the time of routing."
    )
    routing_reason: str = Field(
        ..., min_length=1, description="Human-readable explanation of why this route was chosen."
    )
