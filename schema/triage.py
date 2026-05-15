"""Schema for the final triage result per ticket."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class TriageResult(BaseModel):
    """Final per-ticket output saved to triage_results.json."""

    ticket_id: str = Field(..., description="Ticket identifier.")
    predicted_category: str = Field(..., description="Category assigned by the classifier.")
    predicted_urgency: str = Field(..., description="Urgency level assigned by the classifier.")
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Classifier confidence at decision time."
    )
    route: str = Field(..., description="'auto_triage' or 'human_review'.")
    customer_reply: Optional[str] = Field(
        default=None,
        description="Draft reply for auto-triaged tickets. Null for human_review tickets.",
    )
    internal_note: Optional[str] = Field(
        default=None,
        description="Escalation note for human_review tickets. Null for auto_triage tickets.",
    )
