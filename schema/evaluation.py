"""Schemas for evaluation metrics and per-ticket prediction comparisons."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class PredictionComparison(BaseModel):
    """Per-ticket ground-truth vs prediction comparison saved to prediction_comparison.json."""

    ticket_id: str = Field(..., description="Ticket identifier.")
    expected_category: Optional[str] = Field(
        default=None, description="Ground-truth category. None if ticket had no label."
    )
    predicted_category: str = Field(..., description="Model-predicted category.")
    category_correct: bool = Field(
        ..., description="True when predicted_category == expected_category."
    )
    expected_urgency: Optional[str] = Field(
        default=None, description="Ground-truth urgency. None if ticket had no label."
    )
    predicted_urgency: str = Field(..., description="Model-predicted urgency level.")
    urgency_correct: bool = Field(
        ..., description="True when predicted_urgency == expected_urgency."
    )
    route: str = Field(..., description="Routing decision for this ticket.")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Classifier confidence score.")


class EvaluationReport(BaseModel):
    """Aggregate evaluation metrics saved to evaluation_report.json."""

    total_tickets: int = Field(..., ge=0, description="Total number of tickets processed.")
    category_accuracy: float = Field(
        ..., ge=0.0, le=1.0, description="Fraction of correctly predicted categories."
    )
    urgency_accuracy: float = Field(
        ..., ge=0.0, le=1.0, description="Fraction of correctly predicted urgency levels."
    )
    human_review_count: int = Field(..., ge=0, description="Tickets routed to human_review.")
    auto_triage_count: int = Field(..., ge=0, description="Tickets routed to auto_triage.")
    parse_failure_count: int = Field(
        ..., ge=0, description="Tickets where classification parsing failed entirely."
    )
    tickets_with_expected_labels: int = Field(
        ..., ge=0, description="Tickets that had both expected_category and expected_urgency."
    )
    trulens_feedback: Optional[dict] = Field(
        default=None,
        description="TruLens answer-relevance feedback scores keyed by ticket_id. Null if disabled.",
    )
