"""Input schemas: raw tickets and the label schema loaded from disk."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class TicketInput(BaseModel):
    """A single customer support ticket as loaded from tickets.json."""

    ticket_id: str = Field(..., description="Unique ticket identifier, e.g. 'T1'.")
    customer_message: str = Field(..., min_length=1, description="Raw customer message text.")
    expected_category: Optional[str] = Field(
        default=None, description="Ground-truth category for evaluation (may be absent)."
    )
    expected_urgency: Optional[str] = Field(
        default=None, description="Ground-truth urgency for evaluation (may be absent)."
    )


class LabelSchema(BaseModel):
    """Allowed classification labels loaded from label_schema.json."""

    categories: list[str] = Field(..., min_length=1, description="Allowed ticket categories.")
    urgency_levels: list[str] = Field(..., min_length=1, description="Allowed urgency levels.")
