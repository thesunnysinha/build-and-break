"""Schemas for the LLM classification structured output."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, field_validator


class ClassificationOutput(BaseModel):
    """Structured JSON the model must return for each ticket (two-call mode)."""

    category: str = Field(
        ..., description="Predicted category. Must be one of the values in label_schema.json."
    )
    urgency: str = Field(
        ..., description="Predicted urgency level. Must be one of the values in label_schema.json."
    )
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Model's confidence in its prediction (0.0–1.0)."
    )
    reasoning_summary: str = Field(
        ..., min_length=1, description="Short plain-language explanation of the classification."
    )
    needs_human_review: bool = Field(
        ...,
        description=(
            "True if the model itself recommends human review. "
            "Deterministic confidence routing may also force human_review independently."
        ),
    )

    @field_validator("confidence", mode="after")
    @classmethod
    def round_confidence(cls, v: float) -> float:
        """Round to 4 d.p. to prevent floating-point noise in downstream comparisons."""
        return round(v, 4)


class ClassificationOutputWithReply(ClassificationOutput):
    """Single-call mode: classification + draft reply returned in one LLM call."""

    draft_reply: Optional[str] = Field(
        default=None,
        description=(
            "Draft customer reply generated in the same call as the classification. "
            "Only populated in single_call_mode. Reused by the responder to avoid a second call."
        ),
    )
