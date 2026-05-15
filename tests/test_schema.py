"""Unit tests for Pydantic schema validation."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).parent.parent))

from schema import ClassificationOutput, LabelSchema


def test_classification_output_valid() -> None:
    out = ClassificationOutput(
        category="billing",
        urgency="high",
        confidence=0.9,
        reasoning_summary="Funds not received",
        needs_human_review=False,
    )
    assert out.category == "billing"
    assert out.confidence == 0.9


def test_confidence_out_of_range_raises() -> None:
    with pytest.raises(ValidationError):
        ClassificationOutput(
            category="billing",
            urgency="high",
            confidence=1.5,
            reasoning_summary="x",
            needs_human_review=False,
        )


def test_confidence_rounded() -> None:
    out = ClassificationOutput(
        category="billing",
        urgency="high",
        confidence=0.123456789,
        reasoning_summary="x",
        needs_human_review=False,
    )
    assert out.confidence == round(0.123456789, 4)


def test_label_schema_parsed() -> None:
    schema = LabelSchema(categories=["billing", "other"], urgency_levels=["low", "high"])
    assert "billing" in schema.categories
    assert "high" in schema.urgency_levels


def test_label_schema_empty_raises() -> None:
    with pytest.raises(ValidationError):
        LabelSchema(categories=[], urgency_levels=["low"])
