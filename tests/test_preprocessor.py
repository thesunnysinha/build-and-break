"""Unit tests for the text preprocessing stage."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.preprocessor import clean_text, preprocess_tickets
from schema import PreprocessedTicket, TicketInput


def test_clean_text_strips_whitespace() -> None:
    assert clean_text("  hello   world  ") == "hello world"


def test_clean_text_normalizes_repeated_punctuation() -> None:
    assert clean_text("hello!!!") == "hello!"


def test_clean_text_preserves_casing() -> None:
    assert clean_text("Hello World") == "Hello World"


def test_preprocess_tickets_output_shape() -> None:
    tickets = [TicketInput(ticket_id="T1", customer_message="  My   account is broken!!! ")]
    result = preprocess_tickets(tickets)
    assert len(result) == 1
    pt = result[0]
    assert isinstance(pt, PreprocessedTicket)
    assert pt.ticket_id == "T1"
    assert pt.original_text == "  My   account is broken!!! "
    assert pt.cleaned_text == "My account is broken!"
    assert pt.char_count == len(pt.cleaned_text)
    assert pt.word_count == 4
