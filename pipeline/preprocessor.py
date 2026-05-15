"""Stage: TEXT_PREPROCESSED.

Applies deterministic text cleaning to each ticket.
No LLM calls — output is fully reproducible.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from schema import PreprocessedTicket, TicketInput


def clean_text(text: str) -> str:
    """Normalise whitespace and collapse repeated punctuation.

    Preserves original casing — the LLM benefits from it.

    Args:
        text: Raw customer message string.

    Returns:
        Cleaned string with collapsed whitespace and punctuation.
    """
    text = re.sub(r"[ \t]+", " ", text).strip()
    text = re.sub(r"([!?.]){2,}", r"\1", text)
    return text


def preprocess_tickets(tickets: list[TicketInput]) -> list[PreprocessedTicket]:
    """Apply :func:`clean_text` to every ticket and compute length stats.

    Args:
        tickets: Raw validated ticket inputs.

    Returns:
        List of :class:`PreprocessedTicket` records in the same order.
    """
    result: list[PreprocessedTicket] = []
    for ticket in tickets:
        cleaned: str = clean_text(ticket.customer_message)
        result.append(
            PreprocessedTicket(
                ticket_id=ticket.ticket_id,
                original_text=ticket.customer_message,
                cleaned_text=cleaned,
                char_count=len(cleaned),
                word_count=len(cleaned.split()),
            )
        )
    return result


def save_preprocessed(tickets: list[PreprocessedTicket], output_path: str) -> None:
    """Serialise preprocessed tickets to JSON.

    Args:
        tickets: List of preprocessed ticket records.
        output_path: Destination file path. Parent directories are created.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(
        json.dumps([t.model_dump() for t in tickets], indent=2)
    )
