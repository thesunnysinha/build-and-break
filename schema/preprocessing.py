"""Schema for the text preprocessing stage output."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PreprocessedTicket(BaseModel):
    """Cleaned ticket record saved to preprocessed_tickets.json."""

    ticket_id: str = Field(..., description="Matches the source TicketInput.ticket_id.")
    original_text: str = Field(..., description="Unmodified customer message.")
    cleaned_text: str = Field(..., description="Whitespace-normalised, punctuation-collapsed text.")
    char_count: int = Field(..., ge=0, description="Character count of cleaned_text.")
    word_count: int = Field(..., ge=0, description="Whitespace-split word count of cleaned_text.")
