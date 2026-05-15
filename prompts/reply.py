"""Prompt builders for the reply generation stage."""

from __future__ import annotations

from schema import ClassificationOutput


SYSTEM_PROMPT = (
    "You are a helpful customer support agent. Write a professional, empathetic reply. "
    "2-4 sentences. Acknowledge the issue. Do not invent account-specific facts. "
    "Do not list specific document types, procedural steps, or requirements. "
    "Do not promise actions not supported by the ticket content."
)


def build_reply_messages(
    ticket_text: str,
    classification: ClassificationOutput,
) -> list[dict[str, str]]:
    """Build the message list for a reply-generation LLM call.

    Args:
        ticket_text: Cleaned customer message text.
        classification: Classification output used to guide reply tone and focus.

    Returns:
        OpenAI-style message list ready to pass to the LLM client.
    """
    user: str = (
        f"Ticket category: {classification.category}\n"
        f"Urgency: {classification.urgency}\n"
        f"Customer message: {ticket_text}\n\n"
        "Write a short draft reply to the customer."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
