"""Prompt builders for the classification stage.

Keeping prompts separate from pipeline logic makes them easy to
iterate on without touching orchestration code.
"""

from __future__ import annotations

from schema import LabelSchema, PreprocessedTicket


SYSTEM_PROMPT = (
    "You are a customer support triage specialist. "
    "Classify the ticket and return ONLY valid JSON matching the schema. "
    "No markdown, no code blocks, no extra text."
)

SYSTEM_PROMPT_STRICT = (
    "You are a customer support triage specialist. "
    "Return ONLY a JSON object. No explanation, no markdown, no code blocks."
)


def build_classification_messages(
    ticket: PreprocessedTicket,
    schema: LabelSchema,
    single_call_mode: bool = False,
    strict: bool = False,
) -> list[dict[str, str]]:
    """Build the message list for a classification LLM call.

    Args:
        ticket: Preprocessed ticket to classify.
        schema: Allowed categories and urgency levels injected into the prompt.
        single_call_mode: When True, ask the model to also produce a draft reply.
        strict: When True, use the stricter retry-mode system prompt.

    Returns:
        OpenAI-style message list ready to pass to the LLM client.
    """
    system: str = SYSTEM_PROMPT_STRICT if strict else SYSTEM_PROMPT

    categories_str: str = ", ".join(schema.categories)
    urgencies_str: str = ", ".join(schema.urgency_levels)

    reply_instruction: str = ""
    if single_call_mode:
        reply_instruction = (
            "\nAlso include a `draft_reply` field: a 2-4 sentence draft customer reply "
            "acknowledging the issue. Do not invent account-specific facts."
        )

    user: str = (
        f"Classify this support ticket.\n\n"
        f"Ticket: {ticket.cleaned_text}\n\n"
        f"Allowed categories: {categories_str}\n"
        f"Allowed urgency levels: {urgencies_str}\n"
        f"Return JSON with keys: category, urgency, confidence (0.0-1.0), "
        f"reasoning_summary, needs_human_review (bool).{reply_instruction}"
    )

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
