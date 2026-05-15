"""Stage: RESPONSE_GENERATED.

- auto_triage  → LLM reply via :mod:`prompts.reply`.
- human_review → deterministic internal escalation note (no LLM call).

In single_call_mode the draft_reply from the classification step is reused,
saving a second LLM call for auto_triage tickets.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path

from client import LLMClient
from prompts.reply import build_reply_messages
from schema import (
    ClassificationOutput,
    ClassificationOutputWithReply,
    LLMCallLog,
    RoutingDecision,
    TriageResult,
)
from telemetry import tracer


def _prompt_hash(messages: list[dict[str, str]]) -> str:
    """Return the first 16 hex chars of SHA-256 over all message content."""
    combined: str = "".join(m.get("content", "") for m in messages)
    return hashlib.sha256(combined.encode()).hexdigest()[:16]


def _generate_customer_reply(
    ticket_text: str,
    classification: ClassificationOutput,
    client: LLMClient,
    ticket_id: str,
    log_collector: list[LLMCallLog],
    output_dir: str,
) -> str:
    """Generate a draft customer reply via the LLM.

    Args:
        ticket_text: Cleaned customer message.
        classification: Used to inject category/urgency context into the prompt.
        client: Abstract LLM client.
        ticket_id: Used for OTEL span attributes and artifact naming.
        log_collector: Appended with one :class:`LLMCallLog` record.
        output_dir: Base dir for the artifact path in the log record.

    Returns:
        Draft reply string.
    """
    messages: list[dict[str, str]] = build_reply_messages(ticket_text, classification)
    ts: str = datetime.now(timezone.utc).isoformat()

    with tracer.start_as_current_span("llm.reply") as span:
        span.set_attribute("ticket_id", ticket_id)
        span.set_attribute("model", client.model_name)

        llm_resp = client.complete(messages, max_tokens=200)

        span.set_attribute("input_tokens", llm_resp.input_tokens)
        span.set_attribute("output_tokens", llm_resp.output_tokens)

    reply_path: str = f"{output_dir}/reply_{ticket_id}.txt"
    Path(reply_path).parent.mkdir(parents=True, exist_ok=True)
    Path(reply_path).write_text(llm_resp.content)

    log_collector.append(
        LLMCallLog(
            stage="reply_generation",
            ticket_id=ticket_id,
            timestamp=ts,
            provider=client.provider_name,
            model=client.model_name,
            prompt_hash=_prompt_hash(messages),
            output_artifact=reply_path,
            input_tokens=llm_resp.input_tokens,
            output_tokens=llm_resp.output_tokens,
        )
    )
    return llm_resp.content


def _build_internal_note(
    ticket_id: str,
    routing_reason: str,
    classification: ClassificationOutput | None,
) -> str:
    """Build a deterministic escalation note for human_review tickets.

    Args:
        ticket_id: Ticket identifier.
        routing_reason: Reason string from the routing decision.
        classification: Classifier output, or ``None`` on parse failure.

    Returns:
        Internal note string for the support agent.
    """
    if classification is None:
        return (
            f"Ticket {ticket_id} escalated: classification parse failure. "
            "Manual review required."
        )
    return (
        f"Ticket {ticket_id} escalated for human review. "
        f"Routing reason: {routing_reason} "
        f"Predicted: category={classification.category}, "
        f"urgency={classification.urgency}, "
        f"confidence={classification.confidence:.2f}."
    )


def build_triage_results(
    tickets_text: dict[str, str],
    classifications: dict[str, ClassificationOutput | None],
    routing_decisions: list[RoutingDecision],
    client: LLMClient,
    single_call_mode: bool,
    log_collector: list[LLMCallLog],
    output_dir: str,
) -> list[TriageResult]:
    """Build the final triage result for every ticket.

    Args:
        tickets_text: Mapping of ticket_id → cleaned_text.
        classifications: Mapping of ticket_id → classification (or None).
        routing_decisions: Routing decision for every ticket.
        client: LLM client for reply generation.
        single_call_mode: When True, reuse draft_reply from classification.
        log_collector: Appended with reply-generation log records.
        output_dir: Base directory for artifact paths.

    Returns:
        List of :class:`TriageResult` records.
    """
    routing_map: dict[str, RoutingDecision] = {d.ticket_id: d for d in routing_decisions}
    results: list[TriageResult] = []

    for ticket_id, cls in classifications.items():
        routing: RoutingDecision = routing_map[ticket_id]
        customer_reply: str | None = None
        internal_note: str | None = None

        if routing.route == "auto_triage":
            if (
                single_call_mode
                and isinstance(cls, ClassificationOutputWithReply)
                and cls.draft_reply
            ):
                customer_reply = cls.draft_reply
            else:
                customer_reply = _generate_customer_reply(
                    tickets_text[ticket_id], cls, client,
                    ticket_id, log_collector, output_dir,
                )
        else:
            internal_note = _build_internal_note(ticket_id, routing.routing_reason, cls)

        results.append(
            TriageResult(
                ticket_id=ticket_id,
                predicted_category=cls.category if cls else "unknown",
                predicted_urgency=cls.urgency if cls else "unknown",
                confidence=cls.confidence if cls else 0.0,
                route=routing.route,
                customer_reply=customer_reply,
                internal_note=internal_note,
            )
        )

    return results
