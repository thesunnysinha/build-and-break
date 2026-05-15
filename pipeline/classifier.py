"""Stage: MODEL_PROMPTED → STRUCTURED_OUTPUT_PARSED.

Calls the LLM via the abstract :class:`client.LLMClient`. Prompts are
loaded from :mod:`prompts.classification` so they can be tuned independently.

Recovery path for malformed output:
1. Call ``parse_structured`` with the Pydantic response model.
2. On failure, retry once with the strict prompt variant.
3. On second failure, log a PARSE_FAILURE record and return ``None``.
   The router sends ``None`` tickets to human_review automatically.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from client import LLMClient
from prompts.classification import build_classification_messages
from schema import (
    ClassificationOutput,
    ClassificationOutputWithReply,
    LabelSchema,
    LLMCallLog,
    PreprocessedTicket,
)
from telemetry import tracer


def _prompt_hash(messages: list[dict[str, str]]) -> str:
    """Return the first 16 hex chars of SHA-256 over all message content."""
    combined: str = "".join(m.get("content", "") for m in messages)
    return hashlib.sha256(combined.encode()).hexdigest()[:16]


def classify_ticket(
    ticket: PreprocessedTicket,
    schema: LabelSchema,
    client: LLMClient,
    single_call_mode: bool,
    max_retries: int,
    log_collector: list[LLMCallLog],
    output_dir: str,
) -> ClassificationOutput | ClassificationOutputWithReply | None:
    """Classify a single ticket with retry on parse failure.

    Args:
        ticket: Preprocessed ticket to classify.
        schema: Label schema used to validate output categories.
        client: Abstract LLM client (provider-agnostic).
        single_call_mode: Whether to request draft reply in the same call.
        max_retries: Additional attempts after the first failure (usually 1).
        log_collector: Appended with one :class:`LLMCallLog` per attempt.
        output_dir: Base directory for artifact paths in log records.

    Returns:
        Parsed classification on success, ``None`` on unrecoverable failure.
    """
    ResponseModel = ClassificationOutputWithReply if single_call_mode else ClassificationOutput

    for attempt in range(max_retries + 1):
        strict: bool = attempt > 0
        messages: list[dict[str, str]] = build_classification_messages(
            ticket, schema, single_call_mode=single_call_mode, strict=strict
        )
        ts: str = datetime.now(timezone.utc).isoformat()
        artifact: str = (
            f"{output_dir}/raw_classification_{ticket.ticket_id}_attempt{attempt}.json"
        )

        with tracer.start_as_current_span("llm.classify") as span:
            span.set_attribute("ticket_id", ticket.ticket_id)
            span.set_attribute("model", client.model_name)
            span.set_attribute("attempt", attempt)

            try:
                parsed, llm_resp = client.parse_structured(messages, ResponseModel)

                span.set_attribute("input_tokens", llm_resp.input_tokens)
                span.set_attribute("output_tokens", llm_resp.output_tokens)

                if parsed.category not in schema.categories:
                    raise ValueError(f"Invalid category: {parsed.category!r}")
                if parsed.urgency not in schema.urgency_levels:
                    raise ValueError(f"Invalid urgency: {parsed.urgency!r}")

                # Save raw model output to disk as required by spec.
                Path(artifact).parent.mkdir(parents=True, exist_ok=True)
                Path(artifact).write_text(
                    json.dumps(parsed.model_dump(), indent=2)
                )

                log_collector.append(
                    LLMCallLog(
                        stage="classification",
                        ticket_id=ticket.ticket_id,
                        timestamp=ts,
                        provider=client.provider_name,
                        model=client.model_name,
                        prompt_hash=_prompt_hash(messages),
                        output_artifact=artifact,
                        input_tokens=llm_resp.input_tokens,
                        output_tokens=llm_resp.output_tokens,
                    )
                )
                return parsed

            except Exception:
                if attempt == max_retries:
                    log_collector.append(
                        LLMCallLog(
                            stage="classification",
                            ticket_id=ticket.ticket_id,
                            timestamp=ts,
                            provider=client.provider_name,
                            model=client.model_name,
                            prompt_hash=_prompt_hash(messages),
                            output_artifact=f"{output_dir}/PARSE_FAILURE_{ticket.ticket_id}.json",
                        )
                    )
                    return None

    return None


def classify_all(
    tickets: list[PreprocessedTicket],
    schema: LabelSchema,
    client: LLMClient,
    single_call_mode: bool,
    max_retries: int,
    output_dir: str,
) -> tuple[dict[str, ClassificationOutput | None], list[LLMCallLog]]:
    """Classify every ticket and collect LLM call logs.

    Args:
        tickets: All preprocessed tickets.
        schema: Label schema for output validation.
        client: LLM client instance.
        single_call_mode: Whether to combine classify + reply in one call.
        max_retries: Retry budget per ticket.
        output_dir: Base path for artifact file references in logs.

    Returns:
        Tuple of (``{ticket_id: result_or_None}``, list of LLM call logs).
    """
    logs: list[LLMCallLog] = []
    results: dict[str, ClassificationOutput | None] = {}
    for ticket in tickets:
        results[ticket.ticket_id] = classify_ticket(
            ticket, schema, client, single_call_mode, max_retries, logs, output_dir
        )
    return results, logs
