"""LLM call logging utilities.

Writes one JSONL record per LLM call to llm_calls.jsonl.
Token usage is tracked per-call and summarised across the full run.
"""

from __future__ import annotations

import json
from pathlib import Path

from schema import LLMCallLog


def save_llm_logs(logs: list[LLMCallLog], output_path: str) -> None:
    """Write LLM call records to a JSONL file (one JSON object per line).

    Args:
        logs: List of LLM call log records.
        output_path: Destination path. Parent directories are created.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for log in logs:
            f.write(json.dumps(log.model_dump()) + "\n")


def total_tokens(logs: list[LLMCallLog]) -> dict[str, int]:
    """Compute aggregate token usage across all LLM calls in the run.

    Args:
        logs: All LLM call log records from the pipeline run.

    Returns:
        Dict with keys ``input_tokens``, ``output_tokens``, ``total_tokens``.
    """
    input_total: int = sum(log.input_tokens for log in logs)
    output_total: int = sum(log.output_tokens for log in logs)
    return {
        "input_tokens": input_total,
        "output_tokens": output_total,
        "total_tokens": input_total + output_total,
    }
