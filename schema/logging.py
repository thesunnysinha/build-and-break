"""Schemas for LLM call metadata and response tracking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field


@dataclass
class LLMResponse:
    """Raw response from any LLM provider, with token usage."""

    content: str
    input_tokens: int
    output_tokens: int
    model: str


class LLMCallLog(BaseModel):
    """One JSONL record per LLM call written to llm_calls.jsonl."""

    stage: Literal["classification", "reply_generation"] = Field(
        ..., description="Pipeline stage that produced this call."
    )
    ticket_id: str = Field(..., description="Ticket this call was made for.")
    timestamp: str = Field(..., description="ISO-8601 UTC timestamp.")
    provider: str = Field(..., description="LLM provider name, e.g. 'openai'.")
    model: str = Field(..., description="Model identifier used for this call.")
    prompt_hash: str = Field(..., description="SHA-256 prefix of system+user prompt.")
    output_artifact: str = Field(..., description="Relative path to raw output file.")
    input_tokens: int = Field(default=0, ge=0, description="Prompt token count (from provider usage).")
    output_tokens: int = Field(default=0, ge=0, description="Completion token count.")
