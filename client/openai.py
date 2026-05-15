"""OpenAI provider implementation of LLMClient.

Uses ``openai.chat.completions.parse`` for structured output and
``tiktoken`` to count prompt tokens locally before the API call.

Supported models (as of 2025):
    - gpt-4.1          (latest, recommended default)
    - gpt-4.1-mini     (faster / cheaper)
    - gpt-4o           (multimodal)
    - o3, o4-mini      (reasoning models)
"""

from __future__ import annotations

from typing import Type

import tiktoken
from openai import OpenAI
from pydantic import BaseModel

from client.base import LLMClient
from schema.logging import LLMResponse


class OpenAIClient(LLMClient):
    """LLMClient backed by the OpenAI Chat Completions API."""

    def __init__(self, api_key: str, model: str) -> None:
        """Initialise the client and pre-load the tiktoken encoder.

        Args:
            api_key: OpenAI API key.
            model: Model identifier, e.g. ``'gpt-4.1'``.
        """
        self._client: OpenAI = OpenAI(api_key=api_key)
        self._model: str = model
        try:
            self._encoder = tiktoken.encoding_for_model(model)
        except KeyError:
            # Fall back for models not yet in the tiktoken registry.
            self._encoder = tiktoken.get_encoding("cl100k_base")

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def provider_name(self) -> str:
        return "openai"

    def count_tokens(self, text: str) -> int:
        """Count tokens in ``text`` using the model's tiktoken encoder.

        Args:
            text: Raw string to tokenise.

        Returns:
            Integer token count.
        """
        return len(self._encoder.encode(text))

    def parse_structured(
        self,
        messages: list[dict[str, str]],
        response_model: Type[BaseModel],
    ) -> tuple[BaseModel, LLMResponse]:
        """Call the API with ``response_format`` set to ``response_model``.

        Args:
            messages: Chat message list.
            response_model: Pydantic class the model must return.

        Returns:
            Tuple of (parsed Pydantic instance, LLMResponse).

        Raises:
            ValueError: When the model refuses or returns a null parse.
        """
        completion = self._client.chat.completions.parse(
            model=self._model,
            messages=messages,
            response_format=response_model,
        )
        msg = completion.choices[0].message
        usage = completion.usage

        if msg.refusal:
            raise ValueError(f"Model refused to answer: {msg.refusal}")
        if msg.parsed is None:
            raise ValueError("parse() returned None despite no refusal.")

        return msg.parsed, LLMResponse(
            content=msg.content or "",
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            model=self._model,
        )

    def complete(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 200,
    ) -> LLMResponse:
        """Plain-text completion call.

        Args:
            messages: Chat message list.
            max_tokens: Generation limit.

        Returns:
            LLMResponse with stripped text content and token counts.
        """
        response = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            max_tokens=max_tokens,
        )
        usage = response.usage
        return LLMResponse(
            content=response.choices[0].message.content.strip(),
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            model=self._model,
        )
