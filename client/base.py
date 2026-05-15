"""Abstract base class for all LLM provider clients.

To add a new provider:
1. Subclass ``LLMClient``.
2. Implement all abstract methods.
3. Register the provider in ``client/__init__.py::build_client``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Type

from pydantic import BaseModel

if TYPE_CHECKING:
    from schema.logging import LLMResponse


class LLMClient(ABC):
    """Provider-agnostic interface for structured and plain-text completions."""

    @abstractmethod
    def parse_structured(
        self,
        messages: list[dict[str, str]],
        response_model: Type[BaseModel],
    ) -> tuple[BaseModel, "LLMResponse"]:
        """Make a structured completion call and return the parsed Pydantic object.

        Args:
            messages: OpenAI-style message list (role/content dicts).
            response_model: Pydantic model class the response must conform to.

        Returns:
            A tuple of (parsed model instance, LLMResponse with token counts).
        """
        ...

    @abstractmethod
    def complete(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 200,
    ) -> "LLMResponse":
        """Make a plain-text completion call.

        Args:
            messages: OpenAI-style message list.
            max_tokens: Maximum tokens to generate.

        Returns:
            LLMResponse containing the text content and token usage.
        """
        ...

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Model identifier string as passed to the provider API."""
        ...

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Short provider name used in logs, e.g. ``'openai'``."""
        ...
