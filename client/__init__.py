"""
client — LLM provider abstraction layer.

Public API::

    from client import build_client, LLMClient

    llm = build_client(provider="openai", api_key="sk-...", model="gpt-4.1")
    response = llm.complete([{"role": "user", "content": "Hello"}])

Adding a new provider
---------------------
1. Create ``client/<provider>.py`` subclassing :class:`client.base.LLMClient`.
2. Add an ``elif provider == "<name>"`` branch in :func:`build_client`.
"""

from __future__ import annotations

from client.base import LLMClient
from client.openai import OpenAIClient


def build_client(provider: str, api_key: str, model: str) -> LLMClient:
    """Instantiate the correct LLMClient for ``provider``.

    Args:
        provider: Provider slug, e.g. ``'openai'``. Case-sensitive.
        api_key: API key for the chosen provider.
        model: Model identifier, e.g. ``'gpt-4.1'``.

    Returns:
        A concrete :class:`LLMClient` instance.

    Raises:
        ValueError: When ``provider`` is not recognised.
    """
    if provider == "openai":
        return OpenAIClient(api_key=api_key, model=model)

    raise ValueError(
        f"Unknown provider: {provider!r}. "
        "Supported providers: ['openai']. "
        "Add a new subclass in client/ to extend."
    )


__all__ = ["LLMClient", "OpenAIClient", "build_client"]
