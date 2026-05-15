"""Stage: INIT → INPUTS_LOADED.

Loads tickets, label schema, and optional config from disk.
All paths are accepted as CLI arguments so the evaluator can
swap in fixture files without modifying code.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from schema import LabelSchema, TicketInput


def load_tickets(path: str) -> list[TicketInput]:
    """Load and validate tickets from a JSON file.

    Args:
        path: Path to tickets JSON (array of ticket objects).

    Returns:
        List of validated :class:`TicketInput` instances.

    Raises:
        FileNotFoundError: When ``path`` does not exist.
        ValidationError: When any ticket record fails schema validation.
    """
    data: list[dict] = json.loads(Path(path).read_text())
    return [TicketInput.model_validate(t) for t in data]


def load_label_schema(path: str) -> LabelSchema:
    """Load and validate the label schema from a JSON file.

    Args:
        path: Path to label_schema.json.

    Returns:
        Validated :class:`LabelSchema` instance.
    """
    data: dict = json.loads(Path(path).read_text())
    return LabelSchema.model_validate(data)


def load_config(path: str = "config.yaml") -> dict:
    """Load pipeline config from YAML, falling back to safe defaults.

    Args:
        path: Path to config.yaml. When absent the defaults below are used.

    Returns:
        Config dictionary with keys: model, provider, confidence_threshold,
        output_dir, single_call_mode, max_retries.
    """
    defaults: dict = {
        "model": "gpt-4.1",
        "provider": "openai",
        "confidence_threshold": 0.65,
        "output_dir": "outputs",
        "single_call_mode": False,
        "max_retries": 1,
    }
    if not Path(path).exists():
        return defaults
    loaded: dict = yaml.safe_load(Path(path).read_text()) or {}
    return {**defaults, **loaded}
