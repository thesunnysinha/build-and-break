#!/usr/bin/env python3
"""Validation command for the ticket-triage pipeline.

Checks that all required artifacts exist, are valid JSON/JSONL, are
internally consistent, and that evaluation metrics are computable.

Usage::

    python validate.py

Exit codes:
    0 — all checks passed.
    1 — one or more checks failed (details printed to stdout).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REQUIRED_FILES: list[str] = [
    "outputs/preprocessed_tickets.json",
    "outputs/routing_decisions.json",
    "outputs/triage_results.json",
    "outputs/prediction_comparison.json",
    "outputs/evaluation_report.json",
    "outputs/llm_calls.jsonl",
]

ALLOWED_ROUTES: frozenset[str] = frozenset({"auto_triage", "human_review"})

REQUIRED_EVAL_KEYS: list[str] = [
    "category_accuracy",
    "urgency_accuracy",
    "human_review_count",
    "auto_triage_count",
    "parse_failure_count",
]

errors: list[str] = []


def check(condition: bool, message: str) -> None:
    """Record a validation failure when ``condition`` is False.

    Args:
        condition: The assertion to evaluate.
        message: Human-readable description of what failed.
    """
    if not condition:
        errors.append(message)


def load_json(path: str) -> dict | list | None:
    """Parse a JSON file, recording a failure on error.

    Args:
        path: File path to parse.

    Returns:
        Parsed object, or ``None`` on failure.
    """
    try:
        return json.loads(Path(path).read_text())
    except Exception as exc:
        errors.append(f"Cannot parse {path}: {exc}")
        return None


def validate() -> None:
    """Run all validation checks, appending failures to ``errors``."""

    # 1. Required files must exist.
    for f in REQUIRED_FILES:
        check(Path(f).exists(), f"Missing required file: {f}")

    if errors:
        return  # Can't proceed without the files.

    # 2. Load label schema for downstream label validation.
    schema = load_json("label_schema.json")
    allowed_categories: set[str] = set(schema["categories"]) if schema else set()
    allowed_urgencies: set[str] = set(schema["urgency_levels"]) if schema else set()

    # 3. Preprocessed tickets — collect ticket IDs.
    preprocessed: list[dict] = load_json("outputs/preprocessed_tickets.json") or []
    preprocessed_ids: set[str] = {t["ticket_id"] for t in preprocessed}
    check(len(preprocessed_ids) > 0, "preprocessed_tickets.json contains no records.")

    # 4. Routing decisions must cover all preprocessed tickets.
    routing: list[dict] = load_json("outputs/routing_decisions.json") or []
    routing_ids: set[str] = {d["ticket_id"] for d in routing}
    missing: set[str] = preprocessed_ids - routing_ids
    check(not missing, f"Routing decisions missing tickets: {missing}")

    for d in routing:
        check(
            d["route"] in ALLOWED_ROUTES,
            f"Invalid route {d['route']!r} for ticket {d['ticket_id']}.",
        )

    # 5. Triage results: auto_triage → customer_reply, human_review → internal_note.
    triage: list[dict] = load_json("outputs/triage_results.json") or []
    for t in triage:
        tid: str = t["ticket_id"]
        route: str = t["route"]
        if route == "auto_triage":
            check(bool(t.get("customer_reply")), f"{tid}: auto_triage ticket missing customer_reply.")
        elif route == "human_review":
            check(bool(t.get("internal_note")), f"{tid}: human_review ticket missing internal_note.")

    # 6. Predicted labels must belong to the schema.
    for t in triage:
        check(
            t["predicted_category"] in allowed_categories or t["predicted_category"] == "unknown",
            f"{t['ticket_id']}: predicted_category {t['predicted_category']!r} not in schema.",
        )
        check(
            t["predicted_urgency"] in allowed_urgencies or t["predicted_urgency"] == "unknown",
            f"{t['ticket_id']}: predicted_urgency {t['predicted_urgency']!r} not in schema.",
        )

    # 7. Evaluation report has all required keys.
    eval_report: dict = load_json("outputs/evaluation_report.json") or {}
    for key in REQUIRED_EVAL_KEYS:
        check(key in eval_report, f"evaluation_report.json missing key: {key!r}.")

    # 8. llm_calls.jsonl — every line must be valid JSON with required fields.
    content: str = Path("outputs/llm_calls.jsonl").read_text().strip()
    lines: list[str] = content.splitlines() if content else []
    check(len(lines) > 0, "llm_calls.jsonl is empty.")
    for i, line in enumerate(lines, start=1):
        try:
            obj: dict = json.loads(line)
            for field in ("ticket_id", "stage", "model", "provider"):
                check(field in obj, f"llm_calls.jsonl line {i} missing field: {field!r}.")
        except json.JSONDecodeError as exc:
            errors.append(f"llm_calls.jsonl line {i} invalid JSON: {exc}")


if __name__ == "__main__":
    validate()
    if errors:
        print("VALIDATION FAILED:")
        for err in errors:
            print(f"  x {err}")
        sys.exit(1)
    else:
        print("VALIDATION PASSED: all checks OK")
        sys.exit(0)
