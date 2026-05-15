"""CLI entry point for the ticket-triage pipeline.

Wires all pipeline stages in order and prints progress for each stage.
Prefer running via ``python run.py`` which handles ``.env`` loading and
dependency installation first.

Usage::

    python main.py
    python main.py --tickets tickets.json --schema label_schema.json
    python main.py --single-call
    python main.py --output-dir custom_outputs --model gpt-4.1-mini
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import typer

from client import build_client, LLMClient
from pipeline.classifier import classify_all
from pipeline.evaluator import (
    build_comparison,
    build_confusion_summary,
    compute_metrics,
    run_trulens_feedback,
    save_json,
)
from pipeline.llm_logger import save_llm_logs, total_tokens
from pipeline.loader import load_config, load_label_schema, load_tickets
from pipeline.preprocessor import preprocess_tickets, save_preprocessed
from pipeline.responder import build_triage_results
from pipeline.router import route_all, save_routing_decisions
from schema import LLMCallLog

app = typer.Typer(add_completion=False, help="AI-powered customer support ticket triage pipeline.")


@app.command()
def run(
    tickets: str = typer.Option(
        "tickets.json", "--tickets", help="Path to tickets JSON file."
    ),
    schema: str = typer.Option(
        "label_schema.json", "--schema", help="Path to label schema JSON file."
    ),
    config_file: str = typer.Option(
        "config.yaml", "--config", help="Path to config YAML file."
    ),
    output_dir: Optional[str] = typer.Option(
        None, "--output-dir", help="Override the output directory from config."
    ),
    model: Optional[str] = typer.Option(
        None, "--model", help="Override the LLM model from config, e.g. 'gpt-4.1'."
    ),
    single_call: bool = typer.Option(
        False, "--single-call", help="Combine classification + reply in one LLM call."
    ),
) -> None:
    """Run the full ticket triage pipeline end-to-end."""

    # -------------------------------------------------------------------------
    # INIT
    # -------------------------------------------------------------------------
    typer.echo("Stage: INIT")
    cfg: dict = load_config(config_file)

    if output_dir:
        cfg["output_dir"] = output_dir
    if single_call:
        cfg["single_call_mode"] = True
    if model:
        cfg["model"] = model
    # Env vars override config.yaml (but CLI flag takes highest precedence above)
    if not model and os.environ.get("LLM_MODEL"):
        cfg["model"] = os.environ["LLM_MODEL"]
    if os.environ.get("LLM_PROVIDER"):
        cfg["provider"] = os.environ["LLM_PROVIDER"]

    out: str = cfg["output_dir"]
    Path(out).mkdir(parents=True, exist_ok=True)

    api_key: str = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        typer.echo(
            "ERROR: OPENAI_API_KEY not set. Use 'python run.py' or export the variable.",
            err=True,
        )
        raise typer.Exit(1)

    client: LLMClient = build_client(
        provider=cfg.get("provider", "openai"),
        api_key=api_key,
        model=cfg["model"],
    )
    typer.echo(f"  Provider: {client.provider_name}  Model: {client.model_name}")

    # -------------------------------------------------------------------------
    # INPUTS_LOADED
    # -------------------------------------------------------------------------
    typer.echo("Stage: INPUTS_LOADED")
    all_tickets = load_tickets(tickets)
    label_schema = load_label_schema(schema)
    typer.echo(f"  {len(all_tickets)} tickets, {len(label_schema.categories)} categories")

    # -------------------------------------------------------------------------
    # TEXT_PREPROCESSED
    # -------------------------------------------------------------------------
    typer.echo("Stage: TEXT_PREPROCESSED")
    preprocessed = preprocess_tickets(all_tickets)
    save_preprocessed(preprocessed, f"{out}/preprocessed_tickets.json")
    typer.echo(f"  Saved {out}/preprocessed_tickets.json")

    # -------------------------------------------------------------------------
    # MODEL_PROMPTED → STRUCTURED_OUTPUT_PARSED
    # -------------------------------------------------------------------------
    typer.echo("Stage: MODEL_PROMPTED → STRUCTURED_OUTPUT_PARSED")
    classifications, call_logs = classify_all(
        preprocessed,
        label_schema,
        client,
        single_call_mode=cfg.get("single_call_mode", False),
        max_retries=cfg.get("max_retries", 1),
        output_dir=out,
    )
    parse_failures: int = sum(1 for v in classifications.values() if v is None)
    typer.echo(f"  Classified {len(classifications)} tickets, {parse_failures} parse failures")

    # -------------------------------------------------------------------------
    # CONFIDENCE_CHECKED → ROUTED
    # -------------------------------------------------------------------------
    typer.echo("Stage: CONFIDENCE_CHECKED → ROUTED")
    routing_decisions = route_all(classifications, threshold=cfg["confidence_threshold"])
    save_routing_decisions(routing_decisions, f"{out}/routing_decisions.json")
    human_count: int = sum(1 for d in routing_decisions if d.route == "human_review")
    auto_count: int = sum(1 for d in routing_decisions if d.route == "auto_triage")
    typer.echo(f"  auto_triage={auto_count}  human_review={human_count}")

    # -------------------------------------------------------------------------
    # RESPONSE_GENERATED
    # -------------------------------------------------------------------------
    typer.echo("Stage: RESPONSE_GENERATED")
    tickets_text: dict[str, str] = {t.ticket_id: t.cleaned_text for t in preprocessed}
    triage_results = build_triage_results(
        tickets_text,
        classifications,
        routing_decisions,
        client,
        single_call_mode=cfg.get("single_call_mode", False),
        log_collector=call_logs,
        output_dir=out,
    )

    # -------------------------------------------------------------------------
    # RESULTS_SAVED
    # -------------------------------------------------------------------------
    typer.echo("Stage: RESULTS_SAVED")
    save_json(triage_results, f"{out}/triage_results.json")
    save_llm_logs(call_logs, f"{out}/llm_calls.jsonl")
    token_summary: dict[str, int] = total_tokens(call_logs)
    typer.echo(
        f"  Saved triage_results.json + llm_calls.jsonl  "
        f"(total={token_summary['total_tokens']} tokens  "
        f"in={token_summary['input_tokens']} out={token_summary['output_tokens']})"
    )

    # -------------------------------------------------------------------------
    # EVALUATION_COMPUTED
    # -------------------------------------------------------------------------
    typer.echo("Stage: EVALUATION_COMPUTED")
    comparisons = build_comparison(all_tickets, classifications, routing_decisions)
    eval_report = compute_metrics(all_tickets, classifications, routing_decisions)
    confusion: dict = build_confusion_summary(comparisons)

    trulens_result = run_trulens_feedback(triage_results, all_tickets)
    if trulens_result:
        eval_report.trulens_feedback = trulens_result
        typer.echo(f"  TruLens feedback: {trulens_result}")

    save_json(eval_report, f"{out}/evaluation_report.json")
    save_json(comparisons, f"{out}/prediction_comparison.json")
    save_json(confusion, f"{out}/confusion_summary.json")
    typer.echo(
        f"  category_accuracy={eval_report.category_accuracy}  "
        f"urgency_accuracy={eval_report.urgency_accuracy}"
    )

    # -------------------------------------------------------------------------
    # VALIDATION_COMPLETED
    # -------------------------------------------------------------------------
    typer.echo("Stage: VALIDATION_COMPLETED")
    typer.echo("Pipeline complete. Run: python validate.py")


if __name__ == "__main__":
    app()
