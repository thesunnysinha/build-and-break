# Ticket Triage Pipeline

A replayable, file-driven AI pipeline that classifies customer support tickets,
routes low-confidence cases to human review, generates draft replies, and
produces evaluation artifacts.

---

## Quick Start

```bash
# 1. Clone and enter the project
cd build-and-break

# 2. Create virtual environment (first time only)
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up environment
cp .env.sample .env
#    → edit .env and set OPENAI_API_KEY

# 5. Run the pipeline
python main.py --tickets tickets.json --schema label_schema.json

# 6. Validate all artifacts
python validate.py
```

> **Shortcut:** `python run.py` handles steps 2–5 automatically (creates `.venv`
> if missing, copies `.env.sample`, installs deps, then runs the pipeline).

---

## Project Structure

```
build-and-break/
├── tickets.json                 # Input tickets (swap for evaluator fixtures)
├── label_schema.json            # Allowed categories and urgency levels
│
├── schema/                      # Pydantic data models, one file per concern
│   ├── input.py                 # TicketInput, LabelSchema
│   ├── preprocessing.py         # PreprocessedTicket
│   ├── classification.py        # ClassificationOutput, ClassificationOutputWithReply
│   ├── routing.py               # RoutingDecision
│   ├── triage.py                # TriageResult
│   ├── logging.py               # LLMCallLog, LLMResponse
│   └── evaluation.py            # PredictionComparison, EvaluationReport
│
├── client/                      # Abstract LLM client + provider implementations
│   ├── base.py                  # LLMClient ABC
│   ├── openai.py                # OpenAIClient (tiktoken token counting)
│   └── __init__.py              # build_client() factory
│
├── prompts/                     # Prompt builders, separated from pipeline logic
│   ├── classification.py        # build_classification_messages()
│   └── reply.py                 # build_reply_messages()
│
├── pipeline/                    # One module per stage
│   ├── loader.py                # INIT → INPUTS_LOADED
│   ├── preprocessor.py          # TEXT_PREPROCESSED
│   ├── classifier.py            # MODEL_PROMPTED → STRUCTURED_OUTPUT_PARSED
│   ├── router.py                # CONFIDENCE_CHECKED → ROUTED
│   ├── responder.py             # RESPONSE_GENERATED
│   ├── evaluator.py             # EVALUATION_COMPUTED
│   └── llm_logger.py            # LLM call logging + token summary
│
├── tests/                       # Unit tests for pure-Python logic
│   ├── test_schema.py
│   ├── test_preprocessor.py
│   ├── test_router.py
│   └── test_evaluator.py
│
├── outputs/                     # Generated artifacts (gitignored)
│
├── telemetry.py                 # OpenTelemetry tracer setup
├── run.py                       # Bootstrap entry point (venv + env + deps + main)
├── main.py                      # Typer CLI — pipeline orchestration
├── validate.py                  # Artifact validation command
├── config.yaml                  # Pipeline config (model, thresholds, etc.)
├── requirements.txt
└── .env.sample                  # Copy to .env and fill in API keys
```

---

## Pipeline Stages

```
INIT
 → INPUTS_LOADED           load tickets.json + label_schema.json
 → TEXT_PREPROCESSED       whitespace cleanup, length stats
 → MODEL_PROMPTED          build structured prompt from schema
 → STRUCTURED_OUTPUT_PARSED  parse + validate LLM JSON output
 → CONFIDENCE_CHECKED      deterministic threshold check (default 0.65)
 → ROUTED                  auto_triage or human_review
 → RESPONSE_GENERATED      draft reply (auto) or escalation note (human)
 → RESULTS_SAVED           write all output artifacts
 → EVALUATION_COMPUTED     accuracy, confusion matrix, optional TruLens
 → VALIDATION_COMPLETED
```

---

## CLI Reference

```bash
# Standard run (input files at project root)
python main.py --tickets tickets.json --schema label_schema.json

# Override model at runtime
python main.py --model gpt-4.1-mini

# Single-call mode: classify + draft reply in one LLM call (~50% fewer tokens)
python main.py --single-call

# Custom output directory
python main.py --output-dir my_run

# Full bootstrap (creates .venv, copies .env, installs deps, then runs pipeline)
python run.py

# Validate all artifacts
python validate.py
```

---

## Configuration

Edit `config.yaml` or override via `.env` / CLI flags:

| Key | Default | Description |
|---|---|---|
| `model` | `gpt-4.1` | LLM model identifier |
| `provider` | `openai` | Provider slug (`openai` only; extend in `client/`) |
| `confidence_threshold` | `0.65` | Min confidence for `auto_triage` |
| `output_dir` | `outputs` | Artifact output directory |
| `single_call_mode` | `false` | Combine classify + reply in one call |
| `max_retries` | `1` | Retry budget per ticket on parse failure |

---

## Environment Variables (`.env`)

```bash
OPENAI_API_KEY=sk-...          # Required
LLM_PROVIDER=openai            # Optional override (default: config.yaml)
LLM_MODEL=gpt-4.1              # Optional override (default: config.yaml)
ENABLE_TRULENS=false           # Set true to enable TruLens answer-relevance scoring
OTEL_CONSOLE_EXPORT=false      # Set true to print OTel spans to stderr
```

---

## Output Artifacts

| File | Description |
|---|---|
| `outputs/preprocessed_tickets.json` | Cleaned tickets with char/word counts |
| `outputs/routing_decisions.json` | Route + confidence + reason per ticket |
| `outputs/triage_results.json` | Final result with reply or escalation note |
| `outputs/prediction_comparison.json` | Ground-truth vs prediction per ticket |
| `outputs/evaluation_report.json` | Category/urgency accuracy + counts |
| `outputs/confusion_summary.json` | Category confusion matrix |
| `outputs/llm_calls.jsonl` | One record per LLM call with token counts |
| `outputs/raw_classification_T*.json` | Raw model JSON per ticket (+ retry attempts) |
| `outputs/reply_T*.txt` | Raw reply text per auto-triaged ticket |

---

## Routing Logic

Routing is **deterministic code** — the LLM's `needs_human_review` field is
advisory only. The hard rule in `pipeline/router.py`:

```
confidence < 0.65  →  human_review  (internal escalation note generated)
confidence ≥ 0.65  →  auto_triage   (draft customer reply generated)
```

Parse failures and invalid model outputs always route to `human_review`.

---

## Robustness

On classification parse failure the pipeline:

1. Attempts to extract the first valid JSON object from noisy model output.
2. Retries once with a stricter prompt (configurable via `max_retries`).
3. On repeated failure, routes the ticket to `human_review` and logs the error reason.

All attempts are saved as `outputs/raw_classification_T*_attempt<n>.json`.

---

## Adding a New LLM Provider

1. Create `client/<provider>.py` subclassing `LLMClient` from `client/base.py`.
2. Implement `parse_structured()`, `complete()`, `model_name`, `provider_name`.
3. Add an `elif provider == "<name>"` branch in `client/__init__.py::build_client`.
4. Set `LLM_PROVIDER=<name>` in `.env`.

---

## Tests

```bash
pytest tests/ -v
```

19 tests covering schema validation, preprocessing, routing threshold logic, and
evaluation metric calculation. No LLM calls are made in tests.

---

## Observability

LLM calls are wrapped in OpenTelemetry spans (`llm.classify`, `llm.reply`).
By default spans are silently dropped so pipeline stdout stays clean for the
evaluator. Set `OTEL_CONSOLE_EXPORT=true` to print spans to stderr, or replace
`InMemorySpanExporter` in `telemetry.py` with an `OTLPSpanExporter` to ship to
Jaeger, Tempo, or Grafana.

Token usage per call is tracked via `tiktoken` and logged in `llm_calls.jsonl`.
The pipeline prints a total token summary at the end of each run.
