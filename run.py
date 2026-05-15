#!/usr/bin/env python3
"""Bootstrap entry point for the ticket-triage pipeline.

Performs environment and dependency checks before delegating to main.py:

1. Creates a ``.venv`` virtual environment when one does not exist.
2. Copies ``.env.sample`` → ``.env`` when ``.env`` is missing, then exits
   with instructions so the user can fill in real API keys.
3. Loads ``.env`` into the process environment.
4. Exits with a clear error when ``OPENAI_API_KEY`` is still a placeholder.
5. Installs ``requirements.txt`` when core packages are missing.
6. Delegates all remaining CLI arguments to the Typer app in ``main.py``.

Usage::

    python run.py
    python run.py --tickets tickets.json --schema label_schema.json
    python run.py --single-call --output-dir my_outputs
    python run.py --model gpt-4.1
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

DUMMY_MARKERS: frozenset[str] = frozenset(
    {
        "your_openai_api_key_here",
        "your_key_here",
        "sk-xxxx",
        "dummy",
        "placeholder",
        "changeme",
        "insert_key",
    }
)


def _load_dotenv(env_path: Path) -> None:
    """Parse ``env_path`` and inject key=value pairs into ``os.environ``.

    Uses ``setdefault`` so existing shell-level variables take precedence.

    Args:
        env_path: Path to the ``.env`` file.
    """
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        os.environ.setdefault(key.strip(), val.strip())


def ensure_venv() -> None:
    """Create a ``.venv`` virtual environment if one does not already exist.

    After creation the user is reminded to activate it, then the script exits
    so the next invocation runs inside the venv.
    """
    venv_path = Path(".venv")
    if venv_path.exists():
        return

    print("[run.py] No .venv found — creating virtual environment...")
    subprocess.check_call([sys.executable, "-m", "venv", ".venv"])
    print(
        "[run.py] .venv created successfully.\n"
        "         Activate it with one of:\n"
        "           source .venv/bin/activate        (macOS / Linux)\n"
        "           .venv\\Scripts\\activate           (Windows)\n"
        "         Then run:  python run.py"
    )
    sys.exit(0)


def setup_env() -> None:
    """Ensure ``.env`` exists and contains a real API key.

    Raises:
        SystemExit(1): When ``.env`` was just created from sample (needs editing),
                       or when the API key is still a placeholder.
    """
    env_path = Path(".env")
    sample_path = Path(".env.sample")

    if not env_path.exists():
        if sample_path.exists():
            shutil.copy(sample_path, env_path)
            print(
                "[run.py] .env created from .env.sample.\n"
                "         Fill in your API keys in .env, then run again."
            )
        else:
            print(
                "[run.py] WARNING: neither .env nor .env.sample found. "
                "Proceeding with shell environment only."
            )
            return
        sys.exit(1)

    _load_dotenv(env_path)

    api_key: str = os.environ.get("OPENAI_API_KEY", "")
    if not api_key or any(marker in api_key.lower() for marker in DUMMY_MARKERS):
        print(
            f"[run.py] ERROR: OPENAI_API_KEY looks like a placeholder ({api_key!r}).\n"
            "         Update .env with a real key before running."
        )
        sys.exit(1)


def install_deps() -> None:
    """Install ``requirements.txt`` when core packages are missing."""
    req_path = Path("requirements.txt")
    if not req_path.exists():
        return
    try:
        import openai  # noqa: F401
        import pydantic  # noqa: F401
        import typer  # noqa: F401
    except ImportError:
        print("[run.py] Core packages missing — installing from requirements.txt...")
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-r", str(req_path)],
            stdout=subprocess.DEVNULL,
        )
        print("[run.py] Installation complete.")


if __name__ == "__main__":
    ensure_venv()
    setup_env()
    install_deps()

    from main import app  # noqa: E402 — import after env is loaded

    app()
