"""Entry point for the Note-Taking AI Agent.

Run with:
    streamlit run app.py

This file just ensures the DB is initialized and delegates to the
Streamlit UI defined in ``ui/app.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project root is importable regardless of the CWD Streamlit
# was launched from.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dotenv import load_dotenv  # noqa: E402

# Load variables from a local .env file (ANTHROPIC_API_KEY, GROQ_API_KEY,
# LLM_PROVIDER, NOTE_AGENT_MODEL, etc.) into the environment before any
# other module reads them.
load_dotenv()

from database.database import init_db  # noqa: E402
from ui.app import run_ui  # noqa: E402

if __name__ == "__main__":
    init_db()
    run_ui()
