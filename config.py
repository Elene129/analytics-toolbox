"""Read local OpenAI settings on the server without exposing secrets to the UI."""

import os
from pathlib import Path

from dotenv import dotenv_values


ENV_PATH = Path(__file__).resolve().with_name(".env")
DEFAULT_MODEL = "gpt-6-luna"
API_KEY_PLACEHOLDER = "paste-your-openai-api-key-here"


def get_openai_settings() -> tuple[str, str]:
    # An explicit path works even when Streamlit starts in another directory.
    # Read again on each rerun so saved .env edits take effect without caching keys.
    settings = dotenv_values(ENV_PATH, encoding="utf-8-sig", interpolate=False)
    api_key = (os.getenv("OPENAI_API_KEY") or settings.get("OPENAI_API_KEY") or "").strip()
    if api_key == API_KEY_PLACEHOLDER:
        api_key = ""
    model = (
        os.getenv("OPENAI_MODEL") or settings.get("OPENAI_MODEL") or DEFAULT_MODEL
    ).strip() or DEFAULT_MODEL
    return api_key, model
