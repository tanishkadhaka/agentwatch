"""Loads the YAML config files and environment variables in one place."""
import os
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DB_PATH = os.getenv("AGENTWATCH_DB", str(ROOT / "agentwatch.db"))
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
# Set USE_MOCK_LLM=1 to force the offline mock model even if a key exists.
USE_MOCK = os.getenv("USE_MOCK_LLM", "0") == "1" or not GROQ_API_KEY


@lru_cache
def policies() -> dict:
    with open(ROOT / "config" / "policies.yaml") as f:
        return yaml.safe_load(f)


@lru_cache
def agents_registry() -> dict:
    with open(ROOT / "config" / "agents.yaml") as f:
        return yaml.safe_load(f)["agents"]
