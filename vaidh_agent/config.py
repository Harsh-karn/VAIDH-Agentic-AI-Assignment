"""Configuration, paths, model configs, and lightweight .env loading."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(env_path: Optional[Path] = None) -> None:
    """Load simple KEY=VALUE entries from .env into os.environ if not already set."""
    path = env_path or (PROJECT_ROOT / ".env")
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


load_dotenv()


def get_data_root() -> Path:
    configured = os.environ.get("VAIDH_DATA_ROOT", "VAIDH_Agentic_AI_Data_230")
    p = Path(configured)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def get_runtime_root() -> Path:
    configured = os.environ.get("VAIDH_RUNTIME_ROOT", ".runtime")
    p = Path(configured)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


@dataclass(frozen=True)
class ModelConfig:
    """Model provider and inference settings.

    Task 2 compares at least two model configurations with the memory policy fixed;
    both can share the same base model with different settings.
    """

    config_id: str = "default"
    provider: str = field(
        default_factory=lambda: os.environ.get("VAIDH_LLM_PROVIDER", "gemini")
    )
    model: str = field(
        default_factory=lambda: os.environ.get("VAIDH_GEMINI_MODEL", "gemini-2.5-flash")
    )
    temperature: float = 0.0
    max_output_tokens: int = 1024
    context_window_tokens: int = 16000
    timeout_seconds: float = 60.0
    max_retries: int = 2
    # Cost rates per 1M tokens (None if free-tier / local / unknown)
    input_cost_per_1m_usd: Optional[float] = None
    output_cost_per_1m_usd: Optional[float] = None
    cost_rate_note: str = "Free-tier/local inference; monetary rate unavailable (report tokens & latency)."


@dataclass(frozen=True)
class BudgetConfig:
    """Hard execution limits for a single request or benchmark case."""

    max_model_calls: int = 20
    max_tool_calls: int = 40
    max_total_tokens: Optional[int] = None
    max_elapsed_seconds: float = 180.0
