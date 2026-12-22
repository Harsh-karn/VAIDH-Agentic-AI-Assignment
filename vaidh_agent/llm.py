"""Unified LLM client with budget enforcement, retries, caching, and usage accounting.

Uses Python stdlib urllib so no extra SDK packages are required.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from .config import BudgetConfig, ModelConfig
from .models import BudgetExceededError, UsageStats
from .tracing import TraceLogger


@dataclass
class LLMResponse:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    raw: Optional[Dict[str, Any]] = None
    cache_hit: bool = False
    cost: Optional[float] = None


def estimate_tokens(text: str) -> int:
    """Rough char-based proxy (~4 chars/token) when provider omits token counts."""
    return max(1, len(text) // 4) if text else 0


class LLMClient:
    """Configurable LLM wrapper supporting Gemini REST, OpenAI-compatible REST, and mock backends."""

    def __init__(
        self,
        model_config: Optional[ModelConfig] = None,
        budget: Optional[BudgetConfig] = None,
        usage: Optional[UsageStats] = None,
        trace: Optional[TraceLogger] = None,
        *,
        mock_fn: Optional[Callable[[List[Dict[str, str]], ModelConfig], str]] = None,
        enable_cache: bool = True,
    ) -> None:
        self.model_config = model_config or ModelConfig()
        self.budget = budget or BudgetConfig()
        self.usage = usage or UsageStats(
            model=self.model_config.model,
            model_config_id=self.model_config.config_id,
            cost_note=self.model_config.cost_rate_note,
        )
        self.usage.model = self.model_config.model
        self.usage.model_config_id = self.model_config.config_id
        self.trace = trace
        self.mock_fn = mock_fn
        self.enable_cache = enable_cache
        self._cache: Dict[str, LLMResponse] = {}

    def _cache_key(self, messages: List[Dict[str, str]]) -> str:
        payload = {
            "config_id": self.model_config.config_id,
            "model": self.model_config.model,
            "temperature": self.model_config.temperature,
            "max_output_tokens": self.model_config.max_output_tokens,
            "messages": messages,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def _compute_cost(self, input_tokens: int, output_tokens: int) -> Optional[float]:
        in_rate = self.model_config.input_cost_per_1m_usd
        out_rate = self.model_config.output_cost_per_1m_usd
        if in_rate is None or out_rate is None:
            return None
        return (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0

    def _check_budget(self) -> None:
        if self.usage.model_calls >= self.budget.max_model_calls:
            raise BudgetExceededError(
                f"Model call budget exceeded ({self.usage.model_calls}/{self.budget.max_model_calls})."
            )
        if self.budget.max_total_tokens is not None:
            total = self.usage.input_tokens + self.usage.output_tokens
            if total >= self.budget.max_total_tokens:
                raise BudgetExceededError(
                    f"Token budget exceeded ({total}/{self.budget.max_total_tokens})."
                )

    def complete(
        self,
        messages: List[Dict[str, str]],
        *,
        task_id: Optional[str] = None,
        use_cache: bool = True,
    ) -> LLMResponse:
        cache_key = self._cache_key(messages)
        if self.enable_cache and use_cache and cache_key in self._cache:
            cached = self._cache[cache_key]
            self.usage.add_llm_call(cache_hit=True)
            if self.trace:
                self.trace.log(
                    "llm_call",
                    status="cache_hit",
                    task_id=task_id,
                    outputs={"cache_hit": True, "model": self.model_config.model},
                )
            return LLMResponse(
                text=cached.text,
                input_tokens=cached.input_tokens,
                output_tokens=cached.output_tokens,
                cache_hit=True,
                cost=0.0,
            )

        self._check_budget()
        last_error: Optional[Exception] = None
        for attempt in range(self.model_config.max_retries + 1):
            self._check_budget()
            t0 = time.perf_counter()
            try:
                resp = self._dispatch(messages)
                resp.cost = self._compute_cost(resp.input_tokens, resp.output_tokens)
                self.usage.add_llm_call(
                    input_tokens=resp.input_tokens,
                    output_tokens=resp.output_tokens,
                    cost=resp.cost,
                )
                if self.trace:
                    self.trace.log(
                        "llm_call",
                        status="ok",
                        task_id=task_id,
                        inputs={"attempt": attempt + 1, "model": self.model_config.model},
                        outputs={
                            "input_tokens": resp.input_tokens,
                            "output_tokens": resp.output_tokens,
                            "latency_s": round(time.perf_counter() - t0, 4),
                        },
                    )
                if self.enable_cache and use_cache:
                    self._cache[cache_key] = resp
                return resp
            except Exception as exc:
                last_error = exc
                # Failed calls MUST still count in model_calls per EVALUATION_GUIDE.md
                self.usage.add_llm_call(input_tokens=0, output_tokens=0, cost=None)
                if self.trace:
                    self.trace.log(
                        "llm_call",
                        status="error",
                        task_id=task_id,
                        inputs={"attempt": attempt + 1, "model": self.model_config.model},
                        message=str(exc),
                    )
                if attempt < self.model_config.max_retries:
                    time.sleep(min(2.0 ** attempt * 0.25, 2.0))
        raise RuntimeError(f"LLM call failed after retries: {last_error}") from last_error

    def _dispatch(self, messages: List[Dict[str, str]]) -> LLMResponse:
        if self.mock_fn is not None or self.model_config.provider == "mock":
            if self.mock_fn is None:
                raise RuntimeError("Mock provider selected but no mock_fn supplied.")
            text = self.mock_fn(messages, self.model_config)
            in_tok = sum(estimate_tokens(m.get("content", "")) for m in messages)
            out_tok = estimate_tokens(text)
            return LLMResponse(text=text, input_tokens=in_tok, output_tokens=out_tok)

        if self.model_config.provider == "gemini":
            return self._call_gemini(messages)
        if self.model_config.provider == "openai_compat":
            return self._call_openai_compat(messages)
        raise ValueError(f"Unsupported LLM provider: '{self.model_config.provider}'.")

    def _call_gemini(self, messages: List[Dict[str, str]]) -> LLMResponse:
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set.")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_config.model}:generateContent?key={api_key}"
        )
        system_parts = [m["content"] for m in messages if m.get("role") == "system"]
        contents = [
            {
                "role": "model" if m.get("role") == "assistant" else "user",
                "parts": [{"text": m.get("content", "")}],
            }
            for m in messages
            if m.get("role") != "system"
        ]
        body: Dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": self.model_config.temperature,
                "maxOutputTokens": self.model_config.max_output_tokens,
            },
        }
        if system_parts:
            body["systemInstruction"] = {"parts": [{"text": "\n".join(system_parts)}]}
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.model_config.timeout_seconds) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        candidates = data.get("candidates", [])
        text = ""
        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            text = "".join(str(p.get("text", "")) for p in parts)
        meta = data.get("usageMetadata", {})
        return LLMResponse(
            text=text,
            input_tokens=int(meta.get("promptTokenCount", 0)),
            output_tokens=int(meta.get("candidatesTokenCount", 0)),
            raw=data,
        )

    def _call_openai_compat(self, messages: List[Dict[str, str]]) -> LLMResponse:
        base_url = os.environ.get("OPENAI_BASE_URL", "http://localhost:11434/v1").rstrip("/")
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        body = {
            "model": self.model_config.model,
            "messages": messages,
            "temperature": self.model_config.temperature,
            "max_tokens": self.model_config.max_output_tokens,
        }
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.model_config.timeout_seconds) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        return LLMResponse(
            text=text,
            input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
            raw=data,
        )
