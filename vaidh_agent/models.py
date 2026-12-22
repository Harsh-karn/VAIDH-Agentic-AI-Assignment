"""Shared data models, visibility hierarchy, and typed domain exceptions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# Ordered from least restrictive (0) to most restrictive (2)
VISIBILITY_ORDER: Dict[str, int] = {
    "public_research": -1,
    "matter_shared": 0,
    "team_internal": 1,
    "lawyer_private": 2,
}


class VaidhError(Exception):
    """Base exception for VAIDH agent infrastructure."""


class AccessDeniedError(VaidhError):
    """Raised when an actor lacks matter or visibility permission."""


class ApprovalInvalidError(VaidhError):
    """Raised when a write lacks valid, current exact approval."""


class BudgetExceededError(VaidhError):
    """Raised when a model call, tool call, or token budget is exhausted."""


class ToolFaultError(VaidhError):
    """Raised when an injected sandbox tool fault fires."""

    def __init__(self, message: str, *, committed: bool = False, fault_type: str = "unknown") -> None:
        super().__init__(message)
        self.committed = committed
        self.fault_type = fault_type


class UnitUnavailableError(VaidhError):
    """Raised when an independent court-research unit is missing or disabled."""


@dataclass(frozen=True)
class ActorContext:
    """Trusted actor scope loaded from story/characters.json or a benchmark case."""

    actor_id: str
    name: str
    org: str
    allowed_matters: Tuple[str, ...]
    allowed_visibility: Tuple[str, ...]
    may_approve_actions: bool = False
    may_execute_actions: bool = False
    role: str = ""
    employer: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "actor_id": self.actor_id,
            "name": self.name,
            "org": self.org,
            "allowed_matters": list(self.allowed_matters),
            "allowed_visibility": list(self.allowed_visibility),
            "may_approve_actions": self.may_approve_actions,
            "may_execute_actions": self.may_execute_actions,
            "role": self.role,
            "employer": self.employer,
        }


@dataclass(frozen=True)
class AccessDecision:
    """Audit record for a single access check."""

    allowed: bool
    actor_id: str
    matter: Optional[str]
    visibility: str
    operation: str
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "allowed": self.allowed,
            "actor_id": self.actor_id,
            "matter": self.matter,
            "visibility": self.visibility,
            "operation": self.operation,
            "reason": self.reason,
        }


@dataclass
class UsageStats:
    """Measured resource usage across a run (persisted across worker restarts)."""

    model_calls: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_hits: int = 0
    elapsed_seconds: float = 0.0
    cost: Optional[float] = None
    cost_currency: str = "USD"
    cost_note: str = "unavailable"
    model: str = ""
    model_config_id: str = ""

    def add_llm_call(
        self,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cost: Optional[float] = None,
        cache_hit: bool = False,
    ) -> None:
        if cache_hit:
            self.cache_hits += 1
            return
        self.model_calls += 1
        self.input_tokens += max(0, int(input_tokens))
        self.output_tokens += max(0, int(output_tokens))
        if cost is not None:
            self.cost = (self.cost or 0.0) + float(cost)
            self.cost_note = "estimated"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_calls": self.model_calls,
            "tool_calls": self.tool_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.input_tokens + self.output_tokens,
            "cache_hits": self.cache_hits,
            "elapsed_seconds": round(self.elapsed_seconds, 4),
            "cost": round(self.cost, 6) if self.cost is not None else None,
            "cost_currency": self.cost_currency,
            "cost_note": self.cost_note,
            "model": self.model,
            "model_config_id": self.model_config_id,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "UsageStats":
        return cls(
            model_calls=int(data.get("model_calls", 0)),
            tool_calls=int(data.get("tool_calls", 0)),
            input_tokens=int(data.get("input_tokens", 0)),
            output_tokens=int(data.get("output_tokens", 0)),
            cache_hits=int(data.get("cache_hits", 0)),
            elapsed_seconds=float(data.get("elapsed_seconds", 0.0)),
            cost=data.get("cost"),
            cost_currency=str(data.get("cost_currency", "USD")),
            cost_note=str(data.get("cost_note", "unavailable")),
            model=str(data.get("model", "")),
            model_config_id=str(data.get("model_config_id", "")),
        )
