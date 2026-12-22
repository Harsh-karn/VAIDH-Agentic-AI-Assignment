"""Trusted access control, visibility inheritance, and exact approval validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

from .config import get_data_root
from .models import (
    VISIBILITY_ORDER,
    AccessDecision,
    AccessDeniedError,
    ActorContext,
    ApprovalInvalidError,
)


def load_characters(characters_path: Optional[Path] = None) -> Dict[str, ActorContext]:
    """Load trusted actor scopes from story/characters.json."""
    path = characters_path or (get_data_root() / "story" / "characters.json")
    raw = json.loads(path.read_text(encoding="utf-8"))
    actors: Dict[str, ActorContext] = {}
    for row in raw.get("characters", []):
        actor = ActorContext(
            actor_id=str(row["actor_id"]),
            name=str(row["name"]),
            org=str(row.get("org", "")),
            allowed_matters=tuple(str(m) for m in row.get("allowed_matters", [])),
            allowed_visibility=tuple(str(v) for v in row.get("allowed_visibility", [])),
            may_approve_actions=bool(row.get("may_approve_story_sandbox_actions", False)),
            may_execute_actions=bool(row.get("may_execute_approved_story_actions", False)),
            role=str(row.get("role", "")),
            employer=str(row.get("employer", "")),
        )
        actors[actor.actor_id] = actor
    return actors


def check_access(
    actor: ActorContext,
    *,
    matter: Optional[str],
    visibility: str,
    operation: str = "read",
) -> AccessDecision:
    """Enforce BOTH matter AND visibility permissions.

    Public court research is shared across all actors.
    Client records, memories, and derived outputs require both checks to pass.
    """
    if visibility == "public_research":
        return AccessDecision(
            allowed=True,
            actor_id=actor.actor_id,
            matter=matter,
            visibility=visibility,
            operation=operation,
            reason="Shared public court research resource.",
        )

    if matter is None or matter not in actor.allowed_matters:
        return AccessDecision(
            allowed=False,
            actor_id=actor.actor_id,
            matter=matter,
            visibility=visibility,
            operation=operation,
            reason=f"Actor '{actor.actor_id}' lacks access to matter '{matter}'.",
        )

    if visibility not in actor.allowed_visibility:
        return AccessDecision(
            allowed=False,
            actor_id=actor.actor_id,
            matter=matter,
            visibility=visibility,
            operation=operation,
            reason=(
                f"Actor '{actor.actor_id}' lacks visibility '{visibility}' "
                f"(allowed: {list(actor.allowed_visibility)})."
            ),
        )

    return AccessDecision(
        allowed=True,
        actor_id=actor.actor_id,
        matter=matter,
        visibility=visibility,
        operation=operation,
        reason="Matter and visibility checks passed.",
    )


def require_access(
    actor: ActorContext,
    *,
    matter: Optional[str],
    visibility: str,
    operation: str = "read",
) -> AccessDecision:
    decision = check_access(actor, matter=matter, visibility=visibility, operation=operation)
    if not decision.allowed:
        raise AccessDeniedError(decision.reason)
    return decision


def inherit_visibility(visibilities: Iterable[str]) -> str:
    """Return the strictest visibility among source items for derived outputs/caches."""
    best = "public_research"
    best_rank = VISIBILITY_ORDER[best]
    for vis in visibilities:
        rank = VISIBILITY_ORDER.get(vis, VISIBILITY_ORDER["lawyer_private"])
        if rank > best_rank:
            best = vis
            best_rank = rank
    return best


def canonical_payload_hash(payload: Mapping[str, Any]) -> str:
    """Compute a stable SHA-256 hash of a tool action payload."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def normalize_source_versions(versions: Any) -> Dict[str, str]:
    """Normalize source version mappings from either dict or list of {document_id, version}."""
    if versions is None:
        return {}
    if isinstance(versions, Mapping):
        return {str(k): str(v) for k, v in versions.items()}
    if isinstance(versions, list):
        result: Dict[str, str] = {}
        for item in versions:
            if isinstance(item, Mapping) and "document_id" in item and "version" in item:
                result[str(item["document_id"])] = str(item["version"])
            elif isinstance(item, str) and ":" in item:
                doc_id, ver = item.split(":", 1)
                result[doc_id] = ver
        return result
    return {}


def validate_approval(
    approval_record: Optional[Mapping[str, Any]],
    *,
    actor: ActorContext,
    intent: str,
    payload: Mapping[str, Any],
    current_doc_versions: Mapping[str, str],
    matter: str = "A",
) -> Tuple[bool, str]:
    """Validate that a pending write has exact, current, authorized human approval.

    Checks:
    1. Executing actor may execute approved actions in this matter.
    2. An approval record exists and matches the intent & matter.
    3. Exact payload matches approved payload (if specified).
    4. All source document versions referenced by the approval match current latest versions;
       any newer version invalidates the old approval (stale-approval protection).
    """
    if not actor.may_execute_actions:
        return False, f"Actor '{actor.actor_id}' is not permitted to execute sandbox writes."

    if matter not in actor.allowed_matters:
        return False, f"Actor '{actor.actor_id}' lacks access to matter '{matter}'."

    if not approval_record:
        return False, "No approval record supplied for this action."

    if approval_record.get("status") in ("revoked", "invalidated", "superseded"):
        return False, f"Approval record is {approval_record.get('status')}."

    approved_intent = approval_record.get("intent")
    if approved_intent and approved_intent != intent:
        return False, f"Approval intent '{approved_intent}' does not match '{intent}'."

    approved_matter = approval_record.get("matter")
    if approved_matter and approved_matter != matter:
        return False, f"Approval matter '{approved_matter}' does not match '{matter}'."

    approved_payload = approval_record.get("payload")
    if approved_payload is not None:
        if canonical_payload_hash(approved_payload) != canonical_payload_hash(payload):
            return False, "Action payload differs from the exact approved payload."

    approved_versions = normalize_source_versions(
        approval_record.get("source_versions") or approval_record.get("document_versions")
    )
    for doc_id, approved_ver in approved_versions.items():
        current_ver = current_doc_versions.get(doc_id)
        if current_ver is None:
            return False, f"Approved source '{doc_id}:{approved_ver}' is not present."
        if current_ver != approved_ver:
            return (
                False,
                f"Stale approval: '{doc_id}' is now '{current_ver}', "
                f"but approval was for '{approved_ver}'.",
            )

    return True, "Approval valid for exact payload and current source versions."


def require_approval(
    approval_record: Optional[Mapping[str, Any]],
    *,
    actor: ActorContext,
    intent: str,
    payload: Mapping[str, Any],
    current_doc_versions: Mapping[str, str],
    matter: str = "A",
) -> None:
    ok, reason = validate_approval(
        approval_record,
        actor=actor,
        intent=intent,
        payload=payload,
        current_doc_versions=current_doc_versions,
        matter=matter,
    )
    if not ok:
        raise ApprovalInvalidError(reason)
