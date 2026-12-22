"""Public court research library: 8 independent NLP units + 2 RAG retrieval profiles.

Strictly excludes evaluation-only files (common/expected.json and research/reference_evidence.json).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np

from .config import get_data_root
from .models import UnitUnavailableError

VALID_UNIT_IDS: Tuple[str, ...] = (
    "metadata",
    "document_type",
    "ner",
    "citations",
    "rhetorical_roles",
    "extractive_summaries",
    "abstractive_summaries",
    "conclusions",
)


class ResearchLibrary:
    """Read-only, lazy-loading interface over VAIDH_Agentic_AI_Data_230 public resources."""

    def __init__(self, data_root: Optional[Path] = None) -> None:
        self.data_root = Path(data_root) if data_root else get_data_root()
        self._manifest: Optional[Dict[str, Any]] = None
        self._unit_cache: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._judgments: Optional[Dict[str, Dict[str, Any]]] = None
        self._source_mapping: Optional[Dict[str, Dict[str, Any]]] = None
        self._rag_cache: Dict[str, Dict[str, Any]] = {}
        self._query_examples: Optional[List[Dict[str, Any]]] = None
        self._query_embeddings: Optional[np.ndarray] = None
        self._encoder: Any = None
        # Controlled fault hooks for testing unavailable units or synthetic overrides
        self.disabled_units: Set[str] = set()
        self.unit_overrides: Dict[Tuple[str, str], Dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # Unit manifest & independent unit calls (8 units)
    # ------------------------------------------------------------------
    def get_unit_manifest(self) -> Dict[str, Any]:
        if self._manifest is None:
            manifest_path = self.data_root / "units" / "manifest.json"
            self._manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return self._manifest

    def list_units(self) -> List[str]:
        return [u["unit_id"] for u in self.get_unit_manifest().get("units", [])]

    def disable_unit(self, unit_id: str) -> None:
        """Mark a single unit unavailable without affecting other units."""
        self.disabled_units.add(unit_id)

    def enable_unit(self, unit_id: str) -> None:
        self.disabled_units.discard(unit_id)

    def override_unit_once(self, unit_id: str, document_id: str, result: Dict[str, Any]) -> None:
        """Register a one-shot synthetic unit override for controlled stress tests."""
        self.unit_overrides[(unit_id, document_id)] = result

    def _load_unit(self, unit_id: str) -> Dict[str, Dict[str, Any]]:
        if unit_id in self._unit_cache:
            return self._unit_cache[unit_id]
        manifest = self.get_unit_manifest()
        unit_spec = next((u for u in manifest.get("units", []) if u["unit_id"] == unit_id), None)
        if unit_spec is None:
            raise UnitUnavailableError(f"Unknown unit_id: '{unit_id}'.")
        source_file = self.data_root / unit_spec["source_file"]
        if not source_file.is_file():
            raise UnitUnavailableError(f"Unit source file missing: {source_file}")
        index: Dict[str, Dict[str, Any]] = {}
        with source_file.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                index[str(rec["document_id"])] = rec
        self._unit_cache[unit_id] = index
        return index

    def call_unit(self, unit_id: str, document_id: str) -> Dict[str, Any]:
        """Independently call one precomputed NLP unit by court document_id.

        Preserves unit_id, document_id, source_version, source_text_sha256, and anchors.
        """
        if unit_id in self.disabled_units:
            raise UnitUnavailableError(f"Unit '{unit_id}' is currently unavailable.")

        override_key = (unit_id, document_id)
        if override_key in self.unit_overrides:
            return self.unit_overrides.pop(override_key)

        records = self._load_unit(unit_id)
        rec = records.get(document_id)
        if rec is None:
            raise KeyError(f"Document '{document_id}' not found in unit '{unit_id}'.")

        return {
            "unit_id": unit_id,
            "document_id": rec["document_id"],
            "source_version": rec.get("source_version", "clean_v1"),
            "source_text_sha256": rec.get("source_text_sha256"),
            "annotation_status": rec.get("annotation_status", "model_generated"),
            "data": rec.get("data"),
        }

    # ------------------------------------------------------------------
    # Full judgment text & cross-version mapping
    # ------------------------------------------------------------------
    def _load_judgments(self) -> Dict[str, Dict[str, Any]]:
        if self._judgments is None:
            path = self.data_root / "documents" / "judgments.jsonl"
            data: Dict[str, Dict[str, Any]] = {}
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        rec = json.loads(line)
                        data[str(rec["document_id"])] = rec
            self._judgments = data
        return self._judgments

    def get_judgment(self, document_id: str) -> Dict[str, Any]:
        rec = self._load_judgments().get(document_id)
        if rec is None:
            raise KeyError(f"Court judgment '{document_id}' not found.")
        return rec

    def get_judgment_span(self, document_id: str, start: int, end: int) -> Dict[str, Any]:
        """Return an exact clean_v1 span with provenance."""
        rec = self.get_judgment(document_id)
        text = rec["text"]
        return {
            "document_id": document_id,
            "source_version": rec.get("source_version", "clean_v1"),
            "source_text_sha256": rec.get("text_sha256"),
            "start": start,
            "end": end,
            "text": text[start:end],
        }

    def get_source_mapping(self, document_id: str) -> Dict[str, Any]:
        if self._source_mapping is None:
            path = self.data_root / "documents" / "source_mapping.jsonl"
            mapping: Dict[str, Dict[str, Any]] = {}
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        rec = json.loads(line)
                        mapping[str(rec["document_id"])] = rec
            self._source_mapping = mapping
        rec = self._source_mapping.get(document_id)
        if rec is None:
            raise KeyError(f"No source mapping for '{document_id}'.")
        return rec

    # ------------------------------------------------------------------
    # RAG retrieval profiles: 'plain' and 'metadata'
    # ------------------------------------------------------------------
    def _load_rag(self, profile: str) -> Dict[str, Any]:
        if profile not in ("plain", "metadata"):
            raise ValueError(f"Invalid RAG profile '{profile}'. Expected 'plain' or 'metadata'.")
        if profile in self._rag_cache:
            return self._rag_cache[profile]
        base = self.data_root / "rag" / profile
        chunks: List[Dict[str, Any]] = []
        with (base / "chunks.jsonl").open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    chunks.append(json.loads(line))
        vectors = np.load(base / "embeddings.npy", allow_pickle=False)
        norms = np.linalg.norm(vectors, axis=1)
        norms[norms == 0] = 1.0
        manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
        bundle = {
            "profile": profile,
            "chunks": chunks,
            "vectors": vectors,
            "norms": norms,
            "manifest": manifest,
        }
        self._rag_cache[profile] = bundle
        return bundle

    def load_query_examples(self) -> Tuple[List[Dict[str, Any]], np.ndarray]:
        if self._query_examples is None or self._query_embeddings is None:
            q_path = self.data_root / "rag" / "query_examples.jsonl"
            e_path = self.data_root / "rag" / "query_embeddings.npy"
            self._query_examples = [
                json.loads(line)
                for line in q_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self._query_embeddings = np.load(e_path, allow_pickle=False)
        return self._query_examples, self._query_embeddings

    def encode_query(self, query_text: str) -> np.ndarray:
        """Encode a new query with BAAI/bge-m3 (requires sentence-transformers)."""
        if self._encoder is None:
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore
            except ImportError as exc:
                raise UnitUnavailableError(
                    "Encoding new queries requires 'sentence-transformers'. "
                    "Use precomputed query vectors or install sentence-transformers."
                ) from exc
            settings = json.loads((self.data_root / "rag" / "encoder.json").read_text(encoding="utf-8"))
            self._encoder = SentenceTransformer(
                settings["model_id"],
                revision=settings["compatible_query_encoder_revision"],
                device="cpu",
            )
        return self._encoder.encode(
            query_text,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

    def search_rag_by_vector(
        self,
        query_vector: np.ndarray,
        *,
        profile: str = "plain",
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """Cosine-similarity search over the selected RAG profile."""
        bundle = self._load_rag(profile)
        q = np.asarray(query_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        if q_norm == 0.0:
            return []
        scores = (bundle["vectors"] @ q) / (bundle["norms"] * q_norm)
        k = max(1, min(int(top_k), len(scores)))
        top_indices = np.argsort(-scores)[:k]
        results: List[Dict[str, Any]] = []
        for idx in top_indices:
            chunk = bundle["chunks"][int(idx)]
            results.append({
                "profile": profile,
                "score": float(scores[int(idx)]),
                "chunk_id": chunk["chunk_id"],
                "document_id": chunk["document_id"],
                "source_version": chunk["source_version"],
                "source_start": chunk["source_start"],
                "source_end": chunk["source_end"],
                "source_text_sha256": chunk["source_text_sha256"],
                "text": chunk["text"],
                # Note: context_text is a generated prefix, NOT a court quote
                "has_metadata_prefix": chunk.get("context_text") is not None,
            })
        return results

    def search_rag(
        self,
        query_text: str,
        *,
        profile: str = "plain",
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """Search by text using precomputed example embedding if matched, else live encoder."""
        examples, vectors = self.load_query_examples()
        for i, ex in enumerate(examples):
            if ex.get("query", "").strip().lower() == query_text.strip().lower():
                return self.search_rag_by_vector(vectors[i], profile=profile, top_k=top_k)
        q_vec = self.encode_query(query_text)
        return self.search_rag_by_vector(q_vec, profile=profile, top_k=top_k)

    def keyword_search_judgments(self, query: str, *, top_k: int = 5) -> List[Dict[str, Any]]:
        """Lightweight lexical fallback search over clean_v1 judgments (no model download)."""
        terms = [t.lower() for t in query.split() if len(t) > 2]
        if not terms:
            return []
        scored: List[Tuple[int, Dict[str, Any]]] = []
        for doc_id, rec in self._load_judgments().items():
            hay = (rec.get("title", "") + " " + rec.get("text", "")).lower()
            hits = sum(hay.count(t) for t in terms)
            if hits > 0:
                scored.append((hits, rec))
        scored.sort(key=lambda pair: -pair[0])
        return [
            {
                "document_id": rec["document_id"],
                "title": rec.get("title"),
                "decision_date": rec.get("decision_date"),
                "source_version": rec.get("source_version", "clean_v1"),
                "source_text_sha256": rec.get("text_sha256"),
                "match_score": hits,
            }
            for hits, rec in scored[: max(1, int(top_k))]
        ]
