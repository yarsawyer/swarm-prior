"""Content-addressed and descriptor-indexed external shared record store.

Separates exact unbounded facts (raw telemetry, verified root causes, ontology
events) from the tiny neural MicroPrior weights. Agents transmit only compact
distinctions + short record IDs (e.g. R0042) and can associatively retrieve
relevant exact records using a collective surprise vector r_bar.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass(frozen=True)
class SharedRecord:
    record_id: str          # compact wire address, e.g. "R0042"
    sha8: str               # 8-hex content hash for immutability / provenance
    episode: int
    agent_id: Optional[int]
    kind: str               # "probe_evidence" | "verified_diagnosis" | "ontology_expansion"
    summary: str
    payload_text: str
    descriptor_vec: Tuple[float, ...]  # 6D core fault-axis relational vector


class SharedRecordStore:
    """Append-only external shared memory with exact ID & vector addressing."""

    def __init__(self) -> None:
        self._records: List[SharedRecord] = []
        self._by_id: Dict[str, SharedRecord] = {}
        self._by_sha: Dict[str, SharedRecord] = {}
        self.exact_id_lookups: int = 0
        self.vector_queries: int = 0
        self.vector_hits: int = 0

    def __len__(self) -> int:
        return len(self._records)

    def all_records(self) -> List[SharedRecord]:
        return list(self._records)

    def put(
        self,
        episode: int,
        kind: str,
        summary: str,
        payload_text: str,
        descriptor_vec: np.ndarray,
        agent_id: Optional[int] = None,
    ) -> SharedRecord:
        vec = np.asarray(descriptor_vec, dtype=np.float64).reshape(-1)
        norm = float(np.linalg.norm(vec))
        vec_normed = (vec / norm) if norm > 1e-9 else vec

        canonical = f"{episode}|{kind}|{agent_id}|{payload_text}".encode("utf-8")
        sha8 = hashlib.sha256(canonical).hexdigest()[:8]
        if sha8 in self._by_sha:
            return self._by_sha[sha8]

        rec_id = f"R{len(self._records) + 1:04d}"
        rec = SharedRecord(
            record_id=rec_id,
            sha8=sha8,
            episode=episode,
            agent_id=agent_id,
            kind=kind,
            summary=summary,
            payload_text=payload_text,
            descriptor_vec=tuple(float(x) for x in vec_normed),
        )
        self._records.append(rec)
        self._by_id[rec_id] = rec
        self._by_sha[sha8] = rec
        return rec

    def get(self, record_id: str) -> Optional[SharedRecord]:
        """Exact O(1) dereference by compact wire address (e.g. R0042)."""
        self.exact_id_lookups += 1
        return self._by_id.get(record_id)

    def query_by_vector(
        self,
        query_vec: np.ndarray,
        top_k: int = 2,
        kinds: Optional[Tuple[str, ...]] = None,
        episode_filter: Optional[int] = None,
        exclude_episode: Optional[int] = None,
    ) -> List[Tuple[float, SharedRecord]]:
        """Associative retrieval: find exact records aligned with a distinction or surprise vector."""
        self.vector_queries += 1
        q = np.asarray(query_vec, dtype=np.float64).reshape(-1)
        qn = float(np.linalg.norm(q))
        if qn < 1e-9:
            return []
        q = q / qn

        scored: List[Tuple[float, SharedRecord]] = []
        for rec in self._records:
            if kinds is not None and rec.kind not in kinds:
                continue
            if episode_filter is not None and rec.episode != episode_filter:
                continue
            if exclude_episode is not None and rec.episode == exclude_episode:
                continue
            rv = np.asarray(rec.descriptor_vec, dtype=np.float64)
            L = min(len(q), len(rv))
            sim = float(np.dot(q[:L], rv[:L]))
            scored.append((sim, rec))

        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[:top_k]
        if top and top[0][0] > 0.25:
            self.vector_hits += 1
        return top

    def stats(self) -> Dict[str, float | int]:
        by_kind: Dict[str, int] = {}
        for r in self._records:
            by_kind[r.kind] = by_kind.get(r.kind, 0) + 1
        return {
            "total_records": len(self._records),
            "records_by_kind": by_kind,
            "exact_id_lookups": self.exact_id_lookups,
            "vector_queries": self.vector_queries,
            "vector_hit_rate": float(self.vector_hits / max(self.vector_queries, 1)),
        }
