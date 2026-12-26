"""Structured relational contrast descriptors with true rank-increasing expansion.

Generalizes Daughter's fixed relational descriptor matrix D:
every token carries explicit coordinates along paired antipodal contrast axes
(+1 / -1 / 0) plus outcome and structural role axes, tied into both input
embedding and output unembedding of MicroPrior.

Supports true mathematically rank-increasing ontology expansion: when the
swarm discovers a separating observation for previously indistinguishable
histories, add_orthogonal_axis() appends a strictly linearly independent
relational row and antipodal token pair, verified via np.linalg.matrix_rank.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


# Six initial orthogonal binary fault dimensions (2^6 = 64 root-cause states)
FAULT_AXES: List[Tuple[str, str, str]] = [
    ("layer", "kernel", "network"),
    ("path", "read", "write"),
    ("timing", "sync", "async"),
    ("scope", "local", "global"),
    ("pattern", "deterministic", "race"),
    ("thermal", "cold", "hot"),
]

# Observable downstream outcome tokens (used to detect irreducible surprise
# when a hidden 7th physical cause confounds identical 6D fault states).
OUTCOME_AXIS: Tuple[str, str, str] = ("outcome", "outcome_clean", "outcome_corrupt")

# Indirect symptom tokens correlating with 2-3 fault axes without naming poles
SYMPTOM_PROFILES: Dict[str, Dict[str, float]] = {
    "warp_stall":      {"layer": +1.0, "timing": +1.0, "pattern": +1.0},
    "pkt_drop":        {"layer": -1.0, "timing": -1.0, "scope": -1.0},
    "l2_thrash":       {"layer": +1.0, "path": +1.0, "scope": +1.0},
    "wb_flood":        {"layer": +1.0, "path": -1.0, "thermal": -1.0},
    "ring_jitter":     {"layer": -1.0, "pattern": -1.0, "timing": -1.0},
    "barrier_hang":    {"timing": +1.0, "scope": -1.0, "pattern": +1.0},
    "clock_throttle":  {"thermal": -1.0, "layer": +1.0, "scope": +1.0},
    "cold_miss":       {"thermal": +1.0, "path": +1.0, "timing": +1.0},
    "dma_skew":        {"path": -1.0, "timing": -1.0, "pattern": -1.0},
    "crc_spike":       {"layer": -1.0, "path": +1.0, "thermal": +1.0},
    "mem_fence":       {"layer": +1.0, "path": -1.0, "timing": +1.0},
    "fanout_burst":    {"layer": -1.0, "scope": -1.0, "thermal": -1.0},
    "cache_stale":     {"path": +1.0, "scope": +1.0, "pattern": -1.0},
    "lock_convoy":     {"timing": +1.0, "scope": +1.0, "pattern": -1.0},
    "queue_drain":     {"path": +1.0, "timing": -1.0, "thermal": +1.0},
    "hotspot_drift":   {"thermal": -1.0, "scope": -1.0, "pattern": -1.0},
    "tensor_drift":    {"layer": +1.0, "thermal": -1.0, "pattern": +1.0},
    "link_flapping":   {"layer": -1.0, "path": -1.0, "thermal": +1.0},
    "page_bounce":     {"path": -1.0, "scope": +1.0, "pattern": +1.0},
    "async_ghost":     {"timing": -1.0, "pattern": -1.0, "scope": +1.0},
    "steady_lag":      {"pattern": +1.0, "thermal": +1.0, "scope": -1.0},
    "write_tear":      {"path": -1.0, "pattern": -1.0, "layer": +1.0},
    "read_echo":       {"path": +1.0, "timing": -1.0, "layer": -1.0},
    "core_quench":     {"layer": +1.0, "thermal": +1.0, "scope": +1.0},
}

SEVERITY_TOKENS: List[Tuple[str, float]] = [
    ("sev_low", +1.0),
    ("sev_mid", 0.0),
    ("sev_high", -1.0),
]

CONFIDENCE_TOKENS: List[Tuple[str, float]] = [
    ("conf_weak", +1.0),
    ("conf_med", 0.0),
    ("conf_strong", -1.0),
]

POLARITY_TOKENS: List[Tuple[str, float]] = [
    ("confirm", +1.0),
    ("refute", -1.0),
    ("suspect", 0.35),
    ("shift", -0.35),
]

SPECIAL_TOKENS: List[str] = [
    "<pad>",
    "<unk>",
    "<bos>",
    "<eos>",
    "|",
    "->",
]

PROBE_ZONES: List[str] = [f"zone_{i}" for i in range(6)]


@dataclass
class DomainOntology:
    """Vocabulary + fixed/expandable relational descriptor matrix D of shape [K, V]."""

    vocab: List[str]
    token_to_id: Dict[str, int]
    axis_names: List[str]
    descriptors: np.ndarray  # [K, V], float32
    fault_axes: List[Tuple[str, str, str]]
    symptom_profiles: Dict[str, Dict[str, float]]
    discovered_axes: List[Tuple[str, str, str]]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def num_descriptors(self) -> int:
        return int(self.descriptors.shape[0])

    @property
    def outcome_axis_idx(self) -> int:
        return self.axis_names.index("outcome")

    @property
    def bos_id(self) -> int:
        return self.token_to_id["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.token_to_id["<eos>"]

    @property
    def unk_id(self) -> int:
        return self.token_to_id["<unk>"]

    def matrix_rank(self) -> int:
        return int(np.linalg.matrix_rank(self.descriptors.astype(np.float64)))

    def causal_subspace_rank(self) -> int:
        """Rank of the core fault + discovered causal axes block."""
        idxs = list(range(len(self.fault_axes)))
        for ax_name, _, _ in self.discovered_axes:
            idxs.append(self.axis_names.index(ax_name))
        return int(np.linalg.matrix_rank(self.descriptors[idxs, :].astype(np.float64)))

    def encode(self, tokens: List[str]) -> List[int]:
        return [self.token_to_id.get(t, self.unk_id) for t in tokens]

    def decode(self, ids: List[int]) -> List[str]:
        return [self.vocab[i] for i in ids]

    def fault_axis_slice(self) -> slice:
        """First 7 axes: 6 core fault dimensions + outcome axis."""
        return slice(0, len(self.fault_axes) + 1)

    def core_fault_slice(self) -> slice:
        return slice(0, len(self.fault_axes))

    def token_vector(self, token: str) -> np.ndarray:
        return self.descriptors[:, self.token_to_id.get(token, self.unk_id)]

    def clone(self) -> "DomainOntology":
        return DomainOntology(
            vocab=list(self.vocab),
            token_to_id=dict(self.token_to_id),
            axis_names=list(self.axis_names),
            descriptors=self.descriptors.copy(),
            fault_axes=list(self.fault_axes),
            symptom_profiles={k: dict(v) for k, v in self.symptom_profiles.items()},
            discovered_axes=list(self.discovered_axes),
        )

    def add_orthogonal_axis(
        self,
        axis_name: str,
        pos_token: str,
        neg_token: str,
    ) -> Dict[str, int]:
        """Append a strictly linearly independent relational axis and antipodal token pair.

        Unlike a projection inside existing rows, the new row is strictly zero on
        all previously existing tokens and (+1, -1) on (pos_token, neg_token),
        guaranteeing rank(D) increases by +1 and causal_subspace_rank increases by +1.
        """
        if axis_name in self.axis_names:
            return {
                "rank_before": self.matrix_rank(),
                "rank_after": self.matrix_rank(),
                "causal_rank_before": self.causal_subspace_rank(),
                "causal_rank_after": self.causal_subspace_rank(),
            }

        rank_before = self.matrix_rank()
        causal_before = self.causal_subspace_rank()
        K, V = self.descriptors.shape

        D_new = np.zeros((K + 1, V + 2), dtype=np.float32)
        D_new[:K, :V] = self.descriptors

        # New antipodal token pair lives strictly along the brand-new orthogonal axis K
        # (mean across all V+2 tokens is strictly zero: +c and -c cancel cleanly!)
        direct_ind = self.axis_names.index("is_direct_pole")
        D_new[K, V] = +1.0 / np.sqrt(2.0)
        D_new[direct_ind, V] = 1.0 / np.sqrt(2.0)
        D_new[K, V + 1] = -1.0 / np.sqrt(2.0)
        D_new[direct_ind, V + 1] = 1.0 / np.sqrt(2.0)

        self.descriptors = D_new
        self.axis_names.append(axis_name)
        self.vocab.extend([pos_token, neg_token])
        self.token_to_id[pos_token] = V
        self.token_to_id[neg_token] = V + 1
        self.discovered_axes.append((axis_name, pos_token, neg_token))

        rank_after = self.matrix_rank()
        causal_after = self.causal_subspace_rank()
        assert rank_after == rank_before + 1, (
            f"Expected strict matrix rank increase: {rank_before} -> {rank_after}"
        )
        assert causal_after == causal_before + 1, (
            f"Expected strict causal rank increase: {causal_before} -> {causal_after}"
        )
        return {
            "rank_before": rank_before,
            "rank_after": rank_after,
            "causal_rank_before": causal_before,
            "causal_rank_after": causal_after,
            "axis_idx": K,
            "pos_id": V,
            "neg_id": V + 1,
        }


def build_default_ontology() -> DomainOntology:
    """Build the 57-token initial relational vocabulary and full-rank 17-axis matrix D.

    Axes 0..5:   Core 6 binary fault contrast dimensions (+1 / -1)
    Axis 6:      Downstream system outcome (+1 outcome_clean, -1 outcome_corrupt)
    Axis 7:      Severity polarity
    Axis 8:      Confidence polarity
    Axis 9:      Epistemic stance
    Axes 10..15: Token category indicators (special, direct_pole, symptom, zone, stance, scale)
    Axis 16:     Cross-axis interaction parity
    """
    vocab: List[str] = []
    vocab.extend(SPECIAL_TOKENS)
    for _, pos_tok, neg_tok in FAULT_AXES:
        vocab.append(pos_tok)
        vocab.append(neg_tok)
    vocab.extend([OUTCOME_AXIS[1], OUTCOME_AXIS[2]])
    vocab.extend(SYMPTOM_PROFILES.keys())
    vocab.extend(PROBE_ZONES)
    vocab.extend(tok for tok, _ in POLARITY_TOKENS)
    vocab.extend(tok for tok, _ in SEVERITY_TOKENS)
    vocab.extend(tok for tok, _ in CONFIDENCE_TOKENS)

    token_to_id = {tok: idx for idx, tok in enumerate(vocab)}

    axis_names = [ax for ax, _, _ in FAULT_AXES] + [
        "outcome",
        "severity",
        "confidence",
        "stance",
        "is_special",
        "is_direct_pole",
        "is_symptom",
        "is_zone",
        "is_stance",
        "is_scale",
        "interaction_parity",
    ]

    K = len(axis_names)
    V = len(vocab)
    D = np.zeros((K, V), dtype=np.float32)
    axis_idx = {name: i for i, name in enumerate(axis_names)}

    for tok in SPECIAL_TOKENS:
        D[axis_idx["is_special"], token_to_id[tok]] = 1.0

    for ax_name, pos_tok, neg_tok in FAULT_AXES:
        ai = axis_idx[ax_name]
        D[ai, token_to_id[pos_tok]] = +1.0
        D[ai, token_to_id[neg_tok]] = -1.0
        D[axis_idx["is_direct_pole"], token_to_id[pos_tok]] = 1.0
        D[axis_idx["is_direct_pole"], token_to_id[neg_tok]] = 1.0

    # Outcome antipodal pair on axis 6
    D[axis_idx["outcome"], token_to_id[OUTCOME_AXIS[1]]] = +1.0
    D[axis_idx["outcome"], token_to_id[OUTCOME_AXIS[2]]] = -1.0
    D[axis_idx["is_scale"], token_to_id[OUTCOME_AXIS[1]]] = 0.5
    D[axis_idx["is_scale"], token_to_id[OUTCOME_AXIS[2]]] = 0.5

    for sym, profile in SYMPTOM_PROFILES.items():
        ti = token_to_id[sym]
        D[axis_idx["is_symptom"], ti] = 1.0
        parity = 1.0
        for ax_name, val in profile.items():
            D[axis_idx[ax_name], ti] = float(val)
            parity *= float(val)
        D[axis_idx["interaction_parity"], ti] = parity * 0.5

    for zi, ztok in enumerate(PROBE_ZONES):
        ti = token_to_id[ztok]
        D[axis_idx["is_zone"], ti] = 1.0
        angle = 2.0 * np.pi * zi / len(PROBE_ZONES)
        D[zi % len(FAULT_AXES), ti] = 0.6
        D[axis_idx["interaction_parity"], ti] = float(np.cos(angle)) * 0.5

    for tok, val in POLARITY_TOKENS:
        ti = token_to_id[tok]
        D[axis_idx["stance"], ti] = val
        D[axis_idx["is_stance"], ti] = 1.0

    for tok, val in SEVERITY_TOKENS:
        ti = token_to_id[tok]
        D[axis_idx["severity"], ti] = val
        D[axis_idx["is_scale"], ti] = 1.0

    for tok, val in CONFIDENCE_TOKENS:
        ti = token_to_id[tok]
        D[axis_idx["confidence"], ti] = val
        D[axis_idx["is_scale"], ti] = 1.0

    # Keep <unk> strictly zero (as in Daughter) and row-center all contrast/feature rows (0..9)
    # while leaving category indicator rows (10..15) uncentered so full row rank 17 is preserved.
    unk_idx = token_to_id["<unk>"]
    D[:, unk_idx] = 0.0
    for r in range(10):
        nz_mask = np.ones(V, dtype=bool)
        nz_mask[unk_idx] = False
        D[r, nz_mask] -= D[r, nz_mask].mean()

    col_norms = np.linalg.norm(D, axis=0, keepdims=True)
    D = np.where(col_norms > 1e-6, D / np.maximum(col_norms, 1.0), D).astype(np.float32)
    D[:, unk_idx] = 0.0

    return DomainOntology(
        vocab=vocab,
        token_to_id=token_to_id,
        axis_names=axis_names,
        descriptors=D,
        fault_axes=list(FAULT_AXES),
        symptom_profiles={k: dict(v) for k, v in SYMPTOM_PROFILES.items()},
        discovered_axes=[],
    )
