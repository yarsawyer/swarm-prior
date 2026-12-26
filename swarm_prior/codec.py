"""Lossless predictive arithmetic coding, exact fixed-field baseline, & residual geometry.

1. fixed_field_schema_bits():
   Exact non-adaptive bit cost of a rigid schema-aware fixed-field encoder for
   the same structured message. Explicitly separates Ontology/Schema compression
   (English -> Fixed-Field) from Pure Neural Predictive compression
   (Fixed-Field -> Live MicroPrior).

2. ArithmeticCodec:
   Real integer range-coder backed by MicroPrior's next-token probabilities.
   Every encode is verified bit-exact lossless on decode.

3. Collective Residual Sensor:
   Computes descriptor residuals r_t = D @ (e_{x_t} - P_t) and measures
   cross-agent coherence and irreducible surprise (surprise that persists even
   after online retraining within the current basis).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import numpy as np
import torch

from .micro_prior import MicroPrior


PRECISION_BITS = 32
FULL_RANGE = 1 << PRECISION_BITS
HALF_RANGE = FULL_RANGE >> 1
QUARTER_RANGE = HALF_RANGE >> 1
THREE_QUARTERS = HALF_RANGE + QUARTER_RANGE
CDF_SCALE = 1 << 16

# Canonical fixed tensor dimensions for bit-exact sender/receiver agreement on CPU BLAS
CANONICAL_CODEC_BATCH = 128
CANONICAL_CODEC_LEN = 24
PRE_OUTCOME_MIN_TOKENS = 8
PRE_OUTCOME_MAX_TOKENS = 10


def length_header_bits(n_discovered_axes: int) -> int:
    """Explicit wire framing cost for pre-outcome message token count.

    - 0 discovered axes: body length is fixed at 8 tokens -> 0 header bits.
    - >=1 discovered axes: body length is in {8, 9, 10} -> 2-bit fixed header.
    """
    return 2 if n_discovered_axes > 0 else 0


def encode_length_header_2b(n_tokens: int) -> int:
    """Pack pre-outcome body length in {8, 9, 10} into a 2-bit integer (0..2)."""
    code = int(n_tokens) - PRE_OUTCOME_MIN_TOKENS
    assert 0 <= code <= 2, f"Unsupported variable body token length: {n_tokens}"
    return code


def decode_length_header_2b(header_code: int) -> int:
    """Unpack a 2-bit length header (0..2) back into body token count in {8, 9, 10}."""
    code = int(header_code)
    assert 0 <= code <= 2, f"Invalid 2-bit length header: {header_code}"
    return PRE_OUTCOME_MIN_TOKENS + code


def fixed_field_schema_bits(
    has_discovered_axis: bool = False,
    n_discovered_axes: int | None = None,
) -> float:
    """Exact optimal fixed-field (non-adaptive) bit cost for one structured agent message.

    Fields encoded per agent delta (given shared alert_pole):
      - zone:       1 of 6 zones          -> log2(6)  = 2.585 bits
      - pole_1:     1 of 10 local poles   -> log2(10) = 3.322 bits
      - pole_2:     1 of 9 remaining      -> log2(9)  = 3.170 bits
      - symptom_1:  1 of 24 symptoms      -> log2(24) = 4.585 bits
      - symptom_2:  1 of 23 remaining     -> log2(23) = 4.524 bits
      - severity:   1 of 3 levels         -> log2(3)  = 1.585 bits
      - confidence: 1 of 3 levels         -> log2(3)  = 1.585 bits
      - outcome:    1 of 2 outcomes       -> log2(2)  = 1.000 bit
      - (+1.0 bit per newly discovered binary axis transmitted)
    Delimiters ('->', '<eos>') cost 0 bits in a rigid fixed-field packer.
    """
    base = (
        math.log2(6)
        + math.log2(10)
        + math.log2(9)
        + math.log2(24)
        + math.log2(23)
        + math.log2(3)
        + math.log2(3)
        + math.log2(2)
    )
    extra = int(n_discovered_axes) if n_discovered_axes is not None else (1 if has_discovered_axis else 0)
    return base + float(extra)


def fixed_field_pre_outcome_bits(
    n_discovered_axes: int = 0,
    ternary_discovered: bool = True,
) -> float:
    """Exact pre-outcome fixed-field bit cost (STRICTLY excluding the 1-bit outcome field).

    Encodes ONLY observable pre-outcome telemetry fields:
      zone + pole_1 + pole_2 + symptom_1 + symptom_2 + severity + confidence
      + per-discovered-axis coordinate (log2(3)=1.585b ternary {absent/pos/neg}, or 1.0b binary).
    """
    base_pre = (
        math.log2(6)
        + math.log2(10)
        + math.log2(9)
        + math.log2(24)
        + math.log2(23)
        + math.log2(3)
        + math.log2(3)
    )
    per_disc = math.log2(3) if ternary_discovered else 1.0
    return float(base_pre + per_disc * n_discovered_axes)


def _probs_to_cdf(probs: np.ndarray) -> np.ndarray:
    """Convert probability vector [V] to strictly monotonic integer CDF [V+1]."""
    V = len(probs)
    p = np.asarray(probs, dtype=np.float64)
    p = np.maximum(p, 1e-12)
    p = p / p.sum()
    budget = CDF_SCALE - V
    assert budget > 0
    raw = p * budget
    counts = np.floor(raw).astype(np.int64) + 1
    rem = int(CDF_SCALE - counts.sum())
    if rem > 0:
        frac_order = np.argsort(-(raw - np.floor(raw)))
        counts[frac_order[:rem]] += 1
    elif rem < 0:
        order = np.argsort(-counts)
        for idx in order:
            if rem == 0:
                break
            take = min(int(counts[idx] - 1), -rem)
            counts[idx] -= take
            rem += take
    cdf = np.zeros(V + 1, dtype=np.int64)
    cdf[1:] = np.cumsum(counts)
    assert cdf[-1] == CDF_SCALE
    return cdf


class _BitWriter:
    def __init__(self) -> None:
        self.bits: List[int] = []

    def write(self, bit: int) -> None:
        self.bits.append(bit & 1)

    def to_bytes(self) -> Tuple[bytes, int]:
        n_bits = len(self.bits)
        out = bytearray((n_bits + 7) // 8)
        for i, b in enumerate(self.bits):
            if b:
                out[i >> 3] |= 1 << (7 - (i & 7))
        return bytes(out), n_bits


class _BitReader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0
        self.total_bits = len(data) * 8

    def read(self) -> int:
        if self.pos >= self.total_bits:
            self.pos += 1
            return 0
        byte = self.data[self.pos >> 3]
        bit = (byte >> (7 - (self.pos & 7))) & 1
        self.pos += 1
        return bit


@dataclass
class EncodedPayload:
    payload: bytes
    n_bits: int
    n_tokens: int
    theoretical_bits: float


def encode_from_probs(probs_seq: np.ndarray, message_ids: List[int] | np.ndarray) -> EncodedPayload:
    """Exact 32-bit integer arithmetic coder given precomputed per-step next-token probabilities."""
    low = 0
    high = FULL_RANGE - 1
    pending = 0
    writer = _BitWriter()
    theo_bits = 0.0

    for t, sym_raw in enumerate(message_ids):
        sym = int(sym_raw)
        probs = probs_seq[t]
        theo_bits += float(-np.log2(max(float(probs[sym]), 1e-12)))
        cdf = _probs_to_cdf(probs)
        rng = high - low + 1
        high = low + (rng * int(cdf[sym + 1])) // CDF_SCALE - 1
        low = low + (rng * int(cdf[sym])) // CDF_SCALE

        while True:
            if high < HALF_RANGE:
                writer.write(0)
                for _ in range(pending):
                    writer.write(1)
                pending = 0
            elif low >= HALF_RANGE:
                writer.write(1)
                for _ in range(pending):
                    writer.write(0)
                pending = 0
                low -= HALF_RANGE
                high -= HALF_RANGE
            elif low >= QUARTER_RANGE and high < THREE_QUARTERS:
                pending += 1
                low -= QUARTER_RANGE
                high -= QUARTER_RANGE
            else:
                break
            low = (low << 1) & (FULL_RANGE - 1)
            high = ((high << 1) | 1) & (FULL_RANGE - 1)

    pending += 1
    if low < QUARTER_RANGE:
        writer.write(0)
        for _ in range(pending):
            writer.write(1)
    else:
        writer.write(1)
        for _ in range(pending):
            writer.write(0)

    raw_bytes, n_bits = writer.to_bytes()
    return EncodedPayload(
        payload=raw_bytes,
        n_bits=n_bits,
        n_tokens=len(message_ids),
        theoretical_bits=theo_bits,
    )


def decode_from_probs(probs_seq: np.ndarray, payload: bytes, n_tokens: int) -> List[int]:
    """Exact 32-bit integer arithmetic decoder matching `encode_from_probs` bit-for-bit."""
    low = 0
    high = FULL_RANGE - 1
    reader = _BitReader(payload)
    value = 0
    for _ in range(PRECISION_BITS):
        value = (value << 1) | reader.read()

    out: List[int] = []
    for t in range(n_tokens):
        probs = probs_seq[t]
        cdf = _probs_to_cdf(probs)
        rng = high - low + 1
        scaled = ((value - low + 1) * CDF_SCALE - 1) // rng
        sym = int(np.searchsorted(cdf, scaled, side="right") - 1)
        sym = max(0, min(sym, len(probs) - 1))

        high = low + (rng * int(cdf[sym + 1])) // CDF_SCALE - 1
        low = low + (rng * int(cdf[sym])) // CDF_SCALE

        while True:
            if high < HALF_RANGE:
                pass
            elif low >= HALF_RANGE:
                value -= HALF_RANGE
                low -= HALF_RANGE
                high -= HALF_RANGE
            elif low >= QUARTER_RANGE and high < THREE_QUARTERS:
                value -= QUARTER_RANGE
                low -= QUARTER_RANGE
                high -= QUARTER_RANGE
            else:
                break
            low = (low << 1) & (FULL_RANGE - 1)
            high = ((high << 1) | 1) & (FULL_RANGE - 1)
            value = ((value << 1) | reader.read()) & (FULL_RANGE - 1)

        out.append(sym)
    return out


@torch.no_grad()
def forward_probs_canonical(
    model: MicroPrior,
    rows: Sequence[Sequence[int]],
    device: torch.device | None = None,
    fixed_b: int = CANONICAL_CODEC_BATCH,
    fixed_t: int = CANONICAL_CODEC_LEN,
) -> np.ndarray:
    """Canonical fixed-shape causal inference so sender and independent receiver execute
    the exact same padded tensor shapes and BLAS kernels on the same runtime.

    Because `MicroPrior.forward_probs` is strictly causal, right-padding along T and
    padding batch rows up to `fixed_b` leaves all valid prefix probabilities invariant
    while eliminating batched-vs-sequential FP32 BLAS rounding drift.
    """
    n = len(rows)
    if n == 0:
        return np.zeros((0, fixed_t, model.cfg.vocab_size), dtype=np.float32)
    dev = device or next(model.parameters()).device
    model.eval()
    t_dim = min(fixed_t, model.cfg.max_len)
    out_chunks: List[np.ndarray] = []
    for start in range(0, n, fixed_b):
        chunk = rows[start : start + fixed_b]
        m = len(chunk)
        x = torch.zeros((fixed_b, t_dim), dtype=torch.long, device=dev)
        for i, ids in enumerate(chunk):
            L = len(ids)
            assert L <= t_dim, f"Sequence len {L} exceeds canonical codec len {t_dim}"
            if L > 0:
                x[i, :L] = torch.as_tensor(ids, dtype=torch.long, device=dev)
        pr = model.forward_probs(x)[:m].detach().cpu().numpy()
        out_chunks.append(pr)
    return np.concatenate(out_chunks, axis=0)


@torch.no_grad()
def encode_batch_canonical(
    model: MicroPrior,
    prefix_body_pairs: Sequence[Tuple[Sequence[int], Sequence[int]]],
    device: torch.device | None = None,
    fixed_b: int = CANONICAL_CODEC_BATCH,
    fixed_t: int = CANONICAL_CODEC_LEN,
) -> List[EncodedPayload]:
    """Sender-side canonical fixed-shape arithmetic encoding for a batch of (prefix, body) pairs."""
    if not prefix_body_pairs:
        return []
    full_rows = [list(p) + list(b) for p, b in prefix_body_pairs]
    pr = forward_probs_canonical(model, full_rows, device=device, fixed_b=fixed_b, fixed_t=fixed_t)
    encoded: List[EncodedPayload] = []
    for i, (pref, body) in enumerate(prefix_body_pairs):
        st = len(pref) - 1
        en = st + len(body)
        encoded.append(encode_from_probs(pr[i, st:en, :], body))
    return encoded


@torch.no_grad()
def decode_batch_independent(
    model: MicroPrior,
    prefix_payload_len_triples: Sequence[Tuple[Sequence[int], bytes, int]],
    device: torch.device | None = None,
    fixed_b: int = CANONICAL_CODEC_BATCH,
    fixed_t: int = CANONICAL_CODEC_LEN,
    reverse_batch_order: bool = True,
) -> List[List[int]]:
    """True independent receiver decoding using ONLY (prefix, payload_bytes, n_tokens).

    NEVER receives sender probability tables. Reconstructs every step's probability
    distribution autoregressively from `prefix + decoded_so_far` using canonical
    fixed-shape inference. Reverses receiver row order by default to prove zero
    dependence on matching sender batch indices.
    """
    n_items = len(prefix_payload_len_triples)
    if n_items == 0:
        return []

    order = list(reversed(range(n_items))) if reverse_batch_order else list(range(n_items))
    ordered = [prefix_payload_len_triples[idx] for idx in order]
    max_n = max(int(nt) for _, _, nt in ordered)

    lows = [0] * n_items
    highs = [FULL_RANGE - 1] * n_items
    readers = [_BitReader(pl) for _, pl, _ in ordered]
    values = [0] * n_items
    for i in range(n_items):
        v = 0
        for _ in range(PRECISION_BITS):
            v = (v << 1) | readers[i].read()
        values[i] = v

    decoded: List[List[int]] = [[] for _ in range(n_items)]
    for k in range(max_n):
        rows = [list(ordered[i][0]) + decoded[i] for i in range(n_items)]
        pr = forward_probs_canonical(model, rows, device=device, fixed_b=fixed_b, fixed_t=fixed_t)
        for i, (pref, _, n_tok) in enumerate(ordered):
            if k >= n_tok:
                continue
            probs = pr[i, len(pref) + k - 1]
            cdf = _probs_to_cdf(probs)
            rng = highs[i] - lows[i] + 1
            scaled = ((values[i] - lows[i] + 1) * CDF_SCALE - 1) // rng
            sym = int(np.searchsorted(cdf, scaled, side="right") - 1)
            sym = max(0, min(sym, len(probs) - 1))

            highs[i] = lows[i] + (rng * int(cdf[sym + 1])) // CDF_SCALE - 1
            lows[i] = lows[i] + (rng * int(cdf[sym])) // CDF_SCALE

            while True:
                if highs[i] < HALF_RANGE:
                    pass
                elif lows[i] >= HALF_RANGE:
                    values[i] -= HALF_RANGE
                    lows[i] -= HALF_RANGE
                    highs[i] -= HALF_RANGE
                elif lows[i] >= QUARTER_RANGE and highs[i] < THREE_QUARTERS:
                    values[i] -= QUARTER_RANGE
                    lows[i] -= QUARTER_RANGE
                    highs[i] -= QUARTER_RANGE
                else:
                    break
                lows[i] = (lows[i] << 1) & (FULL_RANGE - 1)
                highs[i] = ((highs[i] << 1) | 1) & (FULL_RANGE - 1)
                values[i] = ((values[i] << 1) | readers[i].read()) & (FULL_RANGE - 1)

            decoded[i].append(sym)

    restored: List[List[int]] = [[] for _ in range(n_items)]
    for pos, orig_idx in enumerate(order):
        restored[orig_idx] = decoded[pos]
    return restored


class ArithmeticCodec:
    """Exact lossless predictive arithmetic coder powered by a shared MicroPrior."""

    def __init__(self, model: MicroPrior, device: torch.device | None = None):
        self.model = model
        self.device = device or next(model.parameters()).device

    @torch.no_grad()
    def _next_probs(self, prefix: List[int]) -> np.ndarray:
        self.model.eval()
        x = torch.tensor([prefix[-self.model.cfg.max_len :]], dtype=torch.long, device=self.device)
        p = self.model.forward_probs(x)[0, -1].detach().cpu().numpy()
        return p

    def encode(self, prefix_ids: List[int], message_ids: List[int]) -> EncodedPayload:
        """Compress message_ids given shared prefix_ids into an exact bit stream."""
        assert len(prefix_ids) >= 1, "Need at least <bos> in prefix"
        low = 0
        high = FULL_RANGE - 1
        pending = 0
        writer = _BitWriter()
        ctx = list(prefix_ids)
        theo_bits = 0.0

        for sym in message_ids:
            probs = self._next_probs(ctx)
            theo_bits += float(-np.log2(max(float(probs[sym]), 1e-12)))
            cdf = _probs_to_cdf(probs)
            rng = high - low + 1
            high = low + (rng * int(cdf[sym + 1])) // CDF_SCALE - 1
            low = low + (rng * int(cdf[sym])) // CDF_SCALE

            while True:
                if high < HALF_RANGE:
                    writer.write(0)
                    for _ in range(pending):
                        writer.write(1)
                    pending = 0
                elif low >= HALF_RANGE:
                    writer.write(1)
                    for _ in range(pending):
                        writer.write(0)
                    pending = 0
                    low -= HALF_RANGE
                    high -= HALF_RANGE
                elif low >= QUARTER_RANGE and high < THREE_QUARTERS:
                    pending += 1
                    low -= QUARTER_RANGE
                    high -= QUARTER_RANGE
                else:
                    break
                low = (low << 1) & (FULL_RANGE - 1)
                high = ((high << 1) | 1) & (FULL_RANGE - 1)

            ctx.append(sym)

        pending += 1
        if low < QUARTER_RANGE:
            writer.write(0)
            for _ in range(pending):
                writer.write(1)
        else:
            writer.write(1)
            for _ in range(pending):
                writer.write(0)

        raw_bytes, n_bits = writer.to_bytes()
        return EncodedPayload(
            payload=raw_bytes,
            n_bits=n_bits,
            n_tokens=len(message_ids),
            theoretical_bits=theo_bits,
        )

    def decode(self, prefix_ids: List[int], payload: bytes, n_tokens: int) -> List[int]:
        """Losslessly reconstruct message_ids using only shared prefix_ids + MicroPrior."""
        assert len(prefix_ids) >= 1
        low = 0
        high = FULL_RANGE - 1
        reader = _BitReader(payload)
        value = 0
        for _ in range(PRECISION_BITS):
            value = (value << 1) | reader.read()

        ctx = list(prefix_ids)
        out: List[int] = []

        for _ in range(n_tokens):
            probs = self._next_probs(ctx)
            cdf = _probs_to_cdf(probs)
            rng = high - low + 1
            scaled = ((value - low + 1) * CDF_SCALE - 1) // rng
            sym = int(np.searchsorted(cdf, scaled, side="right") - 1)
            sym = max(0, min(sym, len(probs) - 1))

            high = low + (rng * int(cdf[sym + 1])) // CDF_SCALE - 1
            low = low + (rng * int(cdf[sym])) // CDF_SCALE

            while True:
                if high < HALF_RANGE:
                    pass
                elif low >= HALF_RANGE:
                    value -= HALF_RANGE
                    low -= HALF_RANGE
                    high -= HALF_RANGE
                elif low >= QUARTER_RANGE and high < THREE_QUARTERS:
                    value -= QUARTER_RANGE
                    low -= QUARTER_RANGE
                    high -= QUARTER_RANGE
                else:
                    break
                low = (low << 1) & (FULL_RANGE - 1)
                high = ((high << 1) | 1) & (FULL_RANGE - 1)
                value = ((value << 1) | reader.read()) & (FULL_RANGE - 1)

            out.append(sym)
            ctx.append(sym)

        return out


@torch.no_grad()
def compute_token_residuals(
    model: MicroPrior,
    seq_ids: List[int],
    descriptors: np.ndarray,
    device: torch.device | None = None,
    start_pos: int = 0,
    outcome_ids: Tuple[int, int] | None = None,
) -> Tuple[np.ndarray, float, float, float]:
    """Compute message-averaged descriptor residual r = mean_t D @ (e_{x_t} - P_t).

    Also returns exact predictive accuracy and cross-entropy bits on the
    downstream outcome token (if outcome_ids=(clean_id, corrupt_id) is passed),
    enabling direct evaluation of whether the current ontology can predict outcomes.
    """
    if len(seq_ids) < 2:
        return np.zeros(descriptors.shape[0], dtype=np.float64), 0.0, 0.0, 0.0
    dev = device or next(model.parameters()).device
    model.eval()
    x = torch.tensor([seq_ids[:-1]], dtype=torch.long, device=dev)
    probs = model.forward_probs(x)[0].detach().cpu().numpy()[start_pos:]
    targets = np.asarray(seq_ids[1 + start_pos :], dtype=np.int64)
    L = len(targets)

    diff = -probs.astype(np.float64)
    diff[np.arange(L), targets] += 1.0

    # Use matching vocab slice if model & descriptors grew
    V_use = min(diff.shape[1], descriptors.shape[1])
    res_steps = diff[:, :V_use] @ descriptors[:, :V_use].T.astype(np.float64)
    mean_res = res_steps.mean(axis=0)
    p_true = np.maximum(probs[np.arange(L), targets], 1e-12)
    mean_surprisal = float((-np.log2(p_true)).mean())

    outcome_acc = 0.0
    outcome_bits = 0.0
    if outcome_ids is not None:
        c_id, f_id = outcome_ids
        for step_i, t_id in enumerate(targets):
            if t_id in (c_id, f_id):
                p_c = float(probs[step_i, c_id])
                p_f = float(probs[step_i, f_id])
                pred_id = c_id if p_c >= p_f else f_id
                outcome_acc = 1.0 if pred_id == t_id else 0.0
                # Conditional binary cross-entropy over {clean, corrupt}
                p_norm = (p_c if t_id == c_id else p_f) / max(p_c + p_f, 1e-12)
                outcome_bits = float(-np.log2(max(p_norm, 1e-12)))
                break

    return mean_res, mean_surprisal, outcome_acc, outcome_bits


def collective_residual_metrics(
    agent_residuals: List[np.ndarray],
    axis_slice: slice = slice(0, 7),
) -> Dict[str, float | np.ndarray]:
    """Measure whether independent agents are surprised in the SAME relational direction."""
    if not agent_residuals:
        return {
            "individual_norm": 0.0,
            "collective_norm": 0.0,
            "alignment_ratio": 0.0,
            "coherence_z": 0.0,
            "mean_vector": np.zeros(7, dtype=np.float64),
        }
    R = np.stack([r[axis_slice] for r in agent_residuals], axis=0)
    N = R.shape[0]
    mean_vec = R.mean(axis=0)
    ind_norms = np.linalg.norm(R, axis=1)
    ind_norm = float(ind_norms.mean())
    col_norm = float(np.linalg.norm(mean_vec))
    sum_sq = float((R ** 2).sum())
    sum_vec_sq = float((R.sum(axis=0) ** 2).sum())
    alignment = sum_vec_sq / (N * sum_sq + 1e-12)
    coherence_z = (col_norm * np.sqrt(N)) / (ind_norm + 1e-12)
    return {
        "individual_norm": ind_norm,
        "collective_norm": col_norm,
        "alignment_ratio": float(alignment),
        "coherence_z": float(coherence_z),
        "mean_vector": mean_vec,
    }
