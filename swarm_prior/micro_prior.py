"""Daughter-faithful tiny live-retraining micro-LM ("Swarm Prior").

Preserves ALL FOUR core fast-convergence architectural mechanisms audited inside
OpenAI EIM-1's Daughter checkpoint:
  1. Descriptor-factored input/output matrices:
       embed   = (input_word  + input_meaning  @ D).T
       unembed = (output_word + output_meaning @ D).T
  2. Shifted-key induction heads (first half of each key comes from t-1).
  3. FIXED multi-scale temporal positional buffers (non-trainable):
       B(d) = b - a * ln(1 + |d - 1|)
     with steep local decay (a=2.50), broader contextual decay (a=0.70), and
     long-range copy pointer (a=0.45, b=+0.70) peaking at lag d=1.
  4. Position-invariant empirical unigram log-prior bias:
       vocab_bias[w] = ln(V * (count(w) + 1) / (N + V))
     plus joint generate + pointer-copy softmax and dropout=0.03.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    return x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()


def build_daughter_position_bias(max_len: int, slope: float, intercept: float = 0.0) -> torch.Tensor:
    """Exact Daughter multi-scale log-decay positional bias: B(d) = b - a * ln(1 + |d - 1|).

    Peaks at lag d = 1 (the immediately preceding token) to pair with shifted keys;
    strictly causal (future entries lag < 0 are masked to -inf during attention).
    """
    t = np.arange(max_len, dtype=np.float32)
    lag = t[:, None] - t[None, :]
    bias = np.float32(intercept) - np.float32(slope) * np.log(1.0 + np.abs(lag - 1.0)).astype(np.float32)
    bias = np.where(lag >= 0, bias, 0.0).astype(np.float32)
    return torch.from_numpy(bias)


# Multi-scale temporal head slopes matching Daughter's (2.50 local -> 0.70 contextual) spectrum
_HEAD_SLOPES_BY_COUNT: Dict[int, Tuple[float, ...]] = {
    1: (1.20,),
    2: (2.50, 0.70),
    3: (2.50, 1.15, 0.55),
    4: (2.50, 1.35, 0.70, 0.35),
}


@dataclass
class MicroPriorConfig:
    vocab_size: int
    num_descriptors: int
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 4
    head_width: int = 16
    mlp_dim: int = 128
    max_len: int = 64
    word_residual_scale: float = 0.25
    dropout: float = 0.03


class ShiftedKeyHead(nn.Module):
    """Shifted-key attention head with fixed Daughter multi-scale temporal bias B(d)."""

    def __init__(self, d_model: int, head_width: int, max_len: int, slope: float, intercept: float = 0.0):
        super().__init__()
        assert head_width % 2 == 0, "head_width must be even for shifted-key split"
        self.head_width = head_width
        self.half = head_width // 2
        self.slope = slope
        self.intercept = intercept
        self.q = nn.Linear(d_model, head_width, bias=False)
        self.k = nn.Linear(d_model, head_width, bias=False)
        self.v = nn.Linear(d_model, head_width, bias=False)
        self.o = nn.Linear(head_width, d_model, bias=False)
        self.register_buffer("pos_bias", build_daughter_position_bias(max_len, slope, intercept))

    def scores(self, h: torch.Tensor) -> torch.Tensor:
        T = h.shape[1]
        q = self.q(h)
        k = self.k(h)
        k_prev = F.pad(k[:, :-1, : self.half], (0, 0, 1, 0))
        k_shifted = torch.cat([k_prev, k[:, :, self.half :]], dim=-1)
        s = (q @ k_shifted.transpose(1, 2)) / math.sqrt(self.head_width)
        s = s + self.pos_bias[:T, :T]
        mask = torch.ones(T, T, dtype=torch.bool, device=h.device).tril()
        return s.masked_fill(~mask, -torch.inf)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        attn = self.scores(h).softmax(dim=-1)
        return self.o(attn @ self.v(h))


class PointerHead(nn.Module):
    """Shifted-key copy pointer with Daughter's long-range temporal buffer (a=0.45, b=+0.70)."""

    def __init__(self, d_model: int, head_width: int, max_len: int, slope: float = 0.45, intercept: float = 0.70):
        super().__init__()
        assert head_width % 2 == 0
        self.head_width = head_width
        self.half = head_width // 2
        self.slope = slope
        self.intercept = intercept
        self.q = nn.Linear(d_model, head_width, bias=False)
        self.k = nn.Linear(d_model, head_width, bias=False)
        self.register_buffer("pos_bias", build_daughter_position_bias(max_len, slope, intercept))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        T = h.shape[1]
        q = self.q(h)
        k = self.k(h)
        k_prev = F.pad(k[:, :-1, : self.half], (0, 0, 1, 0))
        k_shifted = torch.cat([k_prev, k[:, :, self.half :]], dim=-1)
        s = (q @ k_shifted.transpose(1, 2)) / math.sqrt(self.head_width)
        s = s + self.pos_bias[:T, :T]
        mask = torch.ones(T, T, dtype=torch.bool, device=h.device).tril()
        return s.masked_fill(~mask, -torch.inf)


class MicroPriorBlock(nn.Module):
    def __init__(self, cfg: MicroPriorConfig):
        super().__init__()
        slopes = _HEAD_SLOPES_BY_COUNT.get(
            cfg.n_heads,
            tuple(np.geomspace(2.50, 0.45, cfg.n_heads).tolist()),
        )
        self.heads = nn.ModuleList(
            [
                ShiftedKeyHead(cfg.d_model, cfg.head_width, cfg.max_len, slope=float(s), intercept=0.0)
                for s in slopes
            ]
        )
        self.fc1 = nn.Linear(cfg.d_model, cfg.mlp_dim, bias=False)
        self.fc2 = nn.Linear(cfg.mlp_dim, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = rms_norm(x)
        attn_sum = sum(head(h) for head in self.heads)
        x = x + self.drop(attn_sum)
        act = F.relu(self.fc1(rms_norm(x)))
        x = x + self.drop(self.fc2(act))
        return x


class MicroPrior(nn.Module):
    """Daughter-faithful compact live-retraining predictive prior with structured relational basis."""

    def __init__(self, cfg: MicroPriorConfig, descriptors: np.ndarray):
        super().__init__()
        self.cfg = cfg
        D = torch.as_tensor(descriptors, dtype=torch.float32)
        assert D.shape == (cfg.num_descriptors, cfg.vocab_size)
        self.register_buffer("D", D)

        # Position-invariant empirical unigram log-prior bias (exact Daughter formula)
        self.register_buffer("vocab_bias", torch.zeros(cfg.vocab_size, dtype=torch.float32))

        # Factored input/output tables: token residual + meaning projection @ D
        self.input_word = nn.Parameter(
            torch.randn(cfg.d_model, cfg.vocab_size) * (0.04 * cfg.word_residual_scale)
        )
        self.input_meaning = nn.Parameter(
            torch.randn(cfg.d_model, cfg.num_descriptors) * 0.15
        )
        self.output_word = nn.Parameter(
            torch.randn(cfg.d_model, cfg.vocab_size) * (0.04 * cfg.word_residual_scale)
        )
        self.output_meaning = nn.Parameter(
            torch.randn(cfg.d_model, cfg.num_descriptors) * 0.15
        )

        self.blocks = nn.ModuleList([MicroPriorBlock(cfg) for _ in range(cfg.n_layers)])
        self.pointer = PointerHead(cfg.d_model, cfg.head_width, cfg.max_len, slope=0.45, intercept=0.70)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def update_empirical_unigram_bias(self, sequences: List[List[int]]) -> None:
        """Set position-invariant log-prior bias: ln(V * (count(w) + 1) / (N + V))."""
        V = self.cfg.vocab_size
        counts = np.ones(V, dtype=np.float64)  # add-one smoothing (exact Daughter recipe)
        for seq in sequences:
            for tid in seq[1:]:
                if 0 <= tid < V:
                    counts[tid] += 1.0
        total = float(counts.sum())
        bias = np.log((counts * V) / total).astype(np.float32)
        self.vocab_bias = torch.from_numpy(bias).to(self.D.device)

    def expand_basis(self, new_descriptors: np.ndarray, seed: int = 0) -> None:
        """Warm-expand MicroPrior in-place when the swarm mints a new orthogonal descriptor axis."""
        dev = next(self.parameters()).device
        D_new = torch.as_tensor(new_descriptors, dtype=torch.float32, device=dev)
        K_new, V_new = D_new.shape
        K_old, V_old = self.D.shape
        assert K_new >= K_old and V_new >= V_old
        dK = K_new - K_old
        dV = V_new - V_old

        gen = torch.Generator(device="cpu").manual_seed(seed + K_new * 97 + V_new * 13)
        with torch.no_grad():
            if dV > 0:
                pad_in_w = torch.zeros(self.cfg.d_model, dV, device=dev)
                pad_out_w = torch.zeros(self.cfg.d_model, dV, device=dev)
                pad_vb = torch.zeros(dV, device=dev, dtype=torch.float32)
                self.input_word = nn.Parameter(torch.cat([self.input_word.data, pad_in_w], dim=1))
                self.output_word = nn.Parameter(torch.cat([self.output_word.data, pad_out_w], dim=1))
                self.vocab_bias = torch.cat([self.vocab_bias, pad_vb], dim=0)
            if dK > 0:
                pad_in_m = (torch.randn(self.cfg.d_model, dK, generator=gen) * 0.08).to(dev)
                pad_out_m = (torch.randn(self.cfg.d_model, dK, generator=gen) * 0.08).to(dev)
                self.input_meaning = nn.Parameter(torch.cat([self.input_meaning.data, pad_in_m], dim=1))
                self.output_meaning = nn.Parameter(torch.cat([self.output_meaning.data, pad_out_m], dim=1))

            self.D = D_new
            self.cfg.vocab_size = V_new
            self.cfg.num_descriptors = K_new

    def _tables(self) -> Tuple[torch.Tensor, torch.Tensor]:
        embed = (self.input_word + self.input_meaning @ self.D).T       # [V, d_model]
        unembed = (self.output_word + self.output_meaning @ self.D).T   # [V, d_model]
        return embed, unembed

    def forward_probs(self, ids: torch.Tensor) -> torch.Tensor:
        """Return next-token probabilities [B, T, V] for every prefix position."""
        B, T = ids.shape
        assert T <= self.cfg.max_len, f"Sequence len {T} > max_len {self.cfg.max_len}"
        embed, unembed = self._tables()
        x = embed[ids]
        for block in self.blocks:
            x = block(x)
        x = rms_norm(x)
        gen_logits = x @ unembed.T + self.vocab_bias                    # [B, T, V] position-invariant!
        copy_logits = self.pointer(x)                                   # [B, T, T]
        both = torch.cat([gen_logits, copy_logits], dim=-1).softmax(dim=-1)
        p_gen = both[..., : self.cfg.vocab_size]
        p_copy = both[..., self.cfg.vocab_size :]
        copied = torch.zeros_like(p_gen).scatter_add_(
            2, ids[:, None, :].expand(-1, T, -1), p_copy
        )
        probs = (p_gen + copied).clamp_min(1e-9)
        probs = probs / probs.sum(dim=-1, keepdim=True)
        return probs

    def forward_log_probs(self, ids: torch.Tensor) -> torch.Tensor:
        return self.forward_probs(ids).log()

    def sequence_nll_bits(self, seq_ids: List[int], device: Optional[torch.device] = None) -> float:
        """Exact negative log-likelihood in bits for predicting seq_ids[1:] from seq_ids[:-1]."""
        if len(seq_ids) < 2:
            return 0.0
        dev = device or next(self.parameters()).device
        self.eval()
        with torch.no_grad():
            x = torch.tensor([seq_ids[:-1]], dtype=torch.long, device=dev)
            y = torch.tensor(seq_ids[1:], dtype=torch.long, device=dev)
            probs = self.forward_probs(x)[0]  # [L-1, V]
            p_true = probs[torch.arange(len(y), device=dev), y]
            return float((-torch.log2(p_true)).sum().item())

    def fit_corpus(
        self,
        sequences: List[List[int]],
        steps: int = 120,
        lr: float = 4e-3,
        batch_size: int = 32,
        weight_decay: float = 1e-2,
        label_smoothing: float = 0.025,
        seed: int = 0,
    ) -> Dict[str, float]:
        """Fast online retraining on recent swarm transcripts (updates empirical unigram bias first)."""
        if not sequences:
            return {"initial_bpt": 0.0, "final_bpt": 0.0}

        self.update_empirical_unigram_bias(sequences)

        dev = next(self.parameters()).device
        max_len = min(self.cfg.max_len, max(len(s) for s in sequences))
        xs = np.zeros((len(sequences), max_len - 1), dtype=np.int64)
        ys = np.full((len(sequences), max_len - 1), -100, dtype=np.int64)
        for i, seq in enumerate(sequences):
            s = seq[:max_len]
            L = len(s) - 1
            if L <= 0:
                continue
            xs[i, :L] = s[:-1]
            ys[i, :L] = s[1:]

        x_all = torch.tensor(xs, dtype=torch.long, device=dev)
        y_all = torch.tensor(ys, dtype=torch.long, device=dev)
        N = x_all.shape[0]

        gen = torch.Generator(device="cpu").manual_seed(seed)
        opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)

        self.train()
        initial_bpt = None
        final_bpt = 0.0
        for _ in range(steps):
            if N <= batch_size:
                idx = torch.arange(N, device=dev)
            else:
                idx = torch.randint(0, N, (batch_size,), generator=gen).to(dev)
            lp = self.forward_log_probs(x_all[idx])
            flat_lp = lp.reshape(-1, self.cfg.vocab_size)
            flat_y = y_all[idx].reshape(-1)
            valid = flat_y != -100
            if label_smoothing > 0.0 and valid.any():
                nll = F.nll_loss(flat_lp[valid], flat_y[valid])
                smooth = -flat_lp[valid].mean()
                loss = (1.0 - label_smoothing) * nll + label_smoothing * smooth
            else:
                loss = F.nll_loss(flat_lp, flat_y, ignore_index=-100)
            bpt = float(loss.item() / math.log(2.0))
            if initial_bpt is None:
                initial_bpt = bpt
            final_bpt = bpt
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            opt.step()

        self.eval()
        return {"initial_bpt": float(initial_bpt or 0.0), "final_bpt": float(final_bpt)}
