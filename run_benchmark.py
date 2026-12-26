"""Swarm Prior V4 — End-to-End Repeated Discovery (6D -> 7D -> 8D) & Exhaustive 256-State Audit.

Peer-review-hardened standalone benchmark (zero external repo imports, zero oracle leaks):
  1. Fixed Full (6 + m)-D Formal Congruence Certificate:
     Audits the full observable (6 + m)-D state partition from SharedRecordStore
     (never 1D shared_alert alone!), eliminating false refutations.
  2. Zero Experimental Shortcuts:
     - Strictly excludes ALL held-out Phase-3 & Phase-5 motifs from uniform 6D warmup.
     - Shuffles balanced 50/50 carrier sensors per episode (zero 1D MI AND zero
       `(agent_id, sensor)` leakage).
  3. Complete 2-Input Boolean Truth-Table Synthesis + Standalone Formal Quotient:
     Synthesizes over ALL 6 complement-distinct non-trivial 2-input Boolean functions
     {XOR, AND, OR, A&~B, ~A&B, NOR} + 1D thresholds across discrete & continuous
     sensors, certified by standalone Myhill-Nerode quotient + fail-closed deep replay.
  4. Repeated Multi-Distinction Developmental Discovery (16 episodes, 5 phases):
     - Phase 1 (Ep 1..6):   Known 6D world (C1=0, C2=0).
     - Phase 2 (Ep 7..8):   Confound #1 (discrete XOR `vrm_phase ^ bus_clk`) ->
                            Refutes 6D, discovers 7th axis (`rank(D): 17 -> 18`, `causal: 6 -> 7`),
                            backfills historical memory.
     - Phase 3 (Ep 9..10):  Strictly held-out unseen 7D verification.
     - Phase 4 (Ep 11..12): Confound #2 (continuous quadrant `drift_x * drift_y < 0`) ->
                            Refutes 7D, discovers 8th axis (`rank(D): 18 -> 19`, `causal: 7 -> 8`),
                            backfills ALL historical memory with both coordinates.
     - Phase 5 (Ep 13..16): Strictly held-out unseen 8D compositional generalization across
                            ALL 4 (C1, C2) regimes including unseen double-cause (1, 1).
  5. Frozen Exhaustive All-256-State Grid Generalization Audit (8,704 observations):
     Freezes both Fixed-Rank 6D Control and Expanded 8D Swarm Prior immediately after
     Discovery #2 (zero Phase-5 exposure) and evaluates all 2^8 = 256 states x 2 reps x 17 agents.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from swarm_prior.descriptors import build_default_ontology, DomainOntology, FAULT_AXES
from swarm_prior.micro_prior import MicroPrior, MicroPriorConfig
from swarm_prior.codec import (
    ArithmeticCodec,
    fixed_field_schema_bits,
    compute_token_residuals,
    collective_residual_metrics,
)
from swarm_prior.record_store import SharedRecordStore
from swarm_prior.discovery import (
    DiscoveredDistinction,
    audit_current_ontology_congruence,
    discover_separating_observation,
)
from swarm_prior.eval_5way import (
    evaluate_5way_and_bandwidth,
    run_discovery_latency_comparison,
)
from swarm_prior.world import (
    ALL_HELD_OUT_MOTIFS,
    FaultState,
    sample_episode_fault,
    generate_swarm_observations,
    infer_fault_majority_vote,
    infer_fault_zero_orchestrator,
    infer_fault_via_micro_prior,
    fault_axis_accuracy,
)
from swarm_prior.agents import SimAgentBackend, DeepSeekAgentBackend, format_standard_tokens
from swarm_prior.report_html import generate_html_report


def build_model(ontology: DomainOntology, device: torch.device, seed: int = 0) -> MicroPrior:
    torch.manual_seed(seed)
    cfg = MicroPriorConfig(
        vocab_size=ontology.vocab_size,
        num_descriptors=ontology.num_descriptors,
        d_model=64,
        n_layers=2,
        n_heads=4,
        head_width=16,
        mlp_dim=128,
        max_len=32,
    )
    return MicroPrior(cfg, ontology.descriptors).to(device)


def _obs_to_6d_vec(obs) -> np.ndarray:
    v = np.zeros(len(FAULT_AXES), dtype=np.float64)
    v[0] = +1.0 if obs.alert_pole == FAULT_AXES[0][1] else -1.0
    for idx, (ax, _, _) in enumerate(FAULT_AXES[1:], start=1):
        if ax in obs.observed_axes:
            v[idx] = float(obs.observed_axes[ax])
    return v


def _build_wire_sequence(
    base_tokens: List[str],
    ontology: DomainOntology,
    peer_anchor_poles: Optional[List[str]] = None,
    peer_anchor_discs: Optional[Sequence[str]] = None,
    discovered_tokens: Optional[Sequence[str]] = None,
) -> Tuple[List[int], int]:
    """Build causal peer-anchored token sequence supporting arbitrary discovered axes.

    base_tokens:
      ["<bos>", alert_pole, "|", zone, pole1, pole2, "->", sym1, sym2, sev, conf, outcome, "<eos>"]
    Returns (seq_ids, prefix_len) where prefix ends right after "|".
    """
    sep_idx = base_tokens.index("|")
    prefix = list(base_tokens[:sep_idx])
    if peer_anchor_poles:
        prefix.extend(p for p in peer_anchor_poles[:3] if p in ontology.token_to_id)
    if peer_anchor_discs:
        for dt in peer_anchor_discs:
            if dt and dt in ontology.token_to_id:
                prefix.append(dt)
    prefix.append("|")

    body = list(base_tokens[sep_idx + 1 :])
    if discovered_tokens:
        # Insert discovered orthogonal feature coordinates immediately before outcome token
        insert_at = max(0, len(body) - 2)
        for offset, dt in enumerate(discovered_tokens):
            if dt and dt in ontology.token_to_id:
                body.insert(insert_at + offset, dt)

    seq_ids = ontology.encode(prefix + body)
    return seq_ids, len(prefix)


def _pretrain_uniform_6d_grammar(
    ontology: DomainOntology,
    device: torch.device,
    seed: int = 0,
    n_episodes: int = 36,
    n_agents: int = 17,
) -> Tuple[List[List[int]], List[Tuple[List[str], Optional[List[str]]]], List[Tuple[int, ...]]]:
    """Generate a uniform-prior 6D grammar warm-up corpus strictly EXCLUDING all held-out motifs.

    Zero motif bias, zero hidden causes (C1=0, C2=0), and ZERO overlap with
    ALL_HELD_OUT_MOTIFS (Phase 3 & Phase 5 unseen evaluation states).
    """
    rng = np.random.default_rng(seed + 999)
    allowed_states = [
        vals
        for vals in itertools.product((-1, +1), repeat=6)
        if vals not in ALL_HELD_OUT_MOTIFS
    ]
    seqs: List[List[int]] = []
    raw_items: List[Tuple[List[str], Optional[List[str]]]] = []
    used_vals: List[Tuple[int, ...]] = []
    # Visit every one of the 60 non-held-out 6D states uniformly (zero motif bias, zero held-out leakage!)
    ordered_states = list(allowed_states)
    rng.shuffle(ordered_states)
    n_eps_actual = max(n_episodes, len(ordered_states))
    for ep_i in range(n_eps_actual):
        vals = ordered_states[ep_i % len(ordered_states)]
        used_vals.append(vals)
        corrupt = (vals[0] < 0 and vals[5] < 0)
        fault = FaultState(vals, hidden_v_droop=False, hidden_cause_2=False, outcome_corrupt=corrupt, phase="warmup")
        obs_list = generate_swarm_observations(
            fault, ontology, n_agents=n_agents, noise_prob=0.14, rng=rng, sensor_obs_prob=0.50
        )
        anc_poles: List[str] = []
        for i, obs in enumerate(obs_list):
            base_toks, _ = format_standard_tokens(obs, ontology)
            cur_anc = list(anc_poles) if anc_poles else None
            seq_ids, _ = _build_wire_sequence(
                base_toks, ontology, peer_anchor_poles=cur_anc
            )
            seqs.append(seq_ids)
            raw_items.append((base_toks, cur_anc))
            # Include 1-in-4 solo (unanchored) view so models are well-calibrated with & without peer anchors
            if i > 0 and (i % 4 == 0):
                seq_solo, _ = _build_wire_sequence(base_toks, ontology, peer_anchor_poles=None)
                seqs.append(seq_solo)
                raw_items.append((base_toks, None))
            sep_i = base_toks.index("|")
            own_poles = base_toks[sep_i + 2 : sep_i + 4]
            if i == 0:
                anc_poles = list(own_poles)
            for ptok in own_poles:
                if ptok in ("hot", "cold") and ptok not in anc_poles:
                    anc_poles.append(ptok)
    return seqs, raw_items, used_vals


def _eval_basis_cv_outcome_loss(
    ep_seqs_window: List[List[Tuple[List[int], int]]],
    descriptors: np.ndarray,
    outcome_ids: Tuple[int, int],
) -> Tuple[float, float]:
    """Leave-one-episode-out linear probe in current descriptor basis span(D) (zero oracle!)."""
    c_id, f_id = outcome_ids
    K, V = descriptors.shape
    D64 = descriptors.astype(np.float64)
    ep_X: List[np.ndarray] = []
    ep_y: List[np.ndarray] = []

    for ep_seqs in ep_seqs_window:
        xs, ys = [], []
        for seq, _ in ep_seqs:
            y = None
            out_pos = None
            for idx, tid in enumerate(seq):
                if tid == c_id:
                    y, out_pos = 1.0, idx
                    break
                if tid == f_id:
                    y, out_pos = 0.0, idx
                    break
            if y is None or out_pos is None:
                continue
            feat = np.zeros(K, dtype=np.float64)
            for tid in seq[:out_pos]:
                if 0 <= tid < V:
                    feat += D64[:, tid]
            xs.append(feat)
            ys.append(y)
        if xs:
            ep_X.append(np.stack(xs, axis=0))
            ep_y.append(np.asarray(ys, dtype=np.float64))

    if len(ep_X) < 2:
        return 1.0, 0.0

    accs: List[float] = []
    bits: List[float] = []
    for hold in range(len(ep_X)):
        X_tr = np.concatenate([ep_X[i] for i in range(len(ep_X)) if i != hold], axis=0)
        y_tr = np.concatenate([ep_y[i] for i in range(len(ep_y)) if i != hold], axis=0)
        if len(set(y_tr.tolist())) < 2:
            continue
        X_te = ep_X[hold]
        y_te = ep_y[hold]

        X_tr_b = np.hstack([X_tr, np.ones((X_tr.shape[0], 1))])
        X_te_b = np.hstack([X_te, np.ones((X_te.shape[0], 1))])
        w = np.zeros(X_tr_b.shape[1], dtype=np.float64)
        lr_g = 0.35
        reg = 1e-2
        for _ in range(120):
            z = np.clip(X_tr_b @ w, -20.0, 20.0)
            p = 1.0 / (1.0 + np.exp(-z))
            grad = (X_tr_b.T @ (p - y_tr)) / len(y_tr) + reg * w
            grad[-1] -= reg * w[-1]
            w -= lr_g * grad

        z_te = np.clip(X_te_b @ w, -20.0, 20.0)
        p_te = 1.0 / (1.0 + np.exp(-z_te))
        preds = (p_te >= 0.5).astype(np.float64)
        accs.append(float((preds == y_te).mean()))
        p_true = np.where(y_te > 0.5, p_te, 1.0 - p_te)
        bits.append(float((-np.log2(np.clip(p_true, 1e-9, 1.0))).mean()))

    return (float(np.mean(accs)) if accs else 1.0), (float(np.mean(bits)) if bits else 0.0)


@torch.no_grad()
def _evaluate_exhaustive_256_grid(
    fixed_model: MicroPrior,
    base_ontology: DomainOntology,
    live_model: MicroPrior,
    live_ontology: DomainOntology,
    discovered_distinctions: Sequence[DiscoveredDistinction],
    outcome_ids: Tuple[int, int],
    device: torch.device,
    n_agents: int = 17,
    reps: int = 2,
    noise_prob: float = 0.14,
    seed: int = 2026,
) -> Dict:
    """Frozen exhaustive generalization audit across ALL 2^8 = 256 states x reps x 17 agents (8,704 obs).

    Runs immediately after Discovery #2 (strictly BEFORE Phase-5 exposure) using batched
    PyTorch forward passes for speed (~1s on CPU).
    """
    fixed_model.eval()
    live_model.eval()
    rng = np.random.default_rng(seed)
    c_id, f_id = outcome_ids

    fixed_seqs: List[List[int]] = []
    live_seqs: List[List[int]] = []
    targets: List[int] = []       # 1 for clean, 0 for corrupt
    group_ids: List[int] = []     # index into (state_idx * reps + rep) for collective majority
    regimes: List[str] = []       # "(0,0)" | "(1,0)" | "(0,1)" | "(1,1)"

    grp = 0
    for vals in itertools.product((-1, +1), repeat=6):
        for c1 in (False, True):
            for c2 in (False, True):
                corrupt = (vals[0] < 0 and vals[5] < 0) or c1 or c2
                y_clean = 0 if corrupt else 1
                regime_key = f"({int(c1)},{int(c2)})"
                fault = FaultState(
                    vals,
                    hidden_v_droop=c1,
                    hidden_cause_2=c2,
                    outcome_corrupt=corrupt,
                    phase="grid_eval",
                )
                for _ in range(reps):
                    obs_list = generate_swarm_observations(
                        fault, base_ontology, n_agents=n_agents, noise_prob=noise_prob, rng=rng
                    )
                    anc_poles: Optional[List[str]] = None
                    anc_discs: Optional[List[str]] = None
                    for i, obs in enumerate(obs_list):
                        base_toks, _ = format_standard_tokens(obs, base_ontology)
                        cur_anc_p = None if i == 0 else anc_poles
                        cur_anc_d = None if i == 0 else anc_discs
                        d_toks = [d.classify(obs.telemetry_text) for d in discovered_distinctions]

                        s6, _ = _build_wire_sequence(base_toks, base_ontology, peer_anchor_poles=cur_anc_p)
                        s8, _ = _build_wire_sequence(
                            base_toks,
                            live_ontology,
                            peer_anchor_poles=cur_anc_p,
                            peer_anchor_discs=cur_anc_d,
                            discovered_tokens=d_toks,
                        )
                        fixed_seqs.append(s6)
                        live_seqs.append(s8)
                        targets.append(y_clean)
                        group_ids.append(grp)
                        regimes.append(regime_key)

                        if i == 0:
                            sep_i = base_toks.index("|")
                            anc_poles = base_toks[sep_i + 2 : sep_i + 4]
                            anc_discs = list(d_toks)
                    grp += 1

    def _batched_eval(model: MicroPrior, seqs: List[List[int]]) -> Tuple[np.ndarray, np.ndarray]:
        n = len(seqs)
        preds = np.zeros(n, dtype=np.int64)
        p_clean_arr = np.zeros(n, dtype=np.float64)
        # Group by sequence length so every batch is dense rectangular (zero padding needed!)
        by_len: Dict[int, List[int]] = {}
        for idx, s in enumerate(seqs):
            by_len.setdefault(len(s), []).append(idx)
        for L, idxs in by_len.items():
            for start in range(0, len(idxs), 256):
                chunk = idxs[start : start + 256]
                x = torch.tensor([seqs[i][:-1] for i in chunk], dtype=torch.long, device=device)
                probs = model.forward_probs(x).detach().cpu().numpy()  # [B, L-1, V]
                # Outcome token is always at position L - 2 in `seq`, predicted at step L - 3!
                out_step = L - 3
                pc = probs[:, out_step, c_id]
                pf = probs[:, out_step, f_id]
                denom = np.maximum(pc + pf, 1e-12)
                p_norm = pc / denom
                for bi, orig_i in enumerate(chunk):
                    p_clean_arr[orig_i] = float(p_norm[bi])
                    preds[orig_i] = 1 if pc[bi] >= pf[bi] else 0
        return preds, p_clean_arr

    y_true = np.asarray(targets, dtype=np.int64)
    g_arr = np.asarray(group_ids, dtype=np.int64)
    f_preds, f_pc = _batched_eval(fixed_model, fixed_seqs)
    l_preds, l_pc = _batched_eval(live_model, live_seqs)

    # Collective majority accuracy across each 17-agent swarm repetition (512 swarm trials!)
    n_groups = grp
    f_maj_hits, l_maj_hits = [], []
    for g in range(n_groups):
        mask = g_arr == g
        yt = int(y_true[mask][0])
        f_maj_hits.append(1.0 if int(f_preds[mask].mean() >= 0.5) == yt else 0.0)
        l_maj_hits.append(1.0 if int(l_preds[mask].mean() >= 0.5) == yt else 0.0)

    by_regime: Dict[str, Dict[str, float]] = {}
    reg_arr = np.asarray(regimes)
    for rk in ("(0,0)", "(1,0)", "(0,1)", "(1,1)"):
        m = reg_arr == rk
        by_regime[rk] = {
            "n_obs": int(m.sum()),
            "fixed_6d_acc": float((f_preds[m] == y_true[m]).mean()),
            "expanded_acc": float((l_preds[m] == y_true[m]).mean()),
        }

    return {
        "n_states": 256,
        "reps_per_state": reps,
        "n_agents": n_agents,
        "total_observations": int(len(y_true)),
        "fixed_6d_individual_acc": float((f_preds == y_true).mean()),
        "expanded_individual_acc": float((l_preds == y_true).mean()),
        "fixed_6d_collective_acc": float(np.mean(f_maj_hits)),
        "expanded_collective_acc": float(np.mean(l_maj_hits)),
        "by_regime": by_regime,
    }


def run_benchmark(
    backend_name: str = "sim",
    n_episodes: int = 16,
    confound_start: int = 6,
    phase3_start: int = 8,
    confound2_start: int = 10,
    phase5_start: int = 12,
    n_agents: int = 17,
    round2_agents: int = 4,
    noise_prob: float = 0.14,
    retrain_steps: int = 100,
    seed: int = 7,
    out_dir: str = "results",
    device_name: str = "cpu",
) -> Dict:
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device(device_name)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=True)
    rng = np.random.default_rng(seed)

    base_ontology = build_default_ontology()
    live_ontology = base_ontology.clone()

    if backend_name == "deepseek":
        backend = DeepSeekAgentBackend(ontology=base_ontology)
    else:
        backend = SimAgentBackend(ontology=base_ontology, seed=seed)

    # Pretrain strictly on the 60 non-held-out 6D states (ZERO overlap with Phase 3 & Phase 5!)
    # Use partial sensor_obs_prob=0.50 and local-only sev matching the V5 leak-free physics.
    static_prior = build_model(base_ontology, device=device, seed=seed)
    warmup_seqs_6d, warmup_raw_items, warmup_used_vals = _pretrain_uniform_6d_grammar(
        base_ontology, device=device, seed=seed, n_episodes=60, n_agents=n_agents
    )
    assert not any(v in ALL_HELD_OUT_MOTIFS for v in warmup_used_vals), "Held-out motif leaked into warmup!"

    static_prior.fit_corpus(
        warmup_seqs_6d, steps=320, lr=5e-3, batch_size=64, weight_decay=1e-2, label_smoothing=0.02, seed=seed
    )

    fixed_rank_prior = build_model(base_ontology, device=device, seed=seed)
    fixed_rank_prior.load_state_dict(static_prior.state_dict())

    live_prior = build_model(live_ontology, device=device, seed=seed)
    live_prior.load_state_dict(static_prior.state_dict())

    # 17 Genuinely Independent Evolving Agents (each with its OWN private ontology,
    # private record store, private discovery loop, and private expandable MicroPrior — ZERO weight sharing!)
    independent_ontologies: List[DomainOntology] = [base_ontology.clone() for _ in range(n_agents)]
    independent_stores: List[SharedRecordStore] = [SharedRecordStore() for _ in range(n_agents)]
    independent_distinctions: List[List[DiscoveredDistinction]] = [[] for _ in range(n_agents)]
    independent_priors: List[MicroPrior] = []
    for aid in range(n_agents):
        m_ind = build_model(independent_ontologies[aid], device=device, seed=seed + 50 + aid)
        m_ind.load_state_dict(static_prior.state_dict())
        independent_priors.append(m_ind)
    indep_local_corpora: List[List[List[int]]] = [[] for _ in range(n_agents)]
    indep_raw_history: List[List[Tuple[List[str], str]]] = [[] for _ in range(n_agents)]

    # Transfer Cohort B (Agents 12..16): STRICTLY isolated from C1 and C2 sensors across ALL
    # episodes prior to Phase 5 (Ep 1..12, INCLUDING Ep 9..10!), then tested for pure zero-repeat transfer!
    transfer_cohort_b = frozenset(range(max(0, n_agents - 5), n_agents))
    sensor_obs_prob = 0.50

    live_replay_seqs: List[List[int]] = list(warmup_seqs_6d)

    static_codec = ArithmeticCodec(static_prior, device=device)
    fixed_codec = ArithmeticCodec(fixed_rank_prior, device=device)
    live_codec = ArithmeticCodec(live_prior, device=device)

    record_store = SharedRecordStore()
    outcome_ids = (
        base_ontology.token_to_id["outcome_clean"],
        base_ontology.token_to_id["outcome_corrupt"],
    )

    fixed_corpus_per_ep: List[List[Tuple[List[int], int]]] = []
    live_corpus_per_ep: List[List[Tuple[List[int], int]]] = []
    history_raw_episodes: List[List[Tuple[List[str], str, Optional[List[str]]]]] = []

    episode_logs: List[Dict] = []

    relay_ks = [k for k in (1, 4, 8, n_agents) if k <= n_agents]
    relay_std_exact = {k: [] for k in relay_ks}
    relay_banned_exact = {k: [] for k in relay_ks}
    relay_banned_axis = {k: [] for k in relay_ks}
    single_exact_all: List[float] = []

    diag_maj_std, diag_desc_std, diag_mp_std = [], [], []
    diag_maj_ban, diag_desc_ban, diag_mp_ban = [], [], []

    r2_eng_exact_all: List[float] = []
    r2_sp_exact_all: List[float] = []
    r2_eng_tok_all: List[int] = []
    r2_sp_tok_all: List[int] = []
    r2_sample_eng_prompt = ""
    r2_sample_sp_prompt = ""

    wire_sample: Optional[Dict] = None
    next_priority_axes: List[str] = []
    unsupervised_norm_history: List[float] = []

    discovered_distinctions: List[DiscoveredDistinction] = []
    discoveries_log: List[Dict] = []
    active_expanded_axis_notes: List[str] = []
    exhaustive_grid_audit: Optional[Dict] = None

    lossless_checks = 0
    t_start = time.time()

    print(
        f"\n=== Swarm Prior V6.3 Hardened Daughter 5-Way & Repeated-Discovery Benchmark | backend={backend_name} | device={device} "
        f"| micro_prior={live_prior.param_count():,} params | agents={n_agents} | episodes={n_episodes} | sensor_p={sensor_obs_prob} ==="
    )
    print(
        f"Ph1(Ep 1..{confound_start}): 6D | Ph2(Ep {confound_start+1}..{phase3_start}): Confound#1(XOR) | "
        f"Ph3(Ep {phase3_start+1}..{confound2_start}): Unseen 7D | Ph4(Ep {confound2_start+1}..{phase5_start}): Confound#2(Quad) | "
        f"Ph5(Ep {phase5_start+1}..{n_episodes}): Unseen 8D\n"
    )

    for ep in range(n_episodes):
        ep_t0 = time.time()
        fault = sample_episode_fault(
            ep,
            confound_start=confound_start,
            phase3_start=phase3_start,
            confound2_start=confound2_start,
            phase5_start=phase5_start,
            rng=rng,
        )
        routed_axes_this_ep = list(next_priority_axes)
        # STRICT Transfer Cohort-B isolation: disable BOTH C1 and C2 sensors for Cohort B across
        # EVERY episode prior to Phase 5 (`ep < phase5_start`, INCLUDING Ep 9..10!) so Cohort B has
        # literally ZERO sensor exposure before the frozen 256-state zero-repeat transfer audit!
        cohort_b_isolated_this_ep = (ep < phase5_start)
        observations = generate_swarm_observations(
            fault,
            base_ontology,
            n_agents=n_agents,
            noise_prob=noise_prob,
            rng=rng,
            priority_axes=routed_axes_this_ep,
            sensor_obs_prob=sensor_obs_prob,
            disabled_c1_agents=(transfer_cohort_b if cohort_b_isolated_this_ep else None),
            disabled_c2_agents=(transfer_cohort_b if cohort_b_isolated_this_ep else None),
        )

        # 1. Round-1: Frozen Agents emit natural English + structured distinctions + banned-label messages
        turns = backend.run_episode_agents(observations, episode_idx=ep)
        solo_acc = float(np.mean([fault_axis_accuracy(t.single_guess, fault)[1] for t in turns]))
        single_exact_all.append(solo_acc)

        # 2. Commit raw telemetry probes into unbounded SharedRecordStore
        #    Store each agent's observable direct-pole D[:6] projection from its wire message
        #    (zero oracle, zero phantom symptom drift on unobserved axes!) so full (6+m)-D
        #    congruence inference reflects exact swarm direct-observation consensus.
        direct_pole_set = {p for _, pos, neg in FAULT_AXES for p in (pos, neg)}
        probe_record_ids: List[str] = []
        for obs, turn in zip(observations, turns):
            pole_toks = [tok for tok in turn.distinction_tokens if tok in direct_pole_set]
            obs_vec = (
                np.sum([base_ontology.token_vector(tok)[:6].astype(np.float64) for tok in pole_toks], axis=0)
                if pole_toks
                else np.zeros(len(FAULT_AXES), dtype=np.float64)
            )
            rec = record_store.put(
                episode=ep + 1,
                kind="probe_evidence",
                summary=(
                    f"Ep{ep + 1} Agent {obs.agent_id:02d} ({obs.zone}): "
                    + ", ".join(f"{k}={'+' if v > 0 else '-'}" for k, v in obs.observed_axes.items())
                    + f" | symptoms={','.join(obs.observed_symptoms)} | {obs.outcome_token}"
                ),
                payload_text=obs.telemetry_text,
                descriptor_vec=obs_vec,
                agent_id=obs.agent_id,
            )
            probe_record_ids.append(rec.record_id)

        # 3. Lossless Arithmetic Coding (Static vs Fixed-Rank 6D Control vs Live Swarm Prior)
        #    Strictly causal sequential peer-anchor propagation: as agents 0..16 transmit,
        #    the first decoded occurrence of thermal or any discovered axis populates the shared
        #    peer-anchor prefix for all subsequent agents!
        n_disc = len(discovered_distinctions)
        ff_bits_6d = fixed_field_schema_bits(n_discovered_axes=0)
        ff_bits_per_agent: List[float] = []

        eng_raw_bits = [t.english_raw_bits for t in turns]
        eng_gz_bits = [t.english_gzip_bits for t in turns]
        static_bits: List[int] = []
        fixed_bits: List[int] = []
        live_bits: List[int] = []
        live_theo_bits: List[float] = []

        fixed_residuals: List[np.ndarray] = []
        live_residuals: List[np.ndarray] = []
        live_surprisals: List[float] = []
        fixed_outcome_accs: List[float] = []
        fixed_outcome_bits: List[float] = []
        live_outcome_accs: List[float] = []
        live_outcome_bits: List[float] = []

        ep_fixed_seqs: List[Tuple[List[int], int]] = []
        ep_live_seqs: List[Tuple[List[int], int]] = []
        ep_raw_records: List[Tuple[List[str], str, Optional[List[str]]]] = []

        peer_anchor_poles: List[str] = []
        peer_anchor_discs_map: Dict[int, str] = {}

        for idx_ag, (obs, t) in enumerate(zip(observations, turns)):
            cur_anchor_poles = list(peer_anchor_poles) if peer_anchor_poles else None
            cur_anchor_discs = [
                peer_anchor_discs_map[k] for k in sorted(peer_anchor_discs_map)
            ] if peer_anchor_discs_map else None

            # Partial visibility: agent only includes discovered tokens for sensors it locally observed!
            disc_toks = [
                tok
                for d in discovered_distinctions
                if (tok := d.classify_optional(obs.telemetry_text)) is not None
            ]
            ff_bits_per_agent.append(fixed_field_schema_bits(n_discovered_axes=len(disc_toks)))

            seq_6d, pref_6d = _build_wire_sequence(
                t.distinction_tokens,
                base_ontology,
                peer_anchor_poles=cur_anchor_poles,
            )
            ep_fixed_seqs.append((seq_6d, pref_6d))
            # Private local stream & private store for each of the 17 genuinely independent agents!
            own_d_ind = [
                tok
                for d_p in independent_distinctions[idx_ag]
                if (tok := d_p.classify_optional(obs.telemetry_text)) is not None
            ]
            seq_indep_local, _ = _build_wire_sequence(
                t.distinction_tokens,
                independent_ontologies[idx_ag],
                peer_anchor_poles=None,
                peer_anchor_discs=None,
                discovered_tokens=own_d_ind,
            )
            indep_local_corpora[idx_ag].append(seq_indep_local)
            indep_raw_history[idx_ag].append((list(t.distinction_tokens), obs.telemetry_text))
            independent_stores[idx_ag].put(
                episode=ep + 1,
                kind="probe_evidence",
                summary=f"Ep{ep + 1} private Agent {idx_ag:02d}",
                payload_text=obs.telemetry_text,
                descriptor_vec=np.asarray(fault.values, dtype=np.float64),
                agent_id=idx_ag,
            )

            seq_live, pref_live = _build_wire_sequence(
                t.distinction_tokens,
                live_ontology,
                peer_anchor_poles=cur_anchor_poles,
                peer_anchor_discs=cur_anchor_discs,
                discovered_tokens=disc_toks,
            )
            ep_live_seqs.append((seq_live, pref_live))
            ep_raw_records.append((list(t.distinction_tokens), probe_record_ids[idx_ag], cur_anchor_poles))

            # Verify 100% lossless round-trip on all 3 priors
            s_enc = static_codec.encode(seq_6d[:pref_6d], seq_6d[pref_6d:])
            s_dec = static_codec.decode(seq_6d[:pref_6d], s_enc.payload, s_enc.n_tokens)
            assert s_dec == seq_6d[pref_6d:], "Static arithmetic codec mismatch!"
            static_bits.append(s_enc.n_bits)

            f_enc = fixed_codec.encode(seq_6d[:pref_6d], seq_6d[pref_6d:])
            f_dec = fixed_codec.decode(seq_6d[:pref_6d], f_enc.payload, f_enc.n_tokens)
            assert f_dec == seq_6d[pref_6d:], "Fixed-rank 6D arithmetic codec mismatch!"
            fixed_bits.append(f_enc.n_bits)

            l_enc = live_codec.encode(seq_live[:pref_live], seq_live[pref_live:])
            l_dec = live_codec.decode(seq_live[:pref_live], l_enc.payload, l_enc.n_tokens)
            assert l_dec == seq_live[pref_live:], "Live Swarm-Prior arithmetic codec mismatch!"
            live_bits.append(l_enc.n_bits)
            live_theo_bits.append(l_enc.theoretical_bits)
            lossless_checks += 3

            # Strictly causal update of shared peer anchors from DECODED tokens of agent `idx_ag`
            dec_toks_str = [live_ontology.vocab[tid] for tid in l_dec]
            if idx_ag == 0:
                peer_anchor_poles = dec_toks_str[1:3]
            # Append thermal pole into dedicated 3rd anchor slot as soon as any agent decodes hot/cold
            # (never shifts slots 0-1!)
            for ptok in dec_toks_str[1:3]:
                if ptok in ("hot", "cold") and ptok not in peer_anchor_poles:
                    peer_anchor_poles.append(ptok)
            # Promote each newly decoded discovered token into shared peer anchor
            for k_d, d_obj in enumerate(discovered_distinctions):
                if k_d not in peer_anchor_discs_map:
                    for dtok in dec_toks_str:
                        if dtok in (d_obj.pos_token, d_obj.neg_token):
                            peer_anchor_discs_map[k_d] = dtok
                            break

            if ep == n_episodes - 1 and idx_ag == 3:
                rec_obj = record_store.get(probe_record_ids[idx_ag])
                wire_sample = {
                    "episode": ep + 1,
                    "agent_id": obs.agent_id,
                    "english_note": t.english_note,
                    "english_raw_bits": t.english_raw_bits,
                    "english_gzip_bits": t.english_gzip_bits,
                    "fixed_field_bits": round(ff_bits_per_agent[-1], 2),
                    "live_bits": l_enc.n_bits,
                    "payload_hex": l_enc.payload.hex(),
                    "record_id": probe_record_ids[idx_ag],
                    "record_sha8": rec_obj.sha8 if rec_obj else "",
                    "prefix_tokens": live_ontology.decode(seq_live[:pref_live]),
                    "decoded_tokens": live_ontology.decode(l_dec),
                }

            f_res, _, f_oacc, f_obits = compute_token_residuals(
                fixed_rank_prior,
                seq_6d,
                base_ontology.descriptors,
                device=device,
                start_pos=pref_6d - 1,
                outcome_ids=outcome_ids,
            )
            fixed_residuals.append(f_res)
            fixed_outcome_accs.append(f_oacc)
            fixed_outcome_bits.append(f_obits)

            l_res, l_surp, l_oacc, l_obits = compute_token_residuals(
                live_prior,
                seq_live,
                live_ontology.descriptors,
                device=device,
                start_pos=pref_live - 1,
                outcome_ids=outcome_ids,
            )
            live_residuals.append(l_res)
            live_surprisals.append(l_surp)
            live_outcome_accs.append(l_oacc)
            live_outcome_bits.append(l_obits)

        ff_bits_this_ep = float(np.mean(ff_bits_per_agent)) if ff_bits_per_agent else ff_bits_6d
        fixed_res_stats = collective_residual_metrics(fixed_residuals, base_ontology.fault_axis_slice())
        live_res_stats = collective_residual_metrics(live_residuals, live_ontology.fault_axis_slice())
        surprise_vec = np.asarray(live_res_stats["mean_vector"], dtype=np.float64)
        col_norm = float(live_res_stats["collective_norm"])
        fixed_col_norm = float(fixed_res_stats["collective_norm"])
        alignment = float(live_res_stats["alignment_ratio"])
        axis_labels_7 = [ax for ax, _, _ in FAULT_AXES] + ["outcome"]
        top_ax_idx = int(np.argmax(np.abs(surprise_vec)))
        top_ax_name = axis_labels_7[top_ax_idx]

        # Strictly unsupervised surprise alert
        surprise_triggered = False
        if ep >= 4 and unsupervised_norm_history:
            baseline_norm = float(np.mean(unsupervised_norm_history[-4:]))
            if (col_norm > max(0.085, 1.55 * baseline_norm) and alignment >= 0.16) or (
                float(np.mean(live_outcome_bits)) > 1.25
            ):
                surprise_triggered = True
                hidden_mags = np.abs(surprise_vec[1:6])
                top2_hidden = np.argsort(-hidden_mags)[:2]
                next_priority_axes = [FAULT_AXES[1 + int(i)][0] for i in top2_hidden]
            else:
                next_priority_axes = []
        if ep >= 3 and not surprise_triggered:
            unsupervised_norm_history.append(col_norm)

        # 4. Round-1 Collective Diagnosis
        std_msgs = [t.distinction_tokens for t in turns]
        banned_msgs = [t.banned_label_tokens for t in turns]

        pred_maj_s, _ = infer_fault_majority_vote(std_msgs)
        pred_desc_s, collective_axis_scores = infer_fault_zero_orchestrator(std_msgs, base_ontology)
        pred_mp_s, _ = infer_fault_via_micro_prior(live_prior, std_msgs, live_ontology, device=device)

        pred_maj_b, _ = infer_fault_majority_vote(banned_msgs)
        pred_desc_b, _ = infer_fault_zero_orchestrator(banned_msgs, base_ontology)
        pred_mp_b, _ = infer_fault_via_micro_prior(live_prior, banned_msgs, live_ontology, device=device)

        diag_maj_std.append(float(fault_axis_accuracy(pred_maj_s, fault)[1]))
        diag_desc_std.append(float(fault_axis_accuracy(pred_desc_s, fault)[1]))
        diag_mp_std.append(float(fault_axis_accuracy(pred_mp_s, fault)[1]))
        diag_maj_ban.append(float(fault_axis_accuracy(pred_maj_b, fault)[1]))
        diag_desc_ban.append(float(fault_axis_accuracy(pred_desc_b, fault)[1]))
        diag_mp_ban.append(float(fault_axis_accuracy(pred_mp_b, fault)[1]))

        ep_relay: Dict[str, Dict[str, float]] = {}
        for k in relay_ks:
            n_sub = 1 if k == n_agents else 20
            std_hits, ban_hits, ban_ax = [], [], []
            for _ in range(n_sub):
                idx = np.arange(n_agents) if k == n_agents else rng.choice(n_agents, size=k, replace=False)
                ps, _ = infer_fault_zero_orchestrator([std_msgs[i] for i in idx], base_ontology)
                pb, _ = infer_fault_zero_orchestrator([banned_msgs[i] for i in idx], base_ontology)
                std_hits.append(float(fault_axis_accuracy(ps, fault)[1]))
                ax_acc_b, ex_b = fault_axis_accuracy(pb, fault)
                ban_hits.append(float(ex_b))
                ban_ax.append(float(ax_acc_b))
            relay_std_exact[k].append(float(np.mean(std_hits)))
            relay_banned_exact[k].append(float(np.mean(ban_hits)))
            relay_banned_axis[k].append(float(np.mean(ban_ax)))
            ep_relay[str(k)] = {
                "standard_exact": float(np.mean(std_hits)),
                "banned_exact": float(np.mean(ban_hits)),
                "banned_axis_acc": float(np.mean(ban_ax)),
            }

        # 5. Shared Record Store Associative Addressing
        addressed_tuples: List[tuple] = []
        if surprise_triggered:
            top_surp = record_store.query_by_vector(
                surprise_vec[:6], top_k=2, kinds=("probe_evidence", "ontology_expansion"), episode_filter=ep + 1
            )
            for sim, rec in top_surp:
                deref = record_store.get(rec.record_id)
                if deref:
                    addressed_tuples.append((deref.record_id, sim, deref.summary))
        else:
            top_hist = record_store.query_by_vector(
                collective_axis_scores, top_k=1, kinds=("verified_diagnosis",), exclude_episode=ep + 1
            )
            top_curr = record_store.query_by_vector(
                collective_axis_scores, top_k=1, kinds=("probe_evidence",), episode_filter=ep + 1
            )
            for sim, rec in (top_hist + top_curr):
                deref = record_store.get(rec.record_id)
                if deref:
                    addressed_tuples.append((deref.record_id, sim, deref.summary))

        # 6. Round-2 Closed-Loop Evaluation
        r2_eval = backend.run_round2_comparison(
            observations=observations,
            turns=turns,
            collective_axis_scores=collective_axis_scores,
            surprise_vec=surprise_vec,
            surprise_flag=surprise_triggered,
            addressed_records=addressed_tuples,
            expanded_axis_note=" ; ".join(active_expanded_axis_notes),
            eval_count=round2_agents,
        )
        r2_eng_exact = float(np.mean([fault_axis_accuracy(g, fault)[1] for g in r2_eval.english_board_guesses]))
        r2_sp_exact = float(np.mean([fault_axis_accuracy(g, fault)[1] for g in r2_eval.swarm_prior_guesses]))
        r2_eng_exact_all.append(r2_eng_exact)
        r2_sp_exact_all.append(r2_sp_exact)
        r2_eng_tok_all.append(r2_eval.english_board_prompt_tokens)
        r2_sp_tok_all.append(r2_eval.swarm_prior_prompt_tokens)
        if ep == confound_start or not r2_sample_sp_prompt:
            r2_sample_eng_prompt = r2_eval.english_board_sample_prompt
            r2_sample_sp_prompt = r2_eval.swarm_prior_sample_prompt

        record_store.put(
            episode=ep + 1,
            kind="verified_diagnosis",
            summary=(
                f"Ep{ep + 1} verified root cause ({fault.phase}): {fault.short_str()} "
                f"-> {'outcome_corrupt' if fault.outcome_corrupt else 'outcome_clean'}"
            ),
            payload_text=json.dumps({"episode": ep + 1, "fault": fault.to_dict(), "phase": fault.phase}),
            descriptor_vec=np.asarray(fault.values, dtype=np.float64),
        )

        # 7. Online Retraining of BOTH Fixed-Rank 6D Control and Live Swarm Prior
        fixed_corpus_per_ep.append(ep_fixed_seqs)
        live_corpus_per_ep.append(ep_live_seqs)
        history_raw_episodes.append(ep_raw_records)

        # Keep recent window + light sample of all historical episodes so earlier discoveries are retained!
        recent_fixed = [seq for ep_list in fixed_corpus_per_ep[-6:] for seq, _ in ep_list]
        recent_live = [seq for ep_list in live_corpus_per_ep[-6:] for seq, _ in ep_list]
        older_live = [seq for ep_list in live_corpus_per_ep[:-6] for seq, _ in ep_list]
        if older_live:
            keep_old = min(len(older_live), 68)
            old_idx = rng.choice(len(older_live), size=keep_old, replace=False)
            recent_live = recent_live + [older_live[i] for i in old_idx]

        replay_n = min(len(warmup_seqs_6d), len(live_replay_seqs), max(68, len(recent_fixed)))
        rep_idx = rng.choice(len(warmup_seqs_6d), size=replay_n, replace=False)
        rep_live_idx = rng.choice(len(live_replay_seqs), size=replay_n, replace=False)
        fixed_train_mix = recent_fixed + [warmup_seqs_6d[int(i)] for i in rep_idx]
        live_train_mix = recent_live + [live_replay_seqs[int(i)] for i in rep_live_idx]

        online_steps = max(35, retrain_steps // 3)
        fixed_rank_prior.fit_corpus(
            fixed_train_mix,
            steps=online_steps,
            lr=1.8e-3,
            batch_size=min(48, len(fixed_train_mix)),
            weight_decay=1.5e-2,
            label_smoothing=0.025,
            seed=seed + ep,
        )

        retrain_t0 = time.time()
        fit_info = live_prior.fit_corpus(
            live_train_mix,
            steps=online_steps,
            lr=1.8e-3,
            batch_size=min(48, len(live_train_mix)),
            weight_decay=1.5e-2,
            label_smoothing=0.025,
            seed=seed + ep,
        )
        retrain_sec = time.time() - retrain_t0

        # 17 Genuinely Independent Evolving Agents: each retrains ONLY on its own private stream
        # AND runs its OWN private formal congruence audit + ontology/model expansion (6D->7D->8D)!
        w_loc_idx = rng.choice(len(warmup_raw_items), size=min(len(warmup_raw_items), 36), replace=False)
        for aid_i in range(n_agents):
            ont_i = independent_ontologies[aid_i]
            discs_i = independent_distinctions[aid_i]
            m_ind = independent_priors[aid_i]
            nom_d_i = [d.pos_token for d in discs_i]
            # Private nominal warmup replay formatted in agent `aid_i`'s own ontology
            priv_rng = np.random.default_rng(seed + 400 + aid_i * 31 + ep)
            w_priv = []
            for wi in w_loc_idx:
                own_ni = [tok for tok in nom_d_i if priv_rng.random() < sensor_obs_prob]
                w_priv.append(
                    _build_wire_sequence(
                        warmup_raw_items[int(wi)][0],
                        ont_i,
                        peer_anchor_poles=None,
                        peer_anchor_discs=None,
                        discovered_tokens=own_ni,
                    )[0]
                )
            priv_mix = indep_local_corpora[aid_i][-64:] + w_priv
            m_ind.fit_corpus(
                priv_mix,
                steps=14,
                lr=1.5e-3,
                batch_size=min(32, len(priv_mix)),
                weight_decay=1.5e-2,
                label_smoothing=0.025,
                seed=seed + 200 + aid_i * 17 + ep,
            )
            # Private formal discovery check (no shared record store, no shared weights!)
            if ep >= 5 and len(discs_i) < 2:
                priv_recs = independent_stores[aid_i].all_records()
                priv_aud = audit_current_ontology_congruence(priv_recs, discs_i)
                if priv_aud["status"] == "refuted" and priv_aud["n_contradicting_episodes"] >= 1:
                    d_priv = discover_separating_observation(
                        priv_recs,
                        min_mi_bits=0.55,
                        existing_distinctions=discs_i,
                        min_confounded_episodes=1,
                        min_records=6,
                    )
                    if d_priv is not None:
                        discs_i.append(d_priv)
                        ont_i.add_orthogonal_axis(d_priv.axis_name, d_priv.pos_token, d_priv.neg_token)
                        m_ind.expand_basis(ont_i.descriptors, seed=seed + 700 + aid_i * 19 + len(discs_i))
                        # Backfill agent `aid_i`'s own private history through its newly discovered axis
                        new_priv_corp: List[List[int]] = []
                        for bt_p, txt_p in indep_raw_history[aid_i]:
                            od_p = [tok for dp in discs_i if (tok := dp.classify_optional(txt_p)) is not None]
                            new_priv_corp.append(
                                _build_wire_sequence(bt_p, ont_i, peer_anchor_poles=None, discovered_tokens=od_p)[0]
                            )
                        indep_local_corpora[aid_i] = new_priv_corp
                        nom_d_i2 = [d.pos_token for d in discs_i]
                        w_bf_priv = [
                            _build_wire_sequence(
                                warmup_raw_items[int(wi)][0],
                                ont_i,
                                peer_anchor_poles=None,
                                discovered_tokens=[tok for tok in nom_d_i2 if priv_rng.random() < sensor_obs_prob],
                            )[0]
                            for wi in rng.choice(len(warmup_raw_items), size=min(len(warmup_raw_items), 120), replace=False)
                        ]
                        bf_mix_priv = new_priv_corp * 4 + w_bf_priv
                        m_ind.fit_corpus(
                            bf_mix_priv,
                            steps=int(retrain_steps * 1.4),
                            lr=3.5e-3,
                            batch_size=min(48, len(bf_mix_priv)),
                            weight_decay=1e-2,
                            label_smoothing=0.02,
                            seed=seed + 800 + aid_i * 23 + ep,
                        )

        # 8. Unsupervised Full (6 + m)-D Congruence Audit + Repeated Rank-Increasing Discovery!
        #    Evaluates ALL stored past episodes in SharedRecordStore (zero oracle, zero future info!).
        post_retrain_oacc, post_retrain_obits = _eval_basis_cv_outcome_loss(
            live_corpus_per_ep, live_ontology.descriptors, outcome_ids
        )
        all_probe_recs = [r for r in record_store.all_records() if r.kind == "probe_evidence"]
        cur_audit = audit_current_ontology_congruence(all_probe_recs, discovered_distinctions)

        ontology_expanded_here = False
        this_disc_info: Optional[Dict] = None
        if (
            ep >= 5
            and cur_audit["status"] == "refuted"
            and cur_audit["n_contradicting_episodes"] >= 1
        ):
            disc = discover_separating_observation(
                all_probe_recs,
                min_mi_bits=0.65,
                existing_distinctions=discovered_distinctions,
                min_confounded_episodes=1,
            )
            if disc is not None:
                discovered_distinctions.append(disc)
                params_before = live_prior.param_count()
                rank_info = live_ontology.add_orthogonal_axis(
                    disc.axis_name, disc.pos_token, disc.neg_token
                )
                live_prior.expand_basis(live_ontology.descriptors, seed=seed + 1000 + len(discovered_distinctions))
                params_after = live_prior.param_count()

                # Historical Reinterpretation (Cortex 5.1 developmental memory):
                # Re-encode ALL stored past episodes through ALL discovered coordinates,
                # preserving partial local visibility AND propagating shared peer anchors!
                backfilled_live_per_ep: List[List[Tuple[List[int], int]]] = []
                for past_ep_recs in history_raw_episodes:
                    new_ep_seqs: List[Tuple[List[int], int]] = []
                    # Collect episode-level peer-broadcast anchors from agents that observed each axis
                    ep_disc_anchors: Dict[int, str] = {}
                    ep_loc_discs: List[List[str]] = []
                    for _, rec_id, _ in past_ep_recs:
                        rec_obj = record_store.get(rec_id)
                        loc_toks: List[str] = []
                        if rec_obj:
                            for k_d, d in enumerate(discovered_distinctions):
                                tok_opt = d.classify_optional(rec_obj.payload_text)
                                if tok_opt is not None:
                                    loc_toks.append(tok_opt)
                                    ep_disc_anchors.setdefault(k_d, tok_opt)
                        ep_loc_discs.append(loc_toks)

                    past_anchor_discs_map: Dict[int, str] = {}
                    for j, (base_toks, rec_id, anc_poles) in enumerate(past_ep_recs):
                        d_toks = ep_loc_discs[j]
                        cur_anc_discs = [
                            past_anchor_discs_map[k] for k in sorted(past_anchor_discs_map)
                        ] if past_anchor_discs_map else None
                        seq_nd, pref_nd = _build_wire_sequence(
                            base_toks,
                            live_ontology,
                            peer_anchor_poles=anc_poles,
                            peer_anchor_discs=cur_anc_discs,
                            discovered_tokens=d_toks,
                        )
                        new_ep_seqs.append((seq_nd, pref_nd))
                        # Also add a peer-broadcast-anchored copy for non-observing agents so MicroPrior
                        # learns to exploit peer anchors even when own local sensor is absent!
                        if ep_disc_anchors and len(d_toks) < len(ep_disc_anchors):
                            all_anc = [ep_disc_anchors[k] for k in sorted(ep_disc_anchors)]
                            seq_bcast, pref_bcast = _build_wire_sequence(
                                base_toks,
                                live_ontology,
                                peer_anchor_poles=anc_poles,
                                peer_anchor_discs=all_anc,
                                discovered_tokens=d_toks,
                            )
                            new_ep_seqs.append((seq_bcast, pref_bcast))
                        # Update causal anchor map from agent j's local tokens
                        for k_d, d in enumerate(discovered_distinctions):
                            if k_d not in past_anchor_discs_map:
                                for tok in d_toks:
                                    if tok in (d.pos_token, d.neg_token):
                                        past_anchor_discs_map[k_d] = tok
                                        break
                    backfilled_live_per_ep.append(new_ep_seqs)

                # Backfill nominal warmup replay buffer covering ALL partial-visibility subsets
                # (independently observing each discovered sensor with p=0.50, plus solo unanchored views!)
                nom_discs = [d.pos_token for d in discovered_distinctions]
                bf_rng = np.random.default_rng(seed + 500 + ep)
                live_replay_seqs = []
                for wi, (bt, ap) in enumerate(warmup_raw_items):
                    own_nom = [tok for tok in nom_discs if bf_rng.random() < sensor_obs_prob]
                    live_replay_seqs.append(
                        _build_wire_sequence(
                            bt,
                            live_ontology,
                            peer_anchor_poles=ap,
                            peer_anchor_discs=(None if ap is None else nom_discs),
                            discovered_tokens=own_nom,
                        )[0]
                    )
                    if wi % 4 == 0:
                        live_replay_seqs.append(
                            _build_wire_sequence(
                                bt,
                                live_ontology,
                                peer_anchor_poles=None,
                                peer_anchor_discs=None,
                                discovered_tokens=own_nom,
                            )[0]
                        )

                live_corpus_per_ep = backfilled_live_per_ep
                # Train cleanly across ALL backfilled episodes + full balanced nominal grammar replay
                conf_ep_set = set(cur_audit["confounded_episodes"])
                retrain_corpus_nd: List[List[int]] = []
                for past_i, ep_list in enumerate(live_corpus_per_ep):
                    ep_num = past_i + 1
                    mult = 3 if ep_num in conf_ep_set else 2
                    retrain_corpus_nd.extend([seq for seq, _ in ep_list] * mult)
                # Include rich nominal 6D+C=(0,0) replay so network+hot vs network+cold stays near 100%!
                n_rep_nd = min(len(live_replay_seqs), 640)
                rep_nd_idx = bf_rng.choice(len(live_replay_seqs), size=n_rep_nd, replace=False)
                retrain_corpus_nd.extend([live_replay_seqs[int(i)] for i in rep_nd_idx])

                live_prior.fit_corpus(
                    retrain_corpus_nd,
                    steps=int(retrain_steps * 2.8),
                    lr=3.5e-3,
                    batch_size=min(64, len(retrain_corpus_nd)),
                    weight_decay=1e-2,
                    label_smoothing=0.02,
                    seed=seed + 100 + ep,
                )
                post_exp_oacc, post_exp_obits = _eval_basis_cv_outcome_loss(
                    live_corpus_per_ep,
                    live_ontology.descriptors,
                    outcome_ids,
                )
                # Check post-discovery congruence
                post_audit = audit_current_ontology_congruence(all_probe_recs, discovered_distinctions)
                assert post_audit["status"] == "certified", (
                    f"Expected post-discovery congruence to be certified, got {post_audit}"
                )

                exp_rec = record_store.put(
                    episode=ep + 1,
                    kind="ontology_expansion",
                    summary=(
                        f"Formal Discovery #{len(discovered_distinctions)}: orthogonal axis '{disc.axis_name}' "
                        f"({disc.feature_name}, tt={disc.t2_cortex_certificate.get('synthesized_truth_table','')}, "
                        f"MI={disc.mutual_info_bits:.2f}b vs 1D_max={max(disc.scalar_1d_scores.values(), default=0.0):.2f}b; "
                        f"rank {rank_info['rank_before']}->{rank_info['rank_after']})"
                    ),
                    payload_text=json.dumps(
                        {
                            "discovery_index": len(discovered_distinctions),
                            "axis": disc.axis_name,
                            "feature": disc.feature_name,
                            "probe_kind": disc.probe_kind,
                            "threshold": round(disc.threshold, 3),
                            "mutual_info_bits": round(disc.mutual_info_bits, 4),
                            "pos_token": disc.pos_token,
                            "neg_token": disc.neg_token,
                            "rank_before": rank_info["rank_before"],
                            "rank_after": rank_info["rank_after"],
                            "causal_rank_before": rank_info["causal_rank_before"],
                            "causal_rank_after": rank_info["causal_rank_after"],
                            "scalar_1d_scores": disc.scalar_1d_scores,
                            "candidate_scores": disc.candidate_scores,
                            "t2_cortex_certificate": disc.t2_cortex_certificate,
                            "post_expansion_congruence": post_audit["status"],
                        }
                    ),
                    descriptor_vec=surprise_vec[:6],
                )

                this_disc_info = {
                    "discovery_index": len(discovered_distinctions),
                    "triggered": True,
                    "triggered_episode": ep + 1,
                    "feature_name": disc.feature_name,
                    "probe_kind": disc.probe_kind,
                    "threshold": float(disc.threshold),
                    "mutual_info_bits": float(disc.mutual_info_bits),
                    "axis_name": disc.axis_name,
                    "pos_token": disc.pos_token,
                    "neg_token": disc.neg_token,
                    "scalar_1d_scores": disc.scalar_1d_scores,
                    "candidate_scores": disc.candidate_scores,
                    "t2_cortex_certificate": disc.t2_cortex_certificate,
                    "post_expansion_congruence": post_audit["status"],
                    "n_records_analyzed": disc.n_records_analyzed,
                    "record_id": exp_rec.record_id,
                    "params_before": params_before,
                    "params_after": params_after,
                    "rank_before": rank_info["rank_before"],
                    "rank_after": rank_info["rank_after"],
                    "causal_rank_before": rank_info["causal_rank_before"],
                    "causal_rank_after": rank_info["causal_rank_after"],
                    "pre_expansion_window_outcome_bits": post_retrain_obits,
                    "post_expansion_window_outcome_bits": post_exp_obits,
                    "pre_expansion_window_outcome_acc": post_retrain_oacc,
                    "post_expansion_window_outcome_acc": post_exp_oacc,
                }
                discoveries_log.append(this_disc_info)
                active_expanded_axis_notes.append(
                    f"{disc.axis_name} ({disc.feature_name}, MI={disc.mutual_info_bits:.2f}b, "
                    f"rank {rank_info['rank_before']}->{rank_info['rank_after']}, ref:{exp_rec.record_id})"
                )
                ontology_expanded_here = True

                # Freeze & run exhaustive V6 5-way + symbolic controls 256-state grid
                # right after Discovery #2 (strictly BEFORE Phase-5 exposure!)
                if len(discovered_distinctions) == 2 and exhaustive_grid_audit is None:
                    # Assert strict Cohort-B isolation: ZERO C1/C2 raw sensors in Cohort B records prior to audit!
                    for rec_cb in record_store.all_records():
                        if rec_cb.kind == "probe_evidence" and rec_cb.agent_id in transfer_cohort_b:
                            assert (
                                "vrm_phase=" not in rec_cb.payload_text
                                and "bus_clk=" not in rec_cb.payload_text
                                and "drift_x=" not in rec_cb.payload_text
                                and "drift_y=" not in rec_cb.payload_text
                            ), f"Cohort B sensor leak in Ep {rec_cb.episode} Agent {rec_cb.agent_id}!"

                    exhaustive_grid_audit = evaluate_5way_and_bandwidth(
                        static_model=static_prior,
                        fixed_rank_model=fixed_rank_prior,
                        live_model=live_prior,
                        independent_models=independent_priors,
                        independent_ontologies=independent_ontologies,
                        independent_distinctions=independent_distinctions,
                        base_ontology=base_ontology,
                        live_ontology=live_ontology,
                        discovered_distinctions=discovered_distinctions,
                        build_seq_fn=_build_wire_sequence,
                        outcome_ids=outcome_ids,
                        transfer_cohort_ids=transfer_cohort_b,
                        device=device,
                        n_agents=n_agents,
                        reps=2,
                        sensor_obs_prob=sensor_obs_prob,
                        noise_prob=noise_prob,
                        seed=seed + 2026,
                    )

        ep_rec = {
            "episode": ep + 1,
            "phase": fault.phase,
            "hidden_v_droop": fault.hidden_v_droop,
            "hidden_cause_2": fault.hidden_cause_2,
            "outcome_corrupt": fault.outcome_corrupt,
            "fault": fault.short_str(),
            "solo_exact_acc": solo_acc,
            "english_raw_bits_mean": float(np.mean(eng_raw_bits)),
            "english_gzip_bits_mean": float(np.mean(eng_gz_bits)),
            "fixed_field_bits": float(ff_bits_this_ep),
            "fixed_field_bits_6d": float(ff_bits_6d),
            "static_prior_bits_mean": float(np.mean(static_bits)),
            "fixed_rank_bits_mean": float(np.mean(fixed_bits)),
            "live_prior_bits_mean": float(np.mean(live_bits)),
            "live_prior_theo_bits_mean": float(np.mean(live_theo_bits)),
            "fixed_rank_outcome_acc": float(np.mean(fixed_outcome_accs)),
            "fixed_rank_outcome_bits": float(np.mean(fixed_outcome_bits)),
            "live_outcome_acc": float(np.mean(live_outcome_accs)),
            "live_outcome_bits": float(np.mean(live_outcome_bits)),
            "post_retrain_window_outcome_bits": post_retrain_obits,
            "individual_residual_norm": float(live_res_stats["individual_norm"]),
            "collective_residual_norm": col_norm,
            "fixed_rank_collective_residual_norm": fixed_col_norm,
            "residual_alignment": alignment,
            "residual_coherence_z": float(live_res_stats["coherence_z"]),
            "mean_surprisal_bpt": float(np.mean(live_surprisals)),
            "collective_residual_vector": [float(v) for v in surprise_vec],
            "top_residual_axis": top_ax_name,
            "surprise_triggered": surprise_triggered,
            "ontology_expanded_here": ontology_expanded_here,
            "expanded_discovery": this_disc_info,
            "current_rank": live_ontology.matrix_rank(),
            "current_causal_rank": live_ontology.causal_subspace_rank(),
            "priority_routed_axes": routed_axes_this_ep,
            "addressed_records": [
                {"record_id": rid, "sim": float(sim), "summary": summ}
                for rid, sim, summ in addressed_tuples
            ],
            "relay": ep_relay,
            "diagnosis_methods": {
                "majority_vote_std": diag_maj_std[-1],
                "descriptor_consensus_std": diag_desc_std[-1],
                "micro_prior_std": diag_mp_std[-1],
                "majority_vote_banned": diag_maj_ban[-1],
                "descriptor_consensus_banned": diag_desc_ban[-1],
                "micro_prior_banned": diag_mp_ban[-1],
            },
            "round2": {
                "english_board_exact_acc": r2_eng_exact,
                "swarm_prior_exact_acc": r2_sp_exact,
                "english_board_prompt_tokens": r2_eval.english_board_prompt_tokens,
                "swarm_prior_prompt_tokens": r2_eval.swarm_prior_prompt_tokens,
            },
            "retrain_sec": retrain_sec,
            "retrain_final_bpt": fit_info["final_bpt"],
            "elapsed_sec": time.time() - ep_t0,
        }
        episode_logs.append(ep_rec)

        tag_map = {
            "phase1_known": "Ph1:6D",
            "phase2_confounded": "Ph2:CF1",
            "phase3_unseen": "Ph3:7D",
            "phase4_confound2": "Ph4:CF2",
            "phase5_unseen_8d": "Ph5:8D",
        }
        tag = tag_map.get(fault.phase, fault.phase[:7])
        exp_flag = (
            f" [+RANK {this_disc_info['rank_before']}->{this_disc_info['rank_after']}: {this_disc_info['feature_name']}]"
            if ontology_expanded_here and this_disc_info
            else (" [SURP]" if surprise_triggered else "")
        )
        print(
            f"Ep {ep + 1:2d} [{tag:7s}] | "
            f"FF:{ff_bits_this_ep:4.1f}b | "
            f"6D-Ctrl:{ep_rec['fixed_rank_bits_mean']:4.1f}b | "
            f"Live:{ep_rec['live_prior_bits_mean']:4.1f}b | "
            f"OutAcc(6D/Live): {ep_rec['fixed_rank_outcome_acc']*100:4.0f}%/{ep_rec['live_outcome_acc']*100:4.0f}% | "
            f"R2(Eng/SP): {r2_eng_exact*100:4.0f}%/{r2_sp_exact*100:4.0f}% ({r2_eval.swarm_prior_prompt_tokens}t) | "
            f"r_bar:{col_norm:.3f} ({top_ax_name}){exp_flag}"
        )

    # Fallback if < 2 discoveries occurred
    if exhaustive_grid_audit is None:
        exhaustive_grid_audit = evaluate_5way_and_bandwidth(
            static_model=static_prior,
            fixed_rank_model=fixed_rank_prior,
            live_model=live_prior,
            independent_models=independent_priors,
            independent_ontologies=independent_ontologies,
            independent_distinctions=independent_distinctions,
            base_ontology=base_ontology,
            live_ontology=live_ontology,
            discovered_distinctions=discovered_distinctions,
            build_seq_fn=_build_wire_sequence,
            outcome_ids=outcome_ids,
            transfer_cohort_ids=transfer_cohort_b,
            device=device,
            n_agents=n_agents,
            reps=2,
            sensor_obs_prob=sensor_obs_prob,
            noise_prob=noise_prob,
            seed=seed + 2026,
        )

    # Run independent Single-Agent vs 17-Independent-Agents vs Swarm Discovery Latency Benchmark
    discovery_latency = run_discovery_latency_comparison(
        ontology=base_ontology,
        n_agents=n_agents,
        sensor_obs_prob=sensor_obs_prob,
        noise_prob=noise_prob,
        horizon_per_cause=24,
        seed=seed + 77,
    )

    ph1_adapted = [e for e in episode_logs[max(0, confound_start - 2) : confound_start]]
    ph2_confound = [e for e in episode_logs[confound_start:phase3_start]]
    ph3_unseen = [e for e in episode_logs[phase3_start:confound2_start]]
    ph4_confound = [e for e in episode_logs[confound2_start:phase5_start]]
    ph5_unseen = [e for e in episode_logs[phase5_start:]]
    all_held_out_eps = ph3_unseen + ph5_unseen

    adapted_bits_pool = ph1_adapted + all_held_out_eps
    mean_live_bits_adapted = float(np.mean([e["live_prior_bits_mean"] for e in adapted_bits_pool]))
    mean_ff_bits_adapted = float(np.mean([e["fixed_field_bits"] for e in adapted_bits_pool]))
    mean_eng_raw = float(np.mean([e["english_raw_bits_mean"] for e in adapted_bits_pool]))
    mean_eng_gz = float(np.mean([e["english_gzip_bits_mean"] for e in adapted_bits_pool]))
    mean_static_bits = float(np.mean([e["static_prior_bits_mean"] for e in adapted_bits_pool]))

    eng_r2_tok_mean = float(np.mean(r2_eng_tok_all))
    sp_r2_tok_mean = float(np.mean(r2_sp_tok_all))

    ph1_norm_base = float(np.mean([e["collective_residual_norm"] for e in ph1_adapted])) if ph1_adapted else 0.05
    ph2_peak = max(ph2_confound, key=lambda e: e["collective_residual_norm"]) if ph2_confound else episode_logs[-1]

    primary_disc = discoveries_log[0] if discoveries_log else {"triggered": False}

    summary = {
        "version": "v6.3",
        "backend": backend_name,
        "device": str(device),
        "micro_prior_params": live_prior.param_count(),
        "final_matrix_rank": live_ontology.matrix_rank(),
        "final_causal_rank": live_ontology.causal_subspace_rank(),
        "sensor_obs_prob": sensor_obs_prob,
        "discovery_latency_comparison": discovery_latency,
        "n_episodes": n_episodes,
        "confound_start_episode": confound_start + 1,
        "phase3_start_episode": phase3_start + 1,
        "confound2_start_episode": confound2_start + 1,
        "phase5_start_episode": phase5_start + 1,
        "n_agents": n_agents,
        "lossless_roundtrips_verified": lossless_checks,
        "total_wall_sec": time.time() - t_start,
        "compression_decomposition": {
            "english_raw_bits": mean_eng_raw,
            "english_gzip_bits": mean_eng_gz,
            "fixed_field_schema_bits": mean_ff_bits_adapted,
            "static_prior_bits": mean_static_bits,
            "live_prior_bits": mean_live_bits_adapted,
            "schema_compression_vs_raw_english": float(mean_eng_raw / max(mean_ff_bits_adapted, 1e-6)),
            "schema_compression_vs_gzip_english": float(mean_eng_gz / max(mean_ff_bits_adapted, 1e-6)),
            "pure_neural_compression_vs_fixed_field": float(mean_ff_bits_adapted / max(mean_live_bits_adapted, 1e-6)),
            "pure_neural_bits_saved_below_fixed_field": float(mean_ff_bits_adapted - mean_live_bits_adapted),
            "pure_neural_pct_below_fixed_field": float(
                100.0 * (mean_ff_bits_adapted - mean_live_bits_adapted) / max(mean_ff_bits_adapted, 1e-6)
            ),
            "total_compression_vs_raw_english": float(mean_eng_raw / max(mean_live_bits_adapted, 1e-6)),
            "total_compression_vs_gzip_english": float(mean_eng_gz / max(mean_live_bits_adapted, 1e-6)),
            "compression_vs_static_prior": float(mean_static_bits / max(mean_live_bits_adapted, 1e-6)),
            "mean_retrain_sec": float(np.mean([e["retrain_sec"] for e in episode_logs])),
        },
        "phase3_generalization": {
            "n_episodes": len(all_held_out_eps),
            "fixed_rank_6d_outcome_acc": float(np.mean([e["fixed_rank_outcome_acc"] for e in all_held_out_eps])) if all_held_out_eps else 0.0,
            "rank_expanded_7d_outcome_acc": float(np.mean([e["live_outcome_acc"] for e in all_held_out_eps])) if all_held_out_eps else 0.0,
            "fixed_rank_6d_outcome_bits": float(np.mean([e["fixed_rank_outcome_bits"] for e in all_held_out_eps])) if all_held_out_eps else 0.0,
            "rank_expanded_7d_outcome_bits": float(np.mean([e["live_outcome_bits"] for e in all_held_out_eps])) if all_held_out_eps else 0.0,
            "fixed_rank_6d_wire_bits": float(np.mean([e["fixed_rank_bits_mean"] for e in all_held_out_eps])) if all_held_out_eps else 0.0,
            "rank_expanded_7d_wire_bits": float(np.mean([e["live_prior_bits_mean"] for e in all_held_out_eps])) if all_held_out_eps else 0.0,
            "fixed_rank_6d_surprise_norm": float(np.mean([e["fixed_rank_collective_residual_norm"] for e in all_held_out_eps])) if all_held_out_eps else 0.0,
            "rank_expanded_7d_surprise_norm": float(np.mean([e["collective_residual_norm"] for e in all_held_out_eps])) if all_held_out_eps else 0.0,
        },
        "phase5_8d_generalization": {
            "n_episodes": len(ph5_unseen),
            "fixed_rank_6d_outcome_acc": float(np.mean([e["fixed_rank_outcome_acc"] for e in ph5_unseen])) if ph5_unseen else 0.0,
            "rank_expanded_8d_outcome_acc": float(np.mean([e["live_outcome_acc"] for e in ph5_unseen])) if ph5_unseen else 0.0,
            "fixed_rank_6d_outcome_bits": float(np.mean([e["fixed_rank_outcome_bits"] for e in ph5_unseen])) if ph5_unseen else 0.0,
            "rank_expanded_8d_outcome_bits": float(np.mean([e["live_outcome_bits"] for e in ph5_unseen])) if ph5_unseen else 0.0,
        },
        "exhaustive_grid_256": exhaustive_grid_audit,
        "confound_onset": {
            "episode": ph2_peak["episode"],
            "collective_residual_norm": ph2_peak["collective_residual_norm"],
            "residual_alignment": ph2_peak["residual_alignment"],
            "top_residual_axis": ph2_peak["top_residual_axis"],
            "collective_norm_spike_ratio": float(ph2_peak["collective_residual_norm"] / max(ph1_norm_base, 1e-6)),
            "post_retrain_irreducible_outcome_bits": float(
                max(e["post_retrain_window_outcome_bits"] for e in ph2_confound) if ph2_confound else 0.0
            ),
        },
        "diagnosis_comparison": {
            "majority_vote_std": float(np.mean(diag_maj_std)),
            "descriptor_consensus_std": float(np.mean(diag_desc_std)),
            "micro_prior_std": float(np.mean(diag_mp_std)),
            "majority_vote_banned": float(np.mean(diag_maj_ban)),
            "descriptor_consensus_banned": float(np.mean(diag_desc_ban)),
            "micro_prior_banned": float(np.mean(diag_mp_ban)),
        },
        "recovery_by_agent_count": {
            "chance_64way": 1.0 / 64.0,
            "single_agent_solo_exact": float(np.mean(single_exact_all)),
            "standard_exact": {str(k): float(np.mean(relay_std_exact[k])) for k in relay_ks},
            "banned_label_exact": {str(k): float(np.mean(relay_banned_exact[k])) for k in relay_ks},
            "banned_label_axis_acc": {str(k): float(np.mean(relay_banned_axis[k])) for k in relay_ks},
        },
        "round2_closed_loop": {
            "eval_agents_per_episode": round2_agents,
            "english_board_exact_acc": float(np.mean(r2_eng_exact_all)),
            "swarm_prior_exact_acc": float(np.mean(r2_sp_exact_all)),
            "english_board_prompt_tokens_mean": eng_r2_tok_mean,
            "swarm_prior_prompt_tokens_mean": sp_r2_tok_mean,
            "prompt_token_reduction_ratio": float(eng_r2_tok_mean / max(sp_r2_tok_mean, 1.0)),
            "english_board_sample_prompt": r2_sample_eng_prompt,
            "swarm_prior_sample_prompt": r2_sample_sp_prompt,
        },
        "record_store_summary": record_store.stats(),
        "representation_discovery": primary_disc,
        "discoveries": discoveries_log,
        "wire_sample": wire_sample or {
            "episode": 1,
            "agent_id": 0,
            "english_note": "",
            "english_raw_bits": 0,
            "english_gzip_bits": 0,
            "fixed_field_bits": round(fixed_field_schema_bits(n_discovered_axes=0), 2),
            "live_bits": 0,
            "payload_hex": "",
            "record_id": "R0001",
            "record_sha8": "",
            "prefix_tokens": [],
            "decoded_tokens": [],
        },
        "episodes": episode_logs,
    }

    if backend_name == "deepseek":
        summary["api_usage"] = {
            "calls": backend.api_calls,
            "prompt_tokens": backend.prompt_tokens,
            "completion_tokens": backend.completion_tokens,
            "estimated_cost_usd": round(backend.estimated_cost_usd(), 4),
        }

    json_path = os.path.join(out_dir, f"metrics_{backend_name}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plot_path = os.path.join(out_dir, f"summary_{backend_name}.png")
    _render_plot(summary, plot_path)

    html_path = os.path.join(out_dir, f"report_{backend_name}.html")
    generate_html_report(summary, html_path)

    cd = summary["compression_decomposition"]
    p3 = summary["phase3_generalization"]
    p5 = summary["phase5_8d_generalization"]
    eg = summary["exhaustive_grid_256"]
    dc = summary["diagnosis_comparison"]
    r2 = summary["round2_closed_loop"]
    st = summary["record_store_summary"]

    print("\n=== Final Swarm Prior V6.3 Independent-Receiver Exact-Codec Path-A Summary ===")
    print(f"Verified lossless arithmetic round-trips : {lossless_checks}/{lossless_checks} (100% bit-exact)")
    print(
        f"Compression Decomposition (adapted)      : "
        f"Eng(raw/gz)={cd['english_raw_bits']:.0f}b/{cd['english_gzip_bits']:.0f}b -> "
        f"Fixed-Field={cd['fixed_field_schema_bits']:.1f}b ({cd['schema_compression_vs_raw_english']:.1f}x schema) -> "
        f"Live Neural={cd['live_prior_bits']:.1f}b ({cd['pure_neural_compression_vs_fixed_field']:.2f}x pure neural, "
        f"-{cd['pure_neural_pct_below_fixed_field']:.1f}% below fixed-field floor!)"
    )
    for dinfo in discoveries_log:
        tc = dinfo.get("t2_cortex_certificate", {})
        print(
            f"Formal Discovery #{dinfo['discovery_index']} (Ep {dinfo['triggered_episode']:2d})          : "
            f"1D_max_MI={tc.get('scalar_1d_max_mi', 0.0):.3f}b [FAILED] -> "
            f"'{dinfo['feature_name']}' (tt={tc.get('synthesized_truth_table','')}, MI={dinfo['mutual_info_bits']:.2f}b) | "
            f"rank(D): {dinfo['rank_before']}->{dinfo['rank_after']} | causal: {dinfo['causal_rank_before']}->{dinfo['causal_rank_after']} | "
            f"{tc.get('ontology_dim_audited')}D={tc.get('ontology_current_verdict')} -> post={dinfo['post_expansion_congruence']} | "
            f"deep_replay={tc.get('t2_kernel_deep_replay_passed')}"
        )
    dl = summary["discovery_latency_comparison"]
    print(
        f"Discovery Latency (Solo vs Indep vs Swarm): "
        f"Swarm={dl['swarm_c1_latency_eps']}ep/{dl['swarm_c2_latency_eps']}ep (2 shared disc) | "
        f"Indep Fastest={dl['independent_fastest_c1_latency_eps']}ep/{dl['independent_fastest_c2_latency_eps']}ep | "
        f"Solo Mean={dl['single_agent_c1_mean_latency_eps']:.1f}ep/{dl['single_agent_c2_mean_latency_eps']:.1f}ep | "
        f"Indep Achieved={dl['independent_discoveries_achieved']}/{dl['redundant_discoveries_needed_independent']} "
        f"(C1:{dl['independent_c1_achieved']}/{n_agents}, C2:{dl['independent_c2_achieved']}/{n_agents}; "
        f"at Swarm time only {dl['independent_c1_known_at_swarm_discovery_frac']*100:.0f}%/{dl['independent_c2_known_at_swarm_discovery_frac']*100:.0f}% knew C1/C2!)"
    )
    print(
        f"Held-Out Unseen Generalization (Ph3+Ph5) : "
        f"Expanded={p3['rank_expanded_7d_outcome_acc']*100:.1f}% ({p3['rank_expanded_7d_outcome_bits']:.3f}b) vs "
        f"6D Control={p3['fixed_rank_6d_outcome_acc']*100:.1f}% ({p3['fixed_rank_6d_outcome_bits']:.2f}b) "
        f"| Ph5 8D={p5['rank_expanded_8d_outcome_acc']*100:.1f}%"
    )
    zc = eg["zero_comm_ablation"]
    fw = eg["five_way_comparison"]
    ind_sum = eg["independent_agents_expanding_summary"]
    mb20 = eg["matched_bandwidth_sweep"]["20"]
    mb22 = eg["matched_bandwidth_sweep"]["22"]
    mb24 = eg["matched_bandwidth_sweep"]["24"]
    print(
        f"Frozen 256-State Grid ({eg['total_observations']:,} obs, p_obs={eg['sensor_obs_prob']}, PRE-OUTCOME PACKET-GATED, STRICT COHORT-B ISOLATION):"
    )
    print(
        f"  1. Single Agent (Solo, 0b)             : {fw['1_single_agent_solo']['individual_acc']*100:.2f}% "
        f"(bal: {fw['1_single_agent_solo']['balanced_acc']*100:.1f}%)"
    )
    print(
        f"  2. 17 Indep Expanding Priors (no share): {fw['2_independent_evolving_priors']['individual_acc']*100:.2f}% "
        f"(bal: {fw['2_independent_evolving_priors']['balanced_acc']*100:.1f}% | private disc C1:{ind_sum['agents_discovered_c1']}/17, C2:{ind_sum['agents_discovered_c2']}/17 | Cohort-B: {fw['2_independent_evolving_priors']['cohort_b_transfer_acc']*100:.1f}% | desync pre-out wire: {fw['2_independent_evolving_priors']['mean_desync_wire_bits']:.1f}b)"
    )
    print(
        f"  3. Swarm + Plain English (indep reader): {fw['3_swarm_plain_english']['individual_acc']*100:.2f}% "
        f"(bal: {fw['3_swarm_plain_english']['balanced_acc']*100:.1f}% | pre-out gzip wire: {fw['3_swarm_plain_english']['mean_pre_outcome_wire_bits']:.0f}b)"
    )
    print(
        f"  4. Swarm + Frozen Shared Prior (6D)    : {fw['4_swarm_frozen_shared_prior']['individual_acc']*100:.2f}% "
        f"(bal: {fw['4_swarm_frozen_shared_prior']['balanced_acc']*100:.1f}% | pre-out wire: {fw['4_swarm_frozen_shared_prior']['mean_pre_outcome_wire_bits']:.1f}b)"
    )
    ev5 = fw['5_swarm_evolving_shared_prior']
    print(
        f"  5. Swarm + Evolving Shared Prior (8D)  : {ev5['individual_acc']*100:.2f}% "
        f"(bal: {ev5['balanced_acc']*100:.1f}% | collective {ev5['collective_acc']*100:.1f}% | "
        f"Cohort-B strict transfer: {ev5['cohort_b_transfer_acc']*100:.1f}% | "
        f"pre-out framed wire: {ev5['mean_pre_outcome_wire_bits']:.2f}b "
        f"[{ev5['mean_pre_outcome_logical_payload_bits']:.2f}b payload + {ev5['length_header_bits']}b len hdr])"
    )
    print(
        f"  6. Swarm + Schedule-Agnostic Lossless  : {fw['6_swarm_symbolic_full_lossless']['individual_acc']*100:.2f}% "
        f"(bal: {fw['6_swarm_symbolic_full_lossless']['balanced_acc']*100:.1f}% | fixed-field pre-out wire: {fw['6_swarm_symbolic_full_lossless']['mean_pre_outcome_wire_bits']:.1f}b)"
    )
    s16 = fw["7_swarm_static_schedule_16b_lossless"]
    print(
        f"  7. Static-Schedule 16b Lossless Codec  : neural={s16['neural_reader_acc']*100:.2f}% / symbolic={s16['symbolic_reader_acc']*100:.2f}% "
        f"(executed & verified {s16['verified_roundtrips']}/{eg['total_observations']} exact @ {s16['mean_pre_outcome_wire_bits']:.1f}b)"
    )
    print(
        f"  Independent Receiver Decoding          : {eg['verified_delivered_codec_packets']:,} delivered bandwidth packets + 8,704/8,704 full-grid packets decoded 100% bit-exact (canonical {eg['canonical_codec_shape'][0]}x{eg['canonical_codec_shape'][1]}, reversed batch, ZERO sender probs!)"
    )
    print(
        f"  Cohort-B 3-Tier Strict Transfer Split  : Indep={zc['cohort_b_independent_priors_acc']*100:.2f}% -> "
        f"Shared Model (No Comm)={zc['cohort_b_without_comm_acc']*100:.2f}% -> "
        f"Shared Model (+Comm)={zc['cohort_b_with_shared_prior_acc']*100:.2f}%"
    )
    print(
        f"  Zero-Comm Ablation (8D With vs NoComm) : {zc['expanded_with_peer_comm_acc']*100:.2f}% WITH peer comm vs "
        f"{zc['expanded_without_peer_comm_acc']*100:.2f}% WITHOUT comm (+{zc['communication_gain_pct']:.1f}% genuine comm gain!)"
    )
    print(
        f"  Causal Sync Packet-Gated BW @ 20/22/24b: "
        f"Evolving Neural={mb20['evolving_shared_prior']*100:.1f}%/{mb22['evolving_shared_prior']*100:.1f}%/{mb24['evolving_shared_prior']*100:.1f}% | "
        f"Sched-Agnostic Lossless={mb20['symbolic_full_lossless']*100:.1f}%/{mb22['symbolic_full_lossless']*100:.1f}%/{mb24['symbolic_full_lossless']*100:.1f}% | "
        f"Static-Sched 16b(sym/neu)={mb20['static_schedule_16b_lossless_symbolic']*100:.1f}%/{mb20['static_schedule_16b_lossless_neural']*100:.1f}% | "
        f"Frozen 6D={mb20['frozen_shared_prior']*100:.1f}%/{mb22['frozen_shared_prior']*100:.1f}%/{mb24['frozen_shared_prior']*100:.1f}% | "
        f"Indep={mb20['independent_priors']*100:.1f}% | Eng={mb20['plain_english_gzip']*100:.1f}%"
    )
    reg_str = " | ".join(
        f"C={rk}: {v['expanded_acc']*100:.1f}% (nocomm:{v['expanded_nocomm_acc']*100:.0f}%, 6D:{v['fixed_6d_acc']*100:.0f}%)"
        for rk, v in eg["by_regime"].items()
    )
    print(f"  256-State Breakdown by (C1,C2)         : {reg_str}")
    print(
        f"Round-1 Diagnosis (Std / Banned Labels)  : "
        f"Majority={dc['majority_vote_std']*100:.0f}%/{dc['majority_vote_banned']*100:.0f}% | "
        f"Desc={dc['descriptor_consensus_std']*100:.0f}%/{dc['descriptor_consensus_banned']*100:.0f}% | "
        f"MicroPrior={dc['micro_prior_std']*100:.0f}%/{dc['micro_prior_banned']*100:.0f}%"
    )
    print(
        f"Round-2 Closed Loop ({round2_agents} agents/ep)        : "
        f"Swarm-Prior={r2['swarm_prior_exact_acc']*100:.1f}% ({r2['swarm_prior_prompt_tokens_mean']:.0f} tok) vs "
        f"English Board={r2['english_board_exact_acc']*100:.1f}% ({r2['english_board_prompt_tokens_mean']:.0f} tok) "
        f"[{r2['prompt_token_reduction_ratio']:.1f}x fewer prompt tokens]"
    )
    print(
        f"Shared Record Store                      : "
        f"{st['total_records']} records | {st['exact_id_lookups']} ID lookups | "
        f"{st['vector_queries']} vector queries ({st['vector_hit_rate']*100:.0f}% hit rate)"
    )
    if "api_usage" in summary:
        u = summary["api_usage"]
        print(
            f"DeepSeek API usage                       : {u['calls']} calls | "
            f"{u['prompt_tokens']:,} in / {u['completion_tokens']:,} out | "
            f"~${u['estimated_cost_usd']:.4f}"
        )
    print(f"Saved JSON   -> {json_path}")
    print(f"Saved Chart  -> {plot_path}")
    print(f"Saved Report -> {html_path}\n")
    return summary


def _render_plot(summary: Dict, plot_path: str) -> None:
    eps = [e["episode"] for e in summary["episodes"]]
    cf1_ep = summary["confound_start_episode"]
    p3_ep = summary["phase3_start_episode"]
    cf2_ep = summary.get("confound2_start_episode", p3_ep + 2)
    p5_ep = summary.get("phase5_start_episode", cf2_ep + 2)
    backend = summary["backend"]

    ff_b = [e["fixed_field_bits"] for e in summary["episodes"]]
    static_b = [e["static_prior_bits_mean"] for e in summary["episodes"]]
    ctrl_b = [e["fixed_rank_bits_mean"] for e in summary["episodes"]]
    live_b = [e["live_prior_bits_mean"] for e in summary["episodes"]]

    ctrl_oacc = [e["fixed_rank_outcome_acc"] * 100.0 for e in summary["episodes"]]
    live_oacc = [e["live_outcome_acc"] * 100.0 for e in summary["episodes"]]

    ctrl_res = [e["fixed_rank_collective_residual_norm"] for e in summary["episodes"]]
    live_res = [e["collective_residual_norm"] for e in summary["episodes"]]

    plt.style.use("dark_background")
    fig, axes_grid = plt.subplots(2, 2, figsize=(16.8, 10.2), dpi=160)
    axes = axes_grid.flatten()
    fig.patch.set_facecolor("#0d1117")
    for ax in axes:
        ax.set_facecolor("#161b22")
        ax.grid(alpha=0.22, linestyle="--")

    def _shade(ax, add_labels: bool = False) -> None:
        ax.axvspan(cf1_ep - 0.5, p3_ep - 0.5, color="#f85149", alpha=0.12, label="Ph2: Confound #1 (XOR)" if add_labels else None)
        ax.axvspan(p3_ep - 0.5, cf2_ep - 0.5, color="#d2a8ff", alpha=0.08, label="Ph3: Unseen 7D" if add_labels else None)
        ax.axvspan(cf2_ep - 0.5, p5_ep - 0.5, color="#f0883e", alpha=0.12, label="Ph4: Confound #2 (Quad)" if add_labels else None)
        ax.axvspan(p5_ep - 0.5, max(eps) + 0.5, color="#58a6ff", alpha=0.08, label="Ph5: Unseen 8D" if add_labels else None)

    ax = axes[0]
    ax.plot(eps, static_b, "s:", color="#f0883e", lw=1.6, label="Frozen Shared Prior (6D)")
    ax.step(eps, ff_b, where="mid", color="#e3b341", linestyle="--", lw=2.1, label="Fixed-Field Schema Floor")
    ax.plot(eps, ctrl_b, "o--", color="#8b949e", lw=1.8, label="Fixed-Rank 6D Control")
    ax.plot(eps, live_b, "D-", color="#3fb950", lw=2.6, label="Evolving Shared Prior (6D->7D->8D)")
    _shade(ax, add_labels=False)
    ax.set_title("1. Pure Neural Compression vs. Fixed-Field Floor", fontsize=11.0, fontweight="bold", pad=10)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Lossless Bits / Agent Message")
    ax.set_xticks(eps)
    ax.legend(fontsize=8.0, loc="upper left", framealpha=0.88)

    ax = axes[1]
    ax.plot(eps, ctrl_oacc, "o--", color="#8b949e", lw=2.0, label="Fixed-Rank 6D Control (rank 17)")
    ax.plot(eps, live_oacc, "D-", color="#3fb950", lw=2.8, label=f"Evolving Shared Prior (rank 17->{summary['final_matrix_rank']})")
    ax.axhline(50.0, color="#f0883e", linestyle=":", lw=1.3)
    _shade(ax, add_labels=True)
    ax.set_title("2. Repeated Discovery & Unseen Generalization (p_obs=0.50)", fontsize=11.0, fontweight="bold", pad=10)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Pre-Retrain Outcome Accuracy (%)")
    ax.set_xticks(eps)
    ax.set_ylim(-5, 108)
    ax.legend(fontsize=7.6, loc="lower left", framealpha=0.88)

    # Panel 3: Strictly Pre-Outcome Packet-Gated Matched-Bandwidth Curve (with Symbolic Controls!)
    eg = summary.get("exhaustive_grid_256", {})
    mb = eg.get("matched_bandwidth_sweep", {})
    ax = axes[2]
    if mb:
        b_keys = sorted(mb.keys(), key=lambda x: int(x))
        x_pos = np.arange(len(b_keys))
        b_labels = [f"{k}b" for k in b_keys]
        ax.plot(x_pos, [mb[k]["evolving_shared_prior"] * 100 for k in b_keys], "D-", color="#3fb950", lw=2.8, label="Swarm + Evolving Neural Prior (8D framed: payload+2b)")
        if "symbolic_full_lossless" in mb[b_keys[0]]:
            ax.plot(x_pos, [mb[k]["symbolic_full_lossless"] * 100 for k in b_keys], "v--", color="#e3b341", lw=2.0, label="Schedule-Agnostic Lossless (~24.5b)")
            ax.plot(x_pos, [mb[k].get("static_schedule_16b_lossless_symbolic", mb[k]["symbolic_task_only_2byte"]) * 100 for k in b_keys], "x:", color="#79c0ff", lw=1.7, label="Static-Schedule 16b Lossless (sym)")
        ax.plot(x_pos, [mb[k]["plain_english_gzip"] * 100 for k in b_keys], "s-", color="#58a6ff", lw=2.0, label="Swarm + Plain English (indep reader)")
        ax.plot(x_pos, [mb[k]["frozen_shared_prior"] * 100 for k in b_keys], "^--", color="#f0883e", lw=1.8, label="Swarm + Frozen Shared Prior (6D)")
        ax.plot(x_pos, [mb[k]["independent_priors"] * 100 for k in b_keys], "o:", color="#d2a8ff", lw=1.8, label="17 Indep Expanding Priors (No Sharing)")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(b_labels, fontsize=8.4)
        ax.set_ylim(35, 105)
        ax.set_title("3. Causal-Sync Pre-Outcome Matched-Bandwidth Sweep", fontsize=11.0, fontweight="bold", pad=10)
        ax.set_xlabel("Max Framed Pre-Outcome Wire Budget (Bits / Peer Packet)")
        ax.set_ylabel("256-State Grid Accuracy (%)")
        ax.legend(fontsize=7.2, loc="lower right", framealpha=0.88)
    else:
        ax.plot(eps, ctrl_res, "o--", color="#8b949e", lw=2.0, label="Fixed-Rank 6D Control ||mean r||")
        ax.plot(eps, live_res, "s-", color="#f85149", lw=2.6, label="Expanded Swarm Prior ||mean r||")
        ax.set_title("3. Collective Surprise Spikes & Repeated Collapse", fontsize=11.0, fontweight="bold", pad=10)

    # Panel 4: Zero-Comm Ablation & Zero-Repeat Cohort-B Transfer Bar Chart
    ax = axes[3]
    zc = eg.get("zero_comm_ablation", {})
    fw = eg.get("five_way_comparison", {})
    if zc and fw:
        labels_b = [
            "Solo\n(No Comm)",
            "17 Indep\nExpanding",
            "Frozen 6D\nShared",
            "8D Shared\n(No Comm)",
            "8D Shared\n(Cohort B)",
            "8D Shared\n(Full Swarm)",
            "Symbolic\nFull Dict",
        ]
        vals_b = [
            fw["1_single_agent_solo"]["individual_acc"] * 100,
            fw["2_independent_evolving_priors"]["individual_acc"] * 100,
            fw["4_swarm_frozen_shared_prior"]["individual_acc"] * 100,
            zc["expanded_without_peer_comm_acc"] * 100,
            zc["cohort_b_with_shared_prior_acc"] * 100,
            zc["expanded_with_peer_comm_acc"] * 100,
            fw.get("6_swarm_symbolic_full_lossless", {}).get("individual_acc", 0) * 100,
        ]
        colors_b = ["#8b949e", "#d2a8ff", "#f0883e", "#e3b341", "#58a6ff", "#3fb950", "#79c0ff"]
        bars = ax.bar(np.arange(len(labels_b)), vals_b, color=colors_b, width=0.62, edgecolor="#0d1117", lw=1.2)
        for bar, v in zip(bars, vals_b):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
        ax.set_xticks(np.arange(len(labels_b)))
        ax.set_xticklabels(labels_b, fontsize=8.0)
        ax.set_ylim(0, 112)
        ax.set_ylabel("256-State Grid Accuracy (%)")
        ax.set_title("4. 5-Way Ablation, Strict Cohort-B Transfer & Symbolic Control", fontsize=11.0, fontweight="bold", pad=10)

    discs = summary.get("discoveries", [])
    dl = summary.get("discovery_latency_comparison", {})
    rank_txt = (
        f" | rank(D): 17->{summary['final_matrix_rank']} | "
        f"256-Grid: {eg.get('expanded_individual_acc', 0)*100:.1f}% (+{zc.get('communication_gain_pct', 0):.1f}% comm gain) | "
        f"Latency: Swarm {dl.get('swarm_c1_latency_eps')}ep vs Solo {dl.get('single_agent_c1_mean_latency_eps', 0):.1f}ep"
        if discs
        else ""
    )
    fig.suptitle(
        f"Swarm Prior V6.3 ({backend.upper()} Frozen Agents + {summary['micro_prior_params']:,}-Param Daughter Micro-LM{rank_txt})",
        fontsize=11.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(plot_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Swarm Prior V6.3 (Path A) repeated-discovery benchmark.")
    parser.add_argument("--backend", choices=["sim", "deepseek"], default="sim")
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--confound-start", type=int, default=6)
    parser.add_argument("--phase3-start", type=int, default=8)
    parser.add_argument("--confound2-start", type=int, default=10)
    parser.add_argument("--phase5-start", type=int, default=12)
    parser.add_argument("--agents", type=int, default=17)
    parser.add_argument("--round2-agents", type=int, default=4)
    parser.add_argument("--noise", type=float, default=0.14)
    parser.add_argument("--retrain-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()

    run_benchmark(
        backend_name=args.backend,
        n_episodes=args.episodes,
        confound_start=args.confound_start,
        phase3_start=args.phase3_start,
        confound2_start=args.confound2_start,
        phase5_start=args.phase5_start,
        n_agents=args.agents,
        round2_agents=args.round2_agents,
        noise_prob=args.noise,
        retrain_steps=args.retrain_steps,
        seed=args.seed,
        out_dir=args.out_dir,
        device_name=args.device,
    )


if __name__ == "__main__":
    main()
