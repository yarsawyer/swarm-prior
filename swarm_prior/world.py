"""Distributed 64-state fault world WITH an indistinguishable 7th hidden physical cause.

Three-Phase Experimental Structure (12 Episodes):
  Phase 1 (Episodes 1..6)  -- Known 6D World:
      Voltage rail is nominal (rail_mv ~ 945mV). Outcomes are cleanly predictable
      from the 6 known fault axes alone (hot+race -> corrupt, otherwise clean).
      MicroPrior adapts online and compresses BELOW the fixed-field schema floor.

  Phase 2 (Episodes 7..8)  -- Confounded / Hidden 7th Cause Strikes:
      Power-rail voltage droop (rail_mv ~ 810mV) begins affecting hot/kernel faults
      that have IDENTICAL 6-axis signatures to nominal episodes—yet flip the
      downstream outcome to 'outcome_corrupt'. Because rail_mv is NOT yet in the
      6D ontology, ANY 6D prior suffers irreducible surprise and ~50% outcome
      prediction on confounded states.

  Phase 3 (Episodes 9..12) -- Post-Discovery Held-Out Generalization:
      Includes UNSEEN combinations of (6D fault x 7th voltage_droop cause).
      A Fixed-Rank 6D Control remains permanently blind (~50% outcome accuracy),
      while the Rank-Expanded 7D Swarm Prior (which discovered rail_mv < 860 from
      SharedRecordStore and strictly increased rank(D) by +1) immediately separates
      the confounded histories, collapses surprise, and beats the fixed-field floor.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from .descriptors import DomainOntology, FAULT_AXES, PROBE_ZONES
from .micro_prior import MicroPrior


@dataclass(frozen=True)
class FaultState:
    """6-axis known fault state (+ optional hidden 7th physical cause & outcome)."""

    values: Tuple[int, int, int, int, int, int]  # each in {+1, -1}
    hidden_v_droop: bool = False                 # hidden cause #1: discrete XOR (vrm_phase ^ bus_clk)
    hidden_cause_2: bool = False                 # hidden cause #2: continuous quadrant (drift_x * drift_y < 0)
    outcome_corrupt: bool = False                # downstream observable outcome
    phase: str = "phase1_known"

    def to_dict(self) -> Dict[str, str]:
        out: Dict[str, str] = {}
        for (ax, pos_tok, neg_tok), v in zip(FAULT_AXES, self.values):
            out[ax] = pos_tok if v > 0 else neg_tok
        return out

    def state_id(self) -> int:
        idx = 0
        for i, v in enumerate(self.values):
            if v < 0:
                idx |= 1 << i
        return idx

    def label_tokens(self) -> List[str]:
        return [pos if v > 0 else neg for (_, pos, neg), v in zip(FAULT_AXES, self.values)]

    def short_str(self) -> str:
        return "/".join(self.label_tokens())


@dataclass
class AgentObservation:
    agent_id: int
    alert_pole: str
    zone: str
    observed_axes: Dict[str, int]
    observed_symptoms: List[str]
    severity: str
    confidence: str
    outcome_token: str                   # "outcome_clean" or "outcome_corrupt"
    telemetry_text: str                  # includes unmodeled raw sensors (rail_mv, ecc_sbe, fan_rpm, rack_id)


# Correlated 6D motifs (Phase 1 normal operations)
NORMAL_MOTIFS: List[Tuple[int, int, int, int, int, int]] = [
    (+1, +1, +1, +1, +1, +1),  # kernel/read/sync/local/deterministic/cold
    (+1, -1, +1, +1, +1, -1),  # kernel/write/sync/local/deterministic/hot
    (-1, +1, -1, -1, -1, +1),  # network/read/async/global/race/cold
    (-1, -1, -1, -1, -1, -1),  # network/write/async/global/race/hot
]

# Strictly held-out Phase 3 unseen 6D combinations (NEVER seen in warmup or Phase 1-2!)
UNSEEN_PHASE3_MOTIFS: List[Tuple[int, int, int, int, int, int]] = [
    (+1, -1, -1, +1, +1, -1),  # unseen: kernel/write/async/local/deterministic/hot
    (+1, +1, -1, -1, -1, +1),  # unseen: kernel/read/async/global/race/cold
]

# Strictly held-out Phase 5 unseen 6D combinations (NEVER seen in warmup or Ep 1-12!)
# Paired across ALL 4 combinations of (C1, C2) in {(1,0), (0,1), (1,1), (0,0)}
# under the SAME stationary physical law:
#   outcome_corrupt = (network AND hot) OR hidden_v_droop OR hidden_cause_2
UNSEEN_PHASE5_MOTIFS: List[Tuple[int, int, int, int, int, int]] = [
    (-1, +1, +1, -1, +1, +1),  # unseen: network/read/sync/global/deterministic/cold
    (-1, -1, +1, +1, +1, +1),  # unseen: network/write/sync/local/deterministic/cold
    (+1, +1, -1, +1, -1, -1),  # unseen: kernel/read/async/local/race/hot
    (+1, -1, +1, -1, -1, +1),  # unseen: kernel/write/sync/global/race/cold
]

ALL_HELD_OUT_MOTIFS = frozenset(UNSEEN_PHASE3_MOTIFS + UNSEEN_PHASE5_MOTIFS)


_TELEMETRY_SNIPPETS: Dict[Tuple[str, int], List[str]] = {
    ("layer", +1): [
        "sm_occupancy=18%, warp_exec_stall=0.74, nic_tx_err=0",
        "cuda_kernel_us=4820 (baseline 610), pcie_link_ok=true",
    ],
    ("layer", -1): [
        "rdma_retransmit=412/s, switch_ecn_marks=high, sm_util=92%",
        "allreduce_tail_ms=94.2, ib_port_rcv_err=+38, kernel_ipc=normal",
    ],
    ("path", +1): [
        "hbm_read_bw_drop=61%, load_miss_ratio=0.48, write_queue_ok",
        "prefetch_underflow=true, dirty_evictions=low, fetch_lat=3.9x",
    ],
    ("path", -1): [
        "writeback_queue_depth=98%, store_buffer_full=true, read_hit=0.91",
        "flush_stall_cycles=88%, dirty_line_pressure=critical",
    ],
    ("timing", +1): [
        "barrier_wait_skew=0.02ms, strict_lockstep_stall=true, inflight_async=0",
        "stream_sync_blocked=true, sequential_phase_lock=detected",
    ],
    ("timing", -1): [
        "out_of_order_completion=true, callback_skew=19.4ms, overlap_ratio=high",
        "nonblocking_req_backlog=143, async_fence_timeout=true",
    ],
    ("scope", +1): [
        "affected_nodes=1/64 (rank_07 only), peer_ranks=nominal",
        "isolated_socket_fault=true, cluster_mesh_healthy=true",
    ],
    ("scope", -1): [
        "affected_nodes=58/64 (mesh-wide wave), cross_rack_corr=0.93",
        "global_ring_degradation=true, multi_pod_cascade=active",
    ],
    ("pattern", +1): [
        "repro_rate=10/10 identical_step=4096, seed_invariant=true",
        "deterministic_trigger=true, exact_offset=0x4f00 every run",
    ],
    ("pattern", -1): [
        "repro_rate=3/10, timing_sensitive_interleave=true, heisenbug_flag",
        "concurrent_access_collision=intermittent, jitter_dependent=true",
    ],
    ("thermal", +1): [
        "gpu_temp=41C, vrm_temp=38C, cold_start_init=true, fan=25%",
        "die_temp=44C (below nominal), cold_cache_regime=true",
    ],
    ("thermal", -1): [
        "gpu_temp=91C, thermal_throttle_events=27, hbm_temp=94C",
        "hotspot_sensor=96C, power_cap_clipping=active, fan=100%",
    ],
}


def sample_episode_fault(
    episode_idx: int,
    confound_start: int = 6,
    phase3_start: int = 8,
    confound2_start: int = 10,
    phase5_start: int = 12,
    rng: np.random.Generator | None = None,
) -> FaultState:
    """Sample a 5-phase, 16-episode developmental schedule testing repeated rank growth (6D -> 7D -> 8D).

    Stationary physical law across ALL phases and ALL 256 states:
      outcome_corrupt = (network AND hot) OR hidden_v_droop (C1) OR hidden_cause_2 (C2)

    Phase 1 (Ep 0..5):   Known 6D world (C1=0, C2=0).
    Phase 2 (Ep 6..7):   Confound #1 (C1=1, C2=0) on exact Phase-1 kernel 6D states -> discovers 7th axis!
    Phase 3 (Ep 8..9):   Strictly held-out unseen 6D states testing C1 in {1, 0}, C2=0.
    Phase 4 (Ep 10..11): Confound #2 (C1=0, C2=1) on exact Phase-1 7D states (C1=0!) -> discovers 8th axis!
    Phase 5 (Ep 12..15): Strictly held-out unseen 6D states testing ALL 4 (C1, C2) pairs:
                         (1,0), (0,1), (1,1) [novel double-cause!], (0,0) [6D retention!].
    """
    if episode_idx < confound_start:
        vals = NORMAL_MOTIFS[episode_idx % len(NORMAL_MOTIFS)]
        corrupt = (vals[0] < 0 and vals[5] < 0)
        return FaultState(
            vals, hidden_v_droop=False, hidden_cause_2=False, outcome_corrupt=corrupt, phase="phase1_known"
        )

    if episode_idx < phase3_start:
        vals = NORMAL_MOTIFS[(episode_idx - confound_start) % 2]
        return FaultState(
            vals, hidden_v_droop=True, hidden_cause_2=False, outcome_corrupt=True, phase="phase2_confounded"
        )

    if episode_idx < confound2_start:
        idx3 = episode_idx - phase3_start
        vals = UNSEEN_PHASE3_MOTIFS[idx3 % len(UNSEEN_PHASE3_MOTIFS)]
        c1 = (idx3 % 2 == 0)
        corrupt = (vals[0] < 0 and vals[5] < 0) or c1
        return FaultState(
            vals, hidden_v_droop=c1, hidden_cause_2=False, outcome_corrupt=corrupt, phase="phase3_unseen"
        )

    if episode_idx < phase5_start:
        # Exact same 7D states (NORMAL_MOTIFS[0..1], C1=0) that were ALWAYS clean in Phase 1,
        # now confounded by the SECOND independent hidden cause C2!
        vals = NORMAL_MOTIFS[(episode_idx - confound2_start) % 2]
        return FaultState(
            vals, hidden_v_droop=False, hidden_cause_2=True, outcome_corrupt=True, phase="phase4_confound2"
        )

    idx5 = episode_idx - phase5_start
    vals = UNSEEN_PHASE5_MOTIFS[idx5 % len(UNSEEN_PHASE5_MOTIFS)]
    combos = [(True, False), (False, True), (True, True), (False, False)]
    c1, c2 = combos[idx5 % len(combos)]
    corrupt = (vals[0] < 0 and vals[5] < 0) or c1 or c2
    return FaultState(
        vals, hidden_v_droop=c1, hidden_cause_2=c2, outcome_corrupt=corrupt, phase="phase5_unseen_8d"
    )


def _pick_matching_symptoms(
    ontology: DomainOntology,
    obs_axes: Dict[str, int],
    rng: np.random.Generator,
    k: int = 2,
) -> List[str]:
    scored: List[Tuple[float, str]] = []
    for sym, prof in ontology.symptom_profiles.items():
        score = 0.0
        overlap = 0
        for ax, val in obs_axes.items():
            if ax in prof:
                score += prof[ax] * float(val)
                overlap += 1
        scored.append((score + 0.15 * overlap + float(rng.normal(0.0, 0.25)), sym))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [sym for _, sym in scored[:k]]


def generate_swarm_observations(
    fault: FaultState,
    ontology: DomainOntology,
    n_agents: int = 17,
    noise_prob: float = 0.14,
    rng: np.random.Generator | None = None,
    priority_axes: List[str] | None = None,
    sensor_obs_prob: float = 0.50,
    disabled_c1_agents: set | frozenset | None = None,
    disabled_c2_agents: set | frozenset | None = None,
) -> List[AgentObservation]:
    """Generate overlapping partial noisy probes + i.i.d. Bernoulli(0.5) raw board sensors.

    Leak-free V5 physics:
      - ALL carrier bits (vrm_phase, drift_sign, fan_mode, rack_grp) are drawn i.i.d.
        Bernoulli(0.5) per agent (ZERO odd-parity 17=8+9 counting leak across 1,600+ eps!).
      - Severity (`sev`) depends strictly on the agent's OWN locally observed axes
        (ZERO unobserved global thermal leak!).
      - Each agent independently observes each raw sensor pair with probability
        `sensor_obs_prob` (default 0.50): single-agent discovery remains 100% possible
        over time (no artificial secret-sharing lock!), while peer communication is
        genuinely needed at inference time by non-observing agents.
    """
    rng = rng or np.random.default_rng(0)
    axis_names = [ax for ax, _, _ in FAULT_AXES]
    truth_map = {ax: val for ax, val in zip(axis_names, fault.values)}
    alert_pole = FAULT_AXES[0][1] if fault.values[0] > 0 else FAULT_AXES[0][2]
    hidden_axes = axis_names[1:]
    valid_prio = [ax for ax in (priority_axes or []) if ax in hidden_axes]
    outcome_tok = "outcome_corrupt" if fault.outcome_corrupt else "outcome_clean"
    off_c1 = disabled_c1_agents or frozenset()
    off_c2 = disabled_c2_agents or frozenset()

    # True i.i.d. Bernoulli(0.5) carriers per agent — ZERO odd-count / (agent_id, sensor) leak!
    vrm_phases = rng.integers(0, 2, size=n_agents)
    drift_signs = rng.choice(np.array([-1, 1], dtype=np.int64), size=n_agents)
    fan_modes = rng.integers(0, 2, size=n_agents)
    rack_grps = rng.integers(0, 2, size=n_agents)

    # Overlapping partial visibility masks for C1 and C2 sensor pairs
    vis_c1 = np.array(
        [(aid not in off_c1) and (rng.random() < sensor_obs_prob) for aid in range(n_agents)],
        dtype=bool,
    )
    vis_c2 = np.array(
        [(aid not in off_c2) and (rng.random() < sensor_obs_prob) for aid in range(n_agents)],
        dtype=bool,
    )
    # If n_agents > 1 and sensor_obs_prob > 0, ensure at least 1 eligible agent observes each pair
    # so the swarm is not randomly blind on an entire episode while keeping individual agents partial.
    if n_agents > 1 and sensor_obs_prob > 0.0:
        elig_c1 = [aid for aid in range(n_agents) if aid not in off_c1]
        elig_c2 = [aid for aid in range(n_agents) if aid not in off_c2]
        if elig_c1 and not vis_c1.any():
            vis_c1[int(rng.choice(elig_c1))] = True
        if elig_c2 and not vis_c2.any():
            vis_c2[int(rng.choice(elig_c2))] = True

    observations: List[AgentObservation] = []
    for aid in range(n_agents):
        zone = PROBE_ZONES[aid % len(PROBE_ZONES)]
        a0 = aid % len(hidden_axes)
        a1 = (aid + 1 + (aid // len(hidden_axes))) % len(hidden_axes)
        if a1 == a0:
            a1 = (a0 + 1) % len(hidden_axes)
        chosen = [hidden_axes[a0], hidden_axes[a1]]
        # Reroute only surplus agents (beyond 3 full balanced rotations of all 5 hidden axes)
        # so priority routing sharpens surprise investigation without starving any unrouted axis.
        if valid_prio and aid >= 3 * len(hidden_axes):
            target_ax = valid_prio[aid % len(valid_prio)]
            if target_ax not in chosen:
                chosen[1] = target_ax

        obs_axes: Dict[str, int] = {}
        snippets: List[str] = [f"shared_alert={alert_pole} probe_agent={aid:02d} zone={zone}"]
        for ax in chosen:
            true_v = truth_map[ax]
            noisy_v = -true_v if rng.random() < noise_prob else true_v
            obs_axes[ax] = noisy_v
            choices = _TELEMETRY_SNIPPETS[(ax, noisy_v)]
            snippets.append(f"  - {choices[int(rng.integers(0, len(choices)))]}")

        # Raw unmodeled low-level board telemetry (overlapping partial visibility):
        #   Cause #1 (discrete 2-channel XOR):    hidden_v_droop = (vrm_phase XOR bus_clk)
        #   Cause #2 (continuous quadrant sign):  hidden_cause_2 = (drift_x * drift_y < 0)
        sensor_fields: List[str] = []
        if vis_c1[aid]:
            vrm_phase = int(vrm_phases[aid])
            bus_clk = int(vrm_phase ^ (1 if fault.hidden_v_droop else 0))
            sensor_fields.append(f"vrm_phase={vrm_phase} bus_clk={bus_clk}")
        if vis_c2[aid]:
            d_sgn = int(drift_signs[aid])
            drift_x = round(float(d_sgn * rng.uniform(1.2, 2.8)), 2)
            drift_y = round(float((d_sgn * (-1 if fault.hidden_cause_2 else 1)) * rng.uniform(1.2, 2.8)), 2)
            sensor_fields.append(f"drift_x={drift_x:+.2f} drift_y={drift_y:+.2f}")
        sensor_fields.append(f"fan_mode={int(fan_modes[aid])} rack_grp={int(rack_grps[aid])}")

        symptoms = _pick_matching_symptoms(ontology, obs_axes, rng, k=2)
        # Local-only severity: depends STRICTLY on this agent's locally observed axes (zero global leak!)
        if "thermal" in obs_axes:
            sev = "sev_high" if obs_axes["thermal"] < 0 else "sev_low"
        else:
            sev = "sev_mid"
        conf = "conf_strong" if rng.random() > 0.35 else "conf_med"

        snippets.append(f"  - indirect_counters: {', '.join(symptoms)} ({sev})")
        snippets.append(f"  - raw_board_sensors: {' '.join(sensor_fields)}")
        snippets.append(f"  - downstream_check: {outcome_tok}")

        observations.append(
            AgentObservation(
                agent_id=aid,
                alert_pole=alert_pole,
                zone=zone,
                observed_axes=obs_axes,
                observed_symptoms=symptoms,
                severity=sev,
                confidence=conf,
                outcome_token=outcome_tok,
                telemetry_text="\n".join(snippets),
            )
        )
    return observations


def infer_fault_majority_vote(messages: List[List[str]]) -> Tuple[FaultState, np.ndarray]:
    """Pure direct-pole majority voting baseline (no descriptor geometry, no neural prior)."""
    scores = np.zeros(len(FAULT_AXES), dtype=np.float64)
    pole_map = {}
    for idx, (_, pos_tok, neg_tok) in enumerate(FAULT_AXES):
        pole_map[pos_tok] = (idx, +1.0)
        pole_map[neg_tok] = (idx, -1.0)
    for msg in messages:
        for tok in msg:
            if tok in pole_map:
                idx, sign = pole_map[tok]
                scores[idx] += sign
    pred = tuple(+1 if s >= 0 else -1 for s in scores)
    return FaultState(pred), scores  # type: ignore[arg-type]


def infer_fault_zero_orchestrator(
    messages: List[List[str]],
    ontology: DomainOntology,
    direct_pole_weight: float = 2.0,
    symptom_weight: float = 0.45,
) -> Tuple[FaultState, np.ndarray]:
    """Descriptor-space consensus over direct poles + indirect symptoms."""
    scores = np.zeros(len(FAULT_AXES), dtype=np.float64)
    direct_tokens = {tok for _, pos, neg in FAULT_AXES for tok in (pos, neg)}
    symptom_tokens = set(ontology.symptom_profiles.keys())

    for msg in messages:
        stance_mult = 1.25 if "conf_strong" in msg else (0.7 if "conf_weak" in msg else 1.0)
        negate_next = False
        for tok in msg:
            if tok == "refute":
                negate_next = True
                continue
            if tok in ("confirm", "suspect", "shift", "|", "->", "<bos>", "<eos>"):
                negate_next = False
                continue
            if tok not in ontology.token_to_id:
                continue
            vec = ontology.token_vector(tok)[: len(FAULT_AXES)].astype(np.float64)
            w = direct_pole_weight if tok in direct_tokens else (symptom_weight if tok in symptom_tokens else 0.0)
            if w > 0.0:
                scores += (-1.0 if negate_next else 1.0) * stance_mult * w * vec
                negate_next = False

    pred_vals = tuple(+1 if s >= 0.0 else -1 for s in scores)
    return FaultState(pred_vals), scores  # type: ignore[arg-type]


@torch.no_grad()
def infer_fault_via_micro_prior(
    model: MicroPrior,
    messages: List[List[str]],
    ontology: DomainOntology,
    device: torch.device | None = None,
) -> Tuple[FaultState, np.ndarray]:
    """Learned neural Bayesian diagnosis via MicroPrior's in-distribution conditional likelihoods.

    Places each candidate pole (+1 vs -1) into its exact trained grammatical slot
    ([<bos>, alert_pole, "|", zone, cand_pole, cand_pole, "->", sym1, sym2, sev, conf])
    and evaluates MicroPrior's own log-likelihood of the observed indirect symptoms
    and severity tokens (plus direct pole counts if present). Works even when all
    12 direct pole labels are banned!
    """
    dev = device or next(model.parameters()).device
    model.eval()

    scores = np.zeros(len(FAULT_AXES), dtype=np.float64)
    bos = ontology.bos_id
    sep = ontology.token_to_id["|"]
    arrow = ontology.token_to_id["->"]
    zone_set = set(PROBE_ZONES)
    sev_set = {"sev_low", "sev_mid", "sev_high"}
    conf_set = {"conf_weak", "conf_med", "conf_strong"}

    # Parse each message into its grammatical components (works for both standard & banned-label)
    parsed = []
    for msg in messages:
        zone_tok = next((t for t in msg if t in zone_set), PROBE_ZONES[0])
        syms = [t for t in msg if t in ontology.symptom_profiles][:2]
        sev_tok = next((t for t in msg if t in sev_set), "sev_mid")
        conf_tok = next((t for t in msg if t in conf_set), "conf_strong")
        direct_set = set(msg)
        parsed.append((zone_tok, syms, sev_tok, conf_tok, direct_set))

    # Step 1: Infer axis 0 ('layer': kernel vs network) from direct poles + neural symptom likelihood
    # Uses the exact 5-token peer-anchored prefix layout [bos, alert, anc1, anc2, |, zone, p1, p2, ->, sym1, sym2, sev]
    # matching the primary trained positional layout of MicroPrior.
    k_id = ontology.token_to_id[FAULT_AXES[0][1]]
    n_id = ontology.token_to_id[FAULT_AXES[0][2]]
    ll_k, ll_n = 0.0, 0.0
    for zone_tok, syms, sev_tok, conf_tok, dset in parsed:
        if FAULT_AXES[0][1] in dset:
            ll_k += 2.5
        if FAULT_AXES[0][2] in dset:
            ll_n += 2.5
        if not syms:
            continue
        z_id = ontology.token_to_id[zone_tok]
        tail_ids = ontology.encode(syms + [sev_tok])
        seq_k = [bos, k_id, k_id, k_id, sep, z_id, k_id, k_id, arrow] + tail_ids
        seq_n = [bos, n_id, n_id, n_id, sep, z_id, n_id, n_id, arrow] + tail_ids
        x_pair = torch.tensor([seq_k[:-1], seq_n[:-1]], dtype=torch.long, device=dev)
        lp = model.forward_log_probs(x_pair)
        t_t = torch.tensor(tail_ids, dtype=torch.long, device=dev)
        start = 8  # predicts tail_ids[0] from arrow at index 8
        ll_k += 0.30 * float(lp[0, start : start + len(tail_ids)][torch.arange(len(tail_ids), device=dev), t_t].sum().item())
        ll_n += 0.30 * float(lp[1, start : start + len(tail_ids)][torch.arange(len(tail_ids), device=dev), t_t].sum().item())
    scores[0] = ll_k - ll_n
    inferred_alert_id = k_id if scores[0] >= 0.0 else n_id

    # Step 2: Infer axes 1..5 by placing each candidate pole into the exact trained pole slots
    for idx, (_, pos_tok, neg_tok) in enumerate(FAULT_AXES[1:], start=1):
        pos_id = ontology.token_to_id[pos_tok]
        neg_id = ontology.token_to_id[neg_tok]
        ll_pos, ll_neg = 0.0, 0.0
        for zone_tok, syms, sev_tok, conf_tok, dset in parsed:
            if pos_tok in dset:
                ll_pos += 2.5
            if neg_tok in dset:
                ll_neg += 2.5
            if not syms:
                continue
            z_id = ontology.token_to_id[zone_tok]
            tail_ids = ontology.encode(syms + [sev_tok])
            seq_p = [bos, inferred_alert_id, pos_id, pos_id, sep, z_id, pos_id, pos_id, arrow] + tail_ids
            seq_n = [bos, inferred_alert_id, neg_id, neg_id, sep, z_id, neg_id, neg_id, arrow] + tail_ids
            x_pair = torch.tensor([seq_p[:-1], seq_n[:-1]], dtype=torch.long, device=dev)
            lp = model.forward_log_probs(x_pair)
            t_t = torch.tensor(tail_ids, dtype=torch.long, device=dev)
            start = 8
            ll_pos += 0.30 * float(lp[0, start : start + len(tail_ids)][torch.arange(len(tail_ids), device=dev), t_t].sum().item())
            ll_neg += 0.30 * float(lp[1, start : start + len(tail_ids)][torch.arange(len(tail_ids), device=dev), t_t].sum().item())
        scores[idx] = ll_pos - ll_neg

    pred_vals = tuple(+1 if s >= 0.0 else -1 for s in scores)
    return FaultState(pred_vals), scores  # type: ignore[arg-type]


def fault_axis_accuracy(pred: FaultState, truth: FaultState) -> Tuple[float, bool]:
    matches = sum(int(p == t) for p, t in zip(pred.values, truth.values))
    return matches / len(truth.values), (matches == len(truth.values))
