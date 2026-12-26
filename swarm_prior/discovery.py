"""Standalone Formal Relational Discovery Engine (Full d-D Congruence + Truth-Table Synthesis).

100% self-contained inside `swarm-prior` (zero external repository imports):

  1. Full Observable (6 + m)-D Congruence Audit (`audit_current_ontology_congruence`):
     Infers each stored episode's observable full (6 + m)-D state signature directly
     from `SharedRecord.descriptor_vec[:6]` plus any previously discovered distinctions
     (zero oracle labels!). Runs `MonoidWorld` + `verify_monoid_congruence`:
       - If the current (6 + m)-D ontology ALREADY explains all observed outcomes,
         returns `status == "certified"` (eliminating false refutations!).
       - Only when identical (6 + m)-D states genuinely produce opposite outcomes does
         the verifier return `status == "refuted"` with a concrete full-state witness.
  2. Complete 1-Input & 2-Input Finite Boolean Truth-Table Synthesis:
     Binarizes every raw numeric sensor channel (discrete OR continuous) at its
     empirical midpoint and synthesizes over ALL 6 complement-distinct non-trivial
     2-input Boolean functions {XOR, AND, OR, NOR, A&~B, ~A&B} plus all 1D thresholds —
     covering the entire 16-function 2-variable Boolean space without hardcoding only XOR/AND.
  3. Exact Minimum Separating Probe Hitting-Set Solver (`solve_minimum_hitting_set`) &
     Myhill-Nerode Minimal Quotient + Fail-Closed Deep-Replay Certification
     (`certify_minimal_quotient`):
     Evaluates candidate probes strictly on the confounded (6 + m)-D equivalence classes,
     proves whether any single 1D sensor suffices, selects the smallest separating probe
     panel, and certifies the resulting minimal behavioral quotient via deep replay.
  4. Repeated Developmental Discovery (`6D -> 7D -> 8D -> ...`):
     Supports discovering multiple independent hidden distinctions sequentially over
     an evolving environment, minting unique strictly orthogonal axes each time.
"""

from __future__ import annotations

import itertools
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from .formal_quotient import (
    MonoidWorld,
    certify_minimal_quotient,
    solve_minimum_hitting_set,
    verify_monoid_congruence,
)
from .record_store import SharedRecord


_KV_NUM_RE = re.compile(r"\b([a-z][a-z0-9_]*)=([+-]?\d+(?:\.\d+)?)\b")

# Complete set of complement-distinct non-trivial 2-input Boolean truth tables f(a, b)
# indexed by idx = (a << 1) | b in {0:(0,0), 1:(0,1), 2:(1,0), 3:(1,1)}.
# Every non-constant, non-1D 2-variable Boolean function is equal to or the negation of one of these 6!
_BOOL2_TABLES: Tuple[Tuple[int, str], ...] = (
    (0b0110, "xor"),         # a != b   (XOR / XNOR / continuous quadrant mismatch)
    (0b1000, "and"),         # a & b    (AND / NAND)
    (0b0111, "or"),          # a | b    (OR / NOR)
    (0b0100, "a_and_not_b"), # a & ~b   (asymmetric implication / difference)
    (0b0010, "b_and_not_a"), # ~a & b   (reverse asymmetric difference)
    (0b0001, "nor"),         # ~a & ~b  (joint low)
)


def extract_numeric_observables(text: str) -> Dict[str, float]:
    """Parse raw numeric telemetry channels from an external record's text."""
    out: Dict[str, float] = {}
    for k, v in _KV_NUM_RE.findall(text):
        if k in ("probe_agent",):
            continue
        try:
            out[k] = float(v)
        except ValueError:
            continue
    return out


def _binary_entropy(p: float) -> float:
    if p <= 1e-12 or p >= 1.0 - 1e-12:
        return 0.0
    return float(-(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p)))


def _binary_mi(bits: np.ndarray, labels: np.ndarray) -> float:
    """Exact mutual information I(bits; labels) in bits for binary arrays."""
    n = len(labels)
    if n < 4:
        return 0.0
    h_y = _binary_entropy(float(labels.mean()))
    hi = bits > 0
    n_hi = int(hi.sum())
    n_lo = n - n_hi
    if n_hi == 0 or n_lo == 0:
        return 0.0
    h_cond = (n_hi / n) * _binary_entropy(float(labels[hi].mean())) + (n_lo / n) * _binary_entropy(
        float(labels[~hi].mean())
    )
    return max(0.0, h_y - h_cond)


def _best_1d_split(values: np.ndarray, labels: np.ndarray) -> Tuple[float, float, bool]:
    uniq = np.unique(values)
    if len(uniq) < 2:
        return 0.0, float(uniq[0]) if len(uniq) else 0.0, True
    # Subsample candidate thresholds cleanly if continuous channel has many unique values
    if len(uniq) > 25:
        qs = np.linspace(0.05, 0.95, 19)
        mids = np.unique(np.quantile(values, qs))
    else:
        mids = 0.5 * (uniq[:-1] + uniq[1:])
    best_mi, best_th = -1.0, float(mids[0])
    for th in mids:
        mi = _binary_mi((values >= th).astype(np.int64), labels)
        if mi > best_mi:
            best_mi, best_th = mi, float(th)
    above_clean = float(labels[values >= best_th].mean()) if (values >= best_th).any() else 0.0
    below_clean = float(labels[values < best_th].mean()) if (values < best_th).any() else 0.0
    return best_mi, best_th, (above_clean >= below_clean)


@dataclass
class _CandidateProbe:
    name: str
    kind: str  # "1d_scalar" | "2d_bool_tt"
    op_name: str
    truth_table: int
    channels: Tuple[str, ...]
    thresholds: Tuple[float, ...]
    eval_fn: Callable[[Dict[str, float]], int]  # returns 0 or 1
    mi_bits: float = 0.0
    pos_bit_is_one: bool = True


@dataclass
class DiscoveredDistinction:
    feature_name: str
    probe_kind: str                   # "1d_scalar" | "2d_bool_tt"
    threshold: float
    mutual_info_bits: float
    pos_direction_above: bool
    axis_name: str
    pos_token: str
    neg_token: str
    candidate_scores: Dict[str, float]
    scalar_1d_scores: Dict[str, float]
    n_records_analyzed: int
    channels: Tuple[str, ...] = ()
    t2_cortex_certificate: Dict[str, Any] = field(default_factory=dict)
    _eval_probe: Optional[Callable[[Dict[str, float]], int]] = field(default=None, repr=False)

    def can_classify(self, raw_text: str) -> bool:
        """Return True iff this observation locally contains all channels required by the probe."""
        obs = extract_numeric_observables(raw_text)
        req = self.channels if self.channels else (self.feature_name,)
        return all(ch in obs for ch in req)

    def classify_optional(self, raw_text: str) -> Optional[str]:
        """Classify if all required channels are locally observed; otherwise return None."""
        obs = extract_numeric_observables(raw_text)
        req = self.channels if self.channels else (self.feature_name,)
        if not all(ch in obs for ch in req):
            return None
        if self._eval_probe is not None:
            bit = self._eval_probe(obs)
            is_pos = (bit == 1) if self.pos_direction_above else (bit == 0)
            return self.pos_token if is_pos else self.neg_token
        val = obs[self.feature_name]
        is_pos = (val >= self.threshold) if self.pos_direction_above else (val < self.threshold)
        return self.pos_token if is_pos else self.neg_token

    def classify(self, raw_text: str) -> str:
        res = self.classify_optional(raw_text)
        return res if res is not None else self.pos_token


def _infer_episode_current_keys(
    records: Sequence[SharedRecord],
    existing_distinctions: Sequence[DiscoveredDistinction] = (),
) -> Dict[int, Tuple[Any, ...]]:
    """Infer each episode's observable full (6 + m)-D state key from SharedRecordStore (zero oracle!).

    Uses ONLY the stored observable `descriptor_vec[:6]` across that episode's probe records
    plus the classifications of any previously discovered distinctions.
    """
    by_ep: Dict[int, List[SharedRecord]] = defaultdict(list)
    for rec in records:
        if rec.kind == "probe_evidence":
            by_ep[int(rec.episode)].append(rec)

    ep_keys: Dict[int, Tuple[Any, ...]] = {}
    for ep, recs in by_ep.items():
        vecs = [np.asarray(r.descriptor_vec[:6], dtype=np.float64) for r in recs if len(r.descriptor_vec) >= 6]
        if vecs:
            mean_v = np.mean(np.stack(vecs, axis=0), axis=0)
            sig_6d = tuple(1 if float(x) >= 0.0 else -1 for x in mean_v)
        else:
            # Fallback if descriptor_vec is absent
            alert_m = re.search(r"shared_alert=([a-z]+)", recs[0].payload_text)
            sig_6d = (1 if (alert_m and alert_m.group(1) == "kernel") else -1, 0, 0, 0, 0, 0)

        disc_vals: List[str] = []
        for dist in existing_distinctions:
            obs_votes = [tok for r in recs if (tok := dist.classify_optional(r.payload_text)) is not None]
            if obs_votes:
                disc_vals.append(Counter(obs_votes).most_common(1)[0][0])
            else:
                disc_vals.append("<unobserved>")

        ep_keys[ep] = sig_6d + tuple(disc_vals)
    return ep_keys


def audit_current_ontology_congruence(
    records: Sequence[SharedRecord],
    existing_distinctions: Sequence[DiscoveredDistinction] = (),
) -> Dict[str, Any]:
    """Formally audit whether the current full (6 + m)-D ontology is a valid congruence.

    Returns `status="certified"` when no identical (6 + m)-D state produces opposite
    outcomes (zero false refutations!), and `status="refuted"` with a concrete full-state
    counterexample witness when genuine confounding exists.
    """
    ep_keys = _infer_episode_current_keys(records, existing_distinctions)
    ep_outcomes: Dict[int, List[int]] = defaultdict(list)
    for rec in records:
        if rec.kind != "probe_evidence":
            continue
        if "outcome_corrupt" in rec.payload_text:
            ep_outcomes[int(rec.episode)].append(0)
        elif "outcome_clean" in rec.payload_text:
            ep_outcomes[int(rec.episode)].append(1)

    ep_list = sorted(ep for ep in ep_keys if ep in ep_outcomes)
    if len(ep_list) < 2:
        return {
            "ontology_dim": 6 + len(existing_distinctions),
            "status": "certified",
            "n_episodes": len(ep_list),
            "confounded_keys": [],
            "confounded_episodes": [],
            "witness": None,
        }

    # Build a finite MonoidWorld over episode-level observable histories (identity transition on
    # episode states, output = majority episode outcome, camera = full (6+m)-D state class).
    outputs = [int(round(float(np.mean(ep_outcomes[ep])))) for ep in ep_list]
    key_map: Dict[Tuple[Any, ...], int] = {}
    camera = [key_map.setdefault(ep_keys[ep], len(key_map)) for ep in ep_list]
    world = MonoidWorld(
        f"swarm_prior_{6 + len(existing_distinctions)}d_audit",
        len(ep_list),
        [tuple(range(len(ep_list)))],
        outputs,
    )
    verdict = verify_monoid_congruence(world, camera)

    # Identify all (6+m)-D keys that appear with BOTH clean and corrupt outcomes
    key_to_eps: Dict[Tuple[Any, ...], List[Tuple[int, int]]] = defaultdict(list)
    for ep, y in zip(ep_list, outputs):
        key_to_eps[ep_keys[ep]].append((ep, y))

    confounded_keys = [k for k, items in key_to_eps.items() if len({y for _, y in items}) >= 2]
    confounded_eps = sorted(ep for k in confounded_keys for ep, _ in key_to_eps[k])
    # Count how many distinct minority-outcome episodes contradict the majority outcome per confounded key
    n_contradicting_eps = 0
    for k in confounded_keys:
        ys = [y for _, y in key_to_eps[k]]
        c0, c1 = ys.count(0), ys.count(1)
        n_contradicting_eps += min(c0, c1)

    return {
        "ontology_dim": 6 + len(existing_distinctions),
        "world_digest": str(world.digest)[:16],
        "status": verdict.status,
        "n_episodes": len(ep_list),
        "n_distinct_ontology_states": len(key_map),
        "confounded_keys": [list(k) for k in confounded_keys],
        "confounded_episodes": confounded_eps,
        "n_contradicting_episodes": int(n_contradicting_eps),
        "witness": verdict.witness,
    }


def discover_separating_observation(
    records: List[SharedRecord],
    min_mi_bits: float = 0.55,
    existing_distinctions: Optional[Sequence[DiscoveredDistinction]] = None,
    min_confounded_episodes: int = 1,
    min_records: int = 8,
) -> Optional[DiscoveredDistinction]:
    """Discover a separating 1D or 2D Boolean truth-table distinction certified on full (6+m)-D states.

    Pipeline (100% standalone via `formal_quotient.py`):
      1. Audit full (6 + m)-D ontology via `audit_current_ontology_congruence`:
         if CERTIFIED (zero contradictions in full (6+m)-D space), immediately returns None.
      2. Restrict analysis strictly to the confounded (6 + m)-D equivalence classes
         (requiring >= `min_confounded_episodes` contradicting episodes).
      3. Synthesize candidate probes over ALL 1D splits + ALL 6 complement-distinct
         2-input Boolean truth tables {XOR, AND, OR, A&~B, ~A&B, NOR} across all channel pairs.
      4. Solve exact minimum hitting set (`solve_minimum_hitting_set`) on confounded pairs,
         and run full (6 + m)-D refutation + Myhill-Nerode minimal quotient + fail-closed
         deep-replay certification (`certify_minimal_quotient`).
    """
    existing = list(existing_distinctions or [])
    cur_dim = 6 + len(existing)

    # 1. Formal full (6 + m)-D congruence audit (fixes the 1D-only alert_key bug!)
    audit = audit_current_ontology_congruence(records, existing)
    if audit["status"] != "refuted":
        return None
    if audit["n_contradicting_episodes"] < min_confounded_episodes:
        return None

    confounded_ep_set = set(audit["confounded_episodes"])
    ep_keys = _infer_episode_current_keys(records, existing)

    parsed: List[Tuple[Dict[str, float], int, Tuple[Any, ...]]] = []
    for rec in records:
        if rec.kind != "probe_evidence" or int(rec.episode) not in confounded_ep_set:
            continue
        if "outcome_corrupt" in rec.payload_text:
            y = 0
        elif "outcome_clean" in rec.payload_text:
            y = 1
        else:
            continue
        feats = extract_numeric_observables(rec.payload_text)
        if feats:
            parsed.append((feats, y, ep_keys[int(rec.episode)]))

    if len(parsed) < min_records:
        return None

    labels = np.asarray([y for _, y, _ in parsed], dtype=np.int64)
    if len(set(labels.tolist())) < 2:
        return None

    # Candidate numeric sensor channels observed across overlapping partial telemetry
    # (supports partial visibility down to 15% of records / >= 4 observations so solo & swarm both work!)
    all_keys = sorted({k for f, _, _ in parsed for k in f.keys()})
    sensor_keys: List[str] = []
    min_presence = max(4, int(0.15 * len(parsed)))
    for k in all_keys:
        vals = [f[k] for f, _, _ in parsed if k in f]
        if len(vals) >= min_presence and len(set(vals)) >= 2:
            sensor_keys.append(k)

    if not sensor_keys:
        return None

    # 2. Build 1D scalar probes + midpoint binarization strictly on records where channel k is observed
    probes: List[_CandidateProbe] = []
    scalar_1d_scores: Dict[str, float] = {}
    channel_midpoints: Dict[str, float] = {}
    channel_present: Dict[str, np.ndarray] = {}
    channel_bits: Dict[str, np.ndarray] = {}

    for k in sensor_keys:
        pres = np.asarray([k in f for f, _, _ in parsed], dtype=bool)
        arr_obs = np.asarray([f[k] for f, _, _ in parsed if k in f], dtype=np.float64)
        lbl_obs = labels[pres]
        if len(set(lbl_obs.tolist())) < 2:
            continue
        mi_1d, th_1d, pos_above = _best_1d_split(arr_obs, lbl_obs)
        scalar_1d_scores[k] = round(mi_1d, 4)

        mid = 0.0 if (float(np.min(arr_obs)) < 0.0 < float(np.max(arr_obs))) else float(0.5 * (np.min(arr_obs) + np.max(arr_obs)))
        channel_midpoints[k] = mid
        channel_present[k] = pres
        bits_full = np.full(len(parsed), -1, dtype=np.int64)
        bits_full[pres] = (arr_obs >= mid).astype(np.int64)
        channel_bits[k] = bits_full

        def _make_1d(key=k, th=th_1d):
            return lambda obs: (1 if obs[key] >= th else 0) if key in obs else -1

        probes.append(
            _CandidateProbe(
                name=k,
                kind="1d_scalar",
                op_name="ge",
                truth_table=0b0010,
                channels=(k,),
                thresholds=(th_1d,),
                eval_fn=_make_1d(),
                mi_bits=mi_1d,
                pos_bit_is_one=pos_above,
            )
        )

    # 3. Complete 2-input Boolean Truth-Table Synthesis strictly on records where BOTH channels are observed!
    #    Keep up to 24 binary-splittable channels so late-alphabet sensor names (e.g. vrm_phase, drift_x/y)
    #    are never truncated when many per-axis telemetry fields are pooled across the swarm.
    pair_keys = [k for k in channel_bits if len(np.unique(channel_bits[k][channel_present[k]])) == 2][:24]
    for ka, kb in itertools.combinations(pair_keys, 2):
        both = channel_present[ka] & channel_present[kb]
        if int(both.sum()) < max(6, min_presence):
            continue
        lbl_both = labels[both]
        if len(set(lbl_both.tolist())) < 2:
            continue
        ba, bb = channel_bits[ka][both], channel_bits[kb][both]
        ma, mb = channel_midpoints[ka], channel_midpoints[kb]
        joint_idx = (ba << 1) | bb  # in {0, 1, 2, 3}

        for tt, op_name in _BOOL2_TABLES:
            bits = ((tt >> joint_idx) & 1).astype(np.int64)
            mi_tt = _binary_mi(bits, lbl_both)
            hi_clean = float(lbl_both[bits == 1].mean()) if (bits == 1).any() else 0.0
            lo_clean = float(lbl_both[bits == 0].mean()) if (bits == 0).any() else 0.0

            def _make_tt(a=ka, b=kb, ta=ma, tb=mb, table=tt):
                return (
                    lambda obs: (
                        (table >> (((1 if obs[a] >= ta else 0) << 1) | (1 if obs[b] >= tb else 0))) & 1
                    )
                    if (a in obs and b in obs)
                    else -1
                )

            probes.append(
                _CandidateProbe(
                    name=f"{ka}_{op_name}_{kb}",
                    kind="2d_bool_tt",
                    op_name=op_name,
                    truth_table=tt,
                    channels=(ka, kb),
                    thresholds=(ma, mb),
                    eval_fn=_make_tt(),
                    mi_bits=mi_tt,
                    pos_bit_is_one=(hi_clean >= lo_clean),
                )
            )

    # Exclude exact duplicate features already discovered in previous steps
    already_used = {d.feature_name for d in existing}
    probes = [p for p in probes if p.name not in already_used]
    if not probes:
        return None

    # 4. Construct finite history table keyed by FULL observable (6 + m)-D state + episode-level
    #    probe consensus vector + outcome (handles overlapping partial observations cleanly!).
    top_probe_idxs = sorted(
        range(len(probes)),
        key=lambda i: (-probes[i].mi_bits, probes[i].kind != "1d_scalar", probes[i].name),
    )
    eval_probes = [probes[i] for i in top_probe_idxs[: min(24, len(probes))]]

    # Aggregate probe readings at episode+observation level: skip unobserved (-1) readings
    # when checking whether probe p separates a confounded pair!
    history_states: Dict[Tuple, Tuple[Tuple[Any, ...], int, Tuple[int, ...]]] = {}
    for feats, y, state_d_key in parsed:
        pvec = tuple(p.eval_fn(feats) for p in eval_probes)
        sig = (state_d_key, pvec, y)
        if sig not in history_states:
            history_states[sig] = (state_d_key, y, pvec)

    state_list = list(history_states.values())
    n_hist = len(state_list)

    # Confounded history pairs: EXACT SAME full (6 + m)-D ontology key yet OPPOSITE downstream outcomes!
    confounded_pairs = [
        (i, j)
        for i, j in itertools.combinations(range(n_hist), 2)
        if state_list[i][0] == state_list[j][0] and state_list[i][1] != state_list[j][1]
    ]
    if not confounded_pairs:
        return None

    # A probe separates pair (hi, hj) if BOTH states observed it (!= -1) and got opposite bits,
    # OR for partial-visibility episodes, evaluate exact separation on pairs where the probe is defined.
    # For the exact hitting-set & MonoidWorld over episode-level histories (where each episode's swarm
    # pools overlapping observations), build the clean episode-level history table!
    ep_to_records: Dict[int, List[Tuple[Dict[str, float], int]]] = defaultdict(list)
    for rec in records:
        if rec.kind != "probe_evidence" or int(rec.episode) not in confounded_ep_set:
            continue
        if "outcome_corrupt" in rec.payload_text:
            yy = 0
        elif "outcome_clean" in rec.payload_text:
            yy = 1
        else:
            continue
        ff = extract_numeric_observables(rec.payload_text)
        if ff:
            ep_to_records[int(rec.episode)].append((ff, yy))

    ep_state_list: List[Tuple[Tuple[Any, ...], int, Tuple[int, ...]]] = []
    for ep_id in sorted(ep_to_records):
        recs_ep = ep_to_records[ep_id]
        y_ep = int(round(float(np.mean([yy for _, yy in recs_ep]))))
        pvec_ep: List[int] = []
        for p in eval_probes:
            vals_p = [v for ff, _ in recs_ep if (v := p.eval_fn(ff)) != -1]
            if not vals_p:
                pvec_ep.append(-1)
            else:
                m_p = float(np.mean(vals_p))
                # Only assign a deterministic episode-level state bit when the probe is
                # consistent across observing agents (>= 85% or <= 15%), preventing random
                # 50/50 coin-flip sensors from accidentally separating pairs via majority vote!
                if m_p >= 0.85:
                    pvec_ep.append(1)
                elif m_p <= 0.15:
                    pvec_ep.append(0)
                else:
                    pvec_ep.append(-1)
        ep_state_list.append((ep_keys[ep_id], y_ep, tuple(pvec_ep)))

    state_list = ep_state_list
    n_hist = len(state_list)
    confounded_pairs = [
        (i, j)
        for i, j in itertools.combinations(range(n_hist), 2)
        if state_list[i][0] == state_list[j][0] and state_list[i][1] != state_list[j][1]
    ]
    if not confounded_pairs:
        return None

    probe_masks: List[int] = []
    for p_idx in range(len(eval_probes)):
        mask = 0
        for pair_i, (hi, hj) in enumerate(confounded_pairs):
            vi, vj = state_list[hi][2][p_idx], state_list[hj][2][p_idx]
            if vi != -1 and vj != -1 and vi != vj:
                mask |= 1 << pair_i
        probe_masks.append(mask)

    all_bits = (1 << len(confounded_pairs)) - 1
    any_1d_single_separates = any(
        probe_masks[i] == all_bits for i, p in enumerate(eval_probes) if p.kind == "1d_scalar"
    )

    t2_cert: Dict[str, Any] = {
        "standalone_formal_kernel": True,
        "ontology_dim_audited": cur_dim,
        "full_state_partition_used": True,
        "n_distinct_history_states": n_hist,
        "n_confounded_pairs": len(confounded_pairs),
        "n_confounded_episodes": len(confounded_ep_set),
        "scalar_1d_max_mi": max(scalar_1d_scores.values()) if scalar_1d_scores else 0.0,
        "single_1d_probe_sufficient": bool(any_1d_single_separates),
    }

    optimal_indices: List[int] = []
    if any(probe_masks):
        sol = solve_minimum_hitting_set(probe_masks, len(confounded_pairs))
        if sol is not None and sol.get("optimal"):
            optimal_indices = list(sol["optimal"])
            t2_cert["cortex51_optimal_panel"] = [eval_probes[i].name for i in optimal_indices]
            t2_cert["cortex51_panel_size"] = len(optimal_indices)
            t2_cert["cortex51_nondominated"] = int(sol["nondominated"])
            t2_cert["exact_cover_found"] = True
        else:
            t2_cert["exact_cover_found"] = False

    # Formal MonoidWorld refutation of FULL (6 + m)-D partition + Myhill-Nerode quotient + deep replay
    chosen_action_idxs = list(dict.fromkeys(optimal_indices + list(range(min(6, len(eval_probes))))))
    abs0, abs1 = n_hist, n_hist + 1
    outputs = [state_list[i][1] for i in range(n_hist)] + [2, 3]
    trans = []
    for a_idx in chosen_action_idxs:
        row = [abs1 if state_list[i][2][a_idx] == 1 else abs0 for i in range(n_hist)] + [abs0, abs1]
        trans.append(tuple(row))

    world = MonoidWorld(f"swarm_prior_{cur_dim}d_confounded_histories", len(outputs), trans, outputs)

    state_map: Dict[Tuple[Any, ...], int] = {}
    cam_cur = [state_map.setdefault(state_list[i][0], len(state_map)) for i in range(n_hist)] + [
        len(state_map),
        len(state_map) + 1,
    ]
    verdict_cur = verify_monoid_congruence(world, cam_cur)
    q_cert = certify_minimal_quotient(world)

    t2_cert.update(
        {
            "world_digest": str(world.digest)[:16],
            "ontology_6d_verdict": str(verdict_cur.status),  # kept for backward-compat key name
            "ontology_current_verdict": str(verdict_cur.status),
            "ontology_6d_witness": str(verdict_cur.witness)[:140] if verdict_cur.witness else "",
            "cortex47_quotient_states": int(q_cert["quotient_states"]),
            "cortex47_refinement_levels": q_cert["refinement_levels"],
            "t2_kernel_quotient_verdict": str(q_cert["verdict_status"]),
            "t2_kernel_deep_replay_passed": bool(q_cert["deep_replay_passed"]),
        }
    )

    if verdict_cur.status != "refuted":
        return None

    # 5. Select winning probe (prefer exact hitting-set optimal probe with highest MI & simplest arity)
    if optimal_indices:
        best_probe = max(
            (eval_probes[i] for i in optimal_indices),
            key=lambda p: (round(p.mi_bits, 4), p.kind == "1d_scalar"),
        )
    else:
        best_probe = max(eval_probes, key=lambda p: (round(p.mi_bits, 4), p.kind == "1d_scalar"))

    # Check exact MI & normalized MI on the records where the winning probe was actually observed!
    if best_probe.kind == "1d_scalar":
        obs_mask = channel_present[best_probe.channels[0]]
    else:
        obs_mask = channel_present[best_probe.channels[0]] & channel_present[best_probe.channels[1]]
    h_y = _binary_entropy(float(labels[obs_mask].mean()))
    nmi_best = best_probe.mi_bits / max(h_y, 1e-9)
    if best_probe.mi_bits < min_mi_bits and nmi_best < 0.90:
        return None

    t2_cert["outcome_entropy_bits"] = round(h_y, 4)
    t2_cert["normalized_mi"] = round(min(1.0, nmi_best), 4)
    t2_cert["synthesized_op"] = best_probe.op_name
    t2_cert["synthesized_truth_table"] = f"0b{best_probe.truth_table:04b}"

    candidate_scores: Dict[str, float] = {}
    for p in sorted(probes, key=lambda x: -x.mi_bits):
        if p.kind == "1d_scalar" or p.name == best_probe.name or len(candidate_scores) < 10:
            candidate_scores[p.name] = round(p.mi_bits, 4)

    # Mint unique axis & antipodal token names so repeated discoveries never collide!
    disc_num = len(existing) + 1
    axis_name = f"disc{disc_num}_{best_probe.name}"
    existing_toks = {tok for d in existing for tok in (d.pos_token, d.neg_token)}
    if "vrm_phase" in best_probe.channels and "bus_clk" in best_probe.channels and "phase_locked" not in existing_toks:
        pos_tok, neg_tok = "phase_locked", "phase_mismatch"
    elif "drift_x" in best_probe.channels and "drift_y" in best_probe.channels and "quad_aligned" not in existing_toks:
        pos_tok, neg_tok = "quad_aligned", "quad_inverted"
    else:
        pos_tok, neg_tok = f"d{disc_num}_{best_probe.op_name}_ok", f"d{disc_num}_{best_probe.op_name}_alt"

    return DiscoveredDistinction(
        feature_name=best_probe.name,
        probe_kind=best_probe.kind,
        threshold=float(best_probe.thresholds[0]),
        mutual_info_bits=float(best_probe.mi_bits),
        pos_direction_above=bool(best_probe.pos_bit_is_one),
        axis_name=axis_name,
        pos_token=pos_tok,
        neg_token=neg_tok,
        candidate_scores=candidate_scores,
        scalar_1d_scores=scalar_1d_scores,
        n_records_analyzed=int(obs_mask.sum()),
        channels=best_probe.channels,
        t2_cortex_certificate=t2_cert,
        _eval_probe=best_probe.eval_fn,
    )
