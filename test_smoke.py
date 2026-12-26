"""Peer-review-hardened V6.3 smoke, leak-audit & independent-receiver regression suite for Swarm Prior.

Verifies every architectural & methodological invariant:
  1. Daughter-faithful MicroPrior: fixed non-trainable B(d) buffers (pointer +0.70),
     fixed empirical unigram log-prior, zero <unk> descriptor column.
  2. Formal Certificate Bug Fix (Reviewer Counterexample):
     When two episodes share the SAME 1D `shared_alert=kernel` yet differ on an
     existing 6D axis (e.g. `thermal=cold` vs `thermal=hot`) explaining the outcome,
     `audit_current_ontology_congruence` MUST return `certified` (ZERO false refutation!)
     and `discover_separating_observation` MUST return `None`.
  3. Zero Shortcut #1 (Warmup Leakage):
     `_pretrain_uniform_6d_grammar` strictly excludes ALL held-out Phase-3 & Phase-5 motifs.
  4. Zero Shortcut #2 (`agent_id + sensor` Leakage):
     Shuffled carriers yield near-zero 1D MI AND near-zero `(agent_id, sensor)` MI on both causes!
  5. General Truth-Table Synthesis:
     Discovers an asymmetric non-XOR/non-AND Boolean function (`a_and_not_b`, tt=0b0100).
  6. Repeated Multi-Distinction Discovery (6D -> 7D -> 8D):
     - Confound #1 (discrete XOR `vrm_phase ^ bus_clk`): 6D refuted -> 7D certified, rank 17->18.
     - Confound #2 (continuous quadrant `drift_x * drift_y < 0`): 7D refuted -> 8D certified, rank 18->19.
     - Fail-closed deep-replay audit passes on BOTH discoveries.
  7. Bit-exact lossless arithmetic coding strictly below the Fixed-Field floor.
"""

from __future__ import annotations

import numpy as np
import torch

from swarm_prior.descriptors import build_default_ontology, FAULT_AXES
from swarm_prior.micro_prior import MicroPrior, MicroPriorConfig
from swarm_prior.codec import ArithmeticCodec, fixed_field_schema_bits
from swarm_prior.record_store import SharedRecordStore
from swarm_prior.discovery import (
    audit_current_ontology_congruence,
    discover_separating_observation,
    extract_numeric_observables,
    _binary_mi,
)
from swarm_prior.world import (
    ALL_HELD_OUT_MOTIFS,
    FaultState,
    generate_swarm_observations,
    infer_fault_majority_vote,
    infer_fault_zero_orchestrator,
)
from swarm_prior.agents import SimAgentBackend, format_standard_tokens
from run_benchmark import _pretrain_uniform_6d_grammar


def _obs_to_6d(obs) -> np.ndarray:
    v = np.zeros(len(FAULT_AXES), dtype=np.float64)
    v[0] = +1.0 if obs.alert_pole == FAULT_AXES[0][1] else -1.0
    for idx, (ax, _, _) in enumerate(FAULT_AXES[1:], start=1):
        if ax in obs.observed_axes:
            v[idx] = float(obs.observed_axes[ax])
    return v


def test_all() -> None:
    ont = build_default_ontology()
    assert ont.matrix_rank() == 17
    assert ont.causal_subspace_rank() == 6
    assert np.allclose(ont.descriptors[:, ont.unk_id], 0.0), "<unk> descriptor must be strictly zero"

    # 1. Daughter-faithful fixed buffers + empirical unigram bias
    cfg = MicroPriorConfig(vocab_size=ont.vocab_size, num_descriptors=ont.num_descriptors, max_len=32)
    model = MicroPrior(cfg, ont.descriptors)
    param_names = {n for n, _ in model.named_parameters()}
    assert not any("pos_bias" in n for n in param_names), "Daughter B(d) must be non-trainable buffers!"
    assert "vocab_bias" not in param_names, "Empirical unigram vocab_bias must be non-trainable!"
    assert abs(float(model.pointer.pos_bias[1, 0].item()) - 0.70) < 1e-5, "Pointer lag-1 bias must equal +0.70"

    # 2. Reviewer Bug #1 Regression Test: 6D-explainable world MUST be CERTIFIED (zero false refutation!)
    rng = np.random.default_rng(11)
    store_ok = SharedRecordStore()
    f_cold = FaultState((+1, +1, +1, +1, +1, +1), hidden_v_droop=False, hidden_cause_2=False, outcome_corrupt=False)
    f_hot = FaultState((+1, +1, +1, +1, +1, -1), hidden_v_droop=False, hidden_cause_2=False, outcome_corrupt=True)
    for ep_i, flt in enumerate([f_cold, f_hot, f_cold, f_hot], start=1):
        for obs in generate_swarm_observations(flt, ont, n_agents=17, noise_prob=0.10, rng=rng):
            store_ok.put(ep_i, "probe_evidence", "6d_explainable", obs.telemetry_text, _obs_to_6d(obs), agent_id=obs.agent_id)
    audit_ok = audit_current_ontology_congruence(store_ok.all_records())
    assert audit_ok["status"] == "certified", f"FALSE REFUTATION on 6D-explainable world! Got: {audit_ok}"
    assert discover_separating_observation(store_ok.all_records(), min_mi_bits=0.5) is None

    # 3. Reviewer Shortcut #1 Regression Test: Warmup strictly excludes ALL held-out motifs
    _, _, used_vals = _pretrain_uniform_6d_grammar(ont, device=torch.device("cpu"), seed=7, n_episodes=60, n_agents=5)
    assert not any(v in ALL_HELD_OUT_MOTIFS for v in used_vals), "Held-out motif leaked into warmup!"

    # 4. Reviewer Shortcut #2 & #3 Regression Tests:
    #    (a) ZERO (agent_id, sensor) leakage on BOTH causes
    #    (b) ZERO 17=8+9 odd-parity counting leak across 1,600 episodes!
    #    (c) ZERO sev -> unobserved global thermal leak!
    rng_leak = np.random.default_rng(99)
    pairs_c1: dict = {}
    pairs_c2: dict = {}
    bus_sums_c1, bus_ys = [], []
    dy_sums_c2, dy_ys = [], []
    sev_thermal_leaks = 0
    for ep_i in range(1600):
        c1 = (ep_i % 2 == 1)
        c2 = ((ep_i // 2) % 2 == 1)
        th_val = -1 if ((ep_i // 4) % 2 == 1) else +1
        flt = FaultState((+1, +1, +1, +1, +1, th_val), hidden_v_droop=c1, hidden_cause_2=c2, outcome_corrupt=(c1 or c2))
        obs_ep = generate_swarm_observations(flt, ont, n_agents=17, noise_prob=0.0, rng=rng_leak, sensor_obs_prob=1.0)
        b_cnt, dy_cnt = 0, 0
        for obs in obs_ep:
            if "thermal" not in obs.observed_axes and obs.severity != "sev_mid":
                sev_thermal_leaks += 1
            s = extract_numeric_observables(obs.telemetry_text)
            b_bit = int(s["bus_clk"] >= 0.5)
            dy_bit = int(s["drift_y"] >= 0.0)
            b_cnt += b_bit
            dy_cnt += dy_bit
            if ep_i < 60:
                pairs_c1.setdefault((obs.agent_id, b_bit), []).append(int(c1))
                pairs_c2.setdefault((obs.agent_id, int(s["drift_x"] >= 0.0)), []).append(int(c2))
        bus_sums_c1.append(b_cnt)
        bus_ys.append(int(c1))
        dy_sums_c2.append(dy_cnt)
        dy_ys.append(int(c2))
    assert sev_thermal_leaks == 0, f"sev leaked unobserved global thermal {sev_thermal_leaks} times!"
    acc_c1_id = np.mean([max(np.mean(v), 1.0 - np.mean(v)) for v in pairs_c1.values()])
    acc_c2_id = np.mean([max(np.mean(v), 1.0 - np.mean(v)) for v in pairs_c2.values()])
    assert acc_c1_id < 0.65, f"(agent_id, bus_clk) shortcut leaked! acc={acc_c1_id:.3f}"
    assert acc_c2_id < 0.65, f"(agent_id, drift_x) shortcut leaked! acc={acc_c2_id:.3f}"
    # Best threshold classifier on episode sum(bus_clk) and sum(drift_y > 0) across 1,600 episodes MUST be ~50%!
    bus_arr, by_arr = np.asarray(bus_sums_c1), np.asarray(bus_ys)
    dy_arr, dyy_arr = np.asarray(dy_sums_c2), np.asarray(dy_ys)
    best_count_c1 = max(
        max(float(((bus_arr >= th) == by_arr).mean()), float(((bus_arr < th) == by_arr).mean()))
        for th in range(1, 18)
    )
    best_count_c2 = max(
        max(float(((dy_arr >= th) == dyy_arr).mean()), float(((dy_arr < th) == dyy_arr).mean()))
        for th in range(1, 18)
    )
    assert best_count_c1 < 0.56, f"Odd-parity counting leak on C1 across 1600 eps! acc={best_count_c1:.3f}"
    assert best_count_c2 < 0.56, f"Odd-parity counting leak on C2 across 1600 eps! acc={best_count_c2:.3f}"

    # 5. General Truth-Table Synthesis Test: discover asymmetric `a_and_not_b` (tt=0b0100, NOT XOR/AND!)
    store_asym = SharedRecordStore()
    rng_a = np.random.default_rng(55)
    f_base = FaultState((+1, +1, +1, +1, +1, +1), outcome_corrupt=False)
    for ep_i, asym_on in enumerate([False, False, True, True], start=1):
        for aid in range(17):
            # If asym_on: (a=1, b=0); if not asym_on: uniform over {(0,0),(0,1),(1,1)}
            if asym_on:
                sa, sb = 1, 0
            else:
                sa, sb = [(0, 0), (0, 1), (1, 1)][int(rng_a.integers(0, 3))]
            out_tok = "outcome_corrupt" if asym_on else "outcome_clean"
            txt = f"shared_alert=kernel probe_agent={aid:02d} zone=zone_0\n  - raw: sa={sa} sb={sb}\n  - downstream_check: {out_tok}"
            store_asym.put(ep_i, "probe_evidence", "asym", txt, np.ones(6, dtype=np.float64), agent_id=aid)
    disc_asym = discover_separating_observation(store_asym.all_records(), min_mi_bits=0.90, min_confounded_episodes=2)
    assert disc_asym is not None, "Failed to synthesize asymmetric 2-input Boolean function!"
    assert disc_asym.mutual_info_bits > 0.99
    assert disc_asym.t2_cortex_certificate["synthesized_op"] in ("a_and_not_b", "b_and_not_a")

    # 6. Repeated Multi-Distinction Discovery (6D -> 7D -> 8D, rank 17 -> 18 -> 19)!
    store = SharedRecordStore()
    f_clean = FaultState((+1, +1, +1, +1, +1, +1), hidden_v_droop=False, hidden_cause_2=False, outcome_corrupt=False)
    f_c1 = FaultState((+1, +1, +1, +1, +1, +1), hidden_v_droop=True, hidden_cause_2=False, outcome_corrupt=True)
    f_c2 = FaultState((+1, +1, +1, +1, +1, +1), hidden_v_droop=False, hidden_cause_2=True, outcome_corrupt=True)
    f_clean2 = FaultState((+1, -1, +1, +1, +1, -1), hidden_v_droop=False, hidden_cause_2=False, outcome_corrupt=False)
    f_c1_2 = FaultState((+1, -1, +1, +1, +1, -1), hidden_v_droop=True, hidden_cause_2=False, outcome_corrupt=True)
    f_c2_2 = FaultState((+1, -1, +1, +1, +1, -1), hidden_v_droop=False, hidden_cause_2=True, outcome_corrupt=True)

    # Phase 1 + Confound #1
    for ep_i, flt in enumerate([f_clean, f_clean2, f_c1, f_c1_2], start=1):
        for obs in generate_swarm_observations(flt, ont, n_agents=17, noise_prob=0.10, rng=rng):
            store.put(ep_i, "probe_evidence", "ph12", obs.telemetry_text, _obs_to_6d(obs), agent_id=obs.agent_id)

    disc1 = discover_separating_observation(store.all_records(), min_mi_bits=0.65, min_confounded_episodes=2)
    assert disc1 is not None, "Discovery #1 failed!"
    assert max(disc1.scalar_1d_scores.values()) < 0.10, f"1D leaked on Cause #1: {disc1.scalar_1d_scores}"
    assert "vrm_phase" in disc1.feature_name and "bus_clk" in disc1.feature_name
    assert disc1.mutual_info_bits > 0.85 and disc1.t2_cortex_certificate["normalized_mi"] > 0.99
    c1_cert = disc1.t2_cortex_certificate
    assert c1_cert["ontology_current_verdict"] == "refuted"
    assert c1_cert["t2_kernel_deep_replay_passed"] is True
    assert c1_cert["single_1d_probe_sufficient"] is False

    # Post-Discovery #1: 7D ontology MUST now be CERTIFIED on Ep 1..4!
    assert audit_current_ontology_congruence(store.all_records(), [disc1])["status"] == "certified"
    r1 = ont.add_orthogonal_axis(disc1.axis_name, disc1.pos_token, disc1.neg_token)
    assert r1["rank_before"] == 17 and r1["rank_after"] == 18
    model.expand_basis(ont.descriptors)

    # Confound #2 (continuous quadrant mismatch `drift_x * drift_y < 0`)
    for ep_i, flt in enumerate([f_c2, f_c2_2], start=5):
        for obs in generate_swarm_observations(flt, ont, n_agents=17, noise_prob=0.10, rng=rng):
            store.put(ep_i, "probe_evidence", "ph4", obs.telemetry_text, _obs_to_6d(obs), agent_id=obs.agent_id)

    disc2 = discover_separating_observation(
        store.all_records(), min_mi_bits=0.65, existing_distinctions=[disc1], min_confounded_episodes=2
    )
    assert disc2 is not None, "Discovery #2 failed!"
    assert max(disc2.scalar_1d_scores.values()) < 0.35, f"1D leaked on Cause #2: {disc2.scalar_1d_scores}"
    assert disc2.t2_cortex_certificate["single_1d_probe_sufficient"] is False
    assert "drift_x" in disc2.feature_name and "drift_y" in disc2.feature_name
    assert disc2.mutual_info_bits > 0.85 and disc2.t2_cortex_certificate["normalized_mi"] > 0.99
    c2_cert = disc2.t2_cortex_certificate
    assert c2_cert["ontology_dim_audited"] == 7
    assert c2_cert["ontology_current_verdict"] == "refuted"
    assert c2_cert["t2_kernel_deep_replay_passed"] is True

    # Post-Discovery #2: 8D ontology MUST now be CERTIFIED across ALL Ep 1..6!
    assert audit_current_ontology_congruence(store.all_records(), [disc1, disc2])["status"] == "certified"
    r2 = ont.add_orthogonal_axis(disc2.axis_name, disc2.pos_token, disc2.neg_token)
    assert r2["rank_before"] == 18 and r2["rank_after"] == 19
    assert r2["causal_rank_before"] == 7 and r2["causal_rank_after"] == 8
    model.expand_basis(ont.descriptors)

    # 7. Bit-exact lossless arithmetic coding strictly below Fixed-Field floor
    obs_list = generate_swarm_observations(f_clean, ont, n_agents=17, noise_prob=0.12, rng=rng)
    seqs = [ont.encode(format_standard_tokens(o, ont)[0]) for o in obs_list]
    model.fit_corpus(seqs, steps=60, lr=5e-3, batch_size=16, seed=1)
    codec = ArithmeticCodec(model)
    pref = seqs[0][:3]
    body = seqs[0][3:]
    enc = codec.encode(pref, body)
    dec = codec.decode(pref, enc.payload, enc.n_tokens)
    assert dec == body, "Arithmetic codec round-trip mismatch!"
    ff_bits = fixed_field_schema_bits(n_discovered_axes=0)
    assert enc.n_bits < ff_bits, f"Expected neural bits {enc.n_bits} < fixed_field {ff_bits:.1f}"

    # Verify Banned-Label recovery beats Majority Vote on a negative-pole state (not tie-break +1!)
    f_neg = FaultState((-1, -1, -1, -1, -1, -1), outcome_corrupt=True)
    obs_neg = generate_swarm_observations(f_neg, ont, n_agents=17, noise_prob=0.10, rng=rng)
    backend = SimAgentBackend(ont, seed=1)
    turns = backend.run_episode_agents(obs_neg, episode_idx=0)
    p_desc, _ = infer_fault_zero_orchestrator([t.banned_label_tokens for t in turns], ont)
    p_maj, _ = infer_fault_majority_vote([t.banned_label_tokens for t in turns])
    assert sum(a == b for a, b in zip(p_desc.values, f_neg.values)) > sum(
        a == b for a, b in zip(p_maj.values, f_neg.values)
    )

    # 8. V6.3 Flipped-Outcome Bandwidth Invariance, Independent Receiver Decoding & Framed Causal Sync Audit
    from swarm_prior.codec import decode_batch_independent, encode_batch_canonical, length_header_bits
    from swarm_prior.eval_5way import compute_pre_outcome_bits_and_preds, simulate_causal_budget_delivery
    from run_benchmark import _build_wire_sequence
    c_id = ont.token_to_id["outcome_clean"]
    f_id = ont.token_to_id["outcome_corrupt"]
    prefs_test = [s.index(ont.token_to_id["|"]) + 1 for s in seqs]
    seqs_flipped = [
        list(s[:-2]) + [f_id if s[-2] == c_id else c_id, s[-1]]
        for s in seqs
    ]
    p_orig, b_orig = compute_pre_outcome_bits_and_preds(
        model, seqs, (c_id, f_id), torch.device("cpu"), prefs_test, verify_decode=True
    )
    p_flip, b_flip = compute_pre_outcome_bits_and_preds(
        model, seqs_flipped, (c_id, f_id), torch.device("cpu"), prefs_test, verify_decode=True
    )
    max_bit_diff = float(np.max(np.abs(b_orig - b_flip)))
    assert max_bit_diff == 0.0, f"Outcome token leaked into pre-outcome wire bits! max_diff={max_bit_diff}"
    assert np.array_equal(p_orig, p_flip), "Outcome token leaked into pre-outcome predictions!"

    # Verify independent canonical receiver decoding (reversed batch order, ZERO shared probability tables!)
    pairs_indep = [(s[:p], s[p:-2]) for s, p in zip(seqs, prefs_test)]
    enc_batch = encode_batch_canonical(model, pairs_indep, device=torch.device("cpu"))
    dec_batch = decode_batch_independent(
        model,
        [(p, e.payload, e.n_tokens) for (p, _), e in zip(pairs_indep, enc_batch)],
        device=torch.device("cpu"),
        reverse_batch_order=True,
    )
    assert all(d == b for (_, b), d in zip(pairs_indep, dec_batch)), "Independent receiver decode failed!"

    # Verify per-budget causal synchronization with explicit 2-bit length header:
    # at B=1.0b, ZERO packets deliver and ZERO orphan context leaks into later agents!
    trial_sync = [{
        "base_toks": [format_standard_tokens(o, ont)[0] for o in obs_list],
        "local_disc": [[disc1.classify_optional(o.telemetry_text), disc2.classify_optional(o.telemetry_text)] for o in obs_list],
        "thermal_obs": [("cold" if o.observed_axes["thermal"] > 0 else "hot") if "thermal" in o.observed_axes else None for o in obs_list],
    }]
    hdr_2b = length_header_bits(2)
    assert hdr_2b == 2
    poles_tiny, discs_tiny, deliv_tiny = simulate_causal_budget_delivery(
        trial_sync, model, ont, _build_wire_sequence, (c_id, f_id), 1.0, len(obs_list), 2, True, torch.device("cpu"),
        discovered_distinctions=(disc1, disc2), header_bits=hdr_2b, verify_decode=True,
    )
    assert not deliv_tiny.any() and not poles_tiny[0] and not discs_tiny[0], "Causal sync delivered under 1.0b!"
    # And at B=18.0b framed (16b payload + 2b length hdr), every delivered packet decodes independently!
    poles_18, discs_18, deliv_18 = simulate_causal_budget_delivery(
        trial_sync, model, ont, _build_wire_sequence, (c_id, f_id), 18.0, len(obs_list), 2, True, torch.device("cpu"),
        discovered_distinctions=(disc1, disc2), header_bits=hdr_2b, verify_decode=True,
    )

    print(
        f"ALL V6.3 SMOKE & LEAK-AUDIT TESTS PASSED! ("
        f"params={model.param_count():,}, rank(D): 17->18->19, "
        f"6D_explainable=certified, "
        f"1600ep_counting_acc={best_count_c1*100:.1f}%/{best_count_c2*100:.1f}% [ZERO COUNT LEAK], "
        f"sev_thermal_leaks=0, flipped_outcome_bw_delta={max_bit_diff:.1f}b [ZERO BW LEAK], "
        f"independent_rx_causal_sync=True ({int(deliv_18.sum())}/17 decoded@18b_framed), "
        f"asym_tt={disc_asym.t2_cortex_certificate['synthesized_op']}, "
        f"D1={disc1.feature_name}[MI={disc1.mutual_info_bits:.2f}b], "
        f"D2={disc2.feature_name}[MI={disc2.mutual_info_bits:.2f}b], "
        f"neural_bits={enc.n_bits}b < ff={ff_bits:.1f}b)"
    )


if __name__ == "__main__":
    test_all()
