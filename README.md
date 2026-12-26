# Swarm Prior (V6.3 — Path A)

A **100% standalone**, deterministic, peer-review-hardened research prototype of **Externalized Developmental Learning & Shared Predictive Priors for Frozen LLM Swarms**.

Instead of fine-tuning individual agents, exchanging verbose English logs, or requiring white-box KV-cache sharing (impossible over LLM APIs), **17 completely frozen agents** (tested both offline with a deterministic simulator and live with real **DeepSeek-Chat** API calls) coordinate through:

1. **An unbounded external `SharedRecordStore`** (`swarm_prior/record_store.py`) — raw telemetry and verified facts live outside neural weights and are preserved for **retroactive historical reinterpretation** after new causal coordinates are discovered.
2. **A compact, live-retrained `MicroPrior` (`77,440 → 78,208` params)** (`swarm_prior/micro_prior.py`) — implements Daughter-style fast-convergence mechanisms locally:
   - Zero-mean row-centered relational contrast descriptors (`D`, initially full-rank `17 × 57`, `<unk>` strictly zero) factored into both input embeddings and output projections,
   - Shifted-key induction heads (first half of each key comes from $t-1$),
   - Fixed non-trainable multi-scale temporal positional buffers $B(d) = b - a \ln(1 + |d - 1|)$ ($a = [2.50, 1.35, 0.70, 0.35], b = 0$ on attention heads; $a = 0.45, b = +0.70$ on copy pointer),
   - Fixed position-invariant empirical unigram log-prior $\ln(V \cdot (\text{count}(w) + 1) / (N + V))$, `dropout = 0.03`, and joint generate + pointer-copy softmax.
3. **Standalone $(6+m)$-D Formal Congruence Audit & Repeated Rank Growth** (`swarm_prior/discovery.py`, `swarm_prior/formal_quotient.py`):
   - Audits full observable $(6+m)$-D state congruence (zero false refutations when existing axes explain outcomes),
   - Synthesizes over all 6 complement-distinct non-trivial 2-input Boolean functions (`XOR`, `AND`, `OR`, `A & ~B`, `~A & B`, `NOR`) + 1D thresholds across discrete & continuous partial-visibility sensors,
   - Repeatedly discovers two non-linear hidden causes where every 1D sensor fails:
     - **Discovery #1 (Ep 7):** Discrete 2-channel XOR (`bus_clk XOR vrm_phase`, `rank(D): 17 → 18`, `causal: 6 → 7`),
     - **Discovery #2 (Ep 11):** Continuous 2-channel quadrant mismatch (`drift_x XOR drift_y`, `rank(D): 18 → 19`, `causal: 7 → 8`),
   - Retroactively re-encodes all stored episodes through the expanded coordinates before retraining and verifies every expansion via fail-closed deep replay.
4. **Canonical Fixed-Shape Independent-Receiver Lossless Arithmetic Coding** (`swarm_prior/codec.py`, `swarm_prior/eval_5way.py`):
   - Exact 32-bit integer arithmetic coder/decoder using canonical `(B=128, T=24)` padded causal inference so sender and receiver execute identical BLAS kernels on the same CPU runtime,
   - **Independent receiver decoding:** the receiver never sees sender probability tables or dropped packets; it reconstructs probabilities autoregressively from `(prefix, payload, n_tokens)` in reversed batch order and builds subsequent shared peer anchors exclusively from independently decoded tokens,
   - **Explicit framing metadata:** variable-length Evolving 8D pre-outcome packets (`{8, 9, 10}` tokens) carry an explicit packed/unpacked **2-bit length header** (`0` bits for fixed-8-token Frozen 6D packets).
5. **7-Way Matched-Bandwidth, Zero-Comm Ablation & Strict Cohort-B Transfer Suite** (`swarm_prior/eval_5way.py`):
   - Evaluates all `256` causal states (`8,704` frozen observations, `p_obs = 0.50`, zero Phase-5 exposure) across:
     1. Single Agent (Solo, `0b`),
     2. 17 Genuinely Independent Expanding Priors (17 private models/ontologies/stores, no sharing),
     3. Swarm + Plain English (independent natural-English parser & zlib wire accounting),
     4. Swarm + Frozen Shared Prior (6D),
     5. Swarm + Evolving Shared Prior (8D, framed = logical payload + 2-bit length header),
     6. Swarm + Schedule-Agnostic Lossless Fixed-Field Dictionary (`24.5b`),
     7. Swarm + Static-Schedule 16-bit Lossless Symbolic Codec (directly executed & verified `8,704/8,704`).

---

## Verified V6.3 Results (`sim` & Live Frozen `deepseek`)

![Swarm Prior V6.3 Offline Summary](results/summary_sim.png)

### Headline Comparison

| Measurement | Offline `sim` | Live Frozen `deepseek` (`$0.13`) |
|---|---:|---:|
| Formal Discovery #1 (Ep 7) | `bus_clk_xor_vrm_phase` (`MI=1.00b`, `rank 17→18`) | `bus_clk_xor_vrm_phase` (`MI=1.00b`, `rank 17→18`) |
| Formal Discovery #2 (Ep 11) | `drift_x_xor_drift_y` (`MI=0.96b`, `rank 18→19`) | `drift_x_xor_drift_y` (`MI=0.96b`, `rank 18→19`) |
| Held-Out Unseen Generalization (Ph3 + Ph5) | **`97.1%`** (`0.176b`) vs `49.0%` 6D | **`95.1%`** (`0.155b`) vs `43.1%` 6D |
| Phase-5 Strictly Unseen 8D Generalization | **`100.0%`** vs `48.5%` 6D | **`95.6%`** (`0.124b`) vs `42.7%` 6D |
| 256-State Grid: Single Agent (Solo, `0b`) | `39.76%` | `43.13%` |
| 256-State Grid: 17 Independent Expanding | `49.45%` | `47.44%` |
| 256-State Grid: Swarm + Frozen 6D (`0b` / full) | `47.47%` / `44.16%` | `47.47%` / `44.16%` |
| 256-State Grid: Swarm + Evolving 8D (No Comm) | `61.71%` | `63.63%` |
| **256-State Grid: Swarm + Evolving 8D (+Comm)** | **`94.20%`** (coll **`98.6%`**) | **`91.67%`** (coll **`96.9%`**) |
| **Zero-Comm Ablation (Peer Comm Gain)** | **`+32.49 pp`** | **`+28.04 pp`** |
| **Cohort-B 3-Tier Strict Transfer** *(Indep → Model Only → Model+Comm)* | **`47.89% → 60.82% → 94.41%`** | **`38.52% → 63.87% → 92.97%`** |
| Discovery Latency (Swarm vs. Solo Mean) | `5ep / 3ep` vs `9.1ep / 13.0ep` | `5ep / 3ep` vs `9.1ep / 13.0ep` |
| Pre-Outcome Framed Wire (Evolving 8D) | `21.74b` (`19.74b` payload + `2b` hdr) | `23.22b` (`21.22b` payload + `2b` hdr) |
| Static-Schedule 16-bit Lossless Control | `94.20%` neural / `99.80%` symbolic (`8,704/8,704`) | `91.67%` neural / `99.80%` symbolic (`8,704/8,704`) |
| **Round-2 Closed-Loop Prompt Efficiency** | `93.8%` vs `93.8%` (**`5.3×`** fewer tokens) | **`81.25%` vs `81.25%`** (`457` vs `1,466` tok, **`3.21×`** fewer) |
| Independent Receiver Decodes (Canonical `128×24`) | **`115,393`** + `8,704` (**100% bit-exact**) | **`113,084`** + `8,704` (**100% bit-exact**) |
| Live Episode Arithmetic Round-Trips | **`816 / 816`** (**100% bit-exact**) | **`816 / 816`** (**100% bit-exact**) |

### Causal-Sync Framed Matched-Bandwidth Sweep (`enc.n_bits + header_bits <= B`)

| Framed Budget | Evolving 8D (`sim`) | Evolving 8D (`deepseek`) | Frozen 6D | 17 Indep | Static-16b (Sym) | Sched-Agnostic (`24.5b`) | Plain English |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **0b** | 61.71% | 63.63% | 47.47% | 49.45% / 47.44% | 67.74% | 67.74% | 67.74% |
| **14b** | 61.81% | 61.85% | 45.82% | 49.45% / 47.44% | 67.74% | 67.74% | 67.74% |
| **16b** | 61.03% | 62.91% | 44.80% | 49.45% / 47.44% | **99.80%** | 67.74% | 67.74% |
| **18b** | 63.45% | 65.27% | 44.42% | 49.45% / 47.44% | 99.80% | 67.74% | 67.74% |
| **20b** | **71.99%** | **70.76%** | 44.30% | 49.45% / 47.44% | 99.80% | 67.74% | 67.74% |
| **22b** | **79.41%** | **77.73%** | 44.16% | 49.45% / 47.44% | 99.80% | 67.74% | 67.74% |
| **24b** | **86.96%** | **84.83%** | 44.16% | 49.45% / 47.44% | 99.80% | 67.74% | 67.74% |
| **28b** | **93.75%** | **90.92%** | 44.16% | 49.45% / 47.44% | 99.80% | **99.80%** | 67.74% |
| **200b** | 94.20% | 91.67% | 44.16% | 49.45% / 47.44% | 99.80% | 99.80% | 67.74% |
| **2200b** | 94.20% | 91.67% | 44.16% | 49.45% / 47.44% | 99.80% | 99.80% | **99.80%** |

![Swarm Prior V6.3 Live DeepSeek Summary](results/summary_deepseek.png)

---

## What Path A Proves — and Explicit Scope Limits

### Established
- **Repeated developmental learning in an external shared model** while all 17 individual agents (including real DeepSeek API LLMs) remain completely frozen.
- **Zero-repeat developmental transfer** to strictly isolated Cohort-B agents (`+12.9 pp` to `+25.4 pp` from the inherited model alone, plus `+29.1 pp` to `+33.6 pp` from peer communication).
- **Genuine collective discovery speed advantage** (`5/3` shared episodes vs `9.1/13.0` solo mean) without making individual discovery mathematically impossible.
- **Bit-exact independent-receiver lossless predictive coding** with explicit length framing and **3.2×–5.3× real LLM prompt-token savings** in closed-loop diagnosis.

### Explicit Limits & Next Direction (Path B)
- **Static-world symbolic upper bound:** Because Path A’s sender schedule and sensor assignments are fixed and known, a hand-crafted schedule-aware **16-bit lossless symbolic codec** outperforms the `21.74b` framed neural wire in this static benchmark. Demonstrating net economic advantage over static and adaptive symbolic codecs under **unannounced, non-stationary environmental shifts** (charging full synchronization and adaptation costs) is the focus of **Path B**.
- **Same-runtime determinism:** Canonical `(128×24)` sender/receiver agreement is verified bit-exact on the same CPU runtime (`torch.set_num_threads(1)`). Cross-hardware bit-exactness requires fixed-point or integer inference.
- **Supplied hypothesis library:** Formal discovery searches a supplied 2-input Boolean/threshold hypothesis family rather than inventing arbitrary new mathematical primitives.

---

## Audit & Methodology Guarantees

- **100% standalone repository:** Zero external repository imports or hidden dependencies.
- **Deterministic execution:** Seeded single-thread PyTorch (`torch.set_num_threads(1)`) and NumPy runs reproduce every metric identically across offline reruns.
- **Zero false refutations:** Verified by unit regression (`6D_explainable = certified`).
- **Zero counting leak (1,600-episode audit):** i.i.d. `Bernoulli(0.5)` carriers yield `51.1% / 51.1%` (chance) under single-sensor episode counting (`test_smoke.py`).
- **Zero `sev → thermal` leak & zero warmup leakage:** `sev` depends strictly on locally observed axes; warmup strictly excludes all held-out Phase-3 and Phase-5 motifs.
- **Zero outcome-to-bandwidth leak:** Flipping the outcome token produces `0.0b` change in pre-outcome wire bits and identical pre-outcome predictions (`test_smoke.py`).
- **Strict Cohort-B isolation:** Asserted prior to grid evaluation that Cohort-B agents (`12..16`) receive zero `vrm_phase`/`bus_clk`/`drift_x`/`drift_y` telemetry across Episodes `1..12`.

---

## Quickstart

```bash
pip install -r requirements.txt

# 1. V6.3 smoke, leak-audit & independent-receiver codec test suite (~4s, $0)
python3 test_smoke.py

# 2. Full 16-episode deterministic offline benchmark + 256-state grid (~8 min on 1 CPU thread, $0)
python3 run_benchmark.py --backend sim

# 3. Single-call DeepSeek API sanity check (~$0.0001)
cp .env.example .env   # then set DEEPSEEK_API_KEY in .env (gitignored)
python3 check_deepseek.py

# 4. Full 16-episode benchmark with 17 REAL frozen DeepSeek agents (~$0.13)
python3 run_benchmark.py --backend deepseek
```

## Outputs & Repository Layout

- `run_benchmark.py` — End-to-end 16-episode benchmark, 256-state audit, chart renderer, and report generator.
- `test_smoke.py` — Regression, leak-audit, formal discovery, and independent-receiver verification suite.
- `swarm_prior/` — Core library (`micro_prior.py`, `codec.py`, `descriptors.py`, `discovery.py`, `formal_quotient.py`, `world.py`, `agents.py`, `record_store.py`, `eval_5way.py`, `report_html.py`).
- `results/` — Saved V6.3 outputs for both `sim` and `deepseek`:
  - `results/metrics_<backend>.json` — Complete metrics, certificates, and bandwidth sweeps.
  - `results/summary_<backend>.png` — 4-panel summary figure.
  - `results/report_<backend>.html` — Standalone dark-mode interactive dashboard.

## License

MIT — see [LICENSE](LICENSE).
