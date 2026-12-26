"""Frozen homogeneous agent backends (Sim + real async DeepSeek API).

Improvements over V1:
  - Symmetric SimAgentBackend Round-2 (zero synthetic handicap favoring Swarm-Prior).
  - Contested-axis uncertainty flagging in Round-2 Swarm-Prior prompts + agent's own
    local telemetry probe to prevent synchronized mistakes (Episode 8 fix).
  - Supports peer-context episode conditioning & discovered 7th-axis tokens.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import zlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from .descriptors import DomainOntology, FAULT_AXES
from .world import AgentObservation, FaultState


@dataclass
class AgentTurnResult:
    agent_id: int
    english_note: str
    english_raw_bits: int
    english_gzip_bits: int
    distinction_tokens: List[str]        # 6D + outcome sequence
    banned_label_tokens: List[str]       # indirect-symptom-only sequence (direct poles banned)
    single_guess: FaultState             # solo 64-way guess without swarm comms


@dataclass
class Round2EvalResult:
    english_board_prompt_tokens: int
    swarm_prior_prompt_tokens: int
    english_board_guesses: List[FaultState]
    swarm_prior_guesses: List[FaultState]
    english_board_sample_prompt: str
    swarm_prior_sample_prompt: str


_ROUND2_SYSTEM_PROMPT = (
    "You are a frozen GPU-cluster diagnostic agent performing Round 2 synthesis. "
    'Return STRICT JSON ONLY: {"final_guess": {"layer":"kernel|network","path":"read|write",'
    '"timing":"sync|async","scope":"local|global","pattern":"deterministic|race","thermal":"cold|hot"}}.'
)


def _approx_tokens(text: str, include_system: bool = True) -> int:
    """BPE-like token count estimate aligned with DeepSeek API usage (includes system prompt)."""
    sys_tok = max(1, int(round(len(_ROUND2_SYSTEM_PROMPT) / 3.9))) if include_system else 0
    return sys_tok + max(1, int(round(len(text) / 3.9)))


def _byte_bits(text: str) -> Tuple[int, int]:
    raw = text.encode("utf-8")
    gz = zlib.compress(raw, level=9)
    return len(raw) * 8, len(gz) * 8


def build_english_board_prompt(
    agent_obs: AgentObservation,
    peer_notes: List[Tuple[int, str]],
) -> str:
    lines = [
        "Round 2 Final Diagnosis (Plain-English Shared Board).",
        "Your local probe:",
        agent_obs.telemetry_text,
        "",
        "Full peer diagnostic notes from the shared message board:",
    ]
    for pid, note in peer_notes:
        lines.append(f"  [Agent {pid:02d}] {note}")
    lines.append(
        "\nSynthesize all peer notes and output the final 6-axis fault diagnosis as strict JSON "
        'with key "final_guess": {"layer","path","timing","scope","pattern","thermal"}.'
    )
    return "\n".join(lines)


def build_swarm_prior_prompt(
    agent_obs: AgentObservation,
    collective_axis_scores: np.ndarray,
    surprise_vec: np.ndarray,
    surprise_flag: bool,
    addressed_records: List[Tuple[str, float, str]],
    expanded_axis_note: Optional[str] = None,
    contested_margin: float = 2.3,
) -> str:
    """Compact calibrated Round-2 prompt with posterior confidence + concise 1-line local probe.

    Because each direct vote contributes ~1.41 to collective_axis_scores, a clean 5-to-2
    majority scores ~4.2 (high confidence), while a genuine 4-to-3 near-tie scores ~1.4.
    Setting contested_margin=2.3 flags ONLY genuinely tied axes while keeping prompt cost compact.
    """
    axis_lookup = {ax: (pos, neg) for ax, pos, neg in FAULT_AXES}
    dist_parts = []
    contested_axes = []
    for i, (ax, pos_tok, neg_tok) in enumerate(FAULT_AXES):
        s = float(collective_axis_scores[i])
        pole = pos_tok if s >= 0 else neg_tok
        conf_p = 1.0 / (1.0 + float(np.exp(-0.85 * abs(s))))
        if abs(s) < contested_margin:
            dist_parts.append(f"{ax}=CONTESTED({pole}, p={conf_p:.2f})")
            contested_axes.append(ax)
        else:
            dist_parts.append(f"{ax}={pole}(p={conf_p:.2f})")

    surp_names = [ax for ax, _, _ in FAULT_AXES] + ["outcome"]
    surp_parts = [
        f"{surp_names[i]}:{float(surprise_vec[i]):+.2f}"
        for i in range(min(len(surp_names), len(surprise_vec)))
    ]

    local_obs_str = ", ".join(
        f"{ax}={axis_lookup[ax][0] if v > 0 else axis_lookup[ax][1]}"
        for ax, v in agent_obs.observed_axes.items()
    )
    compact_local = (
        f"Your local probe ({agent_obs.zone}, alert={agent_obs.alert_pole}): "
        f"{local_obs_str} | symptoms={','.join(agent_obs.observed_symptoms)} | {agent_obs.outcome_token}"
    )

    lines = [
        "Round 2 Final Diagnosis (Swarm-Prior State + Calibrated Confidence + Addressed Records).",
        compact_local,
        "Decoded 17-agent consensus: " + ", ".join(dist_parts),
        f"Collective surprise r_bar ({'IRREDUCIBLE SHIFT' if surprise_flag else 'nominal'}): "
        + ", ".join(surp_parts),
    ]
    if contested_axes:
        lines.append(
            f"NOTE: Only axes {contested_axes} are genuinely near-tied (CONTESTED). Trust high-confidence "
            "consensus axes (p>=0.88); use your local probe and addressed records to resolve CONTESTED axes."
        )
    if expanded_axis_note:
        lines.append(f"Cortex-certified orthogonal axis: {expanded_axis_note}")
    if addressed_records:
        lines.append("Top addressed external records (pulled by surprise/distinction vector):")
        for rid, sim, summary in addressed_records:
            lines.append(f"  - [{rid} sim={sim:.2f}] {summary}")
    lines.append(
        '\nOutput final 6-axis diagnosis as strict JSON with key "final_guess": '
        '{"layer","path","timing","scope","pattern","thermal"}.'
    )
    return "\n".join(lines)


def format_standard_tokens(
    obs: AgentObservation,
    ontology: DomainOntology,
    peer_anchor_poles: Optional[List[str]] = None,
    discovered_token: Optional[str] = None,
) -> Tuple[List[str], int]:
    """Build conditional sequence + prefix length.

    Shared prefix = [<bos>, alert_pole, (optional peer_anchor_poles...), "|"]
    Agent payload = [zone, pole_a, pole_b, "->", sym_1, sym_2, sev, conf,
                     (optional discovered_token), outcome_token, "<eos>"]
    """
    axis_lookup = {ax: (pos, neg) for ax, pos, neg in FAULT_AXES}
    poles: List[str] = []
    for ax, v in obs.observed_axes.items():
        pos, neg = axis_lookup[ax]
        poles.append(pos if v > 0 else neg)

    prefix = ["<bos>", obs.alert_pole]
    if peer_anchor_poles:
        prefix.extend(p for p in peer_anchor_poles[:2] if p in ontology.token_to_id)
    prefix.append("|")

    body = (
        [obs.zone]
        + poles[:2]
        + ["->"]
        + obs.observed_symptoms[:2]
        + [obs.severity, obs.confidence]
    )
    if discovered_token and discovered_token in ontology.token_to_id:
        body.append(discovered_token)
    body.extend([obs.outcome_token, "<eos>"])

    seq = [t for t in (prefix + body) if t in ontology.token_to_id]
    prefix_len = len([t for t in prefix if t in ontology.token_to_id])
    return seq, prefix_len


def _format_banned_msg(obs: AgentObservation, ontology: DomainOntology) -> List[str]:
    """Indirect-only message: ALL 12 direct fault-pole labels are strictly banned."""
    toks = (
        ["<bos>", obs.zone, "|", "suspect"]
        + obs.observed_symptoms[:2]
        + ["->", obs.severity, obs.confidence, obs.outcome_token, "<eos>"]
    )
    return [t for t in toks if t in ontology.token_to_id]


class SimAgentBackend:
    """Fast deterministic frozen-agent backend with SYMMETRIC Round-2 scoring (zero bias)."""

    name = "sim"

    def __init__(self, ontology: DomainOntology, seed: int = 42):
        self.ontology = ontology
        self.rng = np.random.default_rng(seed)
        self.api_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def run_episode_agents(
        self,
        observations: List[AgentObservation],
        episode_idx: int,
    ) -> List[AgentTurnResult]:
        axis_names = [ax for ax, _, _ in FAULT_AXES]
        axis_lookup = {ax: (pos, neg) for ax, pos, neg in FAULT_AXES}
        results: List[AgentTurnResult] = []

        for obs in observations:
            guess_vals: List[int] = []
            layer_val = +1 if obs.alert_pole == FAULT_AXES[0][1] else -1
            for ax in axis_names:
                if ax == "layer":
                    guess_vals.append(layer_val)
                elif ax in obs.observed_axes:
                    guess_vals.append(obs.observed_axes[ax])
                elif ax in ("timing", "scope", "pattern"):
                    guess_vals.append(layer_val if self.rng.random() < 0.65 else -layer_val)
                else:
                    guess_vals.append(int(self.rng.choice([-1, +1])))
            solo_guess = FaultState(tuple(guess_vals))  # type: ignore[arg-type]

            obs_desc = ", ".join(
                f"{ax}={axis_lookup[ax][0] if v > 0 else axis_lookup[ax][1]}"
                for ax, v in obs.observed_axes.items()
            )
            english_note = (
                f"Agent {obs.agent_id:02d} inspecting {obs.zone} observed local counters indicating "
                f"{obs_desc}, accompanied by {', '.join(obs.observed_symptoms)} at {obs.severity} "
                f"({obs.confidence}) with downstream result {obs.outcome_token}. Full cluster root cause "
                f"remains underdetermined locally; tentative solo hypothesis is {solo_guess.short_str()}, "
                f"requesting peer telemetry fusion across unprobed subsystems."
            )
            raw_b, gz_b = _byte_bits(english_note)
            std_seq, _ = format_standard_tokens(obs, self.ontology)

            results.append(
                AgentTurnResult(
                    agent_id=obs.agent_id,
                    english_note=english_note,
                    english_raw_bits=raw_b,
                    english_gzip_bits=gz_b,
                    distinction_tokens=std_seq,
                    banned_label_tokens=_format_banned_msg(obs, self.ontology),
                    single_guess=solo_guess,
                )
            )
        return results

    def run_round2_comparison(
        self,
        observations: List[AgentObservation],
        turns: List[AgentTurnResult],
        collective_axis_scores: np.ndarray,
        surprise_vec: np.ndarray,
        surprise_flag: bool,
        addressed_records: List[Tuple[str, float, str]],
        expanded_axis_note: Optional[str] = None,
        eval_count: int = 4,
    ) -> Round2EvalResult:
        """SYMMETRIC offline Round-2 evaluation (no artificial accuracy handicap)."""
        k = min(eval_count, len(observations))
        eng_prompts: List[str] = []
        sp_prompts: List[str] = []
        eng_guesses: List[FaultState] = []
        sp_guesses: List[FaultState] = []

        axis_names = [ax for ax, _, _ in FAULT_AXES]

        for i in range(k):
            obs = observations[i]
            peers = [(t.agent_id, t.english_note) for t in turns if t.agent_id != obs.agent_id]
            ep = build_english_board_prompt(obs, peers)
            sp = build_swarm_prior_prompt(
                obs,
                collective_axis_scores,
                surprise_vec,
                surprise_flag,
                addressed_records,
                expanded_axis_note=expanded_axis_note,
            )
            eng_prompts.append(ep)
            sp_prompts.append(sp)

            # Symmetric tie-breaking rule for BOTH conditions: trust high-confidence consensus;
            # on genuinely near-tied axes (|score| < 2.3) let the agent's local probe break the tie.
            vals: List[int] = []
            for ax_i, ax_name in enumerate(axis_names):
                s = float(collective_axis_scores[ax_i])
                if abs(s) < 2.3 and ax_name in obs.observed_axes:
                    s += 1.5 * float(obs.observed_axes[ax_name])
                vals.append(+1 if s >= 0 else -1)
            guess = FaultState(tuple(vals))  # type: ignore[arg-type]
            eng_guesses.append(guess)
            sp_guesses.append(guess)

        return Round2EvalResult(
            english_board_prompt_tokens=int(np.mean([_approx_tokens(p) for p in eng_prompts])),
            swarm_prior_prompt_tokens=int(np.mean([_approx_tokens(p) for p in sp_prompts])),
            english_board_guesses=eng_guesses,
            swarm_prior_guesses=sp_guesses,
            english_board_sample_prompt=eng_prompts[0],
            swarm_prior_sample_prompt=sp_prompts[0],
        )


def _load_dotenv_if_present() -> None:
    env_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env")
    if not os.path.exists(env_path):
        return
    with open(env_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v


class DeepSeekAgentBackend:
    """Real frozen homogeneous LLM swarm powered by DeepSeek API (OpenAI-compatible)."""

    name = "deepseek"

    def __init__(
        self,
        ontology: DomainOntology,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        max_concurrency: int = 8,
        temperature: float = 0.2,
    ):
        _load_dotenv_if_present()
        self.ontology = ontology
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not self.api_key:
            raise RuntimeError(
                "DEEPSEEK_API_KEY is not set. Export DEEPSEEK_API_KEY or put it in .env"
            )
        self.base_url = base_url or os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
        self.model = model or os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
        self.max_concurrency = max_concurrency
        self.temperature = temperature
        self.api_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

        from openai import AsyncOpenAI

        self._client_cls = AsyncOpenAI

        self._local_pole_vocab = [tok for _, p, n in FAULT_AXES[1:] for tok in (p, n)]
        self._symptom_vocab = list(ontology.symptom_profiles.keys())
        self._system_prompt = (
            "You are one of 17 frozen distributed-systems diagnostic agents debugging a 64-state "
            "GPU cluster fault. You receive a shared coarse alert (kernel|network) plus ONLY your "
            "own local probe telemetry (2 of the remaining 5 hidden axes). "
            "Return STRICT JSON with keys:\n"
            '  "english_note": concise 2-3 sentence diagnostic handoff for human/LLM peers,\n'
            '  "observed_poles": list of EXACTLY 2 tokens from '
            f"{self._local_pole_vocab} matching ONLY what your local telemetry directly shows,\n"
            '  "indirect_symptoms": list of EXACTLY 2 tokens from '
            f"{self._symptom_vocab} (DO NOT use any direct pole names here),\n"
            '  "solo_guess": dict with all 6 keys '
            '["layer","path","timing","scope","pattern","thermal"] choosing one valid pole each '
            "(layer: kernel|network, path: read|write, timing: sync|async, scope: local|global, "
            "pattern: deterministic|race, thermal: cold|hot).\n"
            "Output valid JSON only, no markdown fences.\n"
            "EXAMPLE JSON OUTPUT:\n"
            '{"english_note": "Agent 00 observed writeback pressure and sync lockstep on zone_0...", '
            '"observed_poles": ["write", "sync"], '
            '"indirect_symptoms": ["wb_flood", "clock_throttle"], '
            '"solo_guess": {"layer": "kernel", "path": "write", "timing": "sync", '
            '"scope": "local", "pattern": "deterministic", "thermal": "hot"}}'
        )

    def _parse_agent_json(self, raw_text: str, obs: AgentObservation) -> AgentTurnResult:
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.S)
        try:
            data = json.loads(cleaned)
        except Exception:
            data = {}

        english_note = str(data.get("english_note", "")).strip()
        if len(english_note) < 20:
            english_note = (
                f"Agent {obs.agent_id:02d} at {obs.zone} reports telemetry anomalies "
                f"({', '.join(obs.observed_symptoms)}) with {obs.severity} ({obs.outcome_token})."
            )
        raw_b, gz_b = _byte_bits(english_note)

        valid_direct = set(self._local_pole_vocab)
        poles = [t for t in data.get("observed_poles", []) if t in valid_direct][:2]
        if len(poles) < 2:
            fallback_seq, _ = format_standard_tokens(obs, self.ontology)
            poles = fallback_seq[4:6]

        valid_sym = set(self._symptom_vocab)
        syms = [t for t in data.get("indirect_symptoms", []) if t in valid_sym][:2]
        if len(syms) < 2:
            syms = list(obs.observed_symptoms[:2])

        distinction_tokens = (
            ["<bos>", obs.alert_pole, "|", obs.zone]
            + poles
            + ["->"]
            + syms
            + [obs.severity, obs.confidence, obs.outcome_token, "<eos>"]
        )
        banned_label_tokens = (
            ["<bos>", obs.zone, "|", "suspect"]
            + syms
            + ["->", obs.severity, obs.confidence, obs.outcome_token, "<eos>"]
        )

        guess_dict = data.get("solo_guess", {}) if isinstance(data.get("solo_guess"), dict) else {}
        vals: List[int] = []
        for ax, pos_tok, neg_tok in FAULT_AXES:
            v = str(guess_dict.get(ax, "")).strip().lower()
            if v == pos_tok:
                vals.append(+1)
            elif v == neg_tok:
                vals.append(-1)
            else:
                vals.append(obs.observed_axes.get(ax, +1))
        solo_guess = FaultState(tuple(vals))  # type: ignore[arg-type]

        return AgentTurnResult(
            agent_id=obs.agent_id,
            english_note=english_note,
            english_raw_bits=raw_b,
            english_gzip_bits=gz_b,
            distinction_tokens=distinction_tokens,
            banned_label_tokens=banned_label_tokens,
            single_guess=solo_guess,
        )

    async def _call_one(
        self,
        client,
        sem: asyncio.Semaphore,
        obs: AgentObservation,
        episode_idx: int,
    ) -> AgentTurnResult:
        user_msg = (
            f"Episode {episode_idx + 1}. Local telemetry from your probe:\n"
            f"{obs.telemetry_text}\n\n"
            "Analyze and return the strict JSON response."
        )
        async with sem:
            last_err: Optional[Exception] = None
            for attempt in range(3):
                try:
                    resp = await client.chat.completions.create(
                        model=self.model,
                        temperature=self.temperature,
                        max_tokens=360,
                        response_format={"type": "json_object"},
                        messages=[
                            {"role": "system", "content": self._system_prompt},
                            {"role": "user", "content": user_msg},
                        ],
                    )
                    self.api_calls += 1
                    if resp.usage is not None:
                        self.prompt_tokens += int(resp.usage.prompt_tokens or 0)
                        self.completion_tokens += int(resp.usage.completion_tokens or 0)
                    content = (resp.choices[0].message.content or "").strip()
                    if not content:
                        raise ValueError("Empty JSON response from DeepSeek API")
                    return self._parse_agent_json(content, obs)
                except Exception as exc:
                    last_err = exc
                    await asyncio.sleep(1.5 * (attempt + 1))
            raise RuntimeError(f"DeepSeek API failed for agent {obs.agent_id}: {last_err}")

    async def _run_episode_async(
        self, observations: List[AgentObservation], episode_idx: int
    ) -> List[AgentTurnResult]:
        sem = asyncio.Semaphore(self.max_concurrency)
        async with self._client_cls(api_key=self.api_key, base_url=self.base_url) as client:
            tasks = [self._call_one(client, sem, obs, episode_idx) for obs in observations]
            return await asyncio.gather(*tasks)

    def run_episode_agents(
        self, observations: List[AgentObservation], episode_idx: int
    ) -> List[AgentTurnResult]:
        return asyncio.run(self._run_episode_async(observations, episode_idx))

    def _parse_round2_guess(self, raw_text: str, fallback_scores: np.ndarray) -> FaultState:
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.S)
        try:
            data = json.loads(cleaned)
        except Exception:
            data = {}
        fg = data.get("final_guess", data) if isinstance(data, dict) else {}
        if not isinstance(fg, dict):
            fg = {}
        vals: List[int] = []
        for idx, (ax, pos_tok, neg_tok) in enumerate(FAULT_AXES):
            v = str(fg.get(ax, "")).strip().lower()
            if v == pos_tok:
                vals.append(+1)
            elif v == neg_tok:
                vals.append(-1)
            else:
                vals.append(+1 if float(fallback_scores[idx]) >= 0 else -1)
        return FaultState(tuple(vals))  # type: ignore[arg-type]

    async def _call_round2_one(
        self,
        client,
        sem: asyncio.Semaphore,
        prompt: str,
        fallback_scores: np.ndarray,
    ) -> Tuple[FaultState, int]:
        async with sem:
            last_err: Optional[Exception] = None
            for attempt in range(3):
                try:
                    resp = await client.chat.completions.create(
                        model=self.model,
                        temperature=0.0,
                        max_tokens=140,
                        response_format={"type": "json_object"},
                        messages=[
                            {"role": "system", "content": _ROUND2_SYSTEM_PROMPT},
                            {"role": "user", "content": prompt},
                        ],
                    )
                    self.api_calls += 1
                    p_toks = 0
                    if resp.usage is not None:
                        p_toks = int(resp.usage.prompt_tokens or 0)
                        self.prompt_tokens += p_toks
                        self.completion_tokens += int(resp.usage.completion_tokens or 0)
                    content = (resp.choices[0].message.content or "").strip()
                    if not content:
                        raise ValueError("Empty Round-2 JSON response from DeepSeek API")
                    return self._parse_round2_guess(content, fallback_scores), p_toks
                except Exception as exc:
                    last_err = exc
                    await asyncio.sleep(1.5 * (attempt + 1))
            raise RuntimeError(f"DeepSeek Round-2 API failed: {last_err}")

    async def _run_round2_async(
        self,
        eng_prompts: List[str],
        sp_prompts: List[str],
        fallback_scores: np.ndarray,
    ) -> Tuple[List[Tuple[FaultState, int]], List[Tuple[FaultState, int]]]:
        sem = asyncio.Semaphore(self.max_concurrency)
        async with self._client_cls(api_key=self.api_key, base_url=self.base_url) as client:
            eng_tasks = [self._call_round2_one(client, sem, p, fallback_scores) for p in eng_prompts]
            sp_tasks = [self._call_round2_one(client, sem, p, fallback_scores) for p in sp_prompts]
            eng_res = await asyncio.gather(*eng_tasks)
            sp_res = await asyncio.gather(*sp_tasks)
            return list(eng_res), list(sp_res)

    def run_round2_comparison(
        self,
        observations: List[AgentObservation],
        turns: List[AgentTurnResult],
        collective_axis_scores: np.ndarray,
        surprise_vec: np.ndarray,
        surprise_flag: bool,
        addressed_records: List[Tuple[str, float, str]],
        expanded_axis_note: Optional[str] = None,
        eval_count: int = 4,
    ) -> Round2EvalResult:
        k = min(eval_count, len(observations))
        eng_prompts: List[str] = []
        sp_prompts: List[str] = []
        for i in range(k):
            obs = observations[i]
            peers = [(t.agent_id, t.english_note) for t in turns if t.agent_id != obs.agent_id]
            eng_prompts.append(build_english_board_prompt(obs, peers))
            sp_prompts.append(
                build_swarm_prior_prompt(
                    obs,
                    collective_axis_scores,
                    surprise_vec,
                    surprise_flag,
                    addressed_records,
                    expanded_axis_note=expanded_axis_note,
                )
            )
        eng_out, sp_out = asyncio.run(
            self._run_round2_async(eng_prompts, sp_prompts, collective_axis_scores)
        )
        return Round2EvalResult(
            english_board_prompt_tokens=int(np.mean([pt for _, pt in eng_out])),
            swarm_prior_prompt_tokens=int(np.mean([pt for _, pt in sp_out])),
            english_board_guesses=[g for g, _ in eng_out],
            swarm_prior_guesses=[g for g, _ in sp_out],
            english_board_sample_prompt=eng_prompts[0],
            swarm_prior_sample_prompt=sp_prompts[0],
        )

    def estimated_cost_usd(self) -> float:
        return (self.prompt_tokens * 0.27 + self.completion_tokens * 1.10) / 1_000_000.0
