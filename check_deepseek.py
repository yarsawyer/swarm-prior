"""Single-call sanity check for DEEPSEEK_API_KEY before running the full 17-agent swarm."""

from __future__ import annotations

import sys
import numpy as np

from swarm_prior.descriptors import build_default_ontology
from swarm_prior.world import sample_episode_fault, generate_swarm_observations
from swarm_prior.agents import DeepSeekAgentBackend


def main() -> None:
    ontology = build_default_ontology()
    backend = DeepSeekAgentBackend(ontology=ontology, max_concurrency=1)
    rng = np.random.default_rng(0)
    fault = sample_episode_fault(0, confound_start=6, phase3_start=8, rng=rng)
    obs = generate_swarm_observations(fault, ontology, n_agents=1, noise_prob=0.0, rng=rng)

    print(f"Testing DeepSeek API ({backend.model} @ {backend.base_url}) with 1 frozen agent...")
    turns = backend.run_episode_agents(obs, episode_idx=0)
    t = turns[0]
    print(f"OK! tokens={backend.prompt_tokens} in / {backend.completion_tokens} out (~${backend.estimated_cost_usd():.5f})")
    print(f"  English note ({t.english_raw_bits} raw bits / {t.english_gzip_bits} gzip bits):")
    print(f"    {t.english_note}")
    print(f"  Distinction tokens : {' '.join(t.distinction_tokens)}")
    print(f"  Banned-label tokens: {' '.join(t.banned_label_tokens)}")
    print(f"  Solo 64-way guess  : {t.single_guess.short_str()} (truth: {fault.short_str()})")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
