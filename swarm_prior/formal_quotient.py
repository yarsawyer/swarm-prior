"""Standalone Formal Quotient, Monoid Congruence Verifier & Exact Hitting-Set Solver.

Self-contained reimplementation inside `swarm-prior` (zero external path dependencies)
implementing the formal verification and relational probe selection mechanics inspired by
T2 Cortex 4.7 (partition refinement), T2 Cortex 5.1 (exact minimum separating probe
hitting-set solver), and T2 Kernel (digest-pinned monoid congruence refutation +
fail-closed deep-replay minimality certification):

  1. `MonoidWorld`:
     Finite deterministic transition system with SHA-256 canonical digest.
  2. `verify_monoid_congruence(world, camera)`:
     Independently checks whether a state partition (`camera`) is a valid right
     congruence preserving observable outputs. On failure, returns `status="refuted"`
     with an explicit concrete counterexample witness.
  3. `compile_minimal_quotient(outputs, edges)` & `certify_minimal_quotient(world)`:
     Computes the exact Myhill-Nerode behavioral quotient via iterative partition
     refinement and executes a fail-closed deep-replay audit re-verifying congruence,
     output preservation, and distinguishing-word minimality from scratch.
  4. `solve_minimum_hitting_set(masks, n_pairs)`:
     Exact finite hitting-set solver using dominance pruning, rarest-uncovered-pair
     branching, greedy disjoint-requirement packing lower bounds, and memoized
     branch-and-bound. Returns `None` cleanly if the pair set is not fully separable.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache, reduce
from typing import Any, Dict, List, Optional, Sequence, Tuple


def canonical_digest(obj: Any) -> str:
    """Deterministic SHA-256 digest of a canonical JSON-serializable object."""
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


class MonoidWorld:
    """Finite deterministic transition system on states 0..n-1 with SHA-256 digest."""

    kind = "finite_monoid"

    def __init__(
        self,
        name: str,
        n: int,
        transitions: Sequence[Sequence[int]],
        accept: Sequence[int],
        start: int = 0,
    ):
        self.name = str(name)
        self.n = int(n)
        self.transitions: List[Tuple[int, ...]] = [tuple(int(x) for x in t) for t in transitions]
        self.accept: Tuple[int, ...] = tuple(int(x) for x in accept)
        self.start = int(start)
        if len(self.accept) != self.n:
            raise ValueError("accept length mismatch")
        for t in self.transitions:
            if len(t) != self.n or any(not (0 <= x < self.n) for x in t):
                raise ValueError("invalid transition map")

    @property
    def digest(self) -> str:
        return canonical_digest(
            {
                "kind": self.kind,
                "n": self.n,
                "transitions": self.transitions,
                "accept": self.accept,
                "start": self.start,
            }
        )


@dataclass(frozen=True)
class CongruenceVerdict:
    world_digest: str
    status: str  # "certified" | "refuted"
    n_classes: int
    witness: Optional[Dict[str, Any]] = None


def _canon_classes(labels: Sequence[Any]) -> List[int]:
    mapping: Dict[Any, int] = {}
    return [mapping.setdefault(x, len(mapping)) for x in labels]


def refine_partition(
    outputs: Sequence[int], edges: Sequence[Sequence[int]]
) -> List[List[int]]:
    """Iterative Myhill-Nerode partition refinement (Cortex 4.7-style)."""
    part = _canon_classes(outputs)
    history = [part]
    while True:
        new_part = _canon_classes(
            [(c, *(part[j] for j in row)) for c, row in zip(part, edges)]
        )
        if new_part == part:
            return history
        history.append(new_part)
        part = new_part


def compile_minimal_quotient(
    outputs: Sequence[int], edges: Sequence[Sequence[int]]
) -> Tuple[List[int], List[Tuple[int, ...]], List[int], List[List[int]]]:
    """Compile minimal behavioral quotient table with explicit minimality check."""
    history = refine_partition(outputs, edges)
    part = history[-1]
    obs: List[int] = []
    table: List[Tuple[int, ...]] = []
    for i, c in enumerate(part):
        row = tuple(part[j] for j in edges[i])
        if c == len(obs):
            obs.append(int(outputs[i]))
            table.append(row)
        elif obs[c] != int(outputs[i]) or row != table[c]:
            raise AssertionError("Quotient congruence violation during compilation")
    # Minimality check: re-refining the compiled quotient must not merge any classes.
    if len(set(refine_partition(obs, table)[-1])) != len(obs):
        raise AssertionError("Compiled quotient is not minimal")
    return obs, table, part, history


def verify_monoid_congruence(
    world: MonoidWorld, camera: Sequence[int]
) -> CongruenceVerdict:
    """Independently verify whether `camera` is a valid output-preserving congruence."""
    if len(camera) != world.n:
        return CongruenceVerdict(
            world_digest=world.digest,
            status="refuted",
            n_classes=0,
            witness={"type": "length_mismatch", "expected": world.n, "got": len(camera)},
        )

    by_class: Dict[int, List[int]] = {}
    for s, c in enumerate(camera):
        by_class.setdefault(int(c), []).append(s)

    # 1. Output preservation check
    for c, states in by_class.items():
        s0 = states[0]
        y0 = world.accept[s0]
        for s in states[1:]:
            if world.accept[s] != y0:
                return CongruenceVerdict(
                    world_digest=world.digest,
                    status="refuted",
                    n_classes=len(by_class),
                    witness={
                        "type": "output_conflict",
                        "class": c,
                        "state_a": s0,
                        "state_b": s,
                        "output_a": y0,
                        "output_b": world.accept[s],
                    },
                )

    # 2. Transition congruence check
    for a_idx, trans in enumerate(world.transitions):
        for c, states in by_class.items():
            s0 = states[0]
            dst0 = camera[trans[s0]]
            for s in states[1:]:
                dst = camera[trans[s]]
                if dst != dst0:
                    return CongruenceVerdict(
                        world_digest=world.digest,
                        status="refuted",
                        n_classes=len(by_class),
                        witness={
                            "type": "transition_conflict",
                            "class": c,
                            "action": a_idx,
                            "state_a": s0,
                            "state_b": s,
                            "next_class_a": int(dst0),
                            "next_class_b": int(dst),
                        },
                    )

    return CongruenceVerdict(
        world_digest=world.digest,
        status="certified",
        n_classes=len(by_class),
        witness=None,
    )


def _independent_deep_replay_audit(
    world: MonoidWorld,
    camera: Sequence[int],
    quotient_obs: Sequence[int],
    quotient_table: Sequence[Tuple[int, ...]],
) -> bool:
    """Fail-closed independent replay checking congruence + pairwise distinguishing words."""
    verdict = verify_monoid_congruence(world, camera)
    if verdict.status != "certified":
        return False

    q_n = len(quotient_obs)
    if q_n != len(set(camera)):
        return False

    # Check direct projection matches quotient_obs and quotient_table for every state & action
    for s in range(world.n):
        c = camera[s]
        if not (0 <= c < q_n) or quotient_obs[c] != world.accept[s]:
            return False
        for a_idx, trans in enumerate(world.transitions):
            if quotient_table[c][a_idx] != camera[trans[s]]:
                return False

    # Independent minimality proof: mark all distinguishable pairs via reverse propagation
    dist = [[quotient_obs[i] != quotient_obs[j] for j in range(q_n)] for i in range(q_n)]
    changed = True
    while changed:
        changed = False
        for i in range(q_n):
            for j in range(i + 1, q_n):
                if dist[i][j]:
                    continue
                for a_idx in range(len(world.transitions)):
                    ni, nj = quotient_table[i][a_idx], quotient_table[j][a_idx]
                    if dist[ni][nj]:
                        dist[i][j] = True
                        dist[j][i] = True
                        changed = True
                        break

    for i in range(q_n):
        for j in range(i + 1, q_n):
            if not dist[i][j]:
                return False
    return True


def certify_minimal_quotient(world: MonoidWorld) -> Dict[str, Any]:
    """Compute minimal behavioral quotient and audit it via fail-closed deep replay."""
    edges = [
        tuple(world.transitions[a][s] for a in range(len(world.transitions)))
        for s in range(world.n)
    ]
    obs, table, part, history = compile_minimal_quotient(world.accept, edges)
    verdict = verify_monoid_congruence(world, part)
    deep_ok = _independent_deep_replay_audit(world, part, obs, table)
    return {
        "world_digest": world.digest,
        "quotient_states": len(obs),
        "refinement_levels": [len(set(lv)) for lv in history],
        "camera": part,
        "verdict_status": verdict.status if deep_ok else "refuted",
        "deep_replay_passed": bool(deep_ok),
    }


def solve_minimum_hitting_set(
    masks: Sequence[int], n_pairs: int
) -> Optional[Dict[str, Any]]:
    """Exact finite hitting-set solver (Cortex 5.1-style dominance + branch-and-bound).

    Args:
        masks: Bitmask per candidate probe; bit `k` is 1 iff the probe separates pair `k`.
        n_pairs: Total number of confounded pairs to separate (`allbits = (1 << n_pairs) - 1`).

    Returns:
        Dict with `optimal`, `greedy`, `nondominated`, `evaluated` — or `None` if no
        subset of `masks` separates all `n_pairs` pairs.
    """
    if n_pairs <= 0:
        return None
    allbits = (1 << n_pairs) - 1

    unique: Dict[int, int] = {}
    for j, m in enumerate(masks):
        m_masked = int(m) & allbits
        if m_masked:
            unique.setdefault(m_masked, j)

    if not unique:
        return None

    # Check global feasibility before greedy/exact search
    union_all = reduce(int.__or__, unique.keys(), 0)
    if union_all != allbits:
        return None

    # Dominance pruning: drop any mask strictly covered by a larger or equal mask
    sets: List[int] = []
    for m in sorted(unique.keys(), key=lambda x: -x.bit_count()):
        if not any((m & ~w) == 0 for w in sets):
            sets.append(m)

    by = [tuple(i for i, m in enumerate(sets) if (m >> k) & 1) for k in range(n_pairs)]
    if any(len(q) == 0 for q in by):
        return None
    rare = sorted(range(n_pairs), key=lambda k: len(by[k]))

    # Greedy upper bound
    rem = allbits
    greedy: List[int] = []
    while rem:
        x = max(sets, key=lambda m: (rem & m).bit_count())
        if (rem & x) == 0:
            return None
        rem &= ~x
        greedy.append(unique[x])

    can = [reduce(int.__or__, (sets[j] for j in q), 0) for q in by]

    @lru_cache(maxsize=None)
    def decision(left: int, k: int) -> Optional[Tuple[int, ...]]:
        if not left:
            return ()
        if not k:
            return None
        bit = next(i for i in rare if (left >> i) & 1)
        if k == 1:
            return next(
                ((unique[sets[j]],) for j in by[bit] if not (left & ~sets[j])),
                None,
            )
        max_cov = max((m & left).bit_count() for m in sets)
        if max_cov == 0 or left.bit_count() > k * max_cov:
            return None

        # Greedy independent-set packing lower bound
        u = left
        need = 0
        for i in rare:
            if (u >> i) & 1:
                need += 1
                if need > k:
                    return None
                u &= ~can[i]

        for j in sorted(by[bit], key=lambda idx: -(sets[idx] & left).bit_count()):
            path = decision(left & ~sets[j], k - 1)
            if path is not None:
                return (unique[sets[j]],) + path
        return None

    calls: List[int] = []
    for c in range(1, len(greedy) + 1):
        ans = decision(allbits, c)
        calls.append(decision.cache_info().misses)
        if ans is not None:
            return {
                "optimal": ans,
                "greedy": greedy,
                "nondominated": len(sets),
                "evaluated": calls,
            }
    return None
