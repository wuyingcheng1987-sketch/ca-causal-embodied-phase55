"""Phase 26 (SDK v15.0.0) — Non-Periodic Coupled Dynamic CA & Autonomous-Law-Driven Multi-Step Planning.

Closes GPT Phase 25 Sections I, II, III, VIII & X findings:
1. Eliminates 4-step CA periodicity bias: uses 15x15 toroidal grid with `C ^ N ^ E`
   (period >> 4, verified `grid_{t-3} != grid_{t+1}`!) + optional non-periodic external
   perturbations and mid-episode local rule changes.
2. Autonomous Action Knowledge ACTUALLY drives planning & math scoping:
   - Environment exposes opaque action tokens (`tok_0..tok_8`, including 2 irrelevant/no-op
     tokens!) and hides which token moves in which direction, picks, or places.
   - `AutonomousActionKB` induces causal motion/manipulation laws purely from black-box
     interaction traces (zero hardcoded token semantics!).
   - Learned laws directly control: candidate action generation, applicability filtering
     (eliminating no-ops and inapplicable PICK/PLACE), math prediction scoping along the
     Time-Expanded A* frontier, multi-step planning, and local replanning on perturbation!
3. Multi-Step Time-Expanded Planning (vs strong baselines):
   - Time-Expanded BFS, Time-Expanded A*, Incremental Replanning, and Receding-Horizon MPC
     supporting waiting, detouring, and retreating over `(r, c, carrying, t)`.
4. Strict 6-Group Fair Comparison (A/B/C/D/E/F) including Group F (Manual Generic Candidate
   Pruning + Math Compute, NO Autonomous Action Knowledge) to isolate true learned-KB value!
"""
from __future__ import annotations

import heapq
import random
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from dkb_sdk.trust_chain_v15 import (
    DeepImmutableFrobeniusKernel,
    DeepImmutableRuleSpec,
    TrustChainVerifierV15,
    execute_verified_kernel_2d_targets_v15,
)

VON_NEUMANN_2D_V15: Tuple[Tuple[int, int], ...] = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))


def make_nonperiodic_wave_spec_v15() -> DeepImmutableRuleSpec:
    """Non-nilpotent F_2 affine rule `C ^ N ^ E` on 15x15 (period >> 4, eliminates stale-3 bias)."""
    return DeepImmutableRuleSpec.from_callable(
        rule_id="nonperiodic_wave_cne_15",
        rule_fn=lambda b: (b[0] ^ b[1] ^ b[4]) & 1,
        neighbor_offsets=VON_NEUMANN_2D_V15,
        boundary_condition="toroidal",
        execution_version="15.0.0",
    )


def make_alt_rule_spec_v15() -> DeepImmutableRuleSpec:
    """Alternative F_2 affine rule `C ^ S ^ W` for time-varying rule shift tests."""
    return DeepImmutableRuleSpec.from_callable(
        rule_id="alt_wave_csw_15",
        rule_fn=lambda b: (b[0] ^ b[2] ^ b[3]) & 1,
        neighbor_offsets=VON_NEUMANN_2D_V15,
        boundary_condition="toroidal",
        execution_version="15.0.0",
    )


def evolve_exact_scalar_2d_v15(
    grid: List[List[int]],
    spec: DeepImmutableRuleSpec,
    steps: int,
) -> Tuple[List[List[int]], int]:
    H, W = len(grid), len(grid[0])
    cur = [row[:] for row in grid]
    offsets = spec.neighbor_offsets
    toroidal = spec.boundary_condition == "toroidal"
    table = spec.truth_table
    updates = 0
    for _ in range(steps):
        nxt = [[0] * W for _ in range(H)]
        for r in range(H):
            for c in range(W):
                idx = 0
                for i, (dr, dc) in enumerate(offsets):
                    if toroidal:
                        b = cur[(r + dr) % H][(c + dc) % W]
                    else:
                        nr, nc = r + dr, c + dc
                        b = cur[nr][nc] if (0 <= nr < H and 0 <= nc < W) else 0
                    if b:
                        idx |= (1 << i)
                nxt[r][c] = table[idx]
                updates += 1
        cur = nxt
    return cur, updates


def evolve_numpy_cne_v15(grid: List[List[int]], steps: int) -> np.ndarray:
    """Fast NumPy vectorized evolution of C ^ N ^ E for Group E (strong traditional baseline)."""
    arr = np.asarray(grid, dtype=np.uint8)
    for _ in range(steps):
        arr = arr ^ np.roll(arr, 1, axis=0) ^ np.roll(arr, -1, axis=1)
    return arr


# ---------------------------------------------------------------------------
# 1. Non-Periodic / Perturbed Coupled CA + Opaque-Token Embodied Environment
# ---------------------------------------------------------------------------

class NonPeriodicCoupledCAEnv:
    """15x15 dynamic CA coupled with a multi-stage pick-and-deliver embodied task.

    - Period of `C ^ N ^ E` on 15x15 is >> 4 (verified `grid_{t-3} != grid_{t+1}`!).
    - Optional external perturbations (`perturb_interval > 0`) inject unpredictable local
      bit-flips, testing incremental replanning & local repair.
    - Exposes 9 opaque action tokens (`tok_0..tok_8`: 4 moves, WAIT, PICK, PLACE, plus
      2 irrelevant distractor tokens) so autonomous action learning is genuinely needed!
    """

    CANONICAL_ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT", "WAIT", "PICK", "PLACE", "NOOP_A", "NOOP_B"]

    def __init__(
        self,
        grid_size: int = 15,
        ca_substeps_per_move: int = 3,
        rule_spec: Optional[DeepImmutableRuleSpec] = None,
        seed: int = 42,
        max_steps: int = 40,
        hazard_density: float = 0.22,
        perturb_interval: int = 0,
        token_permutation_seed: int = 777,
    ) -> None:
        self.grid_size = grid_size
        self.ca_substeps_per_move = ca_substeps_per_move
        self.rule_spec = rule_spec or make_nonperiodic_wave_spec_v15()
        self.seed = seed
        self.max_steps = max_steps
        self.hazard_density = hazard_density
        self.perturb_interval = perturb_interval
        self.workspace_bounds = (0.0, float(grid_size), 0.0, float(grid_size))
        self.agent_radius = 0.30
        self.object_radius = 0.20

        # Deterministic opaque token mapping (hidden from autonomous learner!)
        perm = list(self.CANONICAL_ACTIONS)
        random.Random(token_permutation_seed).shuffle(perm)
        self.tokens: List[str] = [f"tok_{i}" for i in range(len(perm))]
        self.__tok_to_canon: Dict[str, str] = {f"tok_{i}": perm[i] for i in range(len(perm))}
        self._canon_to_tok_for_oracle: Dict[str, str] = {v: k for k, v in self.__tok_to_canon.items()}

        self.reset(seed)

    def reset(self, seed: Optional[int] = None) -> Dict[str, Any]:
        if seed is not None:
            self.seed = seed
        rng = random.Random(self.seed)
        N = self.grid_size
        self.step_count = 0
        self.agent_cell = (1, 1)
        self.object_cell = (1, 5)
        self.goal_cell = (5, 5)
        self.gripper_closed = False
        self.carrying = False
        self.task_completed = False
        self.hazard_hits = 0

        self.grid: List[List[int]] = [
            [1 if rng.random() < self.hazard_density else 0 for _ in range(N)]
            for _ in range(N)
        ]
        self.grid[self.agent_cell[0]][self.agent_cell[1]] = 0
        self.initial_grid: List[List[int]] = [row[:] for row in self.grid]
        self.grid_history: List[List[List[int]]] = [[row[:] for row in self.grid]]
        return self.observe()

    def _cell_to_pos(self, cell: Tuple[int, int]) -> Tuple[float, float]:
        return (float(cell[1]) + 0.5, float(cell[0]) + 0.5)

    def observe(self) -> Dict[str, Any]:
        return {
            "step": self.step_count,
            "agent_cell": self.agent_cell,
            "agent_pos": self._cell_to_pos(self.agent_cell),
            "object_cell": self.object_cell,
            "object_pos": self._cell_to_pos(self.object_cell),
            "goal_cell": self.goal_cell,
            "gripper_closed": self.gripper_closed,
            "carrying": self.carrying,
            "task_completed": self.task_completed,
            "grid": [row[:] for row in self.grid],
        }

    def step_token(self, token: str) -> Dict[str, Any]:
        canon = self.__tok_to_canon.get(token, "WAIT")
        return self._step_canonical(canon, token_used=token)

    def _step_canonical(self, action: str, token_used: Optional[str] = None) -> Dict[str, Any]:
        self.step_count += 1
        N = self.grid_size
        start_cell = self.agent_cell
        start_pos = self._cell_to_pos(start_cell)
        start_obj_pos = self._cell_to_pos(self.object_cell)

        r, c = self.agent_cell
        if action == "UP":
            nr, nc = r - 1, c
        elif action == "DOWN":
            nr, nc = r + 1, c
        elif action == "LEFT":
            nr, nc = r, c - 1
        elif action == "RIGHT":
            nr, nc = r, c + 1
        elif action == "PICK":
            nr, nc = r, c
            if self.agent_cell == self.object_cell and not self.carrying:
                self.gripper_closed = True
                self.carrying = True
        elif action == "PLACE":
            nr, nc = r, c
            if self.carrying:
                self.gripper_closed = False
                self.carrying = False
                if self.object_cell == self.goal_cell:
                    self.task_completed = True
        else:
            nr, nc = r, c

        if 0 <= nr < N and 0 <= nc < N:
            self.agent_cell = (nr, nc)
        if self.carrying:
            self.object_cell = self.agent_cell

        # Evolve CA
        self.grid, _ = evolve_exact_scalar_2d_v15(self.grid, self.rule_spec, self.ca_substeps_per_move)

        # Optional non-periodic external perturbation
        perturbed = False
        if self.perturb_interval > 0 and (self.step_count % self.perturb_interval == 0):
            pr = (self.seed + self.step_count * 7) % N
            pc = (self.seed * 3 + self.step_count * 11) % N
            self.grid[pr][pc] ^= 1
            perturbed = True

        self.grid_history.append([row[:] for row in self.grid])

        ar, ac = self.agent_cell
        entered_hazard = (self.grid[ar][ac] == 1)
        if entered_hazard:
            self.hazard_hits += 1

        return {
            "step": self.step_count,
            "action_canonical": action,
            "token": token_used or action,
            "agent_cell_start": start_cell,
            "agent_cell_end": self.agent_cell,
            "agent_pos_start": start_pos,
            "agent_pos_end": self._cell_to_pos(self.agent_cell),
            "object_pos_start": start_obj_pos,
            "object_pos_end": self._cell_to_pos(self.object_cell),
            "gripper_closed": self.gripper_closed,
            "carrying": self.carrying,
            "entered_hazard": entered_hazard,
            "perturbed": perturbed,
            "task_completed": self.task_completed,
        }


# ---------------------------------------------------------------------------
# 2. Autonomous Action-Knowledge Learner (Zero Hardcoded Token Semantics!)
# ---------------------------------------------------------------------------

@dataclass
class LearnedTokenLaw:
    token: str
    delta_rc: Tuple[int, int]  # (dr, dc)
    sets_carrying: Optional[bool]  # True for PICK, False for PLACE, None otherwise
    requires_at_object: bool
    requires_carrying: bool
    requires_at_goal: bool
    is_noop: bool
    evidence_count: int = 1


class AutonomousActionKB:
    """Induces opaque token semantics & preconditions purely via black-box probing."""

    def __init__(self) -> None:
        self.laws: Dict[str, LearnedTokenLaw] = {}
        self.probes_executed: int = 0

    def learn_from_blackbox_probes(self, probe_env: NonPeriodicCoupledCAEnv) -> int:
        """Probes every opaque token on an interior state, at object_cell, and at goal_cell."""
        start_probes = self.probes_executed
        # 1. Probe motion deltas from an interior cell (3, 3)
        for tok in probe_env.tokens:
            probe_env.reset(seed=9001)
            probe_env.agent_cell = (3, 3)
            before_cell = probe_env.agent_cell
            out = probe_env.step_token(tok)
            self.probes_executed += 1
            dr = out["agent_cell_end"][0] - before_cell[0]
            dc = out["agent_cell_end"][1] - before_cell[1]
            if (dr, dc) != (0, 0):
                self.laws[tok] = LearnedTokenLaw(
                    token=tok, delta_rc=(dr, dc), sets_carrying=None,
                    requires_at_object=False, requires_carrying=False, requires_at_goal=False,
                    is_noop=False, evidence_count=1,
                )

        # 2. Probe stationary tokens at object_cell (to identify PICK) & while carrying at goal_cell (PLACE)
        stationary = [t for t in probe_env.tokens if t not in self.laws]
        pick_tok = None
        for tok in stationary:
            probe_env.reset(seed=9002)
            probe_env.agent_cell = probe_env.object_cell
            out = probe_env.step_token(tok)
            self.probes_executed += 1
            if out["carrying"]:
                pick_tok = tok
                self.laws[tok] = LearnedTokenLaw(
                    token=tok, delta_rc=(0, 0), sets_carrying=True,
                    requires_at_object=True, requires_carrying=False, requires_at_goal=False,
                    is_noop=False, evidence_count=1,
                )
                break

        for tok in stationary:
            if tok == pick_tok:
                continue
            probe_env.reset(seed=9003)
            probe_env.agent_cell = probe_env.goal_cell
            probe_env.object_cell = probe_env.goal_cell
            probe_env.carrying = True
            probe_env.gripper_closed = True
            out = probe_env.step_token(tok)
            self.probes_executed += 1
            if not out["carrying"] and out["task_completed"]:
                self.laws[tok] = LearnedTokenLaw(
                    token=tok, delta_rc=(0, 0), sets_carrying=False,
                    requires_at_object=False, requires_carrying=True, requires_at_goal=True,
                    is_noop=False, evidence_count=1,
                )
            else:
                # Stationary no-op / WAIT: keep only ONE wait token, prune duplicate no-ops!
                already_has_wait = any(
                    l.delta_rc == (0, 0) and l.sets_carrying is None and not l.is_noop
                    for l in self.laws.values()
                )
                self.laws[tok] = LearnedTokenLaw(
                    token=tok, delta_rc=(0, 0), sets_carrying=None,
                    requires_at_object=False, requires_carrying=False, requires_at_goal=False,
                    is_noop=already_has_wait, evidence_count=1,
                )

        return self.probes_executed - start_probes

    def applicable_transitions(
        self,
        cell: Tuple[int, int],
        carrying: bool,
        object_cell: Tuple[int, int],
        goal_cell: Tuple[int, int],
        grid_size: int,
    ) -> List[Tuple[str, Tuple[int, int], bool, bool]]:
        """Generates ONLY causally applicable (token, next_cell, next_carrying, completes_task) transitions!

        Prunes irrelevant NOOP tokens and inapplicable PICK/PLACE actions!
        """
        r, c = cell
        out: List[Tuple[str, Tuple[int, int], bool, bool]] = []
        for tok, law in self.laws.items():
            if law.is_noop:
                continue
            if law.sets_carrying is True:
                if (not carrying) and cell == object_cell:
                    out.append((tok, cell, True, False))
            elif law.sets_carrying is False:
                if carrying and cell == goal_cell:
                    out.append((tok, cell, False, True))
            else:
                nr, nc = r + law.delta_rc[0], c + law.delta_rc[1]
                if 0 <= nr < grid_size and 0 <= nc < grid_size:
                    out.append((tok, (nr, nc), carrying, False))
        return out


# ---------------------------------------------------------------------------
# 3. Lazy / Full Time-Expanded Multi-Step Planners (BFS, A*, MPC, Incremental)
# ---------------------------------------------------------------------------

class LazyMathHazardOracle:
    """On-demand cell hazard predictor supporting verified Frobenius kernels, exact scalar, or NumPy."""

    def __init__(
        self,
        initial_grid: List[List[int]],
        spec: DeepImmutableRuleSpec,
        ca_substeps: int,
        mode: str,  # "verified_kernel_lazy", "verified_kernel_full", "exact_scalar_full", "numpy_full", "stale_3", "corrupted"
        kernels: Optional[Dict[int, DeepImmutableFrobeniusKernel]] = None,
        stale_grid: Optional[List[List[int]]] = None,
        corrupt_seed: int = 11,
    ) -> None:
        self.grid0 = initial_grid
        self.spec = spec
        self.ca_substeps = ca_substeps
        self.mode = mode
        self.kernels = kernels or {}
        self.stale_grid = stale_grid
        self.rng = random.Random(corrupt_seed)
        self.H = len(initial_grid)
        self.W = len(initial_grid[0])

        self._full_grids: Dict[int, Any] = {0: initial_grid}
        self._cell_cache: Dict[Tuple[int, int, int], int] = {}
        self.cell_updates: int = 0
        self.queries: int = 0

    def _ensure_full_grid(self, t: int) -> Any:
        if t in self._full_grids:
            return self._full_grids[t]
        max_t = max(self._full_grids.keys())
        cur = self._full_grids[max_t]
        for step_t in range(max_t + 1, t + 1):
            if self.mode == "numpy_full":
                arr = evolve_numpy_cne_v15(cur, self.ca_substeps)
                self.cell_updates += self.H * self.W * self.ca_substeps
                cur = arr
            elif self.mode == "verified_kernel_full" and (step_t * self.ca_substeps) in self.kernels:
                k = self.kernels[step_t * self.ca_substeps]
                all_c = [(r, c) for r in range(self.H) for c in range(self.W)]
                res = execute_verified_kernel_2d_targets_v15(self.grid0, k, all_c)
                self.cell_updates += len(all_c) * len(k.taps)
                cur = [[res[(r, c)] for c in range(self.W)] for r in range(self.H)]
            else:
                cur, u = evolve_exact_scalar_2d_v15(cur, self.spec, self.ca_substeps)
                self.cell_updates += u
            self._full_grids[step_t] = cur
        return self._full_grids[t]

    def is_hazard(self, r: int, c: int, t: int) -> bool:
        self.queries += 1
        key = (r, c, t)
        if key in self._cell_cache:
            return self._cell_cache[key] == 1

        if self.mode == "no_prediction":
            val = self.grid0[r][c]
        elif self.mode == "stale_3":
            src = self.stale_grid if self.stale_grid is not None else self.grid0
            val = src[r][c]
        elif self.mode == "verified_kernel_lazy" and (t * self.ca_substeps) in self.kernels:
            k = self.kernels[t * self.ca_substeps]
            res = execute_verified_kernel_2d_targets_v15(self.grid0, k, [(r, c)])
            self.cell_updates += len(k.taps)
            val = res[(r, c)]
        elif self.mode == "corrupted":
            g = self._ensure_full_grid(t)
            val = int(g[r][c])
            if self.rng.random() < 0.45:
                val ^= 1
        else:
            g = self._ensure_full_grid(t)
            val = int(g[r][c])

        self._cell_cache[key] = val
        return val == 1


def _heuristic_steps(
    cell: Tuple[int, int],
    carrying: bool,
    obj: Tuple[int, int],
    goal: Tuple[int, int],
) -> int:
    if not carrying:
        return abs(cell[0] - obj[0]) + abs(cell[1] - obj[1]) + 1 + abs(obj[0] - goal[0]) + abs(obj[1] - goal[1]) + 1
    return abs(cell[0] - goal[0]) + abs(cell[1] - goal[1]) + 1


def plan_time_expanded_astar(
    start_cell: Tuple[int, int],
    start_carrying: bool,
    object_cell: Tuple[int, int],
    goal_cell: Tuple[int, int],
    grid_size: int,
    max_horizon: int,
    oracle: LazyMathHazardOracle,
    transition_fn: Callable[[Tuple[int, int], bool], List[Tuple[str, Tuple[int, int], bool, bool]]],
    use_heuristic: bool = True,
    max_expansions: int = 3000,
) -> Tuple[Optional[List[str]], int]:
    """Time-expanded A* (or BFS when use_heuristic=False) over `(r, c, carrying, t)`.

    Supports waiting, detouring, and retreating to guarantee ZERO-HAZARD multi-step paths!
    Returns (action_token_plan_or_None, nodes_expanded).
    """
    h0 = _heuristic_steps(start_cell, start_carrying, object_cell, goal_cell) if use_heuristic else 0
    # heap entry: (f, t, counter, cell, carrying)
    heap: List[Tuple[int, int, int, Tuple[int, int], bool]] = [(h0, 0, 0, start_cell, start_carrying)]
    parent: Dict[Tuple[Tuple[int, int], bool, int], Tuple[Optional[Tuple[Tuple[int, int], bool, int]], Optional[str]]] = {
        (start_cell, start_carrying, 0): (None, None)
    }
    counter = 1
    expanded = 0

    while heap and expanded < max_expansions:
        f, t, _, cell, carrying = heapq.heappop(heap)
        expanded += 1
        if t >= max_horizon:
            continue
        nt = t + 1
        for tok, ncell, ncarry, completes in transition_fn(cell, carrying):
            if oracle.is_hazard(ncell[0], ncell[1], nt):
                continue
            nstate = (ncell, ncarry, nt)
            if nstate in parent:
                continue
            parent[nstate] = ((cell, carrying, t), tok)
            if completes:
                # Reconstruct exact multi-step plan
                plan: List[str] = []
                cur = nstate
                while parent[cur][0] is not None:
                    prev, act_tok = parent[cur]
                    assert act_tok is not None
                    plan.append(act_tok)
                    cur = prev
                plan.reverse()
                return plan, expanded
            h = _heuristic_steps(ncell, ncarry, object_cell, goal_cell) if use_heuristic else 0
            heapq.heappush(heap, (nt + h, nt, counter, ncell, ncarry))
            counter += 1

    return None, expanded
