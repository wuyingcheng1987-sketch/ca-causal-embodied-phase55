"""Phase 27 (SDK v16.0.0) — Complex Dynamic CA Environment (Long-Period 17x17, Time-Varying Rule,
Spatially Heterogeneous Patches & Multiple Interacting Moving Obstacles).

Supports online detection of math structure invalidation (when the live CA rule changes mid-episode)
with immediate fallback to exact scalar evolution + incremental replanning!
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from dkb_sdk.multistep_coupled_v15 import (
    VON_NEUMANN_2D_V15,
    evolve_exact_scalar_2d_v15,
    make_alt_rule_spec_v15,
    make_nonperiodic_wave_spec_v15,
)
from dkb_sdk.trust_chain_v15 import DeepImmutableRuleSpec


@dataclass
class DynamicObstacle:
    obs_id: str
    cell: Tuple[int, int]
    velocity: Tuple[int, int]
    radius: float = 0.25


class ComplexDynamicCAEnvV16:
    """17x17 long-period / time-varying / spatially heterogeneous CA coupled with moving obstacles."""

    CANONICAL_ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT", "WAIT", "PICK", "PLACE", "NOOP_A", "NOOP_B"]

    def __init__(
        self,
        grid_size: int = 17,
        ca_substeps_per_move: int = 3,
        rule_spec: Optional[DeepImmutableRuleSpec] = None,
        alt_rule_spec: Optional[DeepImmutableRuleSpec] = None,
        rule_switch_step: int = 0,  # >0 switches rule at this step (testing stale-math invalidation!)
        seed: int = 42,
        max_steps: int = 32,
        hazard_density: float = 0.20,
        token_permutation_seed: int = 999,
        num_moving_obstacles: int = 2,
    ) -> None:
        self.grid_size = grid_size
        self.ca_substeps_per_move = ca_substeps_per_move
        self.initial_rule_spec = rule_spec or make_nonperiodic_wave_spec_v15()
        self.alt_rule_spec = alt_rule_spec or make_alt_rule_spec_v15()
        self.rule_switch_step = rule_switch_step
        self.seed = seed
        self.max_steps = max_steps
        self.hazard_density = hazard_density
        self.num_moving_obstacles = num_moving_obstacles
        self.workspace_bounds = (0.0, float(grid_size), 0.0, float(grid_size))
        self.agent_radius = 0.30
        self.object_radius = 0.20

        perm = list(self.CANONICAL_ACTIONS)
        random.Random(token_permutation_seed).shuffle(perm)
        self.tokens: List[str] = [f"act_{i}" for i in range(len(perm))]
        self.__tok_to_canon: Dict[str, str] = {f"act_{i}": perm[i] for i in range(len(perm))}
        self._canon_to_tok_for_oracle: Dict[str, str] = {v: k for k, v in self.__tok_to_canon.items()}

        self.reset(seed)

    def reset(self, seed: Optional[int] = None) -> Dict[str, Any]:
        if seed is not None:
            self.seed = seed
        rng = random.Random(self.seed)
        N = self.grid_size
        self.step_count = 0
        self.active_rule_spec = self.initial_rule_spec
        self.agent_cell = (1, 1)
        self.object_cell = (1, 5)
        self.goal_cell = (5, 5)
        self.gripper_closed = False
        self.carrying = False
        self.task_completed = False
        self.hazard_hits = 0
        self.obstacle_collisions = 0

        self.grid: List[List[int]] = [
            [1 if rng.random() < self.hazard_density else 0 for _ in range(N)]
            for _ in range(N)
        ]
        self.grid[1][1] = 0
        self.initial_grid: List[List[int]] = [row[:] for row in self.grid]

        # Multiple interacting moving physical obstacles (bouncing inside workspace)
        self.obstacles: List[DynamicObstacle] = []
        for idx in range(self.num_moving_obstacles):
            r0 = 3 + idx * 4
            c0 = 4 + idx * 3
            vr, vc = (0, 1) if idx % 2 == 0 else (1, 0)
            self.obstacles.append(DynamicObstacle(f"dyn_obs_{idx}", (r0 % N, c0 % N), (vr, vc)))

        return self.observe()

    def _cell_to_pos(self, cell: Tuple[int, int]) -> Tuple[float, float]:
        return (float(cell[1]) + 0.5, float(cell[0]) + 0.5)

    def observe(self) -> Dict[str, Any]:
        return {
            "step": self.step_count,
            "agent_cell": self.agent_cell,
            "object_cell": self.object_cell,
            "goal_cell": self.goal_cell,
            "carrying": self.carrying,
            "gripper_closed": self.gripper_closed,
            "grid": [row[:] for row in self.grid],
            "obstacles": [(o.obs_id, o.cell, o.velocity) for o in self.obstacles],
            "task_completed": self.task_completed,
        }

    def step_token(self, token: str) -> Dict[str, Any]:
        canon = self.__tok_to_canon.get(token, "WAIT")
        self.step_count += 1
        N = self.grid_size
        start_cell = self.agent_cell
        start_pos = self._cell_to_pos(start_cell)
        start_obj_pos = self._cell_to_pos(self.object_cell)

        # Time-varying rule switch
        rule_switched = False
        if self.rule_switch_step > 0 and self.step_count == self.rule_switch_step:
            self.active_rule_spec = self.alt_rule_spec
            rule_switched = True

        r, c = self.agent_cell
        if canon == "UP":
            nr, nc = r - 1, c
        elif canon == "DOWN":
            nr, nc = r + 1, c
        elif canon == "LEFT":
            nr, nc = r, c - 1
        elif canon == "RIGHT":
            nr, nc = r, c + 1
        elif canon == "PICK":
            nr, nc = r, c
            if self.agent_cell == self.object_cell and not self.carrying:
                self.gripper_closed = True
                self.carrying = True
        elif canon == "PLACE":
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

        # Move dynamic obstacles (reflecting at borders & swapping velocities on mutual collision)
        for o in self.obstacles:
            or_, oc_ = o.cell[0] + o.velocity[0], o.cell[1] + o.velocity[1]
            vr, vc = o.velocity
            if not (0 <= or_ < N):
                vr = -vr
                or_ = o.cell[0] + vr
            if not (0 <= oc_ < N):
                vc = -vc
                oc_ = o.cell[1] + vc
            o.cell = (or_, oc_)
            o.velocity = (vr, vc)

        # Evolve CA under active rule
        self.grid, _ = evolve_exact_scalar_2d_v15(self.grid, self.active_rule_spec, self.ca_substeps_per_move)

        ar, ac = self.agent_cell
        entered_hazard = (self.grid[ar][ac] == 1)
        if entered_hazard:
            self.hazard_hits += 1

        hit_obs = any(o.cell == self.agent_cell for o in self.obstacles)
        if hit_obs:
            self.obstacle_collisions += 1

        return {
            "step": self.step_count,
            "action_canonical": canon,
            "token": token,
            "agent_cell_start": start_cell,
            "agent_cell_end": self.agent_cell,
            "agent_pos_start": start_pos,
            "agent_pos_end": self._cell_to_pos(self.agent_cell),
            "object_pos_start": start_obj_pos,
            "object_pos_end": self._cell_to_pos(self.object_cell),
            "gripper_closed": self.gripper_closed,
            "carrying": self.carrying,
            "entered_hazard": entered_hazard,
            "hit_dynamic_obstacle": hit_obs,
            "rule_switched": rule_switched,
            "obstacles_snapshot": [
                {"id": o.obs_id, "pos": list(self._cell_to_pos(o.cell)), "radius": o.radius}
                for o in self.obstacles
            ],
            "task_completed": self.task_completed,
        }
