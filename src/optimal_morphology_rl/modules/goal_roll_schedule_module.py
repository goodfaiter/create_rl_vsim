"""Rolls the goal orientation onto an adjacent face at a fixed interval."""

from __future__ import annotations

from typing import Any

import torch
from vlearn.torch_utils.torch_jit_utils import quat_mul

from optimal_morphology_rl.modules.base_module import BaseModule, seconds_to_steps
from optimal_morphology_rl.modules.goal_pose_module import adjacent_face_quaternions
from optimal_morphology_rl.modules.module_container import ModuleContainer
from optimal_morphology_rl.modules.module_manager import register_module


@register_module("goal_roll_schedule")
class GoalRollScheduleModule(BaseModule):
    """Every ``period_sec`` of an episode, turns each env's goal orientation +-90 deg about one of the goal's own x / y
    axes (drawn uniformly): one roll onto an adjacent face, so with ``z_axes`` goals the goal's z axis moves to one of
    the 4 perpendicular signed world axes. Independent of whether the goal was reached (no bonus, no termination).

    Runs after 'goal_pose' (which draws the episode's first goal on reset) in the post-physics modules::

        goal_roll_schedule:
          period_sec: 3.0 # seconds (converted to control steps)
    """

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        self.period_sec = float(self.config.get("period_sec", 3.0))
        self.period_steps = 1
        self.steps: torch.Tensor | None = None

    def post_finalize(self, container: ModuleContainer) -> None:
        self.period_steps = max(1, seconds_to_steps(self.period_sec, container.control_dt, "period_sec", exact=False))
        self.steps = torch.zeros(container.total_num_envs, dtype=torch.long, device=container.device)

    def reset(self, container: ModuleContainer) -> None:
        reset_buf = container.get("reset_buf")
        if self.steps is not None and reset_buf is not None:
            self.steps[reset_buf] = 0

    def step(self, container: ModuleContainer) -> None:
        if self.steps is None:
            return
        self.steps += 1
        roll = self.steps >= self.period_steps
        if not roll.any():
            return
        goal = container.goal_orientation_in_goal_frame
        table = adjacent_face_quaternions().to(goal.device)
        turn = table[torch.randint(len(table), (int(roll.sum().item()),), device=goal.device)]
        goal[roll] = quat_mul(goal[roll], turn)
        self.steps[roll] = 0
