"""Successful termination when the object stays aligned with the goal orientation long enough."""

from __future__ import annotations

import math
from typing import Any

import torch

from optimal_morphology_rl.modules.base_module import seconds_to_steps
from optimal_morphology_rl.modules.create_kinematic_sensor_module import (
    find_kinematic_sensor,
)
from optimal_morphology_rl.modules.goal_pose_module import goal_in_env_frame
from optimal_morphology_rl.modules.module_container import ModuleContainer
from optimal_morphology_rl.envs.adapt_cube_motor.adapt_cube_motor import AXES, axis_angle, orientation_angle
from optimal_morphology_rl.modules.terminations.termination_base_module import (
    TerminationBaseModule,
    register_termination,
)


@register_termination("goal_aligned_termination")
class GoalAlignedTermination(TerminationBaseModule):
    """Terminates an episode (success) once the object has been within ``threshold_deg`` of the goal orientation for
    ``hold_sec`` without interruption, and adds ``reward_scale`` once on that step.

    The angle is the one of cube_motor_orientation_reward: with ``axis`` (x, y or z) only that body axis counts (rotations
    about it are free), else the full rotation angle.

    Config::

        goal_aligned_termination:
          threshold_deg: 5.0
          hold_sec: 1.0       # seconds (converted to control steps)
          axis: z             # optional
          reward_scale: 100.0 # added once on success

    Logs ``success_rate``: the share of the last games_to_track ended episodes that ended aligned
    (see TerminationBaseModule.rate_name).
    """

    rate_name = "success_rate"

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        self.threshold = math.radians(float(self.config.get("threshold_deg", 5.0)))
        self.axis = self.config.get("axis")
        if self.axis is not None and self.axis not in AXES:
            raise ValueError(f"goal_aligned_termination 'axis' must be one of {list(AXES)}, got {self.axis!r}.")
        self.reward_scale = float(self.config.get("reward_scale", 100.0))
        self.hold_steps = 1
        self.aligned_steps: torch.Tensor | None = None

    def post_finalize(self, container: ModuleContainer) -> None:
        self.hold_steps = max(
            1, seconds_to_steps(float(self.config.get("hold_sec", 1.0)), container.control_dt, "hold_sec", exact=False)
        )
        self.aligned_steps = torch.zeros(container.total_num_envs, dtype=torch.long, device=container.device)

    def reset(self, container: ModuleContainer) -> None:
        reset_buf = container.get("reset_buf")
        if self.aligned_steps is not None and reset_buf is not None:
            self.aligned_steps[reset_buf] = 0

    def compute(self, env: Any) -> None:
        container = env.module_manager.container
        sensor = find_kinematic_sensor(container, container.reward_object.name)
        if sensor is None:
            raise RuntimeError("goal_aligned_termination: no kinematic sensor for the reward object.")
        _, goal_quat = goal_in_env_frame(container)
        quat = sensor.quat_sensor_to_world
        angle = orientation_angle(quat, goal_quat) if self.axis is None else axis_angle(quat, goal_quat, self.axis)

        aligned = angle < self.threshold
        self.aligned_steps = torch.where(aligned, self.aligned_steps + 1, torch.zeros_like(self.aligned_steps))
        success = self.aligned_steps >= self.hold_steps
        env.term_buf[:] = torch.logical_or(env.term_buf, success)
        if self.reward_scale != 0.0:
            env.rew_buf[:] += self.reward_scale * success.float()
        self.triggered = success
