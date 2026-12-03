"""Successful termination when the object stays aligned with the goal orientation long enough."""

from __future__ import annotations

import math
from typing import Any

import torch

from create_rl.modules.base_module import seconds_to_steps
from create_rl_vsim.modules.create_kinematic_sensor_module import (
    find_kinematic_sensor,
)
from vlearn.torch_utils.torch_jit_utils import quat_conjugate, quat_mul

from create_rl_vsim.modules.goal_pose_module import adjacent_face_quaternions, goal_in_env_frame
from create_rl.modules.module_container import ModuleContainer
from create_rl_vsim.envs.adapt_cube_motor.adapt_cube_motor import AXES, axis_angle, orientation_angle
from create_rl.modules.terminations.termination_base_module import (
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
          on_success: terminate # or next_goal, pitch

    ``on_success: next_goal``: the episode goes on instead; the goal is turned +-90 deg about one of its own x / y
    axes (one roll onto an adjacent face, drawn uniformly) and the hold restarts, so one episode can chain several
    goals (each paying ``reward_scale``).

    ``on_success: pitch``: the episode goes on and the goal is turned +90 deg about the environment frame's y axis
    (pitch: the cube tips forward over the fingertips, x along the fingers): a goal z axis +z -> +x -> -z -> -x -> +z,
    the hold restarting each time. The direction is fixed: from a first goal -x the next goal is +z (back up).
    ``pitch_deg`` (default 90) sets the turn: -90 pitches the other way (the cube tips backward towards the wrist:
    +z -> -x -> -z -> +x -> +z, so start from goal -x).

    Logs ``success_rate``: the share of the last games_to_track ended episodes that ended aligned (terminate) or that
    reached at least one goal (next_goal / pitch; then also ``goals_per_episode``, their mean number of goals reached),
    see TerminationBaseModule.rate_name.
    """

    rate_name = "success_rate"

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        self.threshold = math.radians(float(self.config.get("threshold_deg", 5.0)))
        self.axis = self.config.get("axis")
        if self.axis is not None and self.axis not in AXES:
            raise ValueError(f"goal_aligned_termination 'axis' must be one of {list(AXES)}, got {self.axis!r}.")
        self.reward_scale = float(self.config.get("reward_scale", 100.0))
        self.on_success = self.config.get("on_success", "terminate")
        if self.on_success not in ("terminate", "next_goal", "pitch"):
            raise ValueError("goal_aligned_termination 'on_success' must be terminate, next_goal or pitch, got "
                             f"{self.on_success!r}.")
        self.pitch = math.radians(float(self.config.get("pitch_deg", 90.0)))
        self.hold_steps = 1
        self.aligned_steps: torch.Tensor | None = None
        self.goals_reached: torch.Tensor | None = None  # next_goal / pitch: goals reached in the current episode
        self._goal_counts: torch.Tensor | None = None  # next_goal / pitch: goals_reached of the last ended episodes

    def post_finalize(self, container: ModuleContainer) -> None:
        self.hold_steps = max(
            1, seconds_to_steps(float(self.config.get("hold_sec", 1.0)), container.control_dt, "hold_sec", exact=False)
        )
        self.aligned_steps = torch.zeros(container.total_num_envs, dtype=torch.long, device=container.device)
        self.goals_reached = torch.zeros(container.total_num_envs, dtype=torch.long, device=container.device)

    def reset(self, container: ModuleContainer) -> None:
        reset_buf = container.get("reset_buf")
        if self.aligned_steps is not None and reset_buf is not None:
            self.aligned_steps[reset_buf] = 0
            self.goals_reached[reset_buf] = 0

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
        if self.reward_scale != 0.0:
            env.rew_buf[:] += self.reward_scale * success.float()
        if self.on_success == "terminate":
            env.term_buf[:] = torch.logical_or(env.term_buf, success)
            self.triggered = success
            return
        if success.any():
            goal = container.goal_orientation_in_goal_frame
            if self.on_success == "pitch":
                # pitch_deg (+90) about the env frame's y: q_env' = r q_env, in the goal frame q' = conj(f) r f q.
                s, c = math.sin(self.pitch / 2), math.cos(self.pitch / 2)
                r = torch.tensor([0.0, s, 0.0, c], device=goal.device).expand(int(success.sum()), 4)
                f = container.goal_frame_quat[success]
                goal[success] = quat_mul(quat_conjugate(f), quat_mul(r, quat_mul(f, goal[success])))
            else:
                # Next goal: one roll from the reached one, about the goal's own axes (works in any goal frame).
                table = adjacent_face_quaternions().to(goal.device)
                turn = table[torch.randint(len(table), (int(success.sum().item()),), device=goal.device)]
                goal[success] = quat_mul(goal[success], turn)
            self.aligned_steps[success] = 0
            self.goals_reached[success] += 1
        self.triggered = self.goals_reached > 0

    def log_end_rate(self, env: Any, episode_end: torch.Tensor, num_episodes: int = 100) -> None:
        super().log_end_rate(env, episode_end, num_episodes)
        if self.on_success == "terminate" or self.goals_reached is None:
            return
        counts = self.goals_reached[episode_end].float()
        if self._goal_counts is None:
            self._goal_counts = torch.empty(0, device=counts.device)
        self._goal_counts = torch.cat([self._goal_counts, counts])[-num_episodes:]
        if self._goal_counts.numel() > 0:
            env.info["rewards"]["goals_per_episode"] = self._goal_counts.mean().item()
