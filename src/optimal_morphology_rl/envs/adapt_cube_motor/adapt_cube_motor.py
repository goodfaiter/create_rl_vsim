"""adapt_cube_motor's own orientation reward: the plain (unnormalized) alignment of the cube with the goal."""

from __future__ import annotations

import math

from typing import Any

import torch

from optimal_morphology_rl.modules.create_kinematic_sensor_module import (
    find_kinematic_sensor,
)
from optimal_morphology_rl.modules.goal_pose_module import goal_in_env_frame
from optimal_morphology_rl.modules.rewards.goal_orientation_reward import _goal_orientation_reward_jit
from optimal_morphology_rl.modules.rewards.reward_base_module import RewardBaseModule
from optimal_morphology_rl.modules.rewards.reward_manager_module import register_reward
from vlearn.torch_utils.torch_jit_utils import quat_rotate

AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}


def axis_angle(object_quat: torch.Tensor, goal_quat: torch.Tensor, axis: str) -> torch.Tensor:
    """Angle (rad, in [0, pi]) between the object's and the goal's ``axis`` (in the world): rotations about it are free."""
    e = torch.tensor(AXES[axis], device=object_quat.device, dtype=object_quat.dtype).expand(object_quat.shape[0], 3)
    dot = torch.sum(quat_rotate(object_quat, e) * quat_rotate(goal_quat, e), dim=-1)
    return torch.acos(dot.clamp(-1.0, 1.0))


def orientation_angle(object_quat: torch.Tensor, goal_quat: torch.Tensor) -> torch.Tensor:
    """Angle (rad, in [0, pi]) of the rotation between the object and the goal orientation."""
    dot = torch.abs(torch.sum(object_quat * goal_quat, dim=-1)).clamp(max=1.0)
    return 2.0 * torch.acos(dot)


@register_reward("cube_motor_orientation_reward")
class CubeMotorOrientationReward(RewardBaseModule):
    """``scale * cos(angle)``, the angle between the cube's and the goal's ``axis`` in the world (rotations about it are
    free): 1 at the goal, 0 at 90 deg, -1 at 180 deg. Without ``axis``: the dot product of the cube's and the goal's 6D
    rotation representations / 2 (in [-1, 1]).

    With ``axis`` and ``kernel: gaussian`` the reward is ``scale * exp(-(angle / sigma_deg)^2)`` instead of the cosine
    (1 at the goal, ~0 beyond 2 sigma): only being near the goal pays, not holding still between moving goals.

    Logs ``goal_orientation`` (the unscaled reward) and ``goal_orientation_error_deg``.

    Config::

        cube_motor_orientation_reward:
          scale: 1.0
          axis: z  # optional
          kernel: cos  # or gaussian (needs axis)
          sigma_deg: 30.0  # gaussian width
    """

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        self.scale = float(self.config.get("scale", 1.0))
        self.axis = self.config.get("axis")
        if self.axis is not None and self.axis not in AXES:
            raise ValueError(f"cube_motor_orientation_reward 'axis' must be one of {list(AXES)}, got {self.axis!r}.")
        self.kernel = self.config.get("kernel", "cos")
        if self.kernel not in ("cos", "gaussian"):
            raise ValueError(f"cube_motor_orientation_reward 'kernel' must be cos or gaussian, got {self.kernel!r}.")
        if self.kernel == "gaussian" and self.axis is None:
            raise ValueError("cube_motor_orientation_reward 'kernel: gaussian' needs an 'axis'.")
        self.sigma = math.radians(float(self.config.get("sigma_deg", 30.0)))

    def compute(self, env: Any) -> torch.Tensor:
        container = env.module_manager.container
        sensor = find_kinematic_sensor(container, container.reward_object.name)
        if sensor is None:
            raise RuntimeError("cube_motor_orientation_reward: no kinematic sensor for the reward object.")
        quat = sensor.quat_sensor_to_world
        _, goal_quat = goal_in_env_frame(container)

        if self.axis is None:
            reward, raw = _goal_orientation_reward_jit(quat, goal_quat, self.scale)
            angle = None
        else:
            angle = axis_angle(quat, goal_quat, self.axis)
            raw = torch.cos(angle) if self.kernel == "cos" else torch.exp(-((angle / self.sigma) ** 2))
            reward = self.scale * raw

        env.info["rewards"]["goal_orientation"] = raw.sum().item() / env.total_num_envs
        if angle is not None:
            env.info["rewards"]["goal_orientation_error_deg"] = torch.rad2deg(angle).sum().item() / env.total_num_envs
        return reward
