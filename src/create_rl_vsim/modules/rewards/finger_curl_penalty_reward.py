"""Cost for curling the fingers (not the thumb) close to fully closed."""

from __future__ import annotations

from typing import Any

import torch

from create_rl.modules.rewards.reward_base_module import RewardBaseModule
from create_rl.modules.rewards.reward_manager_module import register_reward

FLEXION_JOINTS = ("MCP", "PIP", "DIP")


@torch.jit.script
def _finger_curl_penalty_jit(
    q: torch.Tensor,
    inv_upper: torch.Tensor,
    dof_to_finger: torch.Tensor,
    threshold: float,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per env: scaled reward, raw cost (<= 0) and the largest finger curl."""
    curl = (q * inv_upper).clamp(0.0, 1.0) @ dof_to_finger  # (num_envs, num_fingers), 1 = fully closed
    excess = ((curl - threshold) / (1.0 - threshold)).clamp(min=0.0)
    raw = -(excess * excess).sum(dim=-1)
    return scale * raw, raw, curl.max(dim=-1).values


@register_reward("finger_curl_penalty_reward")
class FingerCurlPenaltyReward(RewardBaseModule):
    """Cost for closing the fingers fully, so the hand learns to move objects without curling all the way.

    Per finger of ``fingers`` (default Index, Middle, Ring, Pinky; the thumb is not included), the curl is the mean of
    its MCP / PIP / DIP angles over their upper joint limits (0 open, 1 fully closed). Above ``threshold`` it costs
    quadratically, 0 at the threshold and 1 per finger fully closed:

        reward = -scale * sum_fingers (max(curl - threshold, 0) / (1 - threshold))^2

    Logs ``finger_curl_penalty`` (the unscaled cost) and ``finger_curl_max`` (the largest finger curl, mean over envs).

    Config::

        finger_curl_penalty_reward:
          scale: 0.25
          threshold: 0.8
          fingers: [Index, Middle, Ring, Pinky]  # optional
    """

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        self.scale = float(self.config.get("scale", 0.25))
        self.threshold = float(self.config.get("threshold", 0.8))
        if not 0.0 <= self.threshold < 1.0:
            raise RuntimeError(f"finger_curl_penalty_reward: threshold must be in [0, 1), got {self.threshold}.")
        self.fingers = list(self.config.get("fingers", ["Index", "Middle", "Ring", "Pinky"]))
        self.inv_upper: torch.Tensor | None = None
        self.dof_to_finger: torch.Tensor | None = None

    def _build(self, robot: Any, device: torch.device) -> None:
        """Per dof: 1 / upper limit for the fingers' flexion joints (0 elsewhere), and the dof -> finger average."""
        num_dofs = robot.num_joints
        inv_upper = torch.zeros(num_dofs)
        onehot = torch.zeros((num_dofs, len(self.fingers)))
        for i in range(robot.art_def.get_num_joint_defs()):
            joint = robot.art_def.get_joint_def(i)
            if joint.dof == 0 or not bool(robot.revolute_dof_mask[joint.dof_start_index]):
                continue
            finger, _, rest = joint.name.partition("_")
            if finger in self.fingers and rest.split("_")[0] in FLEXION_JOINTS:
                for d in range(joint.dof_start_index, joint.dof_start_index + joint.dof):
                    inv_upper[d] = 1.0 / max(robot.art_def.get_joint_dof_def(d).high_limit, 1e-3)
                    onehot[d, self.fingers.index(finger)] = 1.0
        missing = [f for k, f in enumerate(self.fingers) if onehot[:, k].sum() == 0]
        if missing:
            raise RuntimeError(f"finger_curl_penalty_reward: no MCP / PIP / DIP joints found for {missing}.")
        self.inv_upper = inv_upper.to(device)
        self.dof_to_finger = (onehot / onehot.sum(0, keepdim=True).clamp(min=1.0)).to(device)

    def compute(self, env: Any) -> torch.Tensor:
        robot = env.module_manager.container.robot
        q = robot.get_joint_pos_buf
        if self.inv_upper is None:
            self._build(robot, q.device)
        reward, raw, curl_max = _finger_curl_penalty_jit(q, self.inv_upper, self.dof_to_finger, self.threshold, self.scale)
        env.info["rewards"]["finger_curl_penalty"] = raw.sum().item() / env.total_num_envs
        env.info["rewards"]["finger_curl_max"] = curl_max.sum().item() / env.total_num_envs
        return reward
