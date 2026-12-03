"""Cost for spool (slider) speeds above a threshold."""

from __future__ import annotations

from typing import Any

import torch

from create_rl.modules.rewards.reward_base_module import RewardBaseModule
from create_rl.modules.rewards.reward_manager_module import register_reward


@torch.jit.script
def _spool_velocity_penalty_jit(
    omega: torch.Tensor,
    threshold: float,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per env: scaled reward, raw cost (<= 0) and the largest spool speed (rad/s)."""
    speed = omega.abs()
    excess = (speed - threshold).clamp(min=0.0)
    raw = -(excess * excess).sum(dim=-1)
    return scale * raw, raw, speed.max(dim=-1).values


@register_reward("spool_velocity_penalty_reward")
class SpoolVelocityPenaltyReward(RewardBaseModule):
    """Cost for spinning the servo spools faster than ``threshold`` (rad/s), per spool quadratic in the excess:

        reward = -scale * sum_spools max(|omega_m| - threshold, 0)^2

    ``omega_m`` is the spool angular velocity of 'create_spool' (the tendon slider velocity / pulley radius, as
    spool_state observes it), at the end of the control step. The real servo tops out at ~7.6 rad/s. Logs
    ``spool_velocity_penalty`` (the unscaled cost) and ``spool_speed_max`` (the fastest spool, rad/s, mean over envs).

    Config::

        spool_velocity_penalty_reward:
          scale: 0.05
          threshold: 4.0 # rad/s
    """

    def compute(self, env: Any) -> torch.Tensor:
        spool = env.module_manager.container.get("spool")
        if spool is None:
            raise RuntimeError("spool_velocity_penalty_reward requires 'create_spool' (container.spool).")
        reward, raw, speed_max = _spool_velocity_penalty_jit(
            spool.omega_m, float(self.config.get("threshold", 4.0)), float(self.config.get("scale", 0.05))
        )
        env.info["rewards"]["spool_velocity_penalty"] = raw.sum().item() / env.total_num_envs
        env.info["rewards"]["spool_speed_max"] = speed_max.sum().item() / env.total_num_envs
        return reward
