"""Observation source for the servo torques of 'apply_m5_forces' (sim only: a privileged, critic-only observation)."""

from __future__ import annotations

from typing import Any

import torch

from create_rl.modules.observations.observation_base_module import (
    ObservationBaseModule,
)
from create_rl.modules.observations.observation_manager_module import (
    register_observation,
)

# The robot can compute tau_f_max (the friction model), tau_m (the servo law) and tau_inertia (J_eff / dt * spool speed);
# tau_f and tau_e need the tendon load, which only the sim knows.
SIGNALS = ("tau_f_max", "tau_f", "tau_m", "tau_e", "tau_inertia")


@register_observation("spool_torques")
class SpoolTorquesObservation(ObservationBaseModule):
    """Servo torques of the current step per spool, from ``apply_m5_forces.last_signals`` (Nm).

    ``signals`` selects them, in order (default ``[tau_f_max]``, the friction budget); the layout is
    ``[signal 1 (num_model_tendons), signal 2 (...), ...]``. The robot's hand controller computes tau_f_max (the
    friction model), tau_m (the servo law) and tau_inertia (J_eff / dt * omega) from its own state; tau_f and tau_e need
    the tendon load: for those, list the module under ``observation.privileged_modules`` (critic only).

    Config shape::

        spool_torques:
          signals: [tau_f_max]  # any of tau_f_max, tau_f, tau_m, tau_e, tau_inertia
          noise_std:            # optional: Gaussian noise (Nm) per signal, drawn anew every step
            tau_f_max: 0.005
    """

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        self.signals = list(self.config.get("signals", ["tau_f_max"]))
        unknown = [name for name in self.signals if name not in SIGNALS]
        if unknown or not self.signals:
            raise ValueError(f"spool_torques 'signals' must be a non-empty subset of {SIGNALS}, got {self.signals}.")
        self.noise_std = {k: float(v) for k, v in (self.config.get("noise_std") or {}).items()}
        bad = [k for k, v in self.noise_std.items() if k not in self.signals or v < 0.0]
        if bad:
            raise ValueError(f"spool_torques 'noise_std' keys must be observed signals with std >= 0, got {bad}.")

    def export_info(self, container: Any) -> dict[str, Any]:
        """``spool_torques``: the observed signals and the constants the robot's controller computes them with, per
        spool: the physics step, J_eff and the servo law's gain, K_t and i0 (nominal: a training env's spools are
        randomized, an env built in play mode is not)."""
        manager = container.env.module_manager
        spool, m5 = container.spool, manager.get("apply_m5_forces")
        num_spools = spool.j_eff.shape[-1]
        if "randomize_spool" in manager:  # the nominal J_eff
            randomize = manager.get("randomize_spool")
            j_eff = (randomize.nominal_armature + spool.slider_mass) * randomize.nominal_radius[0] ** 2
        else:
            j_eff = spool.j_eff[0]
        per_spool = lambda value: value.reshape(-1, num_spools)[0].cpu().tolist()  # noqa: E731  (the same in every env)
        return {"spool_torques": {
            "signals": list(self.signals),
            "physics_dt": float(m5.dt),
            "j_eff": j_eff.cpu().tolist(),  # kg m^2 per spool
            "motor_position_gain": per_spool(m5.motor_position_gain),  # A/rad
            "torque_constant": per_spool(m5.torque_constant),  # Nm/A
            "current_deadband": per_spool(m5.current_deadband),  # A
        }}

    def get_obs_dim(self, env: Any) -> int:
        spool = env.module_manager.container.get("spool")
        if spool is None:
            raise RuntimeError("spool_torques requires the 'create_spool' module (container.spool).")
        return len(self.signals) * len(spool.model_tendon_indices)

    def compute_observation(self, env: Any, out: torch.Tensor) -> None:
        last = getattr(env.module_manager.get("apply_m5_forces"), "last_signals", None)
        if last is None:  # before the first control step (the initial reset)
            out.zero_()
            return
        missing = [name for name in self.signals if name not in last]
        if missing:
            raise RuntimeError(f"spool_torques: apply_m5_forces has no {missing}.")
        parts = [last[name] for name in self.signals]
        if self.noise_std:
            parts = [x + self.noise_std[name] * torch.randn_like(x) if self.noise_std.get(name) else x
                     for name, x in zip(self.signals, parts)]
        out[:] = torch.cat(parts, dim=-1)
