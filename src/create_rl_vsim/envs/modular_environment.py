"""The modular environment on the vlearn simulator (vsim)."""

from __future__ import annotations

from typing import Any

import vlearn as v

from create_rl.envs.modular_environment import ModularEnvironment
from create_rl.modules.module_manager import ModuleManager

import create_rl_vsim.modules  # noqa: F401  # registers the vsim modules (create_rigid_vsim_envs, robot, ...)


class VsimEnvironment(ModularEnvironment):
    """:class:`create_rl.envs.modular_environment.ModularEnvironment` on vlearn: the 'create_rigid_vsim_envs' module
    builds the gym (``container.physics_step`` = ``gym.step``); this adds the gym accessors, the kinematics order
    check and the renderer's control-rate stepping."""

    # ------------------------------------------------------------------
    # Gym access
    # ------------------------------------------------------------------
    @property
    def gym(self) -> v.Gym:
        return self.module_manager.container.gym

    @property
    def env_group(self):
        return self.module_manager.container.env_group

    @property
    def env_sets(self):
        return self.module_manager.container.env_sets

    @property
    def env_def(self):
        return self.module_manager.container.env_def

    @property
    def env_def_handle(self):
        return self.module_manager.container.env_def_handle

    @property
    def gym_render(self):
        return self.module_manager.container.get("gym_render", None)

    # ------------------------------------------------------------------
    # Simulator hooks
    # ------------------------------------------------------------------
    def _simulate(self) -> None:
        super()._simulate()
        # Block the renderer from advancing once the frame-skip block is done; this mirrors EnvironmentGpu.step and
        # keeps rendering on the control timestep rather than the physics timestep.
        if self.rendering and self.gym_render is not None:
            self.gym_render.set_step(False)

    def _check_config(self, config: dict[str, Any]) -> None:
        super()._check_config(config)
        self._check_kinematics_order(config)

    @staticmethod
    def _check_kinematics_order(config: dict[str, Any]) -> None:
        """Kinematic sensors read stale states without forward kinematics after the physics: 'update_kinematics' must
        run before 'update_kinematic_sensor' (earlier in its phase, or in post_gym for a post_physics sensor)."""
        phases = (config.get("modules") or {})
        post_gym = [ModuleManager._extract_module_name(e) for e in phases.get("post_gym_step_modules") or []]
        post_physics = [ModuleManager._extract_module_name(e) for e in phases.get("post_physics_step_modules") or []]
        for phase, names, earlier in (("post_gym", post_gym, []), ("post_physics", post_physics, post_gym)):
            if "update_kinematic_sensor" not in names:
                continue
            before = earlier + names[: names.index("update_kinematic_sensor")]
            if "update_kinematics" not in before:
                raise ValueError(f"{phase}_step_modules: 'update_kinematic_sensor' reads stale sensor states without "
                                 "forward kinematics; list 'update_kinematics' before it (or in post_gym_step_modules).")
