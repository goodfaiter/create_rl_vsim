"""Observation source for reward-object pose and velocity in the robot frame."""

from __future__ import annotations

from typing import Any

import torch
from vlearn.torch_utils.torch_jit_utils import quat_rotate

from create_rl_vsim.modules.create_kinematic_sensor_module import (
    find_kinematic_sensor,
)
from create_rl.modules.observations.observation_base_module import (
    ObservationBaseModule,
)
from create_rl_vsim.modules.observations.observation_jit_helpers import (
    _quaternion_to_6d_jit,
)
from create_rl.modules.observations.observation_manager_module import (
    register_observation,
)

# Signal name -> size, in output order.
_SIGNALS = {"pos": 3, "rot": 6, "z_axis": 3, "lin_vel": 3, "ang_vel": 3}


def _z_axis(quat: torch.Tensor) -> torch.Tensor:
    """The z axis (unit vector) of the frames rotated by ``quat`` (x, y, z, w), ``(N, 3)``."""
    z = torch.tensor([0.0, 0.0, 1.0], device=quat.device, dtype=quat.dtype).expand(quat.shape[0], 3)
    return quat_rotate(quat, z)


@register_observation("object_state")
class ObjectStateObservation(ObservationBaseModule):
    """Object pose and velocity expressed in the robot base frame (``frame: robot``, default) or in the world
    (environment) frame (``frame: world``).

    ``signals`` (optional, default all) selects and orders the parts: ``pos`` (m), ``rot`` (6D rotation),
    ``z_axis`` (the object's z axis, unit vector: its tilt without the turn about it), ``lin_vel`` (m/s),
    ``ang_vel`` (rad/s).

    ``object_source: camera`` (frame world only): the object as the robot's camera measures it, from the
    ``object_camera`` module (its noise, 15 Hz hold and dropped frames), the same measurement goal_state's
    ``object_source: camera`` and ``tracking`` use, as on the robot. Default ``true``: the simulator's state.

    Config::

        object_state:
          signals: [rot, lin_vel, ang_vel]
          frame: robot  # or world
          object_source: true  # or camera (frame: world): the object_camera module's measurement
    """

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        self.signals = list(self.config.get("signals", list(_SIGNALS)))
        unknown = [s for s in self.signals if s not in _SIGNALS]
        if unknown or not self.signals:
            raise RuntimeError(f"object_state observation: 'signals' must be a non-empty subset of {list(_SIGNALS)}, got {self.signals}.")
        self.frame = str(self.config.get("frame", "robot"))
        if self.frame not in ("robot", "world"):
            raise RuntimeError(f"object_state observation: 'frame' must be robot or world, got {self.frame!r}.")
        if "noise" in self.config:
            raise RuntimeError("object_state 'noise' moved to the object_camera module (top-level 'object_camera:' with "
                               "the same keys, listed in post_physics_step_modules before observation); set "
                               "object_state 'object_source: camera' to observe its measurement.")
        source = self.config.get("object_source", "true")
        self.object_source = "true" if source is True else str(source)  # YAML true is a bool
        if self.object_source not in ("true", "camera"):
            raise RuntimeError(f"object_state observation: 'object_source' must be true or camera, got {self.object_source!r}.")
        if self.object_source == "camera" and self.frame != "world":
            raise RuntimeError("object_state 'object_source: camera' needs frame: world (the camera node's palm frame).")

    def get_obs_dim(self, env: Any) -> int:
        return sum(_SIGNALS[s] for s in self.signals)

    def export_info(self, container: Any) -> dict[str, Any]:
        """The layout for the robot's controller (rl_controller.py builds the block from the camera's cube state)."""
        return {"object_state": {"signals": list(self.signals), "frame": self.frame}}

    def compute_observation(self, env: Any, out: torch.Tensor) -> None:
        container = env.module_manager.container
        sensor = find_kinematic_sensor(container, container.reward_object.name)
        if sensor is None:
            raise RuntimeError(
                "object_state observation: no kinematic sensor for the reward object. "
                "Ensure create_kinematic_sensor is listed."
            )
        if self.object_source == "camera":
            camera = container.get("camera_object")
            if camera is None:
                raise RuntimeError("object_state 'object_source: camera' needs the object_camera module (listed in "
                                   "post_physics_step_modules before observation).")
            parts = {
                "pos": lambda: camera["pos"],
                "rot": lambda: _quaternion_to_6d_jit(camera["quat"]),
                "z_axis": lambda: _z_axis(camera["quat"]),
                "lin_vel": lambda: camera["lin_vel"],
                "ang_vel": lambda: camera["ang_vel"],
            }
            out[:] = torch.cat([parts[s]() for s in self.signals], dim=-1)
            return
        if self.frame == "world":
            parts = {
                "pos": lambda: sensor.pos_in_world,
                "rot": lambda: _quaternion_to_6d_jit(sensor.quat_sensor_to_world),
                "z_axis": lambda: _z_axis(sensor.quat_sensor_to_world),
                "lin_vel": lambda: sensor.linear_velocity_world,
                "ang_vel": lambda: sensor.angular_velocity_world,
            }
            out[:] = torch.cat([parts[s]() for s in self.signals], dim=-1)
            return
        parts = {
            "pos": lambda: sensor.pos_in_robot,
            "rot": lambda: _quaternion_to_6d_jit(sensor.quat_sensor_to_robot),
            "z_axis": lambda: _z_axis(sensor.quat_sensor_to_robot),
            "lin_vel": lambda: sensor.linear_velocity_in_robot,
            "ang_vel": lambda: sensor.angular_velocity_in_robot,
        }
        out[:] = torch.cat([parts[s]() for s in self.signals], dim=-1)
