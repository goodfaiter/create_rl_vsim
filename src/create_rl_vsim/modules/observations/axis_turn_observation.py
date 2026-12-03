"""Observation: the turn still needed to bring an object axis onto the goal axis, as 4 numbers (c x g, c . g)."""

from __future__ import annotations

from typing import Any

import torch
from vlearn.torch_utils.torch_jit_utils import quat_rotate

from create_rl.modules.observations.observation_base_module import ObservationBaseModule
from create_rl.modules.observations.observation_manager_module import register_observation
from create_rl_vsim.modules.create_kinematic_sensor_module import find_kinematic_sensor
from create_rl_vsim.modules.goal_pose_module import goal_in_env_frame

_AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}


@register_observation("axis_turn")
class AxisTurnObservation(ObservationBaseModule):
    """4 values, world (environment) frame = the camera node's palm frame on the robot: with c the reward object's
    ``axis`` (unit vector) and g the goal's same axis (the goal_pose goal),

        s = c x g  (3: sin(theta) times the shortest-turn axis),  d = c . g  (1: cos(theta)),  out = (s, d)

    theta the angle still to turn. Turning c about s / |s| by theta lands on g; |s|^2 + d^2 = 1; (0, 0, 0, 1) at the
    goal. Unlike goal_state's axis_diff (g - c) it is the same for (-c, -g) as for (c, g) (the same physical turn of a
    symmetric cube), and it is continuous everywhere, also near theta = 180 deg. Any tilt of the object axis shows in
    it; a twist about the axis itself does not. (docs/axis_turn_signal.pdf.)

    ``object_source: camera``: c from the object_camera module's measurement (its noise, 15 Hz hold and dropped frames,
    the one object_state / goal_state with object_source: camera and tracking see), as on the robot; default ``true``:
    the simulator's orientation. The goal is exact (on the robot: the goal topic).

    Config (under ``observation.modules``)::

        axis_turn:
          axis: z               # the object / goal axis (as goal_state / goal_aligned_termination 'axis')
          object_source: camera # or true
    """

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        self.axis = str(self.config.get("axis", "z"))
        if self.axis not in _AXES:
            raise RuntimeError(f"axis_turn observation: 'axis' must be one of {list(_AXES)}, got {self.axis!r}.")
        source = self.config.get("object_source", "true")
        self.object_source = "true" if source is True else str(source)  # YAML true is a bool
        if self.object_source not in ("true", "camera"):
            raise RuntimeError(f"axis_turn observation: 'object_source' must be true or camera, got {self.object_source!r}.")

    def get_obs_dim(self, env: Any) -> int:
        return 4

    def export_info(self, container: Any) -> dict[str, Any]:
        """For the robot's controller: c from the camera's cube orientation, g from the goal topic, world frame."""
        return {"axis_turn": {"axis": self.axis, "frame": "world", "signals": ["cross", "dot"]}}

    def compute_observation(self, env: Any, out: torch.Tensor) -> None:
        container = env.module_manager.container
        if self.object_source == "camera":
            object_quat = container.get("camera_object_quat")
            if object_quat is None:
                raise RuntimeError("axis_turn 'object_source: camera' needs the object_camera module (listed in "
                                   "post_physics_step_modules before observation).")
        else:
            sensor = find_kinematic_sensor(container, container.reward_object.name)
            if sensor is None:
                raise RuntimeError("axis_turn needs the reward object's kinematic sensor (create_kinematic_sensor).")
            object_quat = sensor.quat_sensor_to_world
        _, goal_quat = goal_in_env_frame(container)
        e = torch.tensor(_AXES[self.axis], device=goal_quat.device, dtype=goal_quat.dtype).expand(goal_quat.shape[0], 3)
        c = quat_rotate(object_quat, e)
        g = quat_rotate(goal_quat, e)
        out[:, :3] = torch.linalg.cross(c, g, dim=-1)
        out[:, 3] = (c * g).sum(dim=-1)
