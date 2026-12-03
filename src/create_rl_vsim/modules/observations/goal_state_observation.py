"""Observation source for the object goal pose in the robot frame."""

from __future__ import annotations

from typing import Any

import torch
from vlearn.torch_utils.torch_jit_utils import quat_conjugate, quat_mul, quat_rotate

from create_rl_vsim.modules.create_kinematic_sensor_module import find_kinematic_sensor

from create_rl_vsim.modules.goal_pose_module import goal_in_env_frame
from create_rl.modules.observations.observation_base_module import (
    ObservationBaseModule,
)
from create_rl_vsim.modules.observations.observation_jit_helpers import (
    _goal_state_obs_jit,
    _quaternion_to_6d_jit,
)
from create_rl.modules.observations.observation_manager_module import (
    register_observation,
)

_SIGNALS = {"pos": slice(0, 3), "rot": slice(3, 9), "rot_diff": slice(9, 15)}
_DIMS = {"pos": 3, "rot": 6, "rot_diff": 6, "axis": 3, "axis_diff": 3}
_AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}


@register_observation("goal_state")
class GoalStateObservation(ObservationBaseModule):
    """Goal position and orientation expressed in the robot base frame (``frame: robot``, default) or in the world
    (environment) frame (``frame: world``).

    ``signals`` (optional, default ``[pos, rot]``) selects and orders the parts: ``pos`` (m, 3), ``rot`` (6D rotation,
    6) and ``rot_diff`` (6D, 6): the rotation still to apply to the reward object to reach the goal orientation,
    ``q_goal * q_object^-1``, expressed in ``frame`` (identity, i.e. ``[1, 0, 0, 0, 1, 0]``, at the goal).

    For goals that only fix one body axis (cube_motor_orientation_reward ``axis``): ``axis`` (3) is the goal's ``axis``
    (x, y or z, default z) as a unit vector in ``frame``, and ``axis_diff`` (3) the goal's minus the reward object's
    axis (0 at the goal; independent of the turn about the axis)::

        goal_state:
          signals: [axis, axis_diff]  # or e.g. [pos, rot, rot_diff]
          axis: z
          frame: robot  # or world
          object_source: true  # or camera: the object orientation of rot_diff / axis_diff is the object_camera
                               # module's measurement (the one object_state 'object_source: camera' sees), as on the robot
    """

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        self.signals = list(self.config.get("signals", ["pos", "rot"]))
        unknown = [s for s in self.signals if s not in _DIMS]
        if unknown or not self.signals:
            raise RuntimeError(f"goal_state observation: 'signals' must be a non-empty subset of {list(_DIMS)}, got {self.signals}.")
        self.axis = str(self.config.get("axis", "z"))
        if self.axis not in _AXES:
            raise RuntimeError(f"goal_state observation: 'axis' must be one of {list(_AXES)}, got {self.axis!r}.")
        self.frame = str(self.config.get("frame", "robot"))
        if self.frame not in ("robot", "world"):
            raise RuntimeError(f"goal_state observation: 'frame' must be robot or world, got {self.frame!r}.")
        source = self.config.get("object_source", "true")
        self.object_source = "true" if source is True else str(source)  # YAML true is a bool
        if self.object_source not in ("true", "camera"):
            raise RuntimeError(f"goal_state observation: 'object_source' must be true or camera, got {self.object_source!r}.")

    def get_obs_dim(self, env: Any) -> int:
        return sum(_DIMS[s] for s in self.signals)

    def export_info(self, container: Any) -> dict[str, Any]:
        """The layout for the robot's controller (rl_controller.py: the goal from its goal topic, axis_diff with the
        camera's cube orientation)."""
        return {"goal_state": {"signals": list(self.signals), "axis": self.axis, "frame": self.frame}}

    def compute_observation(self, env: Any, out: torch.Tensor) -> None:
        container = env.module_manager.container
        # Relative to the robot, so it needs the goal in the environment frame.
        goal_pos, goal_quat = goal_in_env_frame(container)
        extra: dict[str, torch.Tensor] = {}
        sensor = None
        if any(s in self.signals for s in ("rot_diff", "axis_diff")):
            sensor = find_kinematic_sensor(container, container.reward_object.name)
            if sensor is None:
                raise RuntimeError("goal_state 'rot_diff' / 'axis_diff' need the reward object's kinematic sensor (create_kinematic_sensor).")
        object_quat = sensor.quat_sensor_to_world if sensor is not None else None
        if sensor is not None and self.object_source == "camera":
            object_quat = container.get("camera_object_quat")
            if object_quat is None:
                raise RuntimeError("goal_state 'object_source: camera' needs the object_camera module (listed in "
                                   "post_physics_step_modules before observation).")
        if any(s in self.signals for s in ("axis", "axis_diff")):
            e = torch.tensor(_AXES[self.axis], device=goal_quat.device, dtype=goal_quat.dtype).expand(goal_quat.shape[0], 3)
            goal_axis = quat_rotate(goal_quat, e)  # world frame
            vectors = {"axis": goal_axis}
            if "axis_diff" in self.signals:
                vectors["axis_diff"] = goal_axis - quat_rotate(object_quat, e)
            if self.frame == "robot":
                q_world_to_robot = quat_conjugate(container.robot_state["quat_robot_to_world"])
                vectors = {k: quat_rotate(q_world_to_robot, v) for k, v in vectors.items()}
            extra.update(vectors)
        if "rot_diff" in self.signals:
            diff = quat_mul(goal_quat, quat_conjugate(object_quat))  # world frame
            if self.frame == "robot":
                q_robot = container.robot_state["quat_robot_to_world"]
                diff = quat_mul(quat_conjugate(q_robot), quat_mul(diff, q_robot))
            extra["rot_diff"] = _quaternion_to_6d_jit(diff)
        if self.frame == "world":
            full = torch.cat([goal_pos, _quaternion_to_6d_jit(goal_quat)], dim=-1)
            out[:] = torch.cat([extra[s] if s in extra else full[:, _SIGNALS[s]] for s in self.signals], dim=-1)
            return
        robot_state = container.robot_state

        full = _goal_state_obs_jit(
            robot_state["quat_robot_to_world"],
            robot_state["robot_pos_in_world"],
            goal_pos,
            goal_quat,
        )
        out[:] = torch.cat([extra[s] if s in extra else full[:, _SIGNALS[s]] for s in self.signals], dim=-1)
