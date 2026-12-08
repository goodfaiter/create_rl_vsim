"""Camera measurement of the reward object (a model of the robot's ArUco cube tracker), shared by the observations."""

from __future__ import annotations

from typing import Any

import torch
from vlearn.torch_utils.torch_jit_utils import quat_mul

from create_rl.modules.base_module import BaseModule
from create_rl.modules.module_container import ModuleContainer
from create_rl.modules.module_manager import register_module
from create_rl_vsim.modules.create_kinematic_sensor_module import find_kinematic_sensor


def _rotvec_to_quat(rotvec: torch.Tensor) -> torch.Tensor:
    """Quaternions (x, y, z, w) of rotation vectors (axis * angle, rad), ``(N, 3)`` -> ``(N, 4)``."""
    angle = rotvec.norm(dim=-1, keepdim=True)
    axis = rotvec / angle.clamp_min(1e-12)
    return torch.cat([axis * torch.sin(angle / 2), torch.cos(angle / 2)], dim=-1)


@register_module("object_camera")
class ObjectCameraModule(BaseModule):
    """The reward object as the robot's camera measures it, every control step, for the observations that read the
    camera instead of the simulator (object_state / goal_state ``object_source: camera``, ``tracking``); one
    measurement shared by all of them, as on the robot (the ArUco node's one frame gives /cube/object_state, from which
    the controller also builds axis_diff, and /cube/tracking).

    A frame is taken every ``update_period`` s (random phase per env; sample and hold between frames, so it lags up to
    one period; ``[min, max]``: a period per env, redrawn on its reset with the frame rate 1 / period uniform between
    1 / max and 1 / min), each frame lost with probability ``dropout`` (the last one holds; never the first frame after a reset).
    A frame is the true state (world frame = the camera node's palm frame) with a random rotation (Gaussian rotation
    vector, ``rot_std_deg`` per axis) applied to the orientation and Gaussian noise on the position (``pos_std``, m) and
    the velocities (``lin_vel_std``, m/s; ``ang_vel_std``, rad/s). All zero (the default): the true state every step.

    Fills ``container.camera_object`` ({"quat", "pos", "lin_vel", "ang_vel"}, world frame), ``container.camera_object_quat``
    (the same orientation) and ``container.camera_object_lost`` (bool per env: True from a dropped frame until the next
    taken one, as the robot's /cube/tracking False).

    List it in ``post_physics_step_modules`` after ``update_kinematic_sensor`` and ``reset_envs`` and before
    ``observation``. Config (top level)::

        object_camera:
          update_period: 0.067  # s (15 Hz camera); or [0.05, 0.2]: 5-20 Hz per env
          dropout: 0.1
          rot_std_deg: 2.0
          pos_std: 0.002
          lin_vel_std: 0.02
          ang_vel_std: 0.3
    """

    KEYS = ("update_period", "dropout", "rot_std_deg", "pos_std", "lin_vel_std", "ang_vel_std")

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        unknown = sorted(k for k in set(self.config) - set(self.KEYS) if not str(k).startswith("_"))  # _name: the manager's
        if unknown:
            raise RuntimeError(f"object_camera has unknown keys {unknown}; expected any of {list(self.KEYS)}.")
        period = self.config.get("update_period", 0.0)
        self.period_range = tuple(float(x) for x in period) if isinstance(period, (list, tuple)) else (float(period),) * 2
        self.noise = {k: float(self.config.get(k, 0.0)) for k in self.KEYS if k != "update_period"}
        lo, hi = self.period_range
        if not 0.0 <= lo <= hi or (lo == 0.0 < hi) or not 0.0 <= self.noise["dropout"] < 1.0:
            raise RuntimeError("object_camera: update_period >= 0 (a range: 0 < min <= max) and 0 <= dropout < 1 required.")
        self.dt = 0.0
        # Per env (allocated on the first frame): the held measurement, the frame period, the time to the next frame,
        # whether the last frame was lost.
        self.held: dict[str, torch.Tensor] | None = None
        self.period: torch.Tensor | None = None
        self.next_frame: torch.Tensor | None = None
        self.lost: torch.Tensor | None = None

    def post_finalize(self, container: ModuleContainer) -> None:
        self.dt = float(container.timestep) * float(container.frame_skip)

    def reset(self, container: ModuleContainer) -> None:
        """The resetting envs take a frame now (never lost; the env's reset observation reads it right after the module
        resets), the next one at a random phase within the period."""
        reset_buf = container.get("reset_buf")
        if reset_buf is None or not reset_buf.any():
            return
        self._frame(container, reset_buf, can_lose=False)
        k = int(reset_buf.sum())
        lo, hi = self.period_range
        if hi > lo:  # frame rate uniform between 1 / hi and 1 / lo
            rate = 1.0 / hi + torch.rand(k, device=reset_buf.device) * (1.0 / lo - 1.0 / hi)
            self.period[reset_buf] = 1.0 / rate
        self.next_frame[reset_buf] = torch.rand(k, device=reset_buf.device) * self.period[reset_buf]

    def step(self, container: ModuleContainer) -> None:
        if self.held is None:  # no reset yet: a first frame for every env
            self._frame(container, None, can_lose=False)
        due = self.next_frame <= 1e-9
        if due.any():
            self._frame(container, due, can_lose=True)
            self.next_frame = torch.where(due, self.next_frame + self.period, self.next_frame)
        self.next_frame -= self.dt

    def _frame(self, container: ModuleContainer, due: torch.Tensor | None, can_lose: bool) -> None:
        """A camera frame for the ``due`` envs (all when None): the true state with the noise, or (``can_lose``) lost
        with probability ``dropout`` (the held measurement stays); publishes the measurement to the container."""
        sensor = find_kinematic_sensor(container, container.reward_object.name)
        if sensor is None:
            raise RuntimeError("object_camera: no kinematic sensor for the reward object (create_kinematic_sensor).")
        n = self.noise
        true = {"quat": sensor.quat_sensor_to_world, "pos": sensor.pos_in_world,
                "lin_vel": sensor.linear_velocity_world, "ang_vel": sensor.angular_velocity_world}
        num_envs, device = true["quat"].shape[0], true["quat"].device
        if self.held is None:
            self.held = {k: v.clone() for k, v in true.items()}
            self.next_frame = torch.zeros(num_envs, device=device)
            self.period = torch.full((num_envs,), self.period_range[0], device=device)
            self.lost = torch.zeros(num_envs, dtype=torch.bool, device=device)
        if due is None:
            due = torch.ones(num_envs, dtype=torch.bool, device=device)
        lost = due & (torch.rand(num_envs, device=device) < n["dropout"]) if can_lose else torch.zeros_like(due)
        take = due & ~lost
        self.lost = torch.where(due, lost, self.lost)
        rotvec = torch.randn(num_envs, 3, device=device) * (n["rot_std_deg"] * torch.pi / 180.0)
        measured = {
            "quat": quat_mul(_rotvec_to_quat(rotvec), true["quat"]),
            "pos": true["pos"] + n["pos_std"] * torch.randn(num_envs, 3, device=device),
            "lin_vel": true["lin_vel"] + n["lin_vel_std"] * torch.randn(num_envs, 3, device=device),
            "ang_vel": true["ang_vel"] + n["ang_vel_std"] * torch.randn(num_envs, 3, device=device),
        }
        for key, value in measured.items():
            self.held[key] = torch.where(take.unsqueeze(-1), value, self.held[key])
        container.camera_object = self.held
        container.camera_object_quat = self.held["quat"]
        container.camera_object_lost = self.lost
