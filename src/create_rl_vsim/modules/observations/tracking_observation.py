"""Observation: whether the camera currently sees the cube (1) or not (0)."""

from __future__ import annotations

from typing import Any

import torch

from create_rl.modules.observations.observation_base_module import ObservationBaseModule
from create_rl.modules.observations.observation_manager_module import register_observation


@register_observation("tracking")
class TrackingObservation(ObservationBaseModule):
    """1 value: 1 while the camera sees the cube, 0 while it does not and the cube observations hold the last
    measurement: the object_camera module's dropped frames (``container.camera_object_lost``: from a dropped frame
    until the next taken one); without the object_camera module it is 1.
    The robot's controller feeds the ArUco node's /cube/tracking (True -> 1, False -> 0).

    Config (under ``observation.modules``)::

        tracking: {}
    """

    def get_obs_dim(self, env: Any) -> int:
        return 1

    def export_info(self, container: Any) -> dict[str, Any]:
        return {"tracking": {"seen": 1.0, "lost": 0.0, "topic": "/cube/tracking"}}

    def compute_observation(self, env: Any, out: torch.Tensor) -> None:
        lost = env.module_manager.container.get("camera_object_lost")
        out[:, 0] = 1.0 if lost is None else 1.0 - lost.float()
