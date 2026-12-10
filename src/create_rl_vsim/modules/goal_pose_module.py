"""Goal-pose module that splits the envs evenly over discrete, sinusoidal, square and linear goal types."""

from __future__ import annotations

import itertools
import math
import xml.etree.ElementTree as ET
from typing import Any

import torch
import vlearn as v
from vlearn.torch_utils.torch_jit_utils import quat_mul, quat_rotate

from create_rl_vsim.helpers.numpy_vlearn import random_uniform_quaternion
from create_rl.modules.base_module import BaseModule
from create_rl.modules.module_container import ModuleContainer
from create_rl.modules.module_manager import register_module


def _rpy_to_quat(rpy: list[float]) -> list[float]:
    """URDF ``rpy`` (fixed-axis x, then y, then z) to an ``[x, y, z, w]`` quaternion."""
    cr, sr = math.cos(rpy[0] / 2), math.sin(rpy[0] / 2)
    cp, sp = math.cos(rpy[1] / 2), math.sin(rpy[1] / 2)
    cy, sy = math.cos(rpy[2] / 2), math.sin(rpy[2] / 2)
    return [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]


def goal_in_env_frame(container: ModuleContainer) -> tuple[torch.Tensor, torch.Tensor]:
    """Goal position ``(N, 3)`` and orientation ``(N, 4)`` in the environment frame.

    'goal_pose' keeps the goal in its goal frame (``container.goal_position_in_goal_frame`` /
    ``goal_orientation_in_goal_frame``) together with the frame (``container.goal_frame_quat`` /
    ``goal_frame_pos``); modules that compare it with simulator poses (rewards, terminations,
    visualization) convert it with this.
    """
    pos = container.get("goal_position_in_goal_frame")
    if pos is None:
        raise RuntimeError("The goal is missing: add the goal_pose module (it fills container.goal_position_in_goal_frame).")
    frame_quat = container.goal_frame_quat
    world_pos = quat_rotate(frame_quat, pos) + container.goal_frame_pos
    world_quat = quat_mul(frame_quat, container.goal_orientation_in_goal_frame)
    return world_pos, world_quat


def advance_sequence(container: ModuleContainer, envs: torch.Tensor) -> None:
    """The next goal of goal_pose's ``goal_order: sequence`` for the ``envs`` (bool mask): one entry further in the
    goal_orientation list, after the last back to the first."""
    table = container.get("goal_sequence_table")
    index = container.get("goal_sequence_index")
    if table is None or index is None:
        raise RuntimeError("advance_sequence needs goal_pose 'goal_order: sequence' with a goal_orientation list.")
    index[envs] = (index[envs] + 1) % len(table)
    container.goal_orientation_in_goal_frame[envs] = table[index[envs]]


def _frame_chain(vsim_path: str, frame: str, sim_links: list[str]) -> tuple[str, list[dict[str, list[float]]]]:
    """Resolve a robot-description link to its nearest simulated ancestor and the joint origins to it.

    vlearn merges links attached by fixed joints into their parent, so e.g. ``Pinky_Abd`` is not a
    simulated link. Walks the vsim joints from ``frame`` up to the first link vlearn simulates and
    returns that link and the joint origins (``xyz``/``rpy``, parent to child) from it to ``frame``.
    """
    root = ET.parse(vsim_path).getroot()
    links = {link.get("name") for link in root.iter("link")}
    if frame not in links:
        raise RuntimeError(f"goal_pose 'frame' {frame!r} is not a link of {vsim_path}.")
    parent_joint = {joint.find("child").get("link"): joint for joint in root.iter("joint")}
    chain: list[dict[str, list[float]]] = []
    link = frame
    while link not in sim_links:
        joint = parent_joint.get(link)
        if joint is None:
            raise RuntimeError(f"goal_pose 'frame' {frame!r} has no simulated ancestor among {sim_links}.")
        origin = joint.find("origin")
        xyz = [float(x) for x in origin.get("xyz", "0 0 0").split()] if origin is not None else [0.0, 0.0, 0.0]
        rpy = [float(x) for x in origin.get("rpy", "0 0 0").split()] if origin is not None else [0.0, 0.0, 0.0]
        chain.insert(0, {"xyz": xyz, "rpy": rpy})
        link = joint.find("parent").get("link")
    return link, chain


def right_angle_quaternions() -> torch.Tensor:
    """The 24 proper rotations of a cube (every axis onto a signed axis, det +1) as ``[x, y, z, w]``, ``(24, 4)``."""
    quats = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            m = torch.zeros(3, 3, dtype=torch.float64)
            for row, (col, sign) in enumerate(zip(perm, signs)):
                m[row, col] = sign
            if torch.linalg.det(m) < 0:
                continue
            quats.append(_matrix_to_quat(m))
    return torch.stack(quats).float()


def adjacent_face_quaternions() -> torch.Tensor:
    """The 4 quarter turns about the x and y axes (+-90 deg each) as ``[x, y, z, w]``, ``(4, 4)``: from the identity
    they roll the cube onto an adjacent face (the face that was on a side ends up on top)."""
    h = 0.5**0.5
    return torch.tensor([[h, 0.0, 0.0, h], [-h, 0.0, 0.0, h], [0.0, h, 0.0, h], [0.0, -h, 0.0, h]])


def z_axis_quaternions() -> torch.Tensor:
    """6 rotations that point the cube's z axis along each signed world axis, as ``[x, y, z, w]``, ``(6, 4)``: the
    identity (+z), 180 deg about x (-z), -+90 deg about x (+-y) and +-90 deg about y (+-x). Only the direction of the
    cube's z axis is meant to matter (pair with cube_motor_orientation_reward ``axis: z``)."""
    h = 0.5**0.5
    return torch.tensor(
        [[0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0], [-h, 0.0, 0.0, h], [h, 0.0, 0.0, h], [0.0, h, 0.0, h], [0.0, -h, 0.0, h]]
    )


def z_axis_no_flip_quaternions() -> torch.Tensor:
    """``z_axis_quaternions`` without the 180 deg flip (-z): the cube's z axis up (+z) or along one of the 4 signed
    horizontal world axes (+y, -y, +x, -x; one roll from z up), as ``[x, y, z, w]``, ``(5, 4)``."""
    table = z_axis_quaternions()
    return torch.cat([table[:1], table[2:]])


def _matrix_to_quat(m: torch.Tensor) -> torch.Tensor:
    """Rotation matrix to a unit ``[x, y, z, w]`` quaternion (w >= 0)."""
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = 2.0 * torch.sqrt(trace + 1.0)
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    else:
        i = int(torch.argmax(torch.diagonal(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * torch.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k])
        q = [0.0, 0.0, 0.0, (m[k, j] - m[j, k]) / s]
        q[i] = 0.25 * s
        q[j] = (m[j, i] + m[i, j]) / s
        q[k] = (m[k, i] + m[i, k]) / s
    q = torch.tensor([float(x) for x in q], dtype=torch.float64)
    q = q / q.norm()
    return -q if q[3] < 0 else q


def _signed_axis(name: str) -> torch.Tensor | None:
    """A signed world axis ('+x', '-x', 'y', ...: no sign = +) as a unit vector, or None if ``name`` is none."""
    name = name.strip().lower()
    sign = -1.0 if name.startswith("-") else 1.0
    letter = name.lstrip("+-")
    if letter not in ("x", "y", "z") or len(name) > 2:
        return None
    axis = torch.zeros(3)
    axis["xyz".index(letter)] = sign
    return axis


def _table_entry_for_axis(table: torch.Tensor, axis: torch.Tensor, table_name: str, body_axis: str = "z") -> torch.Tensor:
    """The first entry of a goal table (``[x, y, z, w]`` rows) that turns the object's ``body_axis`` onto ``axis``."""
    from vlearn.torch_utils.torch_jit_utils import quat_rotate

    body = torch.tensor(_BODY_AXES[body_axis], device=table.device).expand(table.shape[0], 3)
    rotated = quat_rotate(table, body)
    match = torch.nonzero((rotated @ axis.to(table.device)) > 0.999).flatten()
    if len(match) == 0:
        raise ValueError(f"goal_pose: the goal table {table_name!r} has no orientation with the {body_axis} axis along "
                         f"{axis.tolist()} (goal_order).")
    return table[match[0]]


_BODY_AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}


def _turn_onto(body: torch.Tensor, axis: torch.Tensor) -> list[float]:
    """The smallest rotation ``[x, y, z, w]`` turning the unit vector ``body`` onto the unit vector ``axis``; for the
    opposite direction 180 deg about z (about x for the z axis: as z_axis_quaternions)."""
    dot = float(axis @ body)
    if dot > 1.0 - 1e-9:
        return [0.0, 0.0, 0.0, 1.0]
    if dot < -1.0 + 1e-9:
        return [1.0, 0.0, 0.0, 0.0] if abs(float(body[2])) > 0.5 else [0.0, 0.0, 1.0, 0.0]
    turn = torch.linalg.cross(body, axis)
    turn = turn / turn.norm()
    half = math.acos(max(-1.0, min(1.0, dot))) / 2.0
    return [*(turn * math.sin(half)).tolist(), math.cos(half)]


def _axis_list_table(value: Any, body_axis: str = "z") -> torch.Tensor | None:
    """A goal_orientation given as a list of axes ``[[x, y, z], ...]`` (the directions of the object's ``body_axis``)
    as a goal table ``(n, 4)`` of ``[x, y, z, w]``: per axis the smallest rotation turning the body axis onto it. None
    if ``value`` is not such a list (a name, or one [x, y, z, w] quaternion)."""
    if isinstance(value, str):
        return None
    try:
        rows = [[float(x) for x in row] for row in value]
    except TypeError:  # a quaternion: a list of numbers
        return None
    if not rows or any(len(row) != 3 for row in rows):
        raise ValueError(f"goal_pose goal_orientation: a list of axes needs [x, y, z] entries, got {value}.")
    body = torch.tensor(_BODY_AXES[body_axis], dtype=torch.float64)
    quats = []
    for row in rows:
        axis = torch.tensor(row, dtype=torch.float64)
        if axis.norm() < 1e-9:
            raise ValueError(f"goal_pose goal_orientation: zero axis in {value}.")
        quats.append(_turn_onto(body, axis / axis.norm()))
    return torch.tensor(quats, dtype=torch.float32)


GOAL_TABLES = {
    "right_angles": right_angle_quaternions,
    "adjacent_faces": adjacent_face_quaternions,
    "z_axes": z_axis_quaternions,
    "z_axes_no_flip": z_axis_no_flip_quaternions,
}


class _GoalType:
    """One goal type. Holds state for all envs but only writes the envs in the masks it is given.

    Type config (shared ``goal_pose`` keys merged with the type's block under ``types``)::

        goal_position: {x: [lo, hi], y: [lo, hi], z: [lo, hi]}
        goal_orientation: "random"  # or "right_angles" (one of the 24 right-angle cube rotations, uniformly),
                                    # "adjacent_faces" (one of the 4 +-90 deg turns about x / y, uniformly),
                                    # "z_axes" (the cube's z axis along one of the 6 signed world axes),
                                    # "z_axes_no_flip" (the same without -z: up or one of the 4 sideways),
                                    # "adjacent_to_object" (the reward object's spawn orientation turned +-90 deg
                                    # about its own x or y axis: one roll away), a fixed [x, y, z, w] quaternion,
                                    # or a list of axes [[x, y, z], ...]: the directions the object's goal_axis
                                    # (default z) may point (each the smallest rotation from the spawn onto it;
                                    # the opposite direction: 180 deg about z, for z about x), a goal
                                    # table like 'z_axes', e.g. [[1, 0, 0], [-1, 0, 0]] (+x / -x only; z_axes_no_flip
                                    # = [[0, 0, 1], [0, 1, 0], [0, -1, 0], [1, 0, 0], [-1, 0, 0]])
        goal_order: random          # table orientations: random (uniform), cycle (in table order per env),
                                    # sequence (every episode starts at the first entry; goal_aligned_termination
                                    # 'on_success: next_in_list' moves on to the next one, after the last back to the
                                    # first: advance_sequence) or a signed world axis (+x, -x, +y, -y, +z, -z;
                                    # x = +x): always the table entry that points the object's goal_axis there,
                                    # e.g. ${eval:'"-x" if mode == "play" else "random"'}
        frame: Pinky_Abd            # optional, see below

    Goals are sampled in the goal frame and written as is to ``container.goal_position_in_goal_frame``
    / ``goal_orientation_in_goal_frame``. With ``frame`` the goal frame is that robot-description
    link's frame at the zero pose (read once on the first reset, right after 'create_robot' reset the
    articulation); the link may be one that vlearn merges away (fixed joints): its pose is then
    composed from its nearest simulated ancestor and the vsim joint origins (see ``_frame_chain``).
    Without ``frame`` the goal frame is the environment frame.
    """

    name = ""

    def __init__(self, config: dict[str, Any]):
        self.config = config
        position_config = config.get("goal_position", {})
        ranges = [position_config.get(axis, [0.0, 0.0]) for axis in ("x", "y", "z")]
        self.x_range, self.y_range, self.z_range = ((float(r[0]), float(r[1])) for r in ranges)
        self.goal_orientation = config.get("goal_orientation", "random")
        # Which object axis a list of axes and a signed goal_order refer to (pair with the reward's / goal_state's axis).
        self.goal_axis = str(config.get("goal_axis", "z"))
        if self.goal_axis not in _BODY_AXES:
            raise ValueError(f"goal_pose 'goal_axis' must be x, y or z, got {self.goal_axis!r}.")
        self.axis_table = _axis_list_table(self.goal_orientation, self.goal_axis)  # a list of axes: its table, else None
        self.frame = config.get("frame")
        # How a table orientation ('z_axes', ...) is picked: 'random' (uniformly) or 'cycle' (in table order, env k
        # starting at entry k, one entry further per episode: e.g. in play every side in turn). A redraw without a
        # control step since the last one keeps the entry (rl_games' play resets the env again right after the
        # episode end's own restart).
        self.goal_order = str(config.get("goal_order", "random"))
        self.fixed_axis = _signed_axis(self.goal_order)
        if self.goal_order not in ("random", "cycle", "sequence") and self.fixed_axis is None:
            raise ValueError(f"goal_pose 'goal_order' must be random, cycle, sequence or a signed axis (+x, -x, +y, -y, "
                             f"+z, -z), got {self.goal_order!r}.")
        self._cycle_count: torch.Tensor | None = None
        self._cycle_fresh: torch.Tensor | None = None  # drawn and not stepped since: a redraw keeps the entry

    def allocate(self, container: ModuleContainer) -> None:
        """Allocate per-env state."""

    def read_frame(self, container: ModuleContainer) -> tuple[torch.Tensor, torch.Tensor]:
        """Pose of ``frame`` in every env's environment frame, ``(quat (N, 4), pos (N, 3))``, from the simulator and the vsim."""
        robot = container.get("robot")
        vsim_path = container.get("robot_vsim_path")
        if robot is None or vsim_path is None:
            raise RuntimeError("goal_pose 'frame' requires 'robot' and 'robot_vsim_path' in the shared container.")
        links = [robot.art_def.get_link_def(i).name for i in range(robot.num_links)]
        sim_link, chain = _frame_chain(vsim_path, self.frame, links)
        index = links.index(sim_link)
        pose = torch.zeros((container.total_num_envs, 7), device=container.device, dtype=torch.float32)
        command = container.env_group.create_link_transform_command(v.wrap_gpu_buffer(pose), robot.arti_handle, (index, index + 1))
        container.gym.compute_kinematics()
        container.gym.get_link_transforms(container.gym.create_gpu_array([command]))
        quat, pos = pose[:, :4].clone(), pose[:, 4:7].clone()
        for origin in chain:
            offset_pos = torch.tensor(origin["xyz"], device=pos.device, dtype=torch.float32).expand_as(pos)
            offset_quat = torch.tensor(_rpy_to_quat(origin["rpy"]), device=pos.device, dtype=torch.float32)
            pos = pos + quat_rotate(quat, offset_pos)
            quat = quat_mul(quat, offset_quat.expand_as(quat))
        return quat, pos

    def resample(self, container: ModuleContainer, mask: torch.Tensor) -> None:
        """Draw a new goal (pattern) for the envs selected by ``mask``."""
        raise NotImplementedError

    def step(self, container: ModuleContainer, mask: torch.Tensor) -> None:
        """Advance the goals of the envs selected by ``mask`` by one control step."""

    def mark_stepped(self, mask: torch.Tensor) -> None:
        """A control step of the envs selected by ``mask`` ran: their next cycle draw moves on."""
        if self._cycle_fresh is not None:
            self._cycle_fresh[mask] = False

    def _sample_uniform(self, container: ModuleContainer, mask: torch.Tensor) -> None:
        """Sample uniform positions and configured orientations for the envs selected by ``mask``."""
        num = int(mask.sum().item())
        device = mask.device
        pos = torch.stack(
            [lo + (hi - lo) * torch.rand(num, device=device) for lo, hi in (self.x_range, self.y_range, self.z_range)],
            dim=-1,
        )
        self._sample_quat(container, mask)
        container.goal_position_in_goal_frame[mask] = pos

    def _sample_quat(self, container: ModuleContainer, mask: torch.Tensor) -> None:
        """Sample orientations for the envs selected by ``mask``."""
        num = int(mask.sum().item())
        if self.goal_orientation == "adjacent_to_object":
            # The reward object's spawn orientation (create_objects resets before goal_pose) turned +-90 deg about the
            # object's own x or y axis: its z axis ends up along one of the 4 directions perpendicular to the spawned
            # one (one roll onto an adjacent face away). Environment frame: no goal 'frame'.
            if self.frame is not None:
                raise ValueError("goal_pose goal_orientation 'adjacent_to_object' needs no 'frame' (environment frame).")
            spawn = container.reward_object.set_trans_object_to_world_buf[mask, :4]
            table = adjacent_face_quaternions().to(mask.device)
            turn = table[torch.randint(len(table), (num,), device=mask.device)]
            container.goal_orientation_in_goal_frame[mask] = quat_mul(spawn, turn)
            return
        if self.goal_orientation == "random":
            quat = random_uniform_quaternion(num, device=mask.device, dtype=torch.float32)
        elif self.axis_table is not None or (isinstance(self.goal_orientation, str) and self.goal_orientation in GOAL_TABLES):
            table = (self.axis_table if self.axis_table is not None else GOAL_TABLES[self.goal_orientation]()).to(mask.device)
            if self.fixed_axis is not None:
                quat = _table_entry_for_axis(table, self.fixed_axis, str(self.goal_orientation), self.goal_axis).expand(num, 4)
            elif self.goal_order == "sequence":
                # Every episode from the first entry; the per-env index and the table live in the container, where
                # advance_sequence (goal_aligned_termination 'on_success: next_in_list') moves on.
                if container.get("goal_sequence_index") is None:
                    container.goal_sequence_index = torch.zeros(mask.shape[0], dtype=torch.long, device=mask.device)
                container.goal_sequence_table = table
                container.goal_sequence_index[mask] = 0
                quat = table[0].expand(num, 4)
            elif self.goal_order == "cycle":
                if self._cycle_count is None:
                    self._cycle_count = torch.full((mask.shape[0],), -1, dtype=torch.long, device=mask.device)
                    self._cycle_fresh = torch.zeros(mask.shape[0], dtype=torch.bool, device=mask.device)
                env_ids = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                self._cycle_count[env_ids] += (~self._cycle_fresh[env_ids]).long()
                self._cycle_fresh[env_ids] = True
                quat = table[(env_ids + self._cycle_count[env_ids]) % len(table)]
            else:
                quat = table[torch.randint(len(table), (num,), device=mask.device)]
        else:
            quat = torch.tensor(self.goal_orientation, device=mask.device, dtype=torch.float32).expand(num, 4)
        container.goal_orientation_in_goal_frame[mask] = quat

    @staticmethod
    def _control_dt(container: ModuleContainer, name: str) -> float:
        timestep = container.get("timestep")
        frame_skip = container.get("frame_skip")
        if timestep is None or frame_skip is None:
            raise RuntimeError(
                f"goal_pose '{name}' requires 'timestep' and 'frame_skip' in the shared "
                "container. Ensure create_rigid_vsim_envs is listed before it."
            )
        return float(timestep) * float(frame_skip)


class _DiscreteGoal(_GoalType):
    """Static goals, resampled on reset and with probability ``resample_prob`` per env per step."""

    name = "discrete"

    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        self.resample_prob = float(config.get("resample_prob", 0.0))

    def resample(self, container: ModuleContainer, mask: torch.Tensor) -> None:
        self._sample_uniform(container, mask)

    def step(self, container: ModuleContainer, mask: torch.Tensor) -> None:
        if self.resample_prob <= 0.0:
            return
        resample = mask & (torch.rand(mask.shape[0], device=mask.device) < self.resample_prob)
        if resample.any():
            self._sample_uniform(container, resample)


class _SinusoidalGoal(_GoalType):
    """Goals moving along a per-env random sinusoid per axis, ``center + amp * sin(2pi f t + phase)``.

    Every reset draws a new pattern: amplitude a random fraction (``min/max_amplitude_fraction``)
    of each axis's half-range, frequency in ``[min_frequency, max_frequency]`` Hz, phase in
    ``[0, 2pi)`` and a direction (time runs forward or backward along the pattern, 50/50), so the
    goal never leaves the configured ranges. Config block ``sinusoidal``.
    """

    name = "sinusoidal"

    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        sinusoidal_config = config.get("sinusoidal", {})
        self.min_frequency = float(sinusoidal_config.get("min_frequency", 0.2))
        self.max_frequency = float(sinusoidal_config.get("max_frequency", 0.8))
        self.min_amplitude_fraction = float(sinusoidal_config.get("min_amplitude_fraction", 0.3))
        self.max_amplitude_fraction = float(sinusoidal_config.get("max_amplitude_fraction", 1.0))
        if self.min_frequency <= 0.0 or self.min_frequency > self.max_frequency:
            raise ValueError("goal_pose 'sinusoidal' requires 0 < min_frequency <= max_frequency (Hz).")
        if not 0.0 <= self.min_amplitude_fraction <= self.max_amplitude_fraction <= 1.0:
            raise ValueError("goal_pose 'sinusoidal' requires 0 <= min_amplitude_fraction <= max_amplitude_fraction <= 1.")

    def allocate(self, container: ModuleContainer) -> None:
        device = container.device
        n = container.total_num_envs
        ranges = (self.x_range, self.y_range, self.z_range)
        self._center = torch.tensor([(lo + hi) / 2.0 for lo, hi in ranges], device=device, dtype=torch.float32)
        self._half_range = torch.tensor([abs(hi - lo) / 2.0 for lo, hi in ranges], device=device, dtype=torch.float32)
        self._dt = self._control_dt(container, self.name)
        self._time_buf = torch.zeros(n, device=device, dtype=torch.float32)
        self._freq = torch.zeros((n, 3), device=device, dtype=torch.float32)
        self._phase = torch.zeros((n, 3), device=device, dtype=torch.float32)
        self._amp = torch.zeros((n, 3), device=device, dtype=torch.float32)
        self._direction = torch.ones(n, device=device, dtype=torch.float32)  # +1 / -1 per env

    def resample(self, container: ModuleContainer, mask: torch.Tensor) -> None:
        num = int(mask.sum().item())
        device = mask.device
        fraction_span = self.max_amplitude_fraction - self.min_amplitude_fraction
        fraction = self.min_amplitude_fraction + fraction_span * torch.rand((num, 3), device=device)
        self._amp[mask] = fraction * self._half_range
        self._freq[mask] = self.min_frequency + (self.max_frequency - self.min_frequency) * torch.rand((num, 3), device=device)
        self._phase[mask] = 2.0 * torch.pi * torch.rand((num, 3), device=device)
        self._direction[mask] = torch.where(torch.rand(num, device=device) < 0.5, -1.0, 1.0)
        self._time_buf[mask] = 0.0
        self._sample_quat(container, mask)
        container.goal_position_in_goal_frame[mask] = self._positions(mask)

    def step(self, container: ModuleContainer, mask: torch.Tensor) -> None:
        self._time_buf += self._dt
        container.goal_position_in_goal_frame[mask] = self._positions(mask)

    def _positions(self, mask: torch.Tensor) -> torch.Tensor:
        t = (self._direction[mask] * self._time_buf[mask]).unsqueeze(-1)
        return self._center + self._amp[mask] * torch.sin(2.0 * torch.pi * self._freq[mask] * t + self._phase[mask])


class _SquareGoal(_GoalType):
    """Goals moving along the outer edge of a planar square at a per-env random speed.

    The square spans the two axes in ``plane`` (axis indices, default: the two largest
    half-ranges); the third axis stays at the center of its range. Every reset draws a speed in
    ``speed: {min, max}`` (m/s), a random start along the perimeter and a direction (clockwise or
    counterclockwise, 50/50).
    """

    name = "square"

    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        speed_config = config.get("speed", {})
        self.min_speed = float(speed_config.get("min", 0.01))
        self.max_speed = float(speed_config.get("max", 0.05))
        if self.min_speed <= 0.0 or self.min_speed > self.max_speed:
            raise ValueError("goal_pose 'square' requires 0 < min_speed <= max_speed (m/s).")
        plane = config.get("plane")
        if plane is None:
            half_ranges = [abs(hi - lo) / 2.0 for lo, hi in (self.x_range, self.y_range, self.z_range)]
            order = sorted(range(3), key=lambda i: half_ranges[i], reverse=True)
            self._plane = (order[0], order[1])
        else:
            axes = tuple(int(i) for i in plane)
            if len(axes) != 2 or len(set(axes)) != 2 or not all(0 <= i < 3 for i in axes):
                raise ValueError("goal_pose 'square' config 'plane' must be a list of two distinct axis indices in [0, 2].")
            self._plane = axes

    def allocate(self, container: ModuleContainer) -> None:
        axis0, axis1 = self._plane
        axis2 = ({0, 1, 2} - {axis0, axis1}).pop()
        ranges = (self.x_range, self.y_range, self.z_range)
        lo0, hi0 = sorted(ranges[axis0])
        lo1, hi1 = sorted(ranges[axis1])
        device = container.device
        n = container.total_num_envs
        w, h = hi0 - lo0, hi1 - lo1
        self._axes = (axis0, axis1, axis2)
        self._corners = torch.tensor([[lo0, lo1], [hi0, lo1], [hi0, hi1], [lo0, hi1], [lo0, lo1]], device=device, dtype=torch.float32)
        self._cum_bounds = torch.tensor([0.0, w, w + h, 2 * w + h, 2 * (w + h)], device=device, dtype=torch.float32)
        self._perimeter = float(2 * (w + h))
        self._center_inactive = sum(ranges[axis2]) / 2.0
        self._dt = self._control_dt(container, self.name)
        self._time_buf = torch.zeros(n, device=device, dtype=torch.float32)
        self._speed = torch.zeros(n, device=device, dtype=torch.float32)
        self._start = torch.zeros(n, device=device, dtype=torch.float32)
        self._direction = torch.ones(n, device=device, dtype=torch.float32)  # +1 / -1 per env

    def resample(self, container: ModuleContainer, mask: torch.Tensor) -> None:
        num = int(mask.sum().item())
        device = mask.device
        self._speed[mask] = self.min_speed + (self.max_speed - self.min_speed) * torch.rand(num, device=device)
        self._start[mask] = self._perimeter * torch.rand(num, device=device)
        self._direction[mask] = torch.where(torch.rand(num, device=device) < 0.5, -1.0, 1.0)
        self._time_buf[mask] = 0.0
        self._sample_quat(container, mask)
        container.goal_position_in_goal_frame[mask] = self._positions(self._start[mask])

    def step(self, container: ModuleContainer, mask: torch.Tensor) -> None:
        self._time_buf += self._dt
        distance = self._start[mask] + self._direction[mask] * self._speed[mask] * self._time_buf[mask]
        container.goal_position_in_goal_frame[mask] = self._positions(distance)

    def _positions(self, distance: torch.Tensor) -> torch.Tensor:
        """Map a distance along the perimeter to goal positions ``(N, 3)``."""
        d = distance % self._perimeter
        idx = (d.unsqueeze(-1) >= self._cum_bounds[1:4]).sum(-1)
        start, end = self._corners[idx], self._corners[idx + 1]
        seg_start, seg_end = self._cum_bounds[idx], self._cum_bounds[idx + 1]
        frac = ((d - seg_start) / (seg_end - seg_start + 1e-12)).unsqueeze(-1)
        plane_pos = start + frac * (end - start)

        axis0, axis1, axis2 = self._axes
        out = torch.empty((distance.shape[0], 3), device=distance.device, dtype=torch.float32)
        out[:, axis0] = plane_pos[:, 0]
        out[:, axis1] = plane_pos[:, 1]
        out[:, axis2] = self._center_inactive
        return out


class _LinearGoal(_GoalType):
    """Goals moving back and forth along a straight segment at a per-env random speed.

    The segment runs from the ``goal_position`` range lows ``(x_lo, y_lo, z_lo)`` to the highs ``(x_hi, y_hi, z_hi)``
    (equal lo / hi on an axis: that coordinate stays fixed). The goal travels along it at constant speed and turns
    around at the ends (a triangle wave). Every reset draws a speed in ``speed: {min, max}`` (m/s), a start position
    as a fraction of the segment in ``start_fraction: [lo, hi]`` (0 = the low end, 1 = the high end; default [0, 1])
    and a direction (towards the high or the low end, 50/50; ``direction: 1`` / ``-1`` fixes it).
    ``start_fraction: object`` starts the goal at the reward object's reset position projected onto the segment
    (clamped to its ends), so a cube spawned anywhere along the path starts at its goal ('create_objects' resets
    before 'goal_pose'; needs the goal in the environment frame, i.e. no ``frame``).
    """

    name = "linear"

    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        speed_config = config.get("speed", {})
        self.min_speed = float(speed_config.get("min", 0.01))
        self.max_speed = float(speed_config.get("max", 0.03))
        if self.min_speed <= 0.0 or self.min_speed > self.max_speed:
            raise ValueError("goal_pose 'linear' requires 0 < min_speed <= max_speed (m/s).")
        start = config.get("start_fraction", [0.0, 1.0])
        self.start_at_object = start == "object"
        if self.start_at_object and self.frame is not None:
            raise ValueError("goal_pose 'linear' start_fraction 'object' needs the goal in the environment frame (no 'frame').")
        self.start_lo, self.start_hi = (0.0, 1.0) if self.start_at_object else (float(start[0]), float(start[1]))
        if not 0.0 <= self.start_lo <= self.start_hi <= 1.0:
            raise ValueError("goal_pose 'linear' requires 0 <= start_fraction[0] <= start_fraction[1] <= 1.")
        self.fixed_direction = config.get("direction")
        if self.fixed_direction not in (None, 1, -1):
            raise ValueError("goal_pose 'linear' direction must be 1, -1 or omitted (random).")

    def allocate(self, container: ModuleContainer) -> None:
        device = container.device
        n = container.total_num_envs
        ranges = (self.x_range, self.y_range, self.z_range)
        self._low = torch.tensor([lo for lo, _ in ranges], device=device, dtype=torch.float32)
        self._high = torch.tensor([hi for _, hi in ranges], device=device, dtype=torch.float32)
        self._length = float(torch.norm(self._high - self._low).item())
        if self._length <= 0.0:
            raise ValueError("goal_pose 'linear' needs a segment of nonzero length (goal_position lo != hi on some axis).")
        self._dt = self._control_dt(container, self.name)
        self._time_buf = torch.zeros(n, device=device, dtype=torch.float32)
        self._speed = torch.zeros(n, device=device, dtype=torch.float32)
        self._start = torch.zeros(n, device=device, dtype=torch.float32)  # distance along the unfolded path (m)
        self._direction = torch.ones(n, device=device, dtype=torch.float32)

    def resample(self, container: ModuleContainer, mask: torch.Tensor) -> None:
        num = int(mask.sum().item())
        device = mask.device
        self._speed[mask] = self.min_speed + (self.max_speed - self.min_speed) * torch.rand(num, device=device)
        if self.start_at_object:
            obj = container.get("reward_object")
            if obj is None:
                raise RuntimeError("goal_pose 'linear' start_fraction 'object' needs 'create_objects' (container.reward_object).")
            spawn = obj.set_trans_object_to_world_buf[mask, 4:7]  # the reset position just written (env frame)
            segment = self._high - self._low
            fraction = (((spawn - self._low) @ segment) / (self._length**2)).clamp(0.0, 1.0)
        else:
            fraction = self.start_lo + (self.start_hi - self.start_lo) * torch.rand(num, device=device)
        if self.fixed_direction is None:
            direction = torch.where(torch.rand(num, device=device) < 0.5, -1.0, 1.0)
        else:
            direction = torch.full((num,), float(self.fixed_direction), device=device)
        self._direction[mask] = direction
        # Unfolded path of length 2 L (low -> high -> low): towards the high end on the first half, back on the second.
        self._start[mask] = torch.where(direction > 0, fraction, 2.0 - fraction) * self._length
        self._time_buf[mask] = 0.0
        self._sample_quat(container, mask)
        container.goal_position_in_goal_frame[mask] = self._positions(self._start[mask])

    def step(self, container: ModuleContainer, mask: torch.Tensor) -> None:
        self._time_buf += self._dt
        distance = self._start[mask] + self._speed[mask] * self._time_buf[mask]
        container.goal_position_in_goal_frame[mask] = self._positions(distance)

    def _positions(self, distance: torch.Tensor) -> torch.Tensor:
        """Map a distance along the unfolded back-and-forth path to goal positions ``(N, 3)``."""
        d = distance % (2.0 * self._length)
        fraction = torch.where(d <= self._length, d, 2.0 * self._length - d) / self._length
        return self._low + fraction.unsqueeze(-1) * (self._high - self._low)


GOAL_TYPES: dict[str, type[_GoalType]] = {
    cls.name: cls for cls in (_DiscreteGoal, _SinusoidalGoal, _SquareGoal, _LinearGoal)
}


@register_module("goal_pose")
class GoalPoseModule(BaseModule):
    """Samples the goal in its goal frame: ``container.goal_position_in_goal_frame`` ``(N, 3)`` and
    ``container.goal_orientation_in_goal_frame`` ``(N, 4)``, i.e. within the configured
    ``goal_position`` ranges, with no further transform. The goal frame of every env is published as
    ``container.goal_frame_quat`` ``(N, 4)`` / ``goal_frame_pos`` ``(N, 3)`` (its pose in the environment
    frame; identity for types without ``frame``). Observations read the goal-frame values; rewards,
    terminations and visualization convert to the environment frame with :func:`goal_in_env_frame`.

    Every goal type under ``types`` (``discrete``, ``sinusoidal``, ``square``, ``linear``) is used, and the envs
    are split evenly (contiguous blocks, in block order) over them; an optional ``weight``
    (default 1) gives a type a larger share. Goals are resampled for every env selected by the
    reset buffer on every reset call, and the moving types advance every step.

    Config shape (keys other than ``types`` are shared defaults that each type block can override)::

        goal_pose:
          frame: Pinky_Abd
          goal_orientation: [0, 0, 0, 1]
          goal_position: {x: [..], y: [..], z: [..]}
          types:
            square:
              plane: [0, 2]
              speed: {min: 0.001, max: 0.05}
            discrete:
              resample_prob: 0.005
            sinusoidal:
              weight: 2
              sinusoidal: {min_frequency: 0.2, max_frequency: 0.8, min_amplitude_fraction: 0.0, max_amplitude_fraction: 1.0}
    """

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        types = self.config.get("types") or {}
        if not isinstance(types, dict) or not types:
            raise ValueError(f"goal_pose config requires a 'types' mapping with at least one of {sorted(GOAL_TYPES)}.")
        unknown = sorted(set(types) - set(GOAL_TYPES))
        if unknown:
            raise ValueError(f"goal_pose 'types' has unknown goal types {unknown}; expected any of {sorted(GOAL_TYPES)}.")
        blocks = {name: dict(block or {}) for name, block in types.items()}
        shared = {key: value for key, value in self.config.items() if key != "types"}
        # One entry per share: the envs are split evenly over the entries.
        self.entries: list[str] = []
        for name, block in blocks.items():
            weight = block.pop("weight", 1)
            if not isinstance(weight, int) or weight < 1:
                raise ValueError(f"goal_pose '{name}' weight must be a positive integer, got {weight!r}.")
            self.entries += [name] * weight
        self.goal_types = {name: GOAL_TYPES[name]({**shared, **block}) for name, block in blocks.items()}
        self._masks: dict[str, torch.Tensor] | None = None
        self._frames_read = False

    def _allocate(self, container: ModuleContainer) -> None:
        """Allocate the goal buffers, assign each env a type and allocate the type states."""
        n = container.total_num_envs
        device = container.device
        container.goal_position_in_goal_frame = torch.zeros((n, 3), device=device, dtype=torch.float32)
        container.goal_orientation_in_goal_frame = torch.zeros((n, 4), device=device, dtype=torch.float32)
        container.goal_frame_quat = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device).repeat(n, 1)
        container.goal_frame_pos = torch.zeros((n, 3), device=device, dtype=torch.float32)

        entry = torch.arange(n, device=device) * len(self.entries) // n
        entry_type = torch.tensor([list(self.goal_types).index(name) for name in self.entries], device=device)
        env_type = entry_type[entry]
        self._masks = {name: env_type == k for k, name in enumerate(self.goal_types)}
        for goal_type in self.goal_types.values():
            goal_type.allocate(container)

    def post_finalize(self, container: ModuleContainer) -> None:
        """Allocate the goal buffers once the container is populated."""
        if "goal_position_in_goal_frame" not in container:
            self._allocate(container)

    def reset(self, container: ModuleContainer) -> None:
        """Resample the goal for the envs selected by the environment's reset buffer."""
        if "goal_position_in_goal_frame" not in container:
            if container.get("total_num_envs") is None or container.get("device") is None:
                raise RuntimeError(
                    "goal_pose requires 'total_num_envs' and 'device' in the shared container. "
                    "Ensure create_rigid_vsim_envs is listed before it."
                )
            self._allocate(container)

        if not self._frames_read:  # once, at the zero pose of the first reset
            self._frames_read = True
            for name, goal_type in self.goal_types.items():
                if goal_type.frame is not None:
                    quat, pos = goal_type.read_frame(container)
                    own = self._masks[name]
                    container.goal_frame_quat[own] = quat[own]
                    container.goal_frame_pos[own] = pos[own]

        reset_buf = container.get("reset_buf")
        for name, goal_type in self.goal_types.items():
            mask = self._masks[name] if reset_buf is None else self._masks[name] & reset_buf
            if mask.any():
                goal_type.resample(container, mask)

    def step(self, container: ModuleContainer) -> None:
        """Advance the goals of every type for its own envs."""
        if self._masks is None:
            return
        for name, goal_type in self.goal_types.items():
            goal_type.step(container, self._masks[name])
            goal_type.mark_stepped(self._masks[name])
