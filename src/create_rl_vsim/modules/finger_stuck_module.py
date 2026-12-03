"""Module that makes fingers stick for a while, as when a tendon cable jams in its sheath on the robot."""

from __future__ import annotations

from typing import Any

import torch
import vlearn as v

from create_rl.modules.base_module import BaseModule
from create_rl.modules.module_container import ModuleContainer
from create_rl.modules.module_manager import register_module

FLEXION_JOINTS = ("MCP", "PIP", "DIP", "IP")


@register_module("finger_stuck")
class FingerStuckModule(BaseModule):
    """Random stuck-cable events: a finger's flexion joints get a large joint friction loss for a while.

    On the robot a tendon cable sometimes jams in its sheath, mostly with the finger fully closed (high cable tension):
    the servo unwinds (the spool / slider opens) but the finger stays curled, as the friction holds it against the
    weak return elastic. Here each finger of ``fingers`` becomes stuck with a rate of ``rate * curl^curl_power``
    events per second, ``curl`` in [0, 1] being the finger's mean flexion joint angle over its upper limit (per env
    and finger, checked every control step; the curriculum scales the rate): a fully closed finger jams at ``rate``,
    a half closed one at ``rate / 4`` (power 2), an open one never. An event lasts a duration drawn from
    ``duration_range`` (s), and its revolute flexion joints (MCP, PIP, DIP / IP; not Abd / CMC) get a friction drawn
    from ``friction_range`` times the curl at the start of the event added to their joint friction. The friction holds the finger against the antagonistic spring (~0.01 Nm when curled) but is small
    against the tendon, so the finger still closes. ``stuck_at_reset`` is the probability that a finger starts its
    episode stuck (times curl^curl_power of its reset pose). The friction goes on top of 'randomize_joint_friction' (its per-episode values are kept). Joint
    properties are per env set: needs ``create_rigid_vsim_envs.num_envs_per_set: 1``. List it in
    ``pre_physics_step_modules`` (once per control step; after randomize_joint_friction's reset).

    ``container.finger_stuck`` is the (num_envs, num_fingers) stuck flag (e.g. for a privileged observation).

    Config shape::

        finger_stuck:
          fingers: [Index, Middle, Ring, Pinky]  # optional (default these four; Thumb possible)
          rate: 0.1                   # events per second per fully closed finger
          curl_power: 2.0             # rate x curl^power
          duration_range: [0.5, 3.0]  # s
          friction_range: [0.05, 0.2] # joint friction added while stuck
          stuck_at_reset: 0.0         # optional
          hold: both                  # friction (loss), spring (zero the finger's antagonistic spring) or both
    """

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        self.fingers = list(self.config.get("fingers", ["Index", "Middle", "Ring", "Pinky"]))
        self.rate = float(self.config.get("rate", 0.1))
        self.curl_power = float(self.config.get("curl_power", 2.0))
        self.duration_range = tuple(float(x) for x in self.config.get("duration_range", [0.5, 3.0]))
        self.friction_range = tuple(float(x) for x in self.config.get("friction_range", [0.05, 0.2]))
        self.stuck_at_reset = float(self.config.get("stuck_at_reset", 0.0))
        self.hold = str(self.config.get("hold", "both"))
        if self.hold not in ("friction", "spring", "both"):
            raise RuntimeError(f"finger_stuck: hold must be friction, spring or both, got {self.hold!r}.")
        if self.rate < 0.0 or not 0.0 <= self.stuck_at_reset <= 1.0:
            raise RuntimeError("finger_stuck: rate >= 0 and 0 <= stuck_at_reset <= 1 required.")
        for name, (low, high) in (("duration_range", self.duration_range), ("friction_range", self.friction_range)):
            if not 0.0 <= low <= high:
                raise RuntimeError(f"finger_stuck: '{name}' must be [min, max] with 0 <= min <= max.")

    def post_finalize(self, container: ModuleContainer) -> None:
        robot = container.robot
        device = container.device
        num_envs = container.total_num_envs
        if len(container.num_envs) != num_envs:
            raise RuntimeError("finger_stuck needs one env per env set (create_rigid_vsim_envs.num_envs_per_set: 1).")
        num_dofs = robot.num_joints
        # The joint property command indexes joint defs (fixed joints included), the joint state dofs: finger column
        # (-1: none) of the revolute flexion joints of the fingers, per joint def and per dof.
        num_joint_defs = robot.art_def.get_num_joint_defs()
        finger_of_joint = torch.full((num_joint_defs,), -1, dtype=torch.long)
        finger_of_dof = torch.full((num_dofs,), -1, dtype=torch.long)
        defined = torch.zeros(num_joint_defs)
        for i in range(num_joint_defs):
            joint = robot.art_def.get_joint_def(i)
            defined[i] = joint.joint_friction_loss
            if joint.dof == 0 or not bool(robot.revolute_dof_mask[joint.dof_start_index]):
                continue
            finger, _, rest = joint.name.partition("_")
            if finger in self.fingers and rest.split("_")[0] in FLEXION_JOINTS:
                finger_of_joint[i] = self.fingers.index(finger)
                finger_of_dof[joint.dof_start_index:joint.dof_start_index + joint.dof] = self.fingers.index(finger)
        missing = [f for k, f in enumerate(self.fingers) if not (finger_of_dof == k).any()]
        if missing:
            raise RuntimeError(f"finger_stuck: no flexion joints found for {missing}.")
        self.finger_of_dof = finger_of_dof.to(device)
        self.finger_of_joint = finger_of_joint.to(device)
        self.joint_mask = self.finger_of_joint >= 0
        # Curl per finger: mean of q / upper limit over its flexion dofs (one-hot dof -> finger, averaged).
        upper = torch.tensor([robot.art_def.get_joint_dof_def(i).high_limit for i in range(num_dofs)], device=device)
        self.inv_upper = torch.where(self.finger_of_dof >= 0, 1.0 / upper.clamp(min=1e-3), torch.zeros_like(upper))
        onehot = torch.zeros((num_dofs, len(self.fingers)), device=device)
        onehot[torch.nonzero(self.finger_of_dof >= 0).flatten(), self.finger_of_dof[self.finger_of_dof >= 0]] = 1.0
        self.dof_to_finger = onehot / onehot.sum(0, keepdim=True)
        self.dt = float(container.timestep) * float(container.frame_skip)

        # The friction loss without the stuck part: the vsim's (frictionLoss, e.g. 0.005 on the Abd joints).
        self.base = defined.to(device).repeat(num_envs, 1)
        self.friction_buf = self.base.clone()
        shape = (num_envs, len(self.fingers))
        self.stuck = torch.zeros(shape, dtype=torch.bool, device=device)
        self.remaining = torch.zeros(shape, device=device)  # s left of the event
        self.extra = torch.zeros(shape, device=device)  # friction added while stuck
        container.finger_stuck = self.stuck
        if self.hold in ("spring", "both"):
            # The finger's revolute motors (motor name = joint name): their spring constant and preload go to 0 while stuck.
            env = container.env
            if "antagonistic_spring" not in env.module_manager:
                raise RuntimeError("finger_stuck hold: spring needs the 'antagonistic_spring' module.")
            self.spring = env.module_manager.get("antagonistic_spring")
            self.spring_randomized = "randomize_antagonistic_springs" in env.module_manager
            finger_of_motor = torch.full((robot.num_motors,), -1, dtype=torch.long)
            for m in range(robot.num_motors):
                finger, _, rest = robot.art_def.get_motor_def(m).name.partition("_")
                if finger in self.fingers and rest.split("_")[0] in FLEXION_JOINTS:
                    finger_of_motor[m] = self.fingers.index(finger)
            self.finger_of_motor = finger_of_motor.to(device)
            self.motor_mask = self.finger_of_motor >= 0
            self.spring_k = None  # the springs' values, captured on first use (antagonistic_spring finalizes after this)
        self.set_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
        command = container.env_group.create_joint_property_command(
            v.JointProperty.JOINT_FRICTION_LOSS, v.wrap_gpu_buffer(self.friction_buf), robot.def_handle, (0, num_joint_defs),
            v.wrap_gpu_buffer(self.set_mask),
        )
        self.command = container.gym.create_gpu_array([command])
        held = {"spring": "spring zeroed", "friction": f"friction loss +{list(self.friction_range)} Nm x curl",
                "both": f"spring zeroed + friction loss +{list(self.friction_range)} Nm x curl"}[self.hold]
        print(f"FingerStuck: {self.fingers}, {self.rate:g}/s per closed finger (x curl^{self.curl_power:g}), "
              f"{list(self.duration_range)} s, {held} on "
              f"{[robot.art_def.get_joint_def(i).name for i in torch.nonzero(self.joint_mask).flatten().tolist()]}")

    def _spring_values(self) -> None:
        if self.spring_k is None:
            self.spring_k = self.spring.spring_constants_buf.clone()
            self.spring_preload = self.spring.spring_preloads_buf.clone()

    def curl(self, container: ModuleContainer) -> torch.Tensor:
        """(num_envs, num_fingers) curl in [0, 1]: mean flexion joint angle over its upper limit."""
        q = container.robot.get_joint_pos_buf
        return ((q * self.inv_upper).clamp(0.0, 1.0)) @ self.dof_to_finger

    def _start(self, start: torch.Tensor, curl: torch.Tensor) -> None:
        """Start events where ``start`` (num_envs, num_fingers); the friction scales with the finger's ``curl``."""
        u = torch.rand((2,) + start.shape, device=start.device)
        low, high = self.duration_range
        self.remaining = torch.where(start, low + (high - low) * u[0], self.remaining)
        low, high = self.friction_range
        self.extra = torch.where(start, (low + (high - low) * u[1]) * curl, self.extra)
        self.stuck |= start

    def _write(self, container: ModuleContainer, changed: torch.Tensor) -> None:
        """Write base + stuck friction (or the springs) for the envs in ``changed``."""
        if not changed.any():
            return
        if self.hold in ("spring", "both"):
            self._spring_values()
            free = ~(self.stuck[:, self.finger_of_motor.clamp(min=0)] & self.motor_mask)
            self.spring.spring_constants_buf[:] = torch.where(changed[:, None], self.spring_k * free, self.spring.spring_constants_buf)
            self.spring.spring_preloads_buf[:] = torch.where(changed[:, None], self.spring_preload * free, self.spring.spring_preloads_buf)
            if self.hold == "spring":
                return
        extra = (self.extra * self.stuck)[:, self.finger_of_joint.clamp(min=0)] * self.joint_mask
        self.friction_buf[:] = self.base + extra
        self.set_mask[:] = changed
        container.gym.set_joint_properties(self.command)

    def reset(self, container: ModuleContainer) -> None:
        """New episodes start unstuck (or stuck with ``stuck_at_reset``); writes their friction (after
        randomize_joint_friction drew its part)."""
        reset_buf = container.get("reset_buf")
        if reset_buf is None or not reset_buf.any():
            return
        self.stuck[reset_buf] = False
        if self.hold in ("spring", "both"):
            self._spring_values()
            if self.spring_randomized:  # its new draw for the episode
                self.spring_k[reset_buf] = self.spring.spring_constants_buf[reset_buf]
                self.spring_preload[reset_buf] = self.spring.spring_preloads_buf[reset_buf]
        if self.stuck_at_reset > 0.0:
            curl = self.curl(container)
            p = self.stuck_at_reset * self.curriculum_factor * curl ** self.curl_power
            self._start((torch.rand_like(self.remaining) < p) & reset_buf.unsqueeze(1), curl)
        self._write(container, reset_buf.clone())

    def step(self, container: ModuleContainer) -> None:
        """Count down the events, start new ones, write the envs whose stuck fingers changed."""
        before = self.stuck.clone()
        self.remaining -= self.dt
        self.stuck &= self.remaining > 0.0
        rate = self.rate * self.curriculum_factor
        if rate > 0.0:
            curl = self.curl(container)
            p = rate * self.dt * curl ** self.curl_power
            self._start((torch.rand_like(self.remaining) < p) & ~self.stuck, curl)
        self._write(container, (self.stuck != before).any(dim=1))
