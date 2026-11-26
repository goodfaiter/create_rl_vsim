"""goal_orientation 'adjacent_to_object' with a 'z_axes' spawn: the goal z axis is perpendicular to the spawned one."""

from types import SimpleNamespace

import torch
from vlearn.torch_utils.torch_jit_utils import quat_rotate

from optimal_morphology_rl.modules.goal_pose_module import GoalPoseModule, z_axis_quaternions


def test_goal_is_one_roll_from_spawn() -> None:
    torch.manual_seed(0)
    n = 600
    table = z_axis_quaternions()
    spawn = table[torch.arange(n) % 6]
    buf = torch.zeros(n, 7)
    buf[:, :4] = spawn
    container = SimpleNamespace(total_num_envs=n, device="cpu", reward_object=SimpleNamespace(set_trans_object_to_world_buf=buf))
    module = GoalPoseModule({"goal_orientation": "adjacent_to_object", "types": {"discrete": {}}})
    module._allocate(container)
    module.goal_types["discrete"].resample(container, torch.ones(n, dtype=torch.bool))

    z = torch.tensor([0.0, 0.0, 1.0]).expand(n, 3)
    spawn_z = quat_rotate(spawn, z)
    goal_z = quat_rotate(container.goal_orientation_in_goal_frame, z)
    assert torch.allclose(torch.sum(spawn_z * goal_z, dim=-1), torch.zeros(n), atol=1e-5)  # always 90 deg away
    # the goal z axis is a signed world axis, and every spawn axis reaches all 4 perpendicular ones
    assert torch.allclose(goal_z.abs().max(dim=-1).values, torch.ones(n), atol=1e-5)
    for k in range(6):
        reached = {tuple(v) for v in goal_z[torch.arange(n) % 6 == k].round().int().tolist()}
        assert len(reached) == 4
