"""goal_pose goal_order 'cycle': table orientations in order, env k starting at entry k."""

from types import SimpleNamespace

import torch

from optimal_morphology_rl.modules.goal_pose_module import GoalPoseModule, z_axis_quaternions


def test_cycle_goes_through_the_table_in_order() -> None:
    n = 2
    container = SimpleNamespace(total_num_envs=n, device="cpu")
    module = GoalPoseModule({"goal_orientation": "z_axes", "goal_order": "cycle", "types": {"discrete": {}}})
    module._allocate(container)
    table = z_axis_quaternions()
    discrete = module.goal_types["discrete"]
    everyone = torch.ones(n, dtype=torch.bool)
    for k in range(12):
        discrete.resample(container, everyone)
        discrete.resample(container, everyone)  # a second reset without a step in between keeps the entry
        assert torch.allclose(container.goal_orientation_in_goal_frame[0], table[k % 6])
        assert torch.allclose(container.goal_orientation_in_goal_frame[1], table[(k + 1) % 6])
        discrete.mark_stepped(everyone)
    discrete.resample(container, torch.tensor([True, False]))  # only env 0 advances
    assert torch.allclose(container.goal_orientation_in_goal_frame[0], table[0])
    assert torch.allclose(container.goal_orientation_in_goal_frame[1], table[(11 + 1) % 6])
