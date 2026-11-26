"""goal_roll_schedule: the goal rolls one face over every period_sec, the counter restarts on reset."""

from types import SimpleNamespace

import torch
from vlearn.torch_utils.torch_jit_utils import quat_rotate

from optimal_morphology_rl.modules.goal_roll_schedule_module import GoalRollScheduleModule


def test_rolls_every_period() -> None:
    n = 2
    goal = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(n, 1)
    container = SimpleNamespace(control_dt=0.05, total_num_envs=n, device="cpu", goal_orientation_in_goal_frame=goal,
                                get=lambda k: torch.tensor([False, True]))
    module = GoalRollScheduleModule({"period_sec": 0.5})
    module.post_finalize(container)
    assert module.period_steps == 10
    z = torch.tensor([[0.0, 0.0, 1.0]]).repeat(n, 1)
    for k in range(10):
        if k == 5:
            module.reset(container)  # env 1 restarts its episode
        module.step(container)
        if k < 9:
            assert torch.allclose(quat_rotate(goal, z), z)
    goal_z = quat_rotate(goal, z)
    assert abs(goal_z[0, 2].item()) < 1e-5 and abs(goal_z[0].abs().max().item() - 1.0) < 1e-5  # env 0 rolled
    assert torch.allclose(goal_z[1], z[1])  # env 1: 5 steps since its reset
    assert module.steps.tolist() == [0, 5]
