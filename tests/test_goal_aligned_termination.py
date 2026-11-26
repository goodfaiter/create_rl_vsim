"""goal_aligned_termination: success after the goal axis stays within the threshold for hold_sec."""

import math
from types import SimpleNamespace

import torch

from optimal_morphology_rl.envs.adapt_cube_flip.terminations import goal_aligned_termination as gat


def _quat_about_x(deg: float) -> list[float]:
    h = math.radians(deg) / 2
    return [math.sin(h), 0.0, 0.0, math.cos(h)]  # (x, y, z, w)


def test_success_after_hold(monkeypatch) -> None:
    n = 3
    container = SimpleNamespace(reward_object=SimpleNamespace(name="cube"), control_dt=0.05, total_num_envs=n, device="cpu")
    env = SimpleNamespace(module_manager=SimpleNamespace(container=container), term_buf=torch.zeros(n, dtype=torch.bool), rew_buf=torch.zeros(n))
    tilts = torch.tensor([_quat_about_x(2.0), _quat_about_x(8.0), _quat_about_x(4.0)])
    sensor = SimpleNamespace(quat_sensor_to_world=tilts)
    monkeypatch.setattr(gat, "find_kinematic_sensor", lambda c, name: sensor)
    goal = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).expand(n, 4)
    monkeypatch.setattr(gat, "goal_in_env_frame", lambda c: (None, goal))

    term = gat.GoalAlignedTermination({"axis": "z", "threshold_deg": 5.0, "hold_sec": 1.0, "reward_scale": 100.0})
    term.post_finalize(container)
    assert term.hold_steps == 20
    for step in range(20):
        if step == 10:  # env 2 slips out once: its hold restarts
            sensor.quat_sensor_to_world = torch.tensor([_quat_about_x(2.0), _quat_about_x(8.0), _quat_about_x(6.0)])
        elif step == 11:
            sensor.quat_sensor_to_world = tilts
        env.term_buf[:] = False
        env.rew_buf[:] = 0.0
        term.compute(env)
        if step < 19:
            assert not env.term_buf.any()
    assert env.term_buf.tolist() == [True, False, False]
    assert env.rew_buf.tolist() == [100.0, 0.0, 0.0]
    term.reset(SimpleNamespace(get=lambda k: torch.tensor([True, False, False])))
    assert term.aligned_steps.tolist() == [0, 0, 9]



def test_next_goal_rolls_goal_and_continues(monkeypatch) -> None:
    from vlearn.torch_utils.torch_jit_utils import quat_rotate

    n = 2
    goal = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(n, 1)
    container = SimpleNamespace(
        reward_object=SimpleNamespace(name="cube"), control_dt=0.05, total_num_envs=n, device="cpu",
        goal_orientation_in_goal_frame=goal,
    )
    env = SimpleNamespace(
        module_manager=SimpleNamespace(container=container), term_buf=torch.zeros(n, dtype=torch.bool), rew_buf=torch.zeros(n),
        info={"rewards": {}},
    )
    sensor = SimpleNamespace(quat_sensor_to_world=torch.tensor([_quat_about_x(2.0), _quat_about_x(30.0)]))
    monkeypatch.setattr(gat, "find_kinematic_sensor", lambda c, name: sensor)
    monkeypatch.setattr(gat, "goal_in_env_frame", lambda c: (None, container.goal_orientation_in_goal_frame))

    term = gat.GoalAlignedTermination({"axis": "z", "threshold_deg": 5.0, "hold_sec": 0.1, "reward_scale": 300.0, "on_success": "next_goal"})
    term.post_finalize(container)
    for _ in range(term.hold_steps):
        env.rew_buf[:] = 0.0
        term.compute(env)
    assert not env.term_buf.any()
    assert env.rew_buf.tolist() == [300.0, 0.0]
    z = torch.tensor([[0.0, 0.0, 1.0]]).repeat(n, 1)
    goal_z = quat_rotate(container.goal_orientation_in_goal_frame, z)
    assert abs(goal_z[0, 2].item()) < 1e-5 and abs(goal_z[0].abs().max().item() - 1.0) < 1e-5  # rolled: z now sideways
    assert goal_z[1].tolist() == [0.0, 0.0, 1.0]
    assert term.aligned_steps[0].item() == 0 and term.goals_reached.tolist() == [1, 0]
    term.log_end_rate(env, torch.tensor([True, True]))
    assert env.info["rewards"]["success_rate"] == 0.5 and env.info["rewards"]["goals_per_episode"] == 0.5
