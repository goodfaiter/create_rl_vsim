"""goal_aligned_termination: success after the goal axis stays within the threshold for hold_sec."""

import math
from types import SimpleNamespace

import torch

from optimal_morphology_rl.envs.adapt_cube.terminations import goal_aligned_termination as gat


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

