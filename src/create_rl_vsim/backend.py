"""The vlearn (vsim) backend of create_rl_pipeline. Light on purpose: vlearn is imported only by ``env_class``."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from create_rl.backend import SimBackend


class VsimBackend(SimBackend):
    name = "vsim"
    sim_key = "create_rigid_vsim_envs"
    task_root = Path(__file__).resolve().parent / "envs"
    env_class_path = "create_rl_vsim.envs.modular_environment:VsimEnvironment"

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--vsim-path", type=str, help="vsim: override the robot VSIM file (create_robot.vsim_path)")

    def apply_env_overrides(self, env_config: dict[str, Any], args: argparse.Namespace, rendering: bool) -> None:
        # Single source of truth: --headless drives all rendering settings.
        sim = self.sim_config(env_config)
        sim["rendering"] = rendering
        sim["with_window"] = rendering
        sim["raise_exception"] = rendering
        render_cfg = env_config.setdefault("render", {})
        render_cfg["capped_step"] = rendering
        render_cfg["paused"] = False
        if getattr(args, "vsim_path", None) is not None:
            env_config.setdefault("create_robot", {})["vsim_path"] = args.vsim_path


BACKEND = VsimBackend()
