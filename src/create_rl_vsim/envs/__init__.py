"""Environment implementations."""

import create_rl_vsim.modules  # noqa: F401  # registers the vsim modules
from create_rl_vsim.envs.modular_environment import VsimEnvironment

# Import task packages so their reward/termination decorators register.
from create_rl_vsim.envs import adapt_cube_flip
from create_rl_vsim.envs import adapt_cube_motor
from create_rl_vsim.envs import adapt_finger
from create_rl_vsim.envs import adapt_force
from create_rl_vsim.envs import adapt_force_moving
from create_rl_vsim.envs import adapt_object_grasp
from create_rl_vsim.envs import adapt_hand
from create_rl_vsim.envs import hand_button
from create_rl_vsim.envs import hand_button_difficult
from create_rl_vsim.envs import hand_cube
from create_rl_vsim.envs import hand_drawer
from create_rl_vsim.envs import hand_tomato
from create_rl_vsim.envs import hand_tomato_extreme

__all__ = ["VsimEnvironment"]
