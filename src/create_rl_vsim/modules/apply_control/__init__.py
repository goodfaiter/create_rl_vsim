"""Apply modules: apply the computed robot controls via vlearn gym commands."""

from create_rl_vsim.modules.apply_control.apply_m5_forces_module import ApplyM5ForcesModule
from create_rl_vsim.modules.apply_control.apply_motor_forces_module import ApplyMotorForcesModule
from create_rl_vsim.modules.apply_control.apply_motor_servo_module import ApplyMotorServoModule
from create_rl_vsim.modules.apply_control.apply_root_forces_module import ApplyRootForcesModule
from create_rl_vsim.modules.apply_control.apply_root_velocity_module import ApplyRootVelocityModule
from create_rl_vsim.modules.apply_control.apply_tendon_forces_module import ApplyTendonForcesModule

__all__ = [
    "ApplyM5ForcesModule",
    "ApplyMotorForcesModule",
    "ApplyMotorServoModule",
    "ApplyRootForcesModule",
    "ApplyRootVelocityModule",
    "ApplyTendonForcesModule",
]
