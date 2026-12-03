"""Observation sub-modules and manager."""

# Import observation sub-modules so their @register_observation decorators run.
from create_rl_vsim.modules.observations.goal_finger_tip_observation import (
    GoalFingerTipObservation,
)
from create_rl_vsim.modules.observations.goal_state_observation import (
    GoalStateObservation,
)
from create_rl_vsim.modules.observations.motor_state_observation import (
    MotorActionObservation,
    MotorStateObservation,
    MotorTorquesObservation,
)
from create_rl_vsim.modules.observations.object_state_observation import (
    ObjectStateObservation,
)
from create_rl.modules.observations.observation_base_module import (
    ObservationBaseModule,
)
from create_rl.modules.observations.observation_manager_module import (
    OBSERVATION_REGISTRY,
    ObservationManagerModule,
    register_observation,
)
from create_rl_vsim.modules.observations.robot_state_observation import (
    RobotStateObservation,
)
from create_rl_vsim.modules.observations.spool_action_observation import (
    SpoolActionObservation,
)
from create_rl_vsim.modules.observations.spool_state_observation import (
    SpoolStateObservation,
)
from create_rl_vsim.modules.observations.spool_torques_observation import (
    SpoolTorquesObservation,
)

__all__ = [
    "OBSERVATION_REGISTRY",
    "GoalFingerTipObservation",
    "GoalStateObservation",
    "MotorActionObservation",
    "MotorStateObservation",
    "MotorTorquesObservation",
    "ObjectStateObservation",
    "ObservationBaseModule",
    "ObservationManagerModule",
    "RobotStateObservation",
    "SpoolActionObservation",
    "SpoolStateObservation",
    "SpoolTorquesObservation",
    "register_observation",
]
from create_rl_vsim.modules.observations.tracking_observation import TrackingObservation  # noqa: E402,F401
from create_rl_vsim.modules.observations.axis_turn_observation import AxisTurnObservation  # noqa: E402,F401
