"""Environment modules and module manager."""

# Import modules so their @register_module decorators execute.
# Import environment-specific reward/termination modules so their decorators
# register even when only the module registry is imported.
from create_rl_vsim.envs.hand_cube import rewards as _hand_cube_rewards
from create_rl_vsim.envs.hand_cube import terminations as _hand_cube_terminations
from create_rl_vsim.modules.antagonistic_spring_module import AntagonisticSpring
from create_rl_vsim.modules.apply_control import (
    ApplyMotorForcesModule,
    ApplyRootForcesModule,
    ApplyRootVelocityModule,
    ApplyTendonForcesModule,
)
from create_rl.modules.base_module import BaseModule
from create_rl_vsim.modules.camera_recorder_module import CameraRecorderModule
from create_rl_vsim.modules.color_articulation_links_module import (
    ColorArticulationLinksModule,
)
from create_rl_vsim.modules.create_contacts_module import CreateContactsModule
from create_rl_vsim.modules.create_force_sensor_module import CreateForceSensorModule
from create_rl_vsim.modules.create_kinematic_sensor_module import CreateKinematicSensorModule
from create_rl_vsim.modules.create_objects_module import CreateObjectsModule
from create_rl_vsim.modules.create_rigid_vsim_envs import CreateRigidVsimEnvs
from create_rl_vsim.modules.create_robot_module import RobotModule
from create_rl_vsim.modules.create_motor_module import CreateMotorModule
from create_rl_vsim.modules.create_spool_module import CreateSpoolModule
from create_rl_vsim.modules.update_motor_module import UpdateMotorModule
from create_rl_vsim.modules.update_motor_target_module import UpdateMotorTargetModule
from create_rl_vsim.modules.update_spool_module import UpdateSpoolModule
from create_rl_vsim.modules.update_spool_target_module import UpdateSpoolTargetModule
from create_rl_vsim.modules.update_kinematics_module import UpdateKinematicsModule
from create_rl_vsim.modules.external_force_module import ExternalForceModule
from create_rl_vsim.modules.goal_pose_module import GoalPoseModule
from create_rl_vsim.modules.goal_roll_schedule_module import GoalRollScheduleModule
from create_rl_vsim.modules.object_camera_module import ObjectCameraModule
from create_rl_vsim.modules.gravity_compensation_module import GravityCompensationModule
from create_rl.modules.module_container import ModuleContainer
from create_rl.modules.module_manager import (
    DEFAULT_REGISTRY,
    ModuleManager,
    register_module,
)
from create_rl_vsim.modules.object_control_module import ObjectControlModule

# Observation sub-modules and manager.
from create_rl_vsim.modules.observations import (
    OBSERVATION_REGISTRY,
    GoalStateObservation,
    ObjectStateObservation,
    ObservationBaseModule,
    ObservationManagerModule,
    RobotStateObservation,
    register_observation,
)
from create_rl.modules.process_fixed_actions_module import (
    ProcessFixedActionsModule,
)
from create_rl_vsim.modules.process_variable_actions_module import (
    ProcessVariableActionsModule,
)
from create_rl_vsim.modules.randomize_joint_friction_module import RandomizeJointFrictionModule
from create_rl_vsim.modules.randomize_link_inertia_module import RandomizeLinkInertiaModule
from create_rl_vsim.modules.finger_stuck_module import FingerStuckModule
from create_rl_vsim.modules.randomize_antagonistic_springs_module import RandomizeAntagonisticSpringsModule
from create_rl_vsim.modules.randomize_m5_module import RandomizeM5Module
from create_rl_vsim.modules.randomize_object_module import RandomizeObjectModule
from create_rl_vsim.modules.randomize_robot_friction_module import RandomizeRobotFrictionModule
from create_rl_vsim.modules.randomize_spool_velocity_module import RandomizeSpoolVelocityModule
from create_rl_vsim.modules.randomize_spool_module import RandomizeSpoolModule
from create_rl_vsim.modules.rewards import (
    REWARD_REGISTRY,
    RewardBaseModule,
    RewardManagerModule,
    register_reward,
)
from create_rl.modules.reset_envs_module import ResetEnvsModule
from create_rl_vsim.modules.rigid_tendons_module import RigidTendons
from create_rl_vsim.modules.robot_control import (
    RobotControlFloatingHandModule,
    RobotControlMotorsModule,
    RobotControlTendonsModule,
)
from create_rl_vsim.modules.terminations import (
    TERMINATION_REGISTRY,
    TerminationBaseModule,
    TerminationManagerModule,
    register_termination,
)
from create_rl_vsim.modules.update_contacts_module import UpdateContactsModule
from create_rl_vsim.modules.update_force_sensors_module import UpdateForceSensorsModule
from create_rl_vsim.modules.update_kinematic_sensor_module import UpdateKinematicSensorModule
from create_rl_vsim.modules.update_objects_module import UpdateObjectsModule
from create_rl_vsim.modules.update_robot_module import UpdateRobotModule
from create_rl_vsim.modules.visualization.goal_visualization_module import (
    GoalVisualizationModule,
)
from create_rl_vsim.modules.visualization.interactive_slider_control_module import (
    InteractiveSliderControlModule,
)
from create_rl_vsim.modules.visualization.render_module import RenderModule
from create_rl_vsim.modules.visualization.force_plot_module import ForcePlotModule
from create_rl_vsim.modules.visualization.spool_plot_module import SpoolPlotModule

__all__ = [
    "DEFAULT_REGISTRY",
    "OBSERVATION_REGISTRY",
    "REWARD_REGISTRY",
    "TERMINATION_REGISTRY",
    "AntagonisticSpring",
    "ApplyMotorForcesModule",
    "ApplyRootForcesModule",
    "ApplyRootVelocityModule",
    "ApplyTendonForcesModule",
    "BaseModule",
    "CameraRecorderModule",
    "ColorArticulationLinksModule",
    "CreateContactsModule",
    "CreateForceSensorModule",
    "CreateKinematicSensorModule",
    "CreateObjectsModule",
    "CreateRigidVsimEnvs",
    "CreateMotorModule",
    "CreateSpoolModule",
    "UpdateMotorModule",
    "UpdateMotorTargetModule",
    "UpdateSpoolModule",
    "UpdateSpoolTargetModule",
    "UpdateKinematicsModule",
    "ExternalForceModule",
    "GoalPoseModule",
    "GoalRollScheduleModule",
    "ObjectCameraModule",
    "GoalStateObservation",
    "GoalVisualizationModule",
    "GravityCompensationModule",
    "InteractiveSliderControlModule",
    "ModuleContainer",
    "ModuleManager",
    "ObjectControlModule",
    "ObjectStateObservation",
    "ObservationBaseModule",
    "ObservationManagerModule",
    "ProcessFixedActionsModule",
    "ProcessVariableActionsModule",
    "RandomizeJointFrictionModule",
    "RandomizeLinkInertiaModule",
    "RandomizeAntagonisticSpringsModule",
    "RandomizeM5Module",
    "RandomizeObjectModule",
    "RandomizeRobotFrictionModule",
    "RandomizeSpoolVelocityModule",
    "RandomizeSpoolModule",
    "RenderModule",
    "ResetEnvsModule",
    "ForcePlotModule",
    "SpoolPlotModule",
    "RewardBaseModule",
    "RewardManagerModule",
    "RigidTendons",
    "RobotControlFloatingHandModule",
    "RobotControlMotorsModule",
    "RobotControlTendonsModule",
    "RobotModule",
    "RobotStateObservation",
    "TerminationBaseModule",
    "TerminationManagerModule",
    "UpdateContactsModule",
    "UpdateForceSensorsModule",
    "UpdateKinematicSensorModule",
    "UpdateObjectsModule",
    "UpdateRobotModule",
    "register_module",
    "register_observation",
    "register_reward",
    "register_termination",
]
