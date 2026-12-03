"""Reward sub-modules and manager."""

# Import generic reward modules so their @register_reward decorators run.
from create_rl.modules.rewards.action_oscillation_reward import (
    ActionOscillationReward,
)
from create_rl.modules.rewards.action_penalty_reward import (
    ActionPenaltyReward,
)
from create_rl.modules.rewards.action_smoothness_reward import (
    ActionSmoothnessReward,
)
from create_rl_vsim.modules.rewards.finger_curl_penalty_reward import (
    FingerCurlPenaltyReward,
)
from create_rl_vsim.modules.rewards.fingertip_contact_reward import (
    FingertipContactReward,
)
from create_rl_vsim.modules.rewards.goal_finger_tip_reward import (
    GoalFingerTipReward,
)
from create_rl_vsim.modules.rewards.goal_orientation_reward import (
    GoalOrientationReward,
)
from create_rl_vsim.modules.rewards.goal_position_reward import (
    GoalPositionReward,
)
from create_rl_vsim.modules.rewards.hand_to_object_distance_reward import (
    HandToObjectDistanceReward,
)
from create_rl_vsim.modules.rewards.spool_velocity_penalty_reward import (
    SpoolVelocityPenaltyReward,
)
from create_rl.modules.rewards.reward_base_module import RewardBaseModule
from create_rl.modules.rewards.reward_manager_module import (
    REWARD_REGISTRY,
    RewardManagerModule,
    register_reward,
)

__all__ = [
    "REWARD_REGISTRY",
    "ActionOscillationReward",
    "ActionPenaltyReward",
    "ActionSmoothnessReward",
    "FingerCurlPenaltyReward",
    "FingertipContactReward",
    "GoalFingerTipReward",
    "GoalOrientationReward",
    "GoalPositionReward",
    "HandToObjectDistanceReward",
    "RewardBaseModule",
    "RewardManagerModule",
    "SpoolVelocityPenaltyReward",
    "register_reward",
]
