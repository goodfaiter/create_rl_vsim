"""Termination sub-modules and manager."""

# Import generic termination modules so their @register_termination decorators run.
from create_rl_vsim.modules.terminations.bounds_termination import (
    BoundsTermination,
)
from create_rl_vsim.modules.terminations.drop_termination import DropTermination
from create_rl.modules.terminations.progress_module import ProgressModule
from create_rl.modules.terminations.termination_base_module import (
    TERMINATION_REGISTRY,
    TerminationBaseModule,
    register_termination,
)
from create_rl.modules.terminations.termination_manager_module import (
    TerminationManagerModule,
)

__all__ = [
    "TerminationBaseModule",
    "TerminationManagerModule",
    "register_termination",
    "TERMINATION_REGISTRY",
    "DropTermination",
    "BoundsTermination",
    "ProgressModule",
]
