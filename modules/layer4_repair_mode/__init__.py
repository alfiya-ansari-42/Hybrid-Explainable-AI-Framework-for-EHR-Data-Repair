"""
Layer 4: Repair Mode

Controls how the selected repair strategy is executed.

Supported execution modes
-------------------------
1. Fully Automated
2. Human-in-the-Loop
"""

from .automatic_execution import AutomaticExecution
from .human_in_loop import HumanInLoop
from .execution_controller import ExecutionController

__all__ = [
    "AutomaticExecution",
    "HumanInLoop",
    "ExecutionController",
]