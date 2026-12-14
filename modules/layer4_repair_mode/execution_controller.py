"""
Execution Controller

Controls how the recommended repair method is executed.

Supported modes
---------------
1. Fully Automated
2. Human-in-the-Loop
"""

from typing import Callable, Optional

from modules.common.repair_result import RepairResult

from .automatic_execution import AutomaticExecution
from .human_in_loop import HumanInLoop


class ExecutionController:
    """
    Controls the repair execution mode.
    """

    AUTOMATIC = "Fully Automated"

    HUMAN_IN_LOOP = "Human-in-the-Loop"

    @staticmethod
    def execute(
        repair_callable: Callable[[], RepairResult],
    ) -> Optional[RepairResult]:
        """
        Execute the repair using the user's preferred
        execution mode.

        Parameters
        ----------
        repair_callable : Callable
            Function that performs the repair.

        Returns
        -------
        Optional[RepairResult]
            Repair result if executed, otherwise None.
        """

        print("\nSelect Repair Execution Mode")
        print("1. Fully Automated")
        print("2. Human-in-the-Loop")

        while True:

            choice = input(
                "\nEnter your choice (1 or 2): "
            ).strip()

            if choice == "1":
                return AutomaticExecution.execute(
                    repair_callable
                )

            if choice == "2":
                return HumanInLoop.execute(
                    repair_callable
                )

            print(
                "Invalid choice. Please enter 1 or 2."
            )

    @staticmethod
    def get_execution_mode() -> str:
        """
        Ask the user which execution mode should be used.

        Returns
        -------
        str
            Selected execution mode.
        """

        print("\nSelect Repair Execution Mode")
        print("1. Fully Automated")
        print("2. Human-in-the-Loop")

        while True:

            choice = input(
                "\nEnter your choice (1 or 2): "
            ).strip()

            if choice == "1":
                return ExecutionController.AUTOMATIC

            if choice == "2":
                return ExecutionController.HUMAN_IN_LOOP

            print(
                "Invalid choice. Please enter 1 or 2."
            )