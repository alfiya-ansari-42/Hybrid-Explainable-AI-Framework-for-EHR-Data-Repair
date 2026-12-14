"""
Human-in-the-Loop Execution

Requests user confirmation before executing the
recommended repair method.
"""

from typing import Callable, Optional

from modules.common.repair_result import RepairResult


class HumanInLoop:
    """
    Executes repairs only after user approval.
    """

    @staticmethod
    def execute(
        repair_callable: Callable[[], RepairResult],
    ) -> Optional[RepairResult]:
        """
        Ask the user whether the repair should be applied.

        Parameters
        ----------
        repair_callable : Callable
            Function that performs the repair.

        Returns
        -------
        Optional[RepairResult]
            Repair result if approved, otherwise None.
        """

        while True:

            choice = input(
                "\nApply this repair? (Y/N): "
            ).strip().upper()

            if choice == "Y":
                return repair_callable()

            if choice == "N":
                print(
                    "\nRepair cancelled by the user."
                )
                return None

            print(
                "Invalid input. Please enter Y or N."
            )