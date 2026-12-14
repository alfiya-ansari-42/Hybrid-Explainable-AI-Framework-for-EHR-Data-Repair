"""
Automatic Execution

Executes the selected repair method without requiring
user confirmation.
"""

from typing import Callable

from modules.common.repair_result import RepairResult


class AutomaticExecution:
    """
    Executes repairs automatically.
    """

    @staticmethod
    def execute(
        repair_callable: Callable[[], RepairResult],
    ) -> RepairResult:
        """
        Execute the repair immediately.

        Parameters
        ----------
        repair_callable : Callable
            Function that performs the repair.

        Returns
        -------
        RepairResult
            Result of the repair.
        """

        return repair_callable()