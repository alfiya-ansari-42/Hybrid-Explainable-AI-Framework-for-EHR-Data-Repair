from typing import Literal

from pydantic import BaseModel


class ExecutionRequest(BaseModel):
    """
    Request model for selecting the execution mode
    of the current repair operation.

    Supported execution modes:
        - human: Human-in-the-Loop
        - automatic: Fully Automated
        - direct: Direct Automated Resolution
    """

    execution_mode: Literal[
        "human",
        "automatic",
        "direct",
    ]