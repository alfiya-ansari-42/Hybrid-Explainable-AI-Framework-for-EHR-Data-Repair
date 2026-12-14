"""
Validation Result

Represents the outcome of dataset validation.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class ValidationResult:
    """
    Stores the result of dataset validation.
    """

    is_valid: bool

    errors: List[str] = field(
        default_factory=list
    )

    warnings: List[str] = field(
        default_factory=list
    )

    def add_error(
        self,
        message: str,
    ) -> None:
        """
        Add a validation error.
        """

        self.errors.append(message)
        self.is_valid = False

    def add_warning(
        self,
        message: str,
    ) -> None:
        """
        Add a validation warning.
        """

        self.warnings.append(message)

    @property
    def has_errors(self) -> bool:
        """
        Returns True if validation contains errors.
        """

        return len(self.errors) > 0

    @property
    def has_warnings(self) -> bool:
        """
        Returns True if validation contains warnings.
        """

        return len(self.warnings) > 0

    def summary(self) -> dict:
        """
        Return a summary of the validation result.
        """

        return {
            "is_valid": self.is_valid,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "errors": self.errors,
            "warnings": self.warnings,
        }

    def __str__(self) -> str:

        return (
            f"ValidationResult("
            f"is_valid={self.is_valid}, "
            f"errors={len(self.errors)}, "
            f"warnings={len(self.warnings)})"
        )