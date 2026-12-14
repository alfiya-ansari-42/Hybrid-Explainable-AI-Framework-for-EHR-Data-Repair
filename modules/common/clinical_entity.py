"""
Clinical Entity Enumeration

Represents the clinical entity associated with a selected
EHR column.
"""

from enum import Enum


class ClinicalEntity(Enum):
    """
    Supported clinical entities.
    """

    AGE = "Age"

    GENDER = "Gender"

    ADMISSION = "Admission"

    DISCHARGE = "Discharge"

    DIAGNOSIS = "Diagnosis"

    MEDICATION = "Medication"

    LABORATORY = "Laboratory"

    VITAL_SIGN = "Vital Sign"

    DEMOGRAPHIC = "Demographic"

    PATIENT_IDENTIFIER = "Patient Identifier"

    DATE_TIME = "Date / Time"

    ADMINISTRATIVE = "Administrative"

    CLINICAL_OBSERVATION = "Clinical Observation"

    OTHER = "Other"

    UNKNOWN = "Unknown"

    @classmethod
    def values(cls):
        """
        Return all enum values.
        """

        return [
            entity.value
            for entity in cls
        ]

    @classmethod
    def has_value(
        cls,
        value: str,
    ) -> bool:
        """
        Check whether a value exists in the enumeration.
        """

        return value in cls.values()

    @classmethod
    def from_value(
        cls,
        value: str,
    ):
        """
        Convert string value to ClinicalEntity.

        Returns UNKNOWN if no match is found.
        """

        if value is None:
            return cls.UNKNOWN

        value = value.strip().lower()

        for entity in cls:

            if entity.value.lower() == value:
                return entity

        return cls.UNKNOWN

    def __str__(self):
        return self.value