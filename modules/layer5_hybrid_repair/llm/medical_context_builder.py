"""
Medical Context Builder

Evidence-based contextual retrieval for LLM-based repair
of clinically meaningful EHR/eMAR data.

Architecture:

    target row
        ↓
    identify relevant columns
        ↓
    same-patient context
        ↓
    same-admission context
        ↓
    identifier-linked context
        ↓
    temporally related context
        ↓
    contextual evidence
        ↓
    LLM Repair layer

Important:
    - This module ONLY retrieves contextual evidence.
    - It NEVER performs imputation.
    - It NEVER changes the dataset.
    - It NEVER decides the replacement value.
    - The original target value is always preserved.
    - Context selection is column-aware but also
      supports previously unseen medical columns.
    - Evidence records include provenance metadata so the
      LLM can explain why a proposed value was selected.
    - No single identifier is allowed to dominate contextual
      retrieval merely because it is shared by many records.
"""


from typing import Any, Dict, List
import re

import pandas as pd


# ============================================================
# COLUMN-SPECIFIC MEDICAL CONTEXT RULES
# ============================================================

MEDICAL_CONTEXT_RULES: Dict[str, List[str]] = {

    # --------------------------------------------------------
    # Medication / eMAR
    # --------------------------------------------------------

    "medication": [
        "subject_id",
        "patient_id",
        "hadm_id",
        "emar_id",
        "emar_seq",
        "poe_id",
        "pharmacy_id",
        "enter_provider_id",
        "event_txt",
        "charttime",
        "scheduletime",
        "storetime",
        "dose",
        "dosage",
        "dose_unit",
        "unit",
        "route",
        "frequency",
        "status",
    ],

    "event_txt": [
        "subject_id",
        "patient_id",
        "hadm_id",
        "emar_id",
        "emar_seq",
        "poe_id",
        "pharmacy_id",
        "medication",
        "charttime",
        "scheduletime",
        "storetime",
        "dose",
        "dosage",
        "unit",
        "route",
        "frequency",
        "status",
    ],

    "dose": [
        "subject_id",
        "patient_id",
        "hadm_id",
        "emar_id",
        "emar_seq",
        "poe_id",
        "pharmacy_id",
        "medication",
        "event_txt",
        "dosage",
        "unit",
        "dose_unit",
        "route",
        "frequency",
        "charttime",
        "scheduletime",
        "storetime",
    ],

    "dosage": [
        "subject_id",
        "patient_id",
        "hadm_id",
        "emar_id",
        "emar_seq",
        "poe_id",
        "pharmacy_id",
        "medication",
        "event_txt",
        "dose",
        "unit",
        "dose_unit",
        "route",
        "frequency",
        "charttime",
        "scheduletime",
        "storetime",
    ],

    "unit": [
        "subject_id",
        "patient_id",
        "hadm_id",
        "emar_id",
        "emar_seq",
        "poe_id",
        "pharmacy_id",
        "medication",
        "event_txt",
        "dose",
        "dosage",
        "dose_unit",
        "charttime",
        "scheduletime",
        "storetime",
    ],

    "dose_unit": [
        "subject_id",
        "patient_id",
        "hadm_id",
        "emar_id",
        "emar_seq",
        "poe_id",
        "pharmacy_id",
        "medication",
        "event_txt",
        "dose",
        "dosage",
        "unit",
        "charttime",
        "scheduletime",
        "storetime",
    ],

    "charttime": [
        "subject_id",
        "patient_id",
        "hadm_id",
        "emar_id",
        "emar_seq",
        "poe_id",
        "pharmacy_id",
        "medication",
        "event_txt",
        "dose",
        "dosage",
        "unit",
        "scheduletime",
        "storetime",
    ],

    "scheduletime": [
        "subject_id",
        "patient_id",
        "hadm_id",
        "emar_id",
        "emar_seq",
        "poe_id",
        "pharmacy_id",
        "medication",
        "event_txt",
        "dose",
        "dosage",
        "unit",
        "charttime",
        "storetime",
    ],

    "storetime": [
        "subject_id",
        "patient_id",
        "hadm_id",
        "emar_id",
        "emar_seq",
        "poe_id",
        "pharmacy_id",
        "enter_provider_id",
        "medication",
        "event_txt",
        "dose",
        "dosage",
        "unit",
        "charttime",
        "scheduletime",
    ],

    # --------------------------------------------------------
    # Diagnosis / Procedure / Clinical Events
    # --------------------------------------------------------

    "diagnosis": [
        "subject_id",
        "patient_id",
        "hadm_id",
        "admission_id",
        "encounter_id",
        "admission_date",
        "admit_time",
        "discharge_date",
        "discharge_time",
        "procedure",
        "medication",
        "clinical_event",
        "event_time",
        "charttime",
    ],

    "procedure": [
        "subject_id",
        "patient_id",
        "hadm_id",
        "admission_id",
        "encounter_id",
        "admission_date",
        "admit_time",
        "discharge_date",
        "discharge_time",
        "diagnosis",
        "medication",
        "clinical_event",
        "event_time",
        "charttime",
    ],

    "clinical_event": [
        "subject_id",
        "patient_id",
        "hadm_id",
        "encounter_id",
        "diagnosis",
        "procedure",
        "medication",
        "event_time",
        "charttime",
    ],

    # --------------------------------------------------------
    # Vital Signs / Measurements
    # --------------------------------------------------------

    "blood_pressure": [
        "subject_id",
        "patient_id",
        "hadm_id",
        "encounter_id",
        "charttime",
        "measurement_time",
        "systolic",
        "diastolic",
        "unit",
        "diagnosis",
    ],

    "heart_rate": [
        "subject_id",
        "patient_id",
        "hadm_id",
        "encounter_id",
        "charttime",
        "measurement_time",
        "heart_rate",
        "pulse",
        "unit",
        "diagnosis",
    ],

    "temperature": [
        "subject_id",
        "patient_id",
        "hadm_id",
        "encounter_id",
        "charttime",
        "measurement_time",
        "temperature",
        "unit",
        "diagnosis",
    ],

    "glucose": [
        "subject_id",
        "patient_id",
        "hadm_id",
        "encounter_id",
        "charttime",
        "measurement_time",
        "glucose",
        "unit",
        "diagnosis",
    ],

    "creatinine": [
        "subject_id",
        "patient_id",
        "hadm_id",
        "encounter_id",
        "charttime",
        "measurement_time",
        "creatinine",
        "unit",
        "diagnosis",
    ],

    "hemoglobin": [
        "subject_id",
        "patient_id",
        "hadm_id",
        "encounter_id",
        "charttime",
        "measurement_time",
        "hemoglobin",
        "unit",
        "diagnosis",
    ],
}


# ============================================================
# GENERIC MEDICAL KEYWORDS
# ============================================================

MEDICAL_KEYWORDS = (
    "medication",
    "medicine",
    "drug",
    "dose",
    "dosage",
    "dose_unit",
    "unit",
    "route",
    "frequency",
    "diagnosis",
    "procedure",
    "clinical",
    "event",
    "symptom",
    "treatment",
    "therapy",
    "lab",
    "laboratory",
    "result",
    "measurement",
    "blood",
    "pressure",
    "heart",
    "pulse",
    "temperature",
    "glucose",
    "creatinine",
    "hemoglobin",
    "oxygen",
    "spo2",
    "saturation",
    "respiratory",
    "respiration",
    "weight",
    "height",
    "bmi",
    "pain",
    "allergy",
    "condition",
    "disease",
    "diagnostic",
    "specimen",
    "culture",
    "imaging",
    "radiology",
    "pathology",
    "clinical_note",
    "note",
    "order",
    "prescription",
    "status",
)


class MedicalContextBuilder:
    """
    Builds contextual evidence for one target row at a time.

    The builder supports both:

        1. Explicit column-specific medical rules.
        2. Generic dynamic medical-column detection.

    Therefore, a newly encountered medical column does not
    automatically require a new hard-coded rule.

    No repair or imputation is performed here.
    """

    # ========================================================
    # IDENTIFIER COLUMNS
    # ========================================================

    ID_COLUMNS = (
        "subject_id",
        "patient_id",
        "hadm_id",
        "admission_id",
        "encounter_id",
        "visit_id",
        "emar_id",
        "emar_seq",
        "poe_id",
        "pharmacy_id",
        "enter_provider_id",
        "order_id",
        "procedure_id",
        "specimen_id",
        "lab_id",
        "record_id",
        "event_id",
    )

    # ========================================================
    # TEMPORAL COLUMNS
    # ========================================================

    TIME_COLUMNS = (
        "charttime",
        "scheduletime",
        "storetime",
        "admission_date",
        "discharge_date",
        "admit_time",
        "discharge_time",
        "measurement_time",
        "event_time",
        "order_time",
        "start_time",
        "end_time",
        "timestamp",
        "datetime",
        "date",
        "time",
    )

    # ========================================================
    # CONTEXT LIMITS
    # ========================================================

    MAX_RELATED_RECORDS = 12
    MAX_TEMPORAL_RECORDS = 8
    MAX_CONTEXT_COLUMNS = 30

    # Keep the evidence compact enough for the LLM while retaining
    # enough surrounding records to establish a defensible pattern.
    MAX_SAME_PATIENT_RECORDS = 12
    MAX_SAME_ADMISSION_RECORDS = 12
    MAX_LINKED_RECORDS = 10

    # Identifiers such as provider_id or pharmacy_id can connect many
    # unrelated patients. They are therefore treated as secondary
    # relationships rather than being allowed to dominate context.
    PRIMARY_ID_COLUMNS = (
        # Order-level identifiers come first so an exact eMAR medication
        # order is retained as explicit provenance before broader patient/
        # admission identifiers can claim the same record.
        "poe_id",
        "order_id",
        "emar_id",
        "emar_seq",
        "subject_id",
        "patient_id",
        "hadm_id",
        "admission_id",
        "encounter_id",
        "visit_id",
    )

    SECONDARY_ID_COLUMNS = (
        "pharmacy_id",
        "enter_provider_id",
        "provider_id",
    )

    # ========================================================
    # PUBLIC BUILD METHOD
    # ========================================================

    @classmethod
    def build(
        cls,
        dataframe: pd.DataFrame,
        assessment,
        target_row: Any = None,
    ) -> Dict[str, Any]:
        """
        Build contextual evidence for one target row.

        Parameters
        ----------
        dataframe:
            Current dataset.

        assessment:
            AssessmentResult containing the detected error,
            target column and affected-row metadata.

        target_row:
            Explicit dataframe index to process.

        Returns
        -------
        Dict[str, Any]
            Structured contextual evidence.

        Important:
            This method NEVER modifies the dataframe.
        """

        column = getattr(
            assessment,
            "column_name",
            "",
        )

        # ----------------------------------------------------
        # Validate target column
        # ----------------------------------------------------

        if column not in dataframe.columns:

            return cls._empty_context(
                status="COLUMN_NOT_FOUND",
                column=column,
                target_row=target_row,
            )

        # ----------------------------------------------------
        # Determine target row
        # ----------------------------------------------------

        if target_row is None:

            error_rows = cls._get_error_rows(
                assessment,
                dataframe,
            )

            if error_rows:

                target_row = error_rows[0]

            else:

                try:

                    missing_rows = (
                        dataframe.index[
                            dataframe[column].isna()
                        ].tolist()
                    )

                except Exception:

                    missing_rows = []

                target_row = (
                    missing_rows[0]
                    if missing_rows
                    else (
                        dataframe.index[0]
                        if len(dataframe.index) > 0
                        else None
                    )
                )

        # ----------------------------------------------------
        # Validate target row
        # ----------------------------------------------------

        if target_row is None:

            return cls._empty_context(
                status="TARGET_ROW_NOT_FOUND",
                column=column,
                target_row=None,
            )

        if target_row not in dataframe.index:

            return cls._empty_context(
                status="TARGET_ROW_NOT_FOUND",
                column=column,
                target_row=target_row,
            )

        # ----------------------------------------------------
        # Select relevant context columns
        # ----------------------------------------------------

        related_columns = cls._select_related_columns(
            dataframe=dataframe,
            target_column=column,
        )

        # Preserve the user's explicitly selected grouping identifier as
        # contextual evidence. It is never treated as a repair target and
        # does not imply that records sharing the identifier must have equal
        # values.
        assessment_metadata = getattr(assessment, "metadata", {}) or {}
        grouping_column = None
        for metadata_key in (
            "grouping_column",
            "selected_grouping_column",
            "group_column",
            "grouping_identifier",
        ):
            candidate = assessment_metadata.get(metadata_key)
            if (
                isinstance(candidate, str)
                and candidate in dataframe.columns
                and candidate != column
            ):
                grouping_column = candidate
                break

        if grouping_column and grouping_column not in related_columns:
            related_columns.insert(1 if related_columns else 0, grouping_column)
            related_columns = related_columns[: cls.MAX_CONTEXT_COLUMNS]

        # ----------------------------------------------------
        # Preserve target record
        # ----------------------------------------------------

        # The target row is the PRIMARY semantic evidence source.
        # Related-record context remains compact, but the target row
        # is serialized with every populated attribute.
        target_record = cls._target_record(
            dataframe=dataframe,
            row=target_row,
            target_column=column,
            related_columns=related_columns,
            include_all_populated_columns=True,
        )

        # ----------------------------------------------------
        # Same-patient context
        # ----------------------------------------------------

        same_patient_records = (
            cls._same_patient_records(
                dataframe=dataframe,
                target_row=target_row,
                related_columns=related_columns,
            )
        )

        # ----------------------------------------------------
        # Same-admission context
        # ----------------------------------------------------

        same_admission_records = (
            cls._same_admission_records(
                dataframe=dataframe,
                target_row=target_row,
                related_columns=related_columns,
            )
        )

        # ----------------------------------------------------
        # Identifier-linked context
        # ----------------------------------------------------

        linked_records = cls._linked_records(
            dataframe=dataframe,
            target_row=target_row,
            related_columns=related_columns,
        )

        # ----------------------------------------------------
        # Temporal context
        # ----------------------------------------------------

        temporal_records = cls._temporal_records(
            dataframe=dataframe,
            target_row=target_row,
            related_columns=related_columns,
        )

        # ----------------------------------------------------
        # Measurement-compatible context
        # ----------------------------------------------------
        #
        # For numerical clinical repair, retrieve a dedicated candidate
        # context using measurement identity + unit. This is intentionally
        # separate from the compact generic same-patient/same-admission
        # context so the true value is not lost merely because the generic
        # context window is limited to 12 records.
        # Measurement-compatible retrieval is designed for numerical clinical
        # measurements.  For medication/eMAR semantic repair it can become a
        # noisy same-patient retrieval path because medication has no item/unit
        # identity comparable to a numeric measurement.  Medication repair
        # should instead rely on explicit order/POE relationships first.
        normalized_target_column = str(column).strip().lower()
        medication_columns = {
            "medication",
            "drug",
            "drug_name",
            "medication_name",
        }

        if normalized_target_column in medication_columns:
            measurement_match_records = []
        else:
            measurement_match_records = cls._measurement_match_records(
                dataframe=dataframe,
                target_row=target_row,
                related_columns=related_columns,
            )

        # ----------------------------------------------------
        # Explicit candidate values for the target column
        # ----------------------------------------------------
        #
        # This is intentionally derived only from values that already
        # exist in the contextual records. It gives the LLM a direct,
        # auditable candidate set instead of forcing it to infer values
        # from a large collection of unrelated fields.
        taxonomy_value = getattr(
            getattr(assessment, "detected_taxonomy", None),
            "value",
            str(getattr(assessment, "detected_taxonomy", "")),
        )

        candidate_values = cls._candidate_values(
            target_column=column,
            target_record=target_record,
            record_groups=(
                ("measurement_match", measurement_match_records),
                ("same_patient", same_patient_records),
                ("same_admission", same_admission_records),
                ("identifier_link", linked_records),
                ("temporal", temporal_records),
            ),
            filter_implausible=(taxonomy_value == "Implausible Values"),
        )

        # ----------------------------------------------------
        # Semantic & Contextual: dataset-wide similar-case retrieval
        # ----------------------------------------------------
        # This is intentionally isolated to Semantic & Contextual repair.
        # It searches the COMPLETE dataset using the populated attributes
        # of the target row (excluding the value being repaired).  It does
        # not impute or choose a replacement; it only supplies evidence.
        semantic_similarity = {}
        if taxonomy_value == "Semantic & Contextual Inconsistencies":
            semantic_similarity = cls._semantic_similarity_context(
                dataframe=dataframe,
                target_row=target_row,
                target_column=column,
                target_record=target_record,
            )

        # ----------------------------------------------------
        # Return complete context
        # ----------------------------------------------------

        return {
            "context_status": "OK",

            "target_column": column,

            "grouping_column": grouping_column,
            "grouping_is_context_only": bool(grouping_column),

            "target_row": cls._safe_value(
                target_row
            ),

            # Original target value is explicitly preserved.
            "target_value": cls._safe_value(
                dataframe.at[
                    target_row,
                    column,
                ]
            ),

            "target_record": target_record,
            "primary_record_context": target_record,
            "target_record_is_primary_evidence": True,

            "related_columns": related_columns,

            "measurement_match_records": (
                measurement_match_records
            ),

            "same_patient_records": (
                same_patient_records
            ),

            "same_admission_records": (
                same_admission_records
            ),

            "linked_records": linked_records,

            "temporal_records": temporal_records,

            # Direct candidate values are supplied separately so the
            # LLM can reliably identify concrete values that already
            # occur in the patient's/admission's contextual records.
            "candidate_values": candidate_values,

            # Semantic & Contextual only: dataset-wide evidence grouped
            # by the value found in genuinely similar existing records.
            "semantic_similar_cases": semantic_similarity.get(
                "similar_cases", []
            ),
            "semantic_value_consensus": semantic_similarity.get(
                "value_consensus", []
            ),
            "semantic_existing_case_found": semantic_similarity.get(
                "existing_case_found", False
            ),
            "semantic_best_match_score": semantic_similarity.get(
                "best_match_score", 0.0
            ),
            "semantic_fallback_context": semantic_similarity.get(
                "fallback_context", []
            ),

            "context_summary": {
                "measurement_match_count": len(
                    measurement_match_records
                ),
                "same_patient_count": len(
                    same_patient_records
                ),
                "same_admission_count": len(
                    same_admission_records
                ),
                "linked_record_count": len(
                    linked_records
                ),
                "temporal_record_count": len(
                    temporal_records
                ),
                "context_column_count": len(
                    related_columns
                ),
                "grouping_column": grouping_column,
                "grouping_is_context_only": bool(grouping_column),
                "candidate_value_count": len(
                    candidate_values
                ),
                "semantic_similar_case_count": len(
                    semantic_similarity.get("similar_cases", [])
                ),
                "semantic_value_consensus_count": len(
                    semantic_similarity.get("value_consensus", [])
                ),
                "semantic_existing_case_found": semantic_similarity.get(
                    "existing_case_found", False
                ),
                "evidence_strategy": (
                    "target_record_primary -> measurement_match -> "
                    "same_patient -> same_admission -> identifier_link -> temporal"
                ),
                "target_record_is_primary_evidence": True,
                "target_record_contains_all_populated_attributes": True,
                "evidence_is_retrieval_only": True,
                "replacement_decision_deferred_to_llm": True,
            },
        }

    # ========================================================
    # EMPTY CONTEXT
    # ========================================================

    @classmethod
    def _empty_context(
        cls,
        status,
        column,
        target_row,
    ):

        return {
            "context_status": status,
            "target_column": column,
            "target_row": cls._safe_value(
                target_row
            ),
            "target_value": None,
            "target_record": {},
            "primary_record_context": {},
            "target_record_is_primary_evidence": True,
            "related_columns": [],
            "same_patient_records": [],
            "same_admission_records": [],
            "linked_records": [],
            "temporal_records": [],
            "candidate_values": [],
            "context_summary": {
                "same_patient_count": 0,
                "same_admission_count": 0,
                "linked_record_count": 0,
                "temporal_record_count": 0,
                "context_column_count": 0,
                "candidate_value_count": 0,
            },
        }

    # ========================================================
    # ERROR ROWS
    # ========================================================

    @classmethod
    def _get_error_rows(
        cls,
        assessment,
        dataframe,
    ) -> List[Any]:

        metadata = getattr(
            assessment,
            "metadata",
            {},
        ) or {}

        # Assessment metadata may contain multiple row lists. Combine them
        # rather than taking only the first truthy field, otherwise context
        # retrieval can silently omit rows identified by another detector field.
        rows = []
        seen = set()

        for field in (
            "affected_row_indices",
            "affected_rows",
            "error_rows",
            "row_indices",
            "missing_rows",
        ):
            values = metadata.get(field, [])
            if values is None:
                continue
            if not isinstance(values, (list, tuple, set)):
                values = [values]

            for row in values:
                try:
                    if row not in dataframe.index:
                        continue
                    marker = (type(row).__name__, repr(row))
                    if marker in seen:
                        continue
                    seen.add(marker)
                    rows.append(row)
                except Exception:
                    continue

        return rows

    # ========================================================
    # COLUMN SELECTION
    # ========================================================

    @classmethod
    def _select_related_columns(
        cls,
        dataframe,
        target_column,
    ):
        """
        Select context columns using a layered strategy.

        Priority:

            1. Explicit target-column rules
            2. Patient/admission/record identifiers
            3. Temporal columns
            4. Medical columns detected by keywords
            5. Remaining columns as fallback

        This allows the system to support medical columns
        that were not explicitly added to MEDICAL_CONTEXT_RULES.
        """

        normalized = (
            str(target_column)
            .strip()
            .lower()
        )

        # The target column MUST be included in contextual records.
        # It is the value that the LLM is being asked to reconstruct.
        # Previously this column was deliberately excluded, which meant
        # that same-patient/same-admission records contained only IDs and
        # surrounding fields but not the actual candidate values.
        selected = []

        if target_column in dataframe.columns:
            selected.append(target_column)

        # ----------------------------------------------------
        # 1. Explicit target-specific rules
        # ----------------------------------------------------

        configured = (
            MEDICAL_CONTEXT_RULES.get(
                normalized,
                [],
            )
        )

        for column in configured:

            if (
                column in dataframe.columns
                and column != target_column
                and column not in selected
            ):

                selected.append(column)

        # ----------------------------------------------------
        # 2. Relationship identifiers
        # ----------------------------------------------------

        for column in cls.ID_COLUMNS:

            if (
                column in dataframe.columns
                and column != target_column
                and column not in selected
            ):

                selected.append(column)

        # ----------------------------------------------------
        # 3. Temporal columns
        # ----------------------------------------------------

        for column in dataframe.columns:

            if column == target_column:
                continue

            name = (
                str(column)
                .strip()
                .lower()
            )

            is_temporal = (
                column in cls.TIME_COLUMNS
                or any(
                    token in name
                    for token in (
                        "time",
                        "date",
                        "timestamp",
                        "datetime",
                    )
                )
            )

            if (
                is_temporal
                and column not in selected
            ):

                selected.append(column)

        # ----------------------------------------------------
        # 4. Generic medical columns
        # ----------------------------------------------------

        for column in dataframe.columns:

            if column == target_column:
                continue

            name = (
                str(column)
                .strip()
                .lower()
            )

            if any(
                keyword in name
                for keyword in MEDICAL_KEYWORDS
            ):

                if column not in selected:

                    selected.append(column)

        # ----------------------------------------------------
        # 5. Generic contextual fallback
        # ----------------------------------------------------

        for column in dataframe.columns:

            if column == target_column:
                continue

            if column not in selected:

                selected.append(column)

        return selected[
            : cls.MAX_CONTEXT_COLUMNS
        ]

    # ========================================================
    # TARGET RECORD
    # ========================================================

    @classmethod
    def _target_record(
        cls,
        dataframe,
        row,
        target_column,
        related_columns,
        include_all_populated_columns=True,
    ):
        """
        Serialize the target row for LLM semantic/contextual repair.

        The target row is the primary evidence source and is not
        restricted by MAX_CONTEXT_COLUMNS. Every populated attribute
        is passed exactly as stored. This method performs no inference
        and no imputation.
        """

        record = {
            "row_index": cls._safe_value(row),
            "target_column": target_column,
            "target_value": cls._safe_value(
                dataframe.at[row, target_column]
            ),
        }

        ordered_columns = []

        for column in related_columns:
            if column in dataframe.columns and column not in ordered_columns:
                ordered_columns.append(column)

        if include_all_populated_columns:
            for column in dataframe.columns:
                if column not in ordered_columns:
                    ordered_columns.append(column)

        for column in ordered_columns:
            if column not in dataframe.columns or column == target_column:
                continue

            value = dataframe.at[row, column]

            if cls._is_missing(value):
                continue

            record[column] = cls._safe_value(value)

        record["_context_metadata"] = {
            "is_primary_evidence": True,
            "includes_all_populated_attributes": (
                include_all_populated_columns
            ),
            "source": "target_record",
        }

        return record

    # ========================================================
    # SAME PATIENT
    # ========================================================

    @classmethod
    def _same_patient_records(
        cls,
        dataframe,
        target_row,
        related_columns,
    ):
        """
        Retrieve records belonging to the same patient.

        Records are ranked so that:
            - the target column is populated;
            - the same admission is preferred;
            - clinically related columns match;
            - temporally close records are preferred.

        This prevents a large patient's unrelated historical records
        from overwhelming the evidence supplied to the LLM.
        """

        patient_column = cls._first_existing(
            dataframe,
            (
                "subject_id",
                "patient_id",
            ),
        )

        if patient_column is None:
            return []

        target_value = dataframe.at[
            target_row,
            patient_column,
        ]

        if cls._is_missing(target_value):
            return []

        try:
            mask = (
                dataframe[patient_column]
                == target_value
            )
        except (
            TypeError,
            ValueError,
        ):
            return []

        indices = [
            index
            for index in dataframe.index[mask]
            if index != target_row
        ]

        ranked = cls._rank_context_indices(
            dataframe=dataframe,
            target_row=target_row,
            indices=indices,
            related_columns=related_columns,
            relationship_type="same_patient",
        )

        return cls._records(
            dataframe=dataframe,
            indices=ranked[: cls.MAX_SAME_PATIENT_RECORDS],
            columns=related_columns,
            source_type="same_patient",
        )

    # ========================================================
    # SAME ADMISSION

    # ========================================================

    @classmethod
    def _same_admission_records(
        cls,
        dataframe,
        target_row,
        related_columns,
    ):
        """
        Retrieve records from the same admission/encounter.

        Same-admission evidence is normally stronger than generic
        same-patient evidence for EHR/eMAR repair.
        """

        admission_column = cls._first_existing(
            dataframe,
            (
                "hadm_id",
                "admission_id",
                "encounter_id",
                "visit_id",
            ),
        )

        if admission_column is None:
            return []

        target_value = dataframe.at[
            target_row,
            admission_column,
        ]

        if cls._is_missing(target_value):
            return []

        try:
            mask = (
                dataframe[admission_column]
                == target_value
            )
        except (
            TypeError,
            ValueError,
        ):
            return []

        indices = [
            index
            for index in dataframe.index[mask]
            if index != target_row
        ]

        ranked = cls._rank_context_indices(
            dataframe=dataframe,
            target_row=target_row,
            indices=indices,
            related_columns=related_columns,
            relationship_type="same_admission",
        )

        return cls._records(
            dataframe=dataframe,
            indices=ranked[: cls.MAX_SAME_ADMISSION_RECORDS],
            columns=related_columns,
            source_type="same_admission",
        )

    # ========================================================
    # LINKED RECORDS

    # ========================================================

    @classmethod
    def _linked_records(
        cls,
        dataframe,
        target_row,
        related_columns,
    ):
        """
        Retrieve identifier-linked records without allowing noisy
        identifiers to dominate the evidence.

        Primary identifiers are preferred. Secondary identifiers
        (provider/pharmacy) are only used when they add a useful
        connection and are ranked below patient/admission/order
        relationships.
        """

        result = []
        seen = set()

        def collect(columns, relationship_type):
            for column in columns:
                if column not in dataframe.columns:
                    continue

                target_value = dataframe.at[
                    target_row,
                    column,
                ]

                if cls._is_missing(target_value):
                    continue

                try:
                    mask = (
                        dataframe[column]
                        == target_value
                    )
                except (
                    TypeError,
                    ValueError,
                ):
                    continue

                for index in dataframe.index[mask]:
                    if index == target_row or index in seen:
                        continue

                    seen.add(index)
                    result.append(
                        (
                            index,
                            relationship_type,
                            column,
                        )
                    )

        collect(
            cls.PRIMARY_ID_COLUMNS,
            "identifier_link",
        )

        # Secondary identifiers are intentionally collected after
        # primary relationships and are later ranked lower.
        collect(
            cls.SECONDARY_ID_COLUMNS,
            "secondary_identifier_link",
        )

        if not result:
            return []

        # Exact order links are a special high-value relationship for eMAR.
        # Preserve them ahead of generic patient/admission identifier links;
        # otherwise a large same-patient record set can push the true order
        # evidence out of the compact linked-record window.
        order_link_indices = [
            item[0]
            for item in result
            if (
                item[1] == "identifier_link"
                and str(item[2]).strip().lower()
                in {"poe_id", "order_id"}
            )
        ]

        primary_indices = [
            item[0]
            for item in result
            if (
                item[1] == "identifier_link"
                and item[0] not in order_link_indices
            )
        ]

        secondary_indices = [
            item[0]
            for item in result
            if item[1] == "secondary_identifier_link"
        ]

        # Keep exact order links deterministic while still using the normal
        # contextual ranking for all broader identifier relationships.
        order_ranked = list(dict.fromkeys(order_link_indices))

        primary_ranked = cls._rank_context_indices(
            dataframe=dataframe,
            target_row=target_row,
            indices=primary_indices,
            related_columns=related_columns,
            relationship_type="identifier_link",
        )

        secondary_ranked = cls._rank_context_indices(
            dataframe=dataframe,
            target_row=target_row,
            indices=secondary_indices,
            related_columns=related_columns,
            relationship_type="secondary_identifier_link",
        )

        ordered = (
            order_ranked
            + primary_ranked
            + secondary_ranked
        )

        relationship_by_index = {
            index: relationship_type
            for index, relationship_type, _ in result
        }

        column_by_index = {
            index: column
            for index, _, column in result
        }

        records = cls._records(
            dataframe=dataframe,
            indices=ordered[: cls.MAX_LINKED_RECORDS],
            columns=related_columns,
            source_type="identifier_link",
        )

        for record in records:
            index = record.get("row_index")
            record["relationship_type"] = (
                relationship_by_index.get(
                    index,
                    "identifier_link",
                )
            )
            record["matched_identifier"] = (
                column_by_index.get(index)
            )

        return records

    # ========================================================
    # TEMPORAL RECORDS

    # ========================================================

    @classmethod
    def _temporal_records(
        cls,
        dataframe,
        target_row,
        related_columns,
    ):
        """
        Find records that are temporally close to the target.

        Temporal evidence is ranked by:
            1. same patient;
            2. same admission;
            3. populated target column;
            4. temporal distance.

        The returned records include a human-readable temporal
        relationship and distance so the LLM can cite the evidence.
        """

        time_columns = []

        for column in related_columns:
            name = (
                str(column)
                .strip()
                .lower()
            )

            is_temporal = (
                column in cls.TIME_COLUMNS
                or any(
                    token in name
                    for token in (
                        "time",
                        "date",
                        "timestamp",
                        "datetime",
                    )
                )
            )

            if is_temporal:
                time_columns.append(column)

        if not time_columns:
            return []

        candidates = {}

        for column in time_columns:
            try:
                parsed = pd.to_datetime(
                    dataframe[column],
                    errors="coerce",
                )
            except (
                TypeError,
                ValueError,
            ):
                continue

            try:
                target_time = parsed.loc[
                    target_row
                ]
            except KeyError:
                continue

            if pd.isna(target_time):
                continue

            try:
                distances = (
                    parsed
                    - target_time
                ).abs()
            except (
                TypeError,
                ValueError,
            ):
                continue

            nearest = (
                distances
                .dropna()
                .sort_values()
                .head(
                    cls.MAX_TEMPORAL_RECORDS * 3
                )
            )

            for index in nearest.index:
                if index == target_row:
                    continue

                distance = nearest.loc[index]

                if (
                    index not in candidates
                    or distance
                    < candidates[index]["distance"]
                ):
                    candidates[index] = {
                        "distance": distance,
                        "time_column": column,
                    }

        if not candidates:
            return []

        ordered_indices = cls._rank_context_indices(
            dataframe=dataframe,
            target_row=target_row,
            indices=list(candidates.keys()),
            related_columns=related_columns,
            relationship_type="temporal",
            temporal_distances={
                index: item["distance"]
                for index, item in candidates.items()
            },
        )

        records = cls._records(
            dataframe=dataframe,
            indices=ordered_indices[
                : cls.MAX_TEMPORAL_RECORDS
            ],
            columns=related_columns,
            source_type="temporal",
        )

        for record in records:
            index = record.get("row_index")
            item = candidates.get(index)

            if item:
                record["temporal_column"] = (
                    item["time_column"]
                )
                record["temporal_distance"] = str(
                    item["distance"]
                )

        return records

    # ========================================================
    # PRIORITIZE RELATED INDICES

    # ========================================================

    @classmethod
    def _prioritize_indices(
        cls,
        dataframe,
        target_row,
        indices,
    ):
        """
        Backward-compatible temporal prioritization helper.
        """

        return cls._rank_context_indices(
            dataframe=dataframe,
            target_row=target_row,
            indices=indices,
            related_columns=list(
                dataframe.columns
            ),
            relationship_type="context",
        )

    @classmethod
    def _rank_context_indices(
        cls,
        dataframe,
        target_row,
        indices,
        related_columns,
        relationship_type="context",
        temporal_distances=None,
    ):
        """
        Rank candidate evidence records.

        The score is deterministic and is used only to select
        evidence records, NOT to impute a value.

        Higher priority is given to:
            - populated target/medical fields;
            - same admission;
            - same patient;
            - matching contextual columns;
            - temporal proximity.

        This reduces noisy evidence while preserving the
        evidence-based LLM architecture.
        """

        if not indices:
            return []

        target_record = dataframe.loc[
            target_row
        ]

        patient_columns = [
            column
            for column in (
                "subject_id",
                "patient_id",
            )
            if column in dataframe.columns
        ]

        admission_columns = [
            column
            for column in (
                "hadm_id",
                "admission_id",
                "encounter_id",
                "visit_id",
            )
            if column in dataframe.columns
        ]

        target_column = None
        # Prefer the first contextual column whose target value
        # is missing/non-missing only when it is clearly clinical.
        # The actual target column is not passed to this helper, so
        # populated medical/context columns are used as the signal.
        candidate_columns = [
            column
            for column in related_columns
            if column in dataframe.columns
        ]

        scored = []

        for index in indices:
            if index not in dataframe.index:
                continue

            row = dataframe.loc[index]
            score = 0.0

            # Same patient is a strong signal.
            for column in patient_columns:
                target_value = target_record[column]
                row_value = row[column]

                if (
                    not cls._is_missing(target_value)
                    and not cls._is_missing(row_value)
                    and target_value == row_value
                ):
                    score += 50.0

            # Same admission is stronger than generic linkage.
            for column in admission_columns:
                target_value = target_record[column]
                row_value = row[column]

                if (
                    not cls._is_missing(target_value)
                    and not cls._is_missing(row_value)
                    and target_value == row_value
                ):
                    score += 70.0

            # Reward records containing useful contextual values.
            populated = 0
            for column in candidate_columns:
                if not cls._is_missing(row[column]):
                    populated += 1

            score += min(
                populated,
                10,
            ) * 2.0

            # Temporal distance is a ranking signal only.
            if temporal_distances:
                distance = temporal_distances.get(
                    index
                )

                if distance is not None:
                    try:
                        seconds = abs(
                            distance.total_seconds()
                        )
                        score += 30.0 / (
                            1.0
                            + seconds / 3600.0
                        )
                    except (
                        AttributeError,
                        TypeError,
                        ValueError,
                    ):
                        pass

            # Secondary identifier links are deliberately weaker.
            if relationship_type == (
                "secondary_identifier_link"
            ):
                score -= 30.0

            # Deterministic tie-breaker keeps results stable.
            scored.append(
                (
                    -score,
                    str(index),
                    index,
                )
            )

        scored.sort()

        return [
            item[2]
            for item in scored
        ]

    # ========================================================
    # MEASUREMENT-COMPATIBLE RECORDS
    # ========================================================

    @classmethod
    def _measurement_match_records(
        cls,
        dataframe,
        target_row,
        related_columns,
    ):
        """Retrieve same-measurement records for numeric clinical repair.

        When a dataset exposes item/measurement identifiers and units, these
        are hard filters. Same-patient and same-admission relationships are
        then used to rank the compatible records, followed by temporal
        proximity. This prevents a blood-pressure value at the same charttime
        from becoming a heart-rate candidate.
        """
        if target_row not in dataframe.index:
            return []

        identity_columns = (
            "itemid", "item_id", "item", "item_code",
            "concept_id", "concept_code", "loinc_code",
            "test_id", "test_code", "parameter_id",
        )
        unit_columns = (
            "valueuom", "value_uom", "value_unit", "unit", "units", "uom",
        )

        def first_col(columns):
            for col in columns:
                if col in dataframe.columns:
                    return col
            return None

        def norm(value):
            if value is None or cls._is_missing(value):
                return None
            return str(value).strip().casefold()

        item_col = first_col(identity_columns)
        unit_col = first_col(unit_columns)
        patient_col = first_col(("subject_id", "patient_id"))
        admission_col = first_col(("hadm_id", "admission_id", "encounter_id", "visit_id"))
        time_col = first_col(("charttime", "measurement_time", "event_time", "timestamp", "datetime"))

        target = dataframe.loc[target_row]
        target_item = norm(target[item_col]) if item_col else None
        target_unit = norm(target[unit_col]) if unit_col else None
        target_patient = target[patient_col] if patient_col else None
        target_admission = target[admission_col] if admission_col else None

        # If the dataset has no measurement identity at all, this dedicated
        # path is not safe enough to constrain candidates, so return nothing.
        if target_item is None and item_col is not None:
            return []

        mask = pd.Series(True, index=dataframe.index)
        if item_col and target_item is not None:
            mask &= dataframe[item_col].map(norm).eq(target_item)
        if unit_col and target_unit is not None:
            mask &= dataframe[unit_col].map(norm).eq(target_unit)
        if patient_col and not cls._is_missing(target_patient):
            mask &= dataframe[patient_col].eq(target_patient)

        candidate_indices = [idx for idx in dataframe.index[mask] if idx != target_row]
        if not candidate_indices:
            return []

        target_time = None
        parsed_times = None
        if time_col:
            parsed_times = pd.to_datetime(dataframe[time_col], errors="coerce")
            target_time = parsed_times.loc[target_row]

        scored = []
        for idx in candidate_indices:
            row = dataframe.loc[idx]
            score = 0.0
            if admission_col and not cls._is_missing(target_admission) and row[admission_col] == target_admission:
                score += 100.0
            if time_col and parsed_times is not None and not pd.isna(target_time):
                candidate_time = parsed_times.loc[idx]
                if not pd.isna(candidate_time):
                    distance = abs(candidate_time - target_time).total_seconds()
                    score += 60.0 / (1.0 + distance / 3600.0)
            scored.append((-score, str(idx), idx))

        scored.sort()
        selected = [item[2] for item in scored[:20]]
        return cls._records(
            dataframe=dataframe,
            indices=selected,
            columns=related_columns,
            source_type="measurement_match",
        )


    # ========================================================
    # DATASET-WIDE SEMANTIC SIMILARITY
    # ========================================================

    @classmethod
    def _semantic_similarity_context(
        cls,
        dataframe,
        target_row,
        target_column,
        target_record,
    ):
        """
        Retrieve dataset-wide similar cases for Semantic & Contextual repair.

        The missing target value is NEVER used for matching.  The method
        compares populated attributes of the affected record against every
        other row, then groups strong matches by the existing target-column
        value.  This is retrieval only: it never selects or imputes a value.

        Matching is deliberately generalized:
        - meaningful categorical/text attributes are primary;
        - relationship identifiers provide strong contextual evidence;
        - temporal columns are weak supporting evidence;
        - unique row IDs are ignored;
        - the target column is excluded from the match.
        """
        if dataframe is None or len(dataframe) == 0:
            return {
                "similar_cases": [],
                "value_consensus": [],
                "existing_case_found": False,
                "best_match_score": 0.0,
                "fallback_context": [],
            }

        # Columns that identify a row rather than its semantic context.
        ignored = {
            str(target_column).strip().lower(),
            "row_index",
            "index",
            "record_id",
            "event_id",
        }

        id_names = {str(c).strip().lower() for c in cls.ID_COLUMNS}
        time_names = {str(c).strip().lower() for c in cls.TIME_COLUMNS}

        # Only compare populated target attributes.  Prefer columns that
        # carry repeated information in the dataset; unique identifiers
        # are not allowed to dominate the match.
        target_idx = target_row
        populated = []
        for col in dataframe.columns:
            key = str(col).strip().lower()
            if key in ignored:
                continue
            if col == target_column:
                continue
            value = dataframe.at[target_idx, col]
            if cls._is_missing(value):
                continue
            populated.append(col)

        # A column that is unique for the target is weak evidence.  Keep
        # relationship IDs but cap their contribution below semantic/event
        # attributes.
        def normalized(value):
            if cls._is_missing(value):
                return None
            if isinstance(value, (pd.Timestamp, pd.Timedelta)):
                return str(value)
            text = str(value).strip().casefold()
            return text if text else None

        def is_temporal(col):
            name = str(col).strip().lower()
            return col in cls.TIME_COLUMNS or any(
                token in name for token in (
                    "time", "date", "timestamp", "datetime"
                )
            )

        def is_identifier(col):
            return str(col).strip().lower() in id_names

        # Determine repeatability.  An attribute occurring only once is
        # useful for exact linkage but should not outweigh repeated patterns.
        repeat_counts = {}
        for col in populated:
            try:
                repeat_counts[col] = int(dataframe[col].notna().sum())
            except Exception:
                repeat_counts[col] = 0

        def weight(col):
            name = str(col).strip().lower()
            if is_temporal(col):
                return 0.5
            if is_identifier(col):
                # Strong relationship, but deliberately below a repeated
                # semantic/event attribute.
                if name in {
                    "poe_id", "order_id", "emar_id", "emar_seq",
                    "pharmacy_id", "enter_provider_id"
                }:
                    return 2.5
                return 2.0
            if name in {"event_txt", "event", "status", "route", "frequency"}:
                return 3.0
            # Regular populated attributes are the main generalized signal.
            return 3.0 if repeat_counts.get(col, 0) > 1 else 1.5

        # Exclude target-row itself and rows with no target value.
        target_norm = {
            col: normalized(dataframe.at[target_idx, col])
            for col in populated
        }

        scored = []
        for idx, row in dataframe.iterrows():
            if idx == target_idx:
                continue
            candidate_value = row.get(target_column)
            if cls._is_missing(candidate_value):
                continue

            score = 0.0
            matches = []
            comparable = 0.0

            for col in populated:
                tv = target_norm.get(col)
                if tv is None:
                    continue
                cv = normalized(row[col])
                if cv is None:
                    continue
                w = weight(col)
                comparable += w
                if cv == tv:
                    score += w
                    matches.append(str(col))

            if comparable <= 0 or score <= 0:
                continue

            # Normalize to a 0-1 similarity. Require at least two
            # meaningful matching attributes OR one strong relationship.
            similarity = score / comparable
            strong_relationship = any(
                col in matches for col in (
                    "poe_id", "order_id", "emar_id", "pharmacy_id"
                )
            )
            if len(matches) < 2 and not strong_relationship:
                continue

            scored.append({
                "row_index": cls._safe_value(idx),
                "similarity_score": round(float(similarity), 4),
                "matched_attributes": matches,
                "matched_attribute_count": len(matches),
                "value": cls._safe_value(candidate_value),
            })

        scored.sort(
            key=lambda x: (
                -x["similarity_score"],
                -x["matched_attribute_count"],
                str(x["row_index"]),
            )
        )

        # Keep enough records to establish repeated patterns, not merely
        # the single nearest row.
        top = scored[:30]

        # Group strong cases by the existing value.
        groups = {}
        for item in top:
            key = normalized(item["value"])
            if key is None:
                continue
            groups.setdefault(key, {
                "value": item["value"],
                "support_count": 0,
                "best_similarity": 0.0,
                "supporting_rows": [],
                "matched_attributes": [],
            })
            g = groups[key]
            g["support_count"] += 1
            g["best_similarity"] = max(
                g["best_similarity"],
                item["similarity_score"],
            )
            g["supporting_rows"].append(item["row_index"])
            for attr in item["matched_attributes"]:
                if attr not in g["matched_attributes"]:
                    g["matched_attributes"].append(attr)

        consensus = sorted(
            groups.values(),
            key=lambda x: (
                -x["support_count"],
                -x["best_similarity"],
                str(x["value"]),
            )
        )

        # A "reliable existing case" requires either repeated support or
        # a very strong exact relationship.  This prevents a single nearby
        # record from masquerading as a semantic match.
        reliable = []
        for g in consensus:
            if g["support_count"] >= 2 or g["best_similarity"] >= 0.85:
                reliable.append(g)

        # Fallback context: target-related records, but never use their
        # target-column value as an answer candidate when no reliable
        # similar case exists.  This forces the LLM to reason from the
        # affected record itself instead of copying a nearby value.
        fallback = []
        seen = set()
        for group in (
            cls._records(
                dataframe=dataframe,
                indices=[
                    idx for idx in dataframe.index
                    if idx != target_idx
                ][:0],
                columns=[],
                source_type="semantic_fallback",
            ),
        ):
            fallback.append(group)

        # Use the already-built local context only indirectly is not
        # possible here, so construct a compact target-attribute match
        # fallback from the best non-target rows.  Exclude target column.
        for item in top[:12]:
            idx = item["row_index"]
            if idx in seen or idx not in dataframe.index:
                continue
            seen.add(idx)
            rec = {
                "row_index": idx,
                "similarity_score": item["similarity_score"],
                "matched_attributes": item["matched_attributes"],
            }
            for col in populated:
                if col == target_column:
                    continue
                if col in dataframe.columns:
                    value = dataframe.at[idx, col]
                    if not cls._is_missing(value):
                        rec[col] = cls._safe_value(value)
            fallback.append(rec)

        return {
            "similar_cases": top,
            "value_consensus": reliable,
            "existing_case_found": bool(reliable),
            "best_match_score": (
                top[0]["similarity_score"] if top else 0.0
            ),
            "fallback_context": fallback,
        }

    # ========================================================
    # CANDIDATE VALUES
    # ========================================================

    @classmethod
    def _candidate_values(
        cls,
        target_column,
        target_record,
        record_groups,
        filter_implausible: bool = False,
    ):
        """
        Extract replacement candidates that are measurement-compatible
        with the target record.

        For numeric clinical measurements (especially MIMIC-style data),
        a value from another measurement type must never become a repair
        candidate merely because it occurs at the same timestamp. When
        available, ``itemid``/measurement identifiers and units are treated
        as hard compatibility constraints.

        IMPORTANT:
        - Values are copied only from records already retrieved from the
          dataset.
        - This function never imputes a value.
        - Candidate ordering is based on relationship strength, NOT
          frequency/occurrence count.
        - Provenance is retained so the LLM can make an evidence-based
          decision and explain it.
        - Incompatible units/items are excluded before the LLM sees them.
        """

        candidates = {}

        identity_columns = (
            "itemid", "item_id", "item", "item_code",
            "concept_id", "concept_code", "loinc_code",
            "test_id", "test_code", "parameter_id",
        )
        unit_columns = (
            "valueuom", "value_uom", "value_unit", "unit", "units", "uom",
        )
        label_columns = (
            "item_name", "item_label", "label", "test_name",
            "parameter", "measurement_name", "concept_name",
        )

        def norm(v):
            if v is None:
                return None
            text = str(v).strip().casefold()
            return text if text else None

        def first_present(record, columns):
            for col in columns:
                if col in record and not cls._is_missing(record.get(col)):
                    return record.get(col)
            return None

        target_item = first_present(target_record or {}, identity_columns)
        target_unit = first_present(target_record or {}, unit_columns)
        target_label = first_present(target_record or {}, label_columns)

        def compatible(record):
            candidate_item = first_present(record, identity_columns)
            candidate_unit = first_present(record, unit_columns)
            candidate_label = first_present(record, label_columns)

            # If the target has a measurement identifier, candidates must
            # carry the same identifier. This is the strongest protection
            # against mixing heart rate with blood pressure, SpO2, etc.
            if target_item is not None:
                if candidate_item is None:
                    return False
                if norm(candidate_item) != norm(target_item):
                    return False

            # When the target has a unit and the candidate also exposes one,
            # require the same unit. This prevents mmHg/%/bpm cross-use.
            if target_unit is not None:
                if candidate_unit is None:
                    return False
                if norm(candidate_unit) != norm(target_unit):
                    return False

            # If no identifier exists, use a semantic measurement label when
            # available. Exact labels are intentionally preferred over vague
            # keyword similarity.
            if target_item is None and target_label is not None:
                # For Implausible Values, a known target measurement label
                # must not be matched to an unlabeled or differently labeled
                # record. This avoids cross-measurement candidates when a
                # long-format dataset lacks item IDs. Other taxonomies retain
                # the original, more permissive retrieval behavior.
                if filter_implausible:
                    if candidate_label is None or norm(candidate_label) != norm(target_label):
                        return False
                elif candidate_label is not None and norm(candidate_label) != norm(target_label):
                    return False

            return True

        def numeric(value):
            try:
                if value is None or str(value).strip() == "":
                    return None
                return float(value)
            except (TypeError, ValueError):
                return None

        def canonical_unit(value):
            if value is None:
                return None
            text = str(value).strip().lower().replace("μ", "µ")
            text = re.sub(r"\s+", "", text)
            aliases = {
                "bpm": "bpm", "beats/min": "bpm", "beat/min": "bpm",
                "mmhg": "mmHg", "%": "%", "percent": "%",
                "°c": "°C", "c": "°C", "celsius": "°C",
                "°f": "°F", "f": "°F", "fahrenheit": "°F",
                "breaths/min": "breaths/min", "breath/min": "breaths/min",
                "kg": "kg", "lb": "lb", "lbs": "lb",
                "cm": "cm", "m": "m",
            }
            return aliases.get(text)

        def plausible_candidate(value, unit):
            if not filter_implausible:
                return True
            number = numeric(value)
            if number is None:
                return False
            canonical = canonical_unit(unit)
            ranges = {
                "mmHg": (20.0, 300.0),
                "%": (0.0, 100.0),
                "°C": (25.0, 45.0),
                "°F": (77.0, 113.0),
                "bpm": (20.0, 300.0),
                "breaths/min": (1.0, 100.0),
                "kg": (0.0, 500.0),
                "lb": (0.0, 1100.0),
                "cm": (0.0, 300.0),
                "m": (0.0, 3.0),
            }
            if canonical in ranges:
                lower, upper = ranges[canonical]
                return lower <= number <= upper
            return -100.0 <= number <= 300.0

        # Relationship strength for semantic/contextual repair.
        #
        # An exact medication-order relationship (poe_id/order_id) is
        # deliberately stronger than broad same-admission context.  This is
        # critical for eMAR medication reconstruction: a medication that is
        # common elsewhere in the admission must not override the medication
        # attached to the target order.
        source_priority = {
            "order_link": 0,
            "measurement_match": 1,
            "same_admission": 2,
            "same_patient": 3,
            "identifier_link": 4,
            "temporal": 5,
        }

        for source_type, records in record_groups:
            if not isinstance(records, list):
                continue

            for record in records:
                if not isinstance(record, dict):
                    continue

                if target_column not in record:
                    continue

                if not compatible(record):
                    continue

                value = record.get(target_column)

                if cls._is_missing(value):
                    continue

                candidate_unit = first_present(record, unit_columns)

                # For Implausible Values, never expose another value that
                # would itself fail the same plausibility envelope. This
                # keeps the LLM from choosing an already-invalid value such
                # as 335 bpm to repair 430 bpm.
                if filter_implausible and not plausible_candidate(value, candidate_unit):
                    continue

                key = str(value).strip().casefold()
                if not key:
                    continue

                row_index = cls._safe_value(
                    record.get("row_index")
                )

                # For medication/eMAR data, an exact poe_id/order_id match is
                # a distinct relationship.  It must outrank broad
                # same-admission evidence because the latter can contain many
                # different medications for the same patient.
                matched_identifier = record.get("matched_identifier")
                candidate_source = source_type
                if (
                    source_type == "identifier_link"
                    and str(matched_identifier).strip().lower()
                    in {"poe_id", "order_id"}
                ):
                    candidate_source = "order_link"

                candidate = candidates.setdefault(
                    key,
                    {
                        "value": cls._safe_value(value),
                        "sources": [],
                        "row_indices": [],
                        "strongest_source": candidate_source,
                        "supporting_records": [],
                        "measurement_compatible": True,
                        "target_itemid": cls._safe_value(target_item),
                        "target_unit": cls._safe_value(target_unit),
                    },
                )

                if candidate_source not in candidate["sources"]:
                    candidate["sources"].append(candidate_source)

                if row_index not in candidate["row_indices"]:
                    candidate["row_indices"].append(row_index)

                current_source = candidate.get(
                    "strongest_source",
                    candidate_source,
                )

                if (
                    source_priority.get(candidate_source, 99)
                    < source_priority.get(current_source, 99)
                ):
                    candidate["strongest_source"] = candidate_source

                # Keep a compact, auditable copy of the actual record
                # that supplied this candidate. This is evidence for the
                # LLM, not a deterministic replacement decision.
                candidate["supporting_records"].append(
                    {
                        "source": source_type,
                        "row_index": row_index,
                        "target_value": cls._safe_value(value),
                        "patient_id": cls._safe_value(
                            record.get("subject_id", record.get("patient_id"))
                        ),
                        "admission_id": cls._safe_value(
                            record.get("hadm_id", record.get("admission_id", record.get("encounter_id")))
                        ),
                        "order_id": cls._safe_value(
                            record.get("order_id", record.get("poe_id"))
                        ),
                        "matched_identifier": cls._safe_value(
                            record.get("matched_identifier")
                        ),
                        "itemid": cls._safe_value(
                            record.get("itemid", record.get("item_id"))
                        ),
                        "valueuom": cls._safe_value(
                            record.get("valueuom", record.get("value_uom", record.get("unit")))
                        ),
                        "charttime": cls._safe_value(
                            record.get("charttime")
                        ),
                        "scheduletime": cls._safe_value(
                            record.get("scheduletime")
                        ),
                        "storetime": cls._safe_value(
                            record.get("storetime")
                        ),
                    }
                )

        ordered = list(candidates.values())

        # Relationship strength is the primary ordering signal.
        # Frequency is intentionally NOT included.
        ordered.sort(
            key=lambda item: (
                source_priority.get(
                    item.get("strongest_source"),
                    99,
                ),
                str(item.get("value")),
            )
        )

        for candidate in ordered:
            # De-duplicate identical provenance records while preserving
            # their original order.
            unique_records = []
            seen = set()

            for record in candidate.get("supporting_records", []):
                marker = (
                    record.get("source"),
                    str(record.get("row_index")),
                )
                if marker in seen:
                    continue
                seen.add(marker)
                unique_records.append(record)

            candidate["supporting_records"] = unique_records

        return ordered

    # ========================================================
    # RECORD CONVERSION

    # ========================================================

    @classmethod
    def _records(
        cls,
        dataframe,
        indices,
        columns,
        source_type="context",
    ):
        """
        Convert selected dataframe rows into JSON-safe evidence.

        Each record includes explicit provenance metadata so the
        LLM can explain exactly where a proposed value came from.

        The original dataset row_index is intentionally preserved. It is
        the authoritative row reference used later for doctor-facing
        supporting-row traceability.
        """

        records = []

        for index in indices:
            if index not in dataframe.index:
                continue

            record = {
                "row_index": cls._safe_value(
                    index
                ),
                "source_type": source_type,
            }

            for column in columns:
                if column not in dataframe.columns:
                    continue

                record[column] = cls._safe_value(
                    dataframe.at[
                        index,
                        column,
                    ]
                )

            records.append(record)

        return records

    # ========================================================
    # FIRST EXISTING COLUMN

    # ========================================================

    @staticmethod
    def _first_existing(
        dataframe,
        columns,
    ):

        for column in columns:

            if column in dataframe.columns:

                return column

        return None

    # ========================================================
    # MISSING VALUE
    # ========================================================

    @staticmethod
    def _is_missing(
        value,
    ):

        if value is None:
            return True

        try:

            result = pd.isna(
                value
            )

            if isinstance(
                result,
                bool,
            ):

                return result

        except (
            TypeError,
            ValueError,
        ):

            pass

        return False

    # ========================================================
    # SAFE VALUE
    # ========================================================

    @staticmethod
    def _safe_value(
        value,
    ):

        if value is None:
            return None

        try:

            if pd.isna(value):

                return None

        except (
            TypeError,
            ValueError,
        ):

            pass

        if isinstance(
            value,
            pd.Timestamp,
        ):

            return value.isoformat()

        if isinstance(
            value,
            pd.Timedelta,
        ):

            return str(value)

        if hasattr(
            value,
            "item",
        ):

            try:

                return value.item()

            except (
                TypeError,
                ValueError,
            ):

                pass

        return value