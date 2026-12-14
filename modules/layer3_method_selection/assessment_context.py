"""
Assessment Context

Builds the structured context that is provided to the
LLM for repair method selection.
"""

from typing import Any, Dict, List

import pandas as pd

from modules.common.ehr_dataset import EHRDataset


class AssessmentContext:
    """
    Creates the structured context sent to the LLM.
    """

    DEFAULT_SAMPLE_SIZE = 8

    # -------------------------------------------------
    # Column/domain hints
    # -------------------------------------------------

    CLINICAL_KEYWORDS = {
        "diagnosis",
        "disease",
        "condition",
        "medication",
        "medicine",
        "drug",
        "dose",
        "dosage",
        "symptom",
        "procedure",
        "treatment",
        "therapy",
        "laboratory",
        "lab",
        "glucose",
        "cholesterol",
        "creatinine",
        "hemoglobin",
        "hba1c",
        "blood",
        "pressure",
        "heart",
        "pulse",
        "oxygen",
        "spo2",
        "temperature",
        "respiratory",
        "respiration",
        "clinical",
        "observation",
        "admission",
        "discharge",
        "diagnostic",
        "imaging",
        "scan",
        "pathology",
        "pregnancy",
        "vital",
        "event",
        "charttime",
        "scheduletime",
        "storetime",
        "unit",
        "units",
        "frequency",
        "route",
        "form",
        "strength",
        "result",
        "lab_result",
        "dosage",
        "dose",
        "clinical_status",
    }

    PERSONAL_ADMIN_KEYWORDS = {
        "patient_id",
        "patientid",
        "person_id",
        "personid",
        "record_id",
        "recordid",
        "mrn",
        "medical_record_number",
        "age",
        "gender",
        "sex",
        "dob",
        "date_of_birth",
        "postcode",
        "zip",
        "address",
        "phone",
        "email",
        "occupation",
        "insurance",
        "administrative",
        "provider",
    }

    # -------------------------------------------------
    # EHR relationship / supporting columns
    # -------------------------------------------------

    RELATIONSHIP_KEYWORDS = {
        "subject_id",
        "patient_id",
        "patientid",
        "person_id",
        "hadm_id",
        "admission_id",
        "encounter_id",
        "visit_id",
        "emar_id",
        "emar_seq",
        "poe_id",
        "pharmacy_id",
        "order_id",
        "prescription_id",
        "procedure_id",
        "lab_id",
        "event_id",
        "enter_provider_id",
        "provider_id",
        "record_id",
    }

    TEMPORAL_KEYWORDS = {
        "date",
        "time",
        "datetime",
        "timestamp",
        "charttime",
        "scheduletime",
        "storetime",
        "admission_date",
        "admit_date",
        "admittime",
        "discharge_date",
        "dischtime",
        "start_date",
        "end_date",
        "starttime",
        "endtime",
    }

    # -------------------------------------------------
    # Automatic unit/attribute discovery
    # -------------------------------------------------

    UNIT_COLUMN_CANDIDATES = (
        "valueuom",
        "unit",
        "units",
        "uom",
        "measurement_unit",
        "unit_of_measure",
        "unit_of_measurement",
        "dose_unit",
        "dosage_unit",
    )

    ATTRIBUTE_COLUMN_CANDIDATES = (
        "label",
        "test",
        "measurement",
        "attribute",
        "parameter",
        "item",
        "item_name",
        "itemid",
    )

    # -------------------------------------------------
    # Medical contextual relationships
    # -------------------------------------------------

    MEDICAL_CONTEXT_RULES = {
        "medication": [
            "subject_id",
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
        ],

        "event_txt": [
            "subject_id",
            "hadm_id",
            "medication",
            "charttime",
            "scheduletime",
            "storetime",
            "emar_id",
            "emar_seq",
            "poe_id",
            "pharmacy_id",
        ],

        "charttime": [
            "subject_id",
            "hadm_id",
            "medication",
            "event_txt",
            "scheduletime",
            "storetime",
            "admission_date",
            "discharge_date",
            "admittime",
            "dischtime",
        ],

        "scheduletime": [
            "subject_id",
            "hadm_id",
            "medication",
            "event_txt",
            "charttime",
            "storetime",
            "poe_id",
            "pharmacy_id",
        ],

        "storetime": [
            "subject_id",
            "hadm_id",
            "medication",
            "event_txt",
            "charttime",
            "scheduletime",
            "poe_id",
            "pharmacy_id",
        ],
    }

    # -------------------------------------------------
    # Medical repair policy
    # -------------------------------------------------

    MEDICAL_REPAIR_POLICY = {
        "llm_only": True,
        "no_statistical_imputation": True,
        "evidence_based": True,
        "preserve_original_when_repair_failed": True,
        "max_llm_attempts": 3,
        "require_validation_before_update": True,
    }

    # Context fields that are useful across medical datasets.
    # Only fields that actually exist in the current dataset are used.
    GENERAL_MEDICAL_CONTEXT_COLUMNS = {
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
        "order_id",
        "prescription_id",
        "enter_provider_id",
        "event_id",
        "event_txt",
        "charttime",
        "scheduletime",
        "storetime",
        "admission_date",
        "admit_date",
        "admittime",
        "discharge_date",
        "dischtime",
    }

    # -------------------------------------------------
    # Main context builder
    # -------------------------------------------------

    @staticmethod
    def build(
        dataset: EHRDataset,
        column_name: str,
        sample_size: int = DEFAULT_SAMPLE_SIZE,
    ) -> Dict[str, Any]:
        """
        Build the assessment context for a selected column.

        The context contains:

        - dataset metadata
        - selected column information
        - domain classification
        - detected Layer-2 issues
        - relevant columns
        - supporting/relationship columns
        - representative values
        - contextual records for clinical columns
        """

        if dataset is None:
            raise ValueError(
                "Dataset cannot be None."
            )

        dataframe = dataset.current_data

        if dataframe is None:
            raise ValueError(
                "Dataset current_data cannot be None."
            )

        if column_name not in dataframe.columns:
            raise ValueError(
                f"Column '{column_name}' does not exist."
            )

        series = dataframe[column_name]

        # -------------------------------------------------
        # Automatic unit/attribute discovery
        # -------------------------------------------------

        unit_context = AssessmentContext._build_unit_context(
            dataframe=dataframe,
            value_column=column_name,
        )

        # -------------------------------------------------
        # Quality assessment evidence from Layer 2
        # -------------------------------------------------

        quality_assessment = dataset.profile.get(
            "quality_assessment",
            {},
        )

        # Version 2: the user selects the taxonomy in Layer 2.
        # Layer 3 must carry that selection forward, not detect it.
        selected_taxonomy = quality_assessment.get(
            "selected_taxonomy"
        )

        detected_issues = (
            quality_assessment
            .get("issues", {})
            .get(column_name, [])
        )

        # -------------------------------------------------
        # Domain classification
        # -------------------------------------------------

        domain, domain_reason = (
            AssessmentContext._classify_data_domain(
                column_name,
                series,
            )
        )

        # -------------------------------------------------
        # Actual dataframe metadata
        #
        # IMPORTANT:
        # EHRDataset.columns is an integer count.
        # Use dataframe.columns for actual names.
        # -------------------------------------------------

        dataframe_columns = [
            str(column)
            for column in dataframe.columns
        ]

        total_rows = int(
            dataframe.shape[0]
        )

        # -------------------------------------------------
        # Relevant contextual columns
        # -------------------------------------------------

        relevant_columns = (
            AssessmentContext._identify_relevant_columns(
                dataframe_columns=dataframe_columns,
                target_column=column_name,
                domain=domain,
            )
        )

        # Unit and attribute columns are supporting columns automatically
        # discovered from the selected value column. The user never needs
        # to select them manually.
        for supporting_column in (
            unit_context.get("unit_column"),
            unit_context.get("attribute_column"),
        ):
            if supporting_column and supporting_column != column_name and supporting_column not in relevant_columns:
                relevant_columns.append(supporting_column)

        # -------------------------------------------------
        # Supporting relationship columns
        # -------------------------------------------------

        relationship_columns = (
            AssessmentContext._identify_relationship_columns(
                dataframe_columns=dataframe_columns,
            )
        )

        # -------------------------------------------------
        # Medical contextual rules
        # -------------------------------------------------

        context_rules = (
            AssessmentContext._get_context_rules(
                column_name=column_name,
                dataframe_columns=dataframe_columns,
            )
        )

        # -------------------------------------------------
        # Build context
        # -------------------------------------------------

        context = {
            "dataset": {
                "rows": total_rows,
                "columns": dataframe_columns,
                "column_count": len(
                    dataframe_columns
                ),
            },

            "column": {
                "name": column_name,
                "data_type": str(series.dtype),
                "missing_values": int(
                    series.isna().sum()
                ),
                "non_null_values": int(
                    series.notna().sum()
                ),
                "unique_values": int(
                    series.nunique(
                        dropna=True
                    )
                ),
            },

            "data_domain": {
                "domain": domain,
                "reason": domain_reason,

                "method_policy": (
                    "Clinically meaningful medical "
                    "columns must use LLM-Based Repair "
                    "when repair requires clinical, "
                    "semantic, contextual, temporal, "
                    "or medical reasoning. Statistical "
                    "or deterministic methods must not "
                    "replace contextual medical reasoning."
                ),
            },

            "relevant_columns": relevant_columns,

            "unit_context": unit_context,

            "relationship_columns": (
                relationship_columns
            ),

            "medical_context_rules": (
                context_rules
            ),

            "medical_repair_policy": (
                dict(
                    AssessmentContext.MEDICAL_REPAIR_POLICY
                )
                if domain == "Clinical / Medical"
                else {}
            ),

            "statistics": (
                AssessmentContext._statistics(
                    series
                )
            ),

            "sample_values": (
                AssessmentContext._sample_values(
                    series,
                    sample_size,
                )
            ),

            "detected_issues": [
                {
                    "taxonomy": (
                        issue["taxonomy"].value
                        if hasattr(
                            issue.get("taxonomy"),
                            "value",
                        )
                        else str(
                            issue.get(
                                "taxonomy",
                                "",
                            )
                        )
                    ),
                    "count": issue.get(
                        "count",
                        0,
                    ),
                    "row_indices": issue.get(
                        "row_indices",
                        [],
                    ),
                }
                for issue in detected_issues
            ],

            "context": {
                "target_column": column_name,
                "domain": domain,

                "context_required": (
                    domain
                    == "Clinical / Medical"
                ),

                "use_related_columns": (
                    len(relevant_columns) > 0
                ),

                "use_related_records": (
                    domain
                    == "Clinical / Medical"
                ),

                "use_temporal_relationships": (
                    AssessmentContext._is_temporal_column(
                        column_name
                    )
                    or any(
                        AssessmentContext._is_temporal_column(
                            col
                        )
                        for col in relevant_columns
                    )
                ),
            },

            "task": {
                "identify_clinical_entity": True,
                "selected_taxonomy": selected_taxonomy,
                "recommend_repair_method": True,
                "provide_confidence": True,
                "provide_reasoning": True,
                "determine_unit_normalization": bool(unit_context.get("available")),

                "medical_priority": (
                    domain
                    == "Clinical / Medical"
                ),
            },
        }

        # -------------------------------------------------
        # Add contextual records for medical columns
        # -------------------------------------------------

        if domain == "Clinical / Medical":

            related_records = (
                AssessmentContext._retrieve_related_records(
                    dataframe=dataframe,
                    target_column=column_name,
                    relevant_columns=relevant_columns,
                    relationship_columns=relationship_columns,
                    sample_size=sample_size,
                )
            )

            context["related_records"] = related_records

            # Explicitly separate the target records from the surrounding
            # evidence. This makes the LLM prompt construction safer and
            # easier to explain in the Hybrid Repair layer.
            context["target_records"] = [
                record
                for record in related_records
                if record.get(column_name) is None
            ]

            # Candidate values are evidence only. They must never be treated
            # as frequency-based recommendations. The repair layer/LLM must
            # justify any selected value using contextual relationships.
            candidate_values = []
            for record in related_records:
                value = record.get(column_name)
                if value is not None and value not in candidate_values:
                    candidate_values.append(value)

            context["candidate_values_from_context"] = candidate_values

            context["medical_repair_instructions"] = [
                "Use contextual evidence from related records and relevant columns.",
                "Do not use mode, mean, median, or frequency as the repair basis.",
                "Do not invent a medical value.",
                "Prefer multiple independent supporting signals.",
                "If evidence is insufficient or ambiguous, return REPAIR_FAILED.",
                "Preserve the original value when the repair is repair_failed or fails validation.",
            ]

        else:

            context["related_records"] = []
            context["target_records"] = []
            context["candidate_values_from_context"] = []
            context["medical_repair_instructions"] = []

        return context

    # -------------------------------------------------
    # Unit context
    # -------------------------------------------------

    @staticmethod
    def _build_unit_context(
        dataframe: pd.DataFrame,
        value_column: str,
    ) -> Dict[str, Any]:
        """Discover unit/attribute columns and summarize unit evidence."""
        normalized_to_actual = {
            str(column).strip().lower().replace("-", "_").replace(" ", "_"): column
            for column in dataframe.columns
        }

        unit_column = next(
            (normalized_to_actual[name] for name in AssessmentContext.UNIT_COLUMN_CANDIDATES if name in normalized_to_actual),
            None,
        )
        attribute_column = next(
            (normalized_to_actual[name] for name in AssessmentContext.ATTRIBUTE_COLUMN_CANDIDATES
             if name in normalized_to_actual and normalized_to_actual[name] != value_column),
            None,
        )

        context: Dict[str, Any] = {
            "available": bool(unit_column and attribute_column),
            "value_column": value_column,
            "unit_column": unit_column,
            "attribute_column": attribute_column,
            "attributes": [],
            "observed_units": [],
            "unit_counts_by_attribute": {},
        }

        if not unit_column:
            context["reason"] = "No supported unit column was discovered."
            return context
        if not attribute_column:
            context["reason"] = "No supported measurement/attribute column was discovered."
            return context

        temp = dataframe[[value_column, unit_column, attribute_column]].copy()
        temp = temp[temp[value_column].notna() & temp[unit_column].notna() & temp[attribute_column].notna()]

        # Keep the evidence compact while covering the complete dataset.
        for attribute, group in temp.groupby(attribute_column, dropna=True, sort=False):
            units = group[unit_column].astype(str).str.strip()
            counts = units.value_counts(dropna=False).to_dict()
            context["attributes"].append(str(attribute))
            context["unit_counts_by_attribute"][str(attribute)] = {str(k): int(v) for k, v in counts.items()}
            for unit in counts:
                if unit not in context["observed_units"]:
                    context["observed_units"].append(str(unit))

        context["attribute_count"] = len(context["attributes"])
        context["reason"] = "Unit and attribute columns were discovered from the selected value column."
        return context

    # -------------------------------------------------
    # Domain classification
    # -------------------------------------------------

    @staticmethod
    def _classify_data_domain(
        column_name: str,
        series: pd.Series,
    ) -> tuple[str, str]:
        """
        Classify the selected column as clinical/medical,
        personal/administrative, or unknown.

        This is a routing classification and does not
        represent a medical diagnosis.
        """

        name = column_name.strip().lower()

        normalized_name = (
            name.replace("-", "_")
            .replace(" ", "_")
        )

        # ---------------------------------------------
        # Clinical / medical takes priority
        # ---------------------------------------------

        if any(
            keyword in normalized_name
            for keyword in AssessmentContext.CLINICAL_KEYWORDS
        ):
            return (
                "Clinical / Medical",
                (
                    "Column name contains a "
                    "clinical or medical indicator."
                ),
            )

        # ---------------------------------------------
        # Explicit relationship identifiers
        # are supporting columns, not medical content.
        # ---------------------------------------------

        if normalized_name in (
            AssessmentContext.RELATIONSHIP_KEYWORDS
        ):
            return (
                "Personal / Administrative",
                (
                    "Column is primarily an "
                    "identifier or relationship "
                    "reference field."
                ),
            )

        # ---------------------------------------------
        # Personal / administrative
        # ---------------------------------------------

        if any(
            keyword in normalized_name
            for keyword in AssessmentContext.PERSONAL_ADMIN_KEYWORDS
        ):
            return (
                "Personal / Administrative",
                (
                    "Column name contains a "
                    "personal or administrative indicator."
                ),
            )

        # ---------------------------------------------
        # Datetime without clinical meaning
        # ---------------------------------------------

        if pd.api.types.is_datetime64_any_dtype(
            series
        ):
            return (
                "Personal / Administrative",
                (
                    "Datetime column without a "
                    "strong clinical indicator."
                ),
            )

        return (
            "Unknown",
            "No strong domain indicator was found.",
        )

    # -------------------------------------------------
    # Relevant columns
    # -------------------------------------------------

    @staticmethod
    def _identify_relevant_columns(
        dataframe_columns: List[str],
        target_column: str,
        domain: str,
    ) -> List[str]:
        """
        Identify columns that can help interpret
        the selected column.

        This remains dataset-aware rather than sending
        the entire dataset to the LLM.
        """

        target_normalized = (
            target_column
            .strip()
            .lower()
            .replace("-", "_")
            .replace(" ", "_")
        )

        relevant = []

        # ---------------------------------------------
        # Explicit medical configuration
        # ---------------------------------------------

        configured = (
            AssessmentContext.MEDICAL_CONTEXT_RULES.get(
                target_normalized,
                [],
            )
        )

        for column in dataframe_columns:

            if column == target_column:
                continue

            normalized = (
                column
                .strip()
                .lower()
                .replace("-", "_")
                .replace(" ", "_")
            )

            if normalized in configured:
                relevant.append(column)

        # ---------------------------------------------
        # General medical supporting fields
        # ---------------------------------------------

        if domain == "Clinical / Medical":
            for column in dataframe_columns:
                if column == target_column:
                    continue

                normalized = (
                    column
                    .strip()
                    .lower()
                    .replace("-", "_")
                    .replace(" ", "_")
                )

                if normalized in AssessmentContext.GENERAL_MEDICAL_CONTEXT_COLUMNS:
                    if column not in relevant:
                        relevant.append(column)

        # ---------------------------------------------
        # Relationship identifiers
        # ---------------------------------------------

        for column in dataframe_columns:

            if column == target_column:
                continue

            normalized = (
                column
                .strip()
                .lower()
                .replace("-", "_")
                .replace(" ", "_")
            )

            if (
                normalized
                in AssessmentContext.RELATIONSHIP_KEYWORDS
            ):
                if column not in relevant:
                    relevant.append(column)

        # ---------------------------------------------
        # Temporal columns for clinical analysis
        # ---------------------------------------------

        if domain == "Clinical / Medical":

            for column in dataframe_columns:

                if column == target_column:
                    continue

                if (
                    AssessmentContext._is_temporal_column(
                        column
                    )
                ):
                    if column not in relevant:
                        relevant.append(column)

        return relevant

    # -------------------------------------------------
    # Relationship columns
    # -------------------------------------------------

    @staticmethod
    def _identify_relationship_columns(
        dataframe_columns: List[str],
    ) -> List[str]:
        """
        Identify supporting identifiers that can be used
        to retrieve related EHR records.
        """

        relationship_columns = []

        for column in dataframe_columns:

            normalized = (
                column
                .strip()
                .lower()
                .replace("-", "_")
                .replace(" ", "_")
            )

            if (
                normalized
                in AssessmentContext.RELATIONSHIP_KEYWORDS
            ):
                relationship_columns.append(
                    column
                )

        return relationship_columns

    # -------------------------------------------------
    # Medical context rules
    # -------------------------------------------------

    @staticmethod
    def _get_context_rules(
        column_name: str,
        dataframe_columns: List[str],
    ) -> List[str]:
        """
        Return only configured contextual columns that
        actually exist in the dataset.
        """

        normalized_target = (
            column_name
            .strip()
            .lower()
            .replace("-", "_")
            .replace(" ", "_")
        )

        configured = (
            AssessmentContext.MEDICAL_CONTEXT_RULES.get(
                normalized_target,
                [],
            )
        )

        normalized_to_actual = {}

        for column in dataframe_columns:

            normalized = (
                column
                .strip()
                .lower()
                .replace("-", "_")
                .replace(" ", "_")
            )

            normalized_to_actual[
                normalized
            ] = column

        result = []

        for configured_column in configured:

            actual_column = (
                normalized_to_actual.get(
                    configured_column
                )
            )

            if (
                actual_column is not None
                and actual_column != column_name
            ):
                result.append(
                    actual_column
                )

        return result

    # -------------------------------------------------
    # Related-record retrieval
    # -------------------------------------------------

    @staticmethod
    def _retrieve_related_records(
        dataframe: pd.DataFrame,
        target_column: str,
        relevant_columns: List[str],
        relationship_columns: List[str],
        sample_size: int,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve a bounded set of records relevant to
        the selected clinical column.

        Priority:

        1. same patient/subject
        2. same admission
        3. same order/clinical relationship
        4. nearby records
        """

        if dataframe.empty:
            return []

        # ---------------------------------------------
        # Target rows
        # ---------------------------------------------

        target_series = dataframe[
            target_column
        ]

        target_indices = (
            target_series[
                target_series.isna()
            ]
            .index
            .tolist()
        )

        # If no missing values exist, use representative
        # rows so the LLM can still reason about context.
        if not target_indices:

            target_indices = (
                dataframe.head(
                    min(sample_size, len(dataframe))
                )
                .index
                .tolist()
            )

        records = []

        # ---------------------------------------------
        # Determine useful relationship columns
        # ---------------------------------------------

        subject_columns = []

        for column in relationship_columns:

            normalized = (
                column
                .strip()
                .lower()
                .replace("-", "_")
                .replace(" ", "_")
            )

            if normalized in {
                "subject_id",
                "patient_id",
                "patientid",
                "person_id",
            }:
                subject_columns.append(
                    column
                )

        admission_columns = []

        for column in relationship_columns:

            normalized = (
                column
                .strip()
                .lower()
                .replace("-", "_")
                .replace(" ", "_")
            )

            if normalized in {
                "hadm_id",
                "admission_id",
                "encounter_id",
                "visit_id",
            }:
                admission_columns.append(
                    column
                )

        # ---------------------------------------------
        # Retrieve records for each target row
        # ---------------------------------------------

        max_related_records = max(
            20,
            sample_size * 4,
        )

        for target_index in target_indices:

            if target_index not in dataframe.index:
                continue

            target_row = dataframe.loc[
                target_index
            ]

            selected_indices = []

            # -----------------------------------------
            # Same subject
            # -----------------------------------------

            for column in subject_columns:

                target_value = target_row.get(
                    column
                )

                if pd.isna(target_value):
                    continue

                matches = dataframe[
                    dataframe[column]
                    == target_value
                ].index.tolist()

                for index in matches:
                    if index not in selected_indices:
                        selected_indices.append(
                            index
                        )

            # -----------------------------------------
            # Same admission
            # -----------------------------------------

            for column in admission_columns:

                target_value = target_row.get(
                    column
                )

                if pd.isna(target_value):
                    continue

                matches = dataframe[
                    dataframe[column]
                    == target_value
                ].index.tolist()

                for index in matches:
                    if index not in selected_indices:
                        selected_indices.append(
                            index
                        )

            # -----------------------------------------
            # Always include the target record
            # -----------------------------------------

            if target_index not in selected_indices:
                selected_indices.insert(
                    0,
                    target_index,
                )

            # -----------------------------------------
            # Add nearby records when available
            # -----------------------------------------

            position = dataframe.index.get_loc(
                target_index
            )

            if isinstance(position, int):

                start = max(
                    0,
                    position - sample_size,
                )

                end = min(
                    len(dataframe),
                    position + sample_size + 1,
                )

                nearby_indices = (
                    dataframe.iloc[
                        start:end
                    ]
                    .index
                    .tolist()
                )

                for index in nearby_indices:

                    if index not in selected_indices:
                        selected_indices.append(
                            index
                        )

            # -----------------------------------------
            # Convert selected records to JSON-safe
            # dictionaries
            # -----------------------------------------

            for index in selected_indices:

                if len(records) >= max_related_records:
                    break

                row = dataframe.loc[
                    index
                ]

                record = {
                    "row_index": int(index)
                }

                for column in relevant_columns:

                    if column not in dataframe.columns:
                        continue

                    value = row[column]

                    if pd.isna(value):
                        value = None
                    elif hasattr(
                        value,
                        "item",
                    ):
                        value = value.item()

                    if isinstance(
                        value,
                        pd.Timestamp,
                    ):
                        value = value.isoformat()

                    record[column] = value

                # Always include target column.
                value = row[target_column]

                if pd.isna(value):
                    value = None
                elif hasattr(
                    value,
                    "item",
                ):
                    value = value.item()

                record[
                    target_column
                ] = value

                records.append(record)

        return records

    # -------------------------------------------------
    # Temporal detection
    # -------------------------------------------------

    @staticmethod
    def _is_temporal_column(
        column_name: str,
    ) -> bool:
        """
        Determine whether a column name indicates a
        temporal/date-time field.
        """

        normalized = (
            column_name
            .strip()
            .lower()
            .replace("-", "_")
            .replace(" ", "_")
        )

        if normalized in (
            AssessmentContext.TEMPORAL_KEYWORDS
        ):
            return True

        return any(
            keyword in normalized
            for keyword in AssessmentContext.TEMPORAL_KEYWORDS
        )

    # -------------------------------------------------
    # Statistics
    # -------------------------------------------------

    @staticmethod
    def _statistics(
        series: pd.Series,
    ) -> Dict[str, Any]:
        """
        Generate basic statistics for the column.
        """

        statistics = {}

        if pd.api.types.is_numeric_dtype(
            series
        ):

            values = series.dropna()

            statistics = {
                "minimum": (
                    None
                    if values.empty
                    else float(
                        values.min()
                    )
                ),

                "maximum": (
                    None
                    if values.empty
                    else float(
                        values.max()
                    )
                ),

                "mean": (
                    None
                    if values.empty
                    else round(
                        float(
                            values.mean()
                        ),
                        4,
                    )
                ),

                "median": (
                    None
                    if values.empty
                    else round(
                        float(
                            values.median()
                        ),
                        4,
                    )
                ),

                "standard_deviation": (
                    None
                    if values.empty
                    else round(
                        float(
                            values.std()
                        ),
                        4,
                    )
                ),
            }

        return statistics

    # -------------------------------------------------
    # Sample values
    # -------------------------------------------------

    @staticmethod
    def _sample_values(
        series: pd.Series,
        sample_size: int,
    ) -> List[Any]:
        """
        Return representative non-null sample values.
        """

        samples = (
            series
            .dropna()
            .head(sample_size)
            .tolist()
        )

        cleaned_samples = []

        for value in samples:

            if hasattr(
                value,
                "item",
            ):
                value = value.item()

            if isinstance(
                value,
                pd.Timestamp,
            ):
                value = value.isoformat()

            cleaned_samples.append(
                value
            )

        return cleaned_samples