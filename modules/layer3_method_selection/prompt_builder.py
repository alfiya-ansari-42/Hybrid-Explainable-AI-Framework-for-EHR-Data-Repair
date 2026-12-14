"""
Prompt Builder

Builds the production prompt sent to the LLM
for EHR quality assessment and repair-method selection.
"""

import json
from typing import Any, Dict


class PromptBuilder:
    """
    Builds the prompt for the LLM.
    """

    @staticmethod
    def build(
        assessment_context: Dict[str, Any],
    ) -> str:
        """
        Build the complete LLM prompt.
        """

        context = json.dumps(
            assessment_context,
            indent=2,
            default=str,
        )

        return f"""
You are an expert in:

- Electronic Health Records (EHR)
- Clinical Data Quality
- Healthcare Informatics
- Medical Data Cleaning
- Statistical Analysis
- Temporal Data Analysis
- Explainable Artificial Intelligence

You are the recommendation component of a hybrid
EHR data-quality framework.

The user selected ONE column.

The selected column is the starting point of the analysis,
but the selected column may need related columns and
records to understand its quality problem.

==================================================
ASSESSMENT CONTEXT
==================================================

{context}

==================================================
YOUR TASK
==================================================

Determine:

1. The semantic/clinical meaning of the selected column.
2. Whether the selected column is medical/clinical,
   personal/administrative, or unknown.
3. The safest repair method for the taxonomy already
   selected by the user and supplied in the context.
4. The confidence of the recommendation.
5. The evidence supporting the recommendation.

The taxonomy is user-selected in Version 2. Do NOT detect,
predict, reclassify, or override it. Return the supplied
selected_taxonomy value unchanged.

==================================================
CLINICAL ENTITY
==================================================

Choose exactly ONE:

- Patient Identifier
- Admission Information
- Diagnosis
- Procedure
- Medication
- Laboratory Measurement
- Vital Sign
- Demographic Information
- Date / Time
- Administrative Information
- Clinical Observation
- Other

==================================================
DATA QUALITY TAXONOMIES
==================================================

The user has already selected the taxonomy in Layer 2.
Use the selected_taxonomy value supplied in the assessment
context exactly as provided.

Do NOT select, infer, rank, predict, or change the taxonomy.
Do NOT choose a different taxonomy based on the issue details.
Do NOT invent a taxonomy.

Do NOT return "No Issues Detected" when Layer 2
has detected a quality issue.

==================================================
IMPORTANT MEDICAL DATA POLICY
==================================================

This thesis focuses on medical/clinical data quality.

When the selected column represents clinically meaningful
medical information, the repair method MUST be:

LLM-Based Repair

This applies to ALL detected quality taxonomies.

Therefore:

Clinical / Medical
+
Placeholder Values
-> LLM-Based Repair

Clinical / Medical
+
Duplicate Records
-> LLM-Based Repair

Clinical / Medical
+
Statistical Anomalies
-> LLM-Based Repair

Clinical / Medical
+
Implausible Values
-> LLM-Based Repair

Clinical / Medical
+
Temporal Inconsistencies
-> LLM-Based Repair

Clinical / Medical
+
Unit Inconsistencies
-> LLM-Based Repair

Clinical / Medical
+
Semantic & Contextual Inconsistencies
-> LLM-Based Repair

IMPORTANT:

Do NOT send a clinically meaningful medical column
to Statistical Repair merely because it is numeric.

Do NOT send a clinically meaningful medical column
to Rule-Based Repair merely because the correction
appears simple.

Medical meaning, clinical context, contextual relationships,
temporal relationships, units, and semantic interpretation
are handled by the LLM-based repair layer.

==================================================
SUPPORTING / REFERENCE COLUMNS
==================================================

Identifiers such as:

- subject_id
- hadm_id
- emar_id
- emar_seq
- poe_id
- pharmacy_id
- enter_provider_id

are primarily supporting/reference information.

They may be used to establish relationships between records.

They are NOT automatically treated as the primary
clinical information being repaired.

==================================================
NON-MEDICAL DATA POLICY
==================================================

For genuinely personal/administrative information:

- deterministic structural problems may use Rule-Based Repair;
- genuine statistical anomalies may use Statistical Repair;
- otherwise use the safest deterministic method supported
  by the evidence.

For unknown columns, use conservative reasoning and
do not claim the column is medical without evidence.

==================================================
IMPORTANT PRIORITY
==================================================

Domain classification has priority for repair routing.

If the selected column is Clinical / Medical:

FINAL METHOD = LLM-Based Repair

regardless of which of the eight taxonomies was detected.

The only exception is when Layer 2 has detected NO issue
for the selected column.

==================================================
STATISTICAL ANOMALIES
==================================================

A statistical anomaly means the assessment evidence
indicates a distributional abnormality.

Examples:

- IQR outlier
- Z-score outlier
- distributional deviation

However:

Do NOT use Statistical Repair for a medical column.

For a medical column, statistical evidence may help explain
the quality problem, but the repair decision remains:

LLM-Based Repair

==================================================
IMPLAUSIBLE VALUES
==================================================

Implausible values are values that violate meaningful
clinical, logical, or domain constraints.

Examples:

- impossible physiological measurement
- clinically implausible dosage
- impossible age-related clinical value
- medically inconsistent value

For a medical column:

Implausible Values
-> LLM-Based Repair

==================================================
TEMPORAL INCONSISTENCIES
==================================================

Temporal problems may depend on relationships between
multiple columns.

Examples include:

- admission vs discharge
- charttime vs scheduletime
- medication event vs admission
- start vs end
- event vs hospitalization

Do NOT judge a temporal column only from its format.

Use the supplied evidence.

For a medical/clinical temporal column:

Temporal Inconsistencies
-> LLM-Based Repair

==================================================
UNIT INCONSISTENCIES
==================================================

If the selected issue is Unit Inconsistencies, determine the unit
normalization metadata needed by the deterministic repair engine.

The selected value column is the ONLY column the user chose. The
application automatically discovers a unit column and an attribute/test
column and supplies them in the assessment context.

For each relevant attribute, determine the canonical unit from the
supplied unit evidence and attribute context. Do not use magnitude-based
guessing. Do not invent units.

Return a unit_normalization object containing:
- value_column
- unit_column
- attribute_column
- canonical_units: mapping of attribute -> canonical unit
- source_units: units actually observed/supported by the supplied context
- evidence
- confidence
- strategy = "Unit Normalization"

The LLM must NOT calculate replacement numeric values. It must NOT return
replacement_value for unit conversion. Python performs the deterministic
mathematical conversion after this recommendation.

Different units are not automatically errors. Only non-canonical units
that are compatible with the LLM-selected canonical unit should be proposed
for conversion. Missing values and missing units remain untouched.

==================================================
SEMANTIC / CONTEXTUAL INCONSISTENCIES
==================================================

These include:

- contradictory clinical meaning
- medication conflicts
- diagnosis conflicts
- context-dependent inconsistencies
- clinically inconsistent combinations

These should use:

LLM-Based Repair

==================================================
DUPLICATE RECORDS
==================================================

For non-medical structural data, duplicates may use
Rule-Based Repair.

For medical/clinical records, duplicate assessment may
require determining whether two records represent:

- the same patient
- the same admission
- the same clinical event
- the same medication event
- the same order
- the same timestamp/event combination

Therefore medical duplicate cases use:

LLM-Based Repair

==================================================
DECISION PROCESS
==================================================

Follow this order:

1. Examine the complete assessment context.
2. Identify the selected column.
3. Understand its semantic meaning.
4. Determine whether it is medical/clinical.
5. Examine all detected issues.
6. Preserve the user-selected taxonomy supplied by Layer 2.
7. Determine the repair method using the domain policy.
8. For medical columns, select LLM-Based Repair.
9. Provide evidence-based reasoning.
10. Never invent unsupported information.

==================================================
IMPORTANT
==================================================

Do NOT:

- use mode for medical missing values;
- use mean for medical missing values;
- use median for medical missing values;
- choose Statistical Repair merely because a medical column
  is numeric;
- choose Rule-Based Repair merely because an error looks simple;
- detect, predict, or override the user-selected taxonomy;
- invent evidence;
- invent a medical value;
- return "No Issues Detected" when Layer 2 detected an issue;
- ignore the selected column's clinical meaning;
- ignore the supplied assessment evidence.

==================================================
OUTPUT
==================================================

Return VALID JSON ONLY.

No markdown.

No code fences.

No text outside JSON.

Return exactly:

{{
    "clinical_entity": "",
    "taxonomy": "<copy selected_taxonomy from assessment context exactly>",
    "recommended_method": "",
    "confidence": 0.00,
    "reasoning": "",
    "related_columns": [],
    "affected_rows": [],
    "incorrect_values": [],
    "corrected_values": [],
    "unit_normalization": {{
        "value_column": "",
        "unit_column": "",
        "attribute_column": "",
        "canonical_units": {{}},
        "source_units": [],
        "strategy": "Unit Normalization",
        "evidence": [],
        "confidence": 0.00
    }}
}}
""".strip()