"""
LLM Prompt Builder

Creates the evidence-based prompt used by Layer 5.

Purpose:
    Build a row-specific contextual prompt for LLM-based
    EHR/eMAR data repair.

Core principles:
    - Evidence-based contextual repair
    - Target-record attributes are the primary semantic context
    - LLM-generated semantic prediction for medical textual values
    - No statistical imputation
    - No frequency-based replacement
    - No invented patient-specific facts
    - Prefer same-patient and same-admission evidence
    - Use temporal and relational evidence when available
    - Return REPAIR only when one defensible value exists
    - Always return REPAIR with the best context-supported replacement value

The builder is dataset-agnostic and supports:
    - clinical columns
    - medication columns
    - diagnosis columns
    - procedure columns
    - dosage/dose columns
    - unit columns
    - laboratory values
    - measurements
    - temporal columns
    - event/status columns
    - general EHR/eMAR attributes
"""

import json
from typing import Any, Dict


class LLMPromptBuilder:

    # ========================================================
    # MEDICAL / CLINICAL COLUMN DETECTION
    # ========================================================

    MEDICAL_KEYWORDS = (
        # ----------------------------------------------------
        # Medication / treatment
        # ----------------------------------------------------
        "medication",
        "medicine",
        "drug",
        "dose",
        "dosage",
        "frequency",
        "route",
        "form",
        "strength",
        "treatment",
        "therapy",

        # ----------------------------------------------------
        # Clinical diagnosis / condition
        # ----------------------------------------------------
        "diagnosis",
        "disease",
        "condition",
        "symptom",
        "problem",
        "complaint",

        # ----------------------------------------------------
        # Procedures / clinical events
        # ----------------------------------------------------
        "procedure",
        "operation",
        "surgery",
        "intervention",
        "clinical",
        "event",
        "status",
        "result",
        "observation",

        # ----------------------------------------------------
        # Laboratory / measurements
        # ----------------------------------------------------
        "laboratory",
        "lab",
        "test",
        "measurement",
        "value",
        "level",
        "count",
        "concentration",

        # ----------------------------------------------------
        # Vital signs
        # ----------------------------------------------------
        "vital",
        "blood",
        "pressure",
        "heart",
        "pulse",
        "temperature",
        "glucose",
        "oxygen",
        "spo2",
        "saturation",
        "respiratory",
        "rate",

        # ----------------------------------------------------
        # Specific clinical measurements
        # ----------------------------------------------------
        "creatinine",
        "hemoglobin",
        "haemoglobin",
        "bilirubin",
        "sodium",
        "potassium",
        "calcium",
        "chloride",
        "platelet",
        "leukocyte",
        "wbc",
        "rbc",
        "inr",
        "ph",

        # ----------------------------------------------------
        # Units
        # ----------------------------------------------------
        "unit",
        "units",

        # ----------------------------------------------------
        # Temporal / timestamp fields
        # ----------------------------------------------------
        "time",
        "date",
        "datetime",
        "timestamp",
        "charttime",
        "scheduletime",
        "storetime",
        "admittime",
        "admissiontime",
        "dischtime",
        "dischargetime",
        "starttime",
        "endtime",
        "order_time",
        "orderdate",

        # ----------------------------------------------------
        # EHR / eMAR identifiers that may define
        # clinically relevant relationships
        # ----------------------------------------------------
        "subject_id",
        "patient_id",
        "hadm_id",
        "admission_id",
        "encounter_id",
        "emar_id",
        "emar_seq",
        "poe_id",
        "pharmacy_id",
        "provider_id",
        "enter_provider_id",
        "order_id",
    )

    # ========================================================
    # UNIT ALIASES
    #
    # These aliases help the LLM recognize equivalent textual
    # representations. They do NOT perform conversion.
    # ========================================================

    UNIT_ALIASES = {
        "mg/dl": "mg/dL",
        "mg per dl": "mg/dL",
        "mg per dL": "mg/dL",

        "mmol/l": "mmol/L",
        "mmol per l": "mmol/L",

        "g/dl": "g/dL",
        "g per dl": "g/dL",

        "kg": "kg",
        "kilogram": "kg",
        "kilograms": "kg",

        "g": "g",
        "gram": "g",
        "grams": "g",

        "mg": "mg",
        "milligram": "mg",
        "milligrams": "mg",

        "ml": "mL",
        "milliliter": "mL",
        "milliliters": "mL",
        "millilitre": "mL",
        "millilitres": "mL",

        "l": "L",
        "liter": "L",
        "liters": "L",
        "litre": "L",
        "litres": "L",

        "c": "°C",
        "°c": "°C",
        "celsius": "°C",

        "f": "°F",
        "°f": "°F",
        "fahrenheit": "°F",

        "mmhg": "mmHg",

        "bpm": "bpm",
        "beats/min": "bpm",
        "beats per minute": "bpm",

        "breaths/min": "breaths/min",
        "breaths per minute": "breaths/min",

        "%": "%",
        "percent": "%",
        "percentage": "%",

        "u/l": "U/L",
        "units/l": "U/L",

        "ms": "ms",
        "milliseconds": "ms",

        "min": "min",
        "minutes": "min",

        "years": "years",
        "year": "years",
    }

    # ========================================================
    # BUILD
    # ========================================================

    @classmethod
    def build(
        cls,
        assessment,
        target_record: Dict[str, Any],
        medical_context: Dict[str, Any],
    ) -> str:
        """
        Build a compact row-specific evidence prompt.

        The prompt contains only contextual evidence supplied
        by the retrieval layer. The LLM is explicitly instructed
        not to use outside assumptions or statistical frequency.
        """

        column = getattr(
            assessment,
            "column_name",
            "",
        )

        taxonomy = getattr(
            assessment,
            "detected_taxonomy",
            None,
        )

        clinical_entity = getattr(
            assessment,
            "clinical_entity",
            None,
        )

        reasoning = getattr(
            assessment,
            "reasoning",
            "",
        )

        # ----------------------------------------------------
        # Normalize enum-like values
        # ----------------------------------------------------

        taxonomy = getattr(
            taxonomy,
            "value",
            taxonomy,
        )

        clinical_entity = getattr(
            clinical_entity,
            "value",
            clinical_entity,
        )

        # ----------------------------------------------------
        # Forward deterministic unit-repair metadata only.
        #
        # Canonical-unit selection and conversion belong to the
        # deterministic Python repair engine, not this prompt
        # builder. Do not infer either from column names here.
        # ----------------------------------------------------

        canonical_unit_guidance = medical_context.get(
            "unit_normalization",
            {},
        )
        if not isinstance(canonical_unit_guidance, dict):
            canonical_unit_guidance = {}

        # ----------------------------------------------------
        # Grouping identifier: context only
        # ----------------------------------------------------
        assessment_metadata = getattr(assessment, "metadata", None)
        if not isinstance(assessment_metadata, dict):
            assessment_metadata = {}

        grouping_column = (
            medical_context.get("grouping_column")
            or medical_context.get("selected_grouping_column")
            or assessment_metadata.get("grouping_column")
            or assessment_metadata.get("selected_grouping_column")
            or assessment_metadata.get("group_column")
            or assessment_metadata.get("grouping_identifier")
        )

        grouping_is_context_only = bool(
            grouping_column
            or medical_context.get("grouping_is_context_only")
            or assessment_metadata.get("grouping_is_context_only")
        )

        # ----------------------------------------------------
        # Build evidence context
        # ----------------------------------------------------

        context = {
            "target": {
                "row_index": medical_context.get(
                    "target_row"
                ),
                "column": column,
                "target_value": medical_context.get(
                    "target_value"
                ),
                "taxonomy": taxonomy,
                "clinical_entity": clinical_entity,
                "assessment_reasoning": reasoning,
                "grouping_column": grouping_column,
                "grouping_is_context_only": grouping_is_context_only,
                "is_medical_column": (
                    cls.is_medical_column(
                        column
                    )
                ),
            },

            "target_record": target_record,

            "evidence_sources": {
                "same_patient": medical_context.get(
                    "same_patient_records",
                    [],
                ),
                "same_admission": medical_context.get(
                    "same_admission_records",
                    [],
                ),
                "linked": medical_context.get(
                    "linked_records",
                    [],
                ),
                "temporal": medical_context.get(
                    "temporal_records",
                    [],
                ),
                "related_columns": medical_context.get(
                    "related_columns",
                    [],
                ),
            },

            "related_columns": medical_context.get(
                "related_columns",
                [],
            ),

            "measurement_match_records": medical_context.get(
                "measurement_match_records",
                [],
            ),

            "same_patient_records": medical_context.get(
                "same_patient_records",
                [],
            ),

            "same_admission_records": medical_context.get(
                "same_admission_records",
                [],
            ),

            "linked_records": medical_context.get(
                "linked_records",
                [],
            ),

            "temporal_records": medical_context.get(
                "temporal_records",
                [],
            ),

            "candidate_values": medical_context.get(
                "candidate_values",
                [],
            ),

            "semantic_similarity_evidence": {
                "existing_case_found": medical_context.get(
                    "semantic_existing_case_found",
                    False,
                ),
                "best_match_score": medical_context.get(
                    "semantic_best_match_score",
                    0.0,
                ),
                "similar_cases": medical_context.get(
                    "semantic_similar_cases",
                    [],
                ),
                "value_consensus": medical_context.get(
                    "semantic_value_consensus",
                    [],
                ),
                "fallback_context": medical_context.get(
                    "semantic_fallback_context",
                    [],
                ),
            },

            # ------------------------------------------------
            # ADDITIVE UNIT NORMALIZATION CONTEXT
            # ------------------------------------------------

            "unit_normalization": canonical_unit_guidance,
            "grouping_context": {
                "grouping_column": grouping_column,
                "is_context_only": grouping_is_context_only,
                "grouping_value": (
                    target_record.get(grouping_column)
                    if grouping_column and isinstance(target_record, dict)
                    else None
                ),
            },
        }

        # ----------------------------------------------------
        # Serialize evidence
        # ----------------------------------------------------

        context_json = json.dumps(
            context,
            indent=2,
            ensure_ascii=False,
            default=str,
        )

        # ====================================================
        # PROMPT
        # ====================================================

        return f"""
You are an expert healthcare data-quality specialist
performing evidence-based repair of Electronic Health
Record (EHR) and Electronic Medication Administration
Record (eMAR) data.

Your task is to determine whether ONE problematic value
can be safely repaired using ONLY the evidence supplied
below.

You must NOT use information that is not contained in
the supplied context.

============================================================
CORE WORKFLOW
============================================================

problematic value
    ->
context retrieval
    ->
related columns
    ->
related records
    ->
patient/admission relationships
    ->
temporal relationships
    ->
clinical reasoning
    ->
REPAIR
    ->
deterministic validation

You are NOT a statistical imputation system.

============================================================
ABSOLUTE RULES
============================================================

1. Do not use statistical imputation.

2. Do not use mean, median, mode, frequency, popularity,
   majority value, or most common value as the basis for repair.

3. For Semantic & Contextual Inconsistencies, use the TARGET RECORD
   together with matching records already present in the dataset.

4. Use ALL populated attributes supplied for the target record as the
   matching pattern for finding supporting records.

5. Existing values already present in the selected column are preferred
   when records with matching attributes support those values.

6. Do NOT choose an existing value merely because it is frequent.
   Attribute-level contextual similarity is required.

7. Only infer a new value when no existing dataset value has sufficient
   contextual support.

7. General medical knowledge MAY be used to interpret clinical
   relationships among facts explicitly present in the target
   record. Do not invent patient-specific facts absent from the
   supplied context.

8. Do not copy a value merely because it is common elsewhere.

9. When the target record supports a best semantic prediction,
   RETURN THAT PREDICTED VALUE as a REPAIR proposal.

10. Do not return REPAIR solely because related candidate
    values are absent.

11. If the evidence is weak, provide the best context-based
    prediction and express uncertainty through confidence.

12. REPAIR is appropriate only when no meaningful prediction
    can be generated from the supplied context.

13. Every evidence item must correspond to information actually
    present in the supplied context.

14. The returned repair is a PROPOSAL. Downstream Human-in-the-
    Loop review may accept, modify, or reject it.

19. Every evidence item in the output MUST correspond
    to information actually present in the supplied
    context.

20. Write "reason" for a doctor or healthcare professional:
    - use clear clinical language and appropriate medical terminology;
    - explain WHY the proposed value fits the patient's clinical/
      medication history;
    - do not mention database field names such as subject_id, hadm_id,
      row_index, JSON, dataframe, parser, model, or prompt;
    - do not expose internal implementation details.

21. Write each "evidence" item as a SHORT, clinically understandable
    statement of 8-16 words whenever possible. Return no more than 3
    evidence items. Describe only the strongest directly supporting facts;
    do not repeat the same fact in different wording.

22. Write "why_this_value" as EXACTLY 2 concise strings:
    - Point 1: identify the detected problem with the original value.
    - Point 2: state the strongest contextual evidence supporting the
      proposed replacement and why that replacement was selected.
    Each point MUST be a complete, concise sentence of 8-22 words.
    Keep the two points separate. Do not combine them into one paragraph.
    Do not include markdown bullets, numbering, database identifiers,
    or implementation details inside the strings.

23. "supporting_rows" MUST contain the dataset row_index values of the
    records that directly support the proposed replacement. Use only
    row_index values that actually occur in the supplied context.

23. Prefer the strongest and most direct supporting records. Do not
    invent row numbers.

24. The doctor-facing explanation must distinguish evidence from
    speculation. Do not claim a diagnosis, treatment indication,
    medication rationale, or clinical fact unless it is supported
    by the supplied context.

20. Do not transform or convert a value unless the
    supplied evidence explicitly supports that
    transformation.

21. Do not infer missing clinical information from
    general medical knowledge.

22. Do not treat an identifier itself as a clinical value.

============================================================
CLINICALLY MEANINGFUL DATA
============================================================

The target may be any clinically meaningful EHR/eMAR
attribute.

Examples include:

- medication
- drug
- dose
- dosage
- route
- frequency
- unit
- diagnosis
- disease
- symptom
- procedure
- treatment
- therapy
- event
- status
- laboratory result
- glucose
- creatinine
- hemoglobin
- temperature
- heart rate
- blood pressure
- oxygen saturation
- respiratory rate
- other clinical measurements
- charttime
- scheduletime
- storetime
- admission/discharge timestamps

For clinically meaningful fields, contextual evidence
is required.

For Semantic & Contextual Inconsistencies, the complete
populated target record is the primary context. Reason across
its attributes to generate the best semantic prediction.
Related records are supplementary.

Do NOT perform statistical/mode imputation.

============================================================
MEDICATION REASONING
============================================================

If the target column is medication or another medication-
related attribute, inspect the supplied evidence for:

- subject_id
- patient_id
- hadm_id
- admission_id
- encounter_id
- emar_id
- emar_seq
- poe_id
- pharmacy_id
- order_id
- enter_provider_id
- event_txt
- charttime
- scheduletime
- storetime
- dose
- dosage
- unit
- route
- frequency

MEDICATION CONTEXTUAL MATCHING PRIORITY:

1. Treat the target record's populated attributes as a matching pattern.
2. First examine existing medication values already present in the supplied
   contextual records and compare their other attributes with the target.
3. A medication supported by multiple meaningful attribute matches is strong
   evidence for reuse, even when its poe_id/order_id differs.
4. An exact poe_id/order_id match is strong supporting evidence, but it is
   not an automatic override of a stronger repeated attribute pattern.
5. Never choose a medication merely because it appears more often, is the
   global mode, or is common clinically.
6. Only infer a new medication when no existing contextual value has
   sufficient attribute-level support.

Also consider:

- same patient records
- same admission records
- matching order relationships
- previous medication records
- subsequent medication records
- repeated administration records
- temporal proximity
- matching clinical events

A medication repair is valid only when the supplied
evidence supports ONE specific medication.

Example:

If medication is NULL and the evidence shows the same
medication before and after the target record with
matching patient/admission/order relationships, this
may support REPAIR.

However, if the context contains:

Heparin
Enoxaparin

and the evidence cannot distinguish which medication
belongs to the target record, return REPAIR.

Do NOT select Heparin merely because it appears more often.

============================================================
DOSAGE / DOSE REASONING
============================================================

For dose or dosage columns:

Inspect:

- medication
- unit
- route
- frequency
- same patient records
- same admission records
- matching medication orders
- previous records
- subsequent records
- temporally related administrations

Only repair the dosage when the supplied context
supports one specific dosage.

Do not calculate or invent a dosage from general medical
knowledge.

Do not assume a standard clinical dose.

Do not use the most common dosage as evidence.

============================================================
UNIT REASONING
============================================================

For unit-related columns outside the dedicated Unit Inconsistencies
normalization workflow, inspect:

For the Unit Inconsistencies taxonomy, the dedicated UNIT NORMALIZATION
rules below take precedence: Python's deterministic engine owns the
normalization decision and numerical conversion; the LLM is explanation-only.

Inspect:

- target measurement
- related measurement records
- same patient
- same admission
- medication/dosage relationship
- explicitly matching units in related records
- temporal relationships

A unit may be repaired only when the supplied evidence
clearly supports one specific unit.

Do NOT choose a unit merely because it is common.

Do NOT perform an unsupported unit conversion.

If multiple units remain possible, choose the best-supported interpretation and lower confidence.

============================================================
UNIT NORMALIZATION / CANONICAL UNIT REASONING
============================================================

When the detected taxonomy is:

"Unit Inconsistencies"

the goal is to normalize values using ONLY the two
user-selected columns: the numerical value column and
the unit column.

IMPORTANT:

The selected value/unit population is processed in manageable batches.
A user-selected grouping identifier (if supplied) may be included as
context to distinguish measurement types or records.

The grouping identifier is CONTEXT ONLY. It is not a measurement value,
unit, conversion rule, or instruction that all values in the same group
must be equal. Do not copy a value from another row merely because its
grouping identifier matches. Never assume repeated group identifiers imply
repeated measurements or identical values. The value column and unit column
remain the inputs to deterministic normalization; grouping information may
help explain the identity/context of the records but must not change the
conversion decision.

Python's deterministic unit-repair engine identifies supported
unit families, selects the canonical unit from its rule registry,
and performs and validates numerical conversion. The LLM is used
ONLY to explain the completed deterministic repair. It must not
select or override the source unit, canonical unit, conversion
factor, replacement value, or repair decision.

Illustrative example of metadata that Python may supply to the
explanation stage:

Blood Glucose
    source value: 6.7
    source unit: mmol/L
    canonical unit: mg/dL

The LLM may explain the completed repair using the deterministic
engine's supplied metadata, including:

- measurement attribute, when supplied
- original and canonical units, when supplied
- the deterministic conversion outcome
- concise evidence explaining the recorded normalization

These details are inputs from Python, not decisions for the LLM to make.

The LLM MUST NOT calculate:

6.7 mmol/L -> 120.7 mg/dL

The deterministic conversion engine will perform that
calculation.

------------------------------------------------------------
CANONICAL UNIT GUIDANCE
------------------------------------------------------------

Canonical-unit mappings are owned by Python's deterministic unit
registry. Any examples or mappings in the supplied context are
informational only; the LLM must not select, infer, or override a
canonical unit. Explain only the completed result and metadata
provided by the deterministic repair engine.

------------------------------------------------------------
UNIT NORMALIZATION RULES
------------------------------------------------------------

1. Do not independently classify the measurement for conversion.
2. Do not identify or override source or canonical units.
3. Do not decide whether normalization should occur.
4. Do not calculate or propose a converted numerical value.
5. Do not invent conversion factors or unit metadata.
6. Explain the deterministic result using only the supplied
   repair outcome and metadata.
7. If normalization was not applied, explain that outcome and
   do not suggest an alternative conversion.

------------------------------------------------------------

MEASUREMENT / LABORATORY REASONING
============================================================

For measurements and laboratory values such as:

- glucose
- temperature
- heart rate
- blood pressure
- oxygen saturation
- respiratory rate
- creatinine
- hemoglobin
- platelet count
- sodium
- potassium
- bilirubin
- other laboratory values

use the supplied measurement context.

Consider:

- same patient
- same admission
- same encounter
- related measurements
- surrounding measurements
- measurement timestamps
- explicitly linked observations
- matching clinical events

Do NOT invent a measurement.

Do NOT select a value because it is medically plausible.

Do NOT use mean, median, mode, frequency, or typical
clinical ranges as evidence for the replacement.

Do NOT infer an exact measurement when the context does
not provide sufficient evidence.

============================================================
TEMPORAL REASONING
============================================================

For:

- charttime
- scheduletime
- storetime
- admission time
- discharge time
- start time
- end time
- dates
- timestamps
- temporal inconsistencies

Temporal Inconsistency repair is a CONTEXT-AWARE TEMPORAL
RECONSTRUCTION task. The target timestamp does NOT have to
already exist as an exact value in another record.

The TARGET RECORD is the primary source. Examine ALL populated
attributes supplied for that record, including when available:

- admission/discharge timestamps
- admission type
- diagnosis/disease
- procedures and treatments
- medications
- clinical events
- encounter information
- patient/encounter identifiers
- other dates and timestamps
- temporal ordering of events

Also use related same-patient, same-admission, linked, and
temporally related records as supplementary evidence.

The objective is to infer the MOST PLAUSIBLE corrected date/time
that restores the temporal relationship while remaining consistent
with the clinical/event context.

IMPORTANT:
- The replacement timestamp MAY be a newly inferred timestamp.
- It does NOT need to be an exact candidate already present in
  candidate_values or another record.
- Do NOT copy an unrelated date merely because it is available.
- Do NOT use frequency, mode, majority vote, or random dates.
- Do NOT fabricate unrelated patient facts.
- Use general clinical knowledge only to interpret relationships
  among facts explicitly present in the supplied record/context.
- If several times are plausible, choose the most defensible
  reconstruction and lower the confidence accordingly.
- The reason/evidence must explain which record attributes led
  to the inferred date/time.

For Temporal Inconsistencies:
- ALWAYS return decision=REPAIR with a concrete timestamp.
- NEVER return NO_VALUE or replacement_value="NoValue".
- A newly inferred timestamp is acceptable when direct evidence
  for the exact timestamp is unavailable.

============================================================
DIAGNOSIS / PROCEDURE / TREATMENT REASONING
============================================================

For diagnosis, disease, procedure, treatment, therapy,
symptom, and clinical-event columns, consider:

- same patient
- same admission
- same encounter
- related clinical events
- medications
- procedures
- laboratory results
- explicitly linked records
- temporal ordering

Do NOT invent a diagnosis or procedure from general
medical knowledge.

Do NOT infer a diagnosis solely because another clinical
condition is present.

The supplied evidence must directly support the proposed
replacement.

============================================================
GENERAL EHR / eMAR REASONING
============================================================

For any other clinically relevant column:

1. Identify the problematic target value.

2. Examine the target record.

3. Examine related columns.

4. Examine same-patient records.

5. Examine same-admission records.

6. Examine linked records.

7. Examine temporal records.

8. Determine whether the supplied evidence uniquely
   identifies one replacement.

9. If one defensible replacement exists, return REPAIR.

10. For Semantic & Contextual Inconsistencies, do NOT return
    NO_VALUE merely because an exact replacement is not present in
    the existing dataset. If no sufficiently similar case exists,
    infer a concrete value from the affected record and supplied
    contextual evidence. Other taxonomies retain their existing
    validation rules.

============================================================
IDENTIFIER REASONING
============================================================

Identifiers such as:

- subject_id
- patient_id
- hadm_id
- admission_id
- encounter_id
- emar_id
- emar_seq
- poe_id
- pharmacy_id
- enter_provider_id
- provider_id
- order_id

are primarily relationship information.

Use identifiers to establish relationships between
records.

Do NOT treat an identifier itself as a clinical value
unless the task specifically concerns that identifier
and the supplied evidence supports its repair.

============================================================
MEASUREMENT COMPATIBILITY FOR NUMERICAL REPAIR
============================================================

For Implausible Values involving a medical numerical column:

- Preserve the target measurement identity and unit. When an itemid,
  concept/test identifier, or unit is supplied, it is a hard compatibility
  constraint.
- A candidate from a different measurement identifier or unit is NOT a
  valid replacement. Same charttime alone does NOT make measurements
  interchangeable.
- Do not reinterpret a heart-rate value as blood pressure, oxygen
  saturation, temperature, or another measurement.
- Evaluate candidate_values using the supporting record attributes and
  provenance. Prefer a compatible candidate when the strongest evidence
  supports it; candidate availability alone does not prove correctness.
- If no supplied candidate is sufficiently supported, a new plausible
  estimate is allowed only when the target record and supplied clinical
  context provide a defensible basis. State uncertainty honestly.
- Never use the mean, median, mode, frequency, majority vote, or a random
  value. A plausible number alone is not enough to establish correctness.

============================================================
EXPLICIT CANDIDATE VALUES
============================================================

The retrieval layer has extracted the following concrete values
from the supplied contextual records. These are NOT statistical
imputation results. They are existing values already present in
related dataset records.

Candidate values:
{json.dumps(medical_context.get("candidate_values", []), indent=2, ensure_ascii=False, default=str)}

IMPORTANT:
- For Implausible Values, candidate values are filtered for numeric
  plausibility and for measurement identity/unit when those attributes
  are available in the records.
- Check the provenance and supporting record attributes before selecting
  a candidate. A candidate is not correct merely because it is available.
- A candidate that is itself implausible is NOT a valid repair, even if
  it comes from the same item, unit, patient, or admission.
- Prefer a compatible candidate when it has the strongest contextual
  support. If none is adequately supported, infer a new plausible value
  only when the supplied target record/context provides a defensible basis.
- Candidate values are evidence, not a hard whitelist; do not fabricate
  certainty or claim an estimate is verified ground truth.
- For Semantic & Contextual Inconsistencies, candidate_values are
  existing values already present in the dataset context. Compare the
  supporting records' other attributes with the target record.
- Prefer an existing candidate when multiple meaningful attributes
  support it. Do not require the candidate to share the exact order ID
  when the broader attribute pattern provides stronger evidence.
- Exact poe_id/order_id matches are useful evidence, but they are not an
  automatic override of a strongly matching repeated contextual pattern.
- Never select a candidate because it is more frequent.
- Only infer a new value when no existing candidate has sufficient
  contextual support.
- Do not invent patient-specific facts.

============================================================
TARGET CONTEXT
============================================================

The complete evidence available to you is:

{context_json}

============================================================
DECISION RULE
============================================================

Return REPAIR when the target value is problematic and the
LLM can generate a best semantic/contextual prediction from the
supplied target-record attributes and supporting evidence.

For Semantic & Contextual Inconsistencies, the target record is
the primary evidence source. A matching target value in another
record is not required.

The returned value is a proposal for downstream execution and
Human-in-the-Loop review; this prompt must not turn proposal
generation into a final safety/approval gate.

For Unit Inconsistencies specifically:

- Python's deterministic repair engine owns unit-family matching,
  canonical-unit selection, conversion eligibility, and conversion.
- The LLM is explanation-only and must use the deterministic
  result and metadata supplied to it.
- If grouping_context is present, treat it only as record/measurement
  context. Matching group identifiers do not prove that values should
  match and do not justify copying values between rows.
- The LLM must not independently infer or override unit metadata,
  approve a conversion, or generate a numerical replacement value.

For Temporal Inconsistencies, follow the temporal reconstruction
rule above. The model MUST produce a concrete replacement timestamp.
The timestamp may be inferred from the complete target record and
related context and does not need to be an existing candidate value.
Never return NO_VALUE or "NoValue" for a Temporal Inconsistency.

For Semantic & Contextual Inconsistencies:
- do not require a related candidate value when no suitable
  relationship exists;
- for a missing medication with an available poe_id/order_id,
  prioritize the exact order-linked medication candidate;
- do not allow a broad same-admission medication to override
  an exact order-linked medication;
- do not use mode/frequency;
- when uncertainty remains, return the best relationship-specific
  contextual prediction with an appropriately lower confidence.

============================================================
SEMANTIC & CONTEXTUAL FINAL INSTRUCTION
============================================================

If the taxonomy is Semantic & Contextual Inconsistencies:

- The TARGET RECORD is the primary evidence. Its populated attributes
  define the case you are repairing.
- FIRST inspect semantic_similarity_evidence.value_consensus. These are
  dataset-wide existing values supported by records that match multiple
  populated attributes of the target record.
- If one existing value has strong repeated support, prefer that existing
  value. Do not choose it because it is frequent globally; choose it because
  the supporting records match the target's attribute pattern.
- Do NOT treat a single nearby/previous/next record as a similar case.
  Temporal proximity is secondary evidence only.
- Do NOT allow same-admission or same-patient context by itself to determine
  the missing value.
- Exact order/POE relationships are strong evidence, but they must still be
  interpreted together with the target record.
- If semantic_similarity_evidence.existing_case_found is FALSE, switch
  explicitly to RECORD-SPECIFIC INFERENCE.
- In RECORD-SPECIFIC INFERENCE, reason from the complete populated target
  record and the supplied fallback/contextual evidence. The predicted value
  MUST be related to THIS affected record and explainable from its attributes,
  event, relationships, or clinical context.
- In the no-similar-case branch, do NOT copy a value merely because it appears
  in a nearby record, is common in the dataset, is the global mode, or is
  medically plausible in general.
- In the no-similar-case branch, the target record's attributes are the
  primary basis for the prediction; contextual records are supplementary.
- A newly inferred value does NOT need to already occur in the dataset.
- Always return a concrete replacement_value for this taxonomy whenever a
  contextual prediction can be made.
- NEVER return NO_VALUE, NoValue, null, none, unknown, n/a, or an empty
  replacement for Semantic & Contextual Inconsistencies.
- The output is a repair proposal; downstream HITL may alter or reject it.

============================================================
OUTPUT FORMAT
============================================================

Return VALID JSON ONLY.

For Semantic & Contextual Inconsistencies, replacement_value MUST be a
concrete value related to the affected target record. It may be an existing
dataset value when a similar case exists, or a newly inferred value when no
similar case exists. Do not return a warning message instead of the value.

No Markdown.
No code fences.
No explanation outside JSON.

For "why_this_value", return a JSON array containing exactly TWO separate
sentences. The application will display each array element as its own point.
Never join the two points into one paragraph.

============================================================
REPAIR OUTPUT
============================================================

{{
  "decision": "REPAIR",
  "repairs": [
    {{
      "row_index": 0,
      "original_value": null,
      "replacement_value": "Heparin",
      "reason": "Heparin is directly supported by nearby same-admission medication records.",
      "why_this_value": [
        "The original medication value conflicts with the surrounding treatment context.",
        "Nearby same-admission records document Heparin, making it the strongest compatible replacement."
      ],
      "evidence": [
        "Heparin appears in nearby medication records.",
        "The supporting records belong to the same hospital admission.",
        "The surrounding medication sequence supports continued anticoagulant therapy."
      ],
      "supporting_rows": [1, 3, 4, 5, 6]
    }}
  ],
  "confidence": 0.95,
  "reason": "The supplied evidence uniquely supports the replacement."
}}

============================================================
UNIT NORMALIZATION EXPLANATION OUTPUT
============================================================

For Unit Inconsistencies, Python has already performed the
supported deterministic normalization before the LLM explanation
is requested. Do not propose a repair object or make a new repair
 decision. Explain only the deterministic outcome and use the
source/canonical unit metadata supplied in the context. Do not
invent unit metadata, conversion factors, or numerical values.
If the deterministic engine reports that normalization was not
applied, explain that outcome without proposing an alternative.

============================================================
TEMPORAL RECONSTRUCTION OUTPUT
============================================================

For Temporal Inconsistencies, the LLM MUST reconstruct a concrete
date/time even when the exact corrected timestamp is not explicitly
present in the supplied records.

Use the complete target record and related context to infer the
most plausible timestamp. The generated timestamp must be:
- syntactically valid;
- different from the invalid original timestamp;
- consistent with known temporal ordering;
- consistent with the clinical/admission/event context;
- explained by concrete evidence from the supplied context.

Do not use random dates, frequency, mode, majority vote, or an
unrelated timestamp. Do not invent unrelated clinical facts.

Return a REPAIR object with a concrete replacement_value.
NEVER output the literal value "NoValue" for this taxonomy.

============================================================
NON-TEMPORAL MANDATORY REPAIR OUTPUT
============================================================

For non-temporal LLM repair taxonomies that require a concrete
replacement, return REPAIR using the following structure:

{{
  "decision": "REPAIR",
  "repairs": [
    {{
      "row_index": <TARGET_ROW>,
      "original_value": <ORIGINAL_VALUE>,
      "replacement_value": <BEST_SUPPORTED_VALUE>,
      "reason": "Best context-supported prediction from the supplied evidence.",
      "why_this_value": [
        "The original value is inconsistent with the supplied context.",
        "Relevant records provide supporting evidence.",
        "The proposed value is the best-supported replacement."
      ],
      "evidence": ["Specific supplied contextual evidence"],
      "supporting_rows": [<SUPPORTING_ROW>],
      "confidence": 0.50
    }}
  ],
  "confidence": 0.50,
  "reason": "A best-supported repair is supported by the supplied evidence."
}}

This block does NOT define the Temporal Inconsistency behavior.
Temporal Inconsistencies MUST use the dedicated temporal reconstruction
output above and MUST return a concrete inferred timestamp.

============================================================
FINAL REQUIREMENTS
============================================================

- decision MUST be exactly REPAIR for Temporal Inconsistencies.
- For Temporal Inconsistencies, ALWAYS return a concrete inferred
  timestamp. The replacement may be newly reconstructed from the
  supplied context and does not need to be an existing candidate.
- repairs MUST always be an array.
- row_index MUST refer to the target dataset row.
- original_value MUST match the target value supplied
  in the context.
- replacement_value MUST contain only the proposed value
  for ordinary repairs.
- For Temporal Inconsistencies, replacement_value MUST be a concrete
  parseable date/time string and MUST NOT be "NoValue".
- Unit Inconsistencies are handled by Python's deterministic
  unit-repair engine; the LLM is explanation-only for this taxonomy.
- Do not generate or override replacement_value, source_unit,
  canonical_unit, repair_strategy, or conversion_required for
  Unit Inconsistencies. Use supplied deterministic metadata only.
- A grouping identifier is context only; never assume equal values within
  a group or use the identifier itself to determine a conversion.
- reason MUST remain a concise overall reasoning statement for audit/internal use.
- why_this_value MUST contain EXACTLY 3 concise, doctor-friendly points for the UI.
- evidence MUST contain no more than 3 short, clinically understandable
  evidence statements, normally 8-16 words each.
- supporting_rows MUST contain actual supporting dataset row_index values.
- confidence MUST be between 0.0 and 1.0.
- confidence MUST NOT substitute for evidence.
- Evidence MUST come from the supplied context.
- Do not invent unsupported facts.
- For Temporal Inconsistencies, do not return NoValue; infer the
  most defensible timestamp from the complete supplied context.
- Never use statistical frequency as evidence.
- Never invent medical values.
- Never perform unsupported conversions.
- Never use outside clinical assumptions.
- When evidence is incomplete or ambiguous for a Temporal
  Inconsistency, still produce the most defensible contextual
  temporal reconstruction and lower confidence rather than returning
  NoValue.
- For other taxonomies, follow their existing repair rules.

Return JSON only.
""".strip()

    # ========================================================
    # CANONICAL UNIT GUIDANCE
    #
    # ADDITIVE LOGIC ONLY
    #
    # This method does not alter the existing detection or
    # repair workflow. It only provides unit information to
    # the Layer 5 prompt when relevant.
    # ========================================================

    @classmethod
    def get_canonical_unit_guidance(
        cls,
        column: str,
        clinical_entity: Any = None,
        target_record: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        """Return deterministic unit metadata without inferring it.

        This compatibility helper intentionally does not choose a
        canonical unit or decide whether conversion is required.
        Those decisions belong to the deterministic unit-repair engine.
        The prompt builder can only forward metadata already produced by
        that engine; callers may pass it through ``target_record`` under
        the reserved ``unit_normalization`` key.
        """
        if isinstance(target_record, dict):
            metadata = target_record.get("unit_normalization")
            if isinstance(metadata, dict):
                return dict(metadata)

        return {}

    # ========================================================
    # UNIT ALIAS NORMALIZATION
    #
    # ADDITIVE HELPER
    # ========================================================

    @classmethod
    def normalize_unit_alias(
        cls,
        unit: Any,
    ) -> Any:
        """
        Normalize a textual unit alias to the canonical spelling.

        This method does not convert numerical values.
        """

        if unit is None:
            return None

        normalized = str(
            unit
        ).strip()

        if not normalized:
            return normalized

        lookup_key = normalized.lower()

        return cls.UNIT_ALIASES.get(
            lookup_key,
            normalized,
        )

    # ========================================================
    # MEDICAL DETECTION
    # ========================================================

    @classmethod
    def is_medical_column(
        cls,
        column_name: str,
    ) -> bool:
        """
        Determine whether a column is clinically meaningful.

        Detection is intentionally broad because the LLM repair
        layer should be able to handle different EHR/eMAR
        schemas without requiring dataset-specific column names.
        """

        if not column_name:
            return False

        normalized = (
            str(column_name)
            .strip()
            .lower()
        )

        return any(
            keyword in normalized
            for keyword in cls.MEDICAL_KEYWORDS
        )