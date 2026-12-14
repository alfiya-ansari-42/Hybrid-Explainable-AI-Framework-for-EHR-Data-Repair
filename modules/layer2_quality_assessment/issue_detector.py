"""
Layer 2 - Quality Assessment
Issue Detector

Detects:
- Placeholder Values
- Duplicate Records
- Statistical Anomalies
- Implausible Values
- Temporal Inconsistencies
- Unit Inconsistencies
- Semantic & Contextual Inconsistencies

Important:
Temporal and duplicate checks may use related columns even when
the user selects only one column.
"""

from __future__ import annotations

import ast
import operator
import re
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from modules.common.taxonomy import Taxonomy


# ============================================================
# GENERAL HELPERS
# ============================================================

def _is_missing(value: Any) -> bool:
    """Return True when a value is considered missing."""
    if value is None:
        return True

    try:
        return bool(pd.isna(value))
    except Exception:
        return False


def _normalise_name(name: Any) -> str:
    """
    Normalise a column name for semantic matching.

    Examples:
        admission_date -> admissiondate
        Admission Date -> admissiondate
        adm_date       -> admdate
    """
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _column_names(dataframe: pd.DataFrame) -> List[str]:
    """Return dataframe column names as strings."""
    return [str(column) for column in dataframe.columns]


# ============================================================
# COLUMN SEMANTIC DETECTION
# ============================================================

def _is_date_like_column(series: pd.Series, column_name: str) -> bool:
    """Determine whether a column is likely temporal."""
    name = _normalise_name(column_name)

    temporal_keywords = (
        "date",
        "time",
        "datetime",
        "timestamp",
        "admission",
        "admit",
        "discharge",
        "death",
        "birth",
        "dob",
        "start",
        "end",
        "event",
        "procedure",
        "visit",
        "arrival",
        "departure",
    )

    if any(keyword in name for keyword in temporal_keywords):
        return True

    if pd.api.types.is_datetime64_any_dtype(series):
        return True

    if series.empty:
        return False

    sample = series.dropna().head(50)

    if sample.empty:
        return False

    # Parse each value independently.
    # This avoids pandas format-inference warnings when
    # the dataset contains mixed date/time representations.
    parsed = sample.map(
        lambda value: pd.to_datetime(
            value,
            errors="coerce",
        )
    )

    return parsed.notna().mean() >= 0.80


def _is_identifier_column(column_name: str) -> bool:
    """
    Determine whether a column looks like an identifier.

    This intentionally includes subject_id, patient_id, hadm_id,
    encounter_id, etc., but avoids treating every numeric column
    as an identifier.
    """
    name = _normalise_name(column_name)

    identifier_patterns = (
        r"^id$",
        r".*id$",
        r".*_id$",
        r"^id_.*",
        r".*identifier.*",
        r".*patient.*id.*",
        r".*subject.*id.*",
        r".*encounter.*id.*",
        r".*admission.*id.*",
        r".*hadm.*",
    )

    return any(re.fullmatch(pattern, name) for pattern in identifier_patterns)


def _is_subject_id_column(column_name: str) -> bool:
    """Return True for subject/patient-level identifier columns."""
    name = _normalise_name(column_name)

    return (
        name in {
            "subjectid",
            "patientid",
            "patientidentifier",
            "subjectidentifier",
        }
        or "subjectid" in name
        or "patientid" in name
    )


def _is_hadm_column(column_name: str) -> bool:
    """
    Detect MIMIC-style hospital admission identifiers.

    Examples:
        hadm_id
        hadmid
        admission_id
        admissionid
        encounter_id
    """
    name = _normalise_name(column_name)

    return (
        name in {
            "hadmid",
            "admissionid",
            "encounterid",
            "hospitaladmissionid",
        }
        or "hadmid" in name
        or "admissionid" in name
        or "encounterid" in name
    )



# ============================================================
# SAFE ARITHMETIC EXPRESSION PARSING
# ============================================================

_ARITHMETIC_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}


def _evaluate_numeric_expression_node(node: ast.AST) -> Optional[float]:
    """Evaluate a restricted numeric arithmetic AST without using eval()."""
    if isinstance(node, ast.Expression):
        return _evaluate_numeric_expression_node(node.body)

    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        value = float(node.value)
        return value if np.isfinite(value) else None

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = _evaluate_numeric_expression_node(node.operand)
        if operand is None:
            return None
        return operand if isinstance(node.op, ast.UAdd) else -operand

    if isinstance(node, ast.BinOp) and type(node.op) in _ARITHMETIC_OPERATORS:
        left = _evaluate_numeric_expression_node(node.left)
        right = _evaluate_numeric_expression_node(node.right)
        if left is None or right is None:
            return None
        # Bound exponentiation and avoid division-by-zero/overflow cases.
        if isinstance(node.op, ast.Pow) and (abs(right) > 8 or abs(left) > 1e12):
            return None
        if isinstance(node.op, ast.Div) and right == 0:
            return None
        try:
            result = _ARITHMETIC_OPERATORS[type(node.op)](left, right)
        except (ArithmeticError, OverflowError, ValueError):
            return None
        if not np.isfinite(result) or abs(result) > 1e15:
            return None
        return float(result)

    return None


def _parse_numeric_expression(value: Any) -> Optional[float]:
    """Parse a simple arithmetic quantity such as '2 x 250' or '2*250'.

    Only numeric arithmetic is accepted. Medication schedules and text such as
    '10 mg twice daily' are intentionally not interpreted as arithmetic.
    """
    if _is_missing(value) or isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        return None

    text = str(value).strip()
    if not text:
        return None

    # Convert common multiplication symbols to '*'. A lowercase/uppercase x
    # is treated as multiplication only when it appears between numeric terms.
    text = text.replace('×', '*').replace('·', '*')
    text = re.sub(r'(?<=\d)\s*[xX]\s*(?=[+-]?(?:\d|\.\d))', '*', text)
    text = text.replace(',', '.') if re.fullmatch(r'\s*[+-]?\d+,\d+\s*', text) else text

    # Restrict characters before parsing; units or arbitrary names are rejected.
    if not re.fullmatch(r'[\d\s.+*/()\-]+', text):
        return None
    if not re.search(r'[+*/()]|(?<![eE])[\-]', text):
        return None

    try:
        parsed = ast.parse(text, mode='eval')
    except (SyntaxError, ValueError):
        return None

    return _evaluate_numeric_expression_node(parsed)


# ============================================================
# UNIT INCONSISTENCY ANALYSIS
# ============================================================

_UNIT_COLUMN_CANDIDATES = (
    "valueuom",
    "unit",
    "units",
    "uom",
    "measurementunit",
    "unitofmeasure",
    "unitofmeasurement",
    "doseunit",
    "dosageunit",
)

_ATTRIBUTE_COLUMN_CANDIDATES = (
    "label",
    "test",
    "measurement",
    "attribute",
    "parameter",
    "item",
    "itemname",
    "itemid",
)

_UNIT_ALIASES = {
    # Mass
    "kg": "kg",
    "kilogram": "kg",
    "kilograms": "kg",
    "g": "g",
    "gram": "g",
    "grams": "g",
    "mg": "mg",
    "milligram": "mg",
    "milligrams": "mg",
    "lb": "lb",
    "lbs": "lb",
    "pound": "lb",
    "pounds": "lb",

    # Length
    "m": "m",
    "meter": "m",
    "meters": "m",
    "metre": "m",
    "metres": "m",
    "cm": "cm",
    "centimeter": "cm",
    "centimeters": "cm",
    "centimetre": "cm",
    "centimetres": "cm",
    "mm": "mm",
    "millimeter": "mm",
    "millimeters": "mm",
    "millimetre": "mm",
    "millimetres": "mm",

    # Volume
    "l": "L",
    "liter": "L",
    "liters": "L",
    "litre": "L",
    "litres": "L",
    "ml": "mL",
    "milliliter": "mL",
    "milliliters": "mL",
    "millilitre": "mL",
    "millilitres": "mL",

    # Temperature
    "f": "°F",
    "°f": "°F",
    "fahrenheit": "°F",
    "degf": "°F",
    "degf": "°F",
    "degreef": "°F",
    "degreesf": "°F",
    "c": "°C",
    "°c": "°C",
    "k": "K",
    "kelvin": "K",
    "celsius": "°C",
    "degc": "°C",
    "degreec": "°C",
    "degreesc": "°C",

    # Common laboratory units
    "mg/dl": "mg/dL",
    "mg/dl.": "mg/dL",
    "mgdl": "mg/dL",
    "mmol/l": "mmol/L",
    "mmol/l.": "mmol/L",
    "mmoll": "mmol/L",
    "g/dl": "g/dL",
    "gd/l": "g/dL",
    "gdl": "g/dL",
    "g/l": "g/L",
    "gl": "g/L",
    "pg": "pg",
    "ng": "ng",
    "ug": "µg",
    "mcg": "µg",
    "µg": "µg",
    "ug/ml": "µg/mL",
    "mcg/ml": "µg/mL",
    "µg/ml": "µg/mL",
    "ng/ml": "ng/mL",
    "iu/l": "IU/L",
    "iul": "IU/L",
    "meq/l": "mEq/L",
    "meql": "mEq/L",
    "mmhg": "mmHg",
    "mm hg": "mmHg",
    "cmh2o": "cmH2O",
    "cm h2o": "cmH2O",
    "kpa": "kPa",
    "ma": "mA",
    "mv": "mV",
    "l/min": "L/min",
    "ml/min": "mL/min",
    "insp/min": "insp/min",
    "inspirations/min": "insp/min",
    "inch": "in",
    "inches": "in",
    "in": "in",
    "bpm": "bpm",
    "milli-bpm": "milli-bpm",
    "millibpm": "milli-bpm",
    "beats/min": "bpm",
    "beats/minute": "bpm",
    "beats per minute": "bpm",
    "beats/s": "beats/s",
    "beats/sec": "beats/s",
    "beats/second": "beats/s",
    "beats per second": "beats/s",
    "bps": "beats/s",
    "breaths/min": "breaths/min",
    "breaths/hour": "breaths/hour",
    "breaths/hr": "breaths/hour",
    "breaths per hour": "breaths/hour",
    "breaths/minute": "breaths/min",
    "breaths per minute": "breaths/min",
    "breaths/s": "breaths/s",
    "breaths/sec": "breaths/s",
    "breaths/second": "breaths/s",
    "breaths per second": "breaths/s",
    "k/ul": "K/uL",
    "kul": "K/uL",
    "m/ul": "m/uL",
    "mul": "m/uL",
    "m/ul.": "m/uL",
    "fl": "fL",
    "sec": "s",
    "secs": "s",
    "second": "s",
    "seconds": "s",
    "s": "s",
    "min": "min",
    "mins": "min",
    "minute": "min",
    "minutes": "min",
    "h": "h",
    "hr": "h",
    "hrs": "h",
    "hour": "h",
    "hours": "h",
    "%": "%",
    "percent": "%",
    "percentage": "%",
    "fraction": "fraction",
    "units": "units",
    "decimal": "fraction",

    # ---------------------------------------------------------
    # Additional medical/laboratory units
    # ---------------------------------------------------------
    "umol/l": "µmol/L",
    "umol/l.": "µmol/L",
    "µmol/l": "µmol/L",
    "μmol/l": "µmol/L",
    "micromol/l": "µmol/L",
    "micromole/l": "µmol/L",
    "mmol/mol": "mmol/mol",
    "mol/l": "mol/L",
    "mol/litre": "mol/L",
    "mol/liter": "mol/L",
    "mol/l": "mol/L",
    "mg/l": "mg/L",
    "mgl": "mg/L",
    "mg/ml": "mg/mL",
    "mg/ml.": "mg/mL",
    "ug/l": "µg/L",
    "mcg/l": "µg/L",
    "µg/l": "µg/L",
    "ug/dl": "µg/dL",
    "mcg/dl": "µg/dL",
    "µg/dl": "µg/dL",
    "ng/l": "ng/L",
    "ng/dl": "ng/dL",
    "pg/ml": "pg/mL",
    "pg/l": "pg/L",
    "u/l": "U/L",
    "iu/l": "IU/L",
    "iu/ml": "IU/mL",
    "u/ml": "U/mL",
    "units/l": "U/L",
    "units/ml": "U/mL",
    "meq/l": "mEq/L",
    "mmol/kg": "mmol/kg",
    "mosm/kg": "mOsm/kg",
    "osm/kg": "Osm/kg",
    "mosm/l": "mOsm/L",
    "osm/l": "Osm/L",
    "10^9/l": "10^9/L",
    "10e9/l": "10^9/L",
    "x10^9/l": "10^9/L",
    "10*9/l": "10^9/L",
    "10^12/l": "10^12/L",
    "10e12/l": "10^12/L",
    "x10^12/l": "10^12/L",
    "10*12/l": "10^12/L",
    "m/ul": "M/uL",
    "m/µl": "M/uL",
    "m/μl": "M/uL",
    "ml/h": "mL/h",
    "l/h": "L/h",
    "ml/day": "mL/day",
    "l/day": "L/day",
    "ml/24h": "mL/day",
    "l/24h": "L/day",
    "min^-1": "1/min",
    "1/min": "1/min",
    "hz": "Hz",
    "kcal": "kcal",
    "kj": "kJ",
    "fl": "fL",
    "pl": "pL",
    "nl": "nL",
    "ml/kg": "mL/kg",
    "ml/kg/min": "mL/kg/min",
    "ml/min/kg": "mL/min/kg",
    "meq/kg": "mEq/kg",

}

_UNIT_FAMILIES = {
    # Physical dimensions
    "kg": "mass", "g": "mass", "mg": "mass", "lb": "mass",
    "pg": "mass", "ng": "mass", "µg": "mass",
    "m": "length", "cm": "length", "mm": "length", "in": "length",
    "L": "volume", "mL": "volume",
    "mL/h": "flow_volume_time", "L/h": "flow_volume_time",
    "mL/day": "flow_volume_time", "L/day": "flow_volume_time",
    "°F": "temperature", "°C": "temperature", "K": "temperature",
    "s": "time", "min": "time", "h": "time",
    "mmHg": "pressure", "cmH2O": "pressure", "kPa": "pressure",

    # Laboratory concentration units.  Analyte-specific mass↔molar
    # conversions are handled only by the repair layer when a measurement
    # context is explicitly available; the detector still recognises them.
    "mg/dL": "concentration_mass_mg",
    "mg/L": "concentration_mass_mg",
    "mg/mL": "concentration_mass_mg",
    "µg/dL": "concentration_mass_ug",
    "µg/L": "concentration_mass_ug",
    "ng/dL": "concentration_mass_ng",
    "ng/L": "concentration_mass_ng",
    "ng/mL": "concentration_mass_ng",
    "pg/L": "concentration_mass_pg",
    "pg/mL": "concentration_mass_pg",
    "g/dL": "concentration_mass_g",
    "g/L": "concentration_mass_g",
    "mmol/L": "concentration_molar",
    "µmol/L": "concentration_micromolar",
    "mol/L": "concentration_molar",
    "mmol/mol": "ratio_molar", "mmol/kg": "molar_per_mass", "mEq/kg": "electrolyte_per_mass",

    # Clinical measurement families
    "IU/L": "activity", "U/L": "activity", "IU/mL": "activity", "U/mL": "activity",
    "mEq/L": "electrolyte",
    "K/uL": "cell_count_k", "10^9/L": "cell_count_k",
    "M/uL": "cell_count_m", "10^12/L": "cell_count_m",
    "fL": "volume_cell", "pL": "volume_cell_p", "nL": "volume_cell_n",
    "mL/kg": "volume_per_mass", "mL/kg/min": "flow_per_mass", "mL/min/kg": "flow_per_mass_alt",
    "mOsm/kg": "osmolality", "Osm/kg": "osmolality",
    "mOsm/L": "osmolarity", "Osm/L": "osmolarity",
    "mV": "electrical_potential", "mA": "current",
    "L/min": "flow_volume", "mL/min": "flow_volume",
    "bpm": "rate_heart", "milli-bpm": "rate_heart", "beats/s": "rate_heart", "1/min": "rate_heart",
    "breaths/min": "rate_respiratory", "breaths/hour": "rate_respiratory", "breaths/s": "rate_respiratory", "insp/min": "rate_respiratory",
    "%": "percentage", "fraction": "percentage",
    "units": "count_units",
    "Hz": "frequency",
    "kcal": "energy", "kJ": "energy",
    "pL": "volume_cell_p", "nL": "volume_cell_n",
    "mL/kg": "volume_per_mass", "mL/kg/min": "flow_per_mass", "mL/min/kg": "flow_per_mass_alt",
}

# Layer-2 compatibility is conservative.  Pairs below are valid without
# knowing which analyte produced the value.  Molar↔mass concentration pairs
# are intentionally NOT placed here because their factor depends on the
# analyte molecular weight.
_GENERIC_COMPATIBLE_PAIRS = {
    frozenset(("kg", "g")), frozenset(("kg", "mg")), frozenset(("kg", "lb")),
    frozenset(("g", "mg")), frozenset(("g", "lb")), frozenset(("mg", "lb")),
    frozenset(("ng", "µg")), frozenset(("µg", "mg")), frozenset(("pg", "ng")),
    frozenset(("m", "cm")), frozenset(("m", "mm")), frozenset(("cm", "mm")), frozenset(("in", "cm")),
    frozenset(("L", "mL")),
    frozenset(("°F", "°C")), frozenset(("K", "°C")),
    frozenset(("s", "min")), frozenset(("s", "h")), frozenset(("min", "h")),
    frozenset(("mmHg", "kPa")), frozenset(("mmHg", "cmH2O")), frozenset(("kPa", "cmH2O")),
    frozenset(("bpm", "beats/s")), frozenset(("bpm", "1/min")), frozenset(("milli-bpm", "bpm")),
    frozenset(("breaths/min", "breaths/s")), frozenset(("breaths/hour", "breaths/min")),
    frozenset(("%", "fraction")),
    frozenset(("g/dL", "g/L")),
    frozenset(("mg/dL", "mg/L")), frozenset(("mg/dL", "mg/mL")),
    frozenset(("µg/dL", "µg/L")), frozenset(("ng/dL", "ng/L")),
    frozenset(("ng/mL", "µg/L")), frozenset(("ng/L", "pg/mL")),
    frozenset(("µg/L", "ng/mL")), frozenset(("pg/L", "pg/mL")),
    frozenset(("IU/L", "U/L")), frozenset(("IU/mL", "U/mL")),
    frozenset(("IU/L", "IU/mL")), frozenset(("U/L", "U/mL")),
    frozenset(("K/uL", "10^9/L")), frozenset(("M/uL", "10^12/L")),
    frozenset(("L/min", "mL/min")),
    frozenset(("L/h", "mL/h")), frozenset(("L/day", "mL/day")),
    frozenset(("mOsm/kg", "Osm/kg")), frozenset(("mOsm/L", "Osm/L")),
    frozenset(("kcal", "kJ")),
}

def _normalise_unit_text(value: Any) -> str:
    """Normalise a unit string for alias lookup."""
    if _is_missing(value):
        return ""
    text = str(value).strip().lower()
    text = text.replace("μ", "µ")
    text = text.replace(" ", "")
    text = text.replace("⁄", "/")
    return text


def _canonicalize_unit(value: Any) -> Optional[str]:
    """
    Convert common textual unit aliases to one canonical spelling.

    Unknown units return None. No unit is inferred from numeric magnitude.
    """
    normalised = _normalise_unit_text(value)
    if not normalised:
        return None

    if normalised in _UNIT_ALIASES:
        return _UNIT_ALIASES[normalised]

    # Safe punctuation/case variants.
    compact = re.sub(r"[^a-z0-9µ°/%]", "", normalised)
    if compact in _UNIT_ALIASES:
        return _UNIT_ALIASES[compact]

    return None


def _find_unit_column(
    dataframe: pd.DataFrame,
    selected_value_column: str,
) -> Optional[str]:
    """Automatically discover the unit column for a selected value column."""
    columns = _column_names(dataframe)

    # Prefer exact semantic candidates.
    normalised_map = {
        _normalise_name(column): column
        for column in columns
    }

    for candidate in _UNIT_COLUMN_CANDIDATES:
        key = _normalise_name(candidate)
        if key in normalised_map:
            return normalised_map[key]

    # Conservative fallback: a column whose name clearly contains
    # unit/UOM semantics.
    for column in columns:
        if column == selected_value_column:
            continue
        name = _normalise_name(column)
        if (
            name in {"unit", "units", "uom"}
            or "unitofmeasure" in name
            or "unitofmeasurement" in name
            or name.endswith("uom")
        ):
            return column

    return None


def _find_attribute_column(
    dataframe: pd.DataFrame,
    selected_value_column: str,
    unit_column: Optional[str],
) -> Optional[str]:
    """
    Automatically discover the measurement/test/attribute column.

    Preference is given to human-readable measurement labels, followed by
    item/identifier fields commonly used by EHR datasets such as itemid.
    """
    columns = _column_names(dataframe)
    normalised_map = {
        _normalise_name(column): column
        for column in columns
    }

    # For EHR tables, an explicit measurement identifier such as itemid
    # is the safest grouping key because different itemids can represent
    # different measurements even when their values look similar.  Prefer
    # it over generic labels whenever it is available.
    for candidate in ("itemid", "item_id", "measurement_id", "concept_id"):
        key = _normalise_name(candidate)
        candidate_column = normalised_map.get(key)
        if candidate_column is not None and candidate_column not in {selected_value_column, unit_column}:
            return candidate_column

    # Otherwise prefer a human-readable measurement/test identifier.
    for candidate in _ATTRIBUTE_COLUMN_CANDIDATES:
        key = _normalise_name(candidate)
        candidate_column = normalised_map.get(key)

        if candidate_column is None:
            continue
        if candidate_column in {selected_value_column, unit_column}:
            continue

        return candidate_column

    # Conservative semantic fallback.
    for column in columns:
        if column in {selected_value_column, unit_column}:
            continue

        name = _normalise_name(column)
        if (
            "measurement" in name
            or "test" in name
            or "parameter" in name
            or name.startswith("item")
        ):
            return column

    return None


def _units_are_compatible(
    source_unit: Optional[str],
    target_unit: Optional[str],
) -> bool:
    """Return True only for explicitly supported unit pairs."""
    if not source_unit or not target_unit:
        return False
    if source_unit == target_unit:
        return True

    return frozenset((source_unit, target_unit)) in _GENERIC_COMPATIBLE_PAIRS


def _select_candidate_canonical_unit(
    unit_series: pd.Series,
) -> Optional[str]:
    """
    Select the most frequent observed canonical unit as a candidate.

    This is ONLY evidence for Layer 2. It is not the final repair decision;
    Layer 3/LLM remains responsible for choosing/justifying the canonical unit.
    """
    canonical = unit_series.map(_canonicalize_unit)
    canonical = canonical.dropna()

    if canonical.empty:
        return None

    counts = canonical.value_counts()
    return str(counts.index[0])


def _medical_context_name(value: Any) -> str:
    text = str(value or "").strip().lower().replace("_", " ").replace("-", " ")
    return re.sub(r"\s+", " ", text).strip()


def _contextual_unit_family(unit: Optional[str], measurement_context: Optional[str] = None) -> Optional[str]:
    if not unit:
        return None
    context = _medical_context_name(measurement_context)
    analyte_units = {
        "glucose": {"mg/dL", "mmol/L"},
        "blood glucose": {"mg/dL", "mmol/L"},
        "creatinine": {"mg/dL", "mg/L", "µmol/L"},
        "potassium": {"mmol/L", "µmol/L"},
        "bilirubin": {"mg/dL", "µmol/L"},
        "urea": {"mg/dL", "mmol/L"},
        "bun": {"mg/dL", "mmol/L"},
        "cholesterol": {"mg/dL", "mg/L", "mmol/L"},
        "total cholesterol": {"mg/dL", "mg/L", "mmol/L"},
        "hdl": {"mg/dL", "mmol/L"},
        "hdl cholesterol": {"mg/dL", "mmol/L"},
        "ldl": {"mg/dL", "mmol/L"},
        "ldl cholesterol": {"mg/dL", "mmol/L"},
        "triglycerides": {"mg/dL", "mmol/L"},
        "uric acid": {"mg/dL", "mmol/L"},
        "lactate": {"mg/dL", "mmol/L"},
        "calcium": {"mg/dL", "mmol/L"},
        "magnesium": {"mg/dL", "mmol/L"},
        "phosphate": {"mg/dL", "mmol/L"},
        "phosphorus": {"mg/dL", "mmol/L"},
        "hba1c": {"%", "mmol/mol"},
        "hemoglobin a1c": {"%", "mmol/mol"},
        "glycated hemoglobin": {"%", "mmol/mol"},
    }
    for name, units in analyte_units.items():
        if name in context and unit in units:
            return f"medical::{name}"
    return _UNIT_FAMILIES.get(unit)


def _contextual_canonical_unit(unit: Optional[str], measurement_context: Optional[str] = None) -> Optional[str]:
    if not unit:
        return None
    context = _medical_context_name(measurement_context)

    # Measurement-specific canonical units take precedence over generic
    # physical-family defaults. This is essential when a dataset contains
    # only non-canonical units (for example, every weight recorded in grams):
    # detection must not depend on observing a mixture of units.
    contextual_defaults = {
        "body weight": "kg",
        "weight": "kg",
        "medication dose": "mg",
        "dose": "mg",
        "dosage": "mg",
        "height": "cm",
        "body height": "cm",
        "temperature": "°C",
        "body temperature": "°C",
        "body temp": "°C",
        "ast": "U/L",
        "alt": "U/L",
        "blood pressure": "mmHg",
        "systolic blood pressure": "mmHg",
        "diastolic blood pressure": "mmHg",
        "central venous pressure": "mmHg",
        "heart rate": "bpm",
        "pulse": "bpm",
        "respiratory rate": "breaths/min",
        "respiration rate": "breaths/min",
        "oxygen saturation": "%",
        "spo2": "%",
        "fio2": "%",
        "urine output": "mL",
        "fluid volume": "mL",
        "volume": "mL",
        "glucose": "mg/dL",
        "blood glucose": "mg/dL",
        "blood sugar": "mg/dL",
        "creatinine": "mg/dL",
        "bilirubin": "mg/dL",
        "urea": "mg/dL",
        "blood urea nitrogen": "mg/dL",
        "bun": "mg/dL",
        "potassium": "mmol/L",
        "sodium": "mmol/L",
        "chloride": "mmol/L",
        "bicarbonate": "mmol/L",
        "cholesterol": "mg/dL",
        "total cholesterol": "mg/dL",
        "hdl": "mg/dL",
        "hdl cholesterol": "mg/dL",
        "ldl": "mg/dL",
        "ldl cholesterol": "mg/dL",
        "triglycerides": "mg/dL",
        "uric acid": "mg/dL",
        "lactate": "mmol/L",
        "calcium": "mg/dL",
        "magnesium": "mmol/L",
        "phosphate": "mg/dL",
        "phosphorus": "mg/dL",
        "hemoglobin": "g/dL",
        "haemoglobin": "g/dL",
        "albumin": "g/dL",
        "crp": "mg/L",
        "c reactive protein": "mg/L",
        "pao2": "mmHg",
        "paco2": "mmHg",
        "peep": "cmH2O",
        "tidal volume": "mL",
        "minute ventilation": "L/min",
        "oxygen flow": "L/min",
    }

    # Match longer names first so a specific measurement is preferred.
    for name, canonical in sorted(
        contextual_defaults.items(), key=lambda item: len(item[0]), reverse=True
    ):
        if name in context:
            source_family = _contextual_unit_family(unit, context)
            target_family = _contextual_unit_family(canonical, context)
            if source_family is not None and source_family == target_family:
                return canonical

    if "hba1c" in context or "hemoglobin a1c" in context or "glycated hemoglobin" in context:
        if unit in {"%", "mmol/mol"}:
            return "%"
    defaults = {
        "glucose": "mg/dL", "blood glucose": "mg/dL", "creatinine": "mg/dL", "bilirubin": "mg/dL",
        "urea": "mg/dL", "bun": "mg/dL", "potassium": "mmol/L",
        "cholesterol": "mg/dL", "total cholesterol": "mg/dL",
        "hdl": "mg/dL", "hdl cholesterol": "mg/dL", "ldl": "mg/dL", "ldl cholesterol": "mg/dL",
        "triglycerides": "mg/dL", "uric acid": "mg/dL", "lactate": "mmol/L", "calcium": "mg/dL",
        "magnesium": "mmol/L", "phosphate": "mg/dL", "phosphorus": "mg/dL",
    }
    for name, canonical in defaults.items():
        if name in context and unit in {"mg/dL", "mg/L", "mmol/L", "µmol/L"}:
            source_family = _contextual_unit_family(unit, context)
            target_family = _contextual_unit_family(canonical, context)
            if source_family is not None and source_family == target_family:
                return canonical
    family = _UNIT_FAMILIES.get(unit)
    canonical_by_family = {
        "mass": "g", "length": "cm", "volume": "mL", "flow_volume_time": "mL/h",
        "temperature": "°C", "time": "min", "pressure": "mmHg", "rate_heart": "bpm",
        "rate_respiratory": "breaths/min", "percentage": "%", "concentration_mass_mg": "mg/dL",
        "concentration_mass_ug": "µg/L", "concentration_mass_ng": "ng/mL", "concentration_mass_pg": "pg/L",
        "concentration_mass_g": "g/dL", "concentration_molar": "mmol/L", "concentration_micromolar": "µmol/L",
        "ratio_molar": "mmol/mol", "electrolyte": "mEq/L", "activity": "IU/L", "cell_count_k": "K/uL",
        "cell_count_m": "M/uL", "volume_cell": "fL", "volume_cell_p": "pL", "volume_cell_n": "nL",
        "volume_per_mass": "mL/kg", "flow_per_mass": "mL/kg/min", "flow_per_mass_alt": "mL/kg/min",
        "osmolality": "mOsm/kg", "osmolarity": "mOsm/L",
        "electrical_potential": "mV", "current": "mA", "flow_volume": "mL/min", "count_units": "units",
        "frequency": "Hz", "energy": "kcal",
        "volume_per_mass": "mL/kg", "flow_per_mass": "mL/kg/min", "flow_per_mass_alt": "mL/kg/min",
    }
    return canonical_by_family.get(family)


def _detect_unit_inconsistencies(
    dataframe: pd.DataFrame,
    selected_value_column: str,
    unit_column: Optional[str] = None,
    measurement_context: Optional[str] = None,
    grouping_column: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Detect unit normalization candidates and supported arithmetic expressions.

    The user may select a grouping identifier (for example medication name or
    itemid), a value column, and a unit column. Grouping is comparison context;
    it is not evidence that all values in a group must be identical.

    Layer 2 detects candidates only. Layer 5 performs the actual repair.
    """
    if unit_column is None:
        unit_column = _find_unit_column(
            dataframe,
            selected_value_column,
        )

    if (
        unit_column is None
        or unit_column not in dataframe.columns
        or unit_column == selected_value_column
    ):
        return {
            "detected": False,
            "count": 0,
            "rows": [],
            "unit_column": unit_column,
            "attribute_column": None,
            "grouping_column": grouping_column,
            "groups": [],
            "repair_failed_rows": [],
            "expression_rows": [],
            "expression_values": {},
            "scanned_rows": 0,
            "reason": "A valid separate unit column was not found.",
        }

    # Canonical units are deliberately determined from a safe physical
    # family.  Analyte-specific molar↔mass conversions are NOT inferred
    # here because their factors depend on molecular weight.
    global_canonical = {
        "mass": "g", "length": "cm", "volume": "mL",
        "temperature": "°C", "time": "min", "pressure": "mmHg",
        "rate_heart": "bpm", "rate_respiratory": "breaths/min",
        "percentage": "%", "concentration_mass_mg": "mg/dL",
        "concentration_mass_ug": "µg/L", "concentration_mass_ng": "ng/mL",
        "concentration_mass_pg": "pg/mL", "concentration_mass_g": "g/dL",
        "concentration_molar": "mmol/L", "concentration_micromolar": "µmol/L",
        "ratio_molar": "mmol/mol", "electrolyte": "mEq/L",
        "activity": "IU/L", "cell_count_k": "K/uL", "cell_count_m": "M/uL",
        "volume_cell": "fL", "volume_cell_p": "pL", "volume_cell_n": "nL",
        "volume_per_mass": "mL/kg", "flow_per_mass": "mL/kg/min", "flow_per_mass_alt": "mL/kg/min",
        "osmolality": "mOsm/kg", "osmolarity": "mOsm/L",
        "electrical_potential": "mV", "current": "mA",
        "flow_volume": "mL/min", "flow_volume_time": "mL/h",
        "count_units": "units", "frequency": "Hz", "energy": "kcal",
        "volume_per_mass": "mL/kg", "flow_per_mass": "mL/kg/min", "flow_per_mass_alt": "mL/kg/min",
    }

    global_families = {
        unit: family for unit, family in _UNIT_FAMILIES.items()
    }

    valid_grouping_column = (
        grouping_column
        if grouping_column in dataframe.columns
        and grouping_column not in {selected_value_column, unit_column}
        else None
    )
    selected_columns = [selected_value_column, unit_column]
    if valid_grouping_column is not None:
        selected_columns.append(valid_grouping_column)

    # A human-readable measurement label can provide analyte context for
    # unit families such as glucose (mg/dL vs mmol/L). This is separate from
    # the optional grouping identifier, which never implies equal values.
    context_column = None
    # Always search for a descriptive measurement label. The caller may pass
    # the selected value-column name as a fallback measurement_context, which
    # must not prevent us from finding the actual label column (e.g. "label").
    normalized_columns = {
        _normalise_name(column): column for column in _column_names(dataframe)
    }
    for candidate in (
        "label", "measurement_name", "test_name", "item_name",
        "parameter_name", "measurement", "test", "parameter",
    ):
        candidate_column = normalized_columns.get(_normalise_name(candidate))
        if candidate_column is not None and candidate_column not in {
            selected_value_column, unit_column, valid_grouping_column
        }:
            context_column = candidate_column
            break
    if context_column is not None and context_column not in selected_columns:
        selected_columns.append(context_column)

    working = dataframe[selected_columns].copy()

    # ---------------------------------------------------------
    # IMPORTANT: Unit Inconsistency must inspect the COMPLETE
    # selected numerical/unit pair during Quality Assessment.
    # We therefore explicitly account for every non-null value
    # in both selected columns before deciding which rows are
    # inconsistent. Rows with both values present form the
    # complete pair that can participate in unit analysis.
    # ---------------------------------------------------------
    value_non_null_mask = ~working[selected_value_column].map(_is_missing)
    unit_non_null_mask = ~working[unit_column].map(_is_missing)
    complete_pair_mask = value_non_null_mask & unit_non_null_mask

    non_null_value_rows = working.index[value_non_null_mask].tolist()
    non_null_unit_rows = working.index[unit_non_null_mask].tolist()
    complete_pair_rows = working.index[complete_pair_mask].tolist()
    missing_value_rows = working.index[unit_non_null_mask & ~value_non_null_mask].tolist()
    missing_unit_rows = working.index[value_non_null_mask & ~unit_non_null_mask].tolist()

    # Only complete non-null value/unit pairs are eligible for unit
    # normalization analysis. Missing cells are reported as coverage
    # metadata, not silently treated as unit inconsistencies.
    working = working.loc[complete_pair_mask].copy()

    working["_canonical_unit"] = working[
        unit_column
    ].map(_canonicalize_unit)

    affected_rows = []
    repair_failed_rows = []
    expression_rows = []
    expression_values: Dict[Any, float] = {}
    groups = []

    # Resolve row-level measurement context and unit family first. The
    # optional grouping column is the primary comparison key when supplied;
    # otherwise use a descriptive measurement label if available. Never
    # compare unrelated records globally just because they share a value column.
    row_info: Dict[Any, Dict[str, Any]] = {}
    for row_index, row in working.iterrows():
        source_unit = row["_canonical_unit"]
        parsed_expression = _parse_numeric_expression(row[selected_value_column])
        if parsed_expression is not None:
            expression_rows.append(row_index)
            expression_values[row_index] = parsed_expression

        row_context = None
        if context_column is not None:
            row_label = row.get(context_column)
            if not _is_missing(row_label) and str(row_label).strip():
                row_context = str(row_label).strip()
        if row_context is None and measurement_context is not None:
            row_context = str(measurement_context).strip()

        if source_unit is None:
            repair_failed_rows.append(row_index)
            row_info[row_index] = {
                "source_unit": None, "family": None, "canonical_unit": None,
                "context": row_context,
            }
            continue

        family = _contextual_unit_family(source_unit, row_context)
        canonical_unit = _contextual_canonical_unit(source_unit, row_context)
        if family is None or canonical_unit is None:
            repair_failed_rows.append(row_index)

        row_info[row_index] = {
            "source_unit": source_unit,
            "family": family,
            "canonical_unit": canonical_unit,
            "context": row_context,
        }

    # Construct comparison buckets. With a user-selected grouping column,
    # compare units only among rows sharing that group value. Without one,
    # use the descriptive measurement label when present; if neither exists,
    # leave unit variation unclassified rather than comparing unrelated data.
    comparison_key_by_row: Dict[Any, Any] = {}
    if valid_grouping_column is not None:
        for row_index, row in working.iterrows():
            group_value = row[valid_grouping_column]
            comparison_key_by_row[row_index] = (
                ("group", "<MISSING>") if _is_missing(group_value)
                else ("group", str(group_value).strip())
            )
    elif context_column is not None:
        for row_index, row in working.iterrows():
            label = row[context_column]
            if not _is_missing(label) and str(label).strip():
                comparison_key_by_row[row_index] = ("measurement", str(label).strip().casefold())
    else:
        # If the selected value column itself identifies the measurement
        # (e.g. weight, height, temperature), use that explicit context.
        # Do NOT use generic EHR columns such as valuenum/result_value as a
        # shared bucket, because they can contain unrelated analytes.
        generic_context_names = {
            "value", "values", "valuenum", "value number", "result", "result value",
            "result values", "numeric value", "measurement value", "amount",
        }
        context_text = _medical_context_name(measurement_context or selected_value_column)
        if context_text and context_text not in generic_context_names:
            for row_index in working.index:
                comparison_key_by_row[row_index] = ("measurement", context_text.casefold())
    # If no usable grouping/measurement label exists, there is intentionally
    # no comparison bucket. Arithmetic expressions and unknown units still
    # remain visible as independent candidates/review items.

    buckets: Dict[Any, List[Any]] = {}
    for row_index, key in comparison_key_by_row.items():
        buckets.setdefault(key, []).append(row_index)

    for bucket_key, row_indices in buckets.items():
        known_rows = [
            index for index in row_indices
            if row_info[index]["source_unit"] is not None
            and row_info[index]["family"] is not None
            and row_info[index]["canonical_unit"] is not None
        ]
        observed_families = {
            row_info[index]["family"] for index in known_rows
        }
        observed_units = {
            row_info[index]["source_unit"] for index in known_rows
        }

        # A group is eligible for unit normalization only if its members use
        # multiple known units from one compatible family. Different unit
        # families in the same group are not auto-converted; flag them for
        # review instead of treating them as safely interchangeable.
        if len(observed_families) > 1:
            for index in known_rows:
                repair_failed_rows.append(index)
            groups.append({
                "grouping_column": valid_grouping_column or context_column,
                "grouping_value": str(bucket_key[1]),
                "unit_family": None,
                "canonical_unit": None,
                "observed_units": sorted(observed_units),
                "inconsistent_rows": [],
                "convertible_rows": [],
                "unchanged_rows": [],
                "repair_failed_rows": sorted(known_rows),
                "reason": "Multiple incompatible unit families occur in the same comparison group; manual review is required.",
            })
            continue

        # Do not require mixed units to exist before detecting an issue.
        # A column can contain only non-canonical units (e.g. every weight
        # is recorded in g while the canonical unit is kg). Such rows must
        # still be detected. A single-unit group already in canonical form
        # naturally produces no affected rows below.
        if len(observed_families) != 1 or not observed_units:
            continue

        family = next(iter(observed_families))
        # Choose a stable family-level canonical target based on the existing
        # rule registry, but only within this group (not across the dataset).
        canonical_candidates = [row_info[index]["canonical_unit"] for index in known_rows]
        canonical_unit = next((unit for unit in canonical_candidates if unit), None)
        if not canonical_unit:
            continue

        converted_rows = []
        unchanged_rows = []
        unit_counts: Dict[str, int] = {}
        for index in known_rows:
            source_unit = row_info[index]["source_unit"]
            unit_counts[source_unit] = unit_counts.get(source_unit, 0) + 1
            # Only mark rows that differ from the group's selected canonical
            # target. Same-unit groups are never flagged merely because a unit
            # is non-canonical in some unrelated measurement elsewhere.
            if source_unit != canonical_unit:
                affected_rows.append(index)
                converted_rows.append(index)
            else:
                unchanged_rows.append(index)

        groups.append({
            "grouping_column": valid_grouping_column or context_column,
            "grouping_value": str(bucket_key[1]),
            "unit_family": family,
            "canonical_unit": canonical_unit,
            "observed_units": [
                {"source_unit": unit, "records": count}
                for unit, count in unit_counts.items()
            ],
            "inconsistent_rows": sorted(converted_rows),
            "convertible_rows": sorted(converted_rows),
            "unchanged_rows": sorted(unchanged_rows),
            "repair_failed_rows": [],
        })

    # Unknown units are always surfaced for review, but they are not treated
    # as safely convertible. Numeric expressions are independent candidates.
    candidate_rows = sorted(set(affected_rows) | set(expression_rows) | set(repair_failed_rows))

    # Global unit counts are useful to Layer 5 and the UI/LLM
    # explanation layer. They include ALL complete non-null pairs, not
    # only the rows that require conversion.
    observed_unit_counts: Dict[str, int] = {}
    for canonical_unit in working["_canonical_unit"].dropna():
        observed_unit_counts[canonical_unit] = (
            observed_unit_counts.get(canonical_unit, 0) + 1
        )

    # IMPORTANT:
    # Keep complete evidence for the selected value/unit pair and, when
    # supplied, the selected grouping identifier. Other dataset columns are
    # deliberately excluded from the evidence sent downstream.
    analysis_records = []
    for row_index, row in working.iterrows():
        def _python_scalar(value: Any) -> Any:
            if hasattr(value, "item"):
                try:
                    return value.item()
                except Exception:
                    pass
            return value

        record = {
            "row_index": _python_scalar(row_index),
            selected_value_column: _python_scalar(row[selected_value_column]),
            unit_column: _python_scalar(row[unit_column]),
        }
        if valid_grouping_column is not None:
            record[valid_grouping_column] = _python_scalar(row[valid_grouping_column])
        if row_index in expression_values:
            record["parsed_expression_value"] = expression_values[row_index]
        analysis_records.append(record)

    # Provide group membership as evidence for downstream repair. Values are
    # not forced to match: the identifier only defines comparison groups.
    comparison_groups = []
    if valid_grouping_column is not None:
        grouped_indices = working.groupby(valid_grouping_column, dropna=False, sort=False).groups
        for group_value, indices in grouped_indices.items():
            group_rows = list(indices)
            comparison_groups.append({
                "grouping_column": valid_grouping_column,
                "grouping_value": None if _is_missing(group_value) else str(group_value),
                "row_indices": group_rows,
                "unit_values": sorted({
                    str(working.loc[index, unit_column])
                    for index in group_rows
                    if not _is_missing(working.loc[index, unit_column])
                }),
                "expression_rows": [index for index in group_rows if index in expression_values],
            })

    # Keep unsupported/unknown-unit rows visible to the review workflow.
    # Do not overwrite the broader candidate set assembled above.
    candidate_rows = sorted(
        set(affected_rows) | set(expression_rows) | set(repair_failed_rows)
    )
    return {
        "detected": bool(candidate_rows),
        "count": len(candidate_rows),
        "rows": candidate_rows,
        "unit_conversion_rows": sorted(set(affected_rows)),
        "expression_rows": sorted(set(expression_rows)),
        "expression_values": expression_values,
        "unit_column": unit_column,
        "attribute_column": None,
        "grouping_column": valid_grouping_column,
        "comparison_groups": comparison_groups,
        "groups": groups,
        "repair_failed_rows": sorted(set(repair_failed_rows)),

        # Complete selected-pair coverage for Unit Inconsistency.
        "scanned_rows": int(len(complete_pair_rows)),
        "non_null_value_count": int(len(non_null_value_rows)),
        "non_null_unit_count": int(len(non_null_unit_rows)),
        "complete_pair_count": int(len(complete_pair_rows)),
        "non_null_value_rows": non_null_value_rows,
        "non_null_unit_rows": non_null_unit_rows,
        "complete_pair_rows": complete_pair_rows,
        "missing_value_rows": missing_value_rows,
        "missing_unit_rows": missing_unit_rows,
        "observed_unit_counts": observed_unit_counts,

        # Full selected-column evidence for Unit Inconsistency.
        "analysis_row_indices": complete_pair_rows,
        "analysis_records": analysis_records,
        "analysis_columns": selected_columns,
        "measurement_context_column": context_column,
        "measurement_context_source": (
            "explicit" if measurement_context is not None
            else context_column if context_column is not None
            else None
        ),
        "analysis_scope": (
            "All rows with non-null values in BOTH the selected numerical "
            "column and selected unit column."
        ),
        "all_non_null_pairs_scanned": True,
        "medical_unit_registry": True,
        "analyte_specific_conversion_requires_context": True,
        "arithmetic_expression_detection": True,
        "safe_expression_parser": True,
        "grouping_is_comparison_context_only": True,

        "reason": (
            "The selected value/unit pairs were scanned. Unit differences are "
            "compared within the selected grouping column, or within a descriptive "
            "measurement label when no grouping column is supplied. Compatible "
            "unit variants within the same group are normalization candidates; "
            "incompatible families and unrecognized units are flagged for review. "
            "Unrelated records are not compared globally. Missing values and units "
            "are reported separately."
        ),
    }


# ============================================================
# PLACEHOLDER VALUES
# ============================================================

# High-confidence textual placeholders. Matching is case-insensitive
# and whitespace-insensitive, so variants such as "NA", "na", "None",
# "NOT AVAILABLE", etc. are detected consistently.
_PLACEHOLDER_TEXT_VALUES = {
    "",
    "na",
    "n/a",
    "n.a.",
    "n.a",
    "null",
    "none",
    "nil",
    "not available",
    "not applicable",
    "unknown",
    "unk",
    "unspecified",
    "missing",
    "no data",
    "no value",
    "not recorded",
    "not known",
    "not provided",
    "not documented",
    "undefined",
}

# Symbol-only placeholders.
_PLACEHOLDER_SYMBOL_VALUES = {
    "-",
    "--",
    "---",
    "_",
    "__",
    "___",
    ".",
    "..",
    "...",
    "?",
    "??",
    "???",
    "/",
    "//",
    "\\",
    "*",  # Asterisk placeholder found in the supplied EHR dataset.
}

# Numeric values are never treated as placeholders by default. Values such as
# 9999, 999, -999, and 0 may be legitimate domain values (including medication
# dosage); numeric sentinel conventions must be explicitly documented by the
# dataset before they can be handled as placeholders.
_NUMERIC_SENTINELS = set()
_NUMERIC_SENTINEL_TEXT_VALUES = set()


def _normalise_placeholder_text(value: Any) -> str:
    """Return a stable representation for textual placeholder matching."""
    if _is_missing(value):
        return ""

    return str(value).strip().lower()


def _is_numeric_sentinel(value: Any) -> bool:
    """Return True when value is a strong numeric placeholder sentinel."""
    if _is_missing(value):
        return False

    if isinstance(value, (bool, np.bool_)):
        return False

    # Numeric values.
    if isinstance(value, (int, float, np.integer, np.floating)):
        try:
            if not np.isfinite(float(value)):
                return False
            return float(value) in {
                float(item) for item in _NUMERIC_SENTINELS
            }
        except (TypeError, ValueError):
            return False

    # Numeric-looking strings.
    text = str(value).strip()

    if text in _NUMERIC_SENTINEL_TEXT_VALUES:
        return True

    try:
        numeric = float(text)
    except (TypeError, ValueError):
        return False

    if not np.isfinite(numeric):
        return False

    return numeric in {
        float(item) for item in _NUMERIC_SENTINELS
    }


def _is_placeholder_value(value: Any) -> bool:
    """
    Return True when a value is a Placeholder Values candidate.

    Actual missing/blank cells are included because the quality-assessment
    workflow needs to surface empty cells in the selected column for the
    current Placeholder Values repair path.

    The values 0 and 1 are deliberately excluded from the global numeric
    sentinel list because they are legitimate values in many EHR fields.
    """
    if _is_missing(value):
        return True

    normalised = _normalise_placeholder_text(value)

    if normalised in _PLACEHOLDER_TEXT_VALUES:
        return True

    if normalised in _PLACEHOLDER_SYMBOL_VALUES:
        return True

    # Numeric values are deliberately excluded from placeholder detection.
    return False


def _detect_placeholder_values(
    dataframe: pd.DataFrame,
    column: str,
) -> Dict[str, Any]:
    """
    Detect high-confidence placeholder values in the selected column.

    Detection covers:
      - actual missing/empty cells
      - common textual placeholders
      - placeholder symbols

    Numeric values (including 9999, 999, -999, and 0) are never treated as
    placeholders unless the dataset explicitly documents a sentinel rule.
    """
    series = dataframe[column]

    mask = series.map(_is_placeholder_value).fillna(False)

    rows = dataframe.index[mask].tolist()

    detected_values = []
    for value in series[mask].tolist():
        if _is_missing(value):
            detected_values.append("<MISSING>")
        else:
            detected_values.append(str(value))

    return {
        "detected": bool(rows),
        "count": len(rows),
        "rows": rows,
        "placeholder_values": sorted(
            set(detected_values),
            key=lambda value: str(value).lower(),
        ),
    }

# ============================================================
# TAXONOMY / DOMAIN ROUTING HELPERS
# ============================================================

_MEDICAL_NUMERIC_TERMS = (
    "medicationdose", "medicationdosage", "drugdose", "drugdosage",
    "dosage", "dosemg", "dosemcg", "doseunit", "heart rate", "heartrate",
    "pulserate", "respiratoryrate", "respirationrate", "bloodpressure",
    "systolic", "diastolic", "spo2", "oxygensaturation", "temperature",
    "glucose", "creatinine", "bilirubin", "hemoglobin", "haemoglobin",
    "platelet", "leukocyte", "whitebloodcell", "redbloodcell", "sodium",
    "potassium", "chloride", "bicarbonate", "cholesterol", "triglyceride",
    "lactate", "albumin", "clinical", "labresult", "vital",
)

_NON_MEDICAL_NUMERIC_EXCEPTIONS = (
    "age", "height", "weight", "bmi",
)

_MEDICAL_TEXT_TERMS = (
    "medication", "drug", "diagnosis", "disease", "indication",
    "procedure", "treatment", "route", "frequency", "prescription",
    "clinicalnote", "symptom", "condition", "allergy", "therapy",
)


def _context_columns(dataframe: pd.DataFrame, selected_column: str) -> List[str]:
    """Find descriptive measurement/context columns without using generic IDs."""
    preferred = (
        "result_name", "measurement_name", "measurement", "test_name",
        "test", "label", "attribute", "parameter", "item_name",
    )
    normalised = {_normalise_name(col): col for col in dataframe.columns}
    found = []
    for name in preferred:
        col = normalised.get(_normalise_name(name))
        if col and col != selected_column and col not in found:
            found.append(col)
    return found


def _is_explicit_non_medical_numeric_name(column: str) -> bool:
    name = _normalise_name(column)
    return any(term in name for term in _NON_MEDICAL_NUMERIC_EXCEPTIONS)


def _is_medical_numeric_column(dataframe: pd.DataFrame, column: str) -> bool:
    """Classify clinical numeric measurements for taxonomy separation.

    Age, height, weight, and BMI are deliberately routed to Statistical
    Anomalies per the project's stated taxonomy policy. Medication dosage and
    clinical measurements are routed to Implausible Values.
    """
    if _is_explicit_non_medical_numeric_name(column):
        return False

    name = _normalise_name(column)
    if any(_normalise_name(term) in name for term in _MEDICAL_NUMERIC_TERMS):
        return True

    for context_col in _context_columns(dataframe, column):
        labels = dataframe[context_col].dropna().astype(str).str.lower().str.strip()
        labels = [label for label in labels.unique() if label]
        if not labels:
            continue
        medical_labels = [
            label for label in labels
            if any(_normalise_name(term) in _normalise_name(label)
                   for term in _MEDICAL_NUMERIC_TERMS)
            and not any(_normalise_name(term) in _normalise_name(label)
                        for term in _NON_MEDICAL_NUMERIC_EXCEPTIONS)
        ]
        if medical_labels:
            return True
    return False


def _is_medical_text_column(dataframe: pd.DataFrame, column: str) -> bool:
    """Return True for textual clinical/medication-related columns."""
    series = dataframe[column]
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
        return False
    name = _normalise_name(column)
    return any(_normalise_name(term) in name for term in _MEDICAL_TEXT_TERMS)


# ============================================================
# STATISTICAL ANOMALIES
# ============================================================

def _detect_statistical_anomalies(
    dataframe: pd.DataFrame,
    column: str,
    iqr_multiplier: float = 1.5,
) -> Dict[str, Any]:
    """Detect statistical outliers without mixing unlike clinical measures.

    Numeric-looking strings are converted safely. When a ``result_name``
    column exists (as in MIMIC-style chart/lab exports), numeric values are
    assessed separately within each result type, e.g. Weight, Height, and BMI.
    Blood-pressure strings such as ``120/80`` are assessed as systolic and
    diastolic components separately. Original dataframe index labels are
    returned in ``rows`` to preserve compatibility with the other detectors.

    The user-configured IQR multiplier is used as the primary threshold. A
    MAD/median-deviation fallback is used when IQR is zero. Groups with fewer
    than four numeric observations are skipped because estimates from very
    small samples are unreliable.
    """
    if column not in dataframe.columns:
        return {
            "detected": False,
            "count": 0,
            "rows": [],
            "reason": f"Column '{column}' was not found.",
        }

    numeric = pd.to_numeric(dataframe[column], errors="coerce")
    anomaly_mask = pd.Series(False, index=dataframe.index, dtype=bool)
    group_results: List[Dict[str, Any]] = []

    def mark_numeric_group(values: pd.Series, label: str, component: Optional[str] = None) -> None:
        valid = values.dropna()
        if len(valid) < 4:
            group_results.append({
                "group": label,
                "component": component,
                "numeric_values": int(len(valid)),
                "count": 0,
                "skipped": True,
                "reason": "Fewer than four valid observations in this group.",
            })
            return

        q1 = float(valid.quantile(0.25))
        q3 = float(valid.quantile(0.75))
        iqr = q3 - q1
        if not np.isfinite(iqr):
            return

        if iqr > 0:
            lower = q1 - iqr_multiplier * iqr
            upper = q3 + iqr_multiplier * iqr
            local_mask = (values < lower) | (values > upper)
            method = f"IQR ({iqr_multiplier:g} x IQR)"
        else:
            median = float(valid.median())
            mad = float((valid - median).abs().median())
            if mad > 0 and np.isfinite(mad):
                robust_sigma = 1.4826 * mad
                lower = median - 3.5 * robust_sigma
                upper = median + 3.5 * robust_sigma
                local_mask = (values < lower) | (values > upper)
                method = "Median absolute deviation (MAD fallback)"
            else:
                lower = median
                upper = median
                local_mask = values.notna() & (values != median)
                method = "Median deviation fallback (IQR and MAD are zero)"

        local_mask = local_mask.fillna(False)
        anomaly_mask.loc[local_mask.index] = (
            anomaly_mask.loc[local_mask.index] | local_mask
        )
        group_results.append({
            "group": label,
            "component": component,
            "numeric_values": int(len(valid)),
            "count": int(local_mask.sum()),
            "lower_bound": float(lower),
            "upper_bound": float(upper),
            "method": method,
            "skipped": False,
        })

    # A result_name column identifies the measurement type. Use it as context
    # rather than comparing pounds, inches, BMI and other measures together.
    if "result_name" in dataframe.columns and column != "result_name":
        groups = dataframe.groupby("result_name", dropna=False, sort=False).groups
        for group_value, index_labels in groups.items():
            label = "Unknown measurement" if pd.isna(group_value) else str(group_value).strip()
            group_index = pd.Index(index_labels)
            group_values = numeric.loc[group_index]
            group_text = dataframe.loc[group_index, column].astype("string").str.strip()

            # Blood pressure is commonly stored as a pair such as 120/80.
            # Evaluate systolic and diastolic values separately, then flag the
            # original row if either component is an outlier.
            bp_like = "blood pressure" in label.lower()
            if bp_like:
                parts = group_text.str.extract(r"^\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*$")
                if parts.notna().all(axis=1).sum() >= 4:
                    systolic = pd.to_numeric(parts[0], errors="coerce")
                    diastolic = pd.to_numeric(parts[1], errors="coerce")
                    systolic.index = group_index
                    diastolic.index = group_index
                    before = anomaly_mask.loc[group_index].copy()
                    mark_numeric_group(systolic, label, "systolic")
                    systolic_mask = anomaly_mask.loc[group_index].copy() & ~before
                    anomaly_mask.loc[group_index] = before
                    mark_numeric_group(diastolic, label, "diastolic")
                    diastolic_mask = anomaly_mask.loc[group_index].copy() & ~before
                    anomaly_mask.loc[group_index] = before | systolic_mask | diastolic_mask
                    continue

            mark_numeric_group(group_values, label)
    else:
        # For ordinary datasets without measurement context, assess the
        # selected column as one population.
        mark_numeric_group(numeric, "All values")

    anomaly_mask = anomaly_mask.fillna(False)
    rows = dataframe.index[anomaly_mask].tolist()
    count = int(anomaly_mask.sum())
    result: Dict[str, Any] = {
        "detected": count > 0,
        "count": count,
        "rows": rows,
        "numeric_values": int(numeric.notna().sum()),
        "method": (
            f"Group-wise IQR ({iqr_multiplier:g} x IQR) with MAD fallback"
            if "result_name" in dataframe.columns and column != "result_name"
            else f"IQR ({iqr_multiplier:g} x IQR) with MAD fallback"
        ),
        "iqr_multiplier": float(iqr_multiplier),
        "groups": group_results,
    }
    if count:
        result["outlier_values"] = [
            str(value) for value in dataframe.loc[rows, column].tolist()
        ]
        if "result_name" in dataframe.columns:
            result["outlier_groups"] = [
                str(value) for value in dataframe.loc[rows, "result_name"].tolist()
            ]
    return result


# ============================================================
# IMPLAUSIBLE VALUES
# ============================================================

def _detect_implausible_values(
    dataframe: pd.DataFrame,
    column: str,
    iqr_multiplier: float = 1.5,
) -> Dict[str, Any]:
    """
    Detect implausible values using the selected IQR sensitivity together
    with the existing clinical and measurement-context plausibility rules.

    The selected column and selected taxonomy remain authoritative. When an
    EHR measurement/context column is available (for example ``result_name``),
    it is used only as contextual evidence for the selected value column.
    """
    series = pd.to_numeric(dataframe[column], errors="coerce")
    mask = pd.Series(False, index=dataframe.index)

    # --------------------------------------------------------
    # 0. User-configured IQR screening.
    #    Keep the IQR sensitivity independent for each taxonomy.
    # --------------------------------------------------------
    valid_numeric = series.dropna()
    iqr_outlier_mask = pd.Series(False, index=dataframe.index)
    iqr_bounds = None

    if len(valid_numeric) >= 4:
        q1 = float(valid_numeric.quantile(0.25))
        q3 = float(valid_numeric.quantile(0.75))
        iqr = q3 - q1

        if pd.notna(iqr) and iqr > 0:
            lower_iqr_bound = q1 - (float(iqr_multiplier) * iqr)
            upper_iqr_bound = q3 + (float(iqr_multiplier) * iqr)
            iqr_outlier_mask = (
                series.notna()
                & (
                    (series < lower_iqr_bound)
                    | (series > upper_iqr_bound)
                )
            ).fillna(False)
            iqr_bounds = {
                "q1": q1,
                "q3": q3,
                "iqr": float(iqr),
                "lower_bound": float(lower_iqr_bound),
                "upper_bound": float(upper_iqr_bound),
                "multiplier": float(iqr_multiplier),
            }

    mask |= iqr_outlier_mask

    # --------------------------------------------------------
    # 1. Unit-based plausibility rules.
    #    Keep the existing unit-column behaviour intact.
    # --------------------------------------------------------
    unit_column = _find_unit_column(dataframe, column)

    unit_ranges = {
        "mmHg": (20.0, 300.0),
        "%": (0.0, 100.0),
        "°C": (25.0, 45.0),
        "°F": (77.0, 113.0),
        "bpm": (20.0, 300.0),
        "breaths/min": (1.0, 100.0),
    }

    unit_rules_applied = []

    canonical_units = None
    if unit_column is not None:
        canonical_units = dataframe[unit_column].map(_canonicalize_unit)

        for canonical_unit, (lower, upper) in unit_ranges.items():
            unit_mask = canonical_units == canonical_unit

            if not bool(unit_mask.any()):
                continue

            invalid = unit_mask & ((series < lower) | (series > upper))
            invalid = invalid.fillna(False)
            mask |= invalid

            unit_rules_applied.append({
                "unit": canonical_unit,
                "lower_bound": lower,
                "upper_bound": upper,
                "rows": dataframe.index[invalid].tolist(),
            })

    # --------------------------------------------------------
    # 1b. Selected-column clinical rules.
    #
    # Some medical datasets encode the measurement in the selected
    # column name (for example, heart_rate_bpm) and provide no separate
    # unit or measurement-context column. Apply a conservative heart-rate
    # plausibility envelope in that case so extremely low values are not
    # missed by the broad generic fallback below.
    #
    # This change is limited to Implausible Values detection; it does not
    # alter the other taxonomy detectors or the selected column.
    # --------------------------------------------------------
    selected_name = _normalise_name(column)
    selected_column_rules_applied = []

    is_heart_rate_column = (
        "heartrate" in selected_name
        or "pulserate" in selected_name
        or selected_name in {"hr", "hrbpm", "heartratebpm", "pulseratebpm"}
    )

    if is_heart_rate_column:
        # Broad clinical screening envelope for recorded heart rate (bpm).
        # These bounds catch clearly implausible values, but do not catch all
        # corrupted values such as 130, 180, or 250 bpm.
        clinical_lower, clinical_upper = 20.0, 300.0
        clinical_invalid = (
            series.notna()
            & ((series < clinical_lower) | (series > clinical_upper))
        ).fillna(False)

        # Preserve the clinical envelope and combine it with the
        # user-configured IQR screening performed above.
        invalid = clinical_invalid | iqr_outlier_mask
        mask |= invalid

        selected_column_rules_applied.append({
            "context": "heart_rate",
            "clinical_lower_bound": clinical_lower,
            "clinical_upper_bound": clinical_upper,
            "clinical_outlier_rows": dataframe.index[clinical_invalid].tolist(),
            "clinical_outlier_count": int(clinical_invalid.sum()),
            "rows": dataframe.index[invalid].tolist(),
            "note": "Clinical heart-rate plausibility envelope.",
        })

    # --------------------------------------------------------
    # 2. Measurement-context rules.
    #
    #    IMPORTANT:
    #    The user may select a generic numerical column such as
    #    result_value.  In EHR datasets the actual measurement type
    #    can be stored in another column such as result_name.
    #
    #    We therefore use that column as context without changing
    #    the user's selected column.
    # --------------------------------------------------------
    context_column = None

    context_candidates = (
        "result_name",
        "measurement",
        "measurement_name",
        "test",
        "test_name",
        "label",
        "attribute",
        "parameter",
        "item",
        "itemname",
    )

    normalised_columns = {
        _normalise_name(col): col for col in dataframe.columns
    }

    for candidate in context_candidates:
        candidate_column = normalised_columns.get(
            _normalise_name(candidate)
        )
        if candidate_column is not None and candidate_column != column:
            context_column = candidate_column
            break

    context_rules_applied = []

    if context_column is not None:
        context_series = (
            dataframe[context_column]
            .fillna("")
            .astype(str)
            .map(_medical_context_name)
        )

        # ----------------------------------------------------
        # Blood pressure.
        #
        # Blood pressure is commonly stored as "systolic/diastolic",
        # so pd.to_numeric() alone cannot detect these values.
        #
        # A value is implausible when:
        #   - it is not a valid systolic/diastolic pair,
        #   - systolic is outside 60..250,
        #   - diastolic is outside 30..150, or
        #   - systolic is not greater than diastolic.
        #
        # This applies to Blood Pressure and positional variants
        # such as Blood Pressure Lying/Sitting/Standing.
        # ----------------------------------------------------
        blood_pressure_mask = context_series.str.contains(
            r"\bblood\s*pressure\b",
            regex=True,
            na=False,
        )

        if bool(blood_pressure_mask.any()):
            bp_text = dataframe[column].astype(str).str.strip()

            bp_parts = bp_text.str.extract(
                r"^\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*$"
            )

            systolic = pd.to_numeric(bp_parts[0], errors="coerce")
            diastolic = pd.to_numeric(bp_parts[1], errors="coerce")

            valid_pair = (
                systolic.notna()
                & diastolic.notna()
                & (systolic >= 60.0)
                & (systolic <= 250.0)
                & (diastolic >= 30.0)
                & (diastolic <= 150.0)
                & (systolic > diastolic)
            )

            invalid = blood_pressure_mask & (~valid_pair)
            invalid = invalid.fillna(False)
            mask |= invalid

            context_rules_applied.append({
                "context": "blood_pressure",
                "systolic_range": [60.0, 250.0],
                "diastolic_range": [30.0, 150.0],
                "require_systolic_greater_than_diastolic": True,
                "rows": dataframe.index[invalid].tolist(),
            })

    # --------------------------------------------------------
    # 3. Existing generic fallback.
    #
    #    Keep this as a fallback for medical numerical measurements
    #    for which no specific unit/context rule is available. The caller
    #    routes non-medical numeric columns to Statistical Anomalies.
    #    The configured IQR screen is applied independently above;
    #    this fallback remains a separate clinical plausibility rule.
    # --------------------------------------------------------
    covered_by_unit_rule = pd.Series(False, index=dataframe.index)

    if canonical_units is not None:
        covered_by_unit_rule = canonical_units.isin(
            unit_ranges.keys()
        )

    context_covered = pd.Series(False, index=dataframe.index)

    if context_column is not None:
        context_covered = (
            context_series.str.contains(
                r"\bblood\s*pressure\b",
                regex=True,
                na=False,
            )
        )

    generic_mask = (
        ~covered_by_unit_rule
        & ~context_covered
        & (
            (series < -100.0)
            | (series > 300.0)
        )
    )

    generic_mask = generic_mask.fillna(False)
    mask |= generic_mask

    mask = mask.fillna(False)
    rows = dataframe.index[mask].tolist()

    return {
        "detected": bool(rows),
        "count": len(rows),
        "rows": rows,
        "unit_column": unit_column,
        "context_column": context_column,
        "unit_rules_applied": unit_rules_applied,
        "selected_column_rules_applied": selected_column_rules_applied,
        "context_rules_applied": context_rules_applied,
        "iqr_multiplier": float(iqr_multiplier),
        "iqr_bounds": iqr_bounds,
        "iqr_outlier_rows": dataframe.index[iqr_outlier_mask].tolist(),
        "iqr_outlier_count": int(iqr_outlier_mask.sum()),
        "detection_scope": "selected_column",
        "reason": (
            "Implausible values were assessed directly in the "
            "user-selected column. When an EHR measurement/context "
            "column was available, measurement-specific clinical "
            "plausibility rules were applied. Unit context was also "
            "used where available. The selected IQR multiplier controls "
            "distribution-based screening for this taxonomy."
        ),
    }


# ============================================================
# TEMPORAL CROSS-COLUMN ANALYSIS
# ============================================================

def _temporal_role(column_name: str) -> str:
    """Classify common EHR timestamp columns without relying on row values."""
    name = _normalise_name(column_name)

    # More specific roles must be checked before generic "admission",
    # "discharge", "start", or "end" matching.
    if name in {"edregtime", "edregistrationtime", "edregistrationdatetime", "edarrival", "edarrivaltime"}:
        return "ed_registration"
    if name in {"edouttime", "edoutdatetime", "eddeparturetime", "eddeparturedatetime", "eddeparttime", "edout"}:
        return "ed_exit"
    if name in {"deathtime", "deathdatetime", "deathdate", "deathat", "dod", "dateofdeath"}:
        return "death"
    if name in {"admittime", "admissiontime", "admissiondatetime", "admissionat", "hospitaladmissiontime", "hospitaladmissiondatetime"}:
        return "admission"
    if name in {"dischtime", "dischargetime", "dischargedatetime", "dischargeat", "hospitaldischargetime", "hospitaldischargedatetime"}:
        return "discharge"

    # Do not classify categorical columns such as admission_type or
    # discharge_location as timestamps merely because their names contain
    # an encounter-related word.
    has_temporal_marker = any(
        marker in name for marker in ("time", "date", "datetime", "timestamp")
    )
    if not has_temporal_marker:
        return "other"

    if any(term in name for term in ("charttime", "measurementtime", "eventtime", "recordedtime", "observationtime")):
        return "observation"
    if "start" in name or name.endswith("startat"):
        return "start"
    if "end" in name or name.endswith("endat"):
        return "end"

    # Generic names used in non-MIMIC datasets.
    if any(term in name for term in ("admission", "admit", "arrival", "checkin", "entry")):
        return "admission"
    if any(term in name for term in ("discharge", "discharged", "departure", "checkout", "exit")):
        return "discharge"
    return "other"


def _temporal_relationship(
    selected_column: str,
    related_column: str,
) -> Optional[tuple[str, str]]:
    """
    Return (comparison, explanation) for a supported timestamp pair.
    comparison is one of: selected_le_related, selected_ge_related.
    """
    selected_role = _temporal_role(selected_column)
    related_role = _temporal_role(related_column)

    # ED encounter chronology.
    if selected_role == "ed_registration" and related_role == "ed_exit":
        return "selected_le_related", f"{selected_column} must be on or before {related_column}"
    if selected_role == "ed_exit" and related_role == "ed_registration":
        return "selected_ge_related", f"{related_column} must be on or before {selected_column}"

    # Hospital encounter chronology.
    if selected_role == "admission" and related_role == "discharge":
        return "selected_le_related", f"{selected_column} must be on or before {related_column}"
    if selected_role == "discharge" and related_role == "admission":
        return "selected_ge_related", f"{related_column} must be on or before {selected_column}"

    # Death should not be before the admission for the same encounter.
    if selected_role == "death" and related_role == "admission":
        return "selected_ge_related", f"{related_column} must be on or before {selected_column}"
    if selected_role == "admission" and related_role == "death":
        return "selected_le_related", f"{selected_column} must be on or before {related_column}"

    # Observation/chart timestamps must not precede admission.
    if selected_role == "observation" and related_role == "admission":
        return "selected_ge_related", f"{selected_column} must be on or after {related_column}"
    if selected_role == "admission" and related_role == "observation":
        return "selected_le_related", f"{related_column} must be on or after {selected_column}"

    # Generic start/end relationship.
    if selected_role == "start" and related_role == "end":
        return "selected_le_related", f"{selected_column} must be on or before {related_column}"
    if selected_role == "end" and related_role == "start":
        return "selected_ge_related", f"{related_column} must be on or before {selected_column}"

    return None


def _find_related_temporal_columns(
    dataframe: pd.DataFrame,
    selected_column: str,
) -> List[str]:
    """Find date/time columns with a known temporal relationship to selection."""
    if selected_column not in dataframe.columns:
        return []
    if not _is_date_like_column(dataframe[selected_column], selected_column):
        return []

    related = []
    for candidate in dataframe.columns:
        if candidate == selected_column:
            continue
        if not _is_date_like_column(dataframe[candidate], str(candidate)):
            continue
        if _temporal_relationship(selected_column, str(candidate)) is not None:
            related.append(str(candidate))
    return related


def _detect_temporal_inconsistencies(
    dataframe: pd.DataFrame,
    selected_column: str,
) -> Dict[str, Any]:
    """
    Detect row-level timestamp conflicts using known EHR chronology rules.

    Checks include admission/discharge, ED registration/exit, death/admission,
    discharge/death, ED exit/discharge, observation/admission, and generic
    start/end relationships. Only rows with both timestamps parseable are
    compared; missing or unparseable values are not silently treated as a
    proven chronology violation.
    """
    related_columns = _find_related_temporal_columns(dataframe, selected_column)
    if not related_columns:
        return {
            "detected": False, "count": 0, "rows": [],
            "related_columns": [], "relationships": [],
        }

    selected_values = pd.to_datetime(dataframe[selected_column], errors="coerce")
    inconsistencies: List[Dict[str, Any]] = []
    affected_rows = set()

    for related_column in related_columns:
        relation = _temporal_relationship(selected_column, related_column)
        if relation is None:
            continue
        comparison, description = relation
        related_values = pd.to_datetime(dataframe[related_column], errors="coerce")
        valid = selected_values.notna() & related_values.notna()

        if comparison == "selected_le_related":
            invalid_mask = valid & (selected_values > related_values)
        else:
            invalid_mask = valid & (selected_values < related_values)

        invalid_mask = invalid_mask.fillna(False)
        rows = dataframe.index[invalid_mask].tolist()
        if rows:
            affected_rows.update(rows)
            inconsistencies.append({
                "selected_column": selected_column,
                "related_column": related_column,
                "relationship": description,
                "rows": rows,
            })

    return {
        "detected": bool(affected_rows),
        "count": len(affected_rows),
        "rows": sorted(affected_rows),
        "related_columns": related_columns,
        "relationships": inconsistencies,
    }


# ============================================================
# DUPLICATE RECORD ANALYSIS
# ============================================================

def _find_related_identifier_columns(
    dataframe: pd.DataFrame,
    selected_column: str,
) -> List[str]:
    """
    Find identifiers that provide context for duplicate detection.

    For subject_id/patient_id, a hospital admission/encounter ID
    is important because one patient can legitimately have many
    admissions.

    Example:

        subject_id = 10003
        hadm_id    = 20003

        subject_id = 10003
        hadm_id    = 20004

    These are NOT duplicate records.
    """
    columns = _column_names(dataframe)

    related: List[str] = []

    if _is_subject_id_column(selected_column):
        for candidate in columns:
            if candidate == selected_column:
                continue

            if _is_hadm_column(candidate):
                related.append(candidate)

    return related


def _normalise_for_duplicate_comparison(
    series: pd.Series,
) -> pd.Series:
    """
    Convert values to stable comparable representations.

    This makes duplicate detection robust to small datatype
    differences such as 10001 vs "10001".
    """
    result = series.copy()

    def normalise(value: Any) -> Any:
        if _is_missing(value):
            return "<MISSING>"

        if isinstance(value, (pd.Timestamp, np.datetime64)):
            try:
                return pd.Timestamp(value).isoformat()
            except Exception:
                return str(value)

        if isinstance(value, float):
            if np.isnan(value):
                return "<MISSING>"

            # Stable representation for numeric comparison.
            return round(value, 12)

        if isinstance(value, str):
            return value.strip()

        return value

    return result.map(normalise)


def _detect_duplicates(
    dataframe: pd.DataFrame,
    selected_column: str,
) -> Dict[str, Any]:
    """
    Detect ACTUAL duplicate records associated with the selected
    identifier.

    Critical subject_id behaviour:

    Same subject_id + different hadm_id
        -> legitimate repeated patient
        -> NOT a duplicate.

    Same subject_id + same hadm_id + identical remaining fields
        -> actual duplicate record
        -> DETECT.

    This is intentionally different from simply doing:

        dataframe[selected_column].duplicated()

    because repeated patient IDs are normal in longitudinal
    clinical datasets.
    """
    if selected_column not in dataframe.columns:
        return {
            "detected": False,
            "count": 0,
            "rows": [],
            "duplicate_groups": [],
            "reason": "Selected column not found.",
        }

    # --------------------------------------------------------
    # Only identifier-like columns should trigger duplicate
    # record analysis.
    # --------------------------------------------------------
    if not _is_identifier_column(selected_column):
        return {
            "detected": False,
            "count": 0,
            "rows": [],
            "duplicate_groups": [],
            "reason": "Selected column is not an identifier.",
        }

    related_identifier_columns = _find_related_identifier_columns(
        dataframe,
        selected_column,
    )

    # --------------------------------------------------------
    # SUBJECT_ID / PATIENT_ID SPECIAL HANDLING
    # --------------------------------------------------------
    if _is_subject_id_column(selected_column):

        # If there is an admission/encounter identifier, use it.
        if related_identifier_columns:

            grouping_columns = [
                selected_column,
                *related_identifier_columns,
            ]

            normalised = dataframe[grouping_columns].copy()

            for col in grouping_columns:
                normalised[col] = _normalise_for_duplicate_comparison(
                    normalised[col]
                )

            # Candidate groups:
            # same patient + same admission/encounter
            group_sizes = normalised.groupby(
                grouping_columns,
                dropna=False,
                sort=False,
            ).size()

            candidate_keys = {
                key
                for key, size in group_sizes.items()
                if size > 1
            }

            duplicate_groups: List[Dict[str, Any]] = []
            duplicate_rows = set()

            # ------------------------------------------------
            # IMPORTANT:
            # Same subject_id + same hadm_id is only a candidate.
            #
            # We still compare ALL remaining record fields.
            # This prevents legitimate repeated/related rows from
            # being incorrectly classified as duplicates.
            # ------------------------------------------------
            for key in candidate_keys:

                if not isinstance(key, tuple):
                    key = (key,)

                mask = pd.Series(
                    True,
                    index=dataframe.index,
                )

                for col, value in zip(
                    grouping_columns,
                    key,
                ):
                    mask &= (
                        normalised[col] == value
                    )

                candidate_indices = dataframe.index[mask].tolist()

                if len(candidate_indices) < 2:
                    continue

                # Compare complete record data.
                comparison_columns = [
                    col
                    for col in dataframe.columns
                    if col not in grouping_columns
                ]

                if comparison_columns:

                    candidate_data = dataframe.loc[
                        candidate_indices,
                        comparison_columns,
                    ].copy()

                    for col in comparison_columns:
                        candidate_data[col] = (
                            _normalise_for_duplicate_comparison(
                                candidate_data[col]
                            )
                        )

                    duplicate_mask = (
                        candidate_data
                        .duplicated(
                            keep=False
                        )
                    )

                    exact_duplicate_indices = (
                        candidate_data.index[
                            duplicate_mask
                        ].tolist()
                    )

                else:
                    exact_duplicate_indices = candidate_indices

                if len(exact_duplicate_indices) >= 2:

                    duplicate_rows.update(
                        exact_duplicate_indices
                    )

                    duplicate_groups.append(
                        {
                            "identifier_columns": grouping_columns,
                            "key": list(key),
                            "rows": exact_duplicate_indices,
                            "type": "exact_duplicate_record",
                        }
                    )

            return {
                "detected": len(duplicate_rows) > 0,
                "count": len(duplicate_rows),
                "rows": sorted(duplicate_rows),
                "duplicate_groups": duplicate_groups,
                "related_identifier_columns": related_identifier_columns,
                "reason": (
                    "Exact duplicate records detected using "
                    "patient/subject identifier, admission/encounter "
                    "identifier, and complete record comparison."
                ),
            }

        # ----------------------------------------------------
        # No hadm/encounter column available.
        #
        # In this case we cannot safely assume that repeated
        # subject_id values are duplicates.
        #
        # Therefore compare complete rows grouped by subject_id.
        # ----------------------------------------------------
        normalised = dataframe.copy()

        for col in normalised.columns:
            normalised[col] = (
                _normalise_for_duplicate_comparison(
                    normalised[col]
                )
            )

        duplicate_mask = (
            normalised
            .duplicated(
                subset=list(normalised.columns),
                keep=False,
            )
        )

        duplicate_rows = dataframe.index[
            duplicate_mask
        ].tolist()

        duplicate_groups: List[Dict[str, Any]] = []

        if duplicate_rows:
            duplicate_groups.append(
                {
                    "identifier_columns": [selected_column],
                    "rows": duplicate_rows,
                    "type": "exact_duplicate_record",
                }
            )

        return {
            "detected": len(duplicate_rows) > 0,
            "count": len(duplicate_rows),
            "rows": duplicate_rows,
            "duplicate_groups": duplicate_groups,
            "related_identifier_columns": [],
            "reason": (
                "Exact complete-record duplicates detected. "
                "Repeated subject IDs alone were not treated as "
                "duplicates."
            ),
        }

    # ========================================================
    # GENERIC IDENTIFIER HANDLING
    # ========================================================

    # For ordinary identifiers, repeated values are candidate
    # duplicates, but we still compare complete records.
    normalised = dataframe.copy()

    for col in normalised.columns:
        normalised[col] = (
            _normalise_for_duplicate_comparison(
                normalised[col]
            )
        )

    duplicate_mask = (
        normalised
        .duplicated(
            subset=list(normalised.columns),
            keep=False,
        )
    )

    duplicate_rows = dataframe.index[
        duplicate_mask
    ].tolist()

    duplicate_groups: List[Dict[str, Any]] = []

    if duplicate_rows:
        duplicate_groups.append(
            {
                "identifier_columns": [selected_column],
                "rows": duplicate_rows,
                "type": "exact_duplicate_record",
            }
        )

    return {
        "detected": len(duplicate_rows) > 0,
        "count": len(duplicate_rows),
        "rows": duplicate_rows,
        "duplicate_groups": duplicate_groups,
        "related_identifier_columns": [],
        "reason": (
            "Exact duplicate records detected by comparing "
            "complete rows."
        ),
    }


def _parse_combined_unit(value: Any) -> Optional[str]:
    """Extract a unit from a combined value such as '120 mg/dL'."""
    if _is_missing(value):
        return None

    text = str(value).strip()

    match = re.match(
        r"^[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?\s*(.+?)\s*$",
        text,
    )

    if not match:
        return None

    unit = match.group(1).strip()
    return unit or None


def _detect_duplicates_with_selected_related(
    dataframe: pd.DataFrame,
    selected_column: str,
    related_columns: List[str],
) -> Dict[str, Any]:
    """Detect exact complete-record duplicates using user-selected context."""
    if selected_column not in dataframe.columns:
        return {
            "detected": False,
            "count": 0,
            "rows": [],
            "duplicate_groups": [],
            "reason": "Selected column not found.",
        }

    valid_related = [
        col for col in related_columns
        if col in dataframe.columns and col != selected_column
    ]

    normalised = dataframe.copy()

    for col in normalised.columns:
        normalised[col] = _normalise_for_duplicate_comparison(
            normalised[col]
        )

    duplicate_mask = normalised.duplicated(
        subset=list(normalised.columns),
        keep=False,
    )

    rows = dataframe.index[duplicate_mask].tolist()

    groups = []

    if rows:
        context_columns = [selected_column, *valid_related]

        grouped = normalised.loc[rows].groupby(
            context_columns,
            dropna=False,
            sort=False,
        )

        for key, group in grouped:
            if len(group) >= 2:
                if not isinstance(key, tuple):
                    key = (key,)

                groups.append(
                    {
                        "identifier_columns": context_columns,
                        "key": list(key),
                        "rows": group.index.tolist(),
                        "type": "exact_duplicate_record",
                    }
                )

    return {
        "detected": bool(groups),
        "count": len(rows) if groups else 0,
        "rows": sorted(set(rows)) if groups else [],
        "duplicate_groups": groups,
        "related_columns": valid_related,
        "reason": (
            "Exact duplicate records detected using the complete record "
            "and the user-selected related columns."
            if groups
            else "No exact duplicate records detected."
        ),
    }


def _detect_temporal_with_selected_related(
    dataframe: pd.DataFrame,
    selected_column: str,
    related_columns: List[str],
) -> Dict[str, Any]:
    """Run the same supported temporal rules against user-selected related columns."""
    usable = [
        col for col in related_columns
        if col in dataframe.columns
        and col != selected_column
        and _is_date_like_column(dataframe[col], col)
        and _temporal_relationship(selected_column, col) is not None
    ]

    if not usable:
        return {
            "detected": False,
            "count": 0,
            "rows": [],
            "related_columns": [],
            "relationships": [],
        }

    selected_values = pd.to_datetime(dataframe[selected_column], errors="coerce")
    affected = set()
    relationships = []

    for related_column in usable:
        relation = _temporal_relationship(selected_column, related_column)
        if relation is None:
            continue
        comparison, description = relation
        related_values = pd.to_datetime(dataframe[related_column], errors="coerce")
        valid = selected_values.notna() & related_values.notna()

        if comparison == "selected_le_related":
            invalid = valid & (selected_values > related_values)
        else:
            invalid = valid & (selected_values < related_values)

        invalid = invalid.fillna(False)
        rows = dataframe.index[invalid].tolist()
        if rows:
            affected.update(rows)
            relationships.append({
                "selected_column": selected_column,
                "related_column": related_column,
                "relationship": description,
                "rows": rows,
            })

    return {
        "detected": bool(affected),
        "count": len(affected),
        "rows": sorted(affected),
        "related_columns": usable,
        "relationships": relationships,
    }


# ============================================================
# MAIN ISSUE DETECTION
# ============================================================

def detect_issues(
    dataframe: pd.DataFrame,
    column: str,
    selected_taxonomy: Optional[str] = None,
    related_columns: Optional[List[str]] = None,
    unit_column: Optional[str] = None,
    combined_value_unit: bool = False,
    measurement_context: Optional[str] = None,
    grouping_column: Optional[str] = None,
    iqr_multiplier: float = 1.5,
) -> Dict[str, Any]:
    """
    Main Layer 2 entry point.

    If selected_taxonomy is supplied, ONLY that taxonomy is evaluated.
    The taxonomy is therefore user-selected rather than automatically
    chosen by the detector.

    Missing Values is never returned as a taxonomy.
    """
    if dataframe is None:
        raise ValueError("Dataframe cannot be None.")

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("dataframe must be a pandas DataFrame.")

    if column not in dataframe.columns:
        raise ValueError(
            f"Column '{column}' was not found in the dataframe."
        )

    related_columns = related_columns or []

    try:
        iqr_multiplier = float(iqr_multiplier)
    except (TypeError, ValueError):
        raise ValueError("IQR multiplier must be a numeric value.")

    if not np.isfinite(iqr_multiplier) or not 0.5 <= iqr_multiplier <= 3.0:
        raise ValueError("IQR multiplier must be between 0.5 and 3.0.")

    valid_taxonomies = {taxonomy.value for taxonomy in Taxonomy}

    if selected_taxonomy is not None:
        selected_taxonomy = str(selected_taxonomy)
        if selected_taxonomy not in valid_taxonomies:
            raise ValueError(
                f"Unsupported taxonomy: {selected_taxonomy}"
            )

    issues: List[Dict[str, Any]] = []

    def selected(taxonomy: str) -> bool:
        return (
            selected_taxonomy is None
            or selected_taxonomy == taxonomy
        )

    # 1. Placeholder Values
    if selected("Placeholder Values"):
        result = _detect_placeholder_values(dataframe, column)
        if result["detected"]:
            issues.append({
                "taxonomy": "Placeholder Values",
                "detected": True,
                **result,
            })

    # 2. Duplicate Records
    if selected("Duplicate Records"):
        if related_columns:
            result = _detect_duplicates_with_selected_related(
                dataframe,
                column,
                related_columns,
            )
        else:
            result = _detect_duplicates(
                dataframe,
                column,
            )

        if result["detected"]:
            issues.append({
                "taxonomy": "Duplicate Records",
                "detected": True,
                **result,
            })

    # 3. Statistical Anomalies
    # The user's explicit taxonomy selection is authoritative. A clinical
    # column can still be statistically screened when the user selects this
    # taxonomy; do not silently suppress the requested detector.
    if selected("Statistical Anomalies"):
        result = _detect_statistical_anomalies(
            dataframe,
            column,
            iqr_multiplier=iqr_multiplier,
        )
        if result["detected"]:
            issues.append({
                "taxonomy": "Statistical Anomalies",
                "detected": True,
                **result,
            })

    # 4. Implausible Values
    # Run clinical plausibility checks and the independently configured
    # IQR screen only when the user explicitly selects this taxonomy.
    if selected("Implausible Values") and _is_medical_numeric_column(dataframe, column):
        result = _detect_implausible_values(
            dataframe,
            column,
            iqr_multiplier=iqr_multiplier,
        )
        if result["detected"]:
            issues.append({
                "taxonomy": "Implausible Values",
                "detected": True,
                **result,
            })

    # 5. Temporal Inconsistencies
    if (
        selected("Temporal Inconsistencies")
        and _is_date_like_column(
            dataframe[column],
            column,
        )
    ):
        if related_columns:
            result = _detect_temporal_with_selected_related(
                dataframe,
                column,
                related_columns,
            )
        else:
            result = _detect_temporal_inconsistencies(
                dataframe,
                column,
            )

        if result["detected"]:
            issues.append({
                "taxonomy": "Temporal Inconsistencies",
                "detected": True,
                **result,
            })

    # 6. Unit Inconsistencies
    if selected("Unit Inconsistencies"):
        working_dataframe = dataframe
        effective_unit_column = unit_column

        if combined_value_unit:
            effective_unit_column = "__selected_combined_unit__"
            working_dataframe = dataframe.copy()
            working_dataframe[effective_unit_column] = (
                dataframe[column].map(_parse_combined_unit)
            )

        result = _detect_unit_inconsistencies(
            working_dataframe,
            column,
            unit_column=effective_unit_column,
            measurement_context=measurement_context or column,
            grouping_column=grouping_column,
        )

        result["combined_value_unit"] = combined_value_unit
        result["measurement_context"] = measurement_context

        if result["detected"]:
            issues.append({
                "taxonomy": "Unit Inconsistencies",
                "detected": True,
                **result,
            })

    # 7. Semantic & Contextual Inconsistencies
    #
    # Contextual/medical semantic reasoning remains a downstream LLM
    # responsibility. However, blank or missing cells are still an
    # observable data-quality signal in the selected column and must
    # not disappear from the assessment result. They are therefore
    # exposed as affected rows under the user-selected taxonomy,
    # without introducing a separate "Missing Values" taxonomy.
    if (
        selected_taxonomy == "Semantic & Contextual Inconsistencies"
        and _is_medical_text_column(dataframe, column)
    ):
        series = dataframe[column]

        missing_mask = series.map(_is_missing).fillna(False)

        blank_mask = series.map(
            lambda value: (
                not _is_missing(value)
                and isinstance(value, str)
                and not value.strip()
            )
        ).fillna(False)

        textual_placeholder_mask = series.map(
            lambda value: (
                isinstance(value, str)
                and _normalise_placeholder_text(value) in (
                    _PLACEHOLDER_TEXT_VALUES | _PLACEHOLDER_SYMBOL_VALUES
                )
            )
        ).fillna(False)

        observable_mask = (
            missing_mask | blank_mask | textual_placeholder_mask
        ).fillna(False)

        observable_rows = dataframe.index[
            observable_mask
        ].tolist()

        missing_rows = dataframe.index[
            missing_mask
        ].tolist()

        blank_rows = dataframe.index[
            blank_mask
        ].tolist()
        textual_placeholder_rows = dataframe.index[
            textual_placeholder_mask
        ].tolist()

        if observable_rows:
            observation_types = []

            if missing_rows:
                observation_types.append("missing_value")

            if blank_rows:
                observation_types.append("blank_value")
            if textual_placeholder_rows:
                observation_types.append("textual_placeholder")

            issues.append({
                "taxonomy": (
                    "Semantic & Contextual Inconsistencies"
                ),
                "detected": True,
                "count": len(observable_rows),
                "rows": observable_rows,
                "affected_row_indices": observable_rows,
                "observation_type": "missing_or_blank_value",
                "observation_types": observation_types,
                "missing_rows": missing_rows,
                "blank_rows": blank_rows,
                "textual_placeholder_rows": textual_placeholder_rows,
                "message": (
                    "The selected column contains blank or missing "
                    "values that require contextual review and repair."
                ),
            })

    if not issues:
        return {
            "column": column,
            "has_issues": False,
            "issue_count": 0,
            "issues": [],
            "selected_taxonomy": selected_taxonomy,
            "message": "No Issues Detected",
        }

    return {
        "column": column,
        "has_issues": True,
        "issue_count": len(issues),
        "issues": issues,
        "selected_taxonomy": selected_taxonomy,
        "message": "Issues Detected",
    }


# ============================================================
# BACKWARD-COMPATIBILITY WRAPPERS
# ============================================================

def detect_column_issues(
    dataframe: pd.DataFrame,
    column: str,
    selected_taxonomy: Optional[str] = None,
    related_columns: Optional[List[str]] = None,
    unit_column: Optional[str] = None,
    combined_value_unit: bool = False,
    grouping_column: Optional[str] = None,
    iqr_multiplier: float = 1.5,
) -> Dict[str, Any]:
    """
    Backward-compatible alias.

    Use this if the existing application imports
    detect_column_issues().
    """
    return detect_issues(
        dataframe,
        column,
        selected_taxonomy=selected_taxonomy,
        related_columns=related_columns,
        unit_column=unit_column,
        combined_value_unit=combined_value_unit,
        grouping_column=grouping_column,
        iqr_multiplier=iqr_multiplier,
    )


def analyze_column(
    dataframe: pd.DataFrame,
    column: str,
    selected_taxonomy: Optional[str] = None,
    related_columns: Optional[List[str]] = None,
    unit_column: Optional[str] = None,
    combined_value_unit: bool = False,
    grouping_column: Optional[str] = None,
    iqr_multiplier: float = 1.5,
) -> Dict[str, Any]:
    """
    Backward-compatible alias.

    Use this if another module imports analyze_column().
    """
    return detect_issues(
        dataframe,
        column,
        selected_taxonomy=selected_taxonomy,
        related_columns=related_columns,
        unit_column=unit_column,
        combined_value_unit=combined_value_unit,
        grouping_column=grouping_column,
        iqr_multiplier=iqr_multiplier,
    )


# ============================================================
# APPLICATION COMPATIBILITY INTERFACE
# ============================================================

class IssueDetector:
    """
    Application-facing Layer 2 quality detector.

    The application calls:

        IssueDetector.detect(dataset)

    The selected column is handled later by the assessment
    service. Here we evaluate every dataset column so that
    cross-column relationships can be detected.

    Examples:

        subject_id
            -> duplicate records are checked using related
               admission/encounter identifiers when available.

        admission_date
            -> related temporal columns such as discharge_date
               are considered.

        age
            -> missing values, statistical anomalies and
               implausible values are checked independently.
    """

    @staticmethod
    def detect(
        dataset,
        selected_column: Optional[str] = None,
        selected_taxonomy: Optional[str] = None,
        related_columns: Optional[List[str]] = None,
        unit_column: Optional[str] = None,
        combined_value_unit: bool = False,
        grouping_column: Optional[str] = None,
        iqr_multiplier: float = 1.5,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Run quality assessment for the selected column when supplied.

        If selected_column is None, assess every column.

        Returns
        -------
        Dict[str, List[Dict[str, Any]]]
            Mapping of column name to detected taxonomy issues.
        """

        if dataset is None:
            raise ValueError(
                "Dataset cannot be None."
            )

        dataframe = dataset.current_data

        if dataframe is None:
            raise ValueError(
                "Dataset does not contain current data."
            )

        if not isinstance(
            dataframe,
            pd.DataFrame,
        ):
            raise TypeError(
                "dataset.current_data must be a pandas DataFrame."
            )

        results = {}

        # ----------------------------------------------------
        # Analyze EVERY column.
        #
        # The selected column is filtered later by
        # AssessmentService using:
        #
        # quality_assessment["issues"][selected_column]
        #
        # This is important because temporal and identifier
        # checks may require related columns.
        # ----------------------------------------------------

        columns_to_analyze = (
            [selected_column]
            if selected_column is not None
            else list(dataframe.columns)
        )

        for column in columns_to_analyze:
            if column not in dataframe.columns:
                continue

            result = detect_issues(
                dataframe,
                column,
                selected_taxonomy=selected_taxonomy,
                related_columns=related_columns,
                unit_column=unit_column,
                combined_value_unit=combined_value_unit,
                grouping_column=grouping_column,
                iqr_multiplier=iqr_multiplier,
            )

            column_issues = []

            for issue in result.get(
                "issues",
                [],
            ):
                taxonomy_name = issue.get(
                    "taxonomy"
                )

                try:
                    taxonomy = Taxonomy(
                        taxonomy_name
                    )
                except (
                    ValueError,
                    TypeError,
                ):
                    continue

                normalized_issue = dict(issue)

                normalized_issue["taxonomy"] = taxonomy

                normalized_issue["count"] = int(
                    normalized_issue.get(
                        "count",
                        0,
                    )
                )

                if "row_indices" not in normalized_issue:
                    normalized_issue["row_indices"] = (
                        normalized_issue.get(
                            "rows",
                            normalized_issue.get(
                                "affected_rows",
                                normalized_issue.get(
                                    "error_rows",
                                    [],
                                ),
                            ),
                        )
                    )

                column_issues.append(normalized_issue)

            results[column] = column_issues
        return results


# ============================================================
# MODULE EXPORTS
# ============================================================

__all__ = [
    "IssueDetector",
    "detect_issues",
    "detect_column_issues",
    "analyze_column",
    "_detect_duplicates",
    "_detect_temporal_inconsistencies",
    "_find_related_temporal_columns",
    "_detect_placeholder_values",
    "_detect_unit_inconsistencies",
    "_find_unit_column",
    "_find_attribute_column",
        "_canonicalize_unit",
]
# ============================================================
