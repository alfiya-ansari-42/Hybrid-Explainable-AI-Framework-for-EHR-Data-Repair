"""
Unit Repair

Rule-based detector for suspected Unit Inconsistencies.

Unit Inconsistency workflow:
    user-selected value/unit pair
            ↓
    deterministic detection and canonical-unit selection
            ↓
    deterministic numeric conversion + unit-label update
            ↓
    LLM explanation only
            ↓
    proposal review and human approval / separate commit step

Important:
    ``apply_global_column_normalization`` is the non-mutating detection entry
    point. During repair, ``apply_deterministic_normalization`` performs the
    actual numeric conversion and canonical unit update using Python rules.
    The LLM may provide an explanation, but it must never calculate or
    override the converted value/unit pair.
"""

from __future__ import annotations

import ast
import operator
import re
from pathlib import Path
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Dict, Optional, Tuple

import pandas as pd

from modules.common.assessment_result import AssessmentResult

from .base_rule_repair import BaseRuleRepair


class UnitRepair(BaseRuleRepair):
    """
    Deterministic unit conversion and unit-inconsistency detection.

    ``apply_global_column_normalization`` is the non-mutating assessment
    entry point. ``apply_deterministic_normalization`` performs the actual
    conversions with Python rules and never relies on an LLM to calculate
    replacement values. The LLM may explain results in the orchestration
    layer, but it must not choose or calculate converted values.
    """

    UNIT_ALIASES = {
        # glucose / laboratory
        "mg/dl": "mg/dL",
        "mg per dl": "mg/dL",
        "mgdl": "mg/dL",
        "mmol/l": "mmol/L",
        "mmol per l": "mmol/L",
        "mmol": "mmol/L",

        # temperature
        "c": "°C",
        "°c": "°C",
        "deg c": "°C",
        "degree c": "°C",
        "degrees c": "°C",
        "celsius": "°C",
        "f": "°F",
        "°f": "°F",
        "deg f": "°F",
        "degree f": "°F",
        "degrees f": "°F",
        "fahrenheit": "°F",
        "k": "K",
        "kelvin": "K",

        # mass
        "kg": "kg",
        "kilogram": "kg",
        "kilograms": "kg",
        "g": "g",
        "gram": "g",
        "grams": "g",
        "mg": "mg",
        "milligram": "mg",
        "milligrams": "mg",
        "ug": "µg",
        "µg": "µg",
        "μg": "µg",
        "mcg": "µg",
        "microgram": "µg",
        "micrograms": "µg",
        "lb": "lb",
        "lbs": "lb",
        "pound": "lb",
        "pounds": "lb",

        # length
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
        "in": "in",
        "inch": "in",
        "inches": "in",

        # volume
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
        "ul": "µL",
        "µl": "µL",
        "μl": "µL",
        "microliter": "µL",
        "microliters": "µL",
        "microlitre": "µL",
        "microlitres": "µL",

        # BMI / body mass index (unit spelling normalization only)
        "kg/m2": "kg/m²",
        "kg/m²": "kg/m²",
        "kg per m2": "kg/m²",
        "kg per m²": "kg/m²",

        # pressure / rates
        "mmhg": "mmHg",
        "mm hg": "mmHg",
        "cmh2o": "cmH2O",
        "cm h2o": "cmH2O",
        "kpa": "kPa",
        "mv": "mV",
        "ma": "mA",
        "meq/l": "mEq/L",
        "mEq/L": "mEq/L",
        "meq/l": "mEq/L",
        "iu/l": "IU/L",
        "kul": "K/uL",
        "k/ul": "K/uL",
        "insp/min": "insp/min",
        "inspirations/min": "insp/min",
        "l/min": "L/min",
        "ml/min": "mL/min",
        "bpm": "bpm",
        "beats/min": "bpm",
        "beats/minute": "bpm",
        "beats per minute": "bpm",
        "milli-bpm": "milli-bpm",
        "millibpm": "milli-bpm",
        "breaths/min": "breaths/min",
        "breaths/minute": "breaths/min",
        "breaths per minute": "breaths/min",
        "breaths/hour": "breaths/h",
        "breaths/hr": "breaths/h",
        "breaths/h": "breaths/h",
        "breaths per hour": "breaths/h",

        # percentages
        "%": "%",
        "percent": "%",
        "percentage": "%",

        # time
        "s": "s",
        "sec": "s",
        "second": "s",
        "seconds": "s",
        "min": "min",
        "minute": "min",
        "minutes": "min",
        "h": "h",
        "hr": "h",
        "hour": "h",
        "hours": "h",

        # ---------------------------------------------------------
        # Extended medical/laboratory units
        # ---------------------------------------------------------
        "umol/l": "µmol/L",
        "umol/l.": "µmol/L",
        "µmol/l": "µmol/L",
        "μmol/l": "µmol/L",
        "micromol/l": "µmol/L",
        "mmol/mol": "mmol/mol",
        "mol/l": "mol/L",
        "mg/l": "mg/L",
        "mgl": "mg/L",
        "mg/ml": "mg/mL",
        "mg per ml": "mg/mL",
        "ug/ml": "µg/mL",
        "mcg/ml": "µg/mL",
        "µg/ml": "µg/mL",
        "μg/ml": "µg/mL",
        "microgram/ml": "µg/mL",
        "micrograms/ml": "µg/mL",
        "mg per l": "mg/L",
        "g/ml": "g/mL",
        "gram/ml": "g/mL",
        "grams/ml": "g/mL",
        "g per ml": "g/mL",
        "g/100ml": "g/dL",
        "g per 100ml": "g/dL",
        "grams per 100ml": "g/dL",
        "g/liter": "g/L",
        "grams per liter": "g/L",
        "grams per litre": "g/L",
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
        "units/l": "U/L",
        "units/ml": "U/mL",
        "iu/ml": "IU/mL",
        "u/ml": "U/mL",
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
        "ml/hr": "mL/h",
        "ml/hour": "mL/h",
        "milliliter/hour": "mL/h",
        "milliliters/hour": "mL/h",
        "milliliter/hr": "mL/h",
        "milliliters/hr": "mL/h",
        "millilitre/hour": "mL/h",
        "millilitres/hour": "mL/h",
        "millilitre/hr": "mL/h",
        "millilitres/hr": "mL/h",
        "l/h": "L/h",
        "l/hr": "L/h",
        "l/hour": "L/h",
        "liter/hour": "L/h",
        "liters/hour": "L/h",
        "litre/hour": "L/h",
        "litres/hour": "L/h",
        "liter/hr": "L/h",
        "liters/hr": "L/h",
        "litre/hr": "L/h",
        "litres/hr": "L/h",
        "ml/day": "mL/day",
        "l/day": "L/day",
        "ml/24h": "mL/day",
        "l/24h": "L/day",
        "min^-1": "1/min",
        "1/min": "1/min",
        "hz": "Hz",
        "kcal": "kcal",
        "kj": "kJ",
        "mosm/kg": "mOsm/kg",
        "osm/kg": "Osm/kg",
        "mosm/l": "mOsm/L",
        "osm/l": "Osm/L",
        "fl": "fL",
        "pl": "pL",
        "nl": "nL",
        "ml/kg": "mL/kg",
        "ml/kg/min": "mL/kg/min",
        "ml/min/kg": "mL/min/kg",
        "mmol/kg": "mmol/kg",
        "meq/kg": "mEq/kg",

    }

    UNIT_COLUMN_CANDIDATES = (
        "valueuom",
        "value_uom",
        "unit",
        "units",
        "uom",
        "measurement_unit",
        "measurement_units",
        "unit_of_measure",
        "unit_of_measurement",
        "dose_unit",
        "dosage_unit",
        "measure_unit",
        "unit_name",
        "lab_unit",
        "lab_units",
        "unit_label",
        "unit_symbol",
        "result_unit",
        "result_unit_name",
    )

    ATTRIBUTE_COLUMN_CANDIDATES = (
        "test_name",
        "lab_test",
        "lab_test_name",
        "analyte",
        "analyte_name",
        "result_name",
        "test",
        "label",
        "measurement",
        "attribute",
        "parameter",
        "item_name",
        "itemname",
        "item",
    )

    CANONICAL_UNITS = {
        "blood glucose": "mg/dL",
        "glucose": "mg/dL",
        "blood sugar": "mg/dL",
        "blood glucose level": "mg/dL",

        "temperature": "°C",
        "body temperature": "°C",
        "body temp": "°C",

        "weight": "kg",
        "body weight": "kg",
        "dose": "mg",
        "dose value": "mg",
        "dosage": "mg",
        "dosage value": "mg",
        "medication dose": "mg",

        "height": "cm",
        "body height": "cm",

        "blood pressure": "mmHg",
        "systolic blood pressure": "mmHg",
        "diastolic blood pressure": "mmHg",
        "systolic": "mmHg",
        "diastolic": "mmHg",

        "heart rate": "bpm",
        "pulse": "bpm",

        "respiratory rate": "breaths/min",
        "respiration rate": "breaths/min",

        "oxygen saturation": "%",
        "spo2": "%",
        "o2 saturation": "%",

        "hemoglobin": "g/dL",
        "haemoglobin": "g/dL",

        "cholesterol": "mg/dL",
        "total cholesterol": "mg/dL",
        "hdl cholesterol": "mg/dL",
        "ldl cholesterol": "mg/dL",
        "triglycerides": "mg/dL",

        "creatinine": "mg/dL",
        "urea": "mg/dL",
        "bun": "mg/dL",
        "bilirubin": "mg/dL",
        "uric acid": "mg/dL",
        "lactate": "mmol/L",
        "cholesterol": "mg/dL",
        "total cholesterol": "mg/dL",
        "hdl": "mg/dL",
        "ldl": "mg/dL",
        "triglyceride": "mg/dL",
        "triglycerides": "mg/dL",
        "phosphate": "mg/dL",
        "phosphorus": "mg/dL",

        "hba1c": "%",
        "hemoglobin a1c": "%",
        "haemoglobin a1c": "%",

        "sodium": "mmol/L",
        "potassium": "mmol/L",
        "magnesium": "mmol/L",
        "chloride": "mmol/L",
        "calcium": "mg/dL",

        "bilirubin": "mg/dL",
        "albumin": "g/dL",

        "ast": "U/L",
        "alt": "U/L",
        "crp": "mg/L",
        "c reactive protein": "mg/L",

        "fluid volume": "mL",
        "volume": "mL",

        "distance": "cm",
        "length": "cm",

        "time duration": "min",
        "duration": "min",
        "age": "years",
    }

    # Exact conversion constants.  These are deliberately kept here
    # rather than asking the LLM to calculate them.
    GLUCOSE_MMOL_L_TO_MG_DL = 18.0182
    LB_TO_KG = 0.45359237
    IN_TO_CM = 2.54

    @staticmethod
    def _is_missing(value: Any) -> bool:
        if value is None:
            return True

        try:
            result = pd.isna(value)
            if isinstance(result, bool):
                return result
        except (TypeError, ValueError):
            pass

        return False

    @classmethod
    def _safe_value(cls, value: Any) -> Any:
        if cls._is_missing(value):
            return None

        if hasattr(value, "item"):
            try:
                return value.item()
            except (TypeError, ValueError):
                pass

        return value

    @classmethod
    def _normalize_unit(cls, unit: Any) -> Optional[str]:
        if cls._is_missing(unit):
            return None

        text = str(unit).strip()
        if not text:
            return None

        text = (
            text
            .replace("μ", "µ")
            .replace("⁹", "^9")
            .replace("¹²", "^12")
        )

        key = text.lower().strip()

        if key in cls.UNIT_ALIASES:
            return cls.UNIT_ALIASES[key]

        return text

    @classmethod
    def _canonical_unit_for_attribute(
        cls,
        attribute: Any,
        value_column: str,
    ) -> Optional[str]:
        text = str(attribute or "").strip().lower()
        text = re.sub(r"[_\-]+", " ", text)
        text = re.sub(r"\s+", " ", text).strip()

        if text in cls.CANONICAL_UNITS:
            return cls.CANONICAL_UNITS[text]

        # Prefer the most specific key.
        for key in sorted(cls.CANONICAL_UNITS, key=len, reverse=True):
            if key in text:
                return cls.CANONICAL_UNITS[key]

        column_text = str(value_column).strip().lower()
        column_text = re.sub(r"[_\-]+", " ", column_text)
        column_text = re.sub(r"\s+", " ", column_text).strip()

        if column_text in cls.CANONICAL_UNITS:
            return cls.CANONICAL_UNITS[column_text]

        for key in sorted(cls.CANONICAL_UNITS, key=len, reverse=True):
            if key in column_text:
                return cls.CANONICAL_UNITS[key]

        return None

    @classmethod
    def _resolve_unit_column(
        cls,
        dataframe: pd.DataFrame,
        value_column: str,
        configured_unit_column: Any = None,
    ) -> Optional[str]:
        """
        Resolve the real unit column.

        A stale frontend configuration must never be allowed to use
        the selected numeric measurement column itself as the unit
        column.  For MIMIC-style labevents this explicitly prefers
        ``valueuom``.
        """
        columns = list(dataframe.columns)

        if (
            configured_unit_column
            and configured_unit_column in columns
            and configured_unit_column != value_column
        ):
            return str(configured_unit_column)

        normalized = {
            str(col).strip().lower().replace(" ", "_"): col
            for col in columns
        }

        for candidate in cls.UNIT_COLUMN_CANDIDATES:
            if candidate in normalized:
                found = normalized[candidate]
                if found != value_column:
                    return str(found)

        value_norm = (
            str(value_column)
            .strip()
            .lower()
            .replace(" ", "_")
            .replace("-", "_")
        )

        for col in columns:
            if col == value_column:
                continue

            col_norm = (
                str(col)
                .strip()
                .lower()
                .replace(" ", "_")
                .replace("-", "_")
            )

            if "unit" not in col_norm and col_norm != "uom":
                continue

            if (
                col_norm in {"unit", "units", "uom"}
                or value_norm in col_norm
                or col_norm.startswith(value_norm + "_")
            ):
                return str(col)

        return None

    @classmethod
    def _resolve_attribute_column(
        cls,
        dataframe: pd.DataFrame,
        value_column: str,
        unit_column: Optional[str],
        configured: Any = None,
    ) -> Optional[str]:
        if configured in dataframe.columns:
            return str(configured)

        normalized = {
            str(col).strip().lower().replace(" ", "_"): col
            for col in dataframe.columns
        }

        # OMR data stores the measurement identity in result_name and the
        # unit separately in unit_name. Prefer that label so Weight (Lbs)
        # resolves to the canonical unit kg instead of generic mass units.
        for candidate in ("result_name", "resultname", "measurement_name", "measurementname"):
            if candidate in normalized:
                found = normalized[candidate]
                if found not in {value_column, unit_column}:
                    return str(found)

        for candidate in cls.ATTRIBUTE_COLUMN_CANDIDATES:
            if candidate in normalized:
                found = normalized[candidate]
                if found not in {value_column, unit_column}:
                    return str(found)

        return None

    @classmethod
    def _evaluate_numeric_expression_node(cls, node: ast.AST) -> float:
        """Evaluate a small arithmetic expression without using eval()."""
        binary_ops = {
            ast.Add: operator.add,
            ast.Sub: operator.sub,
            ast.Mult: operator.mul,
            ast.Div: operator.truediv,
        }
        if isinstance(node, ast.Expression):
            return cls._evaluate_numeric_expression_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            value = float(node.value)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            operand = cls._evaluate_numeric_expression_node(node.operand)
            value = operand if isinstance(node.op, ast.UAdd) else -operand
        elif isinstance(node, ast.BinOp) and type(node.op) in binary_ops:
            left = cls._evaluate_numeric_expression_node(node.left)
            right = cls._evaluate_numeric_expression_node(node.right)
            if isinstance(node.op, ast.Div) and right == 0:
                raise ValueError("Division by zero is not permitted.")
            value = binary_ops[type(node.op)](left, right)
        else:
            raise ValueError("Expression contains unsupported syntax.")
        if not pd.notna(value) or abs(value) > 1e15:
            raise ValueError("Expression result is outside the safe range.")
        return float(value)

    @classmethod
    def _parse_numeric_expression(cls, value: Any) -> Optional[float]:
        """Parse only a complete, bounded arithmetic expression."""
        if cls._is_missing(value) or isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            return None
        text = str(value).strip()
        if not text or not re.search(r"[+*/×xX]", text):
            return None
        # Accept multiplication symbols commonly used in tabular values.
        expression = text.replace("×", "*")
        expression = re.sub(r"\s+[xX]\s+", "*", expression)
        if not re.fullmatch(r"[0-9eE.()+*/+\-\s]+", expression):
            return None
        try:
            tree = ast.parse(expression, mode="eval")
            nodes = list(ast.walk(tree))
            if len(nodes) > 30 or sum(isinstance(n, ast.BinOp) for n in nodes) > 10:
                return None
            result = cls._evaluate_numeric_expression_node(tree)
            return result
        except (SyntaxError, ValueError, TypeError, ZeroDivisionError, OverflowError):
            return None

    @classmethod
    def _extract_numeric_and_embedded_unit(
        cls,
        value: Any,
    ) -> Tuple[Optional[float], Optional[str]]:
        if cls._is_missing(value):
            return None, None

        if isinstance(value, bool):
            return None, None

        if isinstance(value, (int, float)):
            try:
                return float(value), None
            except (TypeError, ValueError):
                return None, None

        text = str(value).strip()
        expression_value = cls._parse_numeric_expression(value)
        if expression_value is not None:
            return expression_value, None

        match = re.match(
            r"^\s*"
            r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
            r"\s*(.*?)"
            r"\s*$",
            text,
        )

        if not match:
            try:
                return float(pd.to_numeric(value, errors="raise")), None
            except (TypeError, ValueError):
                return None, None

        try:
            numeric = float(match.group(1))
        except (TypeError, ValueError):
            return None, None

        unit_text = match.group(2).strip()
        return numeric, cls._normalize_unit(unit_text) if unit_text else None

    @classmethod
    def _conversion(
        cls,
        value: float,
        source_unit: str,
        target_unit: str,
        measurement_context: Optional[str] = None,
    ) -> Tuple[Optional[float], bool, str]:
        """Deterministic medical/physical unit conversion.

        Context-free conversions are limited to relationships whose factor is
        independent of analyte identity.  Analyte-specific mass↔molar
        conversions are enabled only when a measurement context is explicitly
        available, preventing a generic MIMIC ``valuenum`` column from using
        the wrong molecular-weight factor.
        """
        source = cls._normalize_unit(source_unit)
        target = cls._normalize_unit(target_unit)
        if not source or not target:
            return None, False, "Source or target unit is missing."
        try:
            value = float(value)
        except (TypeError, ValueError, OverflowError):
            return None, False, "Measurement value is not a valid number."
        if not pd.notna(value) or value in (float("inf"), float("-inf")):
            return None, False, "Measurement value must be finite."
        if source == target:
            return value, True, "Source unit already matches canonical unit."

        # Temperature
        if source == "°F" and target == "°C":
            return (value - 32.0) * 5.0 / 9.0, True, "Converted temperature from °F to °C."
        if source == "°C" and target == "°F":
            return value * 9.0 / 5.0 + 32.0, True, "Converted temperature from °C to °F."
        if source == "K" and target == "°C":
            return value - 273.15, True, "Converted temperature from K to °C."
        if source == "°C" and target == "K":
            return value + 273.15, True, "Converted temperature from °C to K."

        # Mass
        mass_to_g = {"kg": 1000.0, "g": 1.0, "mg": 0.001, "µg": 0.000001,
                     "ng": 0.000000001, "pg": 0.000000000001, "lb": 453.59237}
        if source in mass_to_g and target in mass_to_g:
            return value * mass_to_g[source] / mass_to_g[target], True, f"Converted mass from {source} to {target}."

        # Length
        length_to_cm = {"m": 100.0, "cm": 1.0, "mm": 0.1, "in": 2.54}
        if source in length_to_cm and target in length_to_cm:
            return value * length_to_cm[source] / length_to_cm[target], True, f"Converted length from {source} to {target}."

        # Volume
        volume_to_ml = {"L": 1000.0, "mL": 1.0, "µL": 0.001}
        if source in volume_to_ml and target in volume_to_ml:
            return value * volume_to_ml[source] / volume_to_ml[target], True, f"Converted volume from {source} to {target}."

        # Pressure
        pressure_to_mmhg = {"mmHg": 1.0, "kPa": 7.50061683, "cmH2O": 0.73555924}
        if source in pressure_to_mmhg and target in pressure_to_mmhg:
            return value * pressure_to_mmhg[source] / pressure_to_mmhg[target], True, f"Converted pressure from {source} to {target}."

        # Time
        time_to_min = {"s": 1.0/60.0, "min": 1.0, "h": 60.0}
        if source in time_to_min and target in time_to_min:
            return value * time_to_min[source] / time_to_min[target], True, f"Converted time from {source} to {target}."

        # Heart / respiratory rate
        heart_to_bpm = {"bpm": 1.0, "milli-bpm": 0.001, "beats/s": 60.0, "1/min": 1.0}
        if source in heart_to_bpm and target in heart_to_bpm:
            return value * heart_to_bpm[source] / heart_to_bpm[target], True, f"Converted heart rate from {source} to {target}."
        respiratory_to_min = {"breaths/min": 1.0, "breaths/h": 1.0 / 60.0, "breaths/s": 60.0, "insp/min": 1.0}
        if source in respiratory_to_min and target in respiratory_to_min:
            return value * respiratory_to_min[source] / respiratory_to_min[target], True, f"Converted respiratory rate from {source} to {target}."

        # Cell-volume units
        cell_volume_to_fl = {"fL": 1.0, "pL": 0.001, "nL": 1000.0}
        if source in cell_volume_to_fl and target in cell_volume_to_fl:
            return value * cell_volume_to_fl[source] / cell_volume_to_fl[target], True, f"Converted cell volume from {source} to {target}."

        # Molar concentration prefix conversions (dimensionally exact).
        # Analyte-specific molar-to-mass conversions are handled separately below.
        molar_to_mmol_l = {"mol/L": 1000.0, "mmol/L": 1.0, "µmol/L": 0.001}
        if source in molar_to_mmol_l and target in molar_to_mmol_l:
            return value * molar_to_mmol_l[source] / molar_to_mmol_l[target], True, f"Converted molar concentration from {source} to {target}."

        # Mass concentration conversions.  Every factor expresses the unit
        # in g/L, so conversions across both numerator prefixes and volume
        # denominators use one consistent equation:
        #     converted = value * source_factor / target_factor
        # Examples: 1 mg/mL = 1 g/L = 100 mg/dL = 1000 mg/L.
        concentration_to_g_l = {
            "g/L": 1.0,
            "g/dL": 10.0,
            "g/mL": 1000.0,
            "mg/L": 0.001,
            "mg/dL": 0.01,
            "mg/mL": 1.0,
            "µg/L": 0.000001,
            "µg/dL": 0.00001,
            "µg/mL": 0.001,
            "ng/L": 0.000000001,
            "ng/dL": 0.00000001,
            "ng/mL": 0.000001,
            "pg/L": 0.000000000001,
            "pg/mL": 0.000000001,
        }
        if source in concentration_to_g_l and target in concentration_to_g_l:
            converted = value * concentration_to_g_l[source] / concentration_to_g_l[target]
            return converted, True, f"Converted mass concentration from {source} to {target}."

        # Activity units: IU and U are treated as aliases for the same
        # reported activity scale; volume denominator conversion is exact.
        activity_to_u_l = {"IU/L": 1.0, "U/L": 1.0, "IU/mL": 1000.0, "U/mL": 1000.0}
        if source in activity_to_u_l and target in activity_to_u_l:
            return value * activity_to_u_l[source] / activity_to_u_l[target], True, f"Converted activity from {source} to {target}."

        # Blood-cell count reporting conventions.
        cell_to_billion_l = {"K/uL": 1.0, "10^9/L": 1.0}
        if source in cell_to_billion_l and target in cell_to_billion_l:
            return value, True, f"Normalized cell count from {source} to {target}."
        cell_to_trillion_l = {"M/uL": 1.0, "10^12/L": 1.0}
        if source in cell_to_trillion_l and target in cell_to_trillion_l:
            return value, True, f"Normalized cell count from {source} to {target}."

        # Percentage/fraction
        if source == "fraction" and target == "%":
            return value * 100.0, True, "Converted fraction to percentage."
        if source == "%" and target == "fraction":
            return value / 100.0, True, "Converted percentage to fraction."

        # Flow / urine output
        flow_to_ml_min = {"mL/min": 1.0, "L/min": 1000.0}
        if source in flow_to_ml_min and target in flow_to_ml_min:
            return value * flow_to_ml_min[source] / flow_to_ml_min[target], True, f"Converted flow from {source} to {target}."
        flow_time = {"mL/h": 1.0, "L/h": 1000.0, "mL/day": 1.0/24.0, "L/day": 1000.0/24.0}
        if source in flow_time and target in flow_time:
            return value * flow_time[source] / flow_time[target], True, f"Converted volume/time from {source} to {target}."

        # Volume/mass and flow/mass clinical rates.
        if source in {"mL/kg", "mL/kg/min", "mL/min/kg"} and target in {"mL/kg", "mL/kg/min", "mL/min/kg"}:
            if source == target:
                return value, True, "Source unit already matches canonical unit."
            # mL/kg/min and mL/min/kg are dimensionally identical.
            if {source, target} == {"mL/kg/min", "mL/min/kg"}:
                return value, True, f"Normalized equivalent flow-per-mass units from {source} to {target}."

        # Osmolality/osmolarity are separate physical families.
        if source in {"mOsm/kg", "Osm/kg"} and target in {"mOsm/kg", "Osm/kg"}:
            factors = {"mOsm/kg": 1.0, "Osm/kg": 1000.0}
            return value * factors[source] / factors[target], True, f"Converted osmolality from {source} to {target}."
        if source in {"mOsm/L", "Osm/L"} and target in {"mOsm/L", "Osm/L"}:
            factors = {"mOsm/L": 1.0, "Osm/L": 1000.0}
            return value * factors[source] / factors[target], True, f"Converted osmolarity from {source} to {target}."

        # Energy
        if source in {"kcal", "kJ"} and target in {"kcal", "kJ"}:
            kcal_to_kj = {"kcal": 4.184, "kJ": 1.0}
            return value * kcal_to_kj[source] / kcal_to_kj[target], True, f"Converted energy from {source} to {target}."

        # HbA1c: IFCC mmol/mol ↔ NGSP % conversion. This is a clinical
        # reporting conversion rather than a physical dimensional conversion.
        context = str(measurement_context or "").strip().lower()
        if "hba1c" in context or "hemoglobin a1c" in context or "glycated hemoglobin" in context:
            if source == "%" and target == "mmol/mol":
                return value * 10.93 - 23.5, True, "Converted HbA1c from NGSP % to IFCC mmol/mol."
            if source == "mmol/mol" and target == "%":
                return (value + 23.5) / 10.93, True, "Converted HbA1c from IFCC mmol/mol to NGSP %."

        # Analyte-specific molar↔mass conversions. These are enabled ONLY
        # when the supplied measurement context identifies the analyte.
        # Never apply a generic mmol/L -> mg/dL multiplier: the factor depends
        # on molecular weight. Descriptive labels such as "Glucose, serum"
        # are accepted, but unknown/generic contexts are deliberately rejected.
        analyte = str(context or "").replace("_", " ").replace("-", " ")
        analyte = re.sub(r"[^a-z0-9]+", " ", analyte).strip()
        analyte = re.sub(r"\s+", " ", analyte)

        analyte_constants = {
            # More-specific names are matched before their broader names.
            "blood urea nitrogen": ("mmol/L", "mg/dL", 2.801),
            "bun": ("mmol/L", "mg/dL", 2.801),
            "hdl cholesterol": ("mmol/L", "mg/dL", 38.67),
            "ldl cholesterol": ("mmol/L", "mg/dL", 38.67),
            "total cholesterol": ("mmol/L", "mg/dL", 38.67),
            "blood glucose": ("mmol/L", "mg/dL", 18.0182),
            "glucose": ("mmol/L", "mg/dL", 18.0182),
            "creatinine": ("µmol/L", "mg/dL", 1.0 / 88.4),
            "bilirubin": ("µmol/L", "mg/dL", 1.0 / 17.104),
            "urea": ("mmol/L", "mg/dL", 6.006),
            "cholesterol": ("mmol/L", "mg/dL", 38.67),
            "triglycerides": ("mmol/L", "mg/dL", 88.57),
            "triglyceride": ("mmol/L", "mg/dL", 88.57),
            "uric acid": ("mmol/L", "mg/dL", 16.81),
            "lactate": ("mmol/L", "mg/dL", 9.008),
            "calcium": ("mmol/L", "mg/dL", 4.008),
            "magnesium": ("mmol/L", "mg/dL", 2.431),
            "phosphate": ("mmol/L", "mg/dL", 3.097),
            "phosphorus": ("mmol/L", "mg/dL", 3.097),
        }

        matched_analyte = None
        for analyte_name in sorted(analyte_constants, key=len, reverse=True):
            # Token-boundary matching accepts descriptive labels without
            # matching an analyte name embedded inside an unrelated word.
            if re.search(
                rf"(?<![a-z0-9]){re.escape(analyte_name)}(?![a-z0-9])",
                analyte,
            ):
                matched_analyte = analyte_name
                break

        if matched_analyte:
            molar_unit, mass_unit, factor = analyte_constants[matched_analyte]
            if source == molar_unit and target == mass_unit:
                return value * factor, True, (
                    f"Converted {matched_analyte} from {source} to {target} "
                    "using its analyte-specific factor."
                )
            if source == mass_unit and target == molar_unit:
                return value / factor, True, (
                    f"Converted {matched_analyte} from {mass_unit} to {molar_unit} "
                    "using its analyte-specific factor."
                )

        return None, False, f"No deterministic conversion rule exists from {source} to {target} without sufficient measurement context."

    @classmethod
    def _format_value(
        cls,
        value: float,
        unit: str,
    ) -> float:
        """
        Store converted values with at most two decimal places for ordinary
        magnitudes. For non-zero magnitudes below 0.01, retain three
        significant figures so clinically meaningful small measurements do
        not become 0.00.

        Examples:
            69.85321 kg -> 69.85 kg
            37.7777 °C -> 37.78 °C
            0.002345555 kg -> 0.00235 kg
            0.000157 mg -> 0.000157 mg

        Conversion is always completed before rounding and uses deterministic
        Python conversion rules only.
        """
        normalized = cls._normalize_unit(unit)
        try:
            decimal_value = Decimal(str(value))
            if not decimal_value.is_finite():
                raise InvalidOperation

            if decimal_value == 0:
                return 0.0

            if abs(decimal_value) < Decimal("0.01"):
                # Keep three significant figures for small non-zero values.
                exponent = decimal_value.copy_abs().adjusted() - 2
                quantum = Decimal("1").scaleb(exponent)
                rounded_value = decimal_value.quantize(
                    quantum,
                    rounding=ROUND_HALF_UP,
                )
            else:
                rounded_value = decimal_value.quantize(
                    Decimal("0.01"),
                    rounding=ROUND_HALF_UP,
                )

            # Avoid displaying negative zero after rounding.
            if rounded_value == 0:
                return 0.0
            return float(rounded_value)
        except (ValueError, TypeError, InvalidOperation):
            return float(value)

    @classmethod
    def _ensure_numeric_column(
        cls,
        dataframe: pd.DataFrame,
        column: str,
    ) -> None:
        """
        Force a dedicated measurement column to numeric dtype.

        This fixes the pandas StringDtype failure:
        Invalid value '...' for dtype 'str'
        """
        dataframe[column] = pd.to_numeric(
            dataframe[column],
            errors="coerce",
        ).astype("float64")


    # =========================================================
    # GLOBAL SELECTED-COLUMN UNIT NORMALIZATION
    # =========================================================
    #
    # Unit Inconsistency is intentionally different from the other
    # taxonomies.  The user selects ONLY:
    #
    #     1. grouping identifier (context only)
    #     2. numerical/value column
    #     3. unit column
    #
    # The complete value/unit pair is scanned. The selected grouping
    # identifier provides comparison context only; it never forces
    # grouped values to become equal.
    #
    # This entry point performs detection only: it scans selected value/unit
    # pairs and emits canonical-unit hints and suspected rows. It does not
    # convert values or modify unit cells. The active LLMRepair workflow
    # currently proposes replacement value/unit pairs, so the caller must
    # validate those proposals before any approval or dataset commit.
    # =========================================================

    # Safe context-free medical unit families.  Analyte-specific molar↔mass
    # relationships are enabled by _conversion only when metadata supplies a
    # measurement context.
    GLOBAL_CANONICAL_UNITS = {
        "mass": "g", "length": "cm", "volume": "mL", "temperature": "°C", "time": "min",
        "pressure": "mmHg", "concentration_mass_mg": "mg/dL", "concentration_mass_ug": "µg/L",
        "concentration_mass_ng": "ng/mL", "concentration_mass_pg": "pg/L", "concentration_mass_g": "g/dL",
        "concentration_molar": "mmol/L", "concentration_micromolar": "µmol/L", "ratio_molar": "mmol/mol",
        "electrolyte": "mEq/L", "activity": "IU/L", "cell_count_k": "K/uL", "cell_count_m": "M/uL",
        "volume_cell": "fL",
        "volume_cell_p": "pL",
        "volume_cell_n": "nL",
        "volume_per_mass": "mL/kg",
        "flow_per_mass": "mL/kg/min",
        "flow_per_mass_alt": "mL/min/kg", "osmolality": "mOsm/kg", "osmolarity": "mOsm/L", "electrical_potential": "mV",
        "current": "mA", "flow_volume": "mL/min", "flow_volume_time": "mL/h", "heart_rate": "bpm",
        "respiratory_rate": "breaths/min", "count_units": "units", "percentage": "%", "frequency": "Hz", "energy": "kcal",
    }

    GLOBAL_UNIT_FAMILIES = {
        "kg": "mass", "g": "mass", "mg": "mass", "ng": "mass", "pg": "mass", "µg": "mass", "lb": "mass",
        "m": "length", "cm": "length", "mm": "length", "in": "length", "L": "volume", "mL": "volume", "µL": "volume",
        "°C": "temperature", "°F": "temperature", "K": "temperature", "s": "time", "min": "time", "h": "time",
        "mmHg": "pressure", "cmH2O": "pressure", "kPa": "pressure",
        "mg/dL": "concentration_mass_mg", "mg/L": "concentration_mass_mg", "mg/mL": "concentration_mass_mg",
        "µg/L": "concentration_mass_ug", "µg/dL": "concentration_mass_ug",
        "µg/mL": "concentration_mass_ug",
        "ng/L": "concentration_mass_ng", "ng/mL": "concentration_mass_ng", "ng/dL": "concentration_mass_ng",
        "pg/L": "concentration_mass_pg", "pg/mL": "concentration_mass_pg",
        "g/dL": "concentration_mass_g", "g/L": "concentration_mass_g", "g/mL": "concentration_mass_g",
        "mmol/L": "concentration_molar", "mol/L": "concentration_molar", "µmol/L": "concentration_micromolar", "mmol/mol": "ratio_molar",
        "mmol/kg": "molar_per_mass",
        "mEq/kg": "electrolyte_per_mass",
        "mEq/L": "electrolyte", "IU/L": "activity", "U/L": "activity", "IU/mL": "activity", "U/mL": "activity",
        "K/uL": "cell_count_k", "10^9/L": "cell_count_k", "M/uL": "cell_count_m", "10^12/L": "cell_count_m",
        "fL": "volume_cell", "pL": "volume_cell_p", "nL": "volume_cell_n",
        "mL/kg": "volume_per_mass", "mL/kg/min": "flow_per_mass", "mL/min/kg": "flow_per_mass_alt",
        "mOsm/kg": "osmolality", "Osm/kg": "osmolality", "mOsm/L": "osmolarity", "Osm/L": "osmolarity",
        "mV": "electrical_potential", "mA": "current", "L/min": "flow_volume", "mL/min": "flow_volume",
        "mL/h": "flow_volume_time", "L/h": "flow_volume_time", "mL/day": "flow_volume_time", "L/day": "flow_volume_time",
        "bpm": "heart_rate", "milli-bpm": "heart_rate", "beats/s": "heart_rate", "1/min": "heart_rate",
        "breaths/min": "respiratory_rate", "breaths/h": "respiratory_rate", "breaths/s": "respiratory_rate", "insp/min": "respiratory_rate",
        "units": "count_units", "%": "percentage", "fraction": "percentage", "Hz": "frequency", "kcal": "energy", "kJ": "energy",
    }

    @classmethod
    def _load_mimic_itemid_labels(
        cls,
        dataframe: pd.DataFrame,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, str]:
        """Load MIMIC-IV labels from the matching dictionary table.

        ``chartevents`` itemids are defined by ``d_items.csv``; ``labevents``
        itemids are defined by ``d_labitems.csv``. Prefer the appropriate
        dictionary based on the uploaded table's columns, while allowing an
        explicit path or supplied mapping to take precedence.
        """
        metadata = dict(metadata or {})
        supplied = metadata.get("itemid_label_map")
        if isinstance(supplied, dict):
            return {
                str(key).strip(): str(value).strip()
                for key, value in supplied.items()
                if not cls._is_missing(key) and not cls._is_missing(value)
            }
        if "itemid" not in dataframe.columns:
            return {}

        is_chartevents_like = "stay_id" in dataframe.columns or "storetime" in dataframe.columns
        preferred_table = "d_items.csv" if is_chartevents_like else "d_labitems.csv"
        alternate_table = "d_labitems.csv" if is_chartevents_like else "d_items.csv"
        candidates = []
        configured_keys = (
            ("d_items_path", "d_labitems_path")
            if is_chartevents_like
            else ("d_labitems_path", "d_items_path")
        )
        for key in configured_keys:
            configured = metadata.get(key)
            if configured:
                candidates.append(Path(str(configured)).expanduser())

        cwd = Path.cwd()
        module_dir = Path(__file__).resolve().parent
        bases = [cwd, *list(cwd.parents)[:3], module_dir, *list(module_dir.parents)[:5]]
        seen = set()
        for base in bases:
            if base in seen:
                continue
            seen.add(base)
            for filename in (preferred_table, alternate_table):
                candidates.extend([
                    base / filename,
                    base / "data" / filename,
                    base / "datasets" / filename,
                ])

        seen_candidates = set()
        for candidate in candidates:
            try:
                candidate = candidate.resolve()
                if candidate in seen_candidates or not candidate.is_file():
                    continue
                seen_candidates.add(candidate)
                lookup = pd.read_csv(
                    candidate,
                    usecols=["itemid", "label"],
                    dtype={"itemid": "string", "label": "string"},
                ).dropna(subset=["itemid", "label"])
                result = {}
                for row in lookup.itertuples(index=False):
                    label = str(row.label).strip()
                    if not label:
                        continue
                    raw_key = str(row.itemid).strip()
                    try:
                        key = str(int(float(raw_key)))
                    except (TypeError, ValueError, OverflowError):
                        key = raw_key
                    result[key] = label
                if result:
                    return result
            except (OSError, ValueError, pd.errors.ParserError, AttributeError):
                continue
        return {}

    @classmethod
    def _mimic_label_for_row(
        cls,
        dataframe: pd.DataFrame,
        row_index: Any,
        itemid_labels: Dict[str, str],
    ) -> Optional[str]:
        if "itemid" not in dataframe.columns or not itemid_labels:
            return None
        itemid = dataframe.at[row_index, "itemid"]
        if cls._is_missing(itemid):
            return None
        try:
            key = str(int(float(str(itemid).strip())))
        except (TypeError, ValueError, OverflowError):
            key = str(itemid).strip()
        return itemid_labels.get(key)

    @classmethod
    def _mimic_canonical_unit_for_label(cls, label: Any) -> Optional[str]:
        """Return conservative, label-aware canonical units for MIMIC items.

        These rules cover common lab and ICU chart measurements. They do not
        infer units from the numeric value and they never perform conversion;
        the deterministic conversion registry still validates the source and
        target dimensions before a proposed pair is changed.
        """
        if cls._is_missing(label):
            return None
        text = re.sub(r"\s+", " ", str(label).strip().lower())
        text = text.replace("µ", "u").replace("μ", "u")
        compact = re.sub(r"[^a-z0-9]+", " ", text).strip()

        exact = {
            # Common hematology / laboratory analytes.
            "mch": "pg",
            "mean corpuscular hemoglobin": "pg",
            "mean corpuscular haemoglobin": "pg",
            "mchc": "g/dL",
            "mean corpuscular hemoglobin concentration": "g/dL",
            "mean corpuscular haemoglobin concentration": "g/dL",
            "prothrombin time": "s",
            "pt": "s",
            "red blood cells": "M/uL",
            "rbc": "M/uL",
            "erythrocytes": "M/uL",
            # Common bedside vital signs and chart measurements.
            "heart rate": "bpm",
            "pulse": "bpm",
            "respiratory rate": "breaths/min",
            "resp rate": "breaths/min",
            "respiration rate": "breaths/min",
            "temperature": "°C",
            "body temperature": "°C",
            "temperature celsius": "°C",
            "temperature fahrenheit": "°C",
            "systolic blood pressure": "mmHg",
            "diastolic blood pressure": "mmHg",
            "blood pressure": "mmHg",
            "non invasive blood pressure systolic": "mmHg",
            "non invasive blood pressure diastolic": "mmHg",
            "oxygen saturation": "%",
            "spo2": "%",
            "o2 saturation": "%",
            "fraction inspired oxygen": "%",
            "fio2": "%",
            "weight": "kg",
            "body weight": "kg",
            "height": "cm",
            "body height": "cm",
            "peep": "cmH2O",
            "positive end expiratory pressure": "cmH2O",
            "airway pressure": "cmH2O",
            "central venous pressure": "mmHg",
            "glucose": "mg/dL",
            "blood glucose": "mg/dL",
            "fingerstick glucose": "mg/dL",
            "creatinine": "mg/dL",
            "bilirubin": "mg/dL",
            "blood urea nitrogen": "mg/dL",
            "bun": "mg/dL",
            "lactate": "mmol/L",
            "potassium": "mmol/L",
            "sodium": "mmol/L",
            "chloride": "mmol/L",
            "calcium": "mg/dL",
            "magnesium": "mg/dL",
            "phosphate": "mg/dL",
            "phosphorus": "mg/dL",
            "hba1c": "%",
            "hemoglobin a1c": "%",
        }
        if compact in exact:
            return exact[compact]

        # Exact token-based variants commonly found in d_items/d_labitems.
        if "mean corpuscular hemoglobin concentration" in compact or "mean corpuscular haemoglobin concentration" in compact:
            return "g/dL"
        if "mean corpuscular hemoglobin" in compact or "mean corpuscular haemoglobin" in compact:
            return "pg"
        if "prothrombin time" in compact:
            return "s"
        if "red blood cell" in compact or compact == "erythrocyte count":
            return "M/uL"
        if "oxygen saturation" in compact or compact.startswith("spo2") or "o2 saturation" in compact:
            return "%"
        if "respiratory rate" in compact or compact.startswith("resp rate") or "respiration rate" in compact:
            return "breaths/min"
        if "heart rate" in compact or compact == "pulse rate":
            return "bpm"
        if "temperature" in compact and not any(token in compact for token in ("gradient", "difference")):
            return "°C"
        if "systolic blood pressure" in compact or "diastolic blood pressure" in compact or compact == "blood pressure":
            return "mmHg"
        if "glucose" in compact and not any(token in compact for token in ("insulin", "dose")):
            return "mg/dL"
        if "creatinine" in compact:
            return "mg/dL"
        if "bilirubin" in compact:
            return "mg/dL"
        if "hba1c" in compact or "hemoglobin a1c" in compact or "glycated hemoglobin" in compact:
            return "%"
        return None

    @classmethod
    def _medical_context_name(cls, measurement_context: Any) -> str:
        text = str(measurement_context or "").strip().lower()
        text = text.replace("_", " ").replace("-", " ")
        return re.sub(r"\s+", " ", text).strip()

    @classmethod
    def _medical_unit_family(cls, unit: Any, measurement_context: Any = None) -> Optional[str]:
        normalized = cls._normalize_unit(unit)
        if not normalized:
            return None
        context = cls._medical_context_name(measurement_context)
        analyte_contexts = {
            "glucose": {"mg/dL", "mmol/L"},
            "blood glucose": {"mg/dL", "mmol/L"},
            "potassium": {"mmol/L", "µmol/L"},
            "creatinine": {"mg/dL", "mg/L", "µmol/L"},
            "bilirubin": {"mg/dL", "µmol/L"},
            "urea": {"mg/dL", "mmol/L"},
            "blood urea nitrogen": {"mg/dL", "mmol/L"},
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
        for name, units in analyte_contexts.items():
            if name in context and normalized in units:
                return f"medical::{name}"
        return cls.GLOBAL_UNIT_FAMILIES.get(normalized)

    @classmethod
    def _medical_canonical_unit(cls, unit: Any, measurement_context: Any = None) -> Optional[str]:
        normalized = cls._normalize_unit(unit)
        context = cls._medical_context_name(measurement_context)
        if normalized:
            if "hba1c" in context or "hemoglobin a1c" in context or "glycated hemoglobin" in context:
                if normalized in {"%", "mmol/mol"}:
                    return "%"
            analyte_defaults = {
                "glucose": "mg/dL", "blood glucose": "mg/dL", "potassium": "mmol/L", "creatinine": "mg/dL",
                "bilirubin": "mg/dL", "urea": "mg/dL", "blood urea nitrogen": "mg/dL", "bun": "mg/dL",
                "cholesterol": "mg/dL", "total cholesterol": "mg/dL", "hdl": "mg/dL", "hdl cholesterol": "mg/dL",
                "ldl": "mg/dL", "ldl cholesterol": "mg/dL", "triglycerides": "mg/dL", "uric acid": "mg/dL",
                "lactate": "mmol/L", "calcium": "mg/dL", "magnesium": "mmol/L", "phosphate": "mg/dL", "phosphorus": "mg/dL",
            }
            for name, canonical in analyte_defaults.items():
                if name in context and normalized in {"mg/dL", "mg/L", "mmol/L", "µmol/L"}:
                    source_family = cls._medical_unit_family(normalized, context)
                    target_family = cls._medical_unit_family(canonical, context)
                    if source_family is not None and source_family == target_family:
                        return canonical

            # Respect an explicitly selected measurement name when it has a
            # known clinical canonical unit (for example, weight -> kg and
            # height -> cm). Only fall back to a generic unit-family default
            # when the selected context does not identify a measurement.
            contextual_canonical = cls._canonical_unit_for_attribute(
                context,
                "",
            )
            if contextual_canonical:
                contextual_unit = cls._normalize_unit(contextual_canonical)
                contextual_family = cls._medical_unit_family(
                    contextual_unit,
                    measurement_context=None,
                )
                source_family = cls._medical_unit_family(
                    normalized,
                    measurement_context=None,
                )
                if contextual_family == source_family:
                    return contextual_unit

        return cls._global_canonical_unit(normalized)

    @classmethod
    def _global_unit_family(cls, unit: Any) -> Optional[str]:
        normalized = cls._normalize_unit(unit)
        return cls.GLOBAL_UNIT_FAMILIES.get(normalized)

    @classmethod
    def _global_canonical_unit(cls, unit: Any) -> Optional[str]:
        family = cls._global_unit_family(unit)
        if family is None:
            return None
        return cls.GLOBAL_CANONICAL_UNITS.get(family)

    @classmethod
    def _validate_and_enforce_global_unit_postconditions(
        cls,
        original_dataframe: pd.DataFrame,
        repaired_dataframe: pd.DataFrame,
        value_column: str,
        unit_column: Optional[str],
        converted_rows,
        measurement_context: Optional[str] = None,
        measurement_context_column: Optional[str] = None,
    ):
        """
        Final safety guard for Unit Inconsistency repair.

        The repair result is constrained to the deterministic unit-family
        registry.  A proposed unit can never cross into another physical
        family.  This guard also guarantees that a recognized non-canonical
        source unit is normalized to that family's canonical unit, including
        unit-only normalizations such as:

            insp/min -> breaths/min

        where the numerical value is intentionally unchanged.
        """
        repaired = repaired_dataframe.copy(deep=True)
        validated_rows = []
        rejected_rows = []

        if not unit_column or unit_column not in repaired.columns:
            return repaired, validated_rows, rejected_rows

        for row_index in list(converted_rows or []):
            if row_index not in original_dataframe.index:
                continue

            source_raw = original_dataframe.at[row_index, unit_column]
            source_unit = cls._normalize_unit(source_raw)
            context = measurement_context
            if (
                measurement_context_column
                and measurement_context_column in original_dataframe.columns
            ):
                row_context = original_dataframe.at[row_index, measurement_context_column]
                if not cls._is_missing(row_context):
                    context = str(row_context)
            family = cls._medical_unit_family(source_unit, context)
            canonical = cls._medical_canonical_unit(source_unit, context)

            if not family or not canonical:
                rejected_rows.append(row_index)
                # Preserve the original pair when the source unit is not
                # safely represented by the deterministic registry.
                repaired.at[row_index, unit_column] = source_raw
                if value_column in original_dataframe.columns:
                    repaired.at[row_index, value_column] = (
                        original_dataframe.at[row_index, value_column]
                    )
                continue

            proposed_unit = cls._normalize_unit(
                repaired.at[row_index, unit_column]
            )

            # The final unit MUST be the canonical unit of the source
            # unit's own family. Never accept a cross-family LLM/unit value.
            if proposed_unit != canonical:
                rejected_rows.append(row_index)
                repaired.at[row_index, unit_column] = canonical

            # Recompute the numerical value deterministically from the
            # ORIGINAL source pair. This prevents any later LLM proposal
            # from introducing an unrelated-family conversion.
            raw_value = original_dataframe.at[row_index, value_column]
            numeric_value, embedded_unit = (
                cls._extract_numeric_and_embedded_unit(raw_value)
            )

            if numeric_value is None:
                rejected_rows.append(row_index)
                repaired.at[row_index, value_column] = raw_value
                repaired.at[row_index, unit_column] = source_raw
                continue

            converted, ok, _ = cls._conversion(
                numeric_value,
                source_unit,
                canonical,
                measurement_context=context,
            )

            if not ok:
                rejected_rows.append(row_index)
                repaired.at[row_index, value_column] = raw_value
                repaired.at[row_index, unit_column] = source_raw
                continue

            final_value = cls._format_value(
                converted,
                canonical,
            )
            repaired.at[row_index, value_column] = final_value
            repaired.at[row_index, unit_column] = canonical
            validated_rows.append(row_index)

        return repaired, validated_rows, rejected_rows

    @classmethod
    def apply_global_column_normalization(
        cls,
        dataframe: pd.DataFrame,
        value_column: str,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        """
        Detect unit inconsistencies without repairing the dataset.

        Python performs deterministic inspection only: it parses values,
        normalizes unit labels for comparison, groups compatible unit
        representations, and identifies rows that may need normalization.
        It does NOT change numeric values or unit cells. The LLM repair layer
        is responsible for proposing replacement values and canonical units.
        """
        metadata = dict(metadata or {})
        if value_column not in dataframe.columns:
            raise ValueError(
                f"Target measurement column '{value_column}' was not found."
            )

        original = dataframe.copy(deep=True)
        proposal = dataframe.copy(deep=True)

        unit_column = cls._resolve_unit_column(
            original, value_column, metadata.get("unit_column")
        )
        measurement_context_column = metadata.get("measurement_context_column")
        if measurement_context_column not in original.columns:
            measurement_context_column = None

        # MIMIC-IV chartevents/labevents often store the measurement identity
        # in itemid while the numeric column is generically named valuenum.
        # When no explicit label/context column was selected, use itemid only
        # to establish within-measurement unit baselines; never treat it as a
        # clinical label or infer a conversion across unrelated itemids.
        itemid_context_column = None
        if (
            measurement_context_column is None
            and str(value_column).strip().lower() == "valuenum"
            and "itemid" in original.columns
        ):
            itemid_context_column = "itemid"

        measurement_context = (
            metadata.get("measurement_context")
            or metadata.get("selected_measurement")
            or metadata.get("attribute")
            or value_column
        )
        grouping_column = metadata.get("grouping_column")
        if not isinstance(grouping_column, str) or grouping_column not in original.columns:
            grouping_column = None
        if grouping_column in {value_column, unit_column}:
            grouping_column = None

        # Build per-group unit profiles first. When a grouping column is
        # selected, comparisons are restricted to rows with the same group
        # value (for example, the same medicine). Different units are not
        # assumed to mean equal measurements; this only identifies records
        # requiring safe normalization or human review.
        group_unit_profiles = {}
        if grouping_column and unit_column:
            for idx in original.index:
                group_value = original.at[idx, grouping_column]
                raw_unit_value = original.at[idx, unit_column]
                if cls._is_missing(group_value) or cls._is_missing(raw_unit_value):
                    continue
                normalized = cls._normalize_unit(raw_unit_value)
                if not normalized:
                    continue
                key = str(group_value).strip()
                profile = group_unit_profiles.setdefault(key, {})
                profile[normalized] = profile.get(normalized, 0) + 1

        # Per-itemid unit profiles are especially important for MIMIC
        # datasets: valuenum alone does not identify what is being measured.
        # The modal unit is a detection baseline, not clinical ground truth.
        itemid_unit_profiles = {}
        itemid_canonical_units = {}
        itemid_incompatible = set()
        if itemid_context_column and unit_column:
            for idx in original.index:
                itemid_value = original.at[idx, itemid_context_column]
                raw_unit_value = original.at[idx, unit_column]
                if cls._is_missing(itemid_value) or cls._is_missing(raw_unit_value):
                    continue
                normalized = cls._normalize_unit(raw_unit_value)
                if not normalized:
                    continue
                key = str(itemid_value).strip()
                profile = itemid_unit_profiles.setdefault(key, {})
                profile[normalized] = profile.get(normalized, 0) + 1

            for itemid_value, counts in itemid_unit_profiles.items():
                if counts:
                    itemid_canonical_units[itemid_value] = max(
                        counts.items(), key=lambda item: (item[1], item[0])
                    )[0]
                    families = {
                        cls._medical_unit_family(unit, None)
                        for unit in counts
                    }
                    families.discard(None)
                    if len(families) > 1:
                        itemid_incompatible.add(itemid_value)

        group_canonical_units = {}
        group_incompatible_units = set()
        if grouping_column and unit_column:
            for group_value, counts in group_unit_profiles.items():
                if not counts:
                    continue
                # Most frequent observed unit is a comparison baseline only;
                # actual conversions remain subject to the repair validator.
                group_canonical_units[group_value] = max(
                    counts.items(), key=lambda item: (item[1], item[0])
                )[0]
                units = list(counts)
                families = {
                    cls._medical_unit_family(unit, group_value)
                    for unit in units
                }
                families.discard(None)
                if len(families) > 1:
                    group_incompatible_units.add(group_value)

        detected_rows = []
        unchanged_rows = []
        failed_rows = []
        repair_details = []
        rows_by_family: Dict[str, Dict[str, Any]] = {}
        non_null_value_rows = []
        non_null_unit_rows = []
        complete_pair_rows = []
        missing_value_rows = []
        missing_unit_rows = []
        expression_rows = []

        for row_index in original.index:
            raw_value = original.at[row_index, value_column]
            value_present = not cls._is_missing(raw_value)
            if value_present:
                non_null_value_rows.append(row_index)

            raw_unit = (
                original.at[row_index, unit_column]
                if unit_column else None
            )
            unit_present = bool(
                unit_column and not cls._is_missing(raw_unit)
            )
            if unit_present:
                non_null_unit_rows.append(row_index)

            if unit_column and value_present and unit_present:
                complete_pair_rows.append(row_index)
            elif unit_column and value_present and not unit_present:
                missing_unit_rows.append(row_index)
            elif unit_column and not value_present and unit_present:
                missing_value_rows.append(row_index)

            numeric_value, embedded_unit = cls._extract_numeric_and_embedded_unit(
                raw_value
            )
            if cls._parse_numeric_expression(raw_value) is not None:
                expression_rows.append(row_index)

            source_unit = cls._normalize_unit(raw_unit) if unit_present else None
            if not source_unit:
                source_unit = embedded_unit

            if not value_present:
                repair_details.append({
                    "row_index": row_index,
                    "status": "skipped_missing_value",
                    "original_value": cls._safe_value(raw_value),
                    "source_unit": source_unit,
                    "reason": "No value is available for unit inconsistency detection.",
                })
                continue

            if numeric_value is None:
                failed_rows.append(row_index)
                repair_details.append({
                    "row_index": row_index,
                    "status": "detection_failed",
                    "original_value": cls._safe_value(raw_value),
                    "source_unit": source_unit,
                    "reason": "The value could not be parsed as a numeric value or supported arithmetic expression.",
                })
                continue

            if not source_unit:
                failed_rows.append(row_index)
                repair_details.append({
                    "row_index": row_index,
                    "status": "detection_incomplete",
                    "original_value": cls._safe_value(raw_value),
                    "source_unit": None,
                    "reason": "No unit was available in the selected unit column or embedded value.",
                })
                continue

            # Measurement identity must come from an explicit measurement
            # context/label or the selected measurement metadata. A grouping
            # identifier (for example patient_id or medication group) is only
            # used to compare related records and must never be interpreted as
            # the analyte name when selecting a canonical unit.
            row_context = measurement_context
            if measurement_context_column:
                context_value = original.at[row_index, measurement_context_column]
                if not cls._is_missing(context_value):
                    row_context = str(context_value)

            family = cls._medical_unit_family(source_unit, row_context)
            canonical_hint = cls._medical_canonical_unit(source_unit, row_context)

            itemid_key = None
            itemid_baseline = None
            itemid_has_multiple_units = False
            itemid_has_incompatible_units = False
            if itemid_context_column:
                raw_itemid = original.at[row_index, itemid_context_column]
                if not cls._is_missing(raw_itemid):
                    itemid_key = str(raw_itemid).strip()
                    itemid_baseline = itemid_canonical_units.get(itemid_key)
                    itemid_has_multiple_units = len(
                        itemid_unit_profiles.get(itemid_key, {})
                    ) > 1
                    itemid_has_incompatible_units = itemid_key in itemid_incompatible

                    # Use the dominant observed unit for this itemid only when
                    # its unit family is compatible with the row's family.
                    # This catches minority-unit rows without converting
                    # different measurement types into one another.
                    if itemid_baseline:
                        baseline_family = cls._medical_unit_family(itemid_baseline, None)
                        source_family = cls._medical_unit_family(source_unit, None)
                        if baseline_family and source_family and baseline_family == source_family:
                            canonical_hint = itemid_baseline

            if family is None:
                family = f"unrecognized::{source_unit}"

            group = rows_by_family.setdefault(
                family,
                {
                    "unit_family": family,
                    "observed_units": {},
                    "row_indices": [],
                    "canonical_unit_hint": canonical_hint,
                },
            )
            group["row_indices"].append(row_index)
            group["observed_units"][source_unit] = (
                group["observed_units"].get(source_unit, 0) + 1
            )

            # The grouping identifier supplies measurement context; it must
            # not choose the canonical unit by majority vote. A tie (common in
            # small test datasets) can otherwise make the baseline arbitrary
            # and cause valid canonical units to be flagged. Use the medical
            # unit registry's context-aware canonical hint for every row.
            group_key = None
            if grouping_column:
                group_value = original.at[row_index, grouping_column]
                if not cls._is_missing(group_value):
                    group_key = str(group_value).strip()

            group_baseline = group_canonical_units.get(group_key) if group_key is not None else None
            group_units = group_unit_profiles.get(group_key, {}) if group_key is not None else {}
            group_has_multiple_units = len(group_units) > 1
            incompatible_group = group_key in group_incompatible_units if group_key is not None else False

            # If itemid provides a same-family majority baseline, use it to
            # flag only rows whose units disagree with that measurement's
            # observed baseline. If multiple incompatible families occur for
            # one itemid, require review rather than automatically converting.
            if itemid_context_column and itemid_baseline:
                if itemid_has_incompatible_units:
                    # Mixed physical families under one itemid are suspicious,
                    # but must be reviewed rather than auto-converted.
                    is_flagged = True
                elif itemid_has_multiple_units:
                    baseline_family = cls._medical_unit_family(itemid_baseline, None)
                    source_family = cls._medical_unit_family(source_unit, None)
                    is_flagged = (
                        source_unit != itemid_baseline
                        and baseline_family is not None
                        and baseline_family == source_family
                    )
                else:
                    # One observed unit for an itemid is not evidence of an
                    # inconsistency; it may be that item's legitimate unit.
                    is_flagged = (
                        embedded_unit is not None
                        or cls._parse_numeric_expression(raw_value) is not None
                    )
            else:
                is_flagged = (
                    canonical_hint is None
                    or source_unit != canonical_hint
                    or family.startswith("unrecognized::")
                    or embedded_unit is not None
                    or cls._parse_numeric_expression(raw_value) is not None
                )

            if family.startswith("unrecognized::"):
                reason_text = (
                    "The unit is not recognized by the deterministic unit registry; "
                    "automatic conversion requires review."
                )
            elif canonical_hint is None:
                reason_text = (
                    "No canonical unit is known for this unit and measurement context; "
                    "review is required."
                )
            elif source_unit != canonical_hint:
                reason_text = (
                    f"This record uses {source_unit}; the context-aware canonical unit "
                    f"is {canonical_hint}. Convert only when the measurement context "
                    "confirms that the units represent the same quantity."
                )
            elif embedded_unit is not None or cls._parse_numeric_expression(raw_value) is not None:
                reason_text = "The value contains an embedded unit or arithmetic expression and needs parsing review."
            else:
                reason_text = "The observed unit matches the context-aware canonical-unit hint."

            detail = {
                "row_index": row_index,
                "status": "detected" if is_flagged else "unchanged",
                "detection_status": "unit_inconsistency_suspected" if is_flagged else "canonical_unit_observed",
                "original_value": cls._safe_value(raw_value),
                "replacement_value": None,
                "source_unit": source_unit,
                "original_unit": source_unit,
                "canonical_unit_hint": canonical_hint,
                "unit_family": family,
                "repair_strategy": "LLM-Based Unit Repair",
                "conversion_required": bool(is_flagged),
                "reason": reason_text,
                "grouping_value": cls._safe_value(
                    original.at[row_index, grouping_column]
                ) if grouping_column else None,
                "group_canonical_unit_baseline": (
                    group_canonical_units.get(group_key)
                    if grouping_column and group_key is not None else None
                ),
                "requires_human_review": bool(
                    incompatible_group or family.startswith("unrecognized::") or canonical_hint is None
                ),
                "evidence": [
                    f"Observed value: {cls._safe_value(raw_value)}",
                    f"Observed unit: {source_unit}",
                    f"Detected unit family: {family}",
                ],
                "supporting_rows": [row_index],
            }
            repair_details.append(detail)

            if is_flagged:
                detected_rows.append(row_index)
            else:
                unchanged_rows.append(row_index)

        unit_groups = []
        for family, group in rows_by_family.items():
            observed_units = [
                {"unit": unit, "count": count}
                for unit, count in group["observed_units"].items()
            ]
            unit_groups.append({
                "unit_family": family,
                "canonical_unit_hint": group["canonical_unit_hint"],
                "observed_units": observed_units,
                "row_indices": group["row_indices"],
                "detected_records": sum(
                    1 for detail in repair_details
                    if detail.get("unit_family") == family
                    and detail.get("status") == "detected"
                ),
                "note": "Detection summary only; no values or units were modified.",
            })

        comparison_groups = []
        if grouping_column:
            for group_value, frame in original.groupby(
                grouping_column, dropna=True, sort=False
            ):
                indices = list(frame.index)
                observed_units = []
                observed_families = []
                unit_counts = {}
                for idx in indices:
                    raw_unit = original.at[idx, unit_column] if unit_column else None
                    normalized_unit = cls._normalize_unit(raw_unit)
                    if not normalized_unit:
                        continue
                    unit_counts[normalized_unit] = unit_counts.get(normalized_unit, 0) + 1
                    if normalized_unit not in observed_units:
                        observed_units.append(normalized_unit)
                    family = cls._medical_unit_family(normalized_unit, group_value)
                    family = family or f"unrecognized::{normalized_unit}"
                    if family not in observed_families:
                        observed_families.append(family)
                comparison_groups.append({
                    "grouping_value": cls._safe_value(group_value),
                    "row_indices": indices,
                    "observed_units": observed_units,
                    "unit_counts": unit_counts,
                    "unit_families": observed_families,
                    "has_multiple_unit_families": len(observed_families) > 1,
                    "needs_review": len(observed_families) > 1 or any(u.startswith("unrecognized::") for u in observed_families),
                    "note": "Records are compared within this group. Different compatible units may be normalized; incompatible families are flagged for review.",
                })

        result_metadata = {
            **metadata,
            "unit_column": unit_column,
            "measurement_context_column": measurement_context_column,
            "itemid_context_column": itemid_context_column,
            "itemid_canonical_units": itemid_canonical_units,
            "itemid_incompatible_values": sorted(itemid_incompatible),
            "measurement_context": measurement_context,
            "grouping_column": grouping_column,
            "grouping_is_context_only": True,
            "grouping_used_for_detection": bool(grouping_column),
            "grouping_is_not_canonical_unit_selector": True,
            "canonical_unit_selection": "context_aware_medical_registry",
            "group_canonical_units": group_canonical_units,
            "incompatible_group_values": sorted(group_incompatible_units),
            "comparison_groups": comparison_groups,
            "repair_strategy": "LLM-Based Unit Repair",
            "unit_normalization": True,
            "detection_only": True,
            "rule_based_detection": True,
            "python_performs_conversion": True,
            "llm_must_not_calculate_conversion": True,
            "llm_role": "Explain the deterministic conversion proposal; do not calculate replacement values",
            "canonical_unit_source": "Context-aware deterministic medical unit registry",
            "global_selected_pair_scan": True,
            "scanned_rows": len(original),
            "non_null_value_count": len(non_null_value_rows),
            "non_null_unit_count": len(non_null_unit_rows),
            "complete_pair_count": len(complete_pair_rows),
            "non_null_value_rows": non_null_value_rows,
            "non_null_unit_rows": non_null_unit_rows,
            "complete_pair_rows": complete_pair_rows,
            "missing_value_rows": missing_value_rows,
            "missing_unit_rows": missing_unit_rows,
            "all_non_null_pairs_scanned": True,
            "expression_normalization_enabled": False,
            "expression_rows": expression_rows,
            "unit_groups": unit_groups,
            "converted_rows": [],
            "unchanged_rows": unchanged_rows,
            "repair_failed_rows": failed_rows,
            "repair_failed_count": len(set(failed_rows)),
            "detected_rows": detected_rows,
            "affected_rows": detected_rows,
            "repaired_rows": [],
            "actual_repaired_count": 0,
            "convertible_rows": len(detected_rows),
            "unit_inconsistent_rows": len(detected_rows),
            "before_values": [
                cls._safe_value(original.at[index, value_column])
                for index in detected_rows
            ],
            "after_values": [],
            "proposed_replacements": [],
            "repair_details": repair_details,
            "unit_normalization_details": repair_details,
            "unit_family_validation": False,
            "validated_repaired_rows": [],
            "rejected_cross_family_rows": [],
            "conversion_validation_passed": None,
            "medical_unit_registry": True,
            "analyte_specific_conversion_requires_context": True,
        }

        # Critical contract: detection does not mutate numeric values or units.
        return proposal, len(detected_rows), result_metadata

    @classmethod
    def apply_deterministic_normalization(
        cls,
        dataframe: pd.DataFrame,
        value_column: str,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        """
        Apply deterministic conversions to the selected value/unit pairs.

        This method is intended for the repair stage, after assessment.
        It uses only registered conversion rules. The LLM must not provide
        source units, canonical units, or replacement values; explicit user
        column selections and the deterministic unit registry take priority.

        Returns:
            proposal_dataframe,
            repaired_count,
            metadata
        """
        metadata = dict(metadata or {})
        proposal = dataframe.copy(deep=True)

        if value_column not in proposal.columns:
            raise ValueError(
                f"Target measurement column '{value_column}' was not found."
            )

        unit_column = cls._resolve_unit_column(
            proposal,
            value_column,
            metadata.get("unit_column"),
        )

        attribute_column = cls._resolve_attribute_column(
            proposal,
            value_column,
            unit_column,
            metadata.get("attribute_column"),
        )
        itemid_labels = cls._load_mimic_itemid_labels(dataframe, metadata)

        # Never use the measurement column as the unit column.
        if unit_column == value_column:
            unit_column = None

        if unit_column:
            # Keep the original cells intact until each row has been parsed and
            # its conversion has been validated.  Coercing the entire column
            # with errors="coerce" would silently turn unparseable-but-valid
            # source representations into NaN, including rows that are not
            # being repaired.  Object dtype also permits safe assignment when
            # the uploaded column uses pandas StringDtype.
            proposal[value_column] = proposal[value_column].astype("object")

        error_rows = metadata.get("error_rows", [])
        if not error_rows:
            error_rows = metadata.get("affected_rows", [])

        if error_rows:
            affected_rows = [
                row for row in error_rows
                if row in proposal.index
            ]
        else:
            affected_rows = list(proposal.index)

        repair_details = []
        repaired_rows = []
        unchanged_rows = []
        repair_failed_rows = []
        before_values = []
        after_values = []

        scanned_rows = len(affected_rows)

        for row_index in affected_rows:
            original_raw = dataframe.at[row_index, value_column]
            original_value = cls._safe_value(original_raw)

            numeric_value, embedded_unit = (
                cls._extract_numeric_and_embedded_unit(
                    original_raw
                )
            )

            source_unit = None

            if unit_column:
                source_unit = cls._normalize_unit(
                    dataframe.at[row_index, unit_column]
                )

            if not source_unit:
                source_unit = embedded_unit

            # LLM reasoning is intentionally ignored for conversion inputs.
            # Conversion source units must come from the selected unit column
            # (or a unit embedded in the value when no unit column exists).
            row_reasoning = metadata.get("unit_reasoning", {})
            row_info = (
                row_reasoning.get(row_index, {})
                if isinstance(row_reasoning, dict)
                else {}
            )
            if not isinstance(row_info, dict):
                row_info = {}

            attribute_value = None
            if attribute_column:
                attribute_value = dataframe.at[
                    row_index,
                    attribute_column,
                ]

            # Resolve the measurement context from the selected context
            # column first, then from explicitly supplied assessment metadata.
            row_context = None
            if attribute_value is not None and not cls._is_missing(attribute_value):
                row_context = str(attribute_value)
            if not row_context:
                row_context = (
                    metadata.get("measurement_context")
                    or metadata.get("selected_measurement")
                    or metadata.get("attribute")
                )

            # If the table has MIMIC-IV itemid but no selected test-name column,
            # resolve the test label from d_labitems.csv. This prevents a generic
            # valuenum column from forcing unrelated tests into one unit.
            mimic_label = None
            if not row_context and str(value_column).strip().lower() == "valuenum":
                mimic_label = cls._mimic_label_for_row(
                    dataframe, row_index, itemid_labels
                )
                if mimic_label:
                    row_context = mimic_label
            label_canonical = cls._mimic_canonical_unit_for_label(
                mimic_label or row_context
            )

            # Deterministic canonical-unit selection only. Ignore any
            # canonical unit suggested by an LLM.
            canonical_unit = label_canonical or cls._canonical_unit_for_attribute(
                row_context,
                value_column,
            )
            # A source value already expressed in picograms must not be
            # normalized to grams by a generic mass-family fallback. Preserve
            # pg unless a future, explicitly validated analyte-specific rule
            # is introduced; for this workflow, pg remains the canonical unit.
            if cls._normalize_unit(source_unit) == "pg":
                canonical_unit = "pg"

            if not canonical_unit and source_unit:
                # A generic MIMIC valuenum has no analyte identity without a
                # d_labitems label. Do not guess a canonical unit from the
                # physical family (e.g. pg -> g) when itemid is present.
                mimic_context_unresolved = (
                    str(value_column).strip().lower() == "valuenum"
                    and "itemid" in dataframe.columns
                    and not mimic_label
                    and not metadata.get("measurement_context")
                    and not metadata.get("selected_measurement")
                    and not metadata.get("attribute")
                )
                if not mimic_context_unresolved:
                    canonical_unit = cls._medical_canonical_unit(
                        source_unit,
                        row_context,
                    )

            if numeric_value is None:
                repair_failed_rows.append(row_index)
                repair_details.append({
                    "row_index": row_index,
                    "status": "repair_failed",
                    "original_value": original_value,
                    "reason": (
                        "The measurement value could not be "
                        "interpreted as numeric."
                    ),
                    "source_unit": source_unit,
                    "canonical_unit": canonical_unit,
                })
                continue

            if not source_unit:
                repair_failed_rows.append(row_index)
                repair_details.append({
                    "row_index": row_index,
                    "status": "repair_failed",
                    "original_value": original_value,
                    "reason": "Source unit could not be determined.",
                    "canonical_unit": canonical_unit,
                })
                continue

            if not canonical_unit:
                repair_failed_rows.append(row_index)
                repair_details.append({
                    "row_index": row_index,
                    "status": "repair_failed",
                    "original_value": original_value,
                    "reason": (
                        "Canonical unit could not be determined "
                        "from the measurement attribute."
                    ),
                    "source_unit": source_unit,
                })
                continue

            converted, ok, conversion_reason = cls._conversion(
                numeric_value,
                source_unit,
                canonical_unit,
                measurement_context=row_context,
            )

            if not ok:
                repair_failed_rows.append(row_index)
                repair_details.append({
                    "row_index": row_index,
                    "status": "repair_failed",
                    "original_value": original_value,
                    "reason": conversion_reason,
                    "source_unit": source_unit,
                    "canonical_unit": canonical_unit,
                })
                continue

            # A mathematically defined conversion must still produce a finite
            # numeric result.  Reject overflow/NaN/inf and preserve the source
            # pair rather than committing an invalid measurement.
            try:
                converted_is_finite = pd.notna(converted) and float(converted) not in (float("inf"), float("-inf"))
            except (TypeError, ValueError, OverflowError):
                converted_is_finite = False
            if not converted_is_finite:
                repair_failed_rows.append(row_index)
                repair_details.append({
                    "row_index": row_index,
                    "status": "repair_failed",
                    "original_value": original_value,
                    "reason": "The deterministic conversion produced a non-finite result; the original value and unit were preserved.",
                    "source_unit": source_unit,
                    "canonical_unit": canonical_unit,
                })
                continue

            # Canonical-unit records are not inconsistencies. Leave their
            # value and unit untouched and keep them out of repair/failure
            # counts. Only non-canonical rows should be converted.
            if source_unit == canonical_unit and embedded_unit is None:
                unchanged_rows.append(row_index)
                repair_details.append({
                    "row_index": row_index,
                    "status": "unchanged",
                    "detection_status": "canonical_unit_observed",
                    "original_value": original_value,
                    "replacement_value": original_value,
                    "reason": (
                        f"The record already uses the canonical unit "
                        f"{canonical_unit}; no repair was needed."
                    ),
                    "source_unit": source_unit,
                    "canonical_unit": canonical_unit,
                    "conversion_required": False,
                })
                continue

            final_value = cls._format_value(
                converted,
                canonical_unit,
            )

            if unit_column:
                proposal.at[row_index, value_column] = final_value
                proposal.at[row_index, unit_column] = canonical_unit
                replacement_value = final_value
                normalized_value = final_value
            else:
                # For datasets without a dedicated unit column, retain
                # the original combined representation style.
                if embedded_unit:
                    replacement_value = (
                        f"{final_value:g} {canonical_unit}"
                    )
                    proposal.at[
                        row_index,
                        value_column,
                    ] = replacement_value
                    normalized_value = replacement_value
                else:
                    proposal.at[
                        row_index,
                        value_column,
                    ] = final_value
                    replacement_value = final_value
                    normalized_value = final_value

            reason = (
                row_info.get("reason")
                if isinstance(row_info, dict)
                else None
            )

            evidence = (
                row_info.get("evidence", [])
                if isinstance(row_info, dict)
                else []
            )

            if not isinstance(evidence, list):
                evidence = [str(evidence)]

            detail = {
                "row_index": row_index,
                "status": "proposed",
                "proposal_status": "proposed",
                "original_value": original_value,
                "replacement_value": cls._safe_value(
                    replacement_value
                ),
                "confidence": (
                    row_info.get("confidence", 0.0)
                    if isinstance(row_info, dict)
                    else 0.0
                ),
                "reason": (
                    reason
                    or (
                        f"Normalized {source_unit} to "
                        f"the canonical {canonical_unit}."
                    )
                ),
                "evidence": evidence,
                "repair_strategy": "Unit Normalization",
                "repair_method": "Deterministic Python Conversion",
                "source_unit": source_unit,
                "original_unit": source_unit,
                "canonical_unit": canonical_unit,
                "normalized_value": cls._safe_value(
                    normalized_value
                ),
                "normalized_unit": canonical_unit,
                "conversion": conversion_reason,
                "unit_column": unit_column,
                "supporting_rows": [row_index],
            }

            repair_details.append(detail)
            repaired_rows.append(row_index)
            before_values.append(original_value)
            after_values.append(
                cls._safe_value(replacement_value)
            )

        result_metadata = {
            **metadata,
            "unit_column": unit_column,
            "attribute_column": attribute_column,
            "repair_strategy": "Unit Normalization",
            "unit_normalization": True,
            "llm_unit_reasoning": False,
            "llm_must_not_calculate_conversion": True,
            "python_performs_conversion": True,
            "canonical_unit_source": (
                "MIMIC-IV d_labitems label + deterministic unit registry"
                if itemid_labels else "Deterministic context-aware unit registry"
            ),
            "itemid_label_lookup_used": bool(itemid_labels),
            "itemid_label_map_size": len(itemid_labels),
            "d_labitems_path": metadata.get("d_labitems_path"),
            "preserve_canonical_rows": True,
            "scanned_rows": scanned_rows,
            "unit_inconsistent_rows": len(repaired_rows) + len(repair_failed_rows),
            "convertible_rows": len(repaired_rows),
            "affected_rows": affected_rows,
            "repaired_rows": repaired_rows,
            "unchanged_rows": unchanged_rows,
            "repair_failed_rows": repair_failed_rows,
            "rejected_rows": [],
            "actual_repaired_count": len(repaired_rows),
            "before_values": before_values,
            "after_values": after_values,
            "llm_proposed_values": [],
            "proposed_replacements": after_values,
            "repair_details": repair_details,
            "unit_normalization_details": repair_details,
        }

        return proposal, len(repaired_rows), result_metadata

    def apply_rule(
        self,
        dataframe: pd.DataFrame,
        assessment: AssessmentResult,
    ):
        """
        Backwards-compatible BaseRuleRepair entry point.

        Unit Inconsistency is routed to LLM-Based Repair by the
        current architecture. This method exists only so older code
        importing UnitRepair directly does not break.
        """
        metadata = dict(getattr(assessment, "metadata", {}) or {})

        # Unit Inconsistency has a dedicated global two-column workflow.
        # It must scan every complete (value, unit) pair and use the
        # deterministic unit-family registry for canonicalization.  The
        # legacy attribute-based path below can only infer a canonical unit
        # from an attribute/test name, which is why units such as insp/min
        # could be detected during assessment but not repaired.
        taxonomy = getattr(assessment, "detected_taxonomy", None)
        taxonomy_value = getattr(taxonomy, "value", taxonomy)
        taxonomy_value = str(taxonomy_value or "").strip()

        if taxonomy_value.lower() == "unit inconsistencies":
            # Preserve the explicit assessment settings so the global
            # normalizer knows exactly which unit column the user selected.
            selected_unit_column = metadata.get("unit_column")
            if selected_unit_column:
                metadata["unit_column"] = selected_unit_column

            proposal, count, result_metadata = (
                self.apply_deterministic_normalization(
                    dataframe=dataframe,
                    value_column=assessment.column_name,
                    metadata=metadata,
                )
            )
            return proposal, count, result_metadata

        proposal, count, result_metadata = (
            self.apply_deterministic_normalization(
                dataframe=dataframe,
                value_column=assessment.column_name,
                metadata=metadata,
            )
        )

        return proposal, count, result_metadata
