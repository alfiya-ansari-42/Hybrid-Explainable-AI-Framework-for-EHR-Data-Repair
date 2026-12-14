"""
Shared Placeholder Value Definitions

This module contains the single source of truth for Placeholder Values
used throughout the project.

Used by:
    - Layer 2 Quality Assessment
    - Direct Automated Resolution
    - Rule-Based Placeholder Repair

IMPORTANT:
This module does not contain any repair logic.
It only defines and detects placeholder representations.

The purpose is to keep placeholder detection consistent across
all layers without changing the behavior of unrelated taxonomies
or repair methods.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import pandas as pd


# ============================================================
# HIGH-CONFIDENCE TEXT PLACEHOLDERS
# ============================================================

STRING_PLACEHOLDERS = {
    "",
    "na",
    "n/a",
    "n.a",
    "n.a.",
    "null",
    "none",
    "nil",
    "unknown",
    "unk",
    "unspecified",
    "missing",
    "unavailable",
    "undefined",
    "not available",
    "not applicable",
    "not specified",
    "not known",
    "not reported",
    "not given",
    "not provided",
    "not recorded",
    "not documented",
    "not entered",
    "no information",
    "no data",
    "no value",
    "no record",
    "data not available",
    "data unavailable",
    "information not available",
}


# ============================================================
# SYMBOLIC PLACEHOLDERS
# ============================================================

SYMBOL_PLACEHOLDERS = {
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
    "/",       # Single slash placeholder found in the supplied EHR dataset.
    "//",
    "\\",
    "*",       # Asterisk placeholder found in the supplied EHR dataset.
}


# ============================================================
# NUMERIC SENTINEL PLACEHOLDERS
# ============================================================

# These are treated as numeric sentinel values.
#
# IMPORTANT:
# 0 and 1 are intentionally NOT included because they can be
# legitimate clinical/data values.
#
# 777 and 888 are also not globally included because they may
# be legitimate depending on the domain/column.
#
# 999-series values are included because they are common
# placeholder/sentinel conventions.
#
# This set can be extended later without changing detection
# logic elsewhere.

NUMERIC_SENTINELS = {
    -1,
    -9,
    -99,
    -999,
    -9999,
    -99999,
    -999999,

    999,
    9999,
    99999,
    999999,

    8888,
    88888,

    7777,
    77777,
}


# ============================================================
# ALL STRING PLACEHOLDERS
# ============================================================

ALL_STRING_PLACEHOLDERS = (
    STRING_PLACEHOLDERS
    | SYMBOL_PLACEHOLDERS
)


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_placeholder_text(
    value: Any,
) -> str:
    """
    Normalize a value for textual placeholder comparison.

    Examples:

        "N/A"       -> "n/a"
        " N/A "     -> "n/a"
        "Unknown"   -> "unknown"
        "NOT DATA"  -> "not data"
    """

    return (
        str(value)
        .strip()
        .lower()
    )


# ============================================================
# SINGLE VALUE DETECTION
# ============================================================

def is_placeholder_value(
    value: Any,
    include_missing: bool = True,
) -> bool:
    """
    Determine whether one value represents a placeholder.

    Parameters
    ----------
    value:
        Value to inspect.

    include_missing:
        When True, actual missing values such as NaN, None and
        pd.NA are also treated as placeholder representations.

        This is enabled by default so numerical columns containing
        empty cells loaded by pandas as NaN can participate in the
        Placeholder Values workflow.

    Returns
    -------
    bool
        True when the value is a recognized placeholder.
    """

    # --------------------------------------------------------
    # Actual missing values
    # --------------------------------------------------------

    if include_missing:

        if value is None:
            return True

        try:

            missing = pd.isna(value)

            if isinstance(
                missing,
                bool,
            ) and missing:
                return True

        except Exception:
            pass

    # --------------------------------------------------------
    # Boolean values
    #
    # Prevent True/False from being interpreted through
    # numeric conversion.
    # --------------------------------------------------------

    if isinstance(
        value,
        bool,
    ):
        return False

    # --------------------------------------------------------
    # Numeric sentinel values
    # --------------------------------------------------------

    if isinstance(
        value,
        (int, float),
    ):

        try:

            if float(value) in {
                float(item)
                for item in NUMERIC_SENTINELS
            }:
                return True

        except (
            TypeError,
            ValueError,
        ):
            pass

    # --------------------------------------------------------
    # Textual representation
    # --------------------------------------------------------

    normalized = normalize_placeholder_text(
        value
    )

    if normalized in ALL_STRING_PLACEHOLDERS:
        return True

    # --------------------------------------------------------
    # Numeric strings
    #
    # This catches values such as:
    #
    # "-999"
    # "9999"
    # "-99.0"
    #
    # while still leaving normal values such as 0 and 1 alone.
    # --------------------------------------------------------

    try:

        numeric_value = float(
            normalized
        )

        if numeric_value in {
            float(item)
            for item in NUMERIC_SENTINELS
        }:
            return True

    except (
        TypeError,
        ValueError,
    ):
        pass

    return False


# ============================================================
# SERIES MASK
# ============================================================

def placeholder_mask(
    series: pd.Series,
    include_missing: bool = True,
    exclude_numeric_values: set[int | float] | None = None,
) -> pd.Series:
    """
    Return a boolean mask identifying Placeholder Values
    in a pandas Series.

    Detection includes:

        - high-confidence textual placeholders
        - symbolic placeholders
        - numeric sentinel placeholders
        - actual missing values when include_missing=True

    exclude_numeric_values:
        Optional numeric values to exempt for this Series only. This is
        useful when a value such as 9999 is meaningful in one measurement
        column but remains a configured sentinel elsewhere.
    """

    # Start with a False mask preserving the original index.
    mask = pd.Series(
        False,
        index=series.index,
        dtype=bool,
    )

    # --------------------------------------------------------
    # Actual missing values
    # --------------------------------------------------------

    if include_missing:

        try:
            mask |= series.isna()
        except Exception:
            pass

    # --------------------------------------------------------
    # Normalize textual representations
    # --------------------------------------------------------

    text = (
        series
        .astype("string")
        .str.strip()
        .str.lower()
    )

    mask |= text.isin(
        ALL_STRING_PLACEHOLDERS
    )

    # --------------------------------------------------------
    # Numeric sentinel detection
    #
    # pd.to_numeric allows numeric strings such as "-999"
    # to be recognized as numeric sentinels.
    # --------------------------------------------------------

    numeric = pd.to_numeric(
        series,
        errors="coerce",
    )

    numeric_sentinel_mask = numeric.isin(
        list(NUMERIC_SENTINELS)
    )

    # Optional, column-specific exceptions. This keeps the shared global
    # sentinel policy intact for other layers and columns.
    if exclude_numeric_values:
        excluded = {
            float(value)
            for value in exclude_numeric_values
        }
        numeric_sentinel_mask &= ~numeric.isin(list(excluded))

    mask |= numeric_sentinel_mask

    return mask.fillna(False)


# ============================================================
# DETECTED PLACEHOLDER VALUES
# ============================================================

def get_detected_placeholder_values(
    series: pd.Series,
    mask: pd.Series | None = None,
) -> List[str]:
    """
    Return unique placeholder representations actually found
    in the supplied series.
    """

    if mask is None:
        mask = placeholder_mask(
            series
        )

    values: List[str] = []

    for value in series.loc[
        mask
    ].tolist():

        # Keep actual missing values readable.
        if value is None:
            value_key = "NaN"

        else:

            try:

                if pd.isna(value):
                    value_key = "NaN"
                else:
                    value_key = str(
                        value
                    ).strip()

            except Exception:

                value_key = str(
                    value
                ).strip()

        if value_key not in values:
            values.append(
                value_key
            )

    return values


# ============================================================
# NUMERIC SENTINEL CHECK
# ============================================================

def is_numeric_sentinel(
    value: Any,
) -> bool:
    """
    Return True when a value is one of the explicitly defined
    numeric sentinel placeholders.

    Unlike is_placeholder_value(), this function does NOT treat
    NaN or textual placeholders as numeric sentinels.
    """

    if value is None:
        return False

    if isinstance(
        value,
        bool,
    ):
        return False

    try:

        if pd.isna(value):
            return False

    except Exception:
        pass

    try:

        numeric_value = float(
            value
        )

    except (
        TypeError,
        ValueError,
    ):

        return False

    return numeric_value in {
        float(item)
        for item in NUMERIC_SENTINELS
    }


# ============================================================
# EXPORTS
# ============================================================

__all__ = [
    "STRING_PLACEHOLDERS",
    "SYMBOL_PLACEHOLDERS",
    "NUMERIC_SENTINELS",
    "ALL_STRING_PLACEHOLDERS",
    "normalize_placeholder_text",
    "is_placeholder_value",
    "placeholder_mask",
    "get_detected_placeholder_values",
    "is_numeric_sentinel",
]