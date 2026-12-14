from fastapi import HTTPException
import pandas as pd

from backend.core.state import app_state


class ColumnService:
    """
    Service responsible for retrieving dataset columns and
    managing the currently selected column.

    Column selection is independent for each repair operation.
    The dataset itself remains unchanged until a repair is executed.
    """

    @staticmethod
    def _get_column_type(series: pd.Series) -> str:
        """
        Determine a user-friendly data type for a dataset column.

        Detection order:
        1. Boolean
        2. Datetime
        3. Integer
        4. Float
        5. Categorical
        6. Fallback
        """

        dtype = series.dtype

        # =====================================================
        # Boolean
        # =====================================================

        if pd.api.types.is_bool_dtype(dtype):
            return "Boolean"

        # =====================================================
        # Already Parsed Datetime
        # =====================================================

        if pd.api.types.is_datetime64_any_dtype(dtype):
            return "Datetime"

        # =====================================================
        # Integer
        # =====================================================

        if pd.api.types.is_integer_dtype(dtype):
            return "Integer"

        # =====================================================
        # Floating-Point Numbers
        # =====================================================

        if pd.api.types.is_float_dtype(dtype):

            # A column can be loaded as float because it contains
            # missing values even when all non-null values are
            # whole numbers.
            non_null = series.dropna()

            if not non_null.empty:
                if (non_null % 1 == 0).all():
                    return "Integer"

            return "Float"

        # =====================================================
        # Pandas Categorical
        # =====================================================

        if isinstance(
            dtype,
            pd.CategoricalDtype,
        ):
            return "Categorical"

        # =====================================================
        # Object / String Columns
        #
        # EHR datetime fields are often loaded as strings.
        # Test for datetime before classifying them as
        # categorical.
        # =====================================================

        if (
            pd.api.types.is_object_dtype(dtype)
            or pd.api.types.is_string_dtype(dtype)
        ):

            non_null = series.dropna()

            if not non_null.empty:

                sample = (
                    non_null
                    .astype(str)
                    .str.strip()
                )

                # Explicitly use format="mixed" because EHR
                # datasets can contain datetime values in
                # different string formats.
                #
                # Without an explicit format, pandas may emit:
                # "Could not infer format, so each element will
                # be parsed individually..."
                datetime_values = pd.to_datetime(
                    sample,
                    errors="coerce",
                    format="mixed",
                )

                valid_ratio = (
                    datetime_values
                    .notna()
                    .mean()
                )

                # Consider the column datetime when at least
                # 80% of its non-null values can be interpreted
                # as dates.
                if valid_ratio >= 0.80:
                    return "Datetime"

            return "Categorical"

        # =====================================================
        # Fallback
        # =====================================================

        return "Unknown"

    # =====================================================
    # GET COLUMNS
    # =====================================================

    @staticmethod
    def get_columns():

        if app_state.dataset is None:
            raise HTTPException(
                status_code=400,
                detail="Please upload a dataset first.",
            )

        dataframe = app_state.dataset.current_data

        columns = []

        for column_name in dataframe.columns:

            column_type = (
                ColumnService._get_column_type(
                    dataframe[column_name]
                )
            )

            columns.append(
                {
                    "name": column_name,
                    "type": column_type,
                }
            )

        return {
            "columns": columns,
        }

    # =====================================================
    # DATASET PREVIEW
    # =====================================================

    @staticmethod
    def get_dataset_preview():
        """Return df.head(10) from the active dataset without modifying it."""
        if app_state.dataset is None:
            raise HTTPException(status_code=400, detail="Please upload a dataset first.")

        dataframe = app_state.dataset.current_data
        sample = dataframe.head(10)

        def safe_value(value):
            if value is None:
                return None
            try:
                if bool(pd.isna(value)):
                    return None
            except (TypeError, ValueError):
                pass
            if isinstance(value, pd.Timestamp):
                return value.isoformat()
            if hasattr(value, "item"):
                value = value.item()
            if isinstance(value, (str, int, float, bool)):
                return value
            return str(value)

        return {
            "columns": [str(name) for name in sample.columns],
            "indices": [safe_value(index) for index in sample.index],
            "rows": [
                [safe_value(value) for value in row]
                for row in sample.itertuples(index=False, name=None)
            ],
            "total_rows": len(dataframe),
        }

    # =====================================================
    # SELECT COLUMN
    # =====================================================

    @staticmethod
    def select_column(column_name: str):

        if app_state.dataset is None:
            raise HTTPException(
                status_code=400,
                detail="Please upload a dataset first.",
            )

        if column_name not in app_state.dataset.column_names:
            raise HTTPException(
                status_code=404,
                detail=(
                    f"Column '{column_name}' not found."
                ),
            )

        # ---------------------------------
        # Set Current Column
        # ---------------------------------

        app_state.selected_column = column_name

        # ---------------------------------
        # Clear Previous Operation-Specific
        # State
        #
        # Repair history remains untouched.
        # ---------------------------------

        app_state.selected_taxonomy = None
        app_state.related_columns.clear()
        app_state.unit_column = None
        app_state.combined_value_unit = False
        app_state.assessment = None
        app_state.repair_result = None
        app_state.clear_pending_proposals()
        app_state.execution_mode = None

        return {
            "message": (
                "Column selected successfully."
            ),
            "selected_column": column_name,
        }