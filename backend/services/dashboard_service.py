from backend.core.state import app_state


class DashboardService:
    """
    Service responsible for providing high-level information
    about the current repair session.

    The dashboard is informational only. Detailed assessment,
    explainability, audit, and reporting information is handled
    by their respective services.
    """

    @staticmethod
    def get_dashboard():

        # ---------------------------------
        # Dataset Information
        # ---------------------------------

        dataset = app_state.dataset

        rows = 0
        columns = 0
        dataset_name = "No Dataset"

        if dataset is not None:

            dataframe = dataset.current_data

            rows = len(dataframe)

            columns = len(
                dataframe.columns
            )

            dataset_name = getattr(
                dataset,
                "name",
                None,
            ) or "Uploaded Dataset"

        # ---------------------------------
        # Current Assessment Information
        # ---------------------------------

        issues = 0

        assessment = app_state.assessment

        if assessment is not None:

            # Support the current AssessmentResult
            # object as well as dictionary-based
            # assessment responses.

            detected_taxonomies = (
                getattr(
                    assessment,
                    "detected_taxonomies",
                    None,
                )
            )

            if detected_taxonomies is None:
                detected_taxonomies = (
                    assessment.get(
                        "detected_taxonomies",
                        [],
                    )
                    if isinstance(
                        assessment,
                        dict,
                    )
                    else []
                )

            for item in detected_taxonomies:

                if isinstance(
                    item,
                    dict,
                ):
                    issues += int(
                        item.get(
                            "count",
                            0,
                        )
                        or 0
                    )

                else:
                    issues += int(
                        getattr(
                            item,
                            "count",
                            0,
                        )
                        or 0
                    )

        # ---------------------------------
        # Repair Operations
        # ---------------------------------

        repair_operations = getattr(
            app_state,
            "repair_operations",
            [],
        ) or []

        repairs = len(
            repair_operations
        )

        # ---------------------------------
        # Return Dashboard Information
        # ---------------------------------

        return {
            "dataset_name": dataset_name,

            "rows": rows,

            "columns": columns,

            "selected_column": (
                app_state.selected_column
            ),

            "execution_mode": (
                app_state.execution_mode
            ),

            "issues": issues,

            "repairs": repairs,

            "total_operations": repairs,
        }