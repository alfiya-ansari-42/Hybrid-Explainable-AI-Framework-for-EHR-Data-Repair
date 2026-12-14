"""
Hybrid Explainable AI Framework

Streamlit Web Application

Features:
- EHR Dataset Upload
- Data Quality Assessment
- Multi Column LLM Analysis
- Hybrid Repair
- Human-in-the-Loop Decision
- Explainability Report
- Dataset Download
"""


# ==================================================
# Imports
# ==================================================

import streamlit as st
import pandas as pd
import plotly.express as px

from pathlib import Path



# ==================================================
# Backend Imports
# ==================================================

from modules.common.ehr_dataset import (
    EHRDataset
)


from modules.layer2_quality_assessment.quality_assessor import (
    QualityAssessor
)


from modules.layer3_method_selection.llm_assessment import (
    LLMAssessment
)


from modules.layer5_hybrid_repair.repair_dispatcher import (
    RepairDispatcher
)



# ==================================================
# Page Configuration
# ==================================================

st.set_page_config(
    page_title="Hybrid Explainable AI Framework",
    page_icon="🧬",
    layout="wide"
)
from style import load_css

load_css()


# ==================================================
# Session State
# ==================================================

if "dataset" not in st.session_state:

    st.session_state.dataset = None



if "assessment" not in st.session_state:

    st.session_state.assessment = None



if "assessments" not in st.session_state:

    st.session_state.assessments = []



if "selected_columns" not in st.session_state:

    st.session_state.selected_columns = []



if "repair_result" not in st.session_state:

    st.session_state.repair_result = None



if "audit_log" not in st.session_state:

    st.session_state.audit_log = []





# ==================================================
# Sidebar Navigation
# ==================================================

#st.sidebar.image(
 #   "assets/logo.png",
  #  width=80
#)

st.sidebar.markdown(
    "# Hybrid XAI"
)

st.sidebar.caption(
    "Automated EHR Data Repair Platform"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Dashboard",
        "📊 Data Quality Assessment",
        "🧠 Column Analysis",
        "🤖 LLM Recommendation",
        "⚙ Repair Execution",
        "📑 Explainability & Report",
        "⬇ Download"
    ]
)

# ==================================================
# Dashboard
# ==================================================
#st.sidebar.image("assets/logo.png",width=80)

st.sidebar.markdown("# Hybrid XAI")

st.sidebar.caption(
"EHR Data Repair Platform"
)

st.sidebar.divider()
if page == "🏠 Dashboard":

    st.progress(1/7)
    st.caption("Step 1 of 7 • Dataset Upload")

    # ==================================================
    # Hero Banner
    # ==================================================

    st.markdown(
        """
        <div style="
            padding:35px;
            border-radius:20px;
            background:linear-gradient(90deg,#0F62FE,#4F46E5);
            color:white;
            margin-bottom:20px;
        ">

        <h1 style="margin-bottom:5px;">
        🧬 Hybrid Explainable AI Framework
        </h1>

        <h4 style="margin-top:0;">
        Automated Electronic Health Record Data Repair using
        Rule-Based Validation, Statistical Techniques,
        Large Language Models and Explainable AI
        </h4>

        </div>
        """,
        unsafe_allow_html=True,
    )

    # ==================================================
    # Upload Card
    # ==================================================

    with st.container(border=True):

        st.subheader("📂 Upload Dataset")

        st.caption(
            "Upload an Electronic Health Record (CSV) dataset to begin the repair workflow."
        )

        uploaded_file = st.file_uploader(
            "Choose CSV File",
            type=["csv"]
        )

    # ==================================================
    # Read Dataset
    # ==================================================

    if uploaded_file:

        df = pd.read_csv(
            uploaded_file,
            sep=None,
            engine="python"
        )

        st.session_state.dataset = EHRDataset(
            original_data=df,
            current_data=df.copy()
        )

        st.toast("Dataset uploaded successfully 🎉")
        st.success("Ready for Quality Assessment.")

        # ==================================================
        # Calculate Statistics
        # ==================================================

        missing_values = int(df.isna().sum().sum())

        quality_score = (
            100
            - (
                missing_values
                / df.size
                * 100
            )
        )

        duplicate_rows = int(df.duplicated().sum())

        # ==================================================
        # Dataset Summary
        # ==================================================

        st.markdown("## 📊 Dataset Summary")

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.metric(
                "Rows",
                f"{len(df):,}"
            )

        with c2:
            st.metric(
                "Columns",
                len(df.columns)
            )

        with c3:
            st.metric(
                "Quality Score",
                f"{quality_score:.1f}%"
            )

        st.divider()

        # ==================================================
        # Dataset Health
        # ==================================================

        st.markdown("### 📈 Dataset Health")

        st.progress(float(quality_score) / 100)

        if quality_score >= 95:
            st.success("Excellent data quality detected.")

        elif quality_score >= 85:
            st.info("Good quality dataset with minor issues.")

        else:
            st.warning("Dataset requires cleaning before analysis.")

        st.divider()

        # ==================================================
        # Quick Statistics
        # ==================================================

        left, right = st.columns([2, 1])

        with left:

            st.markdown("### 📋 Dataset Preview")

            st.dataframe(
                df.head(15),
                use_container_width=True,
                hide_index=True
            )

        with right:

            st.markdown("### ℹ️ Quick Statistics")

            st.write(f"**Numeric Columns:** {len(df.select_dtypes(include='number').columns)}")

            st.write(f"**Categorical Columns:** {len(df.select_dtypes(exclude='number').columns)}")

            st.write(f"**Duplicate Rows:** {duplicate_rows}")

            st.write(f"**Memory Usage:** {df.memory_usage(deep=True).sum()/1024:.1f} KB")

            st.write(f"**Total Cells:** {df.size:,}")

        st.divider()

        st.divider()

        # ==================================================
        # Column Overview
        # ==================================================

        st.markdown("### 🧾 Column Overview")

        overview = pd.DataFrame({

            "Column": df.columns,

            "Data Type": df.dtypes.astype(str),

            "Unique Values": [
                df[col].nunique()
                for col in df.columns
            ],

            "Completeness (%)": [
                round(
                    (1 - df[col].isna().sum() / len(df)) * 100,
                    2
                )
                for col in df.columns
            ]

        })

        st.dataframe(
            overview,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        # ==================================================
        # Footer Information
        # ==================================================

        st.info(
            """
            **Next Step ➜** Navigate to **Data Quality Assessment**
            from the sidebar to profile the uploaded dataset and detect
            potential data quality issues.
            """
        )
# ==================================================
# Data Quality Assessment
# ==================================================
elif page == "📊 Data Quality Assessment":

    st.progress(2/7)
    st.caption("Step 2 of 7 • Data Quality Assessment")


    st.title(

        "Data Quality Assessment"

    )



    dataset = st.session_state.dataset



    if dataset is None:


        st.warning(

            "Please upload a dataset first."

        )



    else:
        if st.button( "Run Quality Assessment"):
            dataset = QualityAssessor.assess(dataset)
            st.session_state.dataset = dataset
            st.success("Quality assessment completed.")

            # ----------------------------------
            # Dataset Statistics
            # ----------------------------------
            # ----------------------------------
            # # Dataset Statistics
            # # ----------------------------------

            if hasattr(dataset, "profile") and dataset.profile:
                profile = dataset.profile
                if isinstance(profile, dict):
                    st.json(profile)
                else:
                    st.write(profile)
            else:
                st.info("No quality profile available.")

            st.divider()



            # ==================================================
            # APPROVE REPAIR
            # ==================================================

            if decision == "Approve Repair":



                if st.button(

                    "Confirm Approval"

                ):



                    result = RepairDispatcher.repair(

                        dataset,

                        assessment

                    )



                    st.session_state.repair_result = result



                    replacement_value = None



                    # Extract replacement value

                    if isinstance(result, dict):


                        replacement_value = result.get(

                            "replacement_value"

                        )



                        if replacement_value is None:


                            replacement_value = result.get(

                                "metadata",

                                {}

                            ).get(

                                "replacement_value"

                            )



                    else:


                        replacement_value = getattr(

                            result,

                            "replacement_value",

                            None

                        )



                        if replacement_value is None:


                            metadata = getattr(

                                result,

                                "metadata",

                                {}

                            )



                            if isinstance(metadata, dict):


                                replacement_value = metadata.get(

                                    "replacement_value"

                                )



                    modified_records = 0



                    # Apply approved repair

                    if replacement_value is not None:



                        df = dataset.current_data.copy()



                        missing_rows = df[column].isna()



                        modified_records = int(

                            missing_rows.sum()

                        )



                        df.loc[

                            missing_rows,

                            column

                        ] = replacement_value



                        dataset.current_data = df



                        dataset.repaired_data = df.copy()



                        st.session_state.dataset = dataset



                    output_path = Path(

                        "outputs/repaired_dataset.csv"

                    )



                    output_path.parent.mkdir(

                        exist_ok=True

                    )



                    dataset.current_data.to_csv(

                        output_path,

                        index=False

                    )



                    st.session_state.audit_log.append(

                        {

                            "event":

                            "Human approved repair",


                            "column":

                            column,


                            "replacement_value":

                            replacement_value,


                            "records_modified":

                            modified_records,


                            "decision":

                            "approved"

                        }

                    )



                    st.success(

                        "Repair approved successfully."

                    )



                    st.json(

                        result.metadata

                    )



            # ==================================================
            # REJECT REPAIR
            # ==================================================

            elif decision == "Reject Repair":



                reason = st.text_area(

                    "Reason for rejection"

                )



                if st.button(

                    "Submit Rejection"

                ):



                    rejection = {


                        "repair_status":

                        "Rejected",


                        "repair_method":

                        "No Repair",


                        "confidence":

                        0,


                        "reason":

                        reason,


                        "metadata":

                        {

                            "column":

                            column

                        }

                    }



                    st.session_state.repair_result = rejection



                    st.session_state.audit_log.append(

                        {

                            "event":

                            "Human rejected repair",


                            "column":

                            column,


                            "reason":

                            reason

                        }

                    )



                    st.warning(

                        "Repair rejected."

                    )



            # ==================================================
            # MODIFY REPAIR
            # ==================================================

            else:



                st.subheader(

                    "Modify Repair Value"

                )



                modified_value = st.text_input(

                    "Enter replacement value"

                )



                if st.button(

                    "Apply Modified Repair"

                ):



                    if modified_value.strip() == "":


                        st.warning(

                            "Please enter a value."

                        )



                    else:



                        df = dataset.current_data.copy()



                        affected_rows = int(

                            df[column]

                            .isna()

                            .sum()

                        )



                        df.loc[

                            df[column].isna(),

                            column

                        ] = modified_value



                        dataset.current_data = df



                        dataset.repaired_data = df.copy()



                        st.session_state.dataset = dataset



                        output_path = Path(

                            "outputs/repaired_dataset.csv"

                        )



                        output_path.parent.mkdir(

                            exist_ok=True

                        )



                        df.to_csv(

                            output_path,

                            index=False

                        )



                        human_result = {


                            "repair_status":

                            "Successful",


                            "repair_method":

                            "Human Modified Repair",


                            "confidence":

                            1.0,


                            "records_modified":

                            affected_rows,


                            "reasoning":

                            "Human reviewer provided replacement value.",


                            "metadata":

                            {

                                "column":

                                column,


                                "replacement_value":

                                modified_value,


                                "source":

                                "Human-in-the-Loop"

                            }

                        }



                        st.session_state.repair_result = human_result



                        st.session_state.audit_log.append(

                            {

                                "event":

                                "Human modified repair",


                                "column":

                                column,


                                "new_value":

                                modified_value,


                                "records_modified":

                                affected_rows

                            }

                        )



                        st.success(

                            "Human modified repair applied."

                        )



                        st.json(

                            human_result

                        )


# ==================================================
# Explainability & Report
# ==================================================

elif page == "Explainability & Report":
    st.progress(6/7)
    st.caption("Step 6 of 7 • Explainability")


    st.title(

        "Explainability & Repair Report"

    )



    result = st.session_state.get(

        "repair_result"

    )



    assessment = st.session_state.get(

        "assessment"

    )



    dataset = st.session_state.get(

        "dataset"

    )



    if result is None:



        st.info(

            "No repair has been executed yet."

        )



    else:



        st.success(

            "Repair explanation available."

        )



        st.divider()



        st.subheader(

            "Repair Summary"

        )



        if isinstance(result, dict):


            repair_status = result.get(

                "repair_status",

                "Unknown"

            )


            repair_method = result.get(

                "repair_method",

                "Unknown"

            )


            confidence = result.get(

                "confidence",

                0

            )


            records_modified = result.get(

                "records_modified",

                0

            )



        else:


            repair_status = getattr(

                result,

                "repair_status",

                getattr(

                    result,

                    "status",

                    "Successful"

                )

            )


            repair_method = getattr(

                result,

                "repair_method",

                getattr(

                    result,

                    "method",

                    "Unknown"

                )

            )


            confidence = getattr(

                result,

                "confidence",

                0

            )


            records_modified = getattr(

                result,

                "records_modified",

                0

            )



        c1, c2, c3, c4 = st.columns(4)



        c1.metric(

            "Status",

            str(

                repair_status.value

            )

            if hasattr(

                repair_status,

                "value"

            )

            else str(

                repair_status

            )

        )



        c2.metric(

            "Repair Method",

            str(

                repair_method.value

            )

            if hasattr(

                repair_method,

                "value"

            )

            else str(

                repair_method

            )

        )



        c3.metric(

            "Confidence",

            f"{confidence*100:.1f}%"

        )



        c4.metric(

            "Records Modified",

            records_modified

        )



        st.divider()



        # ==================================================
        # LLM Decision Explanation
        # ==================================================

        st.subheader(

            "LLM Decision Explanation"

        )



        if assessment:



            explanation = {


                "Column":

                assessment.column_name,


                "Clinical Entity":

                str(

                    assessment.clinical_entity

                ),


                "Detected Issue":

                str(

                    assessment.detected_taxonomy

                ),


                "Recommended Method":

                str(

                    assessment.recommended_method

                ),


                "Confidence":

                f"{assessment.confidence*100:.1f}%",


                "Reasoning":

                assessment.reasoning

            }



            st.json(

                explanation

            )



        else:



            st.info(

                "No LLM assessment available."

            )



        st.divider()



        # ==================================================
        # Repair Metadata
        # ==================================================

        st.subheader(

            "Repair Metadata"

        )



        if isinstance(result, dict):


            metadata = result.get(

                "metadata",

                {}

            )



        else:


            metadata = getattr(

                result,

                "metadata",

                {}

            )



        st.json(

            metadata

        )



        st.divider()



        # ==================================================
        # Audit Timeline
        # ==================================================

        st.subheader(

            "Audit Timeline"

        )



        audit_log = st.session_state.get(

            "audit_log",

            []

        )



        if audit_log:
            icons = {

    "Dataset uploaded": "📂",

    "Automated repair executed": "🤖",

    "Human approved repair": "✅",

    "Human rejected repair": "❌",

    "Human modified repair": "✏️"

}
            for event in audit_log:

                icon = icons.get(event["event"], "📌")

                with st.container(border=True):

                    st.markdown(
                        f"### {icon} {event['event']}"
                    )

                    st.write(event)



        else:



            st.info(

                "No audit events available."

            )



        st.divider()



        # ==================================================
        # Current Dataset State
        # ==================================================

        st.subheader(

            "Current Dataset State"

        )



        if dataset is not None:



            st.dataframe(

                dataset.current_data.head(10),

                use_container_width=True

            )

# ==================================================
# Download
# ==================================================

elif page == "Download":
    st.progress(7/7)
    st.caption("Step 7 of 7 • Download")


    st.title(

        "Download Results"

    )



    dataset = st.session_state.get(

        "dataset"

    )



    result = st.session_state.get(

        "repair_result"

    )



    if dataset is None:



        st.warning(

            "No dataset available."

        )



    else:



        st.subheader(

            "Download Repaired Dataset"

        )



        final_df = dataset.current_data



        st.dataframe(

            final_df.head(10),

            use_container_width=True

        )



        csv_data = final_df.to_csv(

            index=False

        ).encode(

            "utf-8"

        )



        st.download_button(

            label=

            "Download Repaired Dataset CSV",


            data=

            csv_data,


            file_name=

            "repaired_dataset.csv",


            mime=

            "text/csv"

        )



        st.divider()



        # ==================================================
        # Audit Log Download
        # ==================================================

        st.subheader(

            "Download Audit Log"

        )



        audit_log = st.session_state.get(

            "audit_log",

            []

        )



        if audit_log:



            import json



            audit_json = json.dumps(

                audit_log,

                indent=4,

                default=str

            )



            st.download_button(

                label=

                "Download Audit Log JSON",


                data=

                audit_json,


                file_name=

                "audit_log.json",


                mime=

                "application/json"

            )



        else:



            st.info(

                "No audit log available."

            )



        st.divider()



        # ==================================================
        # Repair Report Download
        # ==================================================

        st.subheader(

            "Download Repair Report"

        )



        if result:



            if isinstance(result, dict):


                report = result



            else:



                report = {


                    "repair_status":

                    getattr(

                        result,

                        "repair_status",

                        getattr(

                            result,

                            "status",

                            "Successful"

                        )

                    ),



                    "repair_method":

                    getattr(

                        result,

                        "repair_method",

                        getattr(

                            result,

                            "method",

                            "Unknown"

                        )

                    ),



                    "confidence":

                    getattr(

                        result,

                        "confidence",

                        0

                    ),



                    "records_modified":

                    getattr(

                        result,

                        "records_modified",

                        0

                    ),



                    "reasoning":

                    getattr(

                        result,

                        "reasoning",

                        ""

                    ),



                    "metadata":

                    getattr(

                        result,

                        "metadata",

                        {}

                    )

                }



            report_json = json.dumps(

                report,

                indent=4,

                default=str

            )



            st.download_button(

                label=

                "Download Repair Report JSON",


                data=

                report_json,


                file_name=

                "repair_report.json",


                mime=

                "application/json"

            )



        else:



            st.info(

                "Execute a repair before generating a report."

            )