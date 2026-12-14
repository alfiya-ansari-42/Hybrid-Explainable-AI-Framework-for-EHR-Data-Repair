"""
Application Entry Point

Hybrid Explainable AI Framework for Automated
Electronic Health Record Data Repair.
"""

from pathlib import Path
from config import DEFAULT_DATASET
from modules.layer1_data_acquisition.uploader import (DatasetUploader,)
from modules.layer1_data_acquisition.validator import (DatasetValidator,)
from modules.layer1_data_acquisition.preprocessor import (DatasetPreprocessor,)
from modules.layer1_data_acquisition.profiler import (DatasetProfiler,)
from modules.layer2_quality_assessment.quality_assessor import (QualityAssessor,)
from modules.layer3_method_selection.llm_assessment import (LLMAssessment,)
from modules.layer4_repair_mode.execution_controller import (ExecutionController,)
from modules.layer5_hybrid_repair.repair_dispatcher import (RepairDispatcher,)
from modules.layer6_explainability.audit_logger import (AuditLogger,)
from modules.layer6_explainability.repair_report import (RepairReport,)


def select_column(columns):
    """
    Allow user to select a column.
    """

    print("\nAvailable Columns")

    for index, column in enumerate(columns):

        print(
            f"{index + 1}. {column}"
        )

    while True:

        choice = input(
            "\nSelect column number: "
        ).strip()

        if choice.isdigit():

            choice = int(choice)

            if 1 <= choice <= len(columns):

                return columns[
                    choice - 1
                ]

        print(
            "Invalid selection."
        )


def main():

    print(
        "\nHybrid Explainable AI Framework"
    )

    print(
        "=" * 50
    )


    # ---------------------------------
    # Layer 1: Data Acquisition
    # ---------------------------------

    dataset = DatasetUploader.load(
        DEFAULT_DATASET
    )


    validation = DatasetValidator.validate(
        dataset
    )


    if validation.has_errors:

        print(
            validation.summary()
        )

        return


    dataset = DatasetPreprocessor.preprocess(
        dataset
    )


    dataset = DatasetProfiler.profile(
        dataset
    )


    # ---------------------------------
    # Layer 2: Quality Assessment
    # ---------------------------------

    dataset = QualityAssessor.assess(
        dataset
    )


    # ---------------------------------
    # Column Selection
    # ---------------------------------

    selected_column = select_column(
        dataset.column_names
    )


    # ---------------------------------
    # Layer 3: LLM Method Selection
    # ---------------------------------

    llm_assessor = LLMAssessment()


    assessment = llm_assessor.assess(
        dataset,
        selected_column,
    )


    print(
        "\nLLM Recommendation"
    )

    print(
        assessment.summary()
    )


    # ---------------------------------
    # Layer 4: Repair Mode
    # ---------------------------------

    execution_mode = (
        ExecutionController.get_execution_mode()
    )


    dataset.execution_mode = (
        execution_mode
    )


    # ---------------------------------
    # Layer 5: Hybrid Repair
    # ---------------------------------

    def repair():

        return RepairDispatcher.repair(
            dataset,
            assessment,
        )


    if execution_mode == (
        ExecutionController.AUTOMATIC
    ):

        from modules.layer4_repair_mode.automatic_execution import (
            AutomaticExecution,
        )

        repair_result = (
            AutomaticExecution.execute(
                repair
            )
        )


    else:

        from modules.layer4_repair_mode.human_in_loop import (
            HumanInLoop,
        )

        repair_result = (
            HumanInLoop.execute(
                repair
            )
        )


    if repair_result is None:

        print(
            "\nRepair cancelled by user."
        )

        return


    dataset.repaired_data = (
        repair_result.repaired_dataframe
    )


    # ---------------------------------
    # Layer 6: Explainability
    # ---------------------------------

    trace = AuditLogger.create_trace(
        column_name=assessment.column_name,
        clinical_entity=assessment.clinical_entity,
        taxonomy=assessment.detected_taxonomy,
        repair_method=assessment.recommended_method,
        execution_mode=execution_mode,
        confidence=assessment.confidence,
        reasoning=assessment.reasoning,
        repair_applied=True,
        repair_successful=repair_result.success,
    )


    audit_logger = AuditLogger()

    audit_logger.log(
        trace
    )


    report_generator = RepairReport()

    report = report_generator.generate(
        repair_result
    )


    print(
        "\nRepair Completed"
    )

    print(
        report
    )


    # ---------------------------------
    # Save Repaired Dataset
    # ---------------------------------

    output_path = Path(
        "outputs/repaired_dataset.csv"
    )


    dataset.repaired_data.to_csv(
        output_path,
        index=False,
    )


    print(
        f"\nSaved: {output_path}"
    )


if __name__ == "__main__":

    main()