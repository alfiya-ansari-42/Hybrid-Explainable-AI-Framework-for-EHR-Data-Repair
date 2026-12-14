<div align="center">

# Hybrid Explainable AI Framework for Automated EHR Data Repair

**A category-driven framework for detecting, assessing and repairing Electronic Health Record data-quality issues using deterministic rules, statistical methods and Large Language Models—with human oversight and end-to-end traceability.**

**Author: [Alfiya Ansari](https://github.com/alfiya-ansari-42)**  
M.Sc. Web and Data Science · University of Koblenz · 2026  
**Supervisors:** Dr. Maik Kschischo and Dr. Ralf Lämmel

![Python](https://img.shields.io/badge/Python-FastAPI-009688?logo=fastapi&logoColor=white)
![pandas](https://img.shields.io/badge/Data-pandas-150458?logo=pandas&logoColor=white)
![OpenAI](https://img.shields.io/badge/LLM-OpenAI-412991?logo=openai&logoColor=white)
![React](https://img.shields.io/badge/Frontend-React%20%2B%20TypeScript-61DAFB?logo=react&logoColor=black)
![Tailwind](https://img.shields.io/badge/UI-Tailwind%20CSS-06B6D4?logo=tailwindcss&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

*Master's thesis project · Institute for Software Technology · University of Koblenz*

</div>

---

## Project overview

Electronic Health Records (EHRs) contain clinical, demographic, administrative, numerical, textual and temporal information. Their quality directly affects healthcare analytics, research and machine-learning applications. However, EHR datasets can contain duplicated records, placeholders, statistical anomalies, implausible values, inconsistent dates, mixed measurement units and missing clinical information.

These issues require different solutions. A duplicate can be removed deterministically, an outlier may need statistical treatment, a unit mismatch requires a correct conversion, and a missing medication name may require understanding the surrounding clinical context.

The **Hybrid Explainable AI Framework for Automated EHR Data Repair** addresses these challenges through a category-driven workflow. It identifies the type of data-quality issue, selects an appropriate repair mechanism, allows different levels of user involvement, and records the evidence and changes made during the process.

### Key capabilities

- **Seven data-quality categories:** Detect and handle different types of EHR data-quality issues.
- **Hybrid repair mechanisms:** Combine deterministic rules, statistical methods and LLM-based contextual reasoning.
- **AI-assisted dataset diagnosis:** Analyse dataset characteristics and suggest potential issue categories for individual columns.
- **Two execution modes:** Support Human-in-the-Loop review and Fully Automated execution, with additional safeguards where needed.
- **Explainability:** Present the reason and supporting evidence behind repair proposals.
- **Auditability:** Maintain a record of repair operations and before-and-after values.
- **Reports and downloads:** Provide repaired datasets and audit information.

This README introduces the framework, explains the seven categories, walks through a complete medication-repair example, and presents the evaluation results from the thesis.

## Contents

- [The framework at a glance](#the-framework-at-a-glance)
- [Seven data-quality categories](#seven-data-quality-categories)
- [System architecture](#system-architecture)
- [Execution modes](#execution-modes)
- [Research questions](#research-questions)
- [Semantic and contextual repair](#semantic-and-contextual-repair)
- [Application walkthrough](#application-walkthrough)
- [Evaluation results](#evaluation-results)
- [Downstream mortality-prediction experiment](#downstream-mortality-prediction-experiment)
- [Technology stack](#technology-stack)
- [Project structure and file descriptions](#project-structure-and-file-descriptions)
- [API overview](#api-overview)
- [Run locally](#run-locally)
- [Limitations and future work](#limitations-and-future-work)
- [Citation](#citation)
- [License](#license)

---

## The framework at a glance

### Seven data-quality categories

The framework handles seven categories of EHR data-quality problems. Each category has its own assessment criteria and repair approach.

| # | Category | Example | Repair approach |
|---|---|---|---|
| 1 | **Duplicate Records** | The same laboratory result stored more than once | Deterministic duplicate detection and removal |
| 2 | **Placeholder Values** | `N/A`, `Unknown`, `-1` or `999` used instead of a meaningful value | Rule-based identification and replacement |
| 3 | **Statistical Anomalies** | A value far outside the column's expected distribution | Statistical detection and median-based treatment |
| 4 | **Implausible Values** | A heart rate of 1,500 bpm | Context-aware LLM-assisted assessment and repair |
| 5 | **Temporal Inconsistencies** | Discharge recorded before admission | Context-aware temporal assessment and repair |
| 6 | **Unit Inconsistencies** | Temperatures represented in both °C and °F | Unit-aware conversion with supporting explanation |
| 7 | **Semantic & Contextual Inconsistencies** | A medication name missing from a prescription record | LLM-based reasoning using clinical and record context |

The framework does not force all issues through one generic cleaning method. It selects a repair approach based on the identified category.

### System architecture

The application consists of a **React and TypeScript frontend** connected to a **FastAPI backend**. The processing framework is organised into six layers.

```mermaid
flowchart LR
    L1["Layer 1<br/>Data Acquisition<br/>Upload · Validate · Profile"]
    L2["Layer 2<br/>Quality Assessment<br/>Detect and classify issues"]
    L3["Layer 3<br/>Method Selection<br/>Diagnose and prepare context"]
    L4["Layer 4<br/>Execution Mode<br/>HITL or Fully Automated"]
    L5["Layer 5<br/>Hybrid Repair<br/>Rules · Statistics · LLM"]
    L6["Layer 6<br/>Explainability and Audit<br/>Evidence · History · Reports"]

    L1 --> L2 --> L3 --> L4 --> L5 --> L6
```

The application presents these capabilities through a nine-step user workflow:

**Upload → Column Selection → Assessment → Execution → Repair → Explainability → Audit → Reports → Download**

An AI-assisted dataset diagnosis step also helps users understand which categories may be relevant to their columns. Users can review those suggestions or make their own selections.

### Execution modes

The framework separates the repair mechanism from the way a repair is applied.

| Mode | Applies to | Description |
|---|---|---|
| **Human-in-the-Loop (HITL)** | Categories 3–7 | Proposed changes are presented for user review. The user can accept or modify a proposal before it is applied. |
| **Fully Automated** | Categories 3–7, subject to category-specific safeguards | Eligible repairs are applied without individual row-by-row approval. |
| **Direct Resolution Service (DRS)** | Duplicate Records and Placeholder Values | A separate deterministic pathway for supported duplicate and placeholder operations. |

**Important safeguard:** Semantic and contextual medication repair requires a final user decision even when Fully Automated mode is selected. This prevents uncertain medication suggestions from being silently written into the dataset. Rejecting a suggestion leaves the original missing value unchanged.

### Research questions

The thesis is guided by four research questions:

- **RQ1:** How can Python-based data profiling and LLM-based interpretation be integrated to automatically identify and classify data-quality issues across heterogeneous EHR attributes?
- **RQ2:** How can deterministic, statistical and LLM-based techniques be combined in one hybrid framework to assess and repair different categories of issues?
- **RQ3:** How can Human-in-the-Loop and Fully Automated execution modes support different levels of user involvement and control?
- **RQ4:** How effectively does the framework address the different categories, and how does repair influence downstream mortality-prediction performance?

---

## Semantic and contextual repair

Semantic and contextual inconsistencies occur when recorded information is missing, ambiguous or in conflict with its intended meaning or surrounding clinical context.

Unlike a simple placeholder or an extreme numerical value, a missing medication name cannot reliably be reconstructed by examining the empty cell alone. The surrounding prescription attributes and related patient or admission records may provide useful evidence.

### Example: a missing medication name

| `subject_id` | `medication` | `route` | `frequency` | `proc_type` | `sliding_scale` |
|---|---|---|---|---|---|
| 10001234 | **Missing** | SC (subcutaneous) | ASDIR (as directed) | Unit Dose | Y |

The surrounding information may suggest a medication category, but a plausible suggestion is not proof of the original clinical record. The framework therefore uses contextual evidence to generate a proposal, validates that proposal, and presents it for confirmation.

### Semantic repair workflow

```mermaid
flowchart TB
    A["Affected record<br/>Missing medication"] --> B["Collect medical and record context"]
    B --> C["Find related records and similar cases"]
    C --> D["LLM evaluates the available evidence"]
    D --> E{"Supported existing case found?"}
    E -->|"Yes"| F["Propose an existing candidate"]
    E -->|"No"| G["Make a record-specific inference"]
    F --> H["Validate the proposal"]
    G --> H
    H --> I["Present proposal and evidence"]
    I --> J{"User decision"}
    J -->|"Accept or modify"| K["Apply the confirmed repair"]
    J -->|"Reject"| L["Keep the original value missing"]
    K --> M["Explain and audit the change"]
    L --> M
```

The workflow considers evidence such as:

- Other records belonging to the same patient.
- Records from the same hospital admission.
- Linked prescription or order records.
- Temporally related records.
- Similar populated attributes and existing medication values.

The system distinguishes between reusing a supported existing candidate and making an inference when no suitable candidate is available. The proposal is checked before it can be applied.

**The guiding principle is: the LLM proposes, validation checks, and the user confirms.** Confidence and supporting explanations are shown so that uncertainty is not hidden.

---

## Application walkthrough

The following walkthrough demonstrates the semantic and contextual repair workflow using `pharmacy_test.csv`. The dataset contains **2,042 prescription records**, **28 columns**, and **148 missing medication names**—approximately **7.25%** of the records.

All original screenshots from the repository are retained below.

### 1. Upload the dataset

The workflow begins on the Upload Dataset page. Users select a CSV dataset to start the assessment and repair process.

![Dataset upload](docs/screenshots/semantic/01-dataset-upload.png)

### 2. Select a column

The Column Selection page displays the available dataset columns. The user selects the column that should be assessed.

![Column selection](docs/screenshots/semantic/02-column-selection.png)

### 3. Choose the medication column and taxonomy

For this example, the selected column is `medication`, and the chosen category is **Semantic & Contextual Inconsistencies**.

![Medication column and Semantic & Contextual taxonomy selected](docs/screenshots/semantic/03-medication-and-taxonomy.png)

Selecting the taxonomy determines the assessment and repair approach used by the framework.

### 4. Configure the quality assessment

The Quality Assessment page summarises the selected dataset, column, column type and issue category before assessment.

![Assessment configuration](docs/screenshots/semantic/04-assessment-configuration.png)

### 5. Review the assessment results

The assessment identifies **148 affected rows out of 2,042**, representing an affected rate of **7.25%**.

![Assessment summary](docs/screenshots/semantic/05-assessment-summary.png)

### 6. Inspect affected records and their context

Users can expand the affected-record view to inspect the missing medication values alongside other prescription attributes, including patient and admission identifiers, route, frequency, procedure type and dispensing information.

![Affected records with contextual attributes](docs/screenshots/semantic/06-affected-records.png)

The surrounding attributes provide the contextual evidence used during semantic repair.

### 7. Choose an execution mode

Users can select Fully Automated or Human-in-the-Loop execution, depending on the level of review they want.

**Fully Automated mode:**

![Fully Automated mode selected](docs/screenshots/semantic/07-fully-automated-mode.png)

**Human-in-the-Loop mode:**

![Human-in-the-Loop mode selected](docs/screenshots/semantic/08-hitl-mode.png)

The medication-repair safeguard remains active in both modes: proposed medication values require a final user decision before they are applied.

### 8. Generate contextual repair proposals

The Hybrid Repair page shows the selected issue category and the LLM-based repair approach. The framework gathers the available context and generates proposed medication values.

![Generating evidence-based suggestions](docs/screenshots/semantic/09-generating-proposals.png)

The dataset is not changed simply because a proposal has been generated.

### 9. Confirm the proposed values

The application displays the suggested replacements, the original missing values and the available confirmation choices.

![Confirmation of LLM suggestions](docs/screenshots/semantic/10-confirm-suggestions.png)

Users can include the proposed values or keep the original values as missing. This final decision is required even in Fully Automated mode for semantic medication repair.

### 10. Review the completed repair and evidence

After confirmation, the application displays the repaired rows, original values, final values and explanations describing the evidence behind each proposal.

![Repair completed](docs/screenshots/semantic/11-repair-completed.png)

![Contextual evidence for each repaired row](docs/screenshots/semantic/12-contextual-evidence.png)

For example, the framework may use a matching same-admission order or a combination of route and sliding-scale information to support a medication proposal. The explanation can also state when the available evidence does not confirm the original medication.

In the demonstrated run, the average confidence score was **64%**. Showing this uncertainty is important when working with clinical information.

### 11. Human-in-the-Loop review

In HITL mode, users can review proposed values, accept them or modify them before they are applied. Rows with the same proposed value can be grouped to make the review process more manageable.

![Human-in-the-Loop review of proposed values](docs/screenshots/semantic/13-hitl-review.png)

### 12. Explainability

The Explainability page presents the repair session, execution mode, affected records, original and repaired values, and the reason associated with each change. Users can inspect the supporting evidence behind individual decisions.

![Explainability and contextual evidence](docs/screenshots/semantic/14-explainability.png)

### 13. Audit history

The Audit page provides a chronological history of repair operations, including the selected column, issue category, repair method, execution mode, processing information and before-and-after values.

![Audit history](docs/screenshots/semantic/15-audit.png)

### 14. Reports and downloads

The Reports page summarises the repair session and provides downloadable deliverables:

- **Repaired dataset:** The dataset with accepted medication values applied. Rejected suggestions remain missing.
- **Audit log:** The recorded repair operations and associated metadata.

![Reports and downloadable deliverables](docs/screenshots/semantic/16-reports.png)

This completes the demonstrated workflow: **from 148 missing medication values to contextual proposals, user-confirmed repairs, explanations and an audit record.**

---

## Evaluation results

The framework was evaluated separately across the seven data-quality categories using dedicated datasets and category-specific metrics.

### Semantic and contextual repair

The medication-repair experiment evaluated all **148 missing medication values** using exact string matching against the ground-truth medication names.

| Metric | Result |
|---|---:|
| Records evaluated | 148 |
| Correctly repaired | **104** |
| Incorrectly repaired | 44 |
| **Exact-match accuracy** | **70.27%** |
| Error rate | 29.73% |

![Overall semantic and contextual repair accuracy](docs/results/overall-repair-accuracy.png)

### Results by ground-truth medication

| Ground-truth medication | Total | Correct | Incorrect | Accuracy |
|---|---:|---:|---:|---:|
| Insulin | 56 | 53 | 3 | **94.64%** |
| Heparin | 23 | 14 | 9 | 60.87% |
| Sodium Chloride 0.9% Flush | 22 | 13 | 9 | 59.09% |
| Furosemide | 25 | 14 | 11 | 56.00% |
| Potassium Chloride | 22 | 10 | 12 | 45.45% |
| **Overall** | **148** | **104** | **44** | **70.27%** |

The following chart shows the five most frequently predicted medications, divided into correct and incorrect predictions. These account for 113 of the 148 outputs; the remaining 35 predictions were other medication names and none were correct.

![Five most frequently predicted medications](docs/results/top-predicted-medications.png)

**Interpretation:** Insulin achieved the highest exact-match accuracy, at 94.64%. Its prescription context can contain distinctive signals such as a subcutaneous route and sliding-scale information. Other medications can have more overlapping routes and schedules, making them harder to distinguish from context alone.

**Evaluation limitation:** Exact string matching is strict. A non-matching name may still be clinically equivalent, while a matching name does not verify dosage, route, formulation, frequency or duration. This experiment evaluates the reconstruction of missing medication names, not the correction of incorrect existing medication values.

### Results across all seven categories

| Category | Evaluation result |
|---|---|
| **Duplicate Records** | All **749** exact duplicate occurrences removed (100% removal rate). |
| **Placeholder Values** | All **546** identified placeholders replaced (100% repair coverage). |
| **Statistical Anomalies** | All **29** detected anomalies received median-based replacements. |
| **Implausible Values** | Heart-rate MAE decreased from **154.19 to 1.26 bpm** (−99.19%) across 90 records; 86 exact ground-truth matches. |
| **Temporal Inconsistencies** | Length-of-stay MAE decreased from **9.02 to 5.82 days** (−35.45%) across 56 records; 89.29% within ±10 days. |
| **Unit Inconsistencies** | **100%** value, unit and combined accuracy across 40 ground-truth records and 20 measurement types. |
| **Semantic & Contextual Inconsistencies** | **104 of 148** missing medication names reconstructed exactly (**70.27%**); Insulin achieved 94.64%. |

These results are category-specific. They should not be interpreted as a single overall accuracy score because the categories use different datasets, evaluation procedures and metrics.

---

## Downstream mortality-prediction experiment

The thesis also investigated whether data-quality repair affects downstream machine-learning performance through an **in-hospital mortality-prediction experiment**.

The experiment compared four configurations of raw and repaired training and test data using five machine-learning models.

The reported findings were:

- The configuration with both training and test data repaired performed best overall.
- XGBoost achieved the highest ROC-AUC, PR-AUC, balanced accuracy and MCC in that configuration.
- Repairing the training data while keeping the same repaired test data improved all five evaluated models.

This experiment provides an additional perspective on the value of data-quality repair: its impact can extend beyond the dataset itself to the predictive models trained on that data.

---

## Technology stack

| Layer | Technologies |
|---|---|
| **Backend** | Python, FastAPI, Uvicorn, Pydantic |
| **Data processing** | pandas, NumPy, SciPy, scikit-learn |
| **LLM integration** | OpenAI API |
| **Frontend** | React 19, TypeScript, Vite, React Router |
| **UI** | Tailwind CSS, shadcn/ui components |
| **API communication** | Axios |

---

## Project structure and file descriptions

The repository is divided into the backend application, the six-layer processing framework, the frontend, and supporting documentation.

### Backend — `backend/`

The backend exposes the application through FastAPI and coordinates the processing workflow.

| File / folder | Responsibility |
|---|---|
| `backend/app_backend.py` | Main FastAPI application, CORS configuration and API route registration. |
| `backend/api/routes/` | API endpoints for upload, diagnosis, assessment, execution, repair, approval, explainability, audit, reports, dashboard and downloads. |
| `backend/api/schemas/` | Pydantic models defining API request and response structures. |
| `backend/services/` | Application services that coordinate repair operations and supporting workflows. |
| `backend/services/repair_service.py` | Coordinates repair execution, user approval and category-specific confirmation safeguards. |
| `backend/services/explainability_service.py` | Prepares repair explanations and supporting evidence for the interface. |
| `backend/services/audit_service.py` | Manages repair-operation history and audit information. |
| `backend/models/` | Data models for audit entries, explainability, repair operations and reports. |
| `backend/core/` | Shared configuration, application state and exception handling. |

### Processing framework — `modules/`

The `modules/` directory contains the six core processing layers.

| File / folder | Responsibility |
|---|---|
| `modules/common/` | Shared taxonomy definitions and common dataset and result structures. |
| `modules/layer1_data_acquisition/` | Dataset upload, validation, preprocessing and profiling. |
| `modules/layer2_quality_assessment/` | Category-specific data-quality assessment and issue detection. |
| `modules/layer3_method_selection/` | AI-assisted dataset diagnosis and repair-method preparation. |
| `modules/layer4_repair_mode/` | Human-in-the-Loop and Fully Automated execution-mode handling. |
| `modules/layer5_hybrid_repair/` | Routes detected categories to their appropriate repair mechanisms. |
| `modules/layer5_hybrid_repair/repair_dispatcher.py` | Selects the repair approach based on the detected category. |
| `modules/layer5_hybrid_repair/rule_based/` | Deterministic repair operations, including supported duplicate, placeholder and unit-related handling. |
| `modules/layer5_hybrid_repair/statistical/` | Statistical detection and treatment, including IQR, z-score and imputation approaches. |
| `modules/layer5_hybrid_repair/llm/` | Context-aware LLM repair and supporting medical-context, prompt and response-handling components. |
| `modules/layer5_hybrid_repair/llm/medical_context_builder.py` | Collects related clinical and prescription context for semantic repair. |
| `modules/layer5_hybrid_repair/llm/llm_repair.py` | Coordinates LLM-based repair proposals and their validation. |
| `modules/layer5_hybrid_repair/llm/llm_prompt_builder.py` | Prepares prompts for LLM-based repair tasks. |
| `modules/layer5_hybrid_repair/llm/llm_response_parser.py` | Handles structured LLM response parsing. |
| `modules/layer6_explainability/` | Repair explanations, evidence and audit logging. |

### Frontend — `frontend/`

The React and TypeScript frontend provides the interface for navigating the workflow and reviewing repair results.

| File / folder | Responsibility |
|---|---|
| `frontend/src/pages/` | Application pages corresponding to the workflow stages. |
| `frontend/src/components/` | Reusable interface components, navigation, layout, dashboard and UI elements. |
| `frontend/src/services/` | Frontend API clients used to communicate with the backend. |
| `frontend/src/router/` | Application navigation and route configuration. |

### Supporting files and documentation

| File / folder | Responsibility |
|---|---|
| `config.py` | Shared configuration, including paths and LLM settings. |
| `main.py` | Earlier Streamlit prototype interface. |
| `app.py` | Command-line entry point for the processing layers. |
| `requirements.txt` | Python dependencies required by the project. |
| `.env.example` | Example environment configuration. |
| `docs/screenshots/semantic/` | Application screenshots used in the semantic-repair walkthrough. |
| `docs/results/` | Evaluation charts included in this README. |
| `LICENSE` | MIT License for the project. |

---

## API overview

The FastAPI backend groups endpoints according to the application workflow. Interactive API documentation is available at **http://127.0.0.1:8000/docs** when the backend is running.

| API prefix | Purpose |
|---|---|
| `/api/upload` | Upload a CSV dataset. |
| `/api/profiling` | Dataset profiling. |
| `/api/diagnosis` | AI-assisted dataset diagnosis. |
| `/api/columns` | Column listing and selection. |
| `/api/assessment` | Category-specific quality assessment. |
| `/api/method-selection` | Repair-method selection. |
| `/api/execution` | Execution-mode configuration. |
| `/api/repair` | Generate, confirm, review and apply repairs. |
| `/api/direct-resolution` | Direct Resolution Service for duplicates and placeholders. |
| `/api/explainability` | Repair explanations and evidence. |
| `/api/audit` | Repair-operation history. |
| `/api/reports` | Session summary and deliverables. |
| `/api/download` | Download the repaired dataset and audit log. |

---

## Run locally

### Prerequisites

- Python 3.11 or newer
- Node.js 20 or newer
- npm
- An OpenAI API key for AI diagnosis and LLM-based repair categories

### 1. Clone the repository

```bash
git clone https://github.com/alfiya-ansari-42/Hybrid-Explainable-AI-Framework-for-EHR-Data-Repair.git
cd Hybrid-Explainable-AI-Framework-for-EHR-Data-Repair
```

### 2. Set up the backend

From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

Install the Python dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Create the environment file:

```bash
cp .env.example .env
```

Add your OpenAI API key and the required configuration values to `.env`, following the variables documented in `.env.example`.

### 3. Set up the frontend

```bash
cd frontend
npm install
cd ..
```

### 4. Start the backend and frontend

Open two terminals.

**Terminal 1 — Backend, from the project root:**

```bash
source .venv/bin/activate
uvicorn backend.app_backend:app --reload
```

On Windows, activate the virtual environment using the Windows command shown above.

**Terminal 2 — Frontend:**

```bash
cd frontend
npm run dev
```

Open **http://localhost:5173** in your browser and start with **Upload Dataset**.

The backend accepts requests from `http://localhost:5173`, and the frontend communicates with the backend at `http://127.0.0.1:8000`. If you change these ports, update the corresponding backend CORS and frontend API configuration.

> **Data note:** The evaluation datasets used in the thesis, such as `pharmacy_test.csv`, are derived from clinical data and are not included in this repository. Use your own CSV files or MIMIC-IV data if you have the required credentialed access.

---

## Limitations and future work

### Limitations

- Each category was evaluated on its own dedicated dataset. Real EHRs may contain several data-quality problems at once, and those interactions were not studied.
- Exact duplicate detection does not identify near-duplicates. Placeholder replacement and statistical imputation cannot necessarily recover original patient-specific values.
- Statistical outliers may represent genuine clinical observations and should not automatically be considered errors.
- LLM-based repair depends on the quality and availability of contextual evidence. Exact medication-name matching does not establish clinical equivalence or verify dosage, route, formulation and frequency.
- The reported 100% unit-repair accuracy is based on 40 ground-truth records and does not cover every possible unit or conversion scenario.
- Explainability, audit and reporting are not uniform across every pathway; the Direct Resolution Service maintains a separate operation history.
- The framework has not been validated in a live clinical environment. Its explanations and audit logs support inspection but do not replace clinical assessment.

### Future work

- Evaluate the framework on larger and more diverse EHR datasets from multiple institutions, including datasets with coexisting data-quality issues.
- Extend medication reconstruction to cover dosage, route, frequency and formulation using structured medical terminologies.
- Include clinical expert review of proposed corrections and explanations.
- Develop a unified audit mechanism covering all seven categories.
- Measure execution time, LLM latency and cost, and optimise the framework for larger datasets.
- Quantitatively evaluate AI diagnosis using precision, recall and F1-score for each category on annotated data.

---

## Citation

If you use or reference this work, please cite the thesis:

```bibtex
@mastersthesis{ansari2026hybridehr,
  author = {Ansari, Alfiya},
  title  = {A Hybrid Explainable AI Framework for Automated Electronic Health Record Data Repair},
  school = {University of Koblenz, Institute for Software Technology},
  type   = {Master's Thesis (M.Sc. Web and Data Science)},
  year   = {2026},
  month  = {December}
}
```

**Author:** [Alfiya Ansari](https://github.com/alfiya-ansari-42)  
**Supervisors:** Dr. Maik Kschischo and Dr. Ralf Lämmel  
**Institution:** University of Koblenz, Institute for Software Technology

---

## License

This project is licensed under the [MIT License](LICENSE).

---

<div align="center">

**Hybrid Explainable AI Framework for Automated EHR Data Repair**

*Repair what you can explain. Explain what you repair.*

**Developed by [Alfiya Ansari](https://github.com/alfiya-ansari-42)**

</div>
