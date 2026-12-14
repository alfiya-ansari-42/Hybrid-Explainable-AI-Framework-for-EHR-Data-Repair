<div align="center">

# Hybrid Explainable AI Framework for Automated EHR Data Repair

**A category-driven framework that finds and repairs data-quality problems in Electronic Health Records, combining deterministic rules, statistics and Large Language Models, with human oversight and full traceability.**

![Python](https://img.shields.io/badge/Python-FastAPI-009688?logo=fastapi&logoColor=white)
![pandas](https://img.shields.io/badge/Data-pandas-150458?logo=pandas&logoColor=white)
![OpenAI](https://img.shields.io/badge/LLM-OpenAI-412991?logo=openai&logoColor=white)
![React](https://img.shields.io/badge/Frontend-React%20%2B%20TypeScript-61DAFB?logo=react&logoColor=black)
![Tailwind](https://img.shields.io/badge/UI-Tailwind%20CSS-06B6D4?logo=tailwindcss&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

*Master's thesis project: M.Sc. Web and Data Science, University of Koblenz (Institute for Software Technology), 2026*
*Author: **Alfiya Ansari** · Supervisors: Dr. Maik Kschischo and Dr. Ralf Lämmel*

</div>

---

## Why this project exists

Electronic Health Records (EHRs) are the backbone of modern healthcare analytics. They hold clinical, demographic, administrative, numerical, textual and temporal information about patients. They also contain a lot of errors: values typed as `999` or `Unknown`, rows copied twice, a heart rate of 1,500, a discharge date before the admission date, temperatures mixed between °C and °F, and medication fields that were simply left empty.

These errors don't stay in the database. They flow into dashboards, research studies and machine-learning models, where they can silently distort results.

The usual response is a generic cleaning script that treats every problem the same way. But **different problems need different repairs**:

- a duplicate row can be removed with a simple rule,
- an outlier can be replaced statistically,
- a unit mismatch needs an exact conversion formula, but
- a **missing medication name** can only be reconstructed by *understanding* the clinical context around it.

This framework takes that idea seriously. It first **diagnoses** what kind of problem a column has, then **routes** it to a repair mechanism suited to that problem, lets the user choose how much control to keep (**Human-in-the-Loop** or **Fully Automated**), and **records every change** so it can be explained and audited afterwards.

This README first explains the framework as a whole. It then follows one complete repair, **Semantic & Contextual Inconsistencies**, step by step, with screenshots of the application and the code behind each step. It ends with the evaluation results.

### Contents

- [The framework at a glance](#the-framework-at-a-glance)
  - [Seven data-quality categories](#seven-data-quality-categories)
  - [Architecture](#architecture)
  - [Execution modes](#execution-modes)
  - [Research questions](#research-questions)
- [Deep dive: Semantic & Contextual Inconsistencies](#deep-dive-semantic--contextual-inconsistencies)
  - [What they are](#what-they-are)
  - [Why they are the hardest category](#why-they-are-the-hardest-category)
  - [How the framework repairs them](#how-the-framework-repairs-them)
- [Walkthrough: repairing missing medication names](#walkthrough-repairing-missing-medication-names)
- [Evaluation: how well does it work?](#evaluation-how-well-does-it-work)
- [Results across all seven categories](#results-across-all-seven-categories)
- [Design decisions](#design-decisions)
- [Tech stack](#tech-stack)
- [Project structure](#project-structure)
- [API overview](#api-overview)
- [Running it locally](#running-it-locally)
- [Limitations and future work](#limitations-and-future-work)
- [Citation](#citation)

---

## The framework at a glance

### Seven data-quality categories

The framework handles seven categories of EHR data-quality problems. Each one has its own detection criteria and its own repair mechanism:

| # | Category | Example | Repair mechanism |
|---|---|---|---|
| 1 | **Duplicate Records** | The same lab result row stored twice | Rule-based and deterministic (DRS) |
| 2 | **Placeholder Values** | `N/A`, `Unknown`, `-1`, `999` used instead of a real value | Rule-based and deterministic (DRS) |
| 3 | **Statistical Anomalies** | A value far outside the column's normal distribution | Statistical (IQR detection, median imputation) |
| 4 | **Implausible Values** | A heart rate of 1,500 bpm | LLM-based, context-aware |
| 5 | **Temporal Inconsistencies** | Discharge recorded before admission | LLM-based, context-aware |
| 6 | **Unit Inconsistencies** | Temperature recorded in both °C and °F | Hybrid: Python conversion with a unit registry, plus LLM explanation |
| 7 | **Semantic & Contextual Inconsistencies** | A medication name missing from a prescription record | LLM-based, context-aware |

The mapping is implemented in `modules/layer5_hybrid_repair/repair_dispatcher.py`. The `RepairDispatcher` selects the mechanism for the detected category, so heterogeneous problems are never forced through one generic procedure.

### Architecture

The application is a **React + TypeScript** frontend talking to a **FastAPI** backend. The backend uses a processing core organised into **six layers**:

```mermaid
flowchart LR
    L1["<b>Layer 1</b><br/>Data Acquisition<br/><i>upload, validate,<br/>preprocess, profile</i>"]
    L2["<b>Layer 2</b><br/>Quality Assessment<br/><i>category-specific<br/>issue detection</i>"]
    L3["<b>Layer 3</b><br/>Method Selection<br/><i>AI dataset diagnosis,<br/>context preparation</i>"]
    L4["<b>Layer 4</b><br/>Execution Mode<br/><i>Human-in-the-Loop<br/>or Fully Automated</i>"]
    L5["<b>Layer 5</b><br/>Hybrid Repair<br/><i>rule-based · statistical<br/>· LLM-based</i>"]
    L6["<b>Layer 6</b><br/>Explainability & Audit<br/><i>evidence, audit log,<br/>reports</i>"]
    L1 --> L2 --> L3 --> L4 --> L5 --> L6
```

In the user interface, these layers appear as a **nine-step workflow** that the user follows from left to right:

**Upload → Column → Assessment → Execution → Repair → Explainability → Audit → Reports → Download**

There is also an **AI Dataset Diagnosis** step (Layer 3). It profiles the whole dataset with Python and asks an LLM to suggest which category of issue each column most likely has. Users can follow that suggestion or pick a column and category themselves.

### Execution modes

The framework separates **how a value is repaired** (the mechanism) from **how the repair is applied** (the execution mode):

| Mode | Applies to | What it means |
|---|---|---|
| **Human-in-the-Loop (HITL)** | Categories 3–7 | Every proposed change is shown to the user, who can accept or modify it before anything is written to the dataset. |
| **Fully Automated** | Categories 3–7 | Eligible repairs are applied without row-by-row approval, subject to the category's validation rules. |
| **Direct Resolution Service (DRS)** | Duplicates and Placeholders | A separate deterministic pathway: exact duplicates are removed (keeping the first occurrence) and placeholders are replaced. |

### Research questions

The thesis is guided by four research questions:

- **RQ1:** How can Python-based data profiling and LLM-based interpretation be integrated to automatically identify and classify data-quality issues across heterogeneous EHR attributes?
- **RQ2:** How can deterministic, statistical and LLM-based techniques be combined in one hybrid framework to assess and repair different categories of issues?
- **RQ3:** How can Human-in-the-Loop and Fully Automated execution modes support different levels of user involvement and control?
- **RQ4:** How effectively does the framework address the different categories, and how does repair influence downstream mortality-prediction performance?

---

## Deep dive: Semantic & Contextual Inconsistencies

### What they are

A **Semantic & Contextual Inconsistency** occurs when recorded information is **missing, ambiguous or in conflict with its intended meaning or its surrounding clinical context**.

The key word is *context*. Most other data-quality problems can be spotted, and often fixed, by looking at a single value:

- `999` in an age column is obviously a placeholder.
- A heart rate of 1,500 is obviously implausible.
- A value 10 standard deviations from the mean is obviously an outlier.

A semantic or contextual problem is different. Take this prescription record:

| `subject_id` | `medication` | `route` | `frequency` | `proc_type` | `sliding_scale` |
|---|---|---|---|---|---|
| 10001234 | **[missing]** | SC (subcutaneous) | ASDIR (as directed) | Unit Dose | Y |

Nothing about the empty `medication` cell tells you what belongs there. The answer only emerges when you look at **everything around it**:

- The drug is given **subcutaneously**, **as directed**, on a **sliding scale**, a dosing pattern strongly associated with insulin.
- The same patient may have **another order** with the same route, frequency and sliding-scale flag, where the medication *is* filled in.
- Other records in the same **hospital admission** may show related medications.

That is what "semantic and contextual" means: the correct value depends on the **meaning** of the attributes and on their **relationships with other records**, not on the value itself.

### Why they are the hardest category

These inconsistencies are the most challenging category in the framework, for three reasons:

1. **Rules can't capture them.** No simple rule maps "subcutaneous + sliding scale" to a specific drug in every case. Clinical meaning is too rich.
2. **Statistics can be dangerous.** Filling every missing medication with the most frequent value (mode imputation) would be *numerically convenient* and *clinically wrong*. A patient might suddenly appear to have received a drug they never got.
3. **Similar is not the same.** Two medications with similar names, or a drug that appears elsewhere in the same admission, are not necessarily the right answer. In the thesis's words, similarity, frequency or temporal proximity alone does not establish that a candidate is correct.

This is exactly where **Large Language Models** help. They can read many attributes at once, understand clinical relationships, and reason over related records. But they come with a risk: an LLM can produce an answer that *sounds* convincing without being supported by the evidence.

So the framework's design principle for this category is: **let the LLM propose, but never let it decide alone.** Every proposal has to come with evidence, is checked in code, and must be explicitly confirmed by a human before it touches the data.

### How the framework repairs them

The semantic repair pipeline lives mainly in `modules/layer5_hybrid_repair/llm/`:

```mermaid
flowchart TB
    A[Affected record<br/>missing medication] --> B[Build medical context<br/><i>medical_context_builder.py</i>]
    B --> B1[Same-patient records]
    B --> B2[Same-admission records]
    B --> B3[Linked orders]
    B --> B4[Temporally related records]
    B --> B5[Dataset-wide similar cases<br/>grouped by existing value]
    B1 & B2 & B3 & B4 & B5 --> C[LLM semantic reasoning<br/><i>llm_repair.py</i>]
    C --> C1{Similar existing<br/>case found?}
    C1 -- yes --> D1[Reuse the existing value]
    C1 -- no --> D2[Infer a record-specific value<br/>from the target's own attributes]
    D1 & D2 --> E[Validate the proposal in code]
    E --> F{Execution mode}
    F -- Fully Automated --> G[Show all proposals<br/>→ Include or Keep NaN]
    F -- Human-in-the-Loop --> H[Review each proposal<br/>→ Accept or Modify]
    G & H --> I[Apply · Explain · Audit · Report]
```

**1. Context building.** `MedicalContextBuilder` assembles the evidence for each affected row. It selects related columns in priority order (explicit rules for the target column, then patient/admission/record identifiers, then time columns, then medically relevant columns) and collects related records:

```python
supplementary = {
    "same_patient_records":   ...,  # other orders for this patient
    "same_admission_records": ...,  # orders in the same hospital stay
    "linked_records":         ...,  # orders linked by order identifiers
    "temporal_records":       ...,  # orders close in time
    "candidate_values":       ...,  # existing medication values with support
}
```

**2. Similar-case retrieval.** `_semantic_similarity_context()` compares the **populated attributes** of the affected record with every other row in the dataset. The missing target value itself is never used for matching. Meaningful categorical attributes (route, frequency, procedure type...) count most, relationship identifiers give strong evidence, time columns give weak supporting evidence, and unique row IDs are ignored. Strong matches are grouped by their existing medication value. This step is **retrieval only**: it never chooses a value by itself.

**3. LLM reasoning with a fixed decision order.** `_build_semantic_inference_prompt()` sends the complete target record and the supporting evidence to the LLM with an explicit policy:

```text
This is NOT statistical imputation.

STEP 1 — SEARCH FOR A SIMILAR EXISTING CASE
- Compare the affected target record with other records using the
  populated attributes that describe the case.
- Look for records with a similar combination/pattern of attributes,
  not merely a nearby row or a common medication.
- If a genuinely similar existing case is found, reuse that existing value.

STEP 2 — IF NO SIMILAR CASE EXISTS, INFER A VALUE
- Use the populated attributes of the affected target record and
  relevant clinical relationships to generate the most reasonable value.
```

**4. Validation in code.** `_validate_semantic_candidate()` checks every proposal before it can be applied:
- an empty proposal is rejected;
- if the retrieval step found **existing candidate values**, the LLM *must* choose one of them, and inventing a new medication name is rejected;
- only when no supported candidate exists is a record-specific inference allowed, as an explicit fallback.

**5. Mandatory confirmation.** Even in **Fully Automated** mode, Semantic & Contextual repair is the one workflow that **stops for a final user decision**. In `backend/services/repair_service.py`, the proposals are returned with the status `pending_automatic_confirmation`, and the dataset is not changed until the user accepts them. Rejecting them leaves the original values as `NaN`, so an uncertain guess is never silently stored as a fact.

---

## Walkthrough: repairing missing medication names

This walkthrough uses `pharmacy_test.csv`, a pharmacy dataset with **2,042 prescription records** and **28 columns** (patient ID, admission ID, route, frequency, procedure type, dispensing schedule, timestamps and more). **148 medication names are missing**, about **7.25%** of all records. The goal is to reconstruct them from context.

### Step 1: Upload the dataset

Everything starts on the **Upload Dataset** page. The sidebar shows all nine workflow layers, and the progress bar at the top tracks where you are.

![Dataset upload](docs/screenshots/semantic/01-dataset-upload.png)

**Behind the scenes:** the CSV is sent to `POST /api/upload`. Layer 1 (`modules/layer1_data_acquisition/`) validates its structure, loads it with pandas, preprocesses it and builds a basic profile (column types, missing values, distributions). The dataset is then kept in the backend's application state (`backend/core/state.py`) for the rest of the session.

### Step 2: Select the column

The **Column Selection** page lists all columns of `pharmacy_test.csv`, filtered here to the 12 categorical ones: `route`, `frequency`, `dispensation`, `medication`, and so on. Below the list, the user chooses which **error taxonomy** to investigate.

![Column selection](docs/screenshots/semantic/02-column-selection.png)

### Step 3: Choose the medication column and the semantic taxonomy

The user selects **`medication`** and the **Semantic & Contextual Inconsistencies** category. The framework confirms it is ready for assessment, and will process exactly the selected taxonomy instead of guessing the error type.

![Medication column and Semantic & Contextual taxonomy selected](docs/screenshots/semantic/03-medication-and-taxonomy.png)

This explicit selection matters. A missing medication could also be treated as a simple "missing value", but choosing the *semantic* category tells the framework to use **context-aware LLM reasoning** instead of a placeholder rule or statistical imputation.

### Step 4: Run the quality assessment

The **Quality Assessment** page summarises the configuration (dataset, column, column type and taxonomy) before running the check.

![Assessment configuration](docs/screenshots/semantic/04-assessment-configuration.png)

### Step 5: See what was found

The assessment finds **148 affected rows out of 2,042**, an affected rate of **7.25%**.

![Assessment summary](docs/screenshots/semantic/05-assessment-summary.png)

**Behind the scenes:** Layer 2 (`modules/layer2_quality_assessment/`) runs the category-specific detection for the chosen column and returns the affected row indices with summary statistics.

### Step 6: Inspect the affected records *with their context*

Expanding **View Affected Records** shows each affected row in full. The `MEDICATION` column is highlighted and empty, but every other attribute is still there: `SUBJECT_ID`, `HADM_ID`, `POE_ID`, `ROUTE` (IV, SC, PO), `FREQUENCY` (Q8H, ASDIR, DAILY, ONCE), `PROC_TYPE`, `DISP_SCHED`, `SLIDING_SCALE` and more.

![Affected records with contextual attributes](docs/screenshots/semantic/06-affected-records.png)

This screen shows the core idea of semantic repair. **The missing value is empty, but the record around it is full of clues.** A subcutaneous, as-directed order with a sliding-scale flag tells a very different story from an IV order every 8 hours dispensed as floor stock.

### Step 7: Choose an execution mode

Next, the user decides **how** the repair should be applied. The **Direct Resolution Service** is greyed out, because it is only available for Placeholder Values and Duplicate Records.

With **Fully Automatic** selected, the repair runs for all affected rows without row-by-row approval:

![Fully Automatic mode selected](docs/screenshots/semantic/07-fully-automated-mode.png)

With **Human-in-the-Loop** selected, every proposal is shown for review first. The interface itself notes that this mode is recommended for medical data:

![Human-in-the-Loop mode selected](docs/screenshots/semantic/08-hitl-mode.png)

### Step 8: The LLM generates evidence-based proposals

On the **Hybrid Repair** page, the detected issue is shown as *Semantic & Contextual Inconsistencies* and the repair method as **LLM-Based Repair**. The framework now builds the medical context for each affected row and asks the LLM for a proposal.

![Generating evidence-based suggestions](docs/screenshots/semantic/09-generating-proposals.png)

The page states the key principle explicitly: proposals are generated *"without changing the dataset until the user reviews them."*

### Step 9: Confirm, even in Fully Automated mode

When generation finishes, the framework does **not** write anything yet. It shows every suggested replacement (row, current value `NaN`, and the LLM's suggestion, such as *Sodium Chloride 0.9% Flush*, *Insulin*, *Ceftriaxone* or *Aspirin EC*) and asks one question: include these suggestions, or keep the values as `NaN`?

![Confirmation of LLM suggestions](docs/screenshots/semantic/10-confirm-suggestions.png)

The status is `pending_automatic_confirmation`. This is the safeguard described above: **in Fully Automated mode, semantic repair still needs a final human decision**, because an unsupported medication guess must never quietly become part of a patient's record.

### Step 10: Repair applied, with a reason for every value

After confirmation, the repair is validated and applied. The **Affected Rows Preview** lists, for every row, the original value (`null`), the final value, and **"Why this value?"**: the evidence the LLM used.

![Repair completed](docs/screenshots/semantic/11-repair-completed.png)

![Contextual evidence for each repaired row](docs/screenshots/semantic/12-contextual-evidence.png)

The explanations are specific and honest about their uncertainty. For example:

- **Row 0 → Sodium Chloride 0.9% Flush:** the order is intravenous, every eight hours and dispensed as floor stock, a pattern consistent with a scheduled saline flush. A same-admission order lists Sodium Chloride 0.9% Flush with exactly these details. The explanation also notes that this record has no medication name to confirm it.
- **Row 6 → Insulin:** the subcutaneous route and sliding-scale order support insulin, and another record for the same patient shows the same pattern. The explanation adds that, since neither record gives a formulation or dose, this is *"a supported proposal but not confirmed ground truth."*

The summary cards at the bottom show the repair method, the number of rows repaired, an average **confidence score** (64% in this run) and the repair status. A moderate confidence score is exactly what you would expect for medication reconstruction, and the framework shows it instead of hiding it.

### Step 11: Human-in-the-Loop review

In **HITL** mode, the review is more detailed. Rows that received the **same proposal are grouped together** (for example, five rows all proposed as *Insulin*), each with the LLM's confidence. For each group the reviewer can **Accept** the proposal or **Modify** it, typing a corrected value such as *Heparin Flush* instead of *Heparin Flush (10 units/ml)*.

![Human-in-the-Loop review of proposed values](docs/screenshots/semantic/13-hitl-review.png)

Grouping keeps review manageable: the user makes one decision per proposed value instead of one per row, while still seeing exactly which rows are affected.

### Step 12: Explainability

The **Explainability** layer shows how each issue was classified, routed, repaired and resolved. For the selected column it shows the repair session (column, repair method **LLM-Based Repair**, execution mode, rows repaired, status), followed by every affected record with its original value, repaired value and **repair reason**. **View Evidence** opens the full contextual evidence behind each decision.

![Explainability and contextual evidence](docs/screenshots/semantic/14-explainability.png)

**Behind the scenes:** `backend/services/explainability_service.py` and the models in `backend/models/explainability.py` collect the reason, evidence, method and mode for each repaired row from the repair results.

### Step 13: Audit

The **Audit** layer keeps a chronological **operation timeline** of every repair executed in the session. Here: column `medication`, *Semantic & Contextual Inconsistencies → LLM-Based Repair*, execution mode, rows repaired, processing time, timestamp, and the full list of **before → after** values for every row.

![Audit history](docs/screenshots/semantic/15-audit.png)

**Behind the scenes:** `modules/layer6_explainability/audit_logger.py` and `backend/services/audit_service.py` record each operation, so it's always possible to answer *"what changed, when, how, and from what to what?"*

### Step 14: Reports and download

Finally, the **Reports** layer summarises the session and provides two downloadable files:

- **Repaired dataset** (`..._repaired.csv`): all 2,042 records and all 28 columns, with the accepted medication values filled in. Rejected suggestions stay `NaN`.
- **Audit log** (`repair_audit_log.csv`): the complete operation history, including the column, detected issue, repair method, execution mode, status and metadata.

![Reports and downloadable deliverables](docs/screenshots/semantic/16-reports.png)

That completes the workflow: **from 148 empty medication fields to context-based, explained, user-confirmed and fully audited repairs.**

---

## Evaluation: how well does it work?

To measure accuracy, the framework's medication predictions for all **148 missing values** were compared with the **ground-truth** medication names using **exact string matching**. A prediction counted as correct only if the medication name matched exactly.

### Overall result

| Metric | Result |
|---|---|
| Records evaluated | 148 |
| Correctly repaired | **104** |
| Incorrectly repaired | 44 |
| **Exact-match accuracy** | **70.27%** |
| Error rate | 29.73% |

![Overall semantic and contextual repair accuracy](docs/results/overall-repair-accuracy.png)

### Results per medication

The results were also broken down by ground-truth medication:

| Ground-truth medication | Total | Correct | Incorrect | Accuracy |
|---|---:|---:|---:|---:|
| Insulin | 56 | 53 | 3 | **94.64%** |
| Heparin | 23 | 14 | 9 | 60.87% |
| Sodium Chloride 0.9% Flush | 22 | 13 | 9 | 59.09% |
| Furosemide | 25 | 14 | 11 | 56.00% |
| Potassium Chloride | 22 | 10 | 12 | 45.45% |
| **Overall** | **148** | **104** | **44** | **70.27%** |

The chart below shows the five medications the framework **predicted** most often, split into correct and incorrect predictions. Together they make up 113 of the 148 outputs (104 correct, 9 incorrect). The remaining 35 predictions were other medication names, and none of them were correct.

![Five most frequently predicted medications](docs/results/top-predicted-medications.png)

### What these numbers mean

- **Insulin reaches almost 95%.** Insulin orders have a very distinctive context (subcutaneous route, "as directed", sliding scale), and that strong signal makes reconstruction reliable.
- **Other medications are harder.** Potassium Chloride, Furosemide or a saline flush can be given through similar routes and schedules, so the context is more ambiguous, and accuracy falls to 45–61%.
- **Overall, 7 out of 10 missing medications were reconstructed exactly**, from context alone, without any medication name in the record.

### An honest note on the limits of this evaluation

- **Exact matching is strict in both directions.** A non-matching name might still be clinically equivalent (for example, *Insulin Regular* vs *Insulin*). And a correct name says nothing about whether the **dosage, route, formulation, frequency or duration** would also be right.
- **These were replacements, not corrections.** All 148 values were originally missing, so the evaluation measures how accurately the framework *fills gaps*, not how well it fixes wrong values.
- **A plausible name is not a verified record.** As the thesis concludes, generating a plausible medication name is different from reliably reconstructing the originally intended clinical information. Predictions with weak contextual support should be reviewed rather than treated as verified, which is exactly why the framework requires human confirmation for this category.

---

## Results across all seven categories

Each category was evaluated on its own dedicated dataset:

| Category | Key result |
|---|---|
| Duplicate Records | All **749** exact duplicate occurrences removed (100% removal rate) |
| Placeholder Values | All **546** identified placeholders replaced (100% repair coverage) |
| Statistical Anomalies | All **29** detected anomalies received median-based replacements |
| Implausible Values | Heart-rate MAE fell from **154.19 to 1.26 bpm** (−99.19%) across 90 records; 86 exact ground-truth matches |
| Temporal Inconsistencies | Length-of-stay MAE fell from **9.02 to 5.82 days** (−35.45%) across 56 records; 89.29% within ±10 days |
| Unit Inconsistencies | **100%** value, unit and combined accuracy on 40 ground-truth records across 20 measurement types |
| **Semantic & Contextual** | **104 of 148** missing medications recovered exactly (**70.27%**); Insulin 94.64% |

### Case study: does repair improve predictive models?

The thesis also tested whether repairing data actually matters downstream, using **in-hospital mortality prediction** on four configurations of raw and repaired training and test data, with five machine-learning models.

The configuration in which **both training and test data were repaired** performed best overall, and **XGBoost** achieved the highest ROC-AUC, PR-AUC, balanced accuracy and MCC in that setting. Repairing the training data (while keeping the same repaired test data) improved **all five models**. Data-quality repair is therefore not just cosmetic: it can measurably improve the analytics built on top of the data.

---

## Design decisions

- **Category first, method second.** The framework diagnoses *what kind* of problem exists before choosing *how* to fix it. No single algorithm is forced onto every type of error.
- **Deterministic where possible, AI where necessary.** Rules handle duplicates and placeholders, statistics handle anomalies, and Python formulas handle unit conversion. LLMs are only used where understanding context is unavoidable.
- **The LLM proposes, code validates, a human confirms.** For semantic repair, proposals must come from supported candidates when they exist, are checked in code, and need explicit user confirmation even in Fully Automated mode.
- **Uncertainty is shown, not hidden.** Confidence scores and "why this value?" explanations, including statements like *"not confirmed ground truth"*, are shown with every proposal.
- **Rejecting is always safe.** A rejected proposal leaves the value as `NaN`. The framework never replaces a known unknown with an unsupported guess.
- **Everything is traceable.** Every applied change is recorded with its method, mode, evidence and before/after values, and can be downloaded as an audit log.

---

## Tech stack

| Layer | Technologies |
|---|---|
| **Backend** | Python, FastAPI, Uvicorn, Pydantic |
| **Data processing** | pandas, NumPy, SciPy, scikit-learn |
| **LLM integration** | OpenAI API (model configurable via `.env`) |
| **Frontend** | React 19, TypeScript, Vite, React Router, Tailwind CSS, shadcn/ui components |
| **API communication** | Axios |

---

## Project structure

```
Hybrid-Explainable-AI-Framework-for-EHR-Data-Repair/
├── backend/
│   ├── app_backend.py               # FastAPI app, CORS and router registration
│   ├── api/
│   │   ├── routes/                  # upload, diagnosis, assessment, execution, repair,
│   │   │                            # repair_approval, direct_resolution, explainability,
│   │   │                            # audit, reports, download, dashboard, ...
│   │   └── schemas/                 # Pydantic request/response models
│   ├── services/                    # Business logic behind each route
│   │   ├── repair_service.py        # Repair orchestration, HITL & automatic confirmation
│   │   ├── explainability_service.py
│   │   ├── audit_service.py
│   │   └── ...
│   ├── models/                      # Audit entry, explainability, repair operation, report
│   └── core/                        # Configuration, exceptions, application state
│
├── modules/                         # Framework core: the six processing layers
│   ├── common/                      # Taxonomy, shared result and dataset types
│   ├── layer1_data_acquisition/     # Uploader, validator, preprocessor, profiler
│   ├── layer2_quality_assessment/   # Issue detection and assessment summary
│   ├── layer3_method_selection/     # AI dataset diagnosis and prompt building
│   ├── layer4_repair_mode/          # Human-in-the-Loop and automatic execution
│   ├── layer5_hybrid_repair/
│   │   ├── repair_dispatcher.py     # Category → repair-mechanism routing
│   │   ├── rule_based/              # Duplicates, placeholders, units, ...
│   │   ├── statistical/             # IQR, z-score, mean/median/mode imputation
│   │   └── llm/
│   │       ├── medical_context_builder.py  # Related records & similar-case retrieval
│   │       ├── llm_repair.py               # Prompts, validation, application
│   │       ├── llm_prompt_builder.py
│   │       └── llm_response_parser.py
│   └── layer6_explainability/       # Audit logger and repair report
│
├── frontend/                        # React + TypeScript application
│   └── src/
│       ├── pages/                   # One page per workflow step
│       ├── components/              # Layout, navigation, dashboard, UI components
│       ├── services/                # Axios API clients
│       └── router/
│
├── docs/
│   ├── screenshots/semantic/        # Walkthrough screenshots used in this README
│   └── results/                     # Evaluation charts
│
├── config.py                        # Shared configuration (paths, LLM settings)
├── main.py                          # Earlier Streamlit prototype interface
├── app.py                           # Command-line entry point to the processing layers
├── requirements.txt
├── .env.example
└── LICENSE
```

---

## API overview

The FastAPI backend groups its endpoints by workflow step. Interactive documentation is available at **http://127.0.0.1:8000/docs** while the backend is running.

| Prefix | Purpose |
|---|---|
| `/api/upload` | Upload a CSV dataset |
| `/api/profiling` | Dataset profiling |
| `/api/diagnosis` | AI-based dataset diagnosis |
| `/api/columns` | Column listing and selection |
| `/api/assessment` | Category-specific quality assessment |
| `/api/method-selection` | Repair-method selection |
| `/api/execution` | Execution-mode configuration |
| `/api/repair` | Generate, confirm, review and apply repairs |
| `/api/direct-resolution` | Direct Resolution Service (duplicates and placeholders) |
| `/api/explainability` | Repair explanations and evidence |
| `/api/audit` | Operation history |
| `/api/reports` | Session summary and deliverables |
| `/api/download` | Download the repaired dataset and audit log |

---

## Running it locally

**Prerequisites:** Python 3.11+, Node.js 20+, npm, and an OpenAI API key (needed for the LLM-based categories and the AI diagnosis).

**1. Clone the repository**

```bash
git clone https://github.com/alfiya-ansari-42/Hybrid-Explainable-AI-Framework-for-EHR-Data-Repair.git
cd Hybrid-Explainable-AI-Framework-for-EHR-Data-Repair
```

**2. Backend setup** (from the project root)

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env               # then add your OpenAI API key
```

**3. Frontend setup**

```bash
cd frontend
npm install
cd ..
```

**4. Start both parts in two terminals**

Terminal 1, the backend (from the project root):

```bash
source .venv/bin/activate
uvicorn backend.app_backend:app --reload
```

Terminal 2, the frontend:

```bash
cd frontend
npm run dev
```

Open **http://localhost:5173** and start with **Upload Dataset**.

> The backend accepts requests from `http://localhost:5173`, and the frontend calls the backend at `http://127.0.0.1:8000`. If you change a port, update `backend/app_backend.py` and `frontend/src/services/api.ts`.

> **Data note:** the evaluation datasets used in the thesis (such as `pharmacy_test.csv`) are derived from clinical data and are **not included** in this repository. Use your own CSV files, or MIMIC-IV data if you have credentialed access.

---

## Limitations and future work

**Limitations**

- Each category was evaluated on its own dedicated dataset. Real EHRs often contain **several problems at once**, and those interactions were not studied.
- Exact duplicate detection misses near-duplicates, and placeholder replacement and statistical imputation cannot recover the original patient-specific values. Statistical outliers may also be genuine clinical observations.
- LLM-based repair depends on the quality of the available context. For semantic repair, exact name matching doesn't establish **clinical equivalence** or verify dosage, route, formulation and frequency.
- The 100% unit-repair accuracy is based on 40 records and doesn't cover every unit and conversion scenario.
- Explainability, audit and reporting are not uniform across all pathways. The DRS keeps a separate operation history.
- The framework has not been validated in a live clinical environment. Explanations and audit logs support inspection, but they don't replace clinical assessment.

**Future work**

- Evaluation on larger and more diverse EHR datasets from several institutions, including datasets with coexisting issues.
- Richer medication reconstruction that also covers **dosage, route, frequency and formulation**, using structured medical terminologies.
- **Clinical expert review** of proposed corrections and explanations.
- A unified audit mechanism covering all seven categories.
- Measuring execution time, LLM latency and cost, and optimising for scale.
- Quantitative evaluation of the AI diagnosis step (precision, recall and F1 per category) on annotated data.

---

## Citation

If you use or reference this work, please cite the thesis:

```bibtex
@mastersthesis{ansari2026hybridehr,
  author = {Alfiya Ansari},
  title  = {A Hybrid Explainable AI Framework for Automated Electronic Health Record Data Repair},
  school = {University of Koblenz, Institute for Software Technology},
  type   = {Master's Thesis (M.Sc. Web and Data Science)},
  year   = {2026},
  month  = {December}
}
```

---

## License

This project is licensed under the [MIT License](LICENSE).

<div align="center">

**Hybrid Explainable AI Framework for Automated EHR Data Repair**
*Repair what you can explain, explain what you repair.*

</div>
