# Placement Eligibility Logic Engine

An open-source, auditable placement-eligibility evaluation and simulation platform built with Python, Streamlit, pandas, Plotly, and scikit-learn. It pairs deterministic company hiring rules with gap analysis, a what-if readiness simulator, multi-company matrix views, and an explainable ML propensity benchmark.

## Features
- **Deterministic Rule Engine (`engine/rules.py`)**: Evaluates branch allowances, CGPA, 10th/12th percentages, active & history backlogs, coding scores, attendance, internships, and gap years with exact shortfall gaps and `ELIGIBLE` / `NEAR-MISS` / `INELIGIBLE` classifications.
- **Policy Override Sandbox**: Adjust thresholds in real time or upload a custom student CSV to audit cohorts immediately.
- **What-If Simulator**: Test how clearing a backlog, raising CGPA, or improving coding scores changes rule status, composite readiness score, and ML propensity.
- **Multi-Company Matrix**: Compare every student across multiple hiring policies at once and export CSV audit reports.
- **ML Benchmark (`engine/ml_model.py`)**: Trains a Random Forest classifier on rule-derived labels to surface feature importances and holdout metrics (`Accuracy`, `ROC-AUC`).

## Tech Stack
- Python 3.10+
- Streamlit
- pandas & NumPy
- scikit-learn
- Plotly

## Project Structure
```text
placement_eligibility_logic_engine/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   ├── company_policies.json
│   └── sample_students.csv
└── engine/
    ├── __init__.py
    ├── ml_model.py
    └── rules.py
```

## Setup & Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
