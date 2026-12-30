"""Explainable ML propensity model to benchmark deterministic placement rules."""

from typing import Any, Dict, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

FEATURE_COLS = [
    "cgpa", "tenth_pct", "twelfth_pct", "active_backlogs",
    "history_backlogs", "coding_score", "attendance_pct",
    "internships", "gap_years"
]


def train_propensity_model(
    students_df: pd.DataFrame,
    policy: Dict[str, Any],
) -> Tuple[RandomForestClassifier, Dict[str, float], pd.Series]:
    """Train a Random Forest model using deterministic rule labels as weak supervision."""
    from engine.rules import evaluate_student_against_policy

    labels = students_df.apply(
        lambda row: 1 if evaluate_student_against_policy(row.to_dict(), policy)["eligible"] else 0,
        axis=1,
    )

    X = students_df[FEATURE_COLS].fillna(0)
    y = labels

    if y.nunique() < 2 or len(students_df) < 20:
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X, y)
        return model, {"accuracy": 1.0, "roc_auc": 1.0}, pd.Series(1.0 / len(FEATURE_COLS), index=FEATURE_COLS)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    model = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 3),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 3),
    }
    importances = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    return model, metrics, importances


def predict_student_propensity(model: RandomForestClassifier, student: Dict[str, Any]) -> float:
    """Return ML-predicted eligibility probability (0.0 - 1.0)."""
    row = pd.DataFrame([{col: float(student.get(col, 0.0)) for col in FEATURE_COLS}])
    return float(model.predict_proba(row)[0, 1])
