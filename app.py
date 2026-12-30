"""
Placement Eligibility Logic Engine
----------------------------------
An interactive Streamlit application combining deterministic company-policy rule
evaluation, gap/what-if simulation, batch cohort auditing, and an explainable
scikit-learn propensity benchmark.
"""

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import streamlit as st

from engine.ml_model import predict_student_propensity, train_propensity_model
from engine.rules import evaluate_student_against_policy

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

st.set_page_config(
    page_title="Placement Eligibility Logic Engine",
    page_icon="🎯",
    layout="wide",
)


@st.cache_data
def load_default_students() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "sample_students.csv")


@st.cache_data
def load_default_policies() -> List[Dict[str, Any]]:
    with open(DATA_DIR / "company_policies.json", "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    st.title("🎯 Placement Eligibility Logic Engine")
    st.caption(
        "Audit student cohorts against deterministic hiring rules, inspect exact cutoffs, "
        "run what-if simulations, and compare against an ML propensity model."
    )

    students_df = load_default_students()
    policies = load_default_policies()

    # Sidebar: Data upload & Policy selection
    with st.sidebar:
        st.header("Data & Policy Controls")
        uploaded_csv = st.file_uploader("Upload Student CSV (optional)", type=["csv"])
        if uploaded_csv is not None:
            students_df = pd.read_csv(uploaded_csv)

        policy_names = [f"{p['company']} — {p['role']}" for p in policies]
        selected_idx = st.selectbox("Select Hiring Policy", range(len(policies)), format_func=lambda i: policy_names[i])
        base_policy = dict(policies[selected_idx])

        st.subheader("Policy Override Sandbox")
        policy = dict(base_policy)
        policy["min_cgpa"] = st.slider("Min CGPA", 0.0, 10.0, float(base_policy["min_cgpa"]), 0.1)
        policy["max_active_backlogs"] = st.number_input("Max Active Backlogs", 0, 10, int(base_policy["max_active_backlogs"]))
        policy["min_coding_score"] = st.slider("Min Coding Score", 0.0, 100.0, float(base_policy["min_coding_score"]), 1.0)
        policy["min_internships"] = st.number_input("Min Internships", 0, 5, int(base_policy["min_internships"]))

        all_branches = sorted(students_df["branch"].dropna().astype(str).str.upper().unique().tolist())
        default_branches = [b for b in base_policy.get("allowed_branches", all_branches) if b in all_branches] or all_branches
        policy["allowed_branches"] = st.multiselect("Allowed Branches", all_branches, default=default_branches)

    # Evaluate cohort
    eval_rows = []
    for _, row in students_df.iterrows():
        res = evaluate_student_against_policy(row.to_dict(), policy)
        eval_rows.append({
            "student_id": row.get("student_id", ""),
            "name": row.get("name", ""),
            "branch": row.get("branch", ""),
            "status": res["status"],
            "eligible": res["eligible"],
            "readiness_score": res["readiness_score"],
            "failed_count": res["failed_count"],
            "blockers": ", ".join(res["failed_rules"]) if res["failed_rules"] else "None",
        })
    eval_df = pd.concat([students_df.reset_index(drop=True), pd.DataFrame(eval_rows).drop(columns=["student_id", "name", "branch"], errors="ignore")], axis=1)

    # Train ML benchmark
    ml_model, ml_metrics, feature_importances = train_propensity_model(students_df, policy)
    eval_df["ml_prob"] = [round(predict_student_propensity(ml_model, r.to_dict()), 3) for _, r in students_df.iterrows()]

    # Top KPIs
    total = len(eval_df)
    eligible_cnt = int(eval_df["eligible"].sum())
    near_miss_cnt = int((eval_df["status"] == "NEAR-MISS").sum())
    avg_readiness = round(float(eval_df["readiness_score"].mean()), 1)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Cohort Size", total)
    k2.metric("Eligible", eligible_cnt, f"{(eligible_cnt / max(total, 1) * 100):.1f}%")
    k3.metric("Near-Miss", near_miss_cnt)
    k4.metric("Avg Readiness Score", f"{avg_readiness}/100")

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Cohort Audit",
        "🧪 Individual & What-If Simulator",
        "🤖 ML Benchmark",
        "📋 Multi-Company Matrix",
    ])

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            status_counts = eval_df["status"].value_counts().reset_index()
            status_counts.columns = ["status", "count"]
            fig = px.bar(status_counts, x="status", y="count", color="status", title="Eligibility Status Breakdown")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            branch_elig = eval_df.groupby(["branch", "status"]).size().reset_index(name="count")
            fig2 = px.bar(branch_elig, x="branch", y="count", color="status", barmode="stack", title="Eligibility by Branch")
            st.plotly_chart(fig2, use_container_width=True)

        status_filter = st.multiselect("Filter Status", ["ELIGIBLE", "NEAR-MISS", "INELIGIBLE"], default=["ELIGIBLE", "NEAR-MISS", "INELIGIBLE"])
        filtered = eval_df[eval_df["status"].isin(status_filter)]
        st.dataframe(filtered, use_container_width=True, hide_index=True)

        csv_bytes = filtered.to_csv(index=False).encode("utf-8")
        st.download_button("Download Audit Report (CSV)", csv_bytes, file_name="eligibility_audit.csv", mime="text/csv")

    with tab2:
        st.subheader("Simulate Student Profile & Fix Blockers")
        student_ids = students_df["student_id"].tolist()
        chosen_id = st.selectbox("Start from Student Record", student_ids)
        base_student = students_df[students_df["student_id"] == chosen_id].iloc[0].to_dict()

        col_a, col_b, col_c = st.columns(3)
        with col_a:
            sim_cgpa = st.slider("CGPA", 0.0, 10.0, float(base_student["cgpa"]), 0.05)
            sim_coding = st.slider("Coding Score", 0.0, 100.0, float(base_student["coding_score"]), 1.0)
            sim_att = st.slider("Attendance %", 0.0, 100.0, float(base_student["attendance_pct"]), 1.0)
        with col_b:
            sim_active_bl = st.number_input("Active Backlogs", 0, 10, int(base_student["active_backlogs"]))
            sim_hist_bl = st.number_input("History Backlogs", 0, 15, int(base_student["history_backlogs"]))
            sim_intern = st.number_input("Internships", 0, 6, int(base_student["internships"]))
        with col_c:
            sim_tenth = st.slider("10th %", 0.0, 100.0, float(base_student["tenth_pct"]), 0.5)
            sim_twelfth = st.slider("12th %", 0.0, 100.0, float(base_student["twelfth_pct"]), 0.5)
            sim_branch = st.selectbox("Branch", all_branches, index=all_branches.index(str(base_student["branch"]).upper()) if str(base_student["branch"]).upper() in all_branches else 0)

        sim_student = {
            **base_student,
            "cgpa": sim_cgpa,
            "coding_score": sim_coding,
            "attendance_pct": sim_att,
            "active_backlogs": sim_active_bl,
            "history_backlogs": sim_hist_bl,
            "internships": sim_intern,
            "tenth_pct": sim_tenth,
            "twelfth_pct": sim_twelfth,
            "branch": sim_branch,
        }

        sim_res = evaluate_student_against_policy(sim_student, policy)
        sim_prob = predict_student_propensity(ml_model, sim_student)

        m1, m2, m3 = st.columns(3)
        m1.metric("Rule Status", sim_res["status"])
        m2.metric("Readiness Score", f"{sim_res['readiness_score']}/100")
        m3.metric("ML Propensity", f"{sim_prob * 100:.1f}%")

        rules_df = pd.DataFrame([
            {
                "Rule": r.rule_name,
                "Passed": "✅" if r.passed else "❌",
                "Actual": r.actual,
                "Required": r.required,
                "Gap": r.gap,
                "Details": r.reason,
            }
            for r in sim_res["rule_results"]
        ])
        st.dataframe(rules_df, use_container_width=True, hide_index=True)

    with tab3:
        st.subheader("Deterministic Rules vs. Explainable ML Benchmark")
        c1, c2 = st.columns(2)
        c1.metric("Holdout Accuracy", f"{ml_metrics['accuracy'] * 100:.1f}%")
        c2.metric("Holdout ROC-AUC", f"{ml_metrics['roc_auc']:.3f}")

        imp_df = feature_importances.reset_index()
        imp_df.columns = ["feature", "importance"]
        fig_imp = px.bar(imp_df, x="importance", y="feature", orientation="h", title="Feature Importances")
        st.plotly_chart(fig_imp, use_container_width=True)

    with tab4:
        st.subheader("Multi-Company Eligibility Matrix")
        matrix_rows = []
        for _, row in students_df.iterrows():
            entry = {"student_id": row["student_id"], "name": row["name"], "branch": row["branch"]}
            eligible_companies = []
            for p in policies:
                r = evaluate_student_against_policy(row.to_dict(), p)
                entry[p["company"]] = "✅" if r["eligible"] else ("⚠️" if r["near_miss"] else "❌")
                if r["eligible"]:
                    eligible_companies.append(p["company"])
            entry["eligible_count"] = len(eligible_companies)
            matrix_rows.append(entry)
        matrix_df = pd.DataFrame(matrix_rows)
        st.dataframe(matrix_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
