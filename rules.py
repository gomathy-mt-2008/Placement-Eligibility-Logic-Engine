"""Deterministic rule evaluation, gap analysis, and readiness scoring."""

from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass
class RuleResult:
    rule_name: str
    passed: bool
    actual: Any
    required: Any
    reason: str
    gap: float = 0.0


def evaluate_student_against_policy(student: Dict[str, Any], policy: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate hard eligibility rules, compute gaps, and derive a composite readiness score."""
    results: List[RuleResult] = []

    # 1. Branch check
    allowed_branches = [b.upper() for b in policy.get("allowed_branches", [])]
    branch = str(student.get("branch", "")).upper()
    branch_ok = branch in allowed_branches if allowed_branches else True
    results.append(RuleResult(
        rule_name="Allowed Branch",
        passed=branch_ok,
        actual=branch,
        required=", ".join(allowed_branches),
        reason="Branch permitted" if branch_ok else f"Branch {branch} not in allowed list",
    ))

    # 2. CGPA check
    cgpa = float(student.get("cgpa", 0.0))
    min_cgpa = float(policy.get("min_cgpa", 0.0))
    cgpa_gap = max(0.0, round(min_cgpa - cgpa, 2))
    results.append(RuleResult(
        rule_name="Minimum CGPA",
        passed=cgpa >= min_cgpa,
        actual=cgpa,
        required=min_cgpa,
        reason="Meets CGPA cutoff" if cgpa >= min_cgpa else f"Short by {cgpa_gap:.2f} CGPA",
        gap=cgpa_gap,
    ))

    # 3. 10th % check
    tenth = float(student.get("tenth_pct", 0.0))
    min_tenth = float(policy.get("min_tenth_pct", 0.0))
    tenth_gap = max(0.0, round(min_tenth - tenth, 1))
    results.append(RuleResult(
        rule_name="10th Percentage",
        passed=tenth >= min_tenth,
        actual=tenth,
        required=min_tenth,
        reason="Meets 10th cutoff" if tenth >= min_tenth else f"Short by {tenth_gap:.1f}%",
        gap=tenth_gap,
    ))

    # 4. 12th % check
    twelfth = float(student.get("twelfth_pct", 0.0))
    min_twelfth = float(policy.get("min_twelfth_pct", 0.0))
    twelfth_gap = max(0.0, round(min_twelfth - twelfth, 1))
    results.append(RuleResult(
        rule_name="12th Percentage",
        passed=twelfth >= min_twelfth,
        actual=twelfth,
        required=min_twelfth,
        reason="Meets 12th cutoff" if twelfth >= min_twelfth else f"Short by {twelfth_gap:.1f}%",
        gap=twelfth_gap,
    ))

    # 5. Active backlogs
    active_bl = int(student.get("active_backlogs", 0))
    max_active_bl = int(policy.get("max_active_backlogs", 0))
    active_ok = active_bl <= max_active_bl
    results.append(RuleResult(
        rule_name="Active Backlogs",
        passed=active_ok,
        actual=active_bl,
        required=f"<= {max_active_bl}",
        reason="Within active backlog limit" if active_ok else f"{active_bl - max_active_bl} excess active backlog(s)",
        gap=float(max(0, active_bl - max_active_bl)),
    ))

    # 6. History backlogs
    hist_bl = int(student.get("history_backlogs", 0))
    max_hist_bl = int(policy.get("max_history_backlogs", 99))
    hist_ok = hist_bl <= max_hist_bl
    results.append(RuleResult(
        rule_name="History Backlogs",
        passed=hist_ok,
        actual=hist_bl,
        required=f"<= {max_hist_bl}",
        reason="Within history backlog limit" if hist_ok else f"{hist_bl - max_hist_bl} excess history backlog(s)",
        gap=float(max(0, hist_bl - max_hist_bl)),
    ))

    # 7. Coding assessment score
    coding = float(student.get("coding_score", 0.0))
    min_coding = float(policy.get("min_coding_score", 0.0))
    coding_gap = max(0.0, round(min_coding - coding, 1))
    results.append(RuleResult(
        rule_name="Coding Score",
        passed=coding >= min_coding,
        actual=coding,
        required=min_coding,
        reason="Meets coding cutoff" if coding >= min_coding else f"Short by {coding_gap:.1f} pts",
        gap=coding_gap,
    ))

    # 8. Attendance %
    attendance = float(student.get("attendance_pct", 0.0))
    min_att = float(policy.get("min_attendance_pct", 0.0))
    att_gap = max(0.0, round(min_att - attendance, 1))
    results.append(RuleResult(
        rule_name="Attendance %",
        passed=attendance >= min_att,
        actual=attendance,
        required=min_att,
        reason="Meets attendance cutoff" if attendance >= min_att else f"Short by {att_gap:.1f}%",
        gap=att_gap,
    ))

    # 9. Internships
    internships = int(student.get("internships", 0))
    min_internships = int(policy.get("min_internships", 0))
    intern_ok = internships >= min_internships
    results.append(RuleResult(
        rule_name="Internships",
        passed=intern_ok,
        actual=internships,
        required=f">= {min_internships}",
        reason="Meets internship requirement" if intern_ok else f"Needs {min_internships - internships} more internship(s)",
        gap=float(max(0, min_internships - internships)),
    ))

    # 10. Gap years
    gap_years = int(student.get("gap_years", 0))
    max_gap = int(policy.get("max_gap_years", 5))
    gap_ok = gap_years <= max_gap
    results.append(RuleResult(
        rule_name="Gap Years",
        passed=gap_ok,
        actual=gap_years,
        required=f"<= {max_gap}",
        reason="Within gap-year limit" if gap_ok else f"Exceeds gap-year limit by {gap_years - max_gap}",
        gap=float(max(0, gap_years - max_gap)),
    ))

    failed_rules = [r for r in results if not r.passed]
    eligible = len(failed_rules) == 0

    # Composite readiness score (0 - 100)
    weights = policy.get("weights", {
        "cgpa": 0.30, "coding": 0.30, "academics": 0.15, "internships": 0.15, "attendance": 0.10
    })
    cgpa_norm = min(100.0, (cgpa / 10.0) * 100.0)
    acad_norm = min(100.0, 0.5 * tenth + 0.5 * twelfth)
    intern_norm = min(100.0, internships * 40.0 + 20.0) if internships > 0 else 20.0
    backlog_penalty = min(35.0, active_bl * 15.0 + max(0, hist_bl - 2) * 3.0)

    readiness_score = (
        weights.get("cgpa", 0.30) * cgpa_norm
        + weights.get("coding", 0.30) * min(100.0, coding)
        + weights.get("academics", 0.15) * acad_norm
        + weights.get("internships", 0.15) * intern_norm
        + weights.get("attendance", 0.10) * min(100.0, attendance)
        - backlog_penalty
    )
    readiness_score = round(max(0.0, min(100.0, readiness_score)), 1)

    # Near-miss / waiver tier: only 1-2 numeric/backlog blockers and close to cutoffs
    near_miss = (not eligible) and (len(failed_rules) <= 2) and branch_ok and (cgpa_gap <= 0.5)

    return {
        "eligible": eligible,
        "near_miss": near_miss,
        "status": "ELIGIBLE" if eligible else ("NEAR-MISS" if near_miss else "INELIGIBLE"),
        "readiness_score": readiness_score,
        "failed_count": len(failed_rules),
        "failed_rules": [r.rule_name for r in failed_rules],
        "rule_results": results,
    }
