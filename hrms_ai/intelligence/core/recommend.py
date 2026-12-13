"""Recommendation engine: turns risk-increasing SHAP drivers into HR actions."""

TEMPLATES = {
    "attendance_rate": ("Attendance", "Discuss attendance pattern",
                        "Hold a supportive 1:1 to understand reasons for reduced attendance "
                        "(workload, health, commute) and agree a 30-day attendance plan."),
    "absence_rate": ("Attendance", "Review unplanned absences",
                     "Review unplanned absences with the employee and reporting manager; check "
                     "whether leave policy awareness or flexible scheduling would help."),
    "half_day_rate": ("Attendance", "Review frequent half days",
                      "Check whether frequent half days indicate personal constraints; consider "
                      "agreed flexible hours instead of ad-hoc half days."),
    "late_entry_rate": ("Punctuality", "Address late entries",
                        "Share the late-entry trend, identify root cause (shift timing, commute) "
                        "and consider a shift-timing adjustment if justified."),
    "early_exit_rate": ("Punctuality", "Address early exits",
                        "Discuss early exits; verify whether workload distribution or personal "
                        "commitments require a formal flexible arrangement."),
    "average_working_hours": ("Engagement", "Review working hours and workload",
                              "Compare logged hours with role expectations; check task allocation "
                              "and whether the employee is under-utilised or disengaged."),
    "leave_utilization": ("Wellbeing", "Check leave usage and wellbeing",
                          "High leave usage: check wellbeing and workload; offer EAP/support "
                          "resources where appropriate. Do not penalise approved leave."),
    "goal_completion_rate": ("Performance", "Goal progress review",
                             "Schedule a goal check-in, break pending goals into milestones and "
                             "identify training or resources needed."),
    "performance_trend": ("Performance", "Address declining trend",
                          "Attendance has been declining month over month; schedule an early "
                          "check-in before it affects outcomes."),
}

GENERIC = {
    "Low Risk": ("Recognition", "Recognise consistent performance",
                 "Indicators are healthy. Consider recognition and discuss growth / "
                 "stretch goals in the next 1:1."),
    "Medium Risk": ("Performance", "Monitor and coach",
                    "Mixed indicators. Schedule a coaching conversation and re-run the analysis "
                    "next month."),
}


def generate(decision, explanation, max_items=3):
    risk = decision["risk_level"]
    priority = {"High Risk": "High", "Medium Risk": "Medium", "Low Risk": "Low"}[risk]
    recs = []
    if risk != "Low Risk":
        for f in (explanation or {}).get("risk_increasing", [])[:max_items]:
            t = TEMPLATES.get(f["feature"])
            if not t or f["imputed"]:
                continue
            cat, title, desc = t
            recs.append({"category": cat, "title": title, "priority": priority,
                         "driver_feature": f["feature"],
                         "description": f"{desc}\nEvidence: {f['label']} = {f['value_display']} "
                                        f"(typical {f['typical_display']}), SHAP {f['shap']:+.2f} toward High Risk."})
    if not recs and risk in GENERIC:
        cat, title, desc = GENERIC[risk]
        recs.append({"category": cat, "title": title, "priority": priority,
                     "driver_feature": None, "description": desc})
    if decision.get("requires_human_review"):
        recs.append({"category": "Governance", "title": "HR review of AI analysis",
                     "priority": priority, "driver_feature": None,
                     "description": "This analysis is flagged for human review ("
                                    + ("; ".join(decision.get("reasons") or ["high-risk output"]))
                                    + "). AI output is advisory only; HR retains decision authority."})
    return recs
