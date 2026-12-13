"""Idempotent schema setup.

* If a project DocType already exists (your earlier implementation), only the
  MISSING fields are added as Custom Fields - nothing is deleted or renamed.
* If it does not exist, it is created as a custom DocType.
* Standard HRMS DocTypes (Job Opening, Job Applicant) are extended with
  Custom Fields, never modified in core.

Run:  bench --site <site> execute hrms_ai.intelligence.frappe_io.schema.ensure_schema
"""
import frappe
from frappe.custom.doctype.custom_field.custom_field import create_custom_fields

RISK = "\nLow Risk\nMedium Risk\nHigh Risk"
PERMS = [
    {"role": "System Manager", "read": 1, "write": 1, "create": 1, "delete": 1, "report": 1, "export": 1},
    {"role": "HR Manager", "read": 1, "write": 1, "create": 1, "delete": 1, "report": 1, "export": 1},
    {"role": "HR User", "read": 1, "report": 1},
]


def F(fieldname, fieldtype, label=None, **kw):
    d = {"fieldname": fieldname, "fieldtype": fieldtype,
         "label": label or fieldname.replace("_", " ").title()}
    d.update(kw)
    return d


FEATURE_FIELDS = [F(f, "Float", precision="4") for f in (
    "attendance_rate", "absence_rate", "half_day_rate", "late_entry_rate", "early_exit_rate",
    "average_working_hours", "leave_utilization", "goal_completion_rate", "kra_score",
    "appraisal_score", "feedback_score", "performance_trend", "data_quality_score")]

DOCTYPES = {
    "AI Model Registry": {
        "autoname": "format:MODEL-{model_name}-{version}", "title_field": "model_name",
        "fields": [
            F("model_name", "Data", reqd=1, in_list_view=1), F("version", "Data", reqd=1, in_list_view=1),
            F("algorithm", "Data"), F("training_mode", "Select", options="\nFederated (FedAvg)\nCentralised\nLocal", in_list_view=1),
            F("is_active", "Check", in_list_view=1), F("status", "Select", options="\nActive\nArchived"),
            F("trained_on", "Datetime"), F("training_rows", "Int"), F("n_clients", "Int"), F("rounds", "Int"),
            F("test_accuracy", "Float", precision="4", in_list_view=1), F("test_macro_f1", "Float", precision="4"),
            F("features", "Small Text"), F("target_definition", "Small Text"),
            F("metrics_json", "Long Text"), F("training_history", "Long Text"),
            F("global_importance", "Long Text"), F("model_json", "Long Text"), F("notes", "Small Text"),
        ]},
    "AI Analysis Run": {
        "autoname": "format:RUN-{YYYY}-{#####}",
        "fields": [
            F("agent", "Select", options="\nPerformance Agent\nAttendance Agent\nRecruitment Agent\nFederated Training", in_list_view=1),
            F("status", "Select", options="\nRunning\nCompleted\nFailed\nPartially Completed", in_list_view=1),
            F("triggered_by", "Link", options="User"), F("started_on", "Datetime"), F("finished_on", "Datetime"),
            F("records_processed", "Int", in_list_view=1), F("records_failed", "Int"),
            F("model", "Link", options="AI Model Registry"), F("parameters", "Small Text"),
            F("log", "Long Text"), F("error", "Long Text"),
        ]},
    "Performance Feature Snapshot": {
        "autoname": "format:PFS-{YYYY}-{#####}", "title_field": "employee_name",
        "fields": [
            F("employee", "Link", options="Employee", reqd=1, in_list_view=1), F("employee_name", "Data", in_list_view=1),
            F("branch", "Link", options="Branch"), F("department", "Link", options="Department"),
            F("period_start", "Date"), F("period_end", "Date"), F("feature_version", "Data"),
            F("analysis_run", "Link", options="AI Analysis Run"),
        ] + FEATURE_FIELDS + [F("performance_trend_score", "Float", "Performance Trend Score (pp/month)", precision="4"),
                                F("source_counts", "Small Text")]},
    "AI Performance Analysis": {
        "autoname": "format:AIPA-{YYYY}-{#####}", "title_field": "employee_name",
        "fields": [
            F("employee", "Link", options="Employee", reqd=1, in_list_view=1), F("employee_name", "Data", in_list_view=1),
            F("analysis_date", "Datetime"), F("feature_snapshot", "Link", options="Performance Feature Snapshot"),
            F("analysis_run", "Link", options="AI Analysis Run"), F("model", "Link", options="AI Model Registry"),
            F("model_version", "Data"), F("method", "Select", options="\nML Model\nRule-based fallback"),
            F("sb_result", "Section Break", "Result"),
            F("risk_level", "Select", options=RISK, in_list_view=1, in_standard_filter=1),
            F("rule_based_risk", "Select", options=RISK), F("agreement", "Check", "ML and rule baseline agree"),
            F("probability_low", "Float", precision="4"), F("probability_medium", "Float", precision="4"),
            F("probability_high", "Float", precision="4"),
            F("confidence_level", "Select", options="\nHigh\nMedium\nLow", in_list_view=1),
            F("confidence_score", "Float", precision="4"), F("data_quality_score", "Float", precision="4"),
            F("requires_human_review", "Check", in_standard_filter=1),
            F("sb_xai", "Section Break", "Explanation"), F("explanation", "Text"),
            F("top_factors_json", "Long Text"), F("shap_json", "Long Text"),
            F("sb_review", "Section Break", "HR Review"),
            F("review_status", "Select", options="\nPending Review\nReviewed\nOverridden", in_standard_filter=1),
            F("hr_decision_notes", "Small Text"), F("reviewed_by", "Link", options="User"),
        ]},
    "AI Recommendation": {
        "autoname": "format:AIREC-{YYYY}-{#####}", "title_field": "title",
        "fields": [
            F("employee", "Link", options="Employee", in_list_view=1), F("employee_name", "Data"),
            F("analysis", "Link", options="AI Performance Analysis"),
            F("source_agent", "Select", options="\nPerformance Agent\nAttendance Agent\nRecruitment Agent", in_standard_filter=1),
            F("category", "Data"), F("title", "Data", in_list_view=1),
            F("priority", "Select", options="\nHigh\nMedium\nLow", in_list_view=1, in_standard_filter=1),
            F("status", "Select", options="\nOpen\nIn Progress\nCompleted\nDismissed", in_list_view=1, in_standard_filter=1),
            F("assigned_to", "Link", options="User"), F("due_date", "Date"),
            F("driver_feature", "Data"), F("description", "Text"), F("review_notes", "Small Text"),
        ]},
}

STANDARD_EXTENSIONS = {
    "Job Opening": [
        dict(fieldname="ai_section", fieldtype="Section Break", label="AI Recruitment", insert_after="description"),
        dict(fieldname="ai_required_skills", fieldtype="Small Text", label="AI Required Skills (comma separated)", insert_after="ai_section"),
        dict(fieldname="ai_min_experience", fieldtype="Float", label="AI Minimum Experience (years)", insert_after="ai_required_skills"),
    ],
    "Job Applicant": [
        dict(fieldname="ai_section", fieldtype="Section Break", label="AI Screening", insert_after="cover_letter"),
        dict(fieldname="ai_skills", fieldtype="Small Text", label="Skills", insert_after="ai_section"),
        dict(fieldname="ai_experience_years", fieldtype="Float", label="Experience (years)", insert_after="ai_skills"),
        dict(fieldname="ai_match_score", fieldtype="Float", label="AI Match Score", precision="1", insert_after="ai_experience_years", read_only=1, in_list_view=1),
        dict(fieldname="ai_rank", fieldtype="Int", label="AI Rank", insert_after="ai_match_score", read_only=1),
        dict(fieldname="ai_match_summary", fieldtype="Small Text", label="AI Match Summary", insert_after="ai_rank", read_only=1),
    ],
}


def _module():
    mods = frappe.get_all("Module Def", filters={"app_name": "hrms_ai"}, pluck="name")
    return mods[0] if mods else "Custom"


def ensure_doctype(name, spec, report):
    if frappe.db.exists("DocType", name):
        meta = frappe.get_meta(name)
        missing = [f for f in spec["fields"] if not meta.has_field(f["fieldname"])
                   and f["fieldtype"] != "Section Break"]
        if missing:
            prev = meta.fields[-1].fieldname if meta.fields else None
            cf = []
            for f in missing:
                f = dict(f)
                f.pop("reqd", None)  # never make new fields mandatory on existing data
                f["insert_after"] = prev
                prev = f["fieldname"]
                cf.append(f)
            create_custom_fields({name: cf}, update=True)
        report[name] = f"exists; added {len(missing)} field(s): " + ", ".join(m["fieldname"] for m in missing)
        return
    doc = frappe.get_doc({
        "doctype": "DocType", "name": name, "module": _module(), "custom": 1,
        "autoname": spec["autoname"], "naming_rule": "Expression",
        "title_field": spec.get("title_field"), "track_changes": 1, "sort_field": "creation",
        "sort_order": "DESC", "fields": spec["fields"], "permissions": PERMS,
    })
    doc.insert(ignore_permissions=True)
    report[name] = "created"


def ensure_client_script(report):
    """doctype_js hooks are not loaded for custom DocTypes, so the SHAP chart and
    HR-review buttons on AI Performance Analysis are installed as a Client Script."""
    import os
    path = frappe.get_app_path("hrms_ai", "public", "js", "ai_performance_analysis.js")
    if not os.path.exists(path):
        return
    script = open(path).read()
    name = "HR Intelligence - AI Performance Analysis"
    if frappe.db.exists("Client Script", name):
        frappe.db.set_value("Client Script", name, {"script": script, "enabled": 1})
    else:
        frappe.get_doc({"doctype": "Client Script", "name": name, "__newname": name,
                        "dt": "AI Performance Analysis", "view": "Form", "enabled": 1,
                        "script": script}).insert(ignore_permissions=True)
    report["Client Script"] = name


def ensure_schema():
    report = {}
    # order matters: link targets first
    for name in ("AI Model Registry", "AI Analysis Run", "Performance Feature Snapshot",
                 "AI Performance Analysis", "AI Recommendation"):
        ensure_doctype(name, DOCTYPES[name], report)
    for dt, fields in STANDARD_EXTENSIONS.items():
        if frappe.db.exists("DocType", dt):
            create_custom_fields({dt: fields}, update=True)
            report[dt] = "custom fields ensured"
    ensure_client_script(report)
    frappe.clear_cache()
    for k, v in report.items():
        print(f"{k}: {v}")
    return report
