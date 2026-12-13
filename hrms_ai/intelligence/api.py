"""Whitelisted endpoints used by forms and the HR Intelligence dashboard."""
import json

import frappe

ROLES = ("HR Manager", "System Manager")


def _guard():
    frappe.only_for(ROLES)


@frappe.whitelist()
def analyze_employee(employee, period_start=None, period_end=None, refresh_snapshot=0):
    _guard()
    from .agents.performance import PerformanceAgent
    return PerformanceAgent(period_start, period_end).analyse(employee, reuse_snapshot=not int(refresh_snapshot))


@frappe.whitelist()
def analyze_all(period_start=None, period_end=None):
    _guard()
    job = frappe.enqueue("hrms_ai.intelligence.orchestrator.run_full_cycle", queue="long", timeout=3600,
                         period_start=period_start, period_end=period_end)
    return {"queued": True, "job_id": getattr(job, "id", None)}


@frappe.whitelist()
def run_attendance_agent(period_start=None, period_end=None):
    _guard()
    from .agents.attendance import AttendanceAgent
    r = AttendanceAgent(period_start, period_end).run()
    return {"run": r["run"], "alerts": sum(len(x["alerts"]) for x in r["results"])}


@frappe.whitelist()
def rank_applicants(job_opening):
    _guard()
    from .agents.recruitment import RecruitmentAgent
    return RecruitmentAgent().rank_opening(job_opening)


@frappe.whitelist()
def train_federated(rounds=25, local_epochs=5, noise_std=0.0):
    _guard()
    from .training import train_federated as t
    return t(rounds=rounds, local_epochs=local_epochs, noise_std=noise_std)


@frappe.whitelist()
def review_analysis(analysis, review_status, notes=None):
    """HR records its own decision; AI output is never auto-applied."""
    _guard()
    frappe.db.set_value("AI Performance Analysis", analysis,
                        {"review_status": review_status, "hr_decision_notes": notes,
                         "reviewed_by": frappe.session.user})
    return "ok"


def _latest_analyses():
    rows = frappe.db.sql("""
        select a.name, a.employee, a.employee_name, a.risk_level, a.confidence_level,
               a.probability_high, a.requires_human_review, a.review_status, a.method, a.analysis_date,
               s.branch, s.department
        from `tabAI Performance Analysis` a
        left join `tabPerformance Feature Snapshot` s on s.name = a.feature_snapshot
        where a.creation = (select max(b.creation) from `tabAI Performance Analysis` b
                            where b.employee = a.employee)
        order by a.probability_high desc""", as_dict=True)
    return rows


@frappe.whitelist()
def dashboard_data():
    frappe.only_for(ROLES + ("HR User",))
    latest = _latest_analyses()
    dist = {"Low Risk": 0, "Medium Risk": 0, "High Risk": 0}
    for r in latest:
        if r.risk_level in dist:
            dist[r.risk_level] += 1
    by_dept = {}
    for r in latest:
        d = by_dept.setdefault(r.department or "Unassigned", {"Low Risk": 0, "Medium Risk": 0, "High Risk": 0})
        if r.risk_level in d:
            d[r.risk_level] += 1
    att = frappe.db.sql("""
        select date_format(attendance_date, '%Y-%m') m,
               sum(status in ('Present','Work From Home')) present, sum(status='Absent') absent,
               sum(status='Half Day') half_day, sum(status='On Leave') on_leave, sum(late_entry) late
        from `tabAttendance` where docstatus < 2 group by m order by m""", as_dict=True)
    leave = frappe.db.sql("""
        select date_format(from_date, '%Y-%m') m, sum(total_leave_days) days
        from `tabLeave Application` where docstatus < 2 and status='Approved' group by m order by m""", as_dict=True)
    recs = frappe.db.sql("""select status, priority, count(*) n from `tabAI Recommendation`
                            group by status, priority""", as_dict=True)
    model = frappe.get_all("AI Model Registry", filters={"is_active": 1},
                           fields=["name", "version", "training_mode", "test_accuracy", "test_macro_f1",
                                   "training_history", "global_importance", "metrics_json", "n_clients",
                                   "rounds", "trained_on"], limit=1)
    m = model[0] if model else None
    if m:
        for k in ("training_history", "global_importance", "metrics_json"):
            try:
                m[k] = json.loads(m[k] or "null")
            except Exception:
                m[k] = None
    versions = frappe.get_all("AI Model Registry", fields=["name", "version", "training_mode", "test_accuracy",
                                                           "test_macro_f1", "is_active", "trained_on"],
                              order_by="creation desc", limit=10)
    runs = frappe.get_all("AI Analysis Run", fields=["name", "agent", "status", "records_processed",
                                                     "records_failed", "started_on"],
                          order_by="creation desc", limit=8)
    kpis = {
        "employees": frappe.db.count("Employee", {"status": "Active"}),
        "analysed": len(latest), "high_risk": dist["High Risk"],
        "pending_review": sum(1 for r in latest if r.requires_human_review and r.review_status == "Pending Review"),
        "open_recs": frappe.db.count("AI Recommendation", {"status": ["in", ["Open", "In Progress"]]}),
    }
    return {"kpis": kpis, "distribution": dist, "by_department": by_dept, "attendance": att,
            "leave": leave, "recommendations": recs, "model": m, "versions": versions, "runs": runs,
            "employees": latest[:50]}


@frappe.whitelist()
def employee_analysis(employee):
    frappe.only_for(ROLES + ("HR User",))
    names = frappe.get_all("AI Performance Analysis", filters={"employee": employee}, pluck="name",
                           order_by="creation desc", limit=1)
    if not names:
        return None
    a = frappe.get_doc("AI Performance Analysis", names[0]).as_dict()
    for k in ("top_factors_json", "shap_json"):
        try:
            a[k] = json.loads(a.get(k) or "null")
        except Exception:
            pass
    a["recommendations"] = frappe.get_all("AI Recommendation", filters={"analysis": a.name},
                                          fields=["name", "title", "priority", "status", "category"])
    a["history"] = frappe.get_all("AI Performance Analysis", filters={"employee": employee},
                                  fields=["name", "analysis_date", "risk_level", "probability_high", "model_version"],
                                  order_by="creation asc")
    return a
