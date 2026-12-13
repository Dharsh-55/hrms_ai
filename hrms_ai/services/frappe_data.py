"""
Data Access layer: the only place in the app that reads raw Frappe HR
data directly. Everything downstream (feature engineering, agents,
models) consumes structured dicts from here rather than querying
DocTypes ad-hoc, so the "USE" layer stays cleanly separated from AI logic.
"""

import frappe
from frappe.utils import getdate, date_diff, flt, nowdate


def get_employee(employee: str) -> dict:
	if not frappe.db.exists("Employee", employee):
		frappe.throw(f"No employee found: {employee}")
	return frappe.get_doc("Employee", employee).as_dict()


def get_attendance_stats(employee: str, from_date=None, to_date=None) -> dict:
	"""Attendance Rate / Absence Frequency / Late Check-ins over a window."""
	to_date = to_date or nowdate()
	from_date = from_date or frappe.utils.add_months(to_date, -6)

	records = frappe.get_all(
		"Attendance",
		filters={
			"employee": employee,
			"attendance_date": ["between", [from_date, to_date]],
			"docstatus": 1,
		},
		fields=["status"],
	)
	total = len(records)
	present = len([r for r in records if r.status in ("Present", "Work From Home")])
	absent = len([r for r in records if r.status == "Absent"])

	attendance_rate = (present / total * 100) if total else None
	absence_frequency = (absent / total * 100) if total else None

	late_checkins = frappe.db.count(
		"Employee Checkin",
		filters={
			"employee": employee,
			"time": ["between", [from_date, to_date]],
			"log_type": "IN",
		},
	)

	return {
		"attendance_rate": flt(attendance_rate, 2) if attendance_rate is not None else None,
		"absence_frequency": flt(absence_frequency, 2) if absence_frequency is not None else None,
		"late_checkins": late_checkins,
		"total_attendance_records": total,
	}


def get_leave_stats(employee: str, from_date=None, to_date=None) -> dict:
	to_date = to_date or nowdate()
	from_date = from_date or frappe.utils.add_months(to_date, -6)

	applications = frappe.get_all(
		"Leave Application",
		filters={
			"employee": employee,
			"from_date": [">=", from_date],
			"to_date": ["<=", to_date],
			"docstatus": 1,
			"status": "Approved",
		},
		fields=["total_leave_days"],
	)
	leave_frequency = len(applications)
	total_days_taken = sum(flt(a.total_leave_days) for a in applications)

	allocations = frappe.get_all(
		"Leave Allocation",
		filters={"employee": employee, "docstatus": 1},
		fields=["total_leaves_allocated"],
	)
	total_allocated = sum(flt(a.total_leaves_allocated) for a in allocations)

	leave_utilization = (total_days_taken / total_allocated * 100) if total_allocated else None

	return {
		"leave_frequency": leave_frequency,
		"leave_utilization": flt(leave_utilization, 2) if leave_utilization is not None else None,
	}


def get_latest_appraisal(employee: str) -> dict:
	name = frappe.db.get_value(
		"Appraisal",
		{"employee": employee, "docstatus": 1},
		"name",
		order_by="end_date desc",
	)
	if not name:
		return {}
	appraisal = frappe.get_doc("Appraisal", name)

	goals = getattr(appraisal, "appraisal_kra", None) or []
	goal_scores = [flt(g.get("score") if isinstance(g, dict) else getattr(g, "score", 0)) for g in goals]
	kra_score = (sum(goal_scores) / len(goal_scores)) if goal_scores else None

	return {
		"appraisal": appraisal.name,
		"appraisal_score": flt(getattr(appraisal, "final_score", None) or 0, 2) or None,
		"kra_score": flt(kra_score, 2) if kra_score is not None else None,
		"goal_completion": flt(getattr(appraisal, "final_score", None) or 0, 2) or None,
	}


def get_feedback_score(employee: str) -> float:
	"""Average score across Employee Performance Feedback, if the DocType
	and records exist on this site (feature is HRMS-version dependent)."""
	if not frappe.db.exists("DocType", "Employee Performance Feedback"):
		return None
	rows = frappe.get_all(
		"Employee Performance Feedback",
		filters={"employee": employee, "docstatus": 1},
		fields=["total_score"],
		limit=10,
		order_by="creation desc",
	)
	scores = [flt(r.total_score) for r in rows if r.total_score is not None]
	return flt(sum(scores) / len(scores), 2) if scores else None


def get_tenure_years(employee_doc: dict) -> float:
	date_of_joining = employee_doc.get("date_of_joining")
	if not date_of_joining:
		return 0.0
	days = date_diff(nowdate(), getdate(date_of_joining))
	return round(days / 365.0, 2), days


def get_active_model(model_type: str, branch: str = None):
	"""Fetch the currently Active AI Model Registry entry for a model type,
	preferring a branch-local model, falling back to a Global one."""
	filters = {"model_type": model_type, "status": "Active"}
	if branch:
		local = frappe.db.get_value(
			"AI Model Registry", {**filters, "branch": branch, "global_or_local": "Local"}, "name"
		)
		if local:
			return frappe.get_doc("AI Model Registry", local)

	global_name = frappe.db.get_value(
		"AI Model Registry", {**filters, "global_or_local": "Global"}, "name"
	)
	if global_name:
		return frappe.get_doc("AI Model Registry", global_name)

	any_active = frappe.db.get_value("AI Model Registry", filters, "name")
	if any_active:
		return frappe.get_doc("AI Model Registry", any_active)

	return None
