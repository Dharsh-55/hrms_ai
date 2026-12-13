"""
Whitelisted Performance API (section 20-23).

Frappe UI -> frappe.call() -> @frappe.whitelist() -> Agent -> ML -> XAI
-> Recommendation -> Frappe DocTypes, with long-running work enqueued
as a background job so the Appraisal submit request doesn't block.
"""

import frappe
from frappe import _
from frappe.utils import nowdate

from hrms_ai.utils.configuration import get_config
from hrms_ai.utils.logging import log_error


def _check_ai_access(employee: str = None):
	"""Authorization gate every whitelisted method goes through - never
	trust client-side values, always re-check server-side (section 53)."""
	user = frappe.session.user
	if user == "Administrator":
		return
	roles = frappe.get_roles(user)
	if "System Manager" in roles or "HR Manager" in roles or "AI Service User" in roles:
		return
	if "HR User" in roles:
		return
	# Employee self-service: only allowed to trigger/view their own analysis.
	if employee:
		own_employee = frappe.db.get_value("Employee", {"user_id": user}, "name")
		if own_employee and own_employee == employee:
			return
	frappe.throw(_("You are not permitted to run or view AI performance analysis for this employee."), frappe.PermissionError)


@frappe.whitelist()
def run_performance_analysis(employee: str, appraisal: str = None):
	"""Delegate to hrms_ai.intelligence.api.analyze_employee."""
	_check_ai_access(employee)

	if not frappe.db.exists("Employee", employee):
		frappe.throw(_("Employee not found."))

	from hrms_ai.intelligence.api import analyze_employee
	return analyze_employee(employee, refresh_snapshot=1)


def execute_performance_analysis(employee: str, appraisal: str = None, requesting_user: str = None):
	"""Background worker entrypoint (not whitelisted - internal only)."""
	from hrms_ai.agents.performance_agent import PerformanceAgent

	try:
		if appraisal:
			frappe.db.set_value("Appraisal", appraisal, "ai_analysis_status", "Running")
			# frappe.db.commit() (removed per §4)

		agent = PerformanceAgent()
		result = agent.run(employee, appraisal=appraisal)

		frappe.publish_realtime(
			event="hrms_ai_analysis_complete",
			message={
				"employee": employee,
				"analysis": result["analysis"],
				"risk_level": result["risk"]["risk_level"],
				"performance_class": result["prediction"]["performance_class"],
			},
			user=requesting_user or frappe.session.user,
		)
	except Exception as e:
		log_error("Performance Agent API", frappe.get_traceback())
		if appraisal:
			frappe.db.set_value("Appraisal", appraisal, "ai_analysis_status", "Failed")
			# frappe.db.commit() (removed per §4)
		frappe.publish_realtime(
			event="hrms_ai_analysis_failed",
			message={"employee": employee, "error": str(e)},
			user=requesting_user or frappe.session.user,
		)


def on_appraisal_submit(doc, method=None):
	"""doc_events hook (section 20): submitting an Appraisal triggers the
	AI pipeline automatically, per the end-to-end test scenario."""
	try:
		run_performance_analysis(employee=doc.employee, appraisal=doc.name)
	except Exception:
		log_error("on_appraisal_submit", frappe.get_traceback())


@frappe.whitelist()
def get_performance_analysis(analysis: str):
	_check_ai_access()
	doc = frappe.get_doc("AI Performance Analysis", analysis)
	if not doc.has_permission("read"):
		frappe.throw(_("Not permitted."), frappe.PermissionError)
	return doc.as_dict()


@frappe.whitelist()
def get_employee_ai_summary(employee: str):
	_check_ai_access(employee)
	latest = frappe.get_all(
		"AI Performance Analysis",
		filters={"employee": employee, "status": "Completed"},
		fields=[
			"name", "analysis_date", "performance_score", "performance_class",
			"risk_level", "confidence", "model_version",
		],
		order_by="analysis_date desc",
		limit=1,
	)
	open_recs = frappe.get_all(
		"AI Recommendation",
		filters={"employee": employee, "status": ["in", ["Open", "In Progress"]]},
		fields=["name", "recommendation", "priority", "status"],
	)
	return {"latest_analysis": latest[0] if latest else None, "open_recommendations": open_recs}


@frappe.whitelist()
def get_employee_recommendations(employee: str):
	_check_ai_access(employee)
	return frappe.get_all(
		"AI Recommendation",
		filters={"employee": employee},
		fields=["name", "recommendation", "priority", "status", "recommendation_type", "due_date"],
		order_by="creation desc",
	)


def daily_performance_monitor():
	"""Scheduled: queue analysis for employees whose last analysis is stale
	or who have a newly submitted appraisal without one yet (section 23)."""
	batch_size = get_config("daily_monitor_batch_size")

	candidates = frappe.get_all(
		"Appraisal",
		filters={"docstatus": 1, "ai_performance_analysis": ["is", "not set"]},
		fields=["name", "employee"],
		limit=batch_size,
	)
	for c in candidates:
		try:
			run_performance_analysis(employee=c.employee, appraisal=c.name)
		except Exception:
			log_error("daily_performance_monitor", frappe.get_traceback())


def weekly_digest():
	"""Scheduled weekly summary email to HR Managers (section 26/27)."""
	hr_managers = frappe.get_all(
		"Has Role", filters={"role": "HR Manager", "parenttype": "User"}, pluck="parent"
	)
	recipients = [u for u in hr_managers if u not in ("Administrator", "Guest")]
	if not recipients:
		return

	high_risk_count = frappe.db.count("AI Performance Analysis", {"risk_level": "High"})
	open_recs = frappe.db.count("AI Recommendation", {"status": "Open"})

	try:
		frappe.sendmail(
			recipients=recipients,
			subject="HRMS AI - Weekly Performance Intelligence Digest",
			message=(
				f"<p>Weekly summary as of {nowdate()}:</p>"
				f"<ul><li>High risk employees (all-time flagged): {high_risk_count}</li>"
				f"<li>Open AI recommendations: {open_recs}</li></ul>"
				f"<p><a href='/app/hr-intelligence'>Open HR Intelligence workspace</a></p>"
			),
			now=False,
		)
	except Exception:
		log_error("weekly_digest", frappe.get_traceback())
