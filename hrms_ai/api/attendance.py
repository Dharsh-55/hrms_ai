import frappe
from frappe import _

from hrms_ai.utils.logging import log_error


def _check_access(employee: str = None):
	user = frappe.session.user
	if user == "Administrator":
		return
	roles = frappe.get_roles(user)
	if {"System Manager", "HR Manager", "HR User", "AI Service User"} & set(roles):
		return
	if employee:
		own = frappe.db.get_value("Employee", {"user_id": user}, "name")
		if own and own == employee:
			return
	frappe.throw(_("Not permitted."), frappe.PermissionError)


@frappe.whitelist()
def run_attendance_analysis(employee: str):
	_check_access(employee)
	from hrms_ai.agents.attendance_agent import AttendanceAgent

	if not frappe.db.exists("Employee", employee):
		frappe.throw(_("Employee not found."))

	agent = AttendanceAgent()
	return agent.run(employee)


def on_checkin_created(doc, method=None):
	"""Lightweight hook - does not run the full agent per checkin (too
	expensive); the daily scheduler handles batch attendance monitoring."""
	pass


def daily_attendance_monitor():
	"""Scheduled: flag employees whose absence frequency looks high over
	the trailing window, without running an expensive analysis per employee."""
	from hrms_ai.services import frappe_data

	employees = frappe.get_all("Employee", filters={"status": "Active"}, pluck="name", limit_page_length=200)
	for emp in employees:
		try:
			stats = frappe_data.get_attendance_stats(emp)
			if (stats.get("absence_frequency") or 0) > 20:
				frappe.db.set_value("Employee", emp, "latest_risk_level", "High")
		except Exception:
			log_error("daily_attendance_monitor", frappe.get_traceback())
	# frappe.db.commit() (removed per §4)
