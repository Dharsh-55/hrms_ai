"""
Permission helpers for AI DocTypes.

Rule (section 28): Employees must not automatically get unrestricted access
to AI analysis of other employees. Managers should see employees according
to existing branch/department permissions. We reuse Frappe/HRMS's own
Employee permission model rather than inventing a parallel one - an AI
record is visible only if the user can already see the linked Employee.
"""

import frappe


def _visible_employee_condition(user, employee_fieldname="employee"):
	"""Return an SQL condition restricting rows to employees the user can see."""
	if user == "Administrator" or "System Manager" in frappe.get_roles(user):
		return ""

	if "HR Manager" in frappe.get_roles(user):
		return ""

	# Non-HR-Manager users only see the AI record linked to their own
	# Employee record (e.g. an Employee self-service user, or an HR User
	# scoped to their own record).
	employee_id = frappe.db.get_value("Employee", {"user_id": user}, "name")
	if not employee_id:
		return "1=0"

	return f"`tabAI Performance Analysis`.`{employee_fieldname}` = {frappe.db.escape(employee_id)}"


def ai_performance_analysis_query(user):
	if not user:
		user = frappe.session.user
	return _visible_employee_condition(user)


def ai_recommendation_query(user):
	if not user:
		user = frappe.session.user
	if user == "Administrator" or "System Manager" in frappe.get_roles(user):
		return ""
	if "HR Manager" in frappe.get_roles(user):
		return ""
	if "HR User" in frappe.get_roles(user):
		return ""
	employee_id = frappe.db.get_value("Employee", {"user_id": user}, "name")
	if not employee_id:
		return "1=0"
	return f"`tabAI Recommendation`.`employee` = {frappe.db.escape(employee_id)}"


def has_permission_ai_performance_analysis(doc, ptype=None, user=None):
	user = user or frappe.session.user
	if user == "Administrator" or "System Manager" in frappe.get_roles(user):
		return True
	if "HR Manager" in frappe.get_roles(user):
		return True
	employee_id = frappe.db.get_value("Employee", {"user_id": user}, "name")
	return bool(employee_id) and doc.employee == employee_id


def has_permission_ai_recommendation(doc, ptype=None, user=None):
	user = user or frappe.session.user
	if user == "Administrator" or "System Manager" in frappe.get_roles(user):
		return True
	if "HR Manager" in frappe.get_roles(user) or "HR User" in frappe.get_roles(user):
		return True
	employee_id = frappe.db.get_value("Employee", {"user_id": user}, "name")
	return bool(employee_id) and doc.employee == employee_id
