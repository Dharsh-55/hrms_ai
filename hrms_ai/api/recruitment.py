import frappe
from frappe import _


def _check_access():
	user = frappe.session.user
	if user == "Administrator":
		return
	roles = frappe.get_roles(user)
	if {"System Manager", "HR Manager", "HR User", "AI Service User"} & set(roles):
		return
	frappe.throw(_("Not permitted."), frappe.PermissionError)


@frappe.whitelist()
def run_recruitment_analysis(job_applicant: str):
	_check_access()
	from hrms_ai.agents.recruitment_agent import RecruitmentAgent

	if not frappe.db.exists("Job Applicant", job_applicant):
		frappe.throw(_("Job Applicant not found."))

	agent = RecruitmentAgent()
	return agent.run(job_applicant)


def on_job_applicant_created(doc, method=None):
	"""Intentionally does not auto-score on insert - scoring requires a
	Job Opening with a real description; HR triggers it explicitly via UI."""
	pass
