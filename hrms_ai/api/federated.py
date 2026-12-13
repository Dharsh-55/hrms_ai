import frappe
from frappe import _
from frappe.utils import now_datetime


def _check_access():
	user = frappe.session.user
	if user == "Administrator":
		return
	roles = frappe.get_roles(user)
	if {"System Manager", "HR Manager"} & set(roles):
		return
	frappe.throw(_("Only HR Manager or System Manager can start federated training."), frappe.PermissionError)


@frappe.whitelist()
def start_federated_training(branches: list, rounds: int = 3):
	"""Create + enqueue a Federated Training Run across the given branches."""
	_check_access()

	if isinstance(branches, str):
		import json

		branches = json.loads(branches)

	if not branches:
		frappe.throw(_("Select at least one participating branch."))

	doc = frappe.new_doc("Federated Training Run")
	doc.round_count = rounds
	doc.aggregation_strategy = "FedAvg"
	for b in branches:
		doc.append("participating_branches", {"branch": b, "status": "Pending"})
	doc.insert(ignore_permissions=True)
	# frappe.db.commit() (removed per §4)

	doc.start()
	return {"training_run": doc.name, "status": "started"}


@frappe.whitelist()
def get_training_run_status(training_run: str):
	_check_access()
	doc = frappe.get_doc("Federated Training Run", training_run)
	return doc.as_dict()
