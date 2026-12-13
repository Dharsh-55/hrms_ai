import json
import frappe
from frappe.model.document import Document
from frappe.utils import now_datetime


class FederatedTrainingRun(Document):
	def start(self):
		"""Kick off (synchronously enqueued) federated simulation across
		participating branches. Raw employee data never leaves the branch -
		only aggregated model parameters are exchanged. See
		hrms_ai.federated.training for the actual FedAvg logic."""
		from hrms_ai.federated.training import run_federated_simulation

		if not self.participating_branches:
			frappe.throw("Add at least one participating branch before starting training.")

		self.status = "Running"
		self.started_at = now_datetime()
		self.save(ignore_permissions=True)
		frappe.db.commit()

		frappe.enqueue(
			"hrms_ai.federated.training.execute_training_run",
			queue="long",
			job_name=f"fedavg-{self.name}",
			training_run=self.name,
		)
