import frappe
from frappe.model.document import Document


class AIModelRegistry(Document):
	def validate(self):
		self.validate_single_active_per_type()

	def validate_single_active_per_type(self):
		"""Keep exactly one Active model per (model_type, branch) combination
		so the prediction pipeline has an unambiguous model to load."""
		if self.status != "Active":
			return

		filters = {
			"model_type": self.model_type,
			"status": "Active",
			"name": ["!=", self.name],
		}
		if self.global_or_local == "Local" and self.branch:
			filters["branch"] = self.branch
		else:
			filters["global_or_local"] = "Global"

		others = frappe.get_all("AI Model Registry", filters=filters, pluck="name")
		for other in others:
			frappe.db.set_value("AI Model Registry", other, "status", "Deprecated")
