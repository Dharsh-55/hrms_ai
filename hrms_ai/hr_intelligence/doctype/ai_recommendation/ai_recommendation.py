import frappe
from frappe.model.document import Document
from frappe.utils import add_days, nowdate


class AIRecommendation(Document):
	def after_insert(self):
		if self.assigned_to:
			self.create_todo()

	def create_todo(self):
		"""Turn the recommendation into an operational ToDo, per section 25."""
		if frappe.db.exists(
			"ToDo", {"reference_type": "AI Recommendation", "reference_name": self.name}
		):
			return

		todo = frappe.new_doc("ToDo")
		todo.allocated_to = self.assigned_to
		todo.reference_type = "AI Recommendation"
		todo.reference_name = self.name
		todo.description = f"AI Recommendation for {self.employee_name}: {self.recommendation}"
		todo.priority = self.priority if self.priority in ("Low", "Medium", "High") else "Medium"
		todo.date = self.due_date or add_days(nowdate(), 7)
		todo.insert(ignore_permissions=True)

	def on_update(self):
		# Keep linked ToDo status roughly in sync with recommendation status.
		todo_name = frappe.db.get_value(
			"ToDo", {"reference_type": "AI Recommendation", "reference_name": self.name}, "name"
		)
		if not todo_name:
			return
		status_map = {
			"Open": "Open",
			"In Progress": "Open",
			"Completed": "Closed",
			"Rejected": "Cancelled",
		}
		new_status = status_map.get(self.status)
		if new_status:
			frappe.db.set_value("ToDo", todo_name, "status", new_status)
