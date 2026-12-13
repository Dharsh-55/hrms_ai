"""
Base Agent: common lifecycle (start/complete/fail an AI Analysis Run)
shared by all specialized agents, for traceability/auditability
(section 44 / AI Analysis Run).
"""

import json
import frappe
from frappe.utils import now_datetime

from hrms_ai.utils.logging import log_agent_event, log_error


class BaseAgent:
	agent_name = "Base Agent"

	def start_run(self, employee: str = None, scope: str = "Single Employee") -> str:
		run = frappe.new_doc("AI Analysis Run")
		run.agent = self.agent_name
		run.employee = employee
		run.scope = scope
		run.started_at = now_datetime()
		run.output_status = "Pending"
		run.insert(ignore_permissions=True)
		frappe.db.commit()
		log_agent_event(self.agent_name, "run_started", {"employee": employee, "run": run.name})
		return run.name

	def complete_run(self, run_name: str, model_version: str = None, confidence: float = None, metadata: dict = None):
		frappe.db.set_value(
			"AI Analysis Run",
			run_name,
			{
				"completed_at": now_datetime(),
				"output_status": "Success",
				"model_version": model_version,
				"confidence": confidence,
				"execution_metadata": json.dumps(metadata or {}, default=str),
			},
		)
		frappe.db.commit()
		log_agent_event(self.agent_name, "run_completed", {"run": run_name, "confidence": confidence})

	def fail_run(self, run_name: str, error: str):
		frappe.db.set_value(
			"AI Analysis Run",
			run_name,
			{"completed_at": now_datetime(), "output_status": "Failed", "error": str(error)[:1000]},
		)
		frappe.db.commit()
		log_error(self.agent_name, error)
