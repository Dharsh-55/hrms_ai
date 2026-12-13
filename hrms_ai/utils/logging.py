"""
Centralised, privacy-conscious logging for the HRMS AI app.

Per section 44: log agent execution, predictions, model versions, errors -
but never raw sensitive employee fields (salary, personal contact info, etc).
"""

import frappe


SAFE_KEYS = {
	"employee", "agent", "model", "model_version", "status", "risk_level",
	"performance_class", "confidence", "run", "branch", "round",
}


def _sanitize(data: dict) -> dict:
	if not isinstance(data, dict):
		return {"value": str(data)}
	return {k: v for k, v in data.items() if k in SAFE_KEYS}


def log_agent_event(agent: str, event: str, data: dict = None):
	payload = _sanitize(data or {})
	payload["event"] = event
	frappe.logger("hrms_ai").info(f"[{agent}] {event} | {payload}")


def log_error(agent: str, message: str):
	frappe.log_error(message=message, title=f"hrms_ai:{agent}")
	frappe.logger("hrms_ai").error(f"[{agent}] ERROR | {message[:500]}")
