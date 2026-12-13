"""
Feature Engineering: Frappe HR raw data -> model-ready feature vector.

Pipeline per section 42: access -> validate -> clean -> engineer -> snapshot.
"""

import json
import frappe
from frappe.utils import flt, nowdate

from hrms_ai.services import frappe_data
from hrms_ai.utils.validation import validate_feature_snapshot, InsufficientDataError
from hrms_ai.utils.logging import log_agent_event
from hrms_ai.utils.feature_spec import FEATURE_ORDER  # noqa: F401 - re-exported for backward compat


def build_feature_vector(employee: str) -> dict:
	"""Pull live data, clean it, and return an engineered feature dict.
	Raises InsufficientDataError if there isn't enough reliable data."""
	emp = frappe_data.get_employee(employee)
	attendance = frappe_data.get_attendance_stats(employee)
	leave = frappe_data.get_leave_stats(employee)
	appraisal = frappe_data.get_latest_appraisal(employee)
	feedback_score = frappe_data.get_feedback_score(employee)
	tenure_years, tenure_days = frappe_data.get_tenure_years(emp)

	features = {
		"attendance_rate": attendance.get("attendance_rate"),
		"absence_frequency": attendance.get("absence_frequency"),
		"late_checkins": attendance.get("late_checkins") or 0,
		"leave_frequency": leave.get("leave_frequency") or 0,
		"leave_utilization": leave.get("leave_utilization"),
		"goal_completion": appraisal.get("goal_completion"),
		"kra_score": appraisal.get("kra_score"),
		"appraisal_score": appraisal.get("appraisal_score"),
		"feedback_score": feedback_score,
		"tenure_years": tenure_years,
		"tenure_days": tenure_days,
	}

	# Cleaning: fill genuinely optional signals with neutral defaults,
	# but let validate_feature_snapshot() raise if a REQUIRED field is missing
	# (data leakage / fabrication is not acceptable here).
	if features["feedback_score"] is None:
		features["feedback_score"] = features.get("appraisal_score") or 50.0
	if features["leave_utilization"] is None:
		features["leave_utilization"] = 0.0
	if features["absence_frequency"] is None:
		features["absence_frequency"] = 0.0

	warnings = validate_feature_snapshot(features)

	log_agent_event(
		"Performance Agent",
		"feature_vector_built",
		{"employee": employee},
	)

	return {"features": features, "warnings": warnings, "appraisal": appraisal.get("appraisal")}


def as_ordered_vector(features: dict) -> list:
	"""Return features as a fixed-order numeric list for the model."""
	return [flt(features.get(f) or 0) for f in FEATURE_ORDER]


def save_snapshot(employee: str, features: dict) -> str:
	"""Persist a Performance Feature Snapshot record (traceability)."""
	doc = frappe.new_doc("Performance Feature Snapshot")
	doc.employee = employee
	doc.snapshot_date = nowdate()
	doc.tenure_years = features.get("tenure_years")
	doc.experience_years = features.get("tenure_years")
	doc.attendance_rate = features.get("attendance_rate")
	doc.absence_frequency = features.get("absence_frequency")
	doc.late_checkins = features.get("late_checkins")
	doc.leave_frequency = features.get("leave_frequency")
	doc.leave_utilization = features.get("leave_utilization")
	doc.goal_completion = features.get("goal_completion")
	doc.kra_score = features.get("kra_score")
	doc.appraisal_score = features.get("appraisal_score")
	doc.feedback_score = features.get("feedback_score")
	doc.raw_feature_json = json.dumps(features, default=str)
	doc.insert(ignore_permissions=True)
	return doc.name
