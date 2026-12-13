"""
Shared feature-order specification.

Deliberately has ZERO dependency on frappe, so that pure ML modules
(models/predictor.py, models/trainer.py, explainability/*) can be
unit-tested in isolation without a live Frappe site - only
hrms_ai/performance/feature_engineering.py (which actually reads live
HR data) depends on frappe.
"""

FEATURE_ORDER = [
	"attendance_rate",
	"absence_frequency",
	"late_checkins",
	"leave_frequency",
	"leave_utilization",
	"goal_completion",
	"kra_score",
	"appraisal_score",
	"feedback_score",
	"tenure_years",
]
