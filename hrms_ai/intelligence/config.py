"""Central configuration for the HR Intelligence framework.

Pure Python: no Frappe import, so the core can be unit-tested outside bench.
"""

FEATURE_VERSION = "fv2"

# Default analysis window. This matches the populated HRMS snapshot period.
DEFAULT_PERIOD_START = "2026-04-01"
DEFAULT_PERIOD_END = "2026-09-30"

# Everything stored in Performance Feature Snapshot.
ALL_SNAPSHOT_FEATURES = [
    "attendance_rate", "absence_rate", "half_day_rate", "late_entry_rate",
    "early_exit_rate", "average_working_hours", "leave_utilization",
    "goal_completion_rate", "kra_score", "appraisal_score", "feedback_score",
    "performance_trend", "data_quality_score",
]

# Fields that are the appraisal outcome (or directly compose it).
# The target is derived from the appraisal score, so these are NEVER model inputs
# (target-leakage guard, Issue 3).
OUTCOME_FIELDS = ["kra_score", "appraisal_score", "feedback_score"]

# Model inputs: operational behaviour signals only.
MODEL_FEATURES = [
    "attendance_rate", "absence_rate", "half_day_rate", "late_entry_rate",
    "early_exit_rate", "average_working_hours", "leave_utilization",
    "goal_completion_rate", "performance_trend",
]

# goal_completion_rate leaks the target if the Appraisal Cycle computes KRA
# scores automatically from goal progress. The Frappe layer checks this and
# drops the feature when needed.
LEAKAGE_SENSITIVE = ["goal_completion_rate"]

# Classes, ordered from best to worst.
CLASSES = ["Low Risk", "Medium Risk", "High Risk"]

# Human-readable labels + direction ("higher_is_better" decides wording).
FEATURE_LABELS = {
    "attendance_rate": ("Attendance rate", True, "pct"),
    "absence_rate": ("Absence rate", False, "pct"),
    "half_day_rate": ("Half-day rate", False, "pct"),
    "late_entry_rate": ("Late-entry rate", False, "pct"),
    "early_exit_rate": ("Early-exit rate", False, "pct"),
    "average_working_hours": ("Average working hours", True, "hrs"),
    "leave_utilization": ("Leave utilisation", False, "pct"),
    "goal_completion_rate": ("Goal completion", True, "pct"),
    "performance_trend": ("Attendance trend (per month)", True, "pp"),
}

# Confidence thresholds.
CONF_HIGH_PROB = 0.70
CONF_LOW_PROB = 0.50
DQ_MIN_FOR_ML = 0.50       # below this the agent falls back to rules
DQ_GOOD = 0.80
OOD_Z = 3.0                # |z| above this marks a feature as out-of-distribution

# Rule-based baseline thresholds (kept as validation + fallback, Issue 2).
RULES = {
    "high": {"attendance_rate_lt": 0.85, "absence_rate_gt": 0.10, "late_entry_rate_gt": 0.30},
    "medium": {"attendance_rate_lt": 0.92, "absence_rate_gt": 0.05, "late_entry_rate_gt": 0.15},
}

# Model hyper-parameters.
MODEL_PARAMS = {"l2": 0.05, "lr": 0.3, "epochs": 400}
FL_PARAMS = {"rounds": 25, "local_epochs": 5, "lr": 0.3, "l2": 0.05,
             "clip_norm": None, "noise_std": 0.0, "seed": 42}
