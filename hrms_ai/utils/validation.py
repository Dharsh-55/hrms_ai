"""
Data validation / quality gates (section 42-43).

The agent must not silently produce predictions from invalid or
insufficient data - it must return a clear, typed reason instead.
"""


class InsufficientDataError(Exception):
	"""Raised when there isn't enough reliable data to run a prediction."""


class ValidationError(Exception):
	"""Raised for malformed / out-of-range input."""


REQUIRED_SNAPSHOT_FIELDS = [
	"attendance_rate",
	"goal_completion",
	"kra_score",
	"appraisal_score",
]

MIN_TENURE_DAYS_FOR_CONFIDENT_PREDICTION = 30


def validate_feature_snapshot(features: dict) -> list:
	"""Return a list of human-readable warnings; raise if unusable."""
	warnings = []

	missing = [f for f in REQUIRED_SNAPSHOT_FIELDS if features.get(f) is None]
	if missing:
		raise InsufficientDataError(
			f"Insufficient historical performance information. Missing: {', '.join(missing)}"
		)

	for key in ("attendance_rate", "goal_completion", "leave_utilization"):
		val = features.get(key)
		if val is not None and not (0 <= val <= 100):
			raise ValidationError(f"'{key}' must be between 0 and 100, got {val}")

	tenure_days = features.get("tenure_days", 0) or 0
	if tenure_days < MIN_TENURE_DAYS_FOR_CONFIDENT_PREDICTION:
		warnings.append(
			"Employee has under 30 days of tenure - predictions will have reduced confidence."
		)

	return warnings
