"""
Risk Engine: applies HR policy thresholds/business rules on top of the
raw ML prediction. This is deliberately separate from the model itself
so thresholds can be tuned without retraining (section 15).
"""

from hrms_ai.utils.configuration import get_config


def evaluate_risk(prediction: dict, warnings: list) -> dict:
	score = prediction["score"]
	confidence = prediction["confidence"]

	high_threshold = get_config("risk_high_threshold")
	medium_threshold = get_config("risk_medium_threshold")

	if score < high_threshold:
		risk_level = "High"
	elif score < medium_threshold:
		risk_level = "Medium"
	else:
		risk_level = "Low"

	reliability = "HIGH"
	if confidence < 60 or warnings:
		reliability = "LOW" if confidence < 50 or len(warnings) > 1 else "MEDIUM"

	return {
		"risk_level": risk_level,
		"reliability": reliability,
		"confidence": confidence,
		"data_quality_warnings": warnings,
	}
