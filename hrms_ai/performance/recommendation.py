"""
Recommendation Engine (Decision Support, NOT autonomous decision-making -
section 15/16/54). Produces AI Recommendation records that always
require human review; never triggers termination/promotion/salary
actions directly.
"""

from hrms_ai.utils.configuration import get_config


def build_recommendations(features: dict, prediction: dict, risk: dict, trend: dict) -> list:
	"""Return a list of recommendation dicts: type, priority, text, reason, impact."""
	min_conf = get_config("min_confidence_for_recommendation")
	recs = []

	if risk["reliability"] == "LOW" or prediction["confidence"] < min_conf:
		recs.append(
			{
				"recommendation_type": "Other",
				"priority": "Low",
				"recommendation": (
					"Insufficient reliable data for a confident automated recommendation. "
					"Recommend manual HR review before taking action."
				),
				"reason": "Low confidence / data quality warnings present.",
				"expected_impact": "Prevents acting on an unreliable prediction.",
			}
		)
		return recs

	if prediction["performance_class"] == "High":
		recs.append(
			{
				"recommendation_type": "Recognition",
				"priority": "Low",
				"recommendation": "Consider recognition and a development/growth opportunity.",
				"reason": "Consistently high predicted performance with adequate confidence.",
				"expected_impact": "Supports retention and continued high performance.",
			}
		)

	if (features.get("absence_frequency") or 0) > 10 and risk["risk_level"] in ("Medium", "High"):
		recs.append(
			{
				"recommendation_type": "Attendance Review",
				"priority": "High" if risk["risk_level"] == "High" else "Medium",
				"recommendation": "Recommend an HR discussion on attendance/workload.",
				"reason": "Elevated absenteeism is a significant negative contributing factor.",
				"expected_impact": "May reduce absenteeism-driven performance risk.",
			}
		)

	if (features.get("goal_completion") or 100) < 50 and risk["risk_level"] in ("Medium", "High"):
		recs.append(
			{
				"recommendation_type": "Training",
				"priority": "Medium",
				"recommendation": "Recommend targeted training aligned to unmet goals/KRAs.",
				"reason": "Low goal completion is contributing to predicted performance risk.",
				"expected_impact": "Expected to improve future goal completion and appraisal scores.",
			}
		)

	if (features.get("feedback_score") or 100) < 50:
		recs.append(
			{
				"recommendation_type": "Engagement Intervention",
				"priority": "Medium",
				"recommendation": "Recommend a feedback/engagement check-in with the employee.",
				"reason": "Low feedback score suggests potential engagement concerns.",
				"expected_impact": "May surface and address engagement issues early.",
			}
		)

	if trend.get("direction") == "Declining":
		recs.append(
			{
				"recommendation_type": "Workload Review",
				"priority": "Medium",
				"recommendation": "Recommend reviewing recent workload/context for a declining trend.",
				"reason": f"Performance trend is declining (delta {trend.get('delta')} vs recent history).",
				"expected_impact": "Early intervention on a negative trend before it compounds.",
			}
		)

	if not recs:
		recs.append(
			{
				"recommendation_type": "Other",
				"priority": "Low",
				"recommendation": "No specific intervention indicated at this time.",
				"reason": "No risk factors crossed configured thresholds.",
				"expected_impact": "N/A - informational only.",
			}
		)

	return recs
