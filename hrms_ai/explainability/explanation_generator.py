"""
Converts raw feature contributions into the human-readable explanation
format required by section 12 - not just a SHAP graph, but readable text.
"""

FEATURE_LABELS = {
	"attendance_rate": "attendance rate",
	"absence_frequency": "absenteeism",
	"late_checkins": "late check-ins",
	"leave_frequency": "leave frequency",
	"leave_utilization": "leave utilization",
	"goal_completion": "goal completion",
	"kra_score": "KRA score",
	"appraisal_score": "previous appraisal score",
	"feedback_score": "feedback score",
	"tenure_years": "tenure",
}


def top_factors(contributions: dict, n: int = 3):
	items = sorted(contributions.items(), key=lambda kv: kv[1], reverse=True)
	positive = [(FEATURE_LABELS.get(k, k), v) for k, v in items if v > 0][:n]
	negative = [(FEATURE_LABELS.get(k, k), v) for k, v in sorted(items, key=lambda kv: kv[1])[: n] if v < 0]
	return positive, negative


def build_explanation(prediction: dict, contributions: dict, method: str) -> dict:
	positive, negative = top_factors(contributions)

	pos_text = ", ".join(name for name, _ in positive) or "no strongly positive factors"
	neg_text = ", ".join(name for name, _ in negative) or "no strongly negative factors"

	explanation = (
		f"Performance Prediction: {prediction['performance_class'].upper()}\n"
		f"Confidence: {prediction['confidence']}%\n\n"
		f"Top contributing factors:\n"
		+ "\n".join(f"+ {name}" for name, _ in positive)
		+ ("\n" if positive else "")
		+ "\n".join(f"- {name}" for name, _ in negative)
		+ "\n\n"
		f"Explanation:\nThe prediction is primarily influenced by {pos_text}"
		f"{', while ' + neg_text + ' contributes negatively' if negative else ''}. "
		f"(Attribution method: {method.replace('_', ' ')}.)"
	)

	return {
		"explanation_text": explanation,
		"positive_factors": ", ".join(name for name, _ in positive),
		"negative_factors": ", ".join(name for name, _ in negative),
	}
