"""
Trend Analysis: looks at an employee's historical AI Performance Analysis
records (which are never overwritten - each run is stored, per section A)
to describe direction of movement, not just a single point-in-time score.
"""

import frappe


def get_trend(employee: str, current_score: float, lookback: int = 5) -> dict:
	history = frappe.get_all(
		"AI Performance Analysis",
		filters={"employee": employee, "status": "Completed"},
		fields=["performance_score", "analysis_date"],
		order_by="analysis_date desc",
		limit=lookback,
	)

	if not history:
		return {"direction": "New", "delta": None, "history_points": 0}

	previous_scores = [h.performance_score for h in history if h.performance_score is not None]
	if not previous_scores:
		return {"direction": "New", "delta": None, "history_points": 0}

	avg_previous = sum(previous_scores) / len(previous_scores)
	delta = round(current_score - avg_previous, 2)

	if delta > 3:
		direction = "Improving"
	elif delta < -3:
		direction = "Declining"
	else:
		direction = "Stable"

	return {"direction": direction, "delta": delta, "history_points": len(previous_scores)}
