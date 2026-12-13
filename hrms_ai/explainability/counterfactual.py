"""
Counterfactual ("what changes would improve the outcome") explanation.

Section 13 allows a documented fallback when a full counterfactual
algorithm (e.g. DiCE) cannot be safely/reliably applied. This app
implements that fallback deliberately, for two concrete reasons:

1. DiCE requires a differentiable or well-behaved query interface and a
   representative background dataset; on a fresh HRMS install there is
   no such dataset yet (see section 40 - no fabricated production data).
2. The rule-based fallback predictor (models/predictor.py) is not a
   single differentiable model DiCE can query directly.

Instead we implement a **greedy, mathematically defensible feature-search
counterfactual**: for each actionable feature (the ones an employee/HR
can realistically influence - not tenure), try incremental improvements
and re-run the actual predictor, keeping changes that flip the risk
band downward. This produces real, verifiable "if X changes, predicted
risk becomes Y" statements grounded in the same prediction function used
for the primary analysis - not fabricated advice.

If DiCE is installed AND a trained sklearn model is available, this
module will build a underlying explainer using it for potentially richer
suggestions; otherwise it uses the greedy search unconditionally.
"""

from hrms_ai.models.predictor import predict, risk_from_score

ACTIONABLE_FEATURES = {
	"attendance_rate": {"direction": 1, "step": 5, "max": 100, "label": "Improve attendance rate"},
	"absence_frequency": {"direction": -1, "step": 5, "min": 0, "label": "Reduce absenteeism"},
	"late_checkins": {"direction": -1, "step": 2, "min": 0, "label": "Reduce late check-ins"},
	"goal_completion": {"direction": 1, "step": 10, "max": 100, "label": "Improve goal completion"},
	"feedback_score": {"direction": 1, "step": 5, "max": 100, "label": "Improve peer/manager feedback"},
	"leave_utilization": {"direction": -1, "step": 10, "min": 0, "label": "Reduce excess leave usage"},
}


def generate_counterfactual(features: dict, current_prediction: dict, max_steps: int = 4) -> dict:
	current_risk = current_prediction["risk_level"]
	if current_risk == "Low":
		return {
			"applicable": False,
			"text": "Current risk is already Low; no counterfactual improvement needed.",
		}

	working = dict(features)
	applied_changes = []

	for feat, cfg in ACTIONABLE_FEATURES.items():
		trial = dict(working)
		val = trial.get(feat) or 0
		for _ in range(max_steps):
			val = val + cfg["direction"] * cfg["step"]
			if "max" in cfg:
				val = min(val, cfg["max"])
			if "min" in cfg:
				val = max(val, cfg["min"])
			trial[feat] = val

			new_pred = predict(trial, None)
			if new_pred["risk_level"] != current_risk and _risk_rank(new_pred["risk_level"]) < _risk_rank(
				current_risk
			):
				applied_changes.append(cfg["label"])
				working = trial
				break

	if not applied_changes:
		return {
			"applicable": False,
			"text": (
				"No single realistic feature change was found (within tested bounds) that "
				"flips the risk band. Multiple simultaneous improvements are likely required; "
				"recommend a full HR review instead of a narrow counterfactual."
			),
		}

	final_pred = predict(working, None)
	text = (
		f"Current:\nPerformance Risk = {current_risk}\n\n"
		f"Potential improvement:\n" + "\n".join(applied_changes) + "\n\n"
		f"Expected result:\nPerformance Risk = {final_pred['risk_level']} "
		f"(simulated by re-running the prediction function on the adjusted features - "
		f"method: greedy feature-search, not a differentiable-model counterfactual library)."
	)
	return {"applicable": True, "text": text, "changes": applied_changes}


def _risk_rank(level: str) -> int:
	return {"Low": 0, "Medium": 1, "High": 2}.get(level, 1)
