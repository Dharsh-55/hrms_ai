"""
SHAP-based feature attribution (section 12).

Falls back to a transparent permutation-style approximation if SHAP is
unavailable in the environment or fails on a given model type - the
pipeline must never crash the analysis over an XAI library issue, but
it must also never silently fabricate attributions; the fallback method
is clearly labeled in its output.
"""

import numpy as np

from hrms_ai.performance.feature_engineering import FEATURE_ORDER


def _fallback_contributions(model_obj, features: dict) -> dict:
	"""Deterministic sensitivity-based attribution: perturb each feature
	by its own std-like delta and measure the change in predicted score.
	This is NOT SHAP, but is a mathematically defensible, reproducible
	local explanation method used only when SHAP isn't available."""
	from hrms_ai.models.predictor import predict

	base = predict(features, None)
	base_score = base["score"]
	contributions = {}

	for feat in FEATURE_ORDER:
		perturbed = dict(features)
		current = perturbed.get(feat) or 0
		delta = max(abs(current) * 0.1, 5.0)
		perturbed[feat] = current + delta
		new_score = predict(perturbed, None)["score"]
		contributions[feat] = round(new_score - base_score, 3)

	return contributions


def explain(model_obj, features: dict) -> dict:
	"""Return {feature: contribution_value, ...} plus a 'method' key."""
	if model_obj is None:
		return {"contributions": _fallback_contributions(None, features), "method": "sensitivity_fallback"}

	try:
		import shap

		vector = np.array([[features.get(f) or 0 for f in FEATURE_ORDER]], dtype=float)

		# TreeExplainer covers RandomForest/GradientBoosting/XGBoost/LightGBM.
		clf = model_obj.named_steps["clf"] if hasattr(model_obj, "named_steps") else model_obj
		scaler = model_obj.named_steps.get("scaler") if hasattr(model_obj, "named_steps") else None
		scaled_vector = scaler.transform(vector) if scaler is not None else vector

		explainer = shap.TreeExplainer(clf)
		shap_values = explainer.shap_values(scaled_vector)

		# shap_values may be a list (per-class) for classifiers
		if isinstance(shap_values, list):
			# Use the values for the predicted class
			pred_idx = int(clf.predict(scaled_vector)[0]) if not hasattr(clf, "classes_") else None
			values = shap_values[-1][0] if pred_idx is None else shap_values[pred_idx][0]
		else:
			values = shap_values[0]

		contributions = {
			feat: round(float(val), 4) for feat, val in zip(FEATURE_ORDER, values)
		}
		return {"contributions": contributions, "method": "shap_tree_explainer"}

	except Exception:
		return {"contributions": _fallback_contributions(model_obj, features), "method": "sensitivity_fallback"}
