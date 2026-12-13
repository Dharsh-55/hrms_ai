"""
Predictor: loads the Active model from the registry and scores an
employee's feature vector. If no trained model artifact exists yet
(fresh install, no training run performed), falls back to a
transparent, documented rule-based scorer rather than a fake ML output -
so the pipeline never fabricates a "prediction" it has no basis for.
"""

import numpy as np

from hrms_ai.utils.feature_spec import FEATURE_ORDER
from hrms_ai.models.persistence import load_model


def _rule_based_score(features: dict) -> float:
	"""Deterministic, documented weighted-average fallback used only when
	no trained model artifact is available yet. Weights sum to 1.0."""
	weights = {
		"attendance_rate": 0.15,
		"goal_completion": 0.30,
		"kra_score": 0.20,
		"appraisal_score": 0.20,
		"feedback_score": 0.15,
	}
	score = 0.0
	for key, weight in weights.items():
		val = features.get(key)
		val = val if val is not None else 50.0
		score += weight * val

	# Penalize absenteeism / leave overuse mildly.
	penalty = min(features.get("absence_frequency") or 0, 20) * 0.3
	penalty += min(features.get("late_checkins") or 0, 20) * 0.2
	score = max(0.0, min(100.0, score - penalty))
	return round(score, 2)


def classify(score: float) -> str:
	if score >= 70:
		return "High"
	if score >= 45:
		return "Medium"
	return "Low"


def risk_from_score(score: float) -> str:
	if score < 40:
		return "High"
	if score < 65:
		return "Medium"
	return "Low"


def predict(features: dict, model_registry_doc=None) -> dict:
	"""Return a dict: score, performance_class, risk_level, confidence,
	method ('trained_model' or 'rule_based_fallback'), and the raw
	model reference used (if any)."""
	model_obj = None
	if model_registry_doc and model_registry_doc.model_reference:
		model_obj = load_model(model_registry_doc.model_reference)

	if model_obj is not None:
		vector = np.array([[features.get(f) or 0 for f in FEATURE_ORDER]], dtype=float)
		try:
			proba = model_obj.predict_proba(vector)[0]
			pred_class_idx = int(np.argmax(proba))
			classes = list(model_obj.named_steps["clf"].classes_) if hasattr(
				model_obj, "named_steps"
			) else list(model_obj.classes_)
			predicted_label = classes[pred_class_idx]
			confidence = round(float(np.max(proba)) * 100, 2)

			# Map class label to an approximate 0-100 score for display/consistency
			label_to_score = {"Low": 25.0, "Medium": 55.0, "High": 85.0}
			score = label_to_score.get(predicted_label, 50.0)

			return {
				"score": score,
				"performance_class": predicted_label,
				"risk_level": risk_from_score(score),
				"confidence": confidence,
				"method": "trained_model",
				"class_probabilities": dict(zip([str(c) for c in classes], [round(float(p) * 100, 2) for p in proba])),
			}
		except Exception:
			# Fall through to rule-based fallback rather than raising -
			# the agent must degrade gracefully, not crash the pipeline.
			pass

	score = _rule_based_score(features)
	return {
		"score": score,
		"performance_class": classify(score),
		"risk_level": risk_from_score(score),
		"confidence": 55.0,  # Deliberately capped/moderate: no trained model backing this.
		"method": "rule_based_fallback",
		"class_probabilities": None,
	}
