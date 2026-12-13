"""
Unit tests for the counterfactual (what-if) module and the explanation
text generator - both pure Python, no Frappe dependency.
"""

import unittest

from hrms_ai.explainability import counterfactual, explanation_generator
from hrms_ai.models import predictor


class TestCounterfactual(unittest.TestCase):
	def test_low_risk_needs_no_counterfactual(self):
		features = {
			"attendance_rate": 98, "goal_completion": 95, "kra_score": 90,
			"appraisal_score": 92, "feedback_score": 90,
			"absence_frequency": 1, "late_checkins": 0,
		}
		prediction = predictor.predict(features, None)
		result = counterfactual.generate_counterfactual(features, prediction)
		self.assertFalse(result["applicable"])

	def test_high_risk_produces_actionable_changes_or_explains_why_not(self):
		features = {
			"attendance_rate": 55, "goal_completion": 20, "kra_score": 25,
			"appraisal_score": 30, "feedback_score": 30,
			"absence_frequency": 25, "late_checkins": 15,
		}
		prediction = predictor.predict(features, None)
		result = counterfactual.generate_counterfactual(features, prediction)
		# Either it finds a real change path, or explains transparently why not -
		# it must never fabricate a result.
		self.assertIn("text", result)
		self.assertIsInstance(result["applicable"], bool)


class TestExplanationGenerator(unittest.TestCase):
	def test_positive_and_negative_factors_extracted(self):
		contributions = {
			"attendance_rate": 5.2,
			"goal_completion": 3.1,
			"absence_frequency": -4.0,
			"late_checkins": -1.0,
		}
		prediction = {"performance_class": "Medium", "confidence": 70.0}
		result = explanation_generator.build_explanation(prediction, contributions, "shap_tree_explainer")
		self.assertIn("attendance rate", result["positive_factors"])
		self.assertIn("absenteeism", result["negative_factors"])
		self.assertIn("Performance Prediction: MEDIUM", result["explanation_text"])


if __name__ == "__main__":
	unittest.main()
