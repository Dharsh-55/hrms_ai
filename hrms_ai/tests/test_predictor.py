"""
Unit tests for the rule-based fallback predictor and classification
thresholds. These run without a live Frappe site (no DB access) since
predictor.py has no frappe dependency - only numpy.

Run with: python3 -m pytest hrms_ai/tests/test_predictor.py
(or via `bench run-tests` inside the full app test suite).
"""

import unittest

from hrms_ai.models import predictor


class TestRuleBasedPredictor(unittest.TestCase):
	def test_high_performer_scores_high(self):
		features = {
			"attendance_rate": 98, "goal_completion": 95, "kra_score": 90,
			"appraisal_score": 92, "feedback_score": 90,
			"absence_frequency": 1, "late_checkins": 0,
		}
		result = predictor.predict(features, None)
		self.assertEqual(result["method"], "rule_based_fallback")
		self.assertEqual(result["performance_class"], "High")
		self.assertEqual(result["risk_level"], "Low")

	def test_low_performer_scores_low(self):
		features = {
			"attendance_rate": 55, "goal_completion": 20, "kra_score": 25,
			"appraisal_score": 30, "feedback_score": 30,
			"absence_frequency": 25, "late_checkins": 15,
		}
		result = predictor.predict(features, None)
		self.assertEqual(result["performance_class"], "Low")
		self.assertEqual(result["risk_level"], "High")

	def test_classify_thresholds(self):
		self.assertEqual(predictor.classify(80), "High")
		self.assertEqual(predictor.classify(50), "Medium")
		self.assertEqual(predictor.classify(10), "Low")

	def test_risk_thresholds(self):
		self.assertEqual(predictor.risk_from_score(30), "High")
		self.assertEqual(predictor.risk_from_score(55), "Medium")
		self.assertEqual(predictor.risk_from_score(80), "Low")

	def test_missing_features_do_not_crash(self):
		result = predictor.predict({}, None)
		self.assertIn("score", result)
		self.assertIn("performance_class", result)


if __name__ == "__main__":
	unittest.main()
