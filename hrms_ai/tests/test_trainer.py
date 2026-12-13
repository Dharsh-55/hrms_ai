"""
Unit test for the trainer's model comparison / selection logic, using a
small synthetic dataset (no Frappe/DB dependency).
"""

import unittest
import numpy as np

from hrms_ai.models.trainer import train_and_select


class TestTrainer(unittest.TestCase):
	def setUp(self):
		rng = np.random.RandomState(42)
		n = 120
		# Two clearly separable classes based on a linear combination of
		# 10 synthetic features, matching FEATURE_ORDER length.
		X_low = rng.normal(loc=30, scale=8, size=(n // 2, 10))
		X_high = rng.normal(loc=75, scale=8, size=(n // 2, 10))
		self.X = np.vstack([X_low, X_high]).tolist()
		self.y = ["Low"] * (n // 2) + ["High"] * (n // 2)

	def test_trains_and_selects_best_model(self):
		result = train_and_select(self.X, self.y)
		self.assertIn(result["best_model_name"], result["all_results"].keys())
		self.assertGreater(result["all_results"][result["best_model_name"]]["f1"], 50)
		self.assertIsNotNone(result["best_pipeline"])

	def test_metrics_present_for_every_candidate(self):
		result = train_and_select(self.X, self.y)
		for name, metrics in result["all_results"].items():
			for key in ("accuracy", "precision", "recall", "f1"):
				self.assertIn(key, metrics)

	def test_raises_on_single_class(self):
		with self.assertRaises(ValueError):
			train_and_select(self.X, ["Low"] * len(self.y))


if __name__ == "__main__":
	unittest.main()
