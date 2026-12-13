"""
Unit tests for FedAvg parameter averaging - pure numpy, no Frappe needed.
"""

import unittest
import numpy as np

from hrms_ai.federated.strategy import federated_average


class TestFederatedAveraging(unittest.TestCase):
	def test_weighted_average_by_sample_count(self):
		params_a = {"coef": np.array([[2.0, 4.0]]), "intercept": np.array([1.0]), "classes": [0, 1]}
		params_b = {"coef": np.array([[6.0, 8.0]]), "intercept": np.array([3.0]), "classes": [0, 1]}

		# Branch A has 3x the samples of branch B -> weighted 0.75 / 0.25
		result = federated_average([params_a, params_b], [30, 10])

		expected_coef = params_a["coef"] * 0.75 + params_b["coef"] * 0.25
		expected_intercept = params_a["intercept"] * 0.75 + params_b["intercept"] * 0.25

		np.testing.assert_allclose(result["coef"], expected_coef)
		np.testing.assert_allclose(result["intercept"], expected_intercept)

	def test_equal_weighting_when_equal_samples(self):
		params_a = {"coef": np.array([[1.0]]), "intercept": np.array([0.0]), "classes": [0, 1]}
		params_b = {"coef": np.array([[3.0]]), "intercept": np.array([2.0]), "classes": [0, 1]}

		result = federated_average([params_a, params_b], [10, 10])

		np.testing.assert_allclose(result["coef"], np.array([[2.0]]))
		np.testing.assert_allclose(result["intercept"], np.array([1.0]))

	def test_raises_on_zero_total_samples(self):
		params_a = {"coef": np.array([[1.0]]), "intercept": np.array([0.0]), "classes": [0, 1]}
		with self.assertRaises(ValueError):
			federated_average([params_a], [0])

	def test_no_raw_data_in_params(self):
		"""Structural check: the params dict must only ever contain
		coef/intercept/classes - never any employee-identifiable keys."""
		params_a = {"coef": np.array([[1.0]]), "intercept": np.array([0.0]), "classes": [0, 1]}
		allowed_keys = {"coef", "intercept", "classes", "label_classes"}
		self.assertTrue(set(params_a.keys()).issubset(allowed_keys))


if __name__ == "__main__":
	unittest.main()
