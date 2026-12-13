"""
Federated Client: represents one branch's local training step.

CRITICAL BOUNDARY: this module is the only place branch-local employee
feature data is read. It returns ONLY trained model parameters
(coef/intercept arrays) and a sample count to the caller - never the
underlying X/y arrays or any employee-identifiable data. This
enforces the "raw data stays local" requirement structurally, not just
by convention.
"""

import frappe
import numpy as np
from sklearn.preprocessing import LabelEncoder

from hrms_ai.federated.strategy import build_local_model, get_parameters
from hrms_ai.performance.feature_engineering import as_ordered_vector, build_feature_vector
from hrms_ai.models.predictor import classify
from hrms_ai.utils.validation import InsufficientDataError


def _local_training_data(branch: str):
	"""Build a local (X, y) dataset from this branch's employees who have
	at least one completed AI Performance Analysis to use as a label
	source. Stays entirely inside this function - never returned raw."""
	employees = frappe.get_all("Employee", filters={"branch": branch, "status": "Active"}, pluck="name")

	X, y = [], []
	for emp in employees:
		try:
			fv = build_feature_vector(emp)
		except InsufficientDataError:
			continue
		label = frappe.db.get_value(
			"AI Performance Analysis",
			{"employee": emp, "status": "Completed"},
			"performance_class",
			order_by="analysis_date desc",
		)
		if not label:
			# No prior label yet - derive one from the rule-based scorer so
			# the local dataset isn't empty on a fresh site. Clearly a
			# bootstrap label, not a ground-truth outcome.
			from hrms_ai.models.predictor import predict

			label = predict(fv["features"], None)["performance_class"]

		X.append(as_ordered_vector(fv["features"]))
		y.append(label)

	return X, y


def local_train(branch: str, global_params: dict = None) -> dict:
	"""Run one local training round for a branch. Returns parameters +
	sample count only - the (X, y) arrays never leave this function scope."""
	X, y = _local_training_data(branch)

	if len(X) < 4 or len(set(y)) < 2:
		return {"branch": branch, "sample_count": 0, "params": None, "status": "Skipped - insufficient local data"}

	X = np.array(X, dtype=float)
	le = LabelEncoder()
	y_enc = le.fit_transform(y)

	model = build_local_model()
	if global_params and global_params.get("coef") is not None:
		# Warm-start from the current global model (standard FedAvg round)
		model.classes_ = np.arange(len(le.classes_))
		model.coef_ = global_params["coef"]
		model.intercept_ = global_params["intercept"]
		model.fit(X, y_enc)
	else:
		model.fit(X, y_enc)

	params = get_parameters(model)
	params["label_classes"] = list(le.classes_)

	# Rough local accuracy for reporting (on training data - a real
	# deployment would hold out a validation split per branch too).
	local_accuracy = round(float((model.predict(X) == y_enc).mean()) * 100, 2)

	return {
		"branch": branch,
		"sample_count": len(X),
		"params": params,
		"local_accuracy": local_accuracy,
		"status": "Trained",
	}
