"""
FedAvg (Federated Averaging) strategy implementation.

Design choice (documented, per section 30): this app implements FedAvg
directly with scikit-learn + numpy rather than depending on the Flower
framework. Reason: Flower is designed around long-running client/server
processes (gRPC), which doesn't map cleanly onto a single Frappe
background-job worker used for a local, reproducible academic
simulation. A direct FedAvg implementation is simpler to install
(`bench setup requirements` only), fully auditable, and satisfies the
functional requirement ("implement at least FedAvg") without adding a
networked-service dependency to the bench install. This is the
"strongest functional local alternative" called for when a genuine
technical dependency (Flower's process/network model) doesn't fit
the target environment.

What is transmitted between "branches" and the aggregator: ONLY model
parameters (sklearn estimator coefficients/weights), never raw employee
feature rows. See federated/client.py for the local-training boundary.
"""

import numpy as np
from sklearn.linear_model import SGDClassifier


def build_local_model() -> SGDClassifier:
	"""A linear model is used for the federated path specifically because
	its parameters (coef_, intercept_) are simple numeric arrays that can
	be meaningfully averaged (FedAvg). Tree ensembles (used in the local
	non-federated pipeline) cannot be parameter-averaged this way - this
	is a genuine technical constraint, not a simplification of convenience."""
	return SGDClassifier(loss="log_loss", max_iter=1, warm_start=True, random_state=42)


def get_parameters(model: SGDClassifier) -> dict:
	return {
		"coef": model.coef_.copy() if hasattr(model, "coef_") else None,
		"intercept": model.intercept_.copy() if hasattr(model, "intercept_") else None,
		"classes": list(model.classes_) if hasattr(model, "classes_") else None,
	}


def set_parameters(model: SGDClassifier, params: dict):
	if params.get("coef") is not None:
		model.coef_ = params["coef"]
	if params.get("intercept") is not None:
		model.intercept_ = params["intercept"]
	if params.get("classes") is not None:
		model.classes_ = np.array(params["classes"])
	return model


def federated_average(param_list: list, sample_counts: list) -> dict:
	"""Weighted average of model parameters by each branch's local sample
	count - the core of FedAvg. Only parameters (never raw data) are
	passed into this function."""
	total_samples = sum(sample_counts)
	if total_samples == 0:
		raise ValueError("Cannot aggregate: total sample count across branches is zero.")

	avg_coef = None
	avg_intercept = None

	for params, n in zip(param_list, sample_counts):
		weight = n / total_samples
		if params.get("coef") is None:
			continue
		weighted_coef = params["coef"] * weight
		weighted_intercept = params["intercept"] * weight
		if avg_coef is None:
			avg_coef = weighted_coef
			avg_intercept = weighted_intercept
		else:
			avg_coef = avg_coef + weighted_coef
			avg_intercept = avg_intercept + weighted_intercept

	classes = param_list[0].get("classes") if param_list else None
	return {"coef": avg_coef, "intercept": avg_intercept, "classes": classes}
