"""
Federated Server (Aggregator): collects per-branch parameter updates
(never raw data - see federated/client.py) and produces the aggregated
global model via FedAvg.
"""

from hrms_ai.federated.strategy import federated_average, build_local_model, set_parameters


def aggregate(branch_results: list) -> dict:
	"""branch_results: list of dicts from federated.client.local_train().
	Skips branches that had insufficient local data."""
	usable = [r for r in branch_results if r.get("params")]
	if not usable:
		raise ValueError("No branch produced usable local parameters to aggregate.")

	param_list = [r["params"] for r in usable]
	sample_counts = [r["sample_count"] for r in usable]

	global_params = federated_average(param_list, sample_counts)
	global_params["label_classes"] = usable[0]["params"].get("label_classes")

	avg_local_accuracy = round(
		sum(r["local_accuracy"] * r["sample_count"] for r in usable) / sum(sample_counts), 2
	)

	return {
		"global_params": global_params,
		"participating_branches": [r["branch"] for r in usable],
		"total_samples": sum(sample_counts),
		"weighted_avg_local_accuracy": avg_local_accuracy,
	}


def build_global_model(global_params: dict):
	"""Materialize an actual sklearn model object from aggregated params,
	so it can be persisted via models/persistence.py and used by predictor.py."""
	import numpy as np

	model = build_local_model()
	model.classes_ = np.arange(len(global_params["label_classes"]))
	set_parameters(model, global_params)
	return model
