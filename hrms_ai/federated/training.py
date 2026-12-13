"""
Federated Training orchestration: runs N rounds of (local train on each
branch -> aggregate -> distribute global params back) and records
progress on the Federated Training Run document, per section 31.
"""

import json
import frappe
from frappe.utils import now_datetime

from hrms_ai.federated.client import local_train
from hrms_ai.federated.server import aggregate, build_global_model
from hrms_ai.models.registry import register_trained_model
from hrms_ai.utils.logging import log_agent_event, log_error


def execute_training_run(training_run: str):
	"""Background job entrypoint - runs the full FedAvg simulation for a
	Federated Training Run document and updates it with real results."""
	doc = frappe.get_doc("Federated Training Run", training_run)
	branches = [row.branch for row in doc.participating_branches]

	global_params = None
	round_log = []

	try:
		for round_no in range(1, (doc.round_count or 3) + 1):
			branch_results = [local_train(branch, global_params) for branch in branches]
			usable = [r for r in branch_results if r.get("params")]

			if not usable:
				round_log.append(
					{"round": round_no, "status": "skipped", "reason": "no branch had sufficient local data"}
				)
				continue

			agg = aggregate(branch_results)
			global_params = agg["global_params"]

			round_log.append(
				{
					"round": round_no,
					"status": "aggregated",
					"participating_branches": agg["participating_branches"],
					"total_samples": agg["total_samples"],
					"weighted_avg_local_accuracy": agg["weighted_avg_local_accuracy"],
				}
			)

			log_agent_event(
				"Coordinator",
				"federated_round_complete",
				{"round": round_no, "branch": ",".join(agg["participating_branches"])},
			)

			for row in doc.participating_branches:
				match = next((r for r in branch_results if r["branch"] == row.branch), None)
				if match:
					row.local_sample_count = match["sample_count"]
					row.local_accuracy = match.get("local_accuracy")
					row.status = "Trained" if match.get("params") else "Failed"

		if global_params is None:
			doc.status = "Failed"
			doc.notes = "No round produced a usable aggregated model - all branches had insufficient local data."
			doc.completed_at = now_datetime()
			doc.round_log = json.dumps(round_log, default=str)
			doc.save(ignore_permissions=True)
			frappe.db.commit()
			return

		global_model = build_global_model(global_params)
		last_round = round_log[-1] if round_log else {}

		model_name = register_trained_model(
			train_result={
				"best_pipeline": global_model,
				"best_model_name": "FedAvg-SGDClassifier",
				"all_results": {
					"FedAvg-SGDClassifier": {
						"accuracy": last_round.get("weighted_avg_local_accuracy"),
						"precision": None,
						"recall": None,
						"f1": None,
						"auc": None,
					}
				},
				"feature_order": [],
				"n_train": last_round.get("total_samples", 0),
				"n_test": 0,
			},
			model_type="Federated Global",
			dataset_version=f"federated-{doc.name}",
			training_method="Federated (FedAvg)",
			branch=None,
			activate=True,
		)

		doc.status = "Completed"
		doc.completed_at = now_datetime()
		doc.global_model = model_name
		doc.round_log = json.dumps(round_log, default=str)
		doc.save(ignore_permissions=True)
		frappe.db.commit()

		log_agent_event("Coordinator", "federated_training_completed", {"model": model_name})

	except Exception:
		log_error("Federated Training", frappe.get_traceback())
		doc.status = "Failed"
		doc.notes = "Training failed - see Error Log for details."
		doc.completed_at = now_datetime()
		doc.round_log = json.dumps(round_log, default=str)
		doc.save(ignore_permissions=True)
		frappe.db.commit()
