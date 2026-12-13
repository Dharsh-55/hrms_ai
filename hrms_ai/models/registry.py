"""
Registry helper: turns a trainer.py result into a tracked, versioned
AI Model Registry record + persisted artifact (section 32).
"""

import frappe
from frappe.utils import now_datetime

from hrms_ai.models.persistence import save_model


def _next_version(model_type: str, branch: str = None) -> str:
	filters = {"model_type": model_type}
	if branch:
		filters["branch"] = branch
	existing = frappe.get_all(
		"AI Model Registry", filters=filters, fields=["version"], order_by="creation desc"
	)
	count = len(existing)
	return f"v1.{count}"


def register_trained_model(
	train_result: dict,
	model_type: str = "Performance Prediction",
	dataset_version: str = "local-snapshot",
	training_method: str = "Local",
	branch: str = None,
	activate: bool = True,
) -> str:
	version = _next_version(model_type, branch)
	reference = f"{frappe.scrub(model_type)}-{version}-{frappe.generate_hash(length=6)}"

	save_model(train_result["best_pipeline"], reference)

	metrics = train_result["all_results"][train_result["best_model_name"]]

	doc = frappe.new_doc("AI Model Registry")
	doc.model_name = f"{model_type} {version}"
	doc.model_type = model_type
	doc.version = version
	doc.algorithm = train_result["best_model_name"]
	doc.dataset_version = dataset_version
	doc.training_date = now_datetime()
	doc.training_method = training_method
	doc.global_or_local = "Local" if branch else "Global"
	doc.branch = branch
	doc.features_used = ",".join(train_result["feature_order"])
	doc.accuracy = metrics.get("accuracy")
	doc.precision_score = metrics.get("precision")
	doc.recall_score = metrics.get("recall")
	doc.f1_score = metrics.get("f1")
	doc.auc_score = metrics.get("auc")
	doc.model_reference = reference
	doc.status = "Active" if activate else "Draft"
	doc.notes = (
		f"Trained on {train_result['n_train']} samples, validated on {train_result['n_test']}. "
		f"Compared candidates: {', '.join(train_result['all_results'].keys())}."
	)
	doc.insert(ignore_permissions=True)
	frappe.db.commit()
	return doc.name
