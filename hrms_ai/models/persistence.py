"""
Model persistence: serialize trained sklearn pipelines to disk inside
Frappe's private files area (not web-accessible), and load them back.
"""

import os
import joblib
import frappe


def _model_dir() -> str:
	site_path = frappe.get_site_path("private", "files", "hrms_ai_models")
	os.makedirs(site_path, exist_ok=True)
	return site_path


def save_model(model_obj, reference: str) -> str:
	path = os.path.join(_model_dir(), f"{reference}.joblib")
	joblib.dump(model_obj, path)
	return path


def load_model(reference: str):
	path = os.path.join(_model_dir(), f"{reference}.joblib")
	if not os.path.exists(path):
		return None
	return joblib.load(path)


def model_path(reference: str) -> str:
	return os.path.join(_model_dir(), f"{reference}.joblib")
