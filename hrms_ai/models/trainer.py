"""
Model Trainer.

Trains and compares candidate models on the available feature/label
dataset and selects the winner by measured validation performance
(never an arbitrary hardcoded choice - section 11).

Candidates: Random Forest and Gradient Boosting from scikit-learn.
XGBoost/LightGBM/CatBoost are deliberately NOT hard dependencies here:
this app targets a plain `bench setup requirements` install without
requiring compiled boosting libraries that may be unavailable/incompatible
on a given student's environment. If those libraries are present, the
`extra_models()` hook below will pick them up automatically instead of
silently pretending they were compared. This is documented in
ARCHITECTURE.md as the specific technical fallback used here.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
	accuracy_score,
	precision_score,
	recall_score,
	f1_score,
	roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from hrms_ai.utils.feature_spec import FEATURE_ORDER


def extra_models() -> dict:
	"""Optionally add XGBoost/LightGBM/CatBoost if installed in this env."""
	extras = {}
	try:
		from xgboost import XGBClassifier

		extras["XGBoost"] = XGBClassifier(
			n_estimators=200, max_depth=4, eval_metric="logloss", use_label_encoder=False
		)
	except ImportError:
		pass
	try:
		from lightgbm import LGBMClassifier

		extras["LightGBM"] = LGBMClassifier(n_estimators=200, max_depth=4)
	except ImportError:
		pass
	try:
		from catboost import CatBoostClassifier

		extras["CatBoost"] = CatBoostClassifier(iterations=200, depth=4, verbose=False)
	except ImportError:
		pass
	return extras


def candidate_models() -> dict:
	models = {
		"RandomForest": RandomForestClassifier(
			n_estimators=200, max_depth=6, random_state=42, class_weight="balanced"
		),
		"GradientBoosting": GradientBoostingClassifier(
			n_estimators=150, max_depth=3, random_state=42
		),
	}
	models.update(extra_models())
	return models


def train_and_select(X: list, y: list, test_size: float = 0.25, random_state: int = 42) -> dict:
	"""Train each candidate, evaluate on a held-out split, and return the
	best model plus full comparison metrics for every candidate."""
	X = np.array(X, dtype=float)
	y = np.array(y)

	if len(set(y.tolist())) < 2:
		raise ValueError(
			"Training data needs at least two distinct performance classes to train a classifier."
		)

	X_train, X_test, y_train, y_test = train_test_split(
		X, y, test_size=test_size, random_state=random_state, stratify=y
	)

	results = {}
	best_name, best_pipeline, best_f1 = None, None, -1

	for name, estimator in candidate_models().items():
		pipeline = Pipeline([("scaler", StandardScaler()), ("clf", estimator)])
		pipeline.fit(X_train, y_train)
		preds = pipeline.predict(X_test)

		metrics = {
			"accuracy": round(float(accuracy_score(y_test, preds)) * 100, 2),
			"precision": round(
				float(precision_score(y_test, preds, average="macro", zero_division=0)) * 100, 2
			),
			"recall": round(
				float(recall_score(y_test, preds, average="macro", zero_division=0)) * 100, 2
			),
			"f1": round(float(f1_score(y_test, preds, average="macro", zero_division=0)) * 100, 2),
		}

		try:
			if hasattr(pipeline, "predict_proba") and len(set(y_test.tolist())) == 2:
				proba = pipeline.predict_proba(X_test)[:, 1]
				metrics["auc"] = round(float(roc_auc_score(y_test, proba)) * 100, 2)
			else:
				metrics["auc"] = None
		except Exception:
			metrics["auc"] = None

		results[name] = metrics

		if metrics["f1"] > best_f1:
			best_f1 = metrics["f1"]
			best_name = name
			best_pipeline = pipeline

	return {
		"best_model_name": best_name,
		"best_pipeline": best_pipeline,
		"all_results": results,
		"feature_order": FEATURE_ORDER,
		"n_train": len(X_train),
		"n_test": len(X_test),
	}
