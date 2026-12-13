"""Model training & evaluation jobs (run with bench execute or from the dashboard).

  bench --site <site> execute hrms_ai.intelligence.training.train_federated
  bench --site <site> execute hrms_ai.intelligence.training.evaluate_on_hrms
"""
import json

import frappe
import numpy as np

from .config import MODEL_FEATURES, LEAKAGE_SENSITIVE, CLASSES
from .core.experiment import run_federated_experiment
from .core.evaluation import metrics, bootstrap_ci, cross_validate
from .core.model import train_centralised
from .frappe_io import extract, store


def model_features():
    feats = list(MODEL_FEATURES)
    if extract.goal_feature_leaks():
        feats = [f for f in feats if f not in LEAKAGE_SENSITIVE]
    return feats


def train_federated(rounds=None, local_epochs=None, noise_std=None, clip_norm=None, activate=1):
    params = {k: v for k, v in dict(rounds=rounds, local_epochs=local_epochs, noise_std=noise_std,
                                    clip_norm=clip_norm).items() if v is not None}
    params = {k: (float(v) if k in ("noise_std", "clip_norm") else int(v)) for k, v in params.items()}
    with store.Run("Federated Training", params) as run:
        trained, report = run_federated_experiment(model_features(), params,
                                                   callback=lambda r: run.log(
                                                       f"round {r['round']} acc={r['accuracy']} f1={r['macro_f1']}"))
        doc = store.register_model(trained, report, activate=bool(int(activate)),
                                   notes="Simulated branches (synthetic). Raw rows never left client objects.")
        run.model = doc.name
        run.processed = sum(v["train"] for v in report["clients"].values())
    print(f"Registered {doc.name}: FedAvg acc={report['federated']['accuracy']} "
          f"macroF1={report['federated']['macro_f1']} | centralised ref acc="
          f"{report['centralised_reference']['accuracy']} | majority={report['majority_baseline']['accuracy']}")
    return doc.name


def _band_labels(scores):
    """Same banding rule as the synthetic data: bottom 30% High, top 30% Low."""
    s = np.asarray(scores, float)
    q30, q70 = np.quantile(s, [0.30, 0.70])
    return np.array([2 if v < q30 else (0 if v >= q70 else 1) for v in s]), (float(q30), float(q70))


def evaluate_on_hrms(period_start=None, period_end=None):
    """External check of the ACTIVE (federated) model on the real HRMS employees
    (never seen in training), plus an HRMS-only LOOCV for comparison.
    With ~24 employees, read the confidence interval, not the point estimate."""
    from .agents.performance import PerformanceAgent
    agent = PerformanceAgent(period_start, period_end)
    if not agent.trained:
        frappe.throw("No active model. Run train_federated first.")
    rows, scores = [], []
    for emp in extract.active_employees():
        snap = agent.snapshot(emp)
        f = agent.features_of(snap)
        if f.get("appraisal_score") is None:
            continue
        rows.append(f)
        scores.append(f["appraisal_score"])
    if len(rows) < 6:
        frappe.throw(f"Only {len(rows)} employees have appraisal scores; need at least 6.")
    y, thr = _band_labels(scores)
    P = agent.trained.predict_proba_rows(rows)
    pred = P.argmax(1)
    ext = metrics(y, pred, P)
    ext["accuracy_ci95"] = bootstrap_ci(y, pred)
    ext["band_thresholds"] = {"high_risk_below": thr[0], "low_risk_from": thr[1]}

    feats = agent.trained.features
    X = np.array([[np.nan if r.get(f) is None else r[f] for f in feats] for r in rows], float)
    def fit(Xtr, ytr):
        m = train_centralised(Xtr, ytr, feats, epochs=300)
        return lambda Xte: m.model.predict_proba(m.pre.transform(Xte))
    try:
        loocv = cross_validate(X, y, fit, k=5)   # stratified 5-fold on HRMS only
    except Exception as e:  # tiny classes
        loocv = {"error": str(e)}
    result = {"n_employees": len(rows), "federated_model_on_hrms": ext, "hrms_only_cv": loocv,
              "model": agent.model_doc.name,
              "caution": "Small n: the 95% CI is wide; HRMS records were populated for the demo, so "
                         "agreement with appraisal bands is not evidence of real-world validity."}
    m = json.loads(agent.model_doc.metrics_json or "{}")
    m["hrms_external_evaluation"] = result
    frappe.db.set_value("AI Model Registry", agent.model_doc.name, "metrics_json", json.dumps(m, default=str))
    print(json.dumps({"n": result["n_employees"], "accuracy": ext["accuracy"], "ci95": ext["accuracy_ci95"],
                      "macro_f1": ext["macro_f1"], "hrms_only_cv_acc": loocv.get("accuracy")}, indent=1))
    return result
