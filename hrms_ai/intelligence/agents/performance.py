"""Performance Intelligence Agent - the single orchestrated analysis path.

Pipeline (one path, Issue 2):
  extract -> validate -> feature snapshot -> ML prediction -> SHAP ->
  confidence / data quality -> decision engine (rules as baseline + fallback)
  -> recommendations -> AI Performance Analysis + AI Recommendation records.

Inference uses the ACTIVE model from AI Model Registry. That model is trained
on the federated branch datasets, so HRMS employees are genuinely unseen at
prediction time (fixes the train-on-everyone-then-predict leakage, Issue 4).
"""
import json

import frappe
import numpy as np
from frappe.utils import now_datetime, add_days, getdate

from ..config import CLASSES, FEATURE_VERSION, DEFAULT_PERIOD_START, DEFAULT_PERIOD_END
from ..core.features import build_features
from ..core.model import TrainedModel
from ..core.explain import explain_row
from ..core.decision import decide
from ..core import recommend
from ..frappe_io import extract, store


class PerformanceAgent:
    name = "Performance Agent"

    def __init__(self, period_start=None, period_end=None):
        self.start = str(period_start or DEFAULT_PERIOD_START)
        self.end = str(period_end or DEFAULT_PERIOD_END)
        self.model_doc = store.active_model()
        self.trained = TrainedModel.from_json(self.model_doc.model_json) if self.model_doc else None

    # ---- 1-3: extract, validate, snapshot --------------------------------
    def snapshot(self, employee, run=None, reuse=True):
        if reuse:
            existing = frappe.get_all("Performance Feature Snapshot",
                                      filters={"employee": employee, "period_start": self.start,
                                               "period_end": self.end, "feature_version": FEATURE_VERSION},
                                      pluck="name", order_by="creation desc", limit=1)
            if existing:
                return frappe.get_doc("Performance Feature Snapshot", existing[0])
        info = extract.employee_info(employee)
        if not info:
            frappe.throw(f"Employee {employee} not found")
        raw = extract.raw_records(employee, self.start, self.end)
        feats, counts = build_features(raw, self.start, self.end)
        # The earlier snapshot DocType stores performance_trend as a Select
        # (Improving/Stable/Declining). Keep that readable label there and store
        # the numeric slope (pp/month) in performance_trend_score for the model.
        trend = feats.get("performance_trend")
        feats["performance_trend_score"] = trend
        df = frappe.get_meta("Performance Feature Snapshot").get_field("performance_trend")
        if df and df.fieldtype == "Select":
            feats["performance_trend"] = (None if trend is None else
                                          "Improving" if trend > 0.5 else
                                          "Declining" if trend < -0.5 else "Stable")
        return store.insert("Performance Feature Snapshot", {
            "employee": employee, "employee_name": info.employee_name, "branch": info.branch,
            "department": info.department, "period_start": self.start, "period_end": self.end,
            "feature_version": FEATURE_VERSION, "analysis_run": run.doc.name if run else None,
            "source_counts": counts, **feats})

    def features_of(self, snap):
        """Numeric feature dict for the model; any non-numeric value becomes None (imputed)."""
        from ..config import ALL_SNAPSHOT_FEATURES
        out = {}
        for f in ALL_SNAPSHOT_FEATURES:
            v = snap.get("performance_trend_score") if f == "performance_trend" else snap.get(f)
            if f == "performance_trend" and v is None and isinstance(snap.get(f), (int, float)):
                v = snap.get(f)   # DocType where performance_trend is already numeric
            try:
                out[f] = None if v in (None, "") else float(v)
            except (TypeError, ValueError):
                out[f] = None
        return out

    # ---- 4-11: predict, explain, decide, recommend, save -----------------
    def analyse(self, employee, run=None, reuse_snapshot=True):
        snap = self.snapshot(employee, run, reuse_snapshot)
        feats = self.features_of(snap)
        dq = float(feats.get("data_quality_score") or 0)
        proba, expl = None, None
        if self.trained is not None:
            proba = self.trained.predict_proba_rows([feats])[0]
            expl = explain_row(self.trained, feats, int(np.argmax(proba)))
        d = decide(proba, feats, self.trained, dq)
        text = (expl["text"] if expl and d["method"] == "ML Model" else
                f"Rule-based assessment: {d['risk_level']}. " + "; ".join(d["reasons"]))
        if d["reasons"] and d["method"] == "ML Model":
            text += "\nReview notes: " + "; ".join(d["reasons"])
        values = {
            "employee": employee, "employee_name": snap.employee_name, "analysis_date": now_datetime(),
            "feature_snapshot": snap.name, "analysis_run": run.doc.name if run else None,
            "model": self.model_doc.name if self.model_doc else None,
            "model_version": self.model_doc.version if self.model_doc else None,
            "method": d["method"], "risk_level": d["risk_level"], "rule_based_risk": d["rule_based_risk"],
            "agreement": d["agreement"], "confidence_level": d["confidence_level"],
            "confidence_score": d["confidence_score"], "data_quality_score": dq,
            "requires_human_review": d["requires_human_review"], "review_status": "Pending Review",
            "explanation": text,
            "top_factors_json": {"risk_increasing": (expl or {}).get("risk_increasing", []),
                                 "risk_decreasing": (expl or {}).get("risk_decreasing", []),
                                 "uncertainty": d["uncertainty"], "ood_features": d["ood_features"]},
            "shap_json": {"base_values": (expl or {}).get("base_values"),
                          "class_contributions": (expl or {}).get("class_contributions")},
        }
        if proba is not None:
            values.update({"probability_low": round(float(proba[0]), 4),
                           "probability_medium": round(float(proba[1]), 4),
                           "probability_high": round(float(proba[2]), 4)})
        analysis = store.insert("AI Performance Analysis", values)
        recs = []
        for r in recommend.generate(d, expl):
            recs.append(store.insert("AI Recommendation", {
                "employee": employee, "employee_name": snap.employee_name, "analysis": analysis.name,
                "source_agent": self.name, "status": "Open",
                "due_date": add_days(getdate(), 14 if r["priority"] == "High" else 30), **r}).name)
        if run:
            run.processed += 1
            run.log(f"{employee}: {d['risk_level']} ({d['method']}, conf {d['confidence_level']})")
        return {"analysis": analysis.name, "snapshot": snap.name, "risk_level": d["risk_level"],
                "method": d["method"], "confidence": d["confidence_level"], "recommendations": recs}

    def analyse_many(self, employees=None):
        employees = employees or extract.active_employees()
        results = []
        with store.Run(self.name, {"period": [self.start, self.end], "employees": len(employees)},
                       self.model_doc.name if self.model_doc else None) as run:
            for emp in employees:
                sp = f"emp_{abs(hash(emp)) % 10**8}"
                frappe.db.savepoint(sp)
                try:
                    results.append(self.analyse(emp, run))
                except Exception as e:
                    frappe.db.rollback(save_point=sp)   # isolate one employee's failure
                    run.failed += 1
                    run.log(f"{emp}: FAILED {e}")
        return {"run": run.doc.name, "results": results}

    def refresh_snapshots(self, employees=None):
        employees = employees or extract.active_employees()
        with store.Run(self.name, {"action": "refresh_snapshots"}) as run:
            for emp in employees:
                self.snapshot(emp, run, reuse=False)
                run.processed += 1
        return run.doc.name


def refresh_all_snapshots(period_start=None, period_end=None):
    """bench --site <site> execute hrms_ai.intelligence.agents.performance.refresh_all_snapshots"""
    return PerformanceAgent(period_start, period_end).refresh_snapshots()
