"""Persistence helpers. No frappe.db.commit() anywhere: requests, background
jobs and `bench execute` commit at the end of the unit of work (Issue 6)."""
import json

import frappe
from frappe.utils import now_datetime


def _coerce_select(df, value):
    opts = [o for o in (df.options or "").split("\n") if o]
    if value in opts or not opts:
        return value
    low = str(value).lower()
    for o in opts:  # tolerate older option spellings, e.g. "High" vs "High Risk"
        if o.lower() == low or o.lower().startswith(low.split()[0]):
            return o
    return None


def clean_values(doctype, values):
    meta = frappe.get_meta(doctype)
    out = {}
    for k, v in values.items():
        df = meta.get_field(k)
        if not df or v is None:
            continue
        if isinstance(v, (dict, list)):
            v = json.dumps(v, default=str)
        if df.fieldtype == "Select":
            v = _coerce_select(df, v)
            if v is None:
                continue
        out[k] = v
    return out


def insert(doctype, values):
    doc = frappe.get_doc({"doctype": doctype, **clean_values(doctype, values)})
    doc.flags.ignore_mandatory = True   # tolerate extra mandatory fields in earlier versions
    doc.insert(ignore_permissions=True)
    return doc


def update(doctype, name, values):
    doc = frappe.get_doc(doctype, name)
    doc.update(clean_values(doctype, values))
    doc.flags.ignore_mandatory = True
    doc.save(ignore_permissions=True)
    return doc


class Run:
    """Context manager that records an AI Analysis Run."""

    def __init__(self, agent, parameters=None, model=None):
        self.agent, self.parameters, self.model = agent, parameters or {}, model
        self.lines, self.processed, self.failed = [], 0, 0

    def __enter__(self):
        self.doc = insert("AI Analysis Run", {
            "agent": self.agent, "status": "Running", "triggered_by": frappe.session.user,
            "started_on": now_datetime(), "parameters": self.parameters, "model": self.model})
        return self

    def log(self, msg):
        self.lines.append(f"{now_datetime().strftime('%H:%M:%S')} {msg}")

    def __exit__(self, exc_type, exc, tb):
        status = "Failed" if exc else ("Partially Completed" if self.failed else "Completed")
        update("AI Analysis Run", self.doc.name, {
            "status": status, "finished_on": now_datetime(), "records_processed": self.processed,
            "records_failed": self.failed, "log": "\n".join(self.lines[-500:]),
            "error": frappe.get_traceback() if exc else None, "model": self.model})
        return False  # re-raise


def active_model():
    names = frappe.get_all("AI Model Registry", filters={"is_active": 1}, pluck="name",
                           order_by="creation desc", limit=1)
    return frappe.get_doc("AI Model Registry", names[0]) if names else None


def register_model(trained, report, model_name="performance_risk", activate=True, notes=None):
    from ..config import FEATURE_VERSION
    version = f"{FEATURE_VERSION}-{now_datetime().strftime('%Y%m%d%H%M%S')}"
    fed = report.get("federated") or report.get("evaluation") or {}
    doc = insert("AI Model Registry", {
        "model_name": model_name, "version": version, "algorithm": "Multinomial logistic regression (softmax, L2)",
        "training_mode": trained.meta.get("training_mode", "Centralised"),
        "is_active": 0, "status": "Archived", "trained_on": now_datetime(),
        "training_rows": sum(v["train"] for v in report.get("clients", {}).values()) or report.get("training_rows"),
        "n_clients": len(report.get("clients", {})), "rounds": trained.meta.get("rounds"),
        "test_accuracy": fed.get("accuracy"), "test_macro_f1": fed.get("macro_f1"),
        "features": ", ".join(trained.features),
        "target_definition": ("performance_band derived from Appraisal.final_score: bottom 30% = High Risk, "
                              "top 30% = Low Risk, rest = Medium Risk. Classifies the CURRENT-period "
                              "appraisal band from operational signals; appraisal/KRA/feedback scores "
                              "are excluded from inputs to prevent target leakage."),
        "metrics_json": {k: v for k, v in report.items() if k not in ("history", "global_importance")},
        "training_history": report.get("history", []),
        "global_importance": report.get("global_importance", {}),
        "model_json": trained.to_json(), "notes": notes,
    })
    if activate:
        activate_model(doc.name)
    return doc


def activate_model(name):
    for other in frappe.get_all("AI Model Registry", filters={"is_active": 1, "name": ["!=", name]}, pluck="name"):
        frappe.db.set_value("AI Model Registry", other, {"is_active": 0, "status": "Archived"})
    frappe.db.set_value("AI Model Registry", name, {"is_active": 1, "status": "Active"})
