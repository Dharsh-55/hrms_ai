"""Framework-independent tests for the intelligence core.

  cd ~/uvtest/frappe-bench/apps/hrms_ai
  ../../env/bin/python -m unittest hrms_ai.intelligence.tests.test_core -v
"""
import unittest
from datetime import date, timedelta

import numpy as np

from ..config import MODEL_FEATURES, OUTCOME_FIELDS, CLASSES
from ..core.features import build_features
from ..core.model import train_centralised, TrainedModel, Preprocessor
from ..core.explain import shap_values, explain_row, centred_weights
from ..core.decision import decide, rule_risk
from ..core.federated import FedAvgServer
from ..core.experiment import run_federated_experiment
from ..core.recruitment import rank
from ..core.attendance import analyse_employee
from ..core.datasets import load_branches


def att_rows(n=60, absent_every=10, late_every=4):
    d, rows = date(2026, 4, 1), []
    while len(rows) < n:
        if d.weekday() < 5:
            i = len(rows)
            st = "Absent" if i % absent_every == 0 else "Present"
            rows.append({"attendance_date": d, "status": st, "late_entry": int(i % late_every == 0),
                         "early_exit": 0, "working_hours": 8.0 if st == "Present" else 0})
        d += timedelta(days=1)
    return rows


class TestFeatures(unittest.TestCase):
    def test_rates(self):
        raw = {"attendance": att_rows(), "leave_apps": [{"total_leave_days": 3}],
               "allocations": [{"total_leaves_allocated": 12}], "goals": [{"progress": 50, "is_group": 0}],
               "appraisals": [{"final_score": 3.2, "total_score": 3.0, "avg_feedback_score": 3.4}], "feedbacks": []}
        f, c = build_features(raw, "2026-04-01", "2026-06-30")
        self.assertAlmostEqual(f["absence_rate"], 6 / 60, places=4)
        self.assertAlmostEqual(f["leave_utilization"], 0.25)
        self.assertAlmostEqual(f["average_working_hours"], 8.0)
        self.assertEqual(f["appraisal_score"], 3.2)
        self.assertTrue(0 < f["data_quality_score"] <= 1)

    def test_missing_data(self):
        f, _ = build_features({}, "2026-04-01", "2026-06-30")
        self.assertIsNone(f["attendance_rate"])
        self.assertEqual(f["data_quality_score"], 0.0)


class TestLeakageGuard(unittest.TestCase):
    def test_outcomes_not_inputs(self):
        self.assertFalse(set(OUTCOME_FIELDS) & set(MODEL_FEATURES))


class TestModelAndShap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        X, y = load_branches(MODEL_FEATURES)["Branch A - Chennai HQ"]
        cls.X, cls.y = X, y
        cls.m = train_centralised(X, y, MODEL_FEATURES, epochs=200)

    def test_proba(self):
        rows = [dict(zip(MODEL_FEATURES, [None if np.isnan(v) else v for v in x])) for x in self.X[:5]]
        P = self.m.predict_proba_rows(rows)
        np.testing.assert_allclose(P.sum(1), 1, atol=1e-9)

    def test_shap_local_accuracy(self):
        rows = [dict(zip(MODEL_FEATURES, [None if np.isnan(v) else v for v in x])) for x in self.X[:10]]
        phi, base = shap_values(self.m, rows)
        Z = self.m.pre.transform(self.m.vectorise(rows))
        L = self.m.model.logits(Z)
        Lc = L - L.mean(1, keepdims=True)
        np.testing.assert_allclose(phi.sum(2) + base, Lc, atol=1e-9)   # exact decomposition

    def test_shap_sign_semantics(self):
        Wc, _ = centred_weights(self.m.model)
        # contributions over classes sum to zero: pushing toward High pushes away from others
        np.testing.assert_allclose(Wc.sum(0), 0, atol=1e-9)

    def test_serialise(self):
        m2 = TrainedModel.from_json(self.m.to_json())
        np.testing.assert_allclose(m2.model.W, self.m.model.W)

    def test_explain_text(self):
        row = dict(zip(MODEL_FEATURES, [None if np.isnan(v) else v for v in self.X[0]]))
        e = explain_row(self.m, row, 2)
        self.assertIn("High Risk", e["text"])


class TestFederated(unittest.TestCase):
    def test_fedavg_weighting(self):
        a = [np.ones((2, 2)), np.ones(2)]
        b = [np.zeros((2, 2)), np.zeros(2)]
        agg = FedAvgServer.aggregate([(a, 30, {}), (b, 10, {})])
        np.testing.assert_allclose(agg[0], 0.75)

    def test_federated_stats_equal_central(self):
        X = np.random.default_rng(0).normal(size=(50, 3))
        X[3, 1] = np.nan
        p1 = Preprocessor(["a", "b", "c"]).fit(X)
        p2 = Preprocessor.from_stats(["a", "b", "c"], [Preprocessor.sufficient_stats(X[:20]),
                                                       Preprocessor.sufficient_stats(X[20:])])
        np.testing.assert_allclose(p1.mean, p2.mean)
        np.testing.assert_allclose(p1.std, p2.std)

    def test_experiment_beats_majority(self):
        _, r = run_federated_experiment(params={"rounds": 10})
        self.assertGreater(r["federated"]["accuracy"], r["majority_baseline"]["accuracy"])


class TestDecision(unittest.TestCase):
    def test_fallback_without_model(self):
        d = decide(None, {"attendance_rate": 0.8}, None, 0.9)
        self.assertEqual(d["method"], "Rule-based fallback")
        self.assertEqual(d["risk_level"], "High Risk")

    def test_rule(self):
        self.assertEqual(rule_risk({"attendance_rate": 0.97, "absence_rate": 0.01, "late_entry_rate": 0.05})[0], "Low Risk")


class TestAgentsCore(unittest.TestCase):
    def test_recruitment(self):
        r = rank({"required_skills": "python, sql", "description": "python sql developer", "min_experience": 2},
                 [{"name": "a", "skills": "python, sql", "experience_years": 3, "text": "python sql"},
                  {"name": "b", "skills": "excel", "experience_years": 1, "text": "sales"}])
        self.assertEqual(r[0]["name"], "a")
        self.assertEqual(r[1]["missing"], ["python", "sql"])

    def test_absence_streak(self):
        rows = [{"attendance_date": date(2026, 5, d), "status": "Absent"} for d in (4, 5, 6)]
        self.assertTrue(any(a["type"] == "Absence streak" for a in analyse_employee(rows)))


if __name__ == "__main__":
    unittest.main()
