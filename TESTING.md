# TESTING.md

This is the manual verification checklist you should work through
after installing, since this build could not run a live `bench migrate`
itself. Each step tells you what to do and what "pass" looks like.

## 0. Static checks you can run immediately (no bench needed)

From inside the unzipped `hrms_ai/` folder:

```bash
# All Python files parse
find hrms_ai -name "*.py" -exec python3 -c "import ast,sys; ast.parse(open(sys.argv[1]).read())" {} \;

# All JSON files are well-formed
find hrms_ai -name "*.json" -exec python3 -c "import json,sys; json.load(open(sys.argv[1]))" {} \;
```

Both should complete with no output (no errors). These were run during
the build of this app and passed.

## 1. Pure-logic unit tests (no bench needed)

These test the ML/XAI/federated math directly and were **actually
executed and passed** during the build of this app:

```bash
pip install pytest scikit-learn numpy shap joblib --break-system-packages
cd hrms_ai
PYTHONPATH=. python3 -m pytest hrms_ai/tests/test_predictor.py \
  hrms_ai/tests/test_federated_strategy.py \
  hrms_ai/tests/test_explainability.py \
  hrms_ai/tests/test_trainer.py -v
```

Expected: 15 tests pass. `test_trainer.py` genuinely trains and
compares RandomForest vs GradientBoosting on synthetic data - this is
real scikit-learn execution, not a mock.

(Note: these four modules only need `frappe.utils.flt/nowdate` at
import time transitively; inside your bench's own Python environment
frappe is already installed for real, so you don't need any stub - just
run `bench --site <site> run-tests --app hrms_ai` per step 2 instead of
the standalone pytest command above once you're on a real bench.)

## 2. Frappe-dependent tests (run inside your bench)

```bash
bench --site hrms.local run-tests --app hrms_ai
```

This runs `hrms_ai/tests/test_integration.py`, which checks:
- All 6 custom DocTypes exist post-install
- The "AI Service User" role exists
- Custom fields exist on Employee and Appraisal
- AI Model Registry enforces "one Active model per type/branch"
- Assigning an AI Recommendation creates a linked ToDo
- The full agent pipeline (Frappe → Agent → ML → XAI → Recommendation →
  DocType) runs end-to-end, if at least one Employee record exists

Some tests `skipTest()` gracefully if your site has no Employee data
yet — that's expected on a brand new site, not a failure.

## 3. Manual installation checklist

Work through `INSTALL.md` steps 1–6, then confirm in Desk:

- [ ] Desk → Workspaces → "HR Intelligence" appears and opens without error
- [ ] Desk → Role List → "AI Service User" exists
- [ ] Desk → DocType List → all 6 custom DocTypes listed under module "HRMS AI"
- [ ] Open any Employee → "AI Intelligence" section visible (collapsed by default)
- [ ] Open any submitted Appraisal → "AI Performance Intelligence" section visible,
      "Run AI Performance Analysis" button appears under a new "AI Intelligence" button group

## 4. End-to-end demo flow (section 46 of your spec)

1. Create/confirm a Company, Branch, Department, Designation, Employee (or use existing HRMS test data).
2. Add a few Employee Checkin and Attendance records for that employee (or import via Data Import).
3. Add a Leave Application (approved) if you want leave-based features populated.
4. Create an Appraisal Cycle, Appraisal Template, and an Appraisal for the employee; add KRA/goal scores.
5. **Submit** the Appraisal.
   → This fires `on_appraisal_submit`, which automatically queues a Performance Agent run.
6. Alternatively, click **"Run AI Performance Analysis"** on the Appraisal form manually.
7. Wait a few seconds (worker processes the queued job) — a toast notification
   ("AI Performance Analysis completed for ...") should appear.
8. Refresh the Appraisal — "AI Performance Analysis" link field is now populated,
   AI Risk Level / AI Confidence fields are filled in.
9. Open the linked **AI Performance Analysis** record — check:
   - Performance Score / Class / Risk Level / Confidence are populated
   - "Prediction Explanation" contains readable text (not raw JSON)
   - "Feature Contributions" contains a JSON dict of per-feature values
   - "Counterfactual Explanation" contains either a concrete what-if suggestion
     or a transparent explanation of why none was found
10. Open **AI Recommendation** list, filtered by that Employee — at least one
    record should exist, linked back to the analysis.
11. If a recommendation has "Assigned To" set, check **ToDo** list — a matching ToDo should exist.
12. Open the **HR Intelligence** workspace → open each of the 5 reports — confirm they load without error
    (they may show 0 rows if analysis hasn't been run yet for any employee).
13. To test federated learning: create at least 2 Branches with a few Employees
    each (ideally with some Appraisal/Attendance history), then create a new
    **Federated Training Run**, add those branches under "Participating Branches",
    save, and call `doc.start()` (via the console or a future dedicated UI button) —
    or use the whitelisted API directly:
    ```python
    frappe.call("hrms_ai.api.federated.start_federated_training",
                branches=["Branch A", "Branch B"], rounds=3)
    ```
    Check the Federated Training Run record afterward — `status` should become
    "Completed", `round_log` should contain per-round JSON, and `global_model`
    should link to a new "Federated Global" AI Model Registry entry.

## 5. Training a real model (optional, recommended before a live demo)

Once you have real Appraisal/Attendance history for a reasonable number of
employees (a few dozen, ideally spread across performance levels), train
an actual model instead of relying on the rule-based fallback:

```python
# bench --site hrms.local console
from hrms_ai.performance.feature_engineering import build_feature_vector, as_ordered_vector
from hrms_ai.models.trainer import train_and_select
from hrms_ai.models.registry import register_trained_model
import frappe

employees = frappe.get_all("Employee", filters={"status": "Active"}, pluck="name")
X, y = [], []
for emp in employees:
    try:
        fv = build_feature_vector(emp)
    except Exception:
        continue
    label = frappe.db.get_value("AI Performance Analysis", {"employee": emp}, "performance_class")
    if label:
        X.append(as_ordered_vector(fv["features"]))
        y.append(label)

result = train_and_select(X, y)
register_trained_model(result, dataset_version="manual-v1")
```

After this, `predictor.predict()` will use the trained model (method
`"trained_model"`) instead of the rule-based fallback, and SHAP will
have a real tree model to explain.

## What "pass" means overall

If sections 1–4 above complete as described, the core end-to-end claim
of the project — Frappe HRMS → Agent → ML → XAI → Decision Support →
Frappe records → Dashboard, plus a working FedAvg simulation — is
verified on your machine. Section 5 upgrades the demo from "rule-based
fallback with honest labeling" to "genuinely trained model" once you
have real data.
