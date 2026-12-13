# ARCHITECTURE.md

## Layering

```
Frappe HRMS (standard DocTypes: Employee, Attendance, Leave, Appraisal, Job Applicant, ...)
        |
        | doc_events / Custom Fields (EXTEND, never override)
        v
hrms_ai/services/frappe_data.py        <- the ONLY place raw HR data is read
        |
hrms_ai/performance/feature_engineering.py   <- cleans + engineers features
        |
hrms_ai/models/{trainer,predictor,registry,persistence}.py   <- ML
        |
hrms_ai/explainability/{shap_explainer,explanation_generator,counterfactual}.py  <- XAI
        |
hrms_ai/performance/{risk,trend,recommendation}.py   <- decision support, business rules
        |
hrms_ai/agents/{performance_agent,attendance_agent,recruitment_agent,coordinator}.py
        |
hrms_ai/api/*.py (@frappe.whitelist())  <- the only entrypoint from Desk/JS
        |
Frappe DocTypes (AI Performance Analysis, AI Recommendation, AI Analysis Run, ...)
```

Each layer only calls the layer directly below it. Agents never touch
Frappe DocTypes directly except to read source data (via
`services/frappe_data.py`) and to persist their own output records —
they don't reach into HRMS core DocTypes to write anything.

## Why extend, never override

`hooks.py` uses only `doc_events` (e.g. `on_submit` on Appraisal,
`after_insert` on Employee Checkin / Job Applicant) and Custom Field
fixtures. No HRMS controller class is subclassed or monkey-patched.
This means an HRMS core update can't silently break this app's hook
into it — the worst case is a hook stops firing (which surfaces via
whichever workflow depended on it), rather than a controller override
becoming incompatible with new upstream code.

## Why the ML stack is scikit-learn, not XGBoost/LightGBM/CatBoost by default

`requirements.txt` only hard-requires scikit-learn. `models/trainer.py`
compares RandomForest and GradientBoosting by default, and *also*
detects and includes XGBoost/LightGBM/CatBoost automatically if they
happen to be installed (`extra_models()` in `trainer.py`). This keeps
the guaranteed install path to a single `pip install -r requirements.txt`
that doesn't require compiled boosting-library toolchains that may not
build cleanly on every student's machine, while still satisfying "where
the dataset supports it, compare appropriate models" — the comparison
is real; the *candidate set* is just conservative by default.

## Why FedAvg is hand-implemented instead of using Flower

Flower's client/server model assumes long-running, independently
addressable processes communicating over gRPC. Frappe's execution
model is request/response plus background workers (`frappe.enqueue`),
which doesn't map cleanly onto "N long-lived client processes + 1
server process" without introducing an entirely separate service to
operate and keep running (outside `bench`'s process model). The direct
FedAvg implementation in `federated/strategy.py` + `client.py` +
`server.py` runs the whole simulation inside a single background job,
is fully inspectable Python (good for a viva), and satisfies "implement
at least FedAvg" without adding an operational dependency your bench
doesn't already manage.

**What crosses the "aggregator" boundary**: only `coef_`/`intercept_`
arrays from an `SGDClassifier` (see `federated/client.py`'s
`local_train()` — the raw per-employee feature rows never leave that
function's local scope). This is checked structurally in
`tests/test_federated_strategy.py::test_no_raw_data_in_params`.

**Why a linear model (`SGDClassifier`) for the federated path
specifically, while the non-federated pipeline uses tree ensembles**:
tree ensemble parameters (split thresholds, leaf structures across
different trees) cannot be meaningfully averaged the way linear model
weights can. FedAvg fundamentally requires parameters that live in the
same vector space across clients — that's satisfied by a linear model's
coefficient vector, not by an arbitrary forest structure. This is a
real mathematical constraint, not a simplification of convenience.

## Why counterfactuals use a greedy feature-search instead of DiCE

DiCE works best against a single differentiable (or at least
consistently queryable) model and a representative background dataset.
On a fresh install there is no representative dataset yet (section 40
of the original spec explicitly forbids fabricating one), and the
rule-based fallback predictor isn't a single model object DiCE can
introspect. `explainability/counterfactual.py` instead re-runs the
*actual* prediction function (`models/predictor.predict`) after
incrementally adjusting one actionable feature at a time, and only
reports a change if it verifiably flips the predicted risk band. This
is slower and less exhaustive than DiCE's optimization-based search,
but every claim it makes ("changing X flips risk to Y") is directly
verifiable by re-running the same function — there's no possibility of
it fabricating a plausible-sounding but untested suggestion.

## Why SHAP has a fallback

`explainability/shap_explainer.py` tries `shap.TreeExplainer` first
(works for RandomForest/GradientBoosting/XGBoost/LightGBM). If SHAP
isn't installed, or `TreeExplainer` fails on a given model/version
combination, it falls back to a documented sensitivity analysis
(perturb one feature at a time, measure the change in the *same*
prediction function's output). The fallback is clearly labeled in the
returned `method` field and in the generated explanation text — the
app never silently swaps methods without saying so.

## Historical records, not overwritten state

`AI Performance Analysis` is `autoname: format:AIPA-{employee}-{#####}`
— every analysis run creates a new record. `Employee.latest_performance_class`
and `Employee.latest_risk_level` are denormalized "current state" fields
for quick display/filtering, but the historical trail lives in the AI
Performance Analysis list, which `performance/trend.py` reads to compute
Improving/Stable/Declining trend direction.

## Permission model

`hooks.py` wires `permission_query_conditions` + `has_permission` for
`AI Performance Analysis` and `AI Recommendation` (see
`utils/permissions.py`). The rule: System Manager and HR Manager see
everything; HR User sees Recommendations but only their own linked
Employee's Analysis records; an Employee self-service user (identified
via `Employee.user_id`) only ever sees records tied to their own
Employee record. This deliberately reuses Frappe's own Employee/User
linkage rather than inventing a parallel branch/department permission
system on top of it.

## Known environment-dependent points (verify on your HRMS version)

- `fixtures/custom_field.json` uses `insert_after: "employment_details"`
  (Employee) and `insert_after: "final_score"` (Appraisal). These are
  standard HRMS v16 fieldnames at the time of writing, but HRMS field
  layouts do change between minor versions — if a field doesn't appear
  where expected after migrate, check Desk → Customize Form for the
  actual fieldname on your installed HRMS version and adjust the fixture.
- `services/frappe_data.get_latest_appraisal()` reads `appraisal.final_score`
  and an `appraisal_kra` child table — confirm these fieldnames match
  your HRMS version's Appraisal DocType (Customize Form → Appraisal).
- `Employee Performance Feedback` is treated as optional
  (`frappe_data.get_feedback_score` checks `frappe.db.exists("DocType", ...)`
  first) since not every HRMS v16 install ships with 360-feedback enabled.

## What is NOT implemented (explicitly, not silently)

- A dedicated Frappe Desk button to start Federated Training Run from
  the list view (currently: create the doc, add branches, call
  `doc.start()` via console/API — a "Start Training" custom button can
  be added to `federated_training_run.js` as a follow-up).
- Workflow states (section 24: Draft → Manager Review → AI Analysis →
  HR Review → Approved) are described here but not shipped as a Frappe
  Workflow DocType record in this build — the `doc_events` hook already
  achieves the practical effect (AI analysis runs on submit, human
  review happens via the Recommendation/ToDo flow), but a formal
  Workflow document was out of scope for this pass. Add one via
  Desk → Workflow if your review specifically requires the visual
  state-machine artifact.
