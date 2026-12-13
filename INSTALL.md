# INSTALL.md

## 1. Prerequisites

- Frappe Framework v16 bench already set up and working
- Frappe HRMS v16 already installed on the target site
- Python >= 3.10 (matching your bench's environment)
- Redis and MariaDB running (as required by any Frappe bench)
- Node/Yarn (only needed for `bench build`, as with any Frappe app)

Run the environment check script first:

```bash
cd ~/frappe-bench
./env/bin/python apps/hrms_ai/scripts/check_environment.py
```

If it reports missing packages, install them (step 3 below) before
proceeding.

## 2. Get the app into your bench

```bash
cd ~/frappe-bench
unzip /path/to/hrms_ai_complete.zip -d apps/
# This should produce: ~/frappe-bench/apps/hrms_ai/
```

If your bench normally manages apps via `bench get-app`, you can instead
place this folder wherever `bench get-app` would have cloned it — the
important part is that `apps/hrms_ai` contains `setup.py`.

## 3. Install Python dependencies

```bash
./env/bin/pip install -r apps/hrms_ai/requirements.txt
```

This installs: scikit-learn, numpy, pandas, shap, joblib (frappe/hrms
are assumed already present in your bench).

> Note: XGBoost/LightGBM/CatBoost are **not** hard requirements. If you
> `pip install` them separately, `models/trainer.py` will automatically
> include them in its model comparison (see `ARCHITECTURE.md`).

## 4. Register the app with your bench

If your bench doesn't already know about this app folder:

```bash
bench setup requirements
```

(This re-scans `apps/` and links installed apps into the bench's environment.)

## 5. Install onto your site

Replace `hrms.local` with your actual site name.

```bash
bench --site hrms.local install-app hrms_ai
bench --site hrms.local migrate
bench build
bench restart
```

Expected outcome:
- 6 new DocTypes appear (AI Performance Analysis, AI Recommendation, AI
  Model Registry, AI Analysis Run, Performance Feature Snapshot,
  Federated Training Run — plus its child table).
- New fields appear on Employee ("AI Intelligence" section) and
  Appraisal ("AI Performance Intelligence" section).
- A new Role, "AI Service User", exists (Role List).
- A new Workspace, "HR Intelligence", appears in the sidebar.
- 5 new reports appear under that workspace.

## 6. Create at least one Active AI Model Registry entry

A patch (`patches/v0_0/create_default_model_registry_entry.py`) runs
automatically on first migrate and creates a baseline "Performance
Baseline Model" registry entry with `status = Active` if none exists,
so `run_performance_analysis` has something to reference immediately
(it will use the rule-based fallback predictor until you train a real
model — see `TESTING.md` step 5).

## 7. Uninstalling cleanly

```bash
bench --site hrms.local uninstall-app hrms_ai
bench --site hrms.local migrate
```

This removes the app's DocTypes and data. Custom Fields added to
Employee/Appraisal are removed as part of standard Frappe app
uninstall behavior (they were shipped as fixtures owned by this app's
module). Back up first if you have real data you want to keep.

## Troubleshooting

- **"App hrms_ai not found"** — confirm `apps/hrms_ai/hrms_ai/hooks.py`
  exists and that `apps.txt` / `sites/apps.txt` includes `hrms_ai`
  (bench usually manages this automatically after `install-app`).
- **Migration fails on a Custom Field `insert_after`** — open
  `hrms_ai/fixtures/custom_field.json` and change the `insert_after`
  value for the failing field to a fieldname that actually exists on
  your HRMS version's Employee/Appraisal DocType (Desk → Customize
  Form is the easiest way to find real fieldnames).
- **`ModuleNotFoundError: No module named 'sklearn'` (or shap/joblib)**
  — you skipped step 3; re-run the pip install inside your bench's
  virtualenv (`./env/bin/pip install ...`, not your system Python).
- **Background jobs never seem to run** — confirm your bench's worker
  process (`bench worker` or the supervisor-managed workers) is
  actually running; `run_performance_analysis` enqueues to the `short`
  queue and `Federated Training Run.start()` enqueues to `long`.
