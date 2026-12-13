"""Generate the demo datasets (deterministic, seed=2026).

Outputs into intelligence/data/:
  branch_a_chennai.csv, branch_b_bengaluru.csv, branch_c_coimbatore.csv
      Simulated branch-level employee feature datasets for Federated Learning.
      Features are computed by core.features.build_features from simulated
      daily Attendance / Leave / Goal records, i.e. the SAME code path used on
      real HRMS data. Branches are deliberately non-IID (different sizes,
      engagement levels, punctuality, missing biometric hours).
  job_openings.csv, job_applicants.csv
      Recruitment demo data (fictional people, no real personal data).

Run:  python -m hrms_ai.intelligence.generate_datasets   (from apps/hrms_ai)
"""
import csv
import os
from datetime import date, timedelta

import numpy as np

from .config import ALL_SNAPSHOT_FEATURES, CLASSES, DEFAULT_PERIOD_START, DEFAULT_PERIOD_END
from .core.features import build_features

SEED = 2026
BRANCHES = [
    # name, file, n, engagement mean, absence shift, late shift, hours missing share
    ("Branch A - Chennai HQ", "branch_a_chennai.csv", 180, 0.25, 0.0, 0.0, 0.00),
    ("Branch B - Bengaluru", "branch_b_bengaluru.csv", 140, -0.05, 0.1, 0.6, 0.05),
    ("Branch C - Coimbatore", "branch_c_coimbatore.csv", 100, -0.25, 0.3, -0.2, 0.30),
]


def sig(x):
    return 1 / (1 + np.exp(-x))


def workdays(start, end):
    d, out = start, []
    while d <= end:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def simulate_employee(rng, z, trend, a_shift, l_shift, hours_missing, days):
    n_leave = int(min(12, rng.poisson(max(1.0, 4.5 - 0.8 * z))))
    leave_days = set(rng.choice(len(days), n_leave, replace=False).tolist())
    att = []
    for i, d in enumerate(days):
        m = (d.year - days[0].year) * 12 + d.month - days[0].month  # month index 0..5
        drift = -trend * (m - 2.5) * 0.25            # negative trend => worse later
        if i in leave_days:
            att.append({"attendance_date": d, "status": "On Leave"})
            continue
        u = rng.random()
        p_abs = sig(-3.1 - 0.75 * z + a_shift + drift)
        p_half = sig(-3.7 - 0.3 * z)
        if u < p_abs:
            att.append({"attendance_date": d, "status": "Absent"})
            continue
        status = "Half Day" if u < p_abs + p_half else ("Work From Home" if rng.random() < 0.08 else "Present")
        late = rng.random() < sig(-2.0 - 0.8 * z + l_shift + 0.5 * drift)
        early = rng.random() < sig(-2.7 - 0.6 * z)
        hrs = 0.0 if hours_missing else max(3.0, rng.normal(8.0 + 0.4 * z, 0.6))
        if status == "Half Day" and hrs:
            hrs /= 2
        att.append({"attendance_date": d, "status": status, "late_entry": int(late),
                    "early_exit": int(early), "working_hours": round(hrs, 2)})
    goals = [{"progress": float(np.clip(100 * rng.normal(0.62 + 0.15 * z, 0.15), 0, 100)), "is_group": 0}
             for _ in range(rng.integers(3, 6))]
    leave_apps = [{"total_leave_days": n_leave}] if n_leave else []
    allocations = [{"total_leaves_allocated": 12}]
    return {"attendance": att, "leave_apps": leave_apps, "allocations": allocations, "goals": goals,
            "appraisals": [], "feedbacks": []}


def generate_branch_data(out_dir):
    rng = np.random.default_rng(SEED)
    s = date.fromisoformat(DEFAULT_PERIOD_START)
    e = date.fromisoformat(DEFAULT_PERIOD_END)
    days = workdays(s, e)
    all_rows = []
    for name, fn, n, mu, a_shift, l_shift, miss in BRANCHES:
        for i in range(n):
            z = rng.normal(mu, 1.0)
            trend = rng.normal(0.25 * z, 0.4)
            raw = simulate_employee(rng, z, trend, a_shift, l_shift, rng.random() < miss, days)
            feats, _ = build_features(raw, s, e)
            # Appraisal outcome: latent engagement + trend + noise (1..5 scale)
            final = float(np.clip(3.1 + 0.65 * z + 0.35 * trend + rng.normal(0, 0.45), 1, 5))
            feats["appraisal_score"] = round(final, 3)
            feats["kra_score"] = round(float(np.clip(final + rng.normal(0, 0.25), 1, 5)), 3)
            feats["feedback_score"] = round(float(np.clip(final + rng.normal(0, 0.35), 1, 5)), 3)
            all_rows.append({"employee_id": f"SYN-{fn[7].upper()}-{i + 1:04d}", "branch": name, **feats})
    # Band by pooled quantiles: bottom 30% High Risk, top 30% Low Risk.
    scores = np.array([r["appraisal_score"] for r in all_rows])
    q30, q70 = np.quantile(scores, [0.30, 0.70])
    for r in all_rows:
        sc = r["appraisal_score"]
        r["performance_band"] = "High Risk" if sc < q30 else ("Low Risk" if sc >= q70 else "Medium Risk")
    cols = ["employee_id", "branch"] + ALL_SNAPSHOT_FEATURES + ["performance_band"]
    for name, fn, *_ in BRANCHES:
        with open(os.path.join(out_dir, fn), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for r in all_rows:
                if r["branch"] == name:
                    w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})
    return {"thresholds": {"high_risk_below": round(float(q30), 3), "low_risk_from": round(float(q70), 3)},
            "counts": {b[0]: b[2] for b in BRANCHES}}


OPENINGS = [
    ("Python Developer", "Software Developer", "Engineering", 2,
     "python, django, rest api, sql, git",
     "Build and maintain backend services and REST APIs in Python. Work with SQL databases, "
     "write unit tests and collaborate through Git based code review."),
    ("Data Analyst", "Analyst", "Analytics", 1,
     "sql, excel, power bi, python, statistics",
     "Analyse HR and business data, build Power BI dashboards, write SQL queries and present "
     "statistical insights to stakeholders."),
    ("HR Executive", "HR Executive", "Human Resources", 2,
     "recruitment, onboarding, payroll, labour law, communication",
     "Handle end-to-end recruitment and onboarding, coordinate payroll inputs and ensure "
     "compliance with labour law. Strong communication required."),
    ("Frappe ERPNext Consultant", "Consultant", "Engineering", 3,
     "frappe, erpnext, python, javascript, mariadb",
     "Implement and customise ERPNext on the Frappe framework: DocTypes, server scripts, "
     "reports and integrations. MariaDB and JavaScript knowledge needed."),
    ("Machine Learning Engineer", "ML Engineer", "Analytics", 2,
     "python, machine learning, scikit-learn, pandas, statistics",
     "Develop, evaluate and deploy machine learning models with scikit-learn and pandas. "
     "Strong statistics and model evaluation skills."),
]

SKILL_POOL = ["python", "django", "rest api", "sql", "git", "excel", "power bi", "statistics",
              "recruitment", "onboarding", "payroll", "labour law", "communication", "frappe",
              "erpnext", "javascript", "mariadb", "machine learning", "scikit-learn", "pandas",
              "react", "java", "tableau", "docker", "aws", "customer service", "sales"]
FIRST = ["Aarav", "Diya", "Karthik", "Meera", "Rahul", "Sneha", "Vikram", "Ananya", "Arjun", "Priya",
         "Rohan", "Kavya", "Siddharth", "Lakshmi", "Nikhil", "Pooja", "Harish", "Divya", "Manoj", "Nisha",
         "Suresh", "Revathi", "Ajay", "Deepika", "Ganesh"]
LAST = ["Iyer", "Nair", "Reddy", "Sharma", "Menon", "Pillai", "Rao", "Kumar", "Das", "Varma"]


def generate_recruitment(out_dir):
    rng = np.random.default_rng(SEED + 1)
    with open(os.path.join(out_dir, "job_openings.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["job_title", "designation", "department", "min_experience", "required_skills", "description"])
        for o in OPENINGS:
            w.writerow([o[0], o[1], o[2], o[3], o[4], o[5]])
    rows, used = [], set()
    for k in range(50):
        o = OPENINGS[k % len(OPENINGS)]
        req = [s.strip() for s in o[4].split(",")]
        fit = rng.random()                          # how well this applicant fits
        skills = {s for s in req if rng.random() < 0.25 + 0.7 * fit}
        skills |= set(rng.choice(SKILL_POOL, rng.integers(1, 4), replace=False).tolist())
        exp = round(float(max(0, rng.normal(o[3] * (0.5 + fit), 1.0))), 1)
        while True:
            nm = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
            if nm not in used:
                used.add(nm)
                break
        email = nm.lower().replace(" ", ".") + "@example.com"
        sk = ", ".join(sorted(skills))
        letter = (f"I have {exp} years of experience. I have worked with {sk}. "
                  f"I am applying for the {o[0]} role and am keen to contribute to the {o[2]} team.")
        rows.append([nm, email, o[0], sk, exp, letter])
    with open(os.path.join(out_dir, "job_applicants.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["applicant_name", "email_id", "job_title", "skills", "experience_years", "cover_letter"])
        w.writerows(rows)


def main():
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(out, exist_ok=True)
    info = generate_branch_data(out)
    generate_recruitment(out)
    print(info)


if __name__ == "__main__":
    main()
