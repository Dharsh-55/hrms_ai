"""Feature engineering from raw HRMS records (pure Python).

Input: plain lists of dicts, exactly as frappe.get_all returns them.
Output: a dict of feature values + per-source counts + data quality score.
The same definitions are used by the synthetic dataset generator, so the
model sees one consistent feature space.
"""
from datetime import date, datetime

PRESENT_LIKE = {"Present", "Work From Home"}


def _d(v):
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    return datetime.strptime(str(v)[:10], "%Y-%m-%d").date()


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _slope(ys):
    """Least-squares slope of ys against 0..n-1."""
    n = len(ys)
    if n < 2:
        return None
    mx = (n - 1) / 2
    my = sum(ys) / n
    num = sum((i - mx) * (y - my) for i, y in enumerate(ys))
    den = sum((i - mx) ** 2 for i in range(n))
    return num / den if den else 0.0


def attendance_features(attendance):
    present = sum(1 for a in attendance if a.get("status") in PRESENT_LIKE)
    half = sum(1 for a in attendance if a.get("status") == "Half Day")
    absent = sum(1 for a in attendance if a.get("status") == "Absent")
    on_leave = sum(1 for a in attendance if a.get("status") == "On Leave")
    expected = present + half + absent  # days the employee was expected to work
    worked = [a for a in attendance if a.get("status") in PRESENT_LIKE or a.get("status") == "Half Day"]
    out = {
        "attendance_rate": None, "absence_rate": None, "half_day_rate": None,
        "late_entry_rate": None, "early_exit_rate": None, "average_working_hours": None,
        "performance_trend": None,
    }
    if expected:
        out["attendance_rate"] = (present + 0.5 * half) / expected
        out["absence_rate"] = absent / expected
        out["half_day_rate"] = half / expected
    if worked:
        out["late_entry_rate"] = sum(1 for a in worked if a.get("late_entry")) / len(worked)
        out["early_exit_rate"] = sum(1 for a in worked if a.get("early_exit")) / len(worked)
        hrs = [float(a.get("working_hours") or 0) for a in worked]
        hrs = [h for h in hrs if h > 0]  # 0 = no checkin data, treat as missing
        out["average_working_hours"] = _mean(hrs)

    # Monthly attendance-rate slope (percentage points per month).
    months = {}
    for a in attendance:
        st = a.get("status")
        if st not in PRESENT_LIKE and st not in ("Half Day", "Absent"):
            continue
        k = _d(a["attendance_date"]).strftime("%Y-%m")
        p, e = months.get(k, (0.0, 0))
        p += 1.0 if st in PRESENT_LIKE else (0.5 if st == "Half Day" else 0.0)
        months[k] = (p, e + 1)
    series = [months[k][0] / months[k][1] for k in sorted(months) if months[k][1]]
    s = _slope(series)
    out["performance_trend"] = s * 100 if s is not None else None
    counts = {"attendance": len(attendance), "expected_days": expected,
              "on_leave_days": on_leave, "months": len(series)}
    return out, counts


def leave_features(leave_apps, allocations):
    taken = sum(float(l.get("total_leave_days") or 0) for l in leave_apps)
    allocated = sum(float(a.get("total_leaves_allocated") or 0) for a in allocations)
    util = min(taken / allocated, 1.5) if allocated else None
    return {"leave_utilization": util}, {"leave_applications": len(leave_apps),
                                         "leave_allocations": len(allocations)}


def goal_features(goals):
    prog = [float(g.get("progress") or 0) / 100.0 for g in goals if not g.get("is_group")]
    return {"goal_completion_rate": _mean(prog)}, {"goals": len(prog)}


def appraisal_features(appraisals, feedbacks):
    ap = appraisals[0] if appraisals else {}
    fb = _mean([float(f.get("total_score") or 0) for f in feedbacks]) if feedbacks else None
    return ({
        "kra_score": ap.get("total_score"),
        "appraisal_score": ap.get("final_score"),
        "feedback_score": fb if fb is not None else ap.get("avg_feedback_score"),
    }, {"appraisals": len(appraisals), "feedbacks": len(feedbacks)})


def data_quality(features, counts, working_days_in_period):
    """0..1. Coverage of attendance days + completeness of model inputs."""
    from ..config import MODEL_FEATURES
    present = sum(1 for f in MODEL_FEATURES if features.get(f) is not None)
    completeness = present / len(MODEL_FEATURES)
    covered = counts.get("expected_days", 0) + counts.get("on_leave_days", 0)
    coverage = min(covered / working_days_in_period, 1.0) if working_days_in_period else 0
    return round(0.6 * completeness + 0.4 * coverage, 4)


def working_days(start, end):
    start, end = _d(start), _d(end)
    n, d = 0, start
    from datetime import timedelta
    while d <= end:
        if d.weekday() < 5:
            n += 1
        d += timedelta(days=1)
    return n


def build_features(raw, period_start, period_end):
    """raw = dict(attendance, leave_apps, allocations, goals, appraisals, feedbacks)."""
    feats, counts = {}, {}
    for fn, args in (
        (attendance_features, (raw.get("attendance", []),)),
        (leave_features, (raw.get("leave_apps", []), raw.get("allocations", []))),
        (goal_features, (raw.get("goals", []),)),
        (appraisal_features, (raw.get("appraisals", []), raw.get("feedbacks", []))),
    ):
        f, c = fn(*args)
        feats.update(f)
        counts.update(c)
    feats["data_quality_score"] = data_quality(feats, counts, working_days(period_start, period_end))
    for k, v in list(feats.items()):
        if isinstance(v, float):
            feats[k] = round(v, 6)
    return feats, counts
