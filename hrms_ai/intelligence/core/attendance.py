"""Attendance Intelligence: explainable anomaly detection on Attendance rows."""
from collections import defaultdict
from datetime import datetime, date


def _d(v):
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    return datetime.strptime(str(v)[:10], "%Y-%m-%d").date()


def analyse_employee(rows, team_absence_rate=None):
    """rows: Attendance dicts for one employee. Returns list of alerts."""
    rows = sorted(rows, key=lambda r: _d(r["attendance_date"]))
    alerts = []
    absences = [r for r in rows if r["status"] == "Absent"]
    expected = [r for r in rows if r["status"] in ("Present", "Work From Home", "Half Day", "Absent")]

    # 1. consecutive absence streak (>= 3 working records)
    streak, best, best_end = 0, 0, None
    for r in rows:
        if r["status"] == "Absent":
            streak += 1
            if streak > best:
                best, best_end = streak, r["attendance_date"]
        elif r["status"] != "On Leave":
            streak = 0
    if best >= 3:
        alerts.append({"type": "Absence streak", "severity": "High",
                       "detail": f"{best} consecutive unplanned absences ending {best_end}."})

    # 2. Monday/Friday pattern
    if len(absences) >= 3:
        mf = sum(1 for r in absences if _d(r["attendance_date"]).weekday() in (0, 4))
        share = mf / len(absences)
        if share >= 0.6:
            alerts.append({"type": "Weekend-adjacent absences", "severity": "Medium",
                           "detail": f"{mf} of {len(absences)} absences ({share:.0%}) fall on Mon/Fri "
                                     f"(about 40% expected by chance)."})

    # 3. late-entry trend: last 2 months vs earlier
    monthly = defaultdict(lambda: [0, 0])
    for r in rows:
        if r["status"] in ("Present", "Work From Home", "Half Day"):
            k = _d(r["attendance_date"]).strftime("%Y-%m")
            monthly[k][1] += 1
            monthly[k][0] += 1 if r.get("late_entry") else 0
    months = sorted(monthly)
    if len(months) >= 4:
        rate = lambda ms: sum(monthly[m][0] for m in ms) / max(1, sum(monthly[m][1] for m in ms))
        recent, before = rate(months[-2:]), rate(months[:-2])
        if recent - before >= 0.10 and recent >= 0.15:
            alerts.append({"type": "Rising late entries", "severity": "Medium",
                           "detail": f"Late-entry rate rose from {before:.0%} to {recent:.0%} in the last two months."})

    # 4. absence rate well above team
    if expected:
        ar = len(absences) / len(expected)
        if team_absence_rate is not None and ar >= max(0.08, 2 * team_absence_rate):
            alerts.append({"type": "Absence above team norm", "severity": "Medium",
                           "detail": f"Absence rate {ar:.1%} vs team {team_absence_rate:.1%}."})
    return alerts


def monthly_summary(rows):
    out = defaultdict(lambda: {"present": 0, "absent": 0, "half_day": 0, "on_leave": 0, "late": 0})
    for r in rows:
        k = _d(r["attendance_date"]).strftime("%Y-%m")
        s = r["status"]
        if s in ("Present", "Work From Home"):
            out[k]["present"] += 1
        elif s == "Absent":
            out[k]["absent"] += 1
        elif s == "Half Day":
            out[k]["half_day"] += 1
        elif s == "On Leave":
            out[k]["on_leave"] += 1
        if r.get("late_entry"):
            out[k]["late"] += 1
    return dict(sorted(out.items()))
