"""Read-only extraction of HRMS records for one employee and period."""
import frappe


def employee_info(employee):
    return frappe.db.get_value("Employee", employee,
                               ["name", "employee_name", "department", "designation", "branch", "status",
                                "date_of_joining", "company"], as_dict=True)


def active_employees():
    return frappe.get_all("Employee", filters={"status": "Active"}, pluck="name", order_by="name")


def raw_records(employee, start, end):
    att = frappe.get_all("Attendance",
                         filters={"employee": employee, "docstatus": ["<", 2],
                                  "attendance_date": ["between", [start, end]]},
                         fields=["attendance_date", "status", "late_entry", "early_exit", "working_hours"],
                         order_by="attendance_date asc")
    leave_apps = frappe.get_all("Leave Application",
                                filters={"employee": employee, "docstatus": ["<", 2], "status": "Approved",
                                         "from_date": ["<=", end], "to_date": [">=", start]},
                                fields=["leave_type", "from_date", "to_date", "total_leave_days"])
    allocations = frappe.get_all("Leave Allocation",
                                 filters={"employee": employee, "docstatus": ["<", 2],
                                          "from_date": ["<=", end], "to_date": [">=", start]},
                                 fields=["leave_type", "total_leaves_allocated"])
    goals = frappe.get_all("Goal", filters={"employee": employee},
                           fields=["name", "progress", "is_group", "appraisal_cycle"])
    appraisals = frappe.get_all("Appraisal", filters={"employee": employee, "docstatus": ["<", 2]},
                                fields=["name", "appraisal_cycle", "final_score", "total_score",
                                        "avg_feedback_score", "self_score"],
                                order_by="creation desc", limit=1)
    feedbacks = frappe.get_all("Employee Performance Feedback",
                               filters={"employee": employee, "docstatus": ["<", 2]},
                               fields=["total_score"])
    return {"attendance": att, "leave_apps": leave_apps, "allocations": allocations, "goals": goals,
            "appraisals": appraisals, "feedbacks": feedbacks}


def goal_feature_leaks():
    """True if any Appraisal Cycle derives KRA scores from goal progress, in which
    case goal_completion_rate partially encodes the target and must be dropped."""
    if not frappe.get_meta("Appraisal Cycle").has_field("kra_evaluation_method"):
        return False
    methods = frappe.get_all("Appraisal Cycle", pluck="kra_evaluation_method")
    return any(m and "Automated" in m for m in methods)


def team_absence_rate(start, end):
    rows = frappe.db.sql("""
        select sum(status='Absent') a, sum(status in ('Present','Work From Home','Half Day','Absent')) e
        from `tabAttendance` where docstatus < 2 and attendance_date between %s and %s""", (start, end), as_dict=True)
    r = rows[0] if rows else {}
    return (r.get("a") or 0) / r["e"] if r.get("e") else None
