"""Attendance Intelligence Agent."""
import frappe
from frappe.utils import add_days, getdate

from ..config import DEFAULT_PERIOD_START, DEFAULT_PERIOD_END
from ..core.attendance import analyse_employee
from ..frappe_io import extract, store

SEV_TO_PRIORITY = {"High": "High", "Medium": "Medium", "Low": "Low"}


class AttendanceAgent:
    name = "Attendance Agent"

    def __init__(self, period_start=None, period_end=None):
        self.start = str(period_start or DEFAULT_PERIOD_START)
        self.end = str(period_end or DEFAULT_PERIOD_END)

    def run(self, employees=None, create_recommendations=True):
        employees = employees or extract.active_employees()
        team = extract.team_absence_rate(self.start, self.end)
        out = []
        with store.Run(self.name, {"period": [self.start, self.end]}) as run:
            for emp in employees:
                rows = frappe.get_all("Attendance",
                                      filters={"employee": emp, "docstatus": ["<", 2],
                                               "attendance_date": ["between", [self.start, self.end]]},
                                      fields=["attendance_date", "status", "late_entry"])
                alerts = analyse_employee(rows, team)
                name = frappe.db.get_value("Employee", emp, "employee_name")
                for a in alerts:
                    if create_recommendations and not self._open_duplicate(emp, a["type"]):
                        store.insert("AI Recommendation", {
                            "employee": emp, "employee_name": name, "source_agent": self.name,
                            "category": "Attendance", "title": a["type"],
                            "priority": SEV_TO_PRIORITY[a["severity"]], "status": "Open",
                            "description": a["detail"] + "\nAdvisory only: verify with the employee "
                                                         "and manager before any action.",
                            "due_date": add_days(getdate(), 14)})
                out.append({"employee": emp, "employee_name": name, "alerts": alerts})
                run.processed += 1
                run.log(f"{emp}: {len(alerts)} alert(s)")
        return {"run": run.doc.name, "team_absence_rate": team, "results": out}

    @staticmethod
    def _open_duplicate(emp, title):
        return frappe.db.exists("AI Recommendation", {"employee": emp, "title": title,
                                                      "source_agent": "Attendance Agent",
                                                      "status": ["in", ["Open", "In Progress"]]})
