import frappe


@frappe.whitelist()
def analyze_employee(employee):
    """Run the Performance Intelligence Agent for one employee."""
    if not employee:
        frappe.throw("Employee is required.")

    if not frappe.db.exists("Employee", employee):
        frappe.throw("Employee does not exist.")

    from hrms_ai.intelligence.api import analyze_employee as _analyze
    return _analyze(employee, refresh_snapshot=1)
