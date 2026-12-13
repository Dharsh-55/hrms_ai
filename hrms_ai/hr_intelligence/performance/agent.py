import frappe
from frappe.utils import today


class PerformanceAgent:

    def analyze_employee(self, employee):
        employee_data = self.collect_employee_data(employee)
        attendance_data = self.collect_attendance_data(employee)
        performance_data = self.collect_performance_data(employee)

        features = self.build_features(
            employee_data,
            attendance_data,
            performance_data
        )

        data_quality = self.assess_data_quality(features)

        intelligence = self.generate_intelligence(
            features,
            data_quality
        )
        analysis = self.save_analysis(
            employee_data,
            features,
            data_quality,
            intelligence
        )


        return {
            "analysis": analysis.name,
            "employee": employee_data["name"],
            "employee_name": employee_data["employee_name"],
            "features": features,
            "data_quality": data_quality,
            "analysis_status": analysis.analysis_status,
            "message": analysis.analysis_message,
            "intelligence": intelligence,
        }

    def collect_employee_data(self, employee):
        employee_doc = frappe.get_doc("Employee", employee)

        return {
            "name": employee_doc.name,
            "employee_name": employee_doc.employee_name,
            "designation": employee_doc.designation,
            "department": employee_doc.department,
            "branch": employee_doc.branch,
        }

    def collect_attendance_data(self, employee):
        attendance = frappe.get_all(
            "Attendance",
            filters={"employee": employee},
            fields=["attendance_date", "status"],
            order_by="attendance_date asc",
        )

        total_days = len(attendance)

        present_days = sum(
            1 for row in attendance
            if row.status == "Present"
        )

        absent_days = sum(
            1 for row in attendance
            if row.status == "Absent"
        )

        half_days = sum(
            1 for row in attendance
            if row.status == "Half Day"
        )

        attendance_rate = (
            present_days / total_days * 100
            if total_days
            else 0
        )

        return {
            "total_days": total_days,
            "present_days": present_days,
            "absent_days": absent_days,
            "half_days": half_days,
            "attendance_rate": round(attendance_rate, 2),
        }

    def collect_performance_data(self, employee):
        feedback_records = frappe.get_all(
            "Employee Performance Feedback",
            filters={"employee": employee},
            fields=[
                "name",
                "total_score",
                "appraisal",
                "appraisal_cycle",
            ],
        )

        if not feedback_records:
            return {
                "available": False,
                "record_count": 0,
                "average_score": None,
            }

        scores = [
            record.total_score
            for record in feedback_records
            if record.total_score is not None
        ]

        average_score = (
            sum(scores) / len(scores)
            if scores
            else None
        )

        return {
            "available": True,
            "record_count": len(feedback_records),
            "average_score": (
                round(average_score, 2)
                if average_score is not None
                else None
            ),
        }

    def build_features(
        self,
        employee_data,
        attendance_data,
        performance_data
    ):
        return {
            "designation": employee_data["designation"],
            "department": employee_data["department"],
            "branch": employee_data["branch"],

            "total_attendance_days":
                attendance_data["total_days"],

            "present_days":
                attendance_data["present_days"],

            "absent_days":
                attendance_data["absent_days"],

            "half_days":
                attendance_data["half_days"],

            "attendance_rate":
                attendance_data["attendance_rate"],

            "performance_feedback_available":
                performance_data["available"],

            "performance_feedback_count":
                performance_data["record_count"],

            "average_performance_score":
                performance_data["average_score"],
        }

    def assess_data_quality(self, features):
        minimum_attendance_days = 10

        attendance_days = features["total_attendance_days"]
        performance_available = features[
            "performance_feedback_available"
        ]

        issues = []

        if attendance_days < minimum_attendance_days:
            issues.append(
                f"Attendance data has only {attendance_days} "
                f"record(s); {minimum_attendance_days} are "
                "recommended for analysis."
            )

        if not performance_available:
            issues.append(
                "No Employee Performance Feedback records "
                "are available."
            )

        return {
            "attendance_status": (
                "Sufficient"
                if attendance_days >= minimum_attendance_days
                else "Insufficient"
            ),
            "performance_data_status": (
                "Available"
                if performance_available
                else "Not Available"
            ),
            "issues": issues,
            "overall_status": (
                "Ready for Analysis"
                if not issues
                else "Insufficient Data"
            ),
        }

    def generate_intelligence(self, features, data_quality):
        if data_quality["overall_status"] == "Insufficient Data":
            return {
                "status": "Preliminary Assessment",
                "risk_level": "Not Determined",
                "confidence": 0,
                "assessment": (
                    "A reliable performance prediction cannot be "
                    "made because the available HR data is insufficient. "
                    "The current attendance information can be monitored, "
                    "but it should not be interpreted as an employee "
                    "performance prediction."
                ),
            }

        attendance_rate = features["attendance_rate"]

        if attendance_rate >= 90:
            risk_level = "Low"
            assessment = (
                "Attendance indicators are currently favorable. "
                "Further performance information should be considered "
                "before making a performance decision."
            )
        elif attendance_rate >= 75:
            risk_level = "Medium"
            assessment = (
                "Attendance indicators require monitoring. "
                "Additional HR performance information is required "
                "for a reliable assessment."
            )
        else:
            risk_level = "High"
            assessment = (
                "Attendance indicators require attention. "
                "Additional HR performance information is required "
                "before drawing performance conclusions."
            )

        return {
            "status": "Preliminary Assessment",
            "risk_level": risk_level,
            "confidence": 0,
            "assessment": assessment,
        }
    
    def save_analysis(
        self,
        employee_data,
        features,
        data_quality,
        intelligence
    ):
        analysis = frappe.get_doc({
            "doctype": "AI Performance Analysis",

            "employee": employee_data["name"],
            "analysis_date": today(),

            "department": employee_data["department"],
            "branch": employee_data["branch"],

            "total_attendance_days":
                features["total_attendance_days"],

            "present_days":
                features["present_days"],

            "absent_days":
                features["absent_days"],

            "half_days":
                features["half_days"],

            "attendance_rate":
                features["attendance_rate"],

            "performance_feedback_available":
                features["performance_feedback_available"],

            "performance_feedback_count":
                features["performance_feedback_count"],

            "average_performance_score":
                features["average_performance_score"],

            "attendance_data_status":
                data_quality["attendance_status"],

            "performance_data_status":
                data_quality["performance_data_status"],

            "data_quality_issues":
                "; ".join(data_quality["issues"]),

            "analysis_status":
                data_quality["overall_status"],

            "intelligence_status":
                intelligence["status"],

            "performance_assessment":
                intelligence["assessment"],

            "risk_level":
                intelligence["risk_level"],

            "confidence_level":
                intelligence["confidence"],

            "analysis_message":
                "; ".join(data_quality["issues"])
                if data_quality["issues"]
                else "Sufficient HR data is available."
        })

        analysis.insert(ignore_permissions=True)
        frappe.db.commit()

        return analysis