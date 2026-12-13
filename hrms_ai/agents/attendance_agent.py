"""
Attendance Intelligence Agent (section 18).

Analyzes Employee Checkin / Attendance / Leave / Shift data to produce
explainable attendance-risk insight and recommendations. Does not take
automatic HR action.
"""

import frappe

from hrms_ai.agents.base_agent import BaseAgent
from hrms_ai.services import frappe_data
from hrms_ai.utils.logging import log_agent_event


class AttendanceAgent(BaseAgent):
	agent_name = "Attendance Agent"

	def run(self, employee: str) -> dict:
		run_name = self.start_run(employee=employee)
		try:
			result = self._analyze(employee)
			self.complete_run(run_name, confidence=result["confidence"], metadata=result)
			return result
		except Exception as e:
			self.fail_run(run_name, frappe.get_traceback())
			raise

	def _analyze(self, employee: str) -> dict:
		attendance = frappe_data.get_attendance_stats(employee)
		leave = frappe_data.get_leave_stats(employee)

		total = attendance.get("total_attendance_records") or 0
		attendance_rate = attendance.get("attendance_rate")
		absence_frequency = attendance.get("absence_frequency") or 0
		late_checkins = attendance.get("late_checkins") or 0

		if total < 5:
			return {
				"employee": employee,
				"risk": "Unknown",
				"confidence": 30.0,
				"explanation": "Insufficient attendance history to assess risk confidently.",
				"recommendation": "Allow more data to accumulate before drawing conclusions.",
			}

		irregular = late_checkins > 5 or absence_frequency > 15

		if absence_frequency > 20:
			risk_level = "High"
		elif absence_frequency > 10 or late_checkins > 8:
			risk_level = "Medium"
		else:
			risk_level = "Low"

		confidence = 85.0 if total >= 20 else 65.0

		positives = []
		negatives = []
		if attendance_rate and attendance_rate >= 90:
			positives.append("high attendance rate")
		if absence_frequency > 10:
			negatives.append("elevated absence frequency")
		if late_checkins > 5:
			negatives.append("frequent late check-ins")

		explanation = (
			f"Attendance Risk: {risk_level}\nConfidence: {confidence}%\n\n"
			f"Attendance rate: {attendance_rate}%, Absence frequency: {absence_frequency}%, "
			f"Late check-ins: {late_checkins}, Leave frequency: {leave.get('leave_frequency')}.\n"
			f"Positive factors: {', '.join(positives) or 'none notable'}.\n"
			f"Negative factors: {', '.join(negatives) or 'none notable'}."
		)

		recommendation = (
			"Recommend HR review of attendance pattern / workload discussion."
			if risk_level in ("Medium", "High")
			else "No attendance-related action indicated."
		)

		log_agent_event(self.agent_name, "attendance_analysis", {"employee": employee, "risk_level": risk_level})

		return {
			"employee": employee,
			"risk": risk_level,
			"irregular_pattern": irregular,
			"confidence": confidence,
			"explanation": explanation,
			"recommendation": recommendation,
			"stats": {**attendance, **leave},
		}
