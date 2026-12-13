"""
Multi-Agent Coordinator (section 19): invokes the relevant specialized
agent(s) and combines their structured outputs into one unified result.
"""

from hrms_ai.agents.performance_agent import PerformanceAgent
from hrms_ai.agents.attendance_agent import AttendanceAgent
from hrms_ai.agents.recruitment_agent import RecruitmentAgent


class Coordinator:
	def __init__(self):
		self.performance_agent = PerformanceAgent()
		self.attendance_agent = AttendanceAgent()
		self.recruitment_agent = RecruitmentAgent()

	def run_employee_intelligence(self, employee: str, appraisal: str = None) -> dict:
		"""Combine Performance + Attendance agent output for a single employee -
		a unified 360-degree view."""
		performance_result = self.performance_agent.run(employee, appraisal=appraisal)
		attendance_result = self.attendance_agent.run(employee)

		return {
			"employee": employee,
			"performance": performance_result,
			"attendance": attendance_result,
		}

	def run_recruitment(self, job_applicant: str) -> dict:
		return self.recruitment_agent.run(job_applicant)
