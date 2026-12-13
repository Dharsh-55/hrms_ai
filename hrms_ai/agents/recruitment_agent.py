"""
Recruitment Intelligence Agent (section 17).

Scores a Job Applicant against a Job Opening's requirements using a
transparent keyword/skill-overlap method (explainable by construction -
no black-box embedding model required for this to be auditable), and
never auto-rejects a candidate.
"""

import re
import frappe

from hrms_ai.agents.base_agent import BaseAgent
from hrms_ai.utils.logging import log_agent_event

STOPWORDS = {
	"the", "and", "a", "an", "to", "of", "in", "for", "with", "on", "is",
	"are", "experience", "years", "year", "skills", "strong", "good",
}


def _tokenize(text: str) -> set:
	if not text:
		return set()
	words = re.findall(r"[a-zA-Z\+\#\.]{2,}", text.lower())
	return {w for w in words if w not in STOPWORDS}


class RecruitmentAgent(BaseAgent):
	agent_name = "Recruitment Agent"

	def run(self, job_applicant: str) -> dict:
		run_name = self.start_run()
		try:
			result = self._analyze(job_applicant)
			self.complete_run(run_name, confidence=result["confidence"], metadata=result)
			return result
		except Exception as e:
			self.fail_run(run_name, frappe.get_traceback())
			raise

	def _analyze(self, job_applicant: str) -> dict:
		applicant = frappe.get_doc("Job Applicant", job_applicant)
		job_opening_desc = ""
		if applicant.job_title:
			job_opening_desc = frappe.db.get_value("Job Opening", applicant.job_title, "description") or ""

		applicant_text = " ".join(
			filter(
				None,
				[
					getattr(applicant, "resume_link", "") or "",
					getattr(applicant, "cover_letter", "") or "",
					getattr(applicant, "notes", "") or "",
				],
			)
		)

		required_skills = _tokenize(job_opening_desc)
		applicant_skills = _tokenize(applicant_text)

		if not required_skills:
			return {
				"job_applicant": job_applicant,
				"score": None,
				"confidence": 20.0,
				"matched_skills": [],
				"missing_skills": [],
				"explanation": "Job Opening has no parsable description/requirements to match against.",
				"recommendation": "Add a structured job description to enable candidate scoring.",
			}

		matched = required_skills & applicant_skills
		missing = required_skills - applicant_skills
		score = round(len(matched) / len(required_skills) * 100, 2) if required_skills else 0.0
		confidence = 70.0 if len(required_skills) >= 5 else 50.0

		if score >= 70:
			recommendation = "Strong match - recommend proceeding to interview."
		elif score >= 40:
			recommendation = "Partial match - recommend a screening call to assess gaps."
		else:
			recommendation = "Limited overlap with stated requirements - recommend HR discretion, not auto-rejection."

		explanation = (
			f"Candidate Score: {score}\nConfidence: {confidence}%\n\n"
			f"Matched skills/keywords: {', '.join(sorted(matched)) or 'none'}\n"
			f"Missing skills/keywords: {', '.join(sorted(missing)) or 'none'}\n\n"
			f"Explanation: Score reflects keyword/skill overlap between the job opening "
			f"description and the applicant's submitted text. This is a transparent, "
			f"auditable matching method - not a black-box ranking."
		)

		log_agent_event(self.agent_name, "candidate_scored", {"employee": job_applicant})

		return {
			"job_applicant": job_applicant,
			"score": score,
			"confidence": confidence,
			"matched_skills": sorted(matched),
			"missing_skills": sorted(missing),
			"explanation": explanation,
			"recommendation": recommendation,
		}
