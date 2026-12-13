"""Recruitment Intelligence Agent: ranks Job Applicants for a Job Opening."""
import csv
import os

import frappe
from frappe.utils import strip_html

from ..core.recruitment import rank
from ..core.datasets import data_dir
from ..frappe_io import store


class RecruitmentAgent:
    name = "Recruitment Agent"

    def rank_opening(self, job_opening):
        jo = frappe.get_doc("Job Opening", job_opening)
        opening = {"required_skills": jo.get("ai_required_skills") or "",
                   "description": strip_html(jo.get("description") or ""),
                   "min_experience": jo.get("ai_min_experience") or 0}
        apps = frappe.get_all("Job Applicant", filters={"job_title": job_opening},
                              fields=["name", "applicant_name", "ai_skills", "ai_experience_years", "cover_letter"])
        if not apps:
            return {"opening": job_opening, "ranked": []}
        cands = [{"name": a.name, "skills": a.ai_skills or "", "experience_years": a.ai_experience_years,
                  "text": strip_html(a.cover_letter or "")} for a in apps]
        with store.Run(self.name, {"job_opening": job_opening}) as run:
            ranked = rank(opening, cands)
            for r in ranked:
                frappe.db.set_value("Job Applicant", r["name"], {
                    "ai_match_score": r["score"], "ai_rank": r["rank"], "ai_match_summary": r["summary"]})
                run.processed += 1
            run.log(f"ranked {len(ranked)} applicants")
        names = {a.name: a.applicant_name for a in apps}
        for r in ranked:
            r["applicant_name"] = names[r["name"]]
        return {"opening": job_opening, "run": run.doc.name, "ranked": ranked}

    def rank_all(self):
        return [self.rank_opening(o) for o in frappe.get_all("Job Opening", pluck="name")]


def import_recruitment_demo_data():
    """Idempotent import of data/job_openings.csv + job_applicants.csv.
    bench --site <site> execute hrms_ai.intelligence.agents.recruitment.import_recruitment_demo_data"""
    folder = data_dir()
    company = frappe.defaults.get_global_default("company") or frappe.get_all("Company", pluck="name")[0]
    titles = {}
    with open(os.path.join(folder, "job_openings.csv")) as fh:
        for r in csv.DictReader(fh):
            if not frappe.db.exists("Designation", r["designation"]):
                frappe.get_doc({"doctype": "Designation", "designation_name": r["designation"]}).insert(ignore_permissions=True)
            existing = frappe.db.get_value("Job Opening", {"job_title": r["job_title"]}, "name")
            if not existing:
                doc = frappe.get_doc({"doctype": "Job Opening", "job_title": r["job_title"],
                                      "designation": r["designation"], "company": company, "status": "Open",
                                      "description": r["description"], "ai_required_skills": r["required_skills"],
                                      "ai_min_experience": float(r["min_experience"])})
                if frappe.db.exists("Department", {"department_name": r["department"]}):
                    doc.department = frappe.db.get_value("Department", {"department_name": r["department"]}, "name")
                doc.flags.ignore_mandatory = True
                doc.insert(ignore_permissions=True)
                existing = doc.name
            titles[r["job_title"]] = existing
    n = 0
    with open(os.path.join(folder, "job_applicants.csv")) as fh:
        for r in csv.DictReader(fh):
            if frappe.db.exists("Job Applicant", {"email_id": r["email_id"]}):
                continue
            doc = frappe.get_doc({"doctype": "Job Applicant", "applicant_name": r["applicant_name"],
                                  "email_id": r["email_id"], "job_title": titles[r["job_title"]],
                                  "status": "Open", "cover_letter": r["cover_letter"],
                                  "ai_skills": r["skills"], "ai_experience_years": float(r["experience_years"])})
            doc.flags.ignore_mandatory = True
            doc.insert(ignore_permissions=True)
            n += 1
    print(f"Openings: {len(titles)}, new applicants: {n}")
