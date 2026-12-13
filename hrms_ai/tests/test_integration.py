"""
Integration tests that require a real Frappe site (run via:
`bench --site <site> run-tests --app hrms_ai --module hrms_ai.tests.test_integration`).

These cannot execute in a plain Python environment - they need Frappe's
test DB setup (FrappeTestCase creates a rolled-back transaction per test).
Per section 40, any employees/data created here are test fixtures only,
never presented as real organizational data, and are rolled back after
each test.
"""

import frappe
from frappe.tests.utils import FrappeTestCase
from frappe.utils import nowdate, add_days


class TestDocTypeInstallation(FrappeTestCase):
	"""Section 45 'Frappe tests': confirms core DocTypes exist and are
	usable after `bench install-app hrms_ai`."""

	def test_custom_doctypes_exist(self):
		for dt in (
			"AI Performance Analysis",
			"AI Recommendation",
			"AI Model Registry",
			"AI Analysis Run",
			"Performance Feature Snapshot",
			"Federated Training Run",
		):
			self.assertTrue(frappe.db.exists("DocType", dt), f"{dt} should exist after install")

	def test_ai_service_user_role_exists(self):
		self.assertTrue(frappe.db.exists("Role", "AI Service User"))

	def test_custom_fields_on_employee(self):
		meta = frappe.get_meta("Employee")
		for fieldname in ("latest_performance_class", "latest_risk_level", "last_ai_analysis_date"):
			self.assertTrue(meta.has_field(fieldname), f"Employee should have field {fieldname}")

	def test_custom_fields_on_appraisal(self):
		meta = frappe.get_meta("Appraisal")
		for fieldname in ("ai_performance_analysis", "ai_analysis_status", "ai_risk_level"):
			self.assertTrue(meta.has_field(fieldname), f"Appraisal should have field {fieldname}")


class TestModelRegistry(FrappeTestCase):
	def test_only_one_active_model_per_type_and_branch(self):
		m1 = frappe.get_doc(
			{
				"doctype": "AI Model Registry",
				"model_name": "Test Model A",
				"model_type": "Performance Prediction",
				"version": "v1.0",
				"global_or_local": "Global",
				"status": "Active",
			}
		).insert(ignore_permissions=True)

		m2 = frappe.get_doc(
			{
				"doctype": "AI Model Registry",
				"model_name": "Test Model B",
				"model_type": "Performance Prediction",
				"version": "v1.1",
				"global_or_local": "Global",
				"status": "Active",
			}
		).insert(ignore_permissions=True)

		m1.reload()
		self.assertEqual(m1.status, "Deprecated")
		self.assertEqual(frappe.db.get_value("AI Model Registry", m2.name, "status"), "Active")


class TestRecommendationToDo(FrappeTestCase):
	def test_recommendation_with_assignee_creates_todo(self):
		# Requires at least one Employee test fixture; skipped gracefully
		# if the site has none (keeps this test bench-agnostic).
		employee = frappe.db.get_value("Employee", {"status": "Active"}, "name")
		if not employee:
			self.skipTest("No active Employee fixture available on this site.")

		rec = frappe.get_doc(
			{
				"doctype": "AI Recommendation",
				"employee": employee,
				"recommendation_type": "Training",
				"priority": "High",
				"recommendation": "Test recommendation - integration test fixture.",
				"assigned_to": "Administrator",
				"due_date": add_days(nowdate(), 3),
			}
		).insert(ignore_permissions=True)

		todo_exists = frappe.db.exists(
			"ToDo", {"reference_type": "AI Recommendation", "reference_name": rec.name}
		)
		self.assertTrue(todo_exists, "Assigning a recommendation should create a linked ToDo")


class TestPerformanceAgentPipeline(FrappeTestCase):
	"""End-to-end: Frappe -> API -> Agent -> ML -> XAI -> Recommendation ->
	DocType (section 45 'Integration tests'). Requires an Employee fixture
	with at least minimal HR data; skips cleanly if the site is empty,
	since this app deliberately ships no fabricated production data."""

	def test_run_performance_analysis_creates_analysis_and_recommendation(self):
		employee = frappe.db.get_value("Employee", {"status": "Active"}, "name")
		if not employee:
			self.skipTest("No active Employee fixture available on this site.")

		from hrms_ai.agents.performance_agent import PerformanceAgent

		try:
			result = PerformanceAgent().run(employee)
		except Exception as e:
			# Insufficient data is an acceptable, expected outcome on a
			# fresh/empty site - the pipeline must fail gracefully, not
			# silently fabricate a result. We assert it raised the
			# documented, typed exception rather than crashing unexpectedly.
			from hrms_ai.utils.validation import InsufficientDataError

			if isinstance(e, InsufficientDataError):
				self.skipTest("Expected: insufficient HR data on this employee fixture.")
			raise

		self.assertTrue(frappe.db.exists("AI Performance Analysis", result["analysis"]))
		analysis = frappe.get_doc("AI Performance Analysis", result["analysis"])
		self.assertIn(analysis.risk_level, ("Low", "Medium", "High"))
		self.assertIsNotNone(analysis.prediction_explanation)

		for rec_name in result["recommendations"]:
			self.assertTrue(frappe.db.exists("AI Recommendation", rec_name))
