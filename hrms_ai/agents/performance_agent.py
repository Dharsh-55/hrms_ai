"""
Performance Intelligence Agent.

Pipeline (section 10):
Data Access -> Validation -> Feature Engineering -> Snapshot ->
Prediction Engine -> Risk Engine -> Trend Analysis -> XAI Engine ->
Decision Engine -> Recommendation Engine -> Frappe records.
"""

import json
import frappe

from hrms_ai.agents.base_agent import BaseAgent
from hrms_ai.performance import feature_engineering, risk, trend, recommendation
from hrms_ai.models import predictor
from hrms_ai.explainability import shap_explainer, explanation_generator, counterfactual
from hrms_ai.services import frappe_data
from hrms_ai.models.persistence import load_model
from hrms_ai.utils.validation import InsufficientDataError, ValidationError
from hrms_ai.utils.logging import log_agent_event


class PerformanceAgent(BaseAgent):
	agent_name = "Performance Agent"

	def run(self, employee: str, appraisal: str = None) -> dict:
		run_name = self.start_run(employee=employee)
		try:
			result = self._run_pipeline(employee, appraisal, run_name)
			self.complete_run(
				run_name,
				model_version=result["model_version"],
				confidence=result["prediction"]["confidence"],
				metadata={"performance_class": result["prediction"]["performance_class"]},
			)
			return result
		except (InsufficientDataError, ValidationError) as e:
			self.fail_run(run_name, str(e))
			raise
		except Exception as e:
			self.fail_run(run_name, frappe.get_traceback())
			raise

	def _run_pipeline(self, employee: str, appraisal: str, run_name: str) -> dict:
		# 1. Data access + validation + feature engineering
		fv = feature_engineering.build_feature_vector(employee)
		features, warnings = fv["features"], fv["warnings"]
		appraisal = appraisal or fv.get("appraisal")

		# 2. Persist feature snapshot for traceability
		feature_engineering.save_snapshot(employee, features)

		# 3. Load active model (branch-aware)
		emp_doc = frappe_data.get_employee(employee)
		branch = emp_doc.get("branch")
		model_doc = frappe_data.get_active_model("Performance Prediction", branch=branch)

		# 4. Prediction Engine
		prediction = predictor.predict(features, model_doc)

		# 5. Risk Engine
		risk_result = risk.evaluate_risk(prediction, warnings)

		# 6. Trend Analysis
		trend_result = trend.get_trend(employee, prediction["score"])

		# 7. XAI Engine
		model_obj = load_model(model_doc.model_reference) if (model_doc and model_doc.model_reference) else None
		xai = shap_explainer.explain(model_obj, features)
		explanation = explanation_generator.build_explanation(prediction, xai["contributions"], xai["method"])

		# 8. Counterfactual
		cf = counterfactual.generate_counterfactual(features, prediction)

		# 9. Decision Engine + Recommendation Engine
		recs = recommendation.build_recommendations(features, prediction, risk_result, trend_result)

		# 10. Persist AI Performance Analysis (historical, never overwritten)
		analysis = frappe.new_doc("AI Performance Analysis")
		analysis.employee = employee
		analysis.appraisal = appraisal
		analysis.status = "Completed"
		analysis.agent = self.agent_name
		analysis.analysis_run = run_name
		analysis.model = model_doc.name if model_doc else None
		analysis.model_version = model_doc.version if model_doc else "rule-based-fallback"
		analysis.performance_score = prediction["score"]
		analysis.performance_class = prediction["performance_class"]
		analysis.risk_level = risk_result["risk_level"]
		analysis.confidence = prediction["confidence"]
		analysis.prediction_explanation = explanation["explanation_text"]
		analysis.positive_factors = explanation["positive_factors"]
		analysis.negative_factors = explanation["negative_factors"]
		analysis.feature_contributions = json.dumps(xai["contributions"], indent=2)
		analysis.counterfactual_explanation = cf["text"]
		analysis.recommendation_summary = "; ".join(r["recommendation"] for r in recs)
		analysis.insert(ignore_permissions=True)

		# 11. Persist AI Recommendation records (actionable)
		hr_manager = frappe.db.get_value("Has Role", {"role": "HR Manager", "parenttype": "User"}, "parent")
		rec_names = []
		for r in recs:
			rec_doc = frappe.new_doc("AI Recommendation")
			rec_doc.employee = employee
			rec_doc.analysis = analysis.name
			rec_doc.recommendation_type = r["recommendation_type"]
			rec_doc.priority = r["priority"]
			rec_doc.recommendation = r["recommendation"]
			rec_doc.reason = r["reason"]
			rec_doc.expected_impact = r["expected_impact"]
			rec_doc.xai_explanation = explanation["explanation_text"]
			rec_doc.created_by_agent = self.agent_name
			if r["priority"] in ("High", "Critical") and hr_manager:
				rec_doc.assigned_to = hr_manager
				rec_doc.due_date = frappe.utils.add_days(frappe.utils.nowdate(), 7)
			rec_doc.insert(ignore_permissions=True)
			rec_names.append(rec_doc.name)

		# 12. Sync back to Employee / Appraisal (EXTEND layer fields)
		frappe.db.set_value(
			"Employee",
			employee,
			{
				"latest_performance_class": prediction["performance_class"],
				"latest_risk_level": risk_result["risk_level"],
				"last_ai_analysis_date": frappe.utils.now_datetime(),
			},
		)
		if appraisal and frappe.db.exists("Appraisal", appraisal):
			frappe.db.set_value(
				"Appraisal",
				appraisal,
				{
					"ai_performance_analysis": analysis.name,
					"ai_analysis_status": "Completed",
					"ai_risk_level": risk_result["risk_level"],
					"ai_confidence": prediction["confidence"],
				},
			)

		frappe.db.commit()

		log_agent_event(
			self.agent_name,
			"analysis_completed",
			{"employee": employee, "risk_level": risk_result["risk_level"], "confidence": prediction["confidence"]},
		)

		return {
			"analysis": analysis.name,
			"recommendations": rec_names,
			"prediction": prediction,
			"risk": risk_result,
			"trend": trend_result,
			"model_version": analysis.model_version,
		}
