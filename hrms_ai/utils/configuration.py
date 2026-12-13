"""
Central configuration for HRMS AI thresholds and defaults.

Nothing environment-specific (hostnames, usernames, credentials) lives
here - only business/ML thresholds, which HR/System Managers can tune
via site_config if desired (frappe.conf.get(...) with fallback default).
"""

import frappe

DEFAULT_CONFIG = {
	# Risk thresholds (performance_score is 0-100)
	"risk_high_threshold": 40,
	"risk_medium_threshold": 65,
	# Confidence below this -> agent refuses to issue a strong recommendation
	"min_confidence_for_recommendation": 55,
	# Model registry
	"require_active_model": True,
	# Scheduler
	"daily_monitor_batch_size": 50,
}


def get_config(key: str):
	site_value = frappe.conf.get(f"hrms_ai_{key}")
	if site_value is not None:
		return site_value
	return DEFAULT_CONFIG.get(key)
