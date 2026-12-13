// App-wide realtime toast notifications (section 21/26) - registered once
// so they fire regardless of which Desk page the user is currently on.

frappe.realtime.on("hrms_ai_analysis_complete", function (data) {
	frappe.show_alert(
		{
			message: __("AI Performance Analysis completed for {0}. Risk: {1}", [
				data.employee,
				data.risk_level,
			]),
			indicator: data.risk_level === "High" ? "red" : data.risk_level === "Medium" ? "orange" : "green",
		},
		10
	);
});

frappe.realtime.on("hrms_ai_analysis_failed", function (data) {
	frappe.show_alert(
		{ message: __("AI analysis failed for {0}: {1}", [data.employee, data.error]), indicator: "red" },
		10
	);
});

frappe.realtime.on("hrms_ai_high_risk", function (data) {
	frappe.show_alert(
		{ message: __("High performance risk detected: {0}", [data.employee_name]), indicator: "red" },
		10
	);
});
