frappe.ui.form.on("Employee", {
	refresh(frm) {
		if (frm.doc.__islocal) return;

		frm.add_custom_button(
			__("Run Attendance Analysis"),
			function () {
				frappe.call({
					method: "hrms_ai.api.attendance.run_attendance_analysis",
					args: { employee: frm.doc.name },
					freeze: true,
					freeze_message: __("Analyzing attendance..."),
					callback: function (r) {
						if (r.message) {
							frappe.msgprint({
								title: __("Attendance Intelligence"),
								message: `<pre style="white-space: pre-wrap;">${frappe.utils.escape_html(
									r.message.explanation || ""
								)}</pre><p><b>${__("Recommendation")}:</b> ${frappe.utils.escape_html(
									r.message.recommendation || ""
								)}</p>`,
								indicator: r.message.risk === "High" ? "red" : "blue",
							});
						}
					},
				});
			},
			__("AI Intelligence")
		);

		load_ai_summary(frm);
	},
});

function load_ai_summary(frm) {
	if (!frm.fields_dict.ai_analysis_html) return;

	frappe.call({
		method: "hrms_ai.api.performance.get_employee_ai_summary",
		args: { employee: frm.doc.name },
		callback: function (r) {
			const data = r.message || {};
			const latest = data.latest_analysis;
			const openRecs = data.open_recommendations || [];

			let html = "";
			if (latest) {
				const riskColor =
					latest.risk_level === "High" ? "red" : latest.risk_level === "Medium" ? "orange" : "green";
				html += `<div style="margin-bottom: 8px;">
					<span class="indicator ${riskColor}">
						${frappe.utils.escape_html(latest.performance_class || "N/A")} performance /
						${frappe.utils.escape_html(latest.risk_level || "N/A")} risk
						(${latest.confidence || 0}% confidence)
					</span><br/>
					<a href="/app/ai-performance-analysis/${latest.name}">${__("View full analysis")}</a>
				</div>`;
			} else {
				html += `<p class="text-muted">${__("No AI performance analysis yet.")}</p>`;
			}

			if (openRecs.length) {
				html += `<b>${__("Open Recommendations")}:</b><ul>`;
				openRecs.forEach((rec) => {
					html += `<li>${frappe.utils.escape_html(rec.recommendation)} <span class="text-muted">(${rec.priority})</span></li>`;
				});
				html += "</ul>";
			}

			frm.set_df_property("ai_analysis_html", "options", html);
			frm.refresh_field("ai_analysis_html");
		},
	});
}
