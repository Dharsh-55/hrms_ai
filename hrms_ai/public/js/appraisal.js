frappe.ui.form.on("Appraisal", {
	refresh(frm) {
		if (frm.doc.docstatus === 1) {
			frm.add_custom_button(
				__("Run AI Performance Analysis"),
				function () {
					frappe.call({
						method: "hrms_ai.api.performance.run_performance_analysis",
						args: {
							employee: frm.doc.employee,
							appraisal: frm.doc.name,
						},
						freeze: true,
						freeze_message: __("Queuing AI analysis..."),
						callback: function (r) {
							if (r.message && r.message.status === "queued") {
								frappe.show_alert(
									{
										message: __("AI Performance Analysis queued. You'll be notified when it's ready."),
										indicator: "blue",
									},
									7
								);
							}
						},
					});
				},
				__("AI Intelligence")
			);

			if (frm.doc.ai_performance_analysis) {
				frm.add_custom_button(
					__("View AI Analysis"),
					function () {
						frappe.set_route("Form", "AI Performance Analysis", frm.doc.ai_performance_analysis);
					},
					__("AI Intelligence")
				);
			}

			render_ai_status_banner(frm);
		}
	},
});

function render_ai_status_banner(frm) {
	if (!frm.doc.ai_analysis_status) return;

	const colors = {
		Queued: "blue",
		Running: "orange",
		Completed: "green",
		Failed: "red",
	};
	const color = colors[frm.doc.ai_analysis_status] || "gray";

	let extra = "";
	if (frm.doc.ai_analysis_status === "Completed") {
		extra = ` &mdash; Risk: <b>${frappe.utils.escape_html(frm.doc.ai_risk_level || "")}</b>,
			Confidence: <b>${frm.doc.ai_confidence || 0}%</b>`;
	}

	frm.dashboard.add_comment(
		`<span class="indicator ${color}">AI Analysis Status: ${frm.doc.ai_analysis_status}</span>${extra}`,
		color,
		true
	);
}

// Form-specific reload on completion; the alerts themselves are registered
// once, app-wide, in hrms_ai_common.js (loaded via app_include_js).
frappe.realtime.on("hrms_ai_analysis_complete", function (data) {
	if (cur_frm && cur_frm.doc.doctype === "Appraisal" && cur_frm.doc.employee === data.employee) {
		cur_frm.reload_doc();
	}
});
