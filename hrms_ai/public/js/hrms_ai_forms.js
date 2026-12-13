// HR Intelligence form integrations. Loaded via hooks.py doctype_js.

frappe.ui.form.on("Employee", {
	refresh(frm) {
		if (frm.is_new()) return;
		frm.add_custom_button(__("Run AI Performance Analysis"), () => {
			frappe.call({
				method: "hrms_ai.intelligence.api.analyze_employee",
				args: { employee: frm.doc.name, refresh_snapshot: 1 },
				freeze: true,
				freeze_message: __("Running Performance Intelligence Agent..."),
			}).then((r) => {
				const m = r.message;
				frappe.show_alert({ message: `${m.risk_level} (${m.method}, ${m.confidence} confidence)`, indicator: "blue" });
				frappe.set_route("Form", "AI Performance Analysis", m.analysis);
			});
		}, __("AI"));
		frm.add_custom_button(__("View AI Analyses"), () => {
			frappe.set_route("List", "AI Performance Analysis", { employee: frm.doc.name });
		}, __("AI"));
	},
});

frappe.ui.form.on("Job Opening", {
	refresh(frm) {
		if (frm.is_new()) return;
		frm.add_custom_button(__("Rank Applicants (AI)"), () => {
			frappe.call({
				method: "hrms_ai.intelligence.api.rank_applicants",
				args: { job_opening: frm.doc.name }, freeze: true,
			}).then((r) => {
				const rows = (r.message.ranked || []).map((x) =>
					`<tr><td>${x.rank}</td><td>${frappe.utils.escape_html(x.applicant_name)}</td>
					 <td><b>${x.score}</b></td><td>${frappe.utils.escape_html(x.summary)}</td></tr>`).join("");
				frappe.msgprint({
					title: __("AI applicant ranking (advisory)"), wide: true,
					message: rows ? `<table class="table table-bordered"><tr><th>#</th><th>Applicant</th>
						<th>Score</th><th>Why</th></tr>${rows}</table>
						<p class="text-muted">Skills 60% · text similarity 25% · experience 15%. No protected attributes used.</p>`
						: __("No applicants linked to this opening."),
				});
			});
		}, __("AI"));
	},
});
