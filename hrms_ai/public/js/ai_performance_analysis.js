// Loaded as a Client Script by ensure_schema (works for custom DocTypes too).
frappe.ui.form.on("AI Performance Analysis", {
	refresh(frm) {
		const box = $('<div class="hrai-shap" style="margin:10px 0"></div>');
		frm.fields_dict.explanation && $(frm.fields_dict.explanation.wrapper).after(box);
		let f;
		try { f = JSON.parse(frm.doc.top_factors_json || "{}"); } catch (e) { f = {}; }
		const items = [...(f.risk_increasing || []), ...(f.risk_decreasing || [])]
			.sort((a, b) => b.shap - a.shap);
		if (items.length) {
			box.append(`<h6>${__("SHAP contributions toward 'High Risk' (log-odds). Positive = raises risk")}</h6><div class="hrai-chart"></div>`);
			new frappe.Chart(box.find(".hrai-chart")[0], {
				type: "bar", height: 220, colors: ["#5e64ff"],
				data: { labels: items.map((i) => `${i.label} (${i.value_display})`),
					datasets: [{ name: "SHAP", values: items.map((i) => i.shap) }] },
				barOptions: { spaceRatio: 0.4 },
			});
		}
		if (!frm.is_new() && frm.doc.review_status !== "Reviewed") {
			for (const st of ["Reviewed", "Overridden"]) {
				frm.add_custom_button(__(st), () => {
					frappe.prompt({ fieldname: "notes", fieldtype: "Small Text", label: __("HR decision notes"), reqd: 1 },
						(v) => frappe.call("hrms_ai.intelligence.api.review_analysis",
							{ analysis: frm.doc.name, review_status: st, notes: v.notes }).then(() => frm.reload_doc()),
						__("Record HR decision"));
				}, __("HR Review"));
			}
		}
	},
});
