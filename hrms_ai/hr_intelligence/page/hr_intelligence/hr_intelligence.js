// HR Intelligence dashboard (Frappe Page: /app/hr-intelligence)
frappe.pages["hr-intelligence"].on_page_load = function (wrapper) {
	const page = frappe.ui.make_app_page({ parent: wrapper, title: __("HR Intelligence"), single_column: true });
	const dash = new HRIntelligence(page);
	page.set_primary_action(__("Refresh"), () => dash.load(), "refresh");
	page.add_menu_item(__("Run full AI cycle (background)"), () => dash.call("analyze_all", {}, __("Queued. Refresh in a minute.")));
	page.add_menu_item(__("Run Attendance Agent"), () => dash.call("run_attendance_agent", {}));
	page.add_menu_item(__("Train federated model (FedAvg)"), () => dash.call("train_federated", { rounds: 25 }));
	dash.load();
};

const RISK_COLORS = { "Low Risk": "#2ca02c", "Medium Risk": "#f0ad4e", "High Risk": "#d9534f" };

class HRIntelligence {
	constructor(page) {
		this.page = page;
		this.$b = $(`<div class="hrai">
			<style>
			.hrai .kpis{display:grid;grid-template-columns:repeat(5,1fr);gap:12px;margin-bottom:14px}
			.hrai .kpi,.hrai .card-x{background:var(--card-bg);border:1px solid var(--border-color);border-radius:10px;padding:14px}
			.hrai .kpi .v{font-size:26px;font-weight:700}.hrai .kpi .l{color:var(--text-muted);font-size:12px}
			.hrai .grid2{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-bottom:14px}
			.hrai h5{margin:0 0 8px 0;font-weight:600}.hrai .muted{color:var(--text-muted);font-size:12px}
			.hrai table{width:100%;font-size:13px}.hrai td,.hrai th{padding:6px 8px;border-bottom:1px solid var(--border-color)}
			.hrai tr.emp{cursor:pointer}.hrai tr.emp:hover{background:var(--fg-hover-color)}
			.hrai .pill{padding:2px 8px;border-radius:10px;color:#fff;font-size:11px}
			.hrai .tabs-x{margin-bottom:12px}.hrai .tabs-x button{margin-right:6px}
			@media(max-width:900px){.hrai .kpis{grid-template-columns:repeat(2,1fr)}.hrai .grid2{grid-template-columns:1fr}}
			</style>
			<div class="kpis"></div>
			<div class="tabs-x">
				<button class="btn btn-sm btn-primary" data-t="overview">${__("Workforce")}</button>
				<button class="btn btn-sm btn-default" data-t="employees">${__("Employees")}</button>
				<button class="btn btn-sm btn-default" data-t="model">${__("Model & Federated Learning")}</button>
				<button class="btn btn-sm btn-default" data-t="ops">${__("Recommendations & Runs")}</button>
			</div>
			<div class="tab" data-t="overview"></div><div class="tab" data-t="employees" hidden></div>
			<div class="tab" data-t="model" hidden></div><div class="tab" data-t="ops" hidden></div>
		</div>`).appendTo(page.body);
		this.$b.on("click", ".tabs-x button", (e) => {
			const t = $(e.currentTarget).data("t");
			this.$b.find(".tabs-x button").removeClass("btn-primary").addClass("btn-default");
			$(e.currentTarget).addClass("btn-primary").removeClass("btn-default");
			this.$b.find(".tab").attr("hidden", true);
			this.$b.find(`.tab[data-t=${t}]`).attr("hidden", false);
		});
	}

	call(method, args, msg) {
		frappe.call({ method: `hrms_ai.intelligence.api.${method}`, args, freeze: true })
			.then((r) => { frappe.show_alert({ message: msg || __("Done"), indicator: "green" }); this.load(); });
	}

	load() {
		frappe.call("hrms_ai.intelligence.api.dashboard_data").then((r) => { this.d = r.message; this.render(); });
	}

	chart(el, opts) { return new frappe.Chart(el, Object.assign({ height: 240 }, opts)); }
	pill(risk) { return `<span class="pill" style="background:${RISK_COLORS[risk] || "#999"}">${risk || "-"}</span>`; }

	render() {
		const d = this.d, k = d.kpis;
		this.$b.find(".kpis").html([
			[k.employees, __("Active employees")], [k.analysed, __("Employees analysed")],
			[k.high_risk, __("High-risk flags")], [k.pending_review, __("Pending HR review")],
			[k.open_recs, __("Open recommendations")],
		].map(([v, l]) => `<div class="kpi"><div class="v">${v}</div><div class="l">${l}</div></div>`).join(""));
		this.renderOverview(); this.renderEmployees(); this.renderModel(); this.renderOps();
	}

	renderOverview() {
		const d = this.d, $t = this.$b.find(".tab[data-t=overview]").empty();
		$t.append(`<div class="grid2"><div class="card-x"><h5>${__("Performance risk distribution")}</h5><div class="c1"></div></div>
			<div class="card-x"><h5>${__("Risk by department")}</h5><div class="c2"></div></div></div>
			<div class="grid2"><div class="card-x"><h5>${__("Monthly attendance")}</h5><div class="c3"></div></div>
			<div class="card-x"><h5>${__("Approved leave days per month")}</h5><div class="c4"></div></div></div>`);
		const labels = Object.keys(d.distribution);
		if (labels.some((l) => d.distribution[l])) {
			this.chart($t.find(".c1")[0], { type: "donut", colors: labels.map((l) => RISK_COLORS[l]),
				data: { labels, datasets: [{ values: labels.map((l) => d.distribution[l]) }] } });
		} else $t.find(".c1").html(`<p class="muted">${__("No analyses yet. Use the menu: Run full AI cycle.")}</p>`);
		const depts = Object.keys(d.by_department);
		if (depts.length) this.chart($t.find(".c2")[0], { type: "bar", barOptions: { stacked: 1 },
			colors: labels.map((l) => RISK_COLORS[l]),
			data: { labels: depts, datasets: labels.map((l) => ({ name: l, values: depts.map((x) => d.by_department[x][l]) })) } });
		if (d.attendance.length) this.chart($t.find(".c3")[0], { type: "line",
			data: { labels: d.attendance.map((x) => x.m), datasets: [
				{ name: __("Present"), values: d.attendance.map((x) => x.present) },
				{ name: __("Absent"), values: d.attendance.map((x) => x.absent) },
				{ name: __("Late entries"), values: d.attendance.map((x) => x.late) }] } });
		if (d.leave.length) this.chart($t.find(".c4")[0], { type: "bar",
			data: { labels: d.leave.map((x) => x.m), datasets: [{ name: __("Leave days"), values: d.leave.map((x) => x.days) }] } });
	}

	renderEmployees() {
		const d = this.d, $t = this.$b.find(".tab[data-t=employees]").empty();
		const rows = d.employees.map((e) => `<tr class="emp" data-e="${e.employee}">
			<td>${frappe.utils.escape_html(e.employee_name || e.employee)}</td><td>${e.department || ""}</td><td>${e.branch || ""}</td>
			<td>${this.pill(e.risk_level)}</td><td>${e.probability_high != null ? (e.probability_high * 100).toFixed(0) + "%" : "-"}</td>
			<td>${e.confidence_level || ""}</td><td>${e.method || ""}</td>
			<td>${e.requires_human_review ? "⚑ " : ""}${e.review_status || ""}</td></tr>`).join("");
		$t.append(`<div class="grid2"><div class="card-x"><h5>${__("Latest analysis per employee")}</h5>
			<p class="muted">${__("Sorted by probability of High Risk. Click a row for the explanation.")}</p>
			<table><tr><th>${__("Employee")}</th><th>${__("Dept")}</th><th>${__("Branch")}</th><th>${__("Risk")}</th>
			<th>P(High)</th><th>${__("Conf.")}</th><th>${__("Method")}</th><th>${__("Review")}</th></tr>${rows}</table></div>
			<div class="card-x detail"><p class="muted">${__("Select an employee")}</p></div></div>`);
		$t.on("click", "tr.emp", (ev) => this.showEmployee($(ev.currentTarget).data("e"), $t.find(".detail")));
	}

	showEmployee(emp, $p) {
		frappe.call("hrms_ai.intelligence.api.employee_analysis", { employee: emp }).then((r) => {
			const a = r.message; if (!a) return;
			const f = a.top_factors_json || {};
			const items = [...(f.risk_increasing || []), ...(f.risk_decreasing || [])].sort((x, y) => y.shap - x.shap);
			$p.html(`<h5>${frappe.utils.escape_html(a.employee_name)} ${this.pill(a.risk_level)}</h5>
				<p class="muted">P(Low/Med/High) = ${[a.probability_low, a.probability_medium, a.probability_high].map((v) => v != null ? (v * 100).toFixed(0) + "%" : "-").join(" / ")}
				· ${__("confidence")} ${a.confidence_level} · ${__("data quality")} ${(a.data_quality_score * 100).toFixed(0)}%
				· ${__("rule baseline")}: ${a.rule_based_risk || "-"} · ${__("model")} ${a.model_version || "-"}</p>
				<div class="shap"></div><pre style="white-space:pre-wrap;font-size:12px">${frappe.utils.escape_html(a.explanation || "")}</pre>
				<h6>${__("Recommendations")}</h6><ul>${(a.recommendations || []).map((x) =>
					`<li><a href="/app/ai-recommendation/${x.name}">${frappe.utils.escape_html(x.title)}</a> · ${x.priority} · ${x.status}</li>`).join("")}</ul>
				<a class="btn btn-xs btn-default" href="/app/ai-performance-analysis/${a.name}">${__("Open analysis / record HR decision")}</a>`);
			if (items.length) this.chart($p.find(".shap")[0], { type: "bar", height: 200, colors: ["#5e64ff"],
				title: __("SHAP toward High Risk (positive raises risk)"),
				data: { labels: items.map((i) => i.label), datasets: [{ name: "SHAP", values: items.map((i) => i.shap) }] } });
		});
	}

	renderModel() {
		const m = this.d.model, $t = this.$b.find(".tab[data-t=model]").empty();
		if (!m) { $t.html(`<div class="card-x">${__("No active model. Menu → Train federated model.")}</div>`); return; }
		const mj = m.metrics_json || {}, h = m.training_history || [];
		const cmp = [[__("Majority-class baseline"), mj.majority_baseline]];
		Object.entries(mj.local_only || {}).forEach(([k, v]) => cmp.push([__("Local only") + ": " + k, v]));
		cmp.push([__("Federated (FedAvg) — deployed"), mj.federated], [__("Centralised (reference, not private)"), mj.centralised_reference]);
		const ext = mj.hrms_external_evaluation && mj.hrms_external_evaluation.federated_model_on_hrms;
		$t.append(`<div class="grid2"><div class="card-x"><h5>${__("Federated training rounds")}</h5>
			<p class="muted">${m.n_clients} ${__("simulated branch clients")} · ${m.rounds} ${__("rounds")} · ${m.version}</p><div class="r1"></div></div>
			<div class="card-x"><h5>${__("Held-out evaluation")}</h5><table><tr><th>${__("Model")}</th><th>${__("Accuracy")}</th><th>Macro-F1</th></tr>
			${cmp.filter((c) => c[1]).map((c) => `<tr><td>${c[0]}</td><td>${c[1].accuracy}</td><td>${c[1].macro_f1}</td></tr>`).join("")}
			${ext ? `<tr><td><b>${__("External: real HRMS employees")}</b> (n=${ext.n})</td><td>${ext.accuracy} <span class="muted">CI ${JSON.stringify(ext.accuracy_ci95)}</span></td><td>${ext.macro_f1}</td></tr>` : ""}
			</table><p class="muted">${__("Test set = union of each branch's 20% hold-out, evaluated locally and aggregated as counts.")}</p></div></div>
			<div class="grid2"><div class="card-x"><h5>${__("Global feature importance (mean |SHAP|)")}</h5><div class="r2"></div></div>
			<div class="card-x"><h5>${__("Model versions")}</h5><table><tr><th>${__("Version")}</th><th>${__("Mode")}</th><th>Acc</th><th>F1</th><th></th></tr>
			${this.d.versions.map((v) => `<tr><td><a href="/app/ai-model-registry/${v.name}">${v.version}</a></td><td>${v.training_mode || ""}</td>
			<td>${v.test_accuracy ?? ""}</td><td>${v.test_macro_f1 ?? ""}</td><td>${v.is_active ? "✔ active" : ""}</td></tr>`).join("")}</table></div></div>`);
		if (h.length) this.chart($t.find(".r1")[0], { type: "line",
			data: { labels: h.map((x) => "R" + x.round), datasets: [
				{ name: __("Global accuracy"), values: h.map((x) => x.accuracy) },
				{ name: "Macro-F1", values: h.map((x) => x.macro_f1) },
				{ name: __("Test loss"), values: h.map((x) => x.loss) }] } });
		const gi = (m.global_importance && m.global_importance.overall) || [];
		if (gi.length) this.chart($t.find(".r2")[0], { type: "bar", colors: ["#7b61ff"],
			data: { labels: gi.map((x) => x.feature), datasets: [{ name: __("importance"), values: gi.map((x) => x.importance) }] } });
	}

	renderOps() {
		const d = this.d, $t = this.$b.find(".tab[data-t=ops]").empty();
		const st = {}; d.recommendations.forEach((r) => { st[r.status] = (st[r.status] || 0) + r.n; });
		$t.append(`<div class="grid2"><div class="card-x"><h5>${__("Recommendation tracking")}</h5><div class="o1"></div>
			<a href="/app/ai-recommendation">${__("Open recommendation list")} →</a></div>
			<div class="card-x"><h5>${__("Recent agent runs")}</h5><table><tr><th>${__("Run")}</th><th>${__("Agent")}</th><th>${__("Status")}</th><th>${__("Processed")}</th></tr>
			${d.runs.map((r) => `<tr><td><a href="/app/ai-analysis-run/${r.name}">${r.name}</a></td><td>${r.agent}</td><td>${r.status}</td>
			<td>${r.records_processed || 0}${r.records_failed ? " / " + r.records_failed + " failed" : ""}</td></tr>`).join("")}</table></div></div>`);
		const labels = Object.keys(st);
		if (labels.length) this.chart($t.find(".o1")[0], { type: "pie", data: { labels, datasets: [{ values: labels.map((l) => st[l]) }] } });
	}
}
