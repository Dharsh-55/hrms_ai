"""Exact SHAP values for a multinomial linear model (Issue 5).

For softmax regression, logits are l_k(x) = b_k + sum_j W_kj * z_j where z is
the standardised feature vector (training mean -> z = 0). Softmax is invariant
to adding the same constant to every logit, so we explain the *centred* logit
    c_k(x) = l_k(x) - mean_k' l_k'(x)
which is identifiable. With an independent background at the training mean,
the interventional SHAP value of feature j for class k is exactly
    phi_kj = (W_kj - mean_k' W_k'j) * z_j            (log-odds units)
and  sum_j phi_kj + base_k = c_k(x)  (local accuracy holds exactly).

Interpretation rule: phi_kj > 0 pushes the prediction TOWARD class k.
So a positive value for "High Risk" means "increases risk", while a positive
value for "Low Risk" means "decreases risk". A positive SHAP value never means
"increases risk" on its own -- it depends on the class being explained.
"""
import numpy as np

from ..config import CLASSES, FEATURE_LABELS


def centred_weights(model):
    W = model.W
    return W - W.mean(0, keepdims=True), model.b - model.b.mean()


def shap_values(trained, rows):
    """Return array [n_rows, n_classes, n_features] and base values [n_classes]."""
    Z = trained.pre.transform(trained.vectorise(rows))
    Wc, bc = centred_weights(trained.model)
    phi = Z[:, None, :] * Wc[None, :, :]
    return phi, bc


def global_importance(trained, rows):
    phi, _ = shap_values(trained, rows)
    per_class = np.abs(phi).mean(0)                 # [k, f]
    overall = per_class.mean(0)
    feats = trained.features
    return {
        "overall": sorted(({"feature": f, "importance": round(float(v), 4)}
                           for f, v in zip(feats, overall)), key=lambda d: -d["importance"]),
        "per_class": {c: {f: round(float(v), 4) for f, v in zip(feats, per_class[i])}
                      for i, c in enumerate(CLASSES)},
    }


def _fmt(feature, value):
    if value is None:
        return "missing"
    kind = FEATURE_LABELS.get(feature, (feature, True, ""))[2]
    if kind == "pct":
        return f"{value * 100:.1f}%"
    if kind == "hrs":
        return f"{value:.2f} h"
    if kind == "pp":
        return f"{value:+.2f} pp"
    return f"{value:.3f}"


def explain_row(trained, row, predicted_idx, top_n=4):
    """Employee-level explanation for every class plus readable text."""
    phi, base = shap_values(trained, [row])
    phi = phi[0]
    feats = trained.features
    mean_raw = dict(zip(feats, trained.pre.mean.tolist()))
    high = CLASSES.index("High Risk")
    out = {"base_values": {c: round(float(base[i]), 4) for i, c in enumerate(CLASSES)},
           "class_contributions": {}}
    for i, c in enumerate(CLASSES):
        out["class_contributions"][c] = {f: round(float(v), 4) for f, v in zip(feats, phi[i])}

    def factors(class_idx):
        items = []
        for j, f in enumerate(feats):
            items.append({
                "feature": f,
                "label": FEATURE_LABELS.get(f, (f,))[0],
                "value": row.get(f),
                "value_display": _fmt(f, row.get(f)),
                "typical_display": _fmt(f, mean_raw[f]),
                "shap": round(float(phi[class_idx, j]), 4),
                "imputed": row.get(f) is None,
            })
        return items

    risk_items = factors(high)
    up = sorted([i for i in risk_items if i["shap"] > 0], key=lambda d: -d["shap"])[:top_n]
    down = sorted([i for i in risk_items if i["shap"] < 0], key=lambda d: d["shap"])[:top_n]
    out["risk_increasing"] = up
    out["risk_decreasing"] = down
    pred_items = sorted(factors(predicted_idx), key=lambda d: -abs(d["shap"]))[:top_n]
    out["predicted_class_drivers"] = pred_items

    lines = [f"Predicted: {CLASSES[predicted_idx]}. Contributions are SHAP values in log-odds "
             f"for the 'High Risk' class (positive = raises risk)."]
    for i in up:
        lines.append(f"- {i['label']} is {i['value_display']} (typical {i['typical_display']}): "
                     f"raises risk ({i['shap']:+.2f}).")
    for i in down:
        lines.append(f"- {i['label']} is {i['value_display']} (typical {i['typical_display']}): "
                     f"lowers risk ({i['shap']:+.2f}).")
    if any(i["imputed"] for i in risk_items):
        miss = ", ".join(i["label"] for i in risk_items if i["imputed"])
        lines.append(f"Note: missing values were imputed with the training mean ({miss}).")
    out["text"] = "\n".join(lines)
    return out
