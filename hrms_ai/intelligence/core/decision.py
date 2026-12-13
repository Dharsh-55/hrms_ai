"""Rule baseline, confidence/uncertainty and the decision engine (Issue 2).

One decision path: ML is primary; rules are a transparent baseline used to
validate the ML output and as the fallback when ML is not trustworthy.
AI never makes employment decisions - it only flags for HR review.
"""
import math
import numpy as np

from ..config import (CLASSES, RULES, CONF_HIGH_PROB, CONF_LOW_PROB, DQ_MIN_FOR_ML,
                      DQ_GOOD, OOD_Z)


def rule_risk(f):
    def hit(level):
        r = RULES[level]
        reasons = []
        if f.get("attendance_rate") is not None and f["attendance_rate"] < r["attendance_rate_lt"]:
            reasons.append(f"attendance below {r['attendance_rate_lt']:.0%}")
        if f.get("absence_rate") is not None and f["absence_rate"] > r["absence_rate_gt"]:
            reasons.append(f"absence above {r['absence_rate_gt']:.0%}")
        if f.get("late_entry_rate") is not None and f["late_entry_rate"] > r["late_entry_rate_gt"]:
            reasons.append(f"late entries above {r['late_entry_rate_gt']:.0%}")
        return reasons
    for level, label in (("high", "High Risk"), ("medium", "Medium Risk")):
        reasons = hit(level)
        if reasons:
            return label, reasons
    return "Low Risk", ["attendance indicators within normal range"]


def uncertainty(proba):
    p = np.asarray(proba, float)
    ent = -(p * np.log(p + 1e-12)).sum() / math.log(len(p))
    return {"max_probability": round(float(p.max()), 4), "normalised_entropy": round(float(ent), 4)}


def ood_features(trained, row):
    out = []
    for f, m, s in zip(trained.features, trained.pre.mean, trained.pre.std):
        v = row.get(f)
        if v is not None and s > 0 and abs((v - m) / s) > OOD_Z:
            out.append(f)
    return out


def decide(proba, features, trained, dq):
    """Return the final decision dict."""
    rule_label, rule_reasons = rule_risk(features)
    if trained is None or dq < DQ_MIN_FOR_ML:
        return {
            "method": "Rule-based fallback",
            "risk_level": rule_label, "rule_based_risk": rule_label, "agreement": 1,
            "confidence_level": "Low", "confidence_score": round(0.5 * dq, 4),
            "requires_human_review": 1,
            "reasons": rule_reasons + (["no active model"] if trained is None else
                                       [f"data quality {dq:.2f} below {DQ_MIN_FOR_ML}"]),
            "uncertainty": None, "ood_features": [],
        }
    unc = uncertainty(proba)
    ml_label = CLASSES[int(np.argmax(proba))]
    ood = ood_features(trained, features)
    pmax = unc["max_probability"]
    if pmax >= CONF_HIGH_PROB and dq >= DQ_GOOD and not ood:
        level = "High"
    elif pmax < CONF_LOW_PROB or dq < 0.65 or len(ood) > 1:
        level = "Low"
    else:
        level = "Medium"
    agreement = int(ml_label == rule_label)
    reasons = []
    if not agreement:
        reasons.append(f"rule baseline says {rule_label}: " + "; ".join(rule_reasons))
    if ood:
        reasons.append("unusual values (outside training range): " + ", ".join(ood))
    review = int(ml_label == "High Risk" or level == "Low" or not agreement)
    return {
        "method": "ML Model", "risk_level": ml_label, "rule_based_risk": rule_label,
        "agreement": agreement, "confidence_level": level,
        "confidence_score": round(pmax * (0.5 + 0.5 * dq), 4),
        "requires_human_review": review, "reasons": reasons,
        "uncertainty": unc, "ood_features": ood,
    }
