import frappe
import pandas as pd

from hrms_ai.hr_intelligence.ml.feature_loader import (
    MODEL_FEATURES,
    get_model_dataset,
)


TARGET_FIELD = "performance_risk"


def get_risk_label(appraisal_score):
    """
    Convert the historical appraisal score into a
    performance-risk class.

    These thresholds are based on the current project's
    appraisal-score distribution.
    """

    if appraisal_score is None:
        return None

    appraisal_score = float(appraisal_score)

    if appraisal_score >= 1.354:
        return "Low"

    if appraisal_score >= 1.086:
        return "Medium"

    return "High"


def load_target_data():
    """
    Load employee appraisal outcomes from Frappe.
    """

    records = frappe.get_all(
        "Appraisal",
        fields=[
            "employee",
            "final_score",
            "appraisal_cycle",
            "start_date",
            "end_date",
        ],
        order_by="employee asc",
    )

    if not records:
        frappe.throw(
            "No Appraisal records were found."
        )

    clean_records = []

    for record in records:
        clean_records.append({
            "employee": record.get("employee"),
            "final_score": record.get("final_score"),
            "appraisal_cycle": record.get("appraisal_cycle"),
            "start_date": record.get("start_date"),
            "end_date": record.get("end_date"),
        })

    dataframe = pd.DataFrame.from_records(clean_records)

    dataframe["performance_risk"] = dataframe[
        "final_score"
    ].apply(get_risk_label)

    return dataframe


def build_training_dataset():
    """
    Combine Performance Feature Snapshots with historical
    appraisal outcomes.
    """

    features = get_model_dataset()
    targets = load_target_data()

    dataset = features.merge(
        targets[
            [
                "employee",
                "final_score",
                "performance_risk",
                "appraisal_cycle",
                "start_date",
                "end_date",
            ]
        ],
        on="employee",
        how="inner",
    )

    if dataset.empty:
        frappe.throw(
            "No employees could be matched between "
            "Performance Feature Snapshot and Appraisal."
        )

    missing_targets = dataset[
        dataset[TARGET_FIELD].isna()
    ]

    if not missing_targets.empty:
        frappe.throw(
            "Some employees do not have a valid performance-risk target."
        )

    return dataset


def get_training_features_and_target():
    """
    Return X and y for machine-learning training.
    """

    dataset = build_training_dataset()

    X = dataset[MODEL_FEATURES].copy()
    y = dataset[TARGET_FIELD].copy()

    return X, y, dataset
