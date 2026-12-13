import frappe
import pandas as pd


MODEL_FEATURES = [
    "attendance_rate",
    "absence_rate",
    "half_day_rate",
    "late_entry_rate",
    "early_exit_rate",
    "average_working_hours",
    "leave_utilization",
    "data_quality_score",
]


SNAPSHOT_FIELDS = [
    "employee",
    "employee_name",
    "department",
    "designation",
    "analysis_period_start",
    "analysis_period_end",
    "attendance_rate",
    "absence_rate",
    "half_day_rate",
    "late_entry_rate",
    "early_exit_rate",
    "average_working_hours",
    "leave_utilization",
    "goal_completion_rate",
    "kra_score",
    "appraisal_score",
    "feedback_score",
    "performance_trend",
    "data_quality_score",
    "feature_version",
    "generated_on",
]


def load_performance_snapshots():
    """
    Load Performance Feature Snapshot records from Frappe.

    Frappe records are explicitly converted into ordinary
    Python dictionaries before being passed to Pandas.
    """

    records = frappe.get_all(
        "Performance Feature Snapshot",
        fields=SNAPSHOT_FIELDS,
        order_by="employee asc",
    )

    if not records:
        frappe.throw(
            "No Performance Feature Snapshot records were found."
        )

    # Convert Frappe objects to plain Python dictionaries.
    clean_records = []

    for record in records:
        clean_record = {}

        for field in SNAPSHOT_FIELDS:
            value = record.get(field)

            if value is None:
                clean_record[field] = None
            else:
                clean_record[field] = str(value) if not isinstance(
                    value, (int, float, bool)
                ) else value

        clean_records.append(clean_record)

    return pd.DataFrame.from_records(clean_records)


def get_model_features():
    """
    Return only the features used by the performance-risk model.
    """

    dataframe = load_performance_snapshots()

    missing_features = [
        feature
        for feature in MODEL_FEATURES
        if feature not in dataframe.columns
    ]

    if missing_features:
        frappe.throw(
            "Missing model features: "
            + ", ".join(missing_features)
        )

    feature_data = dataframe[
        ["employee", "employee_name"] + MODEL_FEATURES
    ].copy()

    for feature in MODEL_FEATURES:
        feature_data[feature] = pd.to_numeric(
            feature_data[feature],
            errors="coerce",
        )

    return feature_data


def get_model_dataset():
    """
    Return the complete ML-ready dataset.
    """

    feature_data = get_model_features()

    missing_values = feature_data[MODEL_FEATURES].isnull()

    if missing_values.any().any():
        problematic_columns = [
            column
            for column in MODEL_FEATURES
            if missing_values[column].any()
        ]

        frappe.throw(
            "Missing values detected in model features: "
            + ", ".join(problematic_columns)
        )

    return feature_data