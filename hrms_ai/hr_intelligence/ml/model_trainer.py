import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from xgboost import XGBClassifier
import shap
from hrms_ai.hr_intelligence.ml.dataset_builder import (
    get_training_features_and_target,
)
from hrms_ai.hr_intelligence.ml.feature_loader import MODEL_FEATURES
import frappe

RANDOM_STATE = 42


def get_models():
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=4,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
        ),
    }


def evaluate_model(model_name, model, X, y):
    loo = LeaveOneOut()

    # Encode text labels for XGBoost:
    # High -> 0, Low -> 1, Medium -> 2
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    # Leave-One-Out Cross-Validation
    predictions_encoded = cross_val_predict(
        model,
        X,
        y_encoded,
        cv=loo,
        method="predict",
    )

    # Convert predictions back to:
    # High / Low / Medium
    predictions = label_encoder.inverse_transform(
        predictions_encoded.astype(int)
    )

    # Evaluation metrics
    accuracy = accuracy_score(
        y,
        predictions,
    )

    precision = precision_score(
        y,
        predictions,
        average="weighted",
        zero_division=0,
    )

    recall = recall_score(
        y,
        predictions,
        average="weighted",
        zero_division=0,
    )

    f1 = f1_score(
        y,
        predictions,
        average="weighted",
        zero_division=0,
    )

    # Keep a consistent class order
    labels = ["High", "Medium", "Low"]

    confusion = confusion_matrix(
        y,
        predictions,
        labels=labels,
    )

    report = classification_report(
        y,
        predictions,
        labels=labels,
        zero_division=0,
    )

    return {
        "model": model_name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": confusion,
        "classification_report": report,
        "predictions": predictions,
    }


def compare_models():
    X, y, dataset = get_training_features_and_target()

    models = get_models()

    results = []

    for model_name, model in models.items():
        result = evaluate_model(
            model_name,
            model,
            X,
            y,
        )

        results.append(result)

    results_df = pd.DataFrame(
        [
            {
                "model": result["model"],
                "accuracy": result["accuracy"],
                "precision": result["precision"],
                "recall": result["recall"],
                "f1_score": result["f1_score"],
            }
            for result in results
        ]
    )

    results_df = results_df.sort_values(
        by="f1_score",
        ascending=False,
    ).reset_index(drop=True)

    return results_df, results, dataset

def train_xgboost_model():
    X, y, dataset = get_training_features_and_target()

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    model = XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
    )

    model.fit(X, y_encoded)

    return model, label_encoder, X, y, dataset


def get_employee_analysis(employee_id):
    model, label_encoder, X, y, dataset = train_xgboost_model()

    employee_row = dataset[
        dataset["employee"] == employee_id
    ]

    if employee_row.empty:
        raise ValueError(
            f"Employee {employee_id} was not found in the training dataset."
        )

    employee_features = employee_row[MODEL_FEATURES]

    prediction_encoded = model.predict(employee_features)[0]

    prediction = label_encoder.inverse_transform(
        [int(prediction_encoded)]
    )[0]

    probabilities = model.predict_proba(employee_features)[0]

    confidence = float(max(probabilities) * 100)

    employee_name = employee_row.iloc[0]["employee_name"]

    # SHAP explanation
    
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(employee_features)

    # Handle SHAP output shapes for multiclass XGBoost
    if isinstance(shap_values, list):
        shap_array = shap_values[int(prediction_encoded)][0]

    else:
        shap_array = shap_values

        # Possible shape:
        # (1, number_of_features, number_of_classes)
        if len(shap_array.shape) == 3:
            shap_array = shap_array[
                0,
                :,
                int(prediction_encoded)
            ]

        # Possible shape:
        # (1, number_of_features)
        elif len(shap_array.shape) == 2:
            shap_array = shap_array[0]

        # Safety check
        elif len(shap_array.shape) != 1:
            raise ValueError(
                f"Unexpected SHAP output shape: {shap_array.shape}"
            )

    feature_descriptions = {
        "attendance_rate": "Attendance Rate",
        "absence_rate": "Absence Rate",
        "half_day_rate": "Half-Day Rate",
        "late_entry_rate": "Late Entry Rate",
        "early_exit_rate": "Early Exit Rate",
        "average_working_hours": "Working Hours",
        "leave_utilization": "Leave Utilization",
        "data_quality_score": "Data Quality",
    }

    contributions = []

    for index, feature in enumerate(MODEL_FEATURES):
        contributions.append({
            "feature": feature,
            "label": feature_descriptions.get(
                feature,
                feature.replace("_", " ").title(),
            ),
            "value": float(employee_features.iloc[0][feature]),
            "shap_value": float(shap_array[index]),
        })

    contributions.sort(
        key=lambda item: abs(item["shap_value"]),
        reverse=True,
    )

    return {
        "employee": employee_id,
        "employee_name": employee_name,
        "model": "XGBoost",
        "risk_level": prediction,
        "confidence": confidence,
        "features": {
            feature: float(employee_features.iloc[0][feature])
            for feature in MODEL_FEATURES
        },
        "shap_contributions": contributions,
    }


def analyze_employee(employee_id):
    analysis = get_employee_analysis(employee_id)

    print()
    print("AI PERFORMANCE ANALYSIS")
    print("=" * 60)

    print(f"Employee       : {analysis['employee_name']}")
    print(f"Employee ID     : {analysis['employee']}")
    print(f"Model           : {analysis['model']}")
    print(f"Risk Level      : {analysis['risk_level']}")
    print(f"Probability     : {analysis['confidence']:.2f}%")

    print()
    print("INPUT FEATURES")
    print("-" * 60)

    feature_labels = {
        "attendance_rate": "Attendance Rate",
        "absence_rate": "Absence Rate",
        "half_day_rate": "Half-Day Rate",
        "late_entry_rate": "Late Entry Rate",
        "early_exit_rate": "Early Exit Rate",
        "average_working_hours": "Average Working Hours",
        "leave_utilization": "Leave Utilization",
        "data_quality_score": "Data Quality Score",
    }

    for feature, value in analysis["features"].items():
        label = feature_labels[feature]

        if feature == "average_working_hours":
            print(f"{label:<28}: {value:.2f}")
        else:
            print(f"{label:<28}: {value:.2f}%")

    print()
    print("XAI EXPLANATION - SHAP")
    print("-" * 60)

    for item in analysis["shap_contributions"][:5]:

        direction = (
            "increases risk"
            if item["shap_value"] > 0
            else "decreases risk"
        )

        print(
            f"{item['label']:<28}: "
            f"{item['shap_value']:+.4f} "
            f"({direction})"
        )

    print("=" * 60)
    analysis["analysis_record"] = save_ai_analysis(analysis)
    return analysis


def compare_employees(employee_1, employee_2):

    analysis_1 = get_employee_analysis(employee_1)
    analysis_2 = get_employee_analysis(employee_2)

    print()
    print("AI PERFORMANCE COMPARISON")
    print("=" * 75)

    print(
        f"{'':30}"
        f"{analysis_1['employee_name']:<20}"
        f"{analysis_2['employee_name']:<20}"
    )

    print(
        f"{'Employee ID':30}"
        f"{analysis_1['employee']:<20}"
        f"{analysis_2['employee']:<20}"
    )

    print(
        f"{'Model':30}"
        f"{analysis_1['model']:<20}"
        f"{analysis_2['model']:<20}"
    )

    print(
        f"{'Risk Level':30}"
        f"{analysis_1['risk_level']:<20}"
        f"{analysis_2['risk_level']:<20}"
    )

    print(
        f"{'Probability':30}"
        f"{analysis_1['confidence']:.2f}%"
        f"{'':14}"
        f"{analysis_2['confidence']:.2f}%"
    )

    print()
    print("FEATURE COMPARISON")
    print("-" * 75)

    feature_labels = {
        "attendance_rate": "Attendance Rate",
        "absence_rate": "Absence Rate",
        "half_day_rate": "Half-Day Rate",
        "late_entry_rate": "Late Entry Rate",
        "early_exit_rate": "Early Exit Rate",
        "average_working_hours": "Average Working Hours",
        "leave_utilization": "Leave Utilization",
        "data_quality_score": "Data Quality Score",
    }

    for feature in MODEL_FEATURES:

        label = feature_labels[feature]

        value_1 = analysis_1["features"][feature]
        value_2 = analysis_2["features"][feature]

        if feature == "average_working_hours":
            print(
                f"{label:<30}"
                f"{value_1:<20.2f}"
                f"{value_2:<20.2f}"
            )
        else:
            print(
                f"{label:<30}"
                f"{value_1:<20.2f}"
                f"{value_2:<20.2f}"
            )

    print()
    print("SHAP EXPLANATION")
    print("-" * 75)

    print(analysis_1["employee_name"])
    print()

    for item in analysis_1["shap_contributions"][:4]:

        direction = (
            "increases risk"
            if item["shap_value"] > 0
            else "decreases risk"
        )

        print(
            f"  {item['label']:<25} "
            f"{item['shap_value']:+.4f} "
            f"({direction})"
        )

    print()
    print(analysis_2["employee_name"])
    print()

    for item in analysis_2["shap_contributions"][:4]:

        direction = (
            "increases risk"
            if item["shap_value"] > 0
            else "decreases risk"
        )

        print(
            f"  {item['label']:<25} "
            f"{item['shap_value']:+.4f} "
            f"({direction})"
        )

    print()
    print("COMPARATIVE INSIGHT")
    print("-" * 75)

    top_1 = analysis_1["shap_contributions"][0]
    top_2 = analysis_2["shap_contributions"][0]

    print(
        f"{analysis_1['employee_name']}'s strongest model contribution: "
        f"{top_1['label']} ({top_1['shap_value']:+.4f})"
    )

    print(
        f"{analysis_2['employee_name']}'s strongest model contribution: "
        f"{top_2['label']} ({top_2['shap_value']:+.4f})"
    )

    print("=" * 75)

    return {
        "employee_1": analysis_1,
        "employee_2": analysis_2,
    }

def save_ai_analysis(analysis):
    employee_id = analysis["employee"]

    employee = frappe.get_doc("Employee", employee_id)

    data = {
        "employee": employee_id,
        "analysis_date": frappe.utils.today(),
        "department": employee.department,
        "branch": employee.branch,
        "designation": employee.designation,
        "intelligence_status": "Prediction Completed",
        "risk_level": analysis["risk_level"],
        "confidence_level": analysis["confidence"],
        "analysis_status": "Analysis Completed",
        "analysis_message": (
            "Performance analysis generated using XGBoost "
            "with SHAP-based explainability."
        ),
    }

    if frappe.db.exists("AI Performance Analysis", {"employee": employee_id}):
        doc_name = frappe.db.get_value(
            "AI Performance Analysis",
            {"employee": employee_id},
            "name",
        )

        doc = frappe.get_doc(
            "AI Performance Analysis",
            doc_name,
        )

        for field, value in data.items():
            doc.set(field, value)

        doc.save(ignore_permissions=True)

    else:
        doc = frappe.get_doc({
            "doctype": "AI Performance Analysis",
            **data,
        })

        doc.insert(ignore_permissions=True)

    frappe.db.commit()

    return doc.name