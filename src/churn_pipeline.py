"""Leakage-safe training and inference utilities for customer churn.

This module is the single source of truth for model training and Streamlit
inference.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
)
from sklearn.inspection import permutation_importance
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_STATE = 42
TARGET = "Churn"

RAW_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [column for column in RAW_FEATURES if column not in NUMERIC_FEATURES]

BUSINESS_ASSUMPTIONS = {
    "customer_lifetime_value": 2000.0,
    "retention_program_cost": 200.0,
    "intervention_success_rate": 1.0,
}


def load_dataset(path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load the raw Telco dataset and return cleaned features plus binary target."""

    data = pd.read_csv(path)
    missing_columns = {TARGET, *RAW_FEATURES} - set(data.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")

    data = data.copy()
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    data = data.dropna(subset=["TotalCharges", TARGET]).reset_index(drop=True)
    data[TARGET] = data[TARGET].map({"No": 0, "Yes": 1})
    if data[TARGET].isna().any():
        raise ValueError("Churn contains values other than 'Yes' and 'No'.")

    X = data[RAW_FEATURES].copy()
    y = data[TARGET].astype(int)
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """Create preprocessing that is fit inside each training fold."""

    numeric_transformer = SklearnPipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = SklearnPipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, NUMERIC_FEATURES),
            ("categorical", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_candidate_pipelines(random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    """Return candidate models with preprocessing and SMOTE in one pipeline."""

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=5,
            random_state=random_state,
            n_jobs=1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            random_state=random_state,
        ),
    }
    return {
        name: Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("smote", SMOTE(random_state=random_state)),
                ("model", model),
            ]
        )
        for name, model in models.items()
    }


def calculate_business_impact(
    y_true: pd.Series | np.ndarray,
    probabilities: pd.Series | np.ndarray,
    threshold: float,
    *,
    customer_lifetime_value: float = BUSINESS_ASSUMPTIONS["customer_lifetime_value"],
    retention_program_cost: float = BUSINESS_ASSUMPTIONS["retention_program_cost"],
    intervention_success_rate: float = BUSINESS_ASSUMPTIONS["intervention_success_rate"],
) -> dict[str, float | int]:
    """Calculate an incremental retention simulation at a chosen threshold."""

    y_true_array = np.asarray(y_true).astype(int)
    probability_array = np.asarray(probabilities).astype(float)
    predictions = (probability_array >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true_array, predictions, labels=[0, 1]).ravel()

    intervention_count = int(tp + fp)
    retention_cost = intervention_count * retention_program_cost
    gross_value_saved = tp * customer_lifetime_value * intervention_success_rate
    net_benefit = gross_value_saved - retention_cost

    return {
        "threshold": float(threshold),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "intervention_count": intervention_count,
        "retention_cost": float(retention_cost),
        "gross_value_saved": float(gross_value_saved),
        "missed_churn_value": float(fn * customer_lifetime_value),
        "net_benefit": float(net_benefit),
        "roi_percent": float((net_benefit / retention_cost * 100) if retention_cost else 0.0),
    }


def select_threshold(
    y_true: pd.Series | np.ndarray,
    probabilities: pd.Series | np.ndarray,
    *,
    thresholds: np.ndarray | None = None,
) -> dict[str, Any]:
    """Choose the threshold with the highest simulated net benefit."""

    candidate_thresholds = (
        np.arange(0.05, 0.96, 0.01) if thresholds is None else np.asarray(thresholds)
    )
    impacts = [
        calculate_business_impact(y_true, probabilities, float(threshold))
        for threshold in candidate_thresholds
    ]
    best = max(impacts, key=lambda impact: (impact["net_benefit"], -impact["threshold"]))
    return best


def select_f1_threshold(
    y_true: pd.Series | np.ndarray,
    probabilities: pd.Series | np.ndarray,
) -> dict[str, float]:
    """Choose a threshold that maximises F1 on out-of-fold probabilities."""

    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        return {"threshold": 0.5, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    f1_scores = 2 * precision[:-1] * recall[:-1] / (
        precision[:-1] + recall[:-1] + 1e-12
    )
    best_index = int(np.nanargmax(f1_scores))
    return {
        "threshold": float(thresholds[best_index]),
        "precision": float(precision[best_index]),
        "recall": float(recall[best_index]),
        "f1": float(f1_scores[best_index]),
    }


def evaluate_baseline(y_train: pd.Series, y_test: pd.Series) -> dict[str, Any]:
    """Evaluate a majority-class baseline for context."""

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(np.zeros((len(y_train), 1)), y_train)
    predictions = baseline.predict(np.zeros((len(y_test), 1)))
    return {
        "strategy": "most_frequent",
        "predicted_class": int(baseline.classes_[np.argmax(baseline.class_prior_)]),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
    }


def calibration_summary(
    y_true: pd.Series | np.ndarray,
    probabilities: pd.Series | np.ndarray,
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Summarise probability calibration without claiming the model is calibrated."""

    fraction_positive, mean_predicted = calibration_curve(
        y_true,
        probabilities,
        n_bins=n_bins,
        strategy="quantile",
    )
    return {
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "n_bins": int(len(fraction_positive)),
        "fraction_of_positives": [float(value) for value in fraction_positive],
        "mean_predicted_probability": [float(value) for value in mean_predicted],
    }


def train_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Compare candidates with CV, select one, choose threshold from OOF scores, and fit it."""

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    pipelines = build_candidate_pipelines(random_state)
    results: dict[str, dict[str, float]] = {}

    for name, pipeline in pipelines.items():
        scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
        results[name] = {
            "cv_auc_mean": float(scores.mean()),
            "cv_auc_std": float(scores.std()),
        }

    best_name = max(results, key=lambda name: results[name]["cv_auc_mean"])
    best_pipeline = build_candidate_pipelines(random_state)[best_name]
    oof_probabilities = cross_val_predict(
        best_pipeline,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    business_threshold_info = select_threshold(y_train, oof_probabilities)
    balanced_threshold_info = select_f1_threshold(y_train, oof_probabilities)
    best_pipeline.fit(X_train, y_train)

    return {
        "results": results,
        "best_name": best_name,
        "best_model": best_pipeline,
        "threshold_info": business_threshold_info,
        "business_threshold_info": business_threshold_info,
        "balanced_threshold_info": balanced_threshold_info,
    }


def evaluate_model(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float,
) -> dict[str, Any]:
    """Evaluate a fitted model once on the untouched test set."""

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    impact = calculate_business_impact(y_test, probabilities, threshold)
    return {
        "test_auc": float(roc_auc_score(y_test, probabilities)),
        "average_precision": float(average_precision_score(y_test, probabilities)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "business_impact": impact,
        "calibration": calibration_summary(y_test, probabilities),
    }


def make_customer_record(
    *,
    tenure: int,
    monthly_charges: float,
    contract: str,
    gender: str = "Male",
    senior_citizen: int = 0,
    partner: str = "No",
    dependents: str = "No",
    phone_service: str = "Yes",
    multiple_lines: str = "No",
    internet_service: str = "No",
    online_security: str = "No",
    online_backup: str = "No",
    device_protection: str = "No",
    tech_support: str = "No",
    streaming_tv: str = "No",
    streaming_movies: str = "No",
    paperless_billing: str = "Yes",
    payment_method: str = "Mailed check",
    total_charges: float | None = None,
) -> dict[str, Any]:
    """Build a raw customer record in exactly the training column order."""

    record = {
        "gender": gender,
        "SeniorCitizen": int(senior_citizen),
        "Partner": partner,
        "Dependents": dependents,
        "tenure": int(tenure),
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": float(monthly_charges),
        "TotalCharges": float(
            total_charges if total_charges is not None else tenure * monthly_charges
        ),
    }
    return {feature: record[feature] for feature in RAW_FEATURES}


def train_and_save(
    data_path: str | Path,
    model_dir: str | Path,
    *,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Train on the real dataset, evaluate once, and save model plus metadata."""

    X, y = load_dataset(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=random_state,
        stratify=y,
    )
    training = train_models(X_train, y_train, random_state=random_state)
    business_threshold = float(training["business_threshold_info"]["threshold"])
    balanced_threshold = float(training["balanced_threshold_info"]["threshold"])
    business_evaluation = evaluate_model(
        training["best_model"], X_test, y_test, business_threshold
    )
    balanced_evaluation = evaluate_model(
        training["best_model"], X_test, y_test, balanced_threshold
    )
    baseline = evaluate_baseline(y_train, y_test)

    permutation = permutation_importance(
        training["best_model"],
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=5,
        random_state=random_state,
        n_jobs=1,
    )
    feature_importance = [
        {
            "feature": feature,
            "importance_mean": float(importance),
            "importance_std": float(std),
        }
        for feature, importance, std in sorted(
            zip(RAW_FEATURES, permutation.importances_mean, permutation.importances_std),
            key=lambda item: item[1],
            reverse=True,
        )
    ]

    model_path = Path(model_dir)
    model_path.mkdir(parents=True, exist_ok=True)
    joblib.dump(training["best_model"], model_path / "churn_pipeline.joblib")

    metadata = {
        "version": "1.0.0",
        "random_state": random_state,
        "rows_after_cleaning": int(len(X)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "target_rate": float(y.mean()),
        "features": RAW_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "best_model": training["best_name"],
        "cross_validation": training["results"],
        "threshold_selection": "out_of_fold_training_probabilities",
        # Keep this key for backwards compatibility with earlier metadata.
        "threshold": business_threshold,
        "thresholds": {
            "business": business_threshold,
            "balanced": balanced_threshold,
        },
        "default_app_policy": "balanced",
        "test_metrics": {
            "test_auc": business_evaluation["test_auc"],
            "average_precision": business_evaluation["average_precision"],
            "business_threshold": business_evaluation,
            "balanced_threshold": balanced_evaluation,
        },
        "calibration": business_evaluation["calibration"],
        "baseline": baseline,
        "feature_importance": feature_importance,
        "business_assumptions": BUSINESS_ASSUMPTIONS,
        "limitations": [
            "Business impact is a simulation, not an intervention experiment.",
            "The dataset is historical and may not represent a current telecom population.",
            "A probability threshold is a decision rule, not a causal statement.",
        ],
    }
    (model_path / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata
