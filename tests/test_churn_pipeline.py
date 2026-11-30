import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import joblib

from src.churn_pipeline import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    RAW_FEATURES,
    TARGET,
    build_candidate_pipelines,
    calibration_summary,
    calculate_business_impact,
    evaluate_baseline,
    load_dataset,
    make_customer_record,
    select_f1_threshold,
    select_threshold,
    train_and_save,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "Telco_Customer_Churn.csv"


class ChurnPipelineContractTests(unittest.TestCase):
    def test_load_dataset_returns_expected_contract(self):
        X, y = load_dataset(DATA_PATH)

        self.assertEqual(list(X.columns), RAW_FEATURES)
        self.assertEqual(len(X), len(y))
        self.assertEqual(set(y.unique()), {0, 1})
        self.assertEqual(len(X), 7032)
        self.assertNotIn("customerID", X.columns)

    def test_preprocessor_handles_unseen_categories(self):
        X, y = load_dataset(DATA_PATH)
        pipeline = build_candidate_pipelines()["Logistic Regression"]
        sample = X.iloc[:80].copy()
        sample.loc[sample.index[0], "Contract"] = "Unknown contract"

        pipeline.fit(X.iloc[80:180], y.iloc[80:180])
        probabilities = pipeline.predict_proba(sample)[:, 1]

        self.assertEqual(probabilities.shape, (80,))
        self.assertTrue(((probabilities >= 0) & (probabilities <= 1)).all())

    def test_customer_record_uses_raw_feature_names(self):
        record = make_customer_record(
            tenure=12,
            monthly_charges=70.0,
            contract="Month-to-month",
        )

        self.assertEqual(list(record), RAW_FEATURES)
        self.assertEqual(record["tenure"], 12)
        self.assertEqual(record["MonthlyCharges"], 70.0)
        self.assertEqual(record["TotalCharges"], 840.0)

    def test_threshold_selection_returns_business_threshold(self):
        y_true = pd.Series([0, 0, 1, 1, 1, 0])
        probabilities = pd.Series([0.05, 0.20, 0.30, 0.70, 0.90, 0.80])

        result = select_threshold(y_true, probabilities)

        self.assertIn("threshold", result)
        self.assertIn("net_benefit", result)
        self.assertGreaterEqual(result["threshold"], 0.05)
        self.assertLessEqual(result["threshold"], 0.95)

    def test_f1_threshold_returns_metrics(self):
        y_true = pd.Series([0, 0, 1, 1, 1, 0])
        probabilities = pd.Series([0.05, 0.20, 0.30, 0.70, 0.90, 0.80])

        result = select_f1_threshold(y_true, probabilities)

        self.assertIn("threshold", result)
        self.assertIn("f1", result)
        self.assertGreaterEqual(result["f1"], 0.0)
        self.assertLessEqual(result["f1"], 1.0)

    def test_baseline_metrics_are_available(self):
        y_train = pd.Series([0, 0, 0, 1, 1])
        y_test = pd.Series([0, 0, 1, 1])

        result = evaluate_baseline(y_train, y_test)

        self.assertAlmostEqual(result["accuracy"], 0.5)
        self.assertEqual(result["strategy"], "most_frequent")

    def test_calibration_summary_returns_brier_score(self):
        y_true = pd.Series([0, 0, 1, 1])
        probabilities = pd.Series([0.10, 0.20, 0.80, 0.90])

        result = calibration_summary(y_true, probabilities)

        self.assertIn("brier_score", result)
        self.assertGreaterEqual(result["brier_score"], 0.0)
        self.assertLessEqual(result["brier_score"], 1.0)

    def test_business_impact_counts_confusion_matrix(self):
        y_true = pd.Series([0, 0, 1, 1])
        probabilities = pd.Series([0.10, 0.80, 0.90, 0.20])

        result = calculate_business_impact(y_true, probabilities, threshold=0.5)

        self.assertEqual(result["true_negatives"], 1)
        self.assertEqual(result["false_positives"], 1)
        self.assertEqual(result["false_negatives"], 1)
        self.assertEqual(result["true_positives"], 1)

    def test_training_artifact_round_trip(self):
        raw = pd.read_csv(DATA_PATH)
        churn = raw[raw["Churn"] == "Yes"].head(120)
        no_churn = raw[raw["Churn"] == "No"].head(120)
        sample_path = Path(tempfile.mkdtemp()) / "sample.csv"
        pd.concat([churn, no_churn], ignore_index=True).to_csv(sample_path, index=False)

        model_dir = sample_path.parent / "models"
        metadata = train_and_save(sample_path, model_dir)
        model = joblib.load(model_dir / "churn_pipeline.joblib")
        X, _ = load_dataset(sample_path)

        probabilities = model.predict_proba(X.head(5))[:, 1]
        with (model_dir / "metadata.json").open(encoding="utf-8") as handle:
            saved_metadata = json.load(handle)

        self.assertEqual(metadata["version"], "1.0.0")
        self.assertEqual(saved_metadata["features"], RAW_FEATURES)
        self.assertIn("thresholds", saved_metadata)
        self.assertIn("baseline", saved_metadata)
        self.assertIn("calibration", saved_metadata)
        self.assertEqual(probabilities.shape, (5,))


if __name__ == "__main__":
    unittest.main()
