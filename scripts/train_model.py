"""Train and save the current churn model."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.churn_pipeline import train_and_save


if __name__ == "__main__":
    metadata = train_and_save(
        PROJECT_ROOT / "data" / "Telco_Customer_Churn.csv",
        PROJECT_ROOT / "models",
    )
    metrics = metadata["test_metrics"]
    business = metrics["business_threshold"]
    balanced = metrics["balanced_threshold"]
    print(f"Best model: {metadata['best_model']}")
    print(f"Test ROC-AUC: {metrics['test_auc']:.4f}")
    print(f"Test Average Precision: {metrics['average_precision']:.4f}")
    print(f"Business threshold: {metadata['thresholds']['business']:.2f}")
    print(f"Balanced threshold: {metadata['thresholds']['balanced']:.2f}")
    print(f"Business recall: {business['recall']:.4f}")
    print(f"Balanced F1: {balanced['f1']:.4f}")
    print(f"Business net benefit simulation: ${business['business_impact']['net_benefit']:,.0f}")
