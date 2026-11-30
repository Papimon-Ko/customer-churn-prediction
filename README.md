# Customer Churn Prediction

An end-to-end machine learning project that predicts telecom customer churn risk and demonstrates how the prediction can support customer retention decisions.

The project includes a tested Python training pipeline and an interactive **Streamlit demo**. Users can enter customer information and receive a model probability, risk score, and automated campaign decision.

## Project goal

The goal is to identify customers who may be at higher risk of churning, so a telecom retention team can prioritise which customers to review first.

This project is designed as a portfolio and learning project. It is not a production retention system and does not prove that a retention intervention will prevent churn.

## Business question

> Which customers appear to have higher churn risk based on their profile, services, contract, and billing information?

## Dataset

This project uses the IBM Telco Customer Churn dataset from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).

- Raw data: 7,043 customers and 21 columns
- Data after cleaning `TotalCharges`: 7,032 customers
- Target: `Churn` (`Yes` / `No`)
- Churn rate after cleaning: 26.6%
- Inputs: customer profile, subscribed services, contract, payment method, tenure, and charges

## Project workflow

```text
Raw CSV
  → clean numeric and target columns
  → stratified train/test split
  → imputation, scaling, and one-hot encoding
  → SMOTE inside the training pipeline
  → compare classification models with 5-fold cross-validation
  → generate out-of-fold probabilities
  → select business and balanced decision thresholds
  → evaluate once on the untouched test set
  → evaluate baseline, calibration, and permutation importance
  → save the model pipeline and metadata
  → run the Streamlit prediction demo
```

Preprocessing and SMOTE are kept inside the same `imbalanced-learn` pipeline. This helps prevent the test data from influencing preprocessing or model selection.

## Model selection

Models were compared using stratified 5-fold cross-validation on the training set:

| Model | Mean CV ROC-AUC | Std |
|---|---:|---:|
| Logistic Regression | 0.8455 | 0.0050 |
| Random Forest | 0.8444 | 0.0070 |
| **Gradient Boosting** | **0.8463** | **0.0073** |

The majority-class baseline achieved `73.4%` accuracy by always predicting `No Churn`. This baseline is useful context because accuracy alone can be misleading when the target is imbalanced.

## Test-set results

The selected Gradient Boosting pipeline was evaluated on the untouched test set. ROC-AUC and Average Precision do not depend on the final decision threshold:

| Metric | Result |
|---|---:|
| Test ROC-AUC | 0.8344 |
| Average Precision | 0.6397 |
| Brier score | 0.1509 |

### Balanced demo policy — default in Streamlit

This policy selects the threshold that maximises F1 on out-of-fold training probabilities. It is more suitable for demonstrating a balanced precision/recall trade-off.

| Metric | Result |
|---|---:|
| Threshold | 0.4590 |
| Accuracy | 0.7619 |
| Precision | 0.5385 |
| Recall | 0.7299 |
| F1-score | 0.6198 |
| Customers flagged | 507 / 1,407 (36.0%) |

### Recall-first campaign policy

This policy selects the threshold that maximises simulated net benefit under the stated retention assumptions. It catches more potential churners but flags more customers for review.

| Metric | Result |
|---|---:|
| Threshold | 0.13 |
| Accuracy | 0.6084 |
| Precision | 0.3995 |
| Recall | 0.9412 |
| F1-score | 0.5610 |
| Customers flagged | 881 / 1,407 (62.6%) |

The Streamlit app lets the user switch between these two policies. This makes the difference between a model probability and a business decision threshold explicit.

## Streamlit demo

The app is an automated risk-screening demo:

1. Enter customer information in the sidebar.
2. The app sends the raw customer profile to the saved model pipeline.
3. The model returns a `Model probability`.
4. The app displays a risk score from 0 to 100.
5. The user selects either the balanced demo policy or the recall-first campaign policy.
6. The selected campaign threshold is applied automatically.
7. The app displays `High risk` or `Lower risk` and suggests a next step.

The model probability is the model output. The campaign threshold is a separate business rule.

### Demo preview

![Streamlit demo preview](docs/images/streamlit-demo.svg)

The preview shows the main flow: enter a customer profile, choose a policy, and review the model probability separately from the automated decision.

## Calibration check

The current model has a test-set Brier score of `0.1509`. This is recorded as a diagnostic, not presented as proof that the probabilities are calibrated.

For a production use case, the next step would be to compare calibration curves and consider probability calibration with a validation set. The current Streamlit score should therefore be interpreted as a model risk score, not a guaranteed real-world probability.

## Business simulation

The recall-first policy uses these explicit assumptions:

- Customer lifetime value: `$2,000`
- Retention intervention cost: `$200` per targeted customer
- Intervention success rate: `100%` for a True Positive

At threshold `0.13`, the test-set simulation produced:

| Outcome | Count |
|---|---:|
| True negatives | 504 |
| False positives | 529 |
| False negatives | 22 |
| True positives | 352 |
| Simulated intervention cost | `$176,200` |
| Simulated gross value saved | `$704,000` |
| Simulated net benefit | `$527,800` |

These are scenario-analysis values, not verified company savings. The dataset does not contain A/B-test results or actual retention outcomes.

## Current feature importance

The current pipeline uses permutation importance on the held-out test set so the explanation is aligned with the saved model. The highest-ranked raw features were:

1. Contract
2. Tenure
3. InternetService
4. TotalCharges
5. OnlineSecurity

The current artifact uses permutation importance aligned with the saved model. Older exploratory explanations are not part of the runtime application.

## Project structure

```text
customer-churn-prediction/
├── data/
│   └── Telco_Customer_Churn.csv
├── notebooks/
│   └── results_review.ipynb      # read-only review of current model results
├── src/
│   └── churn_pipeline.py          # single source of truth for training/inference
├── scripts/
│   └── train_model.py             # train and save model artifacts
├── models/
│   ├── churn_pipeline.joblib      # fitted preprocessing + model pipeline
│   └── metadata.json              # schema, thresholds, metrics, and assumptions
├── streamlit/
│   └── app.py                     # interactive prediction demo
├── tests/
│   └── test_churn_pipeline.py
├── requirements.txt
└── README.md
```

## Run locally

```bash
pip install -r requirements.txt
python scripts/train_model.py
python -m unittest discover -s tests -p "test_*.py"
streamlit run streamlit/app.py
```

To review the saved metrics and charts without retraining the model, open `notebooks/results_review.ipynb` in Jupyter or VS Code and run all cells. The notebook reads `models/metadata.json` and `models/churn_pipeline.joblib`; it is a results review, not a second training pipeline.

Then open the local URL shown by Streamlit.

## Implementation notes

The current project keeps one reusable pipeline and makes the workflow easier to reproduce:

- One raw feature schema is shared by training and Streamlit.
- Preprocessing is fit inside the training pipeline.
- SMOTE is applied during training rather than to the test set.
- The model is selected using cross-validation on training data.
- Thresholds are selected from out-of-fold training probabilities.
- A majority-class baseline is reported for context.
- Calibration is measured and reported without overclaiming.
- Current-model permutation importance is saved in metadata.
- The Streamlit app loads the saved pipeline instead of manually constructing encoded feature arrays.
- Tests verify the data contract, threshold logic, and model artifact round trip.

## Limitations

- The dataset is historical public data, not live telecom data.
- The prediction horizon is not explicitly defined in the source dataset.
- The Brier score is reported, but probability calibration has not yet been applied.
- SMOTE after one-hot encoding may create fractional values in encoded categorical columns.
- The business impact is a simulation and assumes a 100% intervention success rate.
- There is no causal experiment proving that retention actions reduce churn.
- The Streamlit profile is a demo input form and may not represent every operational data source.

## Possible next steps

- Compare SMOTE with `class_weight`, RandomOverSampler, and `SMOTENC`.
- Add calibrated probability models using a validation set.
- Add time-based validation if timestamped customer data becomes available.
- Add model monitoring and drift checks.
- Add model explanations that remain aligned with the current saved pipeline.
