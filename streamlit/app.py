"""Interactive Streamlit demo for the current churn pipeline."""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.churn_pipeline import make_customer_record


MODEL_PATH = PROJECT_ROOT / "models" / "churn_pipeline.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "metadata.json"


st.set_page_config(page_title="Customer Churn Prediction", page_icon="📉", layout="wide")
st.title("Customer Churn Prediction")
st.write(
    "Enter a customer profile and click Analyze churn risk to estimate churn risk "
    "using the same pipeline that was used for training."
)


@st.cache_resource
def load_model_and_metadata():
    """Load the fitted pipeline and metadata once per Streamlit session."""

    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError(
            "Model artifacts not found. Run `python scripts/train_model.py` first."
        )
    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return model, metadata


try:
    model, metadata = load_model_and_metadata()
except Exception as error:
    st.error(f"Unable to load the model artifact: {error}")
    st.stop()


thresholds = metadata.get(
    "thresholds",
    {"business": float(metadata["threshold"]), "balanced": float(metadata["threshold"])},
)
policy_labels = {
    "balanced": "Balanced demo (F1-focused)",
    "business": "Recall-first campaign (business simulation)",
}


with st.sidebar.form("customer_input_form"):
    st.header("Customer information")

    st.subheader("Basic profile")
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior_citizen = st.selectbox(
        "Senior citizen", [0, 1], format_func=lambda value: "Yes" if value else "No"
    )
    partner = st.selectbox("Has partner", ["No", "Yes"])
    dependents = st.selectbox("Has dependents", ["No", "Yes"])
    tenure = st.slider("Tenure (months)", 0, 72, 12)

    st.subheader("Services")
    phone_service = st.selectbox("Phone service", ["Yes", "No"])
    if phone_service == "No":
        multiple_lines = "No phone service"
        st.caption("Multiple lines set automatically to: No phone service")
    else:
        multiple_lines = st.selectbox("Multiple lines", ["No", "Yes"])

    internet_service = st.selectbox("Internet service", ["No", "DSL", "Fiber optic"])
    if internet_service == "No":
        internet_dependent_options = ["No internet service"]
        st.caption("Internet-dependent services set automatically to: No internet service")
    else:
        internet_dependent_options = ["No", "Yes"]

    online_security = st.selectbox("Online security", internet_dependent_options)
    online_backup = st.selectbox("Online backup", internet_dependent_options)
    device_protection = st.selectbox("Device protection", internet_dependent_options)
    tech_support = st.selectbox("Tech support", internet_dependent_options)
    streaming_tv = st.selectbox("Streaming TV", internet_dependent_options)
    streaming_movies = st.selectbox("Streaming movies", internet_dependent_options)

    st.subheader("Contract and billing")
    monthly_charges = st.number_input("Monthly charges ($)", 0.0, 120.0, 70.0, 0.01)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.selectbox("Paperless billing", ["Yes", "No"])
    payment_method = st.selectbox(
        "Payment method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
    )

    estimate_total = st.checkbox(
        "Estimate TotalCharges from tenure × monthly charges",
        value=True,
    )
    if estimate_total:
        total_charges = tenure * monthly_charges
        st.caption(f"Estimated TotalCharges: ${total_charges:,.2f}")
    else:
        total_charges = st.number_input(
            "Total charges ($)", 0.0, 10000.0, tenure * monthly_charges, 0.01
        )

    selected_policy = st.selectbox(
        "Decision policy",
        options=["balanced", "business"],
        format_func=lambda key: policy_labels[key],
        index=0,
    )
    submitted = st.form_submit_button("Analyze churn risk", type="primary")


if not submitted:
    st.info("Complete the customer profile in the sidebar, then click Analyze churn risk.")
    st.subheader("How this demo works")
    st.write(
        "The app sends the customer profile through the saved preprocessing and model "
        "pipeline, then applies the selected campaign threshold."
    )
    st.warning(
        "This is a historical risk estimate. It does not prove that a retention action "
        "will prevent churn."
    )
    st.stop()


record = make_customer_record(
    tenure=tenure,
    monthly_charges=monthly_charges,
    contract=contract,
    gender=gender,
    senior_citizen=senior_citizen,
    partner=partner,
    dependents=dependents,
    phone_service=phone_service,
    multiple_lines=multiple_lines,
    internet_service=internet_service,
    online_security=online_security,
    online_backup=online_backup,
    device_protection=device_protection,
    tech_support=tech_support,
    streaming_tv=streaming_tv,
    streaming_movies=streaming_movies,
    paperless_billing=paperless_billing,
    payment_method=payment_method,
    total_charges=total_charges,
)

features = pd.DataFrame([record], columns=metadata["features"])
model_probability = float(model.predict_proba(features)[0, 1])
campaign_threshold = float(thresholds[selected_policy])
is_high_risk = model_probability >= campaign_threshold
risk_score = model_probability * 100

st.subheader("Prediction result")
probability_col, threshold_col, decision_col = st.columns(3)
with probability_col:
    st.metric("Model probability", f"{model_probability:.1%}")
with threshold_col:
    st.metric("Campaign threshold", f"{campaign_threshold:.1%}")
with decision_col:
    st.metric("Automated decision", "High risk" if is_high_risk else "Lower risk")

st.progress(model_probability, text=f"Risk score: {risk_score:.1f}/100")
st.caption(f"Selected policy: {policy_labels[selected_policy]}")

if is_high_risk:
    st.error("High-risk customer: review this customer for a retention action.")
else:
    st.success("Lower-risk customer under the selected campaign policy.")

st.subheader("Input summary")
st.dataframe(features.T.rename(columns={0: "value"}), use_container_width=True)

with st.expander("How to interpret this result"):
    st.markdown(
        "- **Model probability:** output produced by the trained model.\n"
        "- **Risk score:** the same probability displayed on a 0–100 scale.\n"
        "- **Campaign threshold:** business rule used to convert probability into a flag.\n"
        "- **Important:** this is an association-based risk estimate, not a causal guarantee."
    )
