"""
streamlit_app.py -- Customer Churn Prediction Web Application
Section 14 of the Customer Churn Prediction project.

Launch command (from the project root):
    .venv\\Scripts\\streamlit run app/streamlit_app.py

The application loads the pre-trained XGBoost pipeline from
models/customer_churn_pipeline.joblib and provides an interactive
form for predicting whether a given customer is likely to churn.
"""

from __future__ import annotations

import sys
import pathlib
from typing import Any

import streamlit as st
import pandas as pd

# ---------------------------------------------------------------------------
# Make sure the app/ directory is importable regardless of working directory
# ---------------------------------------------------------------------------
_APP_DIR = pathlib.Path(__file__).resolve().parent
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

from utils import (
    load_model,
    predict_churn,
    get_risk_category,
    get_retention_recommendations,
    compute_shap_values,
    get_top_shap_features,
    CATEGORICAL_OPTIONS,
    NUMERIC_RANGES,
    MODEL_PATH,
)


# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Custom CSS -- minimal, clean styling
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1a1a2e;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.0rem;
        color: #555555;
        margin-bottom: 1.5rem;
    }
    .result-box {
        padding: 1.2rem 1.5rem;
        border-radius: 8px;
        margin-bottom: 1rem;
    }
    .section-header {
        font-size: 1.1rem;
        font-weight: 600;
        color: #1a1a2e;
        border-bottom: 2px solid #e0e0e0;
        padding-bottom: 0.3rem;
        margin-bottom: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Model loading (cached so it loads once per session)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading model...")
def get_pipeline():
    """Load the fitted pipeline once and cache it for the session."""
    return load_model()


# ---------------------------------------------------------------------------
# Sidebar -- project information
# ---------------------------------------------------------------------------

def render_sidebar() -> None:
    with st.sidebar:
        st.markdown("## 📋 About this App")
        st.markdown(
            "This application uses a **tuned XGBoost classifier** trained on "
            "the IBM Telco Customer Churn dataset to estimate the likelihood "
            "that a given customer will cancel their service."
        )
        st.markdown("---")

        st.markdown("### 🔧 Model Information")
        st.markdown(
            f"""
| Property | Detail |
|---|---|
| **Model** | Tuned XGBoost |
| **Artifact** | `customer_churn_pipeline.joblib` |
| **Preprocessing** | StandardScaler + OneHotEncoder |
| **Classifier** | XGBClassifier (400 estimators) |
| **Features** | 19 input features |
| **Target** | Churn (Yes / No) |
"""
        )
        st.markdown("---")

        st.markdown("### 🎨 Risk Bands")
        st.markdown(
            """
These bands are communication categories applied after prediction.
They are not independently validated business thresholds.

| Band | Probability |
|---|---|
| 🟢 Low Risk | Below 30% |
| 🟡 Medium Risk | 30% – 59% |
| 🔴 High Risk | 60% and above |
"""
        )
        st.markdown("---")
        st.markdown(
            "**Dataset**: IBM Telco Customer Churn  \n"
            "**Project**: Sections 1–14"
        )


# ---------------------------------------------------------------------------
# Input form
# ---------------------------------------------------------------------------

def render_input_form() -> dict:
    """
    Render the customer information form and return a dictionary of
    the 19 feature values entered by the user.
    """
    st.markdown('<p class="section-header">👤 Customer Information</p>',
                unsafe_allow_html=True)

    with st.form(key="churn_prediction_form"):

        # --- Row 1: Demographics ---
        st.markdown("**Demographics**")
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            gender = st.selectbox(
                "Gender",
                options=CATEGORICAL_OPTIONS["gender"],
                help="Customer's gender."
            )
        with col2:
            senior_raw = st.selectbox(
                "Senior Citizen",
                options=["No", "Yes"],
                help="Whether the customer is a senior citizen (65+)."
            )
            senior_citizen = 1 if senior_raw == "Yes" else 0

        with col3:
            partner = st.selectbox(
                "Partner",
                options=CATEGORICAL_OPTIONS["Partner"],
                help="Whether the customer has a partner."
            )
        with col4:
            dependents = st.selectbox(
                "Dependents",
                options=CATEGORICAL_OPTIONS["Dependents"],
                help="Whether the customer has dependents."
            )

        st.markdown("---")

        # --- Row 2: Account details ---
        st.markdown("**Account Details**")
        col5, col6, col7 = st.columns(3)

        with col5:
            tenure = st.number_input(
                "Tenure (months)",
                min_value=int(NUMERIC_RANGES["tenure"][0]),
                max_value=int(NUMERIC_RANGES["tenure"][1]),
                value=int(NUMERIC_RANGES["tenure"][2]),
                step=int(NUMERIC_RANGES["tenure"][3]),
                help="Number of months the customer has been with the company."
            )
        with col6:
            contract = st.selectbox(
                "Contract Type",
                options=CATEGORICAL_OPTIONS["Contract"],
                help="The term of the customer's contract."
            )
        with col7:
            paperless_billing = st.selectbox(
                "Paperless Billing",
                options=CATEGORICAL_OPTIONS["PaperlessBilling"],
                help="Whether the customer uses paperless billing."
            )

        st.markdown("---")

        # --- Row 3: Charges ---
        st.markdown("**Charges**")
        col8, col9, col10 = st.columns(3)

        with col8:
            monthly_charges = st.number_input(
                "Monthly Charges ($)",
                min_value=float(NUMERIC_RANGES["MonthlyCharges"][0]),
                max_value=float(NUMERIC_RANGES["MonthlyCharges"][1]),
                value=float(NUMERIC_RANGES["MonthlyCharges"][2]),
                step=float(NUMERIC_RANGES["MonthlyCharges"][3]),
                format="%.2f",
                help="The amount charged to the customer each month."
            )
        with col9:
            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=float(NUMERIC_RANGES["TotalCharges"][0]),
                max_value=float(NUMERIC_RANGES["TotalCharges"][1]),
                value=float(NUMERIC_RANGES["TotalCharges"][2]),
                step=float(NUMERIC_RANGES["TotalCharges"][3]),
                format="%.2f",
                help="The total amount charged to the customer to date."
            )
        with col10:
            payment_method = st.selectbox(
                "Payment Method",
                options=CATEGORICAL_OPTIONS["PaymentMethod"],
                help="The customer's payment method."
            )

        st.markdown("---")

        # --- Row 4: Phone services ---
        st.markdown("**Phone Services**")
        col11, col12 = st.columns(2)

        with col11:
            phone_service = st.selectbox(
                "Phone Service",
                options=CATEGORICAL_OPTIONS["PhoneService"],
                help="Whether the customer has a phone service."
            )
        with col12:
            multiple_lines = st.selectbox(
                "Multiple Lines",
                options=CATEGORICAL_OPTIONS["MultipleLines"],
                help="Whether the customer has multiple phone lines."
            )

        st.markdown("---")

        # --- Row 5: Internet services ---
        st.markdown("**Internet Services**")
        col13, col14, col15, col16 = st.columns(4)

        with col13:
            internet_service = st.selectbox(
                "Internet Service",
                options=CATEGORICAL_OPTIONS["InternetService"],
                help="The customer's internet service provider type."
            )
        with col14:
            online_security = st.selectbox(
                "Online Security",
                options=CATEGORICAL_OPTIONS["OnlineSecurity"],
                help="Whether the customer has an online security add-on."
            )
        with col15:
            online_backup = st.selectbox(
                "Online Backup",
                options=CATEGORICAL_OPTIONS["OnlineBackup"],
                help="Whether the customer has an online backup add-on."
            )
        with col16:
            device_protection = st.selectbox(
                "Device Protection",
                options=CATEGORICAL_OPTIONS["DeviceProtection"],
                help="Whether the customer has device protection."
            )

        col17, col18, col19 = st.columns(3)

        with col17:
            tech_support = st.selectbox(
                "Tech Support",
                options=CATEGORICAL_OPTIONS["TechSupport"],
                help="Whether the customer has a tech support add-on."
            )
        with col18:
            streaming_tv = st.selectbox(
                "Streaming TV",
                options=CATEGORICAL_OPTIONS["StreamingTV"],
                help="Whether the customer has a streaming TV service."
            )
        with col19:
            streaming_movies = st.selectbox(
                "Streaming Movies",
                options=CATEGORICAL_OPTIONS["StreamingMovies"],
                help="Whether the customer has a streaming movies service."
            )

        st.markdown("---")

        submitted = st.form_submit_button(
            "🔮 Predict Churn",
            use_container_width=True,
        )

    feature_values = {
        "gender":           gender,
        "SeniorCitizen":    senior_citizen,
        "Partner":          partner,
        "Dependents":       dependents,
        "tenure":           tenure,
        "PhoneService":     phone_service,
        "MultipleLines":    multiple_lines,
        "InternetService":  internet_service,
        "OnlineSecurity":   online_security,
        "OnlineBackup":     online_backup,
        "DeviceProtection": device_protection,
        "TechSupport":      tech_support,
        "StreamingTV":      streaming_tv,
        "StreamingMovies":  streaming_movies,
        "Contract":         contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod":    payment_method,
        "MonthlyCharges":   monthly_charges,
        "TotalCharges":     total_charges,
    }

    return feature_values, submitted


# ---------------------------------------------------------------------------
# Results display
# ---------------------------------------------------------------------------

def render_prediction_result(
    feature_values: dict,
    prediction: int,
    churn_probability: float,
) -> None:
    """Render the prediction result, risk band, and retention suggestions."""

    risk_category, risk_colour = get_risk_category(churn_probability)
    probability_pct = churn_probability * 100

    st.markdown("---")
    st.markdown("## 📊 Prediction Results")

    # --- Top-level result ---
    result_col, prob_col = st.columns([1, 1])

    with result_col:
        if prediction == 1:
            st.error("⚠️ **This customer is predicted to CHURN.**")
        else:
            st.success("✅ **This customer is predicted NOT to churn.**")

        st.markdown(
            f'<div style="color:{risk_colour}; font-size:1.3rem; '
            f'font-weight:700; margin-top:0.5rem;">'
            f'Risk Category: {risk_category}</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "Risk bands (Low / Medium / High) are communication categories "
            "based on the probability output. They are not independently "
            "validated business thresholds."
        )

    with prob_col:
        st.metric(
            label="Churn Probability",
            value=f"{probability_pct:.1f}%",
        )
        st.progress(
            min(churn_probability, 1.0),
            text=f"{probability_pct:.1f}% probability of churn",
        )

    st.markdown("---")

    # --- Input summary ---
    st.markdown("### 📋 Submitted Customer Profile")

    display_df = pd.DataFrame.from_dict(
        {k: [v] for k, v in feature_values.items()},
        orient="columns",
    )
    # Convert SeniorCitizen back to readable label for display only
    display_df["SeniorCitizen"] = display_df["SeniorCitizen"].map(
        {0: "No", 1: "Yes"}
    )
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    st.markdown("---")

    # --- Retention recommendations ---
    st.markdown("### 💡 Retention Suggestions")
    st.caption(
        "These suggestions surface relevant service options based on the "
        "customer's current profile. They are not claimed to be proven "
        "causal interventions."
    )

    recommendations = get_retention_recommendations(feature_values)
    for rec in recommendations:
        st.markdown(f"- {rec}")


# ---------------------------------------------------------------------------
# SHAP explanation display
# ---------------------------------------------------------------------------

def render_shap_explanation(
    pipeline: Any,
    feature_values: dict,
) -> None:
    """
    Compute and display the SHAP-based 'Why This Prediction?' section.

    Uses TreeExplainer on the XGBClassifier step of the pipeline.
    The preprocessor step is applied manually so that SHAP receives the
    same 45-feature transformed array that the classifier was trained on.

    Displays:
    - A horizontal bar chart of the top 10 features by |SHAP value|,
      coloured red (increases churn risk) or green (decreases churn risk).
    - A plain-English summary of the strongest drivers.
    - A disclaimer that SHAP shows model associations, not causal effects.

    Falls back to a friendly message if SHAP computation fails for any reason.
    """
    st.markdown("---")
    st.markdown("## 🔍 Why This Prediction?")
    st.caption(
        "SHAP (SHapley Additive exPlanations) values show how each feature "
        "pushed the model's prediction higher or lower for this specific "
        "customer. They reflect associations learned by the model and do "
        "**not** imply causal relationships."
    )

    with st.spinner("Computing SHAP explanation..."):
        shap_values, feature_names = compute_shap_values(pipeline, feature_values)

    if shap_values is None:
        st.warning(
            "SHAP explanation could not be computed for this prediction. "
            "The prediction result above is unaffected."
        )
        return

    top_df = get_top_shap_features(shap_values, feature_names, top_n=10)

    # --- Bar chart ---
    st.markdown("### Top 10 Factors Influencing This Prediction")

    # Build a clean display label: strip the sklearn prefix (num__ / cat__)
    # and replace underscores so labels read naturally in the chart.
    def _clean_label(raw: str) -> str:
        label = raw
        for prefix in ("num__", "cat__"):
            if label.startswith(prefix):
                label = label[len(prefix):]
                break
        return label

    top_df["label"] = top_df["feature"].apply(_clean_label)

    # Sort ascending so the longest bar is at the top of the horizontal chart
    chart_df = top_df.sort_values("shap_value", ascending=True).copy()

    # Assign colours: red = increases risk, green = decreases risk
    colours = [
        "#e74c3c" if v > 0 else "#2ecc71"
        for v in chart_df["shap_value"]
    ]

    # Primary: matplotlib — explicit dependency in requirements.txt so this
    # path is reliable on Streamlit Community Cloud.
    try:
        import matplotlib
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(
            chart_df["label"],
            chart_df["shap_value"],
            color=colours,
        )
        ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xlabel("SHAP value (impact on churn probability)", fontsize=10)
        ax.set_title(
            "Feature contributions for this customer\n"
            "(red = increases churn risk, green = decreases churn risk)",
            fontsize=10,
        )
        ax.tick_params(axis="y", labelsize=9)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    except Exception:
        # Fallback: Streamlit's built-in bar_chart requires no extra
        # dependencies and is guaranteed to render on Community Cloud.
        # Positive SHAP values are shown in one series (red-ish default)
        # and negative in another so the sign difference is still visible.
        import pandas as _pd

        pos_df = chart_df[["label", "shap_value"]].copy()
        pos_df = pos_df.set_index("label")

        # Split into two series so Streamlit can colour them differently
        pos_series = pos_df["shap_value"].where(pos_df["shap_value"] > 0, 0)
        neg_series = pos_df["shap_value"].where(pos_df["shap_value"] < 0, 0)

        fallback_df = _pd.DataFrame({
            "Increases churn risk (+)": pos_series,
            "Decreases churn risk (-)": neg_series,
        })

        st.bar_chart(
            fallback_df,
            horizontal=True,
            color=["#e74c3c", "#2ecc71"],
        )

    # --- Plain-English summary ---
    st.markdown("### Strongest Factors")

    top_increase = top_df[top_df["shap_value"] > 0].head(3)
    top_decrease = top_df[top_df["shap_value"] < 0].head(3)

    if not top_increase.empty:
        st.markdown("**Factors that most increased churn risk for this customer:**")
        for _, row in top_increase.iterrows():
            st.markdown(
                f"- **{_clean_label(row['feature'])}** "
                f"(SHAP: +{row['shap_value']:.4f})"
            )

    if not top_decrease.empty:
        st.markdown("**Factors that most decreased churn risk for this customer:**")
        for _, row in top_decrease.iterrows():
            st.markdown(
                f"- **{_clean_label(row['feature'])}** "
                f"(SHAP: {row['shap_value']:.4f})"
            )

    st.caption(
        "SHAP values are specific to this individual customer's submitted "
        "profile and the trained XGBoost model. They show which features "
        "moved the model's output up or down relative to its baseline "
        "prediction — they do not establish causal relationships between "
        "features and customer behaviour."
    )


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------

def main() -> None:
    # --- Header ---
    st.markdown(
        '<p class="main-title">📊 Customer Churn Prediction</p>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="sub-title">'
        "Enter a customer's service profile below to predict their likelihood "
        "of cancelling their subscription. The prediction is made by a tuned "
        "XGBoost model trained on the IBM Telco Customer Churn dataset."
        "</p>",
        unsafe_allow_html=True,
    )

    # --- Sidebar ---
    render_sidebar()

    # --- Load model ---
    try:
        pipeline = get_pipeline()
    except FileNotFoundError as exc:
        st.error(
            f"**Model file not found.**\n\n{exc}\n\n"
            "Make sure `customer_churn_pipeline.joblib` is present in the "
            "`models/` directory and re-launch the app."
        )
        st.stop()
    except RuntimeError as exc:
        st.error(
            f"**Failed to load the model.**\n\n{exc}"
        )
        st.stop()

    # --- Input form ---
    feature_values, submitted = render_input_form()

    # --- Run prediction on submit ---
    if submitted:
        with st.spinner("Running prediction..."):
            try:
                prediction, churn_probability = predict_churn(
                    pipeline, feature_values
                )
            except Exception as exc:
                st.error(
                    f"**An error occurred during prediction.**\n\n{exc}"
                )
                st.stop()

        render_prediction_result(feature_values, prediction, churn_probability)
        render_shap_explanation(pipeline, feature_values)

    else:
        st.info(
            "Fill in the customer's details above and click **Predict Churn** "
            "to see the result."
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()
