"""
utils.py -- Model loading and prediction utilities
for the Customer Churn Prediction Streamlit application.

This module loads the pre-trained sklearn Pipeline from disk and exposes
helper functions used by streamlit_app.py.

The pipeline contains:
  - ColumnTransformer  (StandardScaler + OneHotEncoder)
  - XGBClassifier      (tuned, 400 estimators)

No retraining, refitting, or manual preprocessing is performed here.
"""

from __future__ import annotations

import pathlib
from typing import Any

import joblib
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

# This file lives at  <project_root>/app/utils.py
# The model lives at  <project_root>/models/customer_churn_pipeline.joblib
_APP_DIR = pathlib.Path(__file__).resolve().parent
_PROJECT_ROOT = _APP_DIR.parent
MODEL_PATH = _PROJECT_ROOT / "models" / "customer_churn_pipeline.joblib"


# ---------------------------------------------------------------------------
# Feature definitions (must match the training pipeline exactly)
# ---------------------------------------------------------------------------

# Exact column order expected by the ColumnTransformer
FEATURE_COLUMNS: list[str] = [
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

# Valid categorical values sourced from the original IBM Telco dataset
CATEGORICAL_OPTIONS: dict[str, list[str]] = {
    "gender":           ["Female", "Male"],
    "Partner":          ["No", "Yes"],
    "Dependents":       ["No", "Yes"],
    "PhoneService":     ["No", "Yes"],
    "MultipleLines":    ["No", "No phone service", "Yes"],
    "InternetService":  ["DSL", "Fiber optic", "No"],
    "OnlineSecurity":   ["No", "No internet service", "Yes"],
    "OnlineBackup":     ["No", "No internet service", "Yes"],
    "DeviceProtection": ["No", "No internet service", "Yes"],
    "TechSupport":      ["No", "No internet service", "Yes"],
    "StreamingTV":      ["No", "No internet service", "Yes"],
    "StreamingMovies":  ["No", "No internet service", "Yes"],
    "Contract":         ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["No", "Yes"],
    "PaymentMethod": [
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ],
}

# Numeric feature ranges: (min, max, default, step)
NUMERIC_RANGES: dict[str, tuple[float, float, float, float]] = {
    "SeniorCitizen":  (0,     1,      0,     1),
    "tenure":         (0,     72,     1,     1),
    "MonthlyCharges": (18.0,  119.0,  65.0,  0.05),
    "TotalCharges":   (0.0,   8685.0, 65.0,  0.05),
}


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model() -> Any:
    """
    Load and return the fitted sklearn Pipeline from disk.

    Returns
    -------
    sklearn.pipeline.Pipeline
        The fitted preprocessing + XGBClassifier pipeline.

    Raises
    ------
    FileNotFoundError
        If the model file cannot be found at the expected path.
    RuntimeError
        If the file exists but cannot be deserialised.
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at: {MODEL_PATH}\n"
            "Make sure 'customer_churn_pipeline.joblib' exists inside the "
            "'models/' directory at the project root."
        )

    try:
        pipeline = joblib.load(MODEL_PATH)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load the model from {MODEL_PATH}.\n"
            f"Original error: {exc}"
        ) from exc

    return pipeline


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def build_input_dataframe(feature_values: dict[str, Any]) -> pd.DataFrame:
    """
    Convert a flat dictionary of user-supplied feature values into a
    single-row pandas DataFrame with the correct column names and dtypes
    expected by the pipeline.

    Parameters
    ----------
    feature_values : dict
        Keys must match FEATURE_COLUMNS exactly (19 features, no customerID).

    Returns
    -------
    pd.DataFrame
        One-row DataFrame ready to pass directly into pipeline.predict().
    """
    missing = [col for col in FEATURE_COLUMNS if col not in feature_values]
    if missing:
        raise ValueError(
            f"The following required features are missing: {missing}"
        )

    row = {col: [feature_values[col]] for col in FEATURE_COLUMNS}
    df = pd.DataFrame(row)

    # Enforce dtypes to match what the pipeline was trained on
    df["SeniorCitizen"]  = df["SeniorCitizen"].astype(int)
    df["tenure"]         = df["tenure"].astype(int)
    df["MonthlyCharges"] = df["MonthlyCharges"].astype(float)
    df["TotalCharges"]   = df["TotalCharges"].astype(float)

    return df


def predict_churn(
    pipeline: Any,
    feature_values: dict[str, Any],
) -> tuple[int, float]:
    """
    Run the pipeline on a single customer's features and return the
    class prediction and churn probability.

    Parameters
    ----------
    pipeline : sklearn.pipeline.Pipeline
        The loaded, fitted pipeline (from load_model()).
    feature_values : dict
        19 feature key-value pairs for a single customer.

    Returns
    -------
    prediction : int
        0 = Not churned, 1 = Churned (model default 0.5 threshold).
    churn_probability : float
        Probability of churn (positive class), in the range [0.0, 1.0].
    """
    input_df = build_input_dataframe(feature_values)
    prediction: int = int(pipeline.predict(input_df)[0])
    churn_probability: float = float(pipeline.predict_proba(input_df)[0][1])
    return prediction, churn_probability


# ---------------------------------------------------------------------------
# Risk interpretation
# ---------------------------------------------------------------------------

def get_risk_category(churn_probability: float) -> tuple[str, str]:
    """
    Map a churn probability to a human-readable risk category and colour.

    These bands are defined for communication purposes only and are not
    independently validated business thresholds.

    Bands
    -----
    Below 30%  -> Low Risk    (green)
    30% to 59% -> Medium Risk (amber)
    60% and above -> High Risk (red)

    Returns
    -------
    category : str
    colour : str
        Hex colour string.
    """
    if churn_probability < 0.30:
        return "Low Risk", "#2ecc71"
    elif churn_probability < 0.60:
        return "Medium Risk", "#f39c12"
    else:
        return "High Risk", "#e74c3c"


# ---------------------------------------------------------------------------
# Retention recommendations
# ---------------------------------------------------------------------------

def get_retention_recommendations(feature_values: dict[str, Any]) -> list[str]:
    """
    Generate plain-language retention suggestions based on the customer's
    submitted feature values.

    These suggestions surface relevant service options based on the customer's
    current profile. They are not claimed to be proven causal interventions.

    Returns
    -------
    list[str]
        A list of suggestion strings. Never empty -- returns a positive
        message when no triggers apply.
    """
    suggestions: list[str] = []

    contract         = feature_values.get("Contract", "")
    tenure           = feature_values.get("tenure", 99)
    online_security  = feature_values.get("OnlineSecurity", "")
    tech_support     = feature_values.get("TechSupport", "")
    monthly_charges  = feature_values.get("MonthlyCharges", 0.0)
    online_backup    = feature_values.get("OnlineBackup", "")
    device_protection = feature_values.get("DeviceProtection", "")
    internet_service = feature_values.get("InternetService", "")
    multiple_lines   = feature_values.get("MultipleLines", "")
    phone_service    = feature_values.get("PhoneService", "")

    if contract == "Month-to-month":
        suggestions.append(
            "**Contract type**: This customer is on a month-to-month contract. "
            "Consider offering a one-year or two-year contract with a loyalty "
            "discount to improve retention."
        )

    if isinstance(tenure, (int, float)) and tenure <= 6:
        suggestions.append(
            "**New customer**: Tenure is 6 months or less. "
            "An onboarding support programme or dedicated welcome call may "
            "help build early loyalty."
        )

    if online_security == "No":
        suggestions.append(
            "**Online Security**: This customer does not have an online "
            "security add-on. Highlighting available security packages may "
            "add perceived value."
        )

    if tech_support == "No":
        suggestions.append(
            "**Tech Support**: No technical support package is active. "
            "Offering a free trial of tech support could improve the "
            "service experience."
        )

    if isinstance(monthly_charges, (int, float)) and monthly_charges > 80.0:
        suggestions.append(
            "**Monthly charges**: Monthly charges are above $80. "
            "A plan review conversation or bundle offer may help address "
            "cost concerns."
        )

    if online_backup == "No" and internet_service != "No":
        suggestions.append(
            "**Online Backup**: No online backup service is active. "
            "Promoting this add-on may increase service stickiness."
        )

    if device_protection == "No" and internet_service != "No":
        suggestions.append(
            "**Device Protection**: Device protection is not enabled. "
            "This add-on could be bundled at a low incremental cost."
        )

    if internet_service == "Fiber optic" and contract == "Month-to-month":
        suggestions.append(
            "**Fiber optic + flexible contract**: Fiber optic customers on "
            "month-to-month contracts are a commonly at-risk segment. "
            "A targeted retention offer may be worthwhile."
        )

    if phone_service == "Yes" and multiple_lines == "No":
        suggestions.append(
            "**Multiple lines**: Customer has a single phone line. "
            "If they have household members, a multi-line bundle could "
            "add value."
        )

    if not suggestions:
        suggestions.append(
            "No specific retention triggers were identified based on this "
            "customer's current profile."
        )

    return suggestions


# ---------------------------------------------------------------------------
# SHAP explainability
# ---------------------------------------------------------------------------

def compute_shap_values(
    pipeline: Any,
    feature_values: dict[str, Any],
) -> tuple[np.ndarray, list[str]] | tuple[None, None]:
    """
    Compute SHAP values for a single customer using TreeExplainer on the
    XGBClassifier inside the fitted pipeline.

    Strategy
    --------
    1. Build the single-row raw DataFrame from feature_values.
    2. Apply the fitted ColumnTransformer (pipeline["preprocessor"]) to
       produce the transformed 45-feature array.
    3. Retrieve the exact feature names from the fitted transformer via
       get_feature_names_out().
    4. Create a TreeExplainer on pipeline["classifier"] (the XGBClassifier).
    5. Compute SHAP values for the transformed row.
    6. Return the SHAP values for the positive class (Churn = 1) together
       with the matching feature name list.

    Parameters
    ----------
    pipeline : sklearn.pipeline.Pipeline
        The loaded, fitted pipeline (from load_model()).
    feature_values : dict
        19 feature key-value pairs for a single customer
        (same dict passed to predict_churn).

    Returns
    -------
    shap_values_positive : np.ndarray of shape (45,)
        SHAP values for the positive class for this single customer.
        Positive values increase the predicted churn probability;
        negative values decrease it.
    feature_names : list[str]
        The 45 transformed feature names matching shap_values_positive,
        retrieved directly from the fitted ColumnTransformer so they are
        always consistent with the actual pipeline output.

    Returns (None, None) on any error so the caller can handle it gracefully.
    """
    try:
        import shap  # imported here so a missing shap install is a soft error

        # Step 1: build the raw 1-row input DataFrame
        input_df = build_input_dataframe(feature_values)

        # Step 2: extract preprocessor and classifier from the pipeline
        preprocessor = pipeline.named_steps["preprocessor"]
        classifier = pipeline.named_steps["classifier"]

        # Step 3: transform the raw input using the fitted preprocessor
        transformed = preprocessor.transform(input_df)

        # toarray() in case the preprocessor returns a sparse matrix
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()

        transformed = transformed.astype(float)  # XGBoost expects float

        # Step 4: get the exact feature names from the fitted transformer
        feature_names: list[str] = preprocessor.get_feature_names_out().tolist()

        # Step 5: build the explainer on the XGBClassifier
        explainer = shap.TreeExplainer(classifier)

        # Step 6: compute SHAP values for the transformed row
        shap_output = explainer.shap_values(transformed)

        # shap_output shape depends on the shap version and model type:
        #   - binary classifier with shap >= 0.40 may return shape (1, 45)
        #   - older versions may return a list [neg_class, pos_class]
        #   - or a 2-D array where row 0 = positive class SHAP values
        if isinstance(shap_output, list):
            # list of arrays: [class_0, class_1] -- take class 1 (churn)
            shap_array = np.array(shap_output[1])
        else:
            shap_array = np.array(shap_output)

        # Flatten to 1-D (45,) for a single sample
        if shap_array.ndim == 2:
            shap_array = shap_array[0]

        # Final shape check
        if shap_array.shape[0] != len(feature_names):
            raise ValueError(
                f"SHAP values length ({shap_array.shape[0]}) does not match "
                f"feature names length ({len(feature_names)}). "
                "This indicates a pipeline/SHAP version mismatch."
            )

        return shap_array, feature_names

    except Exception:
        # Return None so the caller can display a friendly fallback message
        # without crashing the prediction UI.
        return None, None


def get_top_shap_features(
    shap_values: np.ndarray,
    feature_names: list[str],
    top_n: int = 10,
) -> pd.DataFrame:
    """
    Build a tidy DataFrame of the top N features by absolute SHAP value,
    sorted from most impactful to least.

    Parameters
    ----------
    shap_values : np.ndarray, shape (n_features,)
        SHAP values for the positive class for a single customer.
    feature_names : list[str]
        Matching feature name list (same length as shap_values).
    top_n : int
        How many top features to return. Default 10.

    Returns
    -------
    pd.DataFrame with columns:
        feature     - raw ColumnTransformer name, e.g. "cat__Contract_Two year"
        shap_value  - signed SHAP value
        abs_value   - absolute SHAP value (used for sorting)
        direction   - "Increases churn risk" or "Decreases churn risk"
    """
    df = pd.DataFrame({
        "feature": feature_names,
        "shap_value": shap_values,
    })
    df["abs_value"] = df["shap_value"].abs()
    df = df.sort_values("abs_value", ascending=False).head(top_n).copy()
    df["direction"] = df["shap_value"].apply(
        lambda v: "Increases churn risk" if v > 0 else "Decreases churn risk"
    )
    return df.reset_index(drop=True)
