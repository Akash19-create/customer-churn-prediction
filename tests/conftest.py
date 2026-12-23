"""
conftest.py -- Shared pytest fixtures for the Customer Churn Prediction
test suite.

Fixtures defined here are available to every test file in the tests/
directory without explicit imports.

Design decisions
----------------
- The project root and app/ directory are added to sys.path once here
  so that every test file can do `from utils import ...` without
  repeating path manipulation.
- The pipeline fixture loads the real saved model from
  models/customer_churn_pipeline.joblib.  Tests that use it will fail
  with a clear FileNotFoundError if the model file is missing; they will
  NOT silently pass against a mock model.
- `valid_customer` is a fixture that returns a complete, valid 19-feature
  dictionary matching the exact column names and categorical values that
  the pipeline's ColumnTransformer was trained on.  Every test that needs
  a reasonable baseline customer starts from this fixture and may override
  individual fields.
"""

from __future__ import annotations

import sys
import pathlib

import pytest

# ---------------------------------------------------------------------------
# Path setup -- done once at collection time
# ---------------------------------------------------------------------------

_PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
_APP_DIR = _PROJECT_ROOT / "app"

for _p in (_PROJECT_ROOT, _APP_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def pipeline():
    """
    Load and return the real fitted sklearn Pipeline exactly once per
    test session.

    Scope: session -- the model is expensive to load; share it across
    all tests that need it.

    Raises FileNotFoundError (via utils.load_model) if the model file is
    absent, giving a clear failure message rather than a confusing error
    deep inside a test.
    """
    from utils import load_model
    return load_model()


@pytest.fixture
def valid_customer():
    """
    Return a complete, valid 19-feature dictionary for a typical customer.

    All categorical values are taken from CATEGORICAL_OPTIONS in utils.py
    and match the values present in the original IBM Telco dataset.
    Numeric values are within the ranges used during training.

    This customer profile is intentionally mid-range so that tests can
    verify prediction mechanics without depending on a specific outcome.
    """
    return {
        "gender":           "Female",
        "SeniorCitizen":    0,
        "Partner":          "Yes",
        "Dependents":       "No",
        "tenure":           12,
        "PhoneService":     "Yes",
        "MultipleLines":    "No",
        "InternetService":  "DSL",
        "OnlineSecurity":   "No",
        "OnlineBackup":     "Yes",
        "DeviceProtection": "No",
        "TechSupport":      "No",
        "StreamingTV":      "No",
        "StreamingMovies":  "No",
        "Contract":         "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod":    "Electronic check",
        "MonthlyCharges":   65.0,
        "TotalCharges":     780.0,
    }


@pytest.fixture
def high_risk_customer():
    """
    Return a customer profile that the model is likely to score as
    high churn risk.

    Characteristics that the notebook analysis identified as strong
    churn predictors:
    - Fiber optic internet
    - Month-to-month contract
    - Very short tenure (1 month)
    - No online security or tech support
    - Electronic check payment
    - High monthly charges

    Note: the test that uses this fixture does NOT assert a specific
    probability value.  It asserts only structural properties of the
    returned objects so the test remains valid even if the model is
    retrained with slightly different hyperparameters.
    """
    return {
        "gender":           "Female",
        "SeniorCitizen":    0,
        "Partner":          "No",
        "Dependents":       "No",
        "tenure":           1,
        "PhoneService":     "Yes",
        "MultipleLines":    "No",
        "InternetService":  "Fiber optic",
        "OnlineSecurity":   "No",
        "OnlineBackup":     "No",
        "DeviceProtection": "No",
        "TechSupport":      "No",
        "StreamingTV":      "No",
        "StreamingMovies":  "No",
        "Contract":         "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod":    "Electronic check",
        "MonthlyCharges":   95.0,
        "TotalCharges":     95.0,
    }


@pytest.fixture
def low_risk_customer():
    """
    Return a customer profile that the model is likely to score as
    low churn risk.

    Characteristics:
    - Long tenure (60 months)
    - Two-year contract
    - Multiple protective add-ons
    - Bank transfer payment
    - Low-to-moderate monthly charges
    """
    return {
        "gender":           "Male",
        "SeniorCitizen":    0,
        "Partner":          "Yes",
        "Dependents":       "Yes",
        "tenure":           60,
        "PhoneService":     "Yes",
        "MultipleLines":    "No",
        "InternetService":  "DSL",
        "OnlineSecurity":   "Yes",
        "OnlineBackup":     "Yes",
        "DeviceProtection": "Yes",
        "TechSupport":      "Yes",
        "StreamingTV":      "No",
        "StreamingMovies":  "No",
        "Contract":         "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod":    "Bank transfer (automatic)",
        "MonthlyCharges":   55.0,
        "TotalCharges":     3300.0,
    }
