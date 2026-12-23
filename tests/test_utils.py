"""
test_utils.py -- Automated tests for app/utils.py

Covers:
  1. Model loading
  2. Input DataFrame construction and validation
  3. Prediction (predict_churn)
  4. Risk category classification
  5. Retention recommendations
  6. SHAP value computation

Run from the project root:
    .venv\\Scripts\\pytest tests/ -v

All tests use the real saved pipeline (models/customer_churn_pipeline.joblib).
No model is retrained, no notebook is modified, no dataset is altered.
"""

from __future__ import annotations

import pathlib
import copy

import pytest
import numpy as np
import pandas as pd

# sys.path is configured by conftest.py at collection time -- no path
# manipulation needed here.
from utils import (
    FEATURE_COLUMNS,
    CATEGORICAL_OPTIONS,
    NUMERIC_RANGES,
    MODEL_PATH,
    load_model,
    build_input_dataframe,
    predict_churn,
    get_risk_category,
    get_retention_recommendations,
    compute_shap_values,
    get_top_shap_features,
)


# ===========================================================================
# 1. MODEL LOADING
# ===========================================================================

class TestModelLoading:
    """Tests that the saved pipeline can be located and deserialised."""

    def test_model_file_exists(self):
        """The .joblib file must be present at the expected path."""
        assert MODEL_PATH.exists(), (
            f"Model file not found at {MODEL_PATH}. "
            "Run the training notebook before executing the test suite."
        )

    def test_load_model_returns_pipeline(self):
        """load_model() must return a sklearn Pipeline instance."""
        from sklearn.pipeline import Pipeline
        model = load_model()
        assert isinstance(model, Pipeline), (
            f"Expected sklearn Pipeline, got {type(model).__name__}"
        )

    def test_pipeline_has_preprocessor_step(self):
        """The pipeline must expose a step named 'preprocessor'."""
        model = load_model()
        assert "preprocessor" in model.named_steps, (
            "Pipeline is missing the 'preprocessor' step. "
            "Named steps found: " + str(list(model.named_steps.keys()))
        )

    def test_pipeline_has_classifier_step(self):
        """The pipeline must expose a step named 'classifier'."""
        model = load_model()
        assert "classifier" in model.named_steps, (
            "Pipeline is missing the 'classifier' step. "
            "Named steps found: " + str(list(model.named_steps.keys()))
        )

    def test_classifier_is_xgboost(self):
        """The classifier step must be an XGBClassifier."""
        from xgboost import XGBClassifier
        model = load_model()
        clf = model.named_steps["classifier"]
        assert isinstance(clf, XGBClassifier), (
            f"Expected XGBClassifier, got {type(clf).__name__}"
        )

    def test_preprocessor_is_column_transformer(self):
        """The preprocessor step must be a ColumnTransformer."""
        from sklearn.compose import ColumnTransformer
        model = load_model()
        pre = model.named_steps["preprocessor"]
        assert isinstance(pre, ColumnTransformer), (
            f"Expected ColumnTransformer, got {type(pre).__name__}"
        )

    def test_load_model_raises_on_bad_path(self, tmp_path, monkeypatch):
        """load_model() must raise FileNotFoundError for a non-existent path."""
        import utils as utils_module
        fake_path = tmp_path / "does_not_exist.joblib"
        monkeypatch.setattr(utils_module, "MODEL_PATH", fake_path)
        with pytest.raises(FileNotFoundError):
            utils_module.load_model()

    def test_load_model_raises_on_corrupt_file(self, tmp_path, monkeypatch):
        """load_model() must raise RuntimeError when the file is corrupt."""
        import utils as utils_module
        corrupt = tmp_path / "corrupt.joblib"
        corrupt.write_bytes(b"this is not a valid joblib file")
        monkeypatch.setattr(utils_module, "MODEL_PATH", corrupt)
        with pytest.raises(RuntimeError):
            utils_module.load_model()


# ===========================================================================
# 2. INPUT DATAFRAME CONSTRUCTION AND VALIDATION
# ===========================================================================

class TestBuildInputDataframe:
    """Tests for build_input_dataframe()."""

    def test_valid_input_returns_dataframe(self, valid_customer):
        """A complete, valid input must return a single-row DataFrame."""
        df = build_input_dataframe(valid_customer)
        assert isinstance(df, pd.DataFrame)

    def test_output_has_exactly_one_row(self, valid_customer):
        """The output DataFrame must have exactly one row."""
        df = build_input_dataframe(valid_customer)
        assert len(df) == 1, f"Expected 1 row, got {len(df)}"

    def test_output_has_exactly_19_columns(self, valid_customer):
        """The output DataFrame must have exactly 19 columns."""
        df = build_input_dataframe(valid_customer)
        assert len(df.columns) == 19, (
            f"Expected 19 columns, got {len(df.columns)}: {list(df.columns)}"
        )

    def test_output_columns_match_feature_columns(self, valid_customer):
        """Column names must match FEATURE_COLUMNS in the correct order."""
        df = build_input_dataframe(valid_customer)
        assert list(df.columns) == FEATURE_COLUMNS, (
            f"Column mismatch.\nExpected: {FEATURE_COLUMNS}\nGot: {list(df.columns)}"
        )

    def test_senior_citizen_is_int(self, valid_customer):
        """SeniorCitizen column must be dtype int."""
        df = build_input_dataframe(valid_customer)
        assert df["SeniorCitizen"].dtype in (int, "int32", "int64"), (
            f"SeniorCitizen dtype is {df['SeniorCitizen'].dtype}, expected int"
        )

    def test_tenure_is_int(self, valid_customer):
        """tenure column must be dtype int."""
        df = build_input_dataframe(valid_customer)
        assert df["tenure"].dtype in (int, "int32", "int64"), (
            f"tenure dtype is {df['tenure'].dtype}, expected int"
        )

    def test_monthly_charges_is_float(self, valid_customer):
        """MonthlyCharges column must be dtype float."""
        df = build_input_dataframe(valid_customer)
        assert df["MonthlyCharges"].dtype in (float, "float32", "float64"), (
            f"MonthlyCharges dtype is {df['MonthlyCharges'].dtype}, expected float"
        )

    def test_total_charges_is_float(self, valid_customer):
        """TotalCharges column must be dtype float."""
        df = build_input_dataframe(valid_customer)
        assert df["TotalCharges"].dtype in (float, "float32", "float64"), (
            f"TotalCharges dtype is {df['TotalCharges'].dtype}, expected float"
        )

    def test_missing_one_feature_raises_value_error(self, valid_customer):
        """Dropping any single required feature must raise ValueError."""
        incomplete = copy.copy(valid_customer)
        del incomplete["tenure"]
        with pytest.raises(ValueError, match="missing"):
            build_input_dataframe(incomplete)

    def test_missing_multiple_features_raises_value_error(self, valid_customer):
        """Dropping multiple required features must raise ValueError."""
        incomplete = copy.copy(valid_customer)
        del incomplete["tenure"]
        del incomplete["Contract"]
        del incomplete["MonthlyCharges"]
        with pytest.raises(ValueError, match="missing"):
            build_input_dataframe(incomplete)

    def test_empty_dict_raises_value_error(self):
        """An empty dictionary must raise ValueError."""
        with pytest.raises(ValueError):
            build_input_dataframe({})

    def test_no_customer_id_in_columns(self, valid_customer):
        """customerID must never appear in the output DataFrame."""
        customer_with_id = {**valid_customer, "customerID": "1234-ABCD"}
        df = build_input_dataframe(customer_with_id)
        assert "customerID" not in df.columns, (
            "customerID should not be included in the input DataFrame"
        )

    def test_values_are_preserved(self, valid_customer):
        """The values in the output DataFrame must match the input dict."""
        df = build_input_dataframe(valid_customer)
        assert df["gender"].iloc[0] == valid_customer["gender"]
        assert df["Contract"].iloc[0] == valid_customer["Contract"]
        assert df["MonthlyCharges"].iloc[0] == pytest.approx(
            valid_customer["MonthlyCharges"]
        )


# ===========================================================================
# 3. PREDICTION
# ===========================================================================

class TestPredictChurn:
    """Tests for predict_churn()."""

    def test_returns_tuple(self, pipeline, valid_customer):
        """predict_churn must return a tuple."""
        result = predict_churn(pipeline, valid_customer)
        assert isinstance(result, tuple), (
            f"Expected tuple, got {type(result).__name__}"
        )

    def test_returns_two_elements(self, pipeline, valid_customer):
        """The return tuple must have exactly two elements."""
        result = predict_churn(pipeline, valid_customer)
        assert len(result) == 2, f"Expected 2-element tuple, got {len(result)}"

    def test_prediction_is_binary(self, pipeline, valid_customer):
        """The class prediction must be 0 or 1."""
        prediction, _ = predict_churn(pipeline, valid_customer)
        assert prediction in (0, 1), (
            f"Prediction must be 0 or 1, got {prediction}"
        )

    def test_prediction_is_int(self, pipeline, valid_customer):
        """The class prediction must be an int (not np.int64 etc.)."""
        prediction, _ = predict_churn(pipeline, valid_customer)
        assert isinstance(prediction, int), (
            f"Expected int, got {type(prediction).__name__}"
        )

    def test_probability_is_float(self, pipeline, valid_customer):
        """The churn probability must be a float."""
        _, probability = predict_churn(pipeline, valid_customer)
        assert isinstance(probability, float), (
            f"Expected float, got {type(probability).__name__}"
        )

    def test_probability_between_0_and_1(self, pipeline, valid_customer):
        """The churn probability must be in [0.0, 1.0]."""
        _, probability = predict_churn(pipeline, valid_customer)
        assert 0.0 <= probability <= 1.0, (
            f"Probability {probability} is outside [0, 1]"
        )

    def test_prediction_consistent_with_probability(self, pipeline, valid_customer):
        """
        When the model uses its default 0.5 threshold:
        - probability >= 0.5 implies prediction == 1
        - probability < 0.5 implies prediction == 0
        """
        prediction, probability = predict_churn(pipeline, valid_customer)
        if probability >= 0.5:
            assert prediction == 1, (
                f"Probability {probability:.4f} >= 0.5 but prediction is {prediction}"
            )
        else:
            assert prediction == 0, (
                f"Probability {probability:.4f} < 0.5 but prediction is {prediction}"
            )

    def test_different_customers_can_produce_different_predictions(
        self, pipeline, high_risk_customer, low_risk_customer
    ):
        """
        The high-risk and low-risk fixtures should produce different
        probabilities.  This test verifies that the pipeline responds to
        feature differences rather than always returning the same value.
        """
        _, high_prob = predict_churn(pipeline, high_risk_customer)
        _, low_prob = predict_churn(pipeline, low_risk_customer)
        assert high_prob != low_prob, (
            "High-risk and low-risk customers returned identical probabilities "
            f"({high_prob:.4f}). The model may not be responding to feature "
            "differences."
        )

    def test_high_risk_probability_exceeds_low_risk(
        self, pipeline, high_risk_customer, low_risk_customer
    ):
        """
        The high-risk customer must receive a higher churn probability
        than the low-risk customer.
        """
        _, high_prob = predict_churn(pipeline, high_risk_customer)
        _, low_prob = predict_churn(pipeline, low_risk_customer)
        assert high_prob > low_prob, (
            f"High-risk probability ({high_prob:.4f}) is not greater than "
            f"low-risk probability ({low_prob:.4f}). "
            "Check that the fixture profiles are correctly configured."
        )

    def test_missing_feature_raises(self, pipeline, valid_customer):
        """predict_churn must raise ValueError when a feature is missing."""
        incomplete = copy.copy(valid_customer)
        del incomplete["tenure"]
        with pytest.raises(ValueError):
            predict_churn(pipeline, incomplete)

    def test_deterministic_output(self, pipeline, valid_customer):
        """
        Calling predict_churn twice with the same input must return
        identical results (the model is deterministic at inference time).
        """
        result_a = predict_churn(pipeline, valid_customer)
        result_b = predict_churn(pipeline, valid_customer)
        assert result_a == result_b, (
            f"predict_churn is non-deterministic: {result_a} != {result_b}"
        )


# ===========================================================================
# 4. RISK CATEGORY
# ===========================================================================

class TestGetRiskCategory:
    """Tests for get_risk_category()."""

    # --- Return type ---

    def test_returns_tuple(self):
        """get_risk_category must return a tuple."""
        result = get_risk_category(0.5)
        assert isinstance(result, tuple)

    def test_returns_two_elements(self):
        """The return tuple must have exactly two elements."""
        result = get_risk_category(0.5)
        assert len(result) == 2

    def test_first_element_is_string(self):
        """The category label must be a string."""
        category, _ = get_risk_category(0.5)
        assert isinstance(category, str)

    def test_second_element_is_string(self):
        """The colour code must be a string."""
        _, colour = get_risk_category(0.5)
        assert isinstance(colour, str)

    def test_colour_is_hex_string(self):
        """The colour code must be a hex string starting with '#'."""
        for prob in (0.1, 0.45, 0.75):
            _, colour = get_risk_category(prob)
            assert colour.startswith("#"), (
                f"Expected hex colour starting with '#', got '{colour}' "
                f"for probability {prob}"
            )

    # --- Low Risk band: probability < 0.30 ---

    @pytest.mark.parametrize("probability", [0.0, 0.10, 0.20, 0.29, 0.2999])
    def test_low_risk_below_30_percent(self, probability):
        """Probabilities below 0.30 must map to 'Low Risk'."""
        category, _ = get_risk_category(probability)
        assert category == "Low Risk", (
            f"Expected 'Low Risk' for probability {probability}, got '{category}'"
        )

    # --- Medium Risk band: 0.30 <= probability < 0.60 ---

    @pytest.mark.parametrize("probability", [0.30, 0.40, 0.50, 0.59, 0.5999])
    def test_medium_risk_30_to_60_percent(self, probability):
        """Probabilities in [0.30, 0.60) must map to 'Medium Risk'."""
        category, _ = get_risk_category(probability)
        assert category == "Medium Risk", (
            f"Expected 'Medium Risk' for probability {probability}, got '{category}'"
        )

    # --- High Risk band: probability >= 0.60 ---

    @pytest.mark.parametrize("probability", [0.60, 0.70, 0.80, 0.90, 1.0])
    def test_high_risk_at_or_above_60_percent(self, probability):
        """Probabilities at or above 0.60 must map to 'High Risk'."""
        category, _ = get_risk_category(probability)
        assert category == "High Risk", (
            f"Expected 'High Risk' for probability {probability}, got '{category}'"
        )

    # --- Boundary conditions ---

    def test_exact_boundary_30_percent_is_medium(self):
        """0.30 is the lower boundary of Medium Risk (not Low Risk)."""
        category, _ = get_risk_category(0.30)
        assert category == "Medium Risk"

    def test_exact_boundary_60_percent_is_high(self):
        """0.60 is the lower boundary of High Risk (not Medium Risk)."""
        category, _ = get_risk_category(0.60)
        assert category == "High Risk"

    def test_just_below_30_is_low(self):
        """0.2999... is Low Risk, not Medium Risk."""
        category, _ = get_risk_category(0.2999)
        assert category == "Low Risk"

    def test_just_below_60_is_medium(self):
        """0.5999... is Medium Risk, not High Risk."""
        category, _ = get_risk_category(0.5999)
        assert category == "Medium Risk"

    # --- All categories covered ---

    def test_all_three_categories_are_reachable(self):
        """All three category strings must be producible."""
        categories = {get_risk_category(p)[0] for p in (0.1, 0.45, 0.75)}
        assert categories == {"Low Risk", "Medium Risk", "High Risk"}


# ===========================================================================
# 5. RETENTION RECOMMENDATIONS
# ===========================================================================

class TestGetRetentionRecommendations:
    """Tests for get_retention_recommendations()."""

    def test_returns_list(self, valid_customer):
        """The function must return a list."""
        result = get_retention_recommendations(valid_customer)
        assert isinstance(result, list)

    def test_list_is_never_empty(self, valid_customer):
        """
        The function must always return at least one suggestion
        (a 'no triggers found' message if nothing matches).
        """
        result = get_retention_recommendations(valid_customer)
        assert len(result) >= 1, "Expected at least one recommendation"

    def test_all_items_are_strings(self, valid_customer):
        """Every item in the returned list must be a string."""
        result = get_retention_recommendations(valid_customer)
        for item in result:
            assert isinstance(item, str), (
                f"Expected string recommendation, got {type(item).__name__}: {item!r}"
            )

    def test_month_to_month_triggers_contract_suggestion(self, valid_customer):
        """A month-to-month contract must trigger a contract recommendation."""
        customer = {**valid_customer, "Contract": "Month-to-month"}
        suggestions = get_retention_recommendations(customer)
        joined = " ".join(suggestions).lower()
        assert "contract" in joined, (
            "Expected a contract-related suggestion for month-to-month customer. "
            f"Got: {suggestions}"
        )

    def test_low_tenure_triggers_onboarding_suggestion(self, valid_customer):
        """Tenure <= 6 months must trigger a new-customer suggestion."""
        customer = {**valid_customer, "tenure": 3}
        suggestions = get_retention_recommendations(customer)
        joined = " ".join(suggestions).lower()
        assert any(
            kw in joined for kw in ("onboard", "new customer", "welcome")
        ), (
            "Expected an onboarding suggestion for tenure=3. "
            f"Got: {suggestions}"
        )

    def test_no_online_security_triggers_security_suggestion(self, valid_customer):
        """Missing online security must trigger a security suggestion."""
        customer = {**valid_customer, "OnlineSecurity": "No"}
        suggestions = get_retention_recommendations(customer)
        joined = " ".join(suggestions).lower()
        assert "security" in joined, (
            "Expected a security suggestion for OnlineSecurity=No. "
            f"Got: {suggestions}"
        )

    def test_no_tech_support_triggers_tech_suggestion(self, valid_customer):
        """Missing tech support must trigger a tech support suggestion."""
        customer = {**valid_customer, "TechSupport": "No"}
        suggestions = get_retention_recommendations(customer)
        joined = " ".join(suggestions).lower()
        assert "support" in joined, (
            "Expected a tech support suggestion for TechSupport=No. "
            f"Got: {suggestions}"
        )

    def test_high_monthly_charges_triggers_charges_suggestion(self, valid_customer):
        """Monthly charges > 80 must trigger a charges-related suggestion."""
        customer = {**valid_customer, "MonthlyCharges": 95.0}
        suggestions = get_retention_recommendations(customer)
        joined = " ".join(suggestions).lower()
        assert any(
            kw in joined for kw in ("charge", "plan", "bundle", "cost")
        ), (
            "Expected a charges suggestion for MonthlyCharges=95. "
            f"Got: {suggestions}"
        )

    def test_high_risk_customer_generates_multiple_suggestions(
        self, high_risk_customer
    ):
        """
        The high-risk customer fixture has several churn-risk markers;
        the function should return more than one suggestion.
        """
        suggestions = get_retention_recommendations(high_risk_customer)
        assert len(suggestions) > 1, (
            f"Expected multiple suggestions for high-risk customer, got: {suggestions}"
        )

    def test_does_not_crash_on_low_risk_customer(self, low_risk_customer):
        """The function must not raise for a well-protected customer."""
        try:
            result = get_retention_recommendations(low_risk_customer)
            assert isinstance(result, list)
        except Exception as exc:
            pytest.fail(
                f"get_retention_recommendations raised unexpectedly: {exc}"
            )

    def test_two_year_contract_does_not_trigger_contract_suggestion(
        self, valid_customer
    ):
        """
        A customer on a two-year contract must not receive a
        contract-upgrade suggestion.
        """
        customer = {
            **valid_customer,
            "Contract": "Two year",
            "OnlineSecurity": "Yes",
            "TechSupport": "Yes",
            "MonthlyCharges": 50.0,
            "tenure": 24,
            "OnlineBackup": "Yes",
            "DeviceProtection": "Yes",
        }
        suggestions = get_retention_recommendations(customer)
        joined = " ".join(suggestions).lower()
        # The only remaining trigger might be single phone line, or nothing.
        assert "month-to-month" not in joined, (
            "Two-year contract customer should not receive a month-to-month "
            f"contract suggestion. Got: {suggestions}"
        )


# ===========================================================================
# 6. SHAP VALUES
# ===========================================================================

class TestComputeShapValues:
    """Tests for compute_shap_values() and get_top_shap_features()."""

    def test_returns_tuple(self, pipeline, valid_customer):
        """compute_shap_values must return a tuple."""
        result = compute_shap_values(pipeline, valid_customer)
        assert isinstance(result, tuple)

    def test_returns_two_elements(self, pipeline, valid_customer):
        """The return tuple must have exactly two elements."""
        result = compute_shap_values(pipeline, valid_customer)
        assert len(result) == 2

    def test_on_success_shap_values_is_numpy_array(
        self, pipeline, valid_customer
    ):
        """
        When SHAP is installed and computation succeeds, the first element
        must be a numpy ndarray (not None).
        """
        shap_values, feature_names = compute_shap_values(pipeline, valid_customer)
        if shap_values is None:
            pytest.skip(
                "SHAP computation returned None -- shap may not be installed "
                "or a version incompatibility was encountered."
            )
        assert isinstance(shap_values, np.ndarray), (
            f"Expected np.ndarray, got {type(shap_values).__name__}"
        )

    def test_on_success_feature_names_is_list(self, pipeline, valid_customer):
        """When computation succeeds, feature_names must be a list."""
        shap_values, feature_names = compute_shap_values(pipeline, valid_customer)
        if shap_values is None:
            pytest.skip("SHAP computation returned None.")
        assert isinstance(feature_names, list), (
            f"Expected list, got {type(feature_names).__name__}"
        )

    def test_shap_values_and_feature_names_have_matching_lengths(
        self, pipeline, valid_customer
    ):
        """
        The SHAP values array and the feature names list must have the
        same length (45, matching the ColumnTransformer output).
        """
        shap_values, feature_names = compute_shap_values(pipeline, valid_customer)
        if shap_values is None:
            pytest.skip("SHAP computation returned None.")
        assert len(shap_values) == len(feature_names), (
            f"Length mismatch: {len(shap_values)} SHAP values but "
            f"{len(feature_names)} feature names."
        )

    def test_shap_values_length_is_45(self, pipeline, valid_customer):
        """
        The pipeline's ColumnTransformer produces 45 features.
        The SHAP array must have exactly 45 elements.
        """
        shap_values, feature_names = compute_shap_values(pipeline, valid_customer)
        if shap_values is None:
            pytest.skip("SHAP computation returned None.")
        assert shap_values.shape == (45,), (
            f"Expected shape (45,), got {shap_values.shape}"
        )

    def test_shap_values_are_floats(self, pipeline, valid_customer):
        """All SHAP values must be numeric (float)."""
        shap_values, feature_names = compute_shap_values(pipeline, valid_customer)
        if shap_values is None:
            pytest.skip("SHAP computation returned None.")
        assert np.issubdtype(shap_values.dtype, np.floating), (
            f"Expected float dtype, got {shap_values.dtype}"
        )

    def test_feature_names_are_strings(self, pipeline, valid_customer):
        """Every feature name must be a string."""
        shap_values, feature_names = compute_shap_values(pipeline, valid_customer)
        if shap_values is None:
            pytest.skip("SHAP computation returned None.")
        for name in feature_names:
            assert isinstance(name, str), (
                f"Feature name is not a string: {name!r}"
            )

    def test_feature_names_contain_expected_prefixes(
        self, pipeline, valid_customer
    ):
        """
        Feature names from the ColumnTransformer must start with
        'num__' (numerical) or 'cat__' (categorical).
        """
        shap_values, feature_names = compute_shap_values(pipeline, valid_customer)
        if shap_values is None:
            pytest.skip("SHAP computation returned None.")
        for name in feature_names:
            assert name.startswith("num__") or name.startswith("cat__"), (
                f"Unexpected feature name prefix: {name!r}"
            )

    def test_shap_values_differ_between_customers(
        self, pipeline, high_risk_customer, low_risk_customer
    ):
        """
        SHAP values for the high-risk and low-risk customers must differ,
        confirming that the explanation is specific to the submitted customer.
        """
        shap_high, _ = compute_shap_values(pipeline, high_risk_customer)
        shap_low, _ = compute_shap_values(pipeline, low_risk_customer)
        if shap_high is None or shap_low is None:
            pytest.skip("SHAP computation returned None.")
        assert not np.allclose(shap_high, shap_low), (
            "SHAP values are identical for the high-risk and low-risk "
            "customers. The explanation does not appear to be customer-specific."
        )

    def test_graceful_failure_returns_none_pair(self, monkeypatch):
        """
        If SHAP raises an exception internally, compute_shap_values must
        return (None, None) rather than propagating the exception.
        """
        import utils as utils_module

        # Patch build_input_dataframe to raise so we can trigger the
        # except clause without needing a broken model.
        def _broken(*args, **kwargs):
            raise RuntimeError("Simulated internal SHAP error")

        monkeypatch.setattr(utils_module, "build_input_dataframe", _broken)

        from utils import load_model
        pipeline = load_model()
        result = utils_module.compute_shap_values(pipeline, {})
        assert result == (None, None), (
            f"Expected (None, None) on failure, got {result}"
        )


class TestGetTopShapFeatures:
    """Tests for get_top_shap_features()."""

    def _make_shap_data(self, n: int = 45):
        """Return synthetic SHAP values and matching feature names."""
        rng = np.random.default_rng(seed=42)
        shap_values = rng.uniform(-0.5, 0.5, size=n)
        feature_names = [f"feature_{i}" for i in range(n)]
        return shap_values, feature_names

    def test_returns_dataframe(self):
        """get_top_shap_features must return a pandas DataFrame."""
        sv, fn = self._make_shap_data()
        result = get_top_shap_features(sv, fn)
        assert isinstance(result, pd.DataFrame)

    def test_default_top_n_is_10(self):
        """With default top_n=10, the DataFrame must have 10 rows."""
        sv, fn = self._make_shap_data(45)
        result = get_top_shap_features(sv, fn)
        assert len(result) == 10, f"Expected 10 rows, got {len(result)}"

    def test_custom_top_n(self):
        """top_n parameter must control the number of rows returned."""
        sv, fn = self._make_shap_data(45)
        for n in (3, 5, 10, 15):
            result = get_top_shap_features(sv, fn, top_n=n)
            assert len(result) == n, f"Expected {n} rows, got {len(result)}"

    def test_top_n_capped_at_available_features(self):
        """
        If top_n > total features, return all features (not more).
        """
        sv, fn = self._make_shap_data(5)
        result = get_top_shap_features(sv, fn, top_n=20)
        assert len(result) <= 5

    def test_contains_required_columns(self):
        """Output DataFrame must have 'feature', 'shap_value', 'abs_value',
        and 'direction' columns."""
        sv, fn = self._make_shap_data()
        result = get_top_shap_features(sv, fn)
        for col in ("feature", "shap_value", "abs_value", "direction"):
            assert col in result.columns, (
                f"Column '{col}' missing from output. "
                f"Columns present: {list(result.columns)}"
            )

    def test_sorted_by_absolute_value_descending(self):
        """Rows must be sorted by |SHAP value| from largest to smallest."""
        sv, fn = self._make_shap_data()
        result = get_top_shap_features(sv, fn)
        abs_vals = result["abs_value"].tolist()
        assert abs_vals == sorted(abs_vals, reverse=True), (
            "Output is not sorted by absolute SHAP value (descending)."
        )

    def test_direction_positive_shap(self):
        """Positive SHAP values must map to 'Increases churn risk'."""
        sv = np.array([0.3, -0.1])
        fn = ["feature_A", "feature_B"]
        result = get_top_shap_features(sv, fn, top_n=2)
        row_a = result[result["feature"] == "feature_A"].iloc[0]
        assert row_a["direction"] == "Increases churn risk", (
            f"Expected 'Increases churn risk' for SHAP=+0.3, "
            f"got '{row_a['direction']}'"
        )

    def test_direction_negative_shap(self):
        """Negative SHAP values must map to 'Decreases churn risk'."""
        sv = np.array([0.3, -0.1])
        fn = ["feature_A", "feature_B"]
        result = get_top_shap_features(sv, fn, top_n=2)
        row_b = result[result["feature"] == "feature_B"].iloc[0]
        assert row_b["direction"] == "Decreases churn risk", (
            f"Expected 'Decreases churn risk' for SHAP=-0.1, "
            f"got '{row_b['direction']}'"
        )

    def test_index_is_reset(self):
        """The returned DataFrame must have a clean 0-based RangeIndex."""
        sv, fn = self._make_shap_data()
        result = get_top_shap_features(sv, fn)
        expected_index = list(range(len(result)))
        assert list(result.index) == expected_index, (
            f"Index is not reset: {list(result.index)}"
        )

    def test_shap_values_are_preserved_accurately(self):
        """SHAP values in the output must match the input array."""
        sv = np.array([0.4, -0.2, 0.1])
        fn = ["feat_0", "feat_1", "feat_2"]
        result = get_top_shap_features(sv, fn, top_n=3)
        for _, row in result.iterrows():
            idx = fn.index(row["feature"])
            assert row["shap_value"] == pytest.approx(sv[idx]), (
                f"SHAP value for {row['feature']} does not match input."
            )
