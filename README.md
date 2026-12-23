# Customer Churn Prediction

An end-to-end machine learning project that predicts customer churn for a telecommunications company, with an interactive Streamlit dashboard and SHAP-based explainability.

---
## 🚀 Live Demo

**Try the application here:** [Customer Churn Prediction – Live App](https://customer-churn-prediction-5tmitlrwyhcc5srehophpw.streamlit.app/)

Explore customer churn predictions, risk levels, retention suggestions, and SHAP-based explainability.
## Table of Contents

- [Project Overview](#project-overview)
- [Live Demo](#live-demo)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Model Performance](#model-performance)
- [Application Features](#application-features)
- [Screenshots](#screenshots)
- [Installation](#installation)
- [Usage](#usage)
- [Running Tests](#running-tests)
- [Technology Stack](#technology-stack)
- [Key Findings](#key-findings)
- [Future Work](#future-work)

---

## Project Overview

Customer churn — when a subscriber cancels their service — costs telecom companies significant revenue. This project builds a production-ready churn prediction system that:

- Predicts the probability that a given customer will churn
- Classifies customers into **Low**, **Medium**, or **High** risk bands
- Explains individual predictions using SHAP (SHapley Additive exPlanations)
- Recommends targeted retention actions based on each customer's profile

The final model is an **XGBoost classifier** wrapped in a scikit-learn `Pipeline` (ColumnTransformer preprocessing + XGBClassifier), trained on the IBM Telco Customer Churn dataset.

---

## Live Demo

> Run locally — see [Installation](#installation) and [Usage](#usage) below.

---

## Project Structure

```
customer-churn-prediction/
│
├── app/
│   ├── streamlit_app.py        # Streamlit dashboard (main entry point)
│   └── utils.py                # Model loading, prediction, SHAP, recommendations
│
├── data/
│   └── raw/
│       └── customer_churn.csv  # IBM Telco dataset (7,043 rows × 21 columns)
│
├── models/
│   └── customer_churn_pipeline.joblib  # Fitted sklearn Pipeline (saved model)
│
├── notebooks/
│   ├── 01_exploratory_analysis.ipynb   # EDA: distributions, correlations, churn breakdown
│   └── 02_model_training.ipynb         # Full training pipeline: preprocessing, CV, tuning
│
├── screenshots/                # App screenshots (see Screenshots section)
│
├── tests/
│   ├── __init__.py
│   ├── conftest.py             # pytest fixtures (pipeline, sample customers)
│   └── test_utils.py           # 89 test cases across 7 test classes
│
├── .gitignore
├── pytest.ini
├── README.md
└── requirements.txt
```

---

## Dataset

**IBM Telco Customer Churn** — a widely used benchmark dataset for binary churn classification.

| Property | Value |
|---|---|
| Rows | 7,043 |
| Columns | 21 |
| Target | `Churn` (Yes / No) |
| Class imbalance | ~26.5% churn, ~73.5% retained |
| Source | [IBM Sample Datasets](https://www.ibm.com/communities/analytics/watson-analytics-blog/guide-to-sample-datasets/) |

**Features used (19):**

| Type | Features |
|---|---|
| Numerical | `tenure`, `MonthlyCharges`, `TotalCharges`, `SeniorCitizen` |
| Categorical | `gender`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod` |

---

## Methodology

### 1. Exploratory Data Analysis (`notebooks/01_exploratory_analysis.ipynb`)
- Churn rate analysis by contract type, payment method, internet service, and tenure
- Correlation heatmap of numerical features
- Distribution plots for monthly charges and tenure vs. churn
- Missing value analysis (`TotalCharges` had 11 blank strings → converted to `NaN` → imputed)

### 2. Preprocessing
A single `ColumnTransformer` handles all feature engineering inside the pipeline:
- **Numerical** (`StandardScaler`): `SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges`
- **Categorical** (`OneHotEncoder(handle_unknown='ignore')`): 15 categorical columns → 41 binary features
- Total transformed features: **45**

### 3. Model Selection (`notebooks/02_model_training.ipynb`)
Three classifiers were evaluated with 5-fold stratified cross-validation after `GridSearchCV` hyperparameter tuning:

| Model | CV F1 | CV ROC-AUC | CV Avg Precision |
|---|---|---|---|
| Logistic Regression (tuned) | 0.6295 | 0.8455 | 0.6592 |
| Random Forest (tuned) | 0.6317 | 0.8441 | 0.6541 |
| **XGBoost (tuned)** | **0.6386** | **0.8497** | **0.6705** |

XGBoost was selected based on highest scores across all three metrics.

### 4. Final Model Hyperparameters
```python
XGBClassifier(
    n_estimators=400,
    max_depth=2,
    learning_rate=0.03,
    subsample=0.9,
    colsample_bytree=0.7,
    scale_pos_weight=2,   # handles class imbalance
    random_state=42
)
```

`scale_pos_weight=2` up-weights the minority churn class to compensate for the ~26.5% / 73.5% imbalance.

---

## Model Performance

| Metric | Score |
|---|---|
| Cross-validated F1 | 0.6386 |
| Cross-validated ROC-AUC | 0.8497 |
| Cross-validated Avg Precision | 0.6705 |

---

## Application Features

The Streamlit dashboard (`app/streamlit_app.py`) provides:

| Feature | Description |
|---|---|
| **Customer Profile Form** | Input all 19 customer attributes via dropdowns and sliders |
| **Churn Probability** | Displays the predicted churn probability as a percentage |
| **Risk Band** | Classifies the customer as Low (< 30%), Medium (30–59%), or High (≥ 60%) risk |
| **Retention Recommendations** | Rule-based suggestions tailored to the customer's specific risk factors |
| **SHAP Explanation** | Horizontal bar chart showing the top 10 features driving the individual prediction |
| **Model Info Sidebar** | Displays model type, training dataset size, and performance metrics |

---

## Screenshots

### Application Home
![Application Home](screenshots/app_home.png)

The main dashboard showing the customer profile input form on the left panel, with all 19 feature fields (dropdowns and sliders) ready for input.

### Risk Prediction
![Risk Prediction](screenshots/risk_prediction.png)

A completed prediction showing the churn probability score, the colour-coded risk band (Low / Medium / High), and the tailored retention recommendations generated for that customer profile.

### SHAP Feature Explanation
![SHAP Explanation](screenshots/shap_explanation.png)

The SHAP horizontal bar chart for an individual prediction, showing the top 10 features ranked by their contribution to the churn probability. Positive values push the prediction toward churn; negative values push it away.

### pytest Results
![pytest Results](screenshots/pytest_results.png)

The full pytest run output confirming 89 tests passed in 12.96s across the 7 test classes (model loading, input building, prediction, risk category, recommendations, SHAP values, and top-feature extraction).

---

## Installation

### Prerequisites
- Python 3.9 or higher
- `pip`

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/customer-churn-prediction.git
cd customer-churn-prediction

# 2. Create and activate a virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Usage

```bash
# From the project root (with .venv active)
streamlit run app/streamlit_app.py
```

The app opens at `http://localhost:8501` by default.

**To generate a prediction:**
1. Fill in all fields in the **Customer Profile** form on the left panel.
2. Click **Predict Churn**.
3. Review the churn probability, risk band, retention recommendations, and SHAP chart on the right.

---

## Running Tests

```bash
# Run the full test suite
.venv\Scripts\pytest tests/ -v        # Windows
source .venv/bin/activate && pytest   # macOS / Linux
```

The suite contains **89 test cases** across 7 classes:

| Test Class | Cases | What It Covers |
|---|---|---|
| `TestModelLoading` | 8 | Pipeline loads, correct type, named steps present |
| `TestBuildInputDataframe` | 13 | DataFrame shape, dtypes, column names, edge values |
| `TestPredictChurn` | 11 | Probability range [0,1], output shape, high/low-risk customers |
| `TestGetRiskCategory` | 20 | Boundary values for Low / Medium / High bands |
| `TestGetRetentionRecommendations` | 11 | Recommendations returned for all risk levels |
| `TestComputeShapValues` | 10 | SHAP output shape, type, graceful failure |
| `TestGetTopShapFeatures` | 10 | Top-N feature list, ordering, edge cases |

---

## Technology Stack

| Layer | Technology |
|---|---|
| Language | Python 3.9+ |
| ML Framework | scikit-learn 1.10.0 |
| Gradient Boosting | XGBoost 3.5.0 |
| Data Manipulation | pandas 3.1.2, NumPy 2.5.5 |
| Explainability | SHAP |
| Dashboard | Streamlit |
| Model Persistence | joblib |
| Testing | pytest, pytest-mock |
| Notebooks | Jupyter |

---

## Key Findings

From the EDA and model SHAP analysis:

- **Contract type** is the strongest churn predictor. Month-to-month customers churn at roughly 3× the rate of customers on two-year contracts.
- **Tenure** is inversely correlated with churn. Customers in their first 12 months are significantly more likely to leave.
- **Internet service type** matters. Fiber optic customers churn more than DSL customers, possibly due to higher monthly charges.
- **Lack of add-on services** (OnlineSecurity, TechSupport, OnlineBackup) is associated with higher churn, suggesting these services improve perceived value.
- **Payment method** (electronic check) is linked to higher churn compared to automatic payment methods.
- **High monthly charges** combined with no long-term contract is the most common high-risk customer profile.

---

## Future Work

- Deploy to Streamlit Community Cloud or a cloud platform (AWS, GCP, Azure)
- Add a batch prediction tab (upload CSV, download scored results)
- Integrate SHAP force plots and decision plots for richer explanations
- Automate model retraining with MLflow experiment tracking
- Add a feedback loop to capture correction labels for continuous learning
- Explore additional models (LightGBM, CatBoost) and ensemble methods

---

## License

This project is released under the [MIT License](LICENSE).

---

## Acknowledgements

- Dataset: IBM Watson Analytics Sample Datasets
- SHAP library: [Lundberg & Lee, 2017](https://arxiv.org/abs/1705.07874)
- Streamlit for the rapid dashboard framework
