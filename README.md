# Loan-Risk-Assessment-System

# Intelligent Loan Risk Assessment System

A machine learning-based web application that estimates loan default risk using applicant financial details, credit history, and loan information. The system also calculates important financial indicators to help assess repayment capacity.

## Overview

The Intelligent Loan Risk Assessment System uses machine learning algorithms to analyze applicant information and estimate the likelihood of loan default.

It compares three machine learning models:
- Logistic Regression
- Random Forest
- XGBoost

The application is developed using Python and Streamlit, providing an interactive interface for entering applicant details and viewing assessment results.

## Objectives

- Estimate the probability of loan default.
- Analyze applicant financial and credit-related information.
- Compare the performance of different machine learning models.
- Calculate financial indicators such as EMI, DTI, and LTV.
- Provide an interactive application for loan risk assessment.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Web application development |
| Pandas | Data manipulation and preprocessing |
| Scikit-learn | Machine learning and model evaluation |
| XGBoost | Gradient boosting algorithm |
| Pickle | Saving and loading trained models |

## Machine Learning Models

The project evaluates three classification algorithms:

1. **Logistic Regression** – Estimates the probability of loan default.
2. **Random Forest** – Uses multiple decision trees to make predictions.
3. **XGBoost** – Uses gradient boosting to improve predictive performance.

## Dataset Information

The project uses a structured loan risk dataset containing applicant, financial, credit, and loan-related information.

| Dataset detail | Value |
|---|---:|
| Original records | 15,105 |
| Duplicate records removed | 105 |
| Processed records | 15,000 |
| Original columns | 24 |
| Processed columns | 41 |
| Training records | 12,000 |
| Testing records | 3,000 |

**Target variable:** `default`

- `0` – No Default
- `1` – Default

The processed dataset contains 39 model features after excluding the applicant identifier and target variable.

## Data Preprocessing

The following preprocessing steps are performed:

- Removal of duplicate records.
- Handling missing values.
- Encoding categorical variables.
- Feature engineering.
- Stratified train-test splitting.
- Validation of the processed dataset.

Five additional features are derived:

- Estimated New EMI
- Debt-to-Income Ratio (DTI)
- Loan-to-Value Ratio (LTV)
- Expense-to-Income Ratio
- Savings-to-Income Ratio

## Model Performance

The models are evaluated using accuracy, precision, recall, F1-score, ROC-AUC, and PR-AUC.

| Metric | Logistic Regression | Random Forest | XGBoost |
|---|---:|---:|---:|
| Accuracy | 74.40% | 81.13% | 76.47% |
| Precision | 34.98% | 42.41% | 37.09% |
| Recall | 73.83% | 57.02% | 72.13% |
| F1-Score | 47.47% | 48.64% | 48.99% |
| ROC-AUC | 82.13% | 81.56% | 82.09% |
| PR-AUC | 52.40% | 48.03% | 52.01% |

No single model performs best across every metric. Logistic Regression achieves the highest ROC-AUC and PR-AUC, while Random Forest achieves the highest accuracy and precision.

## Financial Indicators

**EMI (Equated Monthly Instalment):** The fixed monthly payment made towards loan repayment.

**DTI (Debt-to-Income Ratio):** Measures the proportion of monthly income used for debt repayments.

**LTV (Loan-to-Value Ratio):** Compares the loan amount with the collateral value.

These indicators help assess the applicant's financial and repayment capacity.

## Application Modules

The Streamlit application includes:

1. Home
2. Dashboard
3. Risk Assessment
4. Model Insights
5. Report & Methodology

## Project Structure

```text
loan-risk-assessment/
│
├── .streamlit/
├── assets/
├── data/
├── docs/
├── models/
├── pages/
│   ├── about.py
│   ├── dashboard.py
│   ├── home.py
│   ├── model_insights.py
│   └── risk_assessment.py
│
├── utils/
│   └── ui_helpers.py
│
├── app.py
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone <your-repository-url>
```

### 2. Navigate to the project directory

```bash
cd loan-risk-assessment
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

The application will open in your browser, usually at:

```text
http://localhost:8501
```

## How the System Works

1. The applicant enters financial, credit, and loan-related information.
2. The application prepares the input data in the required format.
3. The selected trained machine learning model processes the input.
4. The model estimates the probability of loan default.
5. The application displays the prediction, risk assessment, and financial indicators.

## Important Note

This project is developed for academic and educational purposes. Its predictions are model-based estimates and should not be treated as actual financial advice or final loan approval decisions.


**Department of Computer Science and Engineering**  
**Aditya University**
