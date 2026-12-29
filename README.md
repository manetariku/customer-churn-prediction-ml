# Customer Churn Prediction

Predicting which telecom customers are likely to leave, using **Random Forest** and **K-Nearest Neighbors (KNN)** on the IBM Telco Customer Churn dataset.

## Overview

Losing customers reduces revenue and raises acquisition costs. This project builds and compares two classification models that flag customers at risk of churning, so that retention teams can decide whom to follow up first.

## Dataset

- **Source:** [Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **File:** `WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **Size:** 7,043 customers, 21 columns
- **Target:** `Churn` (Yes = 1, No = 0)
- **Class balance:** 1,869 churned (26.54%), 5,174 stayed

## Key Findings from EDA

| Factor | Observation |
|---|---|
| Contract | Churn rate: month-to-month 42.71%, one year 11.27%, two year 2.83% |
| Internet service | Churn rate: fiber optic 41.89%, DSL 18.96%, none 7.40% |
| Tenure (median) | 10 months for churned, 38 months for retained |
| Monthly charges (median) | 79.65 for churned, 64.43 for retained |

These are associations, not proof of cause.

## Method

1. Convert `TotalCharges` to numeric (11 blank values)
2. Drop `customerID`
3. Split 80/20, stratified, `random_state=42`
4. Preprocess in a Scikit-learn pipeline:
   - Numerical: median imputation and standard scaling
   - Categorical: most-frequent imputation and one-hot encoding
5. Train and evaluate both models

| Model | Configuration |
|---|---|
| Random Forest | 200 trees, balanced class weights, `random_state=42` |
| KNN | 5 neighbors, uniform weights, Euclidean distance |

## Results

Test set: 1,409 customers.

| Metric | Random Forest | KNN |
|---|---|---|
| Accuracy | **78.28%** | 76.37% |
| Precision | **61.81%** | 55.27% |
| Recall | 47.59% | **57.49%** |
| F1-score | 53.78% | **56.36%** |

A baseline that always predicts "no churn" scores about 73.46% accuracy.

**Selected model: KNN.** The goal is to catch customers who may leave, and KNN found 37 more actual churners than Random Forest. The cost is 64 more false alarms.

## Getting Started

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib
```

1. Download the dataset from Kaggle.
2. Open `churn_prediction.ipynb` in Google Colab or Jupyter.
3. Upload the CSV and run all cells.

## Limitations

- Public dataset, which may not reflect customers in Ethiopia
- Only two models, evaluated on a single train/test split
- No extensive hyperparameter tuning
- Predictions are estimates, not guarantees

## Future Work

- Tune KNN and Random Forest with cross-validation
- Try Logistic Regression and Gradient Boosting
- Address class imbalance
- Build a web interface
- Validate on Ethiopian telecom data

## Author

**Maneakeberewu Tariku**, Department of Computer Science, Infolink University

Developed as an Artificial Intelligence mini group project. Course instructor: Ms. Mekiya Desalew.
