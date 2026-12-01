# Customer Churn Prediction using Machine Learning

## 1. Project Overview
This project predicts whether a telecom customer is likely to leave the service (Churn) using machine learning.

## 2. Dataset
- Dataset: IBM Telco Customer Churn
- Total records: 7,043
- Target variable: Churn
- Churn: Yes (1), No (0)

## 3. Models Used
- Dummy Classifier (Baseline)
- Logistic Regression
- Random Forest
- Improved Random Forest

**Selected Model:** Logistic Regression

It was selected based on its recall and PR-AUC performance.

## 4. Project Files
- `MLE_Final.ipynb` – Complete project implementation
- `predict_batch.py` – Batch prediction script
- `artifacts/churn_model.joblib` – Saved trained model
- `artifacts/preprocessor.joblib` – Saved preprocessing object
- `sample_customers.csv` – Sample input data
- `churn_predictions.csv` – Prediction results
- `requirements.txt` – Required Python libraries
- `WA_Fn-UseC_-Telco-Customer-Churn.csv` – Dataset

## 5. How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run batch prediction:

```bash
python serving/predict_batch.py sample_customers.csv churn_predictions.csv
```

The output contains customer IDs, churn predictions, and churn probabilities.

## 6. Performance

The batch system processed 1,057 records in approximately 2.94 seconds, achieving around 359 records per second.

## 7. Repository Link

https://github.com/2025em1200110-dot/mini-production-ml-system
