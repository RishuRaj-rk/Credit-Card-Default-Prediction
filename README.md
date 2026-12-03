# Credit Card Default Prediction

An end-to-end machine learning project that predicts whether a credit card customer is likely to default on the next month's payment. The project includes exploratory data analysis (EDA), model comparison, hyperparameter tuning, evaluation, feature-importance analysis, and a Streamlit web application for individual and bulk predictions.

## Project Overview

The goal is to estimate the probability that a customer will default on their credit card payment in the next month using customer credit-limit information, age, repayment history, bill amounts, and previous payment amounts.

**Target column:** `default.payment.next.month`

- `0` — No default
- `1` — Default

The notebook works with the UCI Credit Card Default dataset (`UCI_Credit_Card.csv`), which contains 30,000 records and 25 columns in the version used for this project.

## Live Project

Live App: Go And Explore 

https://credit-card-default-customer-predictor.streamlit.app/

GitHub Repository:

https://github.com/RishuRaj-rk/Credit-Card-Default-Prediction.git

## Project Workflow

1. **Data loading and inspection** — load the dataset and inspect its shape, data types, and missing values.
2. **Data cleaning and exploration** — examine the data and explore relationships between customer attributes and the target.
3. **Feature selection** — the modelling workflow removes `SEX`, `EDUCATION`, and `MARRIAGE`; the deployed app uses the numerical feature set listed below.
4. **Train/test split** — split the data into training and held-out test sets.
5. **Model comparison** — evaluate Logistic Regression, K-Nearest Neighbors, Support Vector Machine (RBF), Random Forest, and Gradient Boosting using 5-fold stratified cross-validation.
6. **Hyperparameter tuning** — tune the Gradient Boosting pipeline using `RandomizedSearchCV` with ROC-AUC scoring.
7. **Model evaluation** — evaluate the selected model on the held-out test set using accuracy, precision, recall, F1-score, ROC-AUC, classification report, and confusion matrix.
8. **Feature importance** — use permutation importance with ROC-AUC scoring.
9. **Deployment** — use the saved model in the Streamlit application.

## Streamlit Application Features

- **Individual Prediction:** enter a customer's information through four guided sections.
- **Bulk Prediction:** upload a CSV file to generate predictions for multiple customers.
- **Default Probability:** view the predicted probability of default.
- **Prediction Label:** view whether the model predicts `Default` or `No Default`.
- **Download Results:** download prediction results as a CSV file.
- **Dashboard UI:** dark-themed interface with responsive styling and visual summaries for bulk predictions.

## Features Used by the Deployed App

The Streamlit app expects these 20 model input columns, in the same names and compatible data types as used during training:

| Group | Features |
|---|---|
| Customer information | `LIMIT_BAL`, `AGE` |
| Repayment status | `PAY_0`, `PAY_2`, `PAY_3`, `PAY_4`, `PAY_5`, `PAY_6` |
| Bill amounts | `BILL_AMT1`, `BILL_AMT2`, `BILL_AMT3`, `BILL_AMT4`, `BILL_AMT5`, `BILL_AMT6` |
| Previous payments | `PAY_AMT1`, `PAY_AMT2`, `PAY_AMT3`, `PAY_AMT4`, `PAY_AMT5`, `PAY_AMT6` |


## Repository Structure

```text
Credit-Card-Default-Prediction/
│
├── app.py                              # Streamlit application
├── credit_default_model.pkl            # Trained model artifact
├── requirements.txt                    # Python dependencies
├── README.md                            # Project documentation
├── RishuRaj_Credit_card_default_project _2.ipynb  # ML workflow notebook
└── UCI_Credit_Card.csv                  # Dataset (if you choose to include it)
```

The dataset is not required to run the deployed app if the trained model artifact is already available. It is required to rerun the notebook from the beginning.

## Model Artifact

The application loads `credit_default_model.pkl` from the project root using Joblib.

The preferred artifact format is a dictionary containing both the fitted pipeline and its feature names:

```python
import joblib

joblib.dump(
    {
        "model": best_gb_model,
        "feature_names": X_train.columns.tolist()
    },
    "credit_default_model.pkl"
)
```

Save the artifact only after training the model with the exact 20 app features. The app also supports loading a raw fitted pipeline, provided it exposes `feature_names_in_`.

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/Credit-Card-Default-Prediction.git
cd Credit-Card-Default-Prediction
```

### 2. Create and activate a virtual environment (recommended)

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Start the Streamlit app

```powershell
python -m streamlit run app.py
```

Streamlit will display a local URL, usually `http://localhost:8501`.

## Deploy on Streamlit Community Cloud

1. Push `app.py`, `credit_default_model.pkl`, and `requirements.txt` to a GitHub repository.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/).
3. Sign in with GitHub and authorize repository access.
4. Select **Create app**.
5. Choose the repository, branch, and `app.py` as the main file.
6. Select **Deploy**.

Keep `credit_default_model.pkl` in the repository root unless you update the path in `app.py`. Do not commit private information, credentials, or real customer records. If the model file is too large for GitHub's normal file-size limit, use Git LFS or another supported model-storage approach and update the app's loading method accordingly.

## Important Notes

- The saved model and the app must use the same 20 feature names and feature order.
- Keep the scikit-learn version used to load the Joblib model compatible with the version used to train and save it. For reproducibility, pin the version you actually used after checking it in your training environment (`python -m pip show scikit-learn`).
- Predictions are estimates from a machine learning model and should not be treated as the sole basis for real credit decisions.

## Author

**Rishu Raj**  
B.Tech — Computer Science and Engineering (AI & ML)  

