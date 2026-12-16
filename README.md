# Loan Prediction App

A Streamlit app for exploring a loan dataset and predicting whether a loan application would be approved. Built as a faculty project.

## Stack

- Python
- Streamlit (multipage app via `st.navigation`)
- pandas and NumPy for the data handling
- Plotly Express for the charts on the dashboard
- scikit-learn and joblib to load the saved model, one-hot encoder and scaler

Install them with:

```bash
pip install streamlit pandas numpy plotly scikit-learn joblib xgboost
```

## Running it

```bash
streamlit run stremlit/app.py
```

The saved model is an `XGBClassifier`, so `xgboost` is required alongside scikit-learn and joblib.

Note the folder name: `stremlit`, not `streamlit`. The app can be started from anywhere, not only the repo root: every file it loads is resolved from the page's own location, not from the current working directory. `app.py` registers the two pages and runs them:

- `pages/1_Home.py` - Home Dashboard
- `pages/2_Model.py` - Prediction Model

## What the app does

**Home Dashboard (`pages/1_Home.py`)**

Upload a CSV of loan data, then:

- choose how many rows to preview and which columns to show
- draw a scatter plot of any two numeric columns
- draw a histogram of any numeric column

**Prediction Model (`pages/2_Model.py`)**

- A form with the application fields (gender, married, dependents, education, self employed, applicant income, co-applicant income, loan amount, loan amount term, credit history, property area) predicts a single application and shows the approval/rejection with the class probabilities.
- A batch form takes an uploaded CSV (with a `Loan_ID` column, which is dropped), runs the same preprocessing over the whole file, and shows predicted status and confidence per row.

## The model pipeline

The repository contains the inference side of the model, which shows what the model expects:

1. **Missing values** - categorical columns are filled with the most frequent value from the training set; `Loan_Amount_Term` with the training median, and `Credit_History` with 1.
2. **Outlier capping** - `ApplicantIncome`, `CoapplicantIncome` and `LoanAmount` are clipped to the 1.5x IQR bounds computed from the training set.
3. **Binary encoding** - `Gender`, `Married`, `Education` and `Self_Employed` are mapped to 0/1.
4. **One-hot encoding** - `Property_Area` goes through the saved `OneHotEncoder` (`Property_Area_Urban`, `_Semiurban`, `_Rural`).
5. **Feature engineering** - `Total_Income = ApplicantIncome + CoapplicantIncome`, `Loan_to_Income = LoanAmount / (Total_Income + 1)`, `RiskScore = LoanAmount / ((Total_Income + 1) * (Credit_History + 1))`.
6. **Feature selection** - the model is fed exactly four features: `Credit_History`, `RiskScore`, `CoapplicantIncome` and `Property_Area_Semiurban`.
7. **Scaling** - `RiskScore` and `CoapplicantIncome` are passed through the saved scaler.

## Files the app loads

The app reads these from the `stremlit/` folder with `joblib`:

- `stremlit/best_model.pkl`
- `stremlit/scaler.pkl`
- `stremlit/onehot_encoder.pkl`
- `stremlit/label_encoder.pkl`
- `stremlit/train_data.csv` (used for the imputation values and IQR bounds)
