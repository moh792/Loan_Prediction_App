import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
import joblib
from pathlib import Path

# Everything the app loads sits in the stremlit/ folder, next to app.py.
# Resolving from this file means it works from any working directory.
APP_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = APP_DIR / "best_model.pkl"
LE_PATH = APP_DIR / "label_encoder.pkl"
OHE_PATH = APP_DIR / "onehot_encoder.pkl"
SCALER_PATH = APP_DIR / "scaler.pkl"
TRAIN_PATH = APP_DIR / "train_data.csv"

MODEL_READY = True

@st.cache_resource
def load_model():
    if not MODEL_READY:
        model = None
        scaler = None
        ohe = None
        le = None
        return model, scaler, ohe, le

    with st.spinner("🔄 Loading model..."):
        try:
            model = joblib.load(MODEL_PATH)
            scaler = joblib.load(SCALER_PATH)
            ohe = joblib.load(OHE_PATH)
            le = joblib.load(LE_PATH)
            return model, scaler, ohe, le
        except FileNotFoundError as exc:
            st.error(f"Model file not found: {exc.filename}. The app expects best_model.pkl, label_encoder.pkl, onehot_encoder.pkl and scaler.pkl in {APP_DIR}.")
            st.stop()


def preprocess_data(df, le, ohe, scaler):
    
    train_df = pd.read_csv(TRAIN_PATH)
    
    for col in df.select_dtypes('object').columns:
        mode_val = train_df[col].mode()[0]
        df[col] = df[col].fillna(mode_val)
    
    # Fill numerical nulls
    df['Loan_Amount_Term'] = df['Loan_Amount_Term'].fillna(train_df['Loan_Amount_Term'].median())
    df['Credit_History'] = df['Credit_History'].fillna(1)

    # Handle Outliers - Capping using same values as training data
    col_to_cap = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount']
    for col in col_to_cap:
        Q1 = train_df[col].quantile(0.25)
        Q3 = train_df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        df[col] = df[col].clip(lower=lower, upper=upper)

    # Binary encoding
    encoding_maps = {
        'Gender': {'Male': 1, 'Female': 0},
        'Married': {'Yes': 1, 'No': 0},
        'Education': {'Graduate': 1, 'Not Graduate': 0},
        'Self_Employed': {'Yes': 1, 'No': 0}
    }
    
    for col in encoding_maps.keys():
        if col in df.columns:
            df[col] = df[col].map(encoding_maps[col])

    # One-Hot Encoding for Property_Area
    encoded_array = ohe.transform(df[['Property_Area']])
    encoded_cols = ohe.get_feature_names_out(['Property_Area'])
    encoded_df = pd.DataFrame(encoded_array, columns=encoded_cols, index=df.index)
    df = df.drop('Property_Area', axis=1)
    df = pd.concat([df, encoded_df], axis=1)

    # Feature Engineering
    df['Total_Income'] = df['ApplicantIncome'] + df['CoapplicantIncome']
    df['Loan_to_Income'] = df['LoanAmount'] / (df['Total_Income'] + 1)
    df['RiskScore'] = df['LoanAmount'] / ((df['Total_Income'] + 1) * (df['Credit_History'] + 1))

    # Select features
    features = [
        "Credit_History",
        "RiskScore",
        'CoapplicantIncome',
        "Property_Area_Semiurban",
    ]
    X = df[features]

    # Scaling
    cols_to_scale = ['RiskScore', 'CoapplicantIncome']
    X[cols_to_scale] = scaler.transform(X[cols_to_scale])

    return X


with st.spinner("🚀 Loading application..."):
    st.set_page_config(page_title="Loan Prediction Model", layout="wide")
    st.title("🏦 Loan Prediction Model")
    st.markdown("Enter your details to predict loan approval status")

    model, scaler, ohe, le = load_model()


st.markdown("### 📝 Enter Loan Application Details")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        married = st.selectbox("Married", ["Yes", "No"])
        dependents = st.selectbox("Dependents", [0, 1, 2, 3])
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        self_employed = st.selectbox("Self Employed", ["Yes", "No"])
        applicant_income = st.number_input("Applicant Income", min_value=0, value=5000)
        coapplicant_income = st.number_input("Coapplicant Income", min_value=0, value=0)

    with col2:
        loan_amount = st.number_input("Loan Amount", min_value=0, value=150)
        loan_amount_term = st.number_input("Loan Amount Term (months)", min_value=12, value=360)
        credit_history = st.selectbox("Credit History", [1.0, 0.0], format_func=lambda x: "Good" if x == 1.0 else "Bad")
        property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

    submitted = st.form_submit_button("🔮 Predict Loan Status", type="primary")


if submitted:
    if not MODEL_READY:
        st.warning("Model is not ready yet.")
    else:
        with st.spinner("🔮 Predicting loan status..."):
            # Prepare input data
            input_data = pd.DataFrame({
                'Gender': [gender],
                'Married': [married],
                'Dependents': [dependents],
                'Education': [education],
                'Self_Employed': [self_employed],
                'ApplicantIncome': [applicant_income],
                'CoapplicantIncome': [coapplicant_income],
                'LoanAmount': [loan_amount],
                'Loan_Amount_Term': [loan_amount_term],
                'Credit_History': [credit_history],
                'Property_Area': [property_area]
            })

            # Preprocess data
            X_input = preprocess_data(input_data, le, ohe, scaler)

            # Predict
            prediction = model.predict(X_input)[0]
            probability = model.predict_proba(X_input)[0]

            # Store results in session state
            st.session_state.prediction = prediction
            st.session_state.probability = probability

# Display prediction results if available
if 'prediction' in st.session_state:
    st.markdown("---")
    st.markdown("### 🎯 Prediction Result")

    prediction = st.session_state.prediction
    probability = st.session_state.probability

    if prediction == 1:
        st.success("✅ **Loan Approved!**")
        st.markdown(f"**Confidence:** {probability[1]*100:.1f}%")
    else:
        st.error("❌ **Loan Rejected**")
        st.markdown(f"**Confidence:** {probability[0]*100:.1f}%")

    # Show probabilities
    st.markdown("**Prediction Probabilities:**")
    prob_df = pd.DataFrame({
        'Status': ['Rejected', 'Approved'],
        'Probability': [f"{probability[0]*100:.1f}%", f"{probability[1]*100:.1f}%"]
    })
    st.table(prob_df)

st.markdown("---")
st.markdown("### 📤 Batch Prediction")

with st.form("batch_form"):
    uploaded_file = st.file_uploader("Upload a CSV file to predict", type="csv")
    submitted_batch = st.form_submit_button("Process Batch Predictions")

if submitted_batch and uploaded_file is not None:
    if not MODEL_READY:
        st.warning("Model is not ready yet.")
    else:
        with st.spinner("📊 Processing batch predictions..."):
            input_data = pd.read_csv(uploaded_file)
            input_data = input_data.drop('Loan_ID', axis=1)

        
            X_input = preprocess_data(input_data, le, ohe, scaler)

        
            predictions = model.predict(X_input)
            probabilities = model.predict_proba(X_input)

        
            st.session_state.batch_predictions = predictions
            st.session_state.batch_probabilities = probabilities

# Display batch results if available
if 'batch_predictions' in st.session_state:
    st.markdown("---")
    st.markdown("### 🎯 Batch Prediction Results")

    predictions = st.session_state.batch_predictions
    probabilities = st.session_state.batch_probabilities

    results_df = pd.DataFrame({
        'Status': ['Rejected' if p == 0 else 'Approved' for p in predictions],
        'Confidence': [f"{max(probabilities[i])*100:.1f}%" for i in range(len(predictions))]
    })
    st.dataframe(results_df)

