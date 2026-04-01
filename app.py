import streamlit as st
import pandas as pd
import joblib
import os

from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

st.title("🚧 AI Road Damage Prediction System")

# ==============================
# TRAIN MODEL
# ==============================
st.header("Step 1: Upload Training Dataset")

train_file = st.file_uploader("Upload Training Excel", type=["xlsx"], key="train")

if train_file:
    df = pd.read_excel(train_file)

    st.write("Training Data Preview")
    st.dataframe(df.head())

    # Split
    X = df.iloc[:, :-2]
    y_priority = df.iloc[:, -2]
    y_risk = df.iloc[:, -1]

    # Identify column types
    categorical_cols = X.select_dtypes(include=['object']).columns
    numerical_cols = X.select_dtypes(exclude=['object']).columns

    # Preprocessing
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numerical_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
    ])

    # Encode labels
    le = LabelEncoder()
    y_priority_enc = le.fit_transform(y_priority)

    # Models
    clf_model = Pipeline([
        ('preprocessor', preprocessor),
        ('model', RandomForestClassifier())
    ])

    reg_model = Pipeline([
        ('preprocessor', preprocessor),
        ('model', RandomForestRegressor())
    ])

    # Train
    clf_model.fit(X, y_priority_enc)
    reg_model.fit(X, y_risk)

    # Save models locally
    joblib.dump(clf_model, "priority_model.pkl")
    joblib.dump(reg_model, "risk_model.pkl")
    joblib.dump(le, "label_encoder.pkl")

    st.success("✅ Model trained and saved!")

# ==============================
# PREDICT
# ==============================
st.header("Step 2: Upload Test Dataset")

test_file = st.file_uploader("Upload Test Excel", type=["xlsx"], key="test")

if test_file:

    if not os.path.exists("priority_model.pkl"):
        st.warning("⚠️ Please train model first")
    else:
        df_test = pd.read_excel(test_file)

        st.write("Test Data Preview")
        st.dataframe(df_test.head())

        clf_model = joblib.load("priority_model.pkl")
        reg_model = joblib.load("risk_model.pkl")
        le = joblib.load("label_encoder.pkl")

        try:
            X_new = df_test.iloc[:, :-2]

            pred_priority_enc = clf_model.predict(X_new)
            pred_risk = reg_model.predict(X_new)

            pred_priority = le.inverse_transform(pred_priority_enc)

            df_test["Predicted Priority"] = pred_priority
            df_test["Predicted Risk"] = pred_risk

            st.success("✅ Prediction Completed")
            st.dataframe(df_test)

            # Download
            df_test.to_excel("output.xlsx", index=False)

            with open("output.xlsx", "rb") as f:
                st.download_button(
                    "Download Results",
                    f,
                    file_name="Predicted_Output.xlsx"
                )

        except Exception as e:
            st.error(f"Error: {e}")