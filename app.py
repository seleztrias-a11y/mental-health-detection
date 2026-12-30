import streamlit as st
import pandas as pd
import joblib
from tensorflow.keras.models import load_model

st.set_page_config(page_title="Mental Health Risk Screening", layout="wide")


@st.cache_resource
def load_assets():
    xgb_model = joblib.load("xgboost_model.joblib")
    fnn_model = load_model("fnn_model.keras")
    feature_cols = joblib.load("feature_columns.joblib")
    return xgb_model, fnn_model, feature_cols


@st.cache_data
def load_options():
    df = pd.read_csv("Mental Health Dataset.csv")
    df = df.drop(columns=["Timestamp", "Coping_Struggles"], errors="ignore")
    df = df.fillna(df.mode().iloc[0])
    return {col: sorted(df[col].astype(str).unique().tolist()) for col in df.columns}


xgb_model, fnn_model, feature_cols = load_assets()
options = load_options()

st.title("Mental Health Risk Screening")
st.caption(
    "This tool estimates whether a profile shows signs of coping struggles "
    "to assist early screening. It is not a medical diagnosis."
)

# Build input form
with st.form("screening_form"):
    st.subheader("Profile Inputs")
    cols = st.columns(2)
    user_input = {}
    for idx, (col_name, values) in enumerate(options.items()):
        with cols[idx % 2]:
            user_input[col_name] = st.selectbox(col_name, values)
    submitted = st.form_submit_button("Analyze")

if submitted:
    input_df = pd.DataFrame([user_input])
    encoded = pd.get_dummies(input_df, dtype=float)
    encoded = encoded.reindex(columns=feature_cols, fill_value=0.0)

    xgb_prob = float(xgb_model.predict_proba(encoded)[0][1])
    xgb_pred = "At Risk (Yes)" if xgb_prob >= 0.5 else "Lower Risk (No)"

    fnn_prob = float(fnn_model.predict(encoded, verbose=0)[0][0])
    fnn_pred = "At Risk (Yes)" if fnn_prob >= 0.5 else "Lower Risk (No)"

    avg_prob = (xgb_prob + fnn_prob) / 2
    avg_pred = "At Risk (Yes)" if avg_prob >= 0.5 else "Lower Risk (No)"

    st.subheader("Screening Results")
    c1, c2, c3 = st.columns(3)
    c1.metric("XGBoost", xgb_pred, f"{xgb_prob * 100:.1f}% risk probability")
    c2.metric("FNN", fnn_pred, f"{fnn_prob * 100:.1f}% risk probability")
    c3.metric("Combined Average", avg_pred, f"{avg_prob * 100:.1f}% risk probability")

    st.info(
        "Note: Predictions are intended to support human review by qualified "
        "professionals rather than replace clinical evaluation."
    )
