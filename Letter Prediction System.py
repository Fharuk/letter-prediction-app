import streamlit as st
import pandas as pd
import joblib
import lightgbm as lgb
import json

# Load deployed artifacts
model = lgb.Booster(model_file='deploy_lightgbm_model.txt')
scaler = joblib.load('deploy_feature_scaler.pkl')
le = joblib.load('deploy_label_encoder.pkl')

# Load feature columns
with open('deploy_feature_columns.json', 'r') as f:
    feature_columns = json.load(f)

st.title('Letter Prediction System')
st.write('Enter the feature values to predict the corresponding letter.')

# Input fields for features
input_data = {}
for col in feature_columns:
    input_data[col] = st.number_input(f'{col}', min_value=0, max_value=15, value=0)

# Predict button
if st.button('Predict'):
    features_df = pd.DataFrame([input_data])
    features_scaled = scaler.transform(features_df)
    pred_proba = model.predict(features_df)
    pred_letter = le.inverse_transform([pred_proba.argmax(axis=1)[0]])[0]
    st.success(f'Predicted Letter: {pred_letter}')
