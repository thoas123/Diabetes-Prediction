
import streamlit as st
import pickle
import numpy as np
import pandas as pd
import os

st.set_page_config(page_title="Diabetes Prediction App")

# Path to the model relative to the streamlit_app.py (which is in diabetes-app/)
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'backend', 'model.pkl')

# Load the trained model
@st.cache_resource
def load_model(path):
    try:
        with open(path, 'rb') as f:
            model = pickle.load(f)
        return model
    except FileNotFoundError:
        st.error(f"Error: Model file not found at {path}. Please ensure the model is trained and saved in the correct location.")
        return None

model = load_model(MODEL_PATH)

st.title("Diabetes Prediction App")
st.write("Enter the patient's details to predict the likelihood of diabetes.")

if model is None:
    st.warning("Model could not be loaded. Please check the backend setup.")
else:
    # Input fields for features
    pregnancies = st.slider('Pregnancies', 0, 17, 1)
    glucose = st.slider('Glucose', 0, 200, 100)
    blood_pressure = st.slider('Blood Pressure', 0, 122, 70)
    skin_thickness = st.slider('Skin Thickness', 0, 99, 20)
    insulin = st.slider('Insulin', 0, 846, 80)
    bmi = st.slider('BMI', 0.0, 67.1, 25.0)
    dpf = st.slider('Diabetes Pedigree Function', 0.07, 2.5, 0.5, format='%.3f')
    age = st.slider('Age', 21, 81, 30)

    # Make prediction
    if st.button('Predict Diabetes'):
        features = np.array([
            pregnancies, glucose, blood_pressure, skin_thickness,
            insulin, bmi, dpf, age
        ]).reshape(1, -1)

        # Create a DataFrame with correct feature names
        feature_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
        input_df = pd.DataFrame(features, columns=feature_names)

        prediction = model.predict(input_df)
        prediction_proba = model.predict_proba(input_df)

        st.subheader("Prediction Result:")
        if prediction[0] == 1:
            st.error(f"The patient is predicted to be Diabetic with probability {prediction_proba[0][1]:.2f}")
        else:
            st.success(f"The patient is predicted to be Non-Diabetic with probability {prediction_proba[0][0]:.2f}")

