
from flask import Flask, request, jsonify
import pickle
import numpy as np
import pandas as pd
import os
from flask_ngrok import run_with_ngrok # Import run_with_ngrok

app = Flask(__name__)
run_with_ngrok(app) # Call run_with_ngrok

# Path to the model, assuming it's in the same directory as app.py
MODEL_PATH = 'model.pkl'

# Load the trained model
try:
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    print(f"Model loaded successfully from {MODEL_PATH}")
except FileNotFoundError:
    print(f"Error: {MODEL_PATH} not found. Please ensure the model is trained and saved.")
    model = None # Set model to None to handle errors gracefully

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded. Please train the model first.'}), 500

    try:
        data = request.get_json(force=True)
        # Assuming the input data will be a list of features corresponding to the model's input
        # Example: [Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age]
        features = np.array(data['features']).reshape(1, -1)

        # Create a DataFrame with correct feature names, as the model was trained with them
        # This assumes the order of features is consistent with the training data
        feature_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
        input_df = pd.DataFrame(features, columns=feature_names)

        prediction = model.predict(input_df)
        output = 'Diabetic' if prediction[0] == 1 else 'Non-Diabetic'

        return jsonify({'prediction': output})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/')
def home():
    return "Diabetes Prediction API. Send POST request to /predict with features."

if __name__ == '__main__':
    # The app.run() will be replaced by run_with_ngrok(app).run()
    # app.run(host='0.0.0.0', port=5000) # This line is no longer needed directly
    app.run()
