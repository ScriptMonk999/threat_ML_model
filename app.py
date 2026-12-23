
from flask import Flask, request, jsonify
import pickle
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load the exported model
MODEL_PATH = 'cybersecurity_rf_model.pkl'
with open(MODEL_PATH, 'rb') as file:
    model = pickle.load(file)

# Endpoint to verify the API status
@app.route('/', methods=['GET'])
def home():
    return jsonify({"message": "Cybersecurity Model Flask API is running! Use the /predict endpoint for predictions."})

# Endpoint to get predictions
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get JSON data from the request
        data = request.get_json(force=True)
        
        # Convert inputs to DataFrame
        input_df = pd.DataFrame([data])
        
        # Standardize features matching model training
        # In production, ensure the input features match the model's expected columns (including dummies if applicable)
        prediction = model.predict(input_df)
        
        # Return prediction as JSON
        return jsonify({
            'prediction': int(prediction[0]),
            'status': 'success'
        })
    except Exception as e:
        return jsonify({
            'error': str(e),
            'status': 'failed'
        }), 400

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
