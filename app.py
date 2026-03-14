from flask import Flask, render_template, request, jsonify
import numpy as np
import pickle

app = Flask(__name__)

# Load the trained model
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        # Extract 5 key features
        features = np.array([[
            float(data['mean_radius']),
            float(data['mean_texture']),
            float(data['mean_perimeter']),
            float(data['mean_area']),
            float(data['mean_smoothness'])
        ]])
        
        # Predict
        prediction = model.predict(features)[0]
        confidence = np.max(model.predict_proba(features)) * 100
        
        return jsonify({
            "prediction": int(prediction),
            "confidence": round(float(confidence), 2),
            "diagnosis": "Benign" if prediction == 1 else "Malignant"
        })
    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == '__main__':
    app.run(debug=True)