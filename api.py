import joblib
from flask import Flask, request, jsonify
from flask_cors import CORS
import xgboost as xgb
app = Flask(__name__)
CORS(app)  # Enable CORS for cross-origin requests
# Load the pre-trained model



model = xgb.Booster()
model.load_model('src/models/new_xgb_model(1).xgb')


@app.route('/predict', methods=['POST'])
def predict():
    # Get JSON data sent by the client
    data = request.get_json(force=True)
    features = data.get('features')
    
    # Validate input
    if not features:
        return jsonify({'error': 'No features provided'}), 400
    if len(features) != 11:  # Replace 11 with the expected number of features
        return jsonify({'error': f'Feature shape mismatch, expected 11, got {len(features)}'}), 400

    try:
        # Perform prediction
        predicted_price = model.predict([features])[0]
        return jsonify({'predicted_price': predicted_price})
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

if __name__ == '__main__':
    app.run(debug=True)
