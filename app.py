from flask import Flask, request, jsonify
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
import logging
import os

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Load model with error handling
MODEL_PATH = 'kmeans_iris_model.joblib'

try:
    model = joblib.load(MODEL_PATH)
    logger.info(f"Model loaded successfully from {MODEL_PATH}")
except FileNotFoundError:
    logger.error(f"Model file not found: {MODEL_PATH}")
    model = None
except Exception as e:
    logger.error(f"Error loading model: {str(e)}")
    model = None

# ============================================
# HELPER FUNCTIONS
# ============================================

def validate_input(data):
    """Validate input data format and content"""
    if not isinstance(data, list):
        return False, "Data must be a list of arrays"
    
    if len(data) == 0:
        return False, "Data cannot be empty"
    
    # Check if all rows have same number of features
    first_row_length = len(data[0])
    for i, row in enumerate(data):
        if not isinstance(row, list):
            return False, f"Row {i} must be a list"
        if len(row) != first_row_length:
            return False, f"Inconsistent feature count at row {i}"
    
    return True, "Valid"

def get_model_info():
    """Get information about the loaded model"""
    if model is None:
        return None
    
    info = {
        "model_type": type(model).__name__,
        "n_features": getattr(model, 'n_features_in_', 'Unknown')
    }
    
    return info

# ============================================
# API ENDPOINTS
# ============================================

@app.route('/', methods=['GET'])
def home():
    """Health check endpoint"""
    return jsonify({
        'status': 'online',
        'model_loaded': model is not None,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/model/info', methods=['GET'])
def model_info():
    """Get model information"""
    if model is None:
        return jsonify({
            'error': 'Model not loaded'
        }), 503
    
    return jsonify({
        'model_info': get_model_info(),
        'status': 'ready'
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Make predictions from input data"""
    try:
        # Check if model is loaded
        if model is None:
            logger.error("Prediction attempted but model is not loaded")
            return jsonify({
                'error': 'Model not loaded',
                'message': 'Please ensure model file exists'
            }), 503
        
        # Get JSON data
        if not request.json:
            return jsonify({
                'error': 'No JSON data provided',
                'message': 'Content-Type should be application/json'
            }), 400
        
        # Check if 'data' key exists
        if 'data' not in request.json:
            return jsonify({
                'error': 'Missing "data" key',
                'message': 'Request body must contain "data" field',
                'example': {
                    'data': [[0.0, 0.0, 0.45, 1.0, 0.0, 0.0, 1.0]]
                }
            }), 400
        
        data = request.json['data']
        
        # Validate input
        is_valid, message = validate_input(data)
        if not is_valid:
            return jsonify({
                'error': 'Invalid input data',
                'message': message
            }), 400
        
        # Convert to numpy array
        X = np.array(data)
        
        # Check feature count
        if hasattr(model, 'n_features_in_'):
            expected_features = model.n_features_in_
            if X.shape[1] != expected_features:
                return jsonify({
                    'error': 'Feature count mismatch',
                    'message': f'Expected {expected_features} features, got {X.shape[1]}'
                }), 400
        
        # Make predictions
        predictions = model.predict(X)
        
        # Get probabilities if available
        probabilities = None
        if hasattr(model, 'predict_proba'):
            try:
                probabilities = model.predict_proba(X)
            except Exception as e:
                logger.warning(f"Could not get probabilities: {str(e)}")
        
        # Map cluster labels to species names (example for Iris dataset)
        clusters_labels = {
            0: 'Setosa',
            1: 'Versicolor',
            2: 'Virginica'
        }
        
        # Build response
        response = {
            'status': 'success',
            'model_info': get_model_info(),
            'predictions': [clusters_labels.get(int(pred)) for pred in predictions],
            'count': len(predictions),
            'timestamp': datetime.now().isoformat()
        }
        
        # Add detailed results with probabilities if available
        if probabilities is not None:
            response['details'] = [
                {
                    'index': i,
                    'prediction': clusters_labels.get(int(pred)),
                    'probabilities': proba.tolist(),
                    'confidence': float(max(proba))
                }
                for i, (pred, proba) in enumerate(zip(predictions, probabilities))
            ]
        else:
            response['details'] = [
                {
                    'index': i,
                    'prediction': clusters_labels.get(int(pred))
                }
                for i, pred in enumerate(predictions)
            ]
        
        logger.info(f"Prediction successful for {len(predictions)} samples")
        return jsonify(response), 200
    
    except ValueError as e:
        logger.error(f"ValueError in prediction: {str(e)}")
        return jsonify({
            'error': 'Invalid data format',
            'message': str(e)
        }), 400
    
    except Exception as e:
        logger.error(f"Unexpected error in prediction: {str(e)}")
        return jsonify({
            'error': 'Internal server error',
            'message': str(e)
        }), 500

@app.route('/batch-predict', methods=['POST'])
def batch_predict():
    """Handle large batch predictions with progress tracking"""
    try:
        if model is None:
            return jsonify({'error': 'Model not loaded'}), 503
        
        if not request.json or 'data' not in request.json:
            return jsonify({'error': 'Missing data field'}), 400
        
        data = request.json['data']
        batch_size = request.json.get('batch_size', 100)
        
        X = np.array(data)
        total_samples = len(X)
        
        all_predictions = []
        
        # Process in batches
        for i in range(0, total_samples, batch_size):
            batch = X[i:i+batch_size]
            batch_pred = model.predict(batch)
            all_predictions.extend(batch_pred.tolist())
        
        return jsonify({
            'predictions': all_predictions,
            'total_samples': total_samples,
            'batch_size': batch_size,
            'timestamp': datetime.now().isoformat()
        }), 200
    
    except Exception as e:
        logger.error(f"Error in batch prediction: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({
        'error': 'Endpoint not found',
        'available_endpoints': [
            'GET /',
            'GET /model/info',
            'POST /predict',
            'POST /batch-predict'
        ]
    }), 404

@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    logger.error(f"Internal server error: {str(error)}")
    return jsonify({
        'error': 'Internal server error',
        'message': 'An unexpected error occurred'
    }), 500

# ============================================
# MAIN
# ============================================

if __name__ == '__main__':
    # Check if model exists before starting
    if not os.path.exists(MODEL_PATH):
        logger.warning(f"Model file not found: {MODEL_PATH}")
        logger.warning("API will start but predictions will fail until model is loaded")
    
    # Run app
    app.run(
        host='0.0.0.0',  # Allow external connections
        port=5000,
        debug=True
    )