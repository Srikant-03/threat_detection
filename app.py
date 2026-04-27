from flask import Flask, render_template, jsonify
from data.data_loader import HybridDataLoader
from classifier.model import FusionClassifier
import os
import sys

app = Flask(__name__)

# Initialize singletons
loader = HybridDataLoader()
classifier = FusionClassifier()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/predict', methods=['GET'])
def predict():
    # 1. Data Access
    sample = loader.get_sample()
    
    # 2. Modality Integration & 3. Model Inference & 4. Smart Classification
    classification_result = classifier.classify(
        radar_data=sample['radar_base64'],
        visual_context=sample['visual_context']
    )
    
    # 5. Insight Delivery
    response = {
        'true_category': sample['true_category'],
        'radar_image': sample['radar_base64'],
        'visual_text': sample['visual_context'],
        'prediction': classification_result['prediction'],
        'confidence': classification_result['confidence'],
        'rag_context': classification_result['rag_context'],
        'reasoning': classification_result['reasoning']
    }
    
    return jsonify(response)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
