from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
from keras.applications.efficientnet import preprocess_input
from PIL import Image
import numpy as np
import io
import os

# Set up Flask to serve static files from the 'frontend' directory
app = Flask(__name__, static_folder='frontend', static_url_path='')
CORS(app)

@app.route('/')
def index():
    return app.send_static_file('index.html')

print("Loading model...")
# Keep it in memory
model = tf.keras.models.load_model("trained_effnet_finetune.h5")
print("Model loaded")

CLASSES = [
    "Bird-drop",
    "Clean",
    "Dusty",             
    "Electrical-damage", 
    "Physical-damage",
    "Snow-Covered"
]

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({"error": "No image uploaded"}), 400
    
    file = request.files['image']
    try:
        image = Image.open(file.stream).convert('RGB')
        img = image.resize((224, 224))
        img_array = np.array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array.astype(np.float32))
        
        predictions = model.predict(img_array, verbose=0)
        predicted_idx = int(np.argmax(predictions[0]))
        confidence = float(predictions[0][predicted_idx])
        predicted_class = CLASSES[predicted_idx]
        
        top_indices = np.argsort(predictions[0])[-3:][::-1]
        top_predictions = [
            {"class": CLASSES[idx], "confidence": float(predictions[0][idx])}
            for idx in top_indices
        ]
        
        return jsonify({
            "predicted_class": predicted_class,
            "confidence": confidence,
            "top_predictions": top_predictions
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)