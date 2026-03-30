from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os

app = Flask(__name__)
CORS(app)

# Load the fine-tuned model
model = tf.keras.models.load_model('./final_model.h5')

# Function to preprocess the input image
def preprocess_image(img_path, target_size=(224, 224)):
    img = image.load_img(img_path, target_size=target_size)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0
    return img_array

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    file_path = os.path.join('uploads', file.filename)
    file.save(file_path)

    preprocessed_image = preprocess_image(file_path)
    prediction = model.predict(preprocessed_image)[0][0]

    # Calculate confidence
    confidence = prediction * 100 if prediction > 0.5 else (1 - prediction) * 100
    class_label = 'real' if prediction > 0.5 else 'fake'

    os.remove(file_path)

    return jsonify({'label': class_label, 'confidence': confidence})

if __name__ == '__main__':
    app.run(debug=True)
