import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np

# Load the fine-tuned model
model = tf.keras.models.load_model('./final_model.h5')

# Function to preprocess the input image
def preprocess_image(img_path, target_size=(224, 224)):
    img = image.load_img(img_path, target_size=target_size)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    img_array = img_array / 255.0  # Rescale to [0, 1]
    return img_array

# Path to the image you want to test
test_image_path = './frfake.jpg'  # Replace with your image path

# Preprocess the image
preprocessed_image = preprocess_image(test_image_path)

# Predict the class of the image
prediction = model.predict(preprocessed_image)
class_label = 'real' if prediction[0] > 0.5 else 'fake'

# Print the result
print(f'The image is classified as: {class_label}')
