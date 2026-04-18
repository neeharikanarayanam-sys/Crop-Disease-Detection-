from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import json
import os
import webbrowser

app = Flask(__name__)

# Load model
model = load_model("crop_disease_model.h5")

# Load class indices
with open("class_indices.json", "r") as f:
    class_indices = json.load(f)

class_names = [k for k, v in sorted(class_indices.items(), key=lambda item: item[1])]

# Upload folder setup
UPLOAD_FOLDER = "static/uploads"
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Ensure folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# Prediction function
def predict_disease(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0

    prediction = model.predict(img_array)
    predicted_index = np.argmax(prediction)
    confidence = np.max(prediction)

    result = class_names[predicted_index]

    parts = result.split("_")
    crop = parts[0]
    disease = " ".join(parts[1:])

    return crop, disease, confidence


# Home route
@app.route('/')
def home():
    return render_template("index.html")


# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['file']

    if file:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)

        crop, disease, confidence = predict_disease(filepath)

        return render_template("index.html",
                               prediction_text=f"{crop} - {disease}",
                               confidence=f"{confidence:.2f}",
                               image_path='/' + filepath)

    return "No file uploaded"


# Run app
if __name__ == "__main__":
    webbrowser.open("http://127.0.0.1:5000/")
    app.run(debug=True, use_reloader=False)