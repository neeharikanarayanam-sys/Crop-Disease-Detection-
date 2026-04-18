from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import json

model = load_model("crop_disease_model.h5")
with open("class_indices.json", "r") as f:
    class_indices = json.load(f)
class_names = [k for k, v in sorted(class_indices.items(), key=lambda item: item[1])]
print("Classes:", class_names)
img_path = input("Enter image path: ").strip('"')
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

print("\n Crop:", crop)
print(" Disease:", disease)
print(f" Confidence: {confidence:.2f}")