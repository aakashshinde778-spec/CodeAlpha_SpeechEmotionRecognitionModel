from tensorflow.keras.models import model_from_json

# Load JSON and create model
with open("models/model_json_SER.json", "r") as json_file:
    loaded_model_json = json_file.read()

model = model_from_json(loaded_model_json)

# Load weights into new model
model.load_weights("models/Emotions_recognition_model.h5")
print("Model loaded successfully")