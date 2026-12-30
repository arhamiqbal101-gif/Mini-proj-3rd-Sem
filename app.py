from flask import Flask, request, jsonify
from ultralytics import YOLO
import cv2
import numpy as np

app = Flask(__name__)

# Load the YOLOv8 nano model (it will auto-download the first time you run this)
print("Loading YOLOv8n model...")
model = YOLO('runs/detect/train/weights/best.pt') 

@app.route('/', methods=['GET'])
def home():
    return "SANJAYA AI Server is Running!"

# Endpoint for the top camera (Object Detection)
@app.route('/make_object_prediction', methods=['POST'])
def make_object_prediction():
    if 'image' not in request.files:
        return jsonify({"error": "No image sent"}), 400
        
    file = request.files['image']
    
    # Read the image sent by the Raspberry Pi/ESP32
    npimg = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
    
    # Run YOLOv8 detection
    results = model(img)
    
    # Extract detected object names
    detected_objects = []
    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            object_name = model.names[class_id]
            detected_objects.append(object_name)
            
    return jsonify({"detected": detected_objects})

# Endpoint for the bottom camera (Road Hazard Detection)
@app.route('/make_road_hazard_prediction', methods=['POST'])
def make_road_hazard_prediction():
    # Later, you will load a custom model trained on the UNNATI dataset here
    return jsonify({"message": "Hazard prediction endpoint ready."})

if __name__ == '__main__':
    # Run the server on your local network
    app.run(host='0.0.0.0', port=5000, debug=True)