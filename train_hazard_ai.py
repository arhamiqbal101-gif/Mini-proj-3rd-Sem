from ultralytics import YOLO

# 1. Load the pre-trained YOLOv8 nano model
print("Loading base model...")
model = YOLO('yolov8n.pt') 

# 2. Train on your custom dataset
print("Starting training...")
results = model.train(data='dataset/data.yaml', epochs=50, imgsz=640, device='cpu')

print("Training complete! Your custom model is saved in the 'runs' folder.")