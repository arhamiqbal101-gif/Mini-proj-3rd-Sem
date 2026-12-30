from ultralytics import YOLO

# Load your custom trained model
model = YOLO('runs/detect/train/weights/best.pt')

# Run inference on a test image in your folder (replace 1.jpg if using another image)
results = model('1.jpg')

# Save the output image with detected bounding boxes drawn on it
for r in results:
    r.save(filename='hazard_result.jpg')

print("Test complete! Open hazard_result.jpg to inspect detections.")