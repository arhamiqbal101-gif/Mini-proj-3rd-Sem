import cv2
import numpy as np
import serial
import struct
import time
from ultralytics import YOLO

print("Loading hazard detection model...")
model = YOLO(r"D:\Mini project/runs/detect/train/weights/best.pt")

print("Connecting to ESP32-CAM on COM12...")
ser = serial.Serial('COM12', 921600, timeout=0)
ser.setDTR(False)
ser.setRTS(False)
time.sleep(1)

print("Successfully connected! Streaming clean feed...")

buffer = b""

while True:
    data = ser.read(2048)
    if data:
        buffer += data

    while True:
        header_pos = buffer.find(b'IMG:')
        if header_pos == -1:
            if len(buffer) > 3:
                buffer = buffer[-3:]
            break

        if len(buffer) < header_pos + 8:
            break

        size_bytes = buffer[header_pos + 4 : header_pos + 8]
        length = struct.unpack('<I', size_bytes)[0]

        # Drop payload if length is physically impossible (corrupted byte offset)
        if length > 50000 or length < 500:
            buffer = buffer[header_pos + 4:]
            continue

        img_start = header_pos + 8
        img_end = img_start + length

        if len(buffer) < img_end:
            break

        jpg_data = buffer[img_start:img_end]
        buffer = buffer[img_end:]

        nparr = np.frombuffer(jpg_data, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if frame is not None:
            # Set confidence threshold higher to ignore indoor noise
            results = model(frame, conf=0.7, verbose=False)
            annotated = results[0].plot()

            cv2.imshow("SANJAYA - ESP32 Live Hazard Feed", annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

ser.close()
cv2.destroyAllWindows()