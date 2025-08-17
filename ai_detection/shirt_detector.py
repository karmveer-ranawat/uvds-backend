# ai_detection/shirt_detector.py
from ultralytics import YOLO

class ShirtDetector:
    def __init__(self, model_path="yolov8n.pt"):
        self.model = YOLO(model_path)

    def detect(self, frame):
        results = self.model(frame)
        shirt_type = "unknown"
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                label = self.model.names[cls]
                if "shirt" in label.lower():
                    shirt_type = "collared"
                elif "t-shirt" in label.lower():
                    shirt_type = "no_collar"
        return shirt_type
