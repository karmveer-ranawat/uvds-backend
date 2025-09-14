# ai_detection/shirt_detector.py
from ultralytics import YOLO
import os

BASE_DIR = os.path.dirname(os.path.dirname(__file__))  # points to mini_project_uvds/
# ✅ Load your trained shirt model
SHIRT_MODEL = os.path.join(BASE_DIR, "test", "Collared-Shirt-8", "best.pt")

class ShirtDetector:
    def __init__(self, model_path=SHIRT_MODEL):
        """
        Initialize detector with trained YOLO model for shirt classification.
        """
        self.model = YOLO(model_path)  # load custom shirt model
        self.class_names = self.model.names  # ['collared-shirt', 'not-collared-shirt']

    def detect(self, frame):
        """
        Run detection on a frame (numpy array from cv2).
        Returns a list of detections with label, confidence, bbox.
        """
        results = self.model.predict(source=frame, conf=0.5, verbose=False)

        detections = []
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])           # class index (0 or 1)
                label = self.class_names[cls]   # 'collared-shirt' or 'not-collared-shirt'
                conf = float(box.conf[0])       # confidence score
                bbox = box.xyxy[0].tolist()     # [x1, y1, x2, y2]

                detections.append({
                    "label": label,
                    "confidence": conf,
                    "bbox": bbox
                })

        return detections
