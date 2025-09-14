# ai_detection/id_card_detector.py
from ultralytics import YOLO
import cv2
import os

BASE_DIR = os.path.dirname(os.path.dirname(__file__))  # points to mini_project_uvds/
# ✅ Load your trained ID card model
ID_CARD_MODEL = os.path.join(BASE_DIR, "test", "ID-Card-13", "best.pt")

class IDCardDetector:
    def __init__(self, model_path="ai_detection/models/best.pt"):
        """
        Initialize detector with trained YOLO model.
        Default path is ai_detection/models/best.pt (you can change it).
        """
        self.model = YOLO(model_path)  # Load trained weights
        self.class_names = self.model.names  # Class names from dataset.yaml

    def detect(self, frame):
        """
        Run detection on a frame (numpy array from cv2).
        Returns a list of detections with label, confidence, bbox.
        """
        results = self.model.predict(source=frame, conf=0.5, verbose=False)

        detections = []
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])           # class index
                label = self.class_names[cls]   # class name from dataset
                conf = float(box.conf[0])       # confidence score
                bbox = box.xyxy[0].tolist()     # [x1, y1, x2, y2]

                detections.append({
                    "label": label,
                    "confidence": conf,
                    "bbox": bbox
                })

        return detections
# # ai_detection/id_card_detector.py
# from ultralytics import YOLO
# import cv2
#
# class IDCardDetector:
#     def __init__(self, model_path="runs/detect/train/weights/last.pt"):
#         # load your trained model (update path if needed)
#         self.model = YOLO(model_path)
#
#     def detect(self, frame):
#         results = self.model(frame)
#         detections = []
#
#         for r in results:
#             for box in r.boxes:
#                 cls = int(box.cls[0])
#                 label = self.model.names[cls]  # now comes from your YAML
#                 conf = float(box.conf[0])
#
#                 # keep all classes, but you can filter if needed
#                 detections.append({
#                     "label": label,
#                     "confidence": conf,
#                     "bbox": box.xyxy[0].tolist()
#                 })
#
#         return detections
