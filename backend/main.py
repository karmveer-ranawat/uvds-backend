# backend/main.py
import cv2
import numpy as np
from ultralytics import YOLO
from yolox.tracker.byte_tracker import BYTETracker
from yolox.tracking_utils.timer import Timer

from ai_detection.id_card_detector import IDCardDetector
from ai_detection.shirt_detector import ShirtDetector
from ai_detection.face_recog import FaceRecognizer
import os

# ----------------- Paths -----------------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))  # points to mini_project_uvds/
STUDENTS_DIR = os.path.join(BASE_DIR, "backend", "data", "students")
ID_CARD_MODEL = os.path.join(BASE_DIR, "test", "ID-Card-13", "best.pt")
SHIRT_DETECTOR_MODEL = os.path.join(BASE_DIR, "test", "Collared-Shirt-8", "best.pt")

# ----------------- Load Models -----------------
id_detector = IDCardDetector(ID_CARD_MODEL)
shirt_detector = ShirtDetector(SHIRT_DETECTOR_MODEL)
fr = FaceRecognizer(students_dir=STUDENTS_DIR, model="hog", tolerance=0.45)
person_model = YOLO("yolov8n.pt")  # pre-trained COCO for person detection

# ----------------- ByteTrack -----------------
class BYTETrackerArgs:
    track_thresh: float = 0.5
    track_buffer: int = 30
    match_thresh: float = 0.8
    aspect_ratio_thresh: float = 1.6
    min_box_area: float = 10
    mot20: bool = False

tracker = BYTETracker(BYTETrackerArgs())
timer = Timer()

# ----------------- Video Capture -----------------
cap = cv2.VideoCapture(0)


while True:
    ret, frame = cap.read()
    if not ret:
        break
    timer.tic()

    # ----- 1. Detect persons for tracking -----
    results = person_model(frame, verbose=False)[0]
    detections = []
    if results.boxes is not None:
        for box in results.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            if cls == 0 and conf > 0.5:  # Only persons
                detections.append([x1, y1, x2 - x1, y2 - y1, conf])
    detections = np.array(detections, dtype=np.float32) if detections else np.empty((0, 5), dtype=np.float32)

    # ----- 2. Update tracker -----
    online_targets = tracker.update(detections, (frame.shape[0], frame.shape[1]), (frame.shape[0], frame.shape[1]))
    tracked_persons = {}

    # ----- 3. Per-person detections -----
    for t in online_targets:
        track_id = t.track_id
        x, y, w, h = map(int, t.tlwh)

        # --- Ensure crop is within frame ---
        x1c, y1c = max(0, x), max(0, y)
        x2c, y2c = min(frame.shape[1], x + w), min(frame.shape[0], y + h)
        if x2c <= x1c or y2c <= y1c:
            continue  # invalid crop, skip
        person_crop = frame[y1c:y2c, x1c:x2c]
        if person_crop.size == 0 or person_crop.shape[0] < 40 or person_crop.shape[1] < 40:
            faces = []
            id_results = []
            shirt_results = []
        else:
            # --- Run per-person detectors ---
            faces = fr.recognize_faces(person_crop)
            id_results = id_detector.detect(person_crop)
            shirt_results = shirt_detector.detect(person_crop)

        tracked_persons[track_id] = {
            "bbox": (x, y, w, h),
            "faces": faces,
            "id_cards": id_results,
            "shirts": shirt_results
        }

    # ----- 4. Draw results -----
    for track_id, info in tracked_persons.items():
        x, y, w, h = info["bbox"]
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, f"ID {track_id}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Faces
        for f in info["faces"]:
            ft, fr_, fb, fl = f["location"]
            # adjust relative to person_crop
            cv2.rectangle(frame, (x+fl, y+ft), (x+fr_, y+fb), (0, 200, 255), 2)
            cv2.putText(frame, f["name"], (x+fl, y+ft-6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)

        # ID cards
        for d in info["id_cards"]:
            x1, y1, x2, y2 = map(int, d["bbox"])
            cv2.rectangle(frame, (x+x1, y+y1), (x+x2, y+y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{d['label']} {d['confidence']:.2f}", (x+x1, y+y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

        # Shirts
        for s in info["shirts"]:
            x1, y1, x2, y2 = map(int, s["bbox"])
            cv2.rectangle(frame, (x+x1, y+y1), (x+x2, y+y2), (255, 0, 0), 2)
            cv2.putText(frame, f"{s['label']} {s['confidence']:.2f}", (x+x1, y+y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,0), 1)

    # FPS
    fps = 1.0 / timer.average_time if timer.average_time > 0 else 0.0
    cv2.putText(frame, f"FPS: {fps:.2f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    # Show
    cv2.imshow("Uniform Violation Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
