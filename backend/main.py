# backend/main.py
import cv2
from ai_detection.id_card_detector import IDCardDetector
from ai_detection.shirt_detector import ShirtDetector
from ai_detection.face_recog import FaceRecognizer
import os

BASE_DIR = os.path.dirname(os.path.dirname(__file__))  # points to mini_project_uvds/
STUDENTS_DIR = os.path.join(BASE_DIR, "backend", "data", "students")

# ✅ Load trained models
ID_CARD_MODEL = os.path.join(BASE_DIR, "test", "ID-Card-13", "best.pt")
SHIRT_DETECTOR_MODEL = os.path.join(BASE_DIR, "test", "Collared-Shirt-8", "best.pt")

id_detector = IDCardDetector(ID_CARD_MODEL)
shirt_detector = ShirtDetector(SHIRT_DETECTOR_MODEL)
fr = FaceRecognizer(students_dir=STUDENTS_DIR, model="hog", tolerance=0.45)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # — ID Card Detection —
    id_results = id_detector.detect(frame)

    # — Shirt Detection —
    shirt_results = shirt_detector.detect(frame)

    # — Face Recognition —
    faces = fr.recognize_faces(frame)
    for face in faces:
        name = face["name"]
        (t, r, b, l) = face["location"]

        cv2.rectangle(frame, (l, t), (r, b), (0, 200, 255), 2)
        cv2.rectangle(frame, (l, t - 22), (r, t), (0, 200, 255), cv2.FILLED)
        cv2.putText(frame, name, (l + 6, t - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    # — Draw ID Card Detections —
    for d in id_results:
        x1, y1, x2, y2 = map(int, d["bbox"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"ID: {d['label']} {d['confidence']:.2f}",
                    (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # — Draw Shirt Detections —
    for d in shirt_results:
        x1, y1, x2, y2 = map(int, d["bbox"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(frame, f"Shirt: {d['label']} {d['confidence']:.2f}",
                    (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    # — Show Window —
    cv2.imshow("Uniform Violation Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
