# backend/main.py
import cv2
from ai_detection.id_card_detector import IDCardDetector
from ai_detection.shirt_detector import ShirtDetector
from ai_detection.face_recog import FaceRecognizer
import os

BASE_DIR = os.path.dirname(os.path.dirname(__file__))  # points to mini_project_uvds/
STUDENTS_DIR = os.path.join(BASE_DIR, "backend", "data", "students")

# ✅ Load your trained ID card model
ID_CARD_MODEL = os.path.join(BASE_DIR, "test", "ID-Card-13", "best.pt")

id_detector = IDCardDetector(ID_CARD_MODEL)
shirt_detector = ShirtDetector("yolov8n.pt")  # still placeholder for now
fr = FaceRecognizer(students_dir=STUDENTS_DIR, model="hog", tolerance=0.45)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # — Detection with trained model —
    id_results = id_detector.detect(frame)
    shirt_result = shirt_detector.detect(frame)

    # — Face recognition —
    faces = fr.recognize_faces(frame)
    for face in faces:
        name = face["name"]
        (t, r, b, l) = face["location"]

        cv2.rectangle(frame, (l, t), (r, b), (0, 200, 255), 2)
        cv2.rectangle(frame, (l, t - 22), (r, t), (0, 200, 255), cv2.FILLED)
        cv2.putText(frame, name, (l + 6, t - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    # Draw ID card detection boxes
    for d in id_results:
        x1, y1, x2, y2 = map(int, d["bbox"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{d['label']} {d['confidence']:.2f}",
                    (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Shirt detection (placeholder)
    cv2.putText(frame, f"Shirt: {shirt_result}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # Show window
    cv2.imshow("Uniform Violation Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
