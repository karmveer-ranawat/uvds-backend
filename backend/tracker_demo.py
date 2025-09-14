# person_tracking_demo.py
import cv2
from ultralytics import YOLO
from yolox.tracker.byte_tracker import BYTETracker
from yolox.tracking_utils.timer import Timer
import numpy as np
if not hasattr(np, "float"):
    np.float = float

# -----------------
# ByteTrack args
# -----------------
class BYTETrackerArgs:
    track_thresh: float = 0.5        # detection threshold
    track_buffer: int = 30           # buffer for lost tracks
    match_thresh: float = 0.8        # matching threshold
    aspect_ratio_thresh: float = 1.6
    min_box_area: float = 10
    mot20: bool = False

# -----------------
# Initialize
# -----------------
model = YOLO("yolov8n.pt")   # pretrained COCO → includes "person"
byte_args = BYTETrackerArgs()
tracker = BYTETracker(byte_args)

cap = cv2.VideoCapture(0)  # webcam
timer = Timer()

cv2.namedWindow("YOLOv8 + ByteTrack Demo", cv2.WINDOW_NORMAL)
cv2.resizeWindow("YOLOv8 + ByteTrack Demo", 1280, 720)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    timer.tic()

    # Run YOLOv8 inference
    results = model(frame, verbose=False)[0]

    detections = []
    if results.boxes is not None:
        for box in results.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Only track persons (class 0 in COCO)
            if cls == 0 and conf > 0.5:
                detections.append([x1, y1, x2 - x1, y2 - y1, conf])

    # Convert to np.array for ByteTrack
    if len(detections) > 0:
        detections = np.array(detections, dtype=np.float32)
    else:
        detections = np.empty((0, 5), dtype=np.float32)

    # Update tracker
    online_targets = tracker.update(detections, (frame.shape[0], frame.shape[1]), (frame.shape[0], frame.shape[1]))

    # Draw tracking results
    for t in online_targets:
        tlwh = t.tlwh  # top-left width-height
        track_id = t.track_id

        x1, y1, w, h = map(int, tlwh)
        x2, y2 = x1 + w, y1 + h

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"ID {track_id}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    fps = 1.0 / timer.average_time if timer.average_time > 0 else 0.0
    cv2.putText(frame, f"FPS: {fps:.2f}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("YOLOv8 + ByteTrack Demo", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
