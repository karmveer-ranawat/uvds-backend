# ai_detection/person_tracker.py
from ultralytics import YOLO
import numpy as np

class PersonTracker:
    def __init__(self, model_path="yolov8n.pt", tracker_cfg="bytetrack.yaml", conf=0.4, iou=0.5):
        """
        Tracks persons (class=0) and returns bboxes + persistent track IDs.
        """
        self.model = YOLO(model_path)
        self.tracker_cfg = tracker_cfg
        self.conf = conf
        self.iou = iou
        # persist=True keeps tracker state across calls
        # NOTE: Ultralytics supports passing numpy frames to .track with persist
        # We'll call .track(frame, ...) per frame.

    def track(self, frame):
        """
        Returns list of dicts: [{id, bbox(x1,y1,x2,y2), conf}]
        """
        results = self.model.track(
            source=frame,
            persist=True,
            conf=self.conf,
            iou=self.iou,
            classes=[0],            # person only
            tracker=self.tracker_cfg,
            verbose=False
        )
        tracks = []
        if not results:
            return tracks

        r = results[0]
        if r.boxes is None or r.boxes.id is None:
            return tracks

        ids = r.boxes.id.cpu().numpy().astype(int)
        xyxy = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()

        for tid, box, c in zip(ids, xyxy, confs):
            x1, y1, x2, y2 = box.astype(int)
            tracks.append({
                "id": int(tid),
                "bbox": (x1, y1, x2, y2),
                "conf": float(c)
            })
        return tracks
