"""YOLOv8 detection wrapper."""
from ultralytics import YOLO

class YOLODetector:
    def __init__(self, weights="yolov8n.pt", conf=0.4):
        self.model = YOLO(weights)
        self.conf = conf

    def detect(self, frame):
        results = self.model.predict(source=frame, conf=self.conf, verbose=False)
        detections = []
        for r in results:
            for i in range(len(r.boxes)):
                detections.append({
                    "bbox": r.boxes.xyxy[i].cpu().numpy().tolist(),
                    "conf": float(r.boxes.conf[i]),
                    "cls": int(r.boxes.cls[i]),
                    "label": self.model.names[int(r.boxes.cls[i])],
                })
        return detections
