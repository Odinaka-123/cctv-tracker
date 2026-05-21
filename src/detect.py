import cv2
from ultralytics import YOLO

CAMPUS_CLASSES = {0: "pedestrian", 2: "vehicle", 3: "motorcycle"}

def load_model(weights_path: str) -> YOLO:
    return YOLO(weights_path)

def detect_frame(model: YOLO, frame, conf_threshold: float = 0.4):
    """
    Run YOLOv8 inference on a single frame.
    Returns list of dicts: {bbox, conf, class_id, label}
    bbox format: [x1, y1, x2, y2]
    """
    results = model(frame, verbose=False)[0]
    detections = []

    for box in results.boxes:
        class_id = int(box.cls[0])
        if class_id not in CAMPUS_CLASSES:
            continue
        conf = float(box.conf[0])
        if conf < conf_threshold:
            continue
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        detections.append({
            "bbox": [x1, y1, x2, y2],
            "conf": conf,
            "class_id": class_id,
            "label": CAMPUS_CLASSES[class_id]
        })

    return detections


if __name__ == "__main__":
    import sys
    weights = "models/pretrained/yolov8n.pt"
    source = sys.argv[1] if len(sys.argv) > 1 else 0

    model = load_model(weights)
    cap = cv2.VideoCapture(source)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        dets = detect_frame(model, frame)
        for d in dets:
            x1, y1, x2, y2 = d["bbox"]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{d['label']} {d['conf']:.2f}",
                        (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        cv2.imshow("Detect", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()