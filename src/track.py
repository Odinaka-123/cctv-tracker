import cv2
from deep_sort_realtime.deepsort_tracker import DeepSort
from src.detect import load_model, detect_frame

TRACK_COLORS = {
    "pedestrian": (0, 255, 0),
    "vehicle":    (255, 165, 0),
    "motorcycle": (0, 165, 255),
    "intruder":   (0, 0, 255),
}

def init_tracker(max_age: int = 30, n_init: int = 3) -> DeepSort:
    return DeepSort(max_age=max_age, n_init=n_init)

def detections_to_deepsort(detections: list) -> list:
    """
    Convert detect_frame output to DeepSort input format.
    DeepSort expects: ([x1,y1,w,h], conf, label)
    """
    ds_input = []
    for d in detections:
        x1, y1, x2, y2 = d["bbox"]
        w, h = x2 - x1, y2 - y1
        ds_input.append(([x1, y1, w, h], d["conf"], d["label"]))
    return ds_input

def update_tracks(tracker: DeepSort, detections: list, frame):
    """
    Feed detections into DeepSort and return active tracks.
    Each track: {track_id, bbox [x1,y1,x2,y2], label}
    """
    ds_input = detections_to_deepsort(detections)
    raw_tracks = tracker.update_tracks(ds_input, frame=frame)

    tracks = []
    for t in raw_tracks:
        if not t.is_confirmed():
            continue
        x1, y1, x2, y2 = map(int, t.to_ltrb())
        tracks.append({
            "track_id": t.track_id,
            "bbox": [x1, y1, x2, y2],
            "label": t.get_det_class() or "pedestrian"
        })
    return tracks

def draw_tracks(frame, tracks: list):
    for t in tracks:
        x1, y1, x2, y2 = t["bbox"]
        label = t["label"]
        tid = t["track_id"]
        color = TRACK_COLORS.get(label, (255, 255, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{label} ID:{tid}",
                    (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return frame


if __name__ == "__main__":
    import sys
    weights = "models/pretrained/yolov8n.pt"
    source = sys.argv[1] if len(sys.argv) > 1 else 0

    model   = load_model(weights)
    tracker = init_tracker()
    cap     = cv2.VideoCapture(source)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        dets   = detect_frame(model, frame)
        tracks = update_tracks(tracker, dets, frame)
        frame  = draw_tracks(frame, tracks)

        cv2.imshow("Track", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()