import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from collections import defaultdict


def draw_zone(frame, zone_points: list, label: str = "Zone",
              color=(0, 0, 255), alpha: float = 0.3):
    """
    Draw a semi-transparent polygon zone on the frame.
    zone_points: list of (x, y) tuples defining the polygon.
    """
    overlay = frame.copy()
    pts = np.array(zone_points, dtype=np.int32)
    cv2.fillPoly(overlay, [pts], color)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    cv2.polylines(frame, [pts], True, color, 2)
    cx = int(np.mean([p[0] for p in zone_points]))
    cy = int(np.mean([p[1] for p in zone_points]))
    cv2.putText(frame, label, (cx - 20, cy),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return frame


def is_in_zone(bbox: list, zone_points: list) -> bool:
    """Check if bbox center is inside a polygon zone."""
    cx = (bbox[0] + bbox[2]) // 2
    cy = (bbox[1] + bbox[3]) // 2
    pts = np.array(zone_points, dtype=np.int32)
    return cv2.pointPolygonTest(pts, (cx, cy), False) >= 0


class TrailTracker:
    """Stores and draws track trails (motion history)."""

    def __init__(self, max_trail: int = 30):
        self.trails = defaultdict(list)
        self.max_trail = max_trail

    def update(self, tracks: list):
        for t in tracks:
            tid = t["track_id"]
            x1, y1, x2, y2 = t["bbox"]
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            self.trails[tid].append((cx, cy))
            if len(self.trails[tid]) > self.max_trail:
                self.trails[tid].pop(0)

    def draw(self, frame, color_map: dict = None):
        default_color = (100, 255, 100)
        for tid, pts in self.trails.items():
            if len(pts) < 2:
                continue
            color = (color_map or {}).get(tid, default_color)
            for i in range(1, len(pts)):
                alpha = int(255 * i / len(pts))
                c = tuple(int(ch * alpha / 255) for ch in color)
                cv2.line(frame, pts[i - 1], pts[i], c, 2)
        return frame


class HeatmapAccumulator:
    """Accumulates object positions into a heatmap."""

    def __init__(self, frame_shape: tuple):
        h, w = frame_shape[:2]
        self.heatmap = np.zeros((h, w), dtype=np.float32)

    def update(self, tracks: list):
        for t in tracks:
            x1, y1, x2, y2 = t["bbox"]
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            if 0 <= cy < self.heatmap.shape[0] and 0 <= cx < self.heatmap.shape[1]:
                cv2.circle(self.heatmap, (cx, cy), 20, 1, -1)

    def overlay(self, frame, alpha: float = 0.5):
        norm = cv2.normalize(self.heatmap, None, 0, 255, cv2.NORM_MINMAX)
        heatmap_color = cv2.applyColorMap(norm.astype(np.uint8), cv2.COLORMAP_JET)
        return cv2.addWeighted(frame, 1 - alpha, heatmap_color, alpha, 0)

    def save(self, path: str):
        norm = cv2.normalize(self.heatmap, None, 0, 255, cv2.NORM_MINMAX)
        heatmap_color = cv2.applyColorMap(norm.astype(np.uint8), cv2.COLORMAP_JET)
        cv2.imwrite(path, heatmap_color)
        print(f"Heatmap saved to {path}")


def plot_metrics(metrics_history: list, save_path: str = None):
    """
    Plot MOTA, MOTP, FPS over time from a list of metric dicts.
    metrics_history: list of dicts from MOTEvaluator.summary()
    """
    frames = list(range(len(metrics_history)))
    mota  = [m["MOTA"]  for m in metrics_history]
    motp  = [m["MOTP"]  for m in metrics_history]
    id_sw = [m["ID_Switches"] for m in metrics_history]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Tracking Performance Over Time", fontsize=14)

    axes[0].plot(frames, mota, color="steelblue")
    axes[0].set_title("MOTA (%)")
    axes[0].set_xlabel("Frame")
    axes[0].set_ylim(0, 105)

    axes[1].plot(frames, motp, color="darkorange")
    axes[1].set_title("MOTP (%)")
    axes[1].set_xlabel("Frame")
    axes[1].set_ylim(0, 105)

    axes[2].plot(frames, id_sw, color="crimson")
    axes[2].set_title("Cumulative ID Switches")
    axes[2].set_xlabel("Frame")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Plot saved to {save_path}")
    else:
        plt.show()
    plt.close()