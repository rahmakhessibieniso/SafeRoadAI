"""
SafeRoadAI - Risk analysis

Pipeline:
  YOLO11 + ByteTrack  ->  distance estimate  ->  closing speed / TTC  ->  risk level

Run from the project root:
    python src/risk_analysis.py
"""

from collections import defaultdict, deque
from pathlib import Path
import os
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO

try:
    import psutil
except ImportError:
    psutil = None

cpu_count = os.cpu_count() or 1
torch.set_num_threads(max(1, min(8, cpu_count)))

try:
    INFERENCE_SIZE = int(os.getenv("SAFERoad_INFERENCE_SIZE", "320"))
except ValueError:
    INFERENCE_SIZE = 320
if INFERENCE_SIZE not in (320, 480, 640):
    INFERENCE_SIZE = 320

# --------------------------------------------------------------------------
# Paths (independent of where the script is launched from)
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "yolo11n.pt"
VIDEO_PATH = ROOT / "datasets" / "videos" / "road.mp4"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_PATH = OUTPUT_DIR / "risk_output.mp4"

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
# COCO classes: 0 person, 1 bicycle, 2 car, 3 motorcycle, 5 bus, 7 truck
CLASSES = [0, 1, 2, 3, 5, 7]
CONF = 0.35

# Approximate real-world height (meters) used for monocular distance estimation
REAL_HEIGHT_M = {0: 1.7, 1: 1.5, 2: 1.5, 3: 1.5, 5: 3.0, 7: 3.2}
CLASS_NAMES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

# Camera focal length in pixels, as a ratio of the frame width.
# ~0.8 is a reasonable guess for a dashcam (~65-70 deg horizontal FOV).
# Calibrate it for better accuracy: f = (box_height_px * real_distance_m) / real_height_m
FOCAL_RATIO = 0.8

# Risk thresholds
TTC_HIGH, TTC_MEDIUM = 2.0, 4.0          # seconds
DIST_HIGH, DIST_MEDIUM = 7.0, 15.0       # meters (objects inside the danger zone)
DIST_SIDE_MEDIUM = 5.0                   # meters (objects outside the danger zone)
MIN_CLOSING_SPEED = 0.5                  # m/s, below this TTC is ignored

SMOOTHING = 0.3          # EMA factor for distance (lower = smoother)
SPEED_WINDOW_S = 0.6     # time window used to compute the closing speed

COLORS = {               # BGR
    "LOW": (80, 200, 80),
    "MEDIUM": (0, 165, 255),
    "HIGH": (0, 0, 255),
}
LEVEL_ORDER = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def danger_zone(width: int, height: int) -> np.ndarray:
    """Trapezoid in front of the vehicle (ego lane)."""
    return np.array(
        [
            [int(0.25 * width), height],
            [int(0.75 * width), height],
            [int(0.57 * width), int(0.60 * height)],
            [int(0.43 * width), int(0.60 * height)],
        ],
        dtype=np.int32,
    )


def estimate_distance(box_height_px: float, cls_id: int, focal_px: float) -> float:
    """Pinhole model: distance = f * real_height / pixel_height."""
    return focal_px * REAL_HEIGHT_M.get(cls_id, 1.6) / max(box_height_px, 1.0)


def classify_risk(distance: float, ttc: float | None, in_zone: bool) -> str:
    if in_zone:
        if distance < DIST_HIGH or (ttc is not None and ttc < TTC_HIGH):
            return "HIGH"
        if distance < DIST_MEDIUM or (ttc is not None and ttc < TTC_MEDIUM):
            return "MEDIUM"
        return "LOW"
    # Outside the ego lane: only flag very close objects
    if distance < DIST_SIDE_MEDIUM:
        return "MEDIUM"
    return "LOW"


def draw_label(frame, text, x, y, color):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    y = max(y, th + 6)
    cv2.rectangle(frame, (x, y - th - 6), (x + tw + 6, y), color, -1)
    cv2.putText(frame, text, (x + 3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
@torch.inference_mode()
def main():
    if not VIDEO_PATH.exists():
        raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    focal_px = FOCAL_RATIO * width
    zone = danger_zone(width, height)

    OUTPUT_DIR.mkdir(exist_ok=True)
    writer = cv2.VideoWriter(
        str(OUTPUT_PATH), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )

    model = YOLO(str(MODEL_PATH))

    smoothed_dist: dict[int, float] = {}
    history = defaultdict(lambda: deque(maxlen=int(fps * 2)))  # (time, distance)
    frame_counts = {"LOW": 0, "MEDIUM": 0, "HIGH": 0}
    max_risk_seen = "LOW"

    results = model.track(
        source=str(VIDEO_PATH),
        tracker="bytetrack.yaml",
        classes=CLASSES,
        conf=CONF,
        imgsz=INFERENCE_SIZE,
        stream=True,
        persist=True,
        verbose=False,
    )

    processing_start = time.perf_counter()
    inference_frames = 0

    for frame_idx, result in enumerate(results):
        inference_frames += 1
        frame = result.orig_img
        t = frame_idx / fps
        frame_risk = "LOW"

        # Danger zone overlay
        overlay = frame.copy()
        cv2.fillPoly(overlay, [zone], (255, 200, 0))
        frame = cv2.addWeighted(overlay, 0.15, frame, 0.85, 0)

        boxes = result.boxes
        if boxes is not None and boxes.id is not None:
            xyxy = boxes.xyxy.tolist()
            ids = boxes.id.tolist()
            clss = boxes.cls.tolist()

            for (x1, y1, x2, y2), track_id_value, cls_id_value in zip(xyxy, ids, clss):
                track_id = int(track_id_value)
                cls_id = int(cls_id_value)

                # Distance (smoothed per track)
                raw = estimate_distance(y2 - y1, cls_id, focal_px)
                prev = smoothed_dist.get(track_id, raw)
                dist = SMOOTHING * raw + (1 - SMOOTHING) * prev
                smoothed_dist[track_id] = dist
                history[track_id].append((t, dist))

                # Closing speed (m/s, positive = getting closer)
                ttc = None
                closing = 0.0
                old = [(ts, d) for ts, d in history[track_id] if t - ts >= SPEED_WINDOW_S]
                if old:
                    ts, d_old = old[-1]
                    closing = (d_old - dist) / (t - ts)
                    if closing > MIN_CLOSING_SPEED:
                        ttc = dist / closing

                # Is the object in the ego lane? (bottom-center of the box)
                foot = (float((x1 + x2) / 2), float(y2))
                in_zone = cv2.pointPolygonTest(zone, foot, False) >= 0

                risk = classify_risk(dist, ttc, in_zone)
                if LEVEL_ORDER[risk] > LEVEL_ORDER[frame_risk]:
                    frame_risk = risk

                color = COLORS[risk]
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                label = f"#{track_id} {CLASS_NAMES.get(cls_id, cls_id)} {dist:.0f}m"
                if ttc is not None:
                    label += f" TTC {ttc:.1f}s"
                draw_label(frame, label, int(x1), int(y1), color)

        # Global banner
        frame_counts[frame_risk] += 1
        if LEVEL_ORDER[frame_risk] > LEVEL_ORDER[max_risk_seen]:
            max_risk_seen = frame_risk
        cv2.rectangle(frame, (0, 0), (260, 40), COLORS[frame_risk], -1)
        cv2.putText(frame, f"RISK: {frame_risk}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

        writer.write(frame)
        cv2.imshow("SafeRoadAI - Risk analysis", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    writer.release()
    cv2.destroyAllWindows()

    processing_s = time.perf_counter() - processing_start
    end_to_end_fps = inference_frames / processing_s if processing_s > 0 else 0.0
    print(f"\n===== PERFORMANCE =====")
    print(f"Inference size: {INFERENCE_SIZE}px")
    print(f"Processed frames: {inference_frames}")
    print(f"End-to-end FPS: {end_to_end_fps:.1f}")
    print(f"Total processing time: {processing_s:.2f} s")
    if psutil is not None:
        process = psutil.Process()
        print(f"CPU usage: {psutil.cpu_percent(interval=None):.1f}%")
        print(f"RAM usage: {process.memory_info().rss / (1024 * 1024):.0f} MB")

    total = sum(frame_counts.values()) or 1
    print("\n===== RISK SUMMARY =====")
    for level in ("LOW", "MEDIUM", "HIGH"):
        n = frame_counts[level]
        print(f"{level:<7}: {n:>5} frames ({100 * n / total:.1f}%)")
    print(f"Highest risk level reached: {max_risk_seen}")
    print(f"Output video: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()