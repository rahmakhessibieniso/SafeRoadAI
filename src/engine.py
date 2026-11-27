"""
SafeRoadAI - Detection and risk engine.

Give it one frame and its timestamp, get back the risk level and the objects.
No window, no sound, no video writing: drive and review modes handle that.
"""

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "yolo11n.pt"

# COCO classes: 0 person, 1 bicycle, 2 car, 3 motorcycle, 5 bus, 7 truck
CLASSES = [0, 1, 2, 3, 5, 7]
CONF = 0.35
REAL_HEIGHT_M = {0: 1.7, 1: 1.5, 2: 1.5, 3: 1.5, 5: 3.0, 7: 3.2}
CLASS_NAMES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

# Calibrate: f = (box_height_px * real_distance_m) / real_height_m ; ratio = f / frame_width
FOCAL_RATIO = 0.8

TTC_HIGH, TTC_MEDIUM = 2.0, 4.0          # seconds
DIST_HIGH, DIST_MEDIUM = 7.0, 15.0       # meters (inside the danger zone)
DIST_SIDE_MEDIUM = 5.0                   # meters (outside the danger zone)
MIN_CLOSING_SPEED = 0.5                  # m/s

SMOOTHING = 0.3
SPEED_WINDOW_S = 0.6
HISTORY_S = 2.0          # how much distance history is kept per track
TRACK_TIMEOUT_S = 2.0    # forget a track not seen for this long

LEVEL_ORDER = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}


@dataclass
class TrackedObject:
    track_id: int
    name: str
    box: tuple
    distance: float
    ttc: float | None
    in_zone: bool
    risk: str


@dataclass
class FrameResult:
    time: float
    level: str = "LOW"
    objects: list = field(default_factory=list)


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
    if distance < DIST_SIDE_MEDIUM:
        return "MEDIUM"
    return "LOW"


class RiskEngine:
    def __init__(self, model_path: Path = MODEL_PATH):
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        self.model = YOLO(str(model_path))
        self.smoothed: dict[int, float] = {}
        self.history: dict[int, deque] = {}     # id -> deque of (time, distance)

    def process(self, frame: np.ndarray, t: float) -> FrameResult:
        height, width = frame.shape[:2]
        zone = danger_zone(width, height)
        focal_px = FOCAL_RATIO * width

        self._forget_old_tracks(t)

        boxes = self.model.track(
            frame, tracker="bytetrack.yaml", classes=CLASSES, conf=CONF,
            persist=True, verbose=False,
        )[0].boxes

        out = FrameResult(time=t)
        if boxes is None or boxes.id is None:
            return out

        xyxy = boxes.xyxy.cpu().numpy()
        ids = boxes.id.cpu().numpy().astype(int)
        clss = boxes.cls.cpu().numpy().astype(int)

        for (x1, y1, x2, y2), track_id, cls_id in zip(xyxy, ids, clss):
            track_id, cls_id = int(track_id), int(cls_id)
            raw = estimate_distance(y2 - y1, cls_id, focal_px)
            prev = self.smoothed.get(track_id, raw)
            dist = SMOOTHING * raw + (1 - SMOOTHING) * prev
            self.smoothed[track_id] = dist

            hist = self.history.setdefault(track_id, deque())
            hist.append((t, dist))
            while t - hist[0][0] > HISTORY_S:
                hist.popleft()

            ttc = None
            old = [(ts, d) for ts, d in hist if t - ts >= SPEED_WINDOW_S]
            if old:
                ts, d_old = old[-1]
                closing = (d_old - dist) / (t - ts)
                if closing > MIN_CLOSING_SPEED:
                    ttc = float(dist / closing)

            foot = (float((x1 + x2) / 2), float(y2))
            in_zone = cv2.pointPolygonTest(zone, foot, False) >= 0
            risk = classify_risk(dist, ttc, in_zone)
            if LEVEL_ORDER[risk] > LEVEL_ORDER[out.level]:
                out.level = risk

            out.objects.append(TrackedObject(
                track_id, CLASS_NAMES.get(cls_id, str(cls_id)),
                (int(x1), int(y1), int(x2), int(y2)),
                float(dist), ttc, in_zone, risk,
            ))
        return out

    def _forget_old_tracks(self, t: float) -> None:
        stale = [i for i, h in self.history.items() if t - h[-1][0] > TRACK_TIMEOUT_S]
        for i in stale:
            del self.history[i]
            del self.smoothed[i]
