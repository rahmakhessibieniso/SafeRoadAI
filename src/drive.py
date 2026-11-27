"""
SafeRoadAI - Drive mode (Windows).

Full-screen color + sound. Experimental: never rely on it for braking.

    python src/drive.py                      # test with datasets/videos/road.mp4
    python src/drive.py --source 0           # live camera
    python src/drive.py --preview            # also show the video (passenger / testing)

Press Q or Esc to stop.
"""

import argparse
import math
import struct
import threading
import time
import wave
import winsound

import cv2
import numpy as np

from engine import ROOT, RiskEngine, danger_zone

VIDEO_PATH = ROOT / "datasets" / "videos" / "road.mp4"
SOUND_DIR = ROOT / "outputs" / "sounds"
WINDOW = "SafeRoadAI - Drive"

MEDIUM_COOLDOWN_S = 5.0  # minimum time between two soft tones
STALE_S = 1.0            # no new result for this long = system off
START_TIMEOUT_S = 60.0   # time allowed to load the model and open the source

BOX_COLORS = {"LOW": (80, 200, 80), "MEDIUM": (0, 165, 255), "HIGH": (0, 0, 255)}
COLORS = {               # BGR
    "LOW": (60, 140, 60),
    "MEDIUM": (0, 140, 255),
    "HIGH": (0, 0, 230),
    "OFF": (90, 90, 90),
    "STARTING": (90, 90, 90),
}


# --------------------------------------------------------------------------
# Sound
# --------------------------------------------------------------------------
def write_wav(path, parts, rate=22050):
    """parts = list of (frequency_hz, seconds, volume 0..1). 0 Hz = silence."""
    data = bytearray()
    for freq, seconds, volume in parts:
        n = int(rate * seconds)
        for i in range(n):
            fade = min(1.0, i / 200, (n - i) / 200)     # avoids clicks
            v = volume * fade * math.sin(2 * math.pi * freq * i / rate)
            data += struct.pack("<h", int(v * 32767))
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(bytes(data))


class Sounds:
    def __init__(self):
        SOUND_DIR.mkdir(parents=True, exist_ok=True)
        self.files = {k: SOUND_DIR / f"{k}.wav" for k in ("HIGH", "MEDIUM", "OFF")}
        write_wav(self.files["HIGH"], [(1500, 0.15, 0.9), (0, 0.08, 0)])
        write_wav(self.files["MEDIUM"], [(700, 0.2, 0.4)])
        write_wav(self.files["OFF"], [(400, 0.3, 0.7), (250, 0.3, 0.7), (0, 1.0, 0)])

    def play(self, name, loop=False):
        flags = winsound.SND_FILENAME | winsound.SND_ASYNC   # never blocks
        if loop:
            flags |= winsound.SND_LOOP
        winsound.PlaySound(str(self.files[name]), flags)

    def stop(self):
        winsound.PlaySound(None, 0)


# --------------------------------------------------------------------------
# Alert logic
# --------------------------------------------------------------------------
class AlertFilter:
    """Passes each frame's risk straight through, like risk_analysis.py."""

    def update(self, raw: str, t: float) -> str:
        return raw


# --------------------------------------------------------------------------
# Background workers
# --------------------------------------------------------------------------
class Pipeline:
    """
    Video file: every frame is analysed in order, like risk_analysis.py.
    Camera: only the newest frame is analysed, so alerts do not fall behind.
    """

    def __init__(self, source):
        self.source = source
        self.is_camera = isinstance(source, int)
        self.stop_event = threading.Event()
        self.new_frame = threading.Condition()
        self.latest = None           # (frame_number, frame, time)
        self.output = None           # (frame, FrameResult, wall_time)
        self.error = None
        self.finished = False

    def start(self):
        threading.Thread(target=self._analyse, daemon=True).start()

    def _read(self):
        cap = None
        try:
            cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open source: {self.source}")
            number = 0
            while not self.stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("Camera stopped sending frames")
                t = time.monotonic()
                number += 1
                with self.new_frame:
                    self.latest = (number, frame, t)
                    self.new_frame.notify()
        except Exception as e:
            self.error = str(e)
        finally:
            if cap is not None:
                cap.release()
            with self.new_frame:
                self.new_frame.notify()

    def _analyse_file(self, engine):
        cap = cv2.VideoCapture(str(self.source))
        try:
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open source: {self.source}")
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            start = time.monotonic()
            number = 0
            while not self.stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    self.finished = True
                    break
                t = number / fps
                number += 1
                result = engine.process(frame, t)
                # Never play faster than real time (slower is fine)
                self.stop_event.wait(max(0.0, start + t - time.monotonic()))
                self.output = (frame, result, time.monotonic())
        finally:
            cap.release()

    def _analyse(self):
        try:
            engine = RiskEngine()    # load the model before reading frames
            if not self.is_camera:
                self._analyse_file(engine)
                return
            threading.Thread(target=self._read, daemon=True).start()
            done = 0
            while not self.stop_event.is_set() and self.error is None:
                with self.new_frame:
                    self.new_frame.wait_for(
                        lambda: (self.latest and self.latest[0] != done)
                        or self.finished or self.error or self.stop_event.is_set(),
                        timeout=0.2,
                    )
                    item = self.latest
                if item is None or item[0] == done:
                    if self.finished:
                        break
                    continue
                done, frame, t = item
                result = engine.process(frame, t)
                self.output = (frame, result, time.monotonic())
        except Exception as e:
            self.error = str(e)


# --------------------------------------------------------------------------
# Screen
# --------------------------------------------------------------------------
def centered_text(img, text, y, scale, thickness):
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    cv2.putText(img, text, ((img.shape[1] - tw) // 2, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (255, 255, 255), thickness, cv2.LINE_AA)


def alert_screen(state, now):
    color = COLORS[state]
    if state == "HIGH" and int(now * 4) % 2:      # flash twice per second
        color = (0, 0, 90)
    img = np.full((720, 1280, 3), color, dtype=np.uint8)
    title = {"LOW": "OK", "MEDIUM": "CAUTION", "HIGH": "BRAKE",
             "OFF": "SYSTEM OFF", "STARTING": "STARTING..."}[state]
    centered_text(img, title, 400, 5.0 if state != "LOW" else 3.0, 10)
    if state == "OFF":
        centered_text(img, "No protection. Stop safely before checking.", 500, 1.2, 2)
    return img


def preview_screen(frame, result):
    """Same drawing as risk_analysis.py."""
    zone = danger_zone(frame.shape[1], frame.shape[0])
    overlay = frame.copy()
    cv2.fillPoly(overlay, [zone], (255, 200, 0))
    img = cv2.addWeighted(overlay, 0.15, frame, 0.85, 0)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for o in result.objects:
        x1, y1, x2, y2 = o.box
        color = BOX_COLORS[o.risk]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"#{o.track_id} {o.name} {o.distance:.0f}m"
        if o.ttc is not None:
            label += f" TTC {o.ttc:.1f}s"
        (tw, th), _ = cv2.getTextSize(label, font, 0.5, 1)
        y = max(y1, th + 6)
        cv2.rectangle(img, (x1, y - th - 6), (x1 + tw + 6, y), color, -1)
        cv2.putText(img, label, (x1 + 3, y - 4), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (260, 40), BOX_COLORS[result.level], -1)
    cv2.putText(img, f"RISK: {result.level}", (10, 28), font, 0.9,
                (255, 255, 255), 2, cv2.LINE_AA)
    return img


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=str(VIDEO_PATH),
                        help="camera number (0, 1...) or video file")
    parser.add_argument("--preview", action="store_true", help="also show the video")
    args = parser.parse_args()
    source = int(args.source) if args.source.isdigit() else args.source

    sounds = Sounds()
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    pipeline = Pipeline(source)
    pipeline.start()
    started = time.monotonic()
    alerts = AlertFilter()
    state = "STARTING"
    last_output = None
    last_soft_tone = -MEDIUM_COOLDOWN_S

    try:
        while True:
            now = time.monotonic()
            output = pipeline.output
            new_state = state

            if pipeline.finished and (output is None or now - output[2] > STALE_S):
                if pipeline.error is None and output is not None:
                    print("End of video.")
                    break
            if pipeline.error:
                new_state = "OFF"
            elif output is None:
                if now - started > START_TIMEOUT_S:
                    new_state = "OFF"
            elif now - output[2] > STALE_S:
                new_state = "OFF"
                alerts = AlertFilter()
            elif output is not last_output:
                last_output = output
                new_state = alerts.update(output[1].level, output[1].time)

            if new_state != state:
                sounds.stop()
                if new_state in ("HIGH", "OFF"):
                    sounds.play(new_state, loop=True)
                elif (new_state == "MEDIUM" and state == "LOW"
                        and now - last_soft_tone >= MEDIUM_COOLDOWN_S):
                    sounds.play("MEDIUM")
                    last_soft_tone = now
                if new_state == "OFF" and pipeline.error:
                    print("ERROR:", pipeline.error)
                state = new_state

            cv2.imshow(WINDOW, alert_screen(state, now))
            if args.preview and output is not None:
                cv2.imshow("Preview", preview_screen(output[0], output[1]))

            if cv2.waitKey(30) & 0xFF in (ord("q"), 27):
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        pipeline.stop_event.set()
        sounds.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
