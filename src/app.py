"""
SafeRoadAI - Web app (runs only on your computer, no internet needed).

    python src/app.py

Needs engine.py, drive.py and web/index.html next to this file.
Experimental: never rely on it for braking.
"""

import json
import re
import threading
import time
import uuid
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

from drive import (START_TIMEOUT_S, STALE_S, VIDEO_PATH, AlertFilter, Pipeline,
                   preview_screen)
from engine import LEVEL_ORDER, ROOT

PORT = 8000
SRC = Path(__file__).resolve().parent
# Accept the page in src/web/ or directly in src/
PAGES = (SRC / "web" / "index.html", SRC / "index.html")
HISTORY_DIR = ROOT / "outputs" / "history"
EVENTS_FILE = HISTORY_DIR / "events.json"


class History:
    """Saves one record and one snapshot for each medium or high alert."""

    def __init__(self):
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        try:
            self.events = json.loads(EVENTS_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.events = []

    def add(self, event, image):
        with self.lock:
            if image is not None:
                cv2.imwrite(str(HISTORY_DIR / f"{event['id']}.jpg"), image)
            self.events.append(event)
            self._save()

    def clear(self):
        with self.lock:
            for e in self.events:
                (HISTORY_DIR / f"{e['id']}.jpg").unlink(missing_ok=True)
            self.events = []
            self._save()

    def all(self):
        with self.lock:
            return list(reversed(self.events))

    def _save(self):
        tmp = EVENTS_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.events), encoding="utf-8")
        tmp.replace(EVENTS_FILE)


class Session:
    """One monitoring run: from Start to Stop."""

    def __init__(self, source, history):
        self.pipeline = Pipeline(source)
        self.history = history
        self.alerts = AlertFilter()
        self.state = "STARTING"
        self.objects = []
        self.event = None
        self.snapshot = None
        self.last_risk = 0.0
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.pipeline.start()
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.pipeline.stop_event.set()
        self.thread.join(timeout=2)

    def _run(self):
        started = time.monotonic()
        last = None
        try:
            while not self.stop_event.is_set():
                now = time.monotonic()
                p = self.pipeline
                output = p.output
                if p.error:
                    self.state = "OFF"
                elif p.finished and (output is None or now - output[2] > STALE_S):
                    self.state = "ENDED" if output else "OFF"
                    break
                elif output is None:
                    if now - started > START_TIMEOUT_S:
                        self.state = "OFF"
                elif now - output[2] > STALE_S:
                    self.state = "OFF"
                    self.alerts = AlertFilter()
                    self.objects = []
                elif output is not last:
                    last = output
                    frame, result, _ = output
                    self.state = self.alerts.update(result.level, result.time)
                    self.objects = result.objects
                    self._record(frame, result)
                if self.state == "OFF":
                    self.objects = []
                    self._close_event()
                time.sleep(0.02)
        except Exception as e:
            self.pipeline.error = str(e)
            self.state = "OFF"
        finally:
            self._close_event()

    def _record(self, frame, result):
        if self.state == "LOW":
            # Group flickering detections: close only after 1 s of low risk
            if self.event and result.time - self.last_risk > 1.0:
                self._close_event()
            return
        self.last_risk = result.time
        if self.event is None:
            self.event = {
                "id": uuid.uuid4().hex, "when": datetime.now().isoformat(timespec="seconds"),
                "level": self.state, "object": None, "distance": None, "ttc": None,
                "start": result.time, "duration": 0,
            }
            self.snapshot = None
        e = self.event
        e["duration"] = round(result.time - e["start"], 1)
        risky = [o for o in result.objects if o.risk != "LOW"]
        if not risky:
            return
        worst = max(risky, key=lambda o: (LEVEL_ORDER[o.risk], -o.distance))
        higher = LEVEL_ORDER[self.state] > LEVEL_ORDER[e["level"]]
        closer = e["distance"] is None or worst.distance < e["distance"]
        if higher:
            e["level"] = self.state
        if higher or closer:
            e["object"] = worst.name
            self.snapshot = preview_screen(frame, result)
        if closer:
            e["distance"] = round(worst.distance, 1)
        ttcs = [o.ttc for o in risky if o.ttc is not None]
        if ttcs:
            low = round(min(ttcs), 1)
            e["ttc"] = low if e["ttc"] is None else min(low, e["ttc"])

    def _close_event(self):
        if self.event is not None:
            self.event.pop("start")
            self.history.add(self.event, self.snapshot)
            self.event = None

    def status(self):
        objects = sorted(self.objects, key=lambda o: (-LEVEL_ORDER[o.risk], o.distance))
        return {
            "state": self.state,
            "error": self.pipeline.error,
            "objects": [
                {"id": o.track_id, "name": o.name, "distance": round(o.distance, 1),
                 "ttc": None if o.ttc is None else round(o.ttc, 1), "risk": o.risk}
                for o in objects[:4]
            ],
        }


history = History()
session = None
control = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _local(self):
        # Refuse requests that were not addressed to this computer
        return self.headers.get("Host") in (f"127.0.0.1:{PORT}", f"localhost:{PORT}")

    def _send(self, body, kind="application/json", code=200):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self._local():
            return self._send({}, code=403)
        path = self.path.split("?")[0]
        if path == "/":
            page = next((p for p in PAGES if p.is_file()), None)
            if page is None:
                return self._send(b"index.html is missing", "text/plain", code=500)
            return self._send(page.read_bytes(), "text/html; charset=utf-8")
        if path == "/api/status":
            s = session
            return self._send(s.status() if s else {"state": "IDLE", "objects": []})
        if path == "/api/history":
            return self._send(history.all())
        if path == "/video":
            return self._video()
        m = re.fullmatch(r"/snapshot/([0-9a-f]{32})\.jpg", path)
        if m and (HISTORY_DIR / f"{m[1]}.jpg").exists():
            return self._send((HISTORY_DIR / f"{m[1]}.jpg").read_bytes(), "image/jpeg")
        self._send({}, code=404)

    def do_POST(self):
        global session
        # The custom header stops other websites from controlling the app
        if not self._local() or self.headers.get("X-SafeRoad") != "1":
            return self._send({}, code=403)
        length = int(self.headers.get("Content-Length") or 0)
        data = json.loads(self.rfile.read(length) or b"{}")
        with control:
            if self.path == "/api/start":
                if session:
                    session.stop()
                text = str(data.get("source", "")).strip()
                source = int(text) if text.isdigit() else (text or str(VIDEO_PATH))
                session = Session(source, history)
                session.start()
            elif self.path == "/api/stop":
                if session:
                    session.stop()
                    session = None
            elif self.path == "/api/clear":
                history.clear()
            else:
                return self._send({}, code=404)
        self._send({"ok": True})

    def _video(self):
        s = session
        if s is None:
            return self._send({}, code=404)
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        last = None
        try:
            while s is session and not s.stop_event.is_set() and s.thread.is_alive():
                output = s.pipeline.output
                if output is not None and output is not last:
                    last = output
                    img = preview_screen(output[0], output[1])
                    jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                time.sleep(0.07)
        except OSError:
            pass


def main():
    if not any(p.is_file() for p in PAGES):
        raise SystemExit(f"index.html not found. Put it here: {PAGES[0]}")
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    url = f"http://127.0.0.1:{PORT}"
    print(f"SafeRoadAI is running at {url}  (Ctrl+C to quit)")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if session:
            session.stop()


if __name__ == "__main__":
    main()
