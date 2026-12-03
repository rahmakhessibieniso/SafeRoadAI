import streamlit as st
import cv2
import time
import tempfile
import av
import numpy as np
import os
import threading
import queue
import torch

try:
    import psutil
except ImportError:
    psutil = None

from pathlib import Path
from collections import defaultdict, deque
from ultralytics import YOLO
from streamlit_webrtc import webrtc_streamer, WebRtcMode, VideoProcessorBase

from alerts import VoiceAlerts, get_alert_message

from src.risk_analysis import (
    MODEL_PATH,
    CLASSES,
    CONF,
    FOCAL_RATIO,
    CLASS_NAMES,
    danger_zone,
    estimate_distance,
    classify_risk,
    draw_label
)


# =====================================================
# CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="SafeRoad AI",
    page_icon="🚦",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "yolo11n.pt"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

if not MODEL_FILE.exists():
    st.error("Le modèle yolo11n.pt est introuvable dans le dossier principal.")
    st.stop()


def get_cpu_thread_count():
    cpu_count = os.cpu_count() or 1
    return max(1, min(8, cpu_count))


torch.set_num_threads(get_cpu_thread_count())


def get_inference_size():
    try:
        value = int(os.getenv("SAFERoad_INFERENCE_SIZE", "320"))
    except ValueError:
        value = 320
    return value if value in (320, 480, 640) else 320


def get_frame_skip():
    try:
        value = int(os.getenv("SAFERoad_FRAME_SKIP", "1"))
    except ValueError:
        value = 1
    return max(1, value)


# =====================================================
# SESSION STATE
# =====================================================

# =====================================================
# SESSION STATE
# =====================================================

if "voice" not in st.session_state:
    st.session_state["voice"] = VoiceAlerts(cooldown=5)

if "stats" not in st.session_state:
    st.session_state["stats"] = {
        "LOW": 0,
        "MEDIUM": 0,
        "HIGH": 0
    }


# =====================================================
# PROCESSING CLASS
# =====================================================

class RoadProcessor:

    def __init__(self, inference_size=None, frame_skip=None):
        self.model = YOLO(str(MODEL_FILE))
        self.history = defaultdict(lambda: deque(maxlen=15))
        self.last_alerts = set()
        self.inference_size = inference_size or get_inference_size()
        self.frame_skip = frame_skip or get_frame_skip()
        self._frame_index = 0
        self._cache_key = None
        self._zone = None
        self._focal_px = None
        self._last_detections = []
        self._last_inference_video_time = None
        self.inference_count = 0
        self.inference_time_s = 0.0

    def reset(self):
        self.history.clear()
        self.last_alerts.clear()
        self._frame_index = 0
        self._last_detections = []
        self._last_inference_video_time = None
        self.inference_count = 0
        self.inference_time_s = 0.0

    def _cache_geometry(self, width, height):
        key = (width, height)
        if key != self._cache_key:
            self._cache_key = key
            self._zone = danger_zone(width, height)
            self._focal_px = width * FOCAL_RATIO

    def process(self, frame, frame_time=None, stale_ttl=0.0):
        height, width = frame.shape[:2]
        self._cache_geometry(width, height)
        zone = self._zone
        focal_px = self._focal_px

        cv2.polylines(
            frame,
            [zone.astype(np.int32)],
            True,
            (0, 165, 255),
            2
        )

        now = time.time() if frame_time is None else frame_time
        should_infer = (
            self._frame_index == 0
            or self.frame_skip == 1
            or self._frame_index % self.frame_skip == 0
        )

        detections = None
        if should_infer:
            inference_start = time.perf_counter()
            with torch.inference_mode():
                results = self.model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=CLASSES,
                    conf=CONF,
                    imgsz=self.inference_size,
                    verbose=False
                )
            self.inference_time_s += time.perf_counter() - inference_start
            self.inference_count += 1

            detections = []
            for result in results:
                boxes = result.boxes
                if boxes is None:
                    continue

                for box in boxes:
                    cls_id = int(box.cls[0].item())
                    confidence = float(box.conf[0].item())
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    track_id = int(box.id[0].item()) if box.id is not None else None
                    class_name = CLASS_NAMES.get(
                        cls_id,
                        result.names.get(cls_id, "objet")
                    )
                    detections.append(
                        (cls_id, confidence, x1, y1, x2, y2, track_id, class_name)
                    )

            self._last_detections = detections
            self._last_inference_video_time = now
        else:
            if stale_ttl <= 0:
                stale_ttl = 1.0 / 30.0
            last_time = self._last_inference_video_time
            if last_time is None or abs(now - last_time) <= stale_ttl:
                detections = self._last_detections
            else:
                detections = []

        highest_risk = "LOW"
        current_alerts = []

        for cls_id, confidence, x1, y1, x2, y2, track_id, class_name in detections or []:
            box_height = max(y2 - y1, 1)
            distance = estimate_distance(box_height, cls_id, focal_px)
            foot_x = (x1 + x2) // 2
            foot_y = y2
            in_zone = (
                cv2.pointPolygonTest(
                    zone.astype(np.float32),
                    (float(foot_x), float(foot_y)),
                    False
                ) >= 0
            )

            ttc = None
            if track_id is not None:
                self.history[track_id].append((now, distance))
                history = self.history[track_id]
                if len(history) >= 2:
                    old_time, old_distance = history[0]
                    elapsed = now - old_time
                    if elapsed > 0:
                        closing_speed = (old_distance - distance) / elapsed
                        if closing_speed > 0.5:
                            ttc = distance / closing_speed

            risk = classify_risk(distance, ttc, in_zone)

            if risk == "HIGH":
                color = (0, 0, 255)
            elif risk == "MEDIUM":
                color = (0, 165, 255)
            else:
                color = (0, 200, 0)

            if risk == "HIGH":
                highest_risk = "HIGH"
            elif risk == "MEDIUM" and highest_risk != "HIGH":
                highest_risk = "MEDIUM"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = (
                f"{class_name} | {confidence:.2f} | "
                f"{distance:.1f} m | {risk}"
            )
            if track_id is not None:
                label = f"ID {track_id} | " + label
            draw_label(frame, label, x1, max(y1 - 10, 20), color)

            if risk in ("MEDIUM", "HIGH"):
                message = get_alert_message(risk, class_name, ttc)
                if message:
                    current_alerts.append((risk, message))

        self._frame_index += 1
        return frame, highest_risk, current_alerts


# =====================================================
# LIVE WEBCAM PROCESSOR
# =====================================================

class LiveProcessor(VideoProcessorBase):

    def __init__(self, voice):
        self.processor = RoadProcessor()
        self.voice = voice
        self._latest_frames = queue.Queue(maxsize=1)
        self._latest_outputs = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._worker = threading.Thread(
            target=self._worker_loop,
            name="saferoad-live-inference",
            daemon=True
        )
        self._worker.start()

    def _replace_latest(self, target_queue, item):
        try:
            target_queue.put_nowait(item)
        except queue.Full:
            try:
                target_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                target_queue.put_nowait(item)
            except queue.Full:
                pass

    def _worker_loop(self):
        while not self._stop_event.is_set():
            try:
                av_frame = self._latest_frames.get(timeout=0.05)
            except queue.Empty:
                continue

            image = av_frame.to_ndarray(format="bgr24")
            output, _risk, alerts = self.processor.process(
                image,
                frame_time=time.monotonic(),
                stale_ttl=0.20
            )
            for level, message in alerts:
                self.voice.announce(level, message)

            video_frame = av.VideoFrame.from_ndarray(output, format="bgr24")
            self._replace_latest(self._latest_outputs, video_frame)

    def recv(self, frame):
        self._replace_latest(self._latest_frames, frame)
        try:
            return self._latest_outputs.get(timeout=0.05)
        except queue.Empty:
            return frame

    def stop(self):
        self._stop_event.set()
        if self._worker.is_alive():
            self._worker.join(timeout=1.0)

    def on_ended(self):
        self.stop()


# =====================================================
# SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("🚦 SafeRoad AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Video Analysis",
        "Live Webcam",
        "About"
    ]
)


# =====================================================
# DASHBOARD
# =====================================================

if page == "Dashboard":

    st.title("🚦 SafeRoad AI Dashboard")

    st.write(
        "Intelligent road danger detection using "
        "YOLO11, ByteTrack and risk analysis."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "LOW",
        st.session_state.stats["LOW"]
    )

    col2.metric(
        "MEDIUM",
        st.session_state.stats["MEDIUM"]
    )

    col3.metric(
        "HIGH",
        st.session_state.stats["HIGH"]
    )

    st.info(
        "Choisissez Video Analysis pour analyser une vidéo "
        "ou Live Webcam pour utiliser votre caméra."
    )


# =====================================================
# VIDEO ANALYSIS
# =====================================================

elif page == "Video Analysis":

    st.title("🎥 Video Analysis")

    uploaded_file = st.file_uploader(
        "Importer une vidéo",
        type=["mp4", "avi", "mov", "mkv"]
    )

    if uploaded_file is not None:

        st.info("L'analyse démarre automatiquement dès la fin du transfert.")
        video_id = uploaded_file.file_id

        if st.session_state.get("video_analysis_id") != video_id:
            st.session_state["video_analysis_id"] = video_id
            st.session_state["video_analysis_output"] = None
            temp_path = None
            cap = None
            writer = None

            try:
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=Path(uploaded_file.name).suffix or ".mp4"
                ) as temp:

                    temp.write(uploaded_file.getbuffer())
                    temp_path = temp.name

                cap = cv2.VideoCapture(temp_path)

                if not cap.isOpened():
                    raise RuntimeError("Impossible d'ouvrir cette vidéo.")

                processor = RoadProcessor()

                video_display = st.empty()
                progress = st.progress(0.0)
                status = st.empty()

                total_frames = int(
                    cap.get(cv2.CAP_PROP_FRAME_COUNT)
                )

                frame_count = 0

                output_path = OUTPUT_DIR / "saferoad_output.mp4"

                fps = cap.get(cv2.CAP_PROP_FPS)
                if not fps or fps <= 0:
                    fps = 25.0

                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

                writer = cv2.VideoWriter(
                    str(output_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (width, height)
                )

                if not writer.isOpened():
                    raise RuntimeError("Impossible de créer la vidéo analysée.")

                processing_start = time.perf_counter()
                stale_ttl = 1.0 / fps

                while cap.isOpened():

                    success, frame = cap.read()

                    if not success:
                        break

                    frame_time = frame_count / fps
                    output, risk, alerts = processor.process(
                        frame,
                        frame_time=frame_time,
                        stale_ttl=stale_ttl
                    )

                    for level, message in alerts:
                        st.session_state.voice.announce(
                            level,
                            message
                        )

                    writer.write(output)

                    frame_count += 1

                    if frame_count % 5 == 0 or frame_count == total_frames:
                        rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
                        video_display.image(
                            rgb,
                            channels="RGB",
                            use_container_width=True
                        )
                        if total_frames > 0:
                            progress.progress(
                                min(frame_count / total_frames, 1.0)
                            )
                        status.write(
                            f"Frames analysées : {frame_count} / {total_frames}"
                        )

                if frame_count > 0:
                    rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
                    video_display.image(
                        rgb,
                        channels="RGB",
                        use_container_width=True
                    )
                    if total_frames > 0:
                        progress.progress(1.0)

                st.session_state["video_analysis_output"] = str(output_path)
                total_processing_s = time.perf_counter() - processing_start
                end_to_end_fps = frame_count / total_processing_s if total_processing_s > 0 else 0.0
                inference_fps = (
                    processor.inference_count / processor.inference_time_s
                    if processor.inference_count and processor.inference_time_s > 0
                    else 0.0
                )
                mean_inference_ms = (
                    processor.inference_time_s * 1000.0 / processor.inference_count
                    if processor.inference_count
                    else 0.0
                )

                resource_text = ""
                if psutil is not None:
                    process = psutil.Process()
                    cpu_percent = psutil.cpu_percent(interval=None)
                    ram_mb = process.memory_info().rss / (1024 * 1024)
                    resource_text = f" | CPU: {cpu_percent:.1f}% | RAM: {ram_mb:.0f} MB"

                status.success(
                    f"Analyse terminée : {frame_count} frames. "
                    f"Traitement: {end_to_end_fps:.1f} FPS | "
                    f"Inférence: {inference_fps:.1f} FPS | "
                    f"Inférence moyenne: {mean_inference_ms:.1f} ms/frame | "
                    f"Temps total: {total_processing_s:.2f} s"
                    f"{resource_text}"
                )

            except Exception as error:
                st.session_state["video_analysis_id"] = None
                st.error(f"Erreur pendant l'analyse : {error}")

            finally:
                if cap is not None:
                    cap.release()
                if writer is not None:
                    writer.release()
                if temp_path and Path(temp_path).exists():
                    Path(temp_path).unlink()

        output_path = st.session_state.get("video_analysis_output")
        if output_path and Path(output_path).exists():
            st.video(output_path)

            with open(output_path, "rb") as video_file:
                st.download_button(
                    "⬇️ Télécharger la vidéo analysée",
                    data=video_file,
                    file_name="saferoad_output.mp4",
                    mime="video/mp4"
                )

# =====================================================
# LIVE WEBCAM
# =====================================================
# LIVE WEBCAM
# =====================================================

elif page == "Live Webcam":

    st.title("📹 Live Road Monitoring")

    st.warning(
        "Autorisez l'accès à la caméra lorsque votre navigateur le demande."
    )

    # Récupérer VoiceAlerts dans le thread principal
    voice = st.session_state["voice"]

    webrtc_streamer(
        key="saferoad-webcam",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=lambda: LiveProcessor(voice),
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=True
    )


# =====================================================
# ABOUT
# =====================================================

elif page == "About":

    st.title("ℹ️ About SafeRoad AI")

    st.markdown("""
    ### SafeRoad AI

    SafeRoad AI est un système intelligent de surveillance
    routière qui utilise la vision par ordinateur.

    **Technologies :**
    - YOLO11 : détection des objets.
    - ByteTrack : suivi des objets.
    - OpenCV : traitement vidéo.
    - Streamlit : interface utilisateur.
    - Risk Analysis : estimation du niveau de danger.
    - pyttsx3 : alertes vocales en français.

    **Objectif :** détecter les situations routières dangereuses
    et avertir l'utilisateur.
    """)