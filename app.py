import streamlit as st
import cv2
import time
import tempfile
import av
import numpy as np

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

    def __init__(self):
        self.model = YOLO(str(MODEL_FILE))
        self.history = defaultdict(lambda: deque(maxlen=15))
        self.last_alerts = set()

    def process(self, frame):

        height, width = frame.shape[:2]
        focal_px = width * FOCAL_RATIO

        zone = danger_zone(width, height)

        # Dessiner la zone de danger
        cv2.polylines(
            frame,
            [zone.astype(np.int32)],
            True,
            (0, 165, 255),
            2
        )

        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=CLASSES,
            conf=CONF,
            verbose=False
        )

        highest_risk = "LOW"
        current_alerts = []

        for result in results:

            boxes = result.boxes

            if boxes is None:
                continue

            for box in boxes:

                cls_id = int(box.cls[0])
                confidence = float(box.conf[0])

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                track_id = (
                    int(box.id[0])
                    if box.id is not None
                    else None
                )

                class_name = CLASS_NAMES.get(
                    cls_id,
                    result.names.get(cls_id, "objet")
                )

                box_height = max(y2 - y1, 1)

                distance = estimate_distance(
                    box_height,
                    cls_id,
                    focal_px
                )

                # Position des pieds de l'objet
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

                    now = time.time()

                    self.history[track_id].append(
                        (now, distance)
                    )

                    history = self.history[track_id]

                    if len(history) >= 2:

                        old_time, old_distance = history[0]
                        elapsed = now - old_time

                        if elapsed > 0:
                            closing_speed = (
                                old_distance - distance
                            ) / elapsed

                            if closing_speed > 0.5:
                                ttc = distance / closing_speed

                risk = classify_risk(
                    distance,
                    ttc,
                    in_zone
                )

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

                # Bounding box
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                label = (
                    f"{class_name} | {confidence:.2f} | "
                    f"{distance:.1f} m | {risk}"
                )

                if track_id is not None:
                    label = f"ID {track_id} | " + label

                draw_label(
                    frame,
                    label,
                    x1,
                    max(y1 - 10, 20),
                    color
                )

                # Préparer l'alerte vocale
                if risk in ("MEDIUM", "HIGH"):

                    message = get_alert_message(
                        risk,
                        class_name,
                        ttc
                    )

                    if message:
                        current_alerts.append(
                            (risk, message)
                        )

        return frame, highest_risk, current_alerts


# =====================================================
# LIVE WEBCAM PROCESSOR
# =====================================================

class LiveProcessor(VideoProcessorBase):

    def __init__(self, voice):
        self.processor = RoadProcessor()
        self.voice = voice

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        output, risk, alerts = self.processor.process(image)

        for level, message in alerts:
            self.voice.announce(level, message)

        return av.VideoFrame.from_ndarray(
            output,
            format="bgr24"
        )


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

        st.video(uploaded_file)

        if st.button("▶️ Start Analysis"):

            temp_path = None

            try:
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4"
                ) as temp:

                    temp.write(uploaded_file.getvalue())
                    temp_path = temp.name

                cap = cv2.VideoCapture(temp_path)

                if not cap.isOpened():
                    st.error("Impossible d'ouvrir cette vidéo.")
                    st.stop()

                processor = RoadProcessor()

                video_display = st.empty()
                progress = st.progress(0)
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

                while cap.isOpened():

                    success, frame = cap.read()

                    if not success:
                        break

                    output, risk, alerts = processor.process(frame)

                    for level, message in alerts:
                        st.session_state.voice.announce(
                            level,
                            message
                        )

                    writer.write(output)

                    # Affichage de l'image
                    rgb = cv2.cvtColor(
                        output,
                        cv2.COLOR_BGR2RGB
                    )

                    video_display.image(
                        rgb,
                        channels="RGB",
                        use_container_width=True
                    )

                    frame_count += 1

                    if total_frames > 0:
                        progress.progress(
                            min(frame_count / total_frames, 1.0)
                        )

                    status.write(
                        f"Frames analysées : {frame_count} / {total_frames}"
                    )

                cap.release()
                writer.release()

                st.success("Analyse terminée !")

                st.video(str(output_path))

                with open(output_path, "rb") as video_file:
                    st.download_button(
                        "⬇️ Télécharger la vidéo analysée",
                        data=video_file,
                        file_name="saferoad_output.mp4",
                        mime="video/mp4"
                    )

            except Exception as error:
                st.error(f"Erreur pendant l'analyse : {error}")

            finally:
                if temp_path and Path(temp_path).exists():
                    Path(temp_path).unlink()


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