
from ultralytics import YOLO
import os
import torch

cpu_count = os.cpu_count() or 1
torch.set_num_threads(max(1, min(8, cpu_count)))

try:
    inference_size = int(os.getenv("SAFERoad_INFERENCE_SIZE", "320"))
except ValueError:
    inference_size = 320
if inference_size not in (320, 480, 640):
    inference_size = 320

model = YOLO("yolo11n.pt")

with torch.inference_mode():
    results = model.predict(
        source="datasets/videos/road.mp4",
        conf=0.35,
        imgsz=inference_size,
        stream=True,
        show=True,
        save=True,
        verbose=False
    )
    for _ in results:
        pass

print("Analyse de la vidéo terminée !")

