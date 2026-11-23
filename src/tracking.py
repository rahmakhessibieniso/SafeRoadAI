
from ultralytics import YOLO

model = YOLO("yolo11n.pt")

results = model.track(
    source="datasets/videos/road.mp4",
    tracker="bytetrack.yaml",
    classes=[0, 2, 3, 5, 7],
    conf=0.35,
    show=True,
    save=True
)

print("Suivi des objets terminé !")