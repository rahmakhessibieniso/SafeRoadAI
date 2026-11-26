
from ultralytics import YOLO

model = YOLO("yolo11n.pt")

results = model.predict(
    source="datasets/videos/road.mp4",
    conf=0.35,
    show=True,
    save=True
)

print("Analyse de la vidéo terminée !")

