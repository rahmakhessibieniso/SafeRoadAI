
import pandas as pd

# Charger les annotations
df = pd.read_csv(
    "../datasets/bdd100k/mot_labels.csv",
    low_memory=False
)

# 1. Afficher les différentes classes
print("\n===== CLASSES DISPONIBLES =====")
print(df["category"].value_counts())

# 2. Nombre d'objets différents
print("\nNombre de classes :")
print(df["category"].nunique())

# 3. Vérifier les images référencées
print("\n===== EXEMPLES D'IMAGES =====")
print(df["name"].head(10))

# 4. Vérifier les identifiants
print("\n===== IDENTIFIANTS =====")
print("Nombre d'IDs différents :", df["id"].nunique())

# 5. Vérifier les annotations manquantes
print("\n===== VALEURS MANQUANTES =====")
print(df.isnull().sum())

# 6. Vérifier les coordonnées
print("\n===== EXEMPLE DE BOUNDING BOX =====")
print(df[[
    "box2d.x1",
    "box2d.y1",
    "box2d.x2",
    "box2d.y2"
]].head())
