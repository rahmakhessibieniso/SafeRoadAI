
import pandas as pd

# Charger le dataset
df = pd.read_csv(
    "datasets/bdd100k/mot_labels.csv",
    low_memory=False
)

# Afficher les premières lignes
print("Premières lignes :")
print(df.head())

# Afficher les colonnes
print("\nColonnes :")
print(df.columns.tolist())

# Afficher les dimensions
print("\nDimensions :")
print(df.shape)

# Afficher les informations générales
print("\nInformations :")
df.info()
