
import torch
import torch.nn as nn
from torchvision import models
from pathlib import Path

# Chemin du modèle
MODEL_PATH = Path("weights/mobilenetv3_best.pth")

# Charger le checkpoint
checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=True
)

# Récupérer les classes
classes = checkpoint["classes"]
num_classes = len(classes)

# Recréer la même architecture
model = models.mobilenet_v3_small(weights=None)

model.classifier[3] = nn.Linear(
    model.classifier[3].in_features,
    num_classes
)

# Charger les poids entraînés
model.load_state_dict(checkpoint["model_state_dict"])

model.eval()

print("MobileNetV3 chargé avec succès !")
print("Nombre de classes :", num_classes)
print("Classes :", classes)
print("Meilleure accuracy :", checkpoint["best_accuracy"] * 100, "%")
