
from pathlib import Path
import shutil
import random

random.seed(42)

SOURCE_DATASETS = {
    "TrashNet": Path("dataset/TrashNet"),
    "RealWaste": Path("dataset/RealWaste/RealWaste")
}

OUTPUT = Path("dataset/Classification")

# Toutes les catégories sont normalisées en minuscules
CLASS_MAPPING = {
    "cardboard": "Cardboard",
    "glass": "Glass",
    "metal": "Metal",
    "paper": "Paper",
    "plastic": "Plastic",
    "trash": "Other",
    "food organics": "Organic",
    "vegetation": "Organic",
    "miscellaneous trash": "Other",
    "textile trash": "Textile",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Supprimer l'ancien résultat pour éviter les doublons
if OUTPUT.exists():
    shutil.rmtree(OUTPUT)

# Créer les dossiers
classes = sorted(set(CLASS_MAPPING.values()))

for split in ["train", "val"]:
    for class_name in classes:
        (OUTPUT / split / class_name).mkdir(
            parents=True,
            exist_ok=True
        )

counts = {}

for dataset_name, dataset_path in SOURCE_DATASETS.items():

    print(f"\nTraitement de {dataset_name}...")

    if not dataset_path.exists():
        print(f"ERREUR : dossier introuvable : {dataset_path}")
        continue

    for class_folder in dataset_path.iterdir():

        if not class_folder.is_dir():
            continue

        original_class = class_folder.name
        normalized_class = original_class.strip().casefold()

        final_class = CLASS_MAPPING.get(normalized_class)

        if final_class is None:
            print(f"Catégorie ignorée : {original_class}")
            continue

        images = [
            f for f in class_folder.rglob("*")
            if f.is_file()
            and f.suffix.lower() in IMAGE_EXTENSIONS
        ]

        random.shuffle(images)

        split_index = int(len(images) * 0.8)

        train_images = images[:split_index]
        val_images = images[split_index:]

        for split, image_list in [
            ("train", train_images),
            ("val", val_images)
        ]:

            destination = OUTPUT / split / final_class

            for index, image_path in enumerate(image_list):

                new_name = (
                    f"{dataset_name}_{index}_"
                    f"{image_path.name}"
                )

                shutil.copy2(
                    image_path,
                    destination / new_name
                )

                key = (split, final_class)
                counts[key] = counts.get(key, 0) + 1

print("\n========== RÉSULTAT FINAL ==========")

for class_name in classes:

    train_count = counts.get(("train", class_name), 0)
    val_count = counts.get(("val", class_name), 0)

    print(
        f"{class_name}: "
        f"Train={train_count}, "
        f"Validation={val_count}, "
        f"Total={train_count + val_count}"
    )

print("\nDataset créé dans :", OUTPUT)
