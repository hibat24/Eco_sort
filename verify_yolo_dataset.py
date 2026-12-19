
import os
from pathlib import Path

DATASET_DIR = Path("dataset/TACO_YOLO")

classes = {
    0: "Plastic",
    1: "Paper",
    2: "Cardboard",
    3: "Metal",
    4: "Glass",
    5: "Other"
}

errors = []
total_images = 0
total_labels = 0
class_counts = {i: 0 for i in classes}

for split in ["train", "val"]:

    images_dir = DATASET_DIR / "images" / split
    labels_dir = DATASET_DIR / "labels" / split

    images = list(images_dir.glob("*"))
    labels = list(labels_dir.glob("*.txt"))

    print(f"\n{split.upper()}")
    print("-" * 30)
    print("Images:", len(images))
    print("Label files:", len(labels))

    total_images += len(images)

    # Vérifier chaque image et son fichier label
    for image_path in images:

        label_path = labels_dir / (image_path.stem + ".txt")

        if not label_path.exists():
            errors.append(f"Missing label: {label_path}")
            continue

        with open(label_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        for line_number, line in enumerate(lines, start=1):

            values = line.strip().split()

            if len(values) != 5:
                errors.append(
                    f"Invalid format: {label_path}, line {line_number}"
                )
                continue

            try:
                class_id = int(values[0])
                coords = [float(x) for x in values[1:]]

                if class_id not in classes:
                    errors.append(f"Invalid class ID: {label_path}")
                    continue

                if not all(0 <= x <= 1 for x in coords):
                    errors.append(f"Coordinates outside [0,1]: {label_path}")
                    continue

                if coords[2] <= 0 or coords[3] <= 0:
                    errors.append(f"Invalid box dimensions: {label_path}")
                    continue

                class_counts[class_id] += 1
                total_labels += 1

            except ValueError:
                errors.append(f"Non-numeric values: {label_path}")

print("\nFINAL VERIFICATION")
print("=" * 40)

print("Total images:", total_images)
print("Total labels:", total_labels)

print("\nAnnotations per class:")

for class_id, name in classes.items():
    print(f"{name:15}: {class_counts[class_id]}")

print("\nErrors:", len(errors))

for error in errors[:20]:
    print(error)

if not errors:
    print("\nSUCCESS: Dataset structure and labels are valid!")
else:
    print("\nWARNING: Please inspect the errors.")
