
import argparse
import os
import json
import random
import shutil
from collections import defaultdict
from PIL import Image, ImageOps

# ==========================================
# 1. CONFIGURATION
# ==========================================

TACO_DIR = "dataset/TACO/data"
JSON_PATH = os.path.join(TACO_DIR, "annotations.json")

OUTPUT_DIR = "dataset/TACO_YOLO"

TRAIN_RATIO = 0.80
RANDOM_SEED = 42

# ==========================================
# 2. CLASSES ECOSORT AI
# ==========================================

class_mapping = {
    "Plastic": [
        "Other plastic bottle",
        "Clear plastic bottle",
        "Plastic bottle cap",
        "Other plastic cup",
        "Disposable plastic cup",
        "Foam cup",
        "Plastic lid",
        "Other plastic",
        "Plastic film",
        "Six pack rings",
        "Garbage bag",
        "Other plastic wrapper",
        "Single-use carrier bag",
        "Polypropylene bag",
        "Crisp packet",
        "Spread tub",
        "Tupperware",
        "Disposable food container",
        "Foam food container",
        "Other plastic container",
        "Plastic glooves",
        "Plastic utensils",
        "Squeezable tube",
        "Plastic straw",
        "Styrofoam piece"
    ],

    "Paper": [
        "Magazine paper",
        "Tissues",
        "Wrapping paper",
        "Normal paper",
        "Paper bag",
        "Plastified paper bag",
        "Paper cup",
        "Paper straw"
    ],

    "Cardboard": [
        "Toilet tube",
        "Other carton",
        "Egg carton",
        "Drink carton",
        "Corrugated carton",
        "Meal carton",
        "Pizza box"
    ],

    "Metal": [
        "Aluminium foil",
        "Metal bottle cap",
        "Food Can",
        "Aerosol",
        "Drink can",
        "Metal lid",
        "Pop tab",
        "Scrap metal"
    ],

    "Glass": [
        "Glass bottle",
        "Broken glass",
        "Glass cup",
        "Glass jar"
    ],

    "Other": [
        "Battery",
        "Aluminium blister pack",
        "Carded blister pack",
        "Rope & strings",
        "Shoe",
        "Cigarette"
    ],

    "Organic": [
        "Food waste"
    ]
}

parser = argparse.ArgumentParser(
    description="Convert TACO COCO annotations to YOLO format."
)
parser.add_argument(
    "--single-class",
    action="store_true",
    help="Export all trash (including Unlabeled litter) as a single 'Waste' class."
)
parser.add_argument(
    "--output-dir",
    default=OUTPUT_DIR,
    help="Output directory for the YOLO dataset."
)
args = parser.parse_args()
OUTPUT_DIR = args.output_dir
SINGLE_CLASS = args.single_class

if SINGLE_CLASS:
    class_mapping = {
        "Waste": [
            name for names in class_mapping.values() for name in names
        ] + ["Unlabeled litter"]
    }

CLASS_NAMES = list(class_mapping.keys())

# ==========================================
# 3. CHARGER LES ANNOTATIONS COCO
# ==========================================

with open(JSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

print("TACO TO YOLO CONVERSION")
print("=" * 45)

# category_id COCO -> class_id YOLO
category_to_class = {}

for category in data["categories"]:
    category_name = category["name"]

    for class_id, class_name in enumerate(CLASS_NAMES):
        if category_name in class_mapping[class_name]:
            category_to_class[category["id"]] = class_id
            break

print("Classes:", CLASS_NAMES)
print("Mapped TACO categories:", len(category_to_class))

# ==========================================
# 4. ORGANISER LES ANNOTATIONS PAR IMAGE
# ==========================================

annotations_by_image = defaultdict(list)

for ann in data["annotations"]:

    category_id = ann["category_id"]

    # Ignorer les catégories non sélectionnées
    if category_id not in category_to_class:
        continue

    annotations_by_image[ann["image_id"]].append(ann)

# ==========================================
# 5. PREPARER LES IMAGES
# ==========================================

images_with_objects = []

for img in data["images"]:

    image_id = img["id"]
    image_path = os.path.join(TACO_DIR, img["file_name"])

    # Vérifier l'existence de l'image
    if not os.path.exists(image_path):
        print("Image missing:", image_path)
        continue

    # Garder seulement les images contenant
    # au moins un objet de nos 6 classes
    if annotations_by_image[image_id]:
        images_with_objects.append(img)

print("Images containing selected classes:",
      len(images_with_objects))

# ==========================================
# 6. DIVISER TRAIN ET VALIDATION
# ==========================================

random.seed(RANDOM_SEED)
random.shuffle(images_with_objects)

split_index = int(len(images_with_objects) * TRAIN_RATIO)

train_images = images_with_objects[:split_index]
val_images = images_with_objects[split_index:]

print("Training images:", len(train_images))
print("Validation images:", len(val_images))

# ==========================================
# 7. CREER LES DOSSIERS YOLO
# ==========================================

for split in ["train", "val"]:

    os.makedirs(
        os.path.join(OUTPUT_DIR, "images", split),
        exist_ok=True
    )

    os.makedirs(
        os.path.join(OUTPUT_DIR, "labels", split),
        exist_ok=True
    )

# ==========================================
# 8. CONVERTIR LES BOUNDING BOXES
# ==========================================

invalid_boxes = 0
total_labels = 0

def convert_bbox(bbox, image_width, image_height):

    x, y, width, height = bbox

    # Calcul des limites de la bounding box
    x1 = max(0, x)
    y1 = max(0, y)

    x2 = min(image_width, x + width)
    y2 = min(image_height, y + height)

    width = x2 - x1
    height = y2 - y1

    # Vérifier que la boîte est valide
    if width <= 0 or height <= 0:
        return None

    # Format YOLO normalisé
    x_center = (x1 + width / 2) / image_width
    y_center = (y1 + height / 2) / image_height

    width_normalized = width / image_width
    height_normalized = height / image_height

    return (
        x_center,
        y_center,
        width_normalized,
        height_normalized
    )


# ==========================================
# 9. COPIER LES IMAGES ET CREER LES LABELS
# ==========================================

image_lookup = {
    img["id"]: img
    for img in data["images"]
}

for split, images in [
    ("train", train_images),
    ("val", val_images)
]:

    for img in images:

        image_id = img["id"]
        file_name = img["file_name"]

        source_path = os.path.join(TACO_DIR, file_name)

        # Nom unique basé sur le batch et le fichier
        output_name = (
            file_name.replace("/", "_")
                     .replace("\\", "_")
        )

        image_output = os.path.join(
            OUTPUT_DIR, "images", split, output_name
        )

        label_output = os.path.join(
            OUTPUT_DIR, "labels", split,
            os.path.splitext(output_name)[0] + ".txt"
        )

        # Copier l'image en corrigeant l'orientation EXIF (évite les boîtes décalées)
        with Image.open(source_path) as raw_im:
            fixed_im = ImageOps.exif_transpose(raw_im).convert("RGB")
            image_width, image_height = fixed_im.size
            fixed_im.save(image_output, quality=95)

        jw = img["width"]
        jh = img["height"]
        sx = image_width / jw if jw else 1.0
        sy = image_height / jh if jh else 1.0

        label_lines = []

        for ann in annotations_by_image[image_id]:

            category_id = ann["category_id"]
            class_id = category_to_class[category_id]

            bx, by, bw, bh = ann["bbox"]
            scaled_bbox = (bx * sx, by * sy, bw * sx, bh * sy)

            converted = convert_bbox(
                scaled_bbox,
                image_width,
                image_height
            )

            if converted is None:
                invalid_boxes += 1
                continue

            x_center, y_center, width, height = converted

            label_lines.append(
                f"{class_id} "
                f"{x_center:.6f} "
                f"{y_center:.6f} "
                f"{width:.6f} "
                f"{height:.6f}"
            )

            total_labels += 1

        # Créer le fichier TXT
        with open(label_output, "w", encoding="utf-8") as f:
            f.write("\n".join(label_lines))

# ==========================================
# 10. CREER data.yaml
# ==========================================

yaml_path = os.path.abspath(OUTPUT_DIR).replace("\\", "/")

yaml_content = f"""path: "{yaml_path}"
train: images/train
val: images/val

nc: {len(CLASS_NAMES)}

names:
"""

for class_id, class_name in enumerate(CLASS_NAMES):
    yaml_content += f"  {class_id}: {class_name}\n"

with open(
    os.path.join(OUTPUT_DIR, "data.yaml"),
    "w",
    encoding="utf-8"
) as f:
    f.write(yaml_content)

# ==========================================
# 11. RESULTATS
# ==========================================

print("\nCONVERSION FINISHED")
print("=" * 45)

print("Training images:", len(train_images))
print("Validation images:", len(val_images))
print("Total converted labels:", total_labels)
print("Invalid boxes:", invalid_boxes)

print("\nYOLO classes:")

for class_id, class_name in enumerate(CLASS_NAMES):
    print(class_id, ":", class_name)

print("\nOutput directory:", OUTPUT_DIR)
print("Configuration:", os.path.join(OUTPUT_DIR, "data.yaml"))

print("\nEcoSort AI dataset is ready for inspection!")
