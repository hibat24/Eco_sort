
import json
import os

TACO_DIR = "dataset/TACO/data"
JSON_PATH = os.path.join(TACO_DIR, "annotations.json")

with open(JSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

print("TACO IMAGE INSPECTION")
print("=" * 40)

print("Number of images:", len(data["images"]))
print("Number of annotations:", len(data["annotations"]))

print("\nFirst 5 images:")

for img in data["images"][:5]:
    image_path = os.path.join(TACO_DIR, img["file_name"])

    print("\nFile:", img["file_name"])
    print("Width:", img["width"])
    print("Height:", img["height"])
    print("Exists:", os.path.exists(image_path))

print("\nFirst 5 annotations:")

for ann in data["annotations"][:5]:
    print({
        "image_id": ann["image_id"],
        "category_id": ann["category_id"],
        "bbox": ann["bbox"]
    })
