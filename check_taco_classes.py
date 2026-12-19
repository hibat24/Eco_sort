
import json
from collections import defaultdict

JSON_PATH = "dataset/TACO/data/annotations.json"

with open(JSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

class_mapping = {
    "Plastic": [
        "Foam cup",
        "Other plastic bottle",
        "Clear plastic bottle",
        "Plastic bottle cap",
        "Other plastic cup",
        "Disposable plastic cup",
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
        "Paper cup",
        "Paper straw",
        "Plastified paper bag",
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
        "Food waste",
        "Rope & strings",
        "Shoe",
        "Cigarette"
    ]
}

counts = defaultdict(int)
unmapped = []
ignored = ["Unlabeled litter"]

for category in data["categories"]:
    name = category["name"]
    category_id = category["id"]

    category_count = sum(
        1 for ann in data["annotations"]
        if ann["category_id"] == category_id
    )

    found = False

    for class_name, names in class_mapping.items():
        if name in names:
            counts[class_name] += category_count
            found = True
            break

    if not found and name not in ignored:
        unmapped.append((name, category_count))

print("ECOSORT AI - CORRECTED YOLO CLASSES")
print("=" * 45)

for class_name in class_mapping:
    print(f"{class_name:15}: {counts[class_name]}")

print("\nIgnored categories:")
for name in ignored:
    print(name)

print("\nUnmapped categories:")
for name, count in unmapped:
    print(f"{name:35}: {count}")

print("\nTotal annotations:", len(data["annotations"]))
print("Mapped annotations:", sum(counts.values()))
