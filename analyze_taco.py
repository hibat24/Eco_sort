
import os
import json
from collections import Counter

# TACO paths
TACO_DIR = "dataset/TACO/data"
JSON_PATH = os.path.join(TACO_DIR, "annotations.json")

# Load annotations
with open(JSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

# Count annotations by category
category_counts = Counter(
    annotation["category_id"]
    for annotation in data["annotations"]
)

# Map category IDs to names
categories = {
    category["id"]: category["name"]
    for category in data["categories"]
}

print("TACO CATEGORY DISTRIBUTION")
print("=" * 45)

for category_id, name in categories.items():
    count = category_counts[category_id]
    print(f"{name:35} : {count}")

print("\nTotal categories:", len(categories))
print("Total annotations:", len(data["annotations"]))
