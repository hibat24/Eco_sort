
import os
import json

BASE_DIR = "dataset"

# 1. Check TrashNet and RealWaste
for name in ["TrashNet", "RealWaste"]:

    path = os.path.join(BASE_DIR, name)

    print("\n" + "=" * 45)
    print(name.upper())

    if not os.path.exists(path):
        print("Dataset not found!")
        continue

    # Find category folders, including nested folders
    for root, dirs, files in os.walk(path):
        images = [
            f for f in files
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        if images:
            print(
                os.path.relpath(root, path),
                ":", len(images), "images"
            )


# 2. Check TACO
print("\n" + "=" * 45)
print("TACO")

taco_path = os.path.join(BASE_DIR, "TACO", "data")
json_path = os.path.join(taco_path, "annotations.json")

if os.path.exists(json_path):

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print("Images:", len(data["images"]))
    print("Annotations:", len(data["annotations"]))
    print("Categories:", len(data["categories"]))

    print("\nTACO categories:")

    for category in data["categories"]:
        print("-", category["name"])

else:
    print("annotations.json not found!")
