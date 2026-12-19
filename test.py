
import os

BASE_DIR = "dataset"

datasets = ["RealWaste", "TrashNet", "TACO"]

for name in datasets:
    path = os.path.join(BASE_DIR, name)

    print("\n" + "=" * 35)
    print("DATASET:", name)

    if os.path.exists(path):
        print("Status: FOUND")
        print("Contents:", os.listdir(path)[:15])
    else:
        print("Status: NOT FOUND")
