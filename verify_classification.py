
from pathlib import Path

root = Path("dataset/Classification")

classes = [
    "Cardboard",
    "Glass",
    "Metal",
    "Organic",
    "Other",
    "Paper",
    "Plastic",
    "Textile"
]

total = 0

for split in ["train", "val"]:
    print(f"\n========== {split.upper()} ==========")

    split_total = 0

    for class_name in classes:
        folder = root / split / class_name

        images = [
            f for f in folder.iterdir()
            if f.is_file()
            and f.suffix.lower() in [".jpg", ".jpeg", ".png"]
        ]

        count = len(images)
        split_total += count

        print(f"{class_name}: {count}")

        if count == 0:
            print("ATTENTION : dossier vide !")

    print(f"Total {split}: {split_total}")
    total += split_total

print("\nTOTAL GENERAL:", total)

if total == 7279:
    print("VERIFICATION REUSSIE !")
else:
    print("ATTENTION : le total est différent de 7279.")
