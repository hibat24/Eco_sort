
from pathlib import Path

root = Path("dataset/RealWaste")

print("STRUCTURE DE REALWASTE")
print("=" * 45)

for item in sorted(root.iterdir()):
    print(f"\nNom : {item.name}")
    print(f"Type : {'Dossier' if item.is_dir() else 'Fichier'}")

    if item.is_dir():
        images = [
            f for f in item.rglob("*")
            if f.suffix.lower() in [".jpg", ".jpeg", ".png"]
        ]
        print(f"Nombre d'images : {len(images)}")

        for subfolder in sorted(item.iterdir()):
            if subfolder.is_dir():
                count = sum(
                    1 for f in subfolder.rglob("*")
                    if f.suffix.lower() in [".jpg", ".jpeg", ".png"]
                )
                print(f"  - {subfolder.name}: {count} images")
