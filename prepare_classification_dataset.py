"""Prepare the clean single-object classification dataset (TrashNet + RealWaste + optional Webcam).

Improvements over v1:
  - Deduplicates TrashNet with perceptual hashing (imagehash.phash) before splitting
    to eliminate near-duplicate train/val leakage.
  - Supports an optional dataset/Webcam/<class>/ folder merged into train/val.
  - Prints per-class counts and warns if any class is below 50% of the largest class.
  - Writes to dataset/Classification_v2 by default so existing dataset/Classification is preserved.
"""

import argparse
from pathlib import Path
import random
import shutil

import imagehash
from PIL import Image, ImageOps

SEED = 42

SOURCE_DATASETS = {
    "TrashNet": Path("dataset/TrashNet"),
    "RealWaste": Path("dataset/RealWaste/RealWaste"),
}
WEBCAM_DIR = Path("dataset/Webcam")
DEFAULT_OUTPUT = Path("dataset/Classification_v2")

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
    "organic": "Organic",
    "other": "Other",
    "textile": "Textile",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def deduplicate_by_phash(image_paths: list[Path], threshold: int) -> tuple[list[Path], int]:
    """Remove near-duplicate images using perceptual hashing (pHash)."""
    kept: list[Path] = []
    seen_hashes: list[imagehash.ImageHash] = []
    removed = 0

    for path in sorted(image_paths):
        try:
            with Image.open(path) as img:
                img = ImageOps.exif_transpose(img).convert("RGB")
                h = imagehash.phash(img)
        except Exception as exc:
            print(f"  [WARN] Could not hash {path}: {exc}")
            continue

        if any((h - prev) <= threshold for prev in seen_hashes):
            removed += 1
            continue

        seen_hashes.append(h)
        kept.append(path)

    return kept, removed


def print_imbalance_warnings(counts: dict[tuple[str, str], int], classes: list[str], split: str) -> None:
    """Warn if any class in `split` has < 50% of the largest class count."""
    split_counts = {c: counts.get((split, c), 0) for c in classes}
    max_count = max(split_counts.values(), default=0)
    if max_count == 0:
        return
    for c in classes:
        cnt = split_counts[c]
        if cnt < 0.5 * max_count:
            print(
                f"  [WARNING] {split} class '{c}' has {cnt} images, "
                f"which is < 50% of largest class ({max_count})."
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare deduplicated classification dataset.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output directory")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split ratio")
    parser.add_argument(
        "--hash-threshold",
        type=int,
        default=4,
        help="Max pHash Hamming distance to treat TrashNet images as near-duplicates",
    )
    args = parser.parse_args()

    random.seed(SEED)
    output_dir: Path = args.output

    if output_dir.exists():
        shutil.rmtree(output_dir)

    classes = sorted(set(CLASS_MAPPING.values()))
    for split in ["train", "val"]:
        for class_name in classes:
            (output_dir / split / class_name).mkdir(parents=True, exist_ok=True)

    counts: dict[tuple[str, str], int] = {}
    sources = dict(SOURCE_DATASETS)
    if WEBCAM_DIR.exists():
        sources["Webcam"] = WEBCAM_DIR
        print(f"Found optional webcam dataset at {WEBCAM_DIR}; merging into train/val.")

    for dataset_name, dataset_path in sources.items():
        print(f"\nTraitement de {dataset_name}...")
        if not dataset_path.exists():
            print(f"ERREUR : dossier introuvable : {dataset_path}")
            continue

        total_removed = 0
        for class_folder in sorted(dataset_path.iterdir()):
            if not class_folder.is_dir():
                continue

            original_class = class_folder.name
            final_class = CLASS_MAPPING.get(original_class.strip().casefold())
            if final_class is None:
                print(f"  Catégorie ignorée : {original_class}")
                continue

            images = sorted(
                f for f in class_folder.rglob("*")
                if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
            )

            if dataset_name == "TrashNet":
                images, removed = deduplicate_by_phash(images, args.hash_threshold)
                total_removed += removed
                print(f"  {original_class}: kept {len(images)}, removed {removed} near-duplicates")

            random.shuffle(images)
            split_index = int(len(images) * (1.0 - args.val_ratio))
            train_images = images[:split_index]
            val_images = images[split_index:]

            for split, image_list in [("train", train_images), ("val", val_images)]:
                destination = output_dir / split / final_class
                for index, image_path in enumerate(image_list):
                    new_name = f"{dataset_name}_{index}_{image_path.name}"
                    shutil.copy2(image_path, destination / new_name)
                    counts[(split, final_class)] = counts.get((split, final_class), 0) + 1

        if dataset_name == "TrashNet":
            print(f"  Total TrashNet near-duplicates removed: {total_removed}")

    print("\n========== RÉSULTAT FINAL ==========")
    for class_name in classes:
        train_count = counts.get(("train", class_name), 0)
        val_count = counts.get(("val", class_name), 0)
        print(
            f"{class_name:10s}: Train={train_count:4d}, "
            f"Validation={val_count:4d}, Total={train_count + val_count:4d}"
        )

    print("\nChecking class balance...")
    print_imbalance_warnings(counts, classes, "train")
    print_imbalance_warnings(counts, classes, "val")
    print("\nDataset créé dans :", output_dir)


if __name__ == "__main__":
    main()
