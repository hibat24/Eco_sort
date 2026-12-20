"""Extract real-world waste crops from TACO annotations for classification.

Key design choices:
  - Crops every annotated bounding box with a 5% margin (matching app.py inference).
  - Skips crops smaller than 32x32 px (too blurry/ambiguous for classification).
  - Splits TACO by SOURCE IMAGE (not by crop) into train / val / RealTest
    so crops from the same photo never leak across splits.
  - Saves train/val crops into dataset/Classification_v2/{train,val}/<class>/
    and held-out test crops into dataset/RealTest/<class>/.
  - Prints per-class counts and warns if any class is below 50% of the largest class.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import shutil

from PIL import Image, ImageOps

SEED = 42
TACO_DIR = Path("dataset/TACO/data")
TACO_JSON = TACO_DIR / "annotations.json"
DEFAULT_CLS_DIR = Path("dataset/Classification_v2")
DEFAULT_REALTEST_DIR = Path("dataset/RealTest")

MIN_CROP_PX = 32
CROP_MARGIN = 0.05  # Matches app.py 5% context margin

CLASSES = [
    "Cardboard",
    "Glass",
    "Metal",
    "Organic",
    "Other",
    "Paper",
    "Plastic",
    "Textile",
]

# TACO category name -> EcoSort 8-class name
# Assumption: "Unlabeled litter" is omitted here because its material is unknown.
TACO_TO_CLASS = {
    # Plastic
    "Other plastic bottle": "Plastic",
    "Clear plastic bottle": "Plastic",
    "Plastic bottle cap": "Plastic",
    "Other plastic cup": "Plastic",
    "Disposable plastic cup": "Plastic",
    "Foam cup": "Plastic",
    "Plastic lid": "Plastic",
    "Other plastic": "Plastic",
    "Plastic film": "Plastic",
    "Six pack rings": "Plastic",
    "Garbage bag": "Plastic",
    "Other plastic wrapper": "Plastic",
    "Single-use carrier bag": "Plastic",
    "Polypropylene bag": "Plastic",
    "Crisp packet": "Plastic",
    "Spread tub": "Plastic",
    "Tupperware": "Plastic",
    "Disposable food container": "Plastic",
    "Foam food container": "Plastic",
    "Other plastic container": "Plastic",
    "Plastic glooves": "Plastic",
    "Plastic utensils": "Plastic",
    "Squeezable tube": "Plastic",
    "Plastic straw": "Plastic",
    "Styrofoam piece": "Plastic",
    # Paper
    "Magazine paper": "Paper",
    "Tissues": "Paper",
    "Wrapping paper": "Paper",
    "Normal paper": "Paper",
    "Paper bag": "Paper",
    "Plastified paper bag": "Paper",
    "Paper cup": "Paper",
    "Paper straw": "Paper",
    # Cardboard
    "Toilet tube": "Cardboard",
    "Other carton": "Cardboard",
    "Egg carton": "Cardboard",
    "Drink carton": "Cardboard",
    "Corrugated carton": "Cardboard",
    "Meal carton": "Cardboard",
    "Pizza box": "Cardboard",
    # Metal
    "Aluminium foil": "Metal",
    "Metal bottle cap": "Metal",
    "Food Can": "Metal",
    "Aerosol": "Metal",
    "Drink can": "Metal",
    "Metal lid": "Metal",
    "Pop tab": "Metal",
    "Scrap metal": "Metal",
    # Glass
    "Glass bottle": "Glass",
    "Broken glass": "Glass",
    "Glass cup": "Glass",
    "Glass jar": "Glass",
    # Organic
    "Food waste": "Organic",
    # Other
    "Battery": "Other",
    "Aluminium blister pack": "Other",
    "Carded blister pack": "Other",
    "Rope & strings": "Other",
    "Shoe": "Other",
    "Cigarette": "Other",
}


def print_imbalance_warnings(counts: Counter, split: str) -> None:
    split_counts = {c: counts[(split, c)] for c in CLASSES}
    max_count = max(split_counts.values(), default=0)
    if max_count == 0:
        return
    for c in CLASSES:
        cnt = split_counts[c]
        if cnt < 0.5 * max_count:
            print(
                f"  [WARNING] {split} class '{c}' has {cnt} crops "
                f"(< 50% of largest class {max_count})."
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract TACO crops into train/val and RealTest.")
    parser.add_argument("--cls-dir", type=Path, default=DEFAULT_CLS_DIR, help="Classification dataset dir")
    parser.add_argument("--realtest-dir", type=Path, default=DEFAULT_REALTEST_DIR, help="Held-out RealTest dir")
    parser.add_argument("--train-ratio", type=float, default=0.70, help="Fraction of TACO images for train")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Fraction of TACO images for val")
    parser.add_argument("--min-px", type=int, default=MIN_CROP_PX, help="Minimum crop width/height in px")
    args = parser.parse_args()

    if not TACO_JSON.exists():
        raise FileNotFoundError(f"TACO annotations not found: {TACO_JSON}")

    with open(TACO_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    cats = {c["id"]: c["name"] for c in data["categories"]}
    imgs = {im["id"]: im for im in data["images"]}

    anns_by_img: dict[int, list[tuple[str, list[float]]]] = defaultdict(list)
    for ann in data["annotations"]:
        cls_name = TACO_TO_CLASS.get(cats.get(ann["category_id"], ""))
        if cls_name is not None:
            anns_by_img[ann["image_id"]].append((cls_name, ann["bbox"]))

    # Split by SOURCE IMAGE to prevent crop-level leakage
    valid_img_ids = sorted(
        img_id for img_id in anns_by_img
        if (TACO_DIR / imgs[img_id]["file_name"]).exists()
    )
    random.seed(SEED)
    random.shuffle(valid_img_ids)

    n_total = len(valid_img_ids)
    n_train = int(n_total * args.train_ratio)
    n_val = int(n_total * args.val_ratio)

    split_map: dict[int, str] = {}
    for idx, img_id in enumerate(valid_img_ids):
        if idx < n_train:
            split_map[img_id] = "train"
        elif idx < n_train + n_val:
            split_map[img_id] = "val"
        else:
            split_map[img_id] = "test"

    # Clean old TACO_* crops in cls-dir and rebuild RealTest cleanly
    for split in ["train", "val"]:
        for c in CLASSES:
            folder = args.cls_dir / split / c
            folder.mkdir(parents=True, exist_ok=True)
            for old_f in folder.glob("TACO_*"):
                old_f.unlink()

    if args.realtest_dir.exists():
        shutil.rmtree(args.realtest_dir)
    for c in CLASSES:
        (args.realtest_dir / c).mkdir(parents=True, exist_ok=True)

    counts: Counter = Counter()
    skipped_small = 0

    for img_id in valid_img_ids:
        split = split_map[img_id]
        img_info = imgs[img_id]
        rel_name = img_info["file_name"]
        img_path = TACO_DIR / rel_name

        with Image.open(img_path) as raw_im:
            im = ImageOps.exif_transpose(raw_im).convert("RGB")
        w, h = im.size
        jw, jh = img_info.get("width", w), img_info.get("height", h)
        sx = w / jw if jw else 1.0
        sy = h / jh if jh else 1.0
        stem = rel_name.replace("/", "_").replace("\\", "_").rsplit(".", 1)[0]

        for idx, (cls_name, bbox) in enumerate(anns_by_img[img_id]):
            x, y, bw, bh = bbox
            x1, y1 = x * sx, y * sy
            x2, y2 = (x + bw) * sx, (y + bh) * sy
            box_w, box_h = x2 - x1, y2 - y1

            if box_w < args.min_px or box_h < args.min_px:
                skipped_small += 1
                continue

            mx, my = box_w * CROP_MARGIN, box_h * CROP_MARGIN
            cx1 = max(0, int(x1 - mx))
            cy1 = max(0, int(y1 - my))
            cx2 = min(w, int(x2 + mx))
            cy2 = min(h, int(y2 + my))

            if (cx2 - cx1) < args.min_px or (cy2 - cy1) < args.min_px:
                skipped_small += 1
                continue

            crop = im.crop((cx1, cy1, cx2, cy2))
            if split == "test":
                out_path = args.realtest_dir / cls_name / f"TACO_{stem}_{idx}.jpg"
            else:
                out_path = args.cls_dir / split / cls_name / f"TACO_{stem}_{idx}.jpg"

            crop.save(out_path, quality=92)
            counts[(split, cls_name)] += 1

    print(f"TACO source images: total={n_total}, train={n_train}, val={n_val}, RealTest={n_total - n_train - n_val}")
    print(f"Skipped crops smaller than {args.min_px}x{args.min_px}px: {skipped_small}")
    print("\n========== TACO CROPS PER CLASS ==========")
    for c in CLASSES:
        print(
            f"{c:10s}: train={counts[('train', c)]:4d}, "
            f"val={counts[('val', c)]:4d}, RealTest={counts[('test', c)]:4d}"
        )

    print("\nChecking TACO crop class balance...")
    for split in ["train", "val", "test"]:
        print_imbalance_warnings(counts, split)


if __name__ == "__main__":
    main()
