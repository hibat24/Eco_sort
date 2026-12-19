"""
Fine-tune MobileNetV3-Small on BOTH:
  1) Clean single-object datasets: dataset/Classification (TrashNet + RealWaste)
  2) Real-world littered trash crops: dataset/TACO (strictly matching TACO_YOLO train/val split)

Fixes:
  - Domain shift (19.7% -> much higher on real-world TACO crops while keeping high TrashNet/RealWaste accuracy)
  - EXIF rotation mismatch on TACO images (ImageOps.exif_transpose)
  - Aspect-ratio distortion (square letterbox padding instead of stretching)
  - Class & domain imbalance (sqrt-inverse balanced WeightedRandomSampler)
  - Food waste correctly mapped to Organic (not Other)
"""

import json
import random
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

# ==========================================
# CONFIG
# ==========================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE_DIR = Path(__file__).resolve().parent
CLS_DIR = BASE_DIR / "dataset" / "Classification"
TACO_DIR = BASE_DIR / "dataset" / "TACO" / "data"
TACO_JSON = TACO_DIR / "annotations.json"
TACO_YOLO_TRAIN = BASE_DIR / "dataset" / "TACO_YOLO" / "images" / "train"
TACO_YOLO_VAL = BASE_DIR / "dataset" / "TACO_YOLO" / "images" / "val"

PREV_WEIGHTS = BASE_DIR / "weights" / "mobilenetv3_best.pth"
BACKUP_WEIGHTS = BASE_DIR / "weights" / "mobilenetv3_prev.pth"
OUT_WEIGHTS = BASE_DIR / "weights" / "mobilenetv3_best.pth"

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
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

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
    # Organic (fixed: previously lumped into Other!)
    "Food waste": "Organic",
    # Other
    "Battery": "Other",
    "Aluminium blister pack": "Other",
    "Carded blister pack": "Other",
    "Rope & strings": "Other",
    "Shoe": "Other",
    "Cigarette": "Other",
}

IMG_EXTS = {".jpg", ".jpeg", ".png"}
IMG_SIZE = 224
MIN_TACO_CROP_PX = 40
BATCH_SIZE = 64
EPOCHS = 8
LR_HEAD = 6e-4
LR_BACKBONE = 1.5e-4
WEIGHT_DECAY = 1e-4
SAMPLES_PER_EPOCH = 6400  # Fast on CPU while seeing balanced studio + real-world trash


def pad_to_square(image: Image.Image, fill=(114, 114, 114)) -> Image.Image:
    w, h = image.size
    if w == h:
        return image
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), fill)
    canvas.paste(image, ((side - w) // 2, (side - h) // 2))
    return canvas


def extract_taco_crops(cache_dir: Path):
    """Pre-extract EXIF-corrected TACO crops into cache_dir/{train,val}/{class} once."""
    marker = cache_dir / ".done_v1"
    if marker.exists():
        print(f"Using cached TACO crops from {cache_dir}")
        return

    if cache_dir.exists():
        shutil.rmtree(cache_dir)

    train_stems = {p.name for p in TACO_YOLO_TRAIN.iterdir() if p.is_file()}
    val_stems = {p.name for p in TACO_YOLO_VAL.iterdir() if p.is_file()}

    with open(TACO_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    cats = {c["id"]: c["name"] for c in data["categories"]}
    imgs = {im["id"]: im for im in data["images"]}

    anns_by_img = {}
    for ann in data["annotations"]:
        cat_name = cats.get(ann["category_id"])
        cls_name = TACO_TO_CLASS.get(cat_name)
        if cls_name is None:
            continue
        anns_by_img.setdefault(ann["image_id"], []).append((cls_name, ann["bbox"]))

    counts = Counter()
    for img_id, anns in anns_by_img.items():
        img_info = imgs[img_id]
        rel_name = img_info["file_name"]
        flat_name = rel_name.replace("/", "_").replace("\\", "_")
        if flat_name in train_stems:
            split = "train"
        elif flat_name in val_stems:
            split = "val"
        else:
            continue

        img_path = TACO_DIR / rel_name
        if not img_path.exists():
            continue

        im = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
        w, h = im.size
        jw, jh = img_info["width"], img_info["height"]
        sx = w / jw if jw else 1.0
        sy = h / jh if jh else 1.0

        for idx, (cls_name, bbox) in enumerate(anns):
            x, y, bw, bh = bbox
            x1 = x * sx
            y1 = y * sy
            x2 = (x + bw) * sx
            y2 = (y + bh) * sy
            box_w = x2 - x1
            box_h = y2 - y1
            if box_w < MIN_TACO_CROP_PX or box_h < MIN_TACO_CROP_PX:
                continue

            # Small context margin (6%) helps distinguish material & object silhouette
            mx = box_w * 0.06
            my = box_h * 0.06
            cx1 = max(0, int(x1 - mx))
            cy1 = max(0, int(y1 - my))
            cx2 = min(w, int(x2 + mx))
            cy2 = min(h, int(y2 + my))
            if cx2 - cx1 < MIN_TACO_CROP_PX or cy2 - cy1 < MIN_TACO_CROP_PX:
                continue

            crop = im.crop((cx1, cy1, cx2, cy2))
            crop = pad_to_square(crop)
            # Downscale large crops to keep disk & DataLoader super fast
            if max(crop.size) > 320:
                crop = crop.resize((320, 320), Image.Resampling.BILINEAR)

            out_dir = cache_dir / split / cls_name
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"{Path(flat_name).stem}_{idx}.jpg"
            crop.save(out_path, quality=92)
            counts[(split, cls_name)] += 1

    marker.write_text("ok", encoding="utf-8")
    print("Extracted TACO crops:")
    for split in ["train", "val"]:
        row = {c: counts[(split, c)] for c in CLASSES if counts[(split, c)] > 0}
        print(f"  {split}: {row} (total={sum(row.values())})")


class TrashDataset(Dataset):
    def __init__(self, samples, transform):
        # samples: list of (path, class_idx, domain_id)  domain_id: 0=studio, 1=taco
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, _ = self.samples[idx]
        im = Image.open(path).convert("RGB")
        im = pad_to_square(im)
        return self.transform(im), label


def gather_samples(root: Path, domain_id: int):
    items = []
    for cls_name in CLASSES:
        folder = root / cls_name
        if not folder.exists():
            continue
        cls_idx = CLASS_TO_IDX[cls_name]
        for p in folder.iterdir():
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                items.append((p, cls_idx, domain_id))
    return items


@torch.inference_mode()
def evaluate(model, loader, num_classes=8):
    model.eval()
    correct = 0
    total = 0
    per_cls_ok = Counter()
    per_cls_tot = Counter()
    for x, y in loader:
        logits = model(x)
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
        for yi, pi in zip(y.tolist(), preds.tolist()):
            per_cls_tot[yi] += 1
            if yi == pi:
                per_cls_ok[yi] += 1
    acc = correct / max(1, total)
    bal_accs = [
        per_cls_ok[c] / per_cls_tot[c]
        for c in range(num_classes)
        if per_cls_tot[c] > 0
    ]
    bal_acc = float(np.mean(bal_accs)) if bal_accs else 0.0
    per_cls = {
        CLASSES[c]: f"{per_cls_ok[c]}/{per_cls_tot[c]} ({100*per_cls_ok[c]/per_cls_tot[c]:.1f}%)"
        for c in range(num_classes)
        if per_cls_tot[c] > 0
    }
    return acc, bal_acc, per_cls


def main():
    torch.set_num_threads(min(8, torch.get_num_threads()))
    t_start = time.time()

    taco_cache = BASE_DIR / "dataset" / "TACO_crops"
    extract_taco_crops(taco_cache)

    studio_train = gather_samples(CLS_DIR / "train", 0)
    studio_val = gather_samples(CLS_DIR / "val", 0)
    taco_train = gather_samples(taco_cache / "train", 1)
    taco_val = gather_samples(taco_cache / "val", 1)

    train_samples = studio_train + taco_train
    print(
        f"\nTrain samples: studio={len(studio_train)}, taco={len(taco_train)}, total={len(train_samples)}"
    )
    print(f"Val samples  : studio={len(studio_val)}, taco={len(taco_val)}")

    # Balance both classes AND domains (~50% studio / ~50% real-world TACO)
    dom_cls_counts = Counter((d, y) for _, y, d in train_samples)
    studio_classes = len({y for _, y, d in train_samples if d == 0})
    taco_classes = len({y for _, y, d in train_samples if d == 1})

    weights = []
    for _, y, d in train_samples:
        c = dom_cls_counts[(d, y)]
        if d == 0:
            # 50% total probability mass across studio classes
            w = 0.50 / (studio_classes * c)
        else:
            # 50% total probability mass across TACO classes (capped mildly so tiny classes don't explode)
            w = 0.50 / (taco_classes * max(c, 15))
        weights.append(w)

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(
            IMG_SIZE, scale=(0.75, 1.0), ratio=(0.85, 1.15)
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(
            brightness=0.35, contrast=0.35, saturation=0.30, hue=0.05
        ),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.15),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    sampler = WeightedRandomSampler(
        weights=weights, num_samples=SAMPLES_PER_EPOCH, replacement=True
    )
    train_loader = DataLoader(
        TrashDataset(train_samples, train_tf),
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=0,
    )
    studio_val_loader = DataLoader(
        TrashDataset(studio_val, val_tf),
        batch_size=64,
        shuffle=False,
        num_workers=0,
    )
    taco_val_loader = DataLoader(
        TrashDataset(taco_val, val_tf),
        batch_size=64,
        shuffle=False,
        num_workers=0,
    )

    # Backup original weights before modifying anything
    if PREV_WEIGHTS.exists() and not BACKUP_WEIGHTS.exists():
        shutil.copy2(PREV_WEIGHTS, BACKUP_WEIGHTS)
        print(f"Backed up previous weights to {BACKUP_WEIGHTS}")

    src_ckpt = BACKUP_WEIGHTS if BACKUP_WEIGHTS.exists() else PREV_WEIGHTS
    ckpt = torch.load(src_ckpt, map_location="cpu", weights_only=True)
    model = models.mobilenet_v3_small(weights=None)
    model.classifier[3] = nn.Linear(
        model.classifier[3].in_features, len(CLASSES)
    )
    model.load_state_dict(ckpt["model_state_dict"])

    # Baseline evaluation (with square padding)
    print("\n=== BASELINE (previous model, square-padded) ===")
    s_acc, s_bal, s_pc = evaluate(model, studio_val_loader)
    t_acc, t_bal, t_pc = evaluate(model, taco_val_loader)
    print(f"Studio val: acc={100*s_acc:.1f}%, bal_acc={100*s_bal:.1f}%")
    print(f"TACO   val: acc={100*t_acc:.1f}%, bal_acc={100*t_bal:.1f}% | {t_pc}")

    # Fine-tune last 4 stages of backbone + classifier head
    for p in model.parameters():
        p.requires_grad = False
    for layer in model.features[8:]:
        for p in layer.parameters():
            p.requires_grad = True
    for p in model.classifier.parameters():
        p.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTrainable params: {trainable:,} / {total_params:,}")

    optimizer = torch.optim.AdamW(
        [
            {"params": model.features[8:].parameters(), "lr": LR_BACKBONE},
            {"params": model.classifier.parameters(), "lr": LR_HEAD},
        ],
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS, eta_min=1e-5
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_score = -1.0
    best_state = None
    best_metrics = {}

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        model.train()
        # Keep frozen BatchNorm layers in eval mode so running stats stay stable
        for layer in model.features[:8]:
            layer.eval()

        running_loss = 0.0
        n_batches = 0
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            running_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_loss = running_loss / max(1, n_batches)

        s_acc, s_bal, s_pc = evaluate(model, studio_val_loader)
        t_acc, t_bal, t_pc = evaluate(model, taco_val_loader)

        # Combined objective: strong on BOTH studio single-object AND real-world TACO crops
        combo = 0.45 * s_bal + 0.55 * t_bal
        dt = time.time() - t0
        print(
            f"Epoch {epoch}/{EPOCHS} ({dt:.1f}s) | loss={avg_loss:.4f} | "
            f"Studio acc={100*s_acc:.1f}% (bal {100*s_bal:.1f}%) | "
            f"TACO acc={100*t_acc:.1f}% (bal {100*t_bal:.1f}%) | "
            f"combo={100*combo:.1f}%",
            flush=True,
        )

        if combo > best_score:
            best_score = combo
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = {
                "studio_acc": s_acc,
                "studio_bal_acc": s_bal,
                "studio_per_class": s_pc,
                "taco_acc": t_acc,
                "taco_bal_acc": t_bal,
                "taco_per_class": t_pc,
                "combo_score": combo,
                "best_epoch": epoch,
            }

    torch.save(
        {
            "model_state_dict": best_state,
            "classes": CLASSES,
            "class_to_idx": CLASS_TO_IDX,
            "best_accuracy": best_metrics["studio_acc"],
            "pad_to_square": True,
            "metrics": best_metrics,
        },
        OUT_WEIGHTS,
    )

    print("\n=== BEST MODEL SAVED ===")
    print(f"Path: {OUT_WEIGHTS}")
    print(f"Best epoch: {best_metrics['best_epoch']}")
    print(
        f"Studio val: acc={100*best_metrics['studio_acc']:.1f}%, bal={100*best_metrics['studio_bal_acc']:.1f}%"
    )
    print(f"  {best_metrics['studio_per_class']}")
    print(
        f"TACO   val: acc={100*best_metrics['taco_acc']:.1f}%, bal={100*best_metrics['taco_bal_acc']:.1f}%"
    )
    print(f"  {best_metrics['taco_per_class']}")
    print(f"Total time: {(time.time() - t_start)/60:.1f} min")


if __name__ == "__main__":
    main()
