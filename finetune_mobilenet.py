"""Fine-tune MobileNetV3-Large (or EfficientNet-B0) on EcoSort dataset.

Reads:
  - Train/Val from --data-dir (default: dataset/Classification_v2, which combines
    deduplicated TrashNet + RealWaste + optional Webcam + TACO train/val crops).
  - Held-out real-world test set from --realtest-dir (default: dataset/RealTest).

Features:
  - Architectures: mobilenet_v3_large (default) or efficientnet_b0 (--arch)
  - Optional backbone freeze for first N epochs (--freeze-epochs 2), then full fine-tuning
  - PadToSquare(fill=(114, 114, 114)) in BOTH train and val/test transforms
  - Strong train augmentations + RandomErasing(p=0.25)
  - Class-weighted CrossEntropyLoss(label_smoothing=0.1) + WeightedRandomSampler when imbalanced
  - CosineAnnealingLR + Early stopping on validation macro-F1
  - Evaluates on val and RealTest with classification_report & confusion_matrix.png
"""

import argparse
from collections import Counter
from pathlib import Path
import random
import shutil
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

SEED = 42
IMG_EXTS = {".jpg", ".jpeg", ".png"}
IMG_SIZE = 224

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


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pad_to_square(image: Image.Image, fill: tuple[int, int, int] = (114, 114, 114)) -> Image.Image:
    w, h = image.size
    if w == h:
        return image
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), fill)
    canvas.paste(image, ((side - w) // 2, (side - h) // 2))
    return canvas


class PadToSquare:
    def __init__(self, fill: tuple[int, int, int] = (114, 114, 114)):
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        return pad_to_square(img, fill=self.fill)


class FolderDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], transform):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        with Image.open(path) as raw:
            im = ImageOps.exif_transpose(raw).convert("RGB")
        return self.transform(im), label


def gather_samples(root: Path) -> list[tuple[Path, int]]:
    items: list[tuple[Path, int]] = []
    for cls_name in CLASSES:
        folder = root / cls_name
        if not folder.exists():
            continue
        cls_idx = CLASS_TO_IDX[cls_name]
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                items.append((p, cls_idx))
    return items


def build_model(arch: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if arch == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
        return model
    if arch == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
        return model
    if arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model
    raise ValueError(f"Unsupported architecture: {arch}")


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    for p in model.features.parameters():
        p.requires_grad = trainable
    for p in model.classifier.parameters():
        p.requires_grad = True


@torch.inference_mode()
def predict_all(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys, preds = [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        p = logits.argmax(dim=1).cpu().numpy()
        ys.append(y.numpy())
        preds.append(p)
    return np.concatenate(ys), np.concatenate(preds)


def save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, out_path: Path, title: str) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(CLASSES)),
        yticks=np.arange(len(CLASSES)),
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        title=title,
        ylabel="True label",
        xlabel="Predicted label",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune EcoSort classifier.")
    parser.add_argument("--arch", choices=["mobilenet_v3_large", "mobilenet_v3_small", "efficientnet_b0"], default="mobilenet_v3_large")
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/Classification_v2"))
    parser.add_argument("--realtest-dir", type=Path, default=Path("dataset/RealTest"))
    parser.add_argument("--out-weights", type=Path, default=Path("weights/mobilenetv3_best.pth"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--freeze-epochs", type=int, default=2, help="Freeze backbone for first N epochs")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience on val macro-F1")
    parser.add_argument("--cm-out", type=Path, default=Path("confusion_matrix.png"))
    args = parser.parse_args()

    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))

    train_samples = gather_samples(args.data_dir / "train")
    val_samples = gather_samples(args.data_dir / "val")
    realtest_samples = gather_samples(args.realtest_dir) if args.realtest_dir.exists() else []

    if not train_samples or not val_samples:
        raise RuntimeError(
            f"Missing train/val samples in {args.data_dir}. "
            "Run prepare_classification_dataset.py and make_taco_crops.py first."
        )

    print(f"Device: {device} | Arch: {args.arch}")
    print(f"Samples -> train={len(train_samples)}, val={len(val_samples)}, RealTest={len(realtest_samples)}")

    # Compute class counts and weights
    train_counts = Counter(y for _, y in train_samples)
    counts_arr = np.array([max(1, train_counts[i]) for i in range(len(CLASSES))], dtype=np.float32)
    imbalance_ratio = float(counts_arr.max() / counts_arr.min())
    print("Train class counts:", {CLASSES[i]: int(train_counts[i]) for i in range(len(CLASSES))})
    print(f"Class imbalance ratio (max/min): {imbalance_ratio:.2f}x")

    # Inverse-frequency class weights normalized to mean 1.0
    cls_weights = counts_arr.sum() / (len(CLASSES) * counts_arr)
    cls_weights = cls_weights / cls_weights.mean()
    cls_weights_tensor = torch.tensor(cls_weights, dtype=torch.float32, device=device)

    train_tf = transforms.Compose([
        PadToSquare(fill=(114, 114, 114)),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.5, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
        transforms.RandomGrayscale(p=0.1),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.25),
    ])

    val_tf = transforms.Compose([
        PadToSquare(fill=(114, 114, 114)),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    if imbalance_ratio > 2.0:
        print("Using WeightedRandomSampler due to class imbalance.")
        sample_weights = [1.0 / np.sqrt(train_counts[y]) for _, y in train_samples]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_samples), replacement=True)
        train_loader = DataLoader(FolderDataset(train_samples, train_tf), batch_size=args.batch_size, sampler=sampler, num_workers=0)
    else:
        train_loader = DataLoader(FolderDataset(train_samples, train_tf), batch_size=args.batch_size, shuffle=True, num_workers=0)

    val_loader = DataLoader(FolderDataset(val_samples, val_tf), batch_size=64, shuffle=False, num_workers=0)
    realtest_loader = (
        DataLoader(FolderDataset(realtest_samples, val_tf), batch_size=64, shuffle=False, num_workers=0)
        if realtest_samples else None
    )

    model = build_model(args.arch, len(CLASSES), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(weight=cls_weights_tensor, label_smoothing=0.1)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    if args.freeze_epochs > 0:
        set_backbone_trainable(model, False)
        print(f"Backbone frozen for first {args.freeze_epochs} epoch(s).")

    best_f1 = -1.0
    best_acc = 0.0
    best_state = None
    best_epoch = 0
    epochs_no_improve = 0

    for epoch in range(1, args.epochs + 1):
        if args.freeze_epochs > 0 and epoch == args.freeze_epochs + 1:
            set_backbone_trainable(model, True)
            print("Unfroze all backbone layers for full fine-tuning.")

        t0 = time.time()
        model.train()
        if args.freeze_epochs > 0 and epoch <= args.freeze_epochs:
            model.features.eval()

        running_loss = 0.0
        n_batches = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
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

        y_val, p_val = predict_all(model, val_loader, device)
        val_acc = float((y_val == p_val).mean())
        val_f1 = float(f1_score(y_val, p_val, average="macro"))
        dt = time.time() - t0

        print(
            f"Epoch {epoch:02d}/{args.epochs} ({dt:.1f}s) | loss={avg_loss:.4f} | "
            f"val_acc={100*val_acc:.2f}% | val_macro_f1={100*val_f1:.2f}%",
            flush=True,
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_acc = val_acc
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch} (no val macro-F1 improvement for {args.patience} epochs).")
                break

    # Backup existing weights if saving to default path and no backup exists yet
    args.out_weights.parent.mkdir(parents=True, exist_ok=True)
    backup_path = args.out_weights.with_name("mobilenetv3_prev.pth")
    if args.out_weights.exists() and not backup_path.exists():
        shutil.copy2(args.out_weights, backup_path)
        print(f"Backed up previous weights to {backup_path}")

    torch.save(
        {
            "model_state_dict": best_state,
            "arch": args.arch,
            "classes": CLASSES,
            "class_to_idx": CLASS_TO_IDX,
            "best_accuracy": best_acc,
            "best_macro_f1": best_f1,
            "best_epoch": best_epoch,
            "pad_to_square": True,
        },
        args.out_weights,
    )
    print(f"\nSaved best checkpoint (epoch {best_epoch}, val macro-F1={100*best_f1:.2f}%) to {args.out_weights}")

    # Load best weights for final evaluation
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    labels = list(range(len(CLASSES)))

    def print_glass_paper_confusion(cm: np.ndarray, split_name: str) -> None:
        if "Glass" in CLASS_TO_IDX and "Paper" in CLASS_TO_IDX:
            g_idx = CLASS_TO_IDX["Glass"]
            p_idx = CLASS_TO_IDX["Paper"]
            g_as_p = int(cm[g_idx, p_idx])
            p_as_g = int(cm[p_idx, g_idx])
            print(
                f"{split_name} Glass <-> Paper confusion: "
                f"Glass->Paper={g_as_p}, Paper->Glass={p_as_g}, Total={g_as_p + p_as_g}"
            )

    print("\n=== VALIDATION REPORT ===")
    y_val, p_val = predict_all(model, val_loader, device)
    print(classification_report(y_val, p_val, labels=labels, target_names=CLASSES, digits=3, zero_division=0))
    cm_val = confusion_matrix(y_val, p_val, labels=labels)
    print("Validation Confusion Matrix:\n", cm_val)
    print_glass_paper_confusion(cm_val, "Validation")
    val_cm_out = args.cm_out.with_name(f"{args.cm_out.stem}_val{args.cm_out.suffix}")
    save_confusion_matrix(y_val, p_val, val_cm_out, f"Validation Confusion Matrix ({args.arch})")
    print(f"Saved validation confusion matrix to {val_cm_out}")

    if realtest_loader is not None:
        print("\n=== REALTEST (HELD-OUT TACO) REPORT ===")
        y_rt, p_rt = predict_all(model, realtest_loader, device)
        print(classification_report(y_rt, p_rt, labels=labels, target_names=CLASSES, digits=3, zero_division=0))
        cm_rt = confusion_matrix(y_rt, p_rt, labels=labels)
        print("RealTest Confusion Matrix:\n", cm_rt)
        print_glass_paper_confusion(cm_rt, "RealTest")
        save_confusion_matrix(y_rt, p_rt, args.cm_out, f"RealTest Confusion Matrix ({args.arch})")
        print(f"Saved RealTest confusion matrix to {args.cm_out}")
    else:
        save_confusion_matrix(y_val, p_val, args.cm_out, f"Validation Confusion Matrix ({args.arch})")
        print(f"Saved validation confusion matrix to {args.cm_out}")


if __name__ == "__main__":
    main()
