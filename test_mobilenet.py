"""Evaluate any EcoSort classifier checkpoint on dataset/RealTest."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import classification_report, confusion_matrix
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def pad_to_square(image: Image.Image, fill: tuple[int, int, int] = (114, 114, 114)) -> Image.Image:
    w, h = image.size
    if w == h:
        return image
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), fill)
    canvas.paste(image, ((side - w) // 2, (side - h) // 2))
    return canvas


class RealTestDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], transform, use_square_pad: bool):
        self.samples = samples
        self.transform = transform
        self.use_square_pad = use_square_pad

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        with Image.open(path) as raw:
            im = ImageOps.exif_transpose(raw).convert("RGB")
        if self.use_square_pad:
            im = pad_to_square(im)
        return self.transform(im), label


def build_classifier(arch: str, num_classes: int) -> nn.Module:
    if arch == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
        return model
    if arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model
    model = models.mobilenet_v3_small(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    return model


def print_confusion_matrix(cm: np.ndarray, classes: list[str]) -> None:
    col_width = max(len(c) for c in classes) + 2
    col_width = max(col_width, len(str(cm.max())) + 2 if cm.size else 4)
    header = " " * col_width + "".join(f"{c:>{col_width}}" for c in classes)
    print("\nRealTest Confusion Matrix (rows=True, cols=Pred):")
    print(header)
    for i, cls_name in enumerate(classes):
        row = f"{cls_name:>{col_width}}" + "".join(f"{int(cm[i, j]):>{col_width}}" for j in range(len(classes)))
        print(row)


def save_confusion_matrix(cm: np.ndarray, classes: list[str], out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        title=title,
        ylabel="True label",
        xlabel="Predicted label",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(int(cm[i, j]), "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate classifier checkpoint on dataset/RealTest.")
    parser.add_argument("--weights", type=Path, default=Path("weights/mobilenetv3_best.pth"))
    parser.add_argument("--realtest-dir", type=Path, default=Path("dataset/RealTest"))
    parser.add_argument("--cm-out", type=Path, default=Path("confusion_matrix_realtest.png"))
    parser.add_argument("--errors-dir", type=Path, default=Path("errors"))
    parser.add_argument("--top-errors", type=int, default=30)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.weights, map_location=device, weights_only=True)

    classes = checkpoint["classes"]
    arch = checkpoint.get("arch", "mobilenet_v3_small")
    use_square_pad = bool(checkpoint.get("pad_to_square", False))

    model = build_classifier(arch, len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    print(f"Loaded {args.weights} | arch={arch} | pad_to_square={use_square_pad}")
    print(f"Classes ({len(classes)}): {classes}")
    if "best_accuracy" in checkpoint:
        print(f"Saved best_accuracy: {checkpoint['best_accuracy'] * 100:.2f}%")
    if "best_macro_f1" in checkpoint:
        print(f"Saved best_macro_f1: {checkpoint['best_macro_f1'] * 100:.2f}%")

    if not args.realtest_dir.exists():
        print(f"\n[INFO] {args.realtest_dir} not found. Run make_taco_crops.py to create it.")
        return

    samples: list[tuple[Path, int]] = []
    for idx, cls_name in enumerate(classes):
        folder = args.realtest_dir / cls_name
        if not folder.exists():
            continue
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                samples.append((p, idx))

    if not samples:
        print(f"\n[WARN] No images found in {args.realtest_dir}.")
        return

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    loader = DataLoader(RealTestDataset(samples, tf, use_square_pad), batch_size=64, shuffle=False, num_workers=0)

    ys, preds, confs = [], [], []
    with torch.inference_mode():
        for x, y in loader:
            out = model(x.to(device))
            probs = torch.softmax(out, dim=1)
            max_probs, pred_idx = probs.max(dim=1)
            ys.append(y.numpy())
            preds.append(pred_idx.cpu().numpy())
            confs.append(max_probs.cpu().numpy())

    y_true = np.concatenate(ys)
    y_pred = np.concatenate(preds)
    y_conf = np.concatenate(confs)

    labels = list(range(len(classes)))
    print(f"\n=== RealTest Evaluation ({len(samples)} crops) ===")
    print(classification_report(y_true, y_pred, labels=labels, target_names=classes, digits=3, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    print_confusion_matrix(cm, classes)
    save_confusion_matrix(cm, classes, args.cm_out, f"RealTest Confusion Matrix ({arch})")
    print(f"\nSaved RealTest confusion matrix to {args.cm_out}")

    if "Glass" in classes and "Paper" in classes:
        g_idx = classes.index("Glass")
        p_idx = classes.index("Paper")
        g_as_p = int(cm[g_idx, p_idx])
        p_as_g = int(cm[p_idx, g_idx])
        print(f"Glass <-> Paper confusion: Glass->Paper={g_as_p}, Paper->Glass={p_as_g}, Total={g_as_p + p_as_g}")

    wrong_indices = np.where(y_true != y_pred)[0]
    wrong_sorted = sorted(wrong_indices, key=lambda i: float(y_conf[i]), reverse=True)[: args.top_errors]
    args.errors_dir.mkdir(parents=True, exist_ok=True)
    for rank, i in enumerate(wrong_sorted, start=1):
        src_path = samples[int(i)][0]
        true_name = classes[int(y_true[i])]
        pred_name = classes[int(y_pred[i])]
        conf = float(y_conf[i])
        out_name = f"{true_name}_to_{pred_name}_conf{conf:.2f}_{rank:03d}.jpg"
        with Image.open(src_path) as raw:
            im = ImageOps.exif_transpose(raw).convert("RGB")
            im.save(args.errors_dir / out_name, format="JPEG", quality=95)
    print(f"Saved {len(wrong_sorted)} most confident wrong crops to {args.errors_dir}")


if __name__ == "__main__":
    main()
