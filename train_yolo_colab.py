"""
Retrain YOLOv8 for EcoSort AI on a GPU (recommended: Google Colab T4).

Why single-class "Waste" detector + MobileNetV3 classifier works much better:
  1. TACO has 52.8% Plastic vs only 5.8% Paper and 6.0% Glass.
     Training YOLOv8 as a 1-class "Waste" detector removes class bias completely
     and lets you include all 517 "Unlabeled litter" annotations instead of
     treating real trash as background.
  2. MobileNetV3 handles all 8 material classes (including Organic & Textile),
     fine-tuned on TrashNet + RealWaste + TACO real-world crops.

Local preparation (run once before uploading the zip to Colab):
  Single-class ("Waste"): python convert_taco_to_yolo.py --single-class --output-dir dataset/TACO_YOLO_1C
  Multi-class (7 classes): python convert_taco_to_yolo.py --output-dir dataset/TACO_YOLO

Colab usage:
  !pip install -q ultralytics
  !python train_yolo_colab.py --data /content/TACO_YOLO_1C/data.yaml --epochs 100
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        default="dataset/TACO_YOLO_1C/data.yaml",
        help="Path to YOLO data.yaml"
    )
    parser.add_argument(
        "--model",
        default="yolov8s.pt",
        help="Base pretrained YOLOv8 checkpoint (yolov8n.pt, yolov8s.pt, yolov8m.pt)"
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--name", default="ecosort_yolov8s_1c")
    args = parser.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        optimizer="AdamW",
        lr0=0.001,
        cos_lr=True,
        patience=25,
        # Augmentations tuned for real-world litter detection
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.4,
        degrees=15.0,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.1,
        name=args.name,
        exist_ok=True,
    )

    best_pt = Path("runs/detect") / args.name / "weights" / "best.pt"
    print(f"\nTraining complete! Copy {best_pt} to weights/ecosort_best.pt")


if __name__ == "__main__":
    main()
