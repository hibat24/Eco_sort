"""Reusable model loading, tracking, and inference pipeline for EcoSort AI.

Logic mirrors app.py (YOLOv8 localization + MobileNetV3/EfficientNet classification,
5% crop margin, optional square padding, "Uncertain" thresholding, and 7-frame IoU
tracker smoothing). Models are loaded once at startup and guarded by model_lock.
"""

from collections import Counter, deque
import os
from pathlib import Path
import threading
from typing import Callable, Optional

import cv2
import imageio
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent

DEFAULT_YOLO_PATH = BASE_DIR / "weights" / "ecosort_best.pt"
DEFAULT_MOBILENET_PATH = BASE_DIR / "weights" / "mobilenetv3_small_best.pth"

MAX_VIDEO_SECONDS = 60
MAX_VIDEO_SHORT_SIDE = 1080
MAX_VIDEO_LONG_SIDE = 1920
RESIZE_MAX_SIDE = 960

# Couleurs BGR distinctes par catégorie (identical to app.py)
CLASS_COLORS = {
    "Cardboard": (42, 130, 210),
    "Glass": (210, 180, 30),
    "Metal": (160, 140, 120),
    "Organic": (50, 175, 65),
    "Other": (128, 128, 128),
    "Paper": (220, 135, 40),
    "Plastic": (35, 165, 240),
    "Textile": (180, 75, 170),
}

CLASS_COLORS_HEX = {
    name: f"#{r:02x}{g:02x}{b:02x}"
    for name, (b, g, r) in CLASS_COLORS.items()
}
CLASS_COLORS_HEX["Uncertain"] = "#22c55e"


def pad_to_square(image: Image.Image, fill=(114, 114, 114)) -> Image.Image:
    w, h = image.size
    if w == h:
        return image
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), fill)
    canvas.paste(image, ((side - w) // 2, (side - h) // 2))
    return canvas


def resolve_detection_label(
    mobile_class,
    mobile_score,
    alt_class,
    alt_score,
    yolo_class,
    yolo_score,
    cls_threshold,
    is_single_class_yolo,
):
    """Decide final class and display label using classifier confidence & YOLO agreement."""
    if mobile_class is None:
        return yolo_class, f"{yolo_class} {yolo_score:.2f}"

    if mobile_score < cls_threshold and (is_single_class_yolo or mobile_class != yolo_class):
        if alt_class:
            top2 = f"{mobile_class} {mobile_score*100:.0f}%, {alt_class} {alt_score*100:.0f}%"
        else:
            top2 = f"{mobile_class} {mobile_score*100:.0f}%"
        return "Uncertain", f"Uncertain (top-2: {top2})"

    return mobile_class, f"{mobile_class} {mobile_score:.2f}"


class SimpleIoUTracker:
    """Lightweight IoU tracker keeping the last N predictions per object for temporal smoothing."""

    def __init__(self, iou_threshold: float = 0.3, history_len: int = 7, max_missed: int = 10):
        self.iou_threshold = iou_threshold
        self.history_len = history_len
        self.max_missed = max_missed
        self.next_id = 0
        self.tracks = {}

    @staticmethod
    def _iou(a, b) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
        inter = iw * ih
        if inter == 0:
            return 0.0
        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
        return inter / max(1e-6, area_a + area_b - inter)

    def update(self, detections):
        """
        detections: list of (bbox, final_class, label)
        Returns list of (bbox, smoothed_class, smoothed_label).
        """
        used_tracks = set()
        results = []

        for bbox, cls_name, label in detections:
            best_tid = None
            best_iou = self.iou_threshold
            for tid, tr in self.tracks.items():
                if tid in used_tracks:
                    continue
                score = self._iou(bbox, tr["bbox"])
                if score >= best_iou:
                    best_iou = score
                    best_tid = tid

            if best_tid is None:
                best_tid = self.next_id
                self.next_id += 1
                self.tracks[best_tid] = {
                    "bbox": bbox,
                    "history": deque(maxlen=self.history_len),
                    "missed": 0,
                }

            used_tracks.add(best_tid)
            tr = self.tracks[best_tid]
            tr["bbox"] = bbox
            tr["missed"] = 0
            tr["history"].append((cls_name, label))

            maj_class = Counter(c for c, _ in tr["history"]).most_common(1)[0][0]
            maj_label = next(
                (lbl for c, lbl in reversed(tr["history"]) if c == maj_class),
                label,
            )
            results.append((bbox, maj_class, maj_label))

        for tid in list(self.tracks.keys()):
            if tid not in used_tracks:
                self.tracks[tid]["missed"] += 1
                if self.tracks[tid]["missed"] > self.max_missed:
                    del self.tracks[tid]

        return results


def draw_detection_box(image_bgr, x1, y1, x2, y2, label, color=(34, 197, 94)):
    h, w = image_bgr.shape[:2]
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w - 1, int(x2)), min(h - 1, int(y2))

    thickness = max(2, min(h, w) // 250)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.5, min(h, w) / 900)
    text_thickness = max(1, thickness - 1)

    cv2.rectangle(image_bgr, (x1, y1), (x2, y2), color, thickness)

    (text_w, text_h), baseline = cv2.getTextSize(
        label,
        font,
        font_scale,
        text_thickness,
    )

    label_y1 = max(0, y1 - text_h - baseline - 8)
    label_y2 = label_y1 + text_h + baseline + 8
    label_x2 = min(w - 1, x1 + text_w + 10)

    cv2.rectangle(image_bgr, (x1, label_y1), (label_x2, label_y2), color, -1)
    cv2.putText(
        image_bgr,
        label,
        (x1 + 5, label_y2 - baseline - 4),
        font,
        font_scale,
        (255, 255, 255),
        text_thickness,
        cv2.LINE_AA,
    )


def resize_frame_max_side(frame_bgr, max_side: int = RESIZE_MAX_SIDE):
    """Resize BGR frame so longest side <= max_side and both dims are even for yuv420p."""
    h, w = frame_bgr.shape[:2]
    longest = max(h, w)
    if longest > max_side:
        scale = max_side / float(longest)
        new_w = max(2, int(w * scale))
        new_h = max(2, int(h * scale))
    else:
        new_w, new_h = w, h

    new_w = max(2, (new_w // 2) * 2)
    new_h = max(2, (new_h // 2) * 2)

    if new_w != w or new_h != h:
        return cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return frame_bgr


def _build_classifier(arch: str, num_classes: int) -> nn.Module:
    if arch == "mobilenet_v3_large":
        classifier = models.mobilenet_v3_large(weights=None)
        classifier.classifier[3] = nn.Linear(classifier.classifier[3].in_features, num_classes)
        return classifier
    if arch == "efficientnet_b0":
        classifier = models.efficientnet_b0(weights=None)
        classifier.classifier[1] = nn.Linear(classifier.classifier[1].in_features, num_classes)
        return classifier
    classifier = models.mobilenet_v3_small(weights=None)
    classifier.classifier[3] = nn.Linear(classifier.classifier[3].in_features, num_classes)
    return classifier


class EcoSortPipeline:
    """Holds loaded YOLOv8 + classifier models and thread-safe inference methods."""

    def __init__(
        self,
        yolo_path: Optional[Path] = None,
        mobilenet_path: Optional[Path] = None,
    ):
        torch.set_num_threads(4)

        self.yolo_path = Path(yolo_path or os.getenv("YOLO_PATH") or DEFAULT_YOLO_PATH)
        self.mobilenet_path = Path(
            mobilenet_path or os.getenv("MOBILENET_PATH") or DEFAULT_MOBILENET_PATH
        )

        if not self.yolo_path.exists():
            raise FileNotFoundError(f"YOLO model not found: {self.yolo_path}")
        if not self.mobilenet_path.exists():
            raise FileNotFoundError(f"MobileNet model not found: {self.mobilenet_path}")

        self.model_lock = threading.Lock()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.yolo = YOLO(str(self.yolo_path))

        checkpoint = torch.load(
            self.mobilenet_path,
            map_location=self.device,
            weights_only=True,
        )
        self.classes: list[str] = list(checkpoint["classes"])
        self.use_square_pad: bool = bool(checkpoint.get("pad_to_square", False))
        self.arch: str = checkpoint.get("arch", "mobilenet_v3_small")

        self.classifier = _build_classifier(self.arch, len(self.classes))
        self.classifier.load_state_dict(checkpoint["model_state_dict"])
        self.classifier = self.classifier.to(self.device)
        self.classifier.eval()

        self.image_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def classify_crop(self, crop_bgr, return_top2: bool = False):
        if crop_bgr.size == 0:
            if return_top2:
                return None, 0.0, None, 0.0
            return None, 0.0

        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(crop_rgb)
        if self.use_square_pad:
            image = pad_to_square(image)

        tensor = self.image_transform(image).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            outputs = self.classifier(tensor)
            probabilities = torch.softmax(outputs, dim=1)[0]
            k = min(2, len(self.classes))
            top_vals, top_idxs = torch.topk(probabilities, k=k)

        class_name = self.classes[top_idxs[0].item()]
        score = float(top_vals[0].item())

        if return_top2:
            if k > 1:
                return (
                    class_name,
                    score,
                    self.classes[top_idxs[1].item()],
                    float(top_vals[1].item()),
                )
            return class_name, score, None, 0.0

        return class_name, score

    def predict_image(
        self,
        image_pil: Image.Image,
        yolo_conf: float = 0.25,
        cls_threshold: float = 0.60,
    ):
        """Run single-image YOLO + MobileNetV3 pipeline matching app.py."""
        image_bgr = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
        h_img, w_img = image_bgr.shape[:2]
        fallback_used = False
        objects = []

        with self.model_lock:
            results = self.yolo.predict(
                source=image_pil,
                conf=yolo_conf,
                iou=0.5,
                agnostic_nms=True,
                imgsz=640,
                verbose=False,
            )

            result = results[0]
            annotated = image_bgr.copy()
            is_single_class_yolo = len(self.yolo.names) == 1

            if result.boxes is not None and len(result.boxes) > 0:
                for box in result.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    yolo_id = int(box.cls.item())
                    yolo_score = float(box.conf.item())
                    yolo_class = self.yolo.names[yolo_id]

                    pad_x = int((x2 - x1) * 0.05)
                    pad_y = int((y2 - y1) * 0.05)
                    crop = image_bgr[
                        max(0, y1 - pad_y):min(h_img, y2 + pad_y),
                        max(0, x1 - pad_x):min(w_img, x2 + pad_x),
                    ]

                    mobile_class, mobile_score, alt_class, alt_score = self.classify_crop(
                        crop,
                        return_top2=True,
                    )

                    final_class, display_label = resolve_detection_label(
                        mobile_class,
                        mobile_score,
                        alt_class,
                        alt_score,
                        yolo_class,
                        yolo_score,
                        cls_threshold,
                        is_single_class_yolo,
                    )

                    draw_detection_box(
                        annotated,
                        x1,
                        y1,
                        x2,
                        y2,
                        display_label,
                        color=CLASS_COLORS.get(final_class, (34, 197, 94)),
                    )

                    objects.append({
                        "box": [int(x1), int(y1), int(x2), int(y2)],
                        "label": final_class,
                        "display_label": display_label,
                        "confidence": round(float(mobile_score), 3),
                        "second_choice": (
                            f"{alt_class} ({alt_score:.2f})" if alt_class else "-"
                        ),
                        "yolo_class": yolo_class,
                        "yolo_conf": round(float(yolo_score), 3),
                    })
            else:
                mobile_class, mobile_score, alt_class, alt_score = self.classify_crop(
                    image_bgr,
                    return_top2=True,
                )
                if mobile_class is not None:
                    fallback_used = True
                    display_label = f"{mobile_class} {mobile_score:.2f} (full)"
                    draw_detection_box(
                        annotated,
                        0,
                        0,
                        w_img - 1,
                        h_img - 1,
                        display_label,
                        color=CLASS_COLORS.get(mobile_class, (34, 197, 94)),
                    )
                    objects.append({
                        "box": [0, 0, int(w_img), int(h_img)],
                        "label": mobile_class,
                        "display_label": display_label,
                        "confidence": round(float(mobile_score), 3),
                        "second_choice": (
                            f"{alt_class} ({alt_score:.2f})" if alt_class else "-"
                        ),
                        "yolo_class": "None",
                        "yolo_conf": 0.0,
                    })

        return w_img, h_img, objects, fallback_used, annotated

    def process_video(
        self,
        video_path: Path,
        output_path: Path,
        every_n: int = 3,
        imgsz: int = 416,
        yolo_conf: float = 0.25,
        cls_threshold: float = 0.60,
        progress_cb: Optional[Callable[[float, int, int], None]] = None,
    ):
        """Annotate a video using YOLO + MobileNetV3 + 7-frame IoU tracker."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError("Could not open the uploaded video file.")

        writer = None
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if fps <= 0 or fps > 120:
                fps = 25.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

            if orig_w > 0 and orig_h > 0:
                if (
                    min(orig_w, orig_h) > MAX_VIDEO_SHORT_SIDE
                    or max(orig_w, orig_h) > MAX_VIDEO_LONG_SIDE
                ):
                    raise ValueError(
                        f"Video resolution ({orig_w}x{orig_h}) exceeds max 1080p "
                        f"({MAX_VIDEO_LONG_SIDE}x{MAX_VIDEO_SHORT_SIDE})."
                    )

            if total_frames > 0 and (total_frames / fps) > MAX_VIDEO_SECONDS:
                raise ValueError(
                    f"Video duration ({total_frames / fps:.1f}s) exceeds max "
                    f"{MAX_VIDEO_SECONDS} seconds."
                )

            writer = imageio.get_writer(
                str(output_path),
                fps=fps,
                codec="libx264",
                pixelformat="yuv420p",
                macro_block_size=1,
            )

            tracker = SimpleIoUTracker(iou_threshold=0.3, history_len=7, max_missed=10)
            is_single_class_yolo = len(self.yolo.names) == 1
            last_results = []
            summary_counts = Counter()

            frame_idx = 0
            processed_count = 0

            while True:
                ret, frame_bgr = cap.read()
                if not ret:
                    break

                if frame_idx / fps > MAX_VIDEO_SECONDS:
                    raise ValueError(
                        f"Video duration exceeds max {MAX_VIDEO_SECONDS} seconds."
                    )

                frame_bgr = resize_frame_max_side(frame_bgr, RESIZE_MAX_SIDE)
                h_img, w_img = frame_bgr.shape[:2]

                if frame_idx % every_n == 0:
                    processed_count += 1
                    with self.model_lock:
                        results = self.yolo.predict(
                            source=frame_bgr,
                            conf=yolo_conf,
                            iou=0.5,
                            agnostic_nms=True,
                            imgsz=imgsz,
                            max_det=10,
                            verbose=False,
                        )
                        result = results[0]
                        frame_detections = []

                        if result.boxes is not None:
                            for box in result.boxes:
                                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                                yolo_id = int(box.cls.item())
                                yolo_score = float(box.conf.item())
                                yolo_class = self.yolo.names[yolo_id]

                                pad_x = int((x2 - x1) * 0.05)
                                pad_y = int((y2 - y1) * 0.05)
                                crop = frame_bgr[
                                    max(0, y1 - pad_y):min(h_img, y2 + pad_y),
                                    max(0, x1 - pad_x):min(w_img, x2 + pad_x),
                                ]

                                mobile_class, mobile_score, alt_class, alt_score = (
                                    self.classify_crop(crop, return_top2=True)
                                )

                                final_class, display_label = resolve_detection_label(
                                    mobile_class,
                                    mobile_score,
                                    alt_class,
                                    alt_score,
                                    yolo_class,
                                    yolo_score,
                                    cls_threshold,
                                    is_single_class_yolo,
                                )
                                frame_detections.append(
                                    ((int(x1), int(y1), int(x2), int(y2)), final_class, display_label)
                                )

                    smoothed = tracker.update(frame_detections)
                    last_results = [
                        (bbox, lbl, CLASS_COLORS.get(cls_name, (34, 197, 94)))
                        for bbox, cls_name, lbl in smoothed
                    ]
                    for _, cls_name, _ in smoothed:
                        summary_counts[cls_name] += 1

                annotated = frame_bgr.copy()
                for (x1, y1, x2, y2), lbl, color in last_results:
                    draw_detection_box(annotated, x1, y1, x2, y2, lbl, color=color)

                writer.append_data(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))

                frame_idx += 1
                if progress_cb is not None and total_frames > 0:
                    progress_cb(min(0.99, frame_idx / total_frames), processed_count, frame_idx)

            return dict(summary_counts.most_common()), processed_count, frame_idx
        finally:
            cap.release()
            if writer is not None:
                writer.close()

    def health_info(self) -> dict:
        return {
            "status": "ok",
            "yolo_model": self.yolo_path.name,
            "yolo_classes": {str(k): v for k, v in self.yolo.names.items()},
            "mobilenet_model": self.mobilenet_path.name,
            "mobilenet_arch": self.arch,
            "classes": self.classes,
            "device": str(self.device),
            "pad_to_square": self.use_square_pad,
            "class_colors": CLASS_COLORS_HEX,
        }
