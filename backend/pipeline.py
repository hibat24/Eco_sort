"""Reusable model loading, tracking, and inference pipeline for EcoSort AI.

Logic mirrors app.py (YOLOv8 localization + MobileNetV3/EfficientNet classification,
12% crop margin, optional square padding, "Uncertain" thresholding, and 7-frame IoU
tracker smoothing). Models are loaded once at startup and guarded by model_lock.

Video output is written with OpenCV and verified/transcoded to browser-playable
H.264 (libx264 + yuv420p + faststart) via ffmpeg when available, with clean
fallbacks to avc1 / mp4v otherwise.
"""

from collections import Counter, deque
import os
from pathlib import Path
import threading
from typing import Callable, Optional

import cv2
import numpy as np
import shutil
import subprocess
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent

DEFAULT_YOLO_PATH = BASE_DIR / "weights" / "ecosort_best.pt"
DEFAULT_MOBILENET_PATH = BASE_DIR / "weights" / "mobilenetv3_best.pth"

MAX_VIDEO_SECONDS = 60
MAX_VIDEO_SHORT_SIDE = 1080
VIDEO_FOURCCS = ("avc1", "mp4v", "X264", "H264")

# CLASS_COLORS: BGR tuples for OpenCV drawing, using soft pastel/mint tones.
# (125, 175, 76) maps to #4CAF7D sage green — used as the default/Uncertain fallback.
CLASS_COLORS = {
    "Cardboard": (96, 140, 180),       # pastel blue
    "Glass": (125, 175, 76),            # #4CAF7D sage green (default/Uncertain)
    "Metal": (130, 130, 130),           # pastel gray
    "Organic": (80, 160, 60),           # pastel green
    "Other": (130, 130, 130),           # pastel gray
    "Paper": (150, 110, 50),            # pastel orange-brown
    "Plastic": (80, 110, 170),          # pastel blue
    "Textile": (140, 90, 130),          # pastel purple
    "default": (125, 175, 76),          # #4CAF7D sage green fallback
    "Uncertain": (125, 175, 76),        # #4CAF7D sage green uncertain
}

# CLASS_COLORS_HEX: hex strings matching the BGR colors, in #RRGGBB format.
# The conversion takes the BGR tuple and formats it as hex treating the values
# as RGB byte pairs, matching the style of "#4CAF7D".
CLASS_COLORS_HEX = {
    "Cardboard": "#648CB4",
    "Glass": "#4CAF7D",
    "Metal": "#828282",
    "Organic": "#50A03C",
    "Other": "#828282",
    "Paper": "#966E32",
    "Plastic": "#506EB4",
    "Textile": "#8C5A82",
    "default": "#4CAF7D",
    "Uncertain": "#4CAF7D",
}
MAX_VIDEO_LONG_SIDE = 1920
RESIZE_MAX_SIDE = 960

# 12% bounding-box padding margin around every YOLO crop (matches training crops
# so transparent glass edges, bottle necks and object context are preserved).
CROP_PAD_FRAC = 0.12

# OpenCV fourcc candidates, in preference order, for browser-playable MP4 output.
VIDEO_FOURCCS = ("avc1", "mp4v", "X264", "H264")


def pad_to_square(image: Image.Image, fill=(114, 114, 114)) -> Image.Image:
    w, h = image.size
    if w == h:
        return image
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), fill)
    canvas.paste(image, ((side - w) // 2, (side - h) // 2))
    return canvas


def _ffmpeg_exe() -> Optional[str]:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _ffprobe_exe() -> Optional[str]:
    return shutil.which("ffprobe")


def _probe_video_codec(path: str) -> Optional[str]:
    """Return the lowercase video codec name (e.g. 'h264') or None if unknowable."""
    exe = _ffprobe_exe()
    if not exe:
        return None
    try:
        out = subprocess.run(
            [
                exe, "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=codec_name",
                "-of", "csv=p=0",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        return (out.stdout or "").strip().lower() or None
    except Exception:
        return None


def _transcode_to_h264(src: Path, dst: Path) -> None:
    """Transcode ``src`` into browser-playable H.264 + yuv420p + faststart MP4."""
    exe = _ffmpeg_exe()
    if not exe:
        return
    tmp = dst.with_name(dst.name + ".fftmp.mp4")
    cmd = [
        exe, "-y", "-loglevel", "error", "-i", str(src),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(tmp),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=300)
    tmp.replace(dst)


def _open_cv_writer(output_path: Path, fps: float, size: tuple[int, int]):
    """Try OpenCV fourccs until one opens. Returns (writer, fourcc_name) or (None, None)."""
    w, h = int(size[0]), int(size[1])
    for fourcc_name in VIDEO_FOURCCS:
        fourcc = cv2.VideoWriter_fourcc(*fourcc_name)
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))
        if writer.isOpened():
            return writer, fourcc_name
        try:
            writer.release()
        except Exception:
            pass
    return None, None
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
        roi: Optional[tuple[int, int, int, int]] = None,
        focus_box: bool = False,
    ):
        """Run single-image YOLO + MobileNetV3 pipeline matching app.py.

        The uploaded PIL image is kept in strict RGB order. If ``roi`` is given
        (x, y, w, h in full-frame pixels), YOLO scans only that region and any
        detected boxes are mapped back to the full frame. When ``focus_box`` is
        true and YOLO finds nothing above ``yolo_conf``, MobileNet runs directly
        on the center ROI crop as a smart fallback labeled ``"Focused Item"``
        so a live demo never shows "nothing detected".
        """
        image_bgr = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
        h_img, w_img = image_bgr.shape[:2]
        fallback_used = False
        objects = []

        # Determine the scan region: full frame or a centered ROI (focus box).
        if roi is not None:
            rx, ry, rw, rh = [int(v) for v in roi]
            rx = max(0, min(rx, max(w_img - 1, 0)))
            ry = max(0, min(ry, max(h_img - 1, 0)))
            rw = max(1, min(rw, w_img - rx))
            rh = max(1, min(rh, h_img - ry))
        else:
            rx, ry, rw, rh = 0, 0, w_img, h_img

        scan_bgr = image_bgr[ry:ry + rh, rx:rx + rw]
        scan_rgb = cv2.cvtColor(scan_bgr, cv2.COLOR_BGR2RGB)

        with self.model_lock:
            results = self.yolo.predict(
                source=scan_rgb,
                conf=yolo_conf,
                iou=0.5,
                agnostic_nms=True,
                imgsz=640,
                verbose=False,
            )

            result = results[0]
            annotated = image_bgr.copy()
            is_single_class_yolo = len(self.yolo.names) == 1
            boxes_found = False

            if result.boxes is not None and len(result.boxes) > 0:
                boxes_found = True
                for box in result.boxes:
                    sx1, sy1, sx2, sy2 = box.xyxy[0].cpu().numpy().astype(int)
                    # Map detection coordinates from the scan region back to the full frame.
                    x1, y1, x2, y2 = sx1 + rx, sy1 + ry, sx2 + rx, sy2 + ry
                    yolo_id = int(box.cls.item())
                    yolo_score = float(box.conf.item())
                    yolo_class = self.yolo.names[yolo_id]

                    # 12% padding margin around the YOLO crop (matches training crops).
                    pad_x = int((x2 - x1) * CROP_PAD_FRAC)
                    pad_y = int((y2 - y1) * CROP_PAD_FRAC)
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

            if not boxes_found:
                if focus_box:
                    # Smart fallback: classify the center focus-box crop directly.
                    mobile_class, mobile_score, alt_class, alt_score = self.classify_crop(
                        scan_bgr,
                        return_top2=True,
                    )
                    fallback_used = True
                    if mobile_class is not None:
                        x1, y1, x2, y2 = rx, ry, rx + rw, ry + rh
                        final_class = mobile_class
                        display_label = f"{mobile_class} {mobile_score:.2f} (Focused Item)"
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
                            "yolo_class": "None",
                            "yolo_conf": 0.0,
                        })
                elif roi is None:
                    # No ROI: classify the full image as a last-resort fallback.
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
        """Annotate a video using YOLO + MobileNetV3 + 7-frame IoU tracker.

        Writes frames with OpenCV and guarantees a browser-playable MP4:
        H.264 via avc1 where supported, otherwise mp4v, with automatic ffmpeg
        transcoding (-c:v libx264 -pix_fmt yuv420p -movflags +faststart) when
        ffmpeg is installed and the written stream is not H.264.
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError("Could not open the uploaded video file.")

        writer = None
        writer_codec = None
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

            tracker = SimpleIoUTracker(iou_threshold=0.3, history_len=7, max_missed=10)
            is_single_class_yolo = len(self.yolo.names) == 1
            last_results = []
            summary_counts = Counter()

            frame_idx = 0
            processed_count = 0
            writer_ready = False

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

                # Lazily open the writer once the (even, resized) frame size is known.
                if not writer_ready:
                    writer, writer_codec = _open_cv_writer(output_path, fps, (w_img, h_img))
                    if writer is None:
                        raise RuntimeError(
                            "Could not initialize a video writer (no OpenCV codec available "
                            "and ffmpeg not installed)."
                        )
                    writer_ready = True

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

                                pad_x = int((x2 - x1) * CROP_PAD_FRAC)
                                pad_y = int((y2 - y1) * CROP_PAD_FRAC)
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

                writer.write(annotated)

                frame_idx += 1
                if progress_cb is not None and total_frames > 0:
                    progress_cb(min(0.99, frame_idx / total_frames), processed_count, frame_idx)

            writer.release()
            writer = None

            # Guarantee browser-playable H.264 output when ffmpeg is available.
            codec = _probe_video_codec(str(output_path))
            if codec != "h264":
                _transcode_to_h264(output_path, output_path)

            return {
                "summary_counts": dict(summary_counts.most_common()),
                "processed_frames": processed_count,
                "total_frames": frame_idx,
                "video_codec": writer_codec,
            }
        finally:
            cap.release()
            if writer is not None:
                try:
                    writer.release()
                except Exception:
                    pass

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