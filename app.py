
from pathlib import Path
from collections import Counter, deque
from datetime import datetime
import tempfile
import threading

import streamlit as st
import cv2
import imageio
import numpy as np
import torch
import torch.nn as nn

from PIL import Image, ImageOps
from torchvision import models, transforms
from ultralytics import YOLO


# ==========================================
# 1. CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="EcoSort AI",
    page_icon="♻️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

YOLO_PATH = BASE_DIR / "weights" / "ecosort_best.pt"
MOBILENET_PATH = BASE_DIR / "weights" / "mobilenetv3_small_best.pth"

model_lock = threading.Lock()


@st.cache_resource
def configure_torch_threads():
    torch.set_num_threads(4)


configure_torch_threads()

# Couleurs BGR distinctes par catégorie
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


def pad_to_square(image: Image.Image, fill=(114, 114, 114)) -> Image.Image:
    w, h = image.size
    if w == h:
        return image
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), fill)
    canvas.paste(image, ((side - w) // 2, (side - h) // 2))
    return canvas


def file_mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


# ==========================================
# 2. CHARGEMENT YOLO
# ==========================================

@st.cache_resource
def load_yolo(_version: float):

    if not YOLO_PATH.exists():
        raise FileNotFoundError(
            f"YOLO model not found: {YOLO_PATH}"
        )

    return YOLO(str(YOLO_PATH))


# ==========================================
# 3. CHARGEMENT MOBILENETV3
# ==========================================

@st.cache_resource
def load_mobilenet(_version: float):

    if not MOBILENET_PATH.exists():
        raise FileNotFoundError(
            f"MobileNet model not found: {MOBILENET_PATH}"
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint = torch.load(
        MOBILENET_PATH,
        map_location=device,
        weights_only=True
    )

    classes = checkpoint["classes"]
    num_classes = len(classes)
    use_square_pad = bool(checkpoint.get("pad_to_square", False))
    arch = checkpoint.get("arch", "mobilenet_v3_small")

    if arch == "mobilenet_v3_large":
        classifier = models.mobilenet_v3_large(weights=None)
        classifier.classifier[3] = nn.Linear(
            classifier.classifier[3].in_features,
            num_classes
        )
    elif arch == "efficientnet_b0":
        classifier = models.efficientnet_b0(weights=None)
        classifier.classifier[1] = nn.Linear(
            classifier.classifier[1].in_features,
            num_classes
        )
    else:
        classifier = models.mobilenet_v3_small(weights=None)
        classifier.classifier[3] = nn.Linear(
            classifier.classifier[3].in_features,
            num_classes
        )

    classifier.load_state_dict(
        checkpoint["model_state_dict"]
    )

    classifier = classifier.to(device)
    classifier.eval()

    # Même preprocessing que la validation
    image_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return classifier, classes, image_transform, device, use_square_pad


# ==========================================
# 4. CLASSIFICATION D'UN OBJET
# ==========================================

def classify_crop(
    crop_bgr,
    classifier,
    classes,
    image_transform,
    device,
    use_square_pad=False,
    return_top2=False
):

    if crop_bgr.size == 0:
        if return_top2:
            return None, 0.0, None, 0.0
        return None, 0.0

    # BGR vers RGB
    crop_rgb = cv2.cvtColor(
        crop_bgr,
        cv2.COLOR_BGR2RGB
    )

    image = Image.fromarray(crop_rgb)
    if use_square_pad:
        image = pad_to_square(image)

    # Préparation de l'image
    tensor = image_transform(image)
    tensor = tensor.unsqueeze(0).to(device)

    # Prédiction
    with torch.inference_mode():

        outputs = classifier(tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )[0]

        k = min(2, len(classes))
        top_vals, top_idxs = torch.topk(probabilities, k=k)

    class_name = classes[top_idxs[0].item()]
    score = top_vals[0].item()

    if return_top2:
        if k > 1:
            return class_name, score, classes[top_idxs[1].item()], top_vals[1].item()
        return class_name, score, None, 0.0

    return class_name, score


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
        self.tracks = {}  # id -> {"bbox": (x1,y1,x2,y2), "history": deque, "missed": int}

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

            # Majority class over the last N predictions
            maj_class = Counter(c for c, _ in tr["history"]).most_common(1)[0][0]
            # Use the most recent label matching the majority class
            maj_label = next(
                (lbl for c, lbl in reversed(tr["history"]) if c == maj_class),
                label,
            )
            results.append((bbox, maj_class, maj_label))

        # Prune stale tracks
        for tid in list(self.tracks.keys()):
            if tid not in used_tracks:
                self.tracks[tid]["missed"] += 1
                if self.tracks[tid]["missed"] > self.max_missed:
                    del self.tracks[tid]

        return results


def draw_detection_box(image_bgr, x1, y1, x2, y2, label, color=(34, 197, 94)):
    h, w = image_bgr.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w - 1, x2), min(h - 1, y2)

    thickness = max(2, min(h, w) // 250)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.5, min(h, w) / 900)
    text_thickness = max(1, thickness - 1)

    cv2.rectangle(image_bgr, (x1, y1), (x2, y2), color, thickness)

    (text_w, text_h), baseline = cv2.getTextSize(
        label,
        font,
        font_scale,
        text_thickness
    )

    label_y1 = max(0, y1 - text_h - baseline - 8)
    label_y2 = label_y1 + text_h + baseline + 8
    label_x2 = min(w - 1, x1 + text_w + 10)

    cv2.rectangle(
        image_bgr,
        (x1, label_y1),
        (label_x2, label_y2),
        color,
        -1
    )

    cv2.putText(
        image_bgr,
        label,
        (x1 + 5, label_y2 - baseline - 4),
        font,
        font_scale,
        (255, 255, 255),
        text_thickness,
        cv2.LINE_AA
    )


# ==========================================
# 5. IMAGE & VIDEO HELPERS
# ==========================================

MAX_VIDEO_SECONDS = 60
MAX_VIDEO_SHORT_SIDE = 1080
MAX_VIDEO_LONG_SIDE = 1920
RESIZE_MAX_SIDE = 960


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

    # libx264 + yuv420p requires even width and height
    new_w = max(2, (new_w // 2) * 2)
    new_h = max(2, (new_h // 2) * 2)

    if new_w != w or new_h != h:
        return cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return frame_bgr


def analyze_image(
    image_pil: Image.Image,
    model,
    classifier,
    classes,
    image_transform,
    device,
    use_square_pad: bool,
    confidence: float,
    cls_confidence: float,
):
    """Run the single-image YOLO + MobileNetV3 detection and classification pipeline."""
    image_bgr = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
    h_img, w_img = image_bgr.shape[:2]
    used_fallback = False

    with model_lock:
        results = model.predict(
            source=image_pil,
            conf=confidence,
            iou=0.5,
            agnostic_nms=True,
            imgsz=640,
            verbose=False,
        )

        result = results[0]
        annotated = image_bgr.copy()
        predictions = []

        if result.boxes is not None and len(result.boxes) > 0:
            for index, box in enumerate(result.boxes):
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                yolo_id = int(box.cls.item())
                yolo_score = float(box.conf.item())
                yolo_class = model.names[yolo_id]

                pad_x = int((x2 - x1) * 0.05)
                pad_y = int((y2 - y1) * 0.05)
                crop = image_bgr[
                    max(0, y1 - pad_y):min(h_img, y2 + pad_y),
                    max(0, x1 - pad_x):min(w_img, x2 + pad_x),
                ]

                mobile_class, mobile_score, alt_class, alt_score = classify_crop(
                    crop,
                    classifier,
                    classes,
                    image_transform,
                    device,
                    use_square_pad=use_square_pad,
                    return_top2=True,
                )

                final_class, label = resolve_detection_label(
                    mobile_class,
                    mobile_score,
                    alt_class,
                    alt_score,
                    yolo_class,
                    yolo_score,
                    cls_confidence,
                    len(model.names) == 1,
                )

                draw_detection_box(
                    annotated,
                    x1,
                    y1,
                    x2,
                    y2,
                    label,
                    color=CLASS_COLORS.get(final_class, (34, 197, 94)),
                )

                predictions.append({
                    "Object": index + 1,
                    "Final class (MobileNet)": final_class,
                    "Confidence": round(mobile_score, 3),
                    "2nd choice": f"{alt_class} ({alt_score:.2f})" if alt_class else "-",
                    "YOLO class": yolo_class,
                    "YOLO conf": round(yolo_score, 3),
                    "Bounding Box": (x1, y1, x2, y2),
                })
        else:
            mobile_class, mobile_score, alt_class, alt_score = classify_crop(
                image_bgr,
                classifier,
                classes,
                image_transform,
                device,
                use_square_pad=use_square_pad,
                return_top2=True,
            )
            if mobile_class is not None:
                used_fallback = True
                label = f"{mobile_class} {mobile_score:.2f} (full)"
                draw_detection_box(
                    annotated,
                    0,
                    0,
                    w_img - 1,
                    h_img - 1,
                    label,
                    color=CLASS_COLORS.get(mobile_class, (34, 197, 94)),
                )
                predictions.append({
                    "Object": 1,
                    "Final class (MobileNet)": mobile_class,
                    "Confidence": round(mobile_score, 3),
                    "2nd choice": f"{alt_class} ({alt_score:.2f})" if alt_class else "-",
                    "YOLO class": "None",
                    "YOLO conf": 0.0,
                    "Bounding Box": (0, 0, w_img, h_img),
                })

    return annotated, predictions, used_fallback


def process_video_file(
    video_path: Path,
    model,
    classifier,
    classes,
    image_transform,
    device,
    use_square_pad: bool,
    confidence: float,
    cls_confidence: float,
    process_every_n: int,
    video_imgsz: int,
    progress_bar,
    preview_placeholder,
):
    """Annotate a video with YOLO + MobileNetV3 + IoU tracking and encode as H.264 MP4."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Could not open the uploaded video file.")

    out_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    out_path = Path(out_tmp.name)
    out_tmp.close()

    writer = None
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0 or fps > 120:
            fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        if orig_w > 0 and orig_h > 0:
            if min(orig_w, orig_h) > MAX_VIDEO_SHORT_SIDE or max(orig_w, orig_h) > MAX_VIDEO_LONG_SIDE:
                raise ValueError(
                    f"Video resolution ({orig_w}x{orig_h}) exceeds the maximum allowed 1080p "
                    f"({MAX_VIDEO_LONG_SIDE}x{MAX_VIDEO_SHORT_SIDE}). Please upload a smaller video."
                )

        if total_frames > 0:
            duration_s = total_frames / fps
            if duration_s > MAX_VIDEO_SECONDS:
                raise ValueError(
                    f"Video duration ({duration_s:.1f}s) exceeds the maximum allowed "
                    f"{MAX_VIDEO_SECONDS} seconds. Please upload a shorter clip."
                )

        writer = imageio.get_writer(
            str(out_path),
            fps=fps,
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=1,
        )

        tracker = SimpleIoUTracker(iou_threshold=0.3, history_len=7, max_missed=10)
        is_single_class_yolo = len(model.names) == 1
        last_results = []
        class_counts = Counter()

        frame_idx = 0
        processed_count = 0

        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            if frame_idx / fps > MAX_VIDEO_SECONDS:
                raise ValueError(
                    f"Video duration exceeds the maximum allowed {MAX_VIDEO_SECONDS} seconds. "
                    "Please upload a shorter clip."
                )

            frame_bgr = resize_frame_max_side(frame_bgr, RESIZE_MAX_SIDE)
            h_img, w_img = frame_bgr.shape[:2]

            if frame_idx % process_every_n == 0:
                processed_count += 1
                with model_lock:
                    results = model.predict(
                        source=frame_bgr,
                        conf=confidence,
                        iou=0.5,
                        agnostic_nms=True,
                        imgsz=video_imgsz,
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
                            yolo_class = model.names[yolo_id]

                            pad_x = int((x2 - x1) * 0.05)
                            pad_y = int((y2 - y1) * 0.05)
                            crop = frame_bgr[
                                max(0, y1 - pad_y):min(h_img, y2 + pad_y),
                                max(0, x1 - pad_x):min(w_img, x2 + pad_x),
                            ]

                            mobile_class, mobile_score, alt_class, alt_score = classify_crop(
                                crop,
                                classifier,
                                classes,
                                image_transform,
                                device,
                                use_square_pad=use_square_pad,
                                return_top2=True,
                            )

                            final_class, label = resolve_detection_label(
                                mobile_class,
                                mobile_score,
                                alt_class,
                                alt_score,
                                yolo_class,
                                yolo_score,
                                cls_confidence,
                                is_single_class_yolo,
                            )
                            frame_detections.append(((x1, y1, x2, y2), final_class, label))

                smoothed = tracker.update(frame_detections)
                last_results = [
                    (
                        (x1, y1, x2, y2),
                        label,
                        CLASS_COLORS.get(final_class, (34, 197, 94)),
                    )
                    for (x1, y1, x2, y2), final_class, label in smoothed
                ]
                for _, final_class, _ in smoothed:
                    class_counts[final_class] += 1

            annotated = frame_bgr.copy()
            for (x1, y1, x2, y2), label, color in last_results:
                draw_detection_box(annotated, x1, y1, x2, y2, label, color=color)

            frame_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            writer.append_data(frame_rgb)

            if frame_idx % process_every_n == 0 and (
                processed_count == 1 or processed_count % 3 == 0
            ):
                preview_placeholder.image(
                    frame_rgb,
                    caption=f"Live preview — frame {frame_idx + 1}"
                    + (f" / {total_frames}" if total_frames > 0 else ""),
                    width="stretch",
                )

            frame_idx += 1
            if total_frames > 0:
                progress_bar.progress(
                    min(1.0, frame_idx / total_frames),
                    text=f"Processing frame {frame_idx}/{total_frames} (every {process_every_n} frames)...",
                )

        progress_bar.progress(1.0, text=f"Done! Processed {processed_count} of {frame_idx} frames.")
        writer.close()
        writer = None

        video_bytes = out_path.read_bytes()
        return video_bytes, class_counts, processed_count, frame_idx
    finally:
        cap.release()
        if writer is not None:
            writer.close()
        if out_path.exists():
            out_path.unlink(missing_ok=True)


# ==========================================
# 6. INTERFACE
# ==========================================

st.title("♻️ EcoSort AI")

st.subheader(
    "AI-Powered Waste Detection System"
)

st.write(
    "Detect and classify waste using YOLOv8 "
    "and MobileNetV3."
)

st.divider()


# ==========================================
# 7. SIDEBAR
# ==========================================

st.sidebar.title("⚙️ Settings")

confidence = st.sidebar.slider(
    "YOLO Confidence Threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.25,
    step=0.05
)

cls_confidence = st.sidebar.slider(
    "Classifier Confidence Threshold",
    min_value=0.20,
    max_value=0.95,
    value=0.60,
    step=0.05
)

video_every_n = st.sidebar.slider(
    "Process every N frames",
    min_value=1,
    max_value=10,
    value=3,
    step=1
)

video_imgsz = st.sidebar.selectbox(
    "Video YOLO image size (imgsz)",
    options=[320, 416, 640],
    index=1
)

st.sidebar.info(
    "YOLOv8 detects objects. "
    "MobileNetV3 classifies each detected crop."
)


# ==========================================
# 8. CHARGEMENT DES DEUX MODELES
# ==========================================

try:

    model = load_yolo(file_mtime(YOLO_PATH))

    (
        classifier,
        classes,
        image_transform,
        device,
        use_square_pad
    ) = load_mobilenet(file_mtime(MOBILENET_PATH))

    st.sidebar.success("YOLOv8 loaded successfully!")
    st.sidebar.success("MobileNetV3 loaded successfully!")

    st.sidebar.write("YOLO classes:")
    st.sidebar.write(model.names)

    st.sidebar.write("MobileNet classes:")
    st.sidebar.write(classes)

    st.sidebar.write("Square padding:", use_square_pad)
    st.sidebar.write("Device:", device)

except Exception as error:

    st.error(f"Model loading error: {error}")
    st.stop()


# ==========================================
# 9. APPLICATION MODES
# ==========================================

tab1, tab2, tab3 = st.tabs([
    "📁 Upload Image",
    "🎬 Video",
    "📸 Camera snapshot"
])


# ==========================================
# TAB 1: UPLOAD IMAGE
# ==========================================

with tab1:

    st.header("Waste Detection and Classification")
    st.caption("Tip: Upload mode works best with one object per photo.")

    uploaded_file = st.file_uploader(
        "Upload a waste image",
        type=["jpg", "jpeg", "png"],
        key="image_upload"
    )

    if uploaded_file is not None:

        # Corriger l'orientation EXIF des photos prises au téléphone
        image = ImageOps.exif_transpose(
            Image.open(uploaded_file)
        ).convert("RGB")

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Original Image")

            st.image(
                image,
                width="stretch"
            )

        if st.button(
            "🔍 Detect and Classify Waste",
            type="primary"
        ):

            with st.spinner(
                "YOLO and MobileNet are analyzing the image..."
            ):

                image_bgr = cv2.cvtColor(
                    np.array(image),
                    cv2.COLOR_RGB2BGR
                )
                h_img, w_img = image_bgr.shape[:2]

                used_fallback = False

                with model_lock:

                    # YOLO detection (agnostic_nms supprime les doublons multi-classes)
                    results = model.predict(
                        source=image,
                        conf=confidence,
                        iou=0.5,
                        agnostic_nms=True,
                        imgsz=640,
                        verbose=False
                    )

                    result = results[0]

                    # Utiliser YOLO pour la localisation, MobileNet pour le label
                    annotated = image_bgr.copy()

                    predictions = []

                    if (
                        result.boxes is not None
                        and len(result.boxes) > 0
                    ):

                        for index, box in enumerate(result.boxes):

                            x1, y1, x2, y2 = (
                                box.xyxy[0]
                                .cpu()
                                .numpy()
                                .astype(int)
                            )

                            yolo_id = int(box.cls.item())
                            yolo_score = float(box.conf.item())

                            yolo_class = model.names[yolo_id]

                            # Crop de l'objet avec une légère marge de contexte (5%)
                            pad_x = int((x2 - x1) * 0.05)
                            pad_y = int((y2 - y1) * 0.05)
                            crop = image_bgr[
                                max(0, y1 - pad_y):min(h_img, y2 + pad_y),
                                max(0, x1 - pad_x):min(w_img, x2 + pad_x)
                            ]

                            # MobileNet classification
                            (
                                mobile_class,
                                mobile_score,
                                alt_class,
                                alt_score
                            ) = classify_crop(
                                crop,
                                classifier,
                                classes,
                                image_transform,
                                device,
                                use_square_pad=use_square_pad,
                                return_top2=True
                            )

                            final_class, label = resolve_detection_label(
                                mobile_class,
                                mobile_score,
                                alt_class,
                                alt_score,
                                yolo_class,
                                yolo_score,
                                cls_confidence,
                                len(model.names) == 1,
                            )

                            draw_detection_box(
                                annotated,
                                x1,
                                y1,
                                x2,
                                y2,
                                label,
                                color=CLASS_COLORS.get(final_class, (34, 197, 94))
                            )

                            predictions.append({
                                "Object": index + 1,
                                "Final class (MobileNet)": final_class,
                                "Confidence": round(mobile_score, 3),
                                "2nd choice": f"{alt_class} ({alt_score:.2f})" if alt_class else "-",
                                "YOLO class": yolo_class,
                                "YOLO conf": round(yolo_score, 3),
                                "Bounding Box": (x1, y1, x2, y2)
                            })
                    else:
                        # Fallback image entière (utile pour Organic, Textile ou gros plans)
                        (
                            mobile_class,
                            mobile_score,
                            alt_class,
                            alt_score
                        ) = classify_crop(
                            image_bgr,
                            classifier,
                            classes,
                            image_transform,
                            device,
                            use_square_pad=use_square_pad,
                            return_top2=True
                        )
                        if mobile_class is not None:
                            used_fallback = True
                            label = f"{mobile_class} {mobile_score:.2f} (full)"
                            draw_detection_box(
                                annotated,
                                0,
                                0,
                                w_img - 1,
                                h_img - 1,
                                label,
                                color=CLASS_COLORS.get(mobile_class, (34, 197, 94))
                            )
                            predictions.append({
                                "Object": 1,
                                "Final class (MobileNet)": mobile_class,
                                "Confidence": round(mobile_score, 3),
                                "2nd choice": f"{alt_class} ({alt_score:.2f})" if alt_class else "-",
                                "YOLO class": "None",
                                "YOLO conf": 0.0,
                                "Bounding Box": (0, 0, w_img, h_img)
                            })
                            

            # Résultat visuel
            with col2:

                st.subheader("Detection & Classification Results")

                st.image(
                    cv2.cvtColor(
                        annotated,
                        cv2.COLOR_BGR2RGB
                    ),
                    width="stretch"
                )

            st.divider()

            st.subheader("📊 Classification Results")

            if predictions:

                st.dataframe(
                    predictions,
                    width="stretch",
                    hide_index=True
                )

                st.metric(
                    "Total detected objects",
                    len(predictions)
                )

                col1, col2 = st.columns(2)

                with col1:

                    st.subheader("YOLO counts")

                    yolo_counts = Counter(
                        item["YOLO class"]
                        for item in predictions
                    )

                    for name, count in yolo_counts.items():

                        st.write(f"**{name} :** {count}")

                with col2:

                    st.subheader("MobileNet counts")

                    mobile_counts = Counter(
                        item["Final class (MobileNet)"]
                        for item in predictions
                        if item["Final class (MobileNet)"] is not None
                    )

                    for name, count in mobile_counts.items():

                        st.write(f"**{name} :** {count}")

                if used_fallback:
                    st.warning(
                        "YOLOv8 did not detect a bounding box (common for Organic, Textile, "
                        "or close-up photos). MobileNetV3 classified the full image instead."
                    )

                if any(item["Confidence"] < 0.45 for item in predictions):
                    st.warning(
                        "One or more detections have low confidence (< 0.45). "
                        "Check the '2nd choice' column for close alternatives."
                    )

                st.info(
                    "YOLOv8 locates each object (with class-agnostic NMS to remove "
                    "duplicate overlapping boxes) and MobileNetV3 assigns the label."
                )

            else:

                st.warning(
                    "No waste objects detected by YOLO."
                )


# ==========================================
# TAB 2: VIDEO
# ==========================================

with tab2:

    st.header("🎬 Video Waste Detection")
    st.caption(
        "Upload a short video (max 60 seconds, max 1080p). Frames are resized so the "
        "longest side is at most 960 px and labels are smoothed with a 7-frame IoU tracker."
    )

    uploaded_video = st.file_uploader(
        "Upload a waste video",
        type=["mp4", "avi", "mov"],
        key="video_upload"
    )

    if uploaded_video is not None:
        suffix = Path(uploaded_video.name).suffix.lower() or ".mp4"
        st.video(uploaded_video)

        if st.button("▶️ Process Video", type="primary", key="process_video_btn"):
            tmp_input = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            tmp_input_path = Path(tmp_input.name)
            try:
                tmp_input.write(uploaded_video.getvalue())
                tmp_input.close()

                progress_bar = st.progress(0, text="Preparing video...")
                preview_placeholder = st.empty()

                video_bytes, class_counts, processed_count, total_read = process_video_file(
                    video_path=tmp_input_path,
                    model=model,
                    classifier=classifier,
                    classes=classes,
                    image_transform=image_transform,
                    device=device,
                    use_square_pad=use_square_pad,
                    confidence=confidence,
                    cls_confidence=cls_confidence,
                    process_every_n=video_every_n,
                    video_imgsz=video_imgsz,
                    progress_bar=progress_bar,
                    preview_placeholder=preview_placeholder,
                )

                preview_placeholder.empty()
                st.success(
                    f"Video processed! Analyzed {processed_count} of {total_read} frames."
                )

                st.subheader("Annotated Video")
                st.video(video_bytes)

                out_filename = f"ecosort_{Path(uploaded_video.name).stem}.mp4"
                st.download_button(
                    label="⬇️ Download annotated video",
                    data=video_bytes,
                    file_name=out_filename,
                    mime="video/mp4",
                    width="stretch",
                )

                st.divider()
                st.subheader("📊 Video Detection Summary")
                if class_counts:
                    summary_rows = [
                        {"Class": cls_name, "Detections": count}
                        for cls_name, count in class_counts.most_common()
                    ]
                    st.dataframe(
                        summary_rows,
                        width="stretch",
                        hide_index=True,
                    )
                else:
                    st.warning("No waste objects were detected in this video.")

            except ValueError as err:
                st.error(str(err))
            except Exception as err:
                st.error(f"Video processing error: {err}")
            finally:
                tmp_input.close()
                if tmp_input_path.exists():
                    tmp_input_path.unlink(missing_ok=True)


# ==========================================
# TAB 3: CAMERA SNAPSHOT
# ==========================================

with tab3:

    st.header("📸 Camera Snapshot")
    st.caption(
        "Take a photo with your camera to run the same detection & classification pipeline "
        "as Upload Image. You can also save the photo to dataset/Webcam/<class>/ for training."
    )

    camera_photo = st.camera_input(
        "Take a photo of a waste object",
        key="camera_snapshot_input"
    )

    if camera_photo is not None:
        cam_image = ImageOps.exif_transpose(
            Image.open(camera_photo)
        ).convert("RGB")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Captured Photo")
            st.image(cam_image, width="stretch")

        with st.spinner("YOLO and MobileNet are analyzing the snapshot..."):
            annotated, cam_predictions, cam_fallback = analyze_image(
                image_pil=cam_image,
                model=model,
                classifier=classifier,
                classes=classes,
                image_transform=image_transform,
                device=device,
                use_square_pad=use_square_pad,
                confidence=confidence,
                cls_confidence=cls_confidence,
            )

        with col2:
            st.subheader("Detection & Classification Results")
            st.image(
                cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                width="stretch"
            )

        st.divider()
        st.subheader("📊 Classification Results")

        if cam_predictions:
            st.dataframe(
                cam_predictions,
                width="stretch",
                hide_index=True
            )
            st.metric("Total detected objects", len(cam_predictions))

            c1, c2 = st.columns(2)
            with c1:
                st.subheader("YOLO counts")
                for name, count in Counter(item["YOLO class"] for item in cam_predictions).items():
                    st.write(f"**{name} :** {count}")
            with c2:
                st.subheader("MobileNet counts")
                for name, count in Counter(
                    item["Final class (MobileNet)"]
                    for item in cam_predictions
                    if item["Final class (MobileNet)"] is not None
                ).items():
                    st.write(f"**{name} :** {count}")

            if cam_fallback:
                st.warning(
                    "YOLOv8 did not detect a bounding box (common for Organic, Textile, "
                    "or close-up photos). MobileNetV3 classified the full image instead."
                )

            if any(item["Confidence"] < 0.45 for item in cam_predictions):
                st.warning(
                    "One or more detections have low confidence (< 0.45). "
                    "Check the '2nd choice' column for close alternatives."
                )
        else:
            st.warning("No waste objects detected by YOLO.")

        st.divider()
        st.subheader("💾 Save Photo for Future Training")
        save_cols = st.columns([2, 1])
        with save_cols[0]:
            chosen_class = st.selectbox(
                "Select the true class",
                options=classes,
                key="webcam_save_class"
            )
        with save_cols[1]:
            st.write("")
            if st.button("Save to dataset/Webcam", key="webcam_save_btn", width="stretch"):
                save_dir = BASE_DIR / "dataset" / "Webcam" / chosen_class
                save_dir.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                save_path = save_dir / f"webcam_{stamp}.jpg"
                cam_image.save(save_path, format="JPEG", quality=95)
                st.success(f"Saved photo to `dataset/Webcam/{chosen_class}/{save_path.name}`")


# ==========================================
# 10. FOOTER
# ==========================================

st.divider()

st.caption(
    "EcoSort AI | YOLOv8 + MobileNetV3"
)
