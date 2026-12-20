
from pathlib import Path
from collections import Counter, deque
from functools import partial
import threading
import time

import streamlit as st
import streamlit_webrtc as webrtc
import av
import cv2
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
MOBILENET_PATH = BASE_DIR / "weights" / "mobilenetv3_best.pth"

model_lock = threading.Lock()

INFERENCE_EVERY = 4
CLASSIFY_EVERY = 8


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
# 5. VIDEO PROCESSOR
# ==========================================

class WasteVideoProcessor:

    def __init__(
        self,
        model,
        classifier,
        classes,
        image_transform,
        device,
        use_square_pad,
        confidence,
        cls_confidence=0.60,
    ):

        self.model = model
        self.classifier = classifier
        self.classes = classes
        self.image_transform = image_transform
        self.device = device
        self.use_square_pad = use_square_pad
        self.confidence = confidence
        self.cls_confidence = cls_confidence
        self.tracker = SimpleIoUTracker(iou_threshold=0.3, history_len=7, max_missed=10)
        self.frame_count = 0
        self.last_results = []  # list of ((x1, y1, x2, y2), label, color)
        self.track_last_classified = {}  # track_id -> frame_count when MobileNet last ran
        self._last_frame_time = None
        self.fps = 0.0

    def _match_track(self, bbox, used_tids):
        best_tid = None
        best_iou = self.tracker.iou_threshold
        for tid, tr in self.tracker.tracks.items():
            if tid in used_tids:
                continue
            score = self.tracker._iou(bbox, tr["bbox"])
            if score >= best_iou:
                best_iou = score
                best_tid = tid
        return best_tid

    def _draw_last_results(self, image_bgr):
        for (x1, y1, x2, y2), label, color in self.last_results:
            draw_detection_box(image_bgr, x1, y1, x2, y2, label, color=color)

    def recv(self, frame):

        now = time.perf_counter()
        if self._last_frame_time is not None:
            dt = now - self._last_frame_time
            if dt > 0:
                inst_fps = 1.0 / dt
                self.fps = inst_fps if self.fps == 0.0 else (0.85 * self.fps + 0.15 * inst_fps)
        self._last_frame_time = now

        image = frame.to_ndarray(
            format="bgr24"
        )
        self.frame_count += 1
        should_infer = (self.frame_count % INFERENCE_EVERY == 1)

        try:

            if should_infer and model_lock.acquire(blocking=False):
                try:
                    # YOLO detection (agnostic_nms avoids overlapping boxes across classes)
                    results = self.model.predict(
                        source=image,
                        conf=self.confidence,
                        iou=0.5,
                        agnostic_nms=True,
                        imgsz=320,
                        max_det=5,
                        verbose=False
                    )

                    result = results[0]

                    # Utiliser YOLO pour la localisation, MobileNet pour le label
                    is_single_class_yolo = len(self.model.names) == 1
                    frame_detections = []
                    used_tids = set()
                    classified_bboxes = []

                    if result.boxes is not None:

                        for box in result.boxes:

                            x1, y1, x2, y2 = (
                                box.xyxy[0]
                                .cpu()
                                .numpy()
                                .astype(int)
                            )
                            bbox = (x1, y1, x2, y2)

                            yolo_id = int(box.cls.item())
                            yolo_score = float(box.conf.item())
                            yolo_class = self.model.names[yolo_id]

                            matched_tid = self._match_track(bbox, used_tids)
                            reuse_label = False
                            if matched_tid is not None:
                                used_tids.add(matched_tid)
                                tr = self.tracker.tracks[matched_tid]
                                last_cls_frame = self.track_last_classified.get(
                                    matched_tid, -CLASSIFY_EVERY
                                )
                                if (
                                    tr["history"]
                                    and (self.frame_count - last_cls_frame) < CLASSIFY_EVERY
                                ):
                                    maj_class = Counter(c for c, _ in tr["history"]).most_common(1)[0][0]
                                    maj_label = next(
                                        (lbl for c, lbl in reversed(tr["history"]) if c == maj_class),
                                        tr["history"][-1][1],
                                    )
                                    frame_detections.append((bbox, maj_class, maj_label))
                                    reuse_label = True

                            if not reuse_label:
                                # Extraire l'objet avec une légère marge de contexte (5%)
                                h_img, w_img = image.shape[:2]
                                pad_x = int((x2 - x1) * 0.05)
                                pad_y = int((y2 - y1) * 0.05)
                                crop = image[
                                    max(0, y1 - pad_y):min(h_img, y2 + pad_y),
                                    max(0, x1 - pad_x):min(w_img, x2 + pad_x)
                                ]

                                # Classification MobileNet (top-2)
                                class_name, score, alt_class, alt_score = classify_crop(
                                    crop,
                                    self.classifier,
                                    self.classes,
                                    self.image_transform,
                                    self.device,
                                    use_square_pad=self.use_square_pad,
                                    return_top2=True,
                                )

                                final_class, label = resolve_detection_label(
                                    class_name,
                                    score,
                                    alt_class,
                                    alt_score,
                                    yolo_class,
                                    yolo_score,
                                    self.cls_confidence,
                                    is_single_class_yolo,
                                )
                                frame_detections.append((bbox, final_class, label))
                                classified_bboxes.append(bbox)

                    smoothed = self.tracker.update(frame_detections)

                    # Record classification frame for newly or re-classified tracks
                    for bbox in classified_bboxes:
                        for tid, tr in self.tracker.tracks.items():
                            if tr["bbox"] == bbox and tr["missed"] == 0:
                                self.track_last_classified[tid] = self.frame_count
                                break

                    # Prune stale entries matching removed tracks
                    for tid in list(self.track_last_classified.keys()):
                        if tid not in self.tracker.tracks:
                            del self.track_last_classified[tid]

                    self.last_results = [
                        (
                            (x1, y1, x2, y2),
                            label,
                            CLASS_COLORS.get(final_class, (34, 197, 94)),
                        )
                        for (x1, y1, x2, y2), final_class, label in smoothed
                    ]
                finally:
                    model_lock.release()

            annotated = image.copy()
            self._draw_last_results(annotated)

            return av.VideoFrame.from_ndarray(
                annotated,
                format="bgr24"
            )

        except Exception as error:

            print("Video processing error:", error)

            return av.VideoFrame.from_ndarray(
                image,
                format="bgr24"
            )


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

st.sidebar.info(
    "YOLOv8 detects objects. "
    "MobileNetV3 classifies each detected crop."
)

fps_placeholder = st.sidebar.empty()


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

tab1, tab2 = st.tabs([
    "📁 Upload Image",
    "📹 Real-Time Detection"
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
# TAB 2: REAL-TIME DETECTION
# ==========================================

with tab2:

    st.header("📹 Real-Time Waste Detection")

    st.write(
        "Activate your webcam to detect and classify "
        "waste objects in real time."
    )

    st.info(
        "Allow camera access when your browser asks for permission."
    )

    ctx = webrtc.webrtc_streamer(

        key="ecosort-live-detection",

        mode=webrtc.WebRtcMode.SENDRECV,

        video_processor_factory=partial(
            WasteVideoProcessor,
            model=model,
            classifier=classifier,
            classes=classes,
            image_transform=image_transform,
            device=device,
            use_square_pad=use_square_pad,
            confidence=confidence,
            cls_confidence=cls_confidence
        ),

        media_stream_constraints={
            "video": {"width": 640, "height": 480, "frameRate": {"max": 15}},
            "audio": False
        },

        async_processing=True
    )

    if ctx.state.playing:

        st.success(
            "Live detection and classification are running!"
        )
        if ctx.video_processor is not None:
            fps_placeholder.metric("Webcam FPS", f"{ctx.video_processor.fps:.1f}")
        else:
            fps_placeholder.caption("Webcam FPS: —")

    else:

        fps_placeholder.caption("Webcam FPS: —")
        st.caption(
            "Click START to activate your webcam. "
            "Click STOP to end detection."
        )


# ==========================================
# 10. FOOTER
# ==========================================

st.divider()

st.caption(
    "EcoSort AI | YOLOv8 + MobileNetV3"
)
