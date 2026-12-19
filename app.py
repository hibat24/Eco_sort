
from pathlib import Path
from collections import Counter
from functools import partial
import threading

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

    # Même architecture que pendant l'entraînement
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
        confidence
    ):

        self.model = model
        self.classifier = classifier
        self.classes = classes
        self.image_transform = image_transform
        self.device = device
        self.use_square_pad = use_square_pad
        self.confidence = confidence

    def recv(self, frame):

        image = frame.to_ndarray(
            format="bgr24"
        )

        try:

            with model_lock:

                # YOLO detection (agnostic_nms avoids overlapping boxes across classes)
                results = self.model.predict(
                    source=image,
                    conf=self.confidence,
                    iou=0.5,
                    agnostic_nms=True,
                    imgsz=640,
                    verbose=False
                )

                result = results[0]

                # Utiliser YOLO pour la localisation, MobileNet pour le label
                annotated = image.copy()

                if result.boxes is not None:

                    for box in result.boxes:

                        x1, y1, x2, y2 = (
                            box.xyxy[0]
                            .cpu()
                            .numpy()
                            .astype(int)
                        )

                        yolo_id = int(box.cls.item())
                        yolo_score = float(box.conf.item())
                        yolo_class = self.model.names[yolo_id]

                        # Extraire l'objet avec une légère marge de contexte
                        h_img, w_img = image.shape[:2]
                        pad_x = int((x2 - x1) * 0.05)
                        pad_y = int((y2 - y1) * 0.05)
                        crop = image[
                            max(0, y1 - pad_y):min(h_img, y2 + pad_y),
                            max(0, x1 - pad_x):min(w_img, x2 + pad_x)
                        ]

                        # Classification MobileNet
                        class_name, score = classify_crop(
                            crop,
                            self.classifier,
                            self.classes,
                            self.image_transform,
                            self.device,
                            use_square_pad=self.use_square_pad
                        )

                        if class_name is not None:
                            final_class = class_name
                            label = f"{class_name} {score:.2f}"
                        else:
                            final_class = yolo_class
                            label = f"{yolo_class} {yolo_score:.2f}"

                        draw_detection_box(
                            annotated,
                            x1,
                            y1,
                            x2,
                            y2,
                            label,
                            color=CLASS_COLORS.get(final_class, (34, 197, 94))
                        )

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

tab1, tab2 = st.tabs([
    "📁 Upload Image",
    "📹 Real-Time Detection"
])


# ==========================================
# TAB 1: UPLOAD IMAGE
# ==========================================

with tab1:

    st.header("Waste Detection and Classification")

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
                use_container_width=True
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

                            if mobile_class is not None:
                                final_class = mobile_class
                                label = f"{mobile_class} {mobile_score:.2f}"
                            else:
                                final_class = yolo_class
                                label = f"{yolo_class} {yolo_score:.2f}"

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
                                "Final class (MobileNet)": mobile_class,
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
                    use_container_width=True
                )

            st.divider()

            st.subheader("📊 Classification Results")

            if predictions:

                st.dataframe(
                    predictions,
                    use_container_width=True,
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
            confidence=confidence
        ),

        media_stream_constraints={
            "video": True,
            "audio": False
        },

        async_processing=True
    )

    if ctx.state.playing:

        st.success(
            "Live detection and classification are running!"
        )

    else:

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
