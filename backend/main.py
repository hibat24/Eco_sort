"""FastAPI server for EcoSort AI (plain HTML/CSS/JS frontend + ML backend)."""

import base64
from contextlib import asynccontextmanager
from datetime import datetime
import io
from pathlib import Path
import shutil
import tempfile
import threading
from typing import Optional
import uuid

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from backend.pipeline import BASE_DIR, EcoSortPipeline

FRONTEND_DIR = BASE_DIR / "frontend"
MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov"}

TEMP_WORK_DIR = Path(tempfile.mkdtemp(prefix="ecosort_web_"))
OUTPUT_VIDEOS_DIR = TEMP_WORK_DIR / "videos"
OUTPUT_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)

pipeline: Optional[EcoSortPipeline] = None
jobs_lock = threading.Lock()
jobs: dict[str, dict] = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global pipeline
    pipeline = EcoSortPipeline()
    try:
        yield
    finally:
        shutil.rmtree(TEMP_WORK_DIR, ignore_errors=True)


app = FastAPI(title="EcoSort AI API", lifespan=lifespan)


def _get_pipeline() -> EcoSortPipeline:
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Models are not loaded yet.")
    return pipeline


async def _read_upload_limited(upload: UploadFile) -> bytes:
    """Read uploaded file enforcing MAX_UPLOAD_BYTES (100 MB)."""
    chunks = []
    total = 0
    while True:
        chunk = await upload.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="File is too large. Maximum allowed upload size is 100 MB.",
            )
        chunks.append(chunk)
    data = b"".join(chunks)
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    return data


def _validate_image_upload(upload: UploadFile) -> None:
    ext = Path(upload.filename or "").suffix.lower()
    ctype = (upload.content_type or "").lower()
    if ext not in IMAGE_EXTS and not ctype.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Invalid image file type. Please upload a JPG, JPEG, PNG, or WEBP image.",
        )


def _validate_video_upload(upload: UploadFile) -> str:
    ext = Path(upload.filename or "").suffix.lower()
    if ext not in VIDEO_EXTS:
        raise HTTPException(
            status_code=400,
            detail="Invalid video file type. Please upload an MP4, AVI, or MOV video.",
        )
    return ext


def _encode_jpeg_base64(image_bgr, quality: int = 90) -> str:
    ok, buffer = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode annotated image as JPEG.")
    return base64.b64encode(buffer.tobytes()).decode("ascii")
def _run_video_job(
    job_id: str,
    input_path: Path,
    output_path: Path,
    every_n: int,
    imgsz: int,
    yolo_conf: float,
    cls_threshold: float,
) -> None:
    pipe = _get_pipeline()
    with jobs_lock:
        jobs[job_id]["status"] = "processing"

    def on_progress(pct: float, processed_frames: int, total_read: int) -> None:
        with jobs_lock:
            if job_id in jobs:
                jobs[job_id]["progress"] = round(pct * 100.0, 1)
                jobs[job_id]["processed_frames"] = processed_frames
                jobs[job_id]["total_frames"] = total_read

    try:
        result = pipe.process_video(
            video_path=input_path,
            output_path=output_path,
            every_n=every_n,
            imgsz=imgsz,
            yolo_conf=yolo_conf,
            cls_threshold=cls_threshold,
            progress_cb=on_progress,
        )
        with jobs_lock:
            jobs[job_id].update({
                "status": "done",
                "progress": 100.0,
                "summary_counts": result.get("summary_counts", {}),
                "video_url": f"/api/videos/{job_id}.mp4",
                "processed_frames": result.get("processed_frames", 0),
                "total_frames": result.get("total_frames", 0),
                "video_codec": result.get("video_codec"),
            })
    except Exception as exc:
        if output_path.exists():
            output_path.unlink(missing_ok=True)
        with jobs_lock:
            jobs[job_id].update({
                "status": "error",
                "error": str(exc),
            })
    finally:
        if input_path.exists():
            input_path.unlink(missing_ok=True)


@app.get("/api/health")
def api_health():
    return _get_pipeline().health_info()


@app.post("/api/predict/image")
async def api_predict_image(
    file: UploadFile = File(...),
    mode: str = Form("photo"),
    yolo_conf: Optional[float] = Form(None),
    cls_threshold: float = Form(0.60),
    roi: Optional[str] = Form(None),
):
    pipe = _get_pipeline()
    _validate_image_upload(file)

    mode = (mode or "photo").lower()
    if mode not in ("photo", "video", "webcam"):
        mode = "photo"

    # Webcam runs at a lower default threshold so small/distant items (incl. glass)
    # are not missed during a live demo; photo/video keep the stricter default.
    default_conf = 0.15 if mode == "webcam" else 0.25
    if yolo_conf is None:
        yolo_conf = default_conf
    yolo_conf = max(0.10, min(0.95, float(yolo_conf)))
    cls_threshold = max(0.05, min(0.99, float(cls_threshold)))

    # Optional center ROI (focus box) as "x,y,w,h" in full-frame pixels.
    roi_parsed: Optional[tuple[int, int, int, int]] = None
    if roi:
        try:
            parts = [float(v) for v in roi.replace(" ", "").split(",")]
            if len(parts) == 4:
                roi_parsed = (int(round(parts[0])), int(round(parts[1])),
                              int(round(parts[2])), int(round(parts[3])))
        except ValueError:
            roi_parsed = None

    focus_box = mode == "webcam" and roi_parsed is not None

    raw = await _read_upload_limited(file)
    try:
        with Image.open(io.BytesIO(raw)) as img:
            image_pil = ImageOps.exif_transpose(img).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not decode image: {exc}") from exc

    width, height, objects, fallback_used, annotated_bgr = pipe.predict_image(
        image_pil=image_pil,
        yolo_conf=yolo_conf,
        cls_threshold=cls_threshold,
        roi=roi_parsed,
        focus_box=focus_box,
    )

    return {
        "width": width,
        "height": height,
        "objects": objects,
        "fallback_used": fallback_used,
        "focus_box": focus_box,
        "mode": mode,
        "annotated_image": _encode_jpeg_base64(annotated_bgr),
    }
@app.post("/api/predict/video")
async def api_predict_video(
    file: UploadFile = File(...),
    every_n: int = Form(3),
    imgsz: int = Form(416),
    yolo_conf: float = Form(0.25),
    cls_threshold: float = Form(0.60),
):
    _get_pipeline()
    ext = _validate_video_upload(file)
    every_n = max(1, min(15, int(every_n)))
    if imgsz not in (320, 416, 640):
        imgsz = 416
    yolo_conf = max(0.10, min(0.95, float(yolo_conf)))
    cls_threshold = max(0.05, min(0.99, float(cls_threshold)))

    raw = await _read_upload_limited(file)

    job_id = uuid.uuid4().hex
    input_path = TEMP_WORK_DIR / f"in_{job_id}{ext}"
    output_path = OUTPUT_VIDEOS_DIR / f"{job_id}.mp4"
    input_path.write_bytes(raw)

    with jobs_lock:
        jobs[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "progress": 0.0,
            "summary_counts": {},
            "video_url": None,
            "error": None,
            "processed_frames": 0,
            "total_frames": 0,
        }

    thread = threading.Thread(
        target=_run_video_job,
        args=(job_id, input_path, output_path, every_n, imgsz, yolo_conf, cls_threshold),
        daemon=True,
    )
    thread.start()

    return {"job_id": job_id, "status": "queued"}


@app.get("/api/jobs/{job_id}")
def api_job_status(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        return dict(job)


@app.get("/api/videos/{video_file}")
def api_get_video(video_file: str):
    safe_name = Path(video_file).name
    if not safe_name.endswith(".mp4"):
        raise HTTPException(status_code=400, detail="Invalid video filename.")
    path = OUTPUT_VIDEOS_DIR / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Video not found.")
    return FileResponse(path, media_type="video/mp4", filename=f"ecosort_{safe_name}")


@app.post("/api/save-sample")
async def api_save_sample(
    file: UploadFile = File(...),
    class_name: str = Form(...),
):
    pipe = _get_pipeline()
    _validate_image_upload(file)

    if class_name not in pipe.classes:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid class '{class_name}'. Allowed classes: {pipe.classes}",
        )

    raw = await _read_upload_limited(file)
    try:
        with Image.open(io.BytesIO(raw)) as img:
            image_pil = ImageOps.exif_transpose(img).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not decode image: {exc}") from exc

    save_dir = BASE_DIR / "dataset" / "Webcam" / class_name
    save_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    save_path = save_dir / f"webcam_{stamp}.jpg"
    image_pil.save(save_path, format="JPEG", quality=95)

    rel_path = save_path.relative_to(BASE_DIR).as_posix()
    return {"saved": True, "path": rel_path, "class_name": class_name}


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")