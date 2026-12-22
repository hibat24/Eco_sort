p = open(r"c:\Users\HP\Eco_sort\backend\pipeline.py").read()
m = open(r"c:\Users\HP\Eco_sort\backend\main.py").read()
checks = [
    ("mobilenetv3_best.pth default", "mobilenetv3_best.pth" in p and "mobilenetv3_small_best.pth" not in p),
    ("CROP_PAD_FRAC 0.12", "CROP_PAD_FRAC = 0.12" in p),
    ("12% pad used twice", p.count("CROP_PAD_FRAC") >= 2),
    ("scan_rgb strict RGB", "scan_rgb = cv2.cvtColor(scan_bgr, cv2.COLOR_BGR2RGB)" in p),
    ("roi param", "roi: Optional[tuple[int, int, int, int]] = None" in p),
    ("focus_box param", "focus_box: bool = False" in p),
    ("focused item fallback", '"Focused Item"' in p),
    ("map coords back to full frame", "sx1 + rx" in p),
    ("ffmpeg helpers", "_open_cv_writer" in p and "_transcode_to_h264" in p and "_probe_video_codec" in p),
    ("OpenCV writer.write", "writer.write(annotated)" in p),
    ("libx264 transcode", '"-c:v", "libx264"' in p),
    ("yuv420p + faststart", '"-pix_fmt", "yuv420p"' in p and '"-movflags", "+faststart"' in p),
    ("imageio removed", "import imageio" not in p),
    ("dict return from process_video", '"video_codec"' in p and "summary_counts.most_common()" in p),
    ("main mode param", 'mode: str = Form("photo")' in m),
    ("main roi param", "roi: Optional[str] = Form(None)" in m),
    ("webcam default conf 0.15", 'default_conf = 0.15 if mode == "webcam" else 0.25' in m),
    ("conf floor 0.10", "max(0.10, min(0.95, float(yolo_conf)))" in m),
    ("focus_box flag", "focus_box = mode == \"webcam\" and roi_parsed is not None" in m),
    ("predict_image roi/focus_box args", "roi=roi_parsed," in m and "focus_box=focus_box," in m),
    ("video conf floor 0.10", "yolo_conf = max(0.10, min(0.95, float(yolo_conf)))" in m),
    ("dict result unpack", "result = pipe.process_video(" in m),
]
ok = True
for name, cond in checks:
    print("PASS" if cond else "FAIL", "-", name)
    ok = ok and cond
print("ALL BACKEND CHECKS PASSED" if ok else "SOME CHECKS FAILED")