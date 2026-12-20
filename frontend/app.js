(() => {
  const MAX_BYTES = 100 * 1024 * 1024;
  const ALLOWED_IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".webp"];
  const ALLOWED_VIDEO_EXTS = [".mp4", ".avi", ".mov"];

  // Matches CLASS_COLORS in app.py (BGR -> HEX)
  let classColors = {
    Cardboard: "#d2822a",
    Glass: "#1eb4d2",
    Metal: "#788ca0",
    Organic: "#41af32",
    Other: "#808080",
    Paper: "#2887dc",
    Plastic: "#f0a523",
    Textile: "#aa4bb4",
    Uncertain: "#22c55e",
  };
  let knownClasses = [
    "Cardboard",
    "Glass",
    "Metal",
    "Organic",
    "Other",
    "Paper",
    "Plastic",
    "Textile",
  ];

  // State
  let selectedImageFile = null;
  let selectedImageUrl = null;
  let selectedVideoFile = null;
  let cameraStream = null;
  let lastSnapshotBlob = null;
  let videoPollTimer = null;

  // Helpers
  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function showError(msg) {
    const el = $("global-error");
    el.textContent = msg;
    el.hidden = false;
  }

  function clearError() {
    const el = $("global-error");
    el.textContent = "";
    el.hidden = true;
  }

  function getExt(name) {
    const idx = (name || "").lastIndexOf(".");
    return idx >= 0 ? name.slice(idx).toLowerCase() : "";
  }

  function getSettings() {
    return {
      yoloConf: parseFloat($("yolo-conf").value),
      clsThreshold: parseFloat($("cls-threshold").value),
      everyN: parseInt($("video-every-n").value, 10),
      imgsz: parseInt($("video-imgsz").value, 10),
    };
  }

  function colorFor(label) {
    return classColors[label] || "#2f9e5b";
  }

  // Optional decorative images: only show if loaded cleanly
  document.querySelectorAll("img.optional-img").forEach((img) => {
    img.addEventListener("load", () => img.classList.add("loaded"));
    img.addEventListener("error", () => img.classList.remove("loaded"));
    if (img.complete && img.naturalWidth > 0) {
      img.classList.add("loaded");
    }
  });

  // Tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      clearError();
      const target = btn.dataset.tab;
      document.querySelectorAll(".tab-btn").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", active ? "true" : "false");
      });
      document.querySelectorAll(".tab-panel").forEach((panel) => {
        const active = panel.id === `tab-${target}`;
        panel.classList.toggle("active", active);
        panel.hidden = !active;
      });
    });
  });

  // Settings collapsible
  const settingsBtn = $("settings-toggle");
  const settingsPanel = $("settings-panel");
  settingsBtn.addEventListener("click", () => {
    const isHidden = settingsPanel.hidden;
    settingsPanel.hidden = !isHidden;
    settingsBtn.setAttribute("aria-expanded", isHidden ? "true" : "false");
  });

  function bindRange(inputId, valueId, formatter = (v) => v) {
    const input = $(inputId);
    const out = $(valueId);
    const sync = () => {
      out.textContent = formatter(input.value);
    };
    input.addEventListener("input", sync);
    sync();
  }
  bindRange("yolo-conf", "yolo-conf-val", (v) => Number(v).toFixed(2));
  bindRange("cls-threshold", "cls-threshold-val", (v) => Number(v).toFixed(2));
  bindRange("video-every-n", "video-every-n-val");
  $("video-imgsz").addEventListener("change", (e) => {
    $("video-imgsz-val").textContent = e.target.value;
  });

  // Populate save-class select
  function populateClassSelect() {
    const sel = $("save-class-select");
    sel.innerHTML = knownClasses
      .map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`)
      .join("");
  }
  populateClassSelect();

  // Health check
  async function checkHealth() {
    try {
      const res = await fetch("/api/health");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (Array.isArray(data.classes) && data.classes.length) {
        knownClasses = data.classes;
        populateClassSelect();
      }
      if (data.class_colors) {
        classColors = { ...classColors, ...data.class_colors };
      }
      $("health-status").textContent =
        `Models ready — YOLO: ${data.yolo_model} | Classifier: ${data.mobilenet_model} (${data.mobilenet_arch}) | Device: ${data.device} | pad_to_square: ${data.pad_to_square}`;
    } catch (err) {
      $("health-status").textContent = `Could not reach backend (/api/health): ${err.message}`;
    }
  }
  checkHealth();

  // Shared results renderer for Upload Image & Camera Snapshot
  function renderImageResults(container, originalSrc, data) {
    const objects = data.objects || [];
    const counts = {};
    objects.forEach((o) => {
      counts[o.label] = (counts[o.label] || 0) + 1;
    });

    const warnings = [];
    if (data.fallback_used) {
      warnings.push(
        "YOLOv8 did not detect a bounding box (common for Organic, Textile, or close-up photos). MobileNetV3 classified the full image instead."
      );
    }
    if (objects.some((o) => o.confidence < 0.45)) {
      warnings.push(
        "One or more detections have low confidence (< 0.45). Check the 2nd choice column for close alternatives."
      );
    }

    const warningsHtml = warnings
      .map((w) => `<div class="alert alert-warning">⚠️ ${escapeHtml(w)}</div>`)
      .join("");

    const countCardsHtml = Object.entries(counts)
      .sort((a, b) => b[1] - a[1])
      .map(
        ([cls, cnt]) => `
        <div class="count-card" style="border-left-color: ${escapeHtml(colorFor(cls))}">
          <div class="count-card-label">${escapeHtml(cls)}</div>
          <div class="count-card-value">${cnt}</div>
        </div>`
      )
      .join("");

    const rowsHtml = objects
      .map(
        (o, idx) => `
        <tr>
          <td>${idx + 1}</td>
          <td><span class="class-badge" style="background: ${escapeHtml(colorFor(o.label))}">${escapeHtml(o.label)}</span></td>
          <td>${(o.confidence * 100).toFixed(1)}%</td>
          <td>${escapeHtml(o.second_choice || "-")}</td>
          <td>${escapeHtml(o.yolo_class)} (${Number(o.yolo_conf || 0).toFixed(2)})</td>
        </tr>`
      )
      .join("");

    const tableSection = objects.length
      ? `
        <div class="card">
          <h3 class="card-subtitle">Classification Summary (${objects.length} object${objects.length > 1 ? "s" : ""})</h3>
          <div class="count-cards">${countCardsHtml}</div>
          <div class="table-wrap">
            <table class="results-table">
              <thead>
                <tr>
                  <th>Object</th>
                  <th>Class</th>
                  <th>Confidence</th>
                  <th>2nd choice</th>
                  <th>YOLO class</th>
                </tr>
              </thead>
              <tbody>${rowsHtml}</tbody>
            </table>
          </div>
        </div>`
      : `<div class="alert alert-warning">No waste objects detected by YOLO.</div>`;

    container.innerHTML = `
      ${warningsHtml}
      <div class="compare-grid">
        <div class="card">
          <h3 class="card-subtitle">Original Image</h3>
          <div class="img-frame">
            <img src="${originalSrc}" alt="Original waste image" />
          </div>
        </div>
        <div class="card">
          <h3 class="card-subtitle">Detection &amp; Classification</h3>
          <div class="img-frame">
            <img src="data:image/jpeg;base64,${data.annotated_image}" alt="Annotated detection image" />
          </div>
        </div>
      </div>
      ${tableSection}
    `;
    container.hidden = false;
  }

  async function predictImageBlob(blobOrFile, filename) {
    const s = getSettings();
    const form = new FormData();
    form.append("file", blobOrFile, filename || blobOrFile.name || "image.jpg");
    form.append("yolo_conf", String(s.yoloConf));
    form.append("cls_threshold", String(s.clsThreshold));

    const res = await fetch("/api/predict/image", { method: "POST", body: form });
    if (!res.ok) {
      let detail = `Server error (${res.status})`;
      try {
        const err = await res.json();
        if (err.detail) detail = err.detail;
      } catch (_) {}
      throw new Error(detail);
    }
    return res.json();
  }

  // ==============================
  // TAB 1: UPLOAD IMAGE
  // ==============================
  const imageDropzone = $("image-dropzone");
  const imageInput = $("image-input");
  const uploadBtn = $("upload-analyze-btn");
  const clearBtn = $("upload-clear-btn");

  function setSelectedImage(file) {
    clearError();
    if (!file) return;
    if (file.size > MAX_BYTES) {
      showError("File is too large. Maximum allowed size is 100 MB.");
      return;
    }
    const ext = getExt(file.name);
    if (!ALLOWED_IMAGE_EXTS.includes(ext) && !file.type.startsWith("image/")) {
      showError("Invalid file type. Please choose a JPG, PNG, or WEBP image.");
      return;
    }

    if (selectedImageUrl) URL.revokeObjectURL(selectedImageUrl);
    selectedImageFile = file;
    selectedImageUrl = URL.createObjectURL(file);

    $("preview-img").src = selectedImageUrl;
    $("preview-filename").textContent = file.name;
    $("dropzone-empty").hidden = true;
    $("dropzone-preview").hidden = false;
    uploadBtn.disabled = false;
    clearBtn.hidden = false;
    $("image-results").hidden = true;
  }

  function clearSelectedImage() {
    if (selectedImageUrl) URL.revokeObjectURL(selectedImageUrl);
    selectedImageFile = null;
    selectedImageUrl = null;
    imageInput.value = "";
    $("dropzone-empty").hidden = false;
    $("dropzone-preview").hidden = true;
    uploadBtn.disabled = true;
    clearBtn.hidden = true;
    $("image-results").hidden = true;
  }

  imageDropzone.addEventListener("click", () => imageInput.click());
  imageDropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      imageInput.click();
    }
  });
  imageInput.addEventListener("change", (e) => setSelectedImage(e.target.files[0]));

  ["dragenter", "dragover"].forEach((evt) => {
    imageDropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      imageDropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    imageDropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      imageDropzone.classList.remove("dragover");
    });
  });
  imageDropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) setSelectedImage(file);
  });

  clearBtn.addEventListener("click", clearSelectedImage);

  uploadBtn.addEventListener("click", async () => {
    if (!selectedImageFile) return;
    clearError();
    $("image-loading").hidden = false;
    $("image-results").hidden = true;
    uploadBtn.disabled = true;

    try {
      const data = await predictImageBlob(selectedImageFile, selectedImageFile.name);
      renderImageResults($("image-results"), selectedImageUrl, data);
    } catch (err) {
      showError(err.message);
    } finally {
      $("image-loading").hidden = true;
      uploadBtn.disabled = !selectedImageFile;
    }
  });

  // ==============================
  // TAB 2: VIDEO
  // ==============================
  const videoDropzone = $("video-dropzone");
  const videoInput = $("video-input");
  const videoProcessBtn = $("video-process-btn");
  const videoClearBtn = $("video-clear-btn");

  function setSelectedVideo(file) {
    clearError();
    if (!file) return;
    if (file.size > MAX_BYTES) {
      showError("Video is too large. Maximum allowed size is 100 MB.");
      return;
    }
    const ext = getExt(file.name);
    if (!ALLOWED_VIDEO_EXTS.includes(ext)) {
      showError("Invalid video type. Please upload an MP4, AVI, or MOV file.");
      return;
    }
    selectedVideoFile = file;
    $("video-filename").textContent = `${file.name} (${(file.size / (1024 * 1024)).toFixed(1)} MB)`;
    $("video-dropzone-empty").hidden = true;
    $("video-dropzone-selected").hidden = false;
    videoProcessBtn.disabled = false;
    videoClearBtn.hidden = false;
    $("video-results").hidden = true;
  }

  function clearSelectedVideo() {
    if (videoPollTimer) {
      clearInterval(videoPollTimer);
      videoPollTimer = null;
    }
    selectedVideoFile = null;
    videoInput.value = "";
    $("video-dropzone-empty").hidden = false;
    $("video-dropzone-selected").hidden = true;
    videoProcessBtn.disabled = true;
    videoClearBtn.hidden = true;
    $("video-progress-card").hidden = true;
    $("video-results").hidden = true;
  }

  videoDropzone.addEventListener("click", () => videoInput.click());
  videoDropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      videoInput.click();
    }
  });
  videoInput.addEventListener("change", (e) => setSelectedVideo(e.target.files[0]));
  ["dragenter", "dragover"].forEach((evt) => {
    videoDropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      videoDropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    videoDropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      videoDropzone.classList.remove("dragover");
    });
  });
  videoDropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) setSelectedVideo(file);
  });
  videoClearBtn.addEventListener("click", clearSelectedVideo);

  videoProcessBtn.addEventListener("click", async () => {
    if (!selectedVideoFile) return;
    clearError();
    if (videoPollTimer) clearInterval(videoPollTimer);

    const s = getSettings();
    const form = new FormData();
    form.append("file", selectedVideoFile, selectedVideoFile.name);
    form.append("every_n", String(s.everyN));
    form.append("imgsz", String(s.imgsz));
    form.append("yolo_conf", String(s.yoloConf));
    form.append("cls_threshold", String(s.clsThreshold));

    videoProcessBtn.disabled = true;
    $("video-results").hidden = true;
    $("video-progress-card").hidden = false;
    $("video-progress-text").textContent = "Uploading video...";
    $("video-progress-pct").textContent = "0%";
    $("video-progress-fill").style.width = "0%";

    try {
      const res = await fetch("/api/predict/video", { method: "POST", body: form });
      if (!res.ok) {
        let detail = `Server error (${res.status})`;
        try {
          const err = await res.json();
          if (err.detail) detail = err.detail;
        } catch (_) {}
        throw new Error(detail);
      }
      const { job_id } = await res.json();

      videoPollTimer = setInterval(async () => {
        try {
          const jRes = await fetch(`/api/jobs/${job_id}`);
          if (!jRes.ok) throw new Error(`Job check failed (${jRes.status})`);
          const job = await jRes.json();

          const pct = Math.min(100, Math.max(0, Number(job.progress || 0)));
          $("video-progress-fill").style.width = `${pct}%`;
          $("video-progress-pct").textContent = `${pct.toFixed(0)}%`;

          if (job.status === "processing" || job.status === "queued") {
            $("video-progress-text").textContent =
              job.total_frames > 0
                ? `Processing frame ${job.total_frames} (${job.processed_frames} analyzed)...`
                : "Queued for processing...";
            return;
          }

          clearInterval(videoPollTimer);
          videoPollTimer = null;
          videoProcessBtn.disabled = false;

          if (job.status === "error") {
            $("video-progress-card").hidden = true;
            showError(job.error || "Video processing failed.");
            return;
          }

          $("video-progress-text").textContent = "Done!";
          $("video-player").src = job.video_url;
          $("video-download-link").href = job.video_url;

          const counts = job.summary_counts || {};
          const entries = Object.entries(counts);
          $("video-summary-body").innerHTML = entries.length
            ? entries
                .map(
                  ([cls, cnt]) => `
                  <tr>
                    <td><span class="class-badge" style="background: ${escapeHtml(colorFor(cls))}">${escapeHtml(cls)}</span></td>
                    <td>${cnt}</td>
                  </tr>`
                )
                .join("")
            : `<tr><td colspan="2">No waste objects detected.</td></tr>`;

          $("video-results").hidden = false;
        } catch (pollErr) {
          clearInterval(videoPollTimer);
          videoPollTimer = null;
          videoProcessBtn.disabled = false;
          showError(pollErr.message);
        }
      }, 900);
    } catch (err) {
      $("video-progress-card").hidden = true;
      videoProcessBtn.disabled = false;
      showError(err.message);
    }
  });

  // ==============================
  // TAB 3: CAMERA SNAPSHOT
  // ==============================
  const camVideo = $("camera-video");
  const camCanvas = $("camera-canvas");
  const camPlaceholder = $("camera-placeholder");
  const camStartBtn = $("camera-start-btn");
  const camSnapBtn = $("camera-snap-btn");
  const camStopBtn = $("camera-stop-btn");

  function stopCamera() {
    if (cameraStream) {
      cameraStream.getTracks().forEach((t) => t.stop());
      cameraStream = null;
    }
    camVideo.srcObject = null;
    camVideo.hidden = true;
    camPlaceholder.hidden = false;
    camSnapBtn.disabled = true;
    camStopBtn.hidden = true;
    camStartBtn.hidden = false;
  }

  camStartBtn.addEventListener("click", async () => {
    clearError();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showError("Camera API is not available in this browser or requires localhost/HTTPS.");
      return;
    }
    try {
      cameraStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment" },
        audio: false,
      });
      camVideo.srcObject = cameraStream;
      camVideo.hidden = false;
      camPlaceholder.hidden = true;
      camSnapBtn.disabled = false;
      camStopBtn.hidden = false;
      camStartBtn.hidden = true;
    } catch (err) {
      showError(`Could not access camera: ${err.message}`);
    }
  });

  camStopBtn.addEventListener("click", stopCamera);

  camSnapBtn.addEventListener("click", async () => {
    if (!cameraStream) return;
    clearError();
    const w = camVideo.videoWidth || 640;
    const h = camVideo.videoHeight || 480;
    camCanvas.width = w;
    camCanvas.height = h;
    camCanvas.getContext("2d").drawImage(camVideo, 0, 0, w, h);

    const dataUrl = camCanvas.toDataURL("image/jpeg", 0.92);
    const blob = await new Promise((resolve) => camCanvas.toBlob(resolve, "image/jpeg", 0.92));
    if (!blob) {
      showError("Could not capture photo from camera.");
      return;
    }
    lastSnapshotBlob = blob;

    $("camera-loading").hidden = false;
    $("camera-results").hidden = true;
    $("save-sample-card").hidden = true;
    $("save-sample-msg").hidden = true;
    camSnapBtn.disabled = true;

    try {
      const data = await predictImageBlob(blob, "snapshot.jpg");
      renderImageResults($("camera-results"), dataUrl, data);
      $("save-sample-card").hidden = false;
    } catch (err) {
      showError(err.message);
    } finally {
      $("camera-loading").hidden = true;
      camSnapBtn.disabled = !cameraStream;
    }
  });

  $("save-sample-btn").addEventListener("click", async () => {
    if (!lastSnapshotBlob) return;
    clearError();
    const chosen = $("save-class-select").value;
    const form = new FormData();
    form.append("file", lastSnapshotBlob, "snapshot.jpg");
    form.append("class_name", chosen);

    const msgEl = $("save-sample-msg");
    msgEl.hidden = true;
    try {
      const res = await fetch("/api/save-sample", { method: "POST", body: form });
      if (!res.ok) {
        let detail = `Save failed (${res.status})`;
        try {
          const err = await res.json();
          if (err.detail) detail = err.detail;
        } catch (_) {}
        throw new Error(detail);
      }
      const result = await res.json();
      msgEl.textContent = `✅ Saved to ${result.path}`;
      msgEl.hidden = false;
    } catch (err) {
      showError(err.message);
    }
  });
})();
