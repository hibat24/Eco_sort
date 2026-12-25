(() => {
  "use strict";

  const MAX_BYTES = 100 * 1024 * 1024;
  const WEBCAM_FPS_LIMIT = 5;
  const WEBCAM_COOLDOWN_MS = 220;

  const SMOOTH_WINDOW = 5;
  const CO2_PER_ITEM_KG = 0.25;
  const DAILY_GOAL = 10;

  const RANKS = [
    { min: 0, name: "Sorting Sprout" },
    { min: 3, name: "Eco Explorer" },
    { min: 6, name: "Sorting Hero" },
  ];

  const CATEGORY_KEYS = ["Plastic", "Glass", "Metal", "Paper", "Organic"];

  const BIN_INFO = {
    Glass: {
      name: "Green Glass Bin",
      guidance: "Drop off at glass bank or bin",
      tips: new Array(
        "Rinse out residue and remove metal lid first.",
        "Tip: Metal caps go in the metal bin!",
        "Reuse idea: Turn clean jars into spice, tea, or pen holders."
      ),
    },
    Plastic: {
      name: "Yellow Recycling Bin",
      guidance: "Place in yellow plastics and packaging bin",
      tips: new Array(
        "Empty all liquid and crush bottle to save space.",
        "Tip: Keep the plastic cap screwed on!",
        "Reuse idea: Cut the bottom half into a seedling pot or scoop."
      ),
    },
    Metal: {
      name: "Yellow Recycling Bin",
      guidance: "Place in yellow cans and metals bin",
      tips: new Array(
        "Rinse food residue from cans before recycling.",
        "Tip: Do not crush aerosol cans.",
        "Reuse idea: Smooth the rim of tin cans for desk or herb pots."
      ),
    },
    Paper: {
      name: "Blue Paper and Cardboard Bin",
      guidance: "Drop into blue paper recycling bin",
      tips: new Array(
        "Keep paper clean and dry before tossing.",
        "Tip: Greasy pizza boxes go in compost or general waste.",
        "Reuse idea: Cut clean one-sided sheets into scratch notepads."
      ),
    },
    Cardboard: {
      name: "Blue Paper and Cardboard Bin",
      guidance: "Flatten and place in blue cardboard bin",
      tips: new Array(
        "Flatten boxes flat to save bin space.",
        "Tip: Remove plastic packing tape if possible.",
        "Reuse idea: Trim panels into drawer dividers or cable organizers."
      ),
    },
    Organic: {
      name: "Brown Compost Bin",
      guidance: "Toss into brown organic compost bin",
      tips: new Array(
        "Remove any fruit stickers or plastic wrappers.",
        "Tip: Great for turning scraps into rich soil!",
        "Reuse idea: Simmer citrus peels in water as a natural cleaner."
      ),
    },
    Other: {
      name: "General Waste Bin",
      guidance: "Dispose in regular household bin",
      tips: new Array(
        "Make sure no recyclable parts can be separated.",
        "Tip: Keeping non-recyclables out protects clean batches!",
        "Reuse idea: Check if intact pieces work for repairs or crafts."
      ),
    },
  };


  const $ = (id) => document.getElementById(id);

  const els = {
    streakValue: $("streak-value"),
    rankValue: $("rank-value"),
    error: $("global-error"),
    modeBtns: document.querySelectorAll(".mode-btn"),
    stageModeTitle: $("stage-mode-title"),
    webcamToggleBtn: $("webcam-toggle-btn"),
    webcamFocusBtn: $("webcam-focus-btn"),
    clearMediaBtn: $("clear-media-btn"),
    liveBadge: $("live-badge"),
    uploadZone: $("upload-zone"),
    uploadTitle: $("upload-title"),
    uploadSub: $("upload-sub"),
    photoInput: $("photo-input"),
    videoInput: $("video-input"),
    webcamPlaceholder: $("webcam-placeholder"),
    webcamVideo: $("webcam-video"),
    webcamCanvas: $("webcam-canvas"),
    stageImg: $("stage-img"),
    resultVideo: $("result-video"),
    focusBox: $("focus-box"),
    videoProgressOverlay: $("video-progress-overlay"),
    videoProgressText: $("video-progress-text"),
    videoProgressFill: $("video-progress-fill"),
    photoLoading: $("photo-loading"),
    statusText: $("status-text"),
    downloadVideoBtn: $("download-video-btn"),
    quickSnapshotBtn: $("quick-snapshot-btn"),
    drawerToggle: $("drawer-toggle"),
    slidersToggle: $("sliders-toggle"),
    drawer: $("webcam-drawer"),
    webYolo: $("web-yolo-conf"),
    webYoloVal: $("web-yolo-val"),
    webCls: $("web-cls-threshold"),
    webClsVal: $("web-cls-val"),
    saveClassSelect: $("web-save-class"),
    saveSampleBtn: $("web-save-sample-btn"),
    saveMsg: $("web-save-msg"),
    mochiSvg: $("mochi-svg"),
    mochiText: $("mochi-text"),
    destName: $("dest-name"),
    destGuidance: $("dest-guidance"),
    tipsList: $("tips-list"),
    goalText: $("goal-text"),
    goalFill: $("goal-fill"),
    impactGrid: $("impact-grid"),
    co2Value: $("co2-value"),
    logBtn: $("log-item-btn"),
    logMsg: $("log-msg"),
  };

  const SESSION_KEY = "ecosort_mochi_session_v2";
  let session = { streak: 0, totalSorted: 0, counts: {}, co2Kg: 0 };
  try {
    const saved = JSON.parse(localStorage.getItem(SESSION_KEY) || "{}");
    if (saved && typeof saved === "object") {
      session = {
        streak: Number(saved.streak || 0),
        totalSorted: Number(saved.totalSorted || 0),
        counts: saved.counts || {},
        co2Kg: Number(saved.co2Kg || 0),
      };
    }
  } catch (_) { }

  let currentMode = "photo";
  let lastDetectedLabel = null;
  let webcamStream = null;
  let webcamRunning = false;
  let capturedSampleBlob = null;
  let webcamTimer = null;
  let pendingRequest = false;
  let focusBoxOn = true;
  let videoPollTimer = null;
  const smoothHistory = new Array();

  function showError(msg) {
    els.error.textContent = msg;
    els.error.hidden = false;
  }

  function clearError() {
    els.error.hidden = true;
  }

  function updateImpactUI() {
    els.streakValue.textContent = `${session.streak} Item${session.streak === 1 ? "" : "s"}`;
    let rank = RANKS.at(0).name;
    for (const r of RANKS) {
      if (session.streak >= r.min) rank = r.name;
    }
    els.rankValue.textContent = rank;

    els.goalText.textContent = `Daily Goal: ${Math.min(session.totalSorted, DAILY_GOAL)}/${DAILY_GOAL} sorted!`;
    els.goalFill.style.width = `${Math.min(100, (session.totalSorted / DAILY_GOAL) * 100)}%`;
    els.co2Value.textContent = `${session.co2Kg.toFixed(2)}kg`;

    els.impactGrid.innerHTML = CATEGORY_KEYS.map(
      (key) => `<span class="impact-chip">${key} <strong>${session.counts[key] || 0}</strong></span>`
    ).join("");
  }

  function setMood(mood, message) {
    els.mochiSvg.className.baseVal = `mochi-svg mood-${mood}`;
    els.mochiText.textContent = message;
  }

  function applyDetectionToCards(label, confidence) {
    const clsThreshold = Number(els.webCls.value);
    if (!label) {
      lastDetectedLabel = null;
      els.logBtn.disabled = true;
      setMood("thinking", "Hmm, I couldn't spot an item. Try moving closer or adjusting lighting!");
      els.statusText.textContent = "No item detected — try again";
      return;
    }

    lastDetectedLabel = label;
    els.logBtn.disabled = false;

    const info = BIN_INFO[label] || BIN_INFO.Other;
    els.destName.textContent = info.name;
    els.destGuidance.textContent = info.guidance;
    els.tipsList.innerHTML = info.tips.map((t) => `<li>${t}</li>`).join("");

    if (confidence >= clsThreshold) {
      setMood("happy", `Yay! That's recyclable ${label.toLowerCase()}!`);
      els.statusText.textContent = `Locked on: ${label} (${Math.round(confidence * 100)}%)`;
    } else {
      setMood("thinking", `Looks like ${label}, hold steady so I can be sure!`);
      els.statusText.textContent = "Holding still... detecting item!";
    }
  }

  function resetCards() {
    lastDetectedLabel = null;
    els.logBtn.disabled = true;
    els.destName.textContent = "Waiting for scan...";
    els.destGuidance.textContent = "Upload or scan an item";
    els.tipsList.innerHTML = `
      <li>Scan any bottle, can, paper, or glass item.</li>
      <li>Mochi will show you how to prep it before tossing.</li>
    `;
    setMood("idle", "Show me a waste item and I'll help you sort it!");
  }

  function switchMode(mode) {
    currentMode = mode;
    clearError();
    stopWebcam();
    if (videoPollTimer) {
      clearInterval(videoPollTimer);
      videoPollTimer = null;
    }
    smoothHistory.length = 0;

    els.modeBtns.forEach((b) => {
      const active = b.dataset.mode === mode;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", active ? "true" : "false");
    });

    els.stageImg.hidden = true;
    els.resultVideo.hidden = true;
    els.downloadVideoBtn.hidden = true;
    els.clearMediaBtn.hidden = true;
    els.videoProgressOverlay.hidden = true;
    els.photoLoading.hidden = true;
    resetCards();

    if (mode === "photo") {
      els.stageModeTitle.textContent = "Photo Upload Feed";
      els.webcamToggleBtn.hidden = true;
      els.webcamFocusBtn.hidden = true;
      els.liveBadge.hidden = true;
      els.focusBox.hidden = true;
      els.webcamPlaceholder.hidden = true;
      els.quickSnapshotBtn.hidden = true;
      els.uploadZone.hidden = false;
      els.uploadTitle.textContent = "Drag and drop a waste photo here";
      els.uploadSub.textContent = "or click to browse (JPG, PNG, WEBP — max 100 MB)";
      els.statusText.textContent = "Drop a photo to scan instantly!";
    } else if (mode === "video") {
      els.stageModeTitle.textContent = "Video Upload Feed";
      els.webcamToggleBtn.hidden = true;
      els.webcamFocusBtn.hidden = true;
      els.liveBadge.hidden = true;
      els.focusBox.hidden = true;
      els.webcamPlaceholder.hidden = true;
      els.quickSnapshotBtn.hidden = true;
      els.uploadZone.hidden = false;
      els.uploadTitle.textContent = "Drag and drop a waste video here";
      els.uploadSub.textContent = "or click to browse (MP4, AVI, MOV — max 100 MB)";
      els.statusText.textContent = "Upload a short clip to analyze!";
    } else {
      els.stageModeTitle.textContent = "Live Webcam Feed";
      els.webcamToggleBtn.hidden = false;
      els.webcamFocusBtn.hidden = false;
      els.uploadZone.hidden = true;
      els.webcamPlaceholder.hidden = false;
      els.quickSnapshotBtn.hidden = true;
      els.statusText.textContent = "Click Start Camera to begin live sorting!";
    }
  }

  els.modeBtns.forEach((btn) => {
    btn.addEventListener("click", () => switchMode(btn.dataset.mode));
  });

  els.uploadZone.addEventListener("click", () => {
    if (currentMode === "photo") els.photoInput.click();
    else if (currentMode === "video") els.videoInput.click();
  });

  ["dragenter", "dragover"].forEach((ev) => {
    els.uploadZone.addEventListener(ev, (e) => {
      e.preventDefault();
      els.uploadZone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((ev) => {
    els.uploadZone.addEventListener(ev, (e) => {
      e.preventDefault();
      els.uploadZone.classList.remove("dragover");
    });
  });
  els.uploadZone.addEventListener("drop", (e) => {
    const file = e.dataTransfer && e.dataTransfer.files ? e.dataTransfer.files.item(0) : null;
    if (!file) return;
    if (currentMode === "photo") analyzePhotoFile(file);
    else if (currentMode === "video") analyzeVideoFile(file);
  });
  els.photoInput.addEventListener("change", (e) => {
    const file = e.target.files ? e.target.files.item(0) : null;
    if (file) analyzePhotoFile(file);
  });
  els.videoInput.addEventListener("change", (e) => {
    const file = e.target.files ? e.target.files.item(0) : null;
    if (file) analyzeVideoFile(file);
  });
  els.clearMediaBtn.addEventListener("click", () => switchMode(currentMode));
  async function analyzePhotoFile(file) {
    if (file.size > MAX_BYTES) return showError("File exceeds 100 MB limit.");
    clearError();
    els.uploadZone.hidden = true;
    els.photoLoading.hidden = false;
    els.statusText.textContent = "Analyzing photo...";
    try {
      const form = new FormData();
      form.append("file", file, file.name);
      form.append("mode", "photo");
      form.append("yolo_conf", String(Number(els.webYolo.value)));
      form.append("cls_threshold", String(Number(els.webCls.value)));
      const res = await fetch("/api/predict/image", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Photo prediction failed.");
      els.stageImg.src = `data:image/jpeg;base64,${data.annotated_image}`;
      els.stageImg.hidden = false;
      els.clearMediaBtn.hidden = false;
      const objects = Array.isArray(data.objects) ? data.objects : new Array();
      const top = objects.at(0) || null;
      applyDetectionToCards(top ? top.label : null, top ? top.confidence : 0);
    } catch (err) {
      showError(err.message);
      els.uploadZone.hidden = false;
    } finally {
      els.photoLoading.hidden = true;
      els.photoInput.value = "";
    }
  }
  async function analyzeVideoFile(file) {
    if (file.size > MAX_BYTES) return showError("Video exceeds 100 MB limit.");
    clearError();
    els.uploadZone.hidden = true;
    els.videoProgressOverlay.hidden = false;
    els.videoProgressText.textContent = "Uploading video...";
    els.videoProgressFill.style.width = "5%";
    try {
      const form = new FormData();
      form.append("file", file, file.name);
      form.append("every_n", "3");
      form.append("imgsz", "416");
      form.append("yolo_conf", String(Math.min(Number(els.webYolo.value), 0.18)));
      form.append("cls_threshold", String(Number(els.webCls.value)));
      const res = await fetch("/api/predict/video", { method: "POST", body: form });
      const startData = await res.json();
      if (!res.ok) throw new Error(startData.detail || "Video upload failed.");
      const jobId = startData.job_id;
      videoPollTimer = setInterval(async () => {
        try {
          const jRes = await fetch(`/api/jobs/${jobId}`);
          const job = await jRes.json();
          const pct = Math.min(100, Math.round(Number(job.progress || 0)));
          els.videoProgressFill.style.width = `${pct}%`;
          els.videoProgressText.textContent = `Scanning video frames... ${pct}%`;

          if (job.status === "done") {
            clearInterval(videoPollTimer);
            videoPollTimer = null;
            els.videoProgressOverlay.hidden = true;
            els.resultVideo.src = job.video_url || "/api/videos/" + jobId + ".mp4";
            els.resultVideo.hidden = false;
            els.downloadVideoBtn.href = els.resultVideo.src;
            els.downloadVideoBtn.hidden = false;
            els.clearMediaBtn.hidden = false;

            const entries = Object.entries(job.summary_counts || {}).sort((a, b) => b[1] - a[1]);
            const topEntry = entries[0] || null;
            const topLabel = topEntry ? topEntry[0] : null;
            applyDetectionToCards(topLabel, topLabel ? 0.9 : 0);
            els.statusText.textContent = topLabel
              ? "Video complete — top item: " + topLabel
              : "Video complete!";
          } else if (job.status === "error") {
            clearInterval(videoPollTimer);
            videoPollTimer = null;
            els.videoProgressOverlay.hidden = true;
            els.uploadZone.hidden = false;
            showError(job.error || "Video processing failed.");
          }
        } catch (pollErr) {
          clearInterval(videoPollTimer);
          videoPollTimer = null;
          els.videoProgressOverlay.hidden = true;
          showError(`Error fetching job status: ${pollErr.message}`);
        }
      }, 750);
    } catch (err) {
      els.videoProgressOverlay.hidden = true;
      els.uploadZone.hidden = false;
      showError(err.message);
    } finally {
      els.videoInput.value = "";
    }
  }

  async function startWebcam() {
    clearError();
    try {
      webcamStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment", width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
      els.webcamVideo.srcObject = webcamStream;
      els.webcamVideo.style.position = "absolute";
      els.webcamVideo.style.inset = "0";
      els.webcamVideo.style.opacity = "1";
      els.webcamPlaceholder.hidden = true;
      els.webcamVideo.hidden = false;
      els.liveBadge.hidden = false;
      els.focusBox.hidden = !focusBoxOn;
      els.quickSnapshotBtn.hidden = false;
      els.webcamToggleBtn.textContent = "Stop Camera";
      webcamRunning = true;
      smoothHistory.length = 0;

      runWebcamLoop();
    } catch (err) {
      showError("Camera error: " + err.message);
    }
  }

  function stopWebcam() {
    webcamRunning = false;
    capturedSampleBlob = null;
    if (webcamStream) {
      webcamStream.getTracks().forEach((t) => t.stop());
      webcamStream = null;
    }
    els.webcamVideo.srcObject = null;
    els.webcamVideo.style.opacity = "1";
    els.webcamVideo.hidden = true;
    els.stageImg.hidden = true;
    els.liveBadge.hidden = true;
    els.focusBox.hidden = true;
    els.quickSnapshotBtn.hidden = true;
    els.webcamToggleBtn.textContent = "Start Camera";
    if (currentMode === "webcam") els.webcamPlaceholder.hidden = false;
  }

  els.webcamToggleBtn.addEventListener("click", () => {
    if (webcamRunning) stopWebcam();
    else startWebcam();
  });

  els.webcamFocusBtn.addEventListener("click", () => {
    focusBoxOn = !focusBoxOn;
    els.webcamFocusBtn.classList.toggle("active", focusBoxOn);
    els.webcamFocusBtn.textContent = focusBoxOn ? "Focus Box: ON" : "Focus Box: OFF";
    if (webcamRunning) els.focusBox.hidden = !focusBoxOn;
  });

  function smoothPrediction(label, conf) {
    smoothHistory.push({ label, conf });
    while (smoothHistory.length > SMOOTH_WINDOW) smoothHistory.shift();
    const scores = {};
    smoothHistory.forEach((item) => {
      scores[item.label] = (scores[item.label] || 0) + item.conf;
    });
    const best = Object.keys(scores).reduce((a, b) => (scores[a] >= scores[b] ? a : b));
    const matching = smoothHistory.filter((i) => i.label === best);
    const avgConf = matching.reduce((s, i) => s + i.conf, 0) / matching.length;
    return { label: best, conf: avgConf };
  }

  async function runWebcamLoop() {
    while (webcamRunning) {
      if (capturedSampleBlob) {
        await new Promise((r) => setTimeout(r, 200));
        continue;
      }
      const v = els.webcamVideo;

      if (v.readyState >= 2 && v.videoWidth > 0) {
        const c = els.webcamCanvas;
        let sx = 0, sy = 0, sw = v.videoWidth, sh = v.videoHeight;

        // Crop strictly inside the Focus Box so hands & room background are ignored
        if (focusBoxOn) {
          const targetW = 640;
          const targetH = Math.round((v.videoHeight / v.videoWidth) * targetW);
          c.width = targetW;
          c.height = targetH;
          c.getContext("2d").drawImage(v, 0, 0, targetW, targetH);

        }

        const targetW = 480;
        const targetH = Math.round((sh / sw) * targetW);
        c.width = targetW;
        c.height = targetH;
        c.getContext("2d").drawImage(v, sx, sy, sw, sh, 0, 0, targetW, targetH);

        const blob = await new Promise((resolve) => c.toBlob(resolve, "image/jpeg", 0.88));
        if (blob && webcamRunning) {
          try {
            const form = new FormData();
            form.append("file", blob, "webcam.jpg");
            form.append("yolo_conf", String(Number(els.webYolo.value)));
            form.append("cls_threshold", String(Number(els.webCls.value)));

            const res = await fetch("/api/predict/image", { method: "POST", body: form });
            if (res.ok && webcamRunning) {
              const data = await res.json();
              // if (data.annotated_image && !capturedSampleBlob) {
              //   els.stageImg.style.position = "absolute";
              //   els.stageImg.style.inset = "0";
              //   els.stageImg.src = "data:image/jpeg;base64," + data.annotated_image;
              //   els.stageImg.hidden = false;
              //   els.webcamVideo.style.opacity = "0";
              // }


              const objects = Array.isArray(data.objects) ? data.objects : new Array();
              // Pick only the single largest/most confident object in the box
              const top = objects.reduce((best, cur) => (!best || cur.confidence > best.confidence ? cur : best), null);
              if (top) {
                const smoothed = smoothPrediction(top.label, top.confidence);
                applyDetectionToCards(smoothed.label, smoothed.conf);
              } else {
                els.statusText.textContent = "Place item inside the center box";
              }
            }
          } catch (_) { }
        }
      }
      await new Promise((r) => setTimeout(r, 350));
    }
  }


  els.drawerToggle.addEventListener("click", () => {
    els.drawer.hidden = !els.drawer.hidden;
  });

  els.webYolo.addEventListener("input", () => {
    els.webYoloVal.textContent = Number(els.webYolo.value).toFixed(2);
  });

  els.webCls.addEventListener("input", () => {
    els.webClsVal.textContent = Number(els.webCls.value).toFixed(2);
  });

  async function captureSnapshotOnly() {
    if (capturedSampleBlob) {
      capturedSampleBlob = null;
      if (els.webcamVideo.srcObject) els.webcamVideo.play().catch(() => { });
      els.statusText.textContent = "Snapshot canceled — live view resumed.";
      setMood("idle", "Show me a waste item and I'll help you sort it!");
      return;
    }
    if (!webcamRunning || !els.webcamVideo.videoWidth) {
      els.statusText.textContent = "Start the camera first to take a picture!";
      setMood("thinking", "Turn on the camera first so I can snap a photo!");
      return;
    }
    const v = els.webcamVideo;
    const snapCanvas = document.createElement("canvas");
    snapCanvas.width = v.videoWidth;
    snapCanvas.height = v.videoHeight;
    snapCanvas.getContext("2d").drawImage(v, 0, 0);

    const blob = await new Promise((resolve) => snapCanvas.toBlob(resolve, "image/jpeg", 0.92));
    if (!blob) return;

    capturedSampleBlob = blob;
    v.pause();
    els.stageImg.style.position = "absolute";
    els.stageImg.style.inset = "0";
    els.stageImg.src = URL.createObjectURL(blob);
    els.stageImg.hidden = false;
    v.style.opacity = "0";
    els.drawer.hidden = false;
    els.statusText.textContent = "Photo captured! Pick a category and click Save Sample.";
    setMood("happy", "Got the shot! Pick a category and save, or click camera again to cancel.");
  }


  async function saveWebcamSample() {
    let blob = capturedSampleBlob;
    if (!blob) {
      if (!webcamRunning || !els.webcamVideo.videoWidth) {
        els.statusText.textContent = "Take a picture with the camera button first!";
        return;
      }
      const v = els.webcamVideo;
      const snapCanvas = document.createElement("canvas");
      snapCanvas.width = v.videoWidth;
      snapCanvas.height = v.videoHeight;
      snapCanvas.getContext("2d").drawImage(v, 0, 0);
      blob = await new Promise((resolve) => snapCanvas.toBlob(resolve, "image/jpeg", 0.92));
    }
    if (!blob) return;

    clearError();
    const chosenClass = els.saveClassSelect.value || "Plastic";
    els.statusText.textContent = "Saving " + chosenClass + " sample...";

    const form = new FormData();
    form.append("file", blob, "webcam_sample.jpg");
    form.append("class_name", chosenClass);

    try {
      const res = await fetch("/api/save-sample", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Could not save sample.");

      capturedSampleBlob = null;

      if (els.webcamVideo.srcObject) els.webcamVideo.play().catch(() => { });

      els.saveMsg.textContent = "Saved to " + data.path;
      els.saveMsg.hidden = false;
      els.statusText.textContent = "Saved " + data.class_name + " sample! Live view resumed.";
      setMood("happy", "Saved that " + data.class_name.toLowerCase() + " sample! Ready for the next one.");
      setTimeout(() => { els.saveMsg.hidden = true; }, 3000);
    } catch (err) {
      showError(err.message);
      els.statusText.textContent = "Could not save sample";
    }
  }

  els.quickSnapshotBtn.addEventListener("click", captureSnapshotOnly);
  els.saveSampleBtn.addEventListener("click", saveWebcamSample);

  els.logBtn.addEventListener("click", () => {
    if (!lastDetectedLabel) return;
    const cat = CATEGORY_KEYS.includes(lastDetectedLabel) ? lastDetectedLabel : "Plastic";
    session.counts[cat] = (session.counts[cat] || 0) + 1;
    session.totalSorted += 1;
    session.streak += 1;
    session.co2Kg += CO2_PER_ITEM_KG;
    try {
      localStorage.setItem(SESSION_KEY, JSON.stringify(session));
    } catch (_) { }
    updateImpactUI();
    els.logMsg.textContent = "Logged " + lastDetectedLabel + "! +0.25kg CO2 saved!";
    els.logMsg.hidden = false;
    setTimeout(() => { els.logMsg.hidden = true; }, 2200);
  });

  const rankPill = document.querySelector(".rank-pill");
  if (rankPill) {
    rankPill.style.cursor = "pointer";
    rankPill.addEventListener("click", () => {
      setMood("happy", "Ranks: 0 Sorting Sprout, 3 Eco Explorer, 6 Sorting Hero!");
    });
  }

  fetch("/api/health")
    .then((r) => r.json())
    .then((data) => {
      if (Array.isArray(data.classes) && data.classes.length) {
        els.saveClassSelect.innerHTML = data.classes
          .map((c) => '<option value="' + c + '">' + c + "</option>")
          .join("");
      }
    })
    .catch(() => { });

  updateImpactUI();
  switchMode("photo");
})();
