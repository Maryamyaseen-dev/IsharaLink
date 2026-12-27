/* ==========================================================================
   IsharaLink - static frontend pipeline (replaces the Flask backend)
   --------------------------------------------------------------------------
   What ran on the server before now runs entirely in the browser:
     cv2.VideoCapture(0)          -> navigator.getUserMedia
     MediaPipe (Python)           -> MediaPipe Hands (WASM, CDN)
     tf.keras model.predict()     -> hand-ported MLP forward pass (sign_model.json)
     Flask global `state` dict    -> this file's local `state`
     /api/* endpoints             -> window.ishara.*
     urdu_tts.py (edge-tts)       -> pre-generated tts/<md5>.mp3 + manifest,
                                     with speechSynthesis as fallback
   Training preprocessing is replicated exactly: landmarks are taken relative
   to the wrist, divided by palm size, and the X axis is negated because the
   training data was captured from cv2.flip(1)-mirrored frames.
   ========================================================================== */

(function () {
  "use strict";

  const video = document.getElementById("video-stream");
  const canvas = document.getElementById("overlay-canvas");
  const note = document.getElementById("camera-note");
  const ctx = canvas.getContext("2d");

  // ---- diagnostics (visible on-screen so failures are never silent) ------
  const diag = {
    cam: "init",
    mp: "init",
    model: "loading",
    lastResultsAt: 0,
    resultsCount: 0,
    fps: 0,
    handPts: 0,
    err: "",
  };
  const pill = document.createElement("div");
  pill.id = "diag-pill";
  pill.style.cssText =
    "position:absolute;left:10px;bottom:10px;z-index:6;background:rgba(2,6,23,.88);" +
    "border:1px solid #334155;border-radius:8px;padding:6px 10px;" +
    "font:11px/1.55 ui-monospace,Consolas,monospace;color:#cbd5e1;" +
    "pointer-events:none;white-space:pre-wrap;max-width:92%";
  note.parentElement.appendChild(pill);

  function renderDiag() {
    const age = diag.lastResultsAt ? Math.round((Date.now() - diag.lastResultsAt) / 1000) : "-";
    let txt =
      "CAM " + diag.cam + "\n" +
      "MP " + diag.mp + (diag.fps ? " (" + diag.fps + "/s)" : "") +
        (diag.lastResultsAt ? " last:" + age + "s" : "") + "\n" +
      "MODEL " + diag.model + " | HAND " + (diag.handPts ? diag.handPts + " pts" : "none");
    if (diag.err) txt += "\nERR " + diag.err.slice(0, 120);
    pill.innerText = txt;
    pill.style.color = diag.err || diag.mp.indexOf("FAIL") === 0 || diag.model.indexOf("FAIL") === 0
      ? "#fca5a5" : "#cbd5e1";
  }
  setInterval(renderDiag, 500);
  renderDiag();

  let fpsWindowStart = Date.now();
  let fpsWindowCount = 0;

  // ---- shared state (was the Flask global `state`) -----------------------
  const state = {
    active_sign: "Waiting for hand...",
    active_char: "",
    confidence: 0.0,
    current_sentence: [],
  };

  const sentenceBoxEl = document.getElementById("sentence-box");

  function renderSentence() {
    const text = state.current_sentence.join("");
    sentenceBoxEl.innerText = text.length > 0 ? text : "(کوئی لفظ نہیں)";
  }

  // ---- actions (was /api/add_letter, /add_space, /undo, /clear) ----------
  function action(endpoint) {
    if (endpoint === "/api/add_letter") {
      if (state.active_char && state.confidence > 40) {
        state.current_sentence.push(state.active_char);
      }
    } else if (endpoint === "/api/add_space") {
      state.current_sentence.push(" ");
    } else if (endpoint === "/api/undo") {
      state.current_sentence.pop();
    } else if (endpoint === "/api/clear") {
      state.current_sentence = [];
    }
    renderSentence();
  }

  // ---- TTS (was /api/patient_reply + /api/tts + /tts_cache/<md5>.mp3) ----
  let ttsManifest = {};
  let currentAudio = null;

  fetch("tts_manifest.json")
    .then((r) => r.json())
    .then((m) => { ttsManifest = m || {}; })
    .catch(() => { /* offline: speechSynthesis fallback still works */ });

  function speechFallback(text) {
    if (!("speechSynthesis" in window)) return false;
    try {
      const u = new SpeechSynthesisUtterance(text);
      const voices = window.speechSynthesis.getVoices();
      const urdu = voices.find((v) => v.lang && v.lang.toLowerCase().startsWith("ur"));
      if (urdu) u.voice = urdu;
      u.lang = urdu ? urdu.lang : "ur-PK";
      window.speechSynthesis.speak(u);
      return true;
    } catch (e) {
      return false;
    }
  }

  function speak(text) {
    text = (text || "").trim();
    if (!text) return "";
    const file = ttsManifest[text];
    if (file) {
      try {
        if (currentAudio) currentAudio.pause();
        currentAudio = new Audio("tts/" + file);
        currentAudio.play().catch(() => speechFallback(text));
        return text;
      } catch (e) { /* fall through to synthesis */ }
    }
    speechFallback(text);
    return text;
  }

  function speakSentence() {
    let text = state.current_sentence.join("").trim();
    if (!text) {
      text = state.active_sign && state.active_sign.indexOf("Waiting") === -1
        ? state.active_sign
        : "السلام علیکم";
    }
    return speak(text);
  }

  function quickReply(replyText) {
    state.current_sentence = [replyText];
    renderSentence();
    speak(replyText);
  }

  // Public API used by the inline template script
  window.ishara = {
    action: action,
    quickReply: quickReply,
    speak: speak,
    speakSentence: speakSentence,
    render: renderSentence,
    state: state,
    // exposed so tests can compare the JS forward pass against TensorFlow
    _forward: function (arr) { return model ? forwardPass(Float64Array.from(arr)) : null; },
  };

  // ---- model (was tf.keras.models.load_model) ----------------------------
  let model = null;
  let classLabels = {};
  const urduChars = {};

  function forwardPass(xIn) {
    let x = xIn;
    const layers = model.layers;
    for (let li = 0; li < layers.length; li++) {
      const w = layers[li].w;
      const b = layers[li].b;
      const out = new Float64Array(b.length);
      for (let j = 0; j < b.length; j++) out[j] = b[j];
      for (let i = 0; i < x.length; i++) {
        const xi = x[i];
        if (xi === 0) continue;
        const row = w[i];
        for (let j = 0; j < b.length; j++) out[j] += xi * row[j];
      }
      const isLast = li === layers.length - 1;
      if (isLast) {
        let max = -Infinity;
        for (let j = 0; j < out.length; j++) if (out[j] > max) max = out[j];
        let sum = 0;
        for (let j = 0; j < out.length; j++) { out[j] = Math.exp(out[j] - max); sum += out[j]; }
        for (let j = 0; j < out.length; j++) out[j] /= sum;
      } else {
        for (let j = 0; j < out.length; j++) if (out[j] < 0) out[j] = 0; // relu
      }
      x = out;
    }
    return x;
  }

  Promise.all([
    fetch("sign_model.json").then((r) => r.json()),
    fetch("class_labels.json").then((r) => r.json()),
  ])
    .then(([m, labels]) => {
      model = m;
      classLabels = labels;
      for (const k of Object.keys(labels)) {
        const parts = String(labels[k]).trim().split(/\s+/);
        urduChars[k] = parts.length > 1 ? parts[parts.length - 1] : String(labels[k]);
      }
      console.log("[IsharaLink] model loaded:", m.layers.map((l) => l.b.length).join("->"));
      diag.model = "ok";
    })
    .catch((e) => {
      console.error("[IsharaLink] model load failed:", e);
      diag.model = "FAIL " + (e && e.message ? e.message : e);
      diag.err = "model load failed";
    });

  // ---- feature extraction (exact port of record_landmarks.py) ------------
  function extractNormalizedLandmarks(landmarks) {
    // landmarks: array of {x, y, z} (21 joints), raw MediaPipe coords
    const wrist = landmarks[0];
    const palmSize = Math.hypot(
      landmarks[9].x - wrist.x,
      landmarks[9].y - wrist.y,
      landmarks[9].z - wrist.z
    );
    const feats = new Float64Array(63);
    for (let i = 0; i < 21; i++) {
      let rx = landmarks[i].x - wrist.x;
      let ry = landmarks[i].y - wrist.y;
      let rz = landmarks[i].z - wrist.z;
      if (palmSize > 0) { rx /= palmSize; ry /= palmSize; rz /= palmSize; }
      // Training frames were cv2.flip(1)-mirrored, so X must be negated to
      // land in the same distribution the model learned from.
      feats[i * 3] = -rx;
      feats[i * 3 + 1] = ry;
      feats[i * 3 + 2] = rz;
    }
    return feats;
  }

  // ---- prediction smoothing (deque(maxlen=6) + Counter.most_common) ------
  const predHistory = [];
  function stablePrediction(idx) {
    predHistory.push(idx);
    if (predHistory.length > 6) predHistory.shift();
    const counts = {};
    let best = idx;
    let bestN = 0;
    for (const v of predHistory) {
      counts[v] = (counts[v] || 0) + 1;
      if (counts[v] > bestN) { bestN = counts[v]; best = v; }
    }
    return best;
  }

  // ---- drawing (port of the OpenCV HUD + skeletal overlay) ---------------
  const HAND_CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [17, 18], [18, 19], [19, 20],
    [0, 17],
  ];

  function contentRect() {
    // Replicate object-fit: contain inside the video element box, positioned
    // within #stream-box (the canvas covers the box exactly).
    const boxW = canvas.clientWidth;
    const boxH = canvas.clientHeight;
    const vAsp = video.videoWidth && video.videoHeight ? video.videoWidth / video.videoHeight : 4 / 3;
    const bAsp = boxW / Math.max(boxH, 1);
    let cw, ch;
    if (vAsp > bAsp) { cw = boxW; ch = boxW / vAsp; }
    else { ch = boxH; cw = boxH * vAsp; }
    return {
      x: video.offsetLeft + (boxW - cw) / 2,
      y: video.offsetTop + (boxH - ch) / 2,
      w: cw,
      h: ch,
    };
  }

  function draw(landmarks) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cssW = canvas.clientWidth;
    const cssH = canvas.clientHeight;
    if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
      canvas.width = Math.round(cssW * dpr);
      canvas.height = Math.round(cssH * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    const rect = contentRect();
    const px = (lm) => ({
      x: rect.x + (1 - lm.x) * rect.w, // mirror X to match the mirrored video
      y: rect.y + lm.y * rect.h,
    });

    if (landmarks) {
      const pts = landmarks.map(px);
      ctx.strokeStyle = "#00ff00";
      ctx.lineWidth = 3;
      ctx.beginPath();
      for (const [a, b] of HAND_CONNECTIONS) {
        ctx.moveTo(pts[a].x, pts[a].y);
        ctx.lineTo(pts[b].x, pts[b].y);
      }
      ctx.stroke();
      ctx.fillStyle = "#00ff00";
      for (const p of pts) {
        ctx.beginPath();
        ctx.arc(p.x, p.y, 4, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // HUD (same layout/colors as the original OpenCV overlay)
    const confColor = state.confidence > 75 ? "#00ff00" : "#ffa500";
    ctx.fillStyle = "rgba(20,20,20,0.85)";
    ctx.fillRect(10, 10, 310, 65);
    ctx.strokeStyle = confColor;
    ctx.lineWidth = 2;
    ctx.strokeRect(10, 10, 310, 65);
    ctx.fillStyle = "#ffff00";
    ctx.font = "bold 16px 'Segoe UI', sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(state.active_sign, 20, 33, 295);
    ctx.fillStyle = confColor;
    ctx.font = "13px 'Segoe UI', sans-serif";
    ctx.fillText("Confidence: " + state.confidence.toFixed(1) + "%", 20, 58, 295);

    // Active Urdu letter box (top-right), like render_urdu_text() before
    if (state.active_char && state.confidence > 50) {
      ctx.fillStyle = "#10b981";
      ctx.fillRect(cssW - 90, 10, 80, 65);
      ctx.fillStyle = "#0f172a";
      ctx.font = "bold 40px 'Noto Nastaliq Urdu', 'Segoe UI', sans-serif";
      ctx.textAlign = "center";
      ctx.direction = "rtl";
      ctx.fillText(state.active_char, cssW - 50, 44);
      ctx.direction = "ltr";
    }
  }

  // ---- MediaPipe Hands loop (was mp_hands.Hands + cv2.VideoCapture) ------
  let hands = null;
  let camReady = false;
  let busy = false;

  function onResults(results) {
    const lms = results.multiHandLandmarks && results.multiHandLandmarks[0];

    // diagnostics: is the MediaPipe pipeline actually producing frames?
    diag.lastResultsAt = Date.now();
    diag.resultsCount++;
    fpsWindowCount++;
    if (Date.now() - fpsWindowStart >= 1000) {
      diag.fps = fpsWindowCount;
      fpsWindowCount = 0;
      fpsWindowStart = Date.now();
    }
    if (diag.mp.indexOf("FAIL") !== 0) diag.mp = "ok";
    diag.handPts = lms ? lms.length : 0;

    if (lms && model) {
      const feats = extractNormalizedLandmarks(lms);
      const preds = forwardPass(feats);
      let idx = 0;
      for (let j = 1; j < preds.length; j++) if (preds[j] > preds[idx]) idx = j;
      const conf = preds[idx] * 100;
      const stable = stablePrediction(idx);
      const label = classLabels[String(stable)] || ("Sign " + stable);
      state.active_sign = label;
      state.active_char = urduChars[String(stable)] || "";
      state.confidence = Math.round(conf * 10) / 10;
    } else if (lms) {
      // model still loading: at least show the hand is tracked
      state.active_sign = "Hand found - loading model...";
      state.confidence = 0;
      predHistory.length = 0;
    } else {
      state.active_sign = "Waiting for hand...";
      state.confidence = 0;
      state.active_char = "";
      predHistory.length = 0;
    }

    draw(lms || null);
  }

  async function processLoop() {
    if (!camReady) return;
    requestAnimationFrame(processLoop);
    if (busy || !hands || video.readyState < 2) return;
    busy = true;
    try {
      await hands.send({ image: video });
      if (diag.err.indexOf("frame") === 0) diag.err = "";
    } catch (e) {
      console.warn("[IsharaLink] frame skipped:", e);
      diag.err = "frame: " + (e && e.message ? e.message : String(e)).slice(0, 110);
      diag.mp = "FAIL send";
    }
    busy = false;
  }

  async function startCamera() {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
        audio: false,
      });
      video.srcObject = stream;
      await video.play();
      camReady = true;
      diag.cam = "ON " + (video.videoWidth || "?") + "x" + (video.videoHeight || "?");
      if (hands) {
        note.style.display = "none";
      }
      // show the HUD immediately, even before MediaPipe's first result
      draw(null);
      processLoop();
    } catch (e) {
      diag.cam = "FAIL " + (e && e.name ? e.name : e);
      note.innerText =
        "📷 Camera permission chahiye / camera access required — " +
        "browser me permission allow karein, phir page reload karein. " +
        "(Sign recognition ke liye camera zaroori hai.)";
      console.error("[IsharaLink] camera error:", e);
    }
  }

  function initHands() {
    if (typeof Hands === "undefined") {
      diag.mp = "FAIL CDN not loaded";
      diag.err = "MediaPipe script failed to load (check internet/CDN)";
      note.innerText = "⚠️ MediaPipe Hands CDN load nahi hua — internet connection check karein aur page reload karein.";
      return;
    }
    try {
      hands = new Hands({
        locateFile: (file) =>
          "https://cdn.jsdelivr.net/npm/@mediapipe/hands@0.4.1675469240/" + file,
      });
      hands.setOptions({
        maxNumHands: 1,
        // modelComplexity 1 (full model): lite model (0) returned 0 hand
        // detections on real palm photos in browser tests — do not lower.
        modelComplexity: 1,
        minDetectionConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
      hands.onResults(onResults);
      diag.mp = "loading assets...";
    } catch (e) {
      diag.mp = "FAIL init";
      diag.err = "Hands init: " + (e && e.message ? e.message : String(e));
    }
  }

  initHands();
  startCamera();
  renderSentence();

  // ---- test hooks (used by automated verification, harmless in prod) -----
  window.ishara._diag = diag;
  window.ishara._sendImage = async function (el) {
    if (!hands) return "no-hands";
    await hands.send({ image: el });
    return "sent";
  };
})();
