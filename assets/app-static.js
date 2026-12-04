/* ═══════════════════════════════════════════════════════════════════════════
   Vyom Drishti — 100% Static Client-Side Edge AI + Mission Control (GitHub Pages)
   Runs YOLOv11n (ONNX Runtime Web) + MediaPipe HandLandmarker (WASM/WebGL)
   + Spatial HAR Action Detector + Protocol FSM completely inside the browser.
   ═══════════════════════════════════════════════════════════════════════════ */

import {
  FilesetResolver,
  HandLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

(function () {
  "use strict";

  // ── Constants & Class Ontology ────────────────────────────────────────────
  const CONFIDENCE = 0.45;
  const IOU_THRESHOLD = 0.45;
  const MODEL_INPUT_SIZE = 640;
  const CONTACT_DISTANCE = 36.0;
  const GRASP_FINGERS_REQUIRED = 3;
  const PLACE_OVERLAP_THRESHOLD = 0.20;
  const INSPECTION_DURATION_SECONDS = 5.0;
  const ACTION_CONFIRM_FRAMES = 3;

  const CLASS_NAMES = {
    0: "orange_circular_cap",
    1: "red_computer_mouse",
    2: "wireless_earbuds_case",
    3: "dark_blue_square",
    4: "yellow_square",
    5: "pink_square",
    6: "green_square",
    7: "white_box",
    8: "person",
    9: "hand",
  };

  const OBJECT_IDS = new Set([0, 1, 2, 7]);
  const PLACE_IDS = new Set([3, 4, 5, 6, 7]);
  const SURFACE_IDS = new Set([3, 4, 5, 6]);
  const HAND_ID = 9;
  const FINGERTIP_INDICES = [4, 8, 12, 16, 20];
  const FINGERTIP_SET = new Set(FINGERTIP_INDICES);

  const HAND_CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [17, 18], [18, 19], [19, 20],
    [0, 17],
  ];

  const CLASS_COLORS = {
    orange_circular_cap: "#FF8C14",
    red_computer_mouse: "#F02828",
    wireless_earbuds_case: "#64D2E6",
    dark_blue_square: "#1446C8",
    yellow_square: "#F0DC1E",
    pink_square: "#F050B4",
    green_square: "#50DC3C",
    white_box: "#DCDCDC",
    person: "#FB7C8C",
    hand: "#3CA0F0",
  };

  const STORAGE_CUSTOM_EXPS_KEY = "vyom-custom-experiments";
  const STORAGE_VOICE_KEY = "vyom-drishti-voice-alerts";

  // ── Global State ──────────────────────────────────────────────────────────
  let experiments = [];
  let activePhaseId = null;
  let activeExperiment = null;
  let missionRunning = false;
  let missionId = null;
  let currentStepIndex = 0;
  let stepStatuses = {};
  let stepConfidences = {};
  let timelineLogs = [];

  // Timer & FSM persistence
  let timerStartedAtMs = null;
  let timerDuration = INSPECTION_DURATION_SECONDS;
  let timerElapsed = 0.0;
  let timerActive = false;
  let confirmCounter = 0;
  const previousCenters = new Map();

  // Media / Optical Source state
  let localMediaStream = null;
  let localVideoUrl = null;
  let sourceKind = "webcam"; // "webcam" | "video_file"
  let activeCameraDeviceId = "";
  let browserOverlayEnabled = true;

  // AI Models state
  let yoloSession = null;
  let yoloInputName = "images";
  let handLandmarker = null;
  let handDelegateName = "WASM/WebGL";
  let modelsReady = false;
  let modelsLoading = true;
  let lastMpTimestampMs = 0;

  // Inference Loop & Metrics
  let isInferring = false;
  let inferenceRafId = null;
  let fpsCount = 0;
  let fpsWindowStart = performance.now();
  let measuredFps = 0;
  let lastInferenceLatencyMs = 0;
  let lastAnalysis = null;

  // Reusable letterbox canvas & tensor buffer
  const letterboxCanvas = document.createElement("canvas");
  letterboxCanvas.width = MODEL_INPUT_SIZE;
  letterboxCanvas.height = MODEL_INPUT_SIZE;
  const letterboxCtx = letterboxCanvas.getContext("2d", { willReadFrequently: true });
  const inputTensorBuffer = new Float32Array(3 * MODEL_INPUT_SIZE * MODEL_INPUT_SIZE);

  // ── DOM Cache ─────────────────────────────────────────────────────────────
  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => document.querySelectorAll(sel);

  const catalogList = $("#catalog-list");
  const catalogCountBadge = $("#catalog-count-badge");
  const stepList = $("#step-list");
  const experimentTitle = $("#experiment-title");
  const experimentMeta = $("#experiment-meta");
  const quickOverrides = $("#quick-overrides");
  const timelineBody = $("#timeline-body");
  const timelineEmpty = $("#timeline-empty");
  const btnStart = $("#btn-start-mission");
  const btnReset = $("#btn-reset-mission");
  const btnPassStep = $("#btn-pass-step");
  const btnSkipStep = $("#btn-skip-step");
  const btnDownloadJson = $("#btn-download-json");
  const btnDownloadCsv = $("#btn-download-csv");
  const recBadge = $("#rec-badge");
  const systemPill = $("#system-pill");
  const systemLabel = $("#system-label");
  const voiceToggleInput = $("#voice-toggle-input");
  const resetConfirm = $("#reset-confirm");
  const toastContainer = $("#toast-container");
  const videoSourceSelect = $("#video-source-select");
  const localVideoInput = $("#local-video-input");
  const btnToggleOverlay = $("#btn-toggle-overlay");
  const btnSnapshot = $("#btn-snapshot");
  const topnavSourceLabel = $("#topnav-source-label");

  const browserWebcamVideo = $("#browser-webcam-video");
  const browserOverlayCanvas = $("#browser-overlay-canvas");
  const browserCaptureCanvas = $("#browser-capture-canvas");
  const calPreviewCanvas = $("#cal-preview-canvas");
  const cameraPermBanner = $("#camera-perm-banner");
  const btnRequestCamPerm = $("#btn-request-cam-perm");

  const hudActionBadge = $("#hud-action-badge");
  const telemGrasp = $("#telem-grasp");
  const telemOverlap = $("#telem-overlap");
  const telemHands = $("#telem-hands");
  const telemSurface = $("#telem-surface");
  const telemTimerVal = $("#telem-timer-val");
  const telemTimerFill = $("#telem-timer-fill");
  const radarChips = $("#radar-chips");
  const streamFpsVal = $("#fps-val");

  // ── Initialization: Load Models + Catalog + Camera ────────────────────────
  async function initAIModels() {
    modelsLoading = true;
    updateSystemPill("warning", "LOADING AI MODELS…");

    try {
      // Configure ONNX Runtime Web single-threaded WASM for GitHub Pages (no COOP/COEP headers)
      if (window.ort) {
        window.ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
        window.ort.env.wasm.numThreads = 1;
        window.ort.env.wasm.simd = true;

        yoloSession = await window.ort.InferenceSession.create("./models/best.onnx", {
          executionProviders: ["wasm"],
        });
        if (yoloSession.inputNames && yoloSession.inputNames.length > 0) {
          yoloInputName = yoloSession.inputNames[0];
        }
        console.log("[Vyom Drishti] YOLOv11n ONNX loaded. Input:", yoloInputName);
      } else {
        throw new Error("onnxruntime-web failed to load");
      }

      // Load MediaPipe HandLandmarker (GPU with automatic CPU fallback)
      const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
      );

      try {
        handLandmarker = await HandLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: "./models/hand_landmarker.task",
            delegate: "GPU",
          },
          runningMode: "VIDEO",
          numHands: 2,
          minHandDetectionConfidence: 0.45,
          minHandPresenceConfidence: 0.45,
          minTrackingConfidence: 0.45,
        });
        handDelegateName = "WebGL GPU";
      } catch (_gpuErr) {
        handLandmarker = await HandLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: "./models/hand_landmarker.task",
            delegate: "CPU",
          },
          runningMode: "VIDEO",
          numHands: 2,
          minHandDetectionConfidence: 0.45,
          minHandPresenceConfidence: 0.45,
          minTrackingConfidence: 0.45,
        });
        handDelegateName = "WASM CPU";
      }

      modelsReady = true;
      modelsLoading = false;
      updateSystemPill("nominal", missionRunning ? "MISSION ACTIVE" : "SYSTEM NOMINAL · EDGE AI");
      showToast("Edge AI Models Loaded (YOLOv11n ONNX + MediaPipe Hands)", "success");
    } catch (err) {
      modelsLoading = false;
      modelsReady = false;
      console.error("[Vyom Drishti] Model load error:", err);
      updateSystemPill("danger", "MODEL LOAD FAILED");
      showToast(`AI Model Error: ${err.message || err}`, "danger");
    }

    refreshHardware();
    refreshCalibration();
  }

  // ── YOLOv11n ONNX Preprocessing, Inference & Postprocessing ───────────────
  function runYoloOnVideoFrame(videoEl) {
    if (!yoloSession || !letterboxCtx) return { detections: [], yoloHands: [] };
    const vw = videoEl.videoWidth || 640;
    const vh = videoEl.videoHeight || 480;
    if (vw === 0 || vh === 0) return { detections: [], yoloHands: [] };

    // Letterbox resize to 640x640 with #727272 (114) padding
    const scale = Math.min(MODEL_INPUT_SIZE / vw, MODEL_INPUT_SIZE / vh);
    const nw = Math.round(vw * scale);
    const nh = Math.round(vh * scale);
    const padX = (MODEL_INPUT_SIZE - nw) / 2;
    const padY = (MODEL_INPUT_SIZE - nh) / 2;
    const drawX = Math.round(padX - 0.1);
    const drawY = Math.round(padY - 0.1);

    letterboxCtx.fillStyle = "rgb(114, 114, 114)";
    letterboxCtx.fillRect(0, 0, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE);
    letterboxCtx.drawImage(videoEl, drawX, drawY, nw, nh);

    const imgData = letterboxCtx.getImageData(0, 0, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE).data;
    const planeSize = MODEL_INPUT_SIZE * MODEL_INPUT_SIZE;
    for (let i = 0; i < planeSize; i++) {
      const p = i * 4;
      inputTensorBuffer[i] = imgData[p] / 255.0;
      inputTensorBuffer[planeSize + i] = imgData[p + 1] / 255.0;
      inputTensorBuffer[planeSize * 2 + i] = imgData[p + 2] / 255.0;
    }

    const tensor = new window.ort.Tensor("float32", inputTensorBuffer, [1, 3, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE]);
    return yoloSession.run({ [yoloInputName]: tensor }).then((outputs) => {
      const outName = yoloSession.outputNames[0];
      const outTensor = outputs[outName];
      const data = outTensor.data;
      const dims = outTensor.dims; // Expected [1, 14, 8400]

      const numClasses = 10;
      const candidates = [];

      if (dims.length === 3 && dims[1] === 4 + numClasses) {
        // Channel-first: [1, 14, 8400]
        const numBoxes = dims[2];
        for (let i = 0; i < numBoxes; i++) {
          let bestCid = -1;
          let bestConf = 0;
          for (let c = 0; c < numClasses; c++) {
            const score = data[(4 + c) * numBoxes + i];
            if (score > bestConf) {
              bestConf = score;
              bestCid = c;
            }
          }
          if (bestConf < CONFIDENCE) continue;

          const cx640 = data[i];
          const cy640 = data[numBoxes + i];
          const w640 = data[2 * numBoxes + i];
          const h640 = data[3 * numBoxes + i];

          const x1 = clamp((cx640 - w640 / 2 - padX) / scale, 0, vw);
          const y1 = clamp((cy640 - h640 / 2 - padY) / scale, 0, vh);
          const x2 = clamp((cx640 + w640 / 2 - padX) / scale, 0, vw);
          const y2 = clamp((cy640 + h640 / 2 - padY) / scale, 0, vh);
          if (x2 <= x1 || y2 <= y1) continue;

          candidates.push({
            class_id: bestCid,
            name: CLASS_NAMES[bestCid] || `class_${bestCid}`,
            confidence: bestConf,
            box: [Math.round(x1), Math.round(y1), Math.round(x2), Math.round(y2)],
            center: [(x1 + x2) / 2, (y1 + y2) / 2],
          });
        }
      } else if (dims.length === 3 && dims[2] === 4 + numClasses) {
        // Row-major: [1, 8400, 14]
        const numBoxes = dims[1];
        const stride = dims[2];
        for (let i = 0; i < numBoxes; i++) {
          const offset = i * stride;
          let bestCid = -1;
          let bestConf = 0;
          for (let c = 0; c < numClasses; c++) {
            const score = data[offset + 4 + c];
            if (score > bestConf) {
              bestConf = score;
              bestCid = c;
            }
          }
          if (bestConf < CONFIDENCE) continue;

          const cx640 = data[offset];
          const cy640 = data[offset + 1];
          const w640 = data[offset + 2];
          const h640 = data[offset + 3];

          const x1 = clamp((cx640 - w640 / 2 - padX) / scale, 0, vw);
          const y1 = clamp((cy640 - h640 / 2 - padY) / scale, 0, vh);
          const x2 = clamp((cx640 + w640 / 2 - padX) / scale, 0, vw);
          const y2 = clamp((cy640 + h640 / 2 - padY) / scale, 0, vh);
          if (x2 <= x1 || y2 <= y1) continue;

          candidates.push({
            class_id: bestCid,
            name: CLASS_NAMES[bestCid] || `class_${bestCid}`,
            confidence: bestConf,
            box: [Math.round(x1), Math.round(y1), Math.round(x2), Math.round(y2)],
            center: [(x1 + x2) / 2, (y1 + y2) / 2],
          });
        }
      }

      const detections = nmsPerClass(candidates, IOU_THRESHOLD);
      const yoloHands = detections.filter((d) => d.class_id === HAND_ID).map((d) => d.box);
      return { detections, yoloHands };
    });
  }

  function nmsPerClass(candidates, iouThreshold) {
    const byClass = new Map();
    for (const det of candidates) {
      if (!byClass.has(det.class_id)) byClass.set(det.class_id, []);
      byClass.get(det.class_id).push(det);
    }
    const kept = [];
    for (const list of byClass.values()) {
      list.sort((a, b) => b.confidence - a.confidence);
      const suppressed = new Array(list.length).fill(false);
      for (let i = 0; i < list.length; i++) {
        if (suppressed[i]) continue;
        const a = list[i];
        kept.push(a);
        for (let j = i + 1; j < list.length; j++) {
          if (suppressed[j]) continue;
          if (boxIoU(a.box, list[j].box) > iouThreshold) {
            suppressed[j] = true;
          }
        }
      }
    }
    return kept;
  }

  // ── Geometry Helpers ──────────────────────────────────────────────────────
  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function pointToBoxDistance(px, py, box) {
    const [x1, y1, x2, y2] = box;
    const dx = Math.max(x1 - px, 0, px - x2);
    const dy = Math.max(y1 - py, 0, py - y2);
    return Math.hypot(dx, dy);
  }

  function boxIntersectionArea(a, b) {
    const x1 = Math.max(a[0], b[0]);
    const y1 = Math.max(a[1], b[1]);
    const x2 = Math.min(a[2], b[2]);
    const y2 = Math.min(a[3], b[3]);
    if (x2 <= x1 || y2 <= y1) return 0;
    return (x2 - x1) * (y2 - y1);
  }

  function boxIoU(a, b) {
    const inter = boxIntersectionArea(a, b);
    if (inter <= 0) return 0;
    const areaA = Math.max(1, (a[2] - a[0]) * (a[3] - a[1]));
    const areaB = Math.max(1, (b[2] - b[0]) * (b[3] - b[1]));
    return inter / (areaA + areaB - inter);
  }

  function boxOverlapRatio(objBox, placeBox) {
    const area = Math.max(1, (objBox[2] - objBox[0]) * (objBox[3] - objBox[1]));
    return boxIntersectionArea(objBox, placeBox) / area;
  }

  // ── Frame Analysis (YOLO ONNX + MediaPipe Hands + Spatial HAR) ────────────
  async function analyzeVideoFrame(videoEl) {
    const vw = videoEl.videoWidth || 640;
    const vh = videoEl.videoHeight || 480;

    // 1. YOLOv11n ONNX
    let detections = [];
    let yoloHandBoxes = [];
    if (yoloSession) {
      const yoloRes = await runYoloOnVideoFrame(videoEl);
      detections = yoloRes.detections;
      yoloHandBoxes = yoloRes.yoloHands;
    }

    // 2. MediaPipe Hand Landmarks + Hand Bounding Boxes
    const handsPx = [];
    const handFingertips = [];
    const allHandBoxes = [...yoloHandBoxes];
    if (handLandmarker) {
      try {
        let nowMs = Math.round(performance.now());
        if (nowMs <= lastMpTimestampMs) nowMs = lastMpTimestampMs + 1;
        lastMpTimestampMs = nowMs;

        const res = handLandmarker.detectForVideo(videoEl, nowMs);
        if (res && res.landmarks) {
          for (const hand of res.landmarks) {
            const pts = hand.map((lm) => [Math.round(lm.x * vw), Math.round(lm.y * vh)]);
            handsPx.push(pts);
            let minX = vw, minY = vh, maxX = 0, maxY = 0;
            for (const p of pts) {
              if (p[0] < minX) minX = p[0];
              if (p[1] < minY) minY = p[1];
              if (p[0] > maxX) maxX = p[0];
              if (p[1] > maxY) maxY = p[1];
            }
            if (maxX > minX && maxY > minY) {
              allHandBoxes.push([minX, minY, maxX, maxY]);
            }
            for (const idx of FINGERTIP_INDICES) {
              if (pts[idx]) handFingertips.push(pts[idx]);
            }
          }
        }
      } catch (err) {
        console.warn("[Vyom Drishti] MediaPipe frame warning:", err);
      }
    }

    // 3. Categorize detections
    const objDetections = detections.filter((d) => OBJECT_IDS.has(d.class_id));
    const placeDetections = detections.filter((d) => PLACE_IDS.has(d.class_id));

    // 4. Spatial Action Determination
    let graspActive = false;
    const contactLines = [];
    let maxOverlapRatio = 0.0;
    let primaryAction = "IDLE";
    let currentObjCandidate = null;

    if (objDetections.length > 0) {
      objDetections.sort((a, b) => b.confidence - a.confidence);
      currentObjCandidate = objDetections[0];

      for (const obj of objDetections) {
        let fingersInContact = 0;
        for (const pt of handFingertips) {
          const dist = pointToBoxDistance(pt[0], pt[1], obj.box);
          if (dist <= CONTACT_DISTANCE) {
            fingersInContact += 1;
            contactLines.push([
              [pt[0], pt[1]],
              [Math.round(obj.center[0]), Math.round(obj.center[1])],
            ]);
          }
        }

        let objOverlap = 0.0;
        for (const hbox of allHandBoxes) {
          const ov = boxOverlapRatio(obj.box, hbox);
          if (ov > objOverlap) objOverlap = ov;
          if (ov > maxOverlapRatio) maxOverlapRatio = ov;
        }

        if (fingersInContact >= GRASP_FINGERS_REQUIRED || objOverlap > 0.25) {
          graspActive = true;
          currentObjCandidate = obj;
          const prev = previousCenters.get(obj.class_id);
          if (prev) {
            const movement = Math.hypot(obj.center[0] - prev[0], obj.center[1] - prev[1]);
            primaryAction = movement > 8.0 ? "MOVE" : "GRASP";
          } else {
            primaryAction = "GRASP";
          }
          previousCenters.set(obj.class_id, obj.center);
          break;
        }
      }

      if (!graspActive && maxOverlapRatio > 0.15) {
        primaryAction = "GRASP";
        graspActive = true;
      }
    }

    // 5. Placement zone check
    let placementZone = null;
    if (objDetections.length > 0 && placeDetections.length > 0) {
      for (const obj of objDetections) {
        for (const pl of placeDetections) {
          if (pl.class_id === obj.class_id) continue;
          const ov = boxOverlapRatio(obj.box, pl.box);
          if (ov >= PLACE_OVERLAP_THRESHOLD) {
            placementZone = pl.name;
            if (!graspActive) {
              primaryAction = "PLACED";
            }
          }
        }
      }
    }

    return {
      frame_width: vw,
      frame_height: vh,
      detections,
      hands: handsPx,
      contact_lines: contactLines,
      action: primaryAction,
      current_object: currentObjCandidate ? currentObjCandidate.name : null,
      current_object_conf: currentObjCandidate ? currentObjCandidate.confidence : 0.0,
      grasp_active: graspActive,
      bbox_overlap: Math.round(maxOverlapRatio * 1000) / 10,
      target_surface: placementZone,
      hands_count: handsPx.length || yoloHandBoxes.length,
    };
  }

  // ── Mission Protocol FSM ──────────────────────────────────────────────────
  function evaluateMissionStep(analysis) {
    if (!missionRunning || !activeExperiment) return;
    const steps = activeExperiment.steps || [];
    if (currentStepIndex >= steps.length) {
      completeMission();
      return;
    }

    const currentStep = steps[currentStepIndex];
    const stepId = currentStep.id;
    const expectedObj = (currentStep.expected_object || "").toLowerCase();
    const expectedAct = (currentStep.expected_action || "").toUpperCase();
    const targetSurface = (currentStep.target_surface || "").toLowerCase();
    const durationReq = Number(currentStep.duration || INSPECTION_DURATION_SECONDS);

    const actionObserved = analysis.action;
    const currentObj = (analysis.current_object || "").toLowerCase();
    const graspActive = analysis.grasp_active;
    const bboxOverlapNorm = (analysis.bbox_overlap || 0) / 100.0;
    const targetDetected = (analysis.target_surface || "").toLowerCase();

    const objMatches =
      expectedObj === "" ||
      (Boolean(currentObj) && (expectedObj.includes(currentObj) || currentObj.includes(expectedObj)));

    let stepFulfilled = false;
    let confidence = analysis.current_object_conf || 0.85;

    if (expectedAct === "INSPECT" || expectedAct === "HOLD") {
      const isHolding = (graspActive || bboxOverlapNorm > 0.10) && objMatches;
      if (isHolding) {
        if (timerStartedAtMs === null) {
          timerStartedAtMs = performance.now();
          timerDuration = durationReq;
          timerActive = true;
        }
        timerElapsed = Math.min(timerDuration, (performance.now() - timerStartedAtMs) / 1000.0);
        const progress = Math.min(1.0, timerElapsed / timerDuration);
        stepStatuses[stepId] = "in_progress";
        stepConfidences[stepId] = Number(progress.toFixed(2));
        renderStepList();

        if (timerElapsed >= timerDuration) {
          stepFulfilled = true;
          confidence = 0.98;
        }
      } else if (timerStartedAtMs !== null) {
        timerStartedAtMs = null;
        timerElapsed = 0.0;
        timerActive = false;
      }
    } else if (expectedAct === "PLACE" || expectedAct === "RELEASE") {
      if (targetSurface === "") {
        // Pure hand-release step (no placement mat required): hand opened / object lowered
        const released = !graspActive && (objMatches || !currentObj);
        if (released) {
          confirmCounter += 1;
          if (confirmCounter >= ACTION_CONFIRM_FRAMES) stepFulfilled = true;
        } else {
          confirmCounter = Math.max(0, confirmCounter - 1);
        }
      } else {
        const surfaceMatches =
          Boolean(targetDetected) &&
          (targetSurface.includes(targetDetected) || targetDetected.includes(targetSurface));
        if (objMatches && surfaceMatches && (actionObserved === "PLACED" || actionObserved === "RELEASE" || !graspActive)) {
          confirmCounter += 1;
          if (confirmCounter >= ACTION_CONFIRM_FRAMES) stepFulfilled = true;
        } else {
          confirmCounter = Math.max(0, confirmCounter - 1);
        }
      }
    } else if (expectedAct === "GRASP" || expectedAct === "PICK" || expectedAct === "PICKUP" || expectedAct === "GRAB") {
      if (objMatches && (graspActive || actionObserved === "GRASP")) {
        confirmCounter += 1;
        if (confirmCounter >= ACTION_CONFIRM_FRAMES) stepFulfilled = true;
      } else {
        confirmCounter = Math.max(0, confirmCounter - 1);
      }
    } else if (expectedAct === "MOVE" || expectedAct === "TRANSPORT" || expectedAct === "CARRY" || expectedAct === "TRANSFER") {
      if (objMatches && actionObserved === "MOVE") {
        confirmCounter += 1;
        if (confirmCounter >= ACTION_CONFIRM_FRAMES) stepFulfilled = true;
      } else {
        confirmCounter = Math.max(0, confirmCounter - 1);
      }
    } else {
      if (objMatches && actionObserved === expectedAct) {
        confirmCounter += 1;
        if (confirmCounter >= ACTION_CONFIRM_FRAMES) stepFulfilled = true;
      }
    }

    if (stepFulfilled) {
      advanceStep(stepId, currentStep.label, true, confidence);
    }
  }

  function advanceStep(stepId, stepLabel, success, confidence) {
    const status = success ? "done" : "skipped";
    stepStatuses[stepId] = status;
    stepConfidences[stepId] = confidence;
    renderStepList();

    const nowIso = new Date().toISOString();
    const phaseName = activeExperiment ? activeExperiment.name : "Mission";
    const row = {
      mission_id: missionId,
      phase: phaseName,
      step: stepId,
      step_label: stepLabel,
      success,
      accuracy: Number(confidence.toFixed(4)),
      start_time: nowIso,
      end_time: nowIso,
    };
    timelineLogs.push(row);
    addTimelineRow(row);

    const voiceMsg = success ? `Step ${stepId} verified: ${stepLabel}.` : `Step ${stepId} skipped.`;
    emitAlert(voiceMsg, success ? "success" : "warning");

    confirmCounter = 0;
    timerStartedAtMs = null;
    timerElapsed = 0.0;
    timerActive = false;

    currentStepIndex += 1;
    const steps = activeExperiment ? activeExperiment.steps || [] : [];
    if (currentStepIndex >= steps.length) {
      completeMission();
    } else {
      const nextStep = steps[currentStepIndex];
      stepStatuses[nextStep.id] = "in_progress";
      stepConfidences[nextStep.id] = 0.0;
      renderStepList();
    }
  }

  function completeMission() {
    missionRunning = false;
    const phaseName = activeExperiment ? activeExperiment.name : "Mission";
    updateSystemPill("nominal", "MISSION COMPLETE");
    updateMissionUI();
    emitAlert(`Mission complete: All protocol steps for ${phaseName} verified successfully!`, "success");
  }

  function emitAlert(message, type) {
    showToast(message, type || "warning");
    if (voiceToggleInput && voiceToggleInput.checked) {
      speak(message);
    }
  }

  // ── Live Telemetry & Front-Camera Overlay Rendering ───────────────────────
  function updateTelemetryUI(telem) {
    if (hudActionBadge) {
      hudActionBadge.textContent = telem.action || "IDLE";
      hudActionBadge.className = "hud-status-badge " + (telem.action ? telem.action.toLowerCase() : "idle");
    }
    if (telemGrasp) {
      telemGrasp.textContent = telem.grasp_active ? "GRASPED" : "OPEN";
      telemGrasp.className = "telem-value " + (telem.grasp_active ? "good" : "");
    }
    if (telemOverlap) {
      telemOverlap.textContent = `${Number(telem.bbox_overlap || 0).toFixed(1)}%`;
      telemOverlap.className = "telem-value " + (telem.bbox_overlap > 15 ? "good" : "");
    }
    if (telemHands) {
      telemHands.textContent = String(telem.hands_count || 0);
    }
    if (telemSurface) {
      telemSurface.textContent = telem.target_surface ? telem.target_surface.replace(/_/g, " ") : "—";
    }
    if (telemTimerVal && telemTimerFill) {
      const progressPct = timerDuration > 0 ? (timerElapsed / timerDuration) * 100 : 0;
      if (timerActive && timerElapsed > 0) {
        telemTimerVal.textContent = `${timerElapsed.toFixed(1)} / ${timerDuration.toFixed(1)} s`;
        telemTimerFill.style.width = `${Math.min(100, progressPct)}%`;
        const timerBox = $("#inspection-timer-box");
        if (timerBox) timerBox.classList.add("active");
      } else {
        telemTimerVal.textContent = `0.0 / ${timerDuration.toFixed(1)} s`;
        telemTimerFill.style.width = "0%";
        const timerBox = $("#inspection-timer-box");
        if (timerBox) timerBox.classList.remove("active");
      }
    }
    if (streamFpsVal) {
      streamFpsVal.textContent = String(Math.round(measuredFps));
    }
    if (radarChips && telem.detections) {
      if (telem.detections.length === 0) {
        radarChips.innerHTML = '<span class="chip chip-dim">No payload objects in view</span>';
      } else {
        radarChips.innerHTML = telem.detections
          .slice(0, 8)
          .map((obj) => {
            const cleanName = obj.name.replace(/_/g, " ");
            return `<span class="chip chip-${obj.name.toLowerCase()}">${escHtml(cleanName)} <strong>${Math.round(obj.confidence * 100)}%</strong></span>`;
          })
          .join("");
      }
    }
  }

  function clearBrowserOverlay() {
    if (!browserOverlayCanvas) return;
    const ctx = browserOverlayCanvas.getContext("2d");
    if (ctx) ctx.clearRect(0, 0, browserOverlayCanvas.width, browserOverlayCanvas.height);
  }

  function drawBrowserOverlay(data) {
    if (!browserOverlayCanvas) return;
    const fw = data.frame_width || browserWebcamVideo?.videoWidth || 640;
    const fh = data.frame_height || browserWebcamVideo?.videoHeight || 480;

    if (browserOverlayCanvas.width !== fw || browserOverlayCanvas.height !== fh) {
      browserOverlayCanvas.width = fw;
      browserOverlayCanvas.height = fh;
    }

    const ctx = browserOverlayCanvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, fw, fh);

    if (!browserOverlayEnabled) {
      browserOverlayCanvas.style.display = "none";
      return;
    }
    browserOverlayCanvas.style.display = "block";

    // 1. YOLO boxes + center crosshairs + (x, y) coordinates
    for (const det of data.detections || []) {
      const [x1, y1, x2, y2] = det.box;
      const bw = Math.max(1, x2 - x1);
      const bh = Math.max(1, y2 - y1);
      const cx = Math.round(det.center[0]);
      const cy = Math.round(det.center[1]);
      const color = CLASS_COLORS[det.name] || "#B4B4B4";
      const isSurface = SURFACE_IDS.has(det.class_id);

      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = isSurface ? 2 : 2.5;
      if (isSurface) ctx.setLineDash([6, 4]);
      ctx.strokeRect(x1, y1, bw, bh);
      ctx.setLineDash([]);

      const cleanName = det.name.replace(/_/g, " ");
      const label = `${cleanName} · ${Math.round(det.confidence * 100)}%`;
      ctx.font = '600 12px "IBM Plex Sans", sans-serif';
      const tw = ctx.measureText(label).width;
      const pillY = Math.max(0, y1 - 20);
      ctx.fillStyle = color;
      ctx.fillRect(x1, pillY, tw + 10, 20);
      ctx.fillStyle = det.name === "yellow_square" || det.name === "white_box" ? "#000000" : "#FFFFFF";
      ctx.fillText(label, x1 + 5, pillY + 14);

      ctx.strokeStyle = color;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(cx - 6, cy);
      ctx.lineTo(cx + 6, cy);
      ctx.moveTo(cx, cy - 6);
      ctx.lineTo(cx, cy + 6);
      ctx.stroke();
      ctx.fillStyle = "#FFFFFF";
      ctx.beginPath();
      ctx.arc(cx, cy, 2.5, 0, Math.PI * 2);
      ctx.fill();

      const coordText = `(${cx}, ${cy}) · ${bw}×${bh}`;
      ctx.font = '600 11px "IBM Plex Mono", monospace';
      const cw = ctx.measureText(coordText).width;
      const cyTop = Math.min(fh - 18, y2 + 2);
      ctx.fillStyle = "rgba(10, 10, 14, 0.82)";
      ctx.fillRect(x1, cyTop, cw + 8, 17);
      ctx.fillStyle = color;
      ctx.fillText(coordText, x1 + 4, cyTop + 12);
      ctx.restore();
    }

    // 2. Contact mapping vectors + pixel distance
    for (const pair of data.contact_lines || []) {
      const [p1, p2] = pair;
      const dist = Math.round(Math.hypot(p2[0] - p1[0], p2[1] - p1[1]));
      const mx = Math.round((p1[0] + p2[0]) / 2);
      const my = Math.round((p1[1] + p2[1]) / 2);

      ctx.save();
      ctx.strokeStyle = "#4ADE9A";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(p1[0], p1[1]);
      ctx.lineTo(p2[0], p2[1]);
      ctx.stroke();

      ctx.font = '600 10px "IBM Plex Mono", monospace';
      const dText = `${dist}px`;
      const dw = ctx.measureText(dText).width;
      ctx.fillStyle = "rgba(10, 10, 14, 0.85)";
      ctx.fillRect(mx - dw / 2 - 4, my - 9, dw + 8, 16);
      ctx.fillStyle = "#4ADE9A";
      ctx.fillText(dText, mx - dw / 2, my + 3);
      ctx.restore();
    }

    // 3. 21-point MediaPipe hand skeleton + W(x,y) / I(x,y)
    for (const handPts of data.hands || []) {
      if (!handPts.length) continue;
      ctx.save();
      ctx.strokeStyle = "#A79BFC";
      ctx.lineWidth = 2;
      for (const [a, b] of HAND_CONNECTIONS) {
        if (a < handPts.length && b < handPts.length) {
          ctx.beginPath();
          ctx.moveTo(handPts[a][0], handPts[a][1]);
          ctx.lineTo(handPts[b][0], handPts[b][1]);
          ctx.stroke();
        }
      }
      handPts.forEach((pt, idx) => {
        const isTip = FINGERTIP_SET.has(idx);
        ctx.beginPath();
        ctx.arc(pt[0], pt[1], isTip ? 5 : 2.5, 0, Math.PI * 2);
        ctx.fillStyle = isTip ? "#00F0FF" : "#EDEDEB";
        ctx.fill();
        if (isTip) {
          ctx.strokeStyle = "#FFFFFF";
          ctx.lineWidth = 1;
          ctx.stroke();
        }
      });

      ctx.font = '600 11px "IBM Plex Mono", monospace';
      if (handPts[0]) {
        const [wx, wy] = handPts[0];
        const wText = `W(${wx},${wy})`;
        const ww = ctx.measureText(wText).width;
        ctx.fillStyle = "rgba(10, 10, 14, 0.8)";
        ctx.fillRect(wx + 4, Math.max(2, wy - 16), ww + 6, 15);
        ctx.fillStyle = "#A79BFC";
        ctx.fillText(wText, wx + 7, Math.max(13, wy - 4));
      }
      if (handPts[8]) {
        const [ix, iy] = handPts[8];
        const iText = `I(${ix},${iy})`;
        const iw = ctx.measureText(iText).width;
        ctx.fillStyle = "rgba(10, 10, 14, 0.8)";
        ctx.fillRect(ix + 6, Math.max(2, iy - 16), iw + 6, 15);
        ctx.fillStyle = "#00F0FF";
        ctx.fillText(iText, ix + 9, Math.max(13, iy - 4));
      }
      ctx.restore();
    }

    // 4. Bottom HUD coordinate & action strip
    ctx.save();
    ctx.fillStyle = "rgba(10, 10, 14, 0.78)";
    ctx.fillRect(0, fh - 24, fw, 24);
    ctx.fillStyle = "#EDEDEB";
    ctx.font = '600 11px "IBM Plex Mono", monospace';
    const hudText = `RES ${fw}x${fh}  |  ACTION: ${data.action}  |  HANDS: ${data.hands_count}  |  OVERLAP: ${Number(data.bbox_overlap || 0).toFixed(1)}%`;
    ctx.fillText(hudText, 10, fh - 8);
    ctx.restore();
  }

  function mirrorCalibrationPreview() {
    if (!calPreviewCanvas || !browserWebcamVideo || browserWebcamVideo.videoWidth === 0) return;
    const calView = $("#view-calibration");
    if (!calView || !calView.classList.contains("active")) return;

    const vw = browserWebcamVideo.videoWidth;
    const vh = browserWebcamVideo.videoHeight;
    if (calPreviewCanvas.width !== vw || calPreviewCanvas.height !== vh) {
      calPreviewCanvas.width = vw;
      calPreviewCanvas.height = vh;
    }
    const ctx = calPreviewCanvas.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(browserWebcamVideo, 0, 0, vw, vh);
    if (browserOverlayEnabled && browserOverlayCanvas && browserOverlayCanvas.width > 0) {
      ctx.drawImage(browserOverlayCanvas, 0, 0, vw, vh);
    }
  }

  // ── Continuous Browser Inference Loop ─────────────────────────────────────
  function startInferenceLoop() {
    if (inferenceRafId) cancelAnimationFrame(inferenceRafId);

    const step = async () => {
      inferenceRafId = requestAnimationFrame(step);
      if (
        !browserWebcamVideo ||
        browserWebcamVideo.paused ||
        browserWebcamVideo.ended ||
        browserWebcamVideo.readyState < 2 ||
        browserWebcamVideo.videoWidth === 0
      ) {
        return;
      }

      mirrorCalibrationPreview();

      if (isInferring || !modelsReady) return;
      isInferring = true;
      const t0 = performance.now();
      try {
        const analysis = await analyzeVideoFrame(browserWebcamVideo);
        lastInferenceLatencyMs = performance.now() - t0;
        lastAnalysis = analysis;

        fpsCount += 1;
        const now = performance.now();
        if (now - fpsWindowStart >= 1000) {
          measuredFps = (fpsCount * 1000) / (now - fpsWindowStart);
          fpsCount = 0;
          fpsWindowStart = now;
        }

        drawBrowserOverlay(analysis);
        if (missionRunning) {
          evaluateMissionStep(analysis);
        }
        updateTelemetryUI(analysis);
      } catch (err) {
        console.warn("[Vyom Drishti] Inference tick error:", err);
      } finally {
        isInferring = false;
      }
    };

    inferenceRafId = requestAnimationFrame(step);
  }

  // ── Camera & Local Video Source Management ────────────────────────────────
  function stopCurrentMedia() {
    if (localMediaStream) {
      localMediaStream.getTracks().forEach((t) => t.stop());
      localMediaStream = null;
    }
    if (localVideoUrl) {
      URL.revokeObjectURL(localVideoUrl);
      localVideoUrl = null;
    }
    if (browserWebcamVideo) {
      browserWebcamVideo.srcObject = null;
      browserWebcamVideo.removeAttribute("src");
    }
  }

  async function populateCameraDropdown() {
    if (!videoSourceSelect) return;
    let camOptions = `<option value="browser:default">Browser Front Webcam (Default)</option>`;
    if (navigator.mediaDevices && navigator.mediaDevices.enumerateDevices) {
      try {
        const devices = await navigator.mediaDevices.enumerateDevices();
        const videoInputs = devices.filter((d) => d.kind === "videoinput");
        if (videoInputs.length > 0) {
          camOptions = videoInputs
            .map((dev, i) => {
              const label = dev.label || `Camera ${i + 1}`;
              const sel = activeCameraDeviceId === dev.deviceId || (i === 0 && !activeCameraDeviceId) ? "selected" : "";
              return `<option value="cam:${escHtml(dev.deviceId)}" ${sel}>${escHtml(label)}</option>`;
            })
            .join("");
        }
      } catch (_e) {}
    }

    videoSourceSelect.innerHTML = `
      <optgroup label="Browser Optical Devices">
        ${camOptions}
      </optgroup>
      <optgroup label="Offline Video Test">
        <option value="file:pick" ${sourceKind === "video_file" ? "selected" : ""}>Load Local Video File (.mp4/.webm)…</option>
      </optgroup>
    `;
  }

  async function startBrowserWebcam(deviceId = "") {
    sourceKind = "webcam";
    activeCameraDeviceId = deviceId;
    if (cameraPermBanner) cameraPermBanner.style.display = "none";

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      if (cameraPermBanner) cameraPermBanner.style.display = "flex";
      showToast("Browser camera API (getUserMedia) is unavailable. Try HTTPS or localhost, or load a video file.", "danger");
      return;
    }

    stopCurrentMedia();
    try {
      const videoConstraint = deviceId
        ? { deviceId: { exact: deviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }
        : { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" };

      localMediaStream = await navigator.mediaDevices.getUserMedia({
        video: videoConstraint,
        audio: false,
      });

      if (browserWebcamVideo) {
        browserWebcamVideo.loop = false;
        browserWebcamVideo.srcObject = localMediaStream;
        await browserWebcamVideo.play().catch(() => {});
      }
      if (browserOverlayCanvas) {
        browserOverlayCanvas.style.display = browserOverlayEnabled ? "block" : "none";
      }
      if (topnavSourceLabel) topnavSourceLabel.textContent = "Browser Webcam";

      await populateCameraDropdown();
      startInferenceLoop();
      showToast("Optical camera stream connected!", "success");
    } catch (err) {
      console.warn("[Vyom Drishti] Camera access error:", err);
      if (cameraPermBanner) cameraPermBanner.style.display = "flex";
      showToast(`Camera access error: ${err.message || err.name}`, "danger");
    }
  }

  function startLocalVideoFile(file) {
    if (!file) return;
    stopCurrentMedia();
    sourceKind = "video_file";
    localVideoUrl = URL.createObjectURL(file);

    if (cameraPermBanner) cameraPermBanner.style.display = "none";
    if (browserWebcamVideo) {
      browserWebcamVideo.src = localVideoUrl;
      browserWebcamVideo.loop = true;
      browserWebcamVideo.muted = true;
      browserWebcamVideo.play().catch(() => {});
    }
    if (browserOverlayCanvas) {
      browserOverlayCanvas.style.display = browserOverlayEnabled ? "block" : "none";
    }
    if (topnavSourceLabel) topnavSourceLabel.textContent = `Video: ${truncate(file.name, 18)}`;
    startInferenceLoop();
    showToast(`Playing local video: ${file.name}`, "success");
  }

  if (btnRequestCamPerm) {
    btnRequestCamPerm.addEventListener("click", () => startBrowserWebcam(activeCameraDeviceId));
  }

  if (videoSourceSelect) {
    videoSourceSelect.addEventListener("change", () => {
      const val = videoSourceSelect.value;
      if (val === "file:pick") {
        if (localVideoInput) localVideoInput.click();
      } else if (val.startsWith("cam:")) {
        startBrowserWebcam(val.slice(4));
      } else {
        startBrowserWebcam("");
      }
    });
  }

  if (localVideoInput) {
    localVideoInput.addEventListener("change", (e) => {
      const file = e.target.files?.[0];
      if (file) startLocalVideoFile(file);
    });
  }

  if (btnToggleOverlay) {
    btnToggleOverlay.addEventListener("click", () => {
      browserOverlayEnabled = !browserOverlayEnabled;
      if (browserOverlayCanvas) {
        if (!browserOverlayEnabled) {
          clearBrowserOverlay();
          browserOverlayCanvas.style.display = "none";
        } else {
          browserOverlayCanvas.style.display = "block";
        }
      }
      btnToggleOverlay.classList.toggle("active", browserOverlayEnabled);
      showToast(`AI HUD Overlay: ${browserOverlayEnabled ? "ENABLED" : "DISABLED"}`, "success");
    });
  }

  if (btnSnapshot) {
    btnSnapshot.addEventListener("click", () => {
      if (!browserWebcamVideo || !browserCaptureCanvas || browserWebcamVideo.videoWidth === 0) {
        showToast("No active camera frame to capture", "warning");
        return;
      }
      const w = browserWebcamVideo.videoWidth;
      const h = browserWebcamVideo.videoHeight;
      browserCaptureCanvas.width = w;
      browserCaptureCanvas.height = h;
      const capCtx = browserCaptureCanvas.getContext("2d");
      capCtx.drawImage(browserWebcamVideo, 0, 0, w, h);
      if (browserOverlayEnabled && browserOverlayCanvas && browserOverlayCanvas.width > 0) {
        capCtx.drawImage(browserOverlayCanvas, 0, 0, w, h);
      }

      const link = document.createElement("a");
      link.href = browserCaptureCanvas.toDataURL("image/jpeg", 0.95);
      link.download = `vyom-drishti-snapshot-${Date.now()}.jpg`;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      showToast("Snapshot captured with mapping & coordinates!", "success");
    });
  }

  // ── Experiments Catalog (Static JSON + localStorage Custom Scripts) ───────
  async function loadExperiments() {
    let baseExps = [];
    try {
      const r = await fetch("./data/experiments.json");
      baseExps = await r.json();
    } catch (err) {
      console.error("[Vyom Drishti] Failed loading ./data/experiments.json:", err);
    }

    let customExps = [];
    try {
      const saved = localStorage.getItem(STORAGE_CUSTOM_EXPS_KEY);
      if (saved) customExps = JSON.parse(saved);
    } catch (_e) {}

    const map = new Map();
    for (const e of baseExps) map.set(e.id, e);
    for (const e of customExps) map.set(e.id, e);
    experiments = Array.from(map.values());

    if (catalogCountBadge) catalogCountBadge.textContent = String(experiments.length);
    renderCatalog();
    renderReorderList();
    refreshHardware();

    if (!activePhaseId && experiments.length > 0) {
      selectPhase(experiments[0].id);
    }
  }

  function renderCatalog() {
    if (!catalogList) return;
    const phaseIcons = [
      '<i class="ph ph-flask"></i>',
      '<i class="ph ph-mouse-simple"></i>',
      '<i class="ph ph-headphones"></i>',
      '<i class="ph ph-squares-four"></i>',
      '<i class="ph ph-tree-structure"></i>',
      '<i class="ph ph-eye"></i>',
      '<i class="ph ph-check-circle"></i>',
    ];

    catalogList.innerHTML = experiments
      .map((exp, i) => {
        const isActive = exp.id === activePhaseId;
        const icon = phaseIcons[i % phaseIcons.length];
        const stepCount = exp.steps ? exp.steps.length : 0;
        return `
          <div class="catalog-item ${isActive ? "active" : ""}"
               data-phase-id="${escHtml(exp.id)}" onclick="VYOM_DRISHTI.selectPhase('${escHtml(exp.id)}')">
            <div class="catalog-item-icon">${icon}</div>
            <div class="catalog-item-name">${escHtml(exp.name)}</div>
            <div class="catalog-item-tag">${stepCount} steps</div>
          </div>`;
      })
      .join("");
  }

  function selectPhase(phaseId) {
    activePhaseId = phaseId;
    renderCatalog();
    loadActiveExperiment();
    updateMissionUI();

    $$(".reorder-item").forEach((el) => {
      el.style.borderColor = el.dataset.phaseId === phaseId ? "rgba(140,124,251,0.6)" : "var(--panel-border)";
    });
    const btnSetActive = $("#btn-set-active");
    if (btnSetActive) btnSetActive.disabled = false;
  }

  function loadActiveExperiment() {
    activeExperiment = experiments.find((e) => e.id === activePhaseId) || null;
    if (activeExperiment) {
      if (experimentTitle) experimentTitle.textContent = activeExperiment.name;
      if (experimentMeta) {
        experimentMeta.textContent = `${activeExperiment.steps.length} sequential protocol steps · Ready`;
      }
      activeExperiment.steps.forEach((s) => {
        if (!missionRunning) {
          stepStatuses[s.id] = "pending";
          stepConfidences[s.id] = 0.0;
        } else {
          if (!(s.id in stepStatuses)) stepStatuses[s.id] = "pending";
          if (!(s.id in stepConfidences)) stepConfidences[s.id] = 0.0;
        }
      });
      renderStepList();
      renderStepInspector(activeExperiment);
    }
  }

  function renderStepList() {
    if (!activeExperiment || !stepList) return;
    stepList.innerHTML = activeExperiment.steps
      .map((step) => {
        const status = stepStatuses[step.id] || "pending";
        const conf = stepConfidences[step.id] || 0.0;
        const pct = status === "done" || status === "skipped" ? 100 : Math.round(conf * 100);
        const badgeText = {
          pending: "Pending",
          in_progress: "In Progress",
          done: "Verified",
          skipped: "Skipped",
        }[status] || status;

        const actionTag = step.expected_action ? `<span class="step-action-tag">${escHtml(step.expected_action)}</span>` : "";
        const targetTag = step.target_surface ? `<span class="step-target-tag">→ ${escHtml(step.target_surface.replace(/_/g, " "))}</span>` : "";

        return `
          <div class="step-row ${status}">
            <div class="step-num-col">
              <span class="step-num">Step ${step.id}</span>
              ${actionTag}
            </div>
            <div class="step-center-col">
              <div class="step-label">${escHtml(step.label)} ${targetTag}</div>
              <div class="step-progress-bar">
                <div class="step-progress-fill" style="width:${pct}%"></div>
              </div>
            </div>
            <div class="step-end-col">
              <span class="step-badge ${status}">${badgeText}</span>
            </div>
          </div>`;
      })
      .join("");
  }

  function renderStepInspector(exp) {
    const container = $("#protocol-step-inspector");
    if (!container || !exp) return;

    container.innerHTML = `
      <div style="margin-bottom:12px;">
        <h3 style="font-family:var(--font-serif);font-size:18px;color:var(--text-primary);">${escHtml(exp.name)}</h3>
        <p style="font-size:12px;color:var(--text-muted);margin-top:2px;">Protocol ID: <code>${escHtml(exp.id)}</code> · ${exp.steps.length} sequential execution stages</p>
      </div>
      <div class="inspector-step-table">
        ${exp.steps.map((st) => `
          <div class="inspector-step-item">
            <div class="inspector-step-num">${st.id}</div>
            <div class="inspector-step-details">
              <div class="inspector-step-title">${escHtml(st.label)}</div>
              <div class="inspector-step-tags">
                <span class="tag">Object: <strong>${escHtml(st.expected_object || "any")}</strong></span>
                <span class="tag">Action: <strong>${escHtml(st.expected_action || "VERIFY")}</strong></span>
                ${st.duration ? `<span class="tag">Duration: <strong>${st.duration}s</strong></span>` : ""}
                ${st.target_surface ? `<span class="tag">Target: <strong>${escHtml(st.target_surface)}</strong></span>` : ""}
              </div>
            </div>
          </div>`).join("")}
      </div>`;
  }

  function addTimelineRow(row) {
    if (timelineEmpty) timelineEmpty.style.display = "none";
    if (!timelineBody) return;

    const tr = document.createElement("tr");
    const isSuccess = Boolean(row.success);
    const successClass = isSuccess ? "yes" : "no";
    const successText = isSuccess ? '<i class="ph ph-check-circle"></i> VERIFIED' : '<i class="ph ph-x-circle"></i> SKIPPED';
    const accPct = `${(Number(row.accuracy || 0) * 100).toFixed(1)}%`;

    tr.innerHTML = `
      <td>${escHtml(truncate(row.phase || "", 20))}</td>
      <td><strong>${row.step}</strong></td>
      <td>${escHtml(truncate(row.step_label || "", 30))}</td>
      <td class="col-success ${successClass}">${successText}</td>
      <td><strong>${accPct}</strong></td>
      <td>${formatTime(row.end_time || row.start_time)}</td>`;

    timelineBody.appendChild(tr);
    const container = timelineBody.closest(".panel-body");
    if (container) container.scrollTop = container.scrollHeight;
  }

  // ── Mission Controls ──────────────────────────────────────────────────────
  btnStart.addEventListener("click", () => {
    if (!activePhaseId || missionRunning || !activeExperiment) return;

    missionId = `mission-${Math.random().toString(16).slice(2, 10)}`;
    currentStepIndex = 0;
    confirmCounter = 0;
    timerStartedAtMs = null;
    timerElapsed = 0.0;
    timerActive = false;
    stepStatuses = {};
    stepConfidences = {};
    timelineLogs = [];

    if (timelineBody) timelineBody.innerHTML = "";
    if (timelineEmpty) timelineEmpty.style.display = "flex";

    const steps = activeExperiment.steps || [];
    steps.forEach((s) => {
      stepStatuses[s.id] = "pending";
      stepConfidences[s.id] = 0.0;
    });
    if (steps.length > 0) {
      stepStatuses[steps[0].id] = "in_progress";
    }

    missionRunning = true;
    updateSystemPill("running", "MISSION ACTIVE");
    updateMissionUI();
    renderStepList();
    emitAlert(`Mission started: ${activeExperiment.name}. Ready for Step 1.`, "success");
  });

  btnReset.addEventListener("click", () => {
    if (missionRunning) {
      resetConfirm.classList.add("visible");
    } else {
      doReset();
    }
  });

  $("#btn-reset-confirm-yes").addEventListener("click", () => {
    resetConfirm.classList.remove("visible");
    doReset();
  });

  $("#btn-reset-confirm-no").addEventListener("click", () => {
    resetConfirm.classList.remove("visible");
  });

  function doReset() {
    missionRunning = false;
    missionId = null;
    currentStepIndex = 0;
    confirmCounter = 0;
    timerStartedAtMs = null;
    timerElapsed = 0.0;
    timerActive = false;
    stepStatuses = {};
    stepConfidences = {};
    loadActiveExperiment();
    updateSystemPill(modelsReady ? "nominal" : "warning", modelsReady ? "SYSTEM NOMINAL · EDGE AI" : "LOADING AI MODELS…");
    updateMissionUI();
    showToast("Mission reset — system in standby", "success");
  }

  if (btnPassStep) {
    btnPassStep.addEventListener("click", () => {
      if (!missionRunning || !activeExperiment) return;
      const steps = activeExperiment.steps || [];
      if (currentStepIndex >= steps.length) return;
      const st = steps[currentStepIndex];
      advanceStep(st.id, st.label, true, 1.0);
    });
  }

  if (btnSkipStep) {
    btnSkipStep.addEventListener("click", () => {
      if (!missionRunning || !activeExperiment) return;
      const steps = activeExperiment.steps || [];
      if (currentStepIndex >= steps.length) return;
      const st = steps[currentStepIndex];
      advanceStep(st.id, st.label, false, 0.0);
    });
  }

  $("#btn-clear-timeline").addEventListener("click", () => {
    timelineLogs = [];
    if (timelineBody) timelineBody.innerHTML = "";
    if (timelineEmpty) timelineEmpty.style.display = "flex";
    showToast("Local timeline cleared", "success");
  });

  function updateMissionUI() {
    btnStart.disabled = missionRunning || !activePhaseId;
    btnReset.disabled = false;
    if (missionRunning) {
      btnStart.innerHTML = '<span class="spinner"></span> Mission Active…';
      if (recBadge) recBadge.classList.add("visible");
      if (quickOverrides) quickOverrides.style.display = "flex";
    } else {
      btnStart.innerHTML = '<span class="btn-icon"><i class="ph ph-play"></i></span> Start Mission';
      if (recBadge) recBadge.classList.remove("visible");
      if (quickOverrides) quickOverrides.style.display = "none";
    }
  }

  // ── Client-Side Log Downloads (JSON & CSV) ────────────────────────────────
  function triggerDownload(content, mimeType, filename) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }

  if (btnDownloadJson) {
    btnDownloadJson.addEventListener("click", () => {
      const ts = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
      const payload = JSON.stringify(
        {
          mission_id: missionId,
          phase_id: activePhaseId,
          exported_at: new Date().toISOString(),
          timeline: timelineLogs,
        },
        null,
        2
      );
      triggerDownload(payload, "application/json", `vyom-drishti-mission-log-${ts}.json`);
      showToast("Mission log exported as JSON", "success");
    });
  }

  if (btnDownloadCsv) {
    btnDownloadCsv.addEventListener("click", () => {
      const ts = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
      const headers = ["Mission ID", "Phase", "Step", "Step Label", "Success", "Accuracy (%)", "Start Time", "End Time"];
      const lines = [headers.join(",")];
      for (const r of timelineLogs) {
        const acc = (Number(r.accuracy || 0) * 100).toFixed(1);
        const status = r.success ? "SUCCESS" : "FAILED";
        const label = `"${(r.step_label || "").replace(/"/g, "'")}"`;
        const phase = `"${(r.phase || "").replace(/"/g, "'")}"`;
        lines.push(`${r.mission_id || ""},${phase},${r.step},${label},${status},${acc},${r.start_time},${r.end_time}`);
      }
      triggerDownload(lines.join("\n"), "text/csv", `vyom-drishti-mission-log-${ts}.csv`);
      showToast("Mission log exported as CSV", "success");
    });
  }

  // ── Voice Synthesizer ─────────────────────────────────────────────────────
  const savedVoice = localStorage.getItem(STORAGE_VOICE_KEY);
  if (voiceToggleInput) {
    voiceToggleInput.checked = savedVoice === null ? true : savedVoice === "true";
    voiceToggleInput.addEventListener("change", () => {
      localStorage.setItem(STORAGE_VOICE_KEY, String(voiceToggleInput.checked));
    });
  }

  function speak(text) {
    if (!("speechSynthesis" in window)) return;
    try {
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(text);
      utter.rate = 1.05;
      utter.pitch = 1.0;
      utter.volume = 0.85;
      window.speechSynthesis.speak(utter);
    } catch (_e) {}
  }

  // ── Navigation Views ──────────────────────────────────────────────────────
  $$(".nav-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      const viewName = pill.dataset.view;
      $$(".nav-pill").forEach((p) => p.classList.remove("active"));
      pill.classList.add("active");
      $$(".view").forEach((v) => v.classList.remove("active"));
      const target = document.getElementById("view-" + viewName);
      if (target) target.classList.add("active");

      if (viewName === "hardware") refreshHardware();
      if (viewName === "calibration") refreshCalibration();
      if (viewName === "set-mission") renderReorderList();
    });
  });

  function renderReorderList() {
    const list = $("#reorder-list");
    if (!list) return;
    list.innerHTML = experiments
      .map((exp) => {
        const isSel = exp.id === activePhaseId;
        return `
          <div class="reorder-item" data-phase-id="${escHtml(exp.id)}"
               style="border-color:${isSel ? "rgba(140,124,251,0.6)" : "var(--panel-border)"}; cursor:pointer;"
               onclick="VYOM_DRISHTI.selectPhase('${escHtml(exp.id)}')">
            <span class="reorder-handle"><i class="ph ph-dots-six-vertical"></i></span>
            <span class="reorder-name">${escHtml(exp.name)}</span>
            <span class="reorder-steps">${exp.steps.length} steps</span>
          </div>`;
      })
      .join("");
  }

  const btnSetActive = $("#btn-set-active");
  if (btnSetActive) {
    btnSetActive.addEventListener("click", () => {
      if (activePhaseId) {
        showToast("Protocol activated: " + (activeExperiment ? activeExperiment.name : activePhaseId), "success");
        document.querySelector('[data-view="dashboard"]').click();
      }
    });
  }

  // ── Calibration & Diagnostics ─────────────────────────────────────────────
  function refreshCalibration() {
    const sourceNameEl = $("#cal-source-name");
    const resEl = $("#cal-resolution");
    const fpsEl = $("#cal-fps");
    const computeEl = $("#cal-compute-device");
    const yoloEl = $("#cal-yolo-status");

    const vw = browserWebcamVideo?.videoWidth || 1280;
    const vh = browserWebcamVideo?.videoHeight || 720;

    if (sourceNameEl) sourceNameEl.textContent = sourceKind === "video_file" ? "Local Video File" : "Browser Webcam (WebRTC)";
    if (resEl) resEl.textContent = `${vw} × ${vh} (Client)`;
    if (fpsEl) fpsEl.textContent = `${Math.round(measuredFps)} fps (${Math.round(lastInferenceLatencyMs)} ms/frame)`;
    if (computeEl) computeEl.textContent = `ONNX WASM + MediaPipe ${handDelegateName}`;
    if (yoloEl) yoloEl.textContent = yoloSession ? "YOLOv11n ONNX (best.onnx · 10 classes)" : (modelsLoading ? "Loading…" : "Failed / Offline");
  }

  const btnRunCalibration = $("#btn-run-calibration");
  if (btnRunCalibration) {
    btnRunCalibration.addEventListener("click", async () => {
      btnRunCalibration.innerHTML = '<span class="spinner"></span> Running diagnostics…';
      try {
        if (modelsReady && browserWebcamVideo && browserWebcamVideo.videoWidth > 0) {
          const t0 = performance.now();
          const res = await analyzeVideoFrame(browserWebcamVideo);
          const ms = (performance.now() - t0).toFixed(1);
          showToast(`Edge AI Diagnostics PASS · ${ms} ms · ${res.detections.length} objects · ${res.hands.length} hands`, "success");
        } else {
          showToast(`Models ready: ${modelsReady} · Camera active: ${Boolean(localMediaStream || localVideoUrl)}`, modelsReady ? "success" : "warning");
        }
      } finally {
        btnRunCalibration.innerHTML = '<span class="btn-icon"><i class="ph ph-lightning"></i></span> Run Diagnostics Check';
        refreshCalibration();
      }
    });
  }

  // ── Hardware / Edge Subsystem Status ──────────────────────────────────────
  function refreshHardware() {
    const list = $("#hw-list");
    if (!list) return;

    const camReady = Boolean(localMediaStream || (localVideoUrl && browserWebcamVideo?.videoWidth > 0));
    const items = [
      {
        name: "Optical Capture Subsystem",
        detail: camReady ? `Browser MediaStream Active (${browserWebcamVideo?.videoWidth || 0}×${browserWebcamVideo?.videoHeight || 0})` : "Awaiting Camera Permission or Video File",
        online: camReady,
      },
      {
        name: "YOLOv11n Deep Neural Detector (Browser ONNX)",
        detail: "10 classes · Weights: models/best.onnx (10.1 MB)",
        online: Boolean(yoloSession),
      },
      {
        name: "MediaPipe Hand Landmarking Engine (JS/WASM)",
        detail: `21 3D Joint Points · Delegate: ${handDelegateName}`,
        online: Boolean(handLandmarker),
      },
      {
        name: "Static Edge Persistence",
        detail: "Browser localStorage + Client-Side JSON/CSV Export",
        online: true,
      },
      {
        name: "FSM Action & Hold-Timer Engine",
        detail: "States: IDLE, GRASP, MOVE, RELEASE, PLACED, INSPECT (5s Hold)",
        online: true,
      },
    ];

    list.innerHTML = items
      .map((hw) => `
        <div class="hw-item">
          <div class="hw-dot ${hw.online ? "online" : "offline"}"></div>
          <div>
            <div class="hw-name">${escHtml(hw.name)}</div>
            <div style="font-size:11px;color:var(--text-muted);font-family:var(--font-mono);">${escHtml(hw.detail)}</div>
          </div>
          <div class="hw-status ${hw.online ? "online" : "offline"}">${hw.online ? "ONLINE" : "OFFLINE"}</div>
        </div>`)
      .join("");
  }

  // ── System Pill ───────────────────────────────────────────────────────────
  function updateSystemPill(status, label) {
    if (!systemLabel || !systemPill) return;
    systemLabel.textContent = label || "SYSTEM NOMINAL";
    systemPill.className = "system-pill";
    if (status === "running" || status === "warning") {
      systemPill.classList.add("warning");
    } else if (status === "degraded" || status === "danger" || status === "error") {
      systemPill.classList.add("danger");
    }
  }

  // ── Modal: Add / Upload Experiment Script (Saved in localStorage) ─────────
  const modal = $("#modal-add-script");
  const scriptTextarea = $("#script-textarea");
  const scriptError = $("#script-error");
  const fileInput = $("#script-file-input");
  const fileUploadArea = $("#file-upload-area");
  const btnAddScript = $("#btn-add-script");
  const btnInsertTemplate = $("#btn-insert-template");

  if (btnAddScript) {
    btnAddScript.addEventListener("click", () => {
      modal.classList.add("visible");
      scriptTextarea.value = "";
      if (scriptError) scriptError.classList.remove("visible");
    });
  }

  $("#modal-close").addEventListener("click", closeModal);
  $("#btn-modal-cancel").addEventListener("click", closeModal);
  modal.addEventListener("click", (e) => {
    if (e.target === modal) closeModal();
  });

  function closeModal() {
    modal.classList.remove("visible");
  }

  if (btnInsertTemplate) {
    btnInsertTemplate.addEventListener("click", () => {
      const template = {
        id: `phase-${experiments.length + 1}`,
        name: `Phase ${experiments.length + 1} — Custom Protocol`,
        steps: [
          { id: 1, label: "Inspect orange circular cap (5s hold)", expected_object: "orange_circular_cap", expected_action: "INSPECT", duration: 5.0 },
          { id: 2, label: "Place orange cap on yellow square", expected_object: "orange_circular_cap", expected_action: "RELEASE", target_surface: "yellow_square" },
        ],
      };
      scriptTextarea.value = JSON.stringify(template, null, 2);
    });
  }

  if (fileUploadArea && fileInput) {
    fileUploadArea.addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", (e) => {
      const file = e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = (ev) => { scriptTextarea.value = ev.target.result; };
      reader.readAsText(file);
    });

    fileUploadArea.addEventListener("dragover", (e) => {
      e.preventDefault();
      fileUploadArea.style.borderColor = "var(--accent)";
    });
    fileUploadArea.addEventListener("dragleave", () => {
      fileUploadArea.style.borderColor = "";
    });
    fileUploadArea.addEventListener("drop", (e) => {
      e.preventDefault();
      fileUploadArea.style.borderColor = "";
      const file = e.dataTransfer.files[0];
      if (file) {
        const reader = new FileReader();
        reader.onload = (ev) => { scriptTextarea.value = ev.target.result; };
        reader.readAsText(file);
      }
    });
  }

  $("#btn-modal-submit").addEventListener("click", () => {
    const raw = scriptTextarea.value.trim();
    if (!raw) {
      showScriptError("Please paste or upload a JSON script.");
      return;
    }
    let parsed;
    try {
      parsed = JSON.parse(raw);
    } catch (e) {
      showScriptError("Invalid JSON syntax: " + e.message);
      return;
    }

    if (!parsed || typeof parsed !== "object" || !parsed.id || !parsed.name || !Array.isArray(parsed.steps) || parsed.steps.length === 0) {
      showScriptError("Script must include 'id', 'name', and a non-empty 'steps' array.");
      return;
    }
    for (let i = 0; i < parsed.steps.length; i++) {
      const st = parsed.steps[i];
      for (const k of ["id", "label", "expected_object", "expected_action"]) {
        if (!(k in st)) {
          showScriptError(`Step ${i} is missing required key '${k}'.`);
          return;
        }
      }
    }

    let customExps = [];
    try {
      const saved = localStorage.getItem(STORAGE_CUSTOM_EXPS_KEY);
      if (saved) customExps = JSON.parse(saved);
    } catch (_e) {}

    customExps = customExps.filter((e) => e.id !== parsed.id);
    customExps.push(parsed);
    localStorage.setItem(STORAGE_CUSTOM_EXPS_KEY, JSON.stringify(customExps));

    closeModal();
    showToast(`Protocol '${parsed.name}' saved locally!`, "success");
    loadExperiments();
    selectPhase(parsed.id);
  });

  function showScriptError(msg) {
    if (!scriptError) return;
    scriptError.textContent = msg;
    scriptError.classList.add("visible");
  }

  // ── Toast & Helpers ───────────────────────────────────────────────────────
  function showToast(message, type) {
    if (!toastContainer) return;
    const toast = document.createElement("div");
    toast.className = "toast " + (type || "");
    toast.innerHTML = `<i class="ph ${type === "success" ? "ph-check-circle" : type === "danger" ? "ph-warning-octagon" : "ph-info"}"></i> <span>${escHtml(message)}</span>`;
    toastContainer.appendChild(toast);
    setTimeout(() => {
      toast.style.opacity = "0";
      toast.style.transform = "translateX(40px)";
      toast.style.transition = "all 0.3s ease";
      setTimeout(() => toast.remove(), 300);
    }, 4500);
  }

  function escHtml(str) {
    const div = document.createElement("div");
    div.textContent = str == null ? "" : String(str);
    return div.innerHTML;
  }

  function truncate(str, len) {
    if (!str) return "";
    return str.length > len ? str.slice(0, len) + "…" : str;
  }

  function formatTime(iso) {
    if (!iso) return "—";
    try {
      return new Date(iso).toLocaleTimeString("en-GB", {
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
      });
    } catch {
      return iso;
    }
  }

  window.VYOM_DRISHTI = { selectPhase };

  // ── Startup ───────────────────────────────────────────────────────────────
  loadExperiments();
  initAIModels();
  startBrowserWebcam();
})();
