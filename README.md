# Vyom Drishti — On-Board AI HAR & Mission Control System

> **SIH 2026 · PS26174 · Team Astra_Mind**
>
> Offline, edge-ready AI Human Activity Recognition (HAR) and experiment protocol verification system for space-station / lunar payload operations. Tracks hand–object interactions from a live camera feed, guides astronauts step-by-step, issues voice alerts on sequence violations, and logs structured execution telemetry.

---

## Live Demo (Static Edge-AI Build)

A standalone, 100% client-side browser build (running **YOLOv11n ONNX** via `onnxruntime-web` + **MediaPipe HandLandmarker** in WASM/WebGL) lives in [`sih_test_mode/`](./sih_test_mode/) and is hosted on GitHub Pages:

* **Live URL:** https://sanketpurigoswami.github.io/SIH-test-mode/

---

## Architecture & Project Structure

```text
sih_174/
├── Vyom Drishti/                 # Main local Mission Control web app (Flask + Socket.IO + SQLite)
│   ├── app.py                    # Flask + Socket.IO server, REST API & /api/process_frame
│   ├── detector.py               # YOLOv11 + MediaPipe Hands + spatial HAR + Mission FSM + HUD
│   ├── video.py                  # Multi-source capture (GlideX Cam 1, Webcam 0, MP4, radar fallback)
│   ├── storage.py                # SQLite WAL persistence & JSON/CSV log export
│   ├── data/experiments.json     # 8-phase experiment catalog (Phase 1–8)
│   ├── templates/index.html      # Single-page Mission Control dashboard
│   └── static/                   # app.js (Socket.IO + front-cam overlay) & style.css
│
├── sih_test_mode/                # Standalone static GitHub Pages build (no backend required)
│   ├── index.html                # Static dashboard UI
│   ├── assets/app-static.js      # Browser ONNX Runtime Web + MediaPipe JS + FSM + overlay
│   ├── assets/style.css          # Design system & top-bar dataset links
│   ├── data/experiments.json     # 8-phase experiment catalog
│   └── models/
│       ├── best.onnx             # Exported YOLOv11n model (10.08 MB, [1,3,640,640] -> [1,14,8400])
│       └── hand_landmarker.task  # MediaPipe 21-point hand landmarker
│
├── vyomdrishti_server.py         # Inspection-only Flask bridge (port 5051)
├── vyomdrishti_fsm.py            # Inspection-only 4-object FSM with missed-step voice alerts
├── vyomdrishti_ui.html           # Standalone polling UI
│
├── runs/detect/train/weights/
│   └── best.pt                   # Trained custom YOLOv11n weights (10 classes)
├── models/hand_landmarker.task   # MediaPipe Hand Landmarker model
├── yolo_dataset/                 # Custom YOLO dataset (264 train / 67 val images)
├── data.yaml                     # YOLO dataset config (10 classes)
│
├── har_model/                    # Trained ResNet18 + BiLSTM HAR model (94.74% test accuracy)
├── temporal_gru/                 # Trained Temporal GRU model (248-dim YOLO+MediaPipe features)
├── temporal_model_1dcnn/         # Trained Temporal 1D-CNN model (248-dim features)
│
├── train_yolo.py                 # YOLOv11 training script
├── train_har.py                  # ResNet18 + BiLSTM training script
├── train_temporal_gru_fixed.py   # Temporal GRU training & inference script
├── train_temporal_1dcnn_sliding_window_per_clip_mediapipe.py
├── live_action_fsm_ready.py      # Standalone OpenCV rule-based action detector
├── live_inspection_placement_fsm_v2.py
│
├── temp/
│   ├── nlp/sih_nlp_v3/           # Sentence-BERT experiment procedure parser & task graph
│   └── sih_fsm/                  # Deterministic ProtocolFSM package
├── InstantHMR/                   # Orientation-agnostic 3D Human Mesh Recovery submodule
│
├── LAUNCH_VYOM_DRISHTI.bat       # Windows launcher for main Mission Control (port 5000)
└── LAUNCH_VYOMDRISHTI.bat        # Windows launcher for inspection-only server (port 5051)
```

---

## Quick Start (Local Offline System)

### 1. Main Vyom Drishti Mission Control (`Vyom Drishti/`, Port `5000`)
Supports browser webcam with live mapping & `(x, y)` coordinates overlay, server cameras (GlideX / USB webcam), workspace MP4 playback, 8 experiment phases, custom JSON script upload, Web Speech voice alerts, and JSON/CSV export.

```powershell
cd "F:\sih_174\Vyom Drishti"
python app.py
```
Or double-click [`LAUNCH_VYOM_DRISHTI.bat`](./LAUNCH_VYOM_DRISHTI.bat), then open **http://localhost:5000/**.

### 2. Inspection-Only Server (Port `5051`)
Runs the fixed 4-object 5-second inspection sequence (`orange_circular_cap` → `red_computer_mouse` → `wireless_earbuds_case` → `white_box`) with missed-step detection and JSONL logging to `experiment_protocol_log.jsonl`.

```powershell
cd F:\sih_174
python vyomdrishti_server.py 5051
```
Or double-click [`LAUNCH_VYOMDRISHTI.bat`](./LAUNCH_VYOMDRISHTI.bat), then open **http://127.0.0.1:5051/**.

### 3. Static GitHub Pages Preview (`sih_test_mode/`, Port `8080`)
```powershell
python -m http.server 8080 --directory F:\sih_174\sih_test_mode
```
Then open **http://localhost:8080/**.

---

## Detected Classes & Models

### YOLOv11n Object & Zone Detector (`data.yaml`)
* **Dataset:** [`yolo_dataset/`](./yolo_dataset/) — 264 training images, 67 validation images (30 epochs, **90.5% mAP@50**, **77.7% mAP@50-95**).
* **10 Classes:**
  * Manipulable objects: `0: orange_circular_cap`, `1: red_computer_mouse`, `2: wireless_earbuds_case`, `7: white_box`
  * Target placement zones: `3: dark_blue_square`, `4: yellow_square`, `5: pink_square`, `6: green_square`
  * Operator: `8: person`, `9: hand`

### HAR Models (`har_model/`, `temporal_gru/`, `temporal_model_1dcnn/`)
Trained on 6 action classes (`GRASP`, `IDLE`, `PICKUP`, `PLACE`, `TRANSPORT`, `RELEASE`):
* **ResNet18 + 2-Layer BiLSTM** ([`train_har.py`](./train_har.py)) — **94.74% test accuracy** ([`har_model/classification_report.txt`](./har_model/classification_report.txt)).
* **Temporal GRU** ([`train_temporal_gru_fixed.py`](./train_temporal_gru_fixed.py)) & **Temporal 1D-CNN** ([`train_temporal_1dcnn_sliding_window_per_clip_mediapipe.py`](./train_temporal_1dcnn_sliding_window_per_clip_mediapipe.py)) — 20-timestep sliding windows over 248-dim YOLO + MediaPipe features.

---

## Experiment Phases (`Vyom Drishti/data/experiments.json`)

1. **Phase 1 — Earbuds Grasp & Inspection** (`GRASP` → `INSPECT` 5s → `MOVE` → `RELEASE`, works directly on front camera without a mat)
2. **Phase 2 — Orange Cap Placement** (`orange_circular_cap` → `yellow_square`)
3. **Phase 3 — Mouse Handling** (`red_computer_mouse` → `pink_square`)
4. **Phase 4 — Earbuds Case Placement** (`wireless_earbuds_case` → `green_square`)
5. **Phase 5 — Dark Blue Square Sort** (`dark_blue_square` → `white_box`)
6. **Phase 6 — Multi-Object Sequence** (8-step combined placement)
7. **Phase 7 — Vyomdrishti 4-Object Inspection** (4 × 5s timed holds)
8. **Phase 8 — Complete Inspection & Placement** (8-step full inspection + placement)
