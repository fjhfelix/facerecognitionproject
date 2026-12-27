# 🧬 AURA Biometric Vision Studio v3.0

**Next-Generation Real-Time Face Recognition, 106-Landmark Anti-Spoofing, Active eKYC Challenge & 3D Head Pose Command Center**

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![InsightFace](https://img.shields.io/badge/InsightFace-buffalo__l%20(512--D)-10B981)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CoreML%20%7C%20CUDA%20%7C%20CPU-0EA5E9)
![Flask](https://img.shields.io/badge/Web%20Studio-Flask%20SPA%20%2B%20WebRTC-6366F1)
![Privacy](https://img.shields.io/badge/Privacy-100%25%20On--Device-F59E0B)

---

## 📖 Overview

**AURA Biometric Vision Studio v3.0** is a full-stack, real-time biometric authentication, anti-spoofing (eKYC), and attention-monitoring platform powered by **InsightFace (`buffalo_l`)** and **ONNX Runtime Hardware Acceleration**.

Designed for identity verification, smart access control, and exam proctoring, v3.0 introduces a **Hybrid CoreML / CUDA / CPU inference architecture**, a **zero-reload Glassmorphic Single-Page Application (SPA)**, **60fps Retina `<canvas>` vector HUD overlays**, **live multi-angle FaceID enrollment**, and an **AI Photo Lab** for 1:N group inspection and 1:1 face verification.

---

## ✨ What's New in v3.0 (v2.0 → v3.0 Upgrade Comparison)

| Capability | Legacy System (v2.0) | **AURA Biometric Studio (v3.0)** |
| :--- | :--- | :--- |
| **Hardware Acceleration** | Forced `CPUExecutionProvider` on all models (~58.8 ms/face, 7–8 FPS) | **Hybrid CoreML Neural Engine / CUDA + CPU**: 512-D recognition in **4.21 ms/face (14× faster)**, **30+ FPS** real-time throughput |
| **Web Experience** | 8 separate pages; 4 pages only displayed static *"run Python in terminal"* instructions | **100% Interactive Glassmorphic SPA** (Dark Obsidian & Light Studio themes), instant **EN / VI** switcher, **Web Audio API** biometric chimes |
| **Camera & Vision HUD** | Single blocking OpenCV MJPEG stream with basic `cv2.rectangle` boxes | **Dual Camera Pipeline**: **Browser WebRTC + 60fps Retina `<canvas>` Cyber-HUD** (corner reticles, 106-point cyan mesh, 3D gaze vector) + **Server MJPEG HUD** |
| **Liveness & Anti-Spoofing** | Simple >1px bbox shift check (easily bypassed by hand-held photos; cross-contaminated multi-face state) | **Per-Track Multi-Signal Fusion**: **106-Landmark Eye Aspect Ratio (EAR)** blink waveform, **MAR/Smile** dynamics, **Passive Texture/Glare** analysis, **3D Parallax** check & **Active 3-Step eKYC Challenge** |
| **Head Pose & Proctoring** | Basic 2D horizontal nose offset (legacy CLI had swapped Pitch/Yaw axes) | **True 3D Pose (`1k3d68` + `solvePnP`)**: Accurate **Yaw, Pitch, Roll (°)** telemetry + continuous **Focus / Attention Score** |
| **Identity Enrollment** | Required stopping server, running CLI capture + `build_embeddings.py` (~30–60s), and restarting server | **Live 5-Angle Guided FaceID Scanner** & **Drag-and-Drop Batch Photo Upload** with **4 ms Hot-Reload** into Master Centroids (zero server restart) |
| **AI Photo Lab** | Not available | **1:N Single/Group Photo Inspector** (with 1-click quick enrollment for unknown faces) & **1:1 Biometric Face Verification** |
| **Database & Auditing** | Synchronous SQLite open/close inside the video frame loop | **Zero-Latency Async SQLite WAL Queue (`0 ms` frame overhead)** with cropped **Face Snapshot Thumbnails**, live filtering & 1-click CSV export |

---

## 🌟 Five Interactive Web Modules

### 1. 🖥️ Live Vision Command (`Live Command`)
- Real-time multi-face detection, tracking (`IoU + Centroid Tracker`), and temporal embedding voting.
- Switchable HUD styles on the fly: **`Cyber HUD`**, **`106-Mesh`** (dense 106-point facial landmarks), and **`Minimal`**.
- Live subject telemetry panel featuring **Yaw / Pitch / Roll (°)** indicators, real-time scrolling **106-Pt EAR Blink Waveform**, **Age & Gender** estimation, and **Focus Score**.
- Instant runtime tuning sliders for **Cosine Similarity Threshold**, **Anti-Spoof Strictness** (`Relaxed` / `Balanced` / `Strict`), and **Detection Resolution** (`320px` / `480px` / `640px`).

### 2. 🛡️ Active Biometric Liveness Chamber (`Active eKYC`)
- Banking/FaceID-grade interactive verification chamber that generates randomized **3-step physical challenges** (*Blink naturally*, *Turn head left*, *Turn head right*, *Smile / open mouth*, *Nod up or down*).
- Surrounds the live viewport with an animated circular progress ring, countdown timer, anti-spoof texture guard, and harmonic verification chimes.

### 3. 📸 Guided FaceID Enrollment & Identity Vault (`FaceID Enroll`)
- **Auto 5-Angle Scanner**: Guides users through 5 head orientations (`Straight`, `Left`, `Right`, `Up`, `Down`), automatically gating for sharpness, brightness, and face size before indexing 512-D vectors on the fly.
- **Batch Photo Dropzone**: Drag and drop multiple portrait photos to auto-crop `256×256` aligned faces and hot-load embeddings immediately.
- **Visual Identity Vault**: Manage enrolled individuals with face avatars, vector counts, instant rename, deletion, and full vault re-optimization (`Master Centroid + Outlier Pruning`).

### 4. 🖼️ AI Photo Inspector & 1:1 Verification Lab (`AI Photo Lab`)
- **1:N Group & Portrait Inspector**: Upload any single or group photo to receive an annotated Cyber-HUD image and detailed biometric cards for every detected face (identity match, top-3 candidates, age, sex, 3D pose, quality score, and 1-click instant enrollment for unknown subjects).
- **1:1 Biometric Verification**: Compare any two face photos side-by-side with exact 512-D ArcFace cosine similarity scoring and match tier classification.

### 5. 📊 Dataset Intelligence & Security Audit Logs (`Dataset & Logs`)
- **Dataset Health & Cleaner**: Visualizes 5-angle 3D pose coverage bars per person, previews blurry, poorly lit, or near-duplicate (`>96.5%` similarity) samples, and cleans + re-indexes the dataset in one click.
- **Audit Trail**: Searchable recognition and spoof-alert logs complete with **cropped face snapshots**, timestamps, pose angles, and 1-click **CSV report export**.

---

## 🏗️ Project Architecture

```text
facerecognitionproject/
├── app.py                        # Flask SPA & REST / Binary Vision API Server (Port 8080)
├── start_studio.sh               # One-command launcher for macOS / Linux
├── requirements.txt              # Cross-platform Python dependencies
│
├── core/                         # v3.0 AI Vision & Data Core
│   ├── engine.py                 # Hybrid CoreML/CUDA/CPU Suite, Multi-Face Tracker & Identity Vault
│   ├── biometrics.py             # 106-Pt EAR/MAR, 3D Pose, Passive Texture Anti-Spoof & Active eKYC
│   ├── database.py               # Thread-safe SQLite WAL + Async Write Queue + Analytics Queries
│   └── hud_renderer.py           # OpenCV Cyber-Biometric HUD Renderer (Server Stream & CLI)
│
├── templates/
│   └── index.html                # Unified Single-Page Application (5 interactive workspaces)
├── static/
│   ├── css/style.css             # Cyber-Obsidian Glassmorphism & Clean Light Studio design system
│   └── js/app.js                 # 60fps Retina Canvas HUD, WebRTC pipeline, Web Audio, EN/VI i18n
│
├── utils/                        # Hardware provider, model cache & cross-platform camera helpers
│   ├── provider_helper.py
│   ├── camera_helper.py
│   └── model_helper.py
│
├── integrated_system.py          # Desktop OpenCV Window mode (upgraded to CoreML & Cyber HUD)
├── build_embeddings.py           # CLI 512-D Embedding & Master Centroid builder
├── dataset_pose_analyzer.py      # CLI 3D Pose distribution & diversity auditor
├── dataset_quality_cleaner.py    # CLI blur, lighting & near-duplicate cleaner
└── main_system.py                # Interactive CLI launcher menu
```

---

## 🚀 Quick Start

### 1. Prerequisites & Installation

Requires **Python 3.9 – 3.13** (Conda or `venv` recommended).

```bash
# Clone the repository
git clone https://github.com/fjhfelix/facerecognitionproject.git
cd facerecognitionproject

# Install dependencies
pip install -r requirements.txt

# Optional: verify environment & hardware providers
python check_installation.py
```
*(On first launch, InsightFace automatically caches the `buffalo_l` ONNX weights into `~/.insightface/models/buffalo_l/`).*

### 2. Launch AURA Web Studio (Recommended)

```bash
chmod +x start_studio.sh
./start_studio.sh
```
Or run directly with Python:
```bash
python app.py
```
Then open **`http://localhost:8080`** in your browser.

> **Zero-Setup Boot:** Unlike legacy versions, AURA v3.0 starts cleanly even with an empty `dataset/` folder — you can enroll new identities directly inside the browser!

### 3. Desktop CLI Mode (Optional)

```bash
# Run standalone OpenCV desktop HUD window
python integrated_system.py
# Controls: [m] Cycle HUD Style (Cyber / 106-Mesh / Minimal) | [q] Quit

# Or open the interactive CLI menu
python main_system.py
```

---

## 🔌 Key REST & Vision API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/frame` | Low-latency binary JPEG inference endpoint returning tracked faces, 3D pose, 106-pt EAR/MAR & telemetry |
| `GET` | `/video_feed` | Server-side OpenCV MJPEG stream with rendered Cyber-Biometric HUD |
| `GET` | `/api/system` | Hardware accelerator status, runtime config, vault counts & telemetry |
| `POST` | `/api/config` | Live hot-update of similarity threshold, liveness strictness, HUD style & scan resolution |
| `GET` | `/api/identities` | List all registered identities with thumbnails and vector counts |
| `POST` | `/api/enroll/frame` | Validate quality/pose, crop `256×256` face, and hot-index a live enrollment frame |
| `POST` | `/api/enroll/upload` | Batch enroll multiple uploaded portrait images |
| `POST` | `/api/embeddings/rebuild` | Re-index entire `dataset/` using CoreML/GPU and recompute Master Centroids |
| `POST` | `/api/dataset/analyze` | Audit 3D pose diversity and detect/clean blurry or duplicate images |
| `POST` | `/api/challenge/start` | Start a randomized 3-step Active eKYC Liveness Challenge |
| `POST` | `/api/studio/inspect` | 1:N biometric analysis on any uploaded portrait or group photo |
| `POST` | `/api/studio/compare` | 1:1 cosine similarity verification between two uploaded face images |
| `GET` | `/api/logs` | Searchable & filterable biometric audit trail with snapshots |
| `GET` | `/api/logs/export.csv` | Download full recognition & security event history as CSV |

---

## ⚡ Performance Benchmarks (Apple Silicon M-Series)

By isolating dynamic-shape face detection (`det_10g.onnx`) on CPU while offloading all fixed-shape neural networks to **Apple CoreML (`CoreMLExecutionProvider`)**, AURA v3.0 eliminates ONNX dynamic rank conflicts while unlocking massive hardware acceleration:

| Neural Sub-Model | Task | Legacy CPU Latency | **AURA v3.0 Hybrid CoreML** | Speedup |
| :--- | :--- | :---: | :---: | :---: |
| `w600k_r50.onnx` | 512-D ArcFace Recognition | `58.80 ms` | **`4.21 ms`** | **14.0×** |
| `2d106det.onnx` | 106-Point Facial Landmarks | `18.70 ms` | **`0.96 ms`** | **19.5×** |
| `1k3d68.onnx` | 68-Point 3D Mesh & Pose | `~72.0 ms` | **`2.98 ms`** | **24.1×** |
| `genderage.onnx` | Age & Gender Estimation | `0.75 ms` | **`0.70 ms`** | **1.1×** |

- **End-to-End HTTP Frame Pipeline (`/api/frame`)**: `~31 ms/frame` (**~32 FPS**) with smooth **60 FPS** client-side `<canvas>` box interpolation.

---

## 🔐 Security & Privacy

- **100% Local Processing**: All camera streams, facial embeddings, and SQLite audit logs are processed and stored locally on-device with zero external cloud calls.
- **Repository Hygiene**: `.gitignore` automatically excludes `dataset/`, `models/*.pickle`, and `logs/` so personal biometric images and embeddings are never accidentally committed to public repositories.

---

## 👨‍💻 Author

**Felix Pham (范家豪)**  
International Bachelor's Program in Informatics (IBPI)  
Yuan Ze University, Taiwan  
GitHub: [@fjhfelix](https://github.com/fjhfelix) · Email: phiphi.pham@outlook.com

---

## 📄 License

Developed for academic research, computer vision engineering, and educational demonstration.
