# Real-Time Industrial Anomaly Detection Engine (PatchCore)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.7%2B-green.svg)](https://opencv.org/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ed.svg)](https://www.docker.com/)

An industrial-grade, real-time anomaly detection and defect localization pipeline based on the **PatchCore** framework. This project adapts PatchCore for live video streams and low-latency edge inspection using **WideResNet-50** feature extraction, memory bank coreset reduction, and real-time OpenCV HUD overlays.

---

## Live Demo

![Live Anomaly Detection Demo](results/recording.gif)

---

## Key Features

* **High-Efficiency Memory Banks**: Utilizes greedy Coreset subsampling to compress nominal patch representations by **99%**, drastically reducing GPU memory footprint while retaining detection accuracy.
* **Low-Latency Inference**: Achieves real-time processing capabilities on live webcam feeds and video streams with continuous HUD updates (FPS counter, dynamic anomaly scoring, and calibrated threshold badges via `thresholds.json`).
* **Smooth Heatmap Localization**: Converts high-dimensional nearest-neighbor patch distances into continuous $28 \times 28$ spatial maps, upscaled with bilinear interpolation and 2D Gaussian kernel smoothing ($\sigma \approx 4.0$).
* **Containerized Deployment**: Fully dockerized environment (`Dockerfile` & `docker-compose.yml`) for seamless multi-platform execution.

---

## System Architecture

```text
[ Input Frame ] ──► [ WideResNet-50 Backbone ] ──► [ Feature Aggregation (L2 + L3) ]
                                                              │
[ Heatmap Overlay ] ◄── [ Gaussian Smoothing ] ◄── [ Coreset L2 Nearest Search ]
```

1. **Feature Extraction**: Extract mid-level patch embeddings from `layer2` and `layer3` of a pre-trained WideResNet-50 (`src/backbone.py`).
2. **Spatial Alignment**: Interpolate `layer3` ($14 \times 14$) to match `layer2` ($28 \times 28$) and concatenate along channel dimensions ($D = 3072$).
3. **Coreset Sampling**: Reduce full nominal patch sets down to $1\%$ using greedy max-min sampling during training and store them in `memory_banks/`.
4. **Distance Search & Scoring**: Compute Euclidean distance ($L2$) between incoming video frame patches and nominal coreset patches (`src/memory_bank.py` & `src/search_score.py`).

---

## Benchmark Results

Evaluated across **MVTec AD** categories (full logs stored in `results/patchcore_results.txt` and calibrated thresholds in `thresholds.json`):

| Category | Dataset Split | Image-Level AUROC | Threshold Score |
| :--- | :--- | :--- | :--- |
| **Wood** | MVTec AD Test | **98.2%** | `26.59` |
| **Carpet** | MVTec AD Test | **97.6%** | `24.10` |

---

## Quick Start

### 1. Prerequisites & Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/your-username/patchcore-live-anomaly-detection.git
cd patchcore-live-anomaly-detection
pip install -r requirements.txt
```

### 2. Dataset Preparation

Download the **MVTec AD** dataset and place the categories into `datasets/MVTec_AD/`:

```text
datasets/MVTec_AD/
├── bottle/
├── cable/
├── capsule/
├── carpet/
├── grid/
├── leather/
├── pill/
├── screw/
├── toothbrush/
├── transistor/
└── wood/
    ├── train/
    │   └── good/
    └── test/
        ├── good/
        └── defect_type/
```

### 3. Model Fitting & Offline Evaluation

Run `main.py` to build the coreset memory banks under `memory_banks/`, compute anomaly thresholds (`thresholds.json`), and save evaluation metrics and heatmaps to `results/`:

```bash
python main.py
```

### 4. Local Live Inference

To run live inference directly on your host machine:

```bash
# Start the webcam/video stream server
python app_live.py

# In a second terminal, run the live inference client
python live_video.py
```

---

## Docker Deployment (Live Stream Evaluation)

Because Docker containers cannot reliably access local hardware cameras directly across all host operating systems, live evaluation follows a two-step host-to-container workflow:

### Step 1: Start the Host Camera Stream

First, run `app_live.py` directly on your host machine to access the physical webcam and broadcast the video stream over a local URL:

```bash
python app_live.py
```

*(Keep this terminal running and note the local stream URL displayed in the console, e.g., `http://127.0.0.1:5000/video_feed`).*

### Step 2: Run the Docker Container for Live Evaluation

In a separate terminal, build and start the container (using `docker-compose` or `docker run`) with access to your host network, saved `memory_banks/`, and `thresholds.json` so `live_video.py` can connect to the camera URL and perform live inference:

#### Option A: Using Docker Compose

```bash
docker-compose up --build
```

#### Option B: Using Docker CLI

```bash
# Build the Docker image
docker build -t patchcore-anomaly-detector .

# Run on Linux (using host networking)
docker run --rm --network="host" \
  -v "${PWD}/memory_banks:/app/memory_banks" \
  -v "${PWD}/thresholds.json:/app/thresholds.json" \
  patchcore-anomaly-detector

# Run on Windows / macOS Docker Desktop
docker run --rm \
  -v "${PWD}/memory_banks:/app/memory_banks" \
  -v "${PWD}/thresholds.json:/app/thresholds.json" \
  -e STREAM_URL="http://host.docker.internal:5000/video_feed" \
  patchcore-anomaly-detector
```

> **Note:** Ensure the stream URL configured in `configs/` or passed via environment variables/arguments matches the exact URL exposed by `app_live.py`.

---

## Project Structure

```text
PATCHCORE/
├── configs/                  # Configuration files for model, training, and stream parameters
├── datasets/
│   └── MVTec_AD/             # MVTec Anomaly Detection dataset categories
├── memory_banks/             # Saved coreset memory banks generated during training
├── play_ground/              # Jupyter notebooks for experimentation and prototyping
├── results/                  # Evaluation outputs, per-category heatmaps, logs, and demo GIF
│   ├── patchcore_results.txt # Quantitative evaluation summary across categories
│   └── recording.gif         # Demo recording of live anomaly detection
├── src/
│   ├── backbone.py           # WideResNet-50 feature extraction hooks and spatial alignment
│   ├── datasetloader.py      # Dataset loading and preprocessing utilities
│   ├── image_transformer.py  # Image resizing, normalization, and tensor transformations
│   ├── memory_bank.py        # Greedy coreset subsampling and L2 nearest-neighbor search
│   ├── patchcore.py          # Core PatchCore model pipeline (fit and predict)
│   ├── save_images.py        # Visualization and heatmap saving utilities
│   ├── search_score.py       # Spatial upsampling and Gaussian heatmap smoothing
│   ├── test.py               # Offline evaluation and AUROC scoring routines
│   └── train.py              # Memory bank fitting and threshold calibration routines
├── app_live.py               # Host camera capture and local video stream server
├── docker-compose.yml        # Multi-container / service orchestration configuration
├── Dockerfile                # Container image definition for inference deployment
├── live_video.py             # Live video stream inference client and OpenCV HUD renderer
├── main.py                   # Entry point for offline training, evaluation, and threshold generation
├── readme.md                 # Project documentation
├── requirements.txt          # Python package dependencies
└── thresholds.json           # Calibrated per-category anomaly score thresholds
```