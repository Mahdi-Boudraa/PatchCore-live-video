# Real-Time Industrial Anomaly Detection Engine (PatchCore)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.7%2B-green.svg)](https://opencv.org/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ed.svg)](https://www.docker.com/)

An industrial-grade, real-time anomaly detection and defect localization pipeline based on the **PatchCore** framework. This project adapts PatchCore for live video streams and low-latency edge inspection using **WideResNet-50** feature extraction, memory bank coreset reduction, and real-time OpenCV HUD overlays.

---

## 🚀 Key Features

* **High-Efficiency Memory Banks**: Utilizes greedy Coreset subsampling to compress nominal patch representations by **99%**, drastically reducing GPU memory footprint while retaining detection accuracy.
* **Low-Latency Inference**: Achieves real-time processing capabilities on live webcam feeds and video streams with continuous HUD updates (FPS counter, dynamic anomaly scoring, and threshold badges).
* **Smooth Heatmap Localization**: Converts high-dimensional nearest-neighbor patch distances into continuous $28 \times 28$ spatial maps, upscaled with bilinear interpolation and 2D Gaussian kernel smoothing ($\sigma \approx 4.0$).
* **Containerized Deployment**: Fully dockerized environment for seamless multi-platform execution.

---

## 🧠 System Architecture

```text
[ Input Frame ] ──► [ WideResNet-50 Backbone ] ──► [ Feature Aggregation (L2 + L3) ]
                                                              │
[ Heatmap Overlay ] ◄── [ Gaussian Smoothing ] ◄── [ Coreset L2 Nearest Search ]
```

1. **Feature Extraction**: Extract mid-level patch embeddings from `layer2` and `layer3` of a pre-trained WideResNet-50.
2. **Spatial Alignment**: Interpolate `layer3` ($14 \times 14$) to match `layer2` ($28 \times 28$) and concatenate along channel dimensions ($D = 3072$).
3. **Coreset Sampling**: Reduce full nominal patch sets down to $1\%$ using greedy max-min sampling during training.
4. **Distance Search & Scoring**: Compute Euclidean distance ($L2$) between incoming video frame patches and nominal coreset patches.

---

## 📊 Benchmark Results

Evaluated on the **MVTec AD** dataset:

| Category | Dataset Split | Image-Level AUROC | Threshold Score |
| :--- | :--- | :--- | :--- |
| **Wood** | MVTec AD Test | **98.2%** | `26.59` |
| **Carpet** | MVTec AD Test | **97.6%** | `24.10` |

---

## 🛠️ Quick Start

### 1. Prerequisites & Installation

Clone the repository and install dependencies:

```bash
git clone [https://github.com/your-username/patchcore-live-anomaly-detection.git](https://github.com/your-username/patchcore-live-anomaly-detection.git)
cd patchcore-live-anomaly-detection
pip install -r requirements.txt
```

### 2. Dataset Preparation

Download the **MVTec AD** dataset and place the categories into `datasets/MVTec_AD/`:

```text
datasets/MVTec_AD/
└── wood/
    ├── train/
    │   └── good/
    └── test/
        ├── good/
        └── defect_type/
```

### 3. Model Fitting & Offline Evaluation

Run `main.py` to train the memory bank coreset on normal samples and evaluate overall AUROC metrics:

```bash
python main.py
```

### 4. Run Live Video / Webcam Stream

Launch the live streaming engine with HUD overlays:

```bash
python app_live.py
```

---

## 🐳 Docker Deployment

To build and run the application inside a clean container:

```bash
# Build the Docker image
docker build -t patchcore-anomaly-detector .

# Run container with mounted local checkpoints
docker run --rm -v "${PWD}/checkpoints:/app/checkpoints" patchcore-anomaly-detector
```

---

## 📜 Project Structure

* `src/backbone.py`: Feature extraction hooks and layer alignment.
* `src/memory_bank.py`: Coreset reduction and FAISS / PyTorch $L2$ distance search engine.
* `src/patchcore.py`: Main model pipeline for training (`fit`) and inference (`predict`).
* `src/search_score.py`: Heatmap spatial upsampling and Gaussian filtering.
* `app_live.py`: Real-time OpenCV video stream rendering engine.