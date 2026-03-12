# 2D Pose Estimation Models Comparison

## Evaluating VitPOSE, RTMO-17, and RTMO-26 for Optimal 2D Keypoint Detection

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-11.8+-76B900.svg)](https://developer.nvidia.com/cuda-toolkit)

This project compares three state-of-the-art 2D pose estimation models to determine the optimal detector for generating high-quality 2D keypoints from video data, which are then used for 3D pose estimation pipelines.

---

## Overview

### Problem Statement

For accurate 3D pose estimation, high-quality 2D keypoint detection is essential. This project evaluates three different pose detectors to identify which provides the best combination of:

- Temporal stability (smooth tracking across frames)
- Confidence scores (detection reliability)
- Pose quality (anatomical plausibility)
- Performance (speed and efficiency)

### Solution

We tested three models on the same video dataset:

1. RTMO-17: Real-time pose estimation with 17 COCO keypoints  
2. RTMO-26: Extended RTMO with 26 Halpe keypoints (includes foot points)  
3. VitPOSE: Vision Transformer-based pose estimation  

All models process videos frame-by-frame, extract 2D keypoints with confidence scores, and save results in a standardized NPZ format compatible with downstream 3D pose estimation models.

---

## Quick Results

Based on comprehensive evaluation across **40,024 frames** from **6 videos**:

| Metric | Winner | Value | Notes |
|------|------|------|------|
| Best Jitter (Smoothness) | RTMO-17 | 0.003622 | Lowest temporal noise |
| Best Confidence | VitPOSE | 0.928 | Highest detection confidence |
| Best Symmetry | RTMO-17 | 0.759 | Most anatomically balanced |
| Best Bone Consistency | RTMO-17 | 0.394 | Most stable limb lengths |
| Overall Ranking | VitPOSE / RTMO-17 |  | Best all-around performance |

**Recommendation**

- VitPOSE for highest accuracy and confidence  
- RTMO-17 for real-time applications with good quality  
- RTMO-26 when foot keypoints are needed  

---

## Table of Contents

- Features  
- Installation  
- Quick Start  
- Model Comparison  
- Usage Guide  
- Output Format  
- Evaluation Metrics  
- Results Analysis  
- FAQ  

---

## Features

### All Models Support

- Batch video processing (entire directories)
- Multiple video formats (MP4, AVI, MOV, MKV, etc.)
- Automatic person detection
- Multi-person pose estimation
- Skeleton visualization overlay on videos
- Standardized NPZ output format
- Normalized coordinates (0-1 range)
- GPU acceleration (CUDA support)

### Comparison Framework

- Temporal smoothness analysis (jitter measurement)
- Confidence score evaluation
- Anatomical plausibility checks (symmetry, bone consistency)
- Comprehensive metrics visualization
- Automatic ranking system

---

## Installation

### Prerequisites

```
Python 3.8 or higher
```

Check Python version:

```
python --version
```

For GPU acceleration:

```
nvidia-smi
```

---

### Install Dependencies

Core dependencies:

```
pip install transformers torch torchvision pillow requests opencv-python
```

RTMO models:

```
pip install rtmlib onnxruntime-gpu
```

PyTorch CUDA version:

```
pip install torchaudio --index-url https://download.pytorch.org/whl/cu118
```

Additional utilities:

```
pip install setuptools tqdm scipy numpy==1.26.4
pip install protobuf==3.20.*
```

---

### Verify Installation

Check PyTorch and CUDA:

```
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

Check RTMO:

```
python -c "from rtmlib import Body"
```

Check transformers:

```
python -c "from transformers import AutoProcessor"
```

---

## Quick Start

### Process Videos with All Models

Place videos in the input directory:

```
mkdir -p Data/raw_data/Videos
cp your_videos/*.mp4 Data/raw_data/Videos/
```

Run each model:

```
python RTMO_17.py
```

```
python RTMO_26.py
```

```
python VitPOSE.py
```

Compare results:

```
python 2d_model_comparison.py
```

Check outputs:

```
ls -lh Data/raw_data/2d\ Data/
```

---

## Model Comparison

### RTMO-17: Real-Time Pose Estimation

Architecture:

- Detector: YOLOX-m
- Pose estimator: RTMO
- Keypoints: 17 COCO format joints
- Backend: ONNX Runtime GPU

Advantages:

- Fast inference (~15-20 FPS on RTX 3090)
- Good accuracy-speed tradeoff
- Small model size (~50MB)
- Excellent temporal stability

Use Cases:

- Real-time applications
- Resource-constrained environments
- Standard pose estimation tasks

---

### RTMO-26: Extended Keypoints

Architecture:

- Detector: YOLOX-m
- Pose estimator: RTMPose-m Halpe-26
- Keypoints: 26 joints (17 COCO + 9 foot points)
- Backend: ONNX Runtime GPU

Advantages:

- Includes detailed foot keypoints
- Better bone consistency
- More anatomical detail
- Useful for biomechanics analysis

Use Cases:

- Gait analysis
- Sports biomechanics
- Full-body motion capture

---

### VitPOSE: Transformer-Based

Architecture:

- Detector: RT-DETR
- Pose estimator: VitPose-Base
- Keypoints: 17 COCO format joints
- Backend: PyTorch GPU

Advantages:

- Highest accuracy and confidence
- Best temporal smoothness
- Superior confidence scores
- Strong performance in challenging scenarios

Use Cases:

- High-accuracy applications
- Research environments
- Challenging lighting or occlusion conditions

---

## Output Format

All models save data in a standardized NPZ format.

### NPZ Structure

```
image_names
keypoints
bboxes
```

Keypoints format:

```
(N_persons, N_keypoints, 3)
```

Components:

```
[x, y, confidence]
```

Coordinates are normalized between 0 and 1.

---

## Evaluation Metrics

### Jitter

Measures temporal smoothness across frames.

Lower values indicate smoother tracking.

### Stability

Percentage of frames with valid detections.

Range:

```
0 – 1
```

All models achieved **1.000 stability**.

### Confidence

Average confidence score of predicted keypoints.

Higher values indicate more reliable detections.

### Symmetry

Measures anatomical balance between left and right body joints.

---

## Results Analysis

| Metric | Best Model | Value |
|------|------|------|
| Jitter | RTMO-17 | 0.003622 |
| Confidence | VitPOSE | 0.928 |
| Symmetry | RTMO-17 | 0.759 |
| Bone Consistency | RTMO-17 | 0.394 |

Observations:

VitPOSE achieved the highest confidence score, indicating strong keypoint detection reliability.

RTMO-17 achieved the lowest jitter and highest symmetry, demonstrating stable temporal tracking and balanced pose estimation.

RTMO-26 performs well but is mainly useful when additional foot keypoints are required.

---

## FAQ

### Which model should be used for 3D pose estimation?

VitPOSE provides the highest confidence keypoints and works well for accurate 3D reconstruction.

RTMO-17 can be used when real-time performance is required.

---

### How fast are the models?

Typical performance on RTX 3090:

RTMO-17 / RTMO-26: ~15–20 FPS  
VitPOSE: ~5–8 FPS

VitPOSE is slower but provides higher quality detections.

---

### Can multiple videos be processed?

Yes. Place all videos inside the input folder:

```
Data/raw_data/Videos
```

Run the model and all videos will be processed automatically.

---

## Integration

This 2D pose estimation step integrates with the complete pipeline:

```
Videos
   ↓
2D Pose Estimation
   ↓
2D Keypoints (NPZ)
   ↓
Data Preprocessing
   ↓
3D Models (GraphMLP / MotionBERT / MotionAGFormer)
   ↓
3D Pose Output
```

---

## File Descriptions

| File | Purpose | Model | Output |
|------|------|------|------|
| RTMO_17.py | 17-keypoint RTMO extraction | RTMO | NPZ + video |
| RTMO_26.py | 26-keypoint RTMO extraction | RTMPose | NPZ + video |
| VitPOSE.py | Transformer-based extraction | RT-DETR + VitPose | NPZ + video |
| 2d_model_comparison.py | Evaluation framework | All models | Metrics + plot |

---

## Summary

This project evaluates three modern 2D pose estimation models on a dataset containing **40,024 frames from 6 videos**.

Key findings:

- VitPOSE provides the highest confidence predictions.
- RTMO-17 produces the most stable and symmetric pose tracking.
- RTMO-26 is useful when foot keypoints are required.

Both **VitPOSE and RTMO-17 provide strong performance depending on the target application requirements**.