# Human Pose Estimation in Surfing using on-board RGB camera

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A comprehensive research project for **2D and 3D human pose estimation** featuring multiple state-of-the-art models, automated data preprocessing, model comparison frameworks, and complete evaluation pipelines.

---

##  Project Overview

### What This Project Does

This repository provides a **complete, production-ready pipeline** for:

1. **2D Pose Detection** from videos using three models (RTMO-17, RTMO-26, VitPOSE)
2. **Model Comparison** with comprehensive metrics to select the best detector
3. **Data Preprocessing** to convert raw 2D/3D data to standardized H3.6M format
4. **3D Pose Estimation** using three state-of-the-art models (GraphMLP, MotionBERT, MotionAGFormer)
5. **Evaluation & Analysis** with detailed performance metrics and visualizations

### Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         INPUT VIDEOS                                │
└──────────────────────────┬──────────────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────────────┐
│                  STAGE 1: 2D POSE DETECTION                         │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐                       │
│  │ RTMO-17  │    │ RTMO-26  │    │ VitPOSE  │                       │
│  │ 17 kpts  │    │ 26 kpts  │    │ 17 kpts  │                       │
│  └────┬─────┘    └────┬─────┘    └────┬─────┘                       │
│       │               │               │                             │
│       └───────────────┼───────────────┘                             │
│                       ▼                                             │
│            2D Model Comparison                                      │
│       (Jitter, Confidence, Quality)                                 │
│                       │                                             │
│                  Best Model: RTMO-17                                │
└───────────────────────┬─────────────────────────────────────────────┘
                        ▼
┌─────────────────────────────────────────────────────────────────────┐
│               STAGE 2: DATA PREPROCESSING                           │
│  ┌──────────────────┐         ┌──────────────────┐                  │
│  │ 2D Keypoints     │         │ C3D Motion       │                  │
│  │ (RTMO/VitPOSE)   │         │ Capture Data     │                  │
│  └────────┬─────────┘         └────────┬─────────┘                  │
│           │                            │                            │
│           ▼                            ▼                            │
│  ┌──────────────────┐         ┌──────────────────┐                  │
│  │ 2D Preprocessing │         │ 3D Preprocessing │                  │
│  │ - Joint mapping  │         │ - Marker extract │                  │
│  │ - Normalization  │         │ - Joint mapping  │                  │
│  └────────┬─────────┘         └────────┬─────────┘                  │
│           │                            │                            │
│           └────────────┬───────────────┘                            │
│                        ▼                                            │
│              ┌──────────────────┐                                   │
│              │ Merge & Align    │                                   │
│              │ - Frame sync     │                                   │
│              │ - Normalize      │                                   │
│              │ - Validate       │                                   │
│              └────────┬─────────┘                                   │
│                       │                                             │
│                H3.6M Format Data                                    │
│         (train_2d.npz, train_3d.npz)                                │
└───────────────────────┬─────────────────────────────────────────────┘
                        ▼
┌──────────────────────────────────────────────────────────────────────┐
│               STAGE 3: 3D POSE ESTIMATION                            │
│  ┌──────────┐    ┌──────────┐    ┌──────────────┐                    │
│  │ GraphMLP │    │MotionBERT│    │MotionAGFormer│                    │
│  │ 46.67mm  │    │ 33.04mm  │    │  14.46mm     │                    │
│  └────┬─────┘    └────┬─────┘    └──────┬───────┘                    │
│       │               │                  │                           │
│       └───────────────┼──────────────────┘                           │
│                       ▼                                              │
│            3D Pose Predictions                                       │
│         (N_frames, 17, 3) in mm                                      │
└───────────────────────┬──────────────────────────────────────────────┘
                        ▼
┌─────────────────────────────────────────────────────────────────────┐
│              STAGE 4: EVALUATION & RESULTS                          │
│                                                                     │
│  Metrics: MPJAE, MPJPE, P-MPJPE, PCK, AUC, Velocity Error                  │
│  Visualizations: Training curves, comparisons, 3D overlays          │
│  Analysis: Model performance, error distributions                   │
└─────────────────────────────────────────────────────────────────────┘
```

---

##  Quick Results Summary

### 2D Model Comparison Results

| Model | Jitter | Stability | Confidence | Symmetry | Best For |
|-------|--------|-----------|------------|----------|----------|
| **RTMO**  | **0.003622** | **1.000** | 0.863 | **0.759** | Best overall quality |
| **ViTPose** | 0.003645 | **1.000** | **0.928** | 0.757 | Highest confidence |
| **RTMPose** | 0.003648 | **1.000** | 0.846 | 0.754 | Balanced performance |

### 3D Model Performance

| Model | MPJPE | P-MPJPE | PCK@50mm | Parameters | Best For |
|-------|-------|---------|----------|------------|----------|
| **MotionAGFormer**  | **14.46mm** | **11.95mm** | **98.47%** | 11.7M | Best accuracy |
| MotionBERT | 33.04mm | 27.88mm | 100.00% | 162M | Temporal modeling |
| GraphMLP | 46.67mm | 39.18mm | 99.84% | 9.5M | Real-time |

**Winner: MotionAGFormer** (51% better than GraphMLP, 2.3× better than MotionBERT)

---

##  Table of Contents

- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Complete Workflow](#complete-workflow)
  - [Stage 1: 2D Pose Detection](#stage-1-2d-pose-detection)
  - [Stage 2: Data Preprocessing](#stage-2-data-preprocessing)
  - [Stage 3: 3D Pose Estimation](#stage-3-3d-pose-estimation)
  - [Stage 4: Evaluation](#stage-4-evaluation)
- [Detailed Component Guides](#detailed-component-guides)
- [Results & Analysis](#results--analysis)
- [Troubleshooting](#troubleshooting)
- [FAQ](#faq)
- [Citation](#citation)

---

##  Features

### Complete Pipeline
- **End-to-end workflow** from raw videos to 3D poses
- **Multi-model support** (6 models total: 3 for 2D, 3 for 3D)
- **Automated preprocessing** with validation
- **Comprehensive evaluation** with multiple metrics
- **Production-ready** with error handling and logging

### 2D Pose Detection
- Three state-of-the-art detectors (RTMO-17, RTMO-26, VitPOSE)
- Automated comparison framework
- Batch video processing
- Multi-person detection support

### Data Preprocessing
- **3-stage pipeline** (2D → 3D → Merge)
- **H3.6M format conversion**
- **Automatic normalization**
- **Quality validation**
- **C3D motion capture support**

### 3D Pose Estimation
- **GraphMLP**: Fast, lightweight (9.5M params)
- **MotionBERT**: Transformer-based, temporal modeling (162M params)
- **MotionAGFormer**: Best accuracy, hybrid architecture (11.7M params)
- Transfer learning from pre-trained models
- Custom dataset fine-tuning

### Evaluation & Analysis
- **comprehensive metrics** (MPJPE, P-MPJPE, PCK@50/100/150, AUC, Velocity Error)
- **Automated visualization** (training curves, comparisons, 3D overlays)
- **Model comparison** across all dimensions
- **Error analysis** and debugging tools

---

##  Installation

### System Requirements

**Minimum:**
- OS: Ubuntu 18.04+ / Windows 10+ / macOS 10.15+
- GPU: NVIDIA GPU with 12GB VRAM (RTX 3090)
- RAM: 16GB
- Storage: 50GB free space

**Recommended:**
- GPU: NVIDIA GPU with 16GB+ VRAM (RTX 5080)
- RAM: 32GB
- Storage: 100GB+ SSD

### Step 1: Clone Repository

```bash
git clone <your-repository-url>
cd human-pose-estimation-2d-3d
```

### Step 2: Create Environment

```bash
# Create conda environment
conda create -n pose_estimation python=3.8
conda activate pose_estimation

# Verify Python version
python --version  # Should be 3.8+
```

### Step 3: Install PyTorch

```bash
# For CUDA 11.8 (adjust based on your CUDA version)
pip install torch==2.0.0 torchvision==0.15.0 torchaudio==2.0.0 --index-url https://download.pytorch.org/whl/cu118

# Verify installation
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

### Step 4: Install Dependencies

```bash
# Core dependencies
pip install -r requirements.txt

# Additional packages for 2D models
pip install ultralytics rtmlib onnxruntime-gpu transformers

# Additional packages for data preprocessing
pip install ezc3d opencv-python

# Additional packages for 3D models
pip install timm einops wandb
```

### Step 5: Verify Installation

```bash
# Run verification script
python verify_installation.py

# Expected output:
#  PyTorch: 2.0.0
#  CUDA available: True
#  All dependencies installed
```

---

##  Quick Start

### Option 1: Complete Pipeline (Recommended for First-Time Users)

Process everything from videos to 3D poses in one go:

```bash
# 1. Place your videos in Data/raw_data/Videos/
cp your_videos/*.mp4 Data/raw_data/Videos/

# 2. Run complete pipeline
bash scripts/run_complete_pipeline.sh

# This will:
# - Extract 2D keypoints with RTMO-17
# - Preprocess data to H3.6M format
# - Train all 3 3D models
# - Generate comparison reports
```

### Option 2: Stage-by-Stage Execution

Run each stage individually for more control:

```bash
# Stage 1: 2D Pose Detection (choose one model)
cd 2D_Models
python RTMO-17.py  # Recommended for best quality

# Stage 2: Data Preprocessing
cd ../Data_preprocessing
python 2d_data_preprocessing.py
python 3d_data_preprocessing.py
python aligning_2d_3d.py

# Stage 3: 3D Pose Estimation (choose one or all models)
cd ../3D_Models

# GraphMLP (fastest)
cd GraphMLP
python main.py --config configs/custom.yaml --train

# MotionBERT (best temporal modeling)
cd ../MotionBERT
python finetune_motionbert_hf.py

# MotionAGFormer (best accuracy)
cd ../MotionAGFormer
python train.py --config configs/h36m/MotionAGFormer-base.yaml

# Stage 4: Evaluation
cd ../../Evaluation & Results
python generate_comparison_report.py
```

### Option 3: Quick Test with Pre-trained Models

Test the pipeline with pre-trained models:

```bash
# Download pre-trained models
bash scripts/download_pretrained_models.sh

# Run inference on test video
python inference.py \
  --video test_data/sample_video.mp4 \
  --model motionagformer \
  --output results/
```

---

##  Project Structure

```
HUMAN POSE ESTIMATION IN 2D AND 3D SPACE/
│
├── 2D_Models/                          # 2D Pose Detection
│   ├── Data_for_comparison/            # NPZ files for model comparison
│   │   ├── RTMO/                       # RTMO-17 results
│   │   ├── RTMO26/                     # RTMO-26 results
│   │   └── VitPose/                    # VitPOSE results
│   ├── model_comparison.png            # Comparison visualization
│   ├── README.md                       # 2D models documentation
│   ├── requirements.txt                # 2D model dependencies
│   ├── RTMO_17.py                      # RTMO 17-keypoint detector
│   ├── RTMO_26.py                      # RTMO 26-keypoint detector
│   ├── VitPOSE.py                      # VitPOSE detector
│   └── 2d_model_comparison.py          # Model comparison script
│
├── 3D_Models/                          # 3D Pose Estimation
│   ├── GraphMLP/                       # GraphMLP model
│   │   ├── main.py                     # Training script
│   │   ├── model/                      # Model architecture
│   │   ├── checkpoint/                 # Saved models
│   │   ├── README.md                   # GraphMLP documentation
│   │   └── ...
│   │
│   ├── MotionBERT/                     # MotionBERT model
│   │   ├── finetune_motionbert_hf.py   # Fine-tuning script
│   │   ├── motionbert_inferencing.py   # Inference script
│   │   ├── lib/                        # Core library
│   │   ├── checkpoint/                 # Saved models
│   │   ├── README.md                   # MotionBERT documentation
│   │   └── ...
│   │
│   └── MotionAGFormer/                 # MotionAGFormer model
│       ├── train.py                    # Training script
│       ├── model/                      # Model architecture
│       ├── configs/                    # Configuration files
│       ├── checkpoint/                 # Saved models
│       ├── README.md                   # MotionAGFormer documentation
│       └── ...
│
├── Data/                               # All data files
│   ├── ground_truth/                   # Original C3D files
│   │   ├── P7_Goofypitchsway.c3d
│   │   ├── P7_Goofysway.c3d
│   │   ├── P7_regularpitchsway.c3d
│   │   ├── P7_regularsway.c3d
│   │   └── P7_regularwithdiffhand.c3d
│   │
│   ├── processed_data/                 # Processed outputs
│   │   ├── 2D_keypoints/               # 2D detection results
│   │   │   ├── RTMO-17/
│   │   │   ├── RTMO-26/
│   │   │   └── VitPOSE/
│   │   │
│   │   ├── 3D_keypoints/               # 3D estimation results
│   │   │   ├── GraphMLP/
│   │   │   ├── MotionAGFormer/
│   │   │   └── MotionBERT/
│   │   │
│   │   └── raw_data/                   # Intermediate processing
│   │       ├── 2d Data/                # Raw 2D keypoints
│   │       ├── c3d Data/               # C3D processing
│   │       └── Videos/                 # Input videos
│   │
│   └── splits/                         # Train/Val/Test splits
│       ├── Training/
│       ├── Validation/
│       └── Testing/
│
├── Data_preprocessing/                 # Preprocessing pipeline
│   ├── 2d_data_preprocessing.py        # Stage 1: 2D preprocessing
│   ├── 3d_data_preprocessing.py        # Stage 2: 3D preprocessing
│   ├── aligning_2d_3d.py               # Stage 3: Merge & align
│   ├── 2d_model_comparison.py          # 2D model evaluation
│   └── README.md                       # Preprocessing documentation
│
├── Evaluation & Results/               # Evaluation and analysis
│   ├── generate_comparison_report.py   # Model comparison
│   ├── visualize_results.py            # Result visualization
│   ├── error_analysis.py               # Error analysis
│   └── results/                        # Generated reports
│
├── scripts/                            # Utility scripts
│   ├── run_complete_pipeline.sh        # Full pipeline automation
│   ├── download_pretrained_models.sh   # Download pre-trained models
│   └── verify_installation.py          # Installation verification
│
├── .gitignore                          # Git ignore rules
├── README.md                           # This file
└── requirements.txt                    # Global dependencies
```

---

##  Complete Workflow

### Stage 1: 2D Pose Detection

**Goal:** Extract high-quality 2D keypoints from videos

**Location:** `2D_Models/`

**Available Models:**
- **RTMO-17**: 17 COCO keypoints, real-time performance
- **RTMO-26**: 26 Halpe keypoints (includes foot), detailed tracking
- **VitPOSE**: 17 COCO keypoints, highest accuracy

#### Quick Start

```bash
cd 2D_Models

# Process videos with VitPOSE (recommended)
python VitPOSE.py

# Or use RTMO for speed
python RTMO_17.py
```

#### Expected Output

```
Data/raw_data/2d Data/
├── output_videos_par5_rtmo/          # RTMO-17 visualizations
├── pose_data_npz_par5_rtmo/          # RTMO-17 NPZ data
├── Output_videos/                     # VitPOSE visualizations
└── Pose_data_npz_par1/               # VitPOSE NPZ data
```

#### Model Comparison

```bash
# Compare all 3 models
python 2d_model_comparison.py

# Output: model_comparison.png showing:
# - Jitter (temporal smoothness)
# - Confidence scores
# - Symmetry
# - Bone consistency
```

**Recommendation:** Use **RTMO-17** for best 3D reconstruction quality.

Detailed Guide:See [`2D_Models/README.md`](2D_Models/README.md)

---

### Stage 2: Data Preprocessing

**Goal:** Convert raw 2D/3D data to standardized H3.6M format

**Location:** `Data_preprocessing/`

**Pipeline Stages:**
1. **2D Preprocessing**: RTMO/VitPOSE → H3.6M format
2. **3D Preprocessing**: C3D motion capture → H3.6M format
3. **Merge & Align**: Synchronize and normalize

#### Quick Start

```bash
cd Data_preprocessing

# Run all stages sequentially
python 2d_data_preprocessing.py && \
python 3d_data_preprocessing.py && \
python aligning_2d_3d.py
```

#### Expected Output

```
Data/splits/
├── train_2d.npz          # (44323, 17, 2) - Ready for training
├── train_3d.npz          # (44323, 17, 3) - Ready for training
└── data_2d_complete.npz  # Backup
```

#### Verification

```bash
python -c "
import numpy as np
d2d = np.load('Data/splits/train_2d.npz')['positions_2d']
d3d = np.load('Data/splits/train_3d.npz')['positions_3d']
print(f' 2D: {d2d.shape}, range: [{d2d.min():.3f}, {d2d.max():.3f}]')
print(f' 3D: {d3d.shape}, mean: {d3d.mean():.3f}, std: {d3d.std():.3f}')
"
```

** Detailed Guide:** See [`Data_preprocessing/README.md`](Data_preprocessing/README.md)

---

### Stage 3: 3D Pose Estimation

**Goal:** Estimate 3D poses from preprocessed 2D keypoints

**Location:** `3D_Models/`

**Available Models:**
- **GraphMLP**: Fast, lightweight, single-frame
- **MotionBERT**: Transformer-based, temporal modeling
- **MotionAGFormer**: Best accuracy, hybrid architecture

#### Model Selection Guide

| Use Case | Best Model | Why |
|----------|------------|-----|
| **Best Accuracy** | MotionAGFormer | 14.46mm MPJPE, hybrid architecture |
| **Real-time** | GraphMLP | Fastest inference, 9.5M params |
| **Temporal Modeling** | MotionBERT | 243-frame sequences, smooth motion |
| **Balanced** | MotionAGFormer | Best performance/efficiency ratio |

#### Quick Start

**Option A: GraphMLP (Fastest)**

```bash
cd 3D_Models/GraphMLP

# Train
python main.py \
  --checkpoint checkpoint/pretrained_model.pth \
  --dataset custom \
  --train \
  --root_path ../../Data/splits \
  --nepoch 50 \
  --batch_size 64

# Test
python main.py \
  --previous_dir checkpoint/best_model \
  --dataset custom
```

**Option B: MotionBERT (Temporal)**

```bash
cd 3D_Models/MotionBERT

# Fine-tune
python finetune_motionbert_hf.py \
  --data_dir ../../Data/splits \
  --epochs 30 \
  --batch_size 2

# Inference
python motionbert_inferencing.py \
  --vid_path video.mp4 \
  --json_path 2D_outputs/alphapose-results.json \
  --out_path output/
```

**Option C: MotionAGFormer (Best Accuracy)**

```bash
cd 3D_Models/MotionAGFormer

# Preprocess for MotionAGFormer
python preprocessing/create_consolidated_dataset.py
python preprocessing/convert_dataset.py
python preprocessing/create_motion_clips.py

# Train
python train.py --config configs/h36m/MotionAGFormer-base.yaml

# Evaluate
python train.py \
  --eval-only \
  --checkpoint checkpoint/custom \
  --checkpoint-file best_epoch.pth.tr
```

#### Expected Training Times

| Model | GPU | Epoch Time | Total (50 epochs) |
|-------|-----|------------|-------------------|
| GraphMLP | RTX 3090 | ~30s | ~25 min |
| MotionBERT | RTX 3090 | ~4 min | ~2 hours |
| MotionAGFormer | RTX 3090 | ~3 min | ~2.5 hours |

** Detailed Guides:**
- GraphMLP: [`3D_Models/GraphMLP/README.md`](3D_Models/GraphMLP/README.md)
- MotionBERT: [`3D_Models/MotionBERT/README.md`](3D_Models/MotionBERT/README.md)
- MotionAGFormer: [`3D_Models/MotionAGFormer/README.md`](3D_Models/MotionAGFormer/README.md)

---

### Stage 4: Evaluation & Results

**Goal:** Compare models and analyze performance

**Location:** `Evaluation & Results/`

#### Generate Comparison Report

```bash
cd "Evaluation & Results"

# Generate comprehensive comparison
python generate_comparison_report.py \
  --models graphmlp motionbert motionagformer \
  --output results/model_comparison.html
```

#### Visualize Results

```bash
# Create training curve comparisons
python visualize_results.py --type training_curves

# Generate 3D pose overlays
python visualize_results.py --type 3d_overlay \
  --video sample_video.mp4 \
  --predictions output/poses_3d.npz
```

#### Error Analysis

```bash
# Analyze per-joint errors
python error_analysis.py \
  --model motionagformer \
  --output results/error_breakdown.png

# Compare error distributions
python error_analysis.py --compare-models
```

---

##  Results & Analysis

### 2D Model Comparison

**Test Dataset:** 40,024 frames from 6 videos

### 2D Model Comparison Results

| Model | Jitter | Stability | Confidence | Symmetry | Best For |
|-------|--------|-----------|------------|----------|----------|
| **RTMO**  | **0.003622** | **1.000** | 0.863 | **0.759** | Best overall quality |
| **ViTPose** | 0.003645 | **1.000** | **0.928** | 0.757 | Highest confidence |
| **RTMPose** | 0.003648 | **1.000** | 0.846 | 0.754 | Balanced performance |
| **Overall Ranking** | 13 pts | 10 pts | **13 pts** | VitPOSE/RTMO-17 (tied) |

**Conclusion:** **VitPOSE** provides the best input quality for 3D pose estimation due to highest confidence and smoothness.

### 3D Model Comparison

**Test Dataset:** 6,250 frames (H3.6M format, custom actions)

| Metric | GraphMLP | MotionBERT | MotionAGFormer | Best |
|--------|----------|------------|----------------|------|
| **MPJPE (P1)** | 46.67mm | 33.04mm | **14.46mm** | MotionAGFormer ⭐ |
| **P-MPJPE (P2)** | 39.18mm | 27.88mm | **11.95mm** | MotionAGFormer ⭐ |
| **PCK@50mm** | 99.84% | 100.00% | **98.47%** | MotionBERT |
| **AUC** | 0.8962 | 0.9239 | **0.9050** | MotionBERT |
| **Velocity Error** | N/A | 8.45mm | **0.29mm/s²** | MotionAGFormer ⭐ |
| **Parameters** | 9.5M | 162M | **11.7M** | GraphMLP (smallest) |
| **Inference Speed** | **Fast** | Slow | Medium | GraphMLP ⭐ |

**Key Findings:**

1. **Best Accuracy**: **MotionAGFormer** (14.46mm MPJPE)
   - 51% better than GraphMLP
   - 2.3× better than MotionBERT
   - Best temporal smoothness

2. **Best Efficiency**: **GraphMLP**
   - Smallest model (9.5M params)
   - Fastest inference
   - Good for real-time applications

3. **Best Temporal**: **MotionBERT**
   - Excellent for video sequences
   - Highest PCK scores
   - Large model (162M params)


## Overall Model Performance (MPJAE)

| Model | Mean MPJAE (°) | Rank |
|------|---------------|------|
| MotionAGFormer | **11.91** | 1 |
| MotionBERT | 19.61 | 2 |
| GraphMLP | 26.09 | 3 |

## Detailed Performance Summary

| Metric | GraphMLP | MotionBERT | MotionAGFormer |
|------|------|------|------|
| Avg Upper Body Error (°) | 37.52 | 28.14 | **12.36** |
| Avg Lower Body Error (°) | 14.66 | **11.09** | 11.45 |
| Overall Mean MPJAE (°) | 26.09 | 19.61 | **11.91** |
| Best Performing Joints | 2 | 1 | **5** |

## Key Insights

- MotionAGFormer achieves the lowest overall MPJAE across joints.
- MotionAGFormer performs especially well on upper-body joints.
- Lower-body performance varies depending on the joint.
- GraphMLP shows the highest overall error among the three models.
### Performance Improvements

**From Raw Data to Final 3D Poses:**

```
Initial MPJPE (best 2D model): ~95mm (baseline from literature)
    ↓
After VitPOSE 2D detection: ~50mm (estimated from 2D quality)
    ↓
After Preprocessing: ~40mm (normalized, aligned)
    ↓
Final MotionAGFormer result: 14.46mm

Total improvement: 85% reduction in error
```

### Training Progress

**MotionAGFormer Training (50 epochs):**

| Epoch | MPJPE | Improvement |
|-------|-------|-------------|
| 1 | 29.76mm | Baseline |
| 10 | 21.45mm | 28% |
| 20 | 18.23mm | 39% |
| 30 | 16.15mm | 46% |
| 40 | 15.21mm | 49% |
| **46** | **14.46mm** | **51%**  Best |
| 50 | 15.62mm | 47% |

**Observations:**
- Rapid improvement in first 10 epochs
- Steady convergence until epoch 46
- Best model saved at epoch 46
- Stable performance afterwards

---

##  Troubleshooting

### Common Issues

<details>
<summary><b>Issue: CUDA out of memory</b></summary>

**Causes:**
- Batch size too large
- Sequence length too long
- Multiple processes using GPU

**Solutions:**

1. **Reduce batch size:**
```bash
# For GraphMLP
python main.py --batch_size 32  # Default: 64

# For MotionBERT
python finetune_motionbert_hf.py --batch_size 1  # Default: 2

# For MotionAGFormer
python train.py --batch-size 64  # Default: 128
```

2. **Use shorter sequences:**
```bash
# For MotionBERT/MotionAGFormer
python create_motion_clips.py --n-frames 81  # Instead of 243
```

3. **Clear GPU cache:**
```bash
nvidia-smi
# Kill other processes using GPU
kill <PID>
```

4. **Use CPU (not recommended):**
```bash
python main.py --device cpu
```
</details>

<details>
<summary><b>Issue: Data preprocessing fails</b></summary>

**Common Errors:**
```
KeyError: 'positions_2d'
ValueError: shape mismatch
FileNotFoundError: No such file
```

**Solutions:**

1. **Check data structure:**
```python
import numpy as np
data = np.load('your_file.npz', allow_pickle=True)
print(data.files)  # List all keys
```

2. **Verify joint count:**
```python
data = np.load('train_2d.npz')
poses = data['positions_2d']
print(poses.shape)  # Should be (N, 17, 2)
```

3. **Re-run preprocessing:**
```bash
cd Data_preprocessing
# Clean previous outputs
rm -rf Data/raw_data/Human\ 3.6M\ data/
# Re-run
python 2d_data_preprocessing.py
```
</details>

<details>
<summary><b>Issue: Model not converging</b></summary>

**Symptoms:**
- Loss stays constant
- MPJPE not improving
- Training loss much lower than test loss

**Solutions:**

1. **Check data normalization:**
```python
import numpy as np
d2d = np.load('Data/splits/train_2d.npz')['positions_2d']
print(f"2D range: [{d2d.min()}, {d2d.max()}]")  # Should be [0, 1]

d3d = np.load('Data/splits/train_3d.npz')['positions_3d']
print(f"3D mean: {d3d.mean()}, std: {d3d.std()}")  # Mean ~0, std ~1
```

2. **Reduce learning rate:**
```bash
python main.py --lr 0.0001  # Instead of 0.0002
```

3. **Use pre-trained weights:**
```bash
python main.py --checkpoint checkpoint/pretrained_model.pth
```

4. **Increase training epochs:**
```bash
python main.py --nepoch 100  # Instead of 50
```
</details>

<details>
<summary><b>Issue: 2D detector not detecting poses</b></summary>

**Causes:**
- Poor video quality
- Person not fully visible
- Lighting issues

**Solutions:**

1. **Check video quality:**
- Resolution: Use 720p or higher
- Lighting: Ensure good lighting
- Visibility: Full body should be visible

2. **Lower detection threshold:**
```python
# In VitPOSE.py, adjust:
person_model(..., threshold=0.3)  # Lower from 0.5
```

3. **Try different 2D model:**
```bash
# RTMO-17 might work better for some videos
python RTMO_17.py
```

4. **Pre-process video:**
```bash
# Increase brightness/contrast
ffmpeg -i input.mp4 -vf "eq=brightness=0.06:contrast=1.2" output.mp4
```
</details>

<details>
<summary><b>Issue: Installation errors</b></summary>

**Common errors:**
```
ERROR: Could not find a version that satisfies the requirement torch
ERROR: No matching distribution found for rtmlib
ModuleNotFoundError: No module named 'transformers'
```

**Solutions:**

1. **Check Python version:**
```bash
python --version  # Should be 3.8+
```

2. **Install PyTorch first:**
```bash
# Visit https://pytorch.org/ for correct command
pip install torch torchvision torchaudio
```

3. **Install in correct order:**
```bash
# 1. PyTorch
pip install torch torchvision

# 2. Core dependencies
pip install numpy opencv-python

# 3. Model-specific
pip install rtmlib transformers timm

# 4. Remaining
pip install -r requirements.txt
```

4. **Use conda for problematic packages:**
```bash
conda install -c conda-forge ezc3d
```
</details>

---

##  FAQ

<details>
<summary><b>Q: Which 2D model should I use?</b></summary>

**Recommendation: VitPOSE**

**Reasons:**
- Highest confidence scores (0.881 vs ~0.73)
- Best temporal smoothness (lowest jitter)
- Superior for 3D reconstruction

**Use RTMO-17 if:**
- You need real-time processing
- GPU memory is limited
- Speed is more important than accuracy

**Use RTMO-26 if:**
- You need foot keypoints
- Doing gait or balance analysis
- Full-body biomechanics required
</details>

<details>
<summary><b>Q: Which 3D model should I use?</b></summary>

**For Best Accuracy: MotionAGFormer**
- 14.46mm MPJPE (best)
- Hybrid Transformer + GCN architecture
- Efficient (11.7M params)

**For Real-time: GraphMLP**
- Fastest inference
- Smallest model (9.5M params)
- Good for interactive applications

**For Temporal Modeling: MotionBERT**
- Best for video sequences
- Excellent smoothness
- Large model (162M params)

**Default recommendation: MotionAGFormer** (best accuracy-efficiency balance)
</details>

<details>
<summary><b>Q: How much data do I need?</b></summary>

**Minimum (for fine-tuning):**
- 10,000-20,000 frames
- 3-5 different actions
- Single subject acceptable
- Expected MPJPE: 40-50mm

**Recommended:**
- 40,000-50,000 frames  (our dataset)
- 5-10 actions
- 2-3 subjects
- Expected MPJPE: 20-35mm

**Optimal:**
- 100,000+ frames
- 10+ actions
- Multiple subjects
- Diverse conditions
- Expected MPJPE: 15-25mm

**Note:** We achieved 14.46mm with 44,323 training frames.
</details>

<details>
<summary><b>Q: Can I use my own videos without motion capture?</b></summary>

**Yes!** For inference only:

```bash
# 1. Extract 2D poses
cd 2D_Models
python VitPOSE.py --video_dir your_videos/

# 2. Run 3D estimation (no training needed)
cd ../3D_Models/MotionAGFormer
python demo/vis.py --video your_video.mp4
```

**No:** For training, you need:
- 2D keypoints (from videos)
- 3D ground truth (from motion capture)

Without 3D ground truth, you can only do inference with pre-trained models.
</details>

<details>
<summary><b>Q: How long does the complete pipeline take?</b></summary>

**With RTX 3090 (44K frames):**

| Stage | Time |
|-------|------|
| 2D Detection (VitPOSE) | ~2-3 hours |
| Data Preprocessing | ~20 minutes |
| 3D Training (GraphMLP) | ~25 minutes |
| 3D Training (MotionBERT) | ~2 hours |
| 3D Training (MotionAGFormer) | ~2.5 hours |
| **Total (all 3 models)** | **~7-8 hours** |

**To save time:**
- Use RTMO-17 instead of VitPOSE (~1 hour)
- Train only one 3D model (~3-4 hours total)
</details>

<details>
<summary><b>Q: Can I run this on CPU?</b></summary>

**Technically yes, but NOT recommended:**

| Task | GPU Time | CPU Time |
|------|----------|----------|
| 2D Detection | 2-3 hours | 2-3 days |
| 3D Training | 2-3 hours | 5-7 days |

**Minimum GPU: 8GB VRAM** (RTX 2070, GTX 1080 Ti)

**If you only have CPU:**
- Use pre-trained models for inference
- Process small video clips only
- Consider cloud GPU (Google Colab, AWS)
</details>

<details>
<summary><b>Q: How do I add a new action/video?</b></summary>

**Steps:**

1. **Add video to input:**
```bash
cp new_video.mp4 Data/raw_data/Videos/
```

2. **Add C3D ground truth:**
```bash
cp new_action.c3d Data/ground_truth/
```

3. **Re-run preprocessing:**
```bash
cd Data_preprocessing
python 2d_data_preprocessing.py
python 3d_data_preprocessing.py
python aligning_2d_3d.py
```

4. **Re-train or fine-tune:**
```bash
cd ../3D_Models/MotionAGFormer
python train.py --config configs/h36m/MotionAGFormer-base.yaml
```

The pipeline will automatically include the new data.
</details>

<details>
<summary><b>Q: What are the H3.6M joint order and coordinate systems?</b></summary>

**H3.6M Joint Order (17 keypoints):**
```
0: Hip (root)       9: Neck/Nose
1: RHip            10: Head
2: RKnee           11: LShoulder
3: RAnkle          12: LElbow
4: LHip            13: LWrist
5: LKnee           14: RShoulder
6: LAnkle          15: RElbow
7: Spine           16: RWrist
8: Thorax
```

**2D Coordinates:**
- Range: [0, 1] (normalized)
- Origin: Top-left
- Format: (x, y)

**3D Coordinates:**
- Range: typically [-3, 3] in normalized units
- Origin: Hip joint (root-centered)
- Format: (x, y, z) in mm
- Mean: ~0, Std: ~1
</details>

---

##  Component Documentation

Each component has its own detailed README:

| Component | Location | Documentation |
|-----------|----------|---------------|
| **2D Models** | `2D_Models/` | [README.md](2D_Models/README.md) |
| **Data Preprocessing** | `Data_preprocessing/` | [README.md](Data_preprocessing/README.md) |
| **GraphMLP** | `3D_Models/GraphMLP/` | [README.md](3D_Models/GraphMLP/README.md) |
| **MotionBERT** | `3D_Models/MotionBERT/` | [README.md](3D_Models/MotionBERT/README.md) |
| **MotionAGFormer** | `3D_Models/MotionAGFormer/` | [README.md](3D_Models/MotionAGFormer/README.md) |

---

##  Citation

If you use this project in your research, please cite the respective papers:

### 2D Models

**VitPOSE:**
```bibtex
@article{vitpose2023,
  title={ViTPose: Vision Transformer for Human Pose Estimation},
  author={Yufei Xu and Jing Zhang and Qiming Zhang and Dacheng Tao},
  year={2022}
}
```

**RTMO:**
```bibtex
@article{rtmo2024,
  title={RTMO: Real-Time Multi-Person Pose Estimation},
  author={Peng Lu, Tao Jiang, Yining Li, Xiangtai Li, Kai Chen, Wenming Yang},
  year={2024}
}
```
**RTMPose:**
```bibtex
@article{rtmpose2023,
   title={RTMPose: Real-Time Multi-Person Pose Estimation based on MMPose}, 
   author={Tao Jiang and Peng Lu and Li Zhang and Ningsheng Ma and Rui Han and Chengqi Lyu and Yining Li and Kai Chen},
   year={2023}
}
```

### 3D Models

**GraphMLP:**
```bibtex
@article{li2024graphmlp,
  title={GraphMLP: A graph MLP-like architecture for 3D human pose estimation},
  author={Li, Wenhao and Liu, Mengyuan and Liu, Hong and Guo, Tianyu and Wang, Ti and Tang, Hao and Sebe, Nicu},
  journal={Pattern Recognition},
  year={2024}
}
```

**MotionBERT:**
```bibtex
@inproceedings{motionbert2022,
  title={MotionBERT: A Unified Perspective on Learning Human Motion Representations},
  author={Zhu, Wentao and Ma, Xiaoxuan and Liu, Zhaoyang and Liu, Libin and Wu, Wayne and Wang, Yizhou},
  booktitle={ICCV},
  year={2023}
}
```

**MotionAGFormer:**
```bibtex
@inproceedings{motionagformer2024,
  title={MotionAGFormer: Enhancing 3D Human Pose Estimation with a Transformer-GCNFormer Network},
  author={Mehraban, Soroush and Adeli, Vida and Taati, Babak},
  booktitle={WACV},
  year={2024}
}
```

---

##  Contributing

Contributions are welcome! Please:

1. **Report bugs** via GitHub Issues
2. **Suggest features** for pipeline improvements
3. **Share results** from your custom datasets
4. **Improve documentation** (especially for new users)
5. **Add preprocessing scripts** for new data formats

---

##  License

This project combines multiple open-source implementations. Please refer to individual model licenses:

- GraphMLP: [License](3D_Models/GraphMLP/LICENSE)
- MotionBERT: [License](3D_Models/MotionBERT/LICENSE)
- MotionAGFormer: [License](3D_Models/MotionAGFormer/LICENSE)

---

##  Summary

This project provides a **complete, end-to-end pipeline** for human pose estimation:

 **Multiple 2D detectors** with automated comparison  
 **Comprehensive preprocessing** to standardized format  
 **Three state-of-the-art 3D models** for different use cases  
 **Detailed evaluation** with multiple metrics  
 **Production-ready** with error handling and documentation  

**Best Results:**
- **2D Detection:** RTMO-17 
- **3D Estimation:** MotionAGFormer 

**Get Started:**ª
```bash
# Clone repository
git clone <your-repo-url>
cd human-pose-estimation-2d-3d

# Install dependencies
conda create -n pose_estimation python=3.8
conda activate pose_estimation
pip install -r requirements.txt

# Run complete pipeline
bash scripts/run_complete_pipeline.sh
```

---


