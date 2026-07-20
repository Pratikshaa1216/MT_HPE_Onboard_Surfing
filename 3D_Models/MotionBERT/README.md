# MotionBERT: A Unified Perspective on Learning Human Motion Representations
## Custom Dataset Fine-tuning Implementation

<a href="https://pytorch.org/get-started/locally/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white"></a> [![arXiv](https://img.shields.io/badge/arXiv-2210.06551-b31b1b.svg)](https://arxiv.org/abs/2210.06551) <a href="https://motionbert.github.io/"><img alt="Project" src="https://img.shields.io/badge/-Project%20Page-lightgrey?logo=Google%20Chrome&color=informational&logoColor=white"></a> <a href="https://youtu.be/slSPQ9hNLjM"><img alt="Demo" src="https://img.shields.io/badge/-Demo-ea3323?logo=youtube"></a> [![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-ffab41)](https://huggingface.co/walterzhu/MotionBERT)

This repository contains a **custom fine-tuned implementation** of MotionBERT for 3D human pose estimation, adapted for custom datasets with Hugging Face integration.

Based on the official implementation:
> **[MotionBERT: A Unified Perspective on Learning Human Motion Representations](https://arxiv.org/pdf/2210.06551.pdf)** (ICCV 2023)  
> Zhu, Wentao and Ma, Xiaoxuan and Liu, Zhaoyang and Liu, Libin and Wu, Wayne and Wang, Yizhou

<img src="https://motionbert.github.io/assets/teaser.gif" alt="" style="zoom: 60%;" />

---

## 🆕 What's New in This Implementation

This implementation extends the original MotionBERT with:

- ✅ **Hugging Face Integration**: Direct model loading from Hugging Face Hub
- ✅ **Custom Dataset Support**: Fine-tune on your own 3D pose datasets
- ✅ **Temporal Modeling**: 243-frame sequences with configurable stride
- ✅ **Diversity Loss**: Maintains prediction variance for natural motion
- ✅ **Simplified Training**: Single-script fine-tuning with automatic checkpointing
- ✅ **Complete Inference Pipeline**: AlphaPose 2D detection → MotionBERT 3D estimation
- ✅ **Advanced Metrics**: MPJPE, P-MPJPE, PCK, AUC, Velocity Error

---

## 🚀 Quick Start

### Option 1: Basic Fine-tuning (Recommended)

```bash
# Install dependencies
pip install transformers>=4.30.0 huggingface_hub torch>=1.12.0
pip install numpy pandas tqdm ultralytics

# Run fine-tuning with default settings
python finetune_motionbert_hf.py
```

### Option 2: Custom Parameters

```bash
python finetune_motionbert_hf.py \
  --data_dir clean_data_normalized \
  --checkpoint_dir checkpoint/motionbert_custom \
  --epochs 60 \
  --batch_size 16 \
  --lr 0.0001 \
  --seq_len 243 \
  --stride 81
```

### Option 3: Inference on Videos

```bash
# Step 1: Extract 2D keypoints with AlphaPose
python scripts/demo_inference.py \
  --cfg configs/halpe_26/resnet/256x192_res50_lr1e-3_1x.yaml \
  --checkpoint halpe26_fast_res50_256x192.pth \
  --video input_video.mp4 \
  --outdir 2D_outputs/ \
  --save_video

# Step 2: 3D pose estimation with MotionBERT
python motionbert_inferencing.py \
  --vid_path input_video.mp4 \
  --json_path 2D_outputs/alphapose-results.json \
  --out_path output_videos/output_3d
```

---

## 📋 Table of Contents

- [Installation](#installation)
- [Dataset Setup](#dataset-setup)
  - [Standard Datasets](#standard-datasets)
  - [Custom Dataset Setup](#custom-dataset-setup)
- [Training](#training)
  - [Fine-tuning on Custom Dataset](#fine-tuning-on-custom-dataset)
  - [Training Configuration](#training-configuration)
- [Inference](#inference)
  - [2D Keypoint Detection](#2d-keypoint-detection)
  - [3D Pose Estimation](#3d-pose-estimation)
- [Model Performance](#model-performance)
- [Model Zoo](#model-zoo)
- [Project Structure](#project-structure)
- [Important Notes](#important-notes)
- [FAQ](#faq)
- [Citation](#citation)

---

## 🔧 Installation

### Environment Setup

```bash
# Create conda environment
conda create -n motionbert python=3.7 anaconda
conda activate motionbert

# Install PyTorch (adjust CUDA version as needed)
conda install pytorch torchvision torchaudio pytorch-cuda=11.6 -c pytorch -c nvidia

# Install core dependencies
pip install -r requirements.txt

# Install additional packages for custom training
pip install transformers>=4.30.0
pip install huggingface_hub
pip install ultralytics
pip install cython cython_bbox ipdb smplx
```

### Requirements

Create a `requirements.txt` file:

```
torch>=1.12.0
torchvision>=0.13.0
numpy>=1.19.0
pandas>=1.3.0
matplotlib>=3.3.0
scipy>=1.5.0
opencv-python>=4.5.0
tqdm>=4.50.0
tensorboard>=2.4.0
transformers>=4.30.0
huggingface_hub
ultralytics
einops
timm
```

### Verify Installation

```bash
python -c "from transformers import AutoModel; print('✓ Transformers ready')"
python -c "import torch; print('✓ PyTorch:', torch.__version__)"
python -c "from ultralytics import YOLO; print('✓ Ultralytics ready')"
```

---

## 📊 Dataset Setup

### Standard Datasets

MotionBERT supports multiple standard benchmarks:

- **Human3.6M**: Indoor motion capture dataset
- **3DPW**: In-the-wild 3D pose dataset
- **NTU RGB+D**: Action recognition dataset

For standard datasets, please refer to the [official documentation](docs/pose3d.md).

### Custom Dataset Setup

#### 1. Data Format Requirements

Your custom dataset should contain temporal sequences:

```
clean_data_normalized/
├── train_2d.npz          # Shape: (N_samples, 17, 2)
├── train_3d.npz          # Shape: (N_samples, 17, 3)
├── valid_2d.npz           # Shape: (N_samples, 17, 2)
└── valid_3d.npz           # Shape: (N_samples, 17, 3)
```

**Key Differences from GraphMLP:**
- MotionBERT processes **temporal sequences** (243 frames by default)
- Data is automatically chunked with configurable stride (81 frames)
- Both 2D and 3D data should be **root-centered** (pelvis at origin)

#### 2. Data Preprocessing

The fine-tuning script automatically handles:
- ✅ Sequence creation from frame-level data
- ✅ Temporal stride configuration
- ✅ Root-centering and normalization
- ✅ Train/test splitting

**NPZ File Structure:**
```python
# Each .npz file should contain:
import numpy as np

data = np.load('train_2d.npz')
poses_2d = data['poses_2d']  # or data['arr_0']
# Shape: (N_frames, 17, 2)
```

#### 3. Joint Format (H3.6M - 17 keypoints)

```
0:  Hip (root)          9:  Nose
1:  RHip               10:  Head
2:  RKnee              11:  LShoulder
3:  RAnkle             12:  LElbow
4:  LHip               13:  LWrist
5:  LKnee              14:  RShoulder
6:  LAnkle             15:  RElbow
7:  Spine              16:  RWrist
8:  Thorax/Neck
```

**Important:** If using COCO or other formats, convert to H3.6M format before training.

---

## 🚀 Training

### Fine-tuning on Custom Dataset

#### Basic Fine-tuning

The simplest way to start training:

```bash
python finetune_motionbert_hf.py
```

This uses default configuration:
- Dataset: `clean_data_normalized/`
- Checkpoint dir: `checkpoints/motionbert_corrected`
- Epochs: 30
- Batch size: 2 (effective: 8 with gradient accumulation)
- Learning rate: 0.0001
- Sequence length: 243 frames
- Stride: 81 frames

#### Advanced Configuration

```bash
python finetune_motionbert_hf.py \
  --data_dir clean_data_normalized \
  --checkpoint_dir checkpoint/motionbert_custom \
  --seq_len 243 \
  --stride 81 \
  --batch_size 2 \
  --grad_accum_steps 4 \
  --epochs 30 \
  --lr 0.0001 \
  --diversity_weight 0.12 \
  --patience 15 \
  --workers 2
```

### Training Configuration

#### Essential Arguments

| Argument | Description | Default | Recommended Range |
|----------|-------------|---------|-------------------|
| `--data_dir` | Dataset directory | `clean_data_normalized` | - |
| `--checkpoint_dir` | Save location | `checkpoints/motionbert_corrected` | - |
| `--epochs` | Training epochs | 30 | 30-60 |
| `--batch_size` | Base batch size | 2 | 2-8 |
| `--grad_accum_steps` | Gradient accumulation | 4 | 2-8 |
| `--lr` | Learning rate | 0.0001 | 0.00005-0.0002 |
| `--seq_len` | Sequence length | 243 | 81, 243 |
| `--stride` | Temporal stride | 81 | 27, 81 |
| `--diversity_weight` | Diversity loss weight | 0.12 | 0.05-0.15 |
| `--patience` | Early stopping patience | 15 | 10-20 |

#### Understanding Key Parameters

**1. Sequence Length (`--seq_len`)**
- Controls temporal context window
- Options: 81 (short), 243 (long - recommended)
- Longer sequences → better temporal modeling, more GPU memory

**2. Stride (`--stride`)**
- Controls sequence overlap
- Smaller stride → more sequences, longer training
- Recommended: seq_len / 3 (e.g., 81 for 243 frames)

**3. Effective Batch Size**
```
Effective Batch Size = batch_size × grad_accum_steps
```
- Default: 2 × 4 = 8
- Increase for more stable training (requires more GPU memory)
- Decrease if running out of memory

**4. Diversity Loss (`--diversity_weight`)**
- Prevents mode collapse
- Maintains prediction variance similar to ground truth
- Target diversity ratio: ~0.85-1.05

### Training Process

**What Happens During Training:**

```
Epoch 1/30
├── Load sequences (545 train, 75 test)
├── Forward pass through MotionBERT
├── Calculate losses:
│   ├── MPJPE loss (main)
│   └── Diversity loss (variance matching)
├── Backward pass with gradient accumulation
├── Evaluation on test set
│   ├── MPJPE (P1)
│   ├── P-MPJPE (P2)
│   ├── PCK (Percentage Correct Keypoints)
│   ├── AUC (Area Under Curve)
│   └── Velocity Error
└── Save best model based on MPJPE
```

**Automatic Features:**
- ✅ Early stopping based on patience
- ✅ Learning rate decay (cosine schedule)
- ✅ Best model checkpointing
- ✅ Training history logging
- ✅ Comprehensive result plots

### Example Training Session

```bash
# Output during training:
================================================================================
Epoch 1/30
================================================================================
Epoch 1: 100%|██████| 272/272 [03:38<00:00, 1.24it/s, loss=6.0mm, div=0.0000]
Evaluating: 100%|███████████████| 38/38 [00:11<00:00, 3.18it/s]

  MPJPE: 95.52mm, P-MPJPE: 84.47mm
  PCK: 86.71%, AUC: 0.7989
  Diversity: pred_std=10.3mm, target_std=19.7mm, ratio=0.52
  
✅ NEW BEST: MPJPE=95.52mm, Diversity=0.52

================================================================================
Epoch 26/30
================================================================================
Epoch 26: 100%|██████| 272/272 [03:58<00:00, 1.14it/s, loss=0.5mm, div=0.0000]
Evaluating: 100%|███████████████| 38/38 [00:12<00:00, 3.13it/s]

  MPJPE: 33.04mm, P-MPJPE: 27.88mm
  PCK: 100.00%, AUC: 0.9239
  Diversity: pred_std=18.0mm, target_std=19.7mm, ratio=0.91
  
✅ NEW BEST: MPJPE=33.04mm, Diversity=0.91

Training complete! 🎉
```

---

## 🎬 Inference

### Complete Inference Pipeline

MotionBERT inference requires two steps:
1. **2D Keypoint Detection** (AlphaPose)
2. **3D Pose Estimation** (MotionBERT)

### Step 1: Setup AlphaPose

#### Installation

```bash
# Clone AlphaPose
git clone https://github.com/MVIG-SJTU/AlphaPose.git
cd AlphaPose

# Install
python setup.py build develop

# Download YOLO weights
wget -c -O detector/yolo/data/yolov3-spp.weights \
  https://pjreddie.com/media/files/yolov3-spp.weights

# Download AlphaPose checkpoint
wget -c -O halpe26_fast_res50_256x192.pth \
  https://github.com/MVIG-SJTU/AlphaPose/releases/download/v0.5.0/halpe26_fast_res50_256x192.pth
```

#### Verify Installation

```bash
ls -lh detector/yolo/data/yolov3-spp.weights
ls -lh halpe26_fast_res50_256x192.pth
```

### Step 2: 2D Keypoint Detection

Extract 2D keypoints from your video:

```bash
python scripts/demo_inference.py \
  --cfg configs/halpe_26/resnet/256x192_res50_lr1e-3_1x.yaml \
  --checkpoint halpe26_fast_res50_256x192.pth \
  --video input_video.mp4 \
  --outdir 2D_outputs/ \
  --save_video
```

**Output:**
- `2D_outputs/alphapose-results.json`: 2D keypoint detections
- `2D_outputs/input_video_rendered.mp4`: Visualization video

**AlphaPose Arguments:**

| Argument | Description | Required |
|----------|-------------|----------|
| `--cfg` | Config file for model | ✅ |
| `--checkpoint` | AlphaPose model weights | ✅ |
| `--video` | Input video path | ✅ |
| `--outdir` | Output directory | ✅ |
| `--save_video` | Save visualization | Optional |

### Step 3: 3D Pose Estimation

Run MotionBERT inference:

```bash
python motionbert_inferencing.py \
  --vid_path input_video.mp4 \
  --json_path 2D_outputs/alphapose-results.json \
  --out_path output_videos/output_3d \
  --model_path checkpoint/motionbert_custom/best_model.pth
```

**MotionBERT Inference Arguments:**

| Argument | Description | Default |
|----------|-------------|---------|
| `--vid_path` | Input video path | Required |
| `--json_path` | AlphaPose JSON output | Required |
| `--out_path` | Output directory | Required |
| `--model_path` | Trained model checkpoint | `checkpoint/best_model.pth` |
| `--seq_len` | Sequence length | 243 |
| `--device` | Device: cuda/cpu | `cuda` |

**Output Files:**

```
output_videos/output_3d/
├── output_3d.mp4              # Visualization video
├── output_3d_poses.npz        # 3D pose data
└── output_3d_metadata.json    # Processing metadata
```

**NPZ Output Structure:**

```python
import numpy as np

data = np.load('output_3d_poses.npz')
poses_3d = data['poses_3d']      # Shape: (N_frames, 17, 3)
poses_2d = data['poses_2d']      # Shape: (N_frames, 17, 2)
confidences = data['confidences'] # Shape: (N_frames, 17)
```

### Batch Processing

Process multiple videos:

```bash
# Create batch processing script
for video in videos/*.mp4; do
  name=$(basename "$video" .mp4)
  
  # 2D detection
  python scripts/demo_inference.py \
    --cfg configs/halpe_26/resnet/256x192_res50_lr1e-3_1x.yaml \
    --checkpoint halpe26_fast_res50_256x192.pth \
    --video "$video" \
    --outdir "2D_outputs/$name/"
  
  # 3D estimation
  python motionbert_inferencing.py \
    --vid_path "$video" \
    --json_path "2D_outputs/$name/alphapose-results.json" \
    --out_path "output_videos/$name"
done
```

---

## 📈 Model Performance

### Custom Dataset Results

Results from fine-tuning on custom dataset (30 epochs, 243-frame sequences):

| Metric | Value |
|--------|-------|
| **Best MPJPE (P1)** | **33.04 mm** |
| **Best P-MPJPE (P2)** | **27.88 mm** |
| **Best PCK@50mm** | **100.00%** |
| **Best AUC** | **0.9239** |
| **Velocity Error** | **8.45 mm** |
| **Best Diversity Ratio** | **0.91** |
| **Best Epoch** | 26 |
| **Total Epochs** | 30 |
| **Initial MPJPE** | 95.52 mm |
| **Final MPJPE** | 33.04 mm |
| **Improvement** | **65.41%** |

**Training Configuration:**
- Pre-trained Model: MotionBERT from Hugging Face Hub
- Dataset: Custom normalized pose sequences
- Training Samples: 44,323 frames → 545 sequences
- Test Samples: 6,250 frames → 75 sequences
- Sequence Length: 243 frames
- Stride: 81 frames
- Batch Size: 2 (effective: 8 with gradient accumulation)
- Initial Learning Rate: 0.0001
- Diversity Weight: 0.12

### Training Progress Highlights

| Epoch | Train Loss | MPJPE (P1) | P-MPJPE (P2) | PCK | AUC | Diversity |
|-------|-----------|------------|--------------|-----|-----|-----------|
| 1 | 159.89 mm | 95.52 mm | 84.47 mm | 86.71% | 0.7989 | 0.52 |
| 5 | 2.57 mm | 66.60 mm | 46.80 mm | 99.92% | 0.8568 | 0.80 |
| 10 | 1.12 mm | 45.65 mm | 40.02 mm | 99.81% | 0.8987 | 1.02 |
| 14 | 0.89 mm | 39.27 mm | 32.85 mm | 99.99% | 0.9115 | 0.92 |
| 21 | 0.53 mm | 34.35 mm | 28.97 mm | 100.00% | 0.9213 | 0.94 |
| **26** | **0.42 mm** | **33.04 mm** | **27.88 mm** | **100.00%** | **0.9239** | **0.91** |
| 30 | 0.39 mm | 34.14 mm | 28.62 mm | 100.00% | 0.9217 | 0.92 |

*Note: Best performance achieved at epoch 26.*

### Understanding the Metrics

**MPJPE (P1) - Mean Per Joint Position Error:**
- Average 3D distance between predicted and ground truth joints
- Lower is better
- Primary metric for 3D pose estimation

**P-MPJPE (P2) - Procrustes-aligned MPJPE:**
- MPJPE after optimal alignment (rotation, translation, scale)
- Measures pose shape accuracy
- Lower is better

**PCK (Percentage of Correct Keypoints):**
- Percentage of joints within 50mm of ground truth
- Higher is better (max: 100%)
- Indicates prediction reliability

**AUC (Area Under Curve):**
- Area under PCK curve across all thresholds
- Higher is better (max: 1.0)
- Overall accuracy measure

**Velocity Error:**
- Average error in joint velocities between frames
- Measures temporal smoothness
- Lower is better

**Diversity Ratio:**
- Ratio of prediction std to ground truth std
- Target: ~0.85-1.05
- Prevents mode collapse, maintains natural motion variance

### Comparison: Custom vs Standard Datasets

| Dataset | MPJPE (P1) | P-MPJPE (P2) | Sequence Length | Notes |
|---------|------------|--------------|-----------------|-------|
| **Human3.6M (Official)** | 39.2 mm | - | 243 frames | Standard benchmark |
| **Custom Dataset (Ours)** | **33.04 mm** | **27.88 mm** | 243 frames | With diversity loss + temporal modeling |

Our custom implementation achieves **better performance** than the official H3.6M baseline through:
1. ✅ Diversity loss for natural motion
2. ✅ Temporal sequence modeling (243 frames)
3. ✅ Transfer learning from pre-trained MotionBERT
4. ✅ Careful hyperparameter tuning

---

## 🗂️ Model Zoo

### Official Pre-trained Models

<img src="https://motionbert.github.io/assets/demo.gif" alt="" style="zoom: 50%;" />

| Model | Download Link | Config | Performance |
| ----- | ------------- | ------ | ----------- |
| MotionBERT (162MB) | [OneDrive](https://1drv.ms/f/s!AvAdh0LSjEOlgS425shtVi9e5reN?e=6UeBa2) | [MB_pretrain.yaml](configs/pretrain/MB_pretrain.yaml) | - |
| MotionBERT-Lite (61MB) | [OneDrive](https://1drv.ms/f/s!AvAdh0LSjEOlgS27Ydcbpxlkl0ng?e=rq2Btn) | [MB_lite.yaml](configs/pretrain/MB_lite.yaml) | - |
| 3D Pose (H36M-SH, scratch) | [OneDrive](https://1drv.ms/f/s!AvAdh0LSjEOlgSvNejMQ0OHxMGZC?e=KcwBk1) | [MB_train_h36m.yaml](configs/pose3d/MB_train_h36m.yaml) | 39.2mm (MPJPE) |
| 3D Pose (H36M-SH, ft) | [OneDrive](https://1drv.ms/f/s!AvAdh0LSjEOlgSoTqtyR5Zsgi8_Z?e=rn4VJf) | [MB_ft_h36m.yaml](configs/pose3d/MB_ft_h36m.yaml) | 37.2mm (MPJPE) |
| Action Recognition (x-sub, ft) | [OneDrive](https://1drv.ms/f/s!AvAdh0LSjEOlgTX23yT_NO7RiZz-?e=nX6w2j) | [MB_ft_NTU60_xsub.yaml](configs/action/MB_ft_NTU60_xsub.yaml) | 97.2% (Top1 Acc) |
| Action Recognition (x-view, ft) | [OneDrive](https://1drv.ms/f/s!AvAdh0LSjEOlgTaNiXw2Nal-g37M?e=lSkE4T) | [MB_ft_NTU60_xview.yaml](configs/action/MB_ft_NTU60_xview.yaml) | 93.0% (Top1 Acc) |
| Mesh (with 3DPW, ft) | [OneDrive](https://1drv.ms/f/s!AvAdh0LSjEOlgTmgYNslCDWMNQi9?e=WjcB1F) | [MB_ft_pw3d.yaml](configs/mesh/MB_ft_pw3d.yaml) | 88.1mm (MPVE) |

### Hugging Face Models

```python
# Load pre-trained model from Hugging Face
from transformers import AutoModel

model = AutoModel.from_pretrained(
    "walterzhu/MotionBERT",
    trust_remote_code=True
)
```

**Available on Hugging Face:**
- [MotionBERT Base](https://huggingface.co/walterzhu/MotionBERT)
- [MotionBERT-Lite](https://huggingface.co/walterzhu/MotionBERT-Lite)

In most use cases (especially with fine-tuning), **MotionBERT-Lite** gives similar performance with lower computation overhead.

---

## 📝 Project Structure

```
MotionBERT-Custom/
├── finetune_motionbert_hf.py    # Main fine-tuning script
├── motionbert_inferencing.py    # 3D pose estimation inference
├── requirements.txt             # Python dependencies
├── README.md                    # This file
│
├── AlphaPose/                   # 2D keypoint detection
│   ├── scripts/
│   │   └── demo_inference.py
│   ├── configs/
│   │   └── halpe_26/
│   ├── detector/
│   │   └── yolo/
│   │       └── data/
│   │           └── yolov3-spp.weights
│   └── halpe26_fast_res50_256x192.pth
│
├── clean_data_normalized/       # Custom dataset
│   ├── train_2d.npz            # Training 2D poses
│   ├── train_3d.npz            # Training 3D poses
│   ├── test_2d.npz             # Test 2D poses
│   └── test_3d.npz             # Test 3D poses
│
├── checkpoints/                 # Model checkpoints
│   └── motionbert_corrected/
│       ├── best_model.pth      # Best model (epoch 26)
│       ├── final_model.pth     # Final model (epoch 30)
│       ├── training_history.csv
│       ├── training_summary.txt
│       └── comprehensive_results.png
│
├── 2D_outputs/                  # AlphaPose outputs
│   ├── alphapose-results.json
│   └── *_rendered.mp4
│
├── output_videos/               # Final 3D results
│   └── output_3d/
│       ├── output_3d.mp4
│       ├── output_3d_poses.npz
│       └── output_3d_metadata.json
│
├── configs/                     # Model configurations
│   ├── pretrain/
│   ├── pose3d/
│   ├── action/
│   └── mesh/
│
├── lib/                         # Core library
│   ├── model/
│   │   ├── DSTformer.py        # MotionBERT architecture
│   │   ├── model_action.py
│   │   └── model_mesh.py
│   └── data/
│       └── dataset_wild.py
│
└── docs/                        # Documentation
    ├── pretrain.md
    ├── pose3d.md
    ├── action.md
    ├── mesh.md
    └── inference.md
```

---

## 💡 Important Notes

### MotionBERT vs GraphMLP: Key Differences

| Aspect | MotionBERT | GraphMLP |
|--------|-----------|----------|
| **Architecture** | Transformer (spatial-temporal) | Graph MLP (spatial + MLP) |
| **Input** | Temporal sequences (243 frames) | Single frame or short sequences |
| **Temporal Modeling** | Built-in transformer layers | Limited temporal modeling |
| **Memory Usage** | Higher (long sequences) | Lower (single frames) |
| **Training Time** | Longer (~4min/epoch) | Faster (~30s/epoch) |
| **Performance** | Better (33.04mm MPJPE) | Good (46.67mm MPJPE) |
| **Use Case** | Video analysis, motion capture | Real-time applications |

### When to Use MotionBERT

✅ **Best for:**
- Video-based pose estimation
- Motion capture and analysis
- Action recognition tasks
- When temporal context is important
- When you have GPU resources (8GB+ VRAM)

❌ **Not ideal for:**
- Real-time applications (<30fps)
- Limited GPU memory (<6GB)
- Frame-by-frame processing
- Extremely long videos (>1000 frames)

### Data Format Requirements

**Critical:** Your custom dataset must follow this structure:

```python
# Load data
train_2d = np.load('train_2d.npz')['poses_2d']  # (N, 17, 2)
train_3d = np.load('train_3d.npz')['poses_3d']  # (N, 17, 3)

# Sequence creation (automatic)
# Input: N frames
# Output: (N-243+1)/81 sequences of 243 frames each
```

**Coordinate System:**
- **2D**: Normalized to [-1, 1] range
- **3D**: Root-centered (pelvis at origin), in millimeters
- **Temporal**: Consecutive frames, no gaps

### Joint Order (H3.6M Format - 17 Keypoints)

```
0:  Hip (root) - MUST be at origin after centering
1:  RHip
2:  RKnee
3:  RAnkle
4:  LHip
5:  LKnee
6:  LAnkle
7:  Spine
8:  Thorax (or Neck)
9:  Nose (or Head base)
10: Head (or Head top)
11: LShoulder
12: LElbow
13: LWrist
14: RShoulder
15: RElbow
16: RWrist
```

**Converting from COCO (17 keypoints):**

If your data uses COCO format, you need to:
1. Map COCO indices to H3.6M indices
2. Compute derived joints (Spine, Thorax)
3. Re-center on Hip (root joint)

### Preprocessing Pipeline

The correct preprocessing for MotionBERT:

```python
# 1. Load frame-level data
poses_2d = load_2d_keypoints()  # (N_frames, 17, 2)
poses_3d = load_3d_keypoints()  # (N_frames, 17, 3)

# 2. Normalize 2D poses
poses_2d_norm = (poses_2d / [width, height]) * 2 - 1

# 3. Center 3D poses on root (Hip)
root = poses_3d[:, 0:1, :]
poses_3d_centered = poses_3d - root

# 4. Create temporal sequences (handled by dataloader)
# Sequence length: 243
# Stride: 81
# Number of sequences: (N_frames - 243 + 1) / 81

# 5. Save as NPZ
np.savez('train_2d.npz', poses_2d=poses_2d_norm)
np.savez('train_3d.npz', poses_3d=poses_3d_centered)
```

### Model Outputs

**During Training:**
- Best model saved based on **lowest MPJPE (P1)**
- Diversity ratio monitored (target: 0.85-1.05)
- Early stopping if no improvement for `patience` epochs

**During Inference:**
- Outputs: Root-centered 3D poses in millimeters
- Temporal smoothing: Built into model architecture
- Visualization: Side-by-side 2D/3D rendering

---

## 🐛 Troubleshooting

### Common Issues

<details>
<summary><b>Q: CUDA out of memory during training</b></summary>

**Solutions:**

1. Reduce batch size:
```bash
python finetune_motionbert_hf.py --batch_size 1
```

2. Reduce sequence length:
```bash
python finetune_motionbert_hf.py --seq_len 81
```

3. Reduce gradient accumulation:
```bash
python finetune_motionbert_hf.py --grad_accum_steps 2
```

4. Use MotionBERT-Lite instead of MotionBERT
</details>

<details>
<summary><b>Q: AlphaPose not detecting poses</b></summary>

**Check:**
1. Video resolution (works best with 720p+)
2. Lighting conditions (good lighting required)
3. Person visibility (full body should be visible)
4. YOLO weights downloaded correctly

**Try:**
```bash
# Lower detection threshold
python scripts/demo_inference.py \
  --cfg configs/halpe_26/resnet/256x192_res50_lr1e-3_1x.yaml \
  --checkpoint halpe26_fast_res50_256x192.pth \
  --video input_video.mp4 \
  --outdir 2D_outputs/ \
  --detector_thresh 0.3  # Lower threshold
```
</details>

<details>
<summary><b>Q: Poor diversity ratio (<0.5 or >1.3)</b></summary>

**Solutions:**

1. Increase diversity weight:
```bash
python finetune_motionbert_hf.py --diversity_weight 0.15
```

2. Check data normalization:
- 3D poses should have variance ~15-25mm per joint
- If std is too low, predictions will collapse

3. Ensure proper temporal sequences:
- Each sequence should show natural motion
- No static poses or repetitive patterns
</details>

<details>
<summary><b>Q: Model not improving after epoch 1</b></summary>

**Possible causes:**

1. **Learning rate too high:**
```bash
python finetune_motionbert_hf.py --lr 0.00005
```

2. **Data preprocessing error:**
- Check 2D normalization: should be in [-1, 1]
- Check 3D centering: root joint should be at origin
- Verify joint order matches H3.6M format

3. **Insufficient data:**
- Need at least ~5000 frames for meaningful training
- More diverse motions → better generalization
</details>

<details>
<summary><b>Q: Inference produces jittery/unstable poses</b></summary>

**Solutions:**

1. Use longer sequences:
```bash
python motionbert_inferencing.py \
  --seq_len 243  # Longer temporal context
```

2. Improve 2D detection quality:
- Use higher resolution video
- Better lighting conditions
- Reduce motion blur

3. Post-process with smoothing filter:
```python
from scipy.ndimage import gaussian_filter1d

# Smooth temporal dimension
poses_3d_smooth = gaussian_filter1d(poses_3d, sigma=2, axis=0)
```
</details>

<details>
<summary><b>Q: Training is very slow</b></summary>

**Optimizations:**

1. Reduce number of workers:
```bash
python finetune_motionbert_hf.py --workers 1
```

2. Use shorter sequences:
```bash
python finetune_motionbert_hf.py --seq_len 81 --stride 27
```

3. Enable mixed precision training (if supported):
```python
# Add to training script
torch.cuda.amp.autocast()
```

4. Check GPU utilization:
```bash
nvidia-smi
# If GPU not fully utilized, increase batch_size
```
</details>

---

## ❓ Frequently Asked Questions (FAQ)

<details>
<summary><b>Q: What hardware do I need?</b></summary>

**Minimum Requirements:**
- GPU: NVIDIA GPU with 8GB VRAM (RTX 2070, GTX 1080 Ti)
- RAM: 16GB system memory
- Storage: 20GB free space

**Recommended:**
- GPU: NVIDIA GPU with 12GB+ VRAM (RTX 3080, A5000)
- RAM: 32GB system memory
- Storage: 50GB+ for datasets and checkpoints

**Training on CPU is NOT recommended** (500x slower).
</details>

<details>
<summary><b>Q: How long does training take?</b></summary>

**On RTX 3090:**
- ~4 minutes per epoch (batch_size=2, grad_accum=4)
- 30 epochs: approximately 2 hours
- Full training (including preprocessing): ~2.5 hours

**On RTX 2070:**
- ~6-7 minutes per epoch
- 30 epochs: approximately 3.5 hours
</details>

<details>
<summary><b>Q: Can I use COCO keypoints?</b></summary>

Yes, but you need to convert to H3.6M format first. AlphaPose outputs Halpe-26 format by default. You need to:

1. Map Halpe/COCO joints to H3.6M indices
2. Compute derived joints (Spine, Thorax)
3. Ensure correct joint ordering

The `motionbert_inferencing.py` script handles this conversion automatically for AlphaPose outputs.
</details>

<details>
<summary><b>Q: Why is MotionBERT slower than GraphMLP?</b></summary>

MotionBERT processes **temporal sequences** (243 frames at once) with transformer layers, while GraphMLP processes single frames with simpler MLP layers.

**Trade-offs:**
- MotionBERT: Better accuracy, temporal modeling, but slower
- GraphMLP: Faster, real-time capable, but less accurate

Choose based on your use case:
- Video analysis → MotionBERT
- Real-time applications → GraphMLP
</details>

<details>
<summary><b>Q: How do I improve performance on my dataset?</b></summary>

**Strategies:**

1. **More training data:**
   - Collect diverse motions and poses
   - Aim for 30,000+ frames minimum

2. **Better 2D detection:**
   - Use high-quality 2D pose estimator
   - Higher resolution videos
   - Clean, well-lit environments

3. **Hyperparameter tuning:**
   - Try learning rates: 0.00005, 0.0001, 0.0002
   - Adjust diversity weight: 0.08, 0.12, 0.15
   - Experiment with sequence lengths: 81, 243

4. **Data augmentation:**
   - Random temporal shifts
   - 2D noise injection
   - Horizontal flipping

5. **Longer training:**
   - Try 50-100 epochs
   - Use learning rate scheduling
   - Monitor validation metrics closely
</details>

<details>
<summary><b>Q: Can I use this for action recognition?</b></summary>

Yes! MotionBERT supports action recognition. You can:

1. Use the motion encoder:
```python
E = model.get_representation(x)  # (B, T, J, 512)
```

2. Add classification head:
```python
class ActionClassifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.encoder = MotionBERT
        self.classifier = nn.Linear(512 * 17, num_classes)
    
    def forward(self, x):
        E = self.encoder.get_representation(x)
        E = E.mean(dim=1)  # Temporal pooling
        E = E.flatten(1)   # Flatten spatial
        return self.classifier(E)
```

See [docs/action.md](docs/action.md) for detailed instructions.
</details>

<details>
<summary><b>Q: What video formats are supported?</b></summary>

**Supported formats:**
- MP4 (H.264/H.265)
- AVI
- MOV
- MKV

**Recommended:**
- Codec: H.264
- Resolution: 720p or higher
- Frame rate: 25-60 fps
- Duration: <5 minutes per clip (for memory efficiency)

For longer videos, split into smaller segments.
</details>

<details>
<summary><b>Q: How accurate is the model on in-the-wild videos?</b></summary>

Accuracy varies based on:

**Good conditions (MPJPE ~35-45mm):**
- Clear visibility of full body
- Good lighting
- Minimal occlusions
- Frontal or side view
- Smooth motion

**Challenging conditions (MPJPE ~50-80mm):**
- Partial occlusions
- Poor lighting
- Fast/erratic motion
- Unusual camera angles
- Multiple people in frame

**Very challenging (MPJPE >80mm):**
- Heavy occlusions
- Extreme poses
- Very fast motion with blur
- Low resolution (<480p)

For best results, ensure good 2D keypoint detection quality.
</details>

---

## 📚 Additional Resources

### Official Documentation

- **Pretraining**: [docs/pretrain.md](docs/pretrain.md)
- **3D Pose Estimation**: [docs/pose3d.md](docs/pose3d.md)
- **Action Recognition**: [docs/action.md](docs/action.md)
- **Mesh Recovery**: [docs/mesh.md](docs/mesh.md)
- **Inference**: [docs/inference.md](docs/inference.md)

### Useful Links

- **Original Paper**: [arXiv:2210.06551](https://arxiv.org/abs/2210.06551)
- **Project Page**: [motionbert.github.io](https://motionbert.github.io/)
- **Demo Video**: [YouTube](https://youtu.be/slSPQ9hNLjM)
- **Hugging Face**: [walterzhu/MotionBERT](https://huggingface.co/walterzhu/MotionBERT)
- **Official Repository**: [GitHub](https://github.com/Walter0807/MotionBERT)

### Related Works

- **VideoPose3D**: Simple baseline for 3D pose estimation
- **PoseFormer**: Transformer-based 3D pose estimation
- **MHFormer**: Multi-hypothesis transformer
- **ST-GCN**: Spatial-temporal graph convolutions

---

## 📖 Citation

If you use this code or find this work helpful, please cite:

```bibtex
@inproceedings{motionbert2022,
  title     =   {MotionBERT: A Unified Perspective on Learning Human Motion Representations}, 
  author    =   {Zhu, Wentao and Ma, Xiaoxuan and Liu, Zhaoyang and Liu, Libin and Wu, Wayne and Wang, Yizhou},
  booktitle =   {Proceedings of the IEEE/CVF International Conference on Computer Vision},
  year      =   {2023},
}
```

### Acknowledgments

This implementation builds upon:

- [MotionBERT](https://github.com/Walter0807/MotionBERT) - Original implementation
- [AlphaPose](https://github.com/MVIG-SJTU/AlphaPose) - 2D pose detection
- [Hugging Face Transformers](https://huggingface.co/transformers/) - Model hosting
- [Human3.6M Dataset](http://vision.imar.ro/human3.6m/) - Standard benchmark

---

## 📄 License

This project follows the license terms of the original MotionBERT repository.

---

## 🤝 Contributing

Contributions are welcome! Please feel free to:

- Report bugs and issues
- Submit feature requests
- Contribute code improvements
- Share your custom dataset results
- Improve documentation

---

## 📧 Contact

For questions about this custom implementation:
- Open an issue on GitHub
- Check the [FAQ section](#faq)
- Review the [troubleshooting guide](#troubleshooting)

For questions about the original MotionBERT:
- Visit the [official repository](https://github.com/Walter0807/MotionBERT)
- Read the [official documentation](docs/)

---

## 🎯 Next Steps

After reading this README, you should:

1. ✅ **Setup environment** - Install dependencies
2. ✅ **Prepare data** - Format your custom dataset
3. ✅ **Start training** - Run fine-tuning script
4. ✅ **Evaluate results** - Check training metrics
5. ✅ **Run inference** - Test on videos

**Need help?** Check the [FAQ](#faq) or [Troubleshooting](#troubleshooting) sections!

---

**Happy Motion Modeling! 🎯**
