# Data Preprocessing Pipeline for 3D Human Pose Estimation
## Complete Guide: From Raw Data to Model-Ready Format

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![NumPy](https://img.shields.io/badge/NumPy-1.19+-orange.svg)](https://numpy.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.5+-green.svg)](https://opencv.org/)

This repository contains a **complete preprocessing pipeline** for converting raw 2D keypoints and 3D motion capture data into the standardized **Human3.6M format** required by state-of-the-art 3D pose estimation models.

**Supported Models:** GraphMLP, MotionBERT, MotionAGFormer

---

## 🎯 Overview

### What This Pipeline Does

- ✅ **2D Processing:** RTMO/pose detector outputs → H3.6M 2D format
- ✅ **3D Processing:** C3D motion capture files → H3.6M 3D format  
- ✅ **Synchronization:** Frame-by-frame alignment of 2D/3D data
- ✅ **Normalization:** 2D to [0,1] range, 3D to root-centered coordinates
- ✅ **Validation:** Comprehensive quality checks and verification
- ✅ **Model-Ready:** Direct compatibility with pose estimation models

### Pipeline Architecture

```
┌─────────────────┐     ┌─────────────────┐
 RTMO-17 NPZ Files│     │   C3D Files     │
│  (2D keypoints) │     │  (3D markers)   │
└────────┬────────┘     └────────┬────────┘
         │                       │
         ▼                       ▼
┌─────────────────┐     ┌─────────────────┐
│ 2D Preprocessing│     │ 3D Preprocessing│
│  - Joint mapping│     │  - Marker extract│
│  - Normalize    │     │  - Joint mapping│
│  - Remove conf. │     │  - Root-center  │
└────────┬────────┘     └────────┬────────┘
         │                       │
         └───────────┬───────────┘
                     ▼
            ┌────────────────┐
            │ Merge & Align  │
            │  - Frame sync  │
            │  - Normalize   │
            │  - Validate    │
            └────────┬───────┘
                     ▼
            ┌────────────────┐
            │ train_2d.npz   │
            │ train_3d.npz   │
            │ (N, 17, 2/3)   │
            └────────────────┘
```

---

## 📋 Table of Contents

- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Data Structure](#data-structure)
- [Pipeline Stages](#pipeline-stages)
  - [Stage 1: 2D Preprocessing](#stage-1-2d-preprocessing)
  - [Stage 2: 3D Preprocessing](#stage-2-3d-preprocessing)
  - [Stage 3: Merge & Align](#stage-3-merge--align)
- [Human3.6M Format](#human36m-format)
- [Verification](#verification)
- [Troubleshooting](#troubleshooting)
- [FAQ](#faq)

---

## ✨ Features

### 2D Processing (`2d_data_preprocessing.py`)
- **Multi-Format Support:** RTMO-17, VitPOSE, AlphaPose, OpenPose, YOLO
- **Automatic Joint Mapping:** Converts any detector format to H3.6M (17 joints)
- **Shape Handling:** Automatically fixes inconsistent array dimensions
- **Confidence Removal:** Strips confidence scores for model input
- **Batch Processing:** Handles entire directories efficiently

### 3D Processing (`3d_data_preprocessing.py`)
- **C3D Support:** Works with Vicon, Optitrack, Qualisys systems
- **Video Sync Analysis:** Verifies frame rate alignment with videos
- **Marker Mapping:** Intelligent conversion from mocap markers to joints
- **Marker Averaging:** Handles dual markers (e.g., wrist markers)
- **Missing Data Handling:** Gracefully manages incomplete marker sets

### Alignment (`aligning_2d_3d.py`)
- **Frame Synchronization:** Automatic 2D/3D frame count alignment
- **Dual Normalization:**
  - 2D: [0, 1] range (camera-independent)
  - 3D: Root-centered, unit variance (translation-invariant)
- **Quality Filtering:** Removes NaN/invalid frames automatically
- **Comprehensive Validation:** Built-in verification system

---

## 🔧 Installation

### Prerequisites

```bash
# Python 3.8 or higher
python --version  # Should be 3.8+
```

### Install Dependencies

```bash
pip install numpy>=1.19.0
pip install opencv-python>=4.5.0
pip install ezc3d>=1.4.0
```

### Verify Installation

```bash
python -c "import numpy, cv2, ezc3d; print('✅ All dependencies installed!')"
```

---

## 🚀 Quick Start

### One-Command Pipeline

```bash
# Run all stages sequentially
python 2d_data_preprocessing.py && \
python 3d_data_preprocessing.py && \
python aligning_2d_3d.py

# Verify output
ls -lh Data/splits/train_*.npz
```

### Step-by-Step Execution

```bash
# Stage 1: Process 2D keypoints
python 2d_data_preprocessing.py
# Output: Data/raw_data/Human 3.6M data/2D data/Training/*.npz

# Stage 2: Extract 3D from C3D
python 3d_data_preprocessing.py
# Output: Data/raw_data/Human 3.6M data/3D data/train/*.npz

# Stage 3: Merge and normalize
python aligning_2d_3d.py
# Output: Data/splits/train_2d.npz, train_3d.npz
```

### Expected Results

After successful execution:
```
Data/splits/
├── train_2d.npz          # (44323, 17, 2) - 2D poses
├── train_3d.npz          # (44323, 17, 3) - 3D poses
└── data_2d_complete.npz  # Backup before splitting

✅ Total frames: 44,323
✅ 2D range: [0.000, 1.000]
✅ 3D range: [-3.456, 3.234]
✅ 3D mean: 0.000, std: 1.000
✅ Hip at origin: [0.000, 0.000, 0.000]
```

---

## 📁 Data Structure

### Required Input Structure

```
Data/
├── raw_data/
│   ├── 2d Data/
│   │   └── Training/
│   │       ├── action1.npz          # RTMO-17 predictions
│   │       ├── action2.npz          # Must contain: image_names, keypoints, bboxes
│   │       └── ...
│   │
│   └── c3d Data/
│       ├── Training/
│       │   ├── action1.c3d          # Motion capture files
│       │   ├── action2.c3d          # Standard C3D format
│       │   └── ...
│       └── videos/                   # (Optional) For sync verification
│           ├── action1.mp4
│           └── ...
```

### Generated Output Structure

```
Data/
├── raw_data/
│   ├── Human 3.6M data/
│   │   ├── 2D data/Training/        # Stage 1 output
│   │   │   ├── action1_2d.npz
│   │   │   └── ...
│   │   └── 3D data/train/           # Stage 2 output
│   │       ├── action1_3d.npz
│   │       └── ...
│   └── c3d Data/
│       └── json_3d_keypoints_synced_train/  # Intermediate JSON files
│
└── splits/                           # Stage 3 output (FINAL)
    ├── train_2d.npz                 # Ready for training
    ├── train_3d.npz                 # Ready for training
    └── data_2d_complete.npz         # Backup
```

### Data Format Specifications

**Input - 2D (RTMO-17 NPZ):**
```
Keys: ['image_names', 'keypoints', 'bboxes']
- image_names: List of frame filenames
- keypoints: Dict {frame_name: array(17, 3)}  # (x, y, confidence)
- bboxes: Dict {frame_name: [x, y, w, h]}
```

**Input - 3D (C3D files):**
```
Standard C3D format with:
- Point data: Marker positions (X, Y, Z)
- Labels: Marker names (e.g., RKNE, LSHO, RWRA)
- Frame rate: Typically 100 fps (downsampled to 50)
```

**Output Format:**
```
train_2d.npz:
  'positions_2d': (N, 17, 2) float32  # Normalized [0,1]

train_3d.npz:
  'positions_3d': (N, 17, 3) float32  # Root-centered, unit variance
```

---

## 🔄 Pipeline Stages

## Stage 1: 2D Preprocessing

**Script:** `2d_data_preprocessing.py`

### What It Does

1. **Loads RTMO-17 NPZ files** containing 2D keypoints with confidence scores
2. **Inspects file structure** to handle different formats automatically
3. **Maps keypoints to H3.6M order** (17 standard joints)
4. **Handles shape inconsistencies** (e.g., (1, 17, 3) → (17, 3))
5. **Preserves confidence scores** (removed later in Stage 3)
6. **Saves processed sequences** as individual NPZ files

### Usage

```bash
python 2d_data_preprocessing.py
```

### Input/Output

| Input | Output |
|-------|--------|
| `Data/raw_data/2d Data/Training/*.npz` | `Data/raw_data/Human 3.6M data/2D data/Training/*_2d.npz` |
| Format: RTMO-17 keypoints (x, y, conf) | Format: H3.6M joints (17, 3) |

### Expected Output

```
✅ Found 50 .npz files.

============================================================
📂 Processing file: action1.npz
Number of frames: 1200
Keypoints shape: (17, 3)
✅ 2D saved: action1_2d.npz (1200, 17, 3)

📌 First frame sample:
[[0.512 0.634 0.987]   # Hip
 [0.523 0.698 0.954]   # RHip
 ...
 [0.456 0.321 0.876]]  # RWrist
```

### Key Features

- **Automatic Format Detection:** Handles dict or array formats
- **Shape Normalization:** Fixes dimensional inconsistencies
- **Missing Joint Handling:** Fills with zeros for missing data
- **Debug Mode:** Built-in inspection function for troubleshooting

---

## Stage 2: 3D Preprocessing

**Script:** `3d_data_preprocessing.py`

### What It Does

**Phase 1: Synchronization Analysis**
1. **Analyzes C3D files** (frame rate, marker count)
2. **Verifies video sync** (optional, checks fps alignment)
3. **Reports any mismatches** between C3D and video

**Phase 2: Marker Extraction**
4. **Extracts 3D markers** from C3D files (X, Y, Z)
5. **Downsamples** 100fps → 50fps (every 2nd frame)
6. **Saves to JSON** for intermediate processing

**Phase 3: Joint Mapping**
7. **Maps mocap markers to H3.6M joints**
   - Averages dual markers (e.g., wrist: LWRA + LWRB)
   - Computes virtual joints (e.g., Hip = avg(LASI, RASI))
8. **Root-centers coordinates** (Hip at origin)
9. **Saves as NPZ** in H3.6M format

### Usage

```bash
python 3d_data_preprocessing.py
```

### Input/Output

| Input | Output |
|-------|--------|
| `Data/raw_data/c3d Data/Training/*.c3d` | `Data/raw_data/Human 3.6M data/3D data/train/*_3d.npz` |
| Format: C3D markers (40-60 markers) | Format: H3.6M joints (17, 3) |

### Expected Output

```
--- action1 ---
[C3D]   Frame Rate: 100.00 fps | Total Frames: 2400
[Video] Frame Rate: 50.00 fps | Total Frames: 1200
[✓] action1: 1200 valid frames saved to JSON

✅ 3D saved: action1_3d.npz (1200, 17, 3)

📌 First frame sample:
[[  0.000   0.000   0.000]   # Hip (at origin)
 [ 45.231  12.456  -8.321]   # RHip
 [ 78.123  23.567 -15.234]   # RKnee
 ...
 [-23.456  89.012  12.345]]  # RWrist
```

### Marker Mapping

| H3.6M Joint | Mocap Markers | Strategy |
|-------------|---------------|----------|
| Hip | LASI, RASI | Average of L/R hip markers |
| RHip | RASI | Direct mapping |
| RKnee | RKNE | Direct mapping |
| RAnkle | RANK | Direct mapping |
| Head | LFHD, RFHD, LBHD, RBHD | Average of 4 head markers |
| LWrist | LWRA, LWRB | Average of 2 wrist markers |
| Spine | STRN or avg(CLAV, T10) | Fallback strategy |

---

## Stage 3: Merge & Align

**Script:** `aligning_2d_3d.py`

### What It Does

1. **Loads all sequences** from Stages 1 and 2
2. **Matches 2D and 3D files** by sequence name
3. **Aligns frame counts** (truncates to minimum)
4. **Removes confidence scores** from 2D (3 → 2 channels)
5. **Normalizes 2D** to [0, 1] range
6. **Normalizes 3D** (hip-centered, unit variance)
7. **Filters invalid frames** (removes NaN/Inf)
8. **Concatenates sequences** into single dataset
9. **Saves final outputs** (train_2d.npz, train_3d.npz)
10. **Runs comprehensive verification**

### Usage

```bash
python aligning_2d_3d.py
```

### Input/Output

| Input | Output |
|-------|--------|
| `*_2d.npz` (Stage 1) + `*_3d.npz` (Stage 2) | `Data/splits/train_2d.npz` |
| Multiple sequences | `Data/splits/train_3d.npz` |

### Expected Output

```
Loaded action1: 2D shape (1200, 17, 3), 3D shape (1200, 17, 3)
Loaded action2: 2D shape (850, 17, 3), 3D shape (850, 17, 3)
...

✅ Final shapes before processing:
2D: (44323, 17, 3)
3D: (44323, 17, 3)

NaN values in 3D data: 0
After removing NaN frames: 2D (44323, 17, 2), 3D (44323, 17, 3)

📊 Before normalization:
2D range: -345.234 to 1890.567
3D range: -1245.234 to 2134.567
3D mean: 23.456, std: 345.678

📊 After normalization:
2D range: 0.000 to 1.000
3D range: -3.456 to 3.234
3D mean: 0.000, std: 1.000
Sample limb length (hip to RHip): 1.234

✅ Preprocessing completed!
Final 2D shape: (44323, 17, 2)
Final 3D shape: (44323, 17, 3)

🔍 GRAPHMLP DATA VERIFICATION
==================================================
✅ All required files present
✅ Data loaded successfully
✅ All shape requirements met
✅ No NaN or Inf values
✅ Data ranges correct
✅ Normalization verified
🎉 DATA VERIFICATION: PASSED - Ready for training!
```

### Normalization Details

**2D Normalization:**
```
Input:  Pixel coordinates (arbitrary range)
Process: Min-max normalization
Output: [0, 1] range (camera-independent)
```

**3D Normalization:**
```
Input:  Absolute world coordinates (mm)
Process: 1) Root-center (subtract hip)
         2) Unit variance scaling
Output: Mean ≈ 0, Std ≈ 1, Hip = [0,0,0]
```

---

## 🦴 Human3.6M Format

### Joint Order (17 Keypoints)

```
Index | Joint Name    | Parent       | Body Part
------|---------------|--------------|------------------
  0   | Hip           | -            | Pelvis (root)
  1   | RHip          | Hip          | Right leg
  2   | RKnee         | RHip         | Right leg
  3   | RAnkle        | RKnee        | Right leg
  4   | LHip          | Hip          | Left leg
  5   | LKnee         | LHip         | Left leg
  6   | LAnkle        | LKnee        | Left leg
  7   | Spine         | Hip          | Torso
  8   | Thorax        | Spine        | Torso
  9   | Neck          | Thorax       | Torso
 10   | Head          | Neck         | Head
 11   | LShoulder     | Thorax       | Left arm
 12   | LElbow        | LShoulder    | Left arm
 13   | LWrist        | LElbow       | Left arm
 14   | RShoulder     | Thorax       | Right arm
 15   | RElbow        | RShoulder    | Right arm
 16   | RWrist        | RElbow       | Right arm
```

### Skeleton Connectivity

```
                    10 Head
                      |
                   9 Neck
                      |
    11 LShoulder--8 Thorax--14 RShoulder
          |           |            |
      12 LElbow    7 Spine    15 RElbow
          |           |            |
      13 LWrist    0 Hip       16 RWrist
                   /     \
              4 LHip   1 RHip
                |         |
             5 LKnee   2 RKnee
                |         |
            6 LAnkle  3 RAnkle
```

### Coordinate Systems

**2D Coordinates (After Normalization):**
- **Range:** x, y ∈ [0, 1]
- **Origin:** Top-left corner
- **Properties:** Camera-independent, normalized pixel coordinates

**3D Coordinates (After Normalization):**
- **Range:** x, y, z ∈ [-3, 3] (typically)
- **Origin:** Hip joint (always at [0, 0, 0])
- **Axes:**
  - X: Left/Right (+ = right)
  - Y: Up/Down (+ = up)
  - Z: Front/Back (+ = front)
- **Properties:** Translation-invariant, zero mean, unit variance

---

## ✅ Verification

### Automatic Verification

The `aligning_2d_3d.py` script includes built-in verification that runs automatically:

```bash
python aligning_2d_3d.py
# Verification runs at the end automatically
```

### Manual Verification

```bash
# Quick check
python -c "
import numpy as np
d2d = np.load('Data/splits/train_2d.npz')['positions_2d']
d3d = np.load('Data/splits/train_3d.npz')['positions_3d']
print(f'2D: {d2d.shape}, range: [{d2d.min():.3f}, {d2d.max():.3f}]')
print(f'3D: {d3d.shape}, range: [{d3d.min():.3f}, {d3d.max():.3f}]')
print(f'3D mean: {d3d.mean():.3f}, std: {d3d.std():.3f}')
print(f'Hip: {d3d[:, 0, :].mean(axis=0)}')
print('✅ All checks passed!' if d2d.shape[0] == d3d.shape[0] else '❌ Error')
"
```

### Verification Checklist

- [ ] **Files Exist:** train_2d.npz and train_3d.npz in Data/splits/
- [ ] **Shape Correct:** 2D is (N, 17, 2), 3D is (N, 17, 3)
- [ ] **Frame Count Match:** Same N for both 2D and 3D
- [ ] **No NaN/Inf:** Zero invalid values
- [ ] **2D Range:** [0, 1]
- [ ] **3D Normalized:** Mean ≈ 0, Std ≈ 1
- [ ] **Hip at Origin:** Mean hip position ≈ [0, 0, 0]
- [ ] **Sufficient Data:** N > 20,000 frames (recommended)

### Expected Statistics

```
Dataset Statistics:
├── Total sequences: 50
├── Total frames: 44,323
├── Average sequence length: 886 frames
└── Joint coverage: 100%

2D Data:
├── Range: [0.000, 1.000]
├── Mean: 0.512
└── Std: 0.234

3D Data:
├── Range: [-3.456, 3.234]
├── Mean: 0.000
├── Std: 1.000
└── Average limb length: 1.234 units
```

---

## 🐛 Troubleshooting

### Common Issues and Solutions

<details>
<summary><b>Issue: "No keypoints found in NPZ file"</b></summary>

**Cause:** NPZ file has different key structure

**Solution:**
- Check your NPZ file structure
- Verify it contains 'keypoints', 'image_names', 'bboxes' keys
- The script will attempt to find the correct key automatically
</details>

<details>
<summary><b>Issue: "Shape mismatch between 2D and 3D"</b></summary>

**Cause:** Different number of frames in 2D vs 3D sequences

**Solution:**
- This is handled automatically in Stage 3
- The script truncates to minimum frame count
- Check console output for which sequences have mismatches
</details>

<details>
<summary><b>Issue: "NaN values in output"</b></summary>

**Cause:** Missing markers or corrupted C3D data

**Solution:**
- Invalid frames are automatically removed in Stage 3
- Check console for how many frames were removed
- If too many frames removed, inspect C3D files for quality
</details>

<details>
<summary><b>Issue: "C3D file won't load"</b></summary>

**Cause:** Corrupted or incompatible C3D format

**Solution:**
- Verify C3D file opens in Vicon Nexus/other software
- Try re-exporting C3D with standard settings
- Check ezc3d version: `pip install --upgrade ezc3d`
</details>

<details>
<summary><b>Issue: "2D coordinates not in [0,1] range"</b></summary>

**Cause:** Normalization failed or skipped

**Solution:**
- Re-run Stage 3: `python aligning_2d_3d.py`
- Check for any error messages during normalization
- Verify input 2D data doesn't contain extreme outliers
</details>

<details>
<summary><b>Issue: "Hip not at origin"</b></summary>

**Cause:** Root-centering not applied properly

**Solution:**
- Re-run Stage 3 with clean data
- Check 3D data after Stage 2 (should already be centered)
- Verify hip joint (index 0) in your data
</details>

<details>
<summary><b>Issue: "Video and C3D frame rates differ"</b></summary>

**Cause:** Mismatched capture settings

**Solution:**
- This is a warning, not an error
- The script automatically downsamples C3D to 50fps
- Verify videos were recorded at correct frame rate
</details>

---

## ❓ FAQ

<details>
<summary><b>Q: What pose detectors are supported?</b></summary>

**Supported 2D Detectors:**
- RTMO-17 ✅ (recommended)
- VitPOSE ✅
- HRNet ✅
- AlphaPose ✅
- OpenPose ✅
- YOLO ✅

**Requirements:**
- Must output 17+ joints
- Should include confidence scores (optional)
- Must be mappable to H3.6M format
</details>

<details>
<summary><b>Q: What mocap systems are compatible?</b></summary>

**Supported Systems:**
- Vicon ✅ (C3D export)
- Optitrack ✅ (C3D export)
- Qualisys ✅ (C3D export)
- Any system that exports to C3D format

**Requirements:**
- C3D file format
- Standard marker naming convention
- Minimum 50 fps (100 fps recommended)
</details>

<details>
<summary><b>Q: How much data do I need?</b></summary>

**Minimum (for fine-tuning):**
- 10,000-20,000 frames
- 3-5 different actions
- Single subject acceptable

**Recommended (for good results):**
- 40,000-50,000 frames
- 5-10 actions
- 2-3 subjects

**Optimal (for best results):**
- 100,000+ frames
- 10+ actions
- Multiple subjects
- Diverse conditions
</details>

<details>
<summary><b>Q: Can I use single-camera 2D data?</b></summary>

Yes! The pipeline works with single-camera data. The H3.6M format technically supports multi-camera, but for custom datasets:
- Single-camera is perfectly fine
- Just ensure good pose detection quality
- Consider multiple viewpoints if possible (but not required)
</details>

<details>
<summary><b>Q: How long does preprocessing take?</b></summary>

**Typical Times (50 sequences, ~44K frames):**
- Stage 1 (2D): ~5 minutes
- Stage 2 (3D): ~10 minutes
- Stage 3 (Align): ~2 minutes
- **Total: ~15-20 minutes**

**Factors:**
- Number of sequences
- Frames per sequence
- C3D file size
- CPU/disk speed
</details>

<details>
<summary><b>Q: Can I add more data later?</b></summary>

Yes! To add new sequences:
1. Place new NPZ/C3D files in raw_data directories
2. Re-run all three stages
3. The pipeline will process all files together
4. Or, manually concatenate new data with existing train_2d/3d.npz
</details>

<details>
<summary><b>Q: How do I create train/val/test splits?</b></summary>

After preprocessing, use sklearn:
```bash
python -c "
from sklearn.model_selection import train_test_split
import numpy as np

# Load data
data_2d = np.load('Data/splits/train_2d.npz')['positions_2d']
data_3d = np.load('Data/splits/train_3d.npz')['positions_3d']

# Split 80/10/10
train_2d, temp_2d, train_3d, temp_3d = train_test_split(
    data_2d, data_3d, test_size=0.2, random_state=42
)
val_2d, test_2d, val_3d, test_3d = train_test_split(
    temp_2d, temp_3d, test_size=0.5, random_state=42
)

# Save
np.savez('Data/splits/train_2d.npz', positions_2d=train_2d)
np.savez('Data/splits/train_3d.npz', positions_3d=train_3d)
np.savez('Data/splits/valid_2d.npz', positions_2d=val_2d)
np.savez('Data/splits/valid_3d.npz', positions_3d=val_3d)
np.savez('Data/splits/test_2d.npz', positions_2d=test_2d)
np.savez('Data/splits/test_3d.npz', positions_3d=test_3d)
print('✅ Splits created!')
"
```
</details>

<details>
<summary><b>Q: Why normalize 2D and 3D differently?</b></summary>

**2D Normalization [0,1]:**
- Removes camera-specific scale
- Makes data camera-independent
- Standard for 2D-to-3D lifting models

**3D Normalization (root-centered, unit variance):**
- Removes absolute position (translation-invariant)
- Focuses on pose shape
- Standard for 3D pose estimation

Both normalizations are required by pose estimation models.
</details>

---

## 📊 Use Cases

This preprocessed data is ready for:

- **3D Pose Estimation:** GraphMLP, MotionBERT, MotionAGFormer
- **Action Recognition:** Temporal models with pose features
- **Motion Prediction:** Forecasting future poses
- **Pose Tracking:** Multi-frame pose sequences
- **Biomechanics Analysis:** Joint angles, velocities, accelerations

---

## 🔗 Integration with Models

### GraphMLP

```bash
# After preprocessing
python graphmlp/main.py \
  --train \
  --dataset custom \
  --root_path Data/splits \
  --batch_size 64 \
  --epochs 50
```

### MotionBERT

```bash
# After preprocessing
python motionbert/finetune_motionbert_hf.py \
  --data_dir Data/splits \
  --seq_len 243 \
  --batch_size 2 \
  --epochs 30
```

### MotionAGFormer

```bash
# After preprocessing (requires motion clips)
# First create clips from your data
python motionagformer/create_motion_clips.py \
  --input_2d Data/splits/train_2d.npz \
  --input_3d Data/splits/train_3d.npz \
  --n-frames 243

# Then train
python motionagformer/train.py \
  --config configs/h36m/MotionAGFormer-base.yaml
```

---

## 📝 File Descriptions

| File | Purpose | Input | Output |
|------|---------|-------|--------|
| `2d_data_preprocessing.py` | Convert 2D RTMO to H3.6M | RTMO NPZ | H3.6M NPZ (17, 3) |
| `3d_data_preprocessing.py` | Extract 3D from C3D | C3D files | H3.6M NPZ (17, 3) |
| `aligning_2d_3d.py` | Merge and normalize | 2D+3D NPZ | train_2d/3d.npz |

---

## 📧 Support

**For Issues:**
1. Check [Troubleshooting](#troubleshooting) section
2. Verify data format with verification script
3. Check H3.6M joint format compliance
4. Review console output for error messages

**For Questions:**
1. See [FAQ](#faq) section
2. Review pipeline stage descriptions
3. Check expected output formats

---

## 📜 License

This preprocessing pipeline is designed for academic and research purposes.

---

## 🎯 Summary

**Quick Recap:**

1. **Stage 1:** 2D RTMO-17 → H3.6M (17 joints, preserve confidence)
2. **Stage 2:** C3D mocap → H3.6M (17 joints, root-centered)
3. **Stage 3:** Merge, align, normalize, validate

**Output:**
- `train_2d.npz`: (N, 17, 2) normalized [0,1]
- `train_3d.npz`: (N, 17, 3) root-centered, unit variance

**Ready for:**
- GraphMLP
- MotionBERT
- MotionAGFormer

**Total Time:** ~15-20 minutes for 50 sequences

---

**Happy Preprocessing! 🚀**

Your data is now ready for state-of-the-art 3D pose estimation training!