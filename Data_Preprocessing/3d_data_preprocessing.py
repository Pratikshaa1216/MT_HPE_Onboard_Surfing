"""
# 3D data Pre-processing

##### Video and C3D Metadata Analysis

This code compares metadata between motion capture `.c3d` files and their corresponding video recordings to ensure proper synchronization and consistency.  

**Purpose:**
- Verify frame rates and total frame counts of C3D and video files.
- Identify any mismatches between C3D capture and video recordings.
- Facilitate proper alignment of video frames with 3D keypoints during preprocessing.
"""

import os
import cv2
import json
import ezc3d
import numpy as np


try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_DIR = os.getcwd()  # fallback for Jupyter/interactive

base_path = os.path.join(BASE_DIR, "Data/raw_data")
c3d_dir = os.path.join(base_path, "c3d Data/Training")
video_dir = os.path.join(base_path, "c3d Data/videos")



def get_video_info(video_path):
    """Get fps and frame count of a video."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, None
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return fps, frame_count

def find_video(action_name, video_dir):
    """Find a video file matching the c3d action name (any extension)."""
    for file in os.listdir(video_dir):
        if file.startswith(action_name) and file.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
            return os.path.join(video_dir, file)
    return None

# --- Loop over all .c3d files
for filename in sorted(os.listdir(c3d_dir)):
    if not filename.endswith(".c3d"):
        continue

    action_name = filename.replace(".c3d", "")
    c3d_path = os.path.join(c3d_dir, filename)

    # Find corresponding video
    video_path = find_video(action_name, video_dir)

    # Load C3D file
    try:
        c3d = ezc3d.c3d(c3d_path)
        fps_c3d = c3d['header']['points']['frame_rate']
        total_c3d_frames = c3d['data']['points'].shape[2]
    except Exception as e:
        print(f"[ERROR] Failed to load {filename}: {e}")
        continue

    # Load video metadata
    fps_video, frames_video = (None, None)
    if video_path:
        fps_video, frames_video = get_video_info(video_path)

    # --- Display info
    print(f"\n--- {action_name} ---")
    print(f"[C3D]   Frame Rate: {fps_c3d:.2f} fps | Total Frames: {total_c3d_frames}")

    if fps_video is not None:
        print(f"[Video] Frame Rate: {fps_video:.2f} fps | Total Frames: {frames_video} | File: {os.path.basename(video_path)}")
    else:
        print("[Video] Not found or unreadable")

    # Optional mismatch warning
    if fps_video and abs(fps_video - fps_c3d) > 1.0:
        print("[Warning] Video and C3D frame rates differ significantly.")

"""### 3D Keypoints Extraction and JSON Conversion"""


try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_DIR = os.getcwd()  # fallback for Jupyter/interactive

base_dir = os.path.join(BASE_DIR, "Data/raw_data")
c3d_dir = os.path.join(base_dir, "c3d Data/Training")
output_dir = os.path.join(base_dir, "c3d Data/json_3d_keypoints_synced_train")
os.makedirs(output_dir, exist_ok=True)


# === Process each .c3d file ===
for filename in sorted(os.listdir(c3d_dir)):
    if not filename.endswith(".c3d"):
        continue

    file_path = os.path.join(c3d_dir, filename)
    action_name = filename.replace(".c3d", "")

    try:
        # Load C3D file
        c3d = ezc3d.c3d(file_path)
        labels = c3d['parameters']['POINT']['LABELS']['value']
        points = c3d['data']['points'][:3, :, :]  # [X, Y, Z] only
        total_frames = points.shape[2]
    except Exception as e:
        print(f"[✗] Skipped {filename} — error loading C3D: {e}")
        continue

    frames = []
    frame_idx = 0

    for f in range(0, total_frames, 2):  # Sample every 2nd frame for ~50 FPS
        coords = points[:, :, f]

        if (coords == 0).all():
            continue  # Skip empty frame

        keypoints = {}
        for i, label in enumerate(labels):
            x, y, z = coords[:, i]
            if not (x == 0 and y == 0 and z == 0):  # Skip missing markers
                keypoints[label] = [float(x), float(y), float(z)]

        if len(keypoints) > 0:
            frames.append({
                "frame_index": frame_idx,
                "keypoints": keypoints
            })
            frame_idx += 1

    # Save to JSON
    output = {
        "action": action_name,
        "frame_count": len(frames),
        "frames": frames
    }

    json_path = os.path.join(output_dir, f"{action_name}.json")
    with open(json_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"[✓] {action_name}: {len(frames)} valid frames saved to JSON")

"""###  Convert 3D Keypoints to Human3.6M Format"""


# ========= Human3.6M Joint Names =========
HUMAN36M_JOINTS = [
    "Hip", "RHip", "RKnee", "RAnkle", "LHip", "LKnee", "LAnkle",
    "Spine", "Thorax", "Neck", "Head",
    "LShoulder", "LElbow", "LWrist",
    "RShoulder", "RElbow", "RWrist"
]

# ========= Helper Functions =========
def average(*points):
    pts = [np.array(p) for p in points if p is not None]
    return np.mean(pts, axis=0).tolist() if pts else [0.0, 0.0, 0.0]

def get_h36m_mapping(kps):
    """Map raw mocap markers to Human3.6M joints."""
    mapped = {
        "RHip":      kps.get("RASI", [0.0, 0.0, 0.0]),
        "RKnee":     kps.get("RKNE", [0.0, 0.0, 0.0]),
        "RAnkle":    kps.get("RANK", [0.0, 0.0, 0.0]),
        "LHip":      kps.get("LASI", [0.0, 0.0, 0.0]),
        "LKnee":     kps.get("LKNE", [0.0, 0.0, 0.0]),
        "LAnkle":    kps.get("LANK", [0.0, 0.0, 0.0]),
        "Spine":     kps.get("STRN") if kps.get("STRN") is not None else average(kps.get("CLAV"), kps.get("T10")),
        "Thorax":    kps.get("CLAV", [0.0, 0.0, 0.0]),
        "Neck":      average(kps.get("CLAV"), kps.get("C7")),
        "Head":      average(kps.get("LFHD"), kps.get("RFHD"), kps.get("LBHD"), kps.get("RBHD")),
        "LShoulder": kps.get("LSHO", [0.0, 0.0, 0.0]),
        "LElbow":    kps.get("LELB", [0.0, 0.0, 0.0]),
        "LWrist":    average(kps.get("LWRA"), kps.get("LWRB")),
        "RShoulder": kps.get("RSHO", [0.0, 0.0, 0.0]),
        "RElbow":    kps.get("RELB", [0.0, 0.0, 0.0]),
        "RWrist":    average(kps.get("RWRA"), kps.get("RWRB")),
    }
    mapped["Hip"] = average(mapped["LHip"], mapped["RHip"])
    return mapped



try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_DIR = os.getcwd()  # fallback for Jupyter/interactive


RAW_3D_DIR = os.path.join(BASE_DIR, "Data/raw_data", "c3d Data/json_3d_keypoints_synced_train")    # all JSONs here
OUT_3D_DIR = os.path.join(BASE_DIR, "Data/raw_data/Human 3.6M data", "3D data/train")    # output npz
os.makedirs(OUT_3D_DIR, exist_ok=True)

first_frame_printed = False

# ========= Process All 3D JSON Files =========
for file in os.listdir(RAW_3D_DIR):
    if not file.lower().endswith(".json"):
        continue

    seq_name = os.path.splitext(file)[0]  # filename without extension
    path = os.path.join(RAW_3D_DIR, file)

    with open(path, "r") as f:
        data = json.load(f)

    frames = data.get("frames", [])
    if not frames:
        print(f"No frames found in {file}, skipping...")
        continue

    all_frames = []
    for frame in frames:
        mapped = get_h36m_mapping(frame.get("keypoints", {}))
        hip = np.array(mapped["Hip"])
        # Normalize by hip and store 17 joints
        frame_coords = [(np.array(mapped[joint]) - hip).tolist() for joint in HUMAN36M_JOINTS]
        all_frames.append(frame_coords)

    arr = np.array(all_frames, dtype=np.float32)
    out_path = os.path.join(OUT_3D_DIR, seq_name + "_3d.npz")
    np.savez(out_path, keypoints=arr, joint_names=HUMAN36M_JOINTS)

    print(f"3D saved: {out_path} {arr.shape}")

    # Print first frame of first JSON only
    if not first_frame_printed and len(arr) > 0:
        print("\nFirst frame sample:")
        print(arr[0])
        first_frame_printed = True