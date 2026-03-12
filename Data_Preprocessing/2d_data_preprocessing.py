## 2D data Pre-processing

##### Inspecting 2D Keypoints NPZ Structure


import os
import glob
import numpy as np

# === Base directory ===
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_DIR = os.getcwd()  # fallback for Jupyter/interactive

# === Folder containing all NPZ files ===
folder_path = os.path.join(BASE_DIR, "Data", "raw_data", "2d Data", "Training")

# === Find all NPZ files in the folder ===
npz_files = glob.glob(os.path.join(folder_path, "*.npz"))

if not npz_files:
    print("No .npz files found in the folder:", folder_path)
else:
    print(f"Found {len(npz_files)} .npz files.\n")

    # === Process each NPZ file ===
    for file_path in npz_files:
        print("="*60)
        print(f"Processing file: {os.path.basename(file_path)}")

        try:
            data = np.load(file_path, allow_pickle=True)
            print("Keys in NPZ:", data.files)

            image_names = data["image_names"]
            keypoints = data["keypoints"].item()
            bboxes = data["bboxes"].item()

            print(f"Number of frames: {len(image_names)}")
            print("First 3 frame names:", image_names[:3])

            first_frame = image_names[0]
            print(f"First frame: {first_frame}")
            print("Keypoints shape:", keypoints[first_frame].shape)
            print("Bboxes for first frame:", bboxes[first_frame])

        except Exception as e:
            print(f"Error processing {file_path}: {e}")

    print("\nFinished processing all files.")



"""###  Convert 2D Keypoints to Human3.6M Format

This code processes 2D keypoints extracted by YOLOv11-Pose and maps them into the **Human3.6M joint order**, ensuring compatibility with 2D-to-3D pose estimation models that expect this standard format.  

**Workflow:**

1. **Define Human3.6M Joint Order:**  
   - 17 keypoints: `Hip, RHip, RKnee, RAnkle, LHip, LKnee, LAnkle, Spine, Thorax, Neck, Head, LShoulder, LElbow, LWrist, RShoulder, RElbow, RWrist`.

2. **Mapping Function:**  
   - `map_2d_dict_to_h36m(frame_dict)` maps keypoints from the original YOLO key naming to Human3.6M order.  
   - Missing joints are filled with `[0.0, 0.0, 0.0]`.
"""



# ========= Human3.6M Joint Names =========
HUMAN36M_JOINTS = [
    "Hip", "RHip", "RKnee", "RAnkle", "LHip", "LKnee", "LAnkle",
    "Spine", "Thorax", "Neck", "Head",
    "LShoulder", "LElbow", "LWrist",
    "RShoulder", "RElbow", "RWrist"
]

def inspect_file_structure(path):
    """Debug function to inspect file structure"""
    data = np.load(path, allow_pickle=True)
    kps_all = data.get('keypoints', None)

    print(f"\nInspecting: {os.path.basename(path)}")
    print(f"Type of kps_all: {type(kps_all)}")

    if isinstance(kps_all, np.ndarray) and kps_all.shape == ():
        kps_all = kps_all.item()
        print("Unwrapped 0-d array to dict")

    if isinstance(kps_all, dict):
        print(f"Number of frames: {len(kps_all)}")
        # Check first 3 frames
        for i, (frame_name, frame_data) in enumerate(kps_all.items()):
            if i >= 3:  # Only check first 3 frames
                break
            print(f"  Frame {frame_name}: type={type(frame_data)}, shape={getattr(frame_data, 'shape', 'No shape')}")
            if isinstance(frame_data, np.ndarray):
                print(f"    Array shape: {frame_data.shape}, ndim: {frame_data.ndim}")
            elif isinstance(frame_data, dict):
                print(f"    Dict keys: {list(frame_data.keys())[:5]}...")  # First 5 keys
    else:
        print(f"Unexpected type: {type(kps_all)}")

    return kps_all

# ========= Paths =========
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_DIR = os.getcwd()

RAW_2D_DIR = os.path.join(BASE_DIR, "Data", "raw_data", "2d Data/Training")

# First, let's inspect a few files to see what's happening
print("=== FILE STRUCTURE INSPECTION ===")
for i, file in enumerate(os.listdir(RAW_2D_DIR)):
    if not file.lower().endswith(".npz"):
        continue
    if i >= 3:  # Only check first 3 files
        break
    path = os.path.join(RAW_2D_DIR, file)
    inspect_file_structure(path)


# ========= Human3.6M Joint Names =========
HUMAN36M_JOINTS = [
    "Hip", "RHip", "RKnee", "RAnkle", "LHip", "LKnee", "LAnkle",
    "Spine", "Thorax", "Neck", "Head",
    "LShoulder", "LElbow", "LWrist",
    "RShoulder", "RElbow", "RWrist"
]

# ========= Mapping Function =========
def map_2d_dict_to_h36m(frame_dict):
    mapped = []
    for joint in HUMAN36M_JOINTS:
        if joint in frame_dict:
            mapped.append(frame_dict[joint])
        else:
            mapped.append([0.0, 0.0, 0.0])
    return np.array(mapped, dtype=np.float32)

# ========= Paths =========
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_DIR = os.getcwd()

RAW_2D_DIR = os.path.join(BASE_DIR, "Data/raw_data", "2d Data/Training")
OUT_2D_DIR = os.path.join(BASE_DIR, "Data/raw_data/Human 3.6M data", "2D data/Training")
os.makedirs(OUT_2D_DIR, exist_ok=True)

first_frame_printed = False

# ========= Process All 2D NPZ Files =========
for file in os.listdir(RAW_2D_DIR):
    if not file.lower().endswith(".npz"):
        continue

    seq_name = os.path.splitext(file)[0]
    path = os.path.join(RAW_2D_DIR, file)

    data = np.load(path, allow_pickle=True)
    kps_all = data.get('keypoints', None)
    if kps_all is None:
        print(f"⚠ No 'keypoints' found in {file}, skipping...")
        continue

    # If stored as 0-d object array, get dict from .item()
    if isinstance(kps_all, np.ndarray) and kps_all.shape == ():
        kps_all = kps_all.item()

    all_frames = []
    frame_shapes = set()  # Track unique shapes for debugging

    # Iterate frames in order
    for frame_name in sorted(kps_all.keys()):
        frame = kps_all[frame_name]

        if isinstance(frame, dict):
            mapped = map_2d_dict_to_h36m(frame)
        else:
            mapped = np.array(frame, dtype=np.float32)

            # Handle the (1, 17, 3) shape consistently
            if mapped.ndim == 3 and mapped.shape[0] == 1:
                mapped = np.squeeze(mapped, axis=0)

            # Ensure we have exactly (17, 3) shape
            if mapped.shape != (17, 3):
                print(f"Unexpected shape {mapped.shape} in frame {frame_name} of {file}")
                # Force to (17, 3) by taking first 17 joints and 3 coordinates
                if mapped.ndim == 2:
                    mapped = mapped[:17, :3]  # Take first 17 joints, first 3 coordinates
                elif mapped.ndim == 3:
                    mapped = mapped[0, :17, :3]  # Take first element, first 17 joints, first 3 coordinates
                else:
                    # Create default array if shape is completely unexpected
                    mapped = np.zeros((17, 3), dtype=np.float32)

        frame_shapes.add(mapped.shape)
        all_frames.append(mapped)

    # Debug output for shapes
    if len(frame_shapes) > 1:
        print(f"Multiple shapes in {file}: {frame_shapes}")

    try:
        arr = np.stack(all_frames, axis=0)  # final shape: (num_frames, 17, 3)
        out_path = os.path.join(OUT_2D_DIR, seq_name + "_2d.npz")
        np.savez(out_path, keypoints=arr, joint_names=HUMAN36M_JOINTS)
        print(f"2D saved: {out_path} {arr.shape}")

        if not first_frame_printed and len(arr) > 0:
            print("\nFirst frame sample:")
            print(arr[0])
            print(f"First frame shape: {arr[0].shape}")
            first_frame_printed = True

    except ValueError as e:
        print(f"Error stacking arrays in {file}: {e}")
        print(f"Unique frame shapes: {frame_shapes}")
        # Debug: check individual frame shapes
        for i, frame in enumerate(all_frames[:5]):  # First 5 frames
            print(f"  Frame {i}: shape {frame.shape}")
        continue