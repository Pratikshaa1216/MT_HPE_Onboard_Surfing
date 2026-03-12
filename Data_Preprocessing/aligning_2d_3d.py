"""
### Merge, Align, 2D/3D Keypoints for GraphMLP

**Purpose of this code block:**  
- Combine 2D keypoints from **both camera views** with corresponding 3D ground truth.  
- Remove confidence scores from 2D keypoints to match GraphMLP input requirements.  
- Align frame counts across 2D and 3D sequences to ensure proper correspondence.  
- Concatenate all sequences into single 2D and 3D arrays.
"""

import os
import numpy as np


# Paths
path_2d = "Data/raw_data/Human 3.6M data/2D data/train"
path_3d = "Data/raw_data/Human 3.6M data/3D data/train"
save_path = "Data/splits"
os.makedirs(save_path, exist_ok=True)

# Scan all 3D files
all_sequences = [f for f in os.listdir(path_3d) if f.endswith(".npz")]

all_2d_data = []
all_3d_data = []

# Define normalization function
def normalize_poses(poses_3d):
    """Normalize 3D poses to have zero mean and unit variance"""
    # Remove hip center and normalize
    poses_centered = poses_3d - poses_3d[:, 0:1, :]  # Subtract hip
    pose_scale = np.std(poses_centered, axis=(0, 1, 2))  # Global scale
    return poses_centered / pose_scale

# Load data first
for seq_3d in all_sequences:
    prefix = seq_3d.replace("_3d.npz", "")

    # Find corresponding 2D file
    file_2d = os.path.join(path_2d, f"{prefix}_pose_predictions_2d.npz")
    file_3d = os.path.join(path_3d, seq_3d)

    # If exact expected file not found, try to find any matching file
    if not os.path.exists(file_2d):
        matches = [f for f in os.listdir(path_2d) if f.startswith(prefix) and f.endswith(".npz")]
        if len(matches) == 1:
            file_2d = os.path.join(path_2d, matches[0])
        elif len(matches) > 1:
            print(f"Multiple 2D files match for sequence {prefix}, skipping...")
            continue
        else:
            print(f"2D file missing for sequence {prefix}, skipping...")
            continue

    # Check 3D exists
    if not os.path.exists(file_3d):
        print(f"3D file missing for sequence {prefix}, skipping...")
        continue

    # Load data
    try:
        data_2d = np.load(file_2d)
        data_3d = np.load(file_3d)

        # For 2D data, use 'keypoints' key
        if 'keypoints' in data_2d:
            arr_2d = data_2d['keypoints']
        else:
            # Try to find the data key
            for key in data_2d.keys():
                if key != 'joint_names':
                    arr_2d = data_2d[key]
                    break

        # For 3D data, use 'keypoints' key
        arr_3d = data_3d['keypoints']

        print(f"Loaded {prefix}: 2D shape {arr_2d.shape}, 3D shape {arr_3d.shape}")

        # Ensure number of frames match (truncate to min)
        N = min(arr_2d.shape[0], arr_3d.shape[0])
        arr_2d = arr_2d[:N]
        arr_3d = arr_3d[:N]

        # Convert 2D to (N,17,2) by ignoring confidence
        if arr_2d.shape[-1] == 3:  # if has confidence scores
            arr_2d = arr_2d[..., :2]

        # Append data
        all_2d_data.append(arr_2d)
        all_3d_data.append(arr_3d)

    except Exception as e:
        print(f"Error loading {prefix}: {e}")
        continue

# If no data collected, warn and exit
if len(all_2d_data) == 0:
    raise RuntimeError("No data collected. Check your file names and directories.")

# Concatenate all sequences
all_2d_data = np.concatenate(all_2d_data, axis=0)
all_3d_data = np.concatenate(all_3d_data, axis=0)

print("Final shapes before processing:")
print("2D:", all_2d_data.shape)
print("3D:", all_3d_data.shape)

# Check for NaN values
print(f"NaN values in 3D data: {np.isnan(all_3d_data).sum()}")

# Remove any frames with NaN values (just in case)
valid_frames = ~np.isnan(all_3d_data).any(axis=(1,2))
all_2d_data = all_2d_data[valid_frames]
all_3d_data = all_3d_data[valid_frames]

print(f"After removing NaN frames: 2D {all_2d_data.shape}, 3D {all_3d_data.shape}")

# ============ NORMALIZATION ============
print("\nBefore normalization:")
print(f"3D range: {all_3d_data.min():.3f} to {all_3d_data.max():.3f}")
print(f"3D mean: {all_3d_data.mean():.3f}, std: {all_3d_data.std():.3f}")

# Normalize the 3D data
all_3d_data = normalize_poses(all_3d_data)

print("After normalization:")
print(f"3D range: {all_3d_data.min():.3f} to {all_3d_data.max():.3f}")
print(f"3D mean: {all_3d_data.mean():.3f}, std: {all_3d_data.std():.3f}")

# Quick check: typical limb length should be reasonable
sample_limb_length = np.linalg.norm(all_3d_data[0, 0] - all_3d_data[0, 1])
print(f"Sample limb length (hip to RHip): {sample_limb_length:.3f}")
# ============ END NORMALIZATION ============

# Save the complete dataset (without splitting)
np.savez(os.path.join(save_path, "data_2d_complete.npz"), positions_2d=all_2d_data)
np.savez(os.path.join(save_path, "data_3d_complete.npz"), positions_3d=all_3d_data)

print("Preprocessing completed, complete dataset saved in", save_path)
print("Final 2D shape:", all_2d_data.shape)
print("Final 3D shape:", all_3d_data.shape)

"""## Final Verification of the Data"""



def verify_graphmlp_data(data_path="data"):
    """
    Comprehensive verification for GraphMLP data compatibility
    """
    print("GRAPHMLP DATA VERIFICATION")
    print("=" * 50)

    # Check if files exist
    files_required = ['train_2d.npz', 'train_3d.npz']
    missing_files = []

    for file in files_required:
        if not os.path.exists(os.path.join(data_path, file)):
            missing_files.append(file)

    if missing_files:
        print(f"Missing files: {missing_files}")
        return False

    print("All required files present")

    # Load data
    try:
        data_2d = np.load(os.path.join(data_path, 'train_2d.npz'))
        data_3d = np.load(os.path.join(data_path, 'train_3d.npz'))

        positions_2d = data_2d['positions_2d']
        positions_3d = data_3d['positions_3d']

    except Exception as e:
        print(f" Error loading data: {e}")
        return False

    print("Data loaded successfully")

    # ============ SHAPE VERIFICATION ============
    print("\nSHAPE VERIFICATION:")
    print(f"2D data shape: {positions_2d.shape}")
    print(f"3D data shape: {positions_3d.shape}")

    # Check basic shape requirements
    shape_checks = [
        positions_2d.ndim == 3,
        positions_3d.ndim == 3,
        positions_2d.shape[0] == positions_3d.shape[0],  # Same number of frames
        positions_2d.shape[1] == 17,  # 17 joints
        positions_3d.shape[1] == 17,  # 17 joints
        positions_2d.shape[2] == 2,   # 2D coordinates (x,y)
        positions_3d.shape[2] == 3    # 3D coordinates (x,y,z)
    ]

    if all(shape_checks):
        print("All shape requirements met")
    else:
        print("Shape issues detected")
        return False

    # ============ DATA QUALITY CHECKS ============
    print("\nDATA QUALITY CHECKS:")

    # Check for NaN/Inf values
    nan_check_2d = np.isnan(positions_2d).sum() == 0
    nan_check_3d = np.isnan(positions_3d).sum() == 0
    inf_check_2d = np.isinf(positions_2d).sum() == 0
    inf_check_3d = np.isinf(positions_3d).sum() == 0

    print(f"NaN values - 2D: {np.isnan(positions_2d).sum()}, 3D: {np.isnan(positions_3d).sum()} → {'✅' if nan_check_2d and nan_check_3d else '❌'}")
    print(f"Inf values - 2D: {np.isinf(positions_2d).sum()}, 3D: {np.isinf(positions_3d).sum()} → {'✅' if inf_check_2d and inf_check_3d else '❌'}")

    # Check data ranges
    print(f"\nDATA RANGES:")
    print(f"2D range: [{positions_2d.min():.3f}, {positions_2d.max():.3f}]")
    print(f"3D range: [{positions_3d.min():.3f}, {positions_3d.max():.3f}]")

    # Check normalization (3D should be centered and scaled)
    print(f"\nNORMALIZATION VERIFICATION:")

    # Check if hip joint is approximately at origin (due to hip-relative normalization)
    hip_joints = positions_3d[:, 0, :]  # Hip is joint 0
    hip_mean = np.mean(hip_joints, axis=0)
    hip_std = np.std(hip_joints, axis=0)

    print(f"Hip joint mean: {hip_mean} (should be near [0,0,0])")
    print(f"Hip joint std: {hip_std}")

    # Check global statistics
    overall_mean = positions_3d.mean()
    overall_std = positions_3d.std()

    print(f"Overall 3D mean: {overall_mean:.3f} (should be near 0)")
    print(f"Overall 3D std: {overall_std:.3f} (should be near 1)")

    # ============ GRAPHMLP SPECIFIC CHECKS ============
    print(f"\nGRAPHMLP COMPATIBILITY:")

    # Check if data is suitable for GraphMLP
    graphmlp_checks = [
        positions_2d.shape[0] > 1000,  # Sufficient data
        overall_std > 0.5 and overall_std < 2.0,  # Reasonable normalization
        positions_2d.min() >= 0,  # 2D coordinates typically normalized [0,1] or pixel coordinates
        positions_2d.max() <= 1.0 or positions_2d.max() > 10.0  # Either normalized or pixel coords
    ]

    # ============ SAMPLE VALIDITY ============
    print(f"\nSAMPLE VALIDITY:")

    # Check first few samples
    sample_2d = positions_2d[:5]
    sample_3d = positions_3d[:5]

    print("First 2D sample (joint 0-2):")
    print(sample_2d[0, :3, :])
    print("First 3D sample (joint 0-2):")
    print(sample_3d[0, :3, :])

    # Check limb lengths (should be reasonable)
    limb_lengths = []
    for i in range(5):  # Check first 5 frames
        # Hip to right hip distance
        limb_len = np.linalg.norm(positions_3d[i, 0] - positions_3d[i, 1])
        limb_lengths.append(limb_len)

    avg_limb_length = np.mean(limb_lengths)
    print(f"Average hip-to-RHip limb length: {avg_limb_length:.3f}")

    # ============ FINAL ASSESSMENT ============
    print(f"\nFINAL ASSESSMENT:")
    total_frames = positions_2d.shape[0]
    print(f"Total frames: {total_frames}")

    if total_frames > 50000:
        print("Dataset size: EXCELLENT")
    elif total_frames > 20000:
        print("Dataset size: GOOD")
    else:
        print(" Dataset size: MODERATE")

    critical_issues = 0
    if not (nan_check_2d and nan_check_3d):
        critical_issues += 1
        print("Critical: NaN values present")

    if not (inf_check_2d and inf_check_3d):
        critical_issues += 1
        print("Critical: Infinite values present")

    if positions_2d.shape[0] != positions_3d.shape[0]:
        critical_issues += 1
        print("Critical: Frame count mismatch")

    if critical_issues == 0:
        print("DATA VERIFICATION: PASSED - Ready for GraphMLP!")
        return True
    else:
        print(f"DATA VERIFICATION: FAILED - {critical_issues} critical issues")
        return False

# Run verification
if __name__ == "__main__":
    success = verify_graphmlp_data("Data/splits")

    if success:
        print("\n" + "="*50)
        print("NEXT STEPS:")
        print("1. Your data is ready for GraphMLP training")
        print("2. Use the generated .npz files in your model")
        print("3. Consider creating train/val/test splits")
        print("4. Monitor training for any normalization issues")
    else:
        print("\n Address the issues above before proceeding")



"""# Critical Issue Fix Testing"""

# Paths
path_2d = "Data/raw_data/Human 3.6M data/2D data/train"
path_3d = "Data/raw_data/Human 3.6M data/3D data/train"
save_path = "Data/splits"
os.makedirs(save_path, exist_ok=True)

# Scan all 3D files
all_sequences = [f for f in os.listdir(path_3d) if f.endswith(".npz")]

all_2d_data = []
all_3d_data = []

# Define normalization function
def normalize_poses(poses_3d):
    """Normalize 3D poses to have zero mean and unit variance"""
    # Remove hip center and normalize
    poses_centered = poses_3d - poses_3d[:, 0:1, :]  # Subtract hip
    pose_scale = np.std(poses_centered, axis=(0, 1, 2))  # Global scale
    return poses_centered / pose_scale

# Load data first
for seq_3d in all_sequences:
    prefix = seq_3d.replace("_3d.npz", "")

    # Find corresponding 2D file
    file_2d = os.path.join(path_2d, f"{prefix}_pose_predictions_2d.npz")
    file_3d = os.path.join(path_3d, seq_3d)

    # If exact expected file not found, try to find any matching file
    if not os.path.exists(file_2d):
        matches = [f for f in os.listdir(path_2d) if f.startswith(prefix) and f.endswith(".npz")]
        if len(matches) == 1:
            file_2d = os.path.join(path_2d, matches[0])
        elif len(matches) > 1:
            print(f"Multiple 2D files match for sequence {prefix}, skipping...")
            continue
        else:
            print(f"2D file missing for sequence {prefix}, skipping...")
            continue

    # Check 3D exists
    if not os.path.exists(file_3d):
        print(f"3D file missing for sequence {prefix}, skipping...")
        continue

    # Load data
    try:
        data_2d = np.load(file_2d)
        data_3d = np.load(file_3d)

        # For 2D data, use 'keypoints' key
        if 'keypoints' in data_2d:
            arr_2d = data_2d['keypoints']
        else:
            # Try to find the data key
            for key in data_2d.keys():
                if key != 'joint_names':
                    arr_2d = data_2d[key]
                    break

        # For 3D data, use 'keypoints' key
        arr_3d = data_3d['keypoints']

        print(f"Loaded {prefix}: 2D shape {arr_2d.shape}, 3D shape {arr_3d.shape}")

        # Ensure number of frames match (truncate to min)
        N = min(arr_2d.shape[0], arr_3d.shape[0])
        arr_2d = arr_2d[:N]
        arr_3d = arr_3d[:N]

        # Convert 2D to (N,17,2) by ignoring confidence
        if arr_2d.shape[-1] == 3:  # if has confidence scores
            arr_2d = arr_2d[..., :2]

        # CRITICAL FIX: Normalize 2D coordinates to [0,1] range
        def normalize_2d_to_01(poses_2d):
            """Normalize 2D poses to [0,1] range"""
            # Shift to remove negative values
            min_val = poses_2d.min()
            poses_2d = poses_2d - min_val

            # Scale to [0,1]
            max_val = poses_2d.max()
            if max_val > 0:
                poses_2d = poses_2d / max_val

            return poses_2d

        # Apply 2D normalization
        arr_2d = normalize_2d_to_01(arr_2d)

        # Append data
        all_2d_data.append(arr_2d)
        all_3d_data.append(arr_3d)

    except Exception as e:
        print(f"Error loading {prefix}: {e}")
        continue

# If no data collected, warn and exit
if len(all_2d_data) == 0:
    raise RuntimeError("No data collected. Check your file names and directories.")

# Concatenate all sequences
all_2d_data = np.concatenate(all_2d_data, axis=0)
all_3d_data = np.concatenate(all_3d_data, axis=0)

print("Final shapes before processing:")
print("2D:", all_2d_data.shape)
print("3D:", all_3d_data.shape)

# Check for NaN values
print(f"NaN values in 3D data: {np.isnan(all_3d_data).sum()}")

# Remove any frames with NaN values (just in case)
valid_frames = ~np.isnan(all_3d_data).any(axis=(1,2))
all_2d_data = all_2d_data[valid_frames]
all_3d_data = all_3d_data[valid_frames]

print(f"After removing NaN frames: 2D {all_2d_data.shape}, 3D {all_3d_data.shape}")

# ============ NORMALIZATION ============
print("\n Before normalization:")
print(f"3D range: {all_3d_data.min():.3f} to {all_3d_data.max():.3f}")
print(f"3D mean: {all_3d_data.mean():.3f}, std: {all_3d_data.std():.3f}")

# Normalize the 3D data
all_3d_data = normalize_poses(all_3d_data)

print(" After normalization:")
print(f"3D range: {all_3d_data.min():.3f} to {all_3d_data.max():.3f}")
print(f"3D mean: {all_3d_data.mean():.3f}, std: {all_3d_data.std():.3f}")

# Quick check: typical limb length should be reasonable
sample_limb_length = np.linalg.norm(all_3d_data[0, 0] - all_3d_data[0, 1])
print(f"Sample limb length (hip to RHip): {sample_limb_length:.3f}")
# ============ END NORMALIZATION ============

np.savez(os.path.join(save_path, "train_2d_complete.npz"), positions_2d=all_2d_data)
np.savez(os.path.join(save_path, "train_3d_complete.npz"), positions_3d=all_3d_data)

print(" Preprocessing completed, complete dataset saved in", save_path)
print("Final 2D shape:", all_2d_data.shape)
print("Final 3D shape:", all_3d_data.shape)


train_2d = np.load("train_data/train_2d.npz")['positions_2d']
train_3d = np.load("train_data/train_3d.npz")['positions_3d']

print(" DATA VERIFICATION:")
print(f"2D shape: {train_2d.shape}, range: [{train_2d.min():.3f}, {train_2d.max():.3f}]")
print(f"3D shape: {train_3d.shape}, range: [{train_3d.min():.3f}, {train_3d.max():.3f}]")
print(f"3D mean: {train_3d.mean():.3f}, std: {train_3d.std():.3f}")

# Check if hip joints are at origin (should be [0,0,0])
hip_joints = train_3d[:, 0, :]  # Joint 0 is hip
print(f"Hip joint mean: {hip_joints.mean(axis=0)}")