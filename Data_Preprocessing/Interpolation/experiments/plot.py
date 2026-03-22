import sys
sys.path.append("..//implementation")

import math
import numpy as np
import matplotlib.pyplot as plt
from helper.plot_markers import plot_2d
from helper.util import get_keypoints, get_marker_names
from helper.interpolate import interpolate_missing_hybrid
from scipy.ndimage import gaussian_filter1d


# ---------------------------------------------------------------------
#  MAIN ENTRY
# ---------------------------------------------------------------------
def main():
    c3d_file_path = r"C:\Users\z004sp2e\OneDrive - Siemens Healthineers\Desktop\Thesis\Trimmed_Data\P7_Goofypitch.c3d"

    keypoint_index = 1  # Marker index to visualize if single
    diagram = 'multi'   # Options: 'single', 'multi', 'smoothing'

    marker_names = get_marker_names(c3d_file_path)

    match diagram:
        case 'single':
            plot_single(c3d_file_path, marker_names, keypoint_index)
        case 'multi':
            plot_multi(c3d_file_path, marker_names)
        case 'smoothing':
            plot_smoothing(c3d_file_path, marker_names, keypoint_index)
        case _:
            print("❌ Invalid diagram type. Choose from: single, multi, smoothing.")


# ---------------------------------------------------------------------
#  PLOT ONE MARKER'S INTERPOLATION
# ---------------------------------------------------------------------
def plot_single(c3d_file_path, marker_names, keypoint_idx):
    title = f'{marker_names[keypoint_idx]} ({keypoint_idx})'
    x, y, z = get_keypoints(c3d_file_path, keypoint_idx)

    # Introduce artificial NaNs for visualization example (optional)
    # y[100:110] = np.nan

    x_interp, y_interp, z_interp = interpolate_missing_hybrid(x, y, z, marker_names[keypoint_idx])
    missing_indices = np.where(np.isnan(x))[0]

    fig, ax = plt.subplots()
    ax.plot(range(len(y)), y, label='Original (with NaNs)', color='tab:red', linestyle='dashed', alpha=0.6)
    ax.plot(range(len(y_interp)), y_interp, label='Interpolated (Hybrid)', color='tab:blue', linewidth=2)
    if len(missing_indices) > 0:
        ax.scatter(missing_indices, y_interp[missing_indices], color='black', s=15, label='Filled points')

    ax.set_title(title)
    ax.set_xlabel('Frames')
    ax.set_ylabel('Y [mm]')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.show(block=True)


# ---------------------------------------------------------------------
#  GRID PLOT FOR MULTIPLE MARKERS
# ---------------------------------------------------------------------
def plot_multi(c3d_file_path, marker_names):
    n = len(marker_names)
    rows, cols = math.ceil(n / 5), 5
    _, axes = plt.subplots(rows, cols, figsize=(15, rows * 2.5))
    axes = axes.flatten()

    for i in range(n):
        ax = axes[i]
        x, y, z = get_keypoints(c3d_file_path, i)
        x_interp, y_interp, z_interp = interpolate_missing_hybrid(x, y, z, marker_names[i])
        ax.plot(range(len(y_interp)), y_interp, linewidth=1.2, label='Interpolated', color='tab:blue')
        ax.set_title(marker_names[i], fontsize=9)
        ax.grid(alpha=0.3)

    for j in range(i + 1, len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    plt.show(block=True)


# ---------------------------------------------------------------------
#  SMOOTHING COMPARISON VIEW
# ---------------------------------------------------------------------
def plot_smoothing(c3d_file_path, marker_names, keypoint_idx):
    title = f'{marker_names[keypoint_idx]} ({keypoint_idx})'
    x, y, z = get_keypoints(c3d_file_path, keypoint_idx)

    y_smooth = gaussian_filter1d(y, sigma=3)

    fig, ax = plt.subplots()
    ax.plot(range(len(y)), y, label='Original', color='tab:orange', alpha=0.5)
    ax.plot(range(len(y_smooth)), y_smooth, label='Smoothed', color='tab:orange', linestyle='dashed')
    ax.set_title(title)
    ax.set_xlabel('Frames')
    ax.set_ylabel('Y [mm]')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.show(block=True)


# ---------------------------------------------------------------------
#  ENTRY POINT
# ---------------------------------------------------------------------
if __name__ == '__main__':
    main()
