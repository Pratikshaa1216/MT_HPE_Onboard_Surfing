import sys
sys.path.append("..//implementation")

import math
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

from helper.plot_markers import plot_2d
from helper.util import get_keypoints, get_marker_names
from helper.interpolate import interpolate_missing_hybrid


def main():
    c3d_file_path = "P7_Goofypitch.c3d"  # file name

    keypoint_index = 1
    diagram = "multi"  # 'single', 'multi', 'smoothing'

    marker_names = get_marker_names(c3d_file_path)

    if diagram == "single":
        plot_single(c3d_file_path, marker_names, keypoint_index)
    elif diagram == "multi":
        plot_multi(c3d_file_path, marker_names)
    elif diagram == "smoothing":
        plot_smoothing(c3d_file_path, marker_names, keypoint_index)
    else:
        print("Invalid diagram type")


def plot_single(c3d_file_path, marker_names, idx):
    x, y, z = get_keypoints(c3d_file_path, idx)

    x_i, y_i, z_i = interpolate_missing_hybrid(x, y, z, marker_names[idx])
    missing = np.where(np.isnan(x))[0]

    plt.figure()
    plt.plot(y, label="original", linestyle="dashed", alpha=0.6)
    plt.plot(y_i, label="interpolated", linewidth=2)

    if len(missing) > 0:
        plt.scatter(missing, y_i[missing], s=15)

    plt.title(marker_names[idx])
    plt.xlabel("Frames")
    plt.ylabel("Y")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()


def plot_multi(c3d_file_path, marker_names):
    n = len(marker_names)
    rows, cols = math.ceil(n / 5), 5

    fig, axes = plt.subplots(rows, cols, figsize=(15, rows * 2.5))
    axes = axes.flatten()

    for i in range(n):
        x, y, z = get_keypoints(c3d_file_path, i)
        _, y_i, _ = interpolate_missing_hybrid(x, y, z, marker_names[i])

        axes[i].plot(y_i, linewidth=1.2)
        axes[i].set_title(marker_names[i], fontsize=9)
        axes[i].grid(alpha=0.3)

    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    plt.show()


def plot_smoothing(c3d_file_path, marker_names, idx):
    x, y, z = get_keypoints(c3d_file_path, idx)
    y_smooth = gaussian_filter1d(y, sigma=3)

    plt.figure()
    plt.plot(y, label="original", alpha=0.5)
    plt.plot(y_smooth, label="smoothed", linestyle="dashed")
    plt.title(marker_names[idx])
    plt.xlabel("Frames")
    plt.ylabel("Y")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()


if __name__ == "__main__":
    main()