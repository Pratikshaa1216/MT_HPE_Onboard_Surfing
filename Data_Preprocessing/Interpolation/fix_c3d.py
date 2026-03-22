import sys
from pathlib import Path
from os import listdir
from os.path import isfile, join
from concurrent.futures import ThreadPoolExecutor
import argparse

import ezc3d
import numpy as np
from scipy.ndimage import gaussian_filter1d
from tqdm import tqdm

# Add parent implementation directory to Python path
sys.path.append("..//implementation")

from experiments.plot import get_marker_names, get_keypoints, plot_multi
from helper.interpolate import (
    interpolate_missing_hybrid,
    freeze_tail,
    check_interpolation_quality,
)


# Main pipeline
def main(c3ds_dir, out_dir, do_plot=False):
    c3ds_dir = Path(c3ds_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for file_name in tqdm(listdir(c3ds_dir)):
        fullpath = Path(join(c3ds_dir, file_name))

        if not isfile(fullpath) or not file_name.lower().endswith(".c3d"):
            continue

        fix_file(fullpath, out_dir, do_plot)


# Process a single file
def fix_file(c3d_file_path: Path, out_dir: Path, do_plot=False):
    outpath = out_dir / f"{c3d_file_path.stem}{c3d_file_path.suffix}"

    c3d = ezc3d.c3d(str(c3d_file_path))
    marker_names = get_marker_names(str(c3d_file_path))
    point_data_old = c3d["data"]["points"]

    point_data = np.empty_like(point_data_old)
    marker_count = len(marker_names)

    print(f"\nProcessing: {c3d_file_path.name} ({marker_count} markers)")

    # Process one marker
    def process_marker(i):
        marker_name = marker_names[i]

        x, y, z = get_keypoints(str(c3d_file_path), i)

        x = gaussian_filter1d(x, sigma=3)
        y = gaussian_filter1d(y, sigma=3)
        z = gaussian_filter1d(z, sigma=3)

        x_filled, y_filled, z_filled = interpolate_missing_hybrid(
            x, y, z, marker_name
        )

        check_interpolation_quality(x, x_filled, marker_name)
        check_interpolation_quality(y, y_filled, marker_name)
        check_interpolation_quality(z, z_filled, marker_name)

        x_filled = freeze_tail(x_filled)
        y_filled = freeze_tail(y_filled)
        z_filled = freeze_tail(z_filled)

        if marker_name in ["LASI", "RASI"]:
            print(
                f"{marker_name}: "
                f"{x_filled[-1]:.2f}, {y_filled[-1]:.2f}, {z_filled[-1]:.2f}"
            )

        return i, x_filled, y_filled, z_filled

    # Run in parallel
    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(process_marker, range(marker_count)))

    # Recombine results
    for i, x, y, z in results:
        point_data[0, i, :] = x
        point_data[1, i, :] = y
        point_data[2, i, :] = z

    # Clamp values
    print("Clamping to ±2000 mm...")
    point_data = np.clip(point_data, -2000, 2000)

    # Final smoothing
    print("Final smoothing...")
    for i in range(marker_count):
        for axis in range(3):
            point_data[axis, i, :] = gaussian_filter1d(
                point_data[axis, i, :], sigma=2
            )

    # Save file
    c3d["data"]["points"] = point_data

    c3d["parameters"]["POINT"]["LABELS"]["value"] = (
        c3d["parameters"]["POINT"]["LABELS"]["value"][:marker_count]
    )

    del c3d["data"]["meta_points"]["residuals"]
    del c3d["data"]["meta_points"]["camera_masks"]

    c3d.write(str(outpath))
    print(f"Saved: {outpath}")

    verify_c3d_interpolation(c3d_file_path, outpath)

    if do_plot:
        plot_multi(str(outpath), marker_names)


# Verification
def verify_c3d_interpolation(original_file, interpolated_file):
    print("\nVerifying output...")

    c3d_orig = ezc3d.c3d(str(original_file))
    c3d_interp = ezc3d.c3d(str(interpolated_file))

    orig = c3d_orig["data"]["points"]
    interp = c3d_interp["data"]["points"]

    print(f"NaNs before: {np.isnan(orig).sum()} | after: {np.isnan(interp).sum()}")

    max_val = np.nanmax(np.abs(interp))
    if max_val > 2500:
        print(f"Warning: {max_val:.1f} mm exceeds expected range")
    else:
        print("Values within range")

    print("Done\n")


# Entry point
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Clean and interpolate C3D marker trajectories."
    )
    parser.add_argument("c3ds_dir", nargs="?", type=str)
    parser.add_argument("out_dir", nargs="?", type=str)
    parser.add_argument("--do_plot", action="store_true")

    args = parser.parse_args()

    if args.c3ds_dir is None or args.out_dir is None:
        c3ds_dir = r"/path/to/trimmed_data"
        out_dir = r"/path/to/interpolated_data"

        print("Using placeholder paths.")
        print(f"Input: {c3ds_dir}")
        print(f"Output: {out_dir}\n")

        main(c3ds_dir, out_dir, False)
    else:
        main(args.c3ds_dir, args.out_dir, args.do_plot)