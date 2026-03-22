import sys

# Add the parent implementation folder to Python path
# so custom helper modules can be imported.
sys.path.append("..//implementation")

from pathlib import Path
from os import listdir
from os.path import isfile, join
import ezc3d
import numpy as np
from experiments.plot import get_marker_names, get_keypoints, plot_multi
from scipy.ndimage import gaussian_filter1d
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
import argparse
from helper.interpolate import (
    interpolate_missing_hybrid,
    freeze_tail,
    check_interpolation_quality
)

# =====================================================================
#                           MAIN PIPELINE
# =====================================================================
def main(c3ds_dir, out_dir, do_plot=False):
    """
    Iterate through all files in the input directory and process each .c3d file.

    Parameters
    ----------
    c3ds_dir : str or Path
        Directory containing raw C3D files.
    out_dir : str or Path
        Directory where cleaned/interpolated C3D files will be saved.
    do_plot : bool, optional
        If True, plot processed markers after saving.
    """
    c3ds_dir = Path(c3ds_dir)
    out_dir = Path(out_dir)

    # Create output directory if it does not already exist
    out_dir.mkdir(parents=True, exist_ok=True)

    for f in tqdm(listdir(c3ds_dir)):
        fullpath = Path(join(c3ds_dir, f))

        # Skip anything that is not a file or not a .c3d file
        if not isfile(fullpath) or not f.lower().endswith(".c3d"):
            continue

        # Process one C3D file at a time
        fix_file(fullpath, out_dir, do_plot)


# =====================================================================
#                  C3D PROCESSING PIPELINE
# =====================================================================
def fix_file(c3d_file_path: Path, out_dir: Path, do_plot=False):
    """
    Load one C3D file, clean all marker trajectories, interpolate missing data,
    smooth the result, and save the cleaned file.

    Parameters
    ----------
    c3d_file_path : Path
        Input C3D file path.
    out_dir : Path
        Output directory for cleaned C3D.
    do_plot : bool, optional
        If True, visualise the processed markers.
    """

    # Construct output path with same filename in the output directory
    outpath = out_dir / f"{c3d_file_path.stem}{c3d_file_path.suffix}"

    # Load C3D file
    c3d = ezc3d.c3d(str(c3d_file_path))

    # Read marker names and original point data
    marker_names = get_marker_names(str(c3d_file_path))
    point_data_old = c3d["data"]["points"]

    # Create empty array with same shape as original data
    # This will store cleaned x/y/z trajectories
    point_data = np.empty_like(point_data_old)

    # Number of markers in current file
    marker_count = len(marker_names)

    print(f"\nProcessing: {c3d_file_path.name} ({marker_count} markers)")

    # -----------------------------------------------------------------
    #           PROCESS SINGLE MARKER
    # -----------------------------------------------------------------
    def process_marker(i):
        """
        Process one marker trajectory:
        1. Load x, y, z coordinates
        2. Pre-smooth the signal
        3. Interpolate missing values
        4. Check interpolation quality
        5. Freeze corrupted tail if needed

        Returns
        -------
        tuple
            (marker_index, x_filled, y_filled, z_filled)
        """
        marker_name = marker_names[i]

        # Get x, y, z trajectory for the i-th marker
        x, y, z = get_keypoints(str(c3d_file_path), i)

        # Apply Gaussian smoothing before interpolation
        # to reduce noise and make interpolation more stable
        x = gaussian_filter1d(x, 3)
        y = gaussian_filter1d(y, 3)
        z = gaussian_filter1d(z, 3)

        # Interpolate missing marker samples using custom hybrid method
        x_filled, y_filled, z_filled = interpolate_missing_hybrid(
            x, y, z, marker_name
        )

        # Compare original vs interpolated trajectories and report issues
        check_interpolation_quality(x, x_filled, marker_name)
        check_interpolation_quality(y, y_filled, marker_name)
        check_interpolation_quality(z, z_filled, marker_name)

        # Freeze only the corrupted tail so clean trajectories remain unchanged
        x_filled = freeze_tail(x_filled)
        y_filled = freeze_tail(y_filled)
        z_filled = freeze_tail(z_filled)

        # Print debug values for pelvis markers
        if marker_name in ["LASI", "RASI"]:
            print(
                f"Final {marker_name}: "
                f"{x_filled[-1]:.2f}, {y_filled[-1]:.2f}, {z_filled[-1]:.2f}"
            )

        return i, x_filled, y_filled, z_filled

    # -----------------------------------------------------------------
    #               PARALLEL PROCESSING
    # -----------------------------------------------------------------
    # Process all markers in parallel to speed up the pipeline
    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(process_marker, range(marker_count)))

    # -----------------------------------------------------------------
    #               RECOMBINE MARKERS
    # -----------------------------------------------------------------
    # Place processed x, y, z back into the point_data array
    for i, x, y, z in results:
        point_data[0, i, :] = x
        point_data[1, i, :] = y
        point_data[2, i, :] = z

    # -----------------------------------------------------------------
    #               CLAMP EXTREME VALUES
    # -----------------------------------------------------------------
    # Limit coordinates to a physically reasonable range
    # to avoid extreme outliers or broken interpolation results
    print("Clamping unrealistic coordinate ranges...")
    point_data = np.clip(point_data, -2000, +2000)

    # -----------------------------------------------------------------
    #               FINAL SMOOTHING
    # -----------------------------------------------------------------
    # Apply one more light Gaussian smoothing pass
    # after interpolation and recombination
    print("Final smoothing (Gaussian sigma=2)...")
    for i in range(marker_count):
        point_data[0, i, :] = gaussian_filter1d(point_data[0, i, :], 2)
        point_data[1, i, :] = gaussian_filter1d(point_data[1, i, :], 2)
        point_data[2, i, :] = gaussian_filter1d(point_data[2, i, :], 2)

    # -----------------------------------------------------------------
    #               WRITE OUTPUT C3D
    # -----------------------------------------------------------------
    # Replace original point data with cleaned data
    c3d["data"]["points"] = point_data

    # Keep only labels that correspond to used markers
    c3d["parameters"]["POINT"]["LABELS"]["value"] = (
        c3d["parameters"]["POINT"]["LABELS"]["value"][:marker_count]
    )

    # Remove metadata fields that may become inconsistent after editing
    del c3d["data"]["meta_points"]["residuals"]
    del c3d["data"]["meta_points"]["camera_masks"]

    # Save cleaned C3D file
    c3d.write(str(outpath))
    print(f"Saved cleaned file: {outpath}")

    # Verify saved file for NaNs and unrealistic values
    verify_c3d_interpolation(c3d_file_path, outpath)

    # Optionally plot marker trajectories
    if do_plot:
        plot_multi(str(outpath), marker_names)


# =====================================================================
#                  VERIFICATION LOGIC
# =====================================================================
def verify_c3d_interpolation(original_file, interpolated_file, jump_threshold=5.0):
    """
    Verify the output C3D file after interpolation.

    Checks:
    - Number of NaNs before and after
    - Maximum absolute coordinate value
    - Basic sanity check of written file

    Parameters
    ----------
    original_file : str or Path
        Original raw C3D file.
    interpolated_file : str or Path
        Cleaned/interpolated C3D file.
    jump_threshold : float, optional
        Reserved for future jump-based validation.
    """
    print(f"\nVerifying:")
    print(f"   Original:     {original_file}")
    print(f"   Interpolated: {interpolated_file}")

    # Load both original and interpolated files
    c3d_orig = ezc3d.c3d(str(original_file))
    c3d_interp = ezc3d.c3d(str(interpolated_file))

    # Extract point arrays
    orig = c3d_orig["data"]["points"]
    interp = c3d_interp["data"]["points"]

    # Compare NaN counts before and after interpolation
    print(f"NaNs before: {np.isnan(orig).sum()} | after: {np.isnan(interp).sum()}")

    # Check if interpolated values exceed expected physical range
    mv = np.nanmax(np.abs(interp))
    if mv > 2500:
        print(f"Warning: Unphysical value detected ({mv:.1f})")
    else:
        print("All values within ±2500 mm.")

    print("File verified.\n")


# =====================================================================
#                  MAIN ENTRY
# =====================================================================
if __name__ == "__main__":
    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description="Clean and interpolate C3D marker trajectories."
    )
    parser.add_argument(
        "c3ds_dir",
        nargs="?",
        type=str,
        help="Path to folder containing input .c3d files"
    )
    parser.add_argument(
        "out_dir",
        nargs="?",
        type=str,
        help="Path to folder where cleaned .c3d files will be saved"
    )
    parser.add_argument(
        "--do_plot",
        action="store_true",
        help="Plot processed marker trajectories after saving"
    )
    args = parser.parse_args()

    # Use example placeholder paths if no arguments are provided.
    # Replace these with real paths locally, or pass them via command line.
    if args.c3ds_dir is None or args.out_dir is None:
        c3ds_dir = r"/path/to/trimmed_data"
        out_dir = r"/path/to/interpolated_data"

        print("Using example placeholder paths.")
        print(f"Input: {c3ds_dir}")
        print(f"Output: {out_dir}")
        print("Replace these paths with your local directories or pass them as arguments.\n")

        main(c3ds_dir, out_dir, False)
    else:
        main(args.c3ds_dir, args.out_dir, args.do_plot)