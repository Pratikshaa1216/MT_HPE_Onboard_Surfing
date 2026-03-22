import sys

# ---------------------------------------------------------------------
# Add parent implementation directory to Python path
# This allows importing custom helper modules located outside this file.
# ---------------------------------------------------------------------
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
    Iterate over all .c3d files in the input directory and process them.

    Parameters
    ----------
    c3ds_dir : str or Path
        Directory containing raw C3D files.
    out_dir : str or Path
        Directory where processed C3D files will be saved.
    do_plot : bool, optional
        If True, plot processed marker trajectories after saving.
    """
    c3ds_dir = Path(c3ds_dir)
    out_dir = Path(out_dir)

    # Ensure output directory exists
    out_dir.mkdir(parents=True, exist_ok=True)

    for file_name in tqdm(listdir(c3ds_dir)):
        fullpath = Path(join(c3ds_dir, file_name))

        # Skip non-files and non-C3D files
        if not isfile(fullpath) or not file_name.lower().endswith(".c3d"):
            continue

        fix_file(fullpath, out_dir, do_plot)


# =====================================================================
#                  C3D PROCESSING PIPELINE
# =====================================================================
def fix_file(c3d_file_path: Path, out_dir: Path, do_plot=False):
    """
    Process a single C3D file:
    - Load marker trajectories
    - Smooth raw signals
    - Interpolate missing values
    - Validate interpolation quality
    - Clamp and smooth final result
    - Save cleaned file

    Parameters
    ----------
    c3d_file_path : Path
        Path to the input C3D file.
    out_dir : Path
        Output directory.
    do_plot : bool, optional
        If True, plot processed markers.
    """

    outpath = out_dir / f"{c3d_file_path.stem}{c3d_file_path.suffix}"

    # Load file
    c3d = ezc3d.c3d(str(c3d_file_path))

    marker_names = get_marker_names(str(c3d_file_path))
    point_data_old = c3d["data"]["points"]

    # Allocate array for processed data
    point_data = np.empty_like(point_data_old)

    marker_count = len(marker_names)
    print(f"\nProcessing: {c3d_file_path.name} ({marker_count} markers)")

    # -----------------------------------------------------------------
    #               PER-MARKER PROCESSING FUNCTION
    # -----------------------------------------------------------------
    def process_marker(i):
        """
        Process a single marker trajectory.

        Steps:
        1. Extract x, y, z coordinates
        2. Apply pre-smoothing
        3. Interpolate missing values
        4. Validate interpolation quality
        5. Freeze corrupted tail segments

        Returns
        -------
        tuple
            (index, x_processed, y_processed, z_processed)
        """
        marker_name = marker_names[i]

        # Extract trajectory
        x, y, z = get_keypoints(str(c3d_file_path), i)

        # Pre-smoothing to reduce noise before interpolation
        x = gaussian_filter1d(x, sigma=3)
        y = gaussian_filter1d(y, sigma=3)
        z = gaussian_filter1d(z, sigma=3)

        # Interpolate missing values
        x_filled, y_filled, z_filled = interpolate_missing_hybrid(
            x, y, z, marker_name
        )

        # Validate interpolation quality
        check_interpolation_quality(x, x_filled, marker_name)
        check_interpolation_quality(y, y_filled, marker_name)
        check_interpolation_quality(z, z_filled, marker_name)

        # Freeze unreliable tail segments
        x_filled = freeze_tail(x_filled)
        y_filled = freeze_tail(y_filled)
        z_filled = freeze_tail(z_filled)

        # Debug output for pelvis markers
        if marker_name in ["LASI", "RASI"]:
            print(
                f"Final {marker_name}: "
                f"{x_filled[-1]:.2f}, {y_filled[-1]:.2f}, {z_filled[-1]:.2f}"
            )

        return i, x_filled, y_filled, z_filled

    # -----------------------------------------------------------------
    #               PARALLEL EXECUTION
    # -----------------------------------------------------------------
    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(process_marker, range(marker_count)))

    # -----------------------------------------------------------------
    #               RECOMBINE RESULTS
    # -----------------------------------------------------------------
    for i, x, y, z in results:
        point_data[0, i, :] = x
        point_data[1, i, :] = y
        point_data[2, i, :] = z

    # -----------------------------------------------------------------
    #               CLAMP EXTREME VALUES
    # -----------------------------------------------------------------
    print("Clamping coordinate range to ±2000 mm...")
    point_data = np.clip(point_data, -2000, 2000)

    # -----------------------------------------------------------------
    #               FINAL SMOOTHING
    # -----------------------------------------------------------------
    print("Applying final Gaussian smoothing (sigma=2)...")
    for i in range(marker_count):
        point_data[0, i, :] = gaussian_filter1d(point_data[0, i, :], 2)
        point_data[1, i, :] = gaussian_filter1d(point_data[1, i, :], 2)
        point_data[2, i, :] = gaussian_filter1d(point_data[2, i, :], 2)

    # -----------------------------------------------------------------
    #               WRITE OUTPUT
    # -----------------------------------------------------------------
    c3d["data"]["points"] = point_data

    # Keep only valid labels
    c3d["parameters"]["POINT"]["LABELS"]["value"] = (
        c3d["parameters"]["POINT"]["LABELS"]["value"][:marker_count]
    )

    # Remove metadata that may become inconsistent
    del c3d["data"]["meta_points"]["residuals"]
    del c3d["data"]["meta_points"]["camera_masks"]

    c3d.write(str(outpath))
    print(f"Saved: {outpath}")

    # Verify output
    verify_c3d_interpolation(c3d_file_path, outpath)

    if do_plot:
        plot_multi(str(outpath), marker_names)


# =====================================================================
#                  VERIFICATION
# =====================================================================
def verify_c3d_interpolation(original_file, interpolated_file, jump_threshold=5.0):
    """
    Perform basic validation of the processed C3D file.

    Checks:
    - NaN count before and after processing
    - Maximum absolute coordinate value

    Parameters
    ----------
    original_file : Path
        Original file.
    interpolated_file : Path
        Processed file.
    jump_threshold : float
        Reserved for future trajectory jump validation.
    """
    print("\nVerifying output file...")

    c3d_orig = ezc3d.c3d(str(original_file))
    c3d_interp = ezc3d.c3d(str(interpolated_file))

    orig = c3d_orig["data"]["points"]
    interp = c3d_interp["data"]["points"]

    print(f"NaNs before: {np.isnan(orig).sum()} | after: {np.isnan(interp).sum()}")

    max_val = np.nanmax(np.abs(interp))
    if max_val > 2500:
        print(f"Warning: Unphysical value detected ({max_val:.1f} mm)")
    else:
        print("All values within expected range (±2500 mm).")

    print("Verification complete.\n")


# =====================================================================
#                  ENTRY POINT
# =====================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Clean and interpolate C3D marker trajectories."
    )
    parser.add_argument("c3ds_dir", nargs="?", type=str)
    parser.add_argument("out_dir", nargs="?", type=str)
    parser.add_argument("--do_plot", action="store_true")

    args = parser.parse_args()

    # Fallback example paths
    if args.c3ds_dir is None or args.out_dir is None:
        c3ds_dir = r"/path/to/trimmed_data"
        out_dir = r"/path/to/interpolated_data"

        print("Using placeholder paths.")
        print(f"Input: {c3ds_dir}")
        print(f"Output: {out_dir}")
        print("Provide real paths via command line arguments.\n")

        main(c3ds_dir, out_dir, False)
    else:
        main(args.c3ds_dir, args.out_dir, args.do_plot)