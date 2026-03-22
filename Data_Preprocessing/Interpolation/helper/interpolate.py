import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator, Rbf
from scipy.ndimage import gaussian_filter1d


# =====================================================================
#  FREEZE ONLY CORRUPTED TAIL (NOT MID-TRIAL)
# =====================================================================
def freeze_tail(values, velocity_threshold=5.0, accel_threshold=3.0,
                min_tail=80, tail_fraction=0.75):
    """
    Freeze only the corrupted end tail of the trajectory.
    Triggered ONLY when:
        - corruption occurs in the LAST 25% of frames
        - AND tail corruption is long enough
    """

    values = values.copy()
    L = len(values)

    v = np.diff(values, prepend=values[0])
    a = np.diff(v, prepend=v[0])

    # Identify abnormal frames
    bad = np.where((np.abs(v) > velocity_threshold) |
                   (np.abs(a) > accel_threshold))[0]

    if len(bad) == 0:
        return values  # trajectory clean

    # Only consider last 25% as "tail"
    tail_region = bad[bad > int(L * tail_fraction)]
    if len(tail_region) == 0:
        return values  # bad motion NOT in tail → do nothing

    tail_start = tail_region[0]

    # Require minimum length of tail corruption
    if (L - tail_start) < min_tail:
        return values  # too short → ignore

    # Freeze corrupted tail
    print(f"   🔧 FreezeTail applied at frame {tail_start}")
    values[tail_start:] = values[tail_start]

    return values


# =====================================================================
#  INTERPOLATION QUALITY CHECK
# =====================================================================
def check_interpolation_quality(original, filled, name, jump_limit=5.0):
    """Evaluate whether interpolation produced smooth realistic motion."""
    if np.isnan(original).sum() == 0:
        return  # skip → no missing data

    diff = np.abs(np.diff(filled))
    max_jump = np.nanmax(diff)

    if max_jump < jump_limit:
        print(f"   ✅ {name}: Smooth interpolation (max jump={max_jump:.2f})")
    else:
        print(f"   ⚠️ {name}: Large interpolation jump (max jump={max_jump:.2f}) — review recommended")


# =====================================================================
#  HYBRID INTERPOLATION (Linear / Cubic / RBF / PCHIP fallback)
# =====================================================================
def interpolate_missing_hybrid(x, y, z, marker_name=""):
    t = np.arange(len(x))
    valid = ~np.isnan(x) & ~np.isnan(y) & ~np.isnan(z)
    missing_ratio = 1 - np.sum(valid) / len(t)

    if np.sum(valid) < 2:
        print(f"⚠️ {marker_name}: too few valid points → skip")
        return x, y, z

    try:
        if missing_ratio < 0.05:
            method = "Linear"
            x_filled = np.interp(t, t[valid], x[valid])
            y_filled = np.interp(t, t[valid], y[valid])
            z_filled = np.interp(t, t[valid], z[valid])

        elif missing_ratio < 0.20:
            method = "CubicSpline"
            csx = CubicSpline(t[valid], x[valid], bc_type='natural')
            csy = CubicSpline(t[valid], y[valid], bc_type='natural')
            csz = CubicSpline(t[valid], z[valid], bc_type='natural')
            x_filled, y_filled, z_filled = csx(t), csy(t), csz(t)

        else:
            method = "RBF"
            try:
                rbf_x = Rbf(t[valid], x[valid], function='multiquadric', smooth=3)
                rbf_y = Rbf(t[valid], y[valid], function='multiquadric', smooth=3)
                rbf_z = Rbf(t[valid], z[valid], function='multiquadric', smooth=3)
                x_filled, y_filled, z_filled = rbf_x(t), rbf_y(t), rbf_z(t)
            except:
                method = "PCHIP Fallback"
                pchipx = PchipInterpolator(t[valid], x[valid])
                pchipy = PchipInterpolator(t[valid], y[valid])
                pchipz = PchipInterpolator(t[valid], z[valid])
                x_filled, y_filled, z_filled = pchipx(t), pchipy(t), pchipz(t)

    except Exception as e:
        print(f"❌ {marker_name}: interpolation failed → Linear fallback ({e})")
        method = "Linear (emergency)"
        x_filled = np.interp(t, t[valid], x[valid])
        y_filled = np.interp(t, t[valid], y[valid])
        z_filled = np.interp(t, t[valid], z[valid])

    print(f"{'🧠' if method!='Linear' else '⚡'} {marker_name}: "
          f"{missing_ratio*100:.1f}% missing → {method}")

    return x_filled, y_filled, z_filled

