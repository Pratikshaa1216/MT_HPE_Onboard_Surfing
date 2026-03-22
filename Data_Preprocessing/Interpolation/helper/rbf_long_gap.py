import numpy as np
from scipy.interpolate import Rbf
from scipy.signal import savgol_filter

def interpolate_rbf_long_gap(t, values, gap_mask, window=250):

    result = values.copy()

    # get gap start and end
    idx = np.where(gap_mask)[0]
    g0, g1 = idx[0], idx[-1]

    # local window around gap
    left_start   = max(0, g0 - window)
    right_end    = min(len(values)-1, g1 + window)

    mask_train = ~gap_mask & (np.arange(len(values)) >= left_start) & (np.arange(len(values)) <= right_end)

    t_train = t[mask_train]
    v_train = values[mask_train]

    # RBF interpolation with stabilizers
    rbf = Rbf(t_train, v_train, function='multiquadric', smooth=5.0, epsilon=30)

    # fill gap
    t_gap = t[gap_mask]
    result[gap_mask] = rbf(t_gap)

    # smooth final signal
    result = savgol_filter(result, window_length=31, polyorder=3)

    return result
