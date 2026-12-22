"""Pick robust spectrogram peaks: strong local maxima above an adaptive threshold."""

import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter


def find_peaks(spec, neighborhood=(10, 10), bg_size=(41, 101), k=1.5,
               min_freq_bin=5, floor_db=50.0):
    """
    spec:          magnitude spectrogram, shape (n_freq, n_time)
    neighborhood:  (freq_radius, time_radius) for the local-max test
    bg_size:       (freq_bins, time_frames) window for the local background
    k:             a peak must exceed local mean + k * local std
    min_freq_bin:  ignore bins below this (DC / rumble)
    Returns: list of (frame_idx, freq_bin) ints, sorted by frame
    """
    log_spec = 20 * np.log10(spec + 1e-10)

    # Per-bin adaptive threshold
    mean = uniform_filter(log_spec, size=bg_size, mode="nearest")
    sq_mean = uniform_filter(log_spec ** 2, size=bg_size, mode="nearest")
    std = np.sqrt(np.maximum(sq_mean - mean ** 2, 0))
    thresh = mean + k * std

    f_r, t_r = neighborhood
    footprint = np.ones((2 * f_r + 1, 2 * t_r + 1), dtype=bool)
    is_max = maximum_filter(log_spec, footprint=footprint,
                            mode="constant", cval=-np.inf) == log_spec

    mask = (is_max
            & (log_spec > thresh)
            & (log_spec > log_spec.max() - floor_db))
    mask[:min_freq_bin, :] = False

    f_idx, t_idx = np.nonzero(mask)
    order = np.argsort(t_idx, kind="stable")
    return [(int(t), int(f)) for t, f in zip(t_idx[order], f_idx[order])]
