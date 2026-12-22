"""Short-time Fourier transform magnitudes."""

import numpy as np

from shazam_clone.fft import fft


def split_into_frames(audio, n_fft=2048, hop_length=512):
    """Split audio into overlapping frames, dropping any incomplete last frame."""
    return [
        audio[start:start + n_fft]
        for start in range(0, len(audio) - n_fft + 1, hop_length)
    ]


def compute_spectrogram(audio, sample_rate, n_fft=2048, hop_length=512, fft_func=fft):
    """
    Compute the magnitude spectrogram of a mono signal.

    Returns (spectrogram, frequencies, times). The spectrogram has shape
    (n_fft // 2 + 1, frames), frequencies are in Hz, and times are in seconds.
    `fft_func` can be swapped for a faster FFT such as numpy.fft.fft.
    """
    audio = np.asarray(audio)

    if audio.ndim != 1:
        raise ValueError("Audio must be a 1D mono signal")
    if not isinstance(n_fft, (int, np.integer)) or n_fft < 2 or (n_fft & (n_fft - 1)) != 0:
        raise ValueError("n_fft must be a power of two greater than 1")
    if not isinstance(hop_length, (int, np.integer)) or hop_length <= 0:
        raise ValueError("hop_length must be a positive integer")
    if not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("sample_rate must be positive and finite")
    if len(audio) < n_fft:
        raise ValueError("Audio must contain at least n_fft samples")

    # A Hann window reduces spectral leakage at the frame edges
    window = np.hanning(n_fft)
    num_bins = n_fft // 2 + 1

    # Real input has a symmetric spectrum, so keep only non-negative frequencies
    spectra = [
        np.abs(fft_func(frame * window))[:num_bins]
        for frame in split_into_frames(audio, n_fft, hop_length)
    ]
    spectrogram = np.array(spectra).T

    frequencies = np.arange(num_bins) * sample_rate / n_fft
    times = np.arange(spectrogram.shape[1]) * hop_length / sample_rate
    return spectrogram, frequencies, times
