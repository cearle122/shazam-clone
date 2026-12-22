"""Add synthetic noise to audio at a chosen signal-to-noise ratio."""

import math

import numpy as np


def add_gaussian_noise(audio, snr_db, random_seed=None):
    """Return audio plus white Gaussian noise at snr_db decibels SNR."""
    if len(audio) == 0:
        raise ValueError("audio array is empty")
    if not math.isfinite(snr_db):
        raise ValueError("snr_db is not finite")

    audio = np.asarray(audio, dtype=float)
    signal_power = np.mean(audio ** 2)
    if signal_power == 0:
        raise ValueError("signal power is 0")

    noise_power = signal_power / (10 ** (snr_db / 10))
    rng = np.random.default_rng(random_seed)
    return audio + rng.normal(0, math.sqrt(noise_power), audio.shape)
