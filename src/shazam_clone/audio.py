"""Shared audio front end: find files, load them, and turn samples into peaks."""

from pathlib import Path

import librosa
import numpy as np

from shazam_clone.fft import fft
from shazam_clone.peaks import find_peaks
from shazam_clone.spectrogram import compute_spectrogram

AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".ogg", ".m4a"}
SAMPLE_RATE = 22050
N_FFT = 2048
HOP_LENGTH = 512

# Both backends give identical peaks (see experiments/compare_fft_backends.py).
# NumPy's compiled FFT is used where the pure-Python one would be too slow.
FFT_BACKENDS = {"custom": fft, "numpy": np.fft.fft}


def find_audio_files(directory, limit=None):
    """Return supported audio files under a directory, in stable sorted order."""
    files = sorted(
        path for path in Path(directory).rglob("*")
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
    )
    return files[:limit]


def load_mono(path, sample_rate=SAMPLE_RATE):
    """Load an audio file as mono samples at the requested sample rate."""
    audio, _ = librosa.load(path, sr=sample_rate, mono=True)
    return audio


def load_songs(paths, sample_rate=SAMPLE_RATE):
    """
    Load files into {file stem: samples}, skipping any that cannot be decoded
    (a few FMA tracks are corrupted).

    Returns (songs, skipped), where skipped is a list of (filename, error).
    """
    songs = {}
    skipped = []
    for path in paths:
        try:
            songs[path.stem] = load_mono(path, sample_rate)
        except Exception as error:
            skipped.append((path.name, str(error)))
    return songs, skipped


def audio_to_peaks(
    audio,
    sample_rate=SAMPLE_RATE,
    n_fft=N_FFT,
    hop_length=HOP_LENGTH,
    fft_backend="custom",
):
    """Convert mono samples to a list of (frame, frequency bin) peaks."""
    spectrogram, _, _ = compute_spectrogram(
        audio,
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        fft_func=FFT_BACKENDS[fft_backend],
    )
    return find_peaks(spectrogram)
