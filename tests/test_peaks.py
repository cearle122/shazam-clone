"""
Peak-picking tests on synthetic audio: pure tones at known FFT bins.

Peaks are (frame_idx, freq_bin) tuples, as fingerprint.py expects.
"""

import numpy as np

from shazam_clone.noise import add_gaussian_noise
from shazam_clone.peaks import find_peaks
from shazam_clone.spectrogram import compute_spectrogram

SR = 8000
N_FFT = 1024      # bin width = SR / N_FFT = 7.8125 Hz
HOP = 512         # frame spacing = HOP / SR = 64 ms


def make_tone_audio(notes, sr=SR, noise_level=0.01, seed=0):
    """
    notes: list of (freq_hz, start_sec, end_sec)
    Returns a mono signal with a sine tone for each note plus a little noise.
    """
    rng = np.random.default_rng(seed)
    total = max(end for _, _, end in notes)
    t = np.arange(int(total * sr)) / sr
    audio = rng.standard_normal(len(t)) * noise_level
    for freq, start, end in notes:
        i0, i1 = int(start * sr), int(end * sr)
        tone = np.sin(2 * np.pi * freq * t[i0:i1])
        r = int(0.02 * sr)                      # 20 ms ramp
        tone[:r] *= np.linspace(0, 1, r)
        tone[-r:] *= np.linspace(1, 0, r)
        audio[i0:i1] += tone
    return audio


def audio_to_peaks(audio):
    spec, _, _ = compute_spectrogram(audio, SR, n_fft=N_FFT, hop_length=HOP)
    return find_peaks(spec), spec


def frames_inside(start_sec, end_sec):
    """Frame indices whose center falls inside [start_sec, end_sec)."""
    first = int(np.ceil((start_sec * SR - N_FFT / 2) / HOP))
    last = int(np.floor((end_sec * SR - N_FFT / 2) / HOP))
    return max(first, 0), last


# Four notes, each at an exact FFT bin (bin = freq * N_FFT / SR)
#   500 Hz -> bin 64, 1000 Hz -> bin 128, 1500 Hz -> bin 192, 2000 Hz -> bin 256
NOTES = [
    (500.0, 0.0, 1.0),
    (1000.0, 1.0, 2.0),
    (1500.0, 2.0, 3.0),
    (2000.0, 3.0, 4.0),
]


def expected_bin(freq_hz):
    return round(freq_hz * N_FFT / SR)


def test_peak_output_format():
    audio = make_tone_audio(NOTES)
    peaks, spec = audio_to_peaks(audio)
    n_freq, n_frames = spec.shape

    assert len(peaks) > 0
    assert all(isinstance(p, tuple) and len(p) == 2 for p in peaks)
    assert all(isinstance(t, int) and isinstance(f, int) for t, f in peaks)

    frames = [t for t, f in peaks]
    assert frames == sorted(frames)                       # sorted by frame
    assert all(0 <= t < n_frames for t, f in peaks)       # frame idx in range
    assert all(0 <= f < n_freq for t, f in peaks)         # freq bin in range


def test_tones_found_at_expected_bins():
    audio = make_tone_audio(NOTES)
    peaks, _ = audio_to_peaks(audio)

    for freq, start, end in NOTES:
        first, last = frames_inside(start, end)
        fbin = expected_bin(freq)
        found = [(t, f) for t, f in peaks
                 if first <= t <= last and abs(f - fbin) <= 1]
        assert found, f"no peak near bin {fbin} between frames {first}-{last}"


def test_tones_still_found_with_noise():
    clean = make_tone_audio(NOTES)
    noisy = add_gaussian_noise(clean, snr_db=10, random_seed=1)
    peaks, _ = audio_to_peaks(noisy)

    for freq, start, end in NOTES:
        first, last = frames_inside(start, end)
        fbin = expected_bin(freq)
        found = [(t, f) for t, f in peaks
                 if first <= t <= last and abs(f - fbin) <= 1]
        assert found, f"note at {freq} Hz lost at 10 dB SNR"


def test_neighborhood_controls_peak_count():
    audio = make_tone_audio(NOTES)
    spec, _, _ = compute_spectrogram(audio, SR, n_fft=N_FFT, hop_length=HOP)

    counts = [len(find_peaks(spec, neighborhood=(r, r))) for r in (2, 5, 10, 20)]

    # bigger neighborhood -> same or fewer peaks
    assert counts == sorted(counts, reverse=True)
