import numpy as np
import pytest

from shazam_clone.spectrogram import compute_spectrogram


def test_spectrogram_shape():
    audio = np.arange(12, dtype=float)

    spectrogram, frequencies, times = compute_spectrogram(
        audio,
        sample_rate=8000,
        n_fft=4,
        hop_length=2
    )

    assert spectrogram.shape == (3, 5)
    assert len(frequencies) == 3
    assert len(times) == 5

def test_spectrogram_sine_wave():
    sample_rate = 8192
    frequency = 440
    duration = 1.0

    t = np.arange(int(sample_rate * duration)) / sample_rate
    audio = np.sin(2 * np.pi * frequency * t)

    spectrogram, frequencies, times = compute_spectrogram(
        audio,
        sample_rate=sample_rate,
        n_fft=1024,
        hop_length=256
    )
    first_frame = spectrogram[:, 0]
    peak_bin = np.argmax(first_frame)
    detected_frequency = frequencies[peak_bin]

    peak_bins = np.argmax(spectrogram, axis=0)
    detected_frequencies = frequencies[peak_bins]
    
    assert peak_bin == 55
    assert np.isclose(detected_frequency, frequency)
    assert np.allclose(detected_frequencies, frequency)

def test_spectrogram_short_audio():
    audio = np.zeros(100)

    with pytest.raises(ValueError):
        compute_spectrogram(
            audio,
            sample_rate=8000,
            n_fft=1024,
            hop_length=256
        )

@pytest.mark.parametrize(
    "n_fft, hop_length, sample_rate",
    [
        (0, 256, 8000),
        (1000, 256, 8000),
        (1024, 0, 8000),
        (1024, -1, 8000),
        (1024, 256, 0),
        (1024, 256, -8000),
    ]
)
def test_spectrogram_invalid_parameters(n_fft, hop_length, sample_rate):
    audio = np.zeros(2048)

    with pytest.raises(ValueError):
        compute_spectrogram(
            audio,
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length
        )

def test_spectrogram_stereo_audio():
    audio = np.zeros((2048, 2))

    with pytest.raises(ValueError):
        compute_spectrogram(
            audio,
            sample_rate=8000,
            n_fft=1024,
            hop_length=256
        )
