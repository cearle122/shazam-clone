import numpy as np
import pytest

from shazam_clone.noise import add_gaussian_noise

sample_audio = np.ones(10000)
random_seed = 67


def test_audio_length():
    noisy_audio = add_gaussian_noise(sample_audio, 10, random_seed)

    assert len(noisy_audio) == len(sample_audio)


def test_noise_added():
    noisy_audio = add_gaussian_noise(sample_audio, 10, random_seed)

    assert not np.array_equal(sample_audio, noisy_audio)


def test_random_seed():
    noisy_audio = add_gaussian_noise(sample_audio, 10, random_seed)
    noisy_audio2 = add_gaussian_noise(sample_audio, 10, random_seed)

    assert np.array_equal(noisy_audio, noisy_audio2)


def test_snr_accuracy():
    snr_db = 10
    noisy_audio = add_gaussian_noise(sample_audio, snr_db, random_seed)

    noise = noisy_audio - sample_audio

    signal_power = np.mean(sample_audio ** 2)
    noise_power = np.mean(noise ** 2)

    actual_snr = 10 * np.log10(signal_power / noise_power)

    assert actual_snr == pytest.approx(snr_db, abs=0.5)


def test_negative_snr():
    noisy_audio = add_gaussian_noise(sample_audio, -5, random_seed)

    assert len(noisy_audio) == len(sample_audio)
    assert not np.array_equal(sample_audio, noisy_audio)


def test_zero_snr():
    noisy_audio = add_gaussian_noise(sample_audio, 0, random_seed)

    assert len(noisy_audio) == len(sample_audio)
    assert not np.array_equal(sample_audio, noisy_audio)


def test_empty_audio():
    with pytest.raises(ValueError):
        add_gaussian_noise([], 10)


def test_invalid_snr():
    with pytest.raises(ValueError):
        add_gaussian_noise(sample_audio, float("inf"))

    with pytest.raises(ValueError):
        add_gaussian_noise(sample_audio, float("-inf"))

    with pytest.raises(ValueError):
        add_gaussian_noise(sample_audio, float("nan"))


def test_silent_audio():
    silent_audio = np.zeros(10000)

    with pytest.raises(ValueError):
        add_gaussian_noise(silent_audio, 10)
