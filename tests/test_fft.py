import numpy as np
import pytest

from shazam_clone.fft import fft


def test_fft_four_samples():
    signal = [1, 2, 3, 4]

    expected = np.fft.fft(signal)
    actual = fft(signal)

    assert np.allclose(actual, expected)

def test_fft_single_element():
    signal = [5]

    expected = np.fft.fft(signal)
    actual = fft(signal)

    assert np.allclose(actual, expected)

def test_fft_eight_samples():
    signal = [1, 2, 3, 4, 5, 6, 7, 8]

    expected = np.fft.fft(signal)
    actual = fft(signal)

    assert np.allclose(actual, expected)

def test_fft_random_signal():
    rng = np.random.default_rng(42)
    signal = rng.random(16)

    expected = np.fft.fft(signal)
    actual = fft(signal)

    assert np.allclose(actual, expected)

def test_fft_empty_input():
    with pytest.raises(ValueError):
        fft([])

@pytest.mark.parametrize("length", [3, 5, 6, 7, 9])
def test_fft_invalid_length(length):
    signal = list(range(length))

    with pytest.raises(ValueError):
        fft(signal)
