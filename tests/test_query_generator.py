import pytest

from shazam_clone.query_generator import generate_snippet

sample_audio = list(range(100))
sample_rate = 10

def test_snippet_length():
    duration = 3
    snippet, start_idx = generate_snippet(sample_audio, sample_rate, duration)

    assert len(snippet) == 30 #sample rate * duration


def test_snippet_contents():
    duration = 3
    snippet, start_idx = generate_snippet(sample_audio, sample_rate, duration)

    assert sample_audio[start_idx : start_idx + (duration*sample_rate)] == snippet


def test_random_seed():
    duration = 3
    random_seed = 67

    snippet, start_idx = generate_snippet(
        sample_audio, sample_rate, duration, random_seed=random_seed
    )

    snippet2, start_idx2 = generate_snippet(
        sample_audio, sample_rate, duration, random_seed=random_seed
    )

    assert snippet == snippet2
    assert start_idx == start_idx2


def test_bad_sample_rate():
    duration = 3
    sample_rate = 0

    with pytest.raises(ValueError):
        generate_snippet(sample_audio, sample_rate, duration)


def test_bad_duration():
    duration = 0

    with pytest.raises(ValueError):
        generate_snippet(sample_audio, sample_rate, duration)


def test_snippet_too_long():
    duration = 11

    with pytest.raises(ValueError):
        generate_snippet(sample_audio, sample_rate, duration)


def test_full_length_snippet():
    duration = 10

    snippet, start_idx = generate_snippet(sample_audio, sample_rate, duration)

    assert snippet == sample_audio
    assert start_idx == 0


def test_empty_audio():
    duration = 3
    sample_audio = []

    with pytest.raises(ValueError):
        generate_snippet(sample_audio, sample_rate, duration)


def test_zero_sample_length():
    duration = 0.01

    with pytest.raises(ValueError):
        generate_snippet(sample_audio, sample_rate, duration)
