"""End-to-end tests: audio in, song and start time out."""

import numpy as np
import pytest

from shazam_clone.audio import HOP_LENGTH, SAMPLE_RATE, audio_to_peaks, find_audio_files
from shazam_clone.fingerprint import build_database, generate_hashes
from shazam_clone.matcher import match_with_offsets
from shazam_clone.noise import add_gaussian_noise


def make_song(seed, seconds=6):
    """Decaying notes with harmonics. Pitches are continuous, so no section repeats."""
    rng = np.random.default_rng(seed)
    notes = []
    while sum(len(note) for note in notes) < seconds * SAMPLE_RATE:
        t = np.arange(int(SAMPLE_RATE * rng.uniform(0.15, 0.5))) / SAMPLE_RATE
        pitch = rng.uniform(110, 880)
        tone = sum(np.sin(2 * np.pi * pitch * k * t) / k for k in range(1, 8))
        notes.append(tone * np.exp(-4 * t) + rng.normal(0, 0.01, len(t)))
    return np.concatenate(notes)[:seconds * SAMPLE_RATE]


@pytest.fixture(scope="module")
def songs():
    return {f"song_{seed}": make_song(seed) for seed in range(5)}


@pytest.fixture(scope="module")
def database(songs):
    return build_database({
        song_id: audio_to_peaks(audio, fft_backend="numpy")
        for song_id, audio in songs.items()
    })


# These sparse synthetic songs lose peaks to noise much sooner than real music does,
# so the noise here is mild. Accuracy on real music is in experiments/results/accuracy.
@pytest.mark.parametrize("snr_db", [None, 30])
def test_identifies_clip_and_start_time(songs, database, snr_db):
    start_frame = 60
    start = start_frame * HOP_LENGTH

    for song_id, audio in songs.items():
        clip = audio[start:start + 3 * SAMPLE_RATE]
        if snr_db is not None:
            clip = add_gaussian_noise(clip, snr_db, random_seed=0)

        query = generate_hashes(audio_to_peaks(clip, fft_backend="numpy"))
        match = match_with_offsets(query, database)

        assert match is not None
        assert match[:2] == (song_id, start_frame)


def test_fft_backends_give_identical_peaks(songs):
    clip = songs["song_0"][:SAMPLE_RATE]

    assert audio_to_peaks(clip, fft_backend="custom") == audio_to_peaks(
        clip, fft_backend="numpy"
    )


def test_find_audio_files_filters_sorts_and_limits(tmp_path):
    (tmp_path / "nested").mkdir()
    for name in ("b.mp3", "nested/c.WAV", "a.flac", "notes.txt"):
        (tmp_path / name).touch()

    names = [path.name for path in find_audio_files(tmp_path)]

    assert names == ["a.flac", "b.mp3", "c.WAV"]
    assert len(find_audio_files(tmp_path, limit=2)) == 2
