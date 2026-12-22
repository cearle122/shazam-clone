"""Cut random query clips from longer recordings."""

import random


def generate_snippet(audio, sample_rate, duration, random_seed=None):
    """Return (clip, start_index) for a random clip of `duration` seconds."""
    if sample_rate <= 0 or duration <= 0:
        raise ValueError("sample rate and duration must be positive")

    snippet_length = int(sample_rate * duration)
    if snippet_length <= 0 or snippet_length > len(audio):
        raise ValueError("snippet must be non-empty and no longer than the audio")

    start_idx = random.Random(random_seed).randint(0, len(audio) - snippet_length)
    return audio[start_idx:start_idx + snippet_length], start_idx
