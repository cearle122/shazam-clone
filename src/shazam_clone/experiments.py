"""Run identification experiments over clip lengths, noise levels, and matchers."""

import random
import time

from shazam_clone.evaluation import (
    calculate_accuracy,
    calculate_average_runtime,
    calculate_median_runtime,
    calculate_offset_metrics,
)
from shazam_clone.matcher import match_with_offsets, match_without_offsets
from shazam_clone.noise import add_gaussian_noise

DEFAULT_DURATIONS = (2, 5, 10)
DEFAULT_SNR_LEVELS = (None, 10, 0, -5)
DEFAULT_FINGERPRINT_MODES = ("pair",)
DEFAULT_MATCHING_MODES = ("raw", "offset")


def _validate_positive_integer(value, name):
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def generate_query_manifest(
    songs,
    sample_rate,
    duration,
    num_queries,
    hop_size,
    random_seed=None,
):
    """
    Choose random (song, start) queries aligned to the spectrogram frame grid.

    The same seed gives the same queries and noise, so every noise level and
    matching mode is tested on identical clips.
    """
    if not songs:
        raise ValueError("no songs provided")
    if sample_rate <= 0 or duration <= 0:
        raise ValueError("sample rate and duration must be positive")
    _validate_positive_integer(num_queries, "number of queries")
    _validate_positive_integer(hop_size, "hop size")

    snippet_length = int(sample_rate * duration)
    if snippet_length <= 0:
        raise ValueError("snippet length must be positive")

    eligible_song_ids = sorted(
        song_id
        for song_id, audio in songs.items()
        if len(audio) >= snippet_length
    )
    if not eligible_song_ids:
        raise ValueError(f"no songs are long enough for a {duration}-second query")

    selection_rng = random.Random(random_seed)
    noise_rng = random.Random(random_seed)
    manifest = []

    for query_index in range(num_queries):
        song_id = selection_rng.choice(eligible_song_ids)
        audio = songs[song_id]
        max_start_frame = (len(audio) - snippet_length) // hop_size
        start_fraction = selection_rng.random()
        start_frame = int(start_fraction * (max_start_frame + 1))
        start_frame = min(start_frame, max_start_frame)
        start_idx = start_frame * hop_size

        manifest.append({
            "query_index": query_index,
            "song_id": song_id,
            "duration": duration,
            "start_idx": start_idx,
            "start_frame": start_frame,
            "snippet_length": snippet_length,
            "noise_seed": noise_rng.randrange(2**32),
        })

    return manifest


def materialize_queries(songs, manifest, snr_db=None):
    """Cut the audio for each query, adding noise when snr_db is given."""
    queries = []

    for entry in manifest:
        start_idx = entry["start_idx"]
        end_idx = start_idx + entry["snippet_length"]
        snippet = songs[entry["song_id"]][start_idx:end_idx]

        if len(snippet) != entry["snippet_length"]:
            raise ValueError("query manifest extends beyond its source song")
        if snr_db is not None:
            snippet = add_gaussian_noise(
                snippet,
                snr_db,
                random_seed=entry["noise_seed"],
            )

        queries.append({
            **entry,
            "audio": snippet,
            "snr_db": snr_db,
        })

    return queries


def generate_queries(
    songs,
    sample_rate,
    duration,
    snr_db,
    num_queries,
    random_seed=None,
    hop_size=1,
):
    """Choose queries and cut their audio in one step."""
    manifest = generate_query_manifest(
        songs,
        sample_rate,
        duration,
        num_queries,
        hop_size,
        random_seed,
    )
    return materialize_queries(songs, manifest, snr_db)


def run_experiment(
    queries,
    db,
    fingerprint_func,
    use_offsets,
    hop_size,
    configuration=None,
):
    """Identify every query with one matcher; return metrics and per-query results."""
    _validate_positive_integer(hop_size, "hop size")
    if not callable(fingerprint_func):
        raise TypeError("fingerprint function must be callable")

    results = []
    matching_mode = "offset" if use_offsets else "raw"
    configuration = dict(configuration or {})

    for query in queries:
        start_idx = query["start_idx"]
        if start_idx % hop_size != 0:
            raise ValueError("query start sample must be aligned to the hop size")
        expected_offset = query.get("start_frame", start_idx // hop_size)
        if expected_offset != start_idx // hop_size:
            raise ValueError("query start frame does not match its start sample")

        total_start = time.perf_counter()
        fingerprint_start = time.perf_counter()
        fingerprints = fingerprint_func(query["audio"])
        fingerprint_runtime = time.perf_counter() - fingerprint_start

        predicted_song = None
        predicted_offset = None
        match_score = None

        matching_start = time.perf_counter()
        if use_offsets:
            match = match_with_offsets(fingerprints, db)
            if match is not None:
                predicted_song, predicted_offset, match_score = match
        else:
            match = match_without_offsets(fingerprints, db)
            if match is not None:
                predicted_song, match_score = match
        matching_runtime = time.perf_counter() - matching_start
        total_runtime = time.perf_counter() - total_start

        results.append({
            **configuration,
            "query_index": query.get("query_index"),
            "actual_song": query["song_id"],
            "predicted_song": predicted_song,
            "start_idx": start_idx,
            "expected_offset": expected_offset,
            "predicted_offset": predicted_offset,
            "offset_error": None,
            "matching_mode": matching_mode,
            "snr_db": query.get("snr_db"),
            "duration": query.get("duration"),
            "noise_seed": query.get("noise_seed"),
            "match_score": match_score,
            "fingerprint_count": len(fingerprints),
            "fingerprint_runtime": fingerprint_runtime,
            "matching_runtime": matching_runtime,
            "runtime": total_runtime,
        })

    offset_metrics = (
        calculate_offset_metrics(results)
        if use_offsets
        else {
            "average_offset_error": None,
            "offset_eligible_count": 0,
            "offset_eligible_rate": None,
        }
    )

    return {
        **configuration,
        "matching_mode": matching_mode,
        "num_queries": len(results),
        "accuracy": calculate_accuracy(results),
        "average_runtime": calculate_average_runtime(results),
        "median_runtime": calculate_median_runtime(results),
        "average_fingerprint_runtime": calculate_average_runtime(
            results, "fingerprint_runtime"
        ),
        "average_matching_runtime": calculate_average_runtime(
            results, "matching_runtime"
        ),
        **offset_metrics,
        "results": results,
    }


def _validate_modes(requested_modes, available, kind):
    unknown = [mode for mode in requested_modes if mode not in available]
    if unknown:
        raise ValueError(
            f"missing {kind} support for: {', '.join(map(str, unknown))}"
        )


def run_all_experiments(
    songs,
    sample_rate,
    num_queries,
    hop_size,
    fingerprint_functions,
    databases,
    durations=DEFAULT_DURATIONS,
    snr_levels=DEFAULT_SNR_LEVELS,
    fingerprint_modes=DEFAULT_FINGERPRINT_MODES,
    matching_modes=DEFAULT_MATCHING_MODES,
    random_seed=None,
):
    """Run every combination of duration, noise, fingerprint, and matching mode."""
    if not durations or not snr_levels or not fingerprint_modes or not matching_modes:
        raise ValueError("experimental configuration dimensions cannot be empty")
    _validate_positive_integer(num_queries, "number of queries")
    _validate_positive_integer(hop_size, "hop size")
    _validate_modes(fingerprint_modes, fingerprint_functions, "fingerprint function")
    _validate_modes(fingerprint_modes, databases, "fingerprint database")
    _validate_modes(matching_modes, DEFAULT_MATCHING_MODES, "matching mode")

    summaries = []
    configuration_index = 0

    for duration in durations:
        manifest = generate_query_manifest(
            songs=songs,
            sample_rate=sample_rate,
            duration=duration,
            num_queries=num_queries,
            hop_size=hop_size,
            random_seed=random_seed,
        )

        for snr_db in snr_levels:
            queries = materialize_queries(songs, manifest, snr_db)

            for fingerprint_mode in fingerprint_modes:
                fingerprint_func = fingerprint_functions[fingerprint_mode]
                db = databases[fingerprint_mode]

                for matching_mode in matching_modes:
                    configuration = {
                        "configuration_id": configuration_index,
                        "duration": duration,
                        "snr_db": snr_db,
                        "fingerprint_mode": fingerprint_mode,
                        "matching_mode": matching_mode,
                        "random_seed": random_seed,
                    }
                    summaries.append(run_experiment(
                        queries=queries,
                        db=db,
                        fingerprint_func=fingerprint_func,
                        use_offsets=matching_mode == "offset",
                        hop_size=hop_size,
                        configuration=configuration,
                    ))
                    configuration_index += 1

    return summaries
