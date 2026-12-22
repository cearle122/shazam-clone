import numpy as np
import pytest

from shazam_clone.experiments import (
    generate_queries,
    generate_query_manifest,
    materialize_queries,
    run_all_experiments,
    run_experiment,
)


def sample_songs(length=120):
    return {
        "song_1": np.linspace(0.5, 1.5, length),
        "song_2": np.linspace(1.0, 2.0, length),
    }


def test_query_manifest_is_reproducible_and_hop_aligned():
    songs = sample_songs()

    first = generate_query_manifest(songs, 10, 3, 5, 4, random_seed=67)
    second = generate_query_manifest(songs, 10, 3, 5, 4, random_seed=67)

    assert first == second
    assert all(query["start_idx"] % 4 == 0 for query in first)
    assert all(
        query["start_frame"] == query["start_idx"] // 4
        for query in first
    )


def test_query_manifest_skips_songs_that_are_too_short():
    songs = {
        "short": np.ones(10),
        "long": np.ones(100),
    }

    manifest = generate_query_manifest(songs, 10, 5, 3, 2, random_seed=1)

    assert all(query["song_id"] == "long" for query in manifest)


def test_query_manifest_rejects_when_all_songs_are_too_short():
    with pytest.raises(ValueError):
        generate_query_manifest({"short": [1, 2]}, 10, 5, 1, 2)


def test_materialized_noise_is_reproducible():
    songs = sample_songs()
    manifest = generate_query_manifest(songs, 10, 3, 3, 2, random_seed=9)

    clean = materialize_queries(songs, manifest)
    noisy = materialize_queries(songs, manifest, snr_db=0)
    noisy_again = materialize_queries(songs, manifest, snr_db=0)

    assert [query["start_idx"] for query in clean] == [
        query["start_idx"] for query in noisy
    ]
    assert all(
        np.array_equal(first["audio"], second["audio"])
        for first, second in zip(noisy, noisy_again)
    )
    assert all(
        not np.array_equal(clean_query["audio"], noisy_query["audio"])
        for clean_query, noisy_query in zip(clean, noisy)
    )


def test_generate_queries_includes_frame_metadata():
    queries = generate_queries(
        sample_songs(), 10, 2, None, 2, random_seed=4, hop_size=5
    )

    assert all(query["start_idx"] % 5 == 0 for query in queries)
    assert all(query["duration"] == 2 for query in queries)
    assert all(query["snr_db"] is None for query in queries)


def test_run_experiment_with_raw_matching():
    queries = [{
        "query_index": 0,
        "song_id": "song_1",
        "audio": [1.0, 2.0],
        "start_idx": 8,
        "start_frame": 2,
        "duration": 2,
        "snr_db": None,
        "noise_seed": 5,
    }]
    database = {"hash_a": [("song_1", 7)]}

    summary = run_experiment(
        queries,
        database,
        lambda audio: [("hash_a", 0)],
        use_offsets=False,
        hop_size=4,
        configuration={"fingerprint_mode": "pair"},
    )

    result = summary["results"][0]
    assert summary["accuracy"] == 1.0
    assert summary["average_offset_error"] is None
    assert summary["offset_eligible_rate"] is None
    assert result["predicted_song"] == "song_1"
    assert result["match_score"] == 1
    assert result["fingerprint_count"] == 1
    assert result["predicted_offset"] is None
    assert result["fingerprint_mode"] == "pair"
    assert result["runtime"] >= result["matching_runtime"]


def test_run_experiment_with_offset_matching():
    queries = [{
        "song_id": "song_1",
        "audio": [1.0, 2.0],
        "start_idx": 8,
        "start_frame": 2,
    }]
    database = {"hash_a": [("song_1", 3)]}

    summary = run_experiment(
        queries,
        database,
        lambda audio: [("hash_a", 0)],
        use_offsets=True,
        hop_size=4,
    )

    result = summary["results"][0]
    assert result["predicted_offset"] == 3
    assert result["offset_error"] == 1
    assert summary["average_offset_error"] == 1.0
    assert summary["offset_eligible_count"] == 1
    assert summary["offset_eligible_rate"] == 1.0


def test_run_experiment_rejects_unaligned_timestamp():
    queries = [{
        "song_id": "song_1",
        "audio": [1.0],
        "start_idx": 9,
    }]

    with pytest.raises(ValueError):
        run_experiment(queries, {}, lambda audio: [], False, hop_size=4)


def test_run_experiment_rejects_inconsistent_frame_timestamp():
    queries = [{
        "song_id": "song_1",
        "audio": [1.0],
        "start_idx": 8,
        "start_frame": 3,
    }]

    with pytest.raises(ValueError):
        run_experiment(queries, {}, lambda audio: [], False, hop_size=4)


def test_run_all_experiments_runs_full_configuration_matrix():
    songs = {"song_1": np.ones(120)}
    functions = {
        "single": lambda audio: [("single_hash", 0)],
        "pair": lambda audio: [("pair_hash", 0)],
    }
    databases = {
        "single": {"single_hash": [("song_1", 0)]},
        "pair": {"pair_hash": [("song_1", 0)]},
    }

    summaries = run_all_experiments(
        songs,
        sample_rate=10,
        num_queries=2,
        hop_size=2,
        fingerprint_functions=functions,
        databases=databases,
        fingerprint_modes=("single", "pair"),
        random_seed=3,
    )

    assert len(summaries) == 48
    assert {summary["duration"] for summary in summaries} == {2, 5, 10}
    assert {summary["snr_db"] for summary in summaries} == {None, 10, 0, -5}
    assert {summary["fingerprint_mode"] for summary in summaries} == {
        "single", "pair"
    }
    assert {summary["matching_mode"] for summary in summaries} == {
        "raw", "offset"
    }
    assert all(summary["num_queries"] == 2 for summary in summaries)
    assert all(summary["accuracy"] == 1.0 for summary in summaries)


def test_run_all_experiments_reuses_queries_across_algorithms():
    songs = sample_songs()

    def empty_fingerprints(audio):
        return []

    summaries = run_all_experiments(
        songs,
        sample_rate=10,
        num_queries=3,
        hop_size=2,
        fingerprint_functions={
            "single": empty_fingerprints,
            "pair": empty_fingerprints,
        },
        databases={"single": {}, "pair": {}},
        durations=(2,),
        snr_levels=(None,),
        fingerprint_modes=("single", "pair"),
        random_seed=8,
    )

    expected_queries = [
        (result["actual_song"], result["start_idx"], result["noise_seed"])
        for result in summaries[0]["results"]
    ]
    for summary in summaries[1:]:
        actual_queries = [
            (result["actual_song"], result["start_idx"], result["noise_seed"])
            for result in summary["results"]
        ]
        assert actual_queries == expected_queries


def test_run_all_experiments_can_run_pair_only():
    summaries = run_all_experiments(
        {"song_1": np.ones(40)},
        sample_rate=10,
        num_queries=1,
        hop_size=2,
        fingerprint_functions={"pair": lambda audio: []},
        databases={"pair": {}},
        durations=(2,),
        snr_levels=(None,),
        fingerprint_modes=("pair",),
        matching_modes=("raw",),
    )

    assert len(summaries) == 1
    assert summaries[0]["fingerprint_mode"] == "pair"
    assert summaries[0]["matching_mode"] == "raw"


def test_run_all_experiments_rejects_missing_strategy():
    with pytest.raises(ValueError, match="single"):
        run_all_experiments(
            {"song_1": np.ones(40)},
            10,
            1,
            2,
            fingerprint_functions={"pair": lambda audio: []},
            databases={"pair": {}},
            durations=(2,),
            snr_levels=(None,),
            fingerprint_modes=("single",),
        )


def test_run_all_experiments_rejects_missing_database():
    with pytest.raises(ValueError, match="database"):
        run_all_experiments(
            {"song_1": np.ones(40)},
            10,
            1,
            2,
            fingerprint_functions={"pair": lambda audio: []},
            databases={},
            durations=(2,),
            snr_levels=(None,),
            fingerprint_modes=("pair",),
        )
