import pytest

from shazam_clone.evaluation import (
    calculate_accuracy,
    calculate_average_runtime,
    calculate_median_runtime,
    calculate_offset_metrics,
)


def test_accuracy():
    results = [
        {"actual_song": "song_1", "predicted_song": "song_1"},
        {"actual_song": "song_2", "predicted_song": "song_1"},
    ]

    assert calculate_accuracy(results) == 0.5
    assert calculate_accuracy([]) == 0.0


def test_runtime_metrics():
    results = [
        {"runtime": 1.0, "matching_runtime": 0.2},
        {"runtime": 3.0, "matching_runtime": 0.4},
        {"runtime": 8.0, "matching_runtime": 0.6},
    ]

    assert calculate_average_runtime(results) == 4.0
    assert calculate_average_runtime(
        results, "matching_runtime"
    ) == pytest.approx(0.4)
    assert calculate_median_runtime(results) == 3.0
    assert calculate_average_runtime([]) == 0.0
    assert calculate_median_runtime([]) == 0.0


def test_offset_metrics_only_include_correct_offset_matches():
    results = [
        {
            "actual_song": "song_1",
            "predicted_song": "song_1",
            "expected_offset": 10,
            "predicted_offset": 12,
            "offset_error": None,
        },
        {
            "actual_song": "song_2",
            "predicted_song": "song_1",
            "expected_offset": 20,
            "predicted_offset": 20,
            "offset_error": None,
        },
        {
            "actual_song": "song_3",
            "predicted_song": "song_3",
            "expected_offset": 30,
            "predicted_offset": None,
            "offset_error": None,
        },
    ]

    metrics = calculate_offset_metrics(results)

    assert metrics["average_offset_error"] == 2.0
    assert metrics["offset_eligible_count"] == 1
    assert metrics["offset_eligible_rate"] == pytest.approx(1 / 3)
    assert results[0]["offset_error"] == 2
    assert results[1]["offset_error"] is None
    assert results[2]["offset_error"] is None


def test_offset_metrics_with_no_eligible_results():
    results = [{
        "actual_song": "song_1",
        "predicted_song": None,
        "expected_offset": 10,
        "predicted_offset": None,
    }]

    metrics = calculate_offset_metrics(results)

    assert metrics["average_offset_error"] is None
    assert metrics["offset_eligible_count"] == 0
    assert metrics["offset_eligible_rate"] == 0.0
