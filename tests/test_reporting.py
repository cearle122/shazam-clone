import csv

import pytest

from shazam_clone.reporting import (
    QUERY_FIELDNAMES,
    SUMMARY_FIELDNAMES,
    export_csv_reports,
)


def sample_summary():
    return {
        "configuration_id": 0,
        "duration": 2,
        "snr_db": None,
        "fingerprint_mode": "pair",
        "matching_mode": "raw",
        "random_seed": 67,
        "num_queries": 1,
        "accuracy": 0.0,
        "average_runtime": 0.1,
        "median_runtime": 0.1,
        "average_fingerprint_runtime": 0.08,
        "average_matching_runtime": 0.02,
        "average_offset_error": None,
        "offset_eligible_count": 0,
        "offset_eligible_rate": None,
        "results": [{
            "configuration_id": 0,
            "duration": 2,
            "snr_db": None,
            "fingerprint_mode": "pair",
            "matching_mode": "raw",
            "random_seed": 67,
            "query_index": 0,
            "noise_seed": 12,
            "actual_song": "song_1",
            "predicted_song": None,
            "start_idx": 512,
            "expected_offset": 1,
            "predicted_offset": None,
            "offset_error": None,
            "match_score": None,
            "fingerprint_count": 10,
            "fingerprint_runtime": 0.08,
            "matching_runtime": 0.02,
            "runtime": 0.1,
        }],
    }


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def test_export_csv_reports(tmp_path):
    paths = export_csv_reports([sample_summary()], tmp_path)

    query_rows = read_csv(paths["queries"])
    summary_rows = read_csv(paths["summary"])

    assert paths["queries"].name == "experiment_results_queries.csv"
    assert paths["summary"].name == "experiment_results_summary.csv"
    assert tuple(query_rows[0]) == QUERY_FIELDNAMES
    assert tuple(summary_rows[0]) == SUMMARY_FIELDNAMES
    assert query_rows[0]["snr_db"] == "clean"
    assert query_rows[0]["predicted_song"] == "N/A"
    assert query_rows[0]["correct"] == "False"
    assert summary_rows[0]["average_offset_error"] == "N/A"
    assert summary_rows[0]["offset_eligible_rate"] == "N/A"


def test_export_csv_reports_creates_directory_and_custom_names(tmp_path):
    output_directory = tmp_path / "nested" / "results"

    paths = export_csv_reports(
        [sample_summary()],
        output_directory,
        filename_prefix="smoke_test",
    )

    assert output_directory.is_dir()
    assert paths["queries"].name == "smoke_test_queries.csv"
    assert paths["summary"].name == "smoke_test_summary.csv"


def test_export_empty_reports_writes_headers(tmp_path):
    paths = export_csv_reports([], tmp_path)

    with paths["queries"].open(encoding="utf-8") as query_file:
        query_header = query_file.readline().strip().split(",")
    with paths["summary"].open(encoding="utf-8") as summary_file:
        summary_header = summary_file.readline().strip().split(",")

    assert tuple(query_header) == QUERY_FIELDNAMES
    assert tuple(summary_header) == SUMMARY_FIELDNAMES
    assert read_csv(paths["queries"]) == []
    assert read_csv(paths["summary"]) == []


@pytest.mark.parametrize("filename_prefix", ["", "folder/results", "../results"])
def test_export_csv_reports_rejects_invalid_prefix(tmp_path, filename_prefix):
    with pytest.raises(ValueError):
        export_csv_reports([], tmp_path, filename_prefix=filename_prefix)
