"""Write experiment results to query-level and summary CSV files."""

import csv
from pathlib import Path

CLEAN_SNR_LABEL = "clean"
NOT_AVAILABLE_LABEL = "N/A"

QUERY_FIELDNAMES = (
    "configuration_id",
    "duration",
    "snr_db",
    "fingerprint_mode",
    "matching_mode",
    "random_seed",
    "query_index",
    "noise_seed",
    "actual_song",
    "predicted_song",
    "correct",
    "start_idx",
    "expected_offset",
    "predicted_offset",
    "offset_error",
    "match_score",
    "fingerprint_count",
    "fingerprint_runtime",
    "matching_runtime",
    "runtime",
)

SUMMARY_FIELDNAMES = (
    "configuration_id",
    "duration",
    "snr_db",
    "fingerprint_mode",
    "matching_mode",
    "random_seed",
    "num_queries",
    "accuracy",
    "average_runtime",
    "median_runtime",
    "average_fingerprint_runtime",
    "average_matching_runtime",
    "average_offset_error",
    "offset_eligible_count",
    "offset_eligible_rate",
)


def _format_value(field, value):
    if field == "snr_db" and value is None:
        return CLEAN_SNR_LABEL
    if value is None:
        return NOT_AVAILABLE_LABEL
    return value


def _query_row(result):
    values = {
        **result,
        "correct": result.get("actual_song") == result.get("predicted_song"),
    }
    return {
        field: _format_value(field, values.get(field))
        for field in QUERY_FIELDNAMES
    }


def _summary_row(summary):
    return {
        field: _format_value(field, summary.get(field))
        for field in SUMMARY_FIELDNAMES
    }


def _write_rows(path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def export_csv_reports(
    experiment_summaries,
    output_directory,
    filename_prefix="experiment_results",
):
    if not filename_prefix or Path(filename_prefix).name != filename_prefix:
        raise ValueError("filename prefix must be a non-empty file name")

    summaries = list(experiment_summaries)
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    query_path = output_directory / f"{filename_prefix}_queries.csv"
    summary_path = output_directory / f"{filename_prefix}_summary.csv"

    query_rows = (
        _query_row(result)
        for summary in summaries
        for result in summary.get("results", ())
    )
    summary_rows = (_summary_row(summary) for summary in summaries)

    _write_rows(query_path, QUERY_FIELDNAMES, query_rows)
    _write_rows(summary_path, SUMMARY_FIELDNAMES, summary_rows)

    return {
        "queries": query_path,
        "summary": summary_path,
    }
