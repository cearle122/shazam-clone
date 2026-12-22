import csv

import pytest

from experiments.plot_results import (
    REQUIRED_FIELDS,
    REQUIRED_LOOKUP_FIELDS,
    generate_figures,
    load_lookup_rows,
    load_summary_rows,
    plot_lookup_scaling,
)


def write_summary(path, rows, fieldnames=None):
    fieldnames = fieldnames or sorted(REQUIRED_FIELDS)
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def sample_rows():
    rows = []
    for snr in ("clean", "10", "0", "-5"):
        for duration in (2, 5, 10):
            for matching_mode in ("raw", "offset"):
                rows.append({
                    "duration": duration,
                    "snr_db": snr,
                    "fingerprint_mode": "pair",
                    "matching_mode": matching_mode,
                    "accuracy": 0.8,
                    "average_runtime": 0.05,
                    "average_offset_error": (
                        "N/A" if matching_mode == "raw" else 1.5
                    ),
                })
    return rows


def test_load_summary_rows(tmp_path):
    path = tmp_path / "summary.csv"
    write_summary(path, sample_rows())

    rows = load_summary_rows(path)

    assert len(rows) == 24
    assert rows[0]["snr_db"] == "clean"
    assert rows[0]["duration"] == 2.0
    assert rows[0]["average_offset_error"] is None
    assert rows[1]["average_offset_error"] == 1.5


def test_load_summary_rows_rejects_missing_columns(tmp_path):
    path = tmp_path / "summary.csv"
    write_summary(path, [{"duration": 2}], fieldnames=["duration"])

    with pytest.raises(ValueError, match="missing columns"):
        load_summary_rows(path)


def test_load_summary_rows_rejects_empty_file(tmp_path):
    path = tmp_path / "summary.csv"
    write_summary(path, [])

    with pytest.raises(ValueError, match="no experiment rows"):
        load_summary_rows(path)


def test_generate_figures(tmp_path):
    summary_path = tmp_path / "summary.csv"
    write_summary(summary_path, sample_rows())
    rows = load_summary_rows(summary_path)

    paths = generate_figures(rows, tmp_path / "figures", "pair")

    assert set(paths) == {"accuracy", "runtime", "offset_error"}
    assert all(path.is_file() for path in paths.values())
    assert all(path.stat().st_size > 0 for path in paths.values())


def test_load_and_plot_lookup_scaling(tmp_path):
    summary_path = tmp_path / "lookup.csv"
    rows = [
        {
            "database_songs": 10,
            "fingerprint_entries": 80000,
            "mean_lookup_ms": 0.7,
            "median_lookup_ms": 0.6,
        },
        {
            "database_songs": 100,
            "fingerprint_entries": 800000,
            "mean_lookup_ms": 1.1,
            "median_lookup_ms": 1.0,
        },
    ]
    write_summary(summary_path, rows, sorted(REQUIRED_LOOKUP_FIELDS))

    loaded = load_lookup_rows(summary_path)
    output_path = plot_lookup_scaling(loaded, tmp_path / "lookup.png")

    assert loaded[0]["database_songs"] == 10.0
    assert output_path.is_file()
    assert output_path.stat().st_size > 0


def test_load_lookup_rows_rejects_missing_columns(tmp_path):
    path = tmp_path / "lookup.csv"
    write_summary(path, [{"database_songs": 10}], ["database_songs"])

    with pytest.raises(ValueError, match="missing columns"):
        load_lookup_rows(path)


@pytest.mark.parametrize("filename_prefix", ["", "folder/plot", "../plot"])
def test_generate_figures_rejects_invalid_prefix(tmp_path, filename_prefix):
    with pytest.raises(ValueError):
        generate_figures(sample_rows(), tmp_path, filename_prefix)
