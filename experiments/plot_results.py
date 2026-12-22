"""Plot accuracy, runtime, offset-error, and lookup-scaling figures from summary CSVs."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REQUIRED_FIELDS = {
    "duration",
    "snr_db",
    "fingerprint_mode",
    "matching_mode",
    "accuracy",
    "average_runtime",
    "average_offset_error",
}

REQUIRED_LOOKUP_FIELDS = {
    "database_songs",
    "fingerprint_entries",
    "mean_lookup_ms",
    "median_lookup_ms",
}

FINGERPRINT_COLORS = {
    "pair": "#336B87",
    "single": "#A05C43",
}

MATCHING_LINESTYLES = {
    "raw": "--",
    "offset": "-",
}


def _parse_number(value, field, allow_na=False):
    if allow_na and value in {"", "N/A"}:
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid {field} value: {value!r}") from error


def load_summary_rows(path):
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        missing = REQUIRED_FIELDS - set(reader.fieldnames or ())
        if missing:
            raise ValueError(
                f"summary CSV is missing columns: {', '.join(sorted(missing))}"
            )

        rows = []
        for row in reader:
            snr_value = row["snr_db"]
            snr_db = (
                "clean"
                if snr_value == "clean"
                else _parse_number(snr_value, "snr_db")
            )
            rows.append({
                "duration": _parse_number(row["duration"], "duration"),
                "snr_db": snr_db,
                "fingerprint_mode": row["fingerprint_mode"],
                "matching_mode": row["matching_mode"],
                "accuracy": _parse_number(row["accuracy"], "accuracy"),
                "average_runtime": _parse_number(
                    row["average_runtime"], "average_runtime"
                ),
                "average_offset_error": _parse_number(
                    row["average_offset_error"],
                    "average_offset_error",
                    allow_na=True,
                ),
            })

    if not rows:
        raise ValueError("summary CSV contains no experiment rows")
    return rows


def load_lookup_rows(path):
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        missing = REQUIRED_LOOKUP_FIELDS - set(reader.fieldnames or ())
        if missing:
            raise ValueError(
                f"lookup CSV is missing columns: {', '.join(sorted(missing))}"
            )

        rows = [{
            "database_songs": _parse_number(row["database_songs"], "database_songs"),
            "fingerprint_entries": _parse_number(
                row["fingerprint_entries"], "fingerprint_entries"
            ),
            "mean_lookup_ms": _parse_number(row["mean_lookup_ms"], "mean_lookup_ms"),
            "median_lookup_ms": _parse_number(
                row["median_lookup_ms"], "median_lookup_ms"
            ),
        } for row in reader]

    if not rows:
        raise ValueError("lookup CSV contains no experiment rows")
    return rows


def _snr_sort_key(snr):
    if snr == "clean":
        return (0, 0)
    return (1, -float(snr))


def _snr_title(snr):
    return "Clean audio" if snr == "clean" else f"{snr:g} dB SNR"


def _series_label(fingerprint_mode, matching_mode):
    matching = "Offset voting" if matching_mode == "offset" else "Raw hash count"
    if fingerprint_mode == "pair":
        return matching
    return f"{fingerprint_mode.replace('_', ' ').title()}, {matching}"


def plot_metric(rows, metric, title, y_label, output_path, y_limits=None):
    """Plot one metric by duration, with one panel for each noise level."""
    snr_levels = sorted({row["snr_db"] for row in rows}, key=_snr_sort_key)
    figure, axes = plt.subplots(
        1,
        len(snr_levels),
        figsize=(4.2 * len(snr_levels), 4.2),
        squeeze=False,
        sharey=True,
    )
    axes = axes[0]
    legend_handles = {}

    for axis, snr in zip(axes, snr_levels):
        panel_rows = [row for row in rows if row["snr_db"] == snr]
        series = sorted({
            (row["fingerprint_mode"], row["matching_mode"])
            for row in panel_rows
            if row[metric] is not None
        })

        for fingerprint_mode, matching_mode in series:
            points = sorted(
                (
                    row["duration"],
                    row[metric],
                )
                for row in panel_rows
                if row["fingerprint_mode"] == fingerprint_mode
                and row["matching_mode"] == matching_mode
                and row[metric] is not None
            )
            if not points:
                continue

            durations, values = zip(*points)
            label = _series_label(fingerprint_mode, matching_mode)
            line, = axis.plot(
                durations,
                values,
                marker="o",
                linewidth=2,
                color=FINGERPRINT_COLORS.get(fingerprint_mode, "#5C5855"),
                linestyle=MATCHING_LINESTYLES.get(matching_mode, "-"),
                label=label,
            )
            legend_handles[label] = line

        axis.set_title(_snr_title(snr))
        axis.set_xlabel("Query duration (seconds)")
        axis.set_xticks(sorted({row["duration"] for row in panel_rows}))
        axis.grid(axis="y", color="#D9D9D9", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
        if y_limits is not None:
            axis.set_ylim(*y_limits)
        if not series:
            axis.text(
                0.5,
                0.5,
                "No eligible results",
                transform=axis.transAxes,
                ha="center",
                va="center",
                color="#5C5855",
            )

    axes[0].set_ylabel(y_label)
    figure.suptitle(title, fontsize=14, fontweight="bold")
    if legend_handles:
        figure.legend(
            legend_handles.values(),
            legend_handles.keys(),
            loc="lower center",
            ncol=min(4, len(legend_handles)),
            frameon=False,
        )
        figure.subplots_adjust(bottom=0.22)
    else:
        figure.subplots_adjust(bottom=0.15)
    figure.tight_layout(rect=(0, 0.08, 1, 0.92))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return output_path


def generate_figures(rows, output_directory, filename_prefix="experiment"):
    if not filename_prefix or Path(filename_prefix).name != filename_prefix:
        raise ValueError("filename prefix must be a non-empty file name")

    output_directory = Path(output_directory)
    paths = {
        "accuracy": output_directory / f"{filename_prefix}_accuracy.png",
        "runtime": output_directory / f"{filename_prefix}_runtime.png",
        "offset_error": output_directory / f"{filename_prefix}_offset_error.png",
    }

    plot_metric(
        rows,
        metric="accuracy",
        title="Song identification accuracy",
        y_label="Accuracy",
        output_path=paths["accuracy"],
        y_limits=(0, 1.05),
    )
    plot_metric(
        rows,
        metric="average_runtime",
        title="Average query runtime",
        y_label="Runtime (seconds)",
        output_path=paths["runtime"],
    )
    plot_metric(
        rows,
        metric="average_offset_error",
        title="Average offset error",
        y_label="Error (spectrogram frames)",
        output_path=paths["offset_error"],
    )
    return paths


def plot_lookup_scaling(rows, output_path):
    """Plot lookup time and fingerprint-index growth by database size."""
    rows = sorted(rows, key=lambda row: row["database_songs"])
    songs = [row["database_songs"] for row in rows]

    figure, runtime_axis = plt.subplots(figsize=(8, 4.8))
    runtime_axis.plot(
        songs,
        [row["mean_lookup_ms"] for row in rows],
        marker="o",
        linewidth=2,
        color="#336B87",
        label="Mean lookup time",
    )
    runtime_axis.plot(
        songs,
        [row["median_lookup_ms"] for row in rows],
        marker="s",
        linewidth=2,
        linestyle="--",
        color="#5C5855",
        label="Median lookup time",
    )
    runtime_axis.set_xlabel("Songs in database")
    runtime_axis.set_ylabel("Lookup time (milliseconds)")
    runtime_axis.set_xticks(songs)
    runtime_axis.grid(axis="y", color="#D9D9D9", linewidth=0.8)
    runtime_axis.spines["top"].set_visible(False)

    entry_axis = runtime_axis.twinx()
    entry_axis.plot(
        songs,
        [row["fingerprint_entries"] for row in rows],
        marker="^",
        linewidth=2,
        color="#A05C43",
        label="Fingerprint entries",
    )
    entry_axis.set_ylabel("Fingerprint entries")
    entry_axis.ticklabel_format(axis="y", style="sci", scilimits=(6, 6))
    entry_axis.spines["top"].set_visible(False)

    handles = runtime_axis.lines + entry_axis.lines
    figure.legend(
        handles,
        [line.get_label() for line in handles],
        loc="lower center",
        ncol=3,
        frameon=False,
    )
    figure.suptitle("Matcher lookup time by database size", fontsize=14, fontweight="bold")
    figure.tight_layout(rect=(0, 0.1, 1, 0.94))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return output_path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary")
    parser.add_argument("--lookup-summary")
    parser.add_argument("--output-dir", default="experiments/results/figures")
    parser.add_argument("--filename-prefix", default="experiment")
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.summary and not args.lookup_summary:
        raise SystemExit("provide --summary, --lookup-summary, or both")

    paths = {}
    if args.summary:
        rows = load_summary_rows(args.summary)
        paths.update(generate_figures(rows, args.output_dir, args.filename_prefix))
    if args.lookup_summary:
        rows = load_lookup_rows(args.lookup_summary)
        paths["lookup_scaling"] = plot_lookup_scaling(
            rows,
            Path(args.output_dir) / f"{args.filename_prefix}_lookup_scaling.png",
        )

    for label, path in paths.items():
        print(f"{label.replace('_', ' ').title()}: {path}")


if __name__ == "__main__":
    main()
