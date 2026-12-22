"""Run the pair-fingerprint accuracy experiment on a local audio collection.

From the repository root:
    python experiments/run_accuracy.py

The defaults reproduce the published run: up to 300 tracks from data/fma_small
and 200 queries for each duration/noise condition. It writes query-level and
summary CSV files under experiments/results/accuracy/.
"""

import argparse
import time
from pathlib import Path

from shazam_clone.audio import (
    FFT_BACKENDS,
    HOP_LENGTH,
    SAMPLE_RATE,
    audio_to_peaks,
    find_audio_files,
    load_songs,
)
from shazam_clone.experiments import run_all_experiments
from shazam_clone.fingerprint import build_database, generate_hashes
from shazam_clone.reporting import export_csv_reports


def parse_snr(value):
    if value.lower() in {"clean", "none"}:
        return None
    try:
        return float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "SNR values must be numbers or 'clean'"
        ) from error


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/fma_small"))
    parser.add_argument(
        "--num-songs", type=int, default=300,
        help="Maximum number of sorted audio files to use (default: 300).",
    )
    parser.add_argument(
        "--queries-per-condition", type=int, default=200,
        help="Queries sampled for each duration/noise condition (default: 200).",
    )
    parser.add_argument("--durations", type=float, nargs="+", default=[2, 5, 10])
    parser.add_argument(
        "--snr-levels", type=parse_snr, nargs="+",
        default=[None, 10, 0, -5], metavar="DB|clean",
        help="Noise conditions; use 'clean' for no added noise.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--fft-backend", choices=tuple(FFT_BACKENDS), default="numpy",
        help="FFT used for preprocessing and queries (default: numpy for speed).",
    )
    parser.add_argument(
        "--results-dir", type=Path,
        default=Path("experiments/results/accuracy"),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    data_dir = args.data_dir.expanduser().resolve()
    if not data_dir.is_dir():
        raise SystemExit(f"Audio directory does not exist: {data_dir}")
    if args.num_songs < 1 or args.queries_per_condition < 1:
        raise SystemExit("--num-songs and --queries-per-condition must be positive")
    if any(duration <= 0 for duration in args.durations):
        raise SystemExit("all durations must be positive")

    files = find_audio_files(data_dir, args.num_songs)
    if not files:
        raise SystemExit(f"No supported audio files found under: {data_dir}")

    print(f"Loading up to {len(files)} tracks at {SAMPLE_RATE} Hz...")
    songs, skipped = load_songs(files)

    if len(songs) < 2:
        raise SystemExit("At least two readable tracks are required for evaluation")
    for filename, error in skipped:
        print(f"Skipped {filename}: {error}")

    print(f"Building pair-fingerprint database for {len(songs)} tracks...")
    build_start = time.perf_counter()
    song_peaks = {
        song_id: audio_to_peaks(audio, fft_backend=args.fft_backend)
        for song_id, audio in songs.items()
    }
    database = build_database(song_peaks)
    print(f"Database built in {time.perf_counter() - build_start:.2f} s")

    def pair_fingerprint(audio):
        return generate_hashes(
            audio_to_peaks(audio, fft_backend=args.fft_backend)
        )

    print(
        f"Running {len(args.durations)} durations x {len(args.snr_levels)} "
        f"noise levels x 2 matching modes x {args.queries_per_condition} queries"
    )
    summaries = run_all_experiments(
        songs=songs,
        sample_rate=SAMPLE_RATE,
        num_queries=args.queries_per_condition,
        hop_size=HOP_LENGTH,
        fingerprint_functions={"pair": pair_fingerprint},
        databases={"pair": database},
        durations=tuple(args.durations),
        snr_levels=tuple(args.snr_levels),
        fingerprint_modes=("pair",),
        matching_modes=("raw", "offset"),
        random_seed=args.seed,
    )

    paths = export_csv_reports(
        summaries,
        args.results_dir,
        filename_prefix="accuracy",
    )
    metadata = args.results_dir / "accuracy_run.txt"
    metadata.parent.mkdir(parents=True, exist_ok=True)
    metadata.write_text(
        "Accuracy experiment configuration\n"
        f"data_dir: {args.data_dir}\n"
        f"songs_used: {len(songs)}\n"
        f"songs_skipped: {len(skipped)}\n"
        f"sample_rate: {SAMPLE_RATE}\n"
        f"fft_backend: {args.fft_backend}\n"
        f"durations_seconds: {tuple(args.durations)}\n"
        f"snr_levels_db: {tuple(args.snr_levels)} (None means clean)\n"
        f"queries_per_condition: {args.queries_per_condition}\n"
        f"matching_modes: raw, offset\n"
        f"fingerprint_mode: pair\n"
        f"random_seed: {args.seed}\n",
        encoding="utf-8",
    )

    print(f"Query-level results: {paths['queries']}")
    print(f"Summary results: {paths['summary']}")
    print(f"Run configuration: {metadata}")


if __name__ == "__main__":
    main()
