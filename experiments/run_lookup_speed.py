"""Measure pair-fingerprint lookup time as the song database grows.

From the repository root:
    python experiments/run_lookup_speed.py

The script preprocesses the selected songs once, builds databases at several
sizes, and times matcher lookups for a fixed set of queries. It writes
query-level and summary CSV files under experiments/results/lookup_speed/.
"""

import argparse
import csv
import statistics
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
from shazam_clone.experiments import generate_query_manifest, materialize_queries
from shazam_clone.fingerprint import build_database, database_stats, generate_hashes
from shazam_clone.matcher import match_with_offsets

DEFAULT_DATABASE_SIZES = (10, 25, 50, 100, 200, 300)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/fma_small"))
    parser.add_argument("--max-songs", type=int, default=300)
    parser.add_argument(
        "--database-sizes", type=int, nargs="+",
        default=DEFAULT_DATABASE_SIZES,
        help="Song counts to benchmark (default: 10 25 50 100 200 300).",
    )
    parser.add_argument("--num-queries", type=int, default=50)
    parser.add_argument("--query-song-count", type=int, default=10)
    parser.add_argument("--clip-seconds", type=float, default=5.0)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--fft-backend", choices=tuple(FFT_BACKENDS), default="numpy",
        help="FFT used for preprocessing and queries (default: numpy for speed).",
    )
    parser.add_argument(
        "--results-dir", type=Path,
        default=Path("experiments/results/lookup_speed"),
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    data_dir = args.data_dir.expanduser().resolve()
    if not data_dir.is_dir():
        raise SystemExit(f"Audio directory does not exist: {data_dir}")
    if args.max_songs < 1 or args.num_queries < 1 or args.repeats < 1:
        raise SystemExit("song, query, and repeat counts must be positive")
    if args.clip_seconds <= 0:
        raise SystemExit("--clip-seconds must be positive")
    if not args.database_sizes or any(size < 1 for size in args.database_sizes):
        raise SystemExit("database sizes must be positive")

    files = find_audio_files(data_dir, args.max_songs)
    if len(files) < 2:
        raise SystemExit("At least two audio files are required for a size sweep")

    database_sizes = sorted(set(size for size in args.database_sizes if size <= len(files)))
    skipped_sizes = sorted(set(args.database_sizes) - set(database_sizes))
    if not database_sizes:
        raise SystemExit(
            f"No requested database size is available; found {len(files)} tracks"
        )
    if skipped_sizes:
        print(f"Skipping unavailable database sizes: {skipped_sizes}")
    smallest_size = database_sizes[0]

    print(f"Loading up to {len(files)} tracks from {data_dir}...")
    songs, skipped_files = load_songs(files)
    for filename, error in skipped_files:
        print(f"Skipped {filename}: {error}")

    # Only use query source songs that are guaranteed to occur in every
    # database, including the smallest one in the size sweep.
    query_song_count = min(args.query_song_count, smallest_size, len(songs))
    ordered_song_ids = [path.stem for path in files if path.stem in songs]
    indexed_song_ids = ordered_song_ids[:len(songs)]
    query_song_ids = indexed_song_ids[:query_song_count]
    if query_song_count < 1:
        raise SystemExit("No readable tracks are available for query generation")
    query_songs = {song_id: songs[song_id] for song_id in query_song_ids}

    print(f"Preprocessing {len(songs)} songs into spectrogram peaks...")
    preprocessing_start = time.perf_counter()
    song_peaks = {
        song_id: audio_to_peaks(audio, fft_backend=args.fft_backend)
        for song_id, audio in songs.items()
    }
    preprocessing_seconds = time.perf_counter() - preprocessing_start
    print(f"Peak preprocessing completed in {preprocessing_seconds:.2f} s")

    manifest = generate_query_manifest(
        songs=query_songs,
        sample_rate=SAMPLE_RATE,
        duration=args.clip_seconds,
        num_queries=args.num_queries,
        hop_size=HOP_LENGTH,
        random_seed=args.seed,
    )
    queries = materialize_queries(query_songs, manifest)
    print(f"Fingerprinting {len(queries)} fixed query clips...")
    query_fingerprints = [
        generate_hashes(
            audio_to_peaks(query["audio"], fft_backend=args.fft_backend)
        )
        for query in queries
    ]

    query_rows = []
    summary_rows = []
    for database_size in database_sizes:
        selected_ids = indexed_song_ids[:database_size]
        database = build_database({
            song_id: song_peaks[song_id] for song_id in selected_ids
        })
        stats = database_stats(database)
        runtimes_ms = []
        correct_count = 0

        print(
            f"Timing {len(queries)} queries against {stats['num_songs']} songs "
            f"({stats['unique_hashes']} hashes)..."
        )
        for query, fingerprints in zip(queries, query_fingerprints):
            # Warm the matcher once; only the following calls are timed.
            match_with_offsets(fingerprints, database)
            samples_ms = []
            result = None
            for _ in range(args.repeats):
                start = time.perf_counter()
                result = match_with_offsets(fingerprints, database)
                samples_ms.append((time.perf_counter() - start) * 1000)

            mean_ms = statistics.fmean(samples_ms)
            median_ms = statistics.median(samples_ms)
            runtimes_ms.extend(samples_ms)
            predicted_song = result[0] if result is not None else None
            match_score = result[2] if result is not None else None
            correct = predicted_song == query["song_id"]
            correct_count += int(correct)
            query_rows.append({
                "database_songs": stats["num_songs"],
                "query_index": query["query_index"],
                "actual_song": query["song_id"],
                "predicted_song": predicted_song or "N/A",
                "correct": correct,
                "match_score": match_score if match_score is not None else "N/A",
                "mean_lookup_ms": mean_ms,
                "median_lookup_ms": median_ms,
                "repeats": args.repeats,
            })

        summary_rows.append({
            "database_songs": stats["num_songs"],
            "unique_hashes": stats["unique_hashes"],
            "fingerprint_entries": stats["total_entries"],
            "num_queries": len(queries),
            "repeats_per_query": args.repeats,
            "mean_lookup_ms": statistics.fmean(runtimes_ms),
            "median_lookup_ms": statistics.median(runtimes_ms),
            "accuracy": correct_count / len(queries),
            "preprocessing_seconds": preprocessing_seconds,
            "fft_backend": args.fft_backend,
        })

    args.results_dir.mkdir(parents=True, exist_ok=True)
    query_path = args.results_dir / "lookup_speed_queries.csv"
    summary_path = args.results_dir / "lookup_speed_summary.csv"
    write_csv(query_path, query_rows, list(query_rows[0]))
    write_csv(summary_path, summary_rows, list(summary_rows[0]))
    metadata_path = args.results_dir / "lookup_speed_run.txt"
    metadata_path.write_text(
        "Lookup-speed experiment configuration\n"
        f"data_dir: {args.data_dir}\n"
        f"songs_available: {len(songs)}\n"
        f"database_sizes: {[row['database_songs'] for row in summary_rows]}\n"
        f"query_song_count: {query_song_count}\n"
        f"num_queries: {args.num_queries}\n"
        f"clip_seconds: {args.clip_seconds}\n"
        f"repeats_per_query: {args.repeats}\n"
        f"fft_backend: {args.fft_backend}\n"
        f"random_seed: {args.seed}\n",
        encoding="utf-8",
    )
    print(f"Query-level results: {query_path}")
    print(f"Summary results: {summary_path}")
    print(f"Run configuration: {metadata_path}")


if __name__ == "__main__":
    main()
