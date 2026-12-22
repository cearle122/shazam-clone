"""Run a small end-to-end song identification demo on a local music dataset.

Example (from the repository root)::

    python -m shazam_clone.demo --songs-dir data/fma_small --snr-db 10

The demo indexes only a few tracks by default because the from-scratch FFT is
pure Python. Pass --fft-backend numpy to index faster with identical results.
"""

import argparse
import time
from pathlib import Path

from shazam_clone.audio import (
    FFT_BACKENDS,
    HOP_LENGTH,
    N_FFT,
    SAMPLE_RATE,
    audio_to_peaks,
    find_audio_files,
    load_mono,
)
from shazam_clone.fingerprint import build_database, database_stats, generate_hashes
from shazam_clone.matcher import match_with_offsets
from shazam_clone.noise import add_gaussian_noise
from shazam_clone.query_generator import generate_snippet


def build_song_database(audio_files, sample_rate, n_fft, hop_length, fft_backend):
    """Index each audio file, using its filename stem as the song ID."""
    songs = {}
    for path in audio_files:
        audio = load_mono(path, sample_rate)
        songs[path.stem] = audio_to_peaks(
            audio, sample_rate, n_fft, hop_length, fft_backend
        )
    return build_database(songs)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--songs-dir", default="data/fma_small",
        help="Directory containing dataset audio files (default: data/fma_small).",
    )
    parser.add_argument(
        "--query", default=None,
        help="Audio file to sample a query clip from (default: first track found).",
    )
    parser.add_argument(
        "--max-songs", type=int, default=5,
        help="Maximum tracks to index (default: 5).",
    )
    parser.add_argument("--clip-seconds", type=float, default=5.0)
    parser.add_argument(
        "--snr-db", type=float, default=None,
        help="Optional Gaussian noise level, such as 10 (higher means less noise).",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sample-rate", type=int, default=SAMPLE_RATE)
    parser.add_argument("--n-fft", type=int, default=N_FFT)
    parser.add_argument("--hop-length", type=int, default=HOP_LENGTH)
    parser.add_argument(
        "--fft-backend", choices=tuple(FFT_BACKENDS), default="custom",
        help="FFT used for the spectrograms (default: custom).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    songs_dir = Path(args.songs_dir).expanduser().resolve()

    if not songs_dir.is_dir():
        raise SystemExit(f"Dataset directory does not exist: {songs_dir}")
    if args.max_songs < 1:
        raise SystemExit("--max-songs must be at least 1")

    audio_files = find_audio_files(songs_dir)
    if not audio_files:
        raise SystemExit(f"No supported audio files found under: {songs_dir}")

    query_path = (
        Path(args.query).expanduser().resolve()
        if args.query is not None
        else audio_files[0]
    )
    if not query_path.is_file():
        raise SystemExit(f"Query audio file does not exist: {query_path}")

    # Include the query's source track in the small demo index when it is part
    # of the dataset, even if it falls beyond the first --max-songs files.
    if query_path in audio_files:
        audio_files.remove(query_path)
        audio_files.insert(0, query_path)
    selected_files = audio_files[:args.max_songs]

    print(f"Indexing {len(selected_files)} track(s) at {args.sample_rate} Hz...")
    build_start = time.perf_counter()
    database = build_song_database(
        selected_files, args.sample_rate, args.n_fft, args.hop_length, args.fft_backend
    )
    build_seconds = time.perf_counter() - build_start
    stats = database_stats(database)
    print(
        "Database: "
        f"{stats['num_songs']} songs, "
        f"{stats['unique_hashes']} unique hashes, "
        f"{stats['total_entries']} fingerprint entries "
        f"(built in {build_seconds:.2f} s)"
    )

    query_audio = load_mono(query_path, args.sample_rate)
    query_clip, sample_start = generate_snippet(
        query_audio,
        sample_rate=args.sample_rate,
        duration=args.clip_seconds,
        random_seed=args.seed,
    )
    if args.snr_db is not None:
        query_clip = add_gaussian_noise(query_clip, args.snr_db, random_seed=args.seed)

    query_peaks = audio_to_peaks(
        query_clip, args.sample_rate, args.n_fft, args.hop_length, args.fft_backend
    )
    query_hashes = generate_hashes(query_peaks)

    lookup_start = time.perf_counter()
    result = match_with_offsets(query_hashes, database)
    lookup_seconds = time.perf_counter() - lookup_start

    print(f"Query: {query_path.name}, {args.clip_seconds:.1f} s, {len(query_hashes)} hashes")
    if args.snr_db is not None:
        print(f"Added Gaussian noise at {args.snr_db:g} dB SNR")
    print(f"Query source starts at {sample_start / args.sample_rate:.2f} s")
    if result is None:
        print("No matching song found.")
    else:
        song_id, offset_frames, score = result
        offset_seconds = offset_frames * args.hop_length / args.sample_rate
        print(f"Best match: {song_id} (score {score}, offset {offset_seconds:.2f} s)")
    print(f"Matcher lookup time: {lookup_seconds * 1000:.2f} ms")


if __name__ == "__main__":
    main()
