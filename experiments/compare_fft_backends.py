"""Check that the custom FFT gives the same pipeline results as numpy.fft.

From the repository root:
    python experiments/compare_fft_backends.py

The main experiments use numpy.fft for speed. This script runs the full
pipeline (spectrogram -> peaks -> fingerprints -> matching) on local tracks
with both FFT backends and compares every stage:

1. spectrogram magnitudes (maximum absolute and relative difference),
2. peak lists and fingerprint hashes (exact equality),
3. matching results for noisy query clips searched in the custom-FFT database.

Results go to experiments/results/fft_backends/.
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from shazam_clone.audio import (
    FFT_BACKENDS,
    HOP_LENGTH,
    N_FFT,
    SAMPLE_RATE,
    find_audio_files,
    load_mono,
)
from shazam_clone.fingerprint import build_database, generate_hashes
from shazam_clone.matcher import match_with_offsets
from shazam_clone.noise import add_gaussian_noise
from shazam_clone.peaks import find_peaks
from shazam_clone.query_generator import generate_snippet
from shazam_clone.spectrogram import compute_spectrogram


def spectrogram_with(backend, audio):
    spec, _, _ = compute_spectrogram(
        audio, SAMPLE_RATE, N_FFT, HOP_LENGTH, fft_func=FFT_BACKENDS[backend],
    )
    return spec


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/fma_small"))
    parser.add_argument("--queries-per-song", type=int, default=4)
    parser.add_argument("--clip-seconds", type=float, default=5.0)
    parser.add_argument(
        "--snr-levels", type=float, nargs="+", default=[10.0, 0.0],
        help="Noise levels in dB; queries alternate between them.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--results-dir", type=Path, default=Path("experiments/results/fft_backends"),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    files = find_audio_files(args.data_dir)
    if len(files) < 2:
        raise SystemExit(f"Need at least two tracks under {args.data_dir}")

    songs = {p.stem: load_mono(p) for p in files}
    track_rows = []
    peaks_by_backend = {"custom": {}, "numpy": {}}
    seconds = {"custom": 0.0, "numpy": 0.0}

    for song_id, audio in songs.items():
        specs = {}
        for backend in FFT_BACKENDS:
            start = time.perf_counter()
            specs[backend] = spectrogram_with(backend, audio)
            seconds[backend] += time.perf_counter() - start
            peaks_by_backend[backend][song_id] = find_peaks(specs[backend])

        diff = np.abs(specs["custom"] - specs["numpy"])
        peaks_c = peaks_by_backend["custom"][song_id]
        peaks_n = peaks_by_backend["numpy"][song_id]
        row = {
            "song_id": song_id,
            "frames": specs["custom"].shape[1],
            "max_abs_diff": float(diff.max()),
            "max_rel_diff": float(diff.max() / specs["numpy"].max()),
            "peaks_custom": len(peaks_c),
            "peaks_numpy": len(peaks_n),
            "peaks_identical": peaks_c == peaks_n,
            "hashes_identical": generate_hashes(peaks_c) == generate_hashes(peaks_n),
        }
        track_rows.append(row)
        print(
            f"{song_id}: max rel diff {row['max_rel_diff']:.1e}, "
            f"peaks {row['peaks_custom']}/{row['peaks_numpy']}, "
            f"identical={row['peaks_identical']}"
        )

    # Search the custom-FFT database with queries processed by each backend.
    database = build_database(peaks_by_backend["custom"])
    query_rows = []
    query_index = 0
    for song_id, audio in songs.items():
        for q in range(args.queries_per_song):
            seed = args.seed + query_index
            snr = args.snr_levels[q % len(args.snr_levels)]
            clip, start = generate_snippet(audio, SAMPLE_RATE, args.clip_seconds, seed)
            clip = add_gaussian_noise(clip, snr, random_seed=seed)
            true_offset = start / HOP_LENGTH
            row = {"query": query_index, "song_id": song_id, "snr_db": snr,
                   "true_offset_frames": round(true_offset, 2)}
            for backend in FFT_BACKENDS:
                hashes = generate_hashes(find_peaks(spectrogram_with(backend, clip)))
                result = match_with_offsets(hashes, database)
                pred, offset, score = result if result else (None, None, 0)
                row[f"{backend}_prediction"] = pred
                row[f"{backend}_offset_frames"] = offset
                row[f"{backend}_score"] = score
                row[f"{backend}_correct"] = pred == song_id
            row["same_result"] = all(
                row[f"custom_{k}"] == row[f"numpy_{k}"]
                for k in ("prediction", "offset_frames", "score")
            )
            query_rows.append(row)
            query_index += 1

    args.results_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("tracks", track_rows), ("queries", query_rows)):
        with (args.results_dir / f"fft_backends_{name}.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    total_q = len(query_rows)
    summary = (
        "FFT backend comparison\n"
        f"tracks: {len(track_rows)}\n"
        f"audio_seconds: {sum(len(a) for a in songs.values()) / SAMPLE_RATE:.1f}\n"
        f"spectrogram_seconds_custom: {seconds['custom']:.2f}\n"
        f"spectrogram_seconds_numpy: {seconds['numpy']:.2f}\n"
        f"max_rel_spectrogram_diff: {max(r['max_rel_diff'] for r in track_rows):.3e}\n"
        f"tracks_with_identical_peaks: {sum(r['peaks_identical'] for r in track_rows)}"
        f"/{len(track_rows)}\n"
        f"tracks_with_identical_hashes: {sum(r['hashes_identical'] for r in track_rows)}"
        f"/{len(track_rows)}\n"
        f"queries: {total_q} ({args.clip_seconds:g} s clips, SNR {args.snr_levels} dB)\n"
        f"custom_correct: {sum(r['custom_correct'] for r in query_rows)}/{total_q}\n"
        f"numpy_correct: {sum(r['numpy_correct'] for r in query_rows)}/{total_q}\n"
        f"identical_match_results: {sum(r['same_result'] for r in query_rows)}/{total_q}\n"
        f"random_seed: {args.seed}\n"
    )
    (args.results_dir / "fft_backends_summary.txt").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
