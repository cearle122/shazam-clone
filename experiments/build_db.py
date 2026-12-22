"""
Build the fingerprint database from a folder of songs and report its size.

Usage (from the repo root):
    python experiments/build_db.py --data-dir data/fma_small --num-songs 300

What it does:
    1. load each song (mono, fixed sample rate)
    2. spectrogram -> peaks           (done once per song)
    3. build the db at several fan-out values, record size + build time
    4. save results to experiments/results/db_size/db_size.csv
    5. save the db for the default fan-out (for the matching experiments)

Song ids are the file names without extension (FMA track ids, e.g. "000002").
"""

import argparse
import csv
import pickle
import sys
import time
from pathlib import Path

from shazam_clone.audio import (
    FFT_BACKENDS,
    SAMPLE_RATE,
    audio_to_peaks,
    find_audio_files,
    load_mono,
)
from shazam_clone.fingerprint import build_database, database_stats, save_database


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--data-dir", default="data/fma_small")
    parser.add_argument("--num-songs", type=int, default=300)
    parser.add_argument("--sample-rate", type=int, default=SAMPLE_RATE)
    parser.add_argument("--fan-outs", type=int, nargs="+", default=[3, 5, 10])
    parser.add_argument("--save-fan-out", type=int, default=5,
                        help="which fan-out's db to save for the matching experiments")
    parser.add_argument("--fft-backend", choices=tuple(FFT_BACKENDS), default="numpy",
                        help="FFT used for the spectrograms (default: numpy for speed)")
    parser.add_argument("--results", default="experiments/results/db_size/db_size.csv")
    parser.add_argument("--db-out", default="data/db.pkl")
    args = parser.parse_args()

    print(f"FFT: {args.fft_backend}")

    files = find_audio_files(args.data_dir, args.num_songs)
    if not files:
        sys.exit(f"no audio files found in {args.data_dir}")
    print(f"found {len(files)} audio files in {args.data_dir}")

    # ---- step 1: audio -> spectrogram -> peaks (once per song) ----
    song_peaks = {}
    total_audio_seconds = 0.0
    total_peaks = 0
    skipped = []
    start = time.perf_counter()

    for i, path in enumerate(files, 1):
        try:
            audio = load_mono(path, args.sample_rate)
            peaks = audio_to_peaks(
                audio, args.sample_rate, fft_backend=args.fft_backend
            )
        except Exception as e:  # a few FMA files are corrupted / too short
            skipped.append((path.name, str(e)))
            continue

        song_peaks[path.stem] = peaks
        total_audio_seconds += len(audio) / args.sample_rate
        total_peaks += len(peaks)

        if i % 25 == 0 or i == len(files):
            print(f"  processed {i}/{len(files)} ({time.perf_counter() - start:.1f} s)")

    if not song_peaks:
        sys.exit("none of the audio files could be read")

    peak_seconds = time.perf_counter() - start
    print(f"\nloaded {len(song_peaks)} songs, {total_audio_seconds / 60:.1f} min of audio, "
          f"skipped {len(skipped)}")
    for name, err in skipped:
        print(f"  skipped {name}: {err}")
    print(f"spectrogram + peaks: {peak_seconds:.1f} s total, "
          f"{peak_seconds / max(len(song_peaks), 1):.2f} s per song")
    print(f"peaks per second of audio: {total_peaks / total_audio_seconds:.1f}")

    # ---- step 2: build db at each fan-out and measure it ----
    rows = []
    for fan_out in args.fan_outs:
        t0 = time.perf_counter()
        db = build_database(song_peaks, fan_out=fan_out)
        build_seconds = time.perf_counter() - t0

        stats = database_stats(db)
        pickle_mb = len(pickle.dumps(db, protocol=pickle.HIGHEST_PROTOCOL)) / 1e6

        row = {
            "fan_out": fan_out,
            "num_songs": stats["num_songs"],
            "audio_minutes": round(total_audio_seconds / 60, 2),
            "total_peaks": total_peaks,
            "unique_hashes": stats["unique_hashes"],
            "total_entries": stats["total_entries"],
            "entries_per_audio_second": round(stats["total_entries"] / total_audio_seconds, 2),
            "avg_entries_per_hash": round(
                stats["total_entries"] / max(stats["unique_hashes"], 1), 3
            ),
            "pickle_mb": round(pickle_mb, 2),
            "build_seconds": round(build_seconds, 3),
        }
        rows.append(row)

        if fan_out == args.save_fan_out:
            Path(args.db_out).parent.mkdir(parents=True, exist_ok=True)
            save_database(db, args.db_out)
            print(f"\nsaved fan-out {fan_out} db to {args.db_out}")

    # ---- step 3: print + save results ----
    print()
    header = list(rows[0].keys())
    print(" | ".join(header))
    for row in rows:
        print(" | ".join(str(row[h]) for h in header))

    Path(args.results).parent.mkdir(parents=True, exist_ok=True)
    with open(args.results, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nresults saved to {args.results}")


if __name__ == "__main__":
    main()
