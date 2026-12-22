"""Generate figures that show the pipeline working on one real query.

From the repository root:
    python experiments/report_figures.py

Uses the local tracks under data/fma_small. Produces, in
experiments/results/report_figures/:

- pipeline_spectrogram_peaks.png: spectrogram of a 5 s query with picked peaks
  and a few anchor -> target fingerprint pairs drawn as lines.
- offset_voting.png: for the true song and a wrong song, a scatter of
  (query time, database time) for every matching hash, plus the histogram of
  offsets that the offset matcher votes over.
"""

import argparse
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np

from shazam_clone.audio import (
    HOP_LENGTH,
    N_FFT,
    SAMPLE_RATE,
    audio_to_peaks,
    find_audio_files,
    load_mono,
)
from shazam_clone.fingerprint import build_database, generate_hashes
from shazam_clone.noise import add_gaussian_noise
from shazam_clone.peaks import find_peaks
from shazam_clone.query_generator import generate_snippet
from shazam_clone.spectrogram import compute_spectrogram

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/fma_small"))
    parser.add_argument("--query-song", default="006783")
    parser.add_argument("--snr-db", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--out-dir", type=Path, default=Path("experiments/results/report_figures"),
    )
    args = parser.parse_args()

    # NumPy's FFT is used for speed only; the results are identical.
    songs = {p.stem: load_mono(p) for p in find_audio_files(args.data_dir)}
    if args.query_song not in songs or len(songs) < 2:
        raise SystemExit(
            f"Need track {args.query_song} and at least one other under {args.data_dir}"
        )
    song_peaks = {
        sid: audio_to_peaks(audio, fft_backend="numpy") for sid, audio in songs.items()
    }
    db = build_database(song_peaks)

    clip, start = generate_snippet(songs[args.query_song], SAMPLE_RATE, 5.0, args.seed)
    noisy = add_gaussian_noise(clip, args.snr_db, random_seed=args.seed)
    spec, freqs, times = compute_spectrogram(
        noisy, SAMPLE_RATE, N_FFT, HOP_LENGTH, fft_func=np.fft.fft
    )
    peaks = find_peaks(spec)
    hashes = generate_hashes(peaks)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Figure: spectrogram with peaks and some fingerprint pairs.
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    log_spec = 20 * np.log10(spec + 1e-10)
    ax.imshow(log_spec, origin="lower", aspect="auto", cmap="magma",
              extent=[times[0], times[-1], freqs[0], freqs[-1]],
              vmin=log_spec.max() - 80, vmax=log_spec.max())
    pt = [t * HOP_LENGTH / SAMPLE_RATE for t, _ in peaks]
    pf = [f * SAMPLE_RATE / N_FFT for _, f in peaks]
    ax.scatter(pt, pf, s=14, facecolors="none", edgecolors="cyan", linewidths=0.9,
               label=f"Peaks ({len(peaks)})")
    anchor_idx = {}
    for (f1, f2, dt), t1 in hashes:
        anchor_idx.setdefault((t1, f1), []).append((t1 + dt, f2))
    max_bin = 4000 * N_FFT / SAMPLE_RATE
    in_view = [(a, ts) for a, ts in anchor_idx.items()
               if a[1] < max_bin and all(f < max_bin for _, f in ts) and len(ts) >= 3]
    for (t1, f1), targets in in_view[::max(1, len(in_view) // 6)][:6]:
        for t2, f2 in targets:
            ax.plot([t1 * HOP_LENGTH / SAMPLE_RATE, t2 * HOP_LENGTH / SAMPLE_RATE],
                    [f1 * SAMPLE_RATE / N_FFT, f2 * SAMPLE_RATE / N_FFT],
                    color="white", linewidth=0.8, alpha=0.9)
    ax.plot([], [], color="white", label="Anchor → target pairs (sample)")
    ax.set_ylim(0, 4000)
    ax.set_xlabel("Query time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title(f"5 s query from track {args.query_song} at {args.snr_db:g} dB SNR")
    leg = ax.legend(loc="upper right", fontsize=8, facecolor="black", labelcolor="white")
    leg.get_frame().set_alpha(0.6)
    fig.tight_layout()
    fig.savefig(args.out_dir / "pipeline_spectrogram_peaks.png", dpi=200)
    plt.close(fig)

    # Figure: offset voting for the true song vs the strongest wrong song.
    pairs = {}
    for h, qt in hashes:
        for sid, st in db.get(h, []):
            pairs.setdefault(sid, []).append((qt, st))
    raw_counts = {sid: len(v) for sid, v in pairs.items()}
    wrong = max((s for s in raw_counts if s != args.query_song), key=raw_counts.get)
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 5.2))
    for col, sid in enumerate((args.query_song, wrong)):
        pts = pairs[sid]
        offsets = Counter(st - qt for qt, st in pts)
        best_off, best_votes = offsets.most_common(1)[0]
        ax = axes[0, col]
        color = "#2471a3" if col == 0 else "#c0392b"
        on = [(q, s) for q, s in pts if s - q == best_off]
        off = [(q, s) for q, s in pts if s - q != best_off]
        ax.scatter([q * HOP_LENGTH / SAMPLE_RATE for q, _ in off],
                   [s * HOP_LENGTH / SAMPLE_RATE for _, s in off], s=6, color="#b0b0b0")
        ax.scatter([q * HOP_LENGTH / SAMPLE_RATE for q, _ in on],
                   [s * HOP_LENGTH / SAMPLE_RATE for _, s in on], s=10, color=color,
                   label=f"on best offset ({len(on)})")
        ax.legend(fontsize=7, loc="lower right")
        ax.set_title(f"{'True' if col == 0 else 'Wrong'} song {sid}: "
                     f"{len(pts)} matching hashes", fontsize=9)
        ax.set_xlabel("Query time (s)", fontsize=8)
        ax.set_ylabel("Song time (s)", fontsize=8)
        ax = axes[1, col]
        xs = sorted(offsets)
        ax.vlines(xs, 0, [offsets[x] for x in xs], color=color, linewidth=1.2)
        ax.set_title(f"Offset votes: max {best_votes} "
                     f"vote{'s' if best_votes != 1 else ''} "
                     f"at {best_off * HOP_LENGTH / SAMPLE_RATE:.2f} s", fontsize=9)
        ax.set_xlabel("Offset = song frame − query frame (frames)", fontsize=8)
        ax.set_ylabel("Votes", fontsize=8)
        for a in axes[:, col]:
            a.tick_params(labelsize=7)
    fig.suptitle(f"Offset voting (true start {start / SAMPLE_RATE:.2f} s)", fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out_dir / "offset_voting.png", dpi=200)
    plt.close(fig)

    print(f"query start {start / SAMPLE_RATE:.2f} s, peaks {len(peaks)}, "
          f"hashes {len(hashes)}, raw counts true {raw_counts[args.query_song]} "
          f"wrong({wrong}) {raw_counts[wrong]}")


if __name__ == "__main__":
    main()
