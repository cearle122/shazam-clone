"""Compare the custom radix-2 FFT with a naive DFT and numpy.fft.

From the repository root:
    python experiments/run_fft_benchmark.py

For each power-of-two input size, the script draws a random complex signal,
checks the custom FFT and the naive DFT against numpy.fft (maximum absolute
error), and records the median runtime of each method. The naive DFT is pure
Python, like the custom FFT, so their timings compare O(n^2) with O(n log n)
under the same interpreter overhead. Results go to
experiments/results/fft/fft_benchmark.csv and a log-log figure.
"""

import argparse
import cmath
import csv
import statistics
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np

from shazam_clone.fft import fft

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def naive_dft(x):
    """Direct O(n^2) evaluation of X[k] = sum_t x[t] * exp(-2*pi*i*k*t/n)."""
    n = len(x)
    return [
        sum(x[t] * cmath.exp(-2j * cmath.pi * k * t / n) for t in range(n))
        for k in range(n)
    ]


def median_seconds(func, signal, min_total_seconds=0.2, max_repeats=200):
    """Median per-call runtime over repeated calls (at least 3)."""
    times = []
    total = 0.0
    while len(times) < 3 or (total < min_total_seconds and len(times) < max_repeats):
        start = time.perf_counter()
        func(signal)
        elapsed = time.perf_counter() - start
        times.append(elapsed)
        total += elapsed
    return statistics.median(times), len(times)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-exp", type=int, default=4, help="Smallest size 2^k.")
    parser.add_argument("--max-exp", type=int, default=14, help="Largest size 2^k.")
    parser.add_argument(
        "--max-dft-exp", type=int, default=11,
        help="Largest size 2^k for the O(n^2) naive DFT.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--results-dir", type=Path, default=Path("experiments/results/fft"),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    rows = []

    for exp in range(args.min_exp, args.max_exp + 1):
        n = 2 ** exp
        signal = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        signal_list = signal.tolist()
        reference = np.fft.fft(signal)

        custom_out = np.asarray(fft(signal_list))
        custom_error = float(np.max(np.abs(custom_out - reference)))
        custom_time, custom_reps = median_seconds(fft, signal_list)
        numpy_time, numpy_reps = median_seconds(np.fft.fft, signal)

        dft_error = dft_time = dft_reps = None
        if exp <= args.max_dft_exp:
            dft_out = np.asarray(naive_dft(signal_list))
            dft_error = float(np.max(np.abs(dft_out - reference)))
            dft_time, dft_reps = median_seconds(
                naive_dft, signal_list, min_total_seconds=0.0,
            )

        row = {
            "n": n,
            "custom_fft_max_abs_error": custom_error,
            "naive_dft_max_abs_error": dft_error,
            "custom_fft_ms": custom_time * 1000,
            "naive_dft_ms": None if dft_time is None else dft_time * 1000,
            "numpy_fft_ms": numpy_time * 1000,
            "custom_fft_ns_per_nlogn": custom_time * 1e9 / (n * exp),
            "naive_dft_ns_per_n2": None if dft_time is None else dft_time * 1e9 / n ** 2,
            "dft_over_custom": None if dft_time is None else dft_time / custom_time,
            "custom_over_numpy": custom_time / numpy_time,
            "custom_repeats": custom_reps,
            "dft_repeats": dft_reps,
            "numpy_repeats": numpy_reps,
        }
        rows.append(row)
        dft_text = "skipped" if dft_time is None else f"{dft_time * 1000:10.3f} ms"
        print(
            f"n={n:6d}  custom {custom_time * 1000:9.3f} ms (err {custom_error:.1e})  "
            f"dft {dft_text}  numpy {numpy_time * 1000:7.4f} ms"
        )

    args.results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.results_dir / "fft_benchmark.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "N/A" if v is None else v for k, v in row.items()})

    (args.results_dir / "fft_benchmark_run.txt").write_text(
        "FFT benchmark configuration\n"
        f"sizes: 2^{args.min_exp} .. 2^{args.max_exp}\n"
        f"naive_dft_max_size: 2^{args.max_dft_exp}\n"
        "signal: standard normal real + imaginary parts\n"
        "reference: numpy.fft.fft\n"
        f"python: {sys.version.split()[0]}, numpy: {np.__version__}\n"
        f"random_seed: {args.seed}\n",
        encoding="utf-8",
    )

    sizes = [r["n"] for r in rows]
    dft_rows = [r for r in rows if r["naive_dft_ms"] is not None]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.loglog([r["n"] for r in dft_rows], [r["naive_dft_ms"] for r in dft_rows],
              "o-", color="#c0392b", label="Naive DFT (pure Python), O(n²)")
    ax.loglog(sizes, [r["custom_fft_ms"] for r in rows],
              "s-", color="#2471a3", label="Custom radix-2 FFT (pure Python), O(n log n)")
    ax.loglog(sizes, [r["numpy_fft_ms"] for r in rows],
              "^-", color="#7f8c8d", label="numpy.fft (compiled C)")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Input size n (samples)")
    ax.set_ylabel("Median time per transform (ms)")
    ax.set_title("FFT runtime by input size")
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig_dir = args.results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "fft_runtime.png", dpi=200)
    print(f"Results: {csv_path}")


if __name__ == "__main__":
    main()
