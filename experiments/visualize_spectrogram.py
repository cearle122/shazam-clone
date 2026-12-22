"""Display the spectrogram of an audio file, computed with the custom FFT.

From the repository root:
    python experiments/visualize_spectrogram.py path/to/song.mp3
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from shazam_clone.audio import SAMPLE_RATE, load_mono
from shazam_clone.spectrogram import compute_spectrogram


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio_file", type=Path)
    parser.add_argument("--seconds", type=float, default=5.0,
                        help="Length to show, from the start (default: 5).")
    parser.add_argument("--output", type=Path,
                        help="Save the figure here instead of opening a window.")
    args = parser.parse_args()

    audio = load_mono(args.audio_file)[:int(args.seconds * SAMPLE_RATE)]
    spectrogram, frequencies, times = compute_spectrogram(audio, SAMPLE_RATE)

    plt.figure(figsize=(12, 6))
    plt.pcolormesh(times, frequencies, 20 * np.log10(spectrogram + 1e-10),
                   shading="auto", cmap="magma")
    plt.colorbar(label="Magnitude (dB)")
    plt.xlabel("Time (s)")
    plt.ylabel("Frequency (Hz)")
    plt.title(args.audio_file.name)
    plt.ylim(0, 5000)
    plt.tight_layout()

    if args.output:
        plt.savefig(args.output, dpi=150)
    else:
        plt.show()


if __name__ == "__main__":
    main()
