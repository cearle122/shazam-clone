# Shazam Clone

Identifies a song, and where in the song you are, from a few seconds of noisy audio. The whole pipeline is written from first principles in Python, including the Fourier transform.

- **83.5% accuracy** on 10-second clips where the noise is about 3× as powerful as the music, versus 49% for simple hash counting
- **100% accuracy** on clean clips as short as 2 seconds
- **About 1.3 ms** to look up a 5-second clip's fingerprints among 2.6 million from 300 songs

Measured on 300 [Free Music Archive](https://github.com/mdeff/fma) tracks with synthetic noise, using 200 queries per condition.

[Demo video](https://drive.google.com/file/d/1e04sEGnUvAC33RTGWzgIseSOQ-vVff-3/view?usp=sharing) · [Full report (PDF)](docs/final_report.pdf)

## How it works

![Pipeline: audio, spectrogram, peaks, pair hashes, and an inverted index searched by offset voting](docs/images/pipeline_diagram.svg)

1. **FFT and spectrogram.** A recursive radix-2 Cooley–Tukey FFT runs on overlapping, Hann-windowed frames.
2. **Peak picking.** Local maxima that stand out from their surroundings are kept, because they are the points most likely to survive noise.
3. **Fingerprinting.** Each peak is paired with up to five later peaks to form a hash, `(f1, f2, Δt)`. The hash is the same wherever a clip starts. An inverted index maps each hash to the songs and times where it occurs.
4. **Offset voting.** Every matching hash votes for a song and a start time. Votes for the right song pile up on a single offset, while chance matches scatter.

The figure shows step 4 on a real noisy query. The correct song gets 85 votes at one offset, and the strongest wrong song gets 2.

![Matching hashes and offset votes for the correct song and a wrong song](experiments/results/report_figures/offset_voting.png)

## Results

Offset voting beat raw hash counting in every noisy condition. Each cell shows **offset voting** / raw counting.

| Clip length | Clean | 10 dB SNR | 0 dB SNR | −5 dB SNR |
|---:|---:|---:|---:|---:|
| 2 s | **100%** / 100% | **93.5%** / 83.5% | **71.0%** / 50.0% | **39.0%** / 20.0% |
| 5 s | **100%** / 100% | **97.5%** / 91.5% | **88.5%** / 67.5% | **66.5%** / 35.5% |
| 10 s | **100%** / 100% | **99.5%** / 97.0% | **95.0%** / 78.5% | **83.5%** / 49.0% |

- **Start time:** when offset voting found the right song, the start frame was exactly right 98.5% of the time. One frame is 23 ms.
- **Scaling:** going from 25 to 300 songs grew the index 11.4×, but median lookup time only 1.9×, from 0.75 to 1.40 ms.
- **FFT:** it agrees with `numpy.fft` to within 4.2×10⁻¹³ and is 243× faster than a naive DFT at 2,048 samples. It is also about 250× slower than NumPy's compiled version at that size, so the large experiments use NumPy. On 10 test tracks, both gave [identical peaks, hashes, and matches](experiments/results/fft_backends/fft_backends_summary.txt).

Raw measurements and run settings are in [`experiments/results/`](experiments/results).

## Try it

Requires Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

python scripts/download_fma_subset.py      # 10 tracks, saved to data/fma_small/
python -m shazam_clone.demo --snr-db 10
```

The demo indexes five tracks, cuts a random 5-second clip from one, adds noise, and identifies it:

```text
Indexing 5 track(s) at 22050 Hz...
Database: 5 songs, 38393 unique hashes, 39646 fingerprint entries (built in 24.66 s)
Query: 006783.mp3, 5.0 s, 2246 hashes
Added Gaussian noise at 10 dB SNR
Query source starts at 18.32 s
Best match: 006783 (score 85, offset 18.32 s)
Matcher lookup time: 0.23 ms
```

Most of that time is the pure-Python FFT. Add `--fft-backend numpy` to index much faster, or `--songs-dir` to use your own music.

Run the tests with `pytest`. They use synthetic audio, so no download is needed.

## Reproduce the experiments

Download the 300 tracks first. The script defaults match the published runs, and each run overwrites the saved files in `experiments/results/`.

```bash
python scripts/download_fma_subset.py --count 300

python experiments/run_accuracy.py         # accuracy by clip length and noise
python experiments/run_lookup_speed.py     # lookup time by database size
python experiments/build_db.py             # index size by fan-out
python experiments/run_fft_benchmark.py    # FFT vs. naive DFT vs. NumPy
```

The FFT backend comparison and the figures above used a 10-track subset, not the 300-track set. To redraw accuracy and lookup charts from saved results, see `python experiments/plot_results.py --help`.

## Project layout

```text
src/shazam_clone/   FFT, spectrogram, peaks, fingerprints, matcher, demo
experiments/        Benchmark scripts and saved results
scripts/            Dataset downloader
tests/              Unit and end-to-end tests
docs/               Final report and complexity analysis
```

Design notes: [fingerprinting](docs/fingerprinting.md), [matching](docs/matching.md), [noise and queries](docs/query_noise.md), and [experiments](docs/experiments.md).

## Limitations

- Noise is synthetic Gaussian noise. Real phone recordings add echo, speech, and microphone effects that were not tested.
- The matcher always returns its best guess, so it cannot yet say that a song is not in the database.
- The index is an in-memory Python dictionary, which would need a more compact format for a large catalog.

## Team

Built by five students for CSCI-B405 Applied Algorithms at Indiana University, Fall 2026.

| Member | Contribution |
|---|---|
| Parker Minne | Project management, integration, demo, dataset downloader, documentation, report |
| Christian Moll | FFT and spectrogram |
| Caden Batts | Peak picking |
| Clive Earle | Fingerprint hashing and database |
| Cameron Lancaster | Matching, query and noise generation, experiment infrastructure |

The code was reorganized after submission, so file paths in the report differ from this repository.

## References

- A. Wang. "An Industrial-Strength Audio Search Algorithm." ISMIR, 2003.
- J. W. Cooley and J. W. Tukey. "An Algorithm for the Machine Calculation of Complex Fourier Series." *Mathematics of Computation*, 1965.
- M. Defferrard et al. "FMA: A Dataset for Music Analysis." ISMIR, 2017.
