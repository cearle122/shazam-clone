# Fingerprint Hashing + Database

Implemented in `src/shazam_clone/fingerprint.py`, based on combinatorial hashing from Wang (2003), *An Industrial-Strength Audio Search Algorithm*.

## Input / output formats

- **Peaks in:** list of `(time_frame, freq_bin)` tuples
- **Fingerprints out:** list of `(hash, anchor_time)`, same as the matcher's `query` format
- **Database:** dict mapping `hash -> [(song_id, anchor_time), ...]`, same as the matcher's `db` format
- **Timestamps:** spectrogram frame indices (ints). `seconds = frame * hop_length / sample_rate`. With `hop_length = 512` at 22050 Hz, one frame ≈ 23 ms, so the default target zone (`MAX_DT = 64`) spans ≈ 1.5 s.

## Why pairs of peaks

A single peak is just a `(time, freq)` point, so the only thing it could be hashed on is its frequency. With 1025 frequency bins (`n_fft = 2048`), every hash would show up in nearly every song.

Pairing an anchor peak with a nearby target peak gives a hash `(f1, f2, dt)` with about 1025 × 1025 × 64 ≈ 67 million possible values, so each hash is far more specific. `dt` is a time *difference*, so the hash is the same no matter where in the song the clip starts. The anchor's absolute time is stored next to the hash so the matcher can compute offsets.

## Hashing (`generate_hashes`)

1. Sort peaks by time.
2. For each peak (the anchor), scan forward through later peaks.
3. Skip targets with `dt < MIN_DT` (e.g. peaks in the same frame); stop once `dt > MAX_DT` (end of the target zone).
4. Pair the anchor with at most `FAN_OUT` targets. Each pair becomes `((f1, f2, dt), t1)`.

Defaults: `FAN_OUT = 5`, `MIN_DT = 1`, `MAX_DT = 64` frames.

## Database (`add_song` / `build_database`)

Inverted index: each fingerprint of a song is appended to `db[hash]` as `(song_id, anchor_time)`. Collisions (the same hash in different songs, or in the same song at different times) are kept as separate list entries, and the matcher's offset voting sorts them out.

## Complexity analysis

- *P* = number of peaks in one song (or clip)
- *F* = fan-out
- *H* = number of fingerprints produced, *H* ≤ *P·F*
- *N* = total number of `(song_id, time)` entries in the database, summed over all songs

| Operation | Expected time | Space |
| --- | --- | --- |
| `generate_hashes` | O(P log P + P·F) | O(P + H) |
| `add_song` | O(P log P + P·F) | adds O(H) to db |
| `build_database` (all songs) | O(Σ (P log P + P·F)) over songs | O(N) |
| Single hash lookup | O(1) | — |

Sorting is O(P log P). After sorting, each anchor scans forward and stops after *F* pairs or once it leaves the target zone, so it looks at O(F) peaks, assuming a constant number of peaks per frame (peaks skipped because `dt < MIN_DT` are bounded by peaks-per-frame × `MIN_DT`). If the peak finder already returns peaks sorted by time, the sort is effectively O(P), since Python's sort is linear on already-sorted input. Lookups are O(1) expected because `db` is a Python dict (hash table).

## Trade-off: fan-out

- **Larger `FAN_OUT`:** more fingerprints per song, so a bigger database (*N* grows linearly with *F*) and more work per query, but more surviving matches when noise removes peaks.
- **Smaller `FAN_OUT`:** smaller, faster database, but less robust to noise.


## Database size measurements (`database_stats`)

Reports `num_songs`, `unique_hashes`, and `total_entries` (*N*). `experiments/build_db.py` builds the database over a folder of songs at several fan-outs and also records fingerprints per second of audio, pickle file size, and build time (saved to `experiments/results/db_size/db_size.csv`).

### Results (300 FMA Small tracks)

Setup: 300 tracks from FMA Small (`scripts/download_fma_subset.py --count 300`, seed 0), 149.9 min of audio, loaded mono at 22050 Hz, `n_fft = 2048`, `hop_length = 512`, peak picker, numpy FFT for speed. No tracks were skipped.

- **Peaks:** 524,344 total, 58.3 peaks per second of audio
- **Spectrogram + peak picking:** 133.7 s total, ≈ 0.45 s per track. This dominates the build; inserting into the database is ≈ 0.02 s per track.

| Fan-out | Unique hashes | Total entries (*N*) | Entries / sec of audio | Avg entries per hash | Pickle size (MB) | DB build time (s) |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | 1,069,157 | 1,568,955 | 174.4 | 1.47 | 27.7 | 3.2 |
| 5 | 1,769,363 | 2,613,269 | 290.5 | 1.48 | 46.0 | 5.1 |
| 10 | 3,555,429 | 5,216,515 | 579.9 | 1.47 | 92.1 | 10.3 |

Observations:

- **Size is linear in fan-out, as predicted.** *N* ≈ *F* × peaks (2.99, 4.98 and 9.95 entries per peak; slightly under *F* because anchors near the end of a track have fewer targets in their zone). Pickle size and build time double from *F* = 5 to *F* = 10.
- **Constant cost per entry:** ≈ 17.6 bytes per entry on disk and ≈ 2 µs per insertion at every fan-out, consistent with O(1) expected dict inserts and O(N) space.
- **Storage per audio:** at the default *F* = 5, ≈ 0.15 MB per 30 s track (≈ 18 MB per hour of audio). Extrapolating linearly, all 8,000 FMA Small tracks would need ≈ 1.2 GB.
- **Hashes are specific but collisions grow with the database.** Only 2.6% of the ≈ 67 million possible `(f1, f2, dt)` values are used at *F* = 5, and most hashes appear once. But the average entries per hash rose from ≈ 1.05 with 10 tracks to ≈ 1.47 with 300, so each query lookup returns more candidate entries as the database grows. This is the term *R* in the matcher's O(H + R) cost.

## Correctness testing

`tests/test_fingerprint.py` covers:

- hash format, fan-out limit, and target zone window
- same-frame peaks, unsorted input, and empty input
- database format, collisions, statistics, and save/load
- matching, including a noisy clip with half the peaks dropped and fake peaks added
