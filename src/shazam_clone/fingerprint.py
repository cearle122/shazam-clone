"""
Fingerprint hashing + database (combinatorial hashing from Wang 2003).

Pipeline position:
    spectrogram.py -> peaks.py -> [fingerprint.py] -> matcher.py

Input peaks:  list of (time_frame, freq_bin) tuples, both ints
              (time_frame = spectrogram frame index, freq_bin = FFT bin index)

Output of generate_hashes: [(hash, anchor_time)]
    -> same format as the `query` argument in matcher.py

Database: dict mapping hash -> list of (song_id, anchor_time)
    -> same format as the `db` argument in matcher.py

All timestamps are spectrogram frame indices. Convert to seconds only for
display: seconds = frame * hop_length / sample_rate
"""

import pickle

FAN_OUT = 5     # max number of peaks each anchor is paired with
MIN_DT = 1      # target zone starts this many frames after the anchor
MAX_DT = 64     # target zone ends this many frames after the anchor


def generate_hashes(peaks, fan_out=FAN_OUT, min_dt=MIN_DT, max_dt=MAX_DT):
    """
    Pair each anchor peak with up to `fan_out` later peaks whose time gap
    is between min_dt and max_dt frames. Each pair becomes one fingerprint:

        hash = (anchor_freq, target_freq, time_gap)

    Returns a list of (hash, anchor_time) tuples.
    """
    # sort by time (then freq) so every anchor only has to look forward
    peaks = sorted((int(t), int(f)) for t, f in peaks)

    hashes = []
    n = len(peaks)

    for i in range(n):
        t1, f1 = peaks[i]
        paired = 0

        for j in range(i + 1, n):
            t2, f2 = peaks[j]
            dt = t2 - t1

            # too close in time (e.g. same frame) -> skip this target
            if dt < min_dt:
                continue

            # past the target zone -> all later peaks are too, stop looking
            if dt > max_dt:
                break

            hashes.append(((f1, f2, dt), t1))
            paired += 1

            if paired == fan_out:
                break

    return hashes


def add_song(db, song_id, peaks, fan_out=FAN_OUT, min_dt=MIN_DT, max_dt=MAX_DT):
    """
    Fingerprint one song and add it to the database (inverted index).
    Returns the number of fingerprints added.
    """
    hashes = generate_hashes(peaks, fan_out, min_dt, max_dt)

    for h, t in hashes:
        db.setdefault(h, []).append((song_id, t))

    return len(hashes)


def build_database(songs, fan_out=FAN_OUT, min_dt=MIN_DT, max_dt=MAX_DT):
    """
    Build a database from a dict of {song_id: peaks}.
    """
    db = {}
    for song_id, peaks in songs.items():
        add_song(db, song_id, peaks, fan_out, min_dt, max_dt)
    return db


def database_stats(db):
    """
    Count the songs, unique hashes, and total entries in a database.
    """
    total_entries = 0
    songs = set()

    for entries in db.values():
        total_entries += len(entries)
        songs.update(song_id for song_id, _ in entries)

    return {
        "num_songs": len(songs),
        "unique_hashes": len(db),
        "total_entries": total_entries,
    }


def save_database(db, path):
    """Pickle a database to disk."""
    with open(path, "wb") as f:
        pickle.dump(db, f)


def load_database(path):
    """Load a pickled database. Only open files you trust: pickle can run code."""
    with open(path, "rb") as f:
        return pickle.load(f)
