import random

from shazam_clone.fingerprint import (
    add_song,
    build_database,
    database_stats,
    generate_hashes,
    load_database,
    save_database,
)
from shazam_clone.matcher import match_with_offsets, match_without_offsets

# assumed peak data: (time_frame, freq_bin)

def random_peaks(seed, num_frames=500, peaks_per_frame=3, num_bins=512):
    rng = random.Random(seed)
    peaks = []
    for t in range(num_frames):
        for f in rng.sample(range(num_bins), peaks_per_frame):
            peaks.append((t, f))
    return peaks


def test_basic_pairs():
    peaks = [(0, 100), (2, 200), (5, 300)]

    result = generate_hashes(peaks, fan_out=5, min_dt=1, max_dt=10)

    assert result == [
        ((100, 200, 2), 0),
        ((100, 300, 5), 0),
        ((200, 300, 3), 2),
    ]


def test_fan_out_limit():
    peaks = [(0, 10), (1, 20), (2, 30), (3, 40), (4, 50)]

    result = generate_hashes(peaks, fan_out=2, min_dt=1, max_dt=10)

    # first anchor only pairs with the next 2 peaks
    anchor_0 = [h for h, t in result if t == 0]
    assert anchor_0 == [(10, 20, 1), (10, 30, 2)]


def test_max_dt_window():
    peaks = [(0, 10), (5, 20), (100, 30)]

    result = generate_hashes(peaks, fan_out=5, min_dt=1, max_dt=10)

    # (0 -> 100) and (5 -> 100) are outside the target zone
    assert result == [((10, 20, 5), 0)]


def test_same_frame_not_paired():
    peaks = [(0, 10), (0, 20), (3, 30)]

    result = generate_hashes(peaks, fan_out=5, min_dt=1, max_dt=10)

    assert result == [((10, 30, 3), 0), ((20, 30, 3), 0)]


def test_unsorted_input():
    peaks = [(0, 100), (2, 200), (5, 300)]
    shuffled = [(5, 300), (0, 100), (2, 200)]

    assert generate_hashes(shuffled) == generate_hashes(peaks)


def test_empty_peaks():
    assert generate_hashes([]) == []

    db = {}
    assert add_song(db, "song_1", []) == 0
    assert db == {}


def test_add_song_db_format():
    db = {}
    peaks = [(0, 100), (2, 200)]

    count = add_song(db, "song_1", peaks)

    assert count == 1
    assert db == {(100, 200, 2): [("song_1", 0)]}

    # same hash from another song gets appended, not overwritten
    add_song(db, "song_2", [(7, 100), (9, 200)])
    assert db[(100, 200, 2)] == [("song_1", 0), ("song_2", 7)]


def test_end_to_end_with_matcher():
    songs = {f"song_{i}": random_peaks(seed=i) for i in range(5)}
    db = build_database(songs)

    # query = frames 200-299 of song_3, shifted so the clip starts at frame 0
    start = 200
    clip = [(t - start, f) for t, f in songs["song_3"] if start <= t < start + 100]
    query = generate_hashes(clip)

    song, offset, score = match_with_offsets(query, db)
    assert song == "song_3"
    assert offset == start

    song, score = match_without_offsets(query, db)
    assert song == "song_3"


def test_noisy_query_still_matches():
    songs = {f"song_{i}": random_peaks(seed=i) for i in range(5)}
    db = build_database(songs)

    rng = random.Random(99)
    start = 50
    clip = [(t - start, f) for t, f in songs["song_1"] if start <= t < start + 100]

    # simulate noise: lose half the real peaks, add the same number of fake ones
    clip = [p for p in clip if rng.random() < 0.5]
    clip += [(rng.randrange(100), rng.randrange(512)) for _ in range(len(clip))]

    song, offset, score = match_with_offsets(generate_hashes(clip), db)
    assert song == "song_1"
    assert offset == start


def test_database_stats():
    db = {}
    add_song(db, "song_1", [(0, 100), (2, 200)])
    add_song(db, "song_2", [(0, 100), (2, 200), (4, 300)])

    stats = database_stats(db)

    assert stats["num_songs"] == 2
    assert stats["total_entries"] == 4
    assert stats["unique_hashes"] == 3


def test_save_and_load(tmp_path):
    db = build_database({"song_1": random_peaks(seed=1, num_frames=50)})
    path = tmp_path / "db.pkl"

    save_database(db, path)

    assert load_database(path) == db
