from shazam_clone.matcher import match_with_offsets, match_without_offsets

# mock fingerprint data for testing
# subject to change once fingerprinting implementation is complete
query = [
    ("hash_a", 0),
    ("hash_b", 1),
    ("hash_c", 2)
]

# inverted index mapping each fingerprint hash to a list
db = {
    "hash_a": [("song_1", 10), ("song_2", 4)],
    "hash_b": [("song_1", 11), ("song_2", 8)],
    "hash_c": [("song_1", 12), ("song_2", 5)]
}

def test_match_without_offsets():
    result = match_without_offsets(query, db)

    assert result == ("song_1", 3)


def test_match_with_offsets():
    result = match_with_offsets(query, db)

    assert result == ("song_1", 10, 3)


def test_matching_with_conflicting_hashes():
    test_db = {
        "hash_a": [("song_1", 10), ("song_2", 4), ("song_2", 20)],
        "hash_b": [("song_1", 11), ("song_2", 8)],
        "hash_c": [("song_1", 12), ("song_2", 5)]
    }

    result = match_without_offsets(query, test_db)

    assert result == ("song_2", 4)

    result = match_with_offsets(query, test_db)

    assert result == ("song_1", 10, 3)


def test_empty_query():
    empty_query = []

    result = match_without_offsets(empty_query, db)

    assert result is None

    result = match_with_offsets(empty_query, db)

    assert result is None


def test_unknown_hash():

    unknown_hash_query = [
        ("hash_x", 21),
        ("hash_y", 41),
        ("hash_z", 67)
    ]

    result = match_without_offsets(unknown_hash_query, db)

    assert result is None

    result = match_with_offsets(unknown_hash_query, db)

    assert result is None


def test_partial_fingerprint():
    partial_hash_query = [
        ("hash_a", 0),
        ("hash_b", 1),
        ("hash_z", 67)
    ]

    result = match_without_offsets(partial_hash_query, db)

    assert result == ("song_1", 2)

    result = match_with_offsets(partial_hash_query, db)

    assert result == ("song_1", 10, 2)
