"""
Match query fingerprints against the inverted index.

Both matchers take a query as [(hash, query_time)] and a database as
{hash: [(song_id, song_time)]}. They return None when nothing matches, and
keep the first candidate counted when scores tie.
"""

from collections import Counter


def match_without_offsets(query, db):
    """Baseline: count shared hashes per song. Returns (song_id, score)."""
    votes = Counter()
    for fingerprint, _ in query:
        for song_id, _ in db.get(fingerprint, ()):
            votes[song_id] += 1

    if not votes:
        return None

    return max(votes.items(), key=lambda item: item[1])


def match_with_offsets(query, db):
    """
    Count shared hashes per (song, time offset). Returns (song_id, offset, score).

    Hashes from the true song all agree on one offset (where the clip starts),
    while chance collisions scatter across many.
    """
    votes = Counter()
    for fingerprint, query_time in query:
        for song_id, song_time in db.get(fingerprint, ()):
            votes[song_id, song_time - query_time] += 1

    if not votes:
        return None

    (song_id, offset), score = max(votes.items(), key=lambda item: item[1])
    return song_id, offset, score
