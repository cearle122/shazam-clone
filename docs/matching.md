# Matching

Implemented in `src/shazam_clone/matcher.py`. Both matchers look up every query hash in the inverted index and return the highest-voted candidate, or `None` when nothing matches. On a tie, the first candidate counted wins.

- **Raw hash count (baseline), `match_without_offsets`:** adds one vote to a song for every matching occurrence and ignores timestamps. Returns the song and its score.
- **Offset voting, `match_with_offsets`:** computes `offset = song_time - query_time` for every match and votes for the `(song, offset)` pair. Returns the song, the estimated offset, and the score.

Hashes from the true song agree on one offset, which is where the clip starts. Chance collisions scatter over many offsets, so they rarely build up a high score.

## Complexity

- *H*: number of query fingerprints
- *R*: number of database entries retrieved, including repeated lookups
- *S*: number of distinct candidate songs
- *K*: number of distinct `(song, offset)` pairs

| Algorithm | Expected time | Space |
| --- | --- | --- |
| Raw hash count | O(H + R) | O(S) |
| Offset voting | O(H + R) | O(K) |

Assuming constant-time dictionary operations, both do O(H) lookups and O(R) counter updates. Selecting the maximum adds O(S) for the baseline and O(K) for offset voting. Both are bounded by R.

`tests/test_matcher.py` covers both matchers, offset estimation, conflicting hashes, empty queries, unknown hashes, and partial matches.
