# Experiment Runner Complexity Analysis

The experiment runner is implemented in `src/shazam_clone/experiments.py`, the evaluation
metrics are in `src/shazam_clone/evaluation.py`, and CSV export is in `src/shazam_clone/reporting.py`.

## Variables

- *S*: number of songs
- *Q*: number of queries per condition
- *L*: number of audio samples in one query
- *H*: number of fingerprints in one query
- *R*: number of database entries returned while matching one query
- *K*: number of song-offset combinations counted while matching
- *C*: total number of experimental configurations
- *Tfp*: time required to fingerprint one query

The published accuracy run (`experiments/run_accuracy.py`) covers 24 configurations: 3 durations x 4 noise levels x 2 matching modes, all with pair fingerprints. The runner accepts other fingerprint schemes if the caller supplies a fingerprint function and database for each, but only pair hashing is implemented here.

## Summary

| Operation | Time complexity | Space complexity |
| --- | --- | --- |
| `generate_query_manifest` | O(S log S + Q) | O(S + Q) |
| `materialize_queries` | O(Q x L) | O(Q x L) |
| `run_experiment` | O(Q x (Tfp + H + R) + Q log Q) | O(Q + H + K) |
| `run_all_experiments` | O(C x Q x (L + Tfp + H + R + log Q)) | O(C x Q + Q x L + H + K) |
| `export_csv_reports` | O(C x Q) | O(C) |

Raw matching uses one counter per candidate song, which is no larger than the
number of song-offset combinations used in the space bound.

## Query generation

`generate_query_manifest` scans the songs, sorts the eligible song ids, and
generates *Q* query descriptions. This takes O(S log S + Q) time and O(S + Q)
space.

`materialize_queries` slices the audio for every query and optionally adds
Gaussian noise. It takes O(Q x L) time and O(Q x L) space.

## Experiment execution

For every query, `run_experiment` generates fingerprints and performs matching.
Fingerprinting takes *Tfp* time. Matching takes O(H + R) expected time. The
median runtime calculation sorts *Q* runtime values, adding O(Q log Q) time.

The complete time complexity is:

O(Q x (Tfp + H + R) + Q log Q)

The results, query fingerprints, and matcher counters require:

O(Q + H + K) space

`run_all_experiments` repeats this process for all *C* configurations. It also
materializes the audio queries and stores all configuration results. Its total
complexity is:

- Time: O(C x Q x (L + Tfp + H + R + log Q))
- Space: O(C x Q + Q x L + H + K)

Database construction and database storage are not included because the
database is supplied to the experiment runner.

## Evaluation metrics

| Function | Time complexity | Space complexity |
| --- | --- | --- |
| `calculate_accuracy` | O(Q) | O(1) |
| `calculate_average_runtime` | O(Q) | O(1) |
| `calculate_median_runtime` | O(Q log Q) | O(Q) |
| `calculate_offset_metrics` | O(Q) | O(Q) |

## CSV reporting

The CSV reporter writes one row for each query and one summary row for each
configuration. With *C* configurations and *Q* queries per configuration, it
takes O(C x Q) time and O(C) space.
