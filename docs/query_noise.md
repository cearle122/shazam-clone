# Query and Noise Generation

## `generate_snippet` (`src/shazam_clone/query_generator.py`)

Picks a random start index and slices out the clip. Validation and choosing the index take O(1). Slicing *k* samples is O(k) in time and space for a Python list, and O(1) for a NumPy array because the slice is a view.

## `add_gaussian_noise` (`src/shazam_clone/noise.py`)

Adds white Gaussian noise with variance `P / 10^(SNR/10)`, where `P` is the mean power of the clip. At 0 dB the noise is as powerful as the music. At -5 dB it is about 3.2 times as powerful.

Computing the power, drawing the noise, and adding it each touch all *n* samples once.

## Complexity

| Algorithm | Time | Space |
| --- | --- | --- |
| Snippet (list) | O(k) | O(k) |
| Snippet (NumPy) | O(1) | O(1) |
| Gaussian noise | O(n) | O(n) |
