"""Recursive radix-2 Cooley-Tukey FFT in pure Python."""

import cmath


def fft(x):
    """
    Return the discrete Fourier transform of x, whose length must be a power of two.

    T(n) = 2T(n/2) + O(n), so the transform takes O(n log n) time.
    """
    n = len(x)

    if n == 0:
        raise ValueError("FFT input cannot be empty")

    # n & (n - 1) is 0 only when n is a power of two
    if n & (n - 1) != 0:
        raise ValueError("FFT input length must be a power of two")

    if n == 1:
        return x

    # Divide: transform the even- and odd-indexed samples separately
    even = fft(x[::2])
    odd = fft(x[1::2])

    # Combine using butterfly operations
    result = [0j] * n
    for k in range(n // 2):
        twiddle = cmath.exp(-2j * cmath.pi * k / n)
        t = twiddle * odd[k]
        result[k] = even[k] + t
        result[k + n // 2] = even[k] - t

    return result
