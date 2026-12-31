"""Two small statistics used to report the evaluation honestly on small question sets."""

from math import comb, sqrt


def wilson(successes, n, z=1.96):
    """95% Wilson score interval for a proportion; behaves sensibly for small n and for 0 or n successes."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(only_first, only_second):
    """Two-sided exact McNemar p-value for paired yes/no outcomes: `only_first` items were right
    under the first setting only, `only_second` under the second only."""
    n = only_first + only_second
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(0, min(only_first, only_second) + 1)) / 2 ** n
    return min(1.0, 2 * tail)
