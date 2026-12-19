"""Independent-sample order-statistic interval for a continuous population p99.

Prints one-based sample ranks. Rank n+1 denotes an unbounded upper endpoint.
This calculation does not account for correlation or establish millisecond precision.
"""

from math import exp, lgamma, log


def interval(n: int, p: float = 0.99):
    probabilities = [
        exp(lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1) + k * log(p) + (n - k) * log(1 - p))
        for k in range(n + 1)
    ]
    total = 0
    lower = upper = None
    for k, probability in enumerate(probabilities):
        total += probability
        if lower is None and total >= 0.025:
            lower = k
        if upper is None and total >= 0.975:
            upper = k
    return lower, upper + 1, sum(probabilities[lower : upper + 1])


if __name__ == "__main__":
    for size in (200, 1000, 5000):
        print(size, interval(size))
