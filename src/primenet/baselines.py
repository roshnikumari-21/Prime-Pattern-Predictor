"""Non-neural reference algorithms and the baseline classifier table.

These exist so that no neural result is ever reported without the honest
comparison. The motivating observation for this whole project:

    Near 10^6 the prime density is 1/ln(10^6) ~ 7.2%. Trial division by the
    primes below 50 leaves ~ e^-gamma / ln(50) ~ 14.4% of integers, so it
    achieves ~50% precision at 100% recall using ten modulo operations.

Published "prime classifiers" reporting 99% recall at 27% precision are
therefore *losing to ten modulo operations*, which is only visible if the
baseline is actually computed. `baseline_table()` computes it.

Two distinct notions of "test" appear here and must not be confused:

* a **filter** (`trial_division_filter`) is a one-sided classifier: it never
  rejects a prime, but accepts many composites. This is what learned models
  turn out to approximate.
* a **decider** (`is_prime`) is exact.
"""

from __future__ import annotations

from typing import Callable, Iterable, Sequence

import numpy as np

__all__ = [
    "sieve_upto",
    "small_primes",
    "trial_division_certain",
    "trial_division_filter",
    "fermat_test",
    "miller_rabin",
    "deterministic_bases",
    "is_prime",
    "BASELINES",
    "baseline_table",
]


# --------------------------------------------------------------------------
# Sieving
# --------------------------------------------------------------------------


def sieve_upto(limit: int) -> np.ndarray:
    """Boolean array ``is_prime[0..limit]`` via a plain sieve of Eratosthenes.

    Suitable up to ~10^8 (one byte per integer). Beyond that use
    :func:`primenet.data.segmented_sieve`.
    """
    if limit < 1:
        return np.zeros(max(limit + 1, 0), dtype=bool)
    flags = np.ones(limit + 1, dtype=bool)
    flags[:2] = False
    for p in range(2, int(limit**0.5) + 1):
        if flags[p]:
            flags[p * p :: p] = False
    return flags


_SMALL_PRIME_CACHE: dict[int, list[int]] = {}


def small_primes(limit: int = 10_000) -> list[int]:
    """All primes <= ``limit``, cached across calls."""
    if limit not in _SMALL_PRIME_CACHE:
        _SMALL_PRIME_CACHE[limit] = np.flatnonzero(sieve_upto(limit)).tolist()
    return _SMALL_PRIME_CACHE[limit]


# --------------------------------------------------------------------------
# Trial division
# --------------------------------------------------------------------------


def trial_division_certain(n: int) -> bool:
    """Exact primality by trial division to sqrt(n).

    Correct, but the work is O(sqrt(n)) = O(2^(k/2)) for a k-bit input, i.e.
    *exponential in the input length*. This is the routine that fixed-depth
    networks are shown (Phase 2) to be approximating, and the reason that
    approximation cannot be turned into a polynomial-time decider.
    """
    if n < 2:
        return False
    if n < 4:
        return True
    if n % 2 == 0:
        return False
    f = 3
    while f * f <= n:
        if n % f == 0:
            return False
        f += 2
    return True


def trial_division_filter(
    n: int, bound: int = 50, primes: Sequence[int] | None = None
) -> bool:
    """One-sided 'probably prime' filter: no prime <= ``bound`` divides ``n``.

    Never rejects a prime (100% recall by construction). The precision is the
    interesting quantity, and by Mertens' third theorem the surviving fraction
    of integers tends to ``e^-gamma / ln(bound)``.
    """
    if n < 2:
        return False
    if primes is None:
        primes = small_primes(max(bound, 2))
    for p in primes:
        if p > bound:
            break
        if n == p:
            return True
        if n % p == 0:
            return False
    return True


# --------------------------------------------------------------------------
# Fermat / Miller-Rabin
# --------------------------------------------------------------------------


def fermat_test(n: int, base: int = 2) -> bool:
    """Fermat probable-prime test. Fooled by every Carmichael number."""
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0:
        return False
    if base % n == 0:
        return True
    return pow(base, n - 1, n) == 1


def miller_rabin(n: int, bases: Iterable[int]) -> bool:
    """Miller-Rabin strong probable-prime test over the given ``bases``.

    This is the algorithm compiled into network weights in
    :mod:`primenet.construct`; the reference implementation here is what
    ``verify.py`` checks the network against, and it deliberately mirrors the
    structure the network implements: strip powers of two from n-1, one
    modular exponentiation per base, then ``r-1`` repeated squarings.
    """
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    # n - 1 = d * 2^r with d odd
    d = n - 1
    r = 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in bases:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(r - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


# Smallest known deterministic Miller-Rabin base sets, as (upper_bound, bases).
# Below each bound the listed bases decide primality exactly - no error term.
# Sources: Jaeschke (1993), Sorenson & Webster (2015).
_DETERMINISTIC_TABLE: list[tuple[int, tuple[int, ...]]] = [
    (2_047, (2,)),
    (1_373_653, (2, 3)),
    (9_080_191, (31, 73)),
    (25_326_001, (2, 3, 5)),
    (3_215_031_751, (2, 3, 5, 7)),
    (4_759_123_141, (2, 7, 61)),
    (1_122_004_669_633, (2, 13, 23, 1_662_803)),
    (2_152_302_898_747, (2, 3, 5, 7, 11)),
    (3_474_749_660_383, (2, 3, 5, 7, 11, 13)),
    (341_550_071_728_321, (2, 3, 5, 7, 11, 13, 17)),
    (3_825_123_056_546_413_051, (2, 3, 5, 7, 11, 13, 17, 19, 23)),
    # covers all n < 2^64 (~1.845e19) and far beyond
    (318_665_857_834_031_151_167_461, (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)),
    (
        3_317_044_064_679_887_385_961_981,
        (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41),
    ),
]

#: Largest n for which this module (and the constructed network) is exact.
DETERMINISTIC_LIMIT: int = _DETERMINISTIC_TABLE[-1][0]


def deterministic_bases(n: int) -> tuple[int, ...]:
    """Smallest base set that decides primality of ``n`` exactly.

    Raises ``ValueError`` above :data:`DETERMINISTIC_LIMIT`, where no
    unconditional base set is known - the honest failure mode, rather than
    silently degrading to a probabilistic answer.
    """
    for bound, bases in _DETERMINISTIC_TABLE:
        if n < bound:
            return bases
    raise ValueError(
        f"n = {n} exceeds the deterministic Miller-Rabin limit "
        f"{DETERMINISTIC_LIMIT}; no unconditional base set is known"
    )


def is_prime(n: int) -> bool:
    """Exact primality decision for ``n`` < :data:`DETERMINISTIC_LIMIT`.

    Ground truth for the whole project. Polynomial time: O(log n) modular
    multiplications per base, a constant number of bases.
    """
    if n < 2:
        return False
    return miller_rabin(n, deterministic_bases(n))


# --------------------------------------------------------------------------
# The baseline table
# --------------------------------------------------------------------------

#: Named baseline classifiers, all mapping ``int -> bool``. Every neural
#: result in the write-up is reported alongside this table.
BASELINES: dict[str, Callable[[int], bool]] = {
    "always_composite": lambda n: False,
    "always_prime": lambda n: True,
    "odd_only": lambda n: n == 2 or (n > 2 and n % 2 == 1),
    "trial_div_50": lambda n: trial_division_filter(n, 50),
    "trial_div_1e3": lambda n: trial_division_filter(n, 1_000),
    "trial_div_1e4": lambda n: trial_division_filter(n, 10_000),
    "fermat_base2": lambda n: fermat_test(n, 2),
    "miller_rabin_1": lambda n: miller_rabin(n, (2,)),
    "miller_rabin_2": lambda n: miller_rabin(n, (2, 3)),
    "miller_rabin_exact": is_prime,
}


def baseline_table(
    numbers: Sequence[int],
    labels: Sequence[bool] | None = None,
    names: Sequence[str] | None = None,
) -> dict[str, dict[str, float]]:
    """Evaluate every baseline on ``numbers``.

    Returns ``{name: {accuracy, precision, recall, f1, mcc, predicted_positive_rate}}``.
    Labels default to exact primality.
    """
    if labels is None:
        labels = [is_prime(int(n)) for n in numbers]
    y = np.asarray(labels, dtype=bool)
    out: dict[str, dict[str, float]] = {}
    for name in names or BASELINES:
        fn = BASELINES[name]
        pred = np.fromiter((fn(int(n)) for n in numbers), dtype=bool, count=len(numbers))
        out[name] = classification_metrics(y, pred)
    return out


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Accuracy / precision / recall / F1 / MCC for boolean arrays.

    MCC is included because on natural prime density (~1/ln n) accuracy is a
    near-useless metric: predicting "composite" everywhere scores >92% at
    10^6. MCC collapses to 0 for that degenerate classifier.
    """
    y_true = np.asarray(y_true, dtype=bool)
    y_pred = np.asarray(y_pred, dtype=bool)
    tp = int(np.sum(y_true & y_pred))
    tn = int(np.sum(~y_true & ~y_pred))
    fp = int(np.sum(~y_true & y_pred))
    fn = int(np.sum(y_true & ~y_pred))
    total = tp + tn + fp + fn

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    denom = float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn - fp * fn) / np.sqrt(denom)) if denom > 0 else 0.0

    return {
        "accuracy": (tp + tn) / total if total else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mcc": float(mcc),
        "predicted_positive_rate": (tp + fp) / total if total else 0.0,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }
