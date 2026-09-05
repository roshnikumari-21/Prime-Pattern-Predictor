"""Datasets, samplers, and the adversarial evaluation suite.

Design note: integers are carried as **Python ints in plain lists**, never as
numpy int64. At 64 bits the values overflow int64 silently, and a silent
overflow in the ground-truth labels would invalidate every number in the
write-up. Conversion to tensors happens only in :mod:`primenet.encodings`,
after the values have been split into limbs.

The adversarial suite is the part that separates a real primality decider from
a memorised sieve. Every published "prime classifier" we are aware of scores at
or near chance on ``hard_composites`` and ``strong_pseudoprimes_2``, because
those sets are constructed to defeat exactly the small-prime-divisibility
shortcut that gradient descent finds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .baselines import fermat_test, is_prime, miller_rabin, sieve_upto, small_primes

__all__ = [
    "Dataset",
    "segmented_sieve",
    "primes_in_range",
    "sample_by_bitlength",
    "carmichael_numbers",
    "strong_pseudoprimes",
    "hard_composites",
    "large_semiprimes",
    "adversarial_suite",
]


@dataclass
class Dataset:
    """A labelled set of integers plus provenance for the write-up."""

    numbers: list[int]
    labels: list[bool]
    name: str = "unnamed"
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.numbers)

    @property
    def positive_rate(self) -> float:
        return sum(self.labels) / len(self.labels) if self.labels else 0.0

    def __repr__(self) -> str:
        return (
            f"Dataset({self.name!r}, n={len(self)}, "
            f"prime_rate={self.positive_rate:.4f})"
        )


# --------------------------------------------------------------------------
# Sieving over ranges
# --------------------------------------------------------------------------


def segmented_sieve(lo: int, hi: int, segment: int = 1 << 20) -> np.ndarray:
    """Boolean array for the half-open range ``[lo, hi)``.

    Memory is O(segment + sqrt(hi)) rather than O(hi), so this reaches 10^12
    without a 10^12-byte allocation. Returned array is indexed by ``n - lo``.
    """
    if hi <= lo:
        return np.zeros(0, dtype=bool)
    base = small_primes(int(hi**0.5) + 1)
    out = np.ones(hi - lo, dtype=bool)
    if lo < 2:
        out[: min(2, hi) - lo] = False
    for p in base:
        if p * p >= hi:
            break
        # first multiple of p that is >= lo and >= p*p
        start = max(p * p, ((lo + p - 1) // p) * p)
        if start >= hi:
            continue
        out[start - lo :: p] = False
    # primes below sqrt(hi) that fall inside the window were cleared by their
    # own p*p only if p*p < hi; restore the ones that are genuinely prime
    for p in base:
        if lo <= p < hi:
            out[p - lo] = True
    return out


def primes_in_range(lo: int, hi: int) -> list[int]:
    """All primes in ``[lo, hi)``."""
    flags = segmented_sieve(lo, hi)
    return (np.flatnonzero(flags) + lo).tolist()


# --------------------------------------------------------------------------
# Samplers
# --------------------------------------------------------------------------


def sample_by_bitlength(
    bits: int,
    count: int,
    rng: np.random.Generator | None = None,
    balanced: bool = True,
    max_tries: int | None = None,
) -> Dataset:
    """Sample ``count`` integers of exactly ``bits`` bits.

    ``balanced=True`` gives a 50/50 prime/composite split (the standard ML
    setup, and the one that makes accuracy comparable across bit-lengths).
    ``balanced=False`` samples uniformly from the range, giving the *natural*
    prime density ~ 2/ln(2^bits) - under which "always composite" scores
    >95% accuracy and MCC exposes it as worthless.
    """
    rng = rng or np.random.default_rng(0)
    lo, hi = 1 << (bits - 1), 1 << bits
    max_tries = max_tries or count * 500

    if not balanced:
        nums = [int(rng.integers(lo, hi)) for _ in range(count)]
        return Dataset(
            numbers=nums,
            labels=[is_prime(n) for n in nums],
            name=f"uniform_{bits}bit",
            meta={"bits": bits, "balanced": False},
        )

    want = count // 2
    primes: list[int] = []
    composites: list[int] = []
    tries = 0
    while (len(primes) < want or len(composites) < count - want) and tries < max_tries:
        tries += 1
        n = int(rng.integers(lo, hi))
        if is_prime(n):
            if len(primes) < want:
                primes.append(n)
        elif len(composites) < count - want:
            composites.append(n)

    if len(primes) < want or len(composites) < count - want:
        raise RuntimeError(
            f"could not fill a balanced {bits}-bit sample in {max_tries} draws "
            f"(got {len(primes)} primes, {len(composites)} composites)"
        )

    nums = primes + composites
    labels = [True] * len(primes) + [False] * len(composites)
    order = rng.permutation(len(nums))
    return Dataset(
        numbers=[nums[i] for i in order],
        labels=[labels[i] for i in order],
        name=f"balanced_{bits}bit",
        meta={"bits": bits, "balanced": True, "draws": tries},
    )


# --------------------------------------------------------------------------
# Adversarial sets
# --------------------------------------------------------------------------


def carmichael_numbers(limit: int = 10**6) -> list[int]:
    """Carmichael numbers below ``limit``, via Korselt's criterion.

    n is Carmichael iff n is composite, squarefree, and (p-1) | (n-1) for
    every prime p | n. These pass the Fermat test to *every* coprime base, so
    ``fermat_base2`` in the baseline table scores 0% on them - which is the
    point of including them.
    """
    flags = sieve_upto(limit)
    smallest_factor = _smallest_prime_factor(limit)
    out: list[int] = []
    for n in range(3, limit, 2):
        if flags[n]:
            continue
        m, ok, squarefree = n, True, True
        while m > 1:
            p = int(smallest_factor[m])
            m //= p
            if m % p == 0:
                squarefree = False
                break
            if (n - 1) % (p - 1) != 0:
                ok = False
                break
        if ok and squarefree:
            out.append(n)
    return out


def strong_pseudoprimes(base: int = 2, limit: int = 10**6) -> list[int]:
    """Composites that pass Miller-Rabin to ``base``.

    Generated rather than hard-coded, so the list is verifiable and extends to
    any limit. These are the inputs on which a single-base test fails, and the
    reason the constructed network uses a full deterministic base set.
    """
    flags = sieve_upto(limit)
    return [
        n
        for n in range(3, limit, 2)
        if not flags[n] and miller_rabin(n, (base,))
    ]


def _smallest_prime_factor(limit: int) -> np.ndarray:
    """``spf[n]`` = smallest prime factor of n, for n <= limit."""
    spf = np.zeros(limit + 1, dtype=np.int64)
    for i in range(2, limit + 1):
        if spf[i] == 0:
            spf[i::i] = np.where(spf[i::i] == 0, i, spf[i::i])
    return spf


def hard_composites(
    bits: int = 32,
    count: int = 1000,
    min_factor: int = 10_000,
    rng: np.random.Generator | None = None,
) -> list[int]:
    """Composites with **no prime factor below ``min_factor``**.

    This is the single most discriminating evaluation set in the project. Any
    classifier that has learned small-prime divisibility - which is what
    fixed-depth networks demonstrably learn - labels all of these "prime" and
    scores 0% here while still reporting >90% accuracy on a random test set.

    Both factors must exceed ``min_factor``, so ``bits`` has to be at least
    ``2 * min_factor.bit_length()``: with ``min_factor = 10^4`` the smallest
    such composite is above 10^8, i.e. 27 bits. Raises ``ValueError`` rather
    than quietly relaxing the constraint, since a "hard" set built from small
    factors would silently stop testing the thing it exists to test.
    """
    rng = rng or np.random.default_rng(0)
    half = bits // 2
    if (1 << half) <= 2 * min_factor:
        raise ValueError(
            f"cannot build {bits}-bit composites with both factors above "
            f"{min_factor}: need at least {2 * (min_factor.bit_length() + 1)} bits"
        )
    out: list[int] = []
    guard = 0
    while len(out) < count and guard < count * 1000:
        guard += 1
        p = _random_prime(half, rng, floor=min_factor)
        q = _random_prime(bits - half, rng, floor=min_factor)
        n = p * q
        if n.bit_length() == bits:
            out.append(n)
    return out


def large_semiprimes(
    bits: int = 32, count: int = 1000, rng: np.random.Generator | None = None
) -> list[int]:
    """Products of two primes of roughly equal size (RSA-shaped composites)."""
    return hard_composites(bits=bits, count=count, min_factor=3, rng=rng)


def _random_prime(bits: int, rng: np.random.Generator, floor: int = 2) -> int:
    lo, hi = max(1 << (bits - 1), floor), 1 << bits
    if lo >= hi:
        raise ValueError(f"no room for a {bits}-bit prime above {floor}")
    while True:
        n = int(rng.integers(lo, hi)) | 1
        if n < hi and is_prime(n):
            return n


def adversarial_suite(
    bits: int = 32,
    count: int = 1000,
    limit: int = 10**6,
    rng: np.random.Generator | None = None,
) -> dict[str, Dataset]:
    """The full adversarial evaluation suite.

    Each entry mixes the adversarial composites with an equal number of true
    primes of matching size, so a classifier cannot score well by answering a
    constant. Reported per-set in the results table.
    """
    rng = rng or np.random.default_rng(0)

    def _with_primes(composites: list[int], name: str, nbits: int) -> Dataset:
        primes = [_random_prime(nbits, rng) for _ in range(len(composites))]
        nums = composites + primes
        labels = [False] * len(composites) + [True] * len(primes)
        order = rng.permutation(len(nums))
        return Dataset(
            numbers=[nums[i] for i in order],
            labels=[labels[i] for i in order],
            name=name,
            meta={"bits": nbits, "adversarial": True},
        )

    out: dict[str, Dataset] = {}
    lb = max(20, limit.bit_length())
    out["carmichael"] = _with_primes(carmichael_numbers(limit), "carmichael", lb)
    out["strong_pseudoprimes_2"] = _with_primes(
        strong_pseudoprimes(2, limit), "strong_pseudoprimes_2", lb
    )
    # These two need enough room for two large factors; skipped rather than
    # weakened when `bits` is too small to build them honestly.
    for name, fn in (
        ("hard_composites", hard_composites),
        ("large_semiprimes", large_semiprimes),
    ):
        try:
            out[name] = _with_primes(fn(bits, count, rng=rng), name, bits)
        except ValueError as exc:
            print(f"  [skip] adversarial/{name}: {exc}")
    return out
