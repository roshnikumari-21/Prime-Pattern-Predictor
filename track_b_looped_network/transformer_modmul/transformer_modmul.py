"""Transformer modmul: learn modular arithmetic, then loop it into a primality decider.

The rest of this project shows two things. A frozen, hand-built network
(``MillerRabinLoopNet``, 30 parameters) decides primality exactly by *looping*
a constant-depth arithmetic block O(k) times. Every fixed-depth *trained*
network fails, and fails in the specific way the TC^0 argument predicts.

This experiment closes the gap between those two results by asking the obvious next
question:

    Can the arithmetic block itself be **learned** rather than compiled,
    and does the loop still work when its body is a neural network?

This is the only part of the project where "a network genuinely learns
something about primality" is on the table, because it is the only part where
the thing being learned (modular arithmetic) is actually learnable -- unlike
the prime indicator sequence, which is asymptotically algorithmically random.

Four stages
-----------
``modmul``
    Train a decoder-only transformer on ``(a * b) mod n`` with a **variable**
    modulus, digits little-endian in base ``--base``. Three output formats,
    forming a depth ladder for one multiplication -- same weights, same width,
    more sequential tokens:

    * ``direct``     -- emit ``c`` straight away.
    * ``scratchpad`` -- emit the full product ``p = a*b``, then the quotient
      ``q = p // n``, then ``c = p - q*n``.
    * ``longform``   -- emit the running accumulator after each partial
      product, then one quotient digit and the running remainder for each
      long-division step, then ``q``, then ``c``. Every emitted digit now
      depends on a bounded local computation.

    That ladder is the project's thesis restated at the level of a single
    multiplication, and it is the setting of Merrill & Sabharwal's
    chain-of-thought result (arXiv:2310.07923).

``modexp``
    Train on ``a^b mod n`` directly (expected to fail: it is a deep
    computation with no shallow shortcut), and with a square-and-multiply
    **trace** as the scratchpad (expected to work: the loop is written out).

``compose``
    Take the trained ``modmul`` block and loop it in square-and-multiply, the
    way ``loopnet.py`` loops its compiled block. Measure per-operation exact
    accuracy two ways -- on the exact trajectory (``per_op_teacher``) and on
    the block's own drifting one (``per_op_inloop``) -- and end-to-end
    exactness after ``m`` chained operations, against the predicted ``p^m``
    decay. **This is the headline measurement**: it says how exact a learned
    arithmetic block must be before a loop over it survives.

``decide``
    Run Fermat base 2 and deterministic Miller-Rabin with the learned block in
    place of ``pow(a, d, n)``, and score the resulting primality decisions
    against the project's baseline table and adversarial suite. Every learned
    row is printed next to an *oracle* row -- the identical procedure with
    exact arithmetic -- so any gap is attributable to the learned block alone
    and to nothing else.

Scoping, stated up front
------------------------
The same honest scoping as ``loopnet.py`` applies, and for the same reason.
Host-side: the loop control, the bit test on the exponent, writing
``n - 1 = d * 2^r``, and a small-prime pre-pass over factors <= 37. Inside the
network: every modular multiplication, which is the part that carries the
complexity.

One concession ``loopnet.py`` does not make: operands are reduced mod ``n``
before each call, so the digit representation stays well formed. In a correct
chain this never fires, because a correct modular multiplication cannot return
a value >= ``n``; it only fires after the learned block has already answered
wrongly. ``LearnedModMul.oor_rate`` reports how often, and it is printed in
every table rather than left implicit.

Self-contained
--------------
Needs only ``numpy`` and ``torch``; it does not import ``primenet``. The
sieve, the deterministic Miller-Rabin oracle, the adversarial suite and the
metrics are all reimplemented here so the file can be pasted into a Kaggle
notebook as-is.

Usage::

    python transformer_modmul.py --quick                      # smoke test
    python transformer_modmul.py --total-budget 260           # the real run, 260 min
    python transformer_modmul.py                              # fixed per-stage budgets
    python transformer_modmul.py --stages modmul --format direct
    python transformer_modmul.py --stages compose,decide --load ckpt_modmul.pt
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import random
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================================================
# 1. Number theory: the oracle, the baselines, the adversarial suite
# ==========================================================================


def sieve_upto(limit: int) -> np.ndarray:
    """Boolean primality flags for ``0..limit``."""
    flags = np.ones(limit + 1, dtype=bool)
    flags[:2] = False
    for p in range(2, int(limit**0.5) + 1):
        if flags[p]:
            flags[p * p :: p] = False
    return flags


def spf_sieve(limit: int) -> np.ndarray:
    """spf[i] = smallest prime factor of i; 0 marks a prime (and 0, 1)."""
    spf = np.zeros(limit + 1, dtype=np.int64)
    for p in range(2, int(limit**0.5) + 1):
        if spf[p] == 0:
            view = spf[p * p :: p]
            view[view == 0] = p
    return spf


_SMALL_PRIMES_CACHE: dict[int, list[int]] = {}


def small_primes(limit: int = 10_000) -> list[int]:
    if limit not in _SMALL_PRIMES_CACHE:
        _SMALL_PRIMES_CACHE[limit] = np.flatnonzero(sieve_upto(limit)).tolist()
    return _SMALL_PRIMES_CACHE[limit]


def strong_probable_prime(n: int, base: int) -> bool:
    """The strong probable-prime test to one base, with **no** shortcuts.

    Kept separate from :func:`miller_rabin` on purpose. ``miller_rabin`` opens
    with a small-prime pre-pass, which is a correct optimisation when the
    question is "is n prime" -- but it is wrong when the question is "does n
    *pass* this test", because it answers ``False`` for every composite with a
    factor below 38 without running the test at all. Generating the base-2
    strong pseudoprime set with the pre-pass version silently drops 2047,
    3277, 4033, 4681, 15841, 29341, ... -- roughly half the set below 10^6,
    and precisely the famous ones.
    """
    if n < 3 or n % 2 == 0:
        return n == 2
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    a = base % n
    if a == 0:
        return True
    x = pow(a, d, n)
    if x == 1 or x == n - 1:
        return True
    for _ in range(r - 1):
        x = x * x % n
        if x == n - 1:
            return True
    return False


def miller_rabin(n: int, bases) -> bool:
    """Exact Miller-Rabin with the given witness bases (host arithmetic)."""
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    return all(strong_probable_prime(n, a) for a in bases)


# Deterministic base sets (Jaeschke / Sorenson-Webster). Below 3.2e18 the
# first twelve primes are a proof, not a probabilistic test.
_DETERMINISTIC = [
    (2_047, (2,)),
    (1_373_653, (2, 3)),
    (9_080_191, (31, 73)),
    (25_326_001, (2, 3, 5)),
    (3_215_031_751, (2, 3, 5, 7)),
    (4_759_123_141, (2, 7, 61)),
    (1_122_004_669_633, (2, 13, 23, 1662803)),
    (2_152_302_898_747, (2, 3, 5, 7, 11)),
    (3_474_749_660_383, (2, 3, 5, 7, 11, 13)),
    (341_550_071_728_321, (2, 3, 5, 7, 11, 13, 17)),
    (3_825_123_056_546_413_051, (2, 3, 5, 7, 11, 13, 17, 19, 23)),
    (318_665_857_834_031_151_167_461, (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)),
]


def is_prime(n: int) -> bool:
    """Exact primality, used only as ground truth."""
    if n < 2:
        return False
    for bound, bases in _DETERMINISTIC:
        if n < bound:
            return miller_rabin(n, bases)
    raise ValueError(f"no unconditional base set known for n = {n}")


def trial_division_filter(n: int, primes: list[int]) -> bool:
    """Reject n if any prime in ``primes`` divides it. Never rejects a prime."""
    if n < 2:
        return False
    for p in primes:
        if p * p > n:
            return True
        if n % p == 0:
            return n == p
    return True


def random_prime(bits: int, rnd: random.Random, floor: int = 2) -> int:
    lo, hi = max(1 << (bits - 1), floor), 1 << bits
    if lo >= hi:
        raise ValueError(f"no room for a {bits}-bit prime above {floor}")
    while True:
        n = rnd.randrange(lo, hi) | 1
        if n < hi and is_prime(n):
            return n


def carmichael_numbers(limit: int = 10**6) -> list[int]:
    """Korselt's criterion. These pass Fermat to *every* coprime base."""
    flags = sieve_upto(limit)
    spf = spf_sieve(limit)
    out: list[int] = []
    for n in range(3, limit, 2):
        if flags[n]:
            continue
        m, ok, squarefree = n, True, True
        while m > 1:
            p = int(spf[m]) or m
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
    """Composites that pass the strong probable-prime test to ``base``.

    The whole set, 2047 and 3277 included -- see
    :func:`strong_probable_prime` for why that needs saying.
    """
    flags = sieve_upto(limit)
    return [
        n for n in range(3, limit, 2)
        if not flags[n] and strong_probable_prime(n, base)
    ]


def hard_composites(
    bits: int, count: int, rnd: random.Random, min_factor: int = 10_000
) -> list[int]:
    """Composites with **no prime factor below ``min_factor``**.

    The most discriminating set in the project: a sieve cannot touch these, so
    any model scoring above chance here is not running a sieve.
    """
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
        p = random_prime(half, rnd, floor=min_factor)
        q = random_prime(bits - half, rnd, floor=min_factor)
        n = p * q
        if n.bit_length() == bits:
            out.append(n)
    return out


def balanced_sample(bits: int, count: int, rnd: random.Random):
    """``count`` integers of exactly ``bits`` bits, 50/50 prime/composite."""
    lo, hi = 1 << (bits - 1), 1 << bits
    primes: list[int] = []
    composites: list[int] = []
    want = count // 2
    while len(primes) < want or len(composites) < count - want:
        n = rnd.randrange(lo, hi)
        if is_prime(n):
            if len(primes) < want:
                primes.append(n)
        elif len(composites) < count - want:
            composites.append(n)
    nums = primes + composites
    labels = [True] * len(primes) + [False] * len(composites)
    order = list(range(len(nums)))
    rnd.shuffle(order)
    return [nums[i] for i in order], [labels[i] for i in order]


def range_sample(lo: int, hi: int, cap: int, rnd: random.Random):
    """Integers from ``[lo, hi)`` with their **natural** prime density.

    Every integer in the range when there are at most ``cap`` of them,
    otherwise ``cap`` distinct ones drawn without replacement. Unlike
    :func:`balanced_sample` this is not 50/50: near 10^6 only about 7% of
    integers are prime, so "always composite" scores 93% accuracy and MCC is
    the only honest number. This is the same setup as ``the 1M run``,
    which is what makes a result here comparable to that table.
    """
    lo = max(2, lo)
    if hi <= lo:
        raise ValueError(f"empty range [{lo}, {hi})")
    pool = range(lo, hi)
    nums = list(pool) if len(pool) <= cap else rnd.sample(pool, cap)
    nums.sort()
    return nums, [is_prime(n) for n in nums]


def effective_min_factor(bits: int, want: int) -> int:
    """The largest usable smallest-prime-factor floor at ``bits`` bits.

    ``hard_composites`` needs two primes above the floor whose product has
    exactly ``bits`` bits, so the floor cannot exceed roughly ``2^(bits/2)``.
    Rather than skipping the set at narrow widths -- it is the project's most
    important control -- the floor is lowered and the actual value is reported,
    so nobody reads "hard composites" as meaning more than it does.
    """
    cap = (1 << (bits // 2)) // 2 - 1
    return max(3, min(want, cap))


def adversarial_suite(
    bits: int,
    count: int,
    rnd: random.Random,
    limit: int = 10**6,
    hard_spf: int = 10_000,
):
    """The project's adversarial sets, each mixed 50/50 with true primes."""

    def with_primes(composites: list[int], nbits: int | None = None):
        """Pair each composite with a prime of the *same bit width*.

        ``nbits`` fixes the width for sets whose composites are all one size;
        left as None, every composite gets a prime matched to its own width.
        Matching matters twice: a set whose primes are wider or narrower than
        its composites is separable on magnitude alone, and a prime one bit
        wider than the trained block cannot be evaluated at all -- the
        earlier version silently dropped every such prime and left two of the
        four adversarial sets with no primes in them.
        """
        widths = [nbits or c.bit_length() for c in composites]
        primes = [random_prime(max(3, w), rnd) for w in widths]
        nums = composites + primes
        labels = [False] * len(composites) + [True] * len(primes)
        order = list(range(len(nums)))
        rnd.shuffle(order)
        return [nums[i] for i in order], [labels[i] for i in order]

    out: dict[str, tuple[list[int], list[bool]]] = {}
    out["carmichael"] = with_primes(carmichael_numbers(limit)[:count])
    out["strong_pseudoprimes_2"] = with_primes(strong_pseudoprimes(2, limit)[:count])
    mf = effective_min_factor(bits, hard_spf)
    if mf < hard_spf:
        note(f"**Note.** `hard_composites` at {bits} bits uses a smallest-factor "
             f"floor of {mf}, not {hard_spf}: two primes above {hard_spf} do not "
             f"fit. Trial division below {mf} still cannot catch them, but trial "
             f"division below {hard_spf} can. Read the column with that in mind, "
             f"and rerun wider for the strong version.")
    for name, floor in (("hard_composites", mf), ("large_semiprimes", 3)):
        try:
            out[name] = with_primes(hard_composites(bits, count, rnd, floor), bits)
        except ValueError as exc:
            print(f"  [skip] adversarial/{name}: {exc}")
    return out


def metrics(y_true, y_pred) -> dict:
    """Accuracy / precision / recall / MCC. MCC because primes are rare."""
    y_true = np.asarray(y_true, dtype=bool)
    y_pred = np.asarray(y_pred, dtype=bool)
    tp = int((y_true & y_pred).sum())
    tn = int((~y_true & ~y_pred).sum())
    fp = int((~y_true & y_pred).sum())
    fn = int((y_true & ~y_pred).sum())
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "accuracy": (tp + tn) / max(1, len(y_true)),
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "mcc": ((tp * tn - fp * fn) / denom) if denom else 0.0,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


# ==========================================================================
# 2. Task encoding: integers as little-endian digit sequences
# ==========================================================================
#
# Digits are emitted least-significant first. That is not cosmetic: carries in
# multiplication propagate from the bottom up, so LSB-first output lets each
# generated digit condition on the carry that produced it. MSB-first forces
# the model to predict the top digit before the carries into it are known,
# and it is the single biggest cause of failure on learned multiplication.


@dataclass(frozen=True)
class Vocab:
    """Token ids. Digits occupy ``0..base-1``; markers follow."""

    base: int

    @property
    def PAD(self) -> int:
        return self.base + 0

    @property
    def BOS(self) -> int:
        return self.base + 1

    @property
    def EOS(self) -> int:
        return self.base + 2

    @property
    def M_A(self) -> int:
        return self.base + 3

    @property
    def M_B(self) -> int:
        return self.base + 4

    @property
    def M_N(self) -> int:
        return self.base + 5

    @property
    def M_E(self) -> int:
        return self.base + 6

    @property
    def M_P(self) -> int:
        return self.base + 7

    @property
    def M_Q(self) -> int:
        return self.base + 8

    @property
    def M_C(self) -> int:
        return self.base + 9

    @property
    def M_T(self) -> int:
        return self.base + 10

    @property
    def size(self) -> int:
        return self.base + 11


def to_digits(x: int, length: int, base: int) -> list[int]:
    """``x`` as exactly ``length`` little-endian base-``base`` digits."""
    out = [0] * length
    for i in range(length):
        out[i] = x % base
        x //= base
    if x:
        raise ValueError(f"value does not fit in {length} base-{base} digits")
    return out


def from_digits(ds, base: int) -> int:
    v = 0
    for d in reversed(list(ds)):
        v = v * base + int(d)
    return v


class Example:
    """One training/eval sequence, with everything decoding needs.

    ``ids``       full token sequence (prompt + answer).
    ``template``  same length; ``-1`` where the model must generate, otherwise
                  the forced token. Structural markers inside the answer are
                  forced at decode time, so the model is only ever credited or
                  blamed for *digits*.
    ``prompt_len`` index where the answer begins.
    ``slices``    name -> (start, end) into ``ids`` for scoring.
    """

    __slots__ = ("ids", "template", "prompt_len", "slices")

    def __init__(self, ids, template, prompt_len, slices):
        self.ids = ids
        self.template = template
        self.prompt_len = prompt_len
        self.slices = slices


class Task:
    """Builds sequences for one (operation, output format) pair."""

    def __init__(self, op: str, fmt: str, base: int, max_bits: int, exp_bits: int = 0):
        if op not in ("modmul", "modexp"):
            raise ValueError(f"unknown op {op!r}")
        if fmt not in ("direct", "scratchpad", "longform"):
            raise ValueError(f"unknown format {fmt!r}")
        if op == "modexp" and fmt == "longform":
            raise ValueError("longform is a modmul format; use scratchpad for modexp")
        self.op = op
        self.fmt = fmt
        self.base = base
        self.max_bits = max_bits
        self.v = Vocab(base)
        # digits needed for a value below 2**max_bits
        self.L = math.ceil(max_bits / math.log2(base))
        # exponent bit budget for the square-and-multiply trace
        self.exp_bits = exp_bits or max_bits
        self.seq_len = len(self.build(3, 2, 5).ids)

    # -- sequence construction ------------------------------------------
    def build(self, a: int, b: int, n: int) -> Example:
        """One sequence for ``(a, b, n)``.

        Operands are reduced mod ``n`` first. The block's contract is
        ``a, b < n``, and inside a correct loop they always are -- a correct
        modular multiplication cannot return a value >= n. It only bites when
        the learned block has *already* returned a wrong answer that happens
        to be too large, at which point the chain is wrong regardless. Left
        unreduced, ``q = a*b // n`` would not fit the quotient field and the
        sequence could not be built at all.

        It is still a host-side modular reduction, so :class:`LearnedModMul`
        counts how often it fires and reports the rate. See ``oor_rate``.
        """
        v, L, B = self.v, self.L, self.base
        m = max(n, 1)
        a, b = a % m, (b % m if self.op == "modmul" else b)
        ids: list[int] = [v.BOS, v.M_A]
        ids += to_digits(a, L, B)
        ids += [v.M_B if self.op == "modmul" else v.M_E]
        ids += to_digits(b, L, B)
        ids += [v.M_N]
        ids += to_digits(n, L, B)
        template = list(ids)  # prompt is forced
        prompt_len = len(ids)
        slices: dict[str, tuple[int, int]] = {}

        def emit(marker: int, value_digits: list[int], name: str | None = None):
            ids.append(marker)
            template.append(marker)
            start = len(ids)
            ids.extend(value_digits)
            template.extend([-1] * len(value_digits))
            if name:
                slices[name] = (start, start + len(value_digits))

        if self.op == "modmul":
            p, q, c = a * b, (a * b) // n, (a * b) % n
            if self.fmt == "scratchpad":
                emit(v.M_P, to_digits(p, 2 * L, B), "p")
                emit(v.M_Q, to_digits(q, L, B), "q")
            elif self.fmt == "longform":
                # Schoolbook long multiplication: the running accumulator after
                # each partial product a * b_j * B^j. Every emitted digit now
                # depends on a bounded local computation instead of the whole
                # L x L product at once.
                acc, partials = 0, []
                for j, bd in enumerate(to_digits(b, L, B)):
                    acc += a * bd * (B**j)
                    partials.extend(to_digits(acc, 2 * L, B))
                emit(v.M_P, partials, "partials")
                # Schoolbook long division of p by n, most significant digit
                # first: one quotient digit and the running remainder per step.
                pdig = to_digits(p, 2 * L, B)
                rem, division = 0, []
                for i in range(2 * L - 1, -1, -1):
                    rem = rem * B + pdig[i]
                    qd = rem // n  # < B, since rem < n*B on entry
                    rem -= qd * n
                    division.append(qd)
                    division.extend(to_digits(rem, L, B))
                emit(v.M_T, division, "division")
                emit(v.M_Q, to_digits(q, L, B), "q")
            emit(v.M_C, to_digits(c, L, B), "c")
        else:
            c = pow(a, b, n)
            if self.fmt == "scratchpad":
                trace: list[int] = []
                r = 1 % n
                for i in range(self.exp_bits - 1, -1, -1):
                    r = r * r % n
                    trace.extend(to_digits(r, L, B))
                    if (b >> i) & 1:
                        r = r * a % n
                    trace.extend(to_digits(r, L, B))
                emit(v.M_T, trace, "trace")
            emit(v.M_C, to_digits(c, L, B), "c")

        ids.append(v.EOS)
        template.append(v.EOS)
        return Example(ids, template, prompt_len, slices)


# -- training distribution --------------------------------------------------
#
# The mixture matters more than the model. A block trained only on uniform
# (a, b) is never asked for a squaring, and square-and-multiply is *mostly*
# squarings -- so a uniform-only block collapses the moment it is looped.
# These components are exactly the calls the loop will make.

SMALL_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)

MIX_DEFAULT = {
    "square": 0.35,  # r <- r*r mod n, the dominant in-loop call
    "small_b": 0.20,  # r <- r*base mod n, the conditional multiply
    "small_a": 0.10,  # operands near 1, incl. the leading r = 1 steps
    "uniform": 0.35,
}


def sample_modmul(rnd: random.Random, min_bits: int, max_bits: int, mix: dict):
    """One (a, b, n) triple from the in-loop mixture. ``n`` is always odd."""
    bits = rnd.randint(min_bits, max_bits)
    n = rnd.randrange(1 << (bits - 1), 1 << bits) | 1
    if n < 3:
        n = 3
    u = rnd.random()
    acc = 0.0
    kind = "uniform"
    for name, w in mix.items():
        acc += w
        if u < acc:
            kind = name
            break
    if kind == "square":
        a = rnd.randrange(n)
        b = a
    elif kind == "small_b":
        a = rnd.randrange(n)
        b = rnd.choice(SMALL_BASES) % n
    elif kind == "small_a":
        a = rnd.randrange(1, min(8, n) + 1) % n
        b = rnd.randrange(n)
        if rnd.random() < 0.5:
            a, b = b, a
    else:
        a = rnd.randrange(n)
        b = rnd.randrange(n)
    return a, b, n


def sample_modexp(rnd: random.Random, min_bits: int, max_bits: int):
    """One (a, e, n) triple. ``e = n - 1`` half the time: the Fermat call."""
    bits = rnd.randint(min_bits, max_bits)
    n = rnd.randrange(1 << (bits - 1), 1 << bits) | 1
    if n < 3:
        n = 3
    a = rnd.choice(SMALL_BASES) % n if rnd.random() < 0.5 else rnd.randrange(n)
    e = n - 1 if rnd.random() < 0.5 else rnd.randrange(n)
    return a, e, n


class BatchSource:
    """Infinite stream of fresh batches, generated on a background thread.

    There is no train/test split and no epoch: every batch is newly sampled,
    so held-out accuracy *is* training accuracy and memorisation is impossible
    by construction. At 32 bits the triple space is ~2^96; the model sees an
    arbitrarily small fraction of it.
    """

    def __init__(self, task: Task, batch: int, min_bits: int, max_bits: int,
                 mix: dict, seed: int, depth: int = 6):
        self.task = task
        self.batch = batch
        self.min_bits = min_bits
        self.max_bits = max_bits
        self.mix = mix
        self.seed = seed
        self.ramp = 1.0  # fraction of the bit range currently unlocked
        self._q: queue.Queue = queue.Queue(maxsize=depth)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _draw(self, rnd: random.Random):
        top = self.min_bits + int(round((self.max_bits - self.min_bits) * self.ramp))
        top = max(self.min_bits, min(self.max_bits, top))
        if self.task.op == "modmul":
            return sample_modmul(rnd, self.min_bits, top, self.mix)
        return sample_modexp(rnd, self.min_bits, top)

    def _run(self):
        rnd = random.Random(self.seed)
        while not self._stop.is_set():
            ids = np.empty((self.batch, self.task.seq_len), dtype=np.int64)
            tpl = np.empty((self.batch, self.task.seq_len), dtype=np.int64)
            plen = 0
            for i in range(self.batch):
                a, b, n = self._draw(rnd)
                ex = self.task.build(a, b, n)
                ids[i] = ex.ids
                tpl[i] = ex.template
                plen = ex.prompt_len
            # Hold the finished batch and keep retrying rather than dropping it
            # and building another: when the queue is full the GPU is the
            # bottleneck, and regenerating would burn a core against the GIL.
            while not self._stop.is_set():
                try:
                    self._q.put((ids, tpl, plen), timeout=1.0)
                    break
                except queue.Full:
                    continue

    def next(self):
        return self._q.get()

    def close(self):
        self._stop.set()


def make_eval_batch(task: Task, bits: int, count: int, seed: int, mix: dict):
    """A fixed held-out batch at one bit width, for the accuracy-vs-bits curve."""
    rnd = random.Random(seed)
    ids = np.empty((count, task.seq_len), dtype=np.int64)
    tpl = np.empty((count, task.seq_len), dtype=np.int64)
    plen = 0
    for i in range(count):
        if task.op == "modmul":
            a, b, n = sample_modmul(rnd, bits, bits, mix)
        else:
            a, b, n = sample_modexp(rnd, bits, bits)
        ex = task.build(a, b, n)
        ids[i] = ex.ids
        tpl[i] = ex.template
        plen = ex.prompt_len
    return ids, tpl, plen


# ==========================================================================
# 3. The model: a small causal transformer with a KV cache
# ==========================================================================


class SelfAttention(nn.Module):
    def __init__(self, d_model: int, n_head: int, dropout: float):
        super().__init__()
        assert d_model % n_head == 0
        self.n_head = n_head
        self.d_head = d_model // n_head
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = dropout

    def forward(self, x, past=None, use_cache=False):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        if past is not None:
            # Incremental decode: one query attending to the whole prefix, so
            # the causal mask is already satisfied by construction.
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
            causal = False
        else:
            causal = True
        y = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0,
            is_causal=causal,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y), ((k, v) if use_cache else None)


class Block(nn.Module):
    def __init__(self, d_model: int, n_head: int, d_ff: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = SelfAttention(d_model, n_head, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, past=None, use_cache=False):
        a, cache = self.attn(self.ln1(x), past, use_cache)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x, cache


class ArithmeticTransformer(nn.Module):
    """Decoder-only transformer over digit tokens.

    Deliberately small. The question here is whether *exact* arithmetic is
    learnable at all, and the rest of the project has already established that
    throwing parameters at primality does nothing; 808k parameters scored
    MCC 0.370. Width is not the resource under test.
    """

    def __init__(self, vocab: int, max_len: int, d_model: int = 384,
                 n_layer: int = 6, n_head: int = 6, d_ff: int | None = None,
                 dropout: float = 0.0):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.max_len = max_len
        self.tok = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [Block(d_model, n_head, d_ff, dropout) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)
        self.head.weight = self.tok.weight  # tied
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("mlp.2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))

    @staticmethod
    def _init(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, past=None, use_cache=False):
        B, T = idx.shape
        offset = past[0][0].shape[2] if past is not None else 0
        pos = torch.arange(offset, offset + T, device=idx.device)
        x = self.drop(self.tok(idx) + self.pos(pos)[None])
        new_past = [] if use_cache else None
        for i, block in enumerate(self.blocks):
            x, cache = block(x, None if past is None else past[i], use_cache)
            if use_cache:
                new_past.append(cache)
        return self.head(self.ln_f(x)), new_past

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


@torch.no_grad()
def decode(model, ids_np, tpl_np, prompt_len: int, device, chunk: int = 4096,
           digit_vocab: int | None = None):
    """Greedy decode with the structural markers forced.

    Returns the completed id array. Positions where ``tpl == -1`` are the
    model's; everything else is copied from the template, so the score below
    reflects digits only and never credit for reproducing a separator.

    ``digit_vocab`` restricts generated tokens to the digit alphabet
    ``0..digit_vocab-1``. Every generated position in every format is a digit
    slot, so this is decoding inside the known output grammar: a separator
    token there is a syntax error, not a wrong number, and it carries no
    information about the answer -- but left unconstrained it yields a
    "digit" of 17 and a value outside the representable range, which then
    breaks the next call in the loop. Constraining costs the model nothing it
    could have earned and is what any deployed decoder would do.
    """
    model.eval()
    out = np.array(ids_np, copy=True)
    total, T = out.shape
    cut = digit_vocab if digit_vocab is not None else None

    def pick(logits):
        row = logits[:, -1]
        return (row if cut is None else row[:, :cut]).argmax(-1)

    for lo in range(0, total, chunk):
        hi = min(total, lo + chunk)
        cur = torch.from_numpy(out[lo:hi, :prompt_len]).to(device)
        tpl = tpl_np[lo:hi]
        logits, past = model(cur, use_cache=True)
        nxt = pick(logits)
        for t in range(prompt_len, T):
            forced = tpl[:, t]
            mask = torch.from_numpy(forced >= 0).to(device)
            tok = torch.where(
                mask, torch.from_numpy(np.maximum(forced, 0)).to(device), nxt
            )
            out[lo:hi, t] = tok.cpu().numpy()
            if t + 1 >= T:
                break
            logits, past = model(tok[:, None], past=past, use_cache=True)
            nxt = pick(logits)
    return out


def score_decoded(out, ref, slices: dict, prompt_len: int):
    """Exact-match per named block, plus per-digit accuracy.

    Exact match is the metric that matters: a modular multiplication that is
    right in 7 of 8 digits is wrong, and feeds a wrong value to the next
    iteration of the loop. Digit accuracy is reported only because it makes
    the failure mode legible, and it flatters the model badly.
    """
    res = {}
    for name, (s, e) in slices.items():
        correct = out[:, s:e] == ref[:, s:e]
        res[f"{name}_exact"] = float(correct.all(axis=1).mean())
        res[f"{name}_digit"] = float(correct.mean())
    res["answer_exact"] = res.get("c_exact", 0.0)
    return res


# ==========================================================================
# 4. Training
# ==========================================================================


def pick_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def amp_settings(device: torch.device):
    """fp16 + loss scaling on a T4/P100, bf16 on Ampere and newer, fp32 on CPU.

    Decided from the compute capability, not ``torch.cuda.is_bf16_supported()``:
    recent torch versions answer True on a T4 because bf16 tensors can be
    *emulated* there, and autocasting to an emulated dtype is several times
    slower than fp32, never mind fp16. Native bf16 needs sm_80 (Ampere).
    """
    if device.type != "cuda":
        return torch.float32, False
    if torch.cuda.get_device_capability(device)[0] >= 8:
        return torch.bfloat16, False
    return torch.float16, True


def make_scaler(device: torch.device, enabled: bool):
    """A GradScaler that works across the torch versions Kaggle ships."""
    try:
        return torch.amp.GradScaler(device.type, enabled=enabled)
    except (AttributeError, TypeError):  # torch < 2.3
        return torch.cuda.amp.GradScaler(enabled=enabled)


def lr_at(progress: float, step: int, peak: float, warmup: int) -> float:
    """Cosine decay driven by ``progress``, under a warmup ramp.

    ``progress`` runs 0 -> 1 over the whole run and is set by whichever limit
    binds first, the wall-clock budget or the step cap (see train_model). So
    the rate always reaches its floor exactly when training ends, however fast
    or slow the GPU turned out to be.

    The warmup is ``warmup`` steps, but never longer than the first 10% of the
    schedule: a run shorter than ``warmup`` steps would otherwise spend its
    whole life still warming up and never anneal. On a real run (thousands of
    steps) the step count is the binding one and this changes nothing.
    """
    warm = min(1.0, max((step + 1) / max(1, warmup), progress / 0.1))
    return warm * (0.05 * peak + 0.95 * peak * 0.5 * (
        1.0 + math.cos(math.pi * min(1.0, progress))
    ))


def train_model(task: Task, args, device, tag: str, steps: int, min_bits: int,
                max_bits: int, eval_bits, time_budget_s: float,
                ckpt_path: Path | None = None):
    """Train one arithmetic block. Returns (model, history).

    The schedule is a function of **progress**, not of the step count::

        progress = max(step / steps, elapsed / time_budget_s)

    Both the learning-rate decay and the width ramp are driven by it, and the
    run ends when it reaches 1. Step speed varies several-fold between
    formats and widths (about 0.04 s/step for ``direct`` at 16 bits against
    0.4 s/step for ``longform`` at 24), so a schedule laid out in steps cannot
    know whether it will finish inside a wall-clock limit. Laid out in time it
    always does: the ramp reaches full width, the learning rate anneals to its
    floor, and the last checkpoint is the annealed one. ``steps`` is only a
    cap, for a fast GPU or a quick test.
    """
    model = ArithmeticTransformer(
        vocab=task.v.size,
        max_len=task.seq_len + 8,
        d_model=args.d_model,
        n_layer=args.n_layer,
        n_head=args.n_head,
        dropout=args.dropout,
    ).to(device)
    print(f"[{tag}] seq_len={task.seq_len}  digits={task.L}  "
          f"params={model.n_params():,}  budget={time_budget_s / 60:.1f} min"
          + (f"  step cap={steps:,}" if steps < 10**8 else ""), flush=True)

    dtype, use_scaler = amp_settings(device)
    scaler = make_scaler(device, use_scaler)
    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1
    )
    src = BatchSource(task, args.batch, min_bits, max_bits, MIX_DEFAULT, args.seed)
    ramp_frac = max(1e-9, args.ramp_frac)
    ref_slices = task.build(3, 2, 5).slices

    evals = {
        b: make_eval_batch(task, b, args.eval_n, args.seed + 1000 + b, MIX_DEFAULT)
        for b in eval_bits
    }

    history: list[dict] = []
    start = time.time()

    def progress_at(done_steps: int) -> float:
        return max(done_steps / steps,
                   (time.time() - start) / max(1e-9, time_budget_s))

    running, seen, step = 0.0, 0, 0
    stopped_by = "steps"
    while True:
        progress = progress_at(step)
        src.ramp = min(1.0, progress / ramp_frac)
        ids_np, _, prompt_len = src.next()
        ids = torch.from_numpy(ids_np).to(device, non_blocking=True)
        tgt = ids[:, 1:].clone()
        tgt[:, : prompt_len - 1] = -100  # loss on the answer only

        lr = lr_at(progress, step, args.lr, args.warmup)
        for group in opt.param_groups:
            group["lr"] = lr

        model.train()
        with torch.autocast(device_type=device.type, dtype=dtype,
                            enabled=device.type == "cuda"):
            logits, _ = model(ids[:, :-1])
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)).float(),
            tgt.reshape(-1),
            ignore_index=-100,
        )
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        running += loss.item()
        seen += 1
        step += 1

        done = progress_at(step) >= 1.0
        if step % args.eval_every == 0 or done:
            elapsed = time.time() - start
            row = {
                "step": step,
                "loss": round(running / max(1, seen), 5),
                "ramp_bits": min_bits + int(round((max_bits - min_bits) * src.ramp)),
                "lr": float(f"{lr:.3g}"),
                "elapsed_s": round(elapsed, 1),
            }
            for b, (e_ids, e_tpl, e_plen) in evals.items():
                out = decode(model, e_ids, e_tpl, e_plen, device,
                             args.decode_chunk, digit_vocab=task.base)
                sc = score_decoded(out, e_ids, ref_slices, e_plen)
                row[f"exact@{b}"] = round(sc["answer_exact"], 4)
                row[f"digit@{b}"] = round(sc.get("c_digit", 0.0), 4)
            running, seen = 0.0, 0
            history.append(row)
            print(f"[{tag}] " + "  ".join(f"{k}={v}" for k, v in row.items()),
                  flush=True)
            if ckpt_path is not None and not done:
                # A safety net, not a resume point: weights only, taken
                # mid-schedule at a high learning rate. If the session dies,
                # `--load` it into compose/decide to get *something*.
                save_ckpt(ckpt_path, model, task, args, quiet=True)
        if done:
            stopped_by = "time" if time.time() - start >= time_budget_s else "steps"
            break

    src.close()
    print(f"[{tag}] schedule complete: {step:,} steps in "
          f"{(time.time() - start) / 60:.1f} min (ended on {stopped_by} limit)",
          flush=True)
    return model, {"history": history, "steps_done": step,
                   "stopped_by": stopped_by, "budget_s": round(time_budget_s, 1),
                   "elapsed_s": round(time.time() - start, 1),
                   "params": model.n_params(), "seq_len": task.seq_len,
                   "min_bits": min_bits, "max_bits": max_bits}


def save_ckpt(path: Path, model, task: Task, args, quiet: bool = False):
    torch.save(
        {
            "state_dict": model.state_dict(),
            "task": {"op": task.op, "fmt": task.fmt, "base": task.base,
                     "max_bits": task.max_bits, "exp_bits": task.exp_bits},
            "arch": {"d_model": args.d_model, "n_layer": args.n_layer,
                     "n_head": args.n_head},
        },
        path,
    )
    if not quiet:
        print(f"  saved {path}", flush=True)


def load_ckpt(path, device):
    blob = torch.load(str(path), map_location=device, weights_only=False)
    t = blob["task"]
    task = Task(t["op"], t["fmt"], t["base"], t["max_bits"], t["exp_bits"])
    a = blob["arch"]
    model = ArithmeticTransformer(
        vocab=task.v.size, max_len=task.seq_len + 8, d_model=a["d_model"],
        n_layer=a["n_layer"], n_head=a["n_head"], dropout=0.0,
    ).to(device)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model, task


# ==========================================================================
# 5. Looping the learned block
# ==========================================================================


class ExactModMul:
    """The control: same interface, host arithmetic, always exact.

    Running the decider through this proves the harness itself scores 1.000,
    so every point of loss in the learned row is attributable to the learned
    block and to nothing else.
    """

    name = "exact"

    def __init__(self):
        self.calls = 0
        self.hits = 0

    def __call__(self, a, b, n):
        self.calls += len(a)
        self.hits += len(a)
        return [(x * y) % m for x, y, m in zip(a, b, n)]

    @property
    def op_accuracy(self) -> float:
        return 1.0

    @property
    def oor_rate(self) -> float:
        return 0.0


class LearnedModMul:
    """``(a*b) mod n`` evaluated by the trained transformer, in batches.

    Tracks per-call exact accuracy *against its own inputs*, which is the
    quantity that governs whether a loop over this block survives: if one call
    is right with probability p, a chain of m calls is right with probability
    about p^m, and a k-bit Fermat test needs m ~ 1.5k of them.
    """

    name = "learned"

    def __init__(self, model, task: Task, device, batch: int = 1024):
        self.model = model
        self.task = task
        self.device = device
        self.batch = batch
        self.calls = 0
        self.hits = 0
        self.oor = 0  # outputs >= n, i.e. not even a valid residue

    def reset(self):
        self.calls = self.hits = self.oor = 0

    def __call__(self, a, b, n):
        task, out = self.task, []
        for lo in range(0, len(a), self.batch):
            hi = min(len(a), lo + self.batch)
            exs = [task.build(a[i], b[i], n[i]) for i in range(lo, hi)]
            ids = np.stack([e.ids for e in exs])
            tpl = np.stack([e.template for e in exs])
            plen = exs[0].prompt_len
            dec = decode(self.model, ids, tpl, plen, self.device, self.batch,
                         digit_vocab=task.base)
            s, e = exs[0].slices["c"]
            for k, (row_pred, row_ref) in enumerate(zip(dec, ids)):
                value = from_digits(row_pred[s:e], task.base)
                out.append(value)
                self.hits += int(np.array_equal(row_pred[s:e], row_ref[s:e]))
                self.oor += int(value >= n[lo + k])
            self.calls += hi - lo
        return out

    @property
    def oor_rate(self) -> float:
        """Share of outputs that were not even a residue mod n.

        A correct modular multiplication can never do this, so every such
        answer was already wrong. It matters because the next call reduces the
        value mod n on the host to keep the representation well formed -- see
        :meth:`Task.build` -- and that reduction should be visible, not buried.
        """
        return self.oor / max(1, self.calls)

    @property
    def op_accuracy(self) -> float:
        return self.hits / max(1, self.calls)


def powmod_via(mulmod, bases, exps, mods):
    """Square-and-multiply with every multiplication delegated to ``mulmod``.

    Host-side, stated rather than hidden: the loop control and the bit test on
    the exponent. Exactly the scoping already declared for ``loopnet.py``.

    Every exponent marches in one global lockstep, right-aligned: an exponent
    of ``b`` bits simply joins at position ``b - 1`` instead of being run as
    its own group. Identical arithmetic, but the whole batch goes through
    ``mulmod`` together, which matters a great deal when ``mulmod`` is a
    transformer decode and the cost is latency rather than throughput.
    """
    ebits = [max(1, int(e).bit_length()) for e in exps]
    r = [1 % m for m in mods]
    for pos in range(max(ebits, default=0) - 1, -1, -1):
        live = [i for i, b in enumerate(ebits) if b > pos]
        if not live:
            continue
        sq = mulmod([r[i] for i in live], [r[i] for i in live],
                    [mods[i] for i in live])
        for i, val in zip(live, sq):
            r[i] = val
        hot = [i for i in live if (exps[i] >> pos) & 1]
        if hot:
            prod = mulmod([r[i] for i in hot], [bases[i] for i in hot],
                          [mods[i] for i in hot])
            for i, val in zip(hot, prod):
                r[i] = val
    return r


SMALL_TRIAL = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def _small_prime_prepass(nums):
    """Settle n <= 37 and n with a factor <= 37 on the host.

    ``loopnet.py`` does the same and says so. It decides nothing interesting:
    every number these experiments are about survives this pass untouched, and
    the adversarial sets are built precisely so that it cannot help.
    """
    decided: dict[int, bool] = {}
    live: list[int] = []
    for n in nums:
        if n in decided or n in live:
            continue
        if n < 2:
            decided[n] = False
            continue
        hit = next((p for p in SMALL_TRIAL if n % p == 0), None)
        if hit is not None:
            decided[n] = n == hit
        else:
            live.append(n)
    return decided, live


def fermat_via(mulmod, nums, base: int = 2):
    """Fermat base-``base`` primality test with a delegated multiplier."""
    decided, live = _small_prime_prepass(nums)
    if live:
        res = powmod_via(mulmod, [base % n for n in live], [n - 1 for n in live], live)
        for n, x in zip(live, res):
            decided[n] = x == 1
    return [decided[n] for n in nums]


def miller_rabin_via(mulmod, nums, bases=(2, 3, 5, 7)):
    """Miller-Rabin with a delegated multiplier.

    Host-side: the small-prime pre-pass, and writing ``n - 1 = d * 2^r``
    (a bit shift, effectively input encoding). Every modular multiplication --
    the part that carries the complexity -- goes through ``mulmod``.
    """
    decided, live = _small_prime_prepass(nums)
    verdict = {n: True for n in live}
    dr = {}
    for n in live:
        d, r = n - 1, 0
        while d % 2 == 0:
            d //= 2
            r += 1
        dr[n] = (d, r)

    for base in bases:
        active = [n for n in live if verdict[n]]
        if not active:
            break
        xs = powmod_via(
            mulmod, [base % n for n in active], [dr[n][0] for n in active], active
        )
        pending, pend_x = [], []
        for n, x in zip(active, xs):
            if x == 1 or x == n - 1:
                continue  # this base is satisfied
            pending.append(n)
            pend_x.append(x)
        satisfied: set[int] = set()
        rounds = max((dr[n][1] for n in pending), default=0)
        for step in range(1, rounds):
            idx = [
                j for j, n in enumerate(pending)
                if n not in satisfied and step <= dr[n][1] - 1
            ]
            if not idx:
                break
            sq = mulmod(
                [pend_x[j] for j in idx],
                [pend_x[j] for j in idx],
                [pending[j] for j in idx],
            )
            for j, val in zip(idx, sq):
                pend_x[j] = val
                if val == pending[j] - 1:
                    satisfied.add(pending[j])
        for n in pending:
            if n not in satisfied:
                verdict[n] = False
    for n in live:
        decided[n] = verdict[n]
    return [decided[n] for n in nums]


# ==========================================================================
# 6. Stages
# ==========================================================================


# Relative training time per run when --total-budget is given. Weights follow
# the cost and the difficulty of each rung: `longform` sequences are ~5x longer
# than `direct` and it is the block that gets looped, so it gets the bulk.
# `modexp` is the least load-bearing stage and is weighted down accordingly.
FORMAT_WEIGHT = {"direct": 1.0, "scratchpad": 2.0, "longform": 6.0}
MODEXP_WEIGHT = {"direct": 0.5, "scratchpad": 1.5}


def plan_budgets(args, stages) -> dict[str, float]:
    """Minutes of training for each run, keyed ``"modmul/direct"`` etc.

    With ``--total-budget`` the pool is the total minus ``--reserve-minutes``
    (held back for compose and decide, which do no training but do take time),
    split by weight across every run that will actually happen. Without it,
    each stage gets its own fixed ``--budget-modmul`` / ``--budget-modexp``.
    """
    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    runs: dict[str, float] = {}
    if "modmul" in stages:
        for f in formats:
            runs[f"modmul/{f}"] = FORMAT_WEIGHT.get(f, 1.0)
    if "modexp" in stages:
        for f in formats:
            if f != "longform":
                runs[f"modexp/{f}"] = MODEXP_WEIGHT.get(f, 1.0)
    if not runs:
        return {}
    if args.total_budget <= 0:
        return {k: (args.budget_modmul if k.startswith("modmul")
                    else args.budget_modexp) for k in runs}
    reserve = args.reserve_minutes if {"compose", "decide"} & set(stages) else 0.0
    pool = args.total_budget - reserve
    if pool < len(runs):
        print(f"  [warn] --total-budget {args.total_budget:g} min minus "
              f"{reserve:g} reserved leaves {pool:g} for {len(runs)} training "
              f"runs; giving each at least 1 minute.", flush=True)
    total_w = sum(runs.values())
    return {k: max(1.0, pool * w / total_w) for k, w in runs.items()}


# Every table produced during a run, accumulated so the whole thing can be
# written out as one markdown file and pasted straight into the write-up.
REPORT: list[str] = []


def fmt_table(rows: list[dict], cols: list[str], title: str) -> str:
    """A markdown table, in the same shape as the tables in the README."""
    head = f"\n### {title}\n\n| " + " | ".join(cols) + " |\n|" + \
           "---|" * len(cols) + "\n"
    body = ""
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            cells.append(f"{v:.4f}" if isinstance(v, float) else str(v))
        body += "| " + " | ".join(cells) + " |\n"
    table = head + body
    REPORT.append(table)
    return table


def note(text: str) -> None:
    """A line that belongs in both the log and the report."""
    print(text, flush=True)
    REPORT.append(f"\n{text}\n")


def stage_modmul(args, device, results):
    """Train (a*b) mod n, ``direct`` and ``scratchpad``, and compare."""
    print("\n" + "=" * 72)
    print("STAGE modmul: learn (a * b) mod n with a variable modulus")
    print("=" * 72, flush=True)
    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    eval_bits = sorted({args.min_bits, (args.min_bits + args.max_bits) // 2,
                        args.max_bits})
    paths: dict[str, Path] = {}
    for fmt in formats:
        task = Task("modmul", fmt, args.base, args.max_bits)
        if task.seq_len > args.max_seq:
            print(f"[modmul/{fmt}] seq_len {task.seq_len} exceeds --max-seq "
                  f"{args.max_seq}; skipped. Lower --max-bits or raise "
                  f"--max-seq.", flush=True)
            continue
        path = Path(args.out_dir) / f"ckpt_modmul_{fmt}.pt"
        model, hist = train_model(
            task, args, device, f"modmul/{fmt}", args.steps,
            args.min_bits, args.max_bits, eval_bits,
            args.budgets[f"modmul/{fmt}"] * 60, ckpt_path=path,
        )
        final = hist["history"][-1] if hist["history"] else {}
        results.setdefault("modmul", {})[fmt] = hist
        save_ckpt(path, model, task, args)
        paths[fmt] = path
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[modmul/{fmt}] final: " +
              "  ".join(f"{k}={v}" for k, v in final.items() if "exact" in k),
              flush=True)

    rows = []
    for fmt, hist in results.get("modmul", {}).items():
        if not hist["history"]:
            continue
        last = hist["history"][-1]
        row = {"format": fmt, "params": hist["params"], "seq_len": hist["seq_len"],
               "steps": hist["steps_done"],
               "minutes": f"{hist['elapsed_s'] / 60:.1f}"}
        for k, v in last.items():
            if k.startswith("exact@"):
                row[k] = v
        rows.append(row)
    if rows:
        cols = ["format", "params", "seq_len", "steps", "minutes"] + [
            c for c in rows[0] if c.startswith("exact@")
        ]
        print(fmt_table(rows, cols, "modmul: exact-match by output format"))

    if args.format in paths:
        return paths[args.format]
    if paths:
        fallback = list(paths)[-1]
        print(f"  [note] --format {args.format!r} was not trained; compose and "
              f"decide will use the {fallback!r} block instead.", flush=True)
        return paths[fallback]
    return None


def stage_modexp(args, device, results):
    """Train a^b mod n directly, and as a square-and-multiply trace."""
    print("\n" + "=" * 72)
    print("STAGE modexp: learn a^b mod n, direct vs written-out loop")
    print("=" * 72, flush=True)
    bits = args.modexp_bits
    eval_bits = sorted({max(4, bits // 2), bits})
    rows = []
    for fmt in [f.strip() for f in args.formats.split(",") if f.strip()]:
        if fmt == "longform":
            continue  # longform decomposes a multiplication, not an exponentiation
        task = Task("modexp", fmt, args.base, bits, exp_bits=bits)
        if task.seq_len > args.max_seq:
            print(f"[modexp/{fmt}] seq_len {task.seq_len} exceeds --max-seq "
                  f"{args.max_seq}; skipped. Lower --modexp-bits or raise "
                  f"--max-seq.", flush=True)
            continue
        path = Path(args.out_dir) / f"ckpt_modexp_{fmt}.pt"
        model, hist = train_model(
            task, args, device, f"modexp/{fmt}", args.modexp_steps,
            max(4, bits // 2), bits, eval_bits,
            args.budgets[f"modexp/{fmt}"] * 60, ckpt_path=path,
        )
        results.setdefault("modexp", {})[fmt] = hist
        save_ckpt(path, model, task, args)
        last = hist["history"][-1] if hist["history"] else {}
        row = {"format": fmt, "seq_len": hist["seq_len"],
               "steps": hist["steps_done"],
               "minutes": f"{hist['elapsed_s'] / 60:.1f}"}
        row.update({k: v for k, v in last.items() if k.startswith("exact@")})
        rows.append(row)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if rows:
        cols = ["format", "seq_len", "steps", "minutes"] + [
            c for c in rows[0] if c.startswith("exact@")
        ]
        print(fmt_table(rows, cols, f"modexp at {bits} bits: exact-match"))


def stage_compose(model, task, args, device, results):
    """Loop the learned block and watch exactness decay with chain length.

    This is the measurement the whole phase exists for. A learned block that is
    right 99.9% of the time is a fine calculator and a useless primality test:
    a 24-bit Fermat exponentiation chains ~36 multiplications, so 0.999 per op
    is 0.965 end to end, and every failure is a wrong answer about a number.

    Two per-operation accuracies are reported, and the gap between them is
    itself a finding:

    ``per_op_teacher``
        the block run on the **exact** trajectory -- correct inputs at every
        step. This is the honest p, the one ``predicted_p^m`` is built from.
    ``per_op_inloop``
        the block run on its **own** trajectory, drift included. If the
        learned chain collapses -- every value falling to 0, say -- this number
        goes *up*, because 0 x 0 mod n is easy, while the loop has stopped
        computing anything. ``per_op_inloop`` far above ``per_op_teacher``
        with ``end_to_end`` at zero is the signature of that collapse, which
        ``collapse_rate`` (the share of the chain sitting on one modal value)
        confirms directly.
    """
    print("\n" + "=" * 72)
    print("STAGE compose: chain the learned block in square-and-multiply")
    print("=" * 72, flush=True)
    rnd = random.Random(args.seed + 7)
    out = {}
    rows = []
    for bits in sorted({args.min_bits, (args.min_bits + args.max_bits) // 2,
                        args.max_bits}):
        if bits > task.max_bits:
            continue
        nums = [rnd.randrange(1 << (bits - 1), 1 << bits) | 1
                for _ in range(args.compose_n)]
        drift = LearnedModMul(model, task, device, args.decode_chunk)
        teacher = LearnedModMul(model, task, device, args.decode_chunk)
        learned = [1 % n for n in nums]
        exact = [1 % n for n in nums]
        base = [2 % n for n in nums]
        curve = []
        for _ in range(args.compose_steps):
            # square: the block on its own trajectory, and on the exact one
            teacher(exact, list(exact), nums)
            learned = drift(learned, list(learned), nums)
            exact = [(x * x) % n for x, n in zip(exact, nums)]
            # multiply by the base
            teacher(exact, base, nums)
            learned = drift(learned, base, nums)
            exact = [(x * b) % n for x, b, n in zip(exact, base, nums)]
            agree = sum(int(a == b) for a, b in zip(learned, exact)) / len(nums)
            curve.append(round(agree, 4))
        p_teacher = teacher.op_accuracy
        p_inloop = drift.op_accuracy
        modal = max(set(learned), key=learned.count) if learned else 0
        m = 2 * args.compose_steps
        row = {
            "bits": bits,
            "per_op_teacher": round(p_teacher, 5),
            "per_op_inloop": round(p_inloop, 5),
            "chain_len": m,
            "end_to_end": curve[-1] if curve else float("nan"),
            "predicted_p^m": round(p_teacher**m, 4),
            "collapse_rate": round(learned.count(modal) / len(learned), 4),
            "oor_rate": round(drift.oor_rate, 5),
        }
        rows.append(row)
        out[bits] = {"curve": curve, **row}
        print(f"[compose] bits={bits}  p(teacher)={p_teacher:.5f}  "
              f"p(in-loop)={p_inloop:.5f}  after {m} ops: observed "
              f"{row['end_to_end']:.4f} vs p^m {row['predicted_p^m']:.4f}  "
              f"collapse={row['collapse_rate']:.3f}", flush=True)
        print(f"[compose] exactness curve: {curve}", flush=True)
    results["compose"] = out
    if rows:
        print(fmt_table(
            rows,
            ["bits", "per_op_teacher", "per_op_inloop", "chain_len",
             "end_to_end", "predicted_p^m", "collapse_rate", "oor_rate"],
            "compose: exactness of a chained learned multiplier",
        ))


def stage_decide(model, task, args, device, results):
    """The primality decision, with the learned block doing the arithmetic."""
    print("\n" + "=" * 72)
    print("STAGE decide: primality with learned modular arithmetic")
    print("=" * 72, flush=True)
    rnd = random.Random(args.seed + 11)
    bits = min(args.decide_bits, task.max_bits)
    sets: dict[str, tuple[list[int], list[bool]]] = {}
    print("  building evaluation sets (this is CPU work, ~1 min) ...", flush=True)
    if args.decide_range:
        lo, hi = args.decide_range
        top = 1 << task.max_bits
        if hi > top:
            note(f"**Note.** `--decide-range` upper bound {hi:,} exceeds the "
                 f"trained {task.max_bits}-bit width ({top:,}); clamped to it.")
            hi = top
        sets[f"range_{max(2, lo)}_{hi}"] = range_sample(lo, hi, args.range_n, rnd)
    if not args.range_only:
        sets[f"balanced_{bits}bit"] = balanced_sample(bits, args.decide_n, rnd)
        sets.update(
            adversarial_suite(bits, args.adv_n, rnd,
                              min(args.adv_limit, 1 << bits), args.hard_spf)
        )

    mr_bases = tuple(int(b) for b in args.mr_bases.split(","))
    proof_limit = max(
        (bound for bound, bs in _DETERMINISTIC if set(bs) <= set(mr_bases)),
        default=0,
    )
    if (1 << bits) > proof_limit:
        note(f"**Note.** Bases {list(mr_bases)} are a *proof* of primality only "
             f"below {proof_limit:,}, and this run goes to {1 << bits:,}. The "
             f"oracle Miller-Rabin row is a probable-prime test up here, not a "
             f"decision; widen `--mr-bases` if that matters for the write-up.")
    table: dict[str, dict] = {}

    for name, (nums, labels) in sets.items():
        keep = [i for i, n in enumerate(nums) if n.bit_length() <= task.max_bits]
        dropped = len(nums) - len(keep)
        if dropped:
            print(f"  [{name}] dropped {dropped} numbers wider than the trained "
                  f"{task.max_bits}-bit block", flush=True)
        if not keep:
            print(f"  [{name}] nothing left inside the trained width; skipped")
            continue
        nums = [nums[i] for i in keep]
        labels = [labels[i] for i in keep]
        rows = []

        td50 = small_primes(50)
        td1e3 = small_primes(1000)
        rows.append({"method": "always_composite",
                     **metrics(labels, [False] * len(nums))})
        rows.append({"method": "trial_div_50",
                     **metrics(labels, [trial_division_filter(n, td50)
                                        for n in nums])})
        rows.append({"method": "trial_div_1e3",
                     **metrics(labels, [trial_division_filter(n, td1e3)
                                        for n in nums])})
        # Complete trial division: every prime up to sqrt(max n). Exact, so it
        # scores MCC 1.000 by construction -- it is the ceiling any learned row
        # is being compared against, and the reason a sieve-shaped feature set
        # can look perfect (see the 1M run's div256 result).
        tdsq = small_primes(math.isqrt(max(nums)) + 1)
        rows.append({"method": "trial_div_sqrt (exact)",
                     **metrics(labels, [trial_division_filter(n, tdsq)
                                        for n in nums])})

        # Oracle controls: the identical procedures, exact arithmetic.
        ex = ExactModMul()
        rows.append({"method": "fermat_base2 (exact mulmod)",
                     **metrics(labels, fermat_via(ex, nums, 2)),
                     "per_op_inloop": 1.0, "oor_rate": 0.0})
        ex = ExactModMul()
        rows.append({"method": f"miller_rabin{list(mr_bases)} (exact mulmod)",
                     **metrics(labels, miller_rabin_via(ex, nums, mr_bases)),
                     "per_op_inloop": 1.0, "oor_rate": 0.0})

        # The learned deciders.
        mul = LearnedModMul(model, task, device, args.decode_chunk)
        t0 = time.time()
        pred = fermat_via(mul, nums, 2)
        rows.append({"method": "fermat_base2 (LEARNED mulmod)",
                     **metrics(labels, pred),
                     "per_op_inloop": round(mul.op_accuracy, 5),
                     "oor_rate": round(mul.oor_rate, 5),
                     "mulmod_calls": mul.calls})
        print(f"  [{name}] learned Fermat: {mul.calls} modmuls in "
              f"{time.time() - t0:.0f}s, per-op exact {mul.op_accuracy:.5f}",
              flush=True)

        mul = LearnedModMul(model, task, device, args.decode_chunk)
        t0 = time.time()
        pred = miller_rabin_via(mul, nums, mr_bases)
        rows.append({"method": f"miller_rabin{list(mr_bases)} (LEARNED mulmod)",
                     **metrics(labels, pred),
                     "per_op_inloop": round(mul.op_accuracy, 5),
                     "oor_rate": round(mul.oor_rate, 5),
                     "mulmod_calls": mul.calls})
        print(f"  [{name}] learned Miller-Rabin: {mul.calls} modmuls in "
              f"{time.time() - t0:.0f}s, per-op exact {mul.op_accuracy:.5f}",
              flush=True)

        table[name] = {"n": len(nums), "rows": rows}
        print(fmt_table(
            rows,
            ["method", "accuracy", "precision", "recall", "mcc",
             "per_op_inloop", "oor_rate"],
            f"{name}  (n={len(nums)}, {sum(labels)} prime)",
        ))
    results["decide"] = table


# ==========================================================================
# 7. CLI
# ==========================================================================


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Transformer modmul: learn modular arithmetic and loop it.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--stages", default="modmul,compose,decide,modexp",
                   help="which stages to run, from modmul,compose,decide,modexp; "
                        "they always run in that order whatever order you list "
                        "them in")
    p.add_argument("--formats", default="direct,scratchpad,longform",
                   help="modmul output formats to train, in increasing order "
                        "of sequential depth: direct,scratchpad,longform")
    p.add_argument("--format", default="longform",
                   help="which trained format compose/decide should loop; "
                        "the deepest rung gets the best shot at exactness")
    p.add_argument("--load", default="",
                   help="checkpoint to use for compose/decide instead of training")

    g = p.add_argument_group("task")
    g.add_argument("--base", type=int, default=16, help="digit base")
    g.add_argument("--min-bits", type=int, default=6)
    g.add_argument("--max-bits", type=int, default=16,
                   help="widest modulus the block is trained on; the whole "
                        "point is to rerun wider and watch this degrade")
    g.add_argument("--modexp-bits", type=int, default=12,
                   help="width for the modexp stage (the trace is long)")
    g.add_argument("--max-seq", type=int, default=1024,
                   help="refuse to train past this sequence length")

    g = p.add_argument_group("model")
    g.add_argument("--d-model", type=int, default=384)
    g.add_argument("--n-layer", type=int, default=6)
    g.add_argument("--n-head", type=int, default=6)
    g.add_argument("--dropout", type=float, default=0.0)

    g = p.add_argument_group("optimisation")
    g.add_argument("--steps", type=int, default=40000,
                   help="step CAP for modmul; the schedule ends at this many "
                        "steps or at the time budget, whichever comes first. "
                        "Effectively unlimited when --total-budget is given "
                        "and this is not")
    g.add_argument("--modexp-steps", type=int, default=20000,
                   help="step cap for modexp; same rule as --steps")
    g.add_argument("--batch", type=int, default=256)
    g.add_argument("--lr", type=float, default=6e-4)
    g.add_argument("--warmup", type=int, default=500)
    g.add_argument("--ramp-frac", type=float, default=0.35,
                   help="fraction of the schedule (by progress, i.e. time) "
                        "over which the width ramps up to --max-bits")
    g.add_argument("--eval-every", type=int, default=1000)
    g.add_argument("--eval-n", type=int, default=512)
    g.add_argument("--decode-chunk", type=int, default=1024)

    g = p.add_argument_group("evaluation")
    g.add_argument("--compose-n", type=int, default=256)
    g.add_argument("--compose-steps", type=int, default=16,
                   help="square-and-multiply iterations = 2x this many modmuls")
    g.add_argument("--decide-bits", type=int, default=16)
    g.add_argument("--decide-n", type=int, default=400)
    g.add_argument("--decide-range", type=int, nargs=2, metavar=("LO", "HI"),
                   default=None,
                   help="also score every integer in [LO, HI) at its natural "
                        "prime density (imbalanced, like the 1M run). "
                        "HI is clamped to the trained width")
    g.add_argument("--range-n", type=int, default=20000,
                   help="cap on how many integers of --decide-range are "
                        "scored; a random sample without replacement if the "
                        "range is larger. Cost is ~1.5 x bits learned "
                        "multiplications per number, per method")
    g.add_argument("--range-only", action="store_true",
                   help="score only --decide-range; skip the balanced and "
                        "adversarial sets")
    g.add_argument("--adv-n", type=int, default=150)
    g.add_argument("--adv-limit", type=int, default=1 << 16,
                   help="Carmichael / strong-pseudoprime search bound; keep "
                        "it at or below 2**--decide-bits")
    g.add_argument("--hard-spf", type=int, default=10_000,
                   help="smallest-prime-factor floor for hard_composites; "
                        "lowered automatically, and loudly, if it will not fit")
    g.add_argument("--mr-bases", default="2,3,5,7")

    g = p.add_argument_group("budget")
    g.add_argument("--total-budget", type=float, default=0.0,
                   help="total minutes for the whole run. Split by weight "
                        "across every training run (longform gets the most) "
                        "after holding back --reserve-minutes. The schedule "
                        "of each run is fitted to its share, so it always "
                        "finishes annealed. 0 = use the fixed per-stage "
                        "budgets below")
    g.add_argument("--reserve-minutes", type=float, default=25.0,
                   help="held back from --total-budget for compose + decide, "
                        "which do no training but do take time")
    g.add_argument("--budget-modmul", type=float, default=75,
                   help="minutes per modmul format (used when --total-budget "
                        "is 0). The schedule is fitted to it, not cut off")
    g.add_argument("--budget-modexp", type=float, default=45,
                   help="minutes per modexp format (used when --total-budget "
                        "is 0)")

    g = p.add_argument_group("misc")
    g.add_argument("--device", default="auto")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--out-dir", default=".")
    g.add_argument("--out", default="phase4_results.json")
    g.add_argument("--quick", action="store_true",
                   help="tiny preset that exercises every stage in ~5 minutes")
    return p


QUICK_PRESET = {
    "min_bits": 6, "max_bits": 12, "modexp_bits": 8,
    "steps": 600, "modexp_steps": 400, "batch": 128,
    "eval_every": 200, "eval_n": 128, "decode_chunk": 256,
    "d_model": 128, "n_layer": 4, "n_head": 4,
    "compose_n": 64, "compose_steps": 5,
    "decide_bits": 12, "decide_n": 120, "adv_n": 60, "adv_limit": 2500,
    "mr_bases": "2,3",
    "budget_modmul": 10.0, "budget_modexp": 10.0,
}


def explicitly_given(argv) -> set[str]:
    """Which options the caller actually typed, as opposed to defaulted."""
    probe = build_parser()
    for action in probe._actions:
        action.default = None
    return {k for k, v in vars(probe.parse_args(argv)).items() if v is not None}


def apply_quick(args, given: set[str]):
    """The tiny preset -- but anything typed explicitly beats it."""
    for key, value in QUICK_PRESET.items():
        if key not in given:
            setattr(args, key, value)
    return args


def main(argv=None):
    args = build_parser().parse_args(argv)
    given = explicitly_given(argv)
    if args.quick:
        args = apply_quick(args, given)
    if args.total_budget > 0:
        # A step cap that binds before the time budget would leave time unused
        # and undo the point of asking for a budget; lift it unless the caller
        # set one on purpose.
        for key in ("steps", "modexp_steps"):
            if key not in given:
                setattr(args, key, 10**9)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    device = pick_device(args.device)
    print(f"device: {device}", flush=True)
    if device.type == "cuda":
        print(f"gpu: {torch.cuda.get_device_name(0)}", flush=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    args.budgets = plan_budgets(args, stages)
    if args.budgets:
        print("training plan (minutes):  " + "   ".join(
            f"{k} {v:.0f}" for k, v in args.budgets.items())
            + (f"   | reserve {args.reserve_minutes:g} for compose/decide"
               if args.total_budget > 0 and {"compose", "decide"} & set(stages)
               else ""), flush=True)
    results: dict = {"config": vars(args).copy(), "stages": stages}
    t_start = time.time()

    # Order is fixed rather than taken from --stages, and `modexp` goes last on
    # purpose: it is the most expensive stage and the least load-bearing, so if
    # a session dies early the headline compose/decide numbers are already in.
    ckpt = Path(args.load) if args.load else None
    if "modmul" in stages:
        produced = stage_modmul(args, device, results)
        ckpt = ckpt or produced

    if {"compose", "decide"} & set(stages):
        if ckpt is None or not Path(ckpt).exists():
            fallback = Path(args.out_dir) / f"ckpt_modmul_{args.format}.pt"
            if fallback.exists():
                ckpt = fallback
            else:
                raise SystemExit(
                    "compose/decide need a trained modmul block: run with "
                    "--stages modmul first, or pass --load <checkpoint>."
                )
        print(f"\nusing modmul checkpoint: {ckpt}", flush=True)
        model, task = load_ckpt(ckpt, device)
        results["checkpoint"] = str(ckpt)
        results["block"] = {
            "format": task.fmt, "base": task.base, "max_bits": task.max_bits,
            "digits": task.L, "seq_len": task.seq_len,
            "params": model.n_params(),
        }
        if "compose" in stages:
            stage_compose(model, task, args, device, results)
        if "decide" in stages:
            stage_decide(model, task, args, device, results)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if "modexp" in stages:
        stage_modexp(args, device, results)

    results["total_seconds"] = round(time.time() - t_start, 1)
    out_path = Path(args.out_dir) / args.out
    out_path.write_text(json.dumps(results, indent=2, default=str))

    report_path = out_path.with_suffix(".md")
    cmd = " ".join(["transformer_modmul.py"] + (argv if argv is not None else sys.argv[1:]))
    blk = results.get("block")
    lines = [
        "# Transformer modmul results",
        "",
        f"`{cmd}`",
        "",
        f"- device: {device}"
        + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""),
        f"- trained on: base {args.base}, moduli {args.min_bits}-{args.max_bits} "
        f"bits, d_model {args.d_model}, {args.n_layer} layers, {args.n_head} heads",
    ]
    if blk:
        # What actually ran in the loop. A --load may disagree with the flags
        # on this command line, and the report has to say which one won.
        lines.append(
            f"- looped block: {blk['format']} format, base {blk['base']}, up to "
            f"{blk['max_bits']} bits ({blk['digits']} digits), "
            f"{blk['seq_len']} tokens, {blk['params']:,} params"
        )
    lines += [
        f"- total: {results['total_seconds'] / 60:.1f} min",
        "",
        "Rows marked `(exact mulmod)` are controls: the identical loop code with "
        "host arithmetic. If `miller_rabin ... (exact mulmod)` is not MCC 1.000, "
        "nothing else in this file means anything.",
        "",
    ]
    report_path.write_text("\n".join(lines) + "".join(REPORT))
    print(f"\nwrote {out_path}")
    print(f"wrote {report_path}  ({results['total_seconds'] / 60:.1f} min total)")


if __name__ == "__main__":
    main()
