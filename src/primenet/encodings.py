"""Input encodings for the fixed-depth models.

The choice of encoding is the experiment, not a preprocessing detail. Each one
makes a different shortcut available, and what the model learns is whichever
shortcut is cheapest:

* ``binary`` / ``digits`` - divisibility is not linearly available, so the
  model must build it. This is the honest setting.
* ``residues`` - hands the model ``n mod p`` for small ``p`` directly. It will
  reach near-perfect training accuracy almost immediately, because a wheel
  sieve is now a linear readout. It then fails completely on
  ``hard_composites``, which is the cleanest demonstration in the project that
  high accuracy here measures the encoding, not the model.
* ``sparse`` - the 4-D sparse scheme of arXiv:2402.03363, reimplemented so its
  reported numbers can be compared against the trial-division baseline.

Every encoder returns ``float32`` of shape ``(N, D)`` and exposes ``dim``.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import torch

from .baselines import small_primes

__all__ = ["ENCODERS", "encode", "encoding_dim"]


def _binary(numbers: Sequence[int], bits: int) -> np.ndarray:
    out = np.zeros((len(numbers), bits), dtype=np.float32)
    for i, n in enumerate(numbers):
        n = int(n)
        for j in range(bits):
            out[i, j] = (n >> j) & 1
    return out


def _digits(numbers: Sequence[int], bits: int) -> np.ndarray:
    """Base-10 digits, scaled to [0, 1]. Length follows the bit budget."""
    ndig = max(1, int(bits * 0.30103) + 1)
    out = np.zeros((len(numbers), ndig), dtype=np.float32)
    for i, n in enumerate(numbers):
        n = int(n)
        for j in range(ndig):
            out[i, j] = (n // 10**j) % 10 / 9.0
    return out


def _residues(numbers: Sequence[int], bits: int, k: int = 64) -> np.ndarray:
    """``n mod p`` for the first ``k`` primes, each scaled to [0, 1).

    Deliberately generous: this is the encoding that makes the sieve a linear
    function of the input, and it exists to show how far that gets you.
    """
    ps = small_primes(10_000)[:k]
    out = np.zeros((len(numbers), len(ps)), dtype=np.float32)
    for i, n in enumerate(numbers):
        n = int(n)
        for j, p in enumerate(ps):
            out[i, j] = (n % p) / p
    return out


def _residues_onehot(numbers: Sequence[int], bits: int, k: int = 16) -> np.ndarray:
    """One-hot ``n mod p`` for the first ``k`` primes - divisibility is one unit."""
    ps = small_primes(1000)[:k]
    dim = sum(ps)
    out = np.zeros((len(numbers), dim), dtype=np.float32)
    for i, n in enumerate(numbers):
        n, off = int(n), 0
        for p in ps:
            out[i, off + (n % p)] = 1.0
            off += p
    return out


def _sparse(numbers: Sequence[int], bits: int, side: int = 32) -> np.ndarray:
    """Sparse grid encoding in the spirit of arXiv:2402.03363.

    ``n`` is mapped to coordinates by successive division, then flattened. The
    original stores only non-zero indices for memory; here the grids are small
    enough to materialise, since the point is to compare accuracy, not memory.
    """
    out = np.zeros((len(numbers), side * side), dtype=np.float32)
    for i, n in enumerate(numbers):
        n = int(n)
        out[i, (n % side) * side + ((n // side) % side)] = 1.0
    return out


ENCODERS: dict[str, Callable[..., np.ndarray]] = {
    "binary": _binary,
    "digits": _digits,
    "residues": _residues,
    "residues_onehot": _residues_onehot,
    "sparse": _sparse,
}


def encode(
    numbers: Sequence[int], name: str = "binary", bits: int = 32, **kw
) -> torch.Tensor:
    if name not in ENCODERS:
        raise KeyError(f"unknown encoding {name!r}; have {sorted(ENCODERS)}")
    return torch.from_numpy(ENCODERS[name](numbers, bits, **kw))


def encoding_dim(name: str, bits: int = 32, **kw) -> int:
    return int(encode([1], name, bits, **kw).shape[1])
