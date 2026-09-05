"""Tests for the classifier feature builders.

The divisibility and residue features are vectorised through int64, which
overflows silently above 63 bits. These tests pin the vectorised path against a
plain Python reference on both sides of that boundary, because a silent
overflow here would corrupt the features without ever raising.
"""

import numpy as np
import pytest

from primenet.baselines import small_primes
from primenet.classify import (
    FEATURE_SETS,
    build_features,
    f_binary,
    f_divis,
    f_fermat,
    f_residues,
)


def _ref_divis(nums, k):
    ps = small_primes(20_000)[:k]
    return np.asarray(
        [[1.0 if (n % p == 0 and n != p) else 0.0 for p in ps] for n in nums],
        dtype=np.float32,
    )


def _ref_residues(nums, k):
    ps = small_primes(20_000)[:k]
    return np.asarray(
        [[(n % p) / p for p in ps] for n in nums], dtype=np.float32
    )


SMALL = [2, 3, 4, 5, 7, 11, 13, 100, 561, 1024, 104729, 999983, 2147483647]
BIG = [2**61 - 1, 2**62 + 135, 18446744073709551557, 4294967291 * 4294967279]


@pytest.mark.parametrize("k", [16, 64, 256])
def test_divisibility_matches_reference_small(k):
    assert np.array_equal(f_divis(SMALL, k), _ref_divis(SMALL, k))


@pytest.mark.parametrize("k", [16, 64])
def test_divisibility_matches_reference_above_int64(k):
    """Regression: the int64 fast path must not be taken for >63-bit inputs."""
    assert np.array_equal(f_divis(BIG, k), _ref_divis(BIG, k))


@pytest.mark.parametrize("k", [16, 64])
def test_residues_match_reference(k):
    assert np.allclose(f_residues(SMALL, k), _ref_residues(SMALL, k), atol=1e-6)
    assert np.allclose(f_residues(BIG, k), _ref_residues(BIG, k), atol=1e-6)


def test_prime_is_not_its_own_composite_witness():
    """p divides p, but that makes p prime, not composite."""
    ps = small_primes(20_000)[:16]
    out = f_divis(ps, 16)
    assert out.sum() == 0.0


def test_composite_is_flagged():
    out = f_divis([3 * 5 * 7], 16)
    ps = small_primes(20_000)[:16]
    for j, p in enumerate(ps):
        assert out[0, j] == (1.0 if p in (3, 5, 7) else 0.0)


def test_binary_roundtrip():
    x = f_binary(SMALL, 40)
    rec = [int(sum(int(b) << i for i, b in enumerate(row))) for row in x]
    assert rec == SMALL


def test_fermat_feature_matches_pow():
    nums = SMALL + [561, 1105, 1729]
    got = f_fermat(nums).squeeze(-1)
    want = [1.0 if n > 2 and pow(2, n - 1, n) == 1 else 0.0 for n in nums]
    assert got.tolist() == want


def test_fermat_is_fooled_by_carmichael_numbers():
    """Which is why it is a feature, not the answer."""
    assert f_fermat([561, 1105, 1729]).squeeze(-1).tolist() == [1.0, 1.0, 1.0]


@pytest.mark.parametrize("name", list(FEATURE_SETS))
def test_all_feature_sets_build(name):
    x = build_features(SMALL, name, 38)
    assert x.shape[0] == len(SMALL)
    assert np.isfinite(x).all()
