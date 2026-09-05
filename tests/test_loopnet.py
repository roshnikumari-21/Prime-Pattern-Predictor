
"""End-to-end tests for the frozen primality decider.
The bar is exactness. Any single disagreement is a failure, so these use
``==`` on the full prediction list rather than an accuracy threshold.
"""

import random

import pytest
import torch
from sympy import isprime

from primenet.baselines import is_prime
from primenet.data import carmichael_numbers, strong_pseudoprimes
from primenet.models.loopnet import MillerRabinLoopNet


@pytest.fixture(scope="module")
def net16():
    return MillerRabinLoopNet(bits=16, limb_bits=8)


@pytest.fixture(scope="module")
def net40():
    return MillerRabinLoopNet(bits=40, limb_bits=16)


def test_exhaustive_small_range(net16):
    nums = list(range(0, 2000))
    assert net16.predict(nums) == [isprime(n) for n in nums]


def test_edge_cases(net16):
    """0 and 1 are not prime; the bases themselves are; even numbers are not."""
    nums = [0, 1, 2, 3, 4, 5, 41, 42, 43, 1024]
    assert net16.predict(nums) == [isprime(n) for n in nums]


def test_carmichael_numbers_are_rejected(net40):
    """Fermat's test passes every Carmichael number; Miller-Rabin must not."""
    carms = carmichael_numbers(100_000)
    assert carms, "expected some Carmichael numbers below 100k"
    assert net40.predict(carms) == [False] * len(carms)


def test_strong_pseudoprimes_base2_are_rejected(net40):
    """These defeat a single-base test, which is why the full base set is used."""
    spsp = strong_pseudoprimes(2, 100_000)
    assert spsp, "expected some base-2 strong pseudoprimes below 100k"
    assert net40.predict(spsp) == [False] * len(spsp)


def test_hard_semiprimes_are_rejected(net40):
    """No factor below 10^4, so a learned small-prime sieve calls these prime."""
    random.seed(0)
    ps = [p for p in range(10_007, 40_000) if is_prime(p)]
    nums = [random.choice(ps) * random.choice(ps) for _ in range(50)]
    nums = [n for n in nums if n.bit_length() <= 40]
    assert net40.predict(nums) == [False] * len(nums)


def test_large_primes_are_accepted(net40):
    nums = [104729, 999983, 15485863, 2147483647, 1000000007, 999999937]
    assert net40.predict(nums) == [True] * len(nums)


def test_random_sample_is_exact(net40):
    random.seed(7)
    nums = [random.randrange(1 << 30, 1 << 40) for _ in range(64)]
    assert net40.predict(nums) == [isprime(n) for n in nums]


def test_weights_are_frozen_and_tiny(net16):
    """The model has no trainable parameters: depth does the work, not width."""
    assert sum(p.numel() for p in net16.parameters() if p.requires_grad) == 0
    assert net16.num_parameters < 100


def test_same_weights_generalise_across_bit_lengths():
    """One weight set, deeper unrolling - no parameters are added with bits."""
    small = MillerRabinLoopNet(bits=16, limb_bits=8)
    big = MillerRabinLoopNet(bits=64, limb_bits=8)
    ss = {k: v.shape for k, v in small.state_dict().items()}
    bs = {k: v.shape for k, v in big.state_dict().items()}
    assert ss.keys() == bs.keys()


def test_batching_does_not_change_results(net40):
    """Mixed-bit-length batches must not contaminate each other."""
    nums = [7, 561, 104729, 1000000007, 2, 4, 2147483647]
    one_by_one = [net40.predict([n])[0] for n in nums]
    assert net40.predict(nums) == one_by_one == [isprime(n) for n in nums]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_matches_cpu():
    nums = [561, 1105, 104729, 999983, 2147483647, 4]
    cpu = MillerRabinLoopNet(bits=40, limb_bits=16)
    gpu = MillerRabinLoopNet(bits=40, limb_bits=16).to("cuda")
    assert cpu.predict(nums) == gpu.predict(nums) == [isprime(n) for n in nums]
