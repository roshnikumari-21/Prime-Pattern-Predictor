"""Unit tests for the frozen limb-arithmetic blocks.

Each block is checked against Python's exact integer arithmetic. These run on
small limb widths on purpose: an 8-bit limb over a 32-bit number gives five
limbs, so carry and borrow chains ripple the full width and the ripple-round
counts actually get exercised. A 16-bit limb would hide off-by-one errors in
the propagation loops.
"""

import random

import pytest
import torch

from primenet.models.loopnet import LimbArithmetic, LimbConfig, ThresholdGate

CFGS = [
    LimbConfig(bits=32, limb_bits=8),
    LimbConfig(bits=32, limb_bits=16),
    LimbConfig(bits=64, limb_bits=16),
]


@pytest.fixture(params=CFGS, ids=lambda c: f"{c.bits}b/{c.limb_bits}w")
def ar(request):
    return LimbArithmetic(request.param)


def _rand(n, bits, lo=0):
    return [random.randrange(lo, 1 << bits) for _ in range(n)]


def test_threshold_gate_is_heaviside():
    g = ThresholdGate(hard=True)
    x = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0], dtype=torch.float64)
    assert g(x).tolist() == [0.0, 0.0, 1.0, 1.0, 1.0]


def test_soft_gate_is_exact_in_forward():
    """Straight-through keeps the forward pass exact while allowing gradients."""
    g = ThresholdGate(hard=False, temperature=0.1, straight_through=True)
    x = torch.tensor([-2.0, 0.0, 2.0], dtype=torch.float64, requires_grad=True)
    y = g(x)
    assert y.tolist() == [0.0, 1.0, 1.0]
    y.sum().backward()
    assert x.grad is not None and torch.any(x.grad != 0)


def test_guard_limb_rejects_oversized_input(ar):
    with pytest.raises(ValueError):
        ar.encode([1 << (ar.cfg.bits + 1)])


def test_limb_bits_cap_is_enforced():
    """>24-bit limbs would break float64 exactness downstream."""
    with pytest.raises(ValueError):
        LimbConfig(bits=64, limb_bits=32)


def test_encode_decode_roundtrip(ar):
    vals = [0, 1, 2, ar.cfg.base - 1, ar.cfg.base, (1 << ar.cfg.bits) - 1]
    assert ar.decode(ar.encode(vals)) == vals


def test_add(ar):
    random.seed(0)
    a, b = _rand(200, ar.cfg.bits - 1), _rand(200, ar.cfg.bits - 1)
    got = ar.decode(ar.add(ar.encode(a), ar.encode(b)))
    assert got == [x + y for x, y in zip(a, b)]


def test_sub_and_borrow(ar):
    random.seed(1)
    a, b = _rand(200, ar.cfg.bits - 1), _rand(200, ar.cfg.bits - 1)
    diff, borrow = ar.sub(ar.encode(a), ar.encode(b))
    assert [int(v) for v in borrow.squeeze(-1).tolist()] == [
        int(x < y) for x, y in zip(a, b)
    ]
    dec = ar.decode(diff)
    for i, (x, y) in enumerate(zip(a, b)):
        if x >= y:
            assert dec[i] == x - y


def test_sub_borrow_out_survives_the_guard_limb(ar):
    """Regression: an unmasked guard-limb borrow wraps to base-1 and hides a<b."""
    a = ar.encode([0, 1, ar.cfg.base - 1, ar.cfg.base])
    b = ar.encode([1, 0, ar.cfg.base, ar.cfg.base - 1])
    _, borrow = ar.sub(a, b)
    assert [int(v) for v in borrow.squeeze(-1).tolist()] == [1, 0, 1, 0]


def test_gte(ar):
    random.seed(2)
    a, b = _rand(200, ar.cfg.bits - 1), _rand(200, ar.cfg.bits - 1)
    got = [int(v) for v in ar.gte(ar.encode(a), ar.encode(b)).squeeze(-1).tolist()]
    assert got == [int(x >= y) for x, y in zip(a, b)]


def test_to_bits(ar):
    random.seed(3)
    a = _rand(200, ar.cfg.bits - 1)
    bits = ar.to_bits(ar.encode(a))
    rec = [sum(int(b) << i for i, b in enumerate(row)) for row in bits.tolist()]
    assert rec == a


def test_shift_matrix_matches_its_slice_implementation(ar):
    """The frozen Linear layer is the specification for the limb shift."""
    x = torch.randn(16, ar.cfg.limbs, dtype=torch.float64)
    manual = torch.cat(
        [torch.zeros(16, 1, dtype=torch.float64), x[:, :-1]], dim=-1
    )
    assert torch.allclose(ar.shift_up(x), manual)


def test_mod_add_double_mul(ar):
    random.seed(4)
    w = ar.cfg.bits // 2
    m = _rand(200, w, lo=3)
    a = [x % y for x, y in zip(_rand(200, w), m)]
    b = [x % y for x, y in zip(_rand(200, w), m)]
    ta, tb, tm = ar.encode(a), ar.encode(b), ar.encode(m)
    assert ar.decode(ar.mod_add(ta, tb, tm)) == [(x + y) % z for x, y, z in zip(a, b, m)]
    assert ar.decode(ar.mod_double(ta, tm)) == [(2 * x) % z for x, z in zip(a, m)]
    assert ar.decode(ar.mod_mul(ta, tb, tm, w)) == [
        (x * y) % z for x, y, z in zip(a, b, m)
    ]


def test_mod_exp_matches_pow():
    ar = LimbArithmetic(LimbConfig(bits=16, limb_bits=8))
    random.seed(5)
    m = _rand(150, 14, lo=3)
    a = [x % y for x, y in zip(_rand(150, 14), m)]
    e = _rand(150, 14)
    got = ar.decode(ar.mod_exp(ar.encode(a), ar.to_bits(ar.encode(e)), ar.encode(m), 16))
    assert got == [pow(x, y, z) for x, y, z in zip(a, e, m)]


def test_all_weights_are_frozen(ar):
    assert all(not p.requires_grad for p in ar.parameters())
