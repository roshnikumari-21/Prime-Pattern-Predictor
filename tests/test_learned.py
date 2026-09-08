"""Tests for the trainable track.

Weighted towards **domain and range invariants**, because that is where this
track has actually broken: the first block run trained on ``m`` in the top half
of the range while the exhaustive check enumerated small ``m``, so the reported
numbers described a domain the model had never seen. Tests that only check
tensor shapes would have passed happily.
"""

import pytest
import torch

from primenet.models.loopnet import LimbArithmetic, LimbConfig
from primenet.models.modmul import (
    DigitCodec,
    LearnedLimbArithmetic,
    ModAddBlock,
    ModMulTransformer,
)
from primenet.recover import TRAINED_PARAMS, randomise_weights, weight_error
from primenet.train_block import (
    eval_block_exhaustive,
    sample_limb_batch,
)

CFG = LimbConfig(bits=8, limb_bits=8)


# --- digit codec ---------------------------------------------------------


@pytest.mark.parametrize("base,nd", [(16, 4), (10, 5), (2, 16)])
def test_digit_codec_roundtrip(base, nd):
    c = DigitCodec(base, nd)
    vals = [0, 1, base - 1, base, c.max_value - 1]
    assert c.decode(c.encode(vals)).tolist() == vals
    assert c.decode(c.encode_tensor(torch.tensor(vals))).tolist() == vals


def test_digit_codec_rejects_out_of_range():
    c = DigitCodec(16, 4)
    with pytest.raises(ValueError):
        c.encode([c.max_value])


def test_digit_codec_is_little_endian():
    """LSB first - relied on by the model's positional structure."""
    c = DigitCodec(16, 4)
    assert c.encode([0x1234])[0].tolist() == [4, 3, 2, 1]


# --- sampling invariants -------------------------------------------------


def test_sample_limb_batch_invariants():
    ar = LimbArithmetic(CFG)
    a, b, m, want = sample_limb_batch(4000, CFG, ar, "cpu")
    powers = CFG.base ** torch.arange(CFG.limbs, dtype=torch.int64)

    def val(t):
        return (t.to(torch.int64) * powers).sum(-1)

    av, bv, mv, wv = (val(t) for t in (a, b, m, want))
    assert bool((mv % 2 == 1).all()), "modulus must be odd, as in Miller-Rabin"
    assert bool((av < mv).all()) and bool((bv < mv).all())
    assert bool((wv == (av + bv) % mv).all()), "target must be (a+b) mod m"


def test_sampled_modulus_covers_the_full_range():
    """Regression: training on only the top half of the range made the
    exhaustive check evaluate inputs the model had never been trained on."""
    ar = LimbArithmetic(CFG)
    _, _, m, _ = sample_limb_batch(20_000, CFG, ar, "cpu")
    powers = CFG.base ** torch.arange(CFG.limbs, dtype=torch.int64)
    mv = (m.to(torch.int64) * powers).sum(-1)
    hi = CFG.base ** (CFG.limbs - 1)
    assert int(mv.min()) < hi // 4, "small moduli must appear in training"
    assert int(mv.max()) > hi // 2, "large moduli must appear in training"


def test_exhaustive_eval_never_exceeds_representable_range():
    """Asking for a huge max_m must clamp, not silently test unrepresentable
    inputs."""
    block = ModAddBlock(limbs=CFG.limbs, base=CFG.base, hidden=32, depth=1)
    res = eval_block_exhaustive(block, CFG, "cpu", max_m=10**9)
    assert res["max_m"] <= CFG.base ** (CFG.limbs - 1) - 1


def test_exhaustive_eval_counts_every_pair():
    block = ModAddBlock(limbs=CFG.limbs, base=CFG.base, hidden=32, depth=1)
    res = eval_block_exhaustive(block, CFG, "cpu", max_m=21)
    assert res["exhaustive_total"] == sum(m * m for m in range(3, 22, 2))


# --- block plumbing ------------------------------------------------------


def test_modadd_block_shapes():
    block = ModAddBlock(limbs=CFG.limbs, base=CFG.base, hidden=64, depth=2)
    a = torch.zeros(7, CFG.limbs, dtype=torch.float64)
    out = block(a, a, a)
    assert out.shape == (7, CFG.limbs, CFG.base)
    assert block.predict(a, a, a).shape == (7, CFG.limbs)


def test_modmul_transformer_shapes():
    net = ModMulTransformer(base=16, ndigits=4, d_model=32, layers=1, nhead=2, ff=64)
    d = torch.zeros(5, 4, dtype=torch.long)
    assert net(d, d, d).shape == (5, 4, 16)


def test_learned_arithmetic_overrides_only_mod_add():
    """Everything except mod_add must still come from the constructed code."""
    ar = LimbArithmetic(CFG)
    block = ModAddBlock(limbs=CFG.limbs, base=CFG.base, hidden=32, depth=1)
    la = LearnedLimbArithmetic(ar, block)
    a = ar.encode([5, 9])
    b = ar.encode([3, 4])
    # delegated, so must match the constructed result exactly
    assert ar.decode(la.add(a, b)) == [8, 13]
    assert la.decode(la.encode([7]))[0] == 7
    assert la.cfg is CFG


def test_learned_arithmetic_counts_block_calls():
    ar = LimbArithmetic(CFG)
    block = ModAddBlock(limbs=CFG.limbs, base=CFG.base, hidden=32, depth=1)
    la = LearnedLimbArithmetic(ar, block)
    a, m = ar.encode([3]), ar.encode([7])
    before = la.call_count
    la.mod_double(a, m)
    assert la.call_count == before + 1


def test_learned_block_is_frozen():
    ar = LimbArithmetic(CFG)
    block = ModAddBlock(limbs=CFG.limbs, base=CFG.base, hidden=32, depth=1)
    la = LearnedLimbArithmetic(ar, block)
    assert all(not p.requires_grad for p in la.block.parameters())


# --- Level 0 recovery ----------------------------------------------------


def test_randomise_touches_only_used_parameters():
    """Regression: randomising value_readout, which `add` never calls, made the
    reported weight error meaningless (it can never receive a gradient)."""
    ar = LimbArithmetic(CFG)
    before = {n: p.data.clone() for n, p in ar.named_parameters()}
    randomise_weights(ar)
    for name, p in ar.named_parameters():
        if name in TRAINED_PARAMS:
            assert p.requires_grad
            assert not torch.equal(p.data, before[name])
        else:
            assert not p.requires_grad
            assert torch.equal(p.data, before[name])


def test_weight_error_is_zero_for_the_constructed_solution():
    a, b = LimbArithmetic(CFG), LimbArithmetic(CFG)
    assert all(v == 0.0 for v in weight_error(a, b).values())
    assert set(weight_error(a, b)) == set(TRAINED_PARAMS)


# --- composition plumbing ------------------------------------------------


class _ExactModAdd(torch.nn.Module):
    """A stub block that computes ``(a + b) mod m`` perfectly.

    Substituting this isolates the composition machinery - the overridden
    ``mod_mul`` and ``mod_exp`` in :class:`LearnedLimbArithmetic` - from the
    learned block's accuracy. If these tests fail, the loop is wrong, and no
    amount of block training would have saved it.
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self._p = torch.nn.Parameter(torch.zeros(1))

    def _val(self, t):
        powers = self.cfg.base ** torch.arange(t.shape[-1], dtype=torch.int64)
        return (t.round().to(torch.int64) * powers).sum(-1)

    def predict(self, a, b, m):
        av, bv, mv = self._val(a), self._val(b), self._val(m)
        # The witness loop is branch-free, so degenerate inputs (n = 0 and
        # n = 1) reach the block as m = 0. Their results are discarded by the
        # final mux, but the block still has to return *something* rather than
        # divide by zero. The trained block absorbs these silently; a stub must
        # be told to. Note this means the block is fed out-of-distribution
        # inputs during a real run, which is why the end-to-end check in
        # compose.py - not the block's own exhaustive score - is what certifies
        # correctness.
        r = (av + bv) % mv.clamp(min=1)
        powers = self.cfg.base ** torch.arange(a.shape[-1], dtype=torch.int64)
        return (
            torch.div(r.unsqueeze(-1), powers, rounding_mode="floor") % self.cfg.base
        ).to(torch.float64)


def _learned_net(bits, limb_bits, bases):
    from primenet.models.loopnet import MillerRabinLoopNet

    net = MillerRabinLoopNet(bits=bits, limb_bits=limb_bits, bases=bases)
    net.arith = LearnedLimbArithmetic(net.arith, _ExactModAdd(net.cfg))
    return net


def test_composed_mod_mul_matches_constructed():
    """The overridden double-and-add must agree with the constructed one."""
    cfg = LimbConfig(bits=8, limb_bits=8)
    ar = LimbArithmetic(cfg)
    la = LearnedLimbArithmetic(ar, _ExactModAdd(cfg))
    m = ar.encode([251] * 16)
    a = ar.encode(list(range(16)))
    b = ar.encode(list(range(16, 32)))
    assert ar.decode(la.mod_mul(a, b, m, 8)) == ar.decode(ar.mod_mul(a, b, m, 8))


def test_composed_mod_exp_matches_pow():
    cfg = LimbConfig(bits=8, limb_bits=8)
    ar = LimbArithmetic(cfg)
    la = LearnedLimbArithmetic(ar, _ExactModAdd(cfg))
    mods = [251, 241, 239, 233]
    exps = [7, 13, 100, 3]
    bases_ = [2, 3, 5, 7]
    m, e, a = ar.encode(mods), ar.encode(exps), ar.encode(bases_)
    got = ar.decode(la.mod_exp(a, ar.to_bits(e), m, 8))
    assert got == [pow(x, y, z) for x, y, z in zip(bases_, exps, mods)]


def test_composed_net_is_exact_with_a_perfect_block():
    """End-to-end: a perfect block inside the loop must decide primality
    exactly for every 8-bit n. This is the plumbing test for compose.py."""
    from sympy import isprime

    net = _learned_net(bits=8, limb_bits=8, bases=(2,))
    nums = list(range(256))
    assert net.predict(nums) == [isprime(n) for n in nums]


def test_block_call_count_scales_with_bit_length():
    """M, the invocations per decision, must grow with bits - that growth is
    the depth the thesis is about."""
    counts = []
    for bits in (4, 8):
        net = _learned_net(bits=bits, limb_bits=8, bases=(2,))
        net.arith.call_count = 0
        net.predict([15 if bits == 4 else 251])
        counts.append(net.arith.call_count)
    assert counts[1] > counts[0]


# --- per-digit blocks (the carry-chain fix) ------------------------------


def _perfect_digit(base, ref):
    class _P(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def predict(self, a, b, c):
            d, k = ref(a.long(), b.long(), c.long(), base)
            return d.to(torch.float64), k.to(torch.float64)

    return _P()


def test_digit_domain_is_fully_enumerated():
    """The block's whole input space must be 131,072 distinct triples at
    base 256 - that finiteness is what lets exactness be counted, not sampled."""
    from primenet.train_digits import _full_domain

    base = 16
    a, b, c = _full_domain(base, "cpu")
    assert a.numel() == base * base * 2
    seen = {(int(x), int(y), int(z)) for x, y, z in zip(a, b, c)}
    assert len(seen) == a.numel(), "domain must contain no duplicates"


@pytest.mark.parametrize("base", [16, 256])
def test_digit_add_reference_is_correct(base):
    from primenet.models.digitblocks import DigitAddBlock
    from primenet.train_digits import _full_domain

    a, b, c = _full_domain(base, "cpu")
    d, carry = DigitAddBlock.reference(a, b, c, base)
    assert bool((d + base * carry == a + b + c).all())
    assert bool(((carry == 0) | (carry == 1)).all())
    assert bool(((d >= 0) & (d < base)).all())


@pytest.mark.parametrize("base", [16, 256])
def test_digit_sub_reference_is_correct(base):
    from primenet.models.digitblocks import DigitSubBlock
    from primenet.train_digits import _full_domain

    a, b, c = _full_domain(base, "cpu")
    d, borrow = DigitSubBlock.reference(a, b, c, base)
    assert bool((d - base * borrow == a - b - c).all())
    assert bool(((borrow == 0) | (borrow == 1)).all())
    assert bool(((d >= 0) & (d < base)).all())


def test_digit_loop_addition_is_exact():
    """The ripple loop over perfect digit blocks must equal real addition."""
    from primenet.models.digitblocks import (
        DigitAddBlock,
        DigitSubBlock,
        LearnedDigitArithmetic,
    )

    cfg = LimbConfig(bits=32, limb_bits=8)
    ar = LimbArithmetic(cfg)
    la = LearnedDigitArithmetic(
        ar,
        _perfect_digit(cfg.base, DigitAddBlock.reference),
        _perfect_digit(cfg.base, DigitSubBlock.reference),
    )
    vals_a = [0, 1, 255, 256, 65535, 1 << 20, (1 << 24) - 1]
    vals_b = [0, 255, 1, 65535, 256, 12345, 1]
    got = ar.decode(la.add(ar.encode(vals_a), ar.encode(vals_b)))
    assert got == [x + y for x, y in zip(vals_a, vals_b)]


def test_digit_loop_subtraction_and_borrow():
    from primenet.models.digitblocks import (
        DigitAddBlock,
        DigitSubBlock,
        LearnedDigitArithmetic,
    )

    cfg = LimbConfig(bits=32, limb_bits=8)
    ar = LimbArithmetic(cfg)
    la = LearnedDigitArithmetic(
        ar,
        _perfect_digit(cfg.base, DigitAddBlock.reference),
        _perfect_digit(cfg.base, DigitSubBlock.reference),
    )
    xs = [100, 256, 0, 65536, 5]
    ys = [1, 255, 1, 1, 5]
    diff, borrow = la.sub(ar.encode(xs), ar.encode(ys))
    assert [int(v) for v in borrow.squeeze(-1)] == [int(x < y) for x, y in zip(xs, ys)]
    dec = ar.decode(diff)
    for i, (x, y) in enumerate(zip(xs, ys)):
        if x >= y:
            assert dec[i] == x - y


@pytest.mark.parametrize("bits,limit,bases", [(8, 256, (2,)), (12, 1500, (2, 3))])
def test_digit_composed_net_is_exact_with_perfect_blocks(bits, limit, bases):
    """The composition must be exact at more than one bit-length - that
    bit-length independence is the entire point of the per-digit redesign."""
    from sympy import isprime

    from primenet.models.digitblocks import (
        DigitAddBlock,
        DigitSubBlock,
        LearnedDigitArithmetic,
    )
    from primenet.models.loopnet import MillerRabinLoopNet

    net = MillerRabinLoopNet(bits=bits, limb_bits=8, bases=bases)
    net.arith = LearnedDigitArithmetic(
        net.arith,
        _perfect_digit(net.cfg.base, DigitAddBlock.reference),
        _perfect_digit(net.cfg.base, DigitSubBlock.reference),
    )
    nums = list(range(min(limit, 1 << bits)))
    assert net.predict(nums) == [isprime(n) for n in nums]
