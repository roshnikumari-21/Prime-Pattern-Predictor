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
