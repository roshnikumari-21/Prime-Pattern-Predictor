"""Per-digit learned arithmetic: the fix for the carry chain.

Why this exists
---------------
The first trainable attempt learned ``(a + b) mod m`` over whole multi-limb
numbers. It was exact at 8-bit, where operands fit in a single limb, and broke
at 16-bit (eps = 0.165, composed MCC 0.168) where they do not. The obstacle was
never primality - it was **carry propagation across limbs**, which the
single-limb case simply never exercised.

The fix follows the project's own thesis: when something needs depth, supply
depth by looping, not by widening the block. So the learned unit shrinks from
"a whole modular addition" to "one digit of an addition":

    add:  (a_i, b_i, carry_in)  -> (digit, carry_out)
    sub:  (a_i, b_i, borrow_in) -> (digit, borrow_out)

and the carry chain becomes an explicit loop of depth L over the limbs.

Two properties this buys, both of which the previous design lacked
-----------------------------------------------------------------
1. **The domain is finite and small.** ``base * base * 2`` = 131,072 cases for
   base 256. That is small enough to *train on the whole domain* and, more
   importantly, to **verify on the whole domain**. Exactness stops being a
   statistical claim and becomes an enumerated fact.

2. **The block is bit-length agnostic.** It sees one digit position, never a
   whole number, so a single trained block works at 8, 16, 32 or 64 bits. The
   loop supplies the length. Scaling costs depth, not retraining.

An honest note for the write-up: a function on 131,072 inputs is a finite
table, and learning it is closer to memorisation than to generalisation. That
is not the interesting part and should not be oversold. The interesting part is
that **looping a memorised digit step yields an exact decider at bit-lengths
whose input space is astronomically larger than anything trained on** - which
is precisely the depth claim.
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["DigitAddBlock", "DigitSubBlock", "LearnedDigitArithmetic"]


class _DigitBlock(nn.Module):
    """One digit position of a ripple-carry operation.

    Input is one-hot over ``(a_digit, b_digit, carry_in)``; output is a digit
    logit vector plus a 2-way carry logit. One-hot rather than scalar because
    the target is exactness on a finite domain, and a scalar encoding forces
    the network to recover discrete structure from a continuous input for no
    benefit.
    """

    def __init__(self, base: int, hidden: int = 512, depth: int = 2) -> None:
        super().__init__()
        self.base = base
        in_dim = 2 * base + 2
        layers: list[nn.Module] = []
        d = in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        self.trunk = nn.Sequential(*layers)
        self.digit_head = nn.Linear(d, base)
        self.carry_head = nn.Linear(d, 2)

    def _featurise(self, a, b, c):
        oa = torch.nn.functional.one_hot(a.long().clamp(0, self.base - 1), self.base)
        ob = torch.nn.functional.one_hot(b.long().clamp(0, self.base - 1), self.base)
        oc = torch.nn.functional.one_hot(c.long().clamp(0, 1), 2)
        return torch.cat([oa, ob, oc], dim=-1).float()

    def forward(self, a, b, c):
        h = self.trunk(self._featurise(a, b, c))
        return self.digit_head(h), self.carry_head(h)

    @torch.no_grad()
    def predict(self, a, b, c):
        """Returns ``(digit, carry)`` as float64 tensors."""
        dl, cl = self(a, b, c)
        return dl.argmax(-1).to(torch.float64), cl.argmax(-1).to(torch.float64)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class DigitAddBlock(_DigitBlock):
    """``(a + b + carry_in)`` at one digit position.

    ``a + b + c <= 2(base-1) + 1 < 2*base``, so ``carry_out`` is always 0 or 1.
    """

    @staticmethod
    def reference(a, b, c, base: int):
        s = a + b + c
        return s % base, torch.div(s, base, rounding_mode="floor")


class DigitSubBlock(_DigitBlock):
    """``(a - b - borrow_in)`` at one digit position.

    The difference lies in ``[-base, base-1]``, so ``borrow_out`` is 0 or 1.
    """

    @staticmethod
    def reference(a, b, c, base: int):
        d = a - b - c
        borrow = (d < 0).to(d.dtype)
        return d + base * borrow, borrow


class LearnedDigitArithmetic(nn.Module):
    """Limb arithmetic whose add and subtract are learned, digit by digit.

    Replaces :meth:`~primenet.models.loopnet.LimbArithmetic.add` and ``sub``
    with explicit loops over the learned digit blocks, and rebuilds ``gte``,
    ``cond_sub`` and ``mod_add`` on top of them. Everything else - ``to_bits``,
    ``mux``, ``encode``/``decode``, and the modular multiply and exponentiate
    loops - is delegated to the constructed arithmetic unchanged.

    The result is that every carry and every borrow in an entire primality
    decision passes through a learned network, at any bit-length, using one
    block that only ever sees a single digit position.
    """

    def __init__(self, arithmetic, add_block: DigitAddBlock, sub_block: DigitSubBlock):
        super().__init__()
        self.ar = arithmetic
        self.add_block = add_block
        self.sub_block = sub_block
        for p in list(add_block.parameters()) + list(sub_block.parameters()):
            p.requires_grad_(False)
        add_block.eval()
        sub_block.eval()
        self.call_count = 0

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._modules["ar"], name)

    # -- learned primitives ------------------------------------------------

    def add(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Ripple-carry addition, every digit through the learned block."""
        limbs = a.shape[-1]
        carry = torch.zeros_like(a[..., 0])
        out = []
        for i in range(limbs):
            self.call_count += 1
            d, carry = self.add_block.predict(a[..., i], b[..., i], carry)
            out.append(d)
        return torch.stack(out, dim=-1)

    def sub(self, a: torch.Tensor, b: torch.Tensor):
        """Ripple-borrow subtraction. Returns ``(difference, borrow_out)``.

        ``borrow_out`` is 1 exactly when ``a < b``, which is what drives every
        comparison and conditional reduction above this layer.
        """
        limbs = a.shape[-1]
        borrow = torch.zeros_like(a[..., 0])
        out = []
        for i in range(limbs):
            self.call_count += 1
            d, borrow = self.sub_block.predict(a[..., i], b[..., i], borrow)
            out.append(d)
        return torch.stack(out, dim=-1), borrow.unsqueeze(-1)

    # -- rebuilt on top of them -------------------------------------------

    def gte(self, a, b):
        return 1.0 - self.sub(a, b)[1]

    def cond_sub(self, x, m):
        diff, borrow = self.sub(x, m)
        return self.ar.mux(borrow, x, diff)

    def mod_add(self, a, b, m):
        return self.cond_sub(self.add(a, b), m)

    def mod_double(self, a, m):
        return self.mod_add(a, a, m)

    def mod_mul(self, a, b, m, nbits):
        b_bits = self.ar.to_bits(b)
        r = torch.zeros_like(a)
        for i in range(nbits - 1, -1, -1):
            r = self.mod_double(r, m)
            r = self.ar.mux(b_bits[..., i : i + 1], self.mod_add(r, a, m), r)
        return r

    def mod_exp(self, a, e_bits, m, nbits):
        one = torch.zeros_like(a)
        one[..., 0] = 1.0
        r = one
        for i in range(nbits - 1, -1, -1):
            r = self.mod_mul(r, r, m, nbits)
            r = self.ar.mux(e_bits[..., i : i + 1], self.mod_mul(r, a, m, nbits), r)
        return r
