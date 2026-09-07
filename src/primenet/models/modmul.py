"""Learnable modular multiplication: ``(a * b) mod m``.

This is the unit of learning for the trained track. The constructed network in
:mod:`primenet.models.loopnet` computes this exactly with frozen weights; here
the same function is *learned from examples*, then frozen and substituted back
into the loop.

Why this task and not "predict primality"
-----------------------------------------
Primality from a raw integer is not learnable (Kolpakov & Rocke, and our own
fixed-depth results). Modular multiplication is a different animal: it is an
ordinary arithmetic function with abundant free training data. If it can be
learned to sufficient precision, composing it O(k) times *is* a primality test.
So this reduces "learn primality" to "learn arithmetic, then iterate" - which is
exactly the depth thesis, with the arithmetic supplied by gradient descent
rather than by hand.

The hard part: m varies
-----------------------
Most published "transformers learn modular arithmetic" results use a **fixed**
modulus, where the task collapses to learning one finite group's Cayley table.
Here ``m`` is the number being primality-tested, so it changes every example.
That is substantially harder and is the main risk in this track. A
fixed-modulus configuration is available (``--fixed-modulus`` in
:mod:`primenet.distill`) purely as a control, to distinguish "the setup is
broken" from "the task is hard".

Exact-match is the only metric that counts
------------------------------------------
A primality decision chains these blocks many times. Per-digit accuracy is
therefore meaningless: a block that gets 99.9% of digits right can still be
wrong on most whole answers, and one wrong answer anywhere corrupts the
decision. Everything here reports **exact match over the whole output**.

Two learnable units live here, and the difference between them is a result
-------------------------------------------------------------------------
:class:`ModMulTransformer` learns the **whole** ``(a*b) mod m`` in one shot.
Measured outcome: it does not learn. It sits at chance even at 8 bits with a
*fixed* modulus (exact-match 0.017 against a 0.004 chance floor, per-digit
0.101 against 0.062), which is a lookup table a 4-layer transformer should
memorise easily. The control run is what establishes this as a property of the
framing rather than a bug.

:class:`ModAddBlock` learns the **inner-loop primitive** instead:
``(a + b) mod m`` for ``a, b < m``, which is add-then-conditionally-subtract -
a piecewise-linear function with a single branch, and exactly the constant-depth
block the TC^0 argument says the loop should be built from. Depth then comes
from iterating it, which is the thesis.

The contrast is the point. Asking a network to swallow a whole modular
multiplication is asking it to be deep in one step, and it fails. Asking it to
learn one shallow step and then supplying the depth by looping is the thing
that works.
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = [
    "DigitCodec",
    "ModMulTransformer",
    "LearnedModMul",
    "ModAddBlock",
    "LearnedLimbArithmetic",
]


class DigitCodec:
    """Converts integers to little-endian base-``base`` digit tokens and back.

    Little-endian because carries propagate from least- to most-significant, so
    LSB-first ordering lets a causal or positional model see the operand digits
    in the order arithmetic actually consumes them. This is a well-established
    trick in the learned-arithmetic literature and it matters in practice.
    """

    def __init__(self, base: int = 16, ndigits: int = 4) -> None:
        self.base = base
        self.ndigits = ndigits

    @property
    def max_value(self) -> int:
        return self.base**self.ndigits

    def encode(self, values, device=None) -> torch.Tensor:
        """Python ints -> ``(N, ndigits)`` long tensor, little-endian."""
        rows = []
        for v in values:
            v = int(v)
            if not 0 <= v < self.max_value:
                raise ValueError(
                    f"{v} outside [0, {self.max_value}) for base={self.base} "
                    f"ndigits={self.ndigits}"
                )
            rows.append([(v // self.base**i) % self.base for i in range(self.ndigits)])
        return torch.tensor(rows, dtype=torch.long, device=device)

    def encode_tensor(self, values: torch.Tensor) -> torch.Tensor:
        """Same, but for a tensor of values - stays on device, no Python loop."""
        v = values.to(torch.int64).reshape(-1, 1)
        powers = self.base ** torch.arange(
            self.ndigits, device=values.device, dtype=torch.int64
        )
        return torch.div(v, powers, rounding_mode="floor") % self.base

    def decode(self, digits: torch.Tensor) -> torch.Tensor:
        """``(N, ndigits)`` digits -> ``(N,)`` integer values."""
        powers = self.base ** torch.arange(
            self.ndigits, device=digits.device, dtype=torch.int64
        )
        return (digits.to(torch.int64) * powers).sum(dim=-1)


class ModMulTransformer(nn.Module):
    """Encoder-only transformer predicting the digits of ``(a * b) mod m``.

    The three operands are laid out as one token sequence, each digit carrying a
    **segment embedding** saying whether it belongs to a, b or m - without it the
    model cannot tell the operands apart, since they share a digit vocabulary.

    ``ndigits`` learnable **output slots** are appended to the sequence, and the
    answer is read from those positions. This makes the whole prediction
    non-autoregressive: all output digits are produced in one forward pass,
    which is what allows the block to sit inside a loop that already has O(k)
    sequential steps of its own. An autoregressive decoder would multiply the
    depth by another factor of ``ndigits``.
    """

    def __init__(
        self,
        base: int = 16,
        ndigits: int = 4,
        d_model: int = 256,
        nhead: int = 8,
        layers: int = 6,
        ff: int = 1024,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.codec = DigitCodec(base, ndigits)
        self.base, self.ndigits = base, ndigits

        seq_len = 3 * ndigits + ndigits  # a, b, m, then the output slots
        self.digit_embed = nn.Embedding(base, d_model)
        self.slot_embed = nn.Parameter(torch.randn(ndigits, d_model) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(seq_len, d_model) * 0.02)
        self.seg_embed = nn.Embedding(4, d_model)  # 0=a 1=b 2=m 3=output

        layer = nn.TransformerEncoderLayer(
            d_model, nhead, ff, dropout=dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, base)

        seg = torch.cat(
            [
                torch.zeros(ndigits, dtype=torch.long),
                torch.ones(ndigits, dtype=torch.long),
                torch.full((ndigits,), 2, dtype=torch.long),
                torch.full((ndigits,), 3, dtype=torch.long),
            ]
        )
        self.register_buffer("segments", seg)

    def forward(
        self, a_dig: torch.Tensor, b_dig: torch.Tensor, m_dig: torch.Tensor
    ) -> torch.Tensor:
        """``(N, ndigits)`` digit tensors -> ``(N, ndigits, base)`` logits."""
        n = a_dig.shape[0]
        operands = torch.cat([a_dig, b_dig, m_dig], dim=1)  # (N, 3*ndigits)
        h_operands = self.digit_embed(operands)
        h_slots = self.slot_embed.unsqueeze(0).expand(n, -1, -1)
        h = torch.cat([h_operands, h_slots], dim=1)
        h = h + self.pos_embed.unsqueeze(0) + self.seg_embed(self.segments).unsqueeze(0)
        h = self.encoder(h)
        return self.head(self.norm(h[:, -self.ndigits :]))

    @torch.no_grad()
    def predict_values(self, a: torch.Tensor, b: torch.Tensor, m: torch.Tensor):
        """Integer tensors in, integer tensor out."""
        c = self.codec
        logits = self(c.encode_tensor(a), c.encode_tensor(b), c.encode_tensor(m))
        return c.decode(logits.argmax(dim=-1))

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class LearnedModMul(nn.Module):
    """Adapter making a trained :class:`ModMulTransformer` a drop-in for
    :meth:`primenet.models.loopnet.LimbArithmetic.mod_mul`.

    Converts limb tensors to digit tokens and back entirely with tensor ops, so
    the substituted loop stays on-device and no Python integer round-trip is
    introduced into the inner loop.

    Note the semantic difference from the constructed block: this one can be
    **wrong**. Substituting it into ``mod_exp`` is precisely the error-compounding
    experiment - a single wrong answer anywhere corrupts the primality decision,
    and measuring how often that happens is the point.
    """

    def __init__(self, model: ModMulTransformer, limb_bits: int = 16) -> None:
        super().__init__()
        self.model = model
        self.limb_bits = limb_bits
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()
        #: incremented on every call, so callers can report block invocations
        self.call_count = 0

    def _limbs_to_value(self, x: torch.Tensor) -> torch.Tensor:
        powers = (1 << self.limb_bits) ** torch.arange(
            x.shape[-1], device=x.device, dtype=torch.int64
        )
        return (x.round().to(torch.int64) * powers).sum(dim=-1)

    def _value_to_limbs(self, v: torch.Tensor, limbs: int) -> torch.Tensor:
        base = 1 << self.limb_bits
        powers = base ** torch.arange(limbs, device=v.device, dtype=torch.int64)
        out = torch.div(v.unsqueeze(-1), powers, rounding_mode="floor") % base
        return out.to(torch.float64)

    def forward(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        m: torch.Tensor,
        nbits: int | None = None,
    ) -> torch.Tensor:
        """Signature-compatible with ``LimbArithmetic.mod_mul``."""
        self.call_count += 1
        av, bv, mv = (self._limbs_to_value(t) for t in (a, b, m))
        out = self.model.predict_values(av, bv, mv)
        return self._value_to_limbs(out, a.shape[-1])


class ModAddBlock(nn.Module):
    """Learns ``(a + b) mod m`` for ``a, b < m`` - the inner-loop primitive.

    This is the constant-depth block the TC^0 argument points at. As a function
    it is::

        s = a + b
        result = s - m  if s >= m  else  s

    piecewise-linear with a single branch, which a small MLP can represent
    exactly: ``a + b - m * step(a + b - m)``. The point of *learning* it rather
    than writing it is that everything above it - the double-and-add loop, the
    square-and-multiply loop, the witness loop - is then depth supplied by
    iteration, exactly as the thesis claims.

    Operands are limb vectors matching
    :class:`~primenet.models.loopnet.LimbArithmetic`, so a trained block drops
    straight into the existing loop. Each output limb is produced by
    **classification over ``base`` classes** rather than regression: the loop
    needs exact integers, and a regression head that is off by 0.4 is silently
    wrong after rounding, whereas a classifier's confidence is measurable.
    """

    def __init__(
        self,
        limbs: int,
        base: int,
        hidden: int = 512,
        depth: int = 3,
        onehot: bool = True,
    ) -> None:
        super().__init__()
        self.limbs, self.base, self.onehot = limbs, base, onehot
        in_dim = 3 * limbs * (base if onehot else 1)
        layers: list[nn.Module] = []
        d = in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        layers.append(nn.Linear(d, limbs * base))
        self.net = nn.Sequential(*layers)

    def _featurise(self, *limb_tensors: torch.Tensor) -> torch.Tensor:
        x = torch.cat(limb_tensors, dim=-1)
        if not self.onehot:
            return (x / self.base).float()
        idx = x.round().long().clamp_(0, self.base - 1)
        return (
            torch.nn.functional.one_hot(idx, self.base).float().flatten(start_dim=1)
        )

    def forward(
        self, a: torch.Tensor, b: torch.Tensor, m: torch.Tensor
    ) -> torch.Tensor:
        """Limb tensors ``(N, L)`` -> logits ``(N, L, base)``."""
        h = self.net(self._featurise(a, b, m))
        return h.view(-1, self.limbs, self.base)

    @torch.no_grad()
    def predict(self, a: torch.Tensor, b: torch.Tensor, m: torch.Tensor):
        """Limb tensors in, limb tensor out (float64, matching the loop)."""
        return self(a, b, m).argmax(dim=-1).to(torch.float64)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class LearnedLimbArithmetic(nn.Module):
    """:class:`~primenet.models.loopnet.LimbArithmetic` with ``mod_add`` learned.

    Delegates everything to the constructed arithmetic except ``mod_add``, which
    is served by a trained :class:`ModAddBlock`. Since ``mod_double`` calls
    ``mod_add``, and ``mod_mul`` is a double-and-add loop over ``mod_double`` and
    ``mod_add``, and ``mod_exp`` is square-and-multiply over ``mod_mul``, a single
    learned block ends up carrying the entire modular exponentiation.

    That is the error-compounding experiment in its sharpest form: one learned
    function, invoked O(k^2) times per witness, and every invocation must be
    right.
    """

    def __init__(self, arithmetic, block: ModAddBlock) -> None:
        super().__init__()
        self.ar = arithmetic
        self.block = block
        for p in self.block.parameters():
            p.requires_grad_(False)
        self.block.eval()
        self.call_count = 0

    def __getattr__(self, name: str):
        # anything not overridden below falls through to the constructed arithmetic
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._modules["ar"], name)

    def mod_add(self, a, b, m):
        self.call_count += 1
        return self.block.predict(a, b, m)

    def mod_double(self, a, m):
        return self.mod_add(a, a, m)

    def mod_mul(self, a, b, m, nbits):
        """Double-and-add, but every step routed through the learned block."""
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
            r = self.ar.mux(
                e_bits[..., i : i + 1], self.mod_mul(r, a, m, nbits), r
            )
        return r
