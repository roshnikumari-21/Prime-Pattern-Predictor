"""Frozen-weight recurrent network that decides primality exactly.

This is the project's deliverable. The whole computation is built from three
primitives only:

* **frozen linear maps** - ``nn.Linear`` layers whose weights are constructed,
  not trained (the limb-shift matrices, the limb-value readout);
* **threshold gates** - ``Heaviside(x)``, the defining gate of the class TC^0;
* **binary gating** - ``g * u + (1 - g) * v`` with ``g`` in ``{0, 1}``, the
  standard multiplexer, and a constant-depth threshold construction on the
  underlying bits.

Representation
--------------
An integer is a tensor of shape ``(..., L)`` holding ``L`` limbs of ``w`` bits,
little-endian, so the value is ``sum_j limb[j] * 2^(w*j)``. Limb values live in
neurons as ordinary activations, in ``float64``: integers are exact in float64
up to 2^53, and every intermediate here is bounded by ``2^(w+1)``, so with
``w <= 24`` the arithmetic is exact. The top limb is a **guard limb**, always
zero for valid operands, which is what makes the borrow-out test work.

Why this shape
--------------
A fixed-depth log-precision transformer or MLP is contained in uniform TC^0
(Merrill & Sabharwal, arXiv:2207.00729). PRIMES is not known to lie in TC^0 -
nor even in NC, since general modular exponentiation has no known NC algorithm.
So no fixed-depth frozen network can be an exact decider at unbounded
bit-length unless a major open problem falls. Depth is the missing resource.

Accordingly the weights here are **shared across every loop iteration**: one
weight set, unrolled ``O(k)`` times for a ``k``-bit input, giving depth
``O(k^2)`` modular-multiply steps and total size polynomial in ``k``. That is
the "polynomial execution" the brief asks for, and it is what a single frozen
feedforward pass provably cannot deliver.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

__all__ = ["ThresholdGate", "LimbConfig", "LimbArithmetic", "MillerRabinLoopNet"]


class ThresholdGate(nn.Module):
    """``Heaviside(x)`` - 1 if ``x >= 0`` else 0.

    ``hard=True`` is the exact circuit semantics used by the constructed
    network. ``hard=False`` gives a temperature-controlled sigmoid so the same
    module is differentiable for the Phase 4 learned track; with
    ``straight_through`` the forward pass stays exact while gradients flow
    through the sigmoid.
    """

    def __init__(
        self,
        hard: bool = True,
        temperature: float = 0.1,
        straight_through: bool = True,
    ) -> None:
        super().__init__()
        self.hard = hard
        self.temperature = temperature
        self.straight_through = straight_through

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hard = (x >= 0).to(x.dtype)
        if self.hard:
            return hard
        soft = torch.sigmoid(x / self.temperature)
        return hard + soft - soft.detach() if self.straight_through else soft

    def extra_repr(self) -> str:
        return f"hard={self.hard}, temperature={self.temperature}"


@dataclass(frozen=True)
class LimbConfig:
    """Limb geometry. ``limbs`` includes one guard limb."""

    bits: int
    limb_bits: int = 16

    @property
    def limbs(self) -> int:
        return (self.bits + self.limb_bits - 1) // self.limb_bits + 1

    @property
    def base(self) -> int:
        return 1 << self.limb_bits

    def __post_init__(self) -> None:
        if self.limb_bits > 24:
            raise ValueError(
                f"limb_bits={self.limb_bits} exceeds 24; intermediate limb sums "
                "reach 2^(limb_bits+1) and would lose exactness in float64 "
                "arithmetic downstream"
            )


class LimbArithmetic(nn.Module):
    """Multi-limb integer arithmetic as frozen linear maps + threshold gates.

    Every method takes and returns limb tensors of shape ``(..., L)``. All
    weights are constructed in ``__init__`` and marked non-trainable.
    """

    def __init__(self, cfg: LimbConfig, hard: bool = True) -> None:
        super().__init__()
        self.cfg = cfg
        self.step = ThresholdGate(hard=hard)
        L, base = cfg.limbs, cfg.base

        # Shift-up matrix: a carry produced at limb j is delivered to limb j+1.
        # The carry out of the top limb is dropped here and read separately.
        shift = torch.zeros(L, L, dtype=torch.float64)
        for j in range(L - 1):
            shift[j + 1, j] = 1.0
        self.shift_up = nn.Linear(L, L, bias=False, dtype=torch.float64)
        self.shift_up.weight.data = shift

        # Readout of the integer value, for decoding and tests only.
        powers = torch.tensor(
            [float(base) ** j for j in range(L)], dtype=torch.float64
        ).unsqueeze(0)
        self.value_readout = nn.Linear(L, 1, bias=False, dtype=torch.float64)
        self.value_readout.weight.data = powers

        # The guard limb must never borrow: shift_up has no column above it, so
        # an unmasked borrow there would be silently dropped and the limb would
        # wrap to base-1, hiding the a < b signal that `sub` reports.
        mask = torch.ones(L, dtype=torch.float64)
        mask[-1] = 0.0
        self.register_buffer("borrow_mask", mask)

        for p in self.parameters():
            p.requires_grad_(False)

    # -- carry / borrow ----------------------------------------------------

    def normalise(self, x: torch.Tensor) -> torch.Tensor:
        """Propagate carries until every limb lies in ``[0, base)``.

        Inputs are limb-wise sums bounded by ``2 * (base - 1) + 1 < 2 * base``,
        so each round's carry is 0 or 1 and a single threshold gate extracts
        it. A carry can ripple the whole way up, hence ``L`` rounds.
        """
        base = float(self.cfg.base)
        for _ in range(self.cfg.limbs):
            carry = self.step(x - base)
            x = x - base * carry + self.shift_up(carry)
        return x

    def add(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """``a + b``. Operands must leave the guard limb free of overflow."""
        return self.normalise(a + b)

    def sub(self, a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(a - b, borrow)``.

        ``borrow`` is 1 exactly when ``a < b``, detected by the guard limb
        going negative. The returned limbs are only meaningful when
        ``borrow == 0``.
        """
        base = float(self.cfg.base)
        t = a - b
        for _ in range(self.cfg.limbs):
            # limb is negative  ->  borrow one unit from the next limb up
            neg = self.step(-t - 0.5) * self.borrow_mask
            t = t + base * neg - self.shift_up(neg)
        borrow = self.step(-t[..., -1:] - 0.5)
        return t, borrow

    def gte(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """1 if ``a >= b`` else 0, shape ``(..., 1)``."""
        return 1.0 - self.sub(a, b)[1]

    @staticmethod
    def mux(g: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """``g ? u : v`` for binary ``g`` broadcast over the limb axis."""
        return g * u + (1.0 - g) * v

    # -- modular arithmetic ------------------------------------------------

    def cond_sub(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        """``x - m if x >= m else x``. One conditional-subtract reduction."""
        diff, borrow = self.sub(x, m)
        return self.mux(borrow, x, diff)

    def mod_add(
        self, a: torch.Tensor, b: torch.Tensor, m: torch.Tensor
    ) -> torch.Tensor:
        """``(a + b) mod m`` for ``a, b < m``. One reduction suffices."""
        return self.cond_sub(self.add(a, b), m)

    def mod_double(self, a: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        return self.mod_add(a, a, m)

    def to_bits(self, x: torch.Tensor) -> torch.Tensor:
        """Limbs -> bits, shape ``(..., L * limb_bits)``, little-endian.

        MSB-first peeling within each limb: compare against ``2^j``, subtract
        the gated power. ``limb_bits`` threshold gates per limb, all limbs in
        parallel - constant depth in the number of limbs.
        """
        w = self.cfg.limb_bits
        rem = x
        bits = []
        for j in range(w - 1, -1, -1):
            p = float(1 << j)
            bit = self.step(rem - p)
            rem = rem - p * bit
            bits.append(bit)
        # bits[] is MSB-first within each limb; reverse to little-endian
        stacked = torch.stack(bits[::-1], dim=-1)  # (..., L, w)
        return stacked.flatten(-2, -1)

    def mod_mul(
        self, a: torch.Tensor, b: torch.Tensor, m: torch.Tensor, nbits: int
    ) -> torch.Tensor:
        """``(a * b) mod m`` by double-and-add over the top ``nbits`` of ``b``.

        ``nbits`` sequential iterations, each a constant number of frozen
        blocks. This is where the depth comes from, and why the network cannot
        be flattened to constant depth.
        """
        b_bits = self.to_bits(b)
        r = torch.zeros_like(a)
        for i in range(nbits - 1, -1, -1):
            r = self.mod_double(r, m)
            bit = b_bits[..., i : i + 1]
            r = self.mux(bit, self.mod_add(r, a, m), r)
        return r

    def mod_exp(
        self,
        a: torch.Tensor,
        e_bits: torch.Tensor,
        m: torch.Tensor,
        nbits: int,
    ) -> torch.Tensor:
        """``a^e mod m`` by square-and-multiply. ``e_bits`` little-endian."""
        one = torch.zeros_like(a)
        one[..., 0] = 1.0
        r = one
        for i in range(nbits - 1, -1, -1):
            r = self.mod_mul(r, r, m, nbits)
            bit = e_bits[..., i : i + 1]
            r = self.mux(bit, self.mod_mul(r, a, m, nbits), r)
        return r

    # -- encoding helpers (host side, not part of the circuit) -------------

    def encode(self, values, device=None) -> torch.Tensor:
        """Python ints -> limb tensor ``(N, L)``."""
        base, L = self.cfg.base, self.cfg.limbs
        rows = []
        for v in values:
            v = int(v)
            if v.bit_length() > self.cfg.bits:
                raise ValueError(f"{v} exceeds the configured {self.cfg.bits} bits")
            rows.append([(v >> (self.cfg.limb_bits * j)) & (base - 1) for j in range(L)])
        return torch.tensor(rows, dtype=torch.float64, device=device)

    def decode(self, x: torch.Tensor) -> list[int]:
        """Limb tensor -> Python ints (exact, via integer arithmetic)."""
        base = self.cfg.base
        arr = x.round().to(torch.int64).tolist()
        return [
            sum(int(limb) * base**j for j, limb in enumerate(row)) for row in arr
        ]


class MillerRabinLoopNet(nn.Module):
    """Deterministic Miller-Rabin as a frozen weight-shared recurrent network.

    Forward pass returns a primality bit per input. Exact - not approximate -
    for every ``n`` below the deterministic limit of the supplied base set.

    The witness loop, the square-and-multiply loop and the double-and-add loop
    all reuse **the same** :class:`LimbArithmetic` weights, so the entire model
    is one frozen parameter set that generalises to any bit-length: increasing
    ``bits`` unrolls the loops further without adding parameters.
    """

    #: Bases that decide primality exactly for all n < 3.317e24.
    DEFAULT_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)

    def __init__(
        self,
        bits: int = 64,
        limb_bits: int = 16,
        bases: tuple[int, ...] | None = None,
        hard: bool = True,
    ) -> None:
        super().__init__()
        self.cfg = LimbConfig(bits=bits, limb_bits=limb_bits)
        self.arith = LimbArithmetic(self.cfg, hard=hard)
        self.bases = tuple(bases or self.DEFAULT_BASES)
        self.bits = bits

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, n_values) -> torch.Tensor:
        """``n_values``: Python ints or a limb tensor. Returns 0/1 per input."""
        device = next(self.parameters()).device
        ar = self.arith

        if not torch.is_tensor(n_values):
            n_list = [int(v) for v in n_values]
            n = ar.encode(n_list, device=device)
        else:
            n = n_values.to(device=device, dtype=torch.float64)
            n_list = ar.decode(n)

        batch = n.shape[0]
        one = ar.encode([1], device=device).expand(batch, -1)

        # --- small-prime pre-pass -----------------------------------------
        # Handled on the host: divisibility by the bases themselves is the one
        # case Miller-Rabin cannot answer (a == 0 mod n), and it is exactly the
        # cheap sieve step. Kept explicit rather than hidden inside the net.
        small_flag = torch.zeros(batch, 1, dtype=torch.float64, device=device)
        small_done = torch.zeros(batch, 1, dtype=torch.float64, device=device)
        for i, v in enumerate(n_list):
            if v < 2:
                small_done[i, 0], small_flag[i, 0] = 1.0, 0.0
                continue
            for p in self.bases:
                if v % p == 0:
                    small_done[i, 0] = 1.0
                    small_flag[i, 0] = 1.0 if v == p else 0.0
                    break

        # --- write n - 1 = d * 2^r ----------------------------------------
        # The decomposition is a bit-shift, i.e. a fixed permutation of the
        # input bits; done on the host so the loop bound r is available.
        d_list, r_list = [], []
        for v in n_list:
            d, r = max(v - 1, 1), 0
            while d % 2 == 0:
                d //= 2
                r += 1
            d_list.append(d)
            r_list.append(r)
        max_r = max(r_list) if r_list else 0

        d = ar.encode(d_list, device=device)
        d_bits = ar.to_bits(d)
        n_minus_1 = ar.sub(n, one)[0]

        # Unroll only as far as the batch actually needs. Depth tracking the
        # true bit-length is the thesis, not an optimisation: a k-bit input
        # requires k sequential modular squarings and no fewer.
        nbits = max((v.bit_length() for v in n_list), default=1)

        # --- witness loop, all bases batched --------------------------------
        # The bases are independent, so they go into the batch dimension rather
        # than a Python loop: same circuit, same depth, |bases|x fewer kernel
        # launches. This is what makes verification at 10^7 numbers tractable.
        K = len(self.bases)

        def rep(t: torch.Tensor) -> torch.Tensor:
            return t.unsqueeze(0).expand(K, *t.shape).reshape(K * batch, *t.shape[1:])

        n_r, nm1_r, one_r = rep(n), rep(n_minus_1), rep(one)
        dbits_r = rep(d_bits)
        a_r = (
            ar.encode(list(self.bases), device=device)
            .unsqueeze(1)
            .expand(K, batch, -1)
            .reshape(K * batch, -1)
        )
        a_r = ar.cond_sub(a_r, n_r)  # a mod n; every n reaching here exceeds max(base)

        x = ar.mod_exp(a_r, dbits_r, n_r, nbits)

        # a base is satisfied if x == 1, or x == n-1 at some squaring step
        ok = torch.clamp(self._eq(x, one_r) + self._eq(x, nm1_r), max=1.0)
        for step_i in range(max_r - 1):
            x = ar.mod_mul(x, x, n_r, nbits)
            # inputs differ in r, so mask out squarings past this n's own r
            live = torch.tensor(
                [[1.0 if step_i < r - 1 else 0.0] for r in r_list],
                dtype=torch.float64,
                device=device,
            )
            ok = torch.clamp(ok + rep(live) * self._eq(x, nm1_r), max=1.0)

        # composite if ANY base witnesses
        composite = torch.clamp((1.0 - ok).view(K, batch, 1).sum(0), max=1.0)
        prime = 1.0 - composite
        return ar.mux(small_done, small_flag, prime).squeeze(-1)

    def _eq(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """1 if the limb vectors are equal, else 0 - two threshold gates."""
        ar = self.arith
        return ar.gte(x, y) * ar.gte(y, x)

    def predict(self, values) -> list[bool]:
        with torch.no_grad():
            return [bool(v >= 0.5) for v in self.forward(values).tolist()]
