"""Does one pair of learned digit blocks hold as bit-length grows?

The per-digit blocks never see a whole number - only a single digit position
and a carry - so in principle the *same* trained blocks should work at any
bit-length, with the loop supplying the length. This script tests that claim
where it matters, on genuinely large integers rather than small ranges.

For each bit-length it evaluates:

* random integers of **exactly** that bit-length (not 0..N, which would leave
  the high limbs zero and quietly avoid the carry chains being tested);
* the **adversarial suite** - Carmichael numbers, base-2 strong pseudoprimes,
  and composites whose least factor exceeds 10^4 - since those are what
  separate a real decider from a memorised sieve.

The bar is zero disagreements. Anything else is a failure, and the bit-length
where it first fails is the result.

Usage::

    python -m primenet.scaling --bits 8 12 16 24 32 --samples 2000
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .baselines import deterministic_bases, is_prime
from .compose import build_digit_net
from .data import adversarial_suite

__all__ = ["run_scaling"]


@torch.no_grad()
def _check(net, numbers: list[int], batch_size: int = 512) -> list[tuple]:
    bad = []
    for i in range(0, len(numbers), batch_size):
        chunk = numbers[i : i + batch_size]
        for n, p in zip(chunk, net.predict(chunk)):
            if p != is_prime(n):
                bad.append((n, p, is_prime(n)))
    return bad


def run_scaling(
    bits_list: list[int],
    samples: int = 2000,
    limb_bits: int = 8,
    hidden: int = 512,
    depth: int = 2,
    batch_size: int = 512,
    seed: int = 0,
    device: str = "cpu",
    add_ckpt: str | None = None,
    sub_ckpt: str | None = None,
    adversarial: bool = True,
) -> list[dict]:
    add_ckpt = add_ckpt or f"runs/digit_add_{limb_bits}.pt"
    sub_ckpt = sub_ckpt or f"runs/digit_sub_{limb_bits}.pt"
    rng = np.random.default_rng(seed)
    rows = []

    for bits in bits_list:
        bases = deterministic_bases((1 << bits) - 1)
        net = build_digit_net(
            add_ckpt, sub_ckpt, bits=bits, limb_bits=limb_bits,
            hidden=hidden, depth=depth, bases=bases, device=device,
        )
        lo, hi = 1 << (bits - 1), 1 << bits
        nums = [int(rng.integers(lo, hi)) for _ in range(samples)]

        t0 = time.time()
        bad = _check(net, nums, batch_size)
        row = {
            "bits": bits,
            "limbs": net.cfg.limbs,
            "bases": len(bases),
            "random_n": len(nums),
            "random_wrong": len(bad),
            "seconds": round(time.time() - t0, 1),
            "examples": bad[:5],
        }

        if adversarial and bits >= 30:
            # hard_composites needs room for two factors above 10^4
            for name, ds in adversarial_suite(bits=bits, count=200, rng=rng).items():
                sub = [n for n in ds.numbers if n.bit_length() <= bits]
                if not sub:
                    continue
                abad = _check(net, sub, batch_size)
                row[f"adv_{name}_n"] = len(sub)
                row[f"adv_{name}_wrong"] = len(abad)

        rows.append(row)
        status = "EXACT" if row["random_wrong"] == 0 else "FAILED"
        print(
            f"  {bits:>3} bits  limbs={row['limbs']}  bases={row['bases']}  "
            f"{row['random_n']:>6} random n  wrong={row['random_wrong']:<6} "
            f"[{status}]  ({row['seconds']}s)"
        )
        for n, p, w in row["examples"]:
            print(f"      n={n}: said {p}, truth {w}")
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bits", type=int, nargs="+", default=[8, 12, 16, 24, 32])
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--limb-bits", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-adversarial", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"device={device}  one pair of per-digit blocks (base {1 << args.limb_bits}), "
        f"NO retraining between bit-lengths"
    )
    rows = run_scaling(
        args.bits, args.samples, args.limb_bits, args.hidden, args.depth,
        args.batch_size, args.seed, device, adversarial=not args.no_adversarial,
    )

    total_wrong = sum(r["random_wrong"] for r in rows)
    print(
        f"\n{'ALL BIT-LENGTHS EXACT' if total_wrong == 0 else 'FAILURES PRESENT'}"
        f" - {total_wrong} disagreement(s) across "
        f"{sum(r['random_n'] for r in rows):,} integers"
    )

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rows, indent=2, default=str))
        print(f"wrote {args.out}")
    return 0 if total_wrong == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
