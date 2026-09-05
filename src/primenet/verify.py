"""Correctness harness for the frozen decider.

The claim being tested is *exactness*, not accuracy: the network must agree
with an independent reference on every input, with zero disagreements. A
"99.9% accurate" primality network is not a primality network.

The reference is :func:`primenet.baselines.is_prime` (deterministic
Miller-Rabin), cross-checked against ``sympy.isprime`` where sympy is present -
two independent implementations, since checking the network against the same
algorithm it implements would only test the compilation, not the algorithm.

Batching note
-------------
Cost is dominated by sequential depth, not batch size, so throughput rises
roughly linearly with batch until memory binds. Inputs are grouped by
bit-length before batching: a batch unrolls to its longest member, so mixing a
20-bit and a 64-bit input makes the 20-bit one cost 64-bit work.

Usage::

    python -m primenet.verify --exhaustive --limit 1000000
    python -m primenet.verify --random --bits 64 --n 100000
    python -m primenet.verify --adversarial
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict

import torch

from .baselines import is_prime
from .data import adversarial_suite
from .models.loopnet import MillerRabinLoopNet

try:
    from sympy import isprime as _sympy_isprime
except ImportError:  # pragma: no cover
    _sympy_isprime = None


def reference(n: int) -> bool:
    """Ground truth, cross-checked across two implementations."""
    ours = is_prime(n)
    if _sympy_isprime is not None and ours != _sympy_isprime(n):
        raise AssertionError(
            f"reference implementations disagree on {n}: "
            f"primenet={ours} sympy={_sympy_isprime(n)}"
        )
    return ours


def check(
    numbers: list[int],
    bits: int | None = None,
    limb_bits: int = 16,
    batch_size: int = 4096,
    device: str | None = None,
    verbose: bool = True,
) -> list[tuple[int, bool, bool]]:
    """Run the network over ``numbers``; return every disagreement.

    Returns a list of ``(n, predicted, expected)``. An empty list is the pass
    condition.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    bits = bits or max((int(n).bit_length() for n in numbers), default=1)
    net = MillerRabinLoopNet(bits=bits, limb_bits=limb_bits).to(device)

    # group by bit-length so a batch never unrolls deeper than it must
    groups: dict[int, list[int]] = defaultdict(list)
    for n in numbers:
        groups[max(int(n).bit_length(), 1)].append(int(n))

    bad: list[tuple[int, bool, bool]] = []
    done, total = 0, len(numbers)
    t0 = time.time()
    with torch.no_grad():
        for k in sorted(groups):
            chunk = groups[k]
            for i in range(0, len(chunk), batch_size):
                part = chunk[i : i + batch_size]
                pred = net.predict(part)
                for n, p in zip(part, pred):
                    e = reference(n)
                    if p != e:
                        bad.append((n, p, e))
                done += len(part)
                if verbose:
                    el = time.time() - t0
                    print(
                        f"\r  {done}/{total} checked, {len(bad)} bad, "
                        f"{done / max(el, 1e-9):.0f}/s ({k}-bit group)",
                        end="",
                        flush=True,
                    )
    if verbose:
        print()
    return bad


def _report(name: str, bad: list, total: int) -> bool:
    status = "PASS" if not bad else "FAIL"
    print(f"[{status}] {name}: {len(bad)} disagreements over {total} inputs")
    for n, p, e in bad[:10]:
        print(f"    n={n}  network={p}  expected={e}")
    if len(bad) > 10:
        print(f"    ... and {len(bad) - 10} more")
    return not bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exhaustive", action="store_true")
    ap.add_argument("--limit", type=int, default=100_000)
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--bits", type=int, default=64)
    ap.add_argument("--n", type=int, default=10_000)
    ap.add_argument("--adversarial", action="store_true")
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--limb-bits", type=int, default=16)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    if not (args.exhaustive or args.random or args.adversarial):
        args.exhaustive = True

    ok = True

    if args.exhaustive:
        nums = list(range(args.limit))
        print(f"exhaustive check over [0, {args.limit})")
        bad = check(
            nums,
            limb_bits=args.limb_bits,
            batch_size=args.batch_size,
            device=args.device,
        )
        ok &= _report(f"exhaustive < {args.limit}", bad, len(nums))

    if args.random:
        import numpy as np

        rng = np.random.default_rng(args.seed)
        lo, hi = 1 << (args.bits - 1), 1 << args.bits
        nums = [int(rng.integers(lo, hi)) for _ in range(args.n)]
        print(f"random check: {args.n} integers of {args.bits} bits")
        bad = check(
            nums,
            bits=args.bits,
            limb_bits=args.limb_bits,
            batch_size=args.batch_size,
            device=args.device,
        )
        ok &= _report(f"random {args.bits}-bit", bad, len(nums))

    if args.adversarial:
        print("adversarial suite")
        for name, ds in adversarial_suite(bits=min(args.bits, 40)).items():
            bad = check(
                ds.numbers,
                limb_bits=args.limb_bits,
                batch_size=args.batch_size,
                device=args.device,
                verbose=False,
            )
            ok &= _report(f"adversarial/{name}", bad, len(ds))

    print("\nALL CHECKS PASSED" if ok else "\nFAILURES PRESENT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
