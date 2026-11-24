"""Substitute the learned block into the loop and measure end-to-end.

This is where the trainable track meets the deliverable. The trained
:class:`~primenet.models.modmul.ModAddBlock` replaces ``mod_add`` inside
:class:`~primenet.models.loopnet.MillerRabinLoopNet`, so a single learned
function ends up carrying the whole modular exponentiation - and every one of
its invocations has to be right.

What this measures
------------------
* **M**, the number of block invocations per primality decision, counted
  directly rather than estimated.
* **Predicted** end-to-end accuracy ``(1-eps)^M`` from the block's measured
  ``eps``, against **measured** end-to-end accuracy. Agreement between the two
  confirms errors are effectively independent; disagreement is itself
  interesting, since errors can cancel (a wrong intermediate can still land on
  the right final answer).
* Accuracy, precision, recall and MCC of the composed model, so the learned
  network sits in the same table as everything else in the project.

Usage::

    python -m primenet.compose --bits 8 --limb-bits 8 --checkpoint runs/modadd_8.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .baselines import classification_metrics, is_prime
from .models.loopnet import MillerRabinLoopNet
from .models.modmul import LearnedLimbArithmetic, ModAddBlock

__all__ = ["build_learned_net", "build_digit_net", "evaluate_composed"]


def build_learned_net(
    checkpoint: str | Path,
    bits: int = 8,
    limb_bits: int = 8,
    hidden: int = 1024,
    depth: int = 3,
    bases: tuple[int, ...] | None = None,
    device: str = "cpu",
) -> MillerRabinLoopNet:
    """A ``MillerRabinLoopNet`` whose ``mod_add`` is the trained block."""
    net = MillerRabinLoopNet(bits=bits, limb_bits=limb_bits, bases=bases).to(device)
    block = ModAddBlock(
        limbs=net.cfg.limbs, base=net.cfg.base, hidden=hidden, depth=depth
    ).to(device)
    block.load_state_dict(torch.load(checkpoint, map_location=device))
    net.arith = LearnedLimbArithmetic(net.arith, block).to(device)
    return net


@torch.no_grad()
def evaluate_composed(
    net: MillerRabinLoopNet,
    numbers: list[int],
    block_epsilon: float | None = None,
    batch_size: int = 512,
) -> dict:
    """Run the composed network and compare against exact primality."""
    net.arith.call_count = 0
    preds: list[bool] = []
    for i in range(0, len(numbers), batch_size):
        preds.extend(net.predict(numbers[i : i + batch_size]))
    calls = net.arith.call_count

    want = [is_prime(n) for n in numbers]
    import numpy as np

    metrics = classification_metrics(np.asarray(want), np.asarray(preds))
    disagreements = [
        (n, p, w) for n, p, w in zip(numbers, preds, want) if p != w
    ]

    # M is per forward pass; call_count accumulates over batches
    n_batches = (len(numbers) + batch_size - 1) // batch_size
    m_per_decision = calls / max(n_batches, 1)

    out = {
        **metrics,
        "n": len(numbers),
        "disagreements": len(disagreements),
        "block_calls_per_decision": m_per_decision,
        "first_disagreements": disagreements[:10],
    }
    if block_epsilon is not None:
        out["block_epsilon"] = block_epsilon
        out["predicted_end_to_end"] = (1.0 - block_epsilon) ** m_per_decision
        out["measured_end_to_end"] = metrics["accuracy"]
    return out


def _run_digit(args, device: str, limit: int) -> int:
    """Evaluate the per-digit composition.

    Kept separate because the reporting differs: there is no single block
    ``eps`` to project from, since two blocks are involved and both are
    verified exhaustively rather than estimated.
    """
    add_ckpt = args.add_ckpt or f"runs/digit_add_{args.limb_bits}.pt"
    sub_ckpt = args.sub_ckpt or f"runs/digit_sub_{args.limb_bits}.pt"
    net = build_digit_net(
        add_ckpt,
        sub_ckpt,
        bits=args.bits,
        limb_bits=args.limb_bits,
        hidden=args.hidden,
        depth=args.depth,
        bases=tuple(args.bases) if args.bases else None,
        device=device,
    )
    print(f"device={device} bits={args.bits} PER-DIGIT blocks, testing n < {limit}")
    res = evaluate_composed(net, list(range(limit)), None, args.batch_size)
    print("\n--- composed model (learned per-digit add/sub inside the loop) ---")
    for k in ("accuracy", "precision", "recall", "mcc"):
        print(f"  {k:<10} {res[k]:.6f}")
    print(f"  disagreements: {res['disagreements']:,} / {res['n']:,}")
    for n, pr, w in res["first_disagreements"][:5]:
        print(f"    n={n}: learned said {pr}, truth {w}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2, default=str))
        print(f"\nwrote {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bits", type=int, default=8)
    ap.add_argument("--limb-bits", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--checkpoint", default="runs/modadd_8.pt")
    ap.add_argument("--block-metrics", default="track_b_looped_network/results/modadd_8bit.json")
    ap.add_argument("--limit", type=int, default=None,
                    help="test every n below this (default: whole bit range)")
    ap.add_argument("--bases", type=int, nargs="*", default=None)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument(
        "--digit",
        action="store_true",
        help="use the per-digit blocks (bit-length agnostic) rather than the "
        "whole-number mod_add block",
    )
    ap.add_argument("--add-ckpt", default=None)
    ap.add_argument("--sub-ckpt", default=None)
    args = ap.parse_args(argv)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    limit = args.limit or (1 << args.bits)

    if args.digit:
        return _run_digit(args, device, limit)

    eps = None
    bm = Path(args.block_metrics)
    if bm.exists():
        eps = json.loads(bm.read_text())["sampled"]["epsilon"]

    net = build_learned_net(
        args.checkpoint,
        bits=args.bits,
        limb_bits=args.limb_bits,
        hidden=args.hidden,
        depth=args.depth,
        bases=tuple(args.bases) if args.bases else None,
        device=device,
    )
    print(
        f"device={device} bits={args.bits} testing every n < {limit}"
        + (f"  block eps={eps:.3e}" if eps is not None else "")
    )

    numbers = list(range(limit))
    res = evaluate_composed(net, numbers, eps, args.batch_size)

    print(f"\n--- composed model (learned mod_add inside the loop) ---")
    print(f"  block invocations per decision : {res['block_calls_per_decision']:.0f}")
    print(f"  accuracy   {res['accuracy']:.6f}")
    print(f"  precision  {res['precision']:.6f}")
    print(f"  recall     {res['recall']:.6f}")
    print(f"  MCC        {res['mcc']:.6f}")
    print(f"  disagreements with exact primality: {res['disagreements']:,} / {res['n']:,}")
    if eps is not None:
        print(
            f"\n  predicted end-to-end (1-eps)^M : {res['predicted_end_to_end']:.6f}"
            f"\n  measured  end-to-end            : {res['measured_end_to_end']:.6f}"
        )
    for n, p, w in res["first_disagreements"][:5]:
        print(f"    n={n}: learned said {p}, truth {w}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2, default=str))
        print(f"\nwrote {args.out}")
    return 0




# --------------------------------------------------------------------------
# Per-digit variant - the fix for the multi-limb carry chain
# --------------------------------------------------------------------------


def build_digit_net(
    add_ckpt: str | Path,
    sub_ckpt: str | Path,
    bits: int = 16,
    limb_bits: int = 8,
    hidden: int = 512,
    depth: int = 2,
    bases: tuple[int, ...] | None = None,
    device: str = "cpu",
):
    """A ``MillerRabinLoopNet`` whose add and subtract are learned per digit.

    Unlike :func:`build_learned_net`, the blocks here never see a whole number -
    only one digit position and a carry - so **the same trained blocks work at
    any bit-length**. Raising ``bits`` costs loop iterations, not retraining.
    That is the whole point of the redesign.
    """
    from .models.digitblocks import (
        DigitAddBlock,
        DigitSubBlock,
        LearnedDigitArithmetic,
    )
    from .models.loopnet import MillerRabinLoopNet

    net = MillerRabinLoopNet(bits=bits, limb_bits=limb_bits, bases=bases).to(device)
    base = net.cfg.base
    add_block = DigitAddBlock(base, hidden, depth).to(device)
    sub_block = DigitSubBlock(base, hidden, depth).to(device)
    add_block.load_state_dict(torch.load(add_ckpt, map_location=device))
    sub_block.load_state_dict(torch.load(sub_ckpt, map_location=device))
    net.arith = LearnedDigitArithmetic(net.arith, add_block, sub_block).to(device)
    return net


if __name__ == "__main__":
    raise SystemExit(main())
