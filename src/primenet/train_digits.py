"""Train the per-digit blocks and verify them over their entire domain.

The point of shrinking the learned unit to a single digit position is that its
input domain becomes finite and small - ``base * base * 2`` = 131,072 cases at
base 256. That changes what can be claimed:

* training can cover **the whole domain**, so there is no train/test
  distribution gap to argue about;
* verification can **enumerate every input**, so "exact" stops being a
  statistical estimate over samples and becomes a counted fact.

If both blocks are perfect on all 131,072 inputs, then the ripple loops built
on them in :class:`~primenet.models.digitblocks.LearnedDigitArithmetic` are
exact addition and subtraction at *any* limb count - which is what should carry
the trained network past the 8-bit ceiling.

Usage::

    python -m primenet.train_digits --limb-bits 8 --steps 20000
    python -m primenet.train_digits --limb-bits 8 --eval-only
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn

from .models.digitblocks import DigitAddBlock, DigitSubBlock

__all__ = ["train_block", "verify_exhaustive"]


def _full_domain(base: int, device: str):
    """Every ``(a, b, carry)`` triple. This is the entire input space."""
    a = torch.arange(base, device=device).repeat_interleave(base * 2)
    b = torch.arange(base, device=device).repeat_interleave(2).repeat(base)
    c = torch.arange(2, device=device).repeat(base * base)
    return a, b, c


@torch.no_grad()
def verify_exhaustive(block, base: int, device: str, batch: int = 65536) -> dict:
    """Check the block on **every** input in its domain."""
    block.eval()
    a, b, c = _full_domain(base, device)
    want_d, want_c = block.reference(a, b, c, base)
    wrong_d = wrong_c = wrong_any = 0
    failures = []
    for i in range(0, a.numel(), batch):
        sl = slice(i, i + batch)
        gd, gc = block.predict(a[sl], b[sl], c[sl])
        bd = gd != want_d[sl].to(gd.dtype)
        bc = gc != want_c[sl].to(gc.dtype)
        wrong_d += int(bd.sum())
        wrong_c += int(bc.sum())
        bad = bd | bc
        wrong_any += int(bad.sum())
        if bad.any() and len(failures) < 8:
            for j in torch.nonzero(bad).flatten()[:8].tolist():
                failures.append(
                    {
                        "a": int(a[sl][j]),
                        "b": int(b[sl][j]),
                        "carry_in": int(c[sl][j]),
                        "got": (int(gd[j]), int(gc[j])),
                        "want": (int(want_d[sl][j]), int(want_c[sl][j])),
                    }
                )
    total = a.numel()
    return {
        "domain_size": total,
        "wrong_digit": wrong_d,
        "wrong_carry": wrong_c,
        "wrong_any": wrong_any,
        "exact_match": (total - wrong_any) / total,
        "failures": failures,
    }


def train_block(
    block,
    base: int,
    device: str,
    steps: int = 20_000,
    batch_size: int = 4096,
    lr: float = 1e-3,
    eval_every: int = 2000,
    label: str = "block",
) -> list[dict]:
    """Train on uniform draws from the full domain."""
    opt = torch.optim.AdamW(block.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    lossf = nn.CrossEntropyLoss()
    history = []
    t0 = time.time()

    for step in range(1, steps + 1):
        block.train()
        a = torch.randint(0, base, (batch_size,), device=device)
        b = torch.randint(0, base, (batch_size,), device=device)
        c = torch.randint(0, 2, (batch_size,), device=device)
        want_d, want_c = block.reference(a, b, c, base)
        dl, cl = block(a, b, c)
        loss = lossf(dl, want_d.long()) + lossf(cl, want_c.long())
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

        if step % eval_every == 0 or step == steps:
            ev = verify_exhaustive(block, base, device)
            ev.update(step=step, loss=loss.item(), seconds=round(time.time() - t0, 1))
            history.append({k: v for k, v in ev.items() if k != "failures"})
            print(
                f"  [{label}] step {step:>7}  loss {loss.item():.6f}  "
                f"exhaustive wrong {ev['wrong_any']:>7,} / {ev['domain_size']:,}"
                f"  ({ev['seconds']}s)"
            )
            if ev["wrong_any"] == 0:
                print(f"  [{label}] EXACT on the entire domain at step {step}")
                break
    return history


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limb-bits", type=int, default=8)
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--checkpoint-dir", default="runs")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    base = 1 << args.limb_bits
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    blocks = {
        "add": (DigitAddBlock(base, args.hidden, args.depth).to(device),
                ckpt_dir / f"digit_add_{args.limb_bits}.pt"),
        "sub": (DigitSubBlock(base, args.hidden, args.depth).to(device),
                ckpt_dir / f"digit_sub_{args.limb_bits}.pt"),
    }
    print(
        f"device={device} limb_bits={args.limb_bits} base={base} "
        f"domain={base * base * 2:,} cases per block  "
        f"params={next(iter(blocks.values()))[0].num_parameters:,} each"
    )

    results = {}
    for name, (block, path) in blocks.items():
        if args.eval_only:
            block.load_state_dict(torch.load(path, map_location=device))
        else:
            print(f"\n--- training {name} block ---")
            train_block(
                block, base, device, args.steps, args.batch_size, args.lr,
                args.eval_every, label=name,
            )
            torch.save(block.state_dict(), path)
        ev = verify_exhaustive(block, base, device)
        results[name] = ev
        status = "EXACT" if ev["wrong_any"] == 0 else "NOT exact"
        print(
            f"\n{name} block: {status} - {ev['wrong_any']:,} wrong of "
            f"{ev['domain_size']:,} (digit {ev['wrong_digit']:,}, "
            f"carry {ev['wrong_carry']:,})"
        )
        for f in ev["failures"][:5]:
            print(f"    a={f['a']} b={f['b']} c={f['carry_in']} "
                  f"got={f['got']} want={f['want']}")

    both_exact = all(r["wrong_any"] == 0 for r in results.values())
    print(
        "\nBOTH BLOCKS EXACT ON THEIR ENTIRE DOMAIN"
        if both_exact
        else "\nat least one block is not exact - composition will not be exact"
    )

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps({"args": vars(args), "results": results,
                        "both_exact": both_exact}, indent=2, default=float)
        )
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
