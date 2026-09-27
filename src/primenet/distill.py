"""Train the modular-multiply block, then compose it into the loop.

This is Level 1 of the trainable ladder: the arithmetic is learned from
examples, the algorithm's skeleton is kept. Running this end to end answers
"did you actually train it?" for the arithmetic, and produces the
error-compounding measurement that governs whether a learned block can ever
yield an exact decider.

The central number
------------------
A primality decision chains the block ``M`` times. If the block is exact with
probability ``1-eps``, the decision survives with roughly ``(1-eps)^M``. So the
question is never "is the block accurate?" but "**is eps below 1/M?**"

    bits   bases   M      eps needed for 99% end-to-end
      16     2     ~64            1.6e-4
      32     4     ~256           3.9e-5
      64    12     ~1536          6.5e-6

``--report-compounding`` prints measured eps against these requirements. If
training does not reach the bar, that gap is the finding, not a failure: it
quantifies the distance between learned and compiled arithmetic.

Usage::

    python -m primenet.distill --bits 16 --steps 20000
    python -m primenet.distill --bits 16 --steps 20000 --fixed-modulus   # control
    python -m primenet.distill --bits 16 --eval-only --checkpoint runs/modmul.pt
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn

from .baselines import deterministic_bases
from .models.modmul import ModMulTransformer

# --------------------------------------------------------------------------


def sample_batch(
    n: int,
    bits: int,
    device: str,
    generator: torch.Generator | None = None,
    fixed_modulus: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random ``(a, b, m, (a*b) mod m)`` with ``a, b < m``.

    ``m`` is drawn odd and in the top half of the bit range, matching the
    distribution the block actually sees inside a primality test - the modulus
    there is always the odd number under test. Training on uniform ``m`` would
    be training on the wrong distribution.
    """
    lo, hi = 1 << (bits - 1), 1 << bits
    if fixed_modulus is not None:
        m = torch.full((n,), fixed_modulus, dtype=torch.int64, device=device)
    else:
        m = torch.randint(lo, hi, (n,), device=device, generator=generator)
        m = m | 1  # odd, as in Miller-Rabin
    a = (torch.rand(n, device=device, generator=generator) * m.double()).to(torch.int64)
    b = (torch.rand(n, device=device, generator=generator) * m.double()).to(torch.int64)
    prod = (a * b) % m
    return a, b, m, prod


@torch.no_grad()
def evaluate(
    model: ModMulTransformer,
    bits: int,
    device: str,
    n: int = 20_000,
    batch: int = 4096,
    fixed_modulus: int | None = None,
) -> dict:
    """Exact-match rate and per-digit accuracy.

    Both are reported so the gap between them is visible: per-digit accuracy
    always looks far better and is the metric that would mislead here.
    """
    model.eval()
    exact = digits_ok = digits_total = seen = 0
    for i in range(0, n, batch):
        k = min(batch, n - i)
        a, b, m, want = sample_batch(k, bits, device, fixed_modulus=fixed_modulus)
        got = model.predict_values(a, b, m)
        exact += int((got == want).sum())
        wd = model.codec.encode_tensor(want)
        gd = model.codec.encode_tensor(got.clamp_(0, model.codec.max_value - 1))
        digits_ok += int((wd == gd).sum())
        digits_total += wd.numel()
        seen += k
    em = exact / seen
    return {
        "exact_match": em,
        "epsilon": 1.0 - em,
        "digit_accuracy": digits_ok / digits_total,
        "n": seen,
    }


def compounding_report(eps: float, bits_list=(16, 32, 64)) -> list[dict]:
    """Predicted end-to-end survival for a block with error rate ``eps``."""
    rows = []
    for bits in bits_list:
        bases = len(deterministic_bases((1 << bits) - 1))
        m_calls = 2 * bits * bases
        survival = (1.0 - eps) ** m_calls if eps < 1 else 0.0
        needed = 1.0 - 0.99 ** (1.0 / m_calls)
        rows.append(
            {
                "bits": bits,
                "bases": bases,
                "block_calls": m_calls,
                "predicted_end_to_end": survival,
                "epsilon_needed_for_99pct": needed,
                "epsilon_measured": eps,
                "shortfall_factor": (eps / needed) if needed > 0 else float("inf"),
            }
        )
    return rows


def print_compounding(rows: list[dict]) -> None:
    print("\n--- error compounding ---")
    print(
        f"{'bits':>5}{'bases':>7}{'calls M':>9}{'eps needed':>13}"
        f"{'eps measured':>15}{'shortfall':>12}{'end-to-end':>13}"
    )
    for r in rows:
        print(
            f"{r['bits']:>5}{r['bases']:>7}{r['block_calls']:>9}"
            f"{r['epsilon_needed_for_99pct']:>13.2e}{r['epsilon_measured']:>15.2e}"
            f"{r['shortfall_factor']:>11.1f}x{r['predicted_end_to_end']:>13.2e}"
        )


# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bits", type=int, default=16)
    ap.add_argument("--base", type=int, default=16, help="digit base for tokens")
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--nhead", type=int, default=8)
    ap.add_argument("--ff", type=int, default=1024)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-size", type=int, default=20_000)
    ap.add_argument(
        "--fixed-modulus",
        action="store_true",
        help="control run with a single fixed modulus, to separate 'setup is "
        "broken' from 'variable modulus is hard'",
    )
    ap.add_argument("--checkpoint", default="runs/modmul.pt")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    ndigits = math.ceil(args.bits / math.log2(args.base))
    fixed_m = None
    if args.fixed_modulus:
        fixed_m = ((1 << (args.bits - 1)) + (1 << (args.bits - 2))) | 1

    model = ModMulTransformer(
        base=args.base,
        ndigits=ndigits,
        d_model=args.d_model,
        nhead=args.nhead,
        layers=args.layers,
        ff=args.ff,
    ).to(device)

    print(
        f"device={device} bits={args.bits} base={args.base} ndigits={ndigits} "
        f"params={model.num_parameters:,}"
        + (f" FIXED modulus={fixed_m}" if fixed_m else " variable modulus")
    )

    ckpt = Path(args.checkpoint)
    if args.eval_only:
        model.load_state_dict(torch.load(ckpt, map_location=device))
        m = evaluate(model, args.bits, device, args.eval_size, fixed_modulus=fixed_m)
        print(m)
        print_compounding(compounding_report(m["epsilon"]))
        return 0

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    def lr_at(step: int) -> float:
        if step < args.warmup:
            return step / max(args.warmup, 1)
        p = (step - args.warmup) / max(args.steps - args.warmup, 1)
        return 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    lossf = nn.CrossEntropyLoss()
    codec = model.codec

    history: list[dict] = []
    best = -1.0
    t0 = time.time()
    for step in range(1, args.steps + 1):
        model.train()
        a, b, m, want = sample_batch(
            args.batch_size, args.bits, device, fixed_modulus=fixed_m
        )
        logits = model(
            codec.encode_tensor(a), codec.encode_tensor(b), codec.encode_tensor(m)
        )
        loss = lossf(
            logits.reshape(-1, args.base), codec.encode_tensor(want).reshape(-1)
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate(model, args.bits, device, args.eval_size, fixed_modulus=fixed_m)
            ev.update(step=step, loss=loss.item(), seconds=round(time.time() - t0, 1))
            history.append(ev)
            print(
                f"  step {step:>7}  loss {loss.item():.4f}  "
                f"exact-match {ev['exact_match']:.4f}  "
                f"digit-acc {ev['digit_accuracy']:.4f}  "
                f"({ev['seconds']}s)"
            )
            if ev["exact_match"] > best:
                best = ev["exact_match"]
                ckpt.parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), ckpt)

    final = evaluate(model, args.bits, device, max(args.eval_size, 100_000),
                     fixed_modulus=fixed_m)
    print(f"\nfinal exact-match {final['exact_match']:.6f} "
          f"(digit-acc {final['digit_accuracy']:.6f}) over {final['n']:,} samples")
    rows = compounding_report(final["epsilon"])
    print_compounding(rows)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps(
                {
                    "args": vars(args),
                    "parameters": model.num_parameters,
                    "history": history,
                    "final": final,
                    "compounding": rows,
                },
                indent=2,
                default=float,
            )
        )
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
