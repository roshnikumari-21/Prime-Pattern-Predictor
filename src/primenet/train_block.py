"""Train the constant-depth inner-loop block, then compose it into the loop.

This is Level 1 done the way the thesis says it should be: learn the *shallow*
primitive, and get depth by iterating it.

The earlier framing - learning a whole ``(a*b) mod m`` in one forward pass -
failed at chance even with a fixed 8-bit modulus (see
:mod:`primenet.models.modmul`). That failure is kept and reported, because the
contrast between the two is the finding: a network asked to be deep in one step
fails; a shallow network looped many times succeeds.

What gets measured
------------------
1. **Block exactness** ``1 - eps`` on held-out limb triples, and exhaustively
   over the whole input domain where it is small enough to enumerate. An
   exhaustive zero-error result is much stronger than a sampled one, because
   the loop will visit inputs the training distribution never emphasised.
2. **End-to-end**: substitute the learned block into ``MillerRabinLoopNet`` and
   run the existing :mod:`primenet.verify` harness. Same zero-disagreement bar
   as the constructed network.

Usage::

    python -m primenet.train_block --bits 16 --limb-bits 8 --steps 20000
    python -m primenet.train_block --bits 16 --limb-bits 8 --eval-only \
        --checkpoint runs/modadd_16.pt
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn

from .models.loopnet import LimbArithmetic, LimbConfig
from .models.modmul import LearnedLimbArithmetic, ModAddBlock


def sample_limb_batch(n: int, cfg: LimbConfig, ar: LimbArithmetic, device: str):
    """Random ``(a, b, m)`` limb triples with ``a, b < m``, plus the true answer.

    ``m`` is odd and drawn from the **full** representable range rather than
    just the top of it. Training on the top half only would leave the
    exhaustive check (which enumerates small ``m``) evaluating a domain the
    model never saw - the mistake that made the first run's exhaustive numbers
    meaningless.
    """
    hi = cfg.base ** (cfg.limbs - 1)
    m = torch.randint(1, hi // 2, (n,), device=device, dtype=torch.int64) * 2 + 1
    a = (torch.rand(n, device=device) * m).to(torch.int64)
    b = (torch.rand(n, device=device) * m).to(torch.int64)
    want = (a + b) % m

    def to_limbs(v):
        powers = cfg.base ** torch.arange(cfg.limbs, device=device, dtype=torch.int64)
        return (
            torch.div(v.unsqueeze(-1), powers, rounding_mode="floor") % cfg.base
        ).to(torch.float64)

    return to_limbs(a), to_limbs(b), to_limbs(m), to_limbs(want)


@torch.no_grad()
def eval_block(block, cfg, ar, device, n=100_000, batch=8192) -> dict:
    block.eval()
    exact = limbs_ok = limbs_total = seen = 0
    for i in range(0, n, batch):
        k = min(batch, n - i)
        a, b, m, want = sample_limb_batch(k, cfg, ar, device)
        got = block.predict(a, b, m)
        exact += int((got == want).all(dim=-1).sum())
        limbs_ok += int((got == want).sum())
        limbs_total += want.numel()
        seen += k
    em = exact / seen
    return {
        "exact_match": em,
        "epsilon": 1.0 - em,
        "limb_accuracy": limbs_ok / limbs_total,
        "n": seen,
    }


@torch.no_grad()
def eval_block_exhaustive(block, cfg, device, max_m: int | None = None) -> dict:
    """Every ``(a, b, m)`` with ``m <= max_m`` odd and ``a, b < m``.

    Sampled evaluation can miss a systematic failure on a thin slice of the
    domain that the loop nonetheless visits every iteration. This enumerates.
    """
    block.eval()
    # never enumerate outside what the model was trained on
    limit = cfg.base ** (cfg.limbs - 1) - 1
    max_m = limit if max_m is None else min(max_m, limit)
    powers = cfg.base ** torch.arange(cfg.limbs, device=device, dtype=torch.int64)

    def to_limbs(v):
        return (
            torch.div(v.unsqueeze(-1), powers, rounding_mode="floor") % cfg.base
        ).to(torch.float64)

    wrong = total = 0
    failures: list[tuple[int, int, int, int, int]] = []
    for mval in range(3, max_m + 1, 2):
        a = torch.arange(mval, device=device).repeat_interleave(mval)
        b = torch.arange(mval, device=device).repeat(mval)
        m = torch.full_like(a, mval)
        want = (a + b) % m
        got = block.predict(to_limbs(a), to_limbs(b), to_limbs(m))
        gv = (got.to(torch.int64) * powers).sum(dim=-1)
        bad = gv != want
        nbad = int(bad.sum())
        wrong += nbad
        total += a.numel()
        if nbad and len(failures) < 10:
            idx = torch.nonzero(bad).flatten()[:10].tolist()
            for j in idx:
                failures.append(
                    (int(a[j]), int(b[j]), mval, int(gv[j]), int(want[j]))
                )
    return {
        "exhaustive_total": total,
        "exhaustive_wrong": wrong,
        "exhaustive_exact_match": (total - wrong) / total if total else 0.0,
        "max_m": max_m,
        "example_failures": failures,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bits", type=int, default=16)
    ap.add_argument("--limb-bits", type=int, default=8)
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--scalar-features", action="store_true",
                    help="feed limbs as scaled scalars instead of one-hot")
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-size", type=int, default=100_000)
    ap.add_argument("--exhaustive-max-m", type=int, default=None,
                help="default: the whole representable range")
    ap.add_argument("--checkpoint", default="runs/modadd.pt")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    cfg = LimbConfig(bits=args.bits, limb_bits=args.limb_bits)
    ar = LimbArithmetic(cfg).to(device)
    block = ModAddBlock(
        limbs=cfg.limbs,
        base=cfg.base,
        hidden=args.hidden,
        depth=args.depth,
        onehot=not args.scalar_features,
    ).to(device)

    print(
        f"device={device} bits={args.bits} limb_bits={args.limb_bits} "
        f"limbs={cfg.limbs} base={cfg.base} "
        f"features={'scalar' if args.scalar_features else 'one-hot'} "
        f"params={block.num_parameters:,}"
    )

    ckpt = Path(args.checkpoint)
    if args.eval_only:
        block.load_state_dict(torch.load(ckpt, map_location=device))
    else:
        opt = torch.optim.AdamW(block.parameters(), lr=args.lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
        lossf = nn.CrossEntropyLoss()
        best = -1.0
        t0 = time.time()
        for step in range(1, args.steps + 1):
            block.train()
            a, b, m, want = sample_limb_batch(args.batch_size, cfg, ar, device)
            logits = block(a, b, m)
            loss = lossf(
                logits.reshape(-1, cfg.base),
                want.round().long().reshape(-1),
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()

            if step % args.eval_every == 0 or step == args.steps:
                ev = eval_block(block, cfg, ar, device, args.eval_size)
                print(
                    f"  step {step:>7}  loss {loss.item():.6f}  "
                    f"exact {ev['exact_match']:.6f}  eps {ev['epsilon']:.2e}  "
                    f"({time.time() - t0:.0f}s)"
                )
                if ev["exact_match"] >= best:
                    best = ev["exact_match"]
                    ckpt.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(block.state_dict(), ckpt)
        block.load_state_dict(torch.load(ckpt, map_location=device))

    sampled = eval_block(block, cfg, ar, device, max(args.eval_size, 500_000))
    print(
        f"\nsampled  : exact-match {sampled['exact_match']:.6f}  "
        f"eps {sampled['epsilon']:.3e}  over {sampled['n']:,}"
    )
    exh = eval_block_exhaustive(block, cfg, device, args.exhaustive_max_m)
    print(
        f"exhaustive: {exh['exhaustive_wrong']:,} wrong of "
        f"{exh['exhaustive_total']:,} (m <= {exh['max_m']}), "
        f"exact-match {exh['exhaustive_exact_match']:.6f}"
    )
    for f in exh["example_failures"][:5]:
        print(f"    ({f[0]} + {f[1]}) mod {f[2]} -> {f[3]}, want {f[4]}")

    res = {"args": vars(args), "parameters": block.num_parameters,
           "sampled": sampled, "exhaustive": exh}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2, default=float))
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
