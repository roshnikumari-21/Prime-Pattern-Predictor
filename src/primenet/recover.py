"""Level 0 - can gradient descent recover the constructed weights?

The cleanest version of the question this phase asks. Take the *exact*
architecture of :class:`~primenet.models.loopnet.LimbArithmetic` - the same
loops, the same threshold gates - but throw away the 30 constructed weights and
initialise them randomly. Then train, with the threshold gates in their
differentiable straight-through mode, and see whether SGD finds the solution
that was previously written by hand.

Why this is worth doing before anything else
--------------------------------------------
It separates two very different failure modes:

* If SGD **recovers** the weights, the constructed optimum is reachable, and any
  later failure is about the *architecture* being hard to search, not about the
  solution being invisible to gradients.
* If SGD **cannot** recover them even here - with the correct architecture
  handed over, only 30 numbers to find, and unlimited free data - then the
  obstacle is the discrete threshold gates, and no amount of scaling up the
  learned modular-multiply block will fix it.

Either way the answer bounds what to expect from Levels 1-3, at a fraction of
the cost.

Usage::

    python -m primenet.recover --bits 16 --limb-bits 8 --steps 4000
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .models.loopnet import LimbArithmetic, LimbConfig

__all__ = ["randomise_weights", "weight_error", "train_recovery"]


#: Parameters actually exercised by ``add``. ``value_readout`` is a decoding
#: utility that the arithmetic never calls, so it receives no gradient;
#: randomising it would report a huge "unrecovered" error that means nothing.
TRAINED_PARAMS = ("shift_up.weight",)


def randomise_weights(ar: LimbArithmetic, scale: float = 0.5) -> None:
    """Randomise and unfreeze only the weights the computation actually uses."""
    for name, p in ar.named_parameters():
        if name in TRAINED_PARAMS:
            p.data = torch.randn_like(p) * scale
            p.requires_grad_(True)
        else:
            p.requires_grad_(False)


def weight_error(ar: LimbArithmetic, reference: LimbArithmetic) -> dict:
    """Distance from the constructed solution, over the trained weights only."""
    ref = dict(reference.named_parameters())
    return {
        name: float((p.data - ref[name].data).abs().max())
        for name, p in ar.named_parameters()
        if name in TRAINED_PARAMS
    }


def train_recovery(
    cfg: LimbConfig,
    steps: int = 4000,
    batch_size: int = 256,
    lr: float = 3e-3,
    temperature: float | None = None,
    seed: int = 0,
    device: str = "cpu",
    log_every: int = 250,
) -> dict:
    """Train randomly-initialised limb arithmetic to reproduce ``a + b``.

    Addition is the target rather than modular multiplication because it
    exercises exactly the weights in question - the limb-shift matrix drives
    carry propagation - while keeping the objective simple enough that failure
    is unambiguous. If the shift matrix cannot be recovered from addition, it
    will not be recovered from anything harder.
    """
    torch.manual_seed(seed)
    reference = LimbArithmetic(cfg).to(device)
    model = LimbArithmetic(cfg, hard=False).to(device)

    # The threshold gate sees `x - base`, which ranges over +/- base. A
    # temperature of O(1) saturates the sigmoid everywhere except a sliver
    # around the boundary, so almost every example contributes zero gradient.
    # Default the temperature to a fraction of the base so gradients survive.
    if temperature is None:
        temperature = cfg.base / 8.0
    model.step.temperature = temperature
    randomise_weights(model)

    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    base = cfg.base
    history: list[dict] = []
    t0 = time.time()

    for step in range(1, steps + 1):
        # random limb vectors that are already normalised, so a + b is the target
        a = torch.randint(0, base, (batch_size, cfg.limbs), device=device).double()
        b = torch.randint(0, base, (batch_size, cfg.limbs), device=device).double()
        a[:, -1] = 0.0  # guard limbs stay clear
        b[:, -1] = 0.0
        with torch.no_grad():
            target = reference.add(a, b)

        pred = model.add(a, b)
        loss = torch.nn.functional.mse_loss(pred, target)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0
        )
        opt.step()

        if step % log_every == 0 or step == steps:
            with torch.no_grad():
                exact = float((pred.round() == target.round()).all(dim=-1).double().mean())
            rec = {
                "step": step,
                "loss": loss.item(),
                "exact_match": exact,
                "weight_error": weight_error(model, reference),
                "seconds": round(time.time() - t0, 1),
            }
            history.append(rec)
            werr = max(rec["weight_error"].values())
            print(
                f"  step {step:>6}  loss {loss.item():>12.4f}  "
                f"exact {exact:.4f}  max|w-w*| {werr:.4f}"
            )

    # final verdict with hard gates - the setting the deliverable actually uses
    hard = LimbArithmetic(cfg, hard=True).to(device)
    for (name, p), (_, q) in zip(hard.named_parameters(), model.named_parameters()):
        p.data = q.data.clone()
    a = torch.randint(0, base, (4096, cfg.limbs), device=device).double()
    b = torch.randint(0, base, (4096, cfg.limbs), device=device).double()
    a[:, -1] = 0.0
    b[:, -1] = 0.0
    with torch.no_grad():
        exact_hard = float(
            (hard.add(a, b).round() == reference.add(a, b).round())
            .all(dim=-1)
            .double()
            .mean()
        )

    return {
        "config": {"bits": cfg.bits, "limb_bits": cfg.limb_bits, "limbs": cfg.limbs},
        "history": history,
        "final_exact_soft": history[-1]["exact_match"] if history else 0.0,
        "final_exact_hard_gates": exact_hard,
        "final_weight_error": weight_error(model, reference),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bits", type=int, default=16)
    ap.add_argument("--limb-bits", type=int, default=8)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="gate softness; defaults to base/8. Too small saturates the "
        "sigmoid and kills gradients, too large blurs the threshold.",
    )
    ap.add_argument(
        "--sweep-temperature",
        action="store_true",
        help="try a range of temperatures - a single value proves nothing, "
        "since the wrong one produces a false negative",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    cfg = LimbConfig(bits=args.bits, limb_bits=args.limb_bits)
    n_trained = sum(
        p.numel()
        for n, p in LimbArithmetic(cfg).named_parameters()
        if n in TRAINED_PARAMS
    )
    print(
        f"recovering {n_trained} constructed weights from random init "
        f"(bits={args.bits}, limb_bits={args.limb_bits}, limbs={cfg.limbs}, "
        f"base={cfg.base})"
    )

    temps = (
        [cfg.base / d for d in (1, 2, 4, 8, 16, 64, 256)]
        if args.sweep_temperature
        else [args.temperature]
    )
    runs = []
    for t in temps:
        label = f"{t:.3f}" if t is not None else f"default({cfg.base / 8:.1f})"
        print(f"\n=== temperature {label} ===")
        res = train_recovery(
            cfg,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            temperature=t,
            seed=args.seed,
            device=args.device,
        )
        res["temperature"] = t if t is not None else cfg.base / 8
        runs.append(res)
        print(
            f"  -> exact soft {res['final_exact_soft']:.4f}  "
            f"exact HARD {res['final_exact_hard_gates']:.4f}  "
            f"max|w-w*| {max(res['final_weight_error'].values()):.4f}"
        )

    best = max(runs, key=lambda r: r["final_exact_hard_gates"])
    print(
        f"\nBEST over {len(runs)} run(s): temperature {best['temperature']:.3f}"
        f"\n  exact match, soft gates: {best['final_exact_soft']:.4f}"
        f"\n  exact match, HARD gates: {best['final_exact_hard_gates']:.4f}"
        "   <- the setting the deliverable uses"
    )
    print("  final |w - w*|:")
    for k, v in best["final_weight_error"].items():
        print(f"    {k:<24}{v:.6f}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps({"runs": runs, "best": best}, indent=2, default=float)
        )
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
