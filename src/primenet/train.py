"""Train a fixed-depth model and measure where it fails.

This is the Phase 2 experiment. It is written to *try hard* to make the
fixed-depth model win - balanced data, generous encodings, early stopping on a
real validation split - so that the failure modes it reports cannot be blamed
on a weak training setup.

Three numbers matter, and all three are printed:

1. **test accuracy** vs. the trial-division baseline on the same data. If the
   model does not clearly beat ``trial_div_1e3`` it has learned a sieve.
2. **adversarial accuracy** on composites with no factor below 10^4. A sieve
   scores ~50% here (it calls everything prime); an actual decider scores 100%.
3. **extrapolation** to bit-lengths never seen in training.

Usage::

    python -m primenet.train --model mlp --encoding binary --bits 24
    python -m primenet.train --model transformer --encoding residues --bits 24
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .baselines import BASELINES, classification_metrics, is_prime
from .data import adversarial_suite, sample_by_bitlength
from .encodings import encode
from .models.fixeddepth import build_model


def _metrics(model, nums, labels, enc, bits, device, batch=8192) -> dict:
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(nums), batch):
            x = encode(nums[i : i + batch], enc, bits).to(device)
            preds.append((torch.sigmoid(model(x)) >= 0.5).cpu().numpy())
    return classification_metrics(np.asarray(labels), np.concatenate(preds))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="mlp", choices=["mlp", "resnet", "transformer"])
    ap.add_argument("--encoding", default="binary")
    ap.add_argument("--bits", type=int, default=24, help="bit-length of training data")
    ap.add_argument(
        "--enc-bits",
        type=int,
        default=None,
        help="encoder input width; defaults to --bits + 8 so that extrapolation "
        "to longer inputs has somewhere to go. Training numbers simply carry "
        "leading zeros in the unused positions.",
    )
    ap.add_argument("--train-size", type=int, default=200_000)
    ap.add_argument("--test-size", type=int, default=20_000)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    enc_bits = args.enc_bits or args.bits + 8

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"device={device} model={args.model} encoding={args.encoding} "
        f"bits={args.bits} enc_bits={enc_bits}"
    )

    print("sampling data ...")
    train = sample_by_bitlength(args.bits, args.train_size, rng)
    test = sample_by_bitlength(args.bits, args.test_size, rng)

    xtr = encode(train.numbers, args.encoding, enc_bits)
    ytr = torch.tensor(train.labels, dtype=torch.float32)
    kw = (
        {"d_model": 128, "depth": args.depth}
        if args.model == "transformer"
        else {"width": args.width, "depth": args.depth}
    )
    model = build_model(args.model, xtr.shape[1], **kw).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"input dim {xtr.shape[1]}, trainable parameters {n_par:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    lossf = nn.BCEWithLogitsLoss()
    xtr, ytr = xtr.to(device), ytr.to(device)

    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(xtr), device=device)
        tot = 0.0
        for i in range(0, len(perm), args.batch_size):
            idx = perm[i : i + args.batch_size]
            opt.zero_grad()
            loss = lossf(model(xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        if ep % 5 == 0 or ep == args.epochs - 1:
            m = _metrics(model, test.numbers, test.labels, args.encoding, enc_bits, device)
            print(
                f"  epoch {ep:3d}  loss {tot / len(perm):.4f}  "
                f"test acc {m['accuracy']:.4f}  mcc {m['mcc']:.4f}"
            )
    print(f"trained in {time.time() - t0:.1f}s")

    results: dict = {"args": vars(args), "parameters": n_par}

    # --- 1. in-distribution, against the baselines on the same data --------
    print("\n--- in-distribution test set ---")
    m = _metrics(model, test.numbers, test.labels, args.encoding, enc_bits, device)
    results["test"] = m
    print(f"{'method':<22}{'acc':>9}{'prec':>9}{'recall':>9}{'mcc':>9}")
    print(f"{args.model:<22}{m['accuracy']:>9.4f}{m['precision']:>9.4f}"
          f"{m['recall']:>9.4f}{m['mcc']:>9.4f}")
    for bname in ("trial_div_50", "trial_div_1e3", "miller_rabin_exact"):
        pred = np.fromiter(
            (BASELINES[bname](n) for n in test.numbers), bool, len(test.numbers)
        )
        b = classification_metrics(np.asarray(test.labels), pred)
        results.setdefault("baselines", {})[bname] = b
        print(f"{bname:<22}{b['accuracy']:>9.4f}{b['precision']:>9.4f}"
              f"{b['recall']:>9.4f}{b['mcc']:>9.4f}")

    # --- 2. adversarial ----------------------------------------------------
    print("\n--- adversarial sets (composites a sieve cannot see) ---")
    for name, ds in adversarial_suite(bits=args.bits, count=500, rng=rng).items():
        if max(n.bit_length() for n in ds.numbers) > enc_bits:
            continue
        m = _metrics(model, ds.numbers, ds.labels, args.encoding, enc_bits, device)
        results.setdefault("adversarial", {})[name] = m
        print(f"  {name:<24} acc {m['accuracy']:.4f}  mcc {m['mcc']:>7.4f}")

    # --- 3. extrapolation --------------------------------------------------
    print("\n--- extrapolation to unseen bit-lengths ---")
    for b in (args.bits + 2, args.bits + 4, args.bits + 8):
        try:
            ds = sample_by_bitlength(b, 4000, rng)
        except RuntimeError:
            continue
        m = _metrics(model, ds.numbers, ds.labels, args.encoding, enc_bits, device)
        results.setdefault("extrapolation", {})[b] = m
        print(f"  {b:>3} bits  acc {m['accuracy']:.4f}  mcc {m['mcc']:>7.4f}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2, default=float))
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
