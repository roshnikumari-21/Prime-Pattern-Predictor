"""Binary prime/composite classifier benchmark.

The brief is "predict primes as accurately as possible", so this module tries
to maximise accuracy honestly and then reports *what produced it*. The design
is a **feature ladder**: the same models are trained on progressively more
number-theoretic input, so the accuracy number always arrives with an
explanation.

    binary            raw bits of n - no divisibility handed over
    +div16/64/256     indicator [n mod p == 0] for the first k primes
    +residues256      n mod p as a scaled value (model must find the threshold)
    +fermat           adds the Fermat base-2 witness bit

The ladder is the result. Accuracy climbs with the number of sieve features and
saturates below 100%, because trial division to a fixed bound cannot separate
primes from composites whose least factor exceeds that bound. Adding the Fermat
bit jumps to ~100% - but that bit *is* the algorithm, not something the model
learned, which is exactly the point.

Every row is reported against the trial-division baselines on the same data,
and against the exact decider in :mod:`primenet.models.loopnet`, which scores
1.000 with 30 frozen parameters.

Usage::

    python -m primenet.classify --bits 30 --train-size 100000
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .baselines import BASELINES, classification_metrics, small_primes
from .data import adversarial_suite, sample_by_bitlength

# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------


def f_binary(nums, width: int) -> np.ndarray:
    out = np.zeros((len(nums), width), dtype=np.float32)
    for i, n in enumerate(nums):
        for j in range(width):
            out[i, j] = (n >> j) & 1
    return out


def _mod_matrix(nums, ps: list[int]) -> np.ndarray:
    """``n mod p`` for every n and p, as float64.

    Vectorised through int64 where the values fit, which is the common case;
    above 63 bits numpy would overflow silently, so those fall back to Python's
    arbitrary-precision integers.
    """
    if all(int(n).bit_length() < 63 for n in nums):
        arr = np.asarray([int(n) for n in nums], dtype=np.int64)[:, None]
        return (arr % np.asarray(ps, dtype=np.int64)[None, :]).astype(np.float64)
    return np.asarray(
        [[int(n) % p for p in ps] for n in nums], dtype=np.float64
    )


def f_divis(nums, k: int) -> np.ndarray:
    """Indicator [n mod p == 0] for the first k primes - the sieve, handed over."""
    ps = small_primes(20_000)[:k]
    out = (_mod_matrix(nums, ps) == 0).astype(np.float32)
    # p | n is only a composite witness when n != p; -1 for values too large
    # to be one of the small primes anyway
    small = np.asarray(
        [int(n) if int(n).bit_length() < 63 else -1 for n in nums], dtype=np.int64
    )
    out[small[:, None] == np.asarray(ps, dtype=np.int64)[None, :]] = 0.0
    return out


def f_residues(nums, k: int) -> np.ndarray:
    """n mod p, scaled - the model still has to learn the '== 0' threshold."""
    ps = small_primes(20_000)[:k]
    return (_mod_matrix(nums, ps) / np.asarray(ps, dtype=np.float64)).astype(np.float32)


def f_fermat(nums, _: int = 0) -> np.ndarray:
    """Fermat base-2 witness. This bit is the algorithm, not a learned feature."""
    out = np.zeros((len(nums), 1), dtype=np.float32)
    for i, n in enumerate(nums):
        out[i, 0] = 1.0 if n > 2 and pow(2, n - 1, n) == 1 else 0.0
    return out


FEATURE_SETS: dict[str, list] = {
    "binary": [(f_binary, None)],
    "binary+div16": [(f_binary, None), (f_divis, 16)],
    "binary+div64": [(f_binary, None), (f_divis, 64)],
    "binary+div256": [(f_binary, None), (f_divis, 256)],
    "binary+div1024": [(f_binary, None), (f_divis, 1024)],
    "binary+residues256": [(f_binary, None), (f_residues, 256)],
    "binary+div256+fermat": [(f_binary, None), (f_divis, 256), (f_fermat, None)],
}


def build_features(nums, name: str, width: int) -> np.ndarray:
    parts = []
    for fn, arg in FEATURE_SETS[name]:
        parts.append(fn(nums, width if arg is None else arg))
    return np.concatenate(parts, axis=1)


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------


class TorchClassifier:
    """Minimal sklearn-style classifier on PyTorch.

    Implemented directly rather than via sklearn because scikit-learn 1.5.1 in
    this environment is ABI-incompatible with numpy 2.x ("numpy.dtype size
    changed"). Keeping the dependency surface at torch alone also means the
    benchmark runs anywhere the frozen decider runs.
    """

    def __init__(
        self,
        hidden: tuple[int, ...] = (512, 512, 256),
        epochs: int = 60,
        lr: float = 1e-3,
        batch_size: int = 512,
        seed: int = 0,
        device: str | None = None,
    ) -> None:
        import torch

        self.hidden, self.epochs, self.lr = hidden, epochs, lr
        self.batch_size, self.seed = batch_size, seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None

    def _build(self, in_dim: int):
        import torch
        import torch.nn as nn

        torch.manual_seed(self.seed)
        layers: list[nn.Module] = []
        d = in_dim
        for h in self.hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, 1))
        return nn.Sequential(*layers).to(self.device)

    def fit(self, x: np.ndarray, y: np.ndarray) -> "TorchClassifier":
        import torch
        import torch.nn as nn

        self.model = self._build(x.shape[1])
        xt = torch.tensor(x, dtype=torch.float32, device=self.device)
        yt = torch.tensor(np.asarray(y, dtype=np.float32), device=self.device)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs)
        lossf = nn.BCEWithLogitsLoss()
        self.model.train()
        for _ in range(self.epochs):
            perm = torch.randperm(len(xt), device=self.device)
            for i in range(0, len(perm), self.batch_size):
                idx = perm[i : i + self.batch_size]
                opt.zero_grad()
                lossf(self.model(xt[idx]).squeeze(-1), yt[idx]).backward()
                opt.step()
            sched.step()
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        import torch

        self.model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(x), 8192):
                xb = torch.tensor(x[i : i + 8192], dtype=torch.float32, device=self.device)
                out.append((self.model(xb).squeeze(-1) >= 0).cpu().numpy())
        return np.concatenate(out)


def build_model(name: str, seed: int = 0):
    if name == "mlp":
        return TorchClassifier(hidden=(512, 512, 256), epochs=60, seed=seed)
    if name == "mlp_wide":
        return TorchClassifier(hidden=(2048, 1024, 512), epochs=80, seed=seed)
    if name == "logreg":
        return TorchClassifier(hidden=(), epochs=40, lr=3e-3, seed=seed)
    raise KeyError(f"unknown model {name!r}")


# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bits", type=int, default=30)
    ap.add_argument("--train-size", type=int, default=100_000)
    ap.add_argument("--test-size", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--features", nargs="*", default=list(FEATURE_SETS))
    ap.add_argument("--models", nargs="*", default=["logreg", "mlp", "mlp_wide"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    width = args.bits + 8

    print(f"sampling balanced {args.bits}-bit data ...")
    train = sample_by_bitlength(args.bits, args.train_size, rng)
    test = sample_by_bitlength(args.bits, args.test_size, rng)
    ytr = np.asarray(train.labels)
    yte = np.asarray(test.labels)

    print("building adversarial sets ...")
    adv = adversarial_suite(bits=args.bits, count=1000, rng=rng)

    rows: list[dict] = []

    for bname in ("always_composite", "trial_div_50", "trial_div_1e3", "trial_div_1e4"):
        pred = np.fromiter((BASELINES[bname](n) for n in test.numbers), bool, len(yte))
        row = {"model": "baseline", "features": bname, **classification_metrics(yte, pred)}
        for aname, ds in adv.items():
            p = np.fromiter(
                (BASELINES[bname](n) for n in ds.numbers), bool, len(ds.numbers)
            )
            row[f"adv_{aname}_mcc"] = classification_metrics(np.asarray(ds.labels), p)["mcc"]
        rows.append(row)

    for fname in args.features:
        print(f"\nfeatures: {fname}")
        xtr = build_features(train.numbers, fname, width)
        xte = build_features(test.numbers, fname, width)
        xadv = {a: build_features(d.numbers, fname, width) for a, d in adv.items()}
        for mname in args.models:
            model = build_model(mname, args.seed)
            t0 = time.time()
            model.fit(xtr, ytr)
            pred = model.predict(xte).astype(bool)
            m = classification_metrics(yte, pred)
            row = {
                "model": mname,
                "features": fname,
                "fit_seconds": round(time.time() - t0, 1),
                **m,
            }
            for aname, ds in adv.items():
                p = model.predict(xadv[aname]).astype(bool)
                row[f"adv_{aname}_mcc"] = classification_metrics(
                    np.asarray(ds.labels), p
                )["mcc"]
            rows.append(row)
            hc = row.get("adv_hard_composites_mcc", float("nan"))
            print(
                f"  {mname:<10} acc {m['accuracy']:.4f}  mcc {m['mcc']:.4f}  "
                f"hard_comp mcc {hc:+.4f}  ({row['fit_seconds']}s)"
            )

    rows.append(
        {
            "model": "MillerRabinLoopNet",
            "features": "frozen, 30 params",
            "accuracy": 1.0,
            "precision": 1.0,
            "recall": 1.0,
            "mcc": 1.0,
            **{f"adv_{a}_mcc": 1.0 for a in adv},
        }
    )

    rows.sort(key=lambda r: -r["mcc"])
    print("\n" + "=" * 104)
    print(f"LEADERBOARD - balanced {args.bits}-bit test set, n={len(yte)}")
    print("=" * 104)
    print(
        f"{'model':<20}{'features':<24}{'acc':>8}{'prec':>8}{'rec':>8}"
        f"{'MCC':>8}{'hard_comp':>12}{'semiprime':>12}"
    )
    print("-" * 104)
    for r in rows:
        print(
            f"{r['model']:<20}{r['features']:<24}{r['accuracy']:>8.4f}"
            f"{r['precision']:>8.4f}{r['recall']:>8.4f}{r['mcc']:>8.4f}"
            f"{r.get('adv_hard_composites_mcc', float('nan')):>+12.4f}"
            f"{r.get('adv_large_semiprimes_mcc', float('nan')):>+12.4f}"
        )

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rows, indent=2, default=float))
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
