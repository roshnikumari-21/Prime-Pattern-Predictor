"""1M-train / 1M-test primality classification, built to fit in a few hundred MB.

Only the raw integers (8 bytes each) and 0/1 labels are ever held in memory.
Each mini-batch is encoded to floats just before it is used, so peak memory
does not grow with the number of samples or with the encoding width. Building
the sparse 32x32 encoding for 1M numbers up front would need 4 GB per split.

Every learned model is reported next to trial-division baselines on the same
test set, and against a "hard composite" control: composites whose smallest
prime factor is >= --hard-spf, which a small-prime sieve cannot catch. A model
that scores well overall but fails that control has learned a sieve, not
primality.

Usage::

    python run.py                          # full 1M / 1M run
    python run.py --n-train 20000 --n-test 20000 --epochs 2   # quick check
"""

from __future__ import annotations

import argparse
import json
import time
from math import isqrt
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

# --------------------------------------------------------------------------
# Data: exact labels from a sieve
# --------------------------------------------------------------------------


def smallest_prime_factor(limit: int) -> np.ndarray:
    """spf[i] = smallest prime factor of i; 0 marks a prime (and 0, 1)."""
    spf = np.zeros(limit + 1, dtype=np.int32)
    for p in range(2, isqrt(limit) + 1):
        if spf[p] == 0:
            view = spf[p * p :: p]
            view[view == 0] = p
    return spf


def make_data(n_train: int, n_test: int, split: str, seed: int):
    """Return (train_ints, test_ints, spf); ints are int64, spf covers the range.

    ``contiguous``: train on 2..n_train+1, test on the next n_test integers.
    Test numbers are larger than any seen in training, the harder setting.
    ``random``: draw both sets without overlap from the same range.
    """
    top = n_train + n_test + 2
    spf = smallest_prime_factor(top)
    if split == "contiguous":
        train = np.arange(2, 2 + n_train, dtype=np.int64)
        test = np.arange(2 + n_train, 2 + n_train + n_test, dtype=np.int64)
    else:
        pool = np.random.default_rng(seed).permutation(np.arange(2, top, dtype=np.int64))
        train, test = np.sort(pool[:n_train]), np.sort(pool[n_train : n_train + n_test])
    return train, test, spf


def labels(ints: np.ndarray, spf: np.ndarray) -> np.ndarray:
    return (spf[ints] == 0).astype(np.uint8)


def primes_below(limit: int) -> np.ndarray:
    return np.flatnonzero(smallest_prime_factor(limit)[2:] == 0).astype(np.int64) + 2


# --------------------------------------------------------------------------
# Encodings: int64 batch -> float32 batch, computed on the fly
# --------------------------------------------------------------------------


def fermat2(n: torch.Tensor, bits: int) -> torch.Tensor:
    """Fermat base-2 witness: 2^(n-1) == 1 (mod n). Exact in int64 while n < 2^31."""
    result, base, e = torch.ones_like(n), torch.full_like(n, 2) % n, n - 1
    for _ in range(bits):
        result = torch.where((e & 1) == 1, result * base % n, result)
        base = base * base % n
        e = e >> 1
    return (result == 1) | (n == 2)


def make_encoder(name: str, bits: int, primes: torch.Tensor):
    """Return (dim, fn) where fn maps a LongTensor of shape (B,) to (B, dim).

    ``name`` is ``sparse`` or ``+``-joined parts: ``binary``, ``div<k>``
    (indicator n mod p == 0 for the first k primes) and ``fermat`` (one bit,
    the base-2 Fermat test - a primality algorithm, not a learned feature).
    """
    shifts = torch.arange(bits, dtype=torch.int64)

    def binary(n):
        return ((n[:, None] >> shifts) & 1).float()

    def divis(k):
        small = primes[:k]

        def fn(n):
            hit = (n[:, None] % small[None, :]) == 0
            return (hit & (n[:, None] != small[None, :])).float()

        return fn

    def sparse(n, side=32):
        return F.one_hot((n % side) * side + (n // side) % side, side * side).float()

    if name == "sparse":
        return 32 * 32, sparse
    parts, dim = [], 0
    for part in name.split("+"):
        if part == "binary":
            parts.append(binary)
            dim += bits
        elif part.startswith("div") and part[3:].isdigit():
            parts.append(divis(int(part[3:])))
            dim += int(part[3:])
        elif part == "fermat":
            parts.append(lambda n: fermat2(n, bits)[:, None].float())
            dim += 1
        else:
            raise KeyError(name)
    return dim, lambda n: torch.cat([p(n) for p in parts], dim=1)


def build_model(kind: str, dim: int) -> nn.Module:
    if kind == "logreg":
        return nn.Linear(dim, 1)
    return nn.Sequential(
        nn.Linear(dim, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1)
    )


# --------------------------------------------------------------------------
# Metrics and baselines
# --------------------------------------------------------------------------


def metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    div = lambda a, b: a / b if b else 0.0  # noqa: E731
    denom = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    return {
        "accuracy": div(tp + tn, len(y)),
        "precision": div(tp, tp + fp),
        "recall": div(tp, tp + fn),
        "mcc": div(tp * tn - fp * fn, denom),
    }


def hard_rejection(y: np.ndarray, pred: np.ndarray, spf_test: np.ndarray, hard_spf: int):
    """Share of hard composites correctly called composite, and how many there are."""
    hard = (y == 0) & (spf_test >= hard_spf)
    n = int(hard.sum())
    return (float((pred[hard] == 0).mean()) if n else float("nan")), n


def trial_division_predict(ints: np.ndarray, bound: int, chunk: int = 100_000) -> np.ndarray:
    """1 = 'prime' unless some prime < bound divides n (n itself excepted)."""
    ps = primes_below(bound)[None, :]
    out = np.ones(len(ints), dtype=np.uint8)
    for i in range(0, len(ints), chunk):
        n = ints[i : i + chunk, None]
        out[i : i + chunk] = ~(((n % ps) == 0) & (n != ps)).any(axis=1)
    return out


# --------------------------------------------------------------------------
# Train / evaluate
# --------------------------------------------------------------------------


@torch.no_grad()
def predict(model, encode, ints_t: torch.Tensor, batch: int = 65_536) -> np.ndarray:
    model.eval()
    out = np.empty(len(ints_t), dtype=np.uint8)
    for i in range(0, len(ints_t), batch):
        out[i : i + batch] = (model(encode(ints_t[i : i + batch])).squeeze(1) > 0).numpy()
    return out


def train_one(kind, dim, encode, x_train, y_train, args):
    model = build_model(kind, dim)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    pos_w = None
    if args.pos_weight:
        pos_w = torch.tensor((1 - y_train.float().mean()) / y_train.float().mean())
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(len(x_train))
        total = 0.0
        for i in range(0, len(perm), args.batch):
            idx = perm[i : i + args.batch]
            logits = model(encode(x_train[idx])).squeeze(1)
            loss = F.binary_cross_entropy_with_logits(
                logits, y_train[idx].float(), pos_weight=pos_w
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        print(f"    epoch {epoch + 1}/{args.epochs}  loss {total / len(perm):.4f}", flush=True)
    return model


def rss_mb() -> float | None:
    try:
        import psutil

        return psutil.Process().memory_info().rss / 2**20
    except ImportError:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n-train", type=int, default=1_000_000)
    ap.add_argument("--n-test", type=int, default=1_000_000)
    ap.add_argument("--split", choices=["contiguous", "random"], default="contiguous")
    ap.add_argument(
        "--encodings",
        nargs="+",
        default=["binary", "binary+div16", "binary+div64", "binary+div256", "binary+div16+fermat"],
        help="parts joined by '+': binary, div<k>, fermat; or 'sparse'",
    )
    ap.add_argument("--models", nargs="+", default=["logreg", "mlp"])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pos-weight", action="store_true", help="weight primes by neg/pos in the loss")
    ap.add_argument("--hard-spf", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(Path(__file__).parent / "results" / "results.json"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    t0 = time.time()
    train, test, spf = make_data(args.n_train, args.n_test, args.split, args.seed)
    y_tr, y_te = labels(train, spf), labels(test, spf)
    spf_te = spf[test]
    bits = int(test.max()).bit_length()
    print(
        f"train {len(train):,} ({y_tr.mean():.2%} prime, max {train.max():,})  "
        f"test {len(test):,} ({y_te.mean():.2%} prime, max {test.max():,})  "
        f"split={args.split}  bits={bits}"
    )
    print(f"stored data: {(train.nbytes + test.nbytes + y_tr.nbytes + y_te.nbytes) / 2**20:.0f} MB")

    x_tr, x_te, yt = torch.from_numpy(train), torch.from_numpy(test), torch.from_numpy(y_tr)
    primes = torch.from_numpy(primes_below(20_000))

    # Base-2 Fermat pseudoprimes in the test set: composites that pass the test.
    fermat_te = fermat2(x_te, bits).numpy().astype(np.uint8)
    psp = (y_te == 0) & (fermat_te == 1)
    root = isqrt(int(test.max())) + 1  # sieving to sqrt(max) is an exact test here

    rows = []

    def record(name, pred, extra=None):
        m = metrics(y_te, pred)
        m["hard_rejection"], m["n_hard"] = hard_rejection(y_te, pred, spf_te, args.hard_spf)
        m["psp_rejection"], m["n_psp"] = float((pred[psp] == 0).mean()) if psp.any() else float("nan"), int(psp.sum())
        m["name"] = name
        m.update(extra or {})
        rows.append(m)

    record("always_composite", np.zeros(len(test), dtype=np.uint8))
    record("trial_div_50", trial_division_predict(test, 50))
    record("trial_div_1000", trial_division_predict(test, 1000))
    record(f"trial_div_{root} (sqrt)", trial_division_predict(test, root))
    record("fermat_base2", fermat_te)

    for enc in args.encodings:
        dim, encode = make_encoder(enc, bits, primes)
        batch_mb = args.batch * dim * 4 / 2**20
        full_gb = (len(train) + len(test)) * dim * 4 / 2**30
        print(f"\n[{enc}] width {dim}: batch {batch_mb:.0f} MB (materialising all would be {full_gb:.2f} GB)")
        for kind in args.models:
            print(f"  {kind}", flush=True)
            t = time.time()
            model = train_one(kind, dim, encode, x_tr, yt, args)
            n_params = sum(p.numel() for p in model.parameters())
            record(f"{kind} / {enc}", predict(model, encode, x_te),
                   {"params": n_params, "seconds": round(time.time() - t, 1)})

    print(f"\n{'method':<34}{'acc':>8}{'prec':>8}{'recall':>8}{'MCC':>8}{'hard rej':>10}{'psp rej':>9}")
    for r in rows:
        print(f"{r['name']:<34}{r['accuracy']:>8.4f}{r['precision']:>8.3f}{r['recall']:>8.3f}"
              f"{r['mcc']:>8.3f}{r['hard_rejection']:>10.3f}{r['psp_rejection']:>9.3f}")
    print(f"\n'hard rej' = share of {rows[0]['n_hard']:,} composites with no prime factor "
          f"< {args.hard_spf} called composite. A sieve scores ~0 here; primality knowledge scores ~1.")
    print(f"'psp rej' = share of {rows[0]['n_psp']:,} base-2 Fermat pseudoprimes (composites that "
          f"pass the Fermat test) called composite.")
    peak = rss_mb()
    print(f"total time {time.time() - t0:.0f}s" + (f", process memory now {peak:.0f} MB" if peak else ""))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"args": vars(args), "results": rows}, indent=2))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
