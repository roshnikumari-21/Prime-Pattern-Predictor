"""Which kinds of numbers does the prime predictor get wrong?

One self-contained program (numpy + torch only). It trains the project's
learned prime classifier, tests it on a large, deliberately varied set of
integers, and logs every number it gets wrong, grouped by *type of number*
(Carmichael numbers, semiprimes, twin primes, prime squares, ...), so the
failure patterns can be written up.

Role of Miller-Rabin
--------------------
Miller-Rabin (deterministic bases 2, 3, 5, 7: exact for every n below
3,215,031,751) is used **only to help the model learn**, and as the answer key:

1. it labels every training number (prime / composite);
2. it lets the training set be balanced 50/50 (primes are only ~6% of
   24-bit numbers, and a model trained on the natural mix just says
   "composite");
3. **hard-example mining**: after each training round, Miller-Rabin checks the
   model on a fresh batch of numbers, and the ones it got wrong are added to
   the training set for the next round;
4. it grades the final test.

It is **never** an input feature and is **never** called when the model makes
a prediction. The model only sees the number's binary digits plus, for the
first K primes p, the flag "p divides n". (Handing the model a primality test
as a feature gives 100% and proves nothing - see the project README.)

Usage
-----
    python find_failures.py --quick          # 1-2 min smoke test
    python find_failures.py                  # the real run (a few minutes on CPU)
    python find_failures.py --bits 26 --div 128

Outputs (in --out-dir, default ./failure_results next to this file):
    report.md      tables ready to paste into a write-up
    summary.json   every number in the report, machine-readable
    failures.csv   every misclassified number, with its factorisation and tags
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from math import isqrt
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

# --------------------------------------------------------------------------
# Miller-Rabin: the answer key
# --------------------------------------------------------------------------

MR_BASES = (2, 3, 5, 7)  # deterministic for every n < 3,215,031,751
MR_LIMIT = 1 << 31  # keeps every product a*b below 2^62, inside int64
SMALL_PRIMES_40 = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def powmod(base, exp, n: np.ndarray) -> np.ndarray:
    """Elementwise base^exp mod n. Exact while n < 2^31."""
    n = np.asarray(n, dtype=np.int64)
    base = np.broadcast_to(np.asarray(base, dtype=np.int64), n.shape) % n
    exp = np.broadcast_to(np.asarray(exp, dtype=np.int64), n.shape).copy()
    result = np.ones_like(n)
    while exp.any():
        odd = (exp & 1).astype(bool)
        result = np.where(odd, result * base % n, result)
        base = base * base % n
        exp >>= 1
    return result


def miller_rabin(n, bases=MR_BASES) -> np.ndarray:
    """Vectorised Miller-Rabin. True = prime. Exact for n < 3.2e9 with MR_BASES."""
    n = np.asarray(n, dtype=np.int64)
    if n.size and int(n.max()) >= MR_LIMIT:
        raise ValueError(f"miller_rabin: values must be below 2^31 (got {int(n.max())})")
    out = np.zeros(n.shape, dtype=bool)
    small = n <= max(bases)
    out[small] = np.isin(n[small], SMALL_PRIMES_40)
    big = ~small & (n % 2 == 1)
    m = n[big]
    if m.size == 0:
        return out
    d, s = m - 1, np.zeros_like(m)
    while True:  # write m - 1 = d * 2^s
        even = (d & 1) == 0
        if not even.any():
            break
        d = np.where(even, d >> 1, d)
        s += even
    passed = np.ones(m.shape, dtype=bool)
    for a in bases:
        x = powmod(a, d, m)
        good = (x == 1) | (x == m - 1)
        for j in range(1, int(s.max())):
            x = x * x % m
            good |= (j < s) & (x == m - 1)
        passed &= good
    out[big] = passed
    return out


def primes_upto(limit: int) -> np.ndarray:
    """Plain sieve, used only for the Miller-Rabin self-check and small factor lists."""
    flags = np.ones(limit + 1, dtype=bool)
    flags[:2] = False
    for p in range(2, isqrt(limit) + 1):
        if flags[p]:
            flags[p * p :: p] = False
    return np.flatnonzero(flags).astype(np.int64)


# --------------------------------------------------------------------------
# Factorisation (for describing *what kind* of number was misclassified)
# --------------------------------------------------------------------------


def factorize_many(nums: np.ndarray, trial_primes: np.ndarray, chunk: int = 4096):
    """Full factorisation of every n, as a list of [(p, e), ...].

    Trial division by every prime up to sqrt(max n); whatever cofactor is left
    is 1 or a single prime. Vectorised across numbers, so ~10^5 numbers take
    seconds.
    """
    out = []
    for start in range(0, len(nums), chunk):
        block = nums[start : start + chunk]
        rows, cols = np.nonzero(block[:, None] % trial_primes[None, :] == 0)
        hits = [[] for _ in range(len(block))]
        for r, c in zip(rows.tolist(), cols.tolist()):
            hits[r].append(int(trial_primes[c]))
        for i, ps in enumerate(hits):
            m, fac = int(block[i]), []
            for p in ps:
                e = 0
                while m % p == 0:
                    m //= p
                    e += 1
                fac.append((p, e))
            if m > 1:
                fac.append((m, 1))
            out.append(fac)
    return out


def fmt_factors(fac) -> str:
    return "*".join(f"{p}^{e}" if e > 1 else str(p) for p, e in fac)


# --------------------------------------------------------------------------
# Special families, scanned over the whole range
# --------------------------------------------------------------------------


def scan_pseudoprimes(limit: int, chunk: int = 1 << 21):
    """All base-2 Fermat pseudoprimes below ``limit`` (composites with 2^(n-1) = 1 mod n)."""
    found = []
    for lo in range(3, limit, 2 * chunk):
        n = np.arange(lo, min(lo + 2 * chunk, limit), 2, dtype=np.int64)
        cand = n[powmod(2, n - 1, n) == 1]
        found.append(cand[~miller_rabin(cand)])
    return np.concatenate(found) if found else np.zeros(0, dtype=np.int64)


def is_carmichael(fac, n: int) -> bool:
    """Korselt: composite, squarefree, and (p - 1) | (n - 1) for every prime p | n."""
    return (
        len(fac) >= 2
        and all(e == 1 for _, e in fac)
        and all((n - 1) % (p - 1) == 0 for p, _ in fac)
    )


def random_primes(rng, lo: int, hi: int, count: int) -> np.ndarray:
    """``count`` random primes in [lo, hi), found with Miller-Rabin."""
    if hi - lo < 2:
        return np.zeros(0, dtype=np.int64)
    got, total = [], 0
    for _ in range(1000):
        draw = rng.integers(lo, hi, size=max(4096, count * 30), dtype=np.int64)
        p = draw[miller_rabin(draw)]
        got.append(p)
        total += len(p)
        if total >= count:
            break
    return np.concatenate(got)[:count]


def hard_semiprimes(rng, limit: int, floor: int, count: int) -> np.ndarray:
    """p * q < limit with both primes > floor: invisible to a sieve over primes <= floor."""
    root = isqrt(limit - 1)
    if floor + 1 >= root:
        return np.zeros(0, dtype=np.int64)
    out, total = [], 0
    for _ in range(1000):
        p = random_primes(rng, floor + 1, root + 1, count)
        upper = (limit - 1) // p
        q = p + (rng.random(len(p)) * (upper - p + 1)).astype(np.int64)
        keep = miller_rabin(q) & (p * q < limit)
        out.append(p[keep] * q[keep])
        total += int(keep.sum())
        if total >= count:
            break
    return np.unique(np.concatenate(out))[:count]


# --------------------------------------------------------------------------
# The model: the project's learned classifier
# --------------------------------------------------------------------------


class Encoder:
    """n -> [binary digits of n] + [p divides n, p != n] for the first K primes."""

    def __init__(self, bits: int, feat_primes: np.ndarray, device):
        self.shifts = torch.arange(bits, device=device)
        self.primes = torch.as_tensor(feat_primes, dtype=torch.int64, device=device)
        self.dim = bits + len(feat_primes)

    def __call__(self, n: torch.Tensor) -> torch.Tensor:
        b = ((n[:, None] >> self.shifts) & 1).float()
        if len(self.primes) == 0:
            return b
        col = n[:, None]
        hit = (col % self.primes == 0) & (col != self.primes)
        return torch.cat([b, hit.float()], dim=1)


def build_mlp(dim: int, hidden: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(dim, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, 1),
    )


def train(model, enc, x: np.ndarray, y: np.ndarray, epochs: int, lr: float, batch: int, device, tag: str):
    xt = torch.from_numpy(x).to(device)
    yt = torch.from_numpy(y.astype(np.float32)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xt), device=device)
        total = 0.0
        for i in range(0, len(perm), batch):
            idx = perm[i : i + batch]
            loss = F.binary_cross_entropy_with_logits(model(enc(xt[idx])).squeeze(1), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        print(f"    [{tag}] epoch {ep + 1}/{epochs}  loss {total / len(xt):.4f}", flush=True)


@torch.no_grad()
def predict_prob(model, enc, nums: np.ndarray, device, batch: int = 65536) -> np.ndarray:
    model.eval()
    out = np.empty(len(nums), dtype=np.float32)
    for i in range(0, len(nums), batch):
        n = torch.from_numpy(nums[i : i + batch]).to(device)
        out[i : i + batch] = torch.sigmoid(model(enc(n)).squeeze(1)).cpu().numpy()
    return out


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    y, pred = y.astype(bool), pred.astype(bool)
    tp, tn = int((pred & y).sum()), int((~pred & ~y).sum())
    fp, fn = int((pred & ~y).sum()), int((~pred & y).sum())
    div = lambda a, b: a / b if b else 0.0  # noqa: E731
    denom = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    return {
        "n": len(y), "accuracy": div(tp + tn, len(y)), "precision": div(tp, tp + fp),
        "recall": div(tp, tp + fn), "mcc": div(tp * tn - fp * fn, denom),
        "false_pos": fp, "false_neg": fn,
    }


# --------------------------------------------------------------------------
# Number types
# --------------------------------------------------------------------------


def bit_length(n: np.ndarray) -> np.ndarray:
    bl, t = np.zeros_like(n), n.copy()
    while t.any():
        bl += t > 0
        t >>= 1
    return bl


def popcount(n: np.ndarray) -> np.ndarray:
    pc, t = np.zeros_like(n), n.copy()
    while t.any():
        pc += t & 1
        t >>= 1
    return pc


def build_tags(n, is_p, facs, psp2, spsp2, carm, pk: int):
    """Return a list of (name, class, mask, meaning). class is 'prime' or 'composite'."""
    comp = ~is_p
    spf = np.array([f[0][0] for f in facs], dtype=np.int64)
    lpf = np.array([f[-1][0] for f in facs], dtype=np.int64)
    omega = np.array([sum(e for _, e in f) for f in facs])  # prime factors with multiplicity
    nu = np.array([len(f) for f in facs])  # distinct prime factors
    sqfree = np.array([all(e == 1 for _, e in f) for f in facs])
    square = np.array([all(e % 2 == 0 for _, e in f) for f in facs])
    bl, pc = bit_length(n), popcount(n)
    lo = np.left_shift(np.int64(1), bl - 1)
    near_pow2 = np.minimum(n - lo, 2 * lo - n) < 64
    pow2_minus1 = (n & (n + 1)) == 0
    pow2_plus1 = (n > 2) & (((n - 1) & (n - 2)) == 0)
    palin = np.array([s == s[::-1] for s in map(str, n.tolist())])
    hi_small = max(pk, 7)

    t = []
    C, P = "composite", "prime"
    # --- composites -------------------------------------------------------
    t.append(("even composite", C, comp & (spf == 2), "divisible by 2"))
    t.append(("smallest factor 3..7", C, comp & (spf >= 3) & (spf <= 7), "odd, but divisible by 3, 5 or 7"))
    t.append((f"smallest factor 11..{hi_small}", C, comp & (spf >= 11) & (spf <= pk),
              "smallest prime factor is one of the model's divisibility features"))
    t.append((f"NO factor <= {pk} (sieve blind spot)", C, comp & (spf > pk),
              f"no prime factor among the model's {pk}-and-below divisibility features"))
    t.append(("smallest factor > 1000", C, comp & (spf > 1000), "every prime factor exceeds 1000"))
    t.append(("semiprime p*q (any)", C, comp & (omega == 2) & (nu == 2), "product of two distinct primes"))
    t.append((f"semiprime p*q, both > {pk}", C, comp & (omega == 2) & (nu == 2) & (spf > pk),
              "product of two primes both beyond the feature primes"))
    t.append(("balanced semiprime (RSA-like)", C, comp & (nu == 2) & (omega == 2) & (spf * spf * 16 >= n),
              "p*q with p >= sqrt(n)/4: both factors near sqrt(n)"))
    t.append(("product of twin primes p(p+2)", C, comp & (nu == 2) & (omega == 2) & (lpf - spf == 2),
              "e.g. 35 = 5*7, 143 = 11*13"))
    t.append(("prime square p^2", C, comp & (nu == 1) & (omega == 2), "e.g. 49, 121, 169"))
    t.append(("higher prime power p^k, k>=3", C, comp & (nu == 1) & (omega >= 3), "e.g. 8, 27, 125, 343"))
    t.append(("perfect square (any)", C, comp & square, "n = m^2"))
    t.append(("squarefree composite", C, comp & sqfree, "no repeated prime factor"))
    t.append(("exactly 3 prime factors", C, comp & (omega == 3), "counted with multiplicity"))
    t.append(("4 or more prime factors", C, comp & (omega >= 4), "counted with multiplicity"))
    t.append(("Fermat pseudoprime base 2", C, comp & psp2, "composite, yet 2^(n-1) = 1 mod n"))
    t.append(("strong pseudoprime base 2", C, comp & spsp2, "composite, yet passes Miller-Rabin with base 2 alone"))
    t.append(("Carmichael number", C, comp & carm, "composite that passes Fermat's test for every coprime base"))
    t.append(("2^k - 1 (composite Mersenne)", C, comp & pow2_minus1, "e.g. 2047 = 23*89"))
    t.append(("2^k + 1 (composite)", C, comp & pow2_plus1, "e.g. 33, 65, 129"))
    t.append(("within 64 of a power of 2", C, comp & near_pow2, "binary digits mostly all-0 or all-1"))
    t.append(("composite < 1000", C, comp & (n < 1000), "small numbers"))
    # --- primes -----------------------------------------------------------
    t.append((f"small prime <= {pk} (a feature prime)", P, is_p & (n <= pk),
              "the prime is itself one of the divisibility features"))
    t.append(("prime < 1000", P, is_p & (n < 1000), "small numbers"))
    t.append(("twin prime", P, is_p & (miller_rabin(n - 2) | miller_rabin(n + 2)), "p-2 or p+2 is also prime"))
    t.append(("Sophie Germain prime", P, is_p & miller_rabin(2 * n + 1), "2p+1 is also prime"))
    t.append(("safe prime", P, is_p & (n > 2) & miller_rabin((n - 1) // 2), "(p-1)/2 is also prime"))
    t.append(("Mersenne prime 2^k - 1", P, is_p & pow2_minus1, "3, 7, 31, 127, 8191, ..."))
    t.append(("Fermat prime 2^(2^k) + 1", P, is_p & np.isin(n, (3, 5, 17, 257, 65537)), "3, 5, 17, 257, 65537"))
    t.append(("prime = 1 mod 4", P, is_p & (n % 4 == 1), "sum of two squares"))
    t.append(("prime = 3 mod 4", P, is_p & (n % 4 == 3), ""))
    t.append(("palindromic prime (base 10)", P, is_p & palin, "e.g. 131, 10301"))
    t.append(("sparse-binary prime (<= 3 one-bits)", P, is_p & (pc <= 3), "e.g. 2^k + 1, 2^k + 2^j + 1"))
    t.append(("dense-binary prime (<= 1 zero-bit)", P, is_p & (pc >= bl - 1), "e.g. 2^k - 1, 2^k - 2^j - 1"))
    t.append(("within 64 of a power of 2", P, is_p & near_pow2, "binary digits mostly all-0 or all-1"))
    return t, spf


def tag_table(tags, n, is_p, fail, sieve_fail, base_rate, facs, k_examples: int = 6):
    rows = []
    for name, cls, mask, meaning in tags:
        tested = int(mask.sum())
        if tested == 0:
            continue
        wrong_idx = np.flatnonzero(mask & fail)
        wrong = len(wrong_idx)
        rate = wrong / tested
        pick = wrong_idx[np.unique(np.linspace(0, wrong - 1, min(k_examples, wrong)).round().astype(int))] if wrong else []
        examples = [
            str(int(n[i])) if is_p[i] else f"{int(n[i])}={fmt_factors(facs[i])}" for i in pick
        ]
        rows.append({
            "type": name, "class": cls, "meaning": meaning, "tested": tested, "model_wrong": wrong,
            "model_fail_rate": rate, "sieve_fail_rate": float(sieve_fail[mask].mean()),
            "vs_typical": (rate / base_rate[cls]) if base_rate[cls] else None,
            "examples": examples,
        })
    return sorted(rows, key=lambda r: (-r["model_fail_rate"], -r["tested"]))


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------


def md_metrics_table(rows: dict) -> list[str]:
    out = ["| method | accuracy | precision | recall | MCC | composites called prime | primes called composite |",
           "|---|---|---|---|---|---|---|"]
    for name, m in rows.items():
        out.append(f"| {name} | {m['accuracy']:.4f} | {m['precision']:.3f} | {m['recall']:.3f} | "
                   f"{m['mcc']:.3f} | {m['false_pos']:,} | {m['false_neg']:,} |")
    return out


def md_tag_table(rows) -> list[str]:
    out = ["| type of number | tested | model wrong | **model fail %** | sieve fail % | x typical | examples of failures |",
           "|---|---|---|---|---|---|---|"]
    for r in rows:
        small = " *(small sample)*" if r["tested"] < 20 else ""
        lift = f"{r['vs_typical']:.1f}x" if r["vs_typical"] is not None else "-"
        ex = ", ".join(r["examples"]) or "-"
        out.append(f"| {r['type']}{small} | {r['tested']:,} | {r['model_wrong']:,} | "
                   f"**{100 * r['model_fail_rate']:.1f}%** | {100 * r['sieve_fail_rate']:.1f}% | {lift} | {ex} |")
    return out


def print_tag_table(title, rows):
    print(f"\n{title}")
    print(f"  {'type of number':<42}{'tested':>9}{'wrong':>8}{'fail%':>8}{'sieve%':>8}   examples")
    for r in rows:
        ex = ", ".join(r["examples"][:3])
        print(f"  {r['type'][:41]:<42}{r['tested']:>9,}{r['model_wrong']:>8,}"
              f"{100 * r['model_fail_rate']:>7.1f}%{100 * r['sieve_fail_rate']:>7.1f}%   {ex}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    ap = argparse.ArgumentParser(description="Find which kinds of numbers the prime predictor gets wrong.")
    ap.add_argument("--bits", type=int, default=24, help="numbers are drawn from [2, 2^bits); 12..28")
    ap.add_argument("--div", type=int, default=64, help="K: divisibility features for the first K primes (0 = binary only)")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--n-train", type=int, default=300_000, help="balanced (50/50) Miller-Rabin-labelled training numbers")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--mine-rounds", type=int, default=3, help="Miller-Rabin hard-example mining rounds")
    ap.add_argument("--mine-pool", type=int, default=300_000, help="fresh numbers checked per mining round")
    ap.add_argument("--mine-max", type=int, default=40_000, help="max mistakes added per round")
    ap.add_argument("--mine-epochs", type=int, default=3)
    ap.add_argument("--test-random", type=int, default=300_000, help="uniform random test numbers (natural prime density)")
    ap.add_argument("--test-primes", type=int, default=60_000, help="extra random primes so every prime type is well sampled")
    ap.add_argument("--test-semiprimes", type=int, default=30_000, help="extra p*q with both factors beyond the feature primes")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "failure_results"))
    ap.add_argument("--quick", action="store_true", help="small smoke-test preset (explicit flags still win)")
    args = ap.parse_args()
    if args.quick:
        quick = dict(bits=20, n_train=40_000, epochs=3, mine_rounds=1, mine_pool=40_000, mine_max=5_000,
                     mine_epochs=1, test_random=30_000, test_primes=5_000, test_semiprimes=3_000)
        given = {a.split("=")[0].lstrip("-").replace("-", "_") for a in sys.argv[1:] if a.startswith("--")}
        for k, v in quick.items():
            if k not in given:
                setattr(args, k, v)
    if not 12 <= args.bits <= 28:
        ap.error("--bits must be between 12 and 28")

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    limit = 1 << args.bits
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"range [2, 2^{args.bits}) = [2, {limit:,})   device {device}")

    # -- 0. the answer key must be right -----------------------------------
    check_to = min(limit, 1 << 20)
    truth_small = np.zeros(check_to, dtype=bool)
    truth_small[primes_upto(check_to - 1)] = True
    mr_small = miller_rabin(np.arange(check_to, dtype=np.int64))
    bad = int((truth_small != mr_small).sum())
    print(f"Miller-Rabin self-check vs sieve on [0, {check_to:,}): {bad} disagreements")
    if bad:
        raise SystemExit("Miller-Rabin is broken; refusing to continue.")

    all_small = primes_upto(200_000)
    feat_primes = all_small[: args.div]
    pk = int(feat_primes[-1]) if len(feat_primes) else 2
    print(f"model input: {args.bits} binary digits + divisibility by the first {args.div} primes"
          + (f" (2..{pk})" if args.div else ""))

    # -- 1. special families over the whole range --------------------------
    t = time.time()
    psp_all = scan_pseudoprimes(limit)
    spsp_all = psp_all[miller_rabin(psp_all, (2,))]
    trial = all_small[all_small <= isqrt(limit)]
    psp_facs = factorize_many(psp_all, trial)
    carm_all = np.array([int(n) for n, f in zip(psp_all, psp_facs) if is_carmichael(f, int(n))], dtype=np.int64)
    print(f"below 2^{args.bits}: {len(psp_all)} base-2 Fermat pseudoprimes, {len(spsp_all)} strong pseudoprimes, "
          f"{len(carm_all)} Carmichael numbers  ({time.time() - t:.0f}s)")

    # -- 2. the test set ---------------------------------------------------
    sq = trial[trial * trial < limit]
    powers = []
    for p in sq.tolist():
        v = p * p
        while v < limit:
            powers.append(v)
            v *= p
    forms = [v for k in range(2, args.bits + 1) for v in ((1 << k) - 1, (1 << k) + 1) if v < limit]
    parts = [
        ("random", rng.integers(2, limit, size=args.test_random, dtype=np.int64)),
        ("small_numbers", np.arange(2, min(limit, 5000), dtype=np.int64)),
        ("pseudoprimes", psp_all),
        ("prime_powers", np.array(powers, dtype=np.int64)),
        ("special_forms", np.array(forms, dtype=np.int64)),
        ("extra_primes", random_primes(rng, 2, limit, args.test_primes)),
        ("hard_semiprimes", hard_semiprimes(rng, limit, pk, args.test_semiprimes)),
    ]
    src_names = [p[0] for p in parts]
    cat = np.concatenate([p[1] for p in parts])
    src_of = np.concatenate([np.full(len(p[1]), i) for i, p in enumerate(parts)])
    test_n, first = np.unique(cat, return_index=True)
    test_src = src_of[first]
    print(f"test set: {len(test_n):,} distinct numbers  "
          + ", ".join(f"{name} {int((test_src == i).sum()):,}" for i, name in enumerate(src_names)))

    # -- 3. training data, labelled by Miller-Rabin ------------------------
    def fresh(count):
        """Uniform random numbers not in the test set."""
        x = rng.integers(2, limit, size=count, dtype=np.int64)
        return x[~np.isin(x, test_n)]

    half = args.n_train // 2
    pr, co = [], []
    while sum(map(len, pr)) < half or sum(map(len, co)) < half:
        x = fresh(1_000_000)
        lab = miller_rabin(x)
        pr.append(x[lab])
        co.append(x[~lab])
    x_train = np.concatenate([np.concatenate(pr)[:half], np.concatenate(co)[:half]])
    y_train = np.concatenate([np.ones(half, np.uint8), np.zeros(half, np.uint8)])
    print(f"training set: {len(x_train):,} numbers, balanced 50/50 using Miller-Rabin labels")

    enc = Encoder(args.bits, feat_primes, device)
    model = build_mlp(enc.dim, args.hidden).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: MLP {enc.dim} -> {args.hidden} -> {args.hidden} -> 1  ({n_params:,} parameters)")
    train(model, enc, x_train, y_train, args.epochs, args.lr, args.batch, device, "initial")

    # -- 4. Miller-Rabin hard-example mining -------------------------------
    mining_log = []
    for r in range(args.mine_rounds + 1):
        pool = fresh(args.mine_pool)
        truth = miller_rabin(pool)
        pred = predict_prob(model, enc, pool, device) > 0.5
        m = metrics(truth, pred)
        mining_log.append({"round": r, "pool": len(pool), **m})
        print(f"  round {r}: fresh MR-checked pool of {len(pool):,}: MCC {m['mcc']:.3f}, "
              f"{m['false_pos']:,} composites called prime, {m['false_neg']:,} primes called composite")
        if r == args.mine_rounds:
            break
        wrong = np.flatnonzero(pred != truth)
        wrong = rng.permutation(wrong)[: args.mine_max]
        x_train = np.concatenate([x_train, pool[wrong]])
        y_train = np.concatenate([y_train, truth[wrong].astype(np.uint8)])
        mining_log[-1]["added"] = len(wrong)
        print(f"    added {len(wrong):,} Miller-Rabin-found mistakes -> training set {len(x_train):,}")
        train(model, enc, x_train, y_train, args.mine_epochs, args.lr / 3, args.batch, device, f"mine {r + 1}")

    # -- 5. test -----------------------------------------------------------
    t = time.time()
    prob = predict_prob(model, enc, test_n, device)
    pred = prob > 0.5
    is_p = miller_rabin(test_n)
    fail = pred != is_p
    facs = factorize_many(test_n, trial)
    trial_prime = np.array([len(f) == 1 and f[0][1] == 1 for f in facs])
    disagree = int((trial_prime != is_p).sum())
    print(f"\ntested {len(test_n):,} numbers; Miller-Rabin vs full trial division: {disagree} disagreements")
    if disagree:
        raise SystemExit("answer key disagrees with trial division; refusing to report.")

    sieve_pred = np.ones(len(test_n), dtype=bool)  # trial division by the same K feature primes
    for p in (feat_primes if len(feat_primes) else np.array([2])).tolist():
        sieve_pred &= ~((test_n % p == 0) & (test_n != p))
    sieve_fail = sieve_pred != is_p

    rnd = test_src == 0
    headline = {
        "learned model": metrics(is_p[rnd], pred[rnd]),
        f"sieve: trial division by the same {max(args.div, 1)} primes": metrics(is_p[rnd], sieve_pred[rnd]),
        "always 'composite'": metrics(is_p[rnd], np.zeros(int(rnd.sum()), bool)),
    }
    base_rate = {
        "prime": float(fail[rnd & is_p].mean()) if (rnd & is_p).any() else 0.0,
        "composite": float(fail[rnd & ~is_p].mean()) if (rnd & ~is_p).any() else 0.0,
    }

    tags, spf = build_tags(test_n, is_p, facs, np.isin(test_n, psp_all), np.isin(test_n, spsp_all),
                           np.isin(test_n, carm_all), pk)
    table = tag_table(tags, test_n, is_p, fail, sieve_fail, base_rate, facs)
    fp_rows = [r for r in table if r["class"] == "composite"]
    fn_rows = [r for r in table if r["class"] == "prime"]

    bl = bit_length(test_n)
    by_size = []
    for b in range(2, args.bits + 1):
        row = {"bits": b}
        for cls, mask in (("prime", is_p), ("composite", ~is_p)):
            sel = (bl == b) & mask
            row[f"{cls}_tested"] = int(sel.sum())
            row[f"{cls}_fail_rate"] = float(fail[sel].mean()) if sel.any() else None
        by_size.append(row)

    by_source = []
    for i, name in enumerate(src_names):
        sel = test_src == i
        if sel.any():
            by_source.append({"source": name, "tested": int(sel.sum()), "wrong": int(fail[sel].sum()),
                              "fail_rate": float(fail[sel].mean())})

    wrong_idx = np.flatnonzero(fail)
    conf = wrong_idx[np.argsort(-np.abs(prob[wrong_idx] - 0.5))][:25]
    confident = [{"n": int(test_n[i]), "truth": "prime" if is_p[i] else "composite",
                  "factors": fmt_factors(facs[i]), "prob_prime": float(prob[i])} for i in conf]
    print(f"evaluation + tagging took {time.time() - t:.0f}s")

    # -- 6. print ----------------------------------------------------------
    print(f"\nNatural-density random sample ({int(rnd.sum()):,} numbers, {is_p[rnd].mean():.2%} prime):")
    print(f"  {'method':<48}{'acc':>8}{'prec':>7}{'recall':>8}{'MCC':>7}{'FP':>9}{'FN':>8}")
    for name, m in headline.items():
        print(f"  {name:<48}{m['accuracy']:>8.4f}{m['precision']:>7.3f}{m['recall']:>8.3f}"
              f"{m['mcc']:>7.3f}{m['false_pos']:>9,}{m['false_neg']:>8,}")
    print_tag_table("COMPOSITES the model wrongly calls PRIME, by type (fail% = share of that type called prime):", fp_rows)
    print_tag_table("PRIMES the model wrongly calls COMPOSITE, by type:", fn_rows)
    print("\nMost confident mistakes:")
    for c in confident[:10]:
        print(f"  {c['n']:>12,}  {c['truth']:<9}  = {c['factors']:<20}  model P(prime) = {c['prob_prime']:.4f}")

    # -- 7. write files ----------------------------------------------------
    tag_names = [(name, mask) for name, _, mask, _ in tags]
    with open(out_dir / "failures.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["n", "truth", "model_says", "model_prob_prime", "factorization", "smallest_factor",
                    "bits", "sieve_also_wrong", "source", "types"])
        for i in wrong_idx.tolist():
            w.writerow([int(test_n[i]), "prime" if is_p[i] else "composite",
                        "prime" if pred[i] else "composite", f"{prob[i]:.4f}", fmt_factors(facs[i]),
                        int(spf[i]), int(bl[i]), bool(sieve_fail[i]), src_names[test_src[i]],
                        "; ".join(name for name, mask in tag_names if mask[i])])

    summary = {
        "args": vars(args), "device": str(device), "model_params": n_params,
        "feature_primes_up_to": pk if args.div else None,
        "special_counts": {"fermat_psp2": len(psp_all), "strong_psp2": len(spsp_all), "carmichael": len(carm_all)},
        "test_size": len(test_n), "test_by_source": by_source, "mining_log": mining_log,
        "headline_natural_density": headline, "typical_fail_rate": base_rate,
        "composites_called_prime": fp_rows, "primes_called_composite": fn_rows,
        "by_bit_length": by_size, "most_confident_mistakes": confident,
        "seconds": round(time.time() - t0, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    pct = lambda x: "-" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    always_acc = headline["always 'composite'"]["accuracy"]
    md = [
        "# Where the prime predictor fails", "",
        "## Setup", "",
        f"- Numbers drawn from **[2, 2^{args.bits}) = [2, {limit:,})**.",
        f"- Model: MLP with {n_params:,} parameters. Input = the {args.bits} binary digits of n"
        + (f" + a flag \"p divides n\" for each of the first {args.div} primes (2..{pk})." if args.div else "."),
        "- **Miller-Rabin (bases 2, 3, 5, 7; exact below 3.2x10^9) is used only for training and grading**: "
        "it labels the training numbers, balances them 50/50, and in each mining round finds numbers the "
        "model currently gets wrong so they can be added to training. It is never an input to the model and "
        "is never run when the model predicts.",
        f"- Answer key verified: Miller-Rabin agrees with a sieve on [0, {check_to:,}) and with full trial "
        f"division on all {len(test_n):,} test numbers (0 disagreements).",
        f"- Training: {args.n_train:,} balanced numbers, {args.epochs} epochs, then {args.mine_rounds} "
        f"Miller-Rabin mining rounds. Test numbers never appear in training.", "",
        "### Effect of Miller-Rabin hard-example mining", "",
        "Each row is the model scored on a *fresh* batch of random numbers (natural prime density) before that "
        "round's mistakes were added.", "",
        "| round | MCC | precision | recall | composites called prime | primes called composite | mistakes added |",
        "|---|---|---|---|---|---|---|",
        *[f"| {m['round']} | {m['mcc']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} | {m['false_pos']:,} | "
          f"{m['false_neg']:,} | {m['added']:,} |" if "added" in m else
          f"| {m['round']} | {m['mcc']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} | {m['false_pos']:,} | "
          f"{m['false_neg']:,} | - |" for m in mining_log], "",
        f"## Headline: natural-density random sample ({int(rnd.sum()):,} numbers, {is_p[rnd].mean():.2%} prime)", "",
        *md_metrics_table(headline), "",
        "Accuracy alone is misleading here: answering \"composite\" every time already scores "
        f"{always_acc:.1%}. Read MCC.", "",
        "## Composites the model wrongly calls PRIME", "",
        f"Typical rate on the random sample: **{100 * base_rate['composite']:.2f}%** of composites are called prime. "
        "`x typical` = how many times more often this type fails than that. `sieve fail %` = what trial division "
        "by the model's own feature primes gets wrong on the same numbers; if the two columns track each other, "
        "the model has learned the sieve and nothing more.", "",
        *md_tag_table(fp_rows), "",
        "## Primes the model wrongly calls COMPOSITE", "",
        f"Typical rate on the random sample: **{100 * base_rate['prime']:.2f}%** of primes are called composite.", "",
        *md_tag_table(fn_rows), "",
        "## By size", "",
        "| bits | primes tested | primes missed % | composites tested | composites called prime % |",
        "|---|---|---|---|---|",
        *[f"| {r['bits']} | {r['prime_tested']:,} | {pct(r['prime_fail_rate'])} | "
          f"{r['composite_tested']:,} | {pct(r['composite_fail_rate'])} |" for r in by_size], "",
        "## By where the test number came from", "",
        "| source | tested | wrong | fail % |", "|---|---|---|---|",
        *[f"| {s['source']} | {s['tested']:,} | {s['wrong']:,} | {100 * s['fail_rate']:.2f}% |" for s in by_source], "",
        "## The model's most confident mistakes", "",
        "| n | truth | factorization | model P(prime) |", "|---|---|---|---|",
        *[f"| {c['n']:,} | {c['truth']} | {c['factors']} | {c['prob_prime']:.4f} |" for c in confident], "",
        f"Every misclassified number is listed in `failures.csv` ({len(wrong_idx):,} rows) with its "
        "factorization and all of its types.",
    ]
    (out_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nwrote {out_dir / 'report.md'}, summary.json, failures.csv ({len(wrong_idx):,} failures)")
    print(f"total time {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
