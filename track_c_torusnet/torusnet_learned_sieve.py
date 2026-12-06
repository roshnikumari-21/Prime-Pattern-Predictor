# %% [markdown]
# # Track C (TorusNet): can a network discover the sieve on its own?
#
# Two experiments. Both see **only the raw integer**: no residues, no divisor
# features, no Fourier frequencies picked by hand.
#
# 1. **TorusNet** (learnable-frequency torus embedding). `n` is mapped onto a
#    torus by phases `n·fᵢ`, with the frequencies `fᵢ` **trained** from a random
#    start. Each phase feeds a periodic bump `exp(κᵢ(cos 2πn·fᵢ − 1))`, which
#    fires when `n·fᵢ` is near an integer. The heads are sparse linear layers
#    on those bumps. If the model rediscovers the sieve, the `fᵢ` settle on
#    values `k/p`. Section 5 checks this.
#
#    Two additions after the first Kaggle run (MCC 0.754 at 10⁶):
#    - **Snapping (`SNAP_CLOCKS`).** Once a "divisible by p" head is already
#      ≥ 95% accurate on its training numbers, each clock it relies on that is
#      within 0.05 of a turn of some `k/p` over the whole range is set to
#      exactly `k/p` and frozen. (Without the accuracy condition, an untrained
#      model got hundreds of clocks snapped by chance closeness. With it, 0.) Its alarm can then
#      sharpen. Without this, a sharp alarm for p ≈ 1000 needs the frequency
#      right to about 1 part in 10⁹. Gradient descent didn't get there, so
#      109 of 140 locked alarms stayed blurry. This adds one assumption: a
#      repeating pattern in whole numbers has a whole-number period. The model
#      still has to find which periods matter, and which clock serves which
#      head.
#    - **Recycling.** During the early stages, clocks that no head uses get a
#      fresh random frequency and another chance to be captured.
# 2. **BitGRU**, a recurrent net that reads the binary digits of `n`, most
#    significant bit first. Divisibility by `p` is a p-state machine
#    (`s ← 2s + bit mod p`), so the GRU has to learn those machines. It is
#    supervised on **every prefix**: after `t` bits the prefix is itself an
#    integer `m`, and the heads are asked about `m`. Carrying `m mod p` forward
#    is the only consistent way to answer for every prefix. Section 6 looks for
#    those counters in the hidden state.
#
# **Curriculum (TorusNet):** each stage trains on `[2, 0.75N)`, picks the threshold on
# `[0.75N, 0.8N)`, and tests on `[0.8N, N]`. Every test number is larger than
# every training number. Stages grow about 3× at a time, `N = 100 → 300 → … →
# 10⁶`, and the same model carries through all of them. Why start this small:
# at range `N`, a frequency only gets useful gradient toward `k/p` if it is
# already within about `1/N` of it. Small `N` means wide basins, so random
# frequencies get captured. Each later stage then sharpens them. BitGRU skips
# the small stages and trains on the final range directly: on a few thousand
# integers it just memorised them. It uses the same train/threshold/test split.
#
# **Auxiliary divisibility heads (`USE_AUX`)** are used in *training only*. The
# model is also asked "is n divisible by p?" for each prime `p ≤ 1000`. Head
# `p` switches on once the range holds at least 20 multiples of `p`
# (`N ≥ 20p`). That
# changes the training labels, not the input: at test time the model still sees
# only `n`. Set `USE_AUX = False` for the harder pure-primality ablation.
#
# **Reference point:** below 10⁶, "no prime factor ≤ 1000" is exactly
# primality. The sieve baselines printed at each stage are the fair comparison.
#
# Set **Settings → Accelerator → GPU (T4 or P100)** and run every cell in order.
# Outputs (JSON and PNGs) go to `/kaggle/working`.

# %%
import json
import math
import os
import time
import traceback

# Fragmentation guard (suggested by the CUDA OOM message itself). Must be set
# before torch touches the GPU.
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- config ----
QUICK = os.environ.get("TORUS_QUICK", "0") == "1"  # True = tiny smoke test (minutes on CPU); set env TORUS_QUICK=1
USE_AUX = True           # auxiliary "divisible by p" heads during training
# Seeds for the definitive run. The paper reports mean +/- std across these:
# a single seed is random-start luck (cf. the 114-vs-140 note in the README).
# Override without editing the file: env TORUS_SEEDS="0,1,2,3,4".
SEEDS = [int(s) for s in os.environ.get("TORUS_SEEDS", "0,1,2").split(",")]
SEED = SEEDS[0]          # the first seed is also the initial global seeding
N_FINAL = 1_000_000
# ~3x per stage: each stage must start inside the precision the last one reached
STAGES = [100, 300, 1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000]
STEPS = {100: 2000, 300: 2000, 1_000: 3000, 3_000: 3000, 10_000: 4000,
         30_000: 4000, 100_000: 12000, 300_000: 12000, 1_000_000: 20000}
AUX_MIN_CYCLES = 20      # aux prime p switches on once the range holds ≥ 20 multiples of it
BATCH = 4096
EVAL_BATCH = 1 << 14     # BitGRU keeps its full (batch, 20, hidden) output: keep this modest

# TorusNet
K_FREQ = 2048            # number of learnable frequencies (random starts: more = fewer primes missed)
LR_NET = 1e-2            # heads and bump sharpness κ
LR_FREQ_SCALE = 0.03     # frequency learning rate is LR_FREQ_SCALE / N (see below)
L1_READOUT = 1e-4        # sparsity: prefer a few sharp frequencies over many
SNAP_CLOCKS = True       # snap clocks a head relies on to their exact k/p, then freeze (needs USE_AUX)
SNAP_TOL = 0.05          # ...only if already within this many turns of k/p over the whole range
SNAP_RELY = 0.2          # ...and the head's |weight| on it is >= this fraction of the head's largest
SNAP_MIN_ACC = 0.95      # ...and that head is already this accurate (balanced) on its TRAINING numbers
SNAP_MIN_N = 3_000       # no snapping before this stage: too few training numbers to judge a head
RECYCLE_UNTIL = 30_000   # after stages with N <= this, re-randomise clocks no head uses
RECYCLE_FRAC = 0.005     # "unused": readout weight < this fraction of the busiest clock's

# BitGRU
GRU_HIDDEN = 512
GRU_LAYERS = 2
LR_GRU = 2e-3
GRU_STAGES = [N_FINAL]
GRU_STEPS = {N_FINAL: 20000}
RUN_GRU = False          # BitGRU: 2.5 h on a T4 and learned nothing (MCC 0.36). Off by default.
PROGRESS_EVERY = 2000    # steps between mid-stage checks of the divisibility heads

if QUICK:
    STAGES = [100, 300, 1_000, 3_000, 10_000]
    STEPS = {100: 1000, 300: 1000, 1_000: 1500, 3_000: 1500, 10_000: 2000}
    BATCH = 1024
    K_FREQ = 256
    GRU_HIDDEN, GRU_LAYERS = 256, 1
    GRU_STAGES, GRU_STEPS = [10_000], {10_000: 1500}
    PROGRESS_EVERY = 500

OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(SEED)
np.random.seed(SEED)
print("device:", DEVICE, "| torch", torch.__version__, "| out:", OUT_DIR)
if DEVICE.type == "cuda":
    print(torch.cuda.get_device_name(0))

# Environment, for the paper's reproducibility table.
ENV = {"torch": torch.__version__, "numpy": np.__version__, "device": str(DEVICE),
       "gpu": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else None}

# Results are rewritten after every stage, so a late crash keeps whatever finished.
RESULTS = {
    "config": {"QUICK": QUICK, "USE_AUX": USE_AUX, "STAGES": STAGES, "STEPS": {str(k): v for k, v in STEPS.items()},
               "K_FREQ": K_FREQ, "SNAP_CLOCKS": SNAP_CLOCKS, "SNAP_MIN_ACC": SNAP_MIN_ACC,
               "SNAP_MIN_N": SNAP_MIN_N, "RECYCLE_UNTIL": RECYCLE_UNTIL,
               "RUN_GRU": RUN_GRU, "GRU_HIDDEN": GRU_HIDDEN, "GRU_LAYERS": GRU_LAYERS,
               "GRU_STAGES": GRU_STAGES, "GRU_STEPS": {str(k): v for k, v in GRU_STEPS.items()},
               "SEEDS": SEEDS, "SEED": SEED, "env": ENV},
    "torus": [], "gru": [],
}


def run_tag(seed):
    """Unique suffix per run, so seeds and ablations never overwrite each other."""
    parts = [f"s{seed}"]
    if QUICK: parts.append("quick")
    if not USE_AUX: parts.append("noaux")
    if not SNAP_CLOCKS: parts.append("nosnap")
    elif SNAP_MIN_ACC <= 0: parts.append("snapnocond1")
    return "_".join(parts)


# Both globals are reset per seed inside the TorusNet loop (Section 5); the
# curriculum trainer and flush_results read them, so a late crash keeps the
# finished stages of whichever seed was running.
RUN_SUFFIX = f"_{run_tag(SEED)}"
RESULTS_PATH = f"{OUT_DIR}/phase5_results{RUN_SUFFIX}.json"


def flush_results():
    with open(RESULTS_PATH, "w") as fh:
        json.dump(RESULTS, fh, indent=2, default=float)

# %% [markdown]
# ## 1. Ground truth, metrics, sieve baselines

# %%
N_MAX = max(STAGES)
_is_p = np.ones(N_MAX + 1, dtype=bool)
_is_p[:2] = False
for i in range(2, int(N_MAX ** 0.5) + 1):
    if _is_p[i]:
        _is_p[i * i :: i] = False
IS_PRIME = _is_p
PRIMES = np.nonzero(IS_PRIME)[0]

# smallest prime factor, used for the "hard composite" diagnostic
SPF = np.zeros(N_MAX + 1, dtype=np.int64)
for p in PRIMES[PRIMES <= int(N_MAX ** 0.5) + 1][::-1]:
    SPF[p::p] = p
SPF[SPF == 0] = np.arange(N_MAX + 1)[SPF == 0]  # primes (and 0, 1)

# auxiliary targets: every prime up to sqrt(N_MAX). One head each.
AUX_PRIMES = PRIMES[PRIMES <= int(math.isqrt(N_MAX))]
AUX_P_T = torch.tensor(AUX_PRIMES, dtype=torch.long, device=DEVICE)
IS_PRIME_T = torch.tensor(IS_PRIME, device=DEVICE)
N_BITS = int(N_MAX).bit_length()
print(f"{len(PRIMES)} primes ≤ {N_MAX}; {len(AUX_PRIMES)} auxiliary primes; {N_BITS} bits")


def confusion(pred: np.ndarray, y: np.ndarray):
    tp = float((pred & y).sum()); tn = float((~pred & ~y).sum())
    fp = float((pred & ~y).sum()); fn = float((~pred & y).sum())
    return tp, tn, fp, fn


def metrics(pred: np.ndarray, y: np.ndarray) -> dict:
    tp, tn, fp, fn = confusion(pred, y)
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "mcc": (tp * tn - fp * fn) / den if den else 0.0,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "accuracy": (tp + tn) / len(y),
    }


def sieve_pred(ns: np.ndarray, bound: int) -> np.ndarray:
    """'Prime' iff no prime ≤ bound divides n (n itself excepted)."""
    pred = ns >= 2
    for p in PRIMES[PRIMES <= bound]:
        pred &= (ns % p != 0) | (ns == p)
    return pred


def split(N: int):
    lo_val, lo_test = int(0.75 * N), int(0.8 * N)
    return (2, lo_val), (lo_val, lo_test), (lo_test, N + 1)


def sieve_table(N: int) -> dict:
    _, _, (a, b) = split(N)
    ns = np.arange(a, b); y = IS_PRIME[a:b]
    out = {}
    for B in [7, 31, 100, 316, 1000]:
        if B <= max(31, math.isqrt(N) * 2):
            out[f"sieve≤{B}"] = metrics(sieve_pred(ns, B), y)["mcc"]
    return out


for N in STAGES:
    print(f"N={N:>9,}  test=[{split(N)[2][0]:,}, {N:,}]  ",
          "  ".join(f"{k}: {v:.3f}" for k, v in sieve_table(N).items()))

# %% [markdown]
# ## 2. Batches
#
# The training mix is 50% uniform, 25% primes and 25% multiples of an active
# auxiliary prime (hard negatives). This only changes *which* integers get
# sampled. Every example is still just `n`. Evaluation uses the natural
# distribution (about 8% primes near 10⁶).

# %%
PRIMES_T = torch.tensor(PRIMES, dtype=torch.long, device=DEVICE)


def sample_batch(lo: int, hi: int, n_active: int, bs: int) -> torch.Tensor:
    b1, b2 = bs // 2, bs // 4
    b3 = bs - b1 - b2
    u = torch.randint(lo, hi, (b1,), device=DEVICE)
    pr = PRIMES_T[(PRIMES_T >= lo) & (PRIMES_T < hi)]
    pp = pr[torch.randint(0, len(pr), (b2,), device=DEVICE)]
    ps = AUX_P_T[torch.randint(0, max(n_active, 1), (b3,), device=DEVICE)]
    k = torch.floor(torch.rand(b3, device=DEVICE) * ((hi - 1) // ps - (lo + ps - 1) // ps + 1)).long() + (lo + ps - 1) // ps
    mult = torch.clamp(k * ps, lo, hi - 1)
    return torch.cat([u, pp, mult])


def targets(n: torch.Tensor):
    y = IS_PRIME_T[n].float()
    div = (n[:, None] % AUX_P_T[None, :] == 0) & (n[:, None] != AUX_P_T[None, :])
    return y, div.float()


def n_active_aux(N: int) -> int:
    return int((AUX_PRIMES <= N / AUX_MIN_CYCLES).sum())


def hard_spf(N: int) -> int:
    """'Hard' composites have no prime factor ≤ this (100 at the 10⁶ stage)."""
    return min(100, max(5, math.isqrt(N) // 4))

# %% [markdown]
# ## 3. The two models

# %%
class TorusNet(nn.Module):
    """n → learnable torus → periodic bumps → sparse linear heads.

    The frequencies are the only thing that sees n. The phases n·f are computed
    in float64, because at n = 10⁶ float32 would lose the fractional part.

    Why a bump and not an MLP: with an MLP over [cos, sin] features, the model
    memorised the ~75 training integers of the first stage (train loss 1e-5)
    even after its frequencies had locked onto k/2, k/3, k/5. A bump
    exp(κ(cos θ − 1)) can only answer "is n·f near an integer?", so a head
    built from it generalises to every n in the same way. Divisibility by p is
    one bump at f = 1/p, and "prime" is "no bump fires": both are linear in
    the bumps.
    """

    def __init__(self, k: int, n_aux: int, f_min: float = 5e-4):
        super().__init__()
        # log-uniform random init on [f_min, 0.5]; no knowledge of primes
        u = torch.rand(k, dtype=torch.float64)
        self.freq = nn.Parameter(torch.exp(math.log(f_min) + u * (math.log(0.5) - math.log(f_min))))
        self.log_kappa = nn.Parameter(torch.full((k,), math.log(2.0)))
        self.aux = nn.Linear(k, n_aux)
        self.head = nn.Linear(k, 1)
        self.f_min = f_min
        # snapped clocks are frozen: their frequency gets no gradient
        self.register_buffer("frozen", torch.zeros(k, dtype=torch.bool))
        self.freq.register_hook(lambda g: g.masked_fill(self.frozen, 0.0))

    def bumps(self, n: torch.Tensor) -> torch.Tensor:
        ph = n.to(torch.float64)[:, None] * self.freq[None, :]
        ph = 2 * math.pi * (ph - torch.floor(ph))   # frac() keeps precision
        return torch.exp(self.log_kappa.exp() * (torch.cos(ph).float() - 1))

    def forward(self, n):
        b = self.bumps(n)
        return self.head(b).squeeze(1), self.aux(b)

    def penalty(self):
        return L1_READOUT * (self.aux.weight.abs().sum() + self.head.weight.abs().sum())

    @torch.no_grad()
    def snap(self, N: int, n_active: int) -> int:
        """Set clock i to exactly k/p, and freeze it, when all of these hold:
        - the 'divisible by p' head already works (balanced accuracy >= SNAP_MIN_ACC
          on the stage's training numbers; the test range is never looked at),
        - that head relies on clock i (|weight| >= SNAP_RELY x its largest),
        - clock i already stays within SNAP_TOL turns of k/p over [0, N].
        Snapping only completes precision the model has already shown it found.
        Without the accuracy condition an UNTRAINED model got 555 clocks snapped
        onto exact k/p by chance closeness, i.e. snapping manufactured them."""
        if N < SNAP_MIN_N:
            return 0
        (lo, hi), _, _ = split(N)
        acc = head_accuracy(self, max(lo, hi - 16384), hi, n_active)
        f = self.freq.detach().cpu().numpy()
        W = self.aux.weight.detach().abs().cpu().numpy()
        frozen = self.frozen.cpu().numpy()
        n_new = 0
        for j in range(n_active):
            if acc[j] < SNAP_MIN_ACC:
                continue
            p = int(AUX_PRIMES[j])
            for i in np.nonzero(W[j] >= SNAP_RELY * W[j].max())[0]:
                k = np.round(f[i] * p)
                if not frozen[i] and np.mod(k, p) != 0 and abs(f[i] - k / p) * N < SNAP_TOL:
                    self.freq[i] = k / p
                    self.frozen[i] = True
                    frozen[i] = True
                    n_new += 1
        return n_new

    @torch.no_grad()
    def recycle(self) -> int:
        """Give clocks that no head uses a fresh random frequency."""
        usage = self.aux.weight.abs().sum(0) + self.head.weight.abs()[0]
        dead = (usage < RECYCLE_FRAC * usage.max()) & ~self.frozen
        n = int(dead.sum())
        if n:
            u = torch.rand(n, dtype=torch.float64, device=self.freq.device)
            self.freq[dead] = torch.exp(math.log(self.f_min) + u * (math.log(0.5) - math.log(self.f_min)))
            self.log_kappa[dead] = math.log(2.0)
            self.aux.weight[:, dead] = 0.0
            self.head.weight[:, dead] = 0.0
        return n

    def after_stage(self, N: int, n_active: int) -> dict:
        out = {}
        if SNAP_CLOCKS and USE_AUX:
            out["snapped"] = self.snap(N, n_active)
            out["frozen_total"] = int(self.frozen.sum())
        if N <= RECYCLE_UNTIL:
            out["recycled"] = self.recycle()
        return out


def to_bits(n: torch.Tensor, n_bits: int) -> torch.Tensor:
    """(B,) ints → (B, n_bits, 2) one-hot bits, MSB first."""
    shifts = torch.arange(n_bits - 1, -1, -1, device=n.device)
    b = (n[:, None] >> shifts[None, :]) & 1
    return F.one_hot(b, 2).float()


class BitGRU(nn.Module):
    """Reads n bit by bit, MSB first, with the heads applied at every step.

    Per-prefix supervision: after t bits, the prefix is the integer
    m = n >> (n_bits − t), and the heads are trained on m. With labels only on
    the final state, the GRU memorised its training range and the
    divisibility heads for p ≥ 3 stayed near chance. Labelling every prefix
    means the same transition must be right at every step, and "carry
    m mod p forward" is the transition that achieves that.
    """

    def __init__(self, hidden: int, layers: int, n_aux: int, n_bits: int):
        super().__init__()
        self.n_bits = n_bits
        self.gru = nn.GRU(2, hidden, num_layers=layers, batch_first=True)
        self.aux = nn.Linear(hidden, n_aux)
        self.head = nn.Sequential(nn.Linear(hidden + n_aux, 256), nn.GELU(), nn.Linear(256, 1))
        self.register_buffer("shifts", torch.arange(n_bits - 1, -1, -1))

    def _heads(self, h):
        a = self.aux(h)
        return self.head(torch.cat([h, a], -1)).squeeze(-1), a

    def hidden(self, n):
        _, h = self.gru(to_bits(n, self.n_bits))
        return h[-1]

    def forward(self, n):                      # final step only (evaluation)
        return self._heads(self.hidden(n))

    def train_loss(self, n, mask, n_act):
        o, _ = self.gru(to_bits(n, self.n_bits))          # (B, L, H)
        logit, a = self._heads(o)
        pre = n[:, None] >> self.shifts[None, :]          # prefix integers (B, L)
        y, d = targets(pre.reshape(-1))
        y, d = y.view(pre.shape), d.view(*pre.shape, -1)
        w = (pre >= 2).float()
        loss = (F.binary_cross_entropy_with_logits(logit, y, reduction="none") * w).sum() / w.sum()
        if USE_AUX:
            la = F.binary_cross_entropy_with_logits(a, d, pos_weight=AUX_POS_W, reduction="none")
            loss = loss + ((la * mask).sum(-1) * w).sum() / w.sum() / max(n_act, 1)
        return loss

# %% [markdown]
# ## 4. Curriculum trainer and evaluation

# %%
AUX_POS_W = torch.clamp(AUX_P_T.float() - 1, max=50.0)


def oom_safe(fn, *args):
    """Run an evaluation; on CUDA OOM free the cache, halve EVAL_BATCH and retry."""
    global EVAL_BATCH
    while True:
        try:
            return fn(*args)
        except torch.cuda.OutOfMemoryError:
            if EVAL_BATCH <= 256:
                raise
            EVAL_BATCH //= 2
            torch.cuda.empty_cache()
            print(f"  CUDA OOM during evaluation; retrying with EVAL_BATCH={EVAL_BATCH}")


@torch.no_grad()
def predict_logits(model, lo, hi):
    model.eval()
    out = []
    for s in range(lo, hi, EVAL_BATCH):
        n = torch.arange(s, min(s + EVAL_BATCH, hi), device=DEVICE)
        out.append(model(n)[0].float().cpu())
    model.train()
    return torch.cat(out).numpy()


def best_threshold(logits, y):
    best_t, best_m = 0.0, -1.0
    for t in np.quantile(logits, np.linspace(0.5, 0.995, 200)):
        m = metrics(logits > t, y)["mcc"]
        if m > best_m:
            best_t, best_m = t, m
    return best_t


def evaluate(model, N):
    (_, _), (vlo, vhi), (tlo, thi) = split(N)
    t = best_threshold(predict_logits(model, vlo, vhi), IS_PRIME[vlo:vhi])
    lt = predict_logits(model, tlo, thi)
    y = IS_PRIME[tlo:thi]
    pred = lt > t
    res = metrics(pred, y)
    # hard composites: no small prime factor, so a small sieve can't catch them
    hard = (~y) & (SPF[tlo:thi] > hard_spf(N))
    res["hard_reject"] = float((~pred[hard]).mean()) if hard.any() else float("nan")
    res["n_hard"] = int(hard.sum())
    return res


@torch.no_grad()
def aux_accuracy(model, N, n_active, limit=200_000):
    """Balanced accuracy of each active divisibility head on the test range."""
    _, _, (tlo, thi) = split(N)
    return head_accuracy(model, tlo, min(thi, tlo + limit), n_active)


@torch.no_grad()
def head_accuracy(model, lo, hi, n_active):
    """Balanced accuracy of each active divisibility head on the integers [lo, hi)."""
    n_all = torch.arange(lo, hi, device=DEVICE)
    preds, divs = [], []
    model.eval()
    for s in range(0, len(n_all), EVAL_BATCH):      # chunked: one 200k pass OOMs the GRU
        n = n_all[s:s + EVAL_BATCH]
        _, a = model(n)
        _, d = targets(n)
        preds.append(a[:, :n_active] > 0)
        divs.append(d[:, :n_active].bool())
    model.train()
    pred, d = torch.cat(preds), torch.cat(divs)
    tpr = (pred & d).sum(0).float() / d.sum(0).clamp(min=1)
    tnr = (~pred & ~d).sum(0).float() / (~d).sum(0).clamp(min=1)
    return ((tpr + tnr) / 2).cpu().numpy()


def train_curriculum(model, name, key, param_groups_fn, stages=None, steps_by_n=None):
    stages, steps_by_n = stages or STAGES, steps_by_n or STEPS
    history = []
    t0 = time.time()
    for N in stages:
        (lo, hi), _, _ = split(N)
        n_act = n_active_aux(N)
        opt = torch.optim.AdamW(param_groups_fn(N), weight_decay=0.0)
        steps = steps_by_n[N]
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=[g["lr"] for g in opt.param_groups], total_steps=steps, pct_start=0.1)
        mask = torch.zeros(len(AUX_PRIMES), device=DEVICE)
        mask[:n_act] = 1.0
        t_stage = time.time()
        for step in range(steps):
            n = sample_batch(lo, hi, n_act, BATCH)
            if hasattr(model, "train_loss"):
                loss = model.train_loss(n, mask, n_act)
            else:
                y, d = targets(n)
                logit, a = model(n)
                loss = F.binary_cross_entropy_with_logits(logit, y)
                if USE_AUX:
                    la = F.binary_cross_entropy_with_logits(a, d, pos_weight=AUX_POS_W, reduction="none")
                    loss = loss + (la * mask).sum(1).mean() / max(n_act, 1)
            if hasattr(model, "penalty"):
                loss = loss + model.penalty()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            if step % max(steps // 5, 1) == 0 or step == steps - 1:
                print(f"  [{name}] N={N:>9,} step {step:>6}/{steps}  loss {loss.item():.4f}  "
                      f"({time.time() - t0:.0f}s)")
            if step == 50 and steps > 200:
                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()
                eta = (time.time() - t_stage) / 51 * steps / 60
                print(f"      ETA for this stage: about {eta:.0f} min")
            if PROGRESS_EVERY and step and step % PROGRESS_EVERY == 0 and step < steps - 1:
                a_ = oom_safe(aux_accuracy, model, N, n_act, 8192)
                print(f"      progress: divisibility heads ≥95% bal-acc {int((a_ >= 0.95).sum())}/{n_act}, "
                      f"mean {a_.mean():.3f}")
        # checkpoint BEFORE evaluating: an evaluation failure must not cost the training
        torch.save(model.state_dict(), f"{OUT_DIR}/phase5_{key}{RUN_SUFFIX}.pt")
        res = oom_safe(evaluate, model, N)
        acc = oom_safe(aux_accuracy, model, N, n_act)
        res.update({"N": N, "n_aux_active": n_act,
                    "aux_bal_acc_mean": float(acc.mean()),
                    "aux_primes_learned_95": int((acc >= 0.95).sum()),
                    "sieve_baselines": sieve_table(N),
                    "seconds": time.time() - t0})
        if hasattr(model, "after_stage"):          # TorusNet: snap / recycle for the next stage
            res.update(model.after_stage(N, n_act))
        history.append(res)
        RESULTS[key].append(res)
        flush_results()
        print(f"==> [{name}] N={N:,}  MCC {res['mcc']:.4f}  P {res['precision']:.3f}  "
              f"R {res['recall']:.3f}  hard-reject {res['hard_reject']:.3f}  "
              f"| aux heads ≥95% bal-acc: {res['aux_primes_learned_95']}/{n_act}")
        print("    sieve baselines:", {k: round(v, 3) for k, v in res["sieve_baselines"].items()})
        extra = {k: res[k] for k in ("snapped", "frozen_total", "recycled") if k in res}
        if extra:
            print("    clocks:", extra)
    return history

# %% [markdown]
# ## 5. Experiment 1: TorusNet (learnable frequencies)
#
# The frequency learning rate shrinks as `1/N`. At range `N`, phases can only
# tell apart frequencies that differ by more than about `1/N`, so small stages
# place frequencies roughly and large stages refine them (coarse to fine).

# %% [markdown]
# ### Did the frequencies land on k/p?
#
# A frequency is **locked** to prime `p` if it sits so close to some `k/p`
# that its phase drifts by less than 0.05 of a turn over the whole range:
# `min_k |f − k/p| · N < 0.05`. Random frequencies also lock by chance, with
# probability about `0.1·p/N` each, so compare against the **initial**
# frequencies, which are exactly that chance level.
#
# **Oracle ceiling.** A locked clock still answers through a *blurry* alarm (its
# bump fires on neighbouring residues too). To separate "which primes were
# found" from "how sharply they are read", we also score an oracle: a perfect
# sharp sieve over exactly the locked primes. That is the best MCC the readout
# could reach without finding any new prime; the gap to the achieved MCC is what
# sharper alarms (snapping) buy.

# %%
def lock_drift(freqs: np.ndarray, p: int, N: int) -> np.ndarray:
    """Drift in turns over [0, N] between f and the nearest k/p with k ≢ 0 (mod p).

    k ≡ 0 is excluded: f ≈ 0 (or any integer) would otherwise count as locked
    to every prime at once while carrying no information about any of them.
    """
    fp = freqs * p
    k = np.round(fp)
    return np.where(np.mod(k, p) == 0, np.inf, np.abs(fp - k) / p * N)


def locked_primes(freqs, N, tol=0.05, primes=None):
    primes = AUX_PRIMES if primes is None else primes
    return [int(p) for p in primes if (lock_drift(freqs, int(p), N) < tol).any()]


def oracle_sieve_mcc(locked, N):
    """MCC of a perfect sharp sieve over exactly the `locked` primes: the ceiling
    a flawless readout of the found clocks would reach (README, 'blurry alarms')."""
    _, _, (tlo, thi) = split(N)
    ns = np.arange(tlo, thi); y = IS_PRIME[tlo:thi]
    pred = ns >= 2
    for p in locked:
        pred &= (ns % p != 0) | (ns == p)
    return metrics(pred, y)["mcc"]


@torch.no_grad()
def head_tpr_tnr(model, lo, hi, n_active):
    """Per-head true-positive and true-negative rate on [lo, hi). A locked but
    'blurry' alarm shows up as TNR < 1: it also fires on non-multiples."""
    n_all = torch.arange(lo, hi, device=DEVICE)
    preds, divs = [], []
    model.eval()
    for s in range(0, len(n_all), EVAL_BATCH):
        n = n_all[s:s + EVAL_BATCH]
        _, a = model(n)
        _, d = targets(n)
        preds.append(a[:, :n_active] > 0)
        divs.append(d[:, :n_active].bool())
    model.train()
    pred, d = torch.cat(preds), torch.cat(divs)
    tpr = (pred & d).sum(0).float() / d.sum(0).clamp(min=1)
    tnr = (~pred & ~d).sum(0).float() / (~d).sum(0).clamp(min=1)
    return tpr.cpu().numpy(), tnr.cpu().numpy()


# %%
N_last = STAGES[-1]
need = AUX_PRIMES[AUX_PRIMES <= math.isqrt(N_last)]        # primes primality at N_last needs
(_, _), _, (TLO, THI) = split(N_last)
N_ACT_LAST = n_active_aux(N_last)

AGG = {"config": RESULTS["config"], "seeds": [], "by_N": {}}
last_hist = []

for seed in SEEDS:
    print(f"\n########################  SEED {seed}  ########################")
    RUN_SUFFIX = f"_{run_tag(seed)}"
    RESULTS_PATH = f"{OUT_DIR}/phase5_results{RUN_SUFFIX}.json"
    torch.manual_seed(seed); np.random.seed(seed)
    RESULTS["torus"] = []; RESULTS["seed"] = seed

    torus = TorusNet(K_FREQ, len(AUX_PRIMES)).to(DEVICE)
    f_init = torus.freq.detach().cpu().numpy().copy()

    def torus_groups(N, _t=torus):     # _t pins the current model (not the loop variable)
        return [
            {"params": [p for n_, p in _t.named_parameters() if n_ != "freq"], "lr": LR_NET},
            {"params": [_t.freq], "lr": LR_FREQ_SCALE / N},
        ]

    torus_hist = train_curriculum(torus, "Torus", "torus", torus_groups)
    last_hist = torus_hist

    # --- which primes were found, and the oracle ceiling ---
    f_final = torus.freq.detach().cpu().numpy()
    p0 = locked_primes(f_init, N_last, primes=need)
    primes_found = locked_primes(f_final, N_last, primes=need)
    oracle = oracle_sieve_mcc(primes_found, N_last)
    tpr, tnr = head_tpr_tnr(torus, TLO, THI, N_ACT_LAST)
    locked_idx = [j for j in range(N_ACT_LAST) if int(AUX_PRIMES[j]) in primes_found]
    n_blurry = int(sum(tnr[j] < 0.999 for j in locked_idx))   # locked head still firing on >0.1% of non-multiples
    mcc_final = torus_hist[-1]["mcc"]
    print(f"[seed {seed}] primes ≤ √N ({len(need)}) locked: init {len(p0)} → learned {len(primes_found)}"
          f" | achieved MCC {mcc_final:.4f}  oracle(locked) {oracle:.4f}"
          f" | blurry locked alarms {n_blurry}/{len(locked_idx)}")
    print("  missing:", [int(p) for p in need if p not in primes_found])

    # --- save arrays so every figure can be regenerated without re-training ---
    np.savez(f"{OUT_DIR}/phase5_torus_freqs{RUN_SUFFIX}.npz",
             f_init=f_init, f_final=f_final,
             frozen=torus.frozen.cpu().numpy(),
             log_kappa=torus.log_kappa.detach().cpu().numpy(),
             aux_primes=AUX_PRIMES[:N_ACT_LAST], aux_tpr=tpr, aux_tnr=tnr)

    RESULTS["torus_freqs"] = {
        "primes_needed": len(need), "locked_init": p0, "locked_learned": primes_found,
        "frozen_clocks": int(torus.frozen.sum()),
        "mcc_final": mcc_final, "oracle_mcc_locked": oracle,
        "n_blurry_locked": n_blurry, "n_locked": len(locked_idx),
    }
    flush_results()

    # --- per-seed figure ---
    best = np.min(np.stack([lock_drift(f_final, int(p), N_last) for p in need]), axis=0)
    best0 = np.min(np.stack([lock_drift(f_init, int(p), N_last) for p in need]), axis=0)
    best, best0 = np.minimum(best, 1e3), np.minimum(best0, 1e3)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    ax[0].hist(f_init, bins=200, alpha=.5, label="init"); ax[0].hist(f_final, bins=200, alpha=.6, label="learned")
    for p in [2, 3, 5, 7]:
        for k in range(1, p):
            if k / p <= 0.5:
                ax[0].axvline(k / p, color="k", lw=.5, ls=":")
    ax[0].set_xlabel("frequency f"); ax[0].set_title(f"learned frequencies, seed {seed} (dotted: k/p, p≤7)"); ax[0].legend()
    bins = np.linspace(-6, 3, 80)
    ax[1].hist(np.log10(best0 + 1e-9), bins=bins, alpha=.5, label="init")
    ax[1].hist(np.log10(best + 1e-9), bins=bins, alpha=.6, label="learned")
    ax[1].axvline(math.log10(0.05), color="r", ls="--", label="lock tolerance")
    ax[1].set_xlabel("log10 min_p,k |f − k/p|·N   (drift in turns, p ≤ √N)"); ax[1].set_title("phase lock"); ax[1].legend()
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/phase5_torus_freqs{RUN_SUFFIX}.png", dpi=120); plt.show()

    AGG["seeds"].append({
        "seed": seed, "mcc_by_N": {str(h["N"]): h["mcc"] for h in torus_hist},
        "hard_reject_by_N": {str(h["N"]): h["hard_reject"] for h in torus_hist},
        "aux95_by_N": {str(h["N"]): h["aux_primes_learned_95"] for h in torus_hist},
        "primes_found": len(primes_found), "primes_init": len(p0),
        "frozen_clocks": int(torus.frozen.sum()),
        "mcc_final": mcc_final, "oracle_mcc_locked": oracle,
        "n_blurry_locked": n_blurry, "n_locked": len(locked_idx),
    })

# --- aggregate across seeds: mean ± std, the paper's headline ---
import statistics


def _agg(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return {"mean": statistics.fmean(vals),
            "std": statistics.pstdev(vals) if len(vals) > 1 else 0.0,
            "min": min(vals), "max": max(vals), "n": len(vals)}


for N in STAGES:
    AGG["by_N"][str(N)] = {
        "mcc": _agg([s["mcc_by_N"].get(str(N)) for s in AGG["seeds"]]),
        "hard_reject": _agg([s["hard_reject_by_N"].get(str(N)) for s in AGG["seeds"]]),
        "aux95": _agg([s["aux95_by_N"].get(str(N)) for s in AGG["seeds"]]),
    }
AGG["summary"] = {
    "primes_found": _agg([s["primes_found"] for s in AGG["seeds"]]),
    "frozen_clocks": _agg([s["frozen_clocks"] for s in AGG["seeds"]]),
    "mcc_final": _agg([s["mcc_final"] for s in AGG["seeds"]]),
    "oracle_mcc_locked": _agg([s["oracle_mcc_locked"] for s in AGG["seeds"]]),
    "n_blurry_locked": _agg([s["n_blurry_locked"] for s in AGG["seeds"]]),
}
_agg_flags = run_tag("X").split("_", 1)                    # drop the per-seed part
AGG_PATH = f"{OUT_DIR}/phase5_aggregate{('_' + _agg_flags[1]) if len(_agg_flags) > 1 else ''}.json"
with open(AGG_PATH, "w") as fh:
    json.dump(AGG, fh, indent=2, default=float)
print("\nwrote", AGG_PATH)
_m = AGG["by_N"][str(N_last)]["mcc"]
if _m:
    print(f"headline: MCC at N={N_last:,} = {_m['mean']:.4f} ± {_m['std']:.4f}  (n={_m['n']} seeds)")

# keep the last seed's model and history for the sections below
torus_hist = last_hist

# %% [markdown]
# ## 6. Experiment 2: BitGRU (divisibility machines from raw bits)

# %%
gru_hist, gru_error = [], None
if RUN_GRU:
    try:
        gru = BitGRU(GRU_HIDDEN, GRU_LAYERS, len(AUX_PRIMES), N_BITS).to(DEVICE)
        gru_hist = train_curriculum(gru, "BitGRU", "gru", lambda N: [{"params": gru.parameters(), "lr": LR_GRU}],
                                    GRU_STAGES, GRU_STEPS)
    except Exception:
        # keep the notebook alive so the TorusNet results and plots are still saved
        gru_error = traceback.format_exc()
        print("BitGRU FAILED (TorusNet results are already saved):\n" + gru_error)
        RESULTS["gru_error"] = gru_error
        flush_results()

# %% [markdown]
# ### Is there a mod-p counter in the hidden state?
#
# A linear probe (logistic regression) reads `n mod p` from the final hidden
# state. Chance level is `1/p`. The probe is trained on one half of the test
# range and scored on the other. The PCA plot colours the hidden state by
# `n mod 3` and `n mod 7`.

# %%
@torch.no_grad()
def hidden_states(model, ns):
    n = torch.as_tensor(ns, device=DEVICE)
    model.eval()
    h = torch.cat([model.hidden(n[s:s + EVAL_BATCH]) for s in range(0, len(n), EVAL_BATCH)])
    model.train()
    return h


def probe_mod(h, ns, p, steps=300):
    y = torch.as_tensor(ns % p, device=DEVICE)
    half = len(ns) // 2
    lin = nn.Linear(h.shape[1], p).to(DEVICE)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-2)
    for _ in range(steps):
        loss = F.cross_entropy(lin(h[:half]), y[:half])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return float((lin(h[half:]).argmax(1) == y[half:]).float().mean())


probe = {}
if gru_hist:
    try:
        _, _, (tlo, thi) = split(GRU_STAGES[-1])
        rng = np.random.default_rng(0)
        ns_probe = rng.integers(tlo, thi, size=40_000)
        H = oom_safe(hidden_states, gru, ns_probe)
        for p in [3, 5, 7, 11, 13, 31, 97, 997]:
            # need many cycles in the range, or n mod p is just a linear function of n
            if (thi - tlo) >= 100 * p:
                probe[p] = probe_mod(H, ns_probe, p)
                print(f"probe n mod {p:>4}: acc {probe[p]:.3f}   (chance {1/p:.3f})")

        Hc = (H - H.mean(0)).cpu()
        U, S, V = torch.pca_lowrank(Hc, q=2)
        xy = (Hc @ V[:, :2]).numpy()
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))
        for a_, p in zip(ax, [3, 7]):
            sc = a_.scatter(xy[:4000, 0], xy[:4000, 1], c=ns_probe[:4000] % p, cmap="tab10", s=3)
            a_.set_title(f"BitGRU final hidden state, PCA, coloured by n mod {p}")
            plt.colorbar(sc, ax=a_)
        plt.tight_layout(); plt.savefig(f"{OUT_DIR}/phase5_gru_pca.png", dpi=120); plt.show()
    except Exception:
        gru_error = traceback.format_exc()
        print("BitGRU probe FAILED (training results are already saved):\n" + gru_error)
        RESULTS["gru_error"] = gru_error
        flush_results()

# %% [markdown]
# ## 7. Summary

# %%
def row(h):
    return (f"| {h['N']:>9,} | {h['mcc']:.4f} | {h['precision']:.3f} | {h['recall']:.3f} | "
            f"{h['hard_reject']:.3f} | {h['aux_primes_learned_95']}/{h['n_aux_active']} | "
            + ", ".join(f"{k} {v:.3f}" for k, v in h["sieve_baselines"].items()) + " |")


header = ("| N | MCC | precision | recall | hard-reject | aux heads ≥95% | sieve baselines (same test range) |\n"
          "|---|---|---|---|---|---|---|")
for name, hist in [("TorusNet", torus_hist), ("BitGRU", gru_hist)]:
    if not hist:
        print(f"\n### {name}: no results")
        continue
    print(f"\n### {name}  (USE_AUX={USE_AUX})\n" + header)
    for h in hist:
        print(row(h))

# TorusNet across seeds: the number the paper reports (mean ± std).
if AGG["seeds"]:
    def _cell(d, fmt="{:.4f}"):
        return "—" if not d else (fmt.format(d["mean"]) + (f" ± {fmt.format(d['std'])}" if d["n"] > 1 else ""))
    print(f"\n### TorusNet across {len(AGG['seeds'])} seeds (mean ± std)\n"
          "| N | MCC | hard-reject | aux heads ≥95% |\n|---|---|---|---|")
    for N in STAGES:
        a = AGG["by_N"][str(N)]
        print(f"| {N:>9,} | {_cell(a['mcc'])} | {_cell(a['hard_reject'], '{:.3f}')} | {_cell(a['aux95'], '{:.1f}')} |")
    s = AGG["summary"]
    if s["oracle_mcc_locked"] and s["mcc_final"]:
        print(f"\noracle (sharp sieve over locked primes) MCC {_cell(s['oracle_mcc_locked'])}"
              f"  vs achieved MCC {_cell(s['mcc_final'])}"
              f"  | primes found {_cell(s['primes_found'], '{:.1f}')}"
              f"  blurry locked alarms {_cell(s['n_blurry_locked'], '{:.1f}')}")

RESULTS["gru_probe_mod_p"] = {str(k): v for k, v in probe.items()}
flush_results()
print("\nwrote", RESULTS_PATH, "and", AGG_PATH)
if gru_error:
    print("\n!! BitGRU FAILED, see the traceback above. The TorusNet results above are still valid.")
