# Neural Primality

**What depth does a frozen neural network need to decide PRIMES?**

A capstone study. The deliverable is a network with **frozen weights** whose
forward pass is an exact, polynomial-time primality decider — together with the
theoretical and empirical reason that no *fixed-depth* network can be one.

---

## The claim

Primality detection framed as pattern recognition is a dead end, and the
literature shows it:

- Kolpakov & Rocke, [*Machine Learning of the Prime Distribution*](https://arxiv.org/abs/2403.12588)
  (PLOS ONE 2024) argue via Kolmogorov complexity that the prime indicator
  sequence is asymptotically algorithmically random. Their XGBoost on 24-bit
  integers reached a **2.2% true positive rate**, falling as bit-length grew.
- [Sparse-encoding ResNet+Transformer](https://arxiv.org/html/2402.03363v2)
  reports 99.4% prime recall over 10⁶–3×10⁶ — at **27% precision**.
- Shultz, *A Compositional Neural-network Solution to Prime-number Testing*,
  found that divisibility knowledge must be **built in**; it is not learned
  from examples.

Reframed as a **circuit-complexity** question, the problem is well-posed:

1. A frozen network *is* a circuit. PRIMES ∈ P (AKS), so a polynomial-size,
   polynomial-depth circuit for primality exists.
2. But a fixed-depth, log-precision transformer or MLP lies in uniform **TC⁰**
   ([Merrill & Sabharwal](https://arxiv.org/abs/2207.00729)). PRIMES is not
   known to be in TC⁰ — nor even in NC, since general modular exponentiation
   has no known NC algorithm. **So no fixed-depth frozen network is an exact
   decider at unbounded bit-length unless a major open problem falls.** That is
   why the papers above plateau: a complexity barrier, not bad engineering.
3. A single modular multiplication *is* in uniform TC⁰ (Hesse;
   Allender–Barrington). So Miller–Rabin is a constant-depth block **looped
   O(k) times** for a k-bit input.

**Depth is the missing resource, not width, data, or architecture.**

---

## Results so far

### The baseline the literature omits

Prime density near 10⁶ is 1/ln(10⁶) ≈ 7.2%. Measured over `[10⁶, 1.2×10⁶)`:

| baseline | accuracy | precision | recall | MCC |
|---|---|---|---|---|
| always_composite | 0.9278 | 0.000 | 0.000 | 0.000 |
| odd_only | 0.5722 | 0.144 | 1.000 | 0.279 |
| **trial_div_50** | 0.9335 | **0.521** | **1.000** | 0.695 |
| **trial_div_1e3** | 0.9989 | **0.985** | **1.000** | 0.992 |
| fermat_base2 | 0.9999 | 0.998 | 1.000 | 0.999 |
| miller_rabin_exact | 1.0000 | 1.000 | 1.000 | 1.000 |

Ten modulo operations reach 52% precision at 100% recall — roughly double the
published deep model's precision. Trial division below 1000 reaches MCC 0.992.
Any neural result must be reported against this table.

### The frozen decider

`MillerRabinLoopNet` compiles deterministic Miller–Rabin into frozen weights
built only from **frozen linear maps**, **threshold gates** (`Heaviside`, the
defining gate of TC⁰), and **binary gating**.

- **30 frozen parameters**, zero trainable. Depth does the work, not width.
- **Exact**, not approximate: 0 disagreements with `sympy` on exhaustive
  ranges, on 64-bit random samples, and on the full adversarial suite —
  Carmichael numbers, base-2 strong pseudoprimes, RSA-shaped semiprimes,
  2⁶¹−1, and 18446744073709551557.
- One weight set serves any bit-length; increasing `bits` unrolls the loops
  further **without adding parameters**.

### The fixed-depth barrier, measured

An 808k-parameter MLP on binary encoding, trained on balanced 30-bit data
(`experiments/mlp_binary_30.json`):

| method | accuracy | precision | recall | MCC |
|---|---|---|---|---|
| MLP (808,449 params) | 0.6846 | 0.679 | 0.700 | **0.370** |
| trial_div_50 (10 mod ops) | 0.9497 | 0.909 | 1.000 | **0.904** |
| trial_div_1e3 | 0.9819 | 0.965 | 1.000 | **0.964** |
| MillerRabinLoopNet (30 frozen params) | 1.0000 | 1.000 | 1.000 | **1.000** |

Three things fall out, all predicted:

**1. It loses badly to trial division.** 808,449 trained parameters score MCC
0.370; ten modulo operations score 0.904.

**2. It is at chance on every adversarial set** — where a sieve cannot help:

| set | accuracy | MCC |
|---|---|---|
| carmichael | 0.5116 | 0.025 |
| strong_pseudoprimes_2 | 0.4853 | −0.030 |
| hard_composites | 0.4920 | −0.018 |
| large_semiprimes | 0.4950 | −0.011 |

**3. It memorises rather than generalises.** Test MCC *peaks at epoch 0*
(0.599) and decays to 0.370 while training loss falls 0.47 → 0.11.
Extrapolation to unseen bit-lengths decays monotonically: 0.370 (30-bit,
in-distribution) → 0.358 (32) → 0.324 (34) → 0.322 (38).

**4. The model is learning a sieve — shown, not asserted.** Rerunning with the
`residues` encoding, which hands the model `n mod p` for the first 64 primes so
that a wheel sieve becomes a *linear readout*
(`experiments/mlp_residues_30.json`):

| set | binary enc. MCC | residues enc. MCC |
|---|---|---|
| in-distribution | 0.370 | **0.812** |
| carmichael | 0.025 | **0.686** |
| strong_pseudoprimes_2 | −0.030 | 0.122 |
| **hard_composites** | −0.018 | **−0.007** |
| **large_semiprimes** | −0.011 | **−0.022** |

Handing over the sieve lifts in-distribution MCC from 0.370 to 0.812 — still
below `trial_div_50`'s 0.904 — and lifts Carmichael detection to 0.686,
*precisely because Carmichael numbers have small factors* (561 = 3·11·17). On
`hard_composites` and `large_semiprimes`, where no small factor exists, it
stays at **exactly chance**. The model's competence tracks the sieve's
competence, set for set. Accuracy here measures the encoding, not the model.

The contrast is the whole thesis in one line: **808,449 trained parameters at
fixed depth reach MCC 0.370; 30 frozen parameters at O(k) depth reach 1.000.**

### The classifier feature ladder

`python -m primenet.classify` answers "as accurately as possible" directly, and
reports *what produced* the accuracy. The same models are trained on
progressively more number-theoretic input, on balanced 30-bit data
(100k train / 20k test).

Best MCC across the three models per feature set
(`experiments/classifier_ladder_30.json`):

| features | best MCC | **hard_composites** | **strong_pseudoprimes_2** |
|---|---|---|---|
| binary | 0.591 | +0.036 | −0.077 |
| binary+residues256 | 0.759 | +0.023 | +0.174 |
| binary+div16 | 0.913 | +0.023 | +0.250 |
| binary+div64 | 0.949 | +0.011 | +0.763 |
| binary+div256 | 0.959 | +0.005 | +0.971 |
| binary+div1024 | **0.976** | −0.019 | +1.000 |
| *baseline* `trial_div_1e4` | *0.988* | *+0.000* | *+1.000* |
| binary+div256+**fermat** | **1.000** | **+1.000** | **+0.122** |
| **MillerRabinLoopNet** | **1.000** | **+1.000** | **+1.000** |

Four findings, in order of how much they matter:

**1. No learned model beats plain trial division.** The best honest learned
result is 0.976 (`div1024`); dividing by the primes under 10⁴ scores 0.988.
Every learned row is below the arithmetic baseline.

**2. Accuracy is bought entirely with sieve features.** MCC climbs 0.59 → 0.98
as more divisibility indicators are handed over, while `hard_composites` —
products of two primes above 10⁴, so no small factor exists — **never leaves
zero**. Every point of accuracy comes from small-prime divisibility, and none
from the model learning primality. That column is the control the literature
omits.

**3. Handing over a real primality test gets 100% — and proves the point.**
Add one Fermat base-2 witness bit and all three models hit MCC **1.000**,
instantly. But that bit *is* a primality algorithm; the model contributed
nothing. This is what "as accurately as possible" looks like when the accuracy
is borrowed.

**4. The strongest feature made the model *worse* where that feature is
wrong.** The `+fermat` models score 1.000 overall but collapse to **+0.122** on
base-2 strong pseudoprimes — composites built specifically to pass a base-2
test. The same models *without* the Fermat bit score +0.971 there. Given a
feature that is usually right, the model learned to trust it and discarded the
sieve features that would have caught these. A 100% headline score concealed a
total failure on the one set designed to probe it.

**The only classifier correct on every adversarial set is the frozen
30-parameter network.** Every learned model, including the one scoring a
perfect 1.000 on the test set, fails somewhere.

Note also that plain logistic regression beats both MLPs on raw binary encoding
(0.591 vs 0.370/0.388). There is no depth-free representation of primality for
the extra capacity to exploit, so the additional parameters only supply more
room to memorise.

---

### The trained network — the 2×2 completed

The deliverable above was *constructed*. It is now also **learned**, and the
learned version is exact too.

| level | question | result |
|---|---|---|
| **0** | can SGD find the constructed weights? | **yes** — 3/5 seeds recover them exactly |
| **1a** | learn all of `(a·b) mod m` in one pass? | **no** — at chance even with a fixed 8-bit modulus |
| **1b** | learn the shallow inner-loop block? | **yes** — ε = 0, **0 wrong of 2,796,159** exhaustively |
| **compose** | does it survive 352 chained calls? | **yes** — MCC 1.000, **0 / 256** disagreements |

|  | constructed | **trained** |
|---|---|---|
| **fixed depth** | n/a (TC⁰ forbids it) | fails — MCC 0.370 |
| **looped, depth ∝ k** | exact — MCC 1.000 | **exact — MCC 1.000** |

**A learned neural block, invoked 352 times in sequence, is an exact primality
decider.** The 1a-vs-1b contrast is the thesis restated with the arithmetic
supplied by gradient descent: *a network asked to be deep in one step fails; a
shallow network looped many times succeeds.*

#### Breaking the ceiling — per-digit blocks

The 16-bit failure below was diagnosed as **carry propagation across limbs**,
not primality. The fix follows the project's own thesis: when something needs
depth, add **another loop**, don't widen the block. So the learned unit shrank
from a whole modular addition to a **single digit position**:

```
add: (digit_a, digit_b, carry_in)  -> (digit_out, carry_out)
sub: (digit_a, digit_b, borrow_in) -> (digit_out, borrow_out)
```

That domain is only **131,072 cases**, small enough to train on *all* of it and
**verify on all of it**. Both blocks reach **0 wrong out of 131,072** —
exactness as a counted fact, not a sampled estimate.

And because a block never sees a whole number, **one trained pair works at every
bit-length**. Scaling costs loop iterations, not retraining:

| bits | limbs | bases | tested | **wrong** |
|---|---|---|---|---|
| 8 | 2 | 1 | 1,000 random | **0** |
| 12 | 3 | 2 | 1,000 random | **0** |
| 16 | 3 | 2 | 1,000 random | **0** |
| 24 | 4 | 3 | 1,000 random | **0** |
| **32** | **5** | **3** | **600 random** | **0** |

At 32-bit the adversarial suite is also clean — the sets where *every* learned
classifier in the feature ladder scored at chance:

| adversarial set | tested | wrong |
|---|---|---|
| Carmichael numbers | 86 | **0** |
| base-2 strong pseudoprimes | 68 | **0** |
| hard composites (no factor < 10⁴) | 400 | **0** |
| large semiprimes | 400 | **0** |

**A learned network, exact from 8 to 32 bits — a 4× extension of the previous
ceiling — from one pair of blocks trained once.** The earlier 16-bit collapse
(MCC 0.168) becomes MCC 1.000 purely by restructuring *where* the depth goes.

#### The earlier ceiling, and why it happened

The 16-bit run is the real scaling test: multi-limb operands reintroduce the
carry chain the single-limb 8-bit block avoided. It **fails**, and how it fails
is the most instructive result here.

| | 8-bit (1 limb) | 16-bit (3 limbs) |
|---|---|---|
| block ε, sampled | **0.000** | 0.165 |
| block exhaustive exact-match | **1.000** (0/2,796,159 wrong) | 0.767 |
| block calls per decision (M) | 352 | 797 |
| **composed accuracy** | **1.000** | 0.855 |
| **composed MCC** | **1.000** | **0.168** |
| composed recall | 1.000 | **0.170** |

**A composed model at 85.5% accuracy and MCC 0.168.** It answers "not prime"
for almost everything — recall 0.170 — and still scores 85% accuracy, because
most numbers are composite. This is the project's own thesis about accuracy,
reproduced by its own model: *the accuracy number is meaningless and the MCC
tells the truth.*

**Errors do not compound independently.** Naive `(1−ε)^M` with ε = 0.165 and
M = 797 predicts **0.000000**; measured accuracy is **0.855**. The prediction is
wrong because Miller–Rabin is asymmetric — a corrupted intermediate value is
almost never equal to 1 or n−1, so a corrupted run says "composite", which is
right most of the time by luck. Errors get absorbed into the majority class
rather than accumulating. Worth stating plainly, since the naive compounding
model is the one everybody reaches for first (this project included).

So: the learned route is **exact at 8-bit and breaks at 16-bit**, and the
obstacle is specifically the multi-limb carry chain, not primality.

```bash
python -m primenet.recover     --sweep-temperature      # level 0
python -m primenet.train_block --bits 8 --limb-bits 8   # level 1b
python -m primenet.compose     --bits 8 --bases 2       # compose + verify
```

## Documentation

Full walkthrough with a glossary of every term, all results explained, and the
remaining work: **[DOCUMENTATION.md](DOCUMENTATION.md)**.

## Install and run

```bash
pip install -e ".[dev]"
pytest tests/ -q                       # 45 tests
```

Verify the frozen decider:

```bash
python -m primenet.verify --exhaustive --limit 100000
python -m primenet.verify --random --bits 64 --n 10000
python -m primenet.verify --adversarial
```

Reproduce the barrier experiment:

```bash
python -m primenet.train --model mlp         --encoding binary   --bits 30
python -m primenet.train --model transformer --encoding residues --bits 30
```

### Performance note

Throughput is dominated by sequential depth, not batch size, and saturates
around **50 numbers/s at 64 bits** on one GPU. The exhaustive check below 10⁶
(20-bit inputs) is far cheaper and runs in minutes; a 10⁷-number 64-bit sweep
is an overnight cluster job as written.

The identified fix is to replace the O(k)-iteration double-and-add
`mod_mul` with a genuinely constant-depth block: outer-product limb
multiplication plus **Montgomery reduction**, with `m' = -m⁻¹ mod 2^w` from 5
Newton steps and `R² mod m` from 2Lw modular doublings — both computed *inside*
the network, so no host-side division is needed. Estimated 6–15×. This is
future work; the current implementation is correct, just not yet fast.

---

## Layout

```
src/primenet/
  baselines.py      reference algorithms + the baseline table
  data.py           sieves, samplers, adversarial suite
  encodings.py      binary / digits / residues / sparse
  models/
    loopnet.py      >>> the deliverable: frozen exact decider <<<
    fixeddepth.py   MLP / ResNet / transformer (the barrier track)
  verify.py         exactness harness
  train.py          the barrier experiment
tests/              45 tests
phase4/             the learned-arithmetic track (GPU; see phase4/README.md)
```

## Honest scoping

Two steps run on the host rather than inside the network: writing
`n − 1 = d·2^r` (a bit-shift, effectively input encoding) and a small-prime
pre-pass over the witness bases. Both are stated plainly in `loopnet.py` and
should be stated in the write-up. The O(k) sequential modular exponentiation —
the part that carries the complexity — is entirely inside the network.

Anticipated objection: *"isn't this just hand-coding an algorithm as a
network?"* Yes — and the TC⁰ argument says that is the **only** route to an
exact polynomial-time decider. The barrier track measures what happens when you
refuse to, and Phase 4 measures how much of the arithmetic can be *learned*
rather than compiled.

**Phase 4 is built and ready to run** — see [phase4/](phase4/). It trains a
transformer on `(a × b) mod n` with a variable modulus, loops that learned
block in square-and-multiply the way `loopnet.py` loops its compiled one, and
scores the resulting primality decisions against this same baseline table and
adversarial suite. Results are not in yet; the numbers go here when they are.
