# Neural Primality — Complete Documentation

End-to-end walkthrough of the project: what the problem is, what every term
means, what was built, what the results say, how to run it, and what is left.

Written to be readable without prior background. If a word looks like jargon,
it is defined in [Section 2 — Glossary](#2-glossary).

---

## Table of contents

1. [The problem, in plain words](#1-the-problem-in-plain-words)
2. [Glossary](#2-glossary)
3. [What was built](#3-what-was-built)
4. [Results](#4-results)
5. [How to run everything](#5-how-to-run-everything)
6. [What is left to do](#6-what-is-left-to-do)
7. [Likely questions, and how to answer them](#7-likely-questions-and-how-to-answer-them)
8. [References](#8-references)

---

## 1. The problem, in plain words

### 1.1 The task

Build a neural network that looks at a whole number and says **"prime"** or
**"not prime"**, as accurately as possible. Train it, freeze it, hand it over.

### 1.2 Why the obvious approach fails

Two reasons, and both are worth stating up front because both will be asked.

**Reason one: the problem is already solved, perfectly.** Mathematicians have
exact primality tests. **Miller–Rabin** with the right settings is correct on
every number below 3.3 × 10²⁴, in well under a millisecond. **AKS** (2002)
proved primality can always be decided in polynomial time. So "as accurately as
possible" already has a known answer: **100%**. A neural network cannot beat
that; the interesting question is what it can *reveal*.

**Reason two: there is a proof that the naive version cannot work.** Kolpakov &
Rocke (2024) showed that the sequence of primes, written as a string of bits, is
essentially **algorithmically random** — it has no compressible pattern to
learn. Their gradient-boosted model on 24-bit numbers achieved a **2.2% true
positive rate**, and it got *worse* as numbers grew. Not a tuning failure; a
mathematical one.

### 1.3 The reframing that makes it a real project

Your prof's phrasing — *train a network, freeze the weights, give us that* — is
secretly a **computer science theory** question, and that is what rescues it.

A neural network with frozen weights is just a fixed circuit: numbers in, number
out. So the question becomes *what kind of circuit is a primality test?*

1. Primality is in **P** (solvable in polynomial time), so a reasonably sized
   circuit for it **does exist**. The task is possible.
2. **But** an ordinary fixed-depth network — a standard MLP or transformer —
   belongs to a very weak class called **TC⁰**. Primality is not known to be in
   TC⁰, or even in the broader class **NC**. So an ordinary network provably
   *cannot* do this job exactly, unless someone resolves a famous open problem.
3. The fix is **depth**. One modular multiplication *is* a TC⁰ operation. So
   Miller–Rabin is that one small operation **repeated k times** for a k-digit
   number.

**The thesis in one sentence: primality needs depth, not size.** Not more
neurons, not more data, not a better architecture — more sequential steps.

---

## 2. Glossary

### 2.1 Number theory

| Term | Meaning |
|---|---|
| **Prime** | A whole number > 1 divisible only by 1 and itself (2, 3, 5, 7, 11, …). |
| **Composite** | A whole number > 1 that is not prime; it has smaller factors. |
| **Factor / divisor** | A number that divides evenly, with no remainder. |
| **Semiprime** | A composite that is exactly two primes multiplied (e.g. 15 = 3 × 5). Used here with two *large* primes, so it has no small factors. |
| **Sieve** | Finding primes by crossing out multiples of 2, then 3, then 5… An idea from ancient Greece (Sieve of Eratosthenes). |
| **Trial division** | Checking primality by dividing by 2, 3, 5, 7, … Simple and exact, but the work doubles every time the number gets one digit longer — impossibly slow for big numbers. |
| **Modulo (`mod`)** | The remainder after division. `17 mod 5 = 2`. `n mod p == 0` means "p divides n". |
| **Fermat test** | A fast check: if `2^(n−1) mod n ≠ 1`, then n is definitely composite. Fast, but it can be fooled. |
| **Carmichael number** | A composite that fools the Fermat test **for every base**. The smallest is 561 = 3 × 11 × 17. These are why the Fermat test alone is not enough. |
| **Strong pseudoprime (base 2)** | A composite that fools the *stronger* Miller–Rabin test at base 2. Smallest is 2047. Used here as an adversarial set. |
| **Miller–Rabin** | The industry-standard primality test. Fooled by no number below 3.3 × 10²⁴ when a fixed list of "bases" is used. **This is the algorithm built into the frozen network.** |
| **AKS** | The 2002 proof that primality is decidable in polynomial time, always. Important in theory, slow in practice. |
| **Modular exponentiation** | Computing `a^b mod m`. The expensive core of Miller–Rabin, and the reason depth is needed — it is a chain of squarings that *must* happen one after another. |

### 2.2 Machine learning

| Term | Meaning |
|---|---|
| **Classifier** | A model that sorts inputs into categories. Here: prime / not prime. |
| **Features** | The numbers actually fed to the model. Choosing them is a design decision, and in this project it turns out to be **the** decision. |
| **Encoding** | How a number is turned into features — its binary digits, its decimal digits, its remainders, etc. |
| **Training / fitting** | Adjusting the model's internal values so it gets more answers right on example data. |
| **Frozen weights** | Training is finished; the internal values never change again. The model is now a fixed function. |
| **Balanced data** | A test set that is 50% prime, 50% composite. Makes scores comparable across number sizes. |
| **Natural density** | The real-world proportion. Near a million, only ~7.2% of numbers are prime. |
| **Baseline** | The dumb comparison you must beat to claim anything. Skipping baselines is the central flaw in the published papers. |
| **Overfitting** | Memorising the training examples instead of learning a rule. Shows up as training score improving while test score gets *worse*. |
| **Extrapolation** | Testing on inputs bigger than anything seen in training. The real test of whether a rule was learned. |
| **Adversarial set** | Examples chosen specifically to defeat a suspected shortcut. |

### 2.3 The scoring metrics — read this part

Four numbers get reported. They measure different things.

- **Accuracy** — fraction correct. **Misleading here.** Near a million, only
  7.2% of numbers are prime, so a program that says *"nothing is ever prime"*
  scores **92.8% accuracy** while being completely useless.

- **Precision** — of the things you *called* prime, what fraction really were?
  Low precision = lots of false alarms.

- **Recall** — of the things that really *are* prime, what fraction did you
  catch? Low recall = you missed real primes.

  Precision and recall trade off. Guessing "prime" for everything gives 100%
  recall and terrible precision — which is exactly what a sieve does.

- **MCC (Matthews Correlation Coefficient)** — **the honest one, used
  throughout.** A single score from −1 to +1:

  | MCC | meaning |
  |---|---|
  | **+1.0** | perfect |
  | **0.0** | no better than random guessing |
  | **negative** | worse than guessing |

  MCC is used because it cannot be gamed by the class imbalance. That
  "nothing is ever prime" program scores 92.8% accuracy but **MCC = 0.0** — the
  correct verdict. **Whenever you see MCC, read it as: how much better than
  random guessing is this, really?**

### 2.4 Complexity theory

| Term | Meaning |
|---|---|
| **Circuit** | A fixed network of simple operations. A frozen neural network *is* one. |
| **Depth** | How many steps happen one after another. The longest chain from input to output. |
| **Width / size** | How much happens in parallel — roughly, the number of neurons. |
| **Polynomial time** | Runtime grows manageably with input length (like k², k³). The practical definition of "efficient". |
| **P** | Problems solvable in polynomial time. Primality is in P (AKS). |
| **NC** | Problems solvable *very fast in parallel* — tiny depth, lots of width. Primality is **not known** to be in NC. |
| **TC⁰** | Very restricted: **constant** depth, threshold gates. **A fixed-depth transformer or MLP lives here.** Primality is **not known** to be in TC⁰. |
| **Threshold gate** | A neuron that outputs 1 if its input crosses a cutoff, else 0. The defining building block of TC⁰. |

**Why this matters, in one line:** a normal neural network is stuck in TC⁰;
primality is believed to be outside TC⁰; therefore a normal neural network
provably cannot do this — and no amount of data or neurons changes that.

### 2.5 Project-specific terms

| Term | Meaning |
|---|---|
| **Limb** | A chunk of a big number. A 64-bit number is stored as four 16-bit limbs, because a single neuron cannot hold a 64-bit integer exactly. |
| **Guard limb** | A spare limb kept at zero, used to detect when a subtraction went negative. |
| **Carry / borrow propagation** | Handling the "carry the 1" step of long addition, across limbs. |
| **LoopNet** | Our frozen network. Same weights applied over and over, so depth grows with the number's size while the parameter count stays fixed. |
| **Feature ladder** | The core experiment: give models progressively stronger hints and watch what the score does. |

---

## 3. What was built

```
src/primenet/
  baselines.py      the honest comparisons + exact reference implementation
  data.py           number generation, sieves, adversarial sets
  encodings.py      ways of turning a number into features
  classify.py       the feature-ladder classifier benchmark
  train.py          the fixed-depth barrier experiment
  verify.py         exactness checker for the frozen network
  models/
    loopnet.py      >>> THE DELIVERABLE: the frozen exact network <<<
    fixeddepth.py   ordinary MLP / ResNet / transformer
tests/              58 tests

track_a_classifiers/      Track A results, plus the 1M train / 1M test run
track_b_looped_network/   Track B results, plus the transformer side experiment
track_c_torusnet/         Track C: the learned sieve (Kaggle notebook)
failure_analysis/         the failure analysis program and its results
```

Each of those folders has its own README listing which `primenet` modules it
uses and which saved result backs which table or figure in the report.

### 3.1 `baselines.py` — the comparisons

Exact implementations of trial division, the Fermat test, and Miller–Rabin,
plus `classification_metrics` (accuracy/precision/recall/MCC).

`is_prime()` here is the **ground truth** for the whole project, and it is
cross-checked against the independent `sympy` library — so the network is never
graded against the same code it implements.

### 3.2 `data.py` — the numbers, especially the nasty ones

Generates training and test sets, and builds the **adversarial suite**, which is
the most important idea in the project:

| set | what it is | why it exists |
|---|---|---|
| `carmichael` | composites fooling the Fermat test | breaks anything relying on Fermat |
| `strong_pseudoprimes_2` | composites fooling Miller–Rabin base 2 | breaks single-base tests |
| **`hard_composites`** | two primes above 10 000 multiplied | **no small factors — breaks any sieve** |
| `large_semiprimes` | two similar-sized primes multiplied | RSA-shaped numbers |

`hard_composites` is the key. A model that has secretly learned "check
divisibility by small primes" scores **zero** on it while still looking good
everywhere else. **This is the control the published papers do not run.**

### 3.3 `models/loopnet.py` — the deliverable

Miller–Rabin compiled into frozen network weights, built from only three things:

- **frozen linear layers** (fixed weight matrices),
- **threshold gates** (the TC⁰ building block),
- **binary gating** (choosing between two values — standard in LSTMs).

Properties:

- **30 frozen parameters. Zero trainable.**
- **Exact** — not 99.9%. Verified against `sympy` with **zero disagreements**.
- **One weight set works for any number size.** Bigger numbers just loop more.
  Depth grows; parameter count does not.

### 3.4 `models/fixeddepth.py` + `train.py` — the barrier experiment

Ordinary networks, trained properly, to demonstrate the ceiling — and to check
mechanistically *what* they learn, rather than just asserting it.

### 3.5 `classify.py` — the feature ladder

The main experiment. Same models, progressively stronger hints:

| rung | hint given |
|---|---|
| `binary` | just the number's bits |
| `+div16 / 64 / 256 / 1024` | "is it divisible by the first N primes?" |
| `+residues256` | the actual remainders `n mod p` |
| `+fermat` | a real Fermat primality test result |

### 3.6 `verify.py` and `tests/`

`verify.py` checks **exactness** — every input must match, zero tolerance.
58 tests cover carry/borrow arithmetic, modular arithmetic against Python's own
`pow()`, feature-builder overflow boundaries, and end-to-end correctness.

---

## 4. Results

### 4.1 The baseline nobody ran

Measured over 200 000 consecutive numbers starting at 1 000 000:

| method | accuracy | precision | recall | MCC |
|---|---|---|---|---|
| "nothing is prime" | 0.9278 | 0.000 | 0.000 | **0.000** |
| **divide by primes < 50** | 0.9335 | **0.521** | 1.000 | 0.695 |
| **divide by primes < 1000** | 0.9989 | **0.985** | 1.000 | 0.992 |
| Miller–Rabin (exact) | 1.0000 | 1.000 | 1.000 | 1.000 |

The published deep-learning result reports **99.4% recall at 27% precision**.
**Ten modulo operations beat it** (52% precision at 100% recall). Nobody
checked.

### 4.2 An ordinary network loses to arithmetic

808 449-parameter MLP, trained on balanced 30-bit numbers:

| method | MCC |
|---|---|
| MLP (808 449 trained parameters) | **0.370** |
| divide by primes < 50 (10 operations) | **0.904** |
| divide by primes < 1000 | **0.964** |
| **LoopNet (30 frozen parameters)** | **1.000** |

It also **overfits**: test score *peaks at epoch 0* and decays as training loss
falls — it is memorising, not learning. And it **degrades on extrapolation**:
0.370 → 0.358 → 0.324 → 0.322 as numbers grow.

### 4.3 The feature ladder — the main result

| hint given | best MCC | on `hard_composites` | on `strong_pseudoprimes_2` |
|---|---|---|---|
| just the bits | 0.591 | **+0.036** | −0.077 |
| + remainders (256 primes) | 0.759 | **+0.023** | +0.174 |
| + divisibility (16 primes) | 0.913 | **+0.023** | +0.250 |
| + divisibility (64) | 0.949 | **+0.011** | +0.763 |
| + divisibility (256) | 0.959 | **+0.005** | +0.971 |
| + divisibility (1024) | **0.976** | **−0.019** | +1.000 |
| *no AI: divide by primes < 10⁴* | *0.988* | *0.000* | *+1.000* |
| + **a real Fermat test** | **1.000** | **+1.000** | **+0.122** |
| **LoopNet (frozen, 30 params)** | **1.000** | **+1.000** | **+1.000** |

**Four findings:**

**1. No trained model ever beat plain division.** Best learned score 0.976;
dividing by primes under 10 000 scores 0.988.

**2. All the accuracy came from the sieve hints.** Scores climb 0.59 → 0.98 as
hints are added, while `hard_composites` **never leaves zero**. Every point came
from small-prime divisibility; none came from learning primality.

**3. Handing over a real primality test gives 100% — and proves the point.**
One Fermat bit takes every model to a perfect 1.000 instantly. But that bit *is*
the algorithm. The model contributed nothing.

**4. The strongest hint made the model *worse* where that hint is wrong.**
The `+fermat` models score 1.000 overall but **collapse to +0.122** on base-2
strong pseudoprimes — numbers built to fool exactly that test. The *same models
without* the Fermat hint score **+0.971** there. Given a usually-right feature,
the model learned to trust it blindly and discarded the sieve knowledge that
would have caught these.

> **A perfect 100% headline score concealed total failure on the one set
> designed to probe it.**

**The only classifier correct on every adversarial set is the frozen
30-parameter network.**

---

## 5. How to run everything

```bash
pip install -e ".[dev]"
pytest tests/ -q                                  # 58 tests
```

Verify the frozen network is exact:

```bash
python -m primenet.verify --exhaustive --limit 100000
python -m primenet.verify --adversarial
python -m primenet.verify --random --bits 64 --n 10000
```

Reproduce the experiments:

```bash
python -m primenet.classify --bits 30 --train-size 100000   # feature ladder
python -m primenet.train --model mlp --encoding binary --bits 30
python -m primenet.train --model mlp --encoding residues --bits 30
```

**Note on speed:** the frozen network checks roughly **50 large numbers per
second**. Small numbers are much faster. This is a known limitation — see 6.2.

---

## 6. What is left to do

Ordered by how much each matters.

### 6.1 Train the network instead of constructing it — **DONE at 8-bit**

**Status: succeeded. The answer to "did you train it?" is now yes.**

The exact network was originally *built by hand*. It is now also **learned**, and
the learned version is exact too. Four results:

**Level 0 — can gradient descent find the constructed weights?** Randomly
initialise the shift matrix and train it to reproduce addition, with the
threshold gates in differentiable straight-through mode. **3 of 5 seeds recover
the solution exactly (100%)**, the other two at 0.997 / 0.999. So the
constructed optimum is reachable by SGD.

**Level 1a — learn the whole `(a·b) mod m` in one forward pass? No.** It sits at
chance even at 8-bit with a *fixed* modulus (exact-match 0.017 vs a 0.004
chance floor). A fixed-modulus 8-bit table is something a transformer should
memorise trivially, so the fixed-modulus control is what establishes this as a
property of the framing rather than a bug. The mistake was asking a network to
be **deep in a single step**.

**Level 1b — learn the shallow inner-loop block instead, and get depth by
looping it.** The block learns `(a + b) mod m`, the constant-depth primitive the
TC⁰ argument points at. Result:

| measurement | value |
|---|---|
| sampled exact-match (500,000 triples) | **1.000000**, ε = 0 |
| **exhaustive** over every `(a, b, m)`, m ≤ 255 | **0 wrong of 2,796,159** |

Not "99.99%" — **provably correct on its entire input domain**.

**Composition — the learned block inside the loop.** Substituted for `mod_add`
in `MillerRabinLoopNet`, so one learned function carries the whole modular
exponentiation:

| measurement | value |
|---|---|
| learned-block invocations per decision | **352** |
| accuracy / precision / recall / MCC | **1.000000** |
| disagreements over every 8-bit n | **0 / 256** |

**A learned neural block, invoked 352 times in sequence, is an exact primality
decider.** That fills the last cell of the 2×2:

|  | constructed | **trained** |
|---|---|---|
| **fixed depth** | n/a (TC⁰ forbids it) | fails — MCC 0.370 |
| **looped, depth ∝ k** | exact — MCC 1.000 | **exact — MCC 1.000** |

The contrast between 1a and 1b is the finding, and it restates the thesis with
the arithmetic supplied by gradient descent rather than by hand: **a network
asked to be deep in one step fails; a shallow network looped many times
succeeds.**

**Update — the ceiling was broken.** The 16-bit failure described below was
diagnosed as carry propagation across limbs, not primality, and fixing it the
way the thesis prescribes worked. See §6.1b. The failure analysis is kept
because it is what pointed at the fix.

**The original scaling boundary — where it stopped working.** The first 16-bit
run **failed**. Multi-limb operands reintroduce the carry chain that the
single-limb 8-bit block avoided:

| | 8-bit (1 limb) | 16-bit (3 limbs) |
|---|---|---|
| block ε, sampled | **0.000** | 0.165 |
| block exhaustive exact-match | **1.000** | 0.767 |
| block calls per decision (M) | 352 | 797 |
| **composed accuracy** | **1.000** | 0.855 |
| **composed MCC** | **1.000** | **0.168** |
| composed recall | 1.000 | **0.170** |

Two things to take from this, both worth presenting.

**1. The 16-bit model is a failure wearing an 85% accuracy badge.** It answers
"not prime" for almost everything (recall 0.170) and still scores 85.5%
accuracy, because most numbers are composite. This project spent its whole
first phase arguing that accuracy is a misleading metric for primality — and
then its own model reproduced the effect unprompted. It is the single clearest
illustration of the point in the repo.

**2. Errors do not compound independently, and our own prediction was wrong.**
The plan predicted end-to-end survival of `(1−ε)^M`. With ε = 0.165 and M = 797
that predicts **0.000000**. Measured: **0.855**. The naive model fails because
Miller–Rabin is asymmetric — a corrupted intermediate is almost never exactly 1
or n−1, so a corrupted run answers "composite", which is right most of the time
by luck. Errors are absorbed into the majority class instead of accumulating.

This is worth reporting precisely because the independent-compounding model is
the one everyone reaches for first, this project included. It is stated as a
prediction in §6.1's original plan and measured as false here.

### 6.1b The fix — per-digit blocks, and the ceiling broken

The diagnosis above pointed at the fix, and the fix is the thesis applied to
itself: **when something needs depth, add another loop, don't widen the block.**

So the learned unit shrank from a whole modular addition to a **single digit
position**:

```
add: (digit_a, digit_b, carry_in)  -> (digit_out, carry_out)
sub: (digit_a, digit_b, borrow_in) -> (digit_out, borrow_out)
```

and the carry chain became an explicit loop over the digits.

Two properties the previous design lacked:

**The domain is finite and tiny.** `256 × 256 × 2` = **131,072 cases**. Small
enough to train on the whole input space and — far more importantly — to
**verify on the whole input space**. Both blocks reach **0 wrong out of
131,072**. Exactness stops being a statistical estimate over samples and
becomes a counted fact.

**The block is bit-length agnostic.** It never sees a whole number, only one
digit and a carry. So **one trained pair works at every bit-length**; scaling
costs loop iterations, not retraining.

| bits | limbs | bases | tested | **wrong** |
|---|---|---|---|---|
| 8 | 2 | 1 | 1,000 random | **0** |
| 12 | 3 | 2 | 1,000 random | **0** |
| 16 | 3 | 2 | 1,000 random | **0** |
| 24 | 4 | 3 | 1,000 random | **0** |
| **32** | **5** | **3** | **600 random** | **0** |

At 32-bit the adversarial suite is clean too — the sets where every learned
classifier in the feature ladder scored at chance:

| adversarial set | tested | wrong |
|---|---|---|
| Carmichael numbers | 86 | **0** |
| base-2 strong pseudoprimes | 68 | **0** |
| hard composites (no factor < 10⁴) | 400 | **0** |
| large semiprimes | 400 | **0** |

**The 16-bit collapse (MCC 0.168) became MCC 1.000 purely by restructuring
where the depth goes** — same thesis, same loop machinery, a smaller learned
unit and one more loop.

**Honest scoping.** A function on 131,072 inputs is a finite table, and
learning it is closer to memorisation than generalisation. That is *not* the
interesting part and should not be oversold. The interesting part is that
**looping a memorised digit step yields an exact decider over input spaces
astronomically larger than anything trained on** — 32-bit spans 4 billion
integers, and the blocks only ever saw 131,072 cases. That gap is the depth
claim, demonstrated.

**So the honest summary of the trained track**: exact from 8 to 32 bits,
adversarial sets included, from one pair of blocks trained once. The obstacle
that stopped the previous design was the multi-limb carry chain, and adding a
loop for it removed the ceiling entirely.

### 6.2 Make it faster — medium priority

~50 numbers/second at 64 bits. Fine for demos, slow for a big verification run.

The fix is identified and written up: replace the current step-by-step
multiplication with **Montgomery reduction**, computing the needed constants
inside the network so nothing is precomputed outside it. Expected 6–15× faster.

### 6.3 Interpretability — nice to have

Prove finding #2 directly by opening the trained models up: linear probes for
divisibility features, Fourier analysis of the embeddings. Would upgrade "the
evidence strongly implies it learned a sieve" to "here is the sieve, inside the
weights."

### 6.4 Move the last host-side steps into the network — honesty polish

Two small steps still run in ordinary Python rather than inside the network:
writing `n − 1 = d × 2^r` (a bit-shift), and a small-prime pre-check. Both are
documented. The heavy part — the modular exponentiation — is fully inside the
network. Moving these in would close the last gap.

### 6.5 Write-up — when the above settle

Suggested order: the baseline nobody ran → ordinary networks lose to arithmetic
→ *why* (the TC⁰ argument) → the ladder showing accuracy is bought, not learned
→ the frozen network that actually works.

---

## 7. Likely questions, and how to answer them

**"Why not just use Miller–Rabin?"**
You should, and we do — that is the point. The project asks what a *neural
network* can do here, and the answer is a genuine theory result: fixed-depth
networks provably cannot, depth-scaling ones can.

**"Isn't this just hand-coding an algorithm as a network?"**
Yes, and that is the finding, not a dodge. The TC⁰ argument says construction is
the *only* route to an exact polynomial-time decider. Section 6.1 measures how
much can be learned instead.

**"Did you actually train anything?"**
Be straight: the exact network is constructed; the ordinary networks were
trained, and their failure is the experimental result. Training the arithmetic
block is the next step. **Say this before you are asked.**

**"Your best model got 100% — isn't that the win?"**
No, and this is the best part of the project. That model only scored 100%
because it was handed a real primality test as an input feature, and it
*collapsed to 0.122* on numbers designed to fool that test. Volunteer this.

**"Why MCC and not accuracy?"**
Because only 7.2% of numbers near a million are prime, so "nothing is prime"
scores 92.8% accuracy. MCC gives it 0.0.

**"Is 30 parameters really a neural network?"**
It is frozen linear layers plus threshold gates plus gating — all standard
components. The small count is the *finding*: primality needs depth, not width.

---

## 8. References

- Kolpakov & Rocke (2024), *Machine Learning of the Prime Distribution*, PLOS
  ONE — [arXiv:2403.12588](https://arxiv.org/abs/2403.12588). The negative
  result: 2.2% TPR, and the algorithmic-randomness argument.
- *Exploring Prime Number Classification with Sparse Encoding* —
  [arXiv:2402.03363](https://arxiv.org/html/2402.03363v2). 99.4% recall at 27%
  precision; the paper our baseline table refutes.
- Merrill & Sabharwal (2022), *The Parallelism Tradeoff: Limitations of
  Log-Precision Transformers* —
  [arXiv:2207.00729](https://arxiv.org/abs/2207.00729). Fixed-depth
  transformers ⊆ uniform TC⁰. **The theoretical backbone.**
- Merrill & Sabharwal (2023), *The Expressive Power of Transformers with Chain
  of Thought* — [arXiv:2310.07923](https://arxiv.org/abs/2310.07923). Depth and
  looping buy real power.
- Agrawal, Kayal & Saxena (2002), *PRIMES is in P* — the AKS algorithm.
- Hesse; Allender & Barrington — division and iterated multiplication are in
  uniform TC⁰. Why one modular multiply is a constant-depth block.
- Shultz, *A Compositional Neural-network Solution to Prime-number Testing* —
  divisibility knowledge must be built in, not learned.
- He, Lee, Oliver & Pozdnyakov, *Murmurations of Elliptic Curves* —
  [arXiv:2204.10140](https://arxiv.org/abs/2204.10140). The model as an
  instrument for discovery, for contrast.
