# Neural Network Approaches to Prime Number Prediction and Failure Analysis

Capstone project, Semester 7, B.Tech Computer Science and Engineering,
NIT Jamshedpur.
Roshni Kumari (2023UGCS113) and Hemanvitha Pullela (2023UGCS001), supervised by
Dr. Subrata Dutta.

We study what a neural network actually learns when it is trained to tell
primes from composites, and what kind of network is needed to decide primality
exactly. In short: a normal fixed-depth network only learns to check small
prime factors. A network that loops one small arithmetic block, the way the
Miller-Rabin test does, is exact. And the mistakes of a trained predictor can
be predicted exactly.

The full write-up is in [`docs/`](docs/): the project report, the
presentation, and the failure analysis report.

## The question

Exact primality tests already exist (trial division, Miller-Rabin, AKS), so a
network cannot beat them. Two things make the learning problem interesting:

- primes look almost random in binary, so there is no simple pattern to learn;
- a normal network runs the same number of steps for every input, while an
  exact test needs more steps for bigger numbers.

A fixed-depth network belongs to the circuit class TC⁰, and primality is not
known to be in TC⁰. One modular multiplication is. So the Miller-Rabin test is
a small block repeated O(k) times for a k-bit number: **primality needs more
steps, not more neurons.**

All results are scored with precision, recall and the Matthews correlation
coefficient (MCC), against simple baselines and adversarial test sets
(Carmichael numbers, strong pseudoprimes, and hard composites with no small
factor). Accuracy alone is misleading: near one million, a model that always
answers "composite" is 93% accurate with an MCC of 0.

## What we built and found

| Part | What it is | Main result |
|---|---|---|
| [Track A: learned classifiers](track_a_classifiers/) | Logistic regression and MLPs, given more and more number features | Never beat trial division. All accuracy came from divisibility features; MCC on hard composites stayed at 0 |
| [Track B: looped Miller-Rabin network](track_b_looped_network/) | Miller-Rabin as a looped network, frozen first, then with learned arithmetic blocks | Exact. 30 frozen parameters, 0 errors; learned per-digit blocks, 0 errors from 8 to 32 bits |
| [Track C: TorusNet](track_c_torusnet/) | A learned sieve that sees only the integer | Found most primes below 1000 on its own; MCC 0.940 at 10⁶ |
| [Failure analysis](failure_analysis/) | Every mistake of a trained predictor, recorded and explained | All 37,865 mistakes are composites with no prime factor ≤ 311, the same mistakes as trial division by its feature primes |

Key numbers:

| | MCC |
|---|---|
| Always "composite" | 0.000 |
| MLP on binary input, 808,449 parameters (30-bit) | 0.370 |
| Trial division by the 10 primes below 50 (30-bit) | 0.904 |
| Best learned classifier, given 1024 divisibility flags | 0.976 |
| Trial division by primes below 10⁴ | 0.988 |
| Looped Miller-Rabin network, 30 frozen parameters | **1.000** |

## Repository layout

```
docs/                       report, presentation, failure analysis report, full documentation
src/primenet/               Python package used by Tracks A and B
  baselines.py              trial division, Fermat, Miller-Rabin, and the metrics
  data.py                   sieves, samplers and the adversarial test sets
  encodings.py              binary, residue, divisibility-flag and sparse encodings
  models/fixeddepth.py      Track A models
  train.py, classify.py     Track A experiments
  models/loopnet.py         Track B: the frozen Miller-Rabin network
  verify.py                 Track B: exactness checks against SymPy
  recover.py, distill.py, train_block.py, train_digits.py, compose.py, scaling.py
                            Track B: learning the arithmetic and testing the decider
  models/modmul.py, models/digitblocks.py
                            Track B: learnable arithmetic blocks
tests/                      58 tests
track_a_classifiers/        Track A results, and the 1M train / 1M test run
track_b_looped_network/     Track B results, and the transformer side experiment
track_c_torusnet/           Track C: TorusNet script and Kaggle notebook
failure_analysis/           failure analysis program and its results
```

Each folder has a README that says which code it uses and which saved result
backs which table or figure in the report.

## Running it

```bash
pip install -e ".[dev]"
pytest tests/ -q
```

Check that the frozen network is exact:

```bash
python -m primenet.verify --exhaustive --limit 100000
python -m primenet.verify --adversarial
python -m primenet.verify --random --bits 64 --n 10000
```

The Track A and Track B commands are in their folders' READMEs. Track C runs on a
Kaggle GPU (see [`track_c_torusnet/`](track_c_torusnet/)). The failure analysis
runs on a laptop CPU in about three and a half minutes:

```bash
python failure_analysis/find_failures.py
```

## Scope

Two small steps of the Miller-Rabin test run outside the network: writing
n − 1 = d · 2ʳ (a bit shift) and a pre-check of the small witness bases. The
sequential modular exponentiation, which carries the real work, runs inside
the network. The frozen network checks about 50 numbers per second at 64 bits;
a faster version using Montgomery reduction is listed as future work in the
report.
