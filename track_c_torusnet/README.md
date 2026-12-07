# Track C: TorusNet, can a network discover the sieve on its own?

Every earlier learned result in this project got its accuracy from divisibility
features that were handed to it. Track C gives the model **only the integer**
and asks whether it can find the structure itself.

Below 10⁶, "no prime factor ≤ 1000" is exactly primality, so the target is
clear: learn divisibility by the 168 primes under 1000 without being told
them. Each result is compared with a hand-written sieve on the same test range.

| file | what |
|---|---|
| `torusnet_kaggle.ipynb` | upload to Kaggle, set GPU, *Run all* |
| `torusnet_learned_sieve.py` | the same code as a script, with `# %%` cell markers |
| `make_notebook.py` | regenerates the notebook from the script (rerun after edits) |

## The two experiments

**TorusNet.** `n` is mapped to phases `n·fᵢ` with 2048 **learnable** frequencies
("clocks"), initialised log-uniform at random. Each phase feeds a periodic bump
`exp(κᵢ(cos 2πn·fᵢ − 1))` (an "alarm" that fires when `n·fᵢ` is near an
integer), and the heads are sparse linear layers on the bumps. If the sieve is
discovered, frequencies settle on `k/p`, which the notebook measures directly.
Clocks are snapped and recycled between stages (see below).

**BitGRU.** A GRU reads the bits of `n`, most significant bit first.
Divisibility by `p` is the state machine `s ← 2s + bit (mod p)`. The GRU is
supervised on every prefix, so tracking `m mod p` is the consistent solution.

Both use auxiliary "is n divisible by p" heads in **training only**
(`USE_AUX`). These are labels, not inputs.

## What made it work (found while building this)

1. **Start the curriculum at N = 100.** At range `N`, a frequency only gets
   gradient toward `k/p` from within about `1/N` of it. Starting at 10³, random
   frequencies never found 1/3. Stages now grow about 3× each (100 → 300 → … → 10⁶).
2. **Turn on each auxiliary prime once N ≥ 20p**, not once N ≥ p². About K·p/N
   random frequencies are then already inside that prime's basin.
3. **Bump readout, not an MLP.** With an MLP over `[cos, sin]`, the frequencies
   locked onto k/2, k/3, k/5, but the MLP memorised the roughly 75 training
   integers (train loss 1e-5, test balanced accuracy 0.75). A bump can only
   answer "is n·f near an integer?", which generalises.
4. **The lock check has to exclude f ≈ 0.** f = 0 is "k/p" with k = 0 for
   every p. An early version of the check counted it and reported every
   prime as found.

## Results: the definitive run (2048 clocks, snapping, 3 seeds, T4)

Final configuration, three seeds, one Kaggle T4 (torch 2.11.0+cu130), about
18 minutes per seed. Every number below is mean ± std over seeds 0, 1, 2.

| N | TorusNet MCC | hard-reject | aux heads ≥95% | best hand-written sieve on the same test range |
|---|---|---|---|---|
| 10² | 0.258 ± 0.025 | 0.000 | 0.3 / 3 | sieve≤7 1.000 |
| 3·10² | 0.659 ± 0.021 | 0.000 | 4 / 6 | sieve≤31 1.000 |
| 10³ | 0.894 ± 0.013 | 0.625 ± 0.051 | 13 / 15 | sieve≤31 1.000 |
| 3·10³ | 0.927 ± 0.022 | 0.748 ± 0.083 | 35 / 35 | sieve≤100 1.000 |
| 10⁴ | 0.988 ± 0.008 | 0.956 ± 0.031 | 95 / 95 | sieve≤100 1.000 |
| 3·10⁴ | 0.987 ± 0.002 | 0.962 ± 0.010 | 168 / 168 | sieve≤316 1.000 |
| 10⁵ | 0.977 ± 0.003 | 0.900 ± 0.012 | 168 / 168 | sieve≤316 1.000 |
| 3·10⁵ | 0.989 ± 0.006 | 0.986 ± 0.006 | 168 / 168 | sieve≤1000 1.000 |
| **10⁶** | **0.978 ± 0.001** | 0.936 ± 0.002 | 168 / 168 | sieve≤316 0.863, sieve≤1000 1.000 |

At 10⁶ the model scores precision 0.959, recall 1.000. It beats a sieve that
is handed every prime up to 316 (0.863) and approaches the full sieve (1.000).

**Every prime was found, in every seed.** All 168 primes ≤ √N ended with a
clock locked onto `k/p`, from 15.0 ± 2.2 locked by chance at initialisation.
No seed missed one.

**The clocks are now exact; the gap is in the readout.** An oracle that reads
the locked clocks perfectly (a sharp sieve over exactly those primes) scores
MCC **1.000 ± 0.000**, and 0 of 168 locked alarms are blurry (every
divisibility head has TNR ≥ 0.999 on the test range). The achieved 0.978 is
therefore not a discovery failure: the learned *linear* primality head does not
combine the near-perfect clocks as cleanly as an explicit AND would. That is
the remaining 2%, and it bounds what a better readout could buy.

**Snapping fires only when it should.** 0 clocks snapped at N ≤ 10³, then
~520 at 3·10³, ~505 at 10⁴, ~380 at 3·10⁴, and 0 after that: every clock the
heads rely on is frozen by N = 3·10⁴ (1406 ± 12 frozen of 2048). The
divisibility heads cross 95% progressively (0 → 4 → 13 → 35 → 95 → 168), which
is the curriculum doing its job.

## History: Kaggle run 1 (T4, 512 clocks, no snapping) — superseded

The numbers in this section and the two that follow come from **earlier
configurations**. They are kept because they are why the final design looks the
way it does; the table above is the result to quote.

| N | MCC | comparable hand-written sieve |
|---|---|---|
| 10⁴ | 0.976 | beats primes ≤ 31 (0.828) |
| 3·10⁴ | 0.975 | beats primes ≤ 100 (0.902) |
| 10⁶ | **0.754** | equal to primes ≤ 100 (0.755); the full sieve scores 1.000 |

114 of the 168 primes below 1000 had a learned clock locked onto `k/p`,
against 5 by chance at initialisation. TorusNet trained in about 4 minutes.
BitGRU took 2.5 hours and **failed**: MCC 0.359, below a 4-prime sieve
(0.515). Training loss fell from 1.50 to 0.04 while test accuracy on the
divisibility heads stayed at chance (0.52) throughout, so it memorised. A
linear probe found one real counter (`n mod 3`, 93%); mod 5 through 97 were
at chance. `RUN_GRU` is now `False` by default.

## Diagnosis: the alarms were blurry because the clocks weren't exact enough

A per-stage CPU rerun (512 clocks, batch 1024) reproduced the result (MCC
0.751 at 10⁶) and showed where the score goes:

- 148 primes were locked at full 10⁶ precision by N = 10⁵, and 140 still were
  at the end. So most primes were found. (Run 1's 114 versus 140 here is
  random-start luck. The final MCC was the same.)
- **109 of those 140 alarms were blurry.** For example, the 947 clock's alarm
  still fired at ±10 neighbouring residues, so it called about 2% of all numbers
  "divisible by 947".
- A perfect readout of the 140 locked clocks would score **0.881**, against
  0.751 achieved.
- The alarms stay blurry for a reason. A sharp alarm for `p ≈ 1000` at
  `n ≈ 10⁶` needs the frequency right to about 1 part in 10⁹. "Locked"
  (within 0.05 of a turn) is about 100× looser than that. A sharp alarm on a
  slightly-off clock misses real multiples, so the model correctly keeps it
  blurry. Sharpening the alarms directly would therefore hurt.

## Fix: snapping

After each stage from N = 3,000, a clock is set to **exactly** `k/p` and frozen
when all three of these hold:

1. The "divisible by p" head already works: balanced accuracy ≥ 0.95 on the
   stage's **training** numbers. The test range is never used.
2. That head relies on the clock: |weight| ≥ 0.2 × the head's largest.
3. The clock is already within 0.05 of a turn of `k/p` over the whole range.

This adds one assumption: a repeating pattern in whole numbers has a
whole-number period. That is true of every periodic pattern on the integers,
not just primes. The model still has to find which periods matter and wire them
to the right heads. `SNAP_CLOCKS = False` turns it off.

Condition 1 is essential. Without it, an **untrained** model (5 steps per
stage) got 555 clocks snapped onto exact `k/p` from chance closeness alone, and
"found" 158 primes. In other words, snapping manufactured them. With condition
1 the same untrained model snaps 0. A model trained to N = 10⁵ snaps 226.

Controlled test: resume the same N = 10⁵ checkpoint and run the 300k and 1M
stages with identical settings, with and without snapping:

| | MCC at 3·10⁵ | MCC at 10⁶ |
|---|---|---|
| no snapping | 0.823 | 0.746 |
| snapping (rule without condition 1) | 0.944 | 0.940 |
| **snapping (final rule)** | **0.934** | **0.940** |

Also new:
- 2048 clocks instead of 512, so more random starts per prime.
- Unused clocks (readout weight < 0.5% of the busiest) are re-randomised after
  each stage up to N = 30,000.
- 12k/12k/20k steps at the 10⁵/3·10⁵/10⁶ stages, up from 6k/6k/10k.

These three changes are what the definitive run above uses. Against the
controlled no-snapping test (0.746 at 10⁶), the final configuration reaches
0.978 ± 0.001, and the blurry-alarm problem that motivated snapping is gone
(0 of 168 locked alarms blurry, oracle ceiling 1.000).

## Running it on Kaggle (and what went wrong earlier)

A Kaggle run died with `CUDA out of memory` (11.29 GiB requested, inside a GRU
call) about 3 hours in, i.e. after training had finished. That matches the
original evaluation code, which was most likely what ran: `aux_accuracy` pushed
200,000 integers through the GRU in one call, and
`nn.GRU` keeps its full `(batch, 20 bits, hidden)` output, which is 7.6 GiB per
layer before cuDNN's workspace. A T4 has 14.56 GiB. Evaluation is now chunked
(`EVAL_BATCH = 16384`); the largest GRU call anywhere in the notebook is 16,384
rows with a 0.63 GiB output, measured by hooking `nn.GRU.forward` on a full-size
run.

So that a late failure cannot cost hours again:

- `phase5_results.json` is rewritten **after every stage**.
- A checkpoint (`phase5_torus.pt`, `phase5_gru.pt`) is written **before** each
  stage's evaluation.
- A BitGRU failure is caught, its traceback is stored in the JSON, and the
  notebook still finishes. The TorusNet results and plots are kept, and the last
  cell prints a loud warning. Check the log, because the run will show as
  "complete" even when BitGRU failed.
- Evaluation retries with half the batch on a CUDA OOM.
- `PYTORCH_ALLOC_CONF=expandable_segments:True` is set, as the OOM message
  suggests.
- Each stage prints an ETA after 50 steps, and every `PROGRESS_EVERY` steps it
  prints how many divisibility heads have reached 95% balanced accuracy. If that
  count is flat at 0 after the first couple of thousand GRU steps, stop the run
  rather than wait out the 20,000.

`RUN_GRU = False` runs TorusNet only.

## The definitive run (what the paper reports)

The script now trains **several seeds in one run** and reports mean ± std, so a
headline number is no longer one random start's luck. Controls:

- `SEEDS` (env `TORUS_SEEDS="0,1,2"`) — the seeds to train. Each writes its own
  `phase5_results_s<seed>.json`, `phase5_torus_s<seed>.pt`,
  `phase5_torus_freqs_s<seed>.npz` (the init/final frequencies, frozen mask and
  per-head TPR/TNR, so any figure regenerates without re-training) and
  `phase5_torus_freqs_s<seed>.png`. Nothing overwrites across seeds.
- `phase5_aggregate.json` holds the mean ± std of MCC, hard-reject and
  "primes found" across the seeds — the table the paper uses.
- `TORUS_QUICK=1` runs the tiny CPU smoke test; filenames gain a `quick` tag.
- Ablations stay side by side: `SNAP_CLOCKS=False` tags files `nosnap`,
  `SNAP_MIN_ACC=0` tags them `snapnocond1`, `USE_AUX=False` tags them `noaux`.

Each stage also records an **oracle ceiling**: the MCC of a perfect sharp sieve
over exactly the locked primes. The gap between it and the achieved MCC is what
sharper alarms (snapping) buy, and the count of "blurry" locked alarms
(TNR < 0.999) is saved alongside it. The run environment (GPU, torch/numpy
versions) is written into each JSON's `config.env` for the reproducibility table.

Budget: one seed at the full config (2048 clocks) is a few minutes on a T4;
three seeds comfortably fit one GPU session with `RUN_GRU = False`.
