# Phase 5 — can a network discover the sieve on its own?

Every earlier learned result in this project got its accuracy from divisibility
features that were handed to it. Phase 5 gives the model **only the integer**
and asks whether it can find the structure itself.

Below 10⁶, "no prime factor ≤ 1000" is exactly primality, so the target is
clear: learn divisibility by the 168 primes under 1000 without being told
them. Each result is compared with a hand-written sieve on the same test range.

| file | what |
|---|---|
| `phase5_kaggle.ipynb` | upload to Kaggle, set GPU, *Run all* |
| `phase5_learned_sieve.py` | the same code as a script, with `# %%` cell markers |
| `make_notebook.py` | regenerates the notebook from the script (rerun after edits) |

## The two experiments

**TorusNet.** `n` is mapped to phases `n·fᵢ` with 512 **learnable** frequencies,
initialised log-uniform at random. Each phase feeds a periodic bump
`exp(κᵢ(cos 2πn·fᵢ − 1))`, and the heads are sparse linear layers on the
bumps. If the sieve is discovered, frequencies settle on `k/p`, which the
notebook measures directly.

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

## CPU check before handing over (small settings, not the Kaggle run)

TorusNet, raw `n` only, 3000 steps per stage, batch 1024:

| N | MCC | real locks | sieve ≤ 31 | sieve ≤ 100 |
|---|---|---|---|---|
| 10³ | 0.84 | 15/15 | 1.000 | – |
| 3·10³ | 0.97 | 34/35 | 0.892 | 1.000 |
| 10⁴ | 0.87 | 87/95 | 0.828 | 1.000 |

`QUICK = True` on CPU (256 frequencies): MCC 0.886 at 10⁴, with 20 of the 25
primes ≤ 100 locked, against 4 by chance at initialisation.

A 10⁶ CPU run reached MCC 0.678, about the same as a sieve with primes ≤ 31
(0.659). Its lock count was measured with the buggy check from point 4, so
the full-scale lock count is still unknown. The bottleneck seen at larger N
is the bump sharpness κ: to separate residue 0 from residue 1 mod p it must
reach about p², roughly 10⁶ for p = 997, and it grows slowly. That is the
first thing to tune on Kaggle.

BitGRU is **not yet shown to work**. With labels only on the final state, it
memorised its training range at N ≤ 10⁴. Per-prefix supervision helped (mean
head balanced accuracy 0.56 → 0.68), but on CPU it only got as far as N = 10⁴,
where there are about 7,500 training integers. The notebook trains it
directly at 10⁶ (750k training integers, 20k steps), which could not be run
on CPU here.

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
