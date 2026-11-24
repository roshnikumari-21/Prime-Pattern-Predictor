# Track B side experiment: a transformer that learns modular multiplication

**Outcome (run 1, saved in `results_run1.ipynb`):** not exact enough to loop. At 16 bits the
best output format (`longform`) got 73.8% of multiplications exactly right (`direct` 11.7%,
`scratchpad` 28.5%). Looped inside Fermat and Miller-Rabin, about 85% of single steps were
right, so almost every chain of ~30 steps broke, and the learned decider answered
"composite" for nearly everything (MCC 0.00 to 0.13 on every test set). The oracle rows,
with exact arithmetic, scored 1.000 as they should. This result is why the main Track B
work moved to much smaller learned blocks (one digit plus a carry), looped over digits.
In the report this appears under *Learnings*.

The rest of this file is the original plan and run guide.


Everything else in this project points at one gap.

- `MillerRabinLoopNet` decides primality **exactly**, with 30 frozen
  parameters, by *looping* a constant-depth arithmetic block O(k) times. But
  the arithmetic was compiled by hand, not learned.
- Every trained fixed-depth network **fails**, and fails exactly where the TC⁰
  argument says it must. But it was asked to learn the prime indicator
  sequence, which is asymptotically algorithmically random — an unlearnable
  target.

This experiment asks the question that sits between them:

> **Can the arithmetic block itself be learned, and does the loop still work
> when its body is a neural network?**

This is the one place in the project where "a network learns something about
primality" is a fair description, because modular arithmetic is the one part
of the pipeline that is actually learnable. The literature agrees it is
reachable: transformers do learn modular arithmetic when the output format
gives them enough sequential room.

---

## The four stages

### 1. `modmul` — learn `(a × b) mod n` with a **variable** modulus

A decoder-only transformer over base-16 digits, **least-significant digit
first** (carries propagate upward, so LSB-first lets each generated digit
condition on the carry that produced it; MSB-first is the single biggest cause
of failure on learned multiplication).

Three output formats, which form a **depth ladder for one multiplication** —
same weights, same width, more sequential tokens:

| format | what it emits | seq. len @16 bits |
|---|---|---|
| `direct` | `c` | 22 |
| `scratchpad` | `p = a·b`, then `q = p//n`, then `c` | 36 |
| `longform` | running accumulator per partial product, then one quotient digit + running remainder per long-division step, then `q`, then `c` | 101 |

That ladder is this project's thesis restated at the level of a single
multiplication, and it is precisely the setting of Merrill & Sabharwal's
chain-of-thought result (arXiv:2310.07923): depth bought with serial tokens.

Training data is **generated fresh every step** — no epochs, no train/test
split, no memorisation available. At 16 bits the `(a, b, n)` space is ~2⁴⁸;
the model sees a vanishing fraction of it.

The training mixture is not uniform, and that detail decides whether the whole
phase works. Square-and-multiply is *mostly squarings* (`a == b`) and
multiplications by a small base. A block trained only on uniform `(a, b)` is
never asked for a squaring and collapses the moment it is looped. See
`MIX_DEFAULT` in the script.

### 2. `modexp` — learn `a^b mod n`

Two ways, and the contrast is the point:

- `direct` — a deep computation with no shallow shortcut. Expected to fail.
- `scratchpad` — the square-and-multiply trace written out token by token,
  i.e. the loop made explicit. Expected to work.

### 3. `compose` — **the headline measurement**

Take the trained `modmul` block and loop it in square-and-multiply, exactly
the way `loopnet.py` loops its compiled block. Report:

- `per_op_teacher` — probability `p` that one learned multiplication is exactly
  right, measured on the **exact** trajectory (correct inputs every step).
  This is the honest `p`;
- `per_op_inloop` — the same, measured on the block's **own** drifting
  trajectory;
- `end_to_end` — probability the chain is still exact after `m` operations;
- `predicted_p^m` — what independent errors would predict, from `per_op_teacher`;
- `collapse_rate` — share of the chain sitting on a single modal value;
- `oor_rate` — share of outputs that were not even a residue mod `n`.

The gap between the two `per_op` numbers is itself a finding. If the learned
chain collapses — every value falling to 0, say — `per_op_inloop` goes *up*,
because `0 × 0 mod n` is easy, while the loop has stopped computing anything.
`per_op_inloop` far above `per_op_teacher`, `end_to_end` at zero and
`collapse_rate` near 1 is that failure, and it is the one a single per-op
number would have hidden.

This says how exact a learned arithmetic block has to be before a loop over it
survives, and the answer is unforgiving. A 16-bit Fermat test chains ~24
multiplications; `p = 0.999` gives 0.976 end to end. A calculator that is right
99.9% of the time is a fine calculator and a broken primality test.

### 4. `decide` — primality, with the learned block doing the arithmetic

Fermat base 2 and deterministic Miller–Rabin, with every `pow(a, d, n)`
replaced by chained calls to the learned multiplier. Scored against:

- the project's baselines (`always_composite`, `trial_div_50`, `trial_div_1e3`);
- the adversarial suite (`carmichael`, `strong_pseudoprimes_2`,
  `hard_composites`, `large_semiprimes`);
- **oracle rows** — the identical procedure with exact arithmetic. Those rows
  must read MCC 1.000. They are the control that makes the learned rows mean
  something: any gap is the learned block and nothing else.

---

## Running it on Kaggle

Create a notebook, **Settings → Accelerator → GPU T4 x2** (or P100; the script
uses one GPU). `/kaggle/working` is the default output directory, so
checkpoints and the results JSON come back as notebook outputs.

**Easiest route:** upload `transformer_modmul_kaggle.ipynb` with *File → Upload notebook*.
It already contains the script and all the run cells; skip to running them.

Otherwise, **Cell 1** — write the script to disk. Type the magic line, then
paste the entire contents of `transformer_modmul.py` underneath it:

```python
%%writefile transformer_modmul.py
# <- paste the whole of transformer_modmul.py here
```

**Cell 2** — smoke test first. About 3 minutes on GPU, and it exercises every
stage including the adversarial sets. Do not skip it: it is cheap, and it
catches a bad paste before you spend two hours on one. It will not learn
anything at that size — the point is that the code runs and the oracle rows
read 1.000.

```python
!python transformer_modmul.py --quick
```

`--quick` is a preset, not a mode: any flag you type alongside it wins, so
`--quick --max-bits 16` does exactly what it looks like.

**Cell 2b — the small-range check. Run this before the long runs.** It answers
"can a learned block give a good MCC at all?" for about 75 minutes instead of
several hours. It trains only `longform`, on 6- to 12-bit moduli, then scores
**every integer from 2 to 4095** at its natural prime density (about 14% prime)
alongside the balanced and adversarial sets:

```python
!python transformer_modmul.py --stages modmul,compose,decide \
    --formats longform --format longform \
    --min-bits 6 --max-bits 12 --decide-bits 12 \
    --decide-range 2 4096 --range-n 4094 \
    --total-budget 75 --reserve-minutes 15 --out phase4_small.json
```

Read the `compose` table first. A 12-bit Fermat test chains about 18
multiplications, so `per_op_teacher` of roughly 0.99 or better is what a good
MCC needs (0.99 leaves about 83% of chains intact, 0.997 about 95%). If it is
well below that, a wider range will not work either. Then read the
`range_2_4096` table in `decide`: `trial_div_sqrt (exact)` and the
`(exact mulmod)` rows must read MCC 1.000, and the `LEARNED mulmod` rows are the
result. If it works, widen it: for example `--max-bits 16 --decide-range 2 65536`,
or a sample of a larger range with `--range-n 20000`. About 1.5 × bits learned
multiplications per number, per method, so a big range is slow; the log prints
how long each set took.

`--decide-range LO HI` scores integers from `[LO, HI)` at their natural density
(all of them if there are at most `--range-n`, otherwise a random sample
without replacement); `HI` is clamped to the trained width. `--range-only` skips
the balanced and adversarial sets.

**Cell 3** — the real run. Trains all three rungs of the ladder at 16 bits and
loops the deepest one, in a fixed **260-minute** total budget.

```python
!python transformer_modmul.py --total-budget 260 --out phase4_16bit.json
```

**Cell 4** — the scaling run. Same code, wider numbers. This is where the
interesting degradation should show up, and it needs far more time than 16
bits: `longform` steps cost about twice as much and the block has more to learn.

```python
!python transformer_modmul.py --max-bits 24 --decide-bits 24 --min-bits 8 \
    --adv-limit 1000000 --modexp-bits 16 --total-budget 420 \
    --out phase4_24bit.json
```

### How the time budget works

`--total-budget` is the **whole run's** wall-clock time in minutes, and the
schedule is fitted to it. This replaced fixed per-stage budgets that simply cut
training off mid-schedule (the first Kaggle run lost 43% of its `longform`
steps at 16 bits and 70% at 24, and never reached full width at 24).

- **Split.** After holding back `--reserve-minutes` (25) for `compose` and
  `decide`, the rest is divided by weight across every training run:
  `direct` 1, `scratchpad` 2, `longform` 6, `modexp` 0.5 + 1.5. The plan is
  printed at the start. At 420 min that is roughly 36 / 72 / 215 min for the
  three `modmul` rungs and 72 min for `modexp`.
- **Schedule.** Each run is driven by `progress = max(step / steps, elapsed /
  budget)`. The width ramp reaches full width at 35% of progress
  (`--ramp-frac`), the learning rate anneals to its floor at 100%, and the run
  ends there. So a run always finishes annealed and at full width, whatever the
  GPU's speed. `--steps` is only a cap; when `--total-budget` is given it
  defaults to unlimited.
- **Overshoot.** Each run finishes with one last evaluation *after* its clock
  stops, so it can overrun its share by that long: a few seconds on GPU, tens of
  seconds on CPU. The reserve absorbs it, but do not set `--total-budget` right
  at the session limit.
- **Reproducibility.** A faster GPU gets more steps in the same budget, so two
  runs are not step-for-step comparable. The step count and minutes of every
  run are in the `modmul` table and the JSON (`steps_done`, `stopped_by`).
- **It does not create compute.** A schedule that completes properly is not the
  same as one with enough steps. Check `steps` in the ladder table: at the
  earlier 0.2 s/step (16-bit) and 0.4 s/step (24-bit) for `longform`, 24-bit
  needs about 30,000 steps, i.e. 200 min for that rung alone. Those step times
  come from the first Kaggle log, not from a guarantee.

Sizing the total: `total = 25 + longform_minutes × 11 / 6`.

The Kaggle GPU quota is per week as well as per session, so two long runs use a
large share of it. Every run also writes a **partial checkpoint** at each eval
(weights only, mid-schedule); if a session dies, `--load` the partial file into
`--stages compose,decide` to get something. It is a safety net, not a resume
point.

Stages always run in the order `modmul → compose → decide → modexp`, whatever
order you list them in. `modexp` is last on purpose: it is the least
load-bearing stage, so a session that dies early still has the headline
numbers.

| command | time |
|---|---|
| `--quick` | a few minutes |
| Cell 3 — 16-bit | 260 min (your budget) |
| Cell 4 — 24-bit | 420 min (your budget) |

### If you are short on time

Give it less, or drop to the two cheap rungs, or run the stages separately and
keep the checkpoint:

```python
!python transformer_modmul.py --total-budget 90 --formats direct,scratchpad --format scratchpad

!python transformer_modmul.py --stages modmul --formats longform --total-budget 180
!python transformer_modmul.py --stages compose,decide --load ckpt_modmul_longform.pt
```

Without `--total-budget`, each stage gets a fixed `--budget-modmul` (75) /
`--budget-modexp` (45) minutes instead, and the schedule is still fitted to it.

---

## How to read the results

**`exact@<bits>` is the only accuracy that counts.** A modular multiplication
correct in all but one digit is wrong, and hands a wrong value to the next
iteration. `digit@<bits>` is printed alongside and flatters the model badly —
that is why it is there.

**Check the oracle rows first.** In the `decide` tables,
`fermat_base2 (exact mulmod)` and `miller_rabin[...] (exact mulmod)` run the
same loop code with host arithmetic. `miller_rabin (exact)` must read MCC
1.000. If it does not, the harness is broken and no other row means anything.

**Then read `per_op_inloop` next to MCC.** These two numbers together are the
finding. The interesting cases, in order of how much they say:

- `per_op` high and MCC 1.000 → a learned arithmetic block, looped, is a
  working exact primality decider. The strongest possible result here.
- `per_op` high (0.99+) and MCC well below 1.000 → error compounding. Check
  the `compose` table: `end_to_end` should track `predicted_p^m`.
- `per_op_inloop` high but `per_op_teacher` low, MCC at chance → the loop
  collapsed; confirm with `collapse_rate`. The decider is answering a constant.
- both `per_op` low → the block did not learn the arithmetic; read the
  `modmul` ladder table to see which format got closest.

`oor_rate` sits in the same tables. It counts answers that were not even a
residue mod `n` — a correct multiplication can never do that, so it is a
strict subset of the errors, and it is the share the host had to reduce back
into range. High `oor_rate` with low `per_op` means the block is not producing
numbers in the right range at all, not merely the wrong number.

**`hard_composites` is still the control that matters.** A decider that scores
well everywhere but at chance there has learned a sieve. The set needs two
primes above the floor whose product still has the right width, so the floor
is capped by the bit width, and the script says out loud what it actually used:

| run width | smallest-factor floor | beats `trial_div_50`? | beats `trial_div_1e3`? |
|---|---|---|---|
| 16 bits | 127 | yes | **no** |
| 24 bits | 2047 | yes | yes |
| 30 bits + | 10⁴ (the full version) | yes | yes |

So at 16 bits `hard_composites` is only hard against the coarser baseline; the
24-bit run is the one to quote, and 30 bits gives the version the rest of the
project uses.

**The adversarial sets are small at narrow widths**, because there are only so
many Carmichael numbers and base-2 strong pseudoprimes down there: 15 and 11
respectively below 2¹⁶, against 43 and 46 below 10⁶. MCC over a few dozen
numbers is noisy — read those rows as "does it catch them at all", not as a
fourth decimal place. Each composite is paired with a prime of **its own bit
width**, so the sets cannot be separated on magnitude. (An earlier version paired
them with primes one bit wider than the trained block, which were all dropped
and left the 16-bit Carmichael and pseudoprime sets with no primes at all.)

**`steps` and `minutes`** in the ladder table say how much training each row
actually got. Compare rungs only when they were given comparable budgets; a
`longform` row with a few thousand steps is an under-trained lower bound, not
the format's ceiling. `stopped_by` in the JSON is `time` or `steps`.

### If something goes wrong

| symptom | fix |
|---|---|
| CUDA out of memory during `compose`/`decide` | lower `--decode-chunk` (default 1024). Decoding runs in fp32 on purpose — an argmax has to be right — so the KV cache is the memory cost. |
| CUDA out of memory during training | lower `--batch`, or `--d-model 256` |
| `decide` is slow | it is latency-bound: one batched decode per exponent bit, and a decode is many small forward passes. Cut `--decide-n` / `--adv-n`, drop a base from `--mr-bases`, or loop `scratchpad` instead of `longform` (3× fewer tokens per call). |
| session about to expire | set `--total-budget` below the session limit, with margin for `compose`/`decide`. Weights are also saved at every eval, so a dead session still leaves `ckpt_*.pt` to `--load` |
| `compose/decide need a trained modmul block` | pass `--load ckpt_modmul_longform.pt`, or include `modmul` in `--stages` |

## What to send back

Each run writes two files next to the checkpoints:

- `phase4_*.json` — the full training history (loss and `exact@bits` at every
  eval), the compose exactness curves, and every row of every decide table;
- `phase4_*.md` — the same tables already formatted, ready to paste into the
  write-up.

Send both, plus the printed log if a stage stopped early.

---

## Honest scoping

Identical to `loopnet.py`, and stated for the same reason.

**Host-side:** the square-and-multiply loop control, the bit test on the
exponent, writing `n − 1 = d · 2^r` (a bit shift, effectively input encoding),
and a small-prime pre-pass over factors ≤ 37. That pre-pass decides nothing
interesting — every number these experiments are about passes straight
through it, and the adversarial sets are built precisely so it cannot help.

Also host-side, and the one concession `loopnet.py` does not make: operands
are reduced mod `n` before each call. In a *correct* chain this never fires —
a correct modular multiplication cannot return a value ≥ `n` — so it repairs
nothing that was right. It only fires after the learned block has already
given a wrong answer, and then only to keep the digit representation well
formed. `oor_rate` reports exactly how often that happened; read it as part of
the failure, not as a free fix.

Decoding is constrained to the digit alphabet at digit positions. A separator
token where a digit belongs is a syntax error rather than a wrong number, and
the constraint carries no information about the answer — but unconstrained it
produces a "digit" of 17 and a value outside the representable range.

**Inside the network:** every modular multiplication, which is the part that
carries the complexity.

The difference from `loopnet.py` is the whole point: there the block was
compiled and exact by construction, here it is trained and exact only as often
as gradient descent managed to make it.

---

## Files

```
transformer_modmul/
  transformer_modmul.py     the whole thing; needs only numpy + torch
  transformer_modmul_kaggle.ipynb  the same script bundled as an uploadable notebook
  make_notebook.py     regenerates that notebook; rerun after editing the script
  README.md            this file
```

`transformer_modmul_kaggle.ipynb` embeds a copy of the script, so it goes stale the moment
the script changes — `python make_notebook.py` rebuilds it and checks nothing
else.

The script deliberately does not import `primenet`. The sieve, the
deterministic Miller–Rabin oracle, the adversarial suite and the metrics are
reimplemented inside it so it can be pasted into a notebook as-is — and so the
`(exact mulmod)` control rows are computed by code that has no path back to
the thing they are checking.
