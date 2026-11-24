# Track B: Looped Miller-Rabin Network

The Miller-Rabin test written as a network whose depth grows with the input:
one small arithmetic block, reused in a loop. First with frozen hand-built
weights, then with the arithmetic learned by gradient descent. This is
Sections 3.3, 3.4 and 5.3 of the report.

**Result:** exact. The frozen network (30 parameters) made zero errors on every
test, and the version built from learned per-digit blocks made zero errors from
8 to 32 bits, adversarial sets included.

## Code

The code is in the `primenet` package:

| module | what it does |
|---|---|
| `src/primenet/models/loopnet.py` | the frozen Miller-Rabin network (`MillerRabinLoopNet`) |
| `src/primenet/verify.py` | exactness checks against SymPy |
| `src/primenet/recover.py` | can gradient descent recover the hand-built weights? |
| `src/primenet/models/modmul.py`, `src/primenet/distill.py` | learn a whole (a × b) mod m in one pass (fails) |
| `src/primenet/train_block.py` | learn modular addition as one block |
| `src/primenet/models/digitblocks.py`, `src/primenet/train_digits.py` | learn one digit plus a carry |
| `src/primenet/compose.py` | put a learned block inside the loop and score the decider |
| `src/primenet/scaling.py` | test the per-digit decider from 8 to 32 bits |

```bash
python -m primenet.verify --exhaustive --limit 100000
python -m primenet.verify --adversarial
python -m primenet.recover --sweep-temperature
python -m primenet.train_block --bits 8 --limb-bits 8
python -m primenet.train_digits --steps 300000 --batch-size 8192 --lr 0.002
python -m primenet.compose --bits 8 --bases 2
python -m primenet.scaling --bits 8 12 16 24 32
```

## Saved results

| file | report |
|---|---|
| `results/recover_level0.json` | recovering the hand-built weights (3 of 5 runs exact) |
| `results/modadd_8bit.json`, `results/modadd_16bit.json` | the modular-addition block at 8 and 16 bits |
| `results/composed_8bit.json`, `results/composed_16bit.json` | that block inside the loop (exact at 8 bits, MCC 0.168 at 16) |
| `results/digitblocks_8.json` | per-digit blocks: 0 wrong of 131,072 each |
| `results/digit_composed_8bit.json`, `_12bit`, `_16bit` | decider built from per-digit blocks |
| `results/digit_scaling.json`, `results/digit_scaling_32.json` | Tables 5.4 and 5.5: 8 to 32 bits, adversarial sets |

## Side experiment

[`transformer_modmul/`](transformer_modmul/) trained a transformer to do a whole
modular multiplication and looped it. It was not exact enough (best 73.8% at
16 bits), and it is the reason the main work moved to per-digit blocks.
