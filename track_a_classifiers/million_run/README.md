# Track A: 1M train / 1M test run

Train on 1,000,000 integers, test on 1,000,000 different integers, and report
whether the model can tell prime from composite. Self-contained: needs only
`numpy` and `torch`, and does not require installing the `primenet` package.

```bash
python run.py                       # full run, plain loss
python run.py --pos-weight          # up-weight primes (they are ~8% of the data)
python run.py --split random        # random split instead of "train on smaller numbers"
python run.py --n-train 20000 --n-test 20000 --epochs 2   # quick check
```

## Why this fits in memory

Only the raw integers and labels are stored (about 24 MB for 2M numbers).
Encoding to floats happens per mini-batch (4096 rows), so memory stays flat.
Building every encoding up front instead would cost, per 1M numbers:

| encoding | width | full array |
|---|---|---|
| binary | 21 | 84 MB |
| binary + div64 | 85 | 340 MB |
| sparse 32x32 | 1024 | 4.1 GB |

## How to read the results

- **Splits.** Default is `contiguous`: train on 2..1,000,001, test on the next
  million. Test numbers are larger than anything seen in training.
- **Baselines.** `always_composite` scores ~92% accuracy with zero recall, so
  accuracy alone is meaningless here. Use precision, recall and MCC.
- **`hard rej`.** Composites with no prime factor below 100 (`--hard-spf`)
  cannot be caught by a small-prime sieve. A model that rejects these has
  learned something beyond divisibility. Read it together with recall:
  `always_composite` gets a perfect `hard rej` by never saying "prime".
- Results are written to `results/`. The saved runs are:

| file | run |
|---|---|
| `results/plain_loss.json` | binary, binary+div64 and sparse encodings, plain loss |
| `results/weighted_loss.json` | the same, with primes up-weighted (`--pos-weight`) |
| `results/feature_ladder_plain_loss.json` | feature ladder (div16/64/256, +fermat), plain loss |
| `results/feature_ladder_weighted_loss.json` | the same ladder, primes up-weighted |

  The console output of each run is in `logs/` under the same name.
