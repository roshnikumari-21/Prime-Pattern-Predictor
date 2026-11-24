# Failure Analysis

Which kinds of numbers does a trained prime predictor get wrong, and why?
This is Section 3.6 and Section 5.5 of the report, and the full write-up is
[`docs/Failure_Analysis_Report.docx`](../docs/Failure_Analysis_Report.docx).

## What it does

`find_failures.py` trains an MLP (two hidden layers of 256, 88,833 parameters)
on numbers below 2²⁴. Its 88 inputs are the 24 binary digits of n and one
"p divides n" flag for each of the first 64 primes (2 to 311). Miller-Rabin
labels the data, balances it, finds hard examples for three rounds of extra
training, and grades the test. It is never an input to the model.

The model is then tested on 388,415 numbers (a random sample, every integer
below 5,000, all base-2 pseudoprimes, prime powers, special forms and hard
semiprimes). Every number is factorised and tagged with 22 composite types and
13 prime types, and every mistake is recorded.

## Main result

All 37,865 mistakes are composites with no prime factor at or below 311.
Trial division by the same 64 primes makes exactly the same 37,865 mistakes.
The model is never wrong on primes, even numbers or Carmichael numbers, and
makes no mistakes below 313² = 97,969.

## Run it

```bash
python failure_analysis/find_failures.py --quick   # 1-2 minute smoke test
python failure_analysis/find_failures.py           # full run, about 3.5 minutes on a laptop CPU
```

Needs only `numpy` and `torch`. The saved run (seed 0) is in `results/`:

| file | contents |
|---|---|
| `results/report.md` | all tables, ready to read |
| `results/summary.json` | every number in the report |
| `results/failures.csv` | every misclassified number, with its factorisation and types |
