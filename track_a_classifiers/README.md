# Track A: Learned Classifiers

Ordinary fixed-depth models (logistic regression and MLPs) trained to label a
number prime or composite, given more and more number-theoretic input
features. This is Section 3.2 and Section 5.2 of the report.

**Result:** no learned model beat plain trial division. All of the accuracy
came from the divisibility features that were given as input, and every model
stayed at chance on composites that have no small factor.

## Code

The code is in the `primenet` package:

| module | what it does |
|---|---|
| `src/primenet/models/fixeddepth.py` | MLP, ResNet and transformer models |
| `src/primenet/train.py` | the fixed-depth experiment (binary vs residues input) |
| `src/primenet/classify.py` | the feature ladder |
| `src/primenet/encodings.py` | binary, residue, divisibility-flag and sparse encodings |

```bash
python -m primenet.train --model mlp --encoding binary   --bits 30 --out track_a_classifiers/results/mlp_binary_30.json
python -m primenet.train --model mlp --encoding residues --bits 30 --out track_a_classifiers/results/mlp_residues_30.json
python -m primenet.classify --bits 30 --out track_a_classifiers/results/classifier_ladder_30.json
```

The large 1M train / 1M test run is a separate script: see
[`million_run/`](million_run/).

## Saved results

| file | report |
|---|---|
| `results/mlp_binary_30.json` | Fig 5.2, Fig 5.3: MLP on binary input (MCC 0.370) |
| `results/mlp_residues_30.json` | Section 5.2.1: same MLP with remainders as input (MCC 0.812) |
| `results/classifier_ladder_30.json` | Table 5.2, Fig 5.4: the feature ladder |
| `results/classifier_ladder_30.log` | console output of the ladder run |
| `million_run/results/*.json` | Table 5.3, Fig 5.5: the 1M train / 1M test run |
