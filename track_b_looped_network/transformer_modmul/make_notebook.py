"""Bundle ``transformer_modmul.py`` into an uploadable Kaggle notebook.

The notebook embeds a copy of the script in its first cell, so it goes stale
the moment the script changes. Rerun this after any edit::

    python make_notebook.py

Output: ``transformer_modmul_kaggle.ipynb`` -- upload it with *File -> Upload notebook* on
Kaggle, set the accelerator to GPU, and run the cells in order.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent
SCRIPT = HERE / "transformer_modmul.py"
OUT = HERE / "transformer_modmul_kaggle.ipynb"


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def md(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }


def build() -> dict:
    script = SCRIPT.read_text(encoding="utf-8")
    cells = [
        md(
            "# Transformer modmul — learned modular arithmetic, looped into a primality "
            "decider\n"
            "\n"
            "Set **Settings → Accelerator → GPU**, then run the cells in "
            "order. Everything is written to `/kaggle/working`, so the "
            "checkpoints, `phase4_*.json` and `phase4_*.md` come back as "
            "notebook outputs.\n"
            "\n"
            "Read `track_b_looped_network/transformer_modmul/README.md` in the repo for what the numbers mean. "
            "The short version: check that the `(exact mulmod)` oracle rows "
            "read MCC 1.000 before believing anything else in the tables.\n"
        ),
        md("## 1. Write the script to disk\n"),
        code("%%writefile transformer_modmul.py\n" + script),
        code("import torch\n"
             "print(torch.__version__, torch.cuda.is_available())\n"
             "print(torch.cuda.get_device_name(0) if torch.cuda.is_available()"
             " else 'NO GPU — set Settings > Accelerator > GPU')\n"),
        md(
            "## 2. Smoke test (~3 min)\n"
            "\n"
            "Nothing learns at this size. The point is that every stage runs "
            "and the oracle rows read 1.000.\n"
        ),
        code("!python transformer_modmul.py --quick\n"),
        md(
            "## 2b. Small-range check (75 min total budget) — run this first\n"
            "\n"
            "The cheapest honest test of whether a learned block can give a "
            "good MCC at all. Trains **only** the `longform` block, on 6- to "
            "12-bit moduli, then scores primality on **every integer from 2 "
            "to 4095** at its natural prime density (about 14% prime, like "
            "`the 1M run`), plus the balanced and adversarial sets. "
            "The exact controls (`trial_div_sqrt`, `... (exact mulmod)`) must "
            "read MCC 1.000; the `LEARNED mulmod` rows are the result.\n"
            "\n"
            "Look at `per_op_teacher` in the `compose` table first. A 12-bit "
            "Fermat test chains about 18 multiplications, so per-op exactness "
            "of roughly 0.99 or better is what a good MCC needs. If it is "
            "well below that, a wider range will not work either.\n"
        ),
        code("!python transformer_modmul.py --stages modmul,compose,decide "
             "--formats longform --format longform \\\n"
             "    --min-bits 6 --max-bits 12 --decide-bits 12 "
             "--decide-range 2 4096 --range-n 4094 \\\n"
             "    --total-budget 75 --reserve-minutes 15 "
             "--out phase4_small.json\n"),
        md(
            "## 3. The real run (260 min total budget)\n"
            "\n"
            "Trains all three rungs of the depth ladder at 16 bits, loops the "
            "deepest one through Fermat and Miller–Rabin, and scores the "
            "result against the baselines and the adversarial suite.\n"
            "\n"
            "`--total-budget` is the whole run's wall-clock time in minutes. "
            "It is split across the training runs (`longform` gets the most), "
            "and each run's learning-rate and width schedule is fitted to its "
            "share, so every run finishes annealed and at full width. Check "
            "the `steps` and `minutes` columns of the ladder table.\n"
        ),
        code("!python transformer_modmul.py --total-budget 260 "
             "--out phase4_16bit.json\n"),
        md(
            "## 4. The scaling run (420 min total budget)\n"
            "\n"
            "Same code, wider numbers. This is where error compounding should "
            "show up, and where `hard_composites` becomes a strong control "
            "(smallest-factor floor 2047 instead of 127). It needs much more "
            "time than 16 bits: `longform` steps cost about twice as much. "
            "Kaggle's GPU quota is weekly as well as per session, so check "
            "what you have left first.\n"
        ),
        code("!python transformer_modmul.py --max-bits 24 --decide-bits 24 "
             "--min-bits 8 \\\n"
             "    --adv-limit 1000000 --modexp-bits 16 --total-budget 420 "
             "\\\n"
             "    --out phase4_24bit.json\n"),
        md("## 5. Show the reports\n"),
        code("from pathlib import Path\n"
             "from IPython.display import Markdown, display\n"
             "\n"
             "for path in sorted(Path('.').glob('phase4_*.md')):\n"
             "    display(Markdown(f'---\\n# {path.name}\\n'))\n"
             "    display(Markdown(path.read_text()))\n"),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    OUT.write_text(json.dumps(build(), indent=1), encoding="utf-8")
    kb = OUT.stat().st_size / 1024
    print(f"wrote {OUT} ({kb:.0f} KB, script is {SCRIPT.stat().st_size/1024:.0f} KB)")
