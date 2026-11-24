"""Turn ``torusnet_learned_sieve.py`` into ``torusnet_kaggle.ipynb``.

The script is split on its ``# %%`` markers: ``# %% [markdown]`` blocks become
markdown cells, everything else becomes code cells. Rerun after any edit::

    python make_notebook.py

Upload the notebook on Kaggle (*File -> Import notebook*), set the accelerator
to GPU and *Run all*.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).parent
SCRIPT = HERE / "torusnet_learned_sieve.py"
OUT = HERE / "torusnet_kaggle.ipynb"


def cell(kind: str, lines: list[str]) -> dict:
    src = "\n".join(lines).strip("\n")
    c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def build() -> dict:
    cells, kind, buf = [], None, []
    for line in SCRIPT.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^# %%( \[markdown\])?\s*$", line)
        if m:
            if kind:
                cells.append(cell(kind, buf))
            kind, buf = ("markdown" if m.group(1) else "code"), []
        elif kind == "markdown":
            buf.append(re.sub(r"^# ?", "", line))
        else:
            buf.append(line)
    if kind:
        cells.append(cell(kind, buf))
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {"accelerator": "gpu", "isInternetEnabled": False},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    nb = build()
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(nb['cells'])} cells)")
