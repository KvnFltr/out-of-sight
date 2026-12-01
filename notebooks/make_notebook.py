"""Generate notebooks/kaggle_main.ipynb (run: python notebooks/make_notebook.py)."""

import json
from pathlib import Path

REF = "v0.2.2-prereg"  # git tag of the pre-registered code; the main runs use exactly this version

MD_INTRO = f"""# Out of Sight: main experiments (Kaggle, 2x T4)

This notebook runs **every main experiment** of the paper and writes `results_main.zip`.

**Before you run it**
1. *Settings → Accelerator → GPU T4 x2*, and *Settings → Internet → On*.
2. Click **Save Version → Save & Run All (Commit)**. The notebook runs in the background, so you can close the tab.
3. When it finishes, open the version → *Output* → download `results_main.zip` (and `checkpoints_main.zip`).

The jobs are cached. If a session stops early, run it again and finished jobs are skipped.
Code version: `{REF}` (pre-registered; see README).
"""

CELLS = [
    ("markdown", MD_INTRO),
    (
        "code",
        f"""!pip install -q "outofsight[torch] @ git+https://github.com/KvnFltr/out-of-sight@{REF}"
!oos --config main --workdir /kaggle/working/oos_work --results /kaggle/working/results kaggle""",
    ),
]


def main() -> None:
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python"},
            "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True},
        },
        "cells": [],
    }
    for i, (kind, src) in enumerate(CELLS):
        cell = {"cell_type": kind, "id": f"c{i}", "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update(outputs=[], execution_count=None)
        nb["cells"].append(cell)
    out = Path(__file__).with_name("kaggle_main.ipynb")
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
