"""Builds notebooks/kaggle_run.ipynb (the whole pipeline in one notebook) from tools/cells/ + src/. No drift:

    python tools/build_notebooks.py           # write notebooks/kaggle_run.ipynb
    python tools/build_notebooks.py --check   # exit 1 if the notebook is out of date (CI)

tools/cells/order.txt lists the notebook, one entry per line:
    md:<file>          markdown cell                       py:<file>     code cell
    src:<module.py>    "%%writefile <module.py>" cell with src/<module.py>
    section:<n>_<stage>   all files of tools/cells/<n>_<stage>/ in name order: 00_intro.md first, then a
                          need([...]) cell from need.txt, then every *.md / *.py. Code cells get "%%stage <stage>"
                          so they only run when <stage> is in RUN (magic defined in _common/stage_magic.py).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
CELLS = ROOT / "tools" / "cells"
OUT = ROOT / "notebooks" / "kaggle_run.ipynb"
META = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}}


def section(folder: str) -> list:
    d = CELLS / folder
    stage = folder.split("_", 1)[1]
    out = [nbf.v4.new_markdown_cell((d / "00_intro.md").read_text().rstrip())]
    need = [l.strip() for l in (d / "need.txt").read_text().splitlines() if l.strip()] if (d / "need.txt").exists() else []
    if need:
        out.append(nbf.v4.new_code_cell(f"%%stage {stage}\nneed({json.dumps(need)})"))
    for f in sorted(d.iterdir()):
        if f.name == "00_intro.md" or f.suffix not in (".md", ".py"):
            continue
        if f.suffix == ".md":
            out.append(nbf.v4.new_markdown_cell(f.read_text().rstrip()))
        else:
            out.append(nbf.v4.new_code_cell(f"%%stage {stage}\n" + f.read_text().rstrip()))
    return out


def build() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    for line in (CELLS / "order.txt").read_text().splitlines():
        if not line.strip():
            continue
        kind, arg = line.split(":", 1)
        if kind == "md":
            nb.cells.append(nbf.v4.new_markdown_cell((CELLS / arg).read_text().rstrip()))
        elif kind == "py":
            nb.cells.append(nbf.v4.new_code_cell((CELLS / arg).read_text().rstrip()))
        elif kind == "src":
            nb.cells.append(nbf.v4.new_code_cell(f"%%writefile {arg}\n" + (ROOT / "src" / arg).read_text().rstrip()))
        elif kind == "section":
            nb.cells.extend(section(arg))
        else:
            raise ValueError(f"unknown entry {line!r}")
    for i, c in enumerate(nb.cells):                       # stable ids -> no diff noise on rebuild
        c["id"] = f"cell-{i:03d}"
    nb.metadata = META
    return nb


def main(check: bool = False) -> int:
    text = nbf.writes(build()) + "\n"
    if check:
        if not OUT.exists() or OUT.read_text(encoding="utf-8") != text:
            print("notebooks/kaggle_run.ipynb is out of date: run python tools/build_notebooks.py")
            return 1
        return 0
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print("wrote", OUT.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main(check="--check" in sys.argv))
