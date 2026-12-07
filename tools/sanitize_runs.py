"""Executed Kaggle notebooks (with outputs) -> notebooks/runs/ , safe to publish.

    python tools/sanitize_runs.py <downloaded .ipynb> <name>     e.g.  ... eff-512.ipynb run_4_train_effb4

Removes:
  * every image of cells that display radiographs (prediction demos, Grad-CAM examples, dataset preview grids)
  * any other image that is not a chart (only images of cells known to plot metrics are kept)
  * text lines with report text or image / patient / study identifiers
  * widget state and execution metadata
Aggregate tables, logs and metric plots (training curves, ROC, confusion) stay.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "runs"
XRAY_CELLS = re.compile(r"demo_predictions\(|get_xray\(|preview_grid\(|plot_prediction\(")   # cells that show radiographs
CHART_CELLS = re.compile(r"plot_history\(|plot_roc_confusion\(|roc_curve|confusion|subplots|\.plot\(|\.bar|barh\(|\.hist\(|scatter\(")
SENSITIVE = re.compile(r"p1\d/p\d{8}|\bp\d{8}\b|\bs\d{8}\b|/s\d{8}|patient\s*\(?\d{6,}|subject[_ ]?id\D{0,3}\d{6,}|"
                       r"study[_ ]?id\D{0,3}\d{6,}|[0-9a-f]{8}(?:-[0-9a-f]{8}){4}|[0-9a-f]{32}|\.dicom\b|\.dcm\b|"
                       r"udahoron|example (impression|findings)|impression:|findings\+impression:|report_text", re.I)
REMOVED = "[radiograph images removed before publishing]"


def _clean_text(t: str) -> str:
    return "\n".join("[line redacted]" if SENSITIVE.search(l) else l for l in t.split("\n"))


def sanitize(nb):
    for c in nb.cells:
        c.metadata = {k: v for k, v in c.metadata.items() if k in ("tags",)}
        if c.cell_type != "code":
            continue
        c.execution_count = None
        src = c.source
        xray = bool(XRAY_CELLS.search(src)) and not src.startswith("%%writefile")
        keep = [nbformat.v4.new_output("stream", name="stdout", text=REMOVED + "\n")] if xray and c.outputs else []
        for o in c.outputs:
            if o.output_type == "stream":
                o.text = _clean_text(o.text)
                keep.append(o)
            elif o.output_type in ("display_data", "execute_result"):
                data = dict(o.get("data", {}))
                if "image/png" in data and (xray or not CHART_CELLS.search(src)):
                    data.pop("image/png")
                for k in [k for k in data if k.startswith("application/vnd.jupyter.widget")]:
                    data.pop(k)
                if "text/html" in data and SENSITIVE.search("".join(data["text/html"])):
                    data.pop("text/html")
                if "text/plain" in data:
                    data["text/plain"] = _clean_text("".join(data["text/plain"]))
                if data:
                    o["data"] = data
                    o["metadata"] = {}
                    keep.append(o)
            elif o.output_type == "error":
                o.traceback = [_clean_text(t) for t in o.traceback]
                keep.append(o)
        c.outputs = keep
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}}
    nb.metadata.pop("widgets", None)
    return nb


def check(nb) -> list[str]:
    """problems that must not be published (used by the tests)"""
    bad = []
    for i, c in enumerate(nb.cells):
        if c.cell_type != "code":
            continue
        for o in c.get("outputs", []):
            texts = [o.get("text", "")] + ["".join(v) for k, v in o.get("data", {}).items() if k.startswith("text/")]
            if any(SENSITIVE.search(t) for t in texts):
                bad.append(f"cell {i}: identifier / report text")
            xray = XRAY_CELLS.search(c.source) and not c.source.startswith("%%writefile")
            if "image/png" in o.get("data", {}) and (xray or not CHART_CELLS.search(c.source)):
                bad.append(f"cell {i}: non-chart image")
    return bad


def main(src: str, name: str) -> None:
    nb = sanitize(nbformat.read(src, as_version=4))
    problems = check(nb)
    assert not problems, problems
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{name}.ipynb"
    nbformat.write(nb, out)
    print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
