"""LOCAL_STORE: run the notebook from your own downloaded files (a private Kaggle dataset) instead of the bucket.

The files do not need the bucket's folder layout. Every file under the input folder is placed at its bucket path:
  1. a path that already contains a bucket folder (checkpoints/, fulltrain_v1/, relabel_v1/, ...) keeps it;
  2. known file names go to their bucket folder (ens_inputs_effb4512v2.npz -> checkpoints/effb4_512_ft2/, ...);
  3. per-model files (DONE.json, history.csv, results/*.csv, infer_best.npz, best.pt) go to the model named in their
     folder path ("eff"/"b4" -> EfficientNet-B4, "conv" -> ConvNeXtV2; "ft1"/"csra" -> the Stage-2 run).
The store folder holds symlinks (no copies), so it costs no disk space. New results are written into it as real files.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd

ROOTS = ("checkpoints/", "fulltrain_v1/", "fulltrain_v2/", "relabel_v1/", "ext512/", "derived/", "ablation_v4/",
         "cache512/", "thesis/", "deploy/")
FT2 = {"effb4": "checkpoints/effb4_512_ft2", "convnextv2": "checkpoints/convnextv2_512_ft2"}
FT1 = {"effb4": "checkpoints/effb4_512_csra_ft1", "convnextv2": "checkpoints/convnextv2_512_csra_ft1"}
TAGS = {"effb4512v2": FT2["effb4"], "convnextv2512v2": FT2["convnextv2"], "effb4512": FT1["effb4"], "convnextv2512": FT1["convnextv2"]}
BY_NAME = {
    **{n: "fulltrain_v1/split" for n in ("split.parquet", "gold_reflacx.parquet", "gold_pe.parquet", "gold_exclusion_loss.csv")},
    **{n: "fulltrain_v2" for n in ("train_v2.parquet", "boxes_v2.parquet")},
    **{n: "relabel_v1" for n in ("labels_study.parquet", "gate.csv", "choice.json", "chexbert_imp.parquet", "chexbert_full.parquet")},
    **{n: "ext512" for n in ("labels_all.parquet", "boxes_all.parquet")},
    **{n: "derived" for n in ("mimic-cxr-2.1.0-test-set-labeled.csv", "mimic_iv_patients.csv", "mimic-cxr-2.0.0-split.csv.gz",
                              "mimic-cxr-2.0.0-chexpert.csv.gz", "mimic-cxr-2.0.0-metadata.csv.gz", "mimic-cxr-2.0.0-negbio.csv.gz")},
    **{f"metadata_phase_{i}.csv": "derived/reflacx" for i in (1, 2, 3)},
    **{n: "derived/pe_severity" for n in ("consensus_image_edema_severity.csv", "expert_report_edema_severity.csv",
                                          "regex_report_edema_severity.csv")},
    "final_ensemble.pt": "deploy",
}
MEMBER_FILES = re.compile(r"^(DONE\.json|history\.csv|infer_(best|final)\.npz|best\.pt|final\.pt|best_calibrated\.pt)$")

# what each stage reads (export works with any subset; missing files are listed, not fatal)
CHECKLIST = {
    "ensemble (required)": [f"{FT2['effb4']}/ens_inputs_effb4512v2.npz", f"{FT2['convnextv2']}/ens_inputs_convnextv2512v2.npz"],
    "ensemble (gold evaluation)": ["fulltrain_v1/split/split.parquet", "fulltrain_v1/split/gold_reflacx.parquet",
                                   "fulltrain_v1/split/gold_pe.parquet", "derived/mimic-cxr-2.1.0-test-set-labeled.csv",
                                   "derived/reflacx/metadata_phase_1.csv", "derived/pe_severity/consensus_image_edema_severity.csv"],
    "ensemble (data counts)": ["fulltrain_v2/train_v2.parquet", "fulltrain_v2/boxes_v2.parquet"],
    "ensemble (Stage-2 comparison, optional)": [f"{FT1['effb4']}/ens_inputs_effb4512.npz", f"{FT1['convnextv2']}/ens_inputs_convnextv2512.npz"],
    "export (members)": [f"{p}/{f}" for p in FT2.values() for f in ("DONE.json", "history.csv")],
}


def _member(parts: list[str]) -> str | None:
    s = "/".join(parts).lower()
    m = "convnextv2" if "conv" in s else "effb4" if ("eff" in s or "b4" in s) else None
    if m is None:
        return None
    return (FT1 if ("ft1" in s or "csra" in s) else FT2)[m]


def place(rel: str) -> str | None:
    """bucket path for a file at `rel` (relative to the input folder), or None if unknown"""
    rel = rel.replace("\\", "/")
    for r in ROOTS:                                            # 1. already in the bucket layout
        i = rel.find(r)
        if i == 0 or (i > 0 and rel[i - 1] == "/"):
            return rel[i:]
    parts, name = rel.split("/")[:-1], rel.rsplit("/", 1)[-1]
    if name in BY_NAME:                                        # 2. known names
        return f"{BY_NAME[name]}/{name}"
    if name.startswith("ensemble_ft2_"):
        return f"checkpoints/ensemble_ft2/{name}"
    m = re.match(r"^(ens_inputs|test_preds)_(effb4512v2|convnextv2512v2|effb4512|convnextv2512)\.npz$", name)
    if m:
        return f"{TAGS[m.group(2)]}/{name}"
    m = re.match(r"^(effb4512v2|convnextv2512v2)_(.+\.csv)$", name)       # Kaggle working copies: <tag>_<table>.csv
    if m:
        return f"{TAGS[m.group(1)]}/results/{m.group(2)}"
    m = re.match(r"^history_(effb4|convnextv2)\.csv$", name)
    if m:
        return f"{FT2[m.group(1)]}/history.csv"
    m = re.match(r"^infer_(effb4|convnextv2)_(best|final)\.npz$", name)
    if m:
        return f"{FT2[m.group(1)]}/infer_{m.group(2)}.npz"
    mem = _member(parts)                                       # 3. per-model files, model from the folder names
    if mem and MEMBER_FILES.match(name):
        return f"{mem}/{name}"
    if mem and parts and parts[-1] == "results" and name.endswith(".csv"):
        return f"{mem}/results/{name}"
    return None


def build_store(input_root: str, store_dir: str) -> pd.DataFrame:
    """symlink every recognised file of input_root into store_dir at its bucket path -> table of what went where"""
    root, out, rows, seen = Path(input_root), Path(store_dir), [], {}
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        dst = place(rel)
        if dst is None:
            rows.append(dict(file=rel, store_path="", status="not used"))
            continue
        if dst in seen:
            rows.append(dict(file=rel, store_path=dst, status=f"duplicate of {seen[dst]}"))
            continue
        seen[dst] = rel
        t = out / dst
        t.parent.mkdir(parents=True, exist_ok=True)
        if t.is_symlink() or t.exists():
            t.unlink()
        os.symlink(p.resolve(), t)
        rows.append(dict(file=rel, store_path=dst, status="ok"))
    return pd.DataFrame(rows, columns=["file", "store_path", "status"])


def checklist(store_dir: str) -> pd.DataFrame:
    s = Path(store_dir)
    return pd.DataFrame([dict(used_by=k, file=f, found="yes" if (s / f).exists() else "MISSING")
                         for k, fs in CHECKLIST.items() for f in fs])
