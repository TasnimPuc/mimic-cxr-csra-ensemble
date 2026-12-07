"""Results export: private GCS bucket (or a local store folder) -> zip files in /kaggle/working (Output tab).

    results_<stage>.zip   aggregate numbers + figures only -> safe for GitHub (unzip into results/)
    private_<stage>.zip   image/patient-level files (predictions, label tables) and optional weights
                          -> your own backup. NEVER commit, upload or share it (PhysioNet DUA).

Stages: split, relabel, external, ablation, effb4, convnextv2, ensemble, all ("all" -> results_for_github.zip
and private_backup.zip). Only *reading* the bucket is needed, so it also works when the bucket can no longer be
written to. Counts between 1 and 9 in public tables are shown as "<10".
"""
from __future__ import annotations

import fnmatch
import json
import os
import re
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = os.environ.get("CXR_GCS_PROJECT", "mimic-cxr-training")
BUCKET = os.environ.get("CXR_BUCKET", "mimic-384-backup-2026")
OUT_DIR = os.environ.get("CXR_EXPORT_DIR", "/kaggle/working")

DISEASES = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Enlarged Cardiomediastinum", "Fracture",
            "Lung Lesion", "Lung Opacity", "No Finding", "Pleural Effusion", "Pleural Other", "Pneumonia",
            "Pneumothorax", "Support Devices"]
MEMBER_PREFIX = {"effb4": "checkpoints/effb4_512_ft2", "convnextv2": "checkpoints/convnextv2_512_ft2"}
MEMBER_NAME = {"effb4": "EfficientNet-B4", "convnextv2": "ConvNeXtV2-B"}
ENS_PREFIX = "checkpoints/ensemble_ft2"
ENS_PREDS = f"{ENS_PREFIX}/ensemble_ft2_preds.npz"


def _member(p):
    return dict(public=[f"{p}/results/*.csv", f"{p}/DONE.json", f"{p}/history.csv"],
                private=[f"{p}/infer_best.npz", f"{p}/ens_inputs_*.npz", f"{p}/test_preds_*.npz"],
                weights=[f"{p}/best.pt", f"{p}/best_calibrated.pt"])


STAGES = {
    "split": dict(public=["fulltrain_v1/split/meta.json", "fulltrain_v1/split/gold_exclusion_loss.csv"],
                  private=["fulltrain_v1/split/*.parquet", "fulltrain_v2/*.parquet"], weights=[]),
    "relabel": dict(public=["relabel_v1/gate.csv", "relabel_v1/choice.json", "relabel_v1/meta.json",
                            "relabel_v1/gate/llm_rate.json"],
                    private=["relabel_v1/labels_study.parquet", "relabel_v1/chexbert_*.parquet",
                             "relabel_v1/gate/*.parquet"], weights=[]),
    "external": dict(public=["ext512/meta.json"],
                     private=["ext512/labels_all.parquet", "ext512/boxes_all.parquet"], weights=[]),
    "ablation": dict(public=["ablation_v4/results/*.csv", "ablation_v4/jobs/*/DONE.json"], private=[], weights=[]),
    **{k: _member(p) for k, p in MEMBER_PREFIX.items()},
    "ensemble": dict(public=[f"{ENS_PREFIX}/*.csv"], private=[f"{ENS_PREFIX}/*.npz"], weights=[]),
}
PUBLIC_EXT = (".csv", ".json")                      # anything else is never written to the public zip
NOT_COUNT = re.compile(r"epoch|cyc|step|seed|rank|year|minute|views?$|micro|grid|shard|^b$|^k$|boot|width|height|^w$|^h$|"
                       r"auc|ap|f1|map|kappa|^k_|^dk_|thr|thresh|prob|sens|spec|ppv|npv|acc|mae|rho|spearman|alpha|lr$|loss|"
                       r"delta|gain|ci|weight|score|pval|^p$", re.I)


# ----------------------------------------------------------------------------- reading the store
class Reader:
    """Read-only view of the bucket (or of a local store folder: tests / FT_LOCAL_STORE)."""

    def __init__(self, local_root: str | None = None, overlay: str | None = None):
        self.local = local_root or os.environ.get("FT_LOCAL_STORE")
        # files written in this session (ft_core / ensemble notebook mirror) win over the bucket copy
        self.overlay = Path(overlay or os.environ.get("CXR_MIRROR", "/tmp/cxr_mirror"))
        if not self.local:
            from google.cloud import storage
            self.client = storage.Client(project=PROJECT)
            self.bucket = self.client.bucket(BUCKET)

    @staticmethod
    def _walk(root: Path, prefix: str) -> dict:
        if not root.is_dir():
            return {}
        return {p.relative_to(root).as_posix(): p.stat().st_size for p in root.rglob("*")
                if p.is_file() and p.relative_to(root).as_posix().startswith(prefix)}

    def list(self, prefix: str) -> list[tuple[str, int]]:
        if self.local:
            found = self._walk(Path(self.local), prefix)
        else:
            found = {b.name: int(b.size or 0) for b in self.client.list_blobs(BUCKET, prefix=prefix)}
        found.update(self._walk(self.overlay, prefix))
        return sorted(found.items())

    def match(self, pattern: str) -> list[tuple[str, int]]:
        if "*" not in pattern:
            return [x for x in self.list(pattern) if x[0] == pattern]
        prefix = pattern.split("*", 1)[0]
        return [x for x in self.list(prefix) if fnmatch.fnmatchcase(x[0], pattern)]

    def get(self, name: str, dst: Path) -> None:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if (self.overlay / name).is_file():
            shutil.copyfile(self.overlay / name, dst)
        elif self.local:
            shutil.copyfile(Path(self.local) / name, dst)
        else:
            self.bucket.blob(name).download_to_filename(str(dst), timeout=1800)


def inventory(reader: Reader | None = None, depth: int = 2) -> pd.DataFrame:
    """Size of every folder in the store (first `depth` levels) -> decide what else to back up."""
    rd = reader or Reader()
    rows = {}
    for name, size in rd.list(""):
        key = "/".join(name.split("/")[:depth]) if name.count("/") >= depth else name.rsplit("/", 1)[0] + "/"
        n, s = rows.get(key, (0, 0))
        rows[key] = (n + 1, s + size)
    df = pd.DataFrame([(k, n, s / 2**20) for k, (n, s) in rows.items()], columns=["prefix", "files", "MB"])
    return df.sort_values("prefix").reset_index(drop=True).round(1)


# ----------------------------------------------------------------------------- privacy helpers
def suppress_small(df: pd.DataFrame) -> pd.DataFrame:
    """Integer count columns: values 1..9 -> "<10" (aggregate tables only)."""
    out = df.copy()
    for c in out.columns:
        if NOT_COUNT.search(str(c)):
            continue
        s = pd.to_numeric(out[c], errors="coerce")
        if s.notna().sum() == 0 or s.notna().sum() != out[c].notna().sum():
            continue
        v = s.dropna()
        if not np.all(v == np.round(v)) or v.max() < 2:
            continue
        small = s.between(1, 9)
        if small.any():
            out[c] = out[c].astype(object)
            out.loc[small, c] = "<10"
    return out


def _public_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix == ".csv":
        df = suppress_small(pd.read_csv(src))
        df.to_csv(dst, index=False, float_format="%.4f")
    else:
        shutil.copyfile(src, dst)


# ----------------------------------------------------------------------------- report
def _md_table(df: pd.DataFrame, max_rows: int = 60) -> str:
    df = df.head(max_rows)
    fmt = lambda x: f"{x:.4f}" if isinstance(x, (float, np.floating)) and not float(x).is_integer() else str(x)
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "\n".join("| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False))


def ensemble_metrics(npz_path: Path) -> tuple[pd.DataFrame, dict]:
    """Per-class image-level test metrics of the final ensemble (uncertain labels masked)."""
    from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
    z = np.load(npz_path, allow_pickle=True)
    y, labels = z["test_y_raw"], [str(x) for x in z["disease_labels"]]
    rows, curves = [], {}
    for st in ("noTTA", "TTA"):
        if f"ens_{st}_test_prob" not in z.files:
            continue
        p, t = z[f"ens_{st}_test_prob"], z[f"ens_{st}_t_star"] if f"ens_{st}_t_star" in z.files else np.full(len(labels), 0.5)
        for c, d in enumerate(labels):
            m = y[:, c] >= 0
            yy, pp = (y[m, c] >= 0.5).astype(int), p[m, c]
            if yy.sum() == 0 or yy.sum() == len(yy):
                continue
            hit = pp >= t[c]
            tp, fp, fn = int((hit & (yy == 1)).sum()), int((hit & (yy == 0)).sum()), int((~hit & (yy == 1)).sum())
            rows.append(dict(setting=st, finding=d, n=int(m.sum()), positives=int(yy.sum()),
                             AUC=roc_auc_score(yy, pp), AP=average_precision_score(yy, pp),
                             F1=2 * tp / max(2 * tp + fp + fn, 1), threshold=float(t[c])))
            if st == "TTA":
                curves[d] = roc_curve(yy, pp)[:2]
    return pd.DataFrame(rows), curves


def _figures(pub: Path, metrics: pd.DataFrame, curves: dict, histories: dict) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figs, fd = [], pub / "figures"
    fd.mkdir(parents=True, exist_ok=True)
    cmap = plt.get_cmap("tab20")
    if curves:
        fig, ax = plt.subplots(figsize=(7, 6))
        for i, (d, (fpr, tpr)) in enumerate(curves.items()):
            auc = metrics[(metrics.setting == "TTA") & (metrics.finding == d)].AUC.iloc[0]
            ax.plot(fpr, tpr, lw=1.4, color=cmap(i), label=f"{d} ({auc:.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Final ensemble - test ROC (TTA)")
        ax.legend(fontsize=7, loc="lower right"); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(fd / "roc.png", dpi=150); plt.close(fig); figs.append("roc.png")
    if len(metrics):
        pv = metrics.pivot(index="finding", columns="setting", values="AP").sort_values(metrics.setting.iloc[-1])
        fig, ax = plt.subplots(figsize=(8, 6))
        y_ = np.arange(len(pv)); w = 0.4
        for j, (st, col) in enumerate(zip(pv.columns, ("#9ecae1", "#e6550d"))):
            ax.barh(y_ + (j - 0.5) * w, pv[st], height=w, color=col, label=st)
        ax.set_yticks(y_); ax.set_yticklabels(pv.index, fontsize=8)
        ax.set(xlabel="Average precision", title="Final ensemble - per-class AP (test)"); ax.legend(); ax.grid(axis="x", alpha=0.3)
        fig.tight_layout(); fig.savefig(fd / "ap_per_class.png", dpi=150); plt.close(fig); figs.append("ap_per_class.png")
    if histories:
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        for i, (name, h) in enumerate(histories.items()):
            for k, ls in (("sel_map", "-"), ("val_map", ":")):
                if k in h:
                    ax[0].plot(h.epoch, h[k], ls, color=cmap(2 * i), label=f"{name} {k}")
            for k, ls in (("sel_auc", "-"), ("val_auc", ":")):
                if k in h:
                    ax[1].plot(h.epoch, h[k], ls, color=cmap(2 * i), label=f"{name} {k}")
        for a, t in zip(ax, ("mAP", "AUC")):
            a.set(xlabel="epoch", title=f"Training - {t} (selection = val + calib)"); a.grid(alpha=0.3); a.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(fd / "training.png", dpi=150); plt.close(fig); figs.append("training.png")
    return figs


def build_report(pub: Path, ens_npz: Path | None) -> Path:
    tables = pub / "tables"
    md = ["# Results - MIMIC-CXR CSRA ensemble (EfficientNet-B4 + ConvNeXtV2-B, 512 px)", "",
          "*Aggregate results only (no images, no patient-level data). Counts between 1 and 9 are shown as `<10`.*",
          f"*Generated {time.strftime('%Y-%m-%d %H:%M')} by `src/export_core.py`.*", ""]
    metrics, curves = (ensemble_metrics(ens_npz) if ens_npz and ens_npz.exists() else (pd.DataFrame(), {}))
    histories = {}
    for k, p in MEMBER_PREFIX.items():
        f = tables / p / "history.csv"
        if f.exists():
            histories[MEMBER_NAME[k]] = pd.read_csv(f)
    figs = _figures(pub, metrics, curves, histories)
    if len(metrics):
        metrics = suppress_small(metrics)
        metrics.to_csv(tables / "final_ensemble_test_per_class.csv", index=False, float_format="%.4f")
        md += ["## Final ensemble - MIMIC-CXR test (image level)", ""]
        for st in ("TTA", "noTTA"):
            m = metrics[metrics.setting == st]
            if len(m):
                md += [f"**{st}:** mAP {pd.to_numeric(m.AP).mean():.4f} | mean AUC {pd.to_numeric(m.AUC).mean():.4f} "
                       f"| mean F1 {pd.to_numeric(m.F1).mean():.4f} (per-class thresholds from val + calib)", ""]
        md += [_md_table(metrics[metrics.setting == "TTA"].drop(columns="setting")), ""]
    for f in figs:
        md += [f"![{f}](figures/{f})", ""]
    for k, p in MEMBER_PREFIX.items():
        f = tables / p / "DONE.json"
        if f.exists():
            d = json.loads(f.read_text())
            md += [f"**{MEMBER_NAME[k]}:** best selection mAP {d.get('best_sel_map', float('nan')):.4f} | epochs run "
                   f"{d.get('epochs_run')} (cap {d.get('cap')}) | cycles {d.get('cycles')} | "
                   f"{d.get('minutes', 0) / 60:.1f} h", ""]
    abl = sorted(tables.glob("ablation_v4/jobs/*/DONE.json"))
    if abl:
        rows = []
        for f in abl:
            d = json.loads(f.read_text())
            fin = d.get("final") if isinstance(d.get("final"), dict) else {}
            rows.append(dict(arm=d.get("name", f.parent.name), description=d.get("desc", ""),
                             **{k: v for k, v in fin.items() if isinstance(v, (int, float))}))
        md += ["## Ablation round 4 (proxy runs)", "", _md_table(pd.DataFrame(rows)), ""]
    ch = tables / "relabel_v1" / "choice.json"
    if ch.exists():
        c = json.loads(ch.read_text()).get("choice", {})
        md += ["## Relabelling - labeler chosen per class (gate on 687 radiologist-labelled studies)", "",
               _md_table(pd.DataFrame(sorted(c.items()), columns=["finding", "labeler"])), ""]
    md += ["## All result tables", ""]
    for f in sorted(tables.rglob("*.csv")):
        rel = f.relative_to(tables).as_posix()
        try:
            df = pd.read_csv(f)
        except Exception:
            continue
        md += [f"### `{rel}`", "", _md_table(df, max_rows=40) + ("\n\n*(first 40 rows)*" if len(df) > 40 else ""), ""]
    out = pub / "REPORT.md"
    out.write_text("\n".join(md), encoding="utf-8")
    return out


# ----------------------------------------------------------------------------- packaging
def _zip(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dst, "w") as z:
        for p in sorted(src.rglob("*")):
            if p.is_file():
                comp = zipfile.ZIP_STORED if p.suffix in (".pt", ".npz", ".parquet", ".png", ".zip", ".tar") \
                    else zipfile.ZIP_DEFLATED
                z.write(p, p.relative_to(src.parent).as_posix(), compress_type=comp)


def package(stage: str = "all", include_private: bool = True, include_weights: bool = False,
            extra_private: tuple | list = (), out_dir: str | None = None, reader: Reader | None = None,
            log=print) -> dict:
    """Download the stage's files from the store and write the zip(s) to out_dir (default /kaggle/working)."""
    assert stage == "all" or stage in STAGES, f"stage must be 'all' or one of {list(STAGES)}"
    rd, out = reader or Reader(), Path(out_dir or OUT_DIR)
    stages = list(STAGES) if stage == "all" else [stage]
    pub_name, priv_name = ("results_for_github", "private_backup") if stage == "all" else (f"results_{stage}", f"private_{stage}")
    work = out / "_export" / stage
    shutil.rmtree(work, ignore_errors=True)
    pub, priv, raw = work / "results", work / "private", work / "_raw"
    missing, n_pub, n_priv, mb_priv = [], 0, 0, 0.0

    for st in stages:
        for pat in STAGES[st]["public"]:
            hits = rd.match(pat)
            if not hits:
                missing.append(pat)
            for name, _ in hits:
                if not name.endswith(PUBLIC_EXT):
                    continue
                rd.get(name, raw / name)
                _public_copy(raw / name, pub / "tables" / name)
                n_pub += 1
        pats = (STAGES[st]["private"] + (STAGES[st]["weights"] if include_weights else [])) if include_private else []
        for pat in pats:
            hits = rd.match(pat)
            if not hits:
                missing.append(pat)
            for name, size in hits:
                rd.get(name, priv / name)
                n_priv += 1; mb_priv += size / 2**20
    for prefix in (extra_private if include_private else ()):
        for name, size in rd.list(prefix):
            rd.get(name, priv / name)
            n_priv += 1; mb_priv += size / 2**20

    ens = None
    if "ensemble" in stages:
        ens = priv / ENS_PREDS
        if not ens.exists() and rd.match(ENS_PREDS):        # metrics need the predictions even without the private zip
            ens = raw / ENS_PREDS
            rd.get(ENS_PREDS, ens)
    report = build_report(pub, ens)
    _zip(pub, out / f"{pub_name}.zip")
    res = dict(public_zip=str(out / f"{pub_name}.zip"), public_files=n_pub, report=str(report), missing=missing)
    if n_priv:
        _zip(priv, out / f"{priv_name}.zip")
        res.update(private_zip=str(out / f"{priv_name}.zip"), private_files=n_priv, private_MB=round(mb_priv, 1))
    shutil.rmtree(work, ignore_errors=True)
    log(f"public  : {res['public_zip']} ({n_pub} tables + REPORT.md + figures)  -> unzip into the repo (results/)")
    if n_priv:
        log(f"private : {res['private_zip']} ({n_priv} files, {mb_priv:,.0f} MB)  -> your own backup only, NEVER commit")
    if missing:
        log("not found in the store (skipped): " + ", ".join(missing))
    return res
