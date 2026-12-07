import os, re, json, numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, multilabel_confusion_matrix

WORK_DIR  = "/kaggle/working"
LOCAL_DIR = f"{WORK_DIR}/ens_inputs"; os.makedirs(LOCAL_DIR, exist_ok=True)   # nijer download kora file ekhane rakhle GCS-e jabe na
MEMBERS = {   # naam: (GCS prefix, file tag)  -- ft2 run
    "EffNet-B4":  ("checkpoints/effb4_512_ft2",      "effb4512v2"),
    "ConvNeXtV2": ("checkpoints/convnextv2_512_ft2", "convnextv2512v2"),
}
MEMBERS_V1 = {"EffNet-B4": ("checkpoints/effb4_512_csra_ft1", "effb4512"), "ConvNeXtV2": ("checkpoints/convnextv2_512_csra_ft1", "convnextv2512")}
# ^ cell 12g (v1 vs v2): v1-o same 2 model (B4 + ConvNeXt) -- fair tulona; na thakle skip
for _n, (_pre, _tag) in MEMBERS.items():
    _dst = f"{LOCAL_DIR}/ens_inputs_{_tag}.npz"
    if not os.path.exists(_dst):
        assert bucket_download(f"{_pre}/ens_inputs_{_tag}.npz", _dst), f"{_n}: ens_inputs_{_tag}.npz GCS-e nei (cell 16 chalao)"

D = {}
for _n, (_pre, _tag) in MEMBERS.items():
    _z = np.load(f"{LOCAL_DIR}/ens_inputs_{_tag}.npz"); D[_n] = {k: _z[k] for k in _z.files}
SEL_MODE = "val+calib"   # selection set: "val+calib" (recommended) | "val" (v3-er moto)
for _n in D:                 # val_* -> valonly_* copy ; SEL_MODE val+calib hole val_* = val + calib (shob selection code ei 'val' use kore)
    for _k in [k for k in list(D[_n]) if k.startswith("val_")]:
        D[_n]["valonly_" + _k[4:]] = D[_n][_k]
        if SEL_MODE == "val+calib": D[_n][_k] = np.concatenate([D[_n][_k], D[_n]["calib_" + _k[4:]]])
ENS_USE = None     # None = shob member (EffNet-B4 + ConvNeXtV2)
NAMES  = [n for n in MEMBERS if ENS_USE is None or n in ENS_USE]
LABELS = [str(x) for x in D[NAMES[0]]["disease_labels"]]
C = len(LABELS)

def _patient(paths):
    pid = [re.search(r"/p(\d{8})/s", p) for p in paths]
    return np.array([m.group(1) if m else p for m, p in zip(pid, paths)])

def build_split(split):
    paths = {n: D[n][f"{split}_image_path"] for n in NAMES}
    for n, p in paths.items(): assert pd.Index(p).is_unique, f"{n}: duplicate image_path"
    common = paths[NAMES[0]]
    for n in NAMES[1:]: common = common[np.isin(common, paths[n])]
    idx = {n: pd.Series(np.arange(len(paths[n])), index=paths[n]).loc[common].to_numpy() for n in NAMES}
    y = D[NAMES[0]][f"{split}_y_raw"][idx[NAMES[0]]]
    for n in NAMES[1:]: assert np.array_equal(y, D[n][f"{split}_y_raw"][idx[n]]), f"{n}: label mismatch -- alignment bhul"
    out = dict(path=common, y=y, y_old=D[NAMES[0]][f"{split}_y_old"][idx[NAMES[0]]], view=D[NAMES[0]][f"{split}_view"][idx[NAMES[0]]].astype(str),
               study=D[NAMES[0]][f"{split}_study_id"][idx[NAMES[0]]],
               lat=D[NAMES[0]][f"{split}_is_lateral"][idx[NAMES[0]]].astype(float), patient=_patient(common), L={"noTTA": {}, "TTA": {}}, views={})
    for n in NAMES:
        sel = [str(v) for v in D[n]["tta_selected"]]
        out["L"]["noTTA"][n] = D[n][f"{split}_logit_orig"][idx[n]]
        out["L"]["TTA"][n]   = np.mean([D[n][f"{split}_logit_{v}"][idx[n]] for v in sel], 0)
        out["views"][n] = {str(v): D[n][f"{split}_logit_{v}"][idx[n]] for v in D[n]["views"]}
    return out

S = {sp: build_split(sp) for sp in ("val", "test", "valonly", "calib", "reflacx", "pe", "vindr_test")}
print({sp: len(S[sp]["y"]) for sp in S}, "| TTA views:", {n: [str(v) for v in D[n]["tta_selected"]] for n in NAMES})
