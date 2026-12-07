"""[ft2 = ft512 + notun label (relabel_v1) + VinDr/NODE21 + box attention + VinDr external test]
MIMIC-CXR full training @512 (EffNet-B4 / ConvNeXtV2-B / ViT-B16): strongAug + CSRA head + NegBio-disagreement
down-weight + pos_weight<=15 + uncertain mask. DDP (2 GPU), cosine, GCS resume.
+ split builder (train / calib 5% / gold patient exclusion), gold eval (radiologist test, REFLACX, PE-severity)."""
import os, io, json, time, math, copy, random, fcntl, tarfile, threading, re, subprocess, contextlib
from collections import OrderedDict
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
from torch.amp import autocast, GradScaler

# ======================= config =======================
GCS_PROJECT  = os.environ.get("CXR_GCS_PROJECT", "mimic-cxr-training")        # set in the notebook config cell
CACHE_BUCKET = os.environ.get("CXR_BUCKET", "mimic-384-backup-2026")   # your private bucket
SRC_BUCKET   = "mimic-cxr-jpg-2.1.0.physionet.org"
FT           = os.environ.get("FT_PREFIX", "fulltrain_v1")                 # GCS: split / gold
WORK         = os.environ.get("FT_WORK", "/kaggle/working/ft")
IMG_DIR      = os.environ.get("FT_IMG_DIR", "/tmp/cache_512")
SPLIT_LOCAL  = f"{WORK}/split.parquet"
V2_LOCAL, BOX_LOCAL = f"{WORK}/train_v2.parquet", f"{WORK}/boxes_v2.parquet"    # ft2: MIMIC (notun label) + VinDr + NODE21 table
FT2, RL_PATH, EXT = "fulltrain_v2", "relabel_v1/labels_study.parquet", "ext512"
EXT_FRAC   = float(os.environ.get("FT_EXT_FRAC", 0.15))    # epoch-e external image-er bhag (ablation proxy-te ~25% chhilo; full data-y oversample)
BOX_LAMBDA = float(os.environ.get("FT_BOX_LAMBDA", 0.1))   # ablation r4 winner
ECM_AORTA  = os.environ.get("FT_ECM_AORTA", "1") == "1"    # VinDr Aortic enlargement -> ECM (+box)
BOX_GRID, MAX_BOX = 64, 24
RES          = int(os.environ.get("FT_RES", 512))
C512_PREFIX, SHARD_SIZE = "cache512", 5000
PRETRAINED   = os.environ.get("FT_PRETRAINED", "1") == "1"
MAX_STEPS    = int(os.environ.get("FT_MAX_STEPS", 0))          # test only
USE_COMPILE  = os.environ.get("FT_COMPILE", "1") == "1"
NUM_WORKERS  = int(os.environ.get("FT_NUM_WORKERS", 3))
CALIB_FRAC, SPLIT_SEED = 0.05, 2026

ARCHS = {   # v3 hyper-param (LR / layer decay / drop-path) + ablation winner
    "effb4":      dict(timm="tf_efficientnet_b4.ns_jft_in1k",          name="EffNet-B4",  lr=2e-4,    layer_decay=0.85, drop_path=0.3, epochs=100, cycle=8,  ema=0.9999),
    "convnextv2": dict(timm="convnextv2_base.fcmae_ft_in22k_in1k_384", name="ConvNeXtV2", lr=1e-4,    layer_decay=0.9,  drop_path=0.2, epochs=100, cycle=8,  ema=0.9999),
    "vit":        dict(timm="vit_base_patch16_224.mae",                name="ViT-B16",    lr=1.25e-4, layer_decay=0.65, drop_path=0.2, epochs=100, cycle=12, ema=0.9999),
}
MODEL = os.environ.get("FT_MODEL", "effb4")
A = dict(ARCHS[MODEL]); A["timm"] = os.environ.get("FT_TIMM", A["timm"])   # FT_TIMM = test-e choto model
if os.environ.get("FT_EPOCHS"): A["epochs"] = int(os.environ["FT_EPOCHS"])
if os.environ.get("FT_CYCLE"): A["cycle"] = int(os.environ["FT_CYCLE"])
# schedule (v3: 100 epoch cap + patience 20) : warmup -> cosine cycle (A["cycle"] epoch) -> warm restart (peak x0.5, cycle-e meaningful
# gain na hole best weights restore kore) -> ... ; best-er por PATIENCE epoch meaningful gain (> MIN_DELTA) na hole STOP
PATIENCE_EPOCHS = float(os.environ.get("FT_PATIENCE", 20))
MIN_DELTA, RESTART_WARMUP, RESTART_DECAY, MIN_PEAK = 5e-4, 300, 0.5, 1 / 16
TAG = f"{MODEL}512v2"                                                    # ens_inputs_<TAG>.npz
CKPT = f"checkpoints/{MODEL}_512_ft2"                                    # GCS checkpoint prefix
GLOBAL_BATCH, WD, HEAD_DROP, GRAD_CLIP = 32, 0.05, 0.2, 1.0
WARMUP, MIN_LR_FRAC = 1500, 0.01
PW_MAX, NB_W = 15.0, 0.5
CSRA_LAM, CSRA_TEMPS = 0.1, (1, 99)
EVALS_PER_EPOCH = 2                                                      # v3: adha epoch por por eval (raw + EMA, je-ta bhalo)
EPOCH1_GATE = None if os.environ.get("FT_GATE", "1") == "0" else {"map": 0.33, "auc": 0.78}                                 # v3: epoch 1-er por val ei-er niche hole run bondho (None = off)
SYNC_BN = os.environ.get("FT_SYNC_BN", "1") == "1"                       # EffNet BN: 2 GPU-te global batch 32-er stat (v3 single-GPU batch 32-er moto)
CKPT_MIN = float(os.environ.get("FT_CKPT_MIN", 30))                                                            # minute por por resume checkpoint
TTA_VIEWS = {"orig": (1.00, 0.0), "zoom": (0.95, 0.0), "rot+": (1.00, 5.0), "rot-": (1.00, -5.0)}
TTA_CANDIDATES = {"none": ["orig"], "orig+zoom": ["orig", "zoom"], "orig+rot": ["orig", "rot+", "rot-"], "all4": ["orig", "zoom", "rot+", "rot-"]}
TTA_MIN_GAIN = 3e-4

# ======================= labels =======================
DISEASE_LABELS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Enlarged Cardiomediastinum", "Fracture",
                  "Lung Lesion", "Lung Opacity", "No Finding", "Pleural Effusion", "Pleural Other", "Pneumonia",
                  "Pneumothorax", "Support Devices"]
TARGET5 = ["Enlarged Cardiomediastinum", "Fracture", "Lung Lesion", "Pleural Other", "Consolidation"]
SEVERITY_GRADED = ["Atelectasis", "Cardiomegaly", "Pleural Effusion", "Consolidation", "Edema", "Pneumothorax", "Pneumonia"]
NF = DISEASE_LABELS.index("No Finding"); NCLS = len(DISEASE_LABELS)
ST_COLS  = [f"st_{d}" for d in DISEASE_LABELS]     # 1 pos | 0 explicit neg | -1 uncertain | 2 blank (CheXpert)
NB_COLS  = [f"nb_{d}" for d in DISEASE_LABELS]     # ft2: 2nd-best labeler (relabel_v1 nb_) ; ext = st
OST_COLS = [f"ost_{d}" for d in DISEASE_LABELS]    # ft2: purono CheXpert label (report / dual-label eval)
SEV_COLS = [f"severity_{d}" for d in SEVERITY_GRADED]
SEV_LABELS = ["Mild", "Moderate", "Severe"]
def y_raw(st): return np.where(st == 1, 1.0, np.where(st == -1, -1.0, 0.0)).astype(np.float32)   # v3 convention

# ======================= storage =======================
class Conflict(Exception): pass
MIRROR = os.environ.get("CXR_MIRROR", "/tmp/cxr_mirror")   # local copy of every result file (csv/json/npz) -> export_core zips it
def _mirror(local, path):                                   # even if the bucket cannot be written any more
    if path.endswith((".csv", ".json", ".npz")) and "/locks" not in path:
        try:
            import shutil; dst = os.path.join(MIRROR, path); os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copyfile(local, dst)
        except Exception: pass
class Store:
    """GCS cache bucket. FT_LOCAL_STORE env thakle local folder (test)."""
    def __init__(self):
        self.local = os.environ.get("FT_LOCAL_STORE")
        if not self.local:
            from google.cloud import storage
            from requests.adapters import HTTPAdapter
            self.client = storage.Client(project=GCS_PROJECT)
            ad = HTTPAdapter(pool_connections=128, pool_maxsize=128)
            self.client._http.mount("https://", ad); self.client._http.mount("http://", ad)
            self.b = self.client.bucket(CACHE_BUCKET)
    def _p(self, path):
        p = os.path.join(self.local, path); os.makedirs(os.path.dirname(p), exist_ok=True); return p
    def exists(self, path): return os.path.exists(self._p(path)) if self.local else self.b.blob(path).exists()
    def upload(self, local, path, if_absent=False):
        _mirror(local, path)
        if self.local:
            p = self._p(path)
            if if_absent and os.path.exists(p): raise Conflict(path)
            import shutil; shutil.copyfile(local, p + ".tmp"); os.replace(p + ".tmp", p); return
        from google.api_core.exceptions import PreconditionFailed
        try: self.b.blob(path).upload_from_filename(local, if_generation_match=0 if if_absent else None, timeout=900)
        except PreconditionFailed: raise Conflict(path)
    def download(self, path, local):
        os.makedirs(os.path.dirname(local) or ".", exist_ok=True)
        if self.local:
            if not os.path.exists(self._p(path)): return False
            import shutil; shutil.copyfile(self._p(path), local); return True
        blob = self.b.blob(path)
        if not blob.exists(): return False
        blob.download_to_filename(local, timeout=900); return True
    def list(self, prefix):
        if self.local:
            out = []
            for r_, _, fs in os.walk(self.local):
                for f_ in fs:
                    rel = os.path.relpath(os.path.join(r_, f_), self.local)
                    if rel.startswith(prefix) and not rel.endswith(".tmp"): out.append(rel)
            return sorted(out)
        return sorted(b.name for b in self.client.list_blobs(CACHE_BUCKET, prefix=prefix))
    def write_json(self, path, d):
        loc = f"{WORK}/_tmp_{os.getpid()}.json"; os.makedirs(WORK, exist_ok=True)
        with open(loc, "w") as f: json.dump(d, f)
        self.upload(loc, path); os.remove(loc)
    def read_json(self, path):
        loc = f"{WORK}/_tmpr_{os.getpid()}.json"
        if not self.download(path, loc): return None
        with open(loc) as f: d = json.load(f)
        os.remove(loc); return d

def src_bucket():
    from google.cloud import storage
    from requests.adapters import HTTPAdapter
    cli = storage.Client(project=GCS_PROJECT)
    ad = HTTPAdapter(pool_connections=64, pool_maxsize=64); cli._http.mount("https://", ad)
    return cli.bucket(SRC_BUCKET, user_project=GCS_PROJECT)

CSV_SPLIT, CSV_CHX, CSV_META, CSV_NB = ("mimic-cxr-2.0.0-split.csv.gz", "mimic-cxr-2.0.0-chexpert.csv.gz",
                                         "mimic-cxr-2.0.0-metadata.csv.gz", "mimic-cxr-2.0.0-negbio.csv.gz")
def get_src_csv(store, name):
    loc = f"{WORK}/{name}"
    if os.path.exists(loc) or store.download(f"derived/{name}", loc): return loc
    src_bucket().blob(name).download_to_filename(loc); store.upload(loc, f"derived/{name}")
    return loc

# ======================= severity regex (v3) =======================
DISEASE_SYNONYMS = {"Atelectasis": [r"atelectasis"], "Cardiomegaly": [r"cardiomegaly", r"enlarged heart"],
    "Pleural Effusion": [r"pleural effusion", r"effusion"], "Consolidation": [r"consolidation"],
    "Edema": [r"pulmonary edema", r"\bedema\b"], "Pneumothorax": [r"pneumothorax"], "Pneumonia": [r"pneumonia"]}
SEV_WORDS = {3: ["large", "severe", "extensive", "massive", "marked"], 2: ["moderate"], 1: ["trace", "minimal", "small", "mild", "slight"]}
NEGATION = [r"\bno\b", r"without", r"free of", r"resolved", r"resolution of"]
def extract_severity(text, disease):
    if not isinstance(text, str): return 0, False
    text = text.lower(); level = 0; matched = False
    for sent in re.split(r'(?<=[.!?])\s+', text):
        if not any(re.search(s, sent) for s in DISEASE_SYNONYMS[disease]): continue
        if any(re.search(n, sent) for n in NEGATION): continue
        for lvl, words in SEV_WORDS.items():
            if any(re.search(rf"\b{w}\b", sent) for w in words): level = max(level, lvl); matched = True
    return level, matched

# ======================= gold sets: REFLACX / PE-severity =======================
PHYSIONET = {"reflacx": ("reflacx-xray-localization/1.0.0", [f"main_data/metadata_phase_{i}.csv" for i in (1, 2, 3)]),
             "pe_severity": ("mimic-cxr-pe-severity/1.0.1", ["consensus_image_edema_severity.csv", "expert_report_edema_severity.csv",
                                                             "regex_report_edema_severity.csv"])}
def fetch_physionet(store, user, pw, log=print):
    """REFLACX metadata + PE-severity csv: GCS derived/-e thakle sheta, na hole PhysioNet theke wget (credential) -> derived/"""
    out = {}
    for key, (proj, files) in PHYSIONET.items():
        for f in files:
            gpath = f"derived/{key}/{os.path.basename(f)}"; loc = f"{WORK}/{key}/{os.path.basename(f)}"
            if not (os.path.exists(loc) or store.download(gpath, loc)):
                assert user and pw, "PHYSIONET_USER / PHYSIONET_PASS secret nei"
                os.makedirs(os.path.dirname(loc), exist_ok=True)
                url = f"https://physionet.org/files/{proj}/{f}"
                r = subprocess.run(["wget", "-q", "--user", user, "--password", pw, "-O", loc, url], capture_output=True)
                if r.returncode != 0 or os.path.getsize(loc) == 0:
                    raise RuntimeError(f"download fail: {url} (access / username / password dekho)")
                store.upload(loc, gpath); log(f"  downloaded {url}")
            out.setdefault(key, []).append(loc)
    return out

def _norm(s): return re.sub(r"[^a-z0-9]", "", str(s).lower())
REFLACX_MAP = {     # amader class -> REFLACX label (phase 1 / phase 2-3 naam, normalized)
    "Fracture": ["fracture", "acutefracture"], "Lung Lesion": ["mass", "nodule", "lungnoduleormass"],
    "Consolidation": ["consolidation"], "Enlarged Cardiomediastinum": ["widemediastinum", "abnormalmediastinalcontour"],
    "Pleural Other": ["pleuralthickening"], "Pleural Effusion": ["pleuraleffusion"],
    "Pleural (any)": ["pleuraleffusion", "pleuralthickening", "pleuralabnormality"],
    "Cardiomegaly": ["enlargedcardiacsilhouette"], "Atelectasis": ["atelectasis"], "Pneumothorax": ["pneumothorax"],
    "Edema": ["pulmonaryedema"],
    "Lung Opacity": ["consolidation", "groundglassopacity", "atelectasis", "pulmonaryedema", "interstitiallungdisease", "mass", "nodule", "lungnoduleormass"],
    "Support Devices": ["supportdevices"]}
GOLD_SCORE = {"Pleural (any)": ["Pleural Effusion", "Pleural Other"]}      # derived class -> max(prob)
REFLACX_CLASSES = list(REFLACX_MAP)

def parse_reflacx(paths):
    """reading-level -> image-level (dicom). class prottek reader-er certainty >= k hole positive; reader majority (>= 0.5)."""
    reads = []
    for p in paths:
        ph = int(re.search(r"phase_(\d)", p).group(1)); df = pd.read_csv(p)
        cols = {_norm(c): c for c in df.columns}
        for _, r in df.iterrows():
            row = dict(dicom_id=str(r["dicom_id"]), subject_id=int(str(r["subject_id"]).lstrip("p")), split=str(r["split"]), phase=ph)
            for cls, names in REFLACX_MAP.items():
                present = [cols[n] for n in names if n in cols]
                if not present: row[cls] = np.nan; continue
                if cls == "Support Devices":
                    v = r[present[0]]; row[cls] = 5.0 if (str(v).lower() in ("true", "1", "1.0")) else 0.0
                else:
                    row[cls] = float(np.nanmax(pd.to_numeric(r[present], errors="coerce").to_numpy(dtype=float)))
            reads.append(row)
    R = pd.DataFrame(reads)
    g = R.groupby("dicom_id"); out = g[["subject_id", "split"]].first()
    out["n_readers"] = g.size()
    for k in (4, 3):
        for cls in REFLACX_CLASSES:
            pos = (R[cls] >= k).astype(float).where(R[cls].notna())
            m = pos.groupby(R["dicom_id"]).mean()
            out[f"g{k}_{cls}"] = np.where(m.isna(), np.nan, (m >= 0.5).astype(float))
    return out.reset_index(), R

def _ids(df):
    """PE csv: id column normalize (int), grade column khuje ber kora"""
    d = df.copy(); low = {c.lower(): c for c in d.columns}
    for k in ("subject_id", "study_id"):
        if k in low: d[k] = pd.to_numeric(d[low[k]].astype(str).str.lstrip("ps"), errors="coerce").astype("Int64")
    if "dicom_id" in low: d["dicom_id"] = d[low["dicom_id"]].astype(str)
    num = [c for c in d.columns if c.lower() not in ("subject_id", "study_id", "dicom_id") and pd.api.types.is_numeric_dtype(d[c])]
    pref = [c for c in num if any(s in c.lower() for s in ("sever", "edema", "grade", "label"))]
    d["grade"] = pd.to_numeric(d[(pref or num)[-1]], errors="coerce")
    return d

def parse_pe(paths):
    out = {}
    for p in paths:
        src = os.path.basename(p).split("_")[0]           # consensus / expert / regex
        df = _ids(pd.read_csv(p)); df["source"] = src; out[src] = df
    return out

# ======================= split builder =======================
def build_split(store, phys_user=None, phys_pass=None, log=print, allow_build=True, gold_mode="patient", overwrite=False):
    """shob row (377k): label + NegBio + severity (pura dataset) + role.
    gold_mode: train theke ki bad -- "patient" (gold patient-er shob image, leakage nei) | "study" (gold study-r shob view) | "image" (shudhu gold image)"""
    os.makedirs(WORK, exist_ok=True)
    key = f"{FT}/split/split.parquet"
    if not overwrite and store.download(key, SPLIT_LOCAL):
        log("split.parquet GCS theke (agei banano)")
        for f in ("gold_reflacx.parquet", "gold_pe.parquet"): store.download(f"{FT}/split/{f}", f"{WORK}/{f}")
        return pd.read_parquet(SPLIT_LOCAL)
    if not allow_build: raise RuntimeError(f"{key} nei -- age split-builder notebook chalao")
    t0 = time.time()
    split = pd.read_csv(get_src_csv(store, CSV_SPLIT)); chx = pd.read_csv(get_src_csv(store, CSV_CHX))
    meta = pd.read_csv(get_src_csv(store, CSV_META), usecols=["dicom_id", "ViewPosition"])
    nb = pd.read_csv(get_src_csv(store, CSV_NB))
    pat_loc = f"{WORK}/mimic_iv_patients.csv"; assert store.download("derived/mimic_iv_patients.csv", pat_loc)
    df = (chx.merge(split, on=["subject_id", "study_id"], how="left").merge(meta, on="dicom_id", how="left")
             .merge(pd.read_csv(pat_loc), on="subject_id", how="left"))
    for d in DISEASE_LABELS: df[f"st_{d}"] = np.where(df[d].isna(), 2, df[d]).astype(np.int8)
    nb = nb[["study_id"] + DISEASE_LABELS].drop_duplicates("study_id")
    m = df[["study_id"]].merge(nb.assign(_has=1), on="study_id", how="left"); has = m["_has"].notna().to_numpy()
    for d in DISEASE_LABELS:
        df[f"nb_{d}"] = np.where(has, np.where(m[d].isna(), 2, m[d]), df[f"st_{d}"]).astype(np.int8)
    df["Gender"] = df["gender"].map({"F": 1.0, "M": 0.0}); df["Age"] = df["anchor_age"].astype(float).clip(0, 90)
    df["IsLateral"] = df["ViewPosition"].isin(["LATERAL", "LL"]).astype(np.float32)
    df["file"] = df["dicom_id"].astype(str) + ".jpg"
    df["image_path"] = [f"files/p{str(s)[:2]}/p{s}/s{t}/{d}.jpg" for s, t, d in zip(df.subject_id, df.study_id, df.dicom_id)]
    log(f"labels: {len(df):,} row | {time.time()-t0:.0f}s -- severity regex (pura dataset) cholche...")
    rep_loc = f"{WORK}/mimic_cxr_reports.parquet"; assert store.download("derived/mimic_cxr_reports.parquet", rep_loc)
    rep = pd.read_parquet(rep_loc).drop_duplicates("study_id").set_index("study_id")["report_text"]
    for d in SEVERITY_GRADED:
        col = np.zeros(len(df), np.int64); idx = np.where((df[d] == 1.0).to_numpy())[0]
        sids = df.study_id.to_numpy()[idx]; cache = {}
        for s in np.unique(sids):
            lvl, ok = extract_severity(rep.get(s), d); cache[s] = lvl if ok else 0
        col[idx] = [cache[s] for s in sids]; df[f"severity_{d}"] = col
    log(f"  severity shesh | {time.time()-t0:.0f}s")
    # ---- gold ----
    files = fetch_physionet(store, phys_user, phys_pass, log)
    rfx, _ = parse_reflacx(files["reflacx"]); pe = parse_pe(files["pe_severity"])
    gold_dcm = set(rfx.dicom_id.astype(str)); gold_std = set(df.loc[df.dicom_id.isin(gold_dcm), "study_id"].astype(int))
    for src in ("consensus", "expert"):
        if src not in pe: continue
        if "dicom_id" in pe[src]: gold_dcm |= set(pe[src].dicom_id.dropna().astype(str))
        if "study_id" in pe[src]: gold_std |= set(pe[src].study_id.dropna().astype(int))
    if "expert" in pe and "study_id" in pe["expert"]:                          # expert = report-level -> study-r shob image
        gold_dcm |= set(df.loc[df.study_id.isin(pe["expert"].study_id.dropna().astype(int)), "dicom_id"].astype(str))
    gold_std |= set(df.loc[df.dicom_id.isin(gold_dcm), "study_id"].astype(int))
    gold_pat = set(df.loc[df.study_id.isin(gold_std), "subject_id"].astype(int))
    tr_mask = df.split == "train"
    masks = {"patient": tr_mask & df.subject_id.isin(gold_pat), "study": tr_mask & df.study_id.isin(gold_std),
             "image": tr_mask & df.dicom_id.isin(gold_dcm)}
    rows = []                                                     # gold bad dile train-er koto positive hariye jay
    for d in DISEASE_LABELS:
        pos = tr_mask & (df[f"st_{d}"] == 1); r = dict(disease=d, target="*" if d in TARGET5 else "", train_pos=int(pos.sum()))
        for k, mk in masks.items(): r[f"lost_{k}"] = int((pos & mk).sum()); r[f"lost_{k}_%"] = round(100 * (pos & mk).sum() / max(pos.sum(), 1), 2)
        rows.append(r)
    LOSS = pd.DataFrame(rows)
    log("\n===== gold exclusion: train split theke hariye jawa positive (mode onujayi) =====")
    log(f"image bad: " + " | ".join(f"{k} {int(mk.sum()):,} ({100*mk.sum()/tr_mask.sum():.2f}%)" for k, mk in masks.items()))
    log(LOSS.to_string(index=False))
    log(f"-> gold_mode = {gold_mode}  (patient = leakage nei; study = same exam-er onno view-o bad; image = shudhu gold image, same patient-er onno study train-e thake -> gold eval-e kichu leakage)")
    LOSS.to_csv(f"{WORK}/gold_exclusion_loss.csv", index=False)
    gold_rows = masks[gold_mode]
    rest = np.sort(df.loc[tr_mask & ~gold_rows, "subject_id"].unique())
    calib_pat = set(np.random.default_rng(SPLIT_SEED).permutation(rest)[:int(round(CALIB_FRAC * len(rest)))])
    df["role"] = np.select([df.split == "validate", df.split == "test", gold_rows, tr_mask & df.subject_id.isin(calib_pat)],
                           ["val", "test", "gold", "calib"], "train")
    keep = ["subject_id", "study_id", "dicom_id", "file", "image_path", "split", "role", "ViewPosition", "Age", "Gender", "IsLateral"] + ST_COLS + NB_COLS + SEV_COLS
    df = df[keep].reset_index(drop=True)
    df.to_parquet(SPLIT_LOCAL, index=False)
    rfx.to_parquet(f"{WORK}/gold_reflacx.parquet", index=False)
    pe_all = pd.concat([v.assign(source=k) for k, v in pe.items()], ignore_index=True)
    pe_all = pe_all[[c for c in ["source", "subject_id", "study_id", "dicom_id", "grade"] if c in pe_all]]
    pe_all.to_parquet(f"{WORK}/gold_pe.parquet", index=False)
    try:
        store.upload(SPLIT_LOCAL, key, if_absent=not overwrite)
        for f in ("gold_reflacx.parquet", "gold_pe.parquet", "gold_exclusion_loss.csv"): store.upload(f"{WORK}/{f}", f"{FT}/split/{f}")
        store.write_json(f"{FT}/split/meta.json", dict(gold_mode=gold_mode, calib_frac=CALIB_FRAC, seed=SPLIT_SEED, built=time.strftime("%Y-%m-%d %H:%M")))
        log(f"split + gold GCS-e rakha holo ({FT}/split/) | {time.time()-t0:.0f}s")
    except Conflict:
        store.download(key, SPLIT_LOCAL); df = pd.read_parquet(SPLIT_LOCAL); log("onno account age banieche -> oita nilam")
    return df

def build_v2(store, log=print):
    """ft2 table: MIMIC (st_/nb_ = relabel_v1 notun label, ost_ = purono CheXpert) + VinDr/NODE21 (train + ablation holdout -> 'train_ext',
    VinDr test -> 'vindr_test', shudhu eval) + box table. GCS fulltrain_v2/-e ekbar (shob account same)."""
    os.makedirs(WORK, exist_ok=True)
    if store.download(f"{FT2}/train_v2.parquet", V2_LOCAL) and store.download(f"{FT2}/boxes_v2.parquet", BOX_LOCAL):
        log("train_v2 + boxes_v2 GCS theke"); return pd.read_parquet(V2_LOCAL)
    sp = pd.read_parquet(SPLIT_LOCAL)
    def get(p):
        loc = f"{WORK}/{os.path.basename(p)}"; assert os.path.exists(loc) or store.download(p, loc), f"GCS-e nei: {p}"; return pd.read_parquet(loc)
    rl = get(RL_PATH).drop_duplicates("study_id").set_index("study_id"); ext = get(f"{EXT}/labels_all.parquet"); bx = get(f"{EXT}/boxes_all.parquet")
    R = rl.reindex(sp.study_id); has = R["st_Atelectasis"].notna().to_numpy()
    if (~has).any(): log(f"  WARN: {int((~has).sum())} image-er study relabel-e nei -> purono label")
    for d in DISEASE_LABELS:
        sp[f"ost_{d}"] = sp[f"st_{d}"].astype(np.int8)
        sp[f"st_{d}"] = np.where(has, R[f"st_{d}"].fillna(2), sp[f"st_{d}"]).astype(np.int8)
        sp[f"nb_{d}"] = np.where(has, R[f"nb_{d}"].fillna(2), sp[f"nb_{d}"]).astype(np.int8)
    sp["dataset"] = "mimic"
    e = ext.copy(); e["role"] = np.where(e.role == "ext_test", "vindr_test", "train_ext")
    assert not ((e.dataset == "node21") & (e.role == "vindr_test")).any()
    if ECM_AORTA and "st_ECM_aorta" in e:
        v = e.dataset == "vindr"; e.loc[v, "st_Enlarged Cardiomediastinum"] = e.loc[v, "st_ECM_aorta"].fillna(-1)
    out = pd.DataFrame(dict(subject_id=-(np.arange(len(e)) + 1), study_id=-(np.arange(len(e)) + 1), dicom_id=e.file.str[:-4].to_numpy(), file=e.file.to_numpy(),
                            image_path=e.file.to_numpy(), split=e.role.to_numpy(), role=e.role.to_numpy(), ViewPosition="EXT", dataset=e.dataset.to_numpy(),
                            Age=e.Age.astype(float).clip(0, 90).to_numpy(), Gender=e.Gender.astype(float).to_numpy(), IsLateral=np.float32(0)))
    for d in DISEASE_LABELS:
        v = e[f"st_{d}"].fillna(-1).astype(np.int8).to_numpy(); out[f"st_{d}"] = v; out[f"nb_{d}"] = v; out[f"ost_{d}"] = v
    for c in SEV_COLS: out[c] = 0
    df = pd.concat([sp, out[[c for c in sp.columns if c in out.columns]]], ignore_index=True)
    st = df.set_index("file")
    b = bx[bx.file.isin(set(df.loc[df.role == "train_ext", "file"])) & bx.cls.isin(DISEASE_LABELS)].copy()
    if not ECM_AORTA: b = b[~b.class_name.astype(str).str.lower().str.contains("aortic")]
    lab = np.array([st.at[f, f"st_{c}"] for f, c in zip(b.file, b.cls)]) if len(b) else np.zeros(0)
    b = b[lab == 1][["file", "dataset", "cls", "class_name", "x0", "y0", "x1", "y1"]].reset_index(drop=True)
    df.to_parquet(V2_LOCAL, index=False); b.to_parquet(BOX_LOCAL, index=False)
    for loc, key in ((V2_LOCAL, "train_v2.parquet"), (BOX_LOCAL, "boxes_v2.parquet")):
        try: store.upload(loc, f"{FT2}/{key}", if_absent=True)
        except Conflict: store.download(f"{FT2}/{key}", loc)
    log(f"train_v2: {len(df):,} row | {df.groupby(['dataset', 'role']).size().to_dict()} | box {len(b):,}")
    return pd.read_parquet(V2_LOCAL)

def ensure_ext512(store, dest=None, threads=8, log=print):
    """VinDr (train+test) + NODE21 shard -> IMG_DIR (vd_/nd_ prefix, MIMIC-er sathe collision nei)"""
    from concurrent.futures import ThreadPoolExecutor
    dest = dest or IMG_DIR; os.makedirs(dest, exist_ok=True)
    tars = [p for p in store.list(f"{EXT}/vindr/shards_v2/") if p.endswith(".tar")] + [p for p in store.list(f"{EXT}/node21/shards/") if p.endswith(".tar")]
    mark = lambda p: os.path.join(dest, "." + p.replace("/", "_"))
    with open(os.path.join(dest, ".ext_lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        todo = [p for p in tars if not os.path.exists(mark(p))]
        def one(p):
            loc = os.path.join(dest, "_dl_" + p.replace("/", "_")); store.download(p, loc)
            with tarfile.open(loc) as tf:
                try: tf.extractall(dest, filter="data")
                except TypeError: tf.extractall(dest)
            os.remove(loc); open(mark(p), "w").close()
        if todo:
            t0 = time.time()
            with ThreadPoolExecutor(threads) as ex: list(ex.map(one, todo))
            log(f"ext512: {len(todo)} shard -> {dest} | {(time.time()-t0)/60:.1f} min")
    log(f"ext512 ready ({len(tars)} shard)")

def box_array(tr):
    """train row -> (MAX_BOX, 5) [cls, x0, y0, x1, y1] (ext512 512-coord); box nei = -1"""
    out = np.full((len(tr), MAX_BOX, 5), -1, np.float32)
    if not os.path.exists(BOX_LOCAL): return out, 0
    b = pd.read_parquet(BOX_LOCAL); fi = pd.Series(np.arange(len(tr)), index=tr.file.to_numpy())
    b = b[b.file.isin(fi.index)]; cnt = np.zeros(len(tr), int); n = 0
    for r, c, x0, y0, x1, y1 in zip(fi.loc[b.file].to_numpy(), b.cls.map({d: i for i, d in enumerate(DISEASE_LABELS)}).to_numpy(), b.x0, b.y0, b.x1, b.y1):
        if cnt[r] >= MAX_BOX: continue
        out[r, cnt[r]] = (c, x0, y0, x1, y1); cnt[r] += 1; n += 1
    return out, n

def data_counts(df, log=print):
    """dataset x role x class: image + positive (notun label; MIMIC-e purono label-o) + mask"""
    rfx = pd.read_parquet(f"{WORK}/gold_reflacx.parquet"); pe = pd.read_parquet(f"{WORK}/gold_pe.parquet")
    grp = OrderedDict()
    m = df[df.dataset == "mimic"]
    for r in ("train", "calib", "val", "test"): grp[f"MIMIC {r}"] = m[m.role == r]
    grp["MIMIC gold: REFLACX img"] = m[m.dicom_id.isin(set(rfx.dicom_id.astype(str)))]
    pe_d = set(pe.loc[pe.source == "consensus", "dicom_id"].dropna().astype(str)) if "dicom_id" in pe else set()
    pe_s = set(pe.loc[pe.source.isin(["expert", "consensus"]), "study_id"].dropna().astype(int)) if "study_id" in pe else set()
    grp["MIMIC gold: PE img"] = m[m.dicom_id.isin(pe_d) | m.study_id.isin(pe_s)]
    for ds in ("vindr", "node21"): grp[f"{ds} train(+hold)"] = df[(df.dataset == ds) & (df.role == "train_ext")]
    grp["vindr TEST (external)"] = df[(df.dataset == "vindr") & (df.role == "vindr_test")]
    rows = []
    for k, g in grp.items():
        r = OrderedDict(set=k, images=len(g))
        for d in DISEASE_LABELS:
            s = g[f"st_{d}"]; r[d] = "mask" if len(g) and (s == -1).all() else int((s == 1).sum())
        rows.append(r)
    T1 = pd.DataFrame(rows).set_index("set").T
    rows = []
    for k in ("MIMIC train", "MIMIC calib", "MIMIC val", "MIMIC test"):
        g = grp[k]; rows.append(OrderedDict(set=k, **{d: f"{int((g[f'ost_{d}'] == 1).sum())} -> {int((g[f'st_{d}'] == 1).sum())}" for d in DISEASE_LABELS}))
    T2 = pd.DataFrame(rows).set_index("set").T
    rows = []
    for k in ("MIMIC train", "MIMIC test", "vindr train(+hold)", "node21 train(+hold)", "vindr TEST (external)"):
        g = grp[k]; rows.append(OrderedDict(set=k, **{d: int((g[f"st_{d}"] == -1).sum()) for d in DISEASE_LABELS}))
    T3 = pd.DataFrame(rows).set_index("set").T
    R4 = OrderedDict()
    for cls in REFLACX_CLASSES:
        c4, c3 = f"g4_{cls}", f"g3_{cls}"
        R4[cls] = dict(images=int(rfx[c4].notna().sum()), pos_c4=int((rfx[c4] == 1).sum()), pos_c3=int((rfx[c3] == 1).sum()),
                       pos_c4_testsplit=int(((rfx[c4] == 1) & (rfx.split.astype(str) == "test")).sum()))
    T4 = pd.DataFrame(R4).T
    log("===== 1. image + POSITIVE count (notun label; external = radiologist label; mask = loss/eval-e ignore) =====")
    log(T1.to_string())
    log("\n===== 2. MIMIC positive: purono CheXpert -> notun label =====")
    log(T2.to_string())
    log("\n===== 3. uncertain / mask (-1) count =====")
    log(T3.to_string())
    log("\n===== 4. REFLACX gold positive (radiologist image dekhe; certainty >= 4 main, >= 3 sensitivity) =====")
    log(T4.to_string())
    if "grade" in pe:
        log("\n===== 5. PE-severity grade distribution =====")
        log(pe.groupby(["source", "grade"]).size().unstack(fill_value=0).to_string())
    if os.path.exists(BOX_LOCAL):
        b = pd.read_parquet(BOX_LOCAL); log("\n===== 6. training box (positive label-er) =====")
        log(b.groupby(["cls", "dataset"]).size().unstack(fill_value=0).to_string())
    return dict(positive=T1, old_new=T2, mask=T3, reflacx=T4)

def split_summary(df, log=print):
    rows = []
    for r in ["train", "calib", "gold", "val", "test"]:
        s = df[df.role == r]; row = dict(role=r, images=len(s), patients=s.subject_id.nunique())
        for d in TARGET5: row[d[:14]] = int((s[f"st_{d}"] == 1).sum())
        rows.append(row)
    t = pd.DataFrame(rows); log(t.to_string(index=False))
    ntr = df.split.eq("train").sum()
    log(f"train split theke bad: gold {int((df.role=='gold').sum()):,} img ({100*(df.role=='gold').sum()/ntr:.1f}%) + "
        f"calib {int((df.role=='calib').sum()):,} img ({100*(df.role=='calib').sum()/ntr:.1f}%)")
    return t

def gold_summary(df, log=print):
    rfx = pd.read_parquet(f"{WORK}/gold_reflacx.parquet"); pe = pd.read_parquet(f"{WORK}/gold_pe.parquet")
    log(f"REFLACX: {len(rfx):,} image | {rfx.subject_id.nunique():,} patient | split: {rfx.split.value_counts().to_dict()} | "
        f"reader/image: {rfx.n_readers.value_counts().sort_index().to_dict()}")
    rows = []
    for cls in REFLACX_CLASSES:
        a = rfx[f"g4_{cls}"]; b = rfx[f"g3_{cls}"]
        rows.append(dict(cls=cls, labelled=int(a.notna().sum()), pos_cert4=int((a == 1).sum()), pos_cert3=int((b == 1).sum())))
    log(pd.DataFrame(rows).to_string(index=False))
    log("PE-severity: " + ", ".join(f"{s}={int((pe.source == s).sum())} row (grade {pe.loc[pe.source==s,'grade'].value_counts().sort_index().to_dict()})" for s in pe.source.unique()))
    miss = set(rfx.dicom_id) - set(df.dicom_id)
    log(f"REFLACX dicom MIMIC label-e nei: {len(miss)}")

# ======================= 512 cache (shard) =======================
def c512(f): return f"{C512_PREFIX}/{f}"
def shard_name(i): return c512(f"shards/{i:04d}.tar")
def cache512_manifest(store):
    loc = f"{WORK}/c512_manifest.parquet"
    if os.path.exists(loc) or store.download(c512("manifest.parquet"), loc): return pd.read_parquet(loc)
    raise RuntimeError("cache512 manifest nei -- age cache512-build notebook chalao")
def cache512_status(store, log=print):
    man = cache512_manifest(store); n = int(man.shard.max()) + 1
    done = [i for i in range(n) if store.exists(shard_name(i))]
    log(f"512 cache: {len(done)}/{n} shard | image {man[man.shard.isin(done)].shape[0]:,}/{len(man):,}")
    return man, n, sorted(set(range(n)) - set(done))

def _to512(data):
    from PIL import Image
    img = Image.open(io.BytesIO(data)); img.draft("L", (512, 512))
    out = io.BytesIO(); img.convert("L").resize((512, 512), Image.BICUBIC).save(out, format="JPEG", quality=90)
    return out.getvalue()

def build_shard(store, man, i, src, threads=24, log=print):
    from concurrent.futures import ThreadPoolExecutor
    rows = man[man.shard == i]
    def one(r):
        rel = f"files/p{str(r.subject_id)[:2]}/p{r.subject_id}/s{r.study_id}/{r.dicom_id}.jpg"
        for k in range(4):
            try: return r.file, _to512(src.blob(rel).download_as_bytes(timeout=120))
            except Exception:
                if k == 3: return r.file, None
                time.sleep(2 * (k + 1))
    t0 = time.time()
    with ThreadPoolExecutor(threads) as ex: res = list(ex.map(one, rows.itertuples()))
    loc = f"{WORK}/shard_{i:04d}.tar"; fail = [f for f, b in res if b is None]
    with tarfile.open(loc, "w") as tf:
        for f, b in res:
            if b is None: continue
            ti = tarfile.TarInfo(f); ti.size = len(b); ti.mtime = int(time.time()); tf.addfile(ti, io.BytesIO(b))
    store.upload(loc, shard_name(i)); os.remove(loc)
    log(f"shard {i:04d}: {len(rows)-len(fail)}/{len(rows)} img | {(time.time()-t0)/60:.1f} min" + (f" | FAIL {len(fail)}" if fail else ""))

def complete_cache512(store, threads=24, log=print):
    """baki shard thakle banay (ek process; onek shard baki thakle cache512-build notebook dui account-e chalano druto)"""
    man, n, missing = cache512_status(store, log)
    if os.path.exists(SPLIT_LOCAL):
        sp = pd.read_parquet(SPLIT_LOCAL, columns=["file", "role"]); out = sp[~sp.file.isin(set(man.file))]
        log(f"split-er image manifest-e nei: {len(out)}" + (f" -> role {out.role.value_counts().to_dict()}" if len(out) else " (shob cover)"))
    if not missing: log("512 cache complete"); return
    src = src_bucket()
    for i in missing:
        if not store.exists(shard_name(i)): build_shard(store, man, i, src, threads, log)
    cache512_status(store, log)

def ensure_cache512(store, dest=None, threads=8, log=print):
    """shob shard (377k image, ~18 GB) dest-e (file lock: dui process ek shathe na)"""
    from concurrent.futures import ThreadPoolExecutor
    dest = dest or IMG_DIR; os.makedirs(dest, exist_ok=True)
    with open(os.path.join(dest, ".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        man = cache512_manifest(store); n = int(man.shard.max()) + 1
        todo = [i for i in range(n) if not os.path.exists(os.path.join(dest, f".shard_{i:04d}"))]
        if not todo: log(f"512 cache local-e ready ({dest})"); return
        missing = [i for i in todo if not store.exists(shard_name(i))]
        assert not missing, f"512 shard GCS-e nei: {missing[:10]} (split-builder-er cache cell chalao)"
        t0 = time.time()
        def one(i):
            loc = os.path.join(dest, f"_dl_{i:04d}.tar"); store.download(shard_name(i), loc)
            with tarfile.open(loc) as tf:
                try: tf.extractall(dest, filter="data")
                except TypeError: tf.extractall(dest)
            os.remove(loc); open(os.path.join(dest, f".shard_{i:04d}"), "w").close()
        with ThreadPoolExecutor(threads) as ex: list(ex.map(one, todo))
        log(f"512 cache: {len(todo)} shard namano holo -> {dest} | {(time.time()-t0)/60:.1f} min")

# ======================= dataset + GPU aug =======================
class CXRDataset(Dataset):
    """uint8 grayscale (1,H,W); aug + normalize GPU-te"""
    def __init__(self, df, boxes=None):
        self.files = df["file"].to_numpy().copy()
        self.boxes = boxes if boxes is not None else np.full((len(df), 1, 5), -1, np.float32)
        self.state = df[ST_COLS].to_numpy(np.int8).copy(); self.nb = df[NB_COLS].to_numpy(np.int8).copy()
        self.sev = df[SEV_COLS].fillna(0).to_numpy(np.int64).copy()
        age = df["Age"].to_numpy(np.float32); g = df["Gender"].to_numpy(np.float32)
        self.age_k, self.age = (~np.isnan(age)).astype(np.float32), np.nan_to_num(age / 90.0).astype(np.float32)
        self.gen_k, self.gen = (~np.isnan(g)).astype(np.float32), np.nan_to_num(g).astype(np.float32)
        self.lat = df["IsLateral"].to_numpy(np.float32).copy()
    def __len__(self): return len(self.files)
    def __getitem__(self, i):
        from torchvision.io import decode_jpeg, read_file, ImageReadMode
        img = decode_jpeg(read_file(os.path.join(IMG_DIR, self.files[i])), mode=ImageReadMode.GRAY)
        if img.shape[-2:] != (RES, RES):
            img = F.interpolate(img[None].float(), size=(RES, RES), mode="bilinear", align_corners=False)[0].round().clamp(0, 255).to(torch.uint8)
        f = lambda a: torch.tensor(float(a[i]))
        return (img, torch.from_numpy(self.state[i].copy()), torch.from_numpy(self.nb[i].copy()), torch.from_numpy(self.sev[i].copy()),
                f(self.age), f(self.age_k), f(self.gen), f(self.gen_k), f(self.lat), torch.tensor(i), torch.from_numpy(self.boxes[i].copy()))

STRONG_AUG = dict(area=(0.70, 1.0), ratio=(0.90, 1.10), rot=10.0, trans=0.05, shear=5.0, bc=0.25, gamma=(0.8, 1.25), blur_p=0.2, sharp_p=0.2, noise_p=0.2)

def norm_stats():
    try:
        import timm; c = timm.models.get_pretrained_cfg(A["timm"]); return tuple(c.mean), tuple(c.std)
    except Exception: return (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

def _gauss_blur(x, sigma):
    B, _, H, W = x.shape; k = 5
    r = torch.arange(k, device=x.device, dtype=x.dtype) - k // 2
    g = torch.exp(-(r[None] ** 2) / (2 * sigma[:, None] ** 2)); g = g / g.sum(1, keepdim=True)
    y = x.reshape(1, B, H, W)
    y = F.conv2d(F.pad(y, (2, 2, 0, 0), mode="reflect"), g.view(B, 1, 1, k), groups=B)
    y = F.conv2d(F.pad(y, (0, 0, 2, 2), mode="reflect"), g.view(B, 1, k, 1), groups=B)
    return y.reshape(B, 1, H, W)

class GPUAug:
    def __init__(self, device, channels_last=True):
        m, s = norm_stats(); self.cl = channels_last
        self.mean = torch.tensor(m, device=device).view(1, 3, 1, 1); self.std = torch.tensor(s, device=device).view(1, 3, 1, 1)
    def _norm(self, x):
        x = (x.expand(-1, 3, -1, -1) - self.mean) / self.std
        return x.contiguous(memory_format=torch.channels_last) if self.cl else x.contiguous()
    def eval(self, u8): return self._norm(u8.float() / 255.0)
    @torch.no_grad()
    def train(self, u8, return_theta=False):
        a = STRONG_AUG; x = u8.float() / 255.0; B, dev = x.size(0), x.device
        U = lambda lo, hi: torch.empty(B, device=dev).uniform_(lo, hi)
        area = U(*a["area"]); ratio = torch.exp(U(math.log(a["ratio"][0]), math.log(a["ratio"][1])))
        sx = torch.sqrt(area * ratio).clamp(max=1.0); sy = torch.sqrt(area / ratio).clamp(max=1.0)
        tx = (1 - sx) * U(-1, 1) + 2 * a["trans"] * U(-1, 1); ty = (1 - sy) * U(-1, 1) + 2 * a["trans"] * U(-1, 1)
        th = torch.deg2rad(U(-a["rot"], a["rot"])); sh = torch.tan(torch.deg2rad(U(-a["shear"], a["shear"])))
        c, s = torch.cos(th), torch.sin(th)
        theta = torch.stack([torch.stack([sx * c, sx * (c * sh - s), tx], 1), torch.stack([sy * s, sy * (s * sh + c), ty], 1)], 1)
        x = F.grid_sample(x, F.affine_grid(theta, list(x.shape), align_corners=False), mode="bilinear", padding_mode="zeros", align_corners=False)
        v = lambda t: t.view(B, 1, 1, 1)
        x = x * v(U(1 - a["bc"], 1 + a["bc"])); mm = x.mean((2, 3), keepdim=True); x = ((x - mm) * v(U(1 - a["bc"], 1 + a["bc"])) + mm).clamp(0, 1)
        x = x.clamp_min(1e-6) ** v(torch.exp(U(math.log(a["gamma"][0]), math.log(a["gamma"][1]))))
        r = U(0, 1); bl = _gauss_blur(x, U(0.4, 1.0))
        x = torch.where(v(r < a["blur_p"]), bl, x)
        x = torch.where(v((r >= a["blur_p"]) & (r < a["blur_p"] + a["sharp_p"])), x + v(U(0.3, 1.0)) * (x - bl), x)
        x = x + torch.randn_like(x) * v(U(0.005, 0.02) * (U(0, 1) < a["noise_p"]).float())
        return (self._norm(x.clamp(0, 1)), theta) if return_theta else self._norm(x.clamp(0, 1))
    def warp(self, x, zoom, deg):
        """TTA (v3): normalized input-e zoom / rotate, border kalo"""
        if zoom == 1.0 and deg == 0.0: return x
        fill = (-self.mean / self.std).to(x.dtype)
        t = math.radians(deg); c, s = math.cos(t) * zoom, math.sin(t) * zoom
        theta = torch.tensor([[c, -s, 0.0], [s, c, 0.0]], dtype=x.dtype, device=x.device).unsqueeze(0).expand(x.size(0), -1, -1)
        y = F.grid_sample(x - fill, F.affine_grid(theta, list(x.shape), align_corners=False), mode="bilinear", padding_mode="zeros", align_corners=False) + fill
        return y.contiguous(memory_format=torch.channels_last) if self.cl else y.contiguous()

# ======================= model =======================
class CSRAHead(nn.Module):
    """class-specific residual attention (Zhu & Wu, ICCV 2021): mean_hw(s) + lam * sum_T att_T(s)"""
    def __init__(self, c_in, n_cls, lam=CSRA_LAM, temps=CSRA_TEMPS):
        super().__init__()
        self.conv = nn.Conv2d(c_in, n_cls, 1, bias=False); self.lam, self.temps = lam, temps
        self.lat = nn.Linear(1, n_cls)
    def scores(self, fmap):
        return (self.conv(fmap) / self.conv.weight.flatten(1).norm(dim=1).view(1, -1, 1, 1)).flatten(2).float()
    def forward(self, fmap, is_lateral, return_scores=False):
        s = self.scores(fmap)
        att = sum(s.max(2).values if T >= 99 else (torch.softmax(s * T, 2) * s).sum(2) for T in self.temps)
        z = s.mean(2) + self.lam * att + self.lat(is_lateral.unsqueeze(1).float())
        return (z, s) if return_scores else z

class Net(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        import timm
        self.vit = MODEL == "vit"
        kw = dict(img_size=RES) if self.vit else {}
        self.backbone = timm.create_model(A["timm"], pretrained=pretrained, num_classes=0, drop_path_rate=A["drop_path"], **kw)
        C_ = self.backbone.num_features
        if self.vit:
            self.backbone.norm = nn.Identity()                                   # MAE fine-tune recipe (v3)
            self.fc_norm = nn.LayerNorm(C_, eps=1e-6); self.tok_norm = nn.LayerNorm(C_, eps=1e-6)
        self.csra = CSRAHead(C_, NCLS)
        cat = C_ + 1
        self.severity_head = nn.Sequential(nn.Linear(cat, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 21))
        self.age_head = nn.Linear(cat, 1); self.gender_head = nn.Linear(cat, 1)
        self.head_drop = nn.Dropout(HEAD_DROP)
        self._feat = None                                                         # compiled forward_features (state_dict-e jay na)
    def fmap_pooled(self, x):
        f = (self._feat or self.backbone.forward_features)(x)
        if self.vit:
            npt = getattr(self.backbone, "num_prefix_tokens", 1); t = f[:, npt:]
            pooled = self.fc_norm(t.mean(1)); g = int(round(math.sqrt(t.shape[1])))
            fmap = self.tok_norm(t).transpose(1, 2).reshape(t.shape[0], -1, g, g)
        else:
            fmap = f; pooled = self.backbone.forward_head(f, pre_logits=True)
        return fmap, pooled
    def heads(self, fmap, pooled, is_lateral, scores=False):
        h = torch.cat([self.head_drop(pooled), is_lateral.unsqueeze(1).to(pooled.dtype)], 1)
        aux = (self.severity_head(h).view(-1, 7, 3), self.age_head(h).squeeze(1), self.gender_head(h).squeeze(1))
        if scores:
            z, s = self.csra(fmap, is_lateral, return_scores=True); return (z, *aux, s)
        return (self.csra(fmap, is_lateral), *aux)
    def forward(self, x, is_lateral, scores=False):
        fmap, pooled = self.fmap_pooled(x); return self.heads(fmap, pooled, is_lateral, scores)

def param_groups(model):
    """layer-wise LR decay (v3 recipe, arch onujayi). norm/bias-e WD nei."""
    ld = A["layer_decay"]; bb = model.backbone
    if MODEL == "effb4":
        nl = len(bb.blocks) + 1
        def lid(n):
            if n.startswith(("conv_stem", "bn1")): return 0
            if n.startswith("blocks."): return int(n.split(".")[1]) + 1
            return nl
    elif MODEL == "convnextv2":
        nl = 13; depths = [len(s.blocks) for s in bb.stages]
        def lid(n):
            if n.startswith("stem"): return 0
            if n.startswith("stages."):
                p = n.split("."); s = int(p[1])
                if s == 0: return 1
                if s == 1: return 2
                if s == 2: return 3 + min(8, int(p[3]) * 9 // max(depths[2], 1)) if p[2] == "blocks" else 3
                return 12
            return nl
    else:
        nl = len(bb.blocks) + 1
        def lid(n):
            if n.startswith(("cls_token", "pos_embed", "patch_embed", "reg_token")): return 0
            if n.startswith("blocks."): return int(n.split(".")[1]) + 1
            return nl
    scales = [ld ** (nl - i) for i in range(nl + 1)]
    G = {}
    for n, p in model.named_parameters():
        if not p.requires_grad: continue
        l = lid(n[9:]) if n.startswith("backbone.") else nl
        d = 0.0 if (p.ndim <= 1 or n.endswith(".bias") or n.endswith(("cls_token", "pos_embed"))) else WD
        G.setdefault((l, d), {"params": [], "weight_decay": d, "scale": scales[l]})["params"].append(p)
    return list(G.values())

class EMA:
    def __init__(self, m, decay):
        self.decay = decay; self.module = copy.deepcopy(m).eval()
        for p in self.module.parameters(): p.requires_grad_(False)
        ev, mv = list(self.module.state_dict().values()), list(m.state_dict().values())
        self.e_f = [a for a in ev if a.dtype.is_floating_point]; self.m_f = [b for a, b in zip(ev, mv) if a.dtype.is_floating_point]
        self.e_i = [a for a in ev if not a.dtype.is_floating_point]; self.m_i = [b for a, b in zip(ev, mv) if not a.dtype.is_floating_point]
    @torch.no_grad()
    def update(self, step):
        d = min(self.decay, (1 + step) / (10 + step))
        torch._foreach_mul_(self.e_f, d); torch._foreach_add_(self.e_f, self.m_f, alpha=1 - d)
        for a, b in zip(self.e_i, self.m_i): a.copy_(b)

# ======================= loss =======================
def _bin(st): return torch.where(st == 1, 1, torch.where(st == -1, -1, 0))
def disease_loss(z, state, nb, pw):
    """BCE + pos_weight (cap 15), uncertain mask, CheXpert-NegBio onmil -> weight 0.5 (ablation round 4 winner)"""
    z = z.float(); state = state.long(); nb = nb.long()
    pos = state == 1; tgt = pos.float()
    w = torch.ones_like(z).masked_fill(state == -1, 0.0)
    w = torch.where((_bin(state) != _bin(nb)) & (state != -1), w * NB_W, w)
    pwe = torch.where(pos, pw.view(1, -1).expand_as(z), torch.ones_like(z))
    per = -(pwe * tgt * F.logsigmoid(z) + (1 - tgt) * F.logsigmoid(-z))
    return (per * w).sum() / w.sum().clamp(min=1.0)

def aux_loss(sev_l, age_p, gen_l, sev, age, agek, gen, genk, sw):
    sf = sev.reshape(-1); mk = (sf > 0).float(); t = (sf - 1).clamp(min=0)
    ps = F.cross_entropy(sev_l.float().reshape(-1, 3), t, weight=sw, reduction="none")
    sev_loss = (ps * mk).sum() / (sw[t] * mk).sum().clamp(min=1e-8)
    age_loss = (F.l1_loss(age_p.float(), age, reduction="none") * agek).sum() / agek.sum().clamp(min=1e-8)
    g_loss = (F.binary_cross_entropy_with_logits(gen_l.float(), gen, reduction="none") * genk).sum() / genk.sum().clamp(min=1e-8)
    return 0.3 * sev_loss + 0.2 * age_loss + 0.15 * g_loss

def class_stats(tr):
    st = tr[ST_COLS].to_numpy(np.int8)
    pos = (st == 1).sum(0); neg = ((st == 0) | (st == 2)).sum(0)
    pw = np.clip(np.sqrt(neg / np.maximum(pos, 1)), 1.0, PW_MAX).astype(np.float32)
    prior = np.clip(pos / np.maximum(pos + neg, 1), 1e-4, 1 - 1e-4)
    sevc = np.array([(tr[SEV_COLS].to_numpy() == k).sum() for k in (1, 2, 3)], dtype=np.float64)
    sw = (sevc.sum() / (3 * np.maximum(sevc, 1))).astype(np.float32)
    return pw, prior, sw

# ======================= distributed helpers =======================
def box_masks(boxes, theta, h, w):
    """boxes (B,M,5) ext512 512-coord -> aug-er por (B,K,h,w) feature-grid mask (chhoto box-o >= 1 cell)"""
    B, M, _ = boxes.shape; dev = boxes.device; G = BOX_GRID; cell = 512.0 / G
    cls = boxes[..., 0].long(); valid = cls >= 0
    ctr = (torch.arange(G, device=dev, dtype=torch.float32) + 0.5) * cell; half = cell / 2
    x0, y0, x1, y1 = [boxes[..., i] for i in range(1, 5)]
    inx = (ctr.view(1, 1, G) >= (x0 - half)[..., None]) & (ctr.view(1, 1, G) <= (x1 + half)[..., None])
    iny = (ctr.view(1, 1, G) >= (y0 - half)[..., None]) & (ctr.view(1, 1, G) <= (y1 + half)[..., None])
    m = (iny[..., :, None] & inx[..., None, :] & valid[..., None, None]).float()
    oh = F.one_hot(cls.clamp(min=0), NCLS).float() * valid[..., None].float()
    mask = torch.einsum("bmk,bmhw->bkhw", oh, m).clamp(max=1.0)
    mask = F.grid_sample(mask, F.affine_grid(theta.float(), [B, NCLS, G, G], align_corners=False), mode="bilinear", padding_mode="zeros", align_corners=False)
    return F.adaptive_max_pool2d((mask > 0.5).float(), (h, w))

def box_loss(s, boxes, theta):
    """s (B,K,HW) CSRA class score map: -log(softmax attention mass inside box) -- box-wala (image, class) pair-e gor"""
    if not (boxes[..., 0] >= 0).any(): return None
    hw = s.shape[2]; h = w = int(round(math.sqrt(hw)))
    mask = box_masks(boxes, theta, h, w).flatten(2); has = mask.sum(2) > 0
    if not has.any(): return None
    return -torch.log((torch.softmax(s.float(), 2) * mask).sum(2)[has].clamp_min(1e-6)).mean()

def dist_info():
    import torch.distributed as dist
    if dist.is_available() and dist.is_initialized(): return dist.get_rank(), dist.get_world_size()
    return 0, 1
def barrier():
    import torch.distributed as dist
    if dist.is_available() and dist.is_initialized(): dist.barrier()
def all_min(v, dev):
    import torch.distributed as dist
    t = torch.tensor([v], device=dev)
    if dist.is_available() and dist.is_initialized(): dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return int(t.item())

class EpochBatches(Sampler):
    """global batch (GLOBAL_BATCH) per-epoch deterministic shuffle; rank nijer slice ney; resume-e skip.
    ft2: index [0, n) = MIMIC (epoch-e sobai ekbar), [n, n+n_ext) = external -> epoch-e n_ext_ep ta (cycle kore, oversample)"""
    def __init__(self, n, steps, seed, rank, world, n_ext=0, n_ext_ep=0):
        self.n, self.steps, self.seed, self.rank, self.world = n, steps, seed, rank, world
        self.n_ext, self.n_ext_ep = n_ext, n_ext_ep
        self.epoch, self.skip = 0, 0; self.per = GLOBAL_BATCH // world
    def set_epoch(self, e, skip=0): self.epoch, self.skip = e, skip
    def __len__(self): return self.steps - self.skip
    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed * 1000 + self.epoch)
        idx = torch.arange(self.n)
        if self.n_ext and self.n_ext_ep:
            k = -(-self.n_ext_ep // self.n_ext); ge = torch.Generator().manual_seed(self.seed * 7919 + self.epoch)
            ext = torch.cat([torch.randperm(self.n_ext, generator=ge) for _ in range(k)])[:self.n_ext_ep] + self.n
            idx = torch.cat([idx, ext])
        perm = idx[torch.randperm(len(idx), generator=g)][:self.steps * GLOBAL_BATCH].tolist()
        for i in range(self.skip, self.steps):
            b = perm[i * GLOBAL_BATCH:(i + 1) * GLOBAL_BATCH]
            yield b[self.rank * self.per:(self.rank + 1) * self.per]

@torch.no_grad()
def predict_sharded(m, ds, aug, dev, views=("orig",), aux=False, bs=32):
    """rank prottek index[rank::world] chalay -> rank 0-e shob jora. return {view: logit (N,14)} (+ aux)"""
    import torch.distributed as dist
    rank, world = dist_info()
    idx = np.arange(len(ds))[rank::world]
    sub = torch.utils.data.Subset(ds, idx.tolist())
    ld = DataLoader(sub, batch_size=bs, shuffle=False, num_workers=NUM_WORKERS, pin_memory=dev.type == "cuda")
    m.eval(); out = {v: [] for v in views}; ax = {v: {"sev": [], "age": [], "gen": []} for v in views}; pos = []
    for b in ld:
        img, lat, ii = b[0].to(dev, non_blocking=True), b[8].to(dev, non_blocking=True), b[9]
        x0 = aug.eval(img)
        for v in views:
            with autocast(dev.type, enabled=dev.type == "cuda"):
                dl, sl, ap_, gl = m(aug.warp(x0, *TTA_VIEWS[v]), lat)
            out[v].append(dl.float().cpu().numpy())
            if aux:
                ax[v]["sev"].append(sl.float().softmax(2).cpu().numpy()); ax[v]["age"].append(ap_.float().cpu().numpy() * 90)
                ax[v]["gen"].append(gl.float().cpu().numpy())
        pos.append(ii.numpy())
    loc = dict(pos=np.concatenate(pos) if pos else np.zeros(0, int),
               out={v: (np.concatenate(o) if o else np.zeros((0, NCLS), np.float32)) for v, o in out.items()},
               ax={v: {k: (np.concatenate(a) if a else None) for k, a in d.items()} for v, d in ax.items()} if aux else None)
    if world > 1:
        allp = [None] * world; dist.all_gather_object(allp, loc)
    else: allp = [loc]
    if rank != 0: return None
    order = np.concatenate([p["pos"] for p in allp]); inv = np.argsort(order)
    res = {v: np.concatenate([p["out"][v] for p in allp])[inv] for v in views}
    if aux:
        res["_aux"] = {v: {k: np.concatenate([p["ax"][v][k] for p in allp if p["ax"][v][k] is not None])[inv] for k in ("sev", "age", "gen")} for v in views}
    return res

def ap_auc(st, prob):
    from sklearn.metrics import roc_auc_score, average_precision_score
    ap, auc = np.full(NCLS, np.nan), np.full(NCLS, np.nan)
    for c in range(NCLS):
        m = st[:, c] != -1; y = (st[m, c] == 1).astype(int)
        if 0 < y.sum() < len(y): ap[c] = average_precision_score(y, prob[m, c]); auc[c] = roc_auc_score(y, prob[m, c])
    return ap, auc

# ======================= training (torchrun entry) =======================
def train():
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    world_env = int(os.environ.get("WORLD_SIZE", 1))
    cuda = torch.cuda.is_available()
    from datetime import timedelta
    if world_env > 1:
        if cuda: torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
        dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(minutes=90))
    rank, world = dist_info(); local = int(os.environ.get("LOCAL_RANK", 0))
    dev = torch.device(f"cuda:{local}" if cuda else "cpu")
    if cuda: torch.cuda.set_device(dev); torch.backends.cudnn.benchmark = True; torch.backends.cuda.matmul.allow_tf32 = True
    log = (lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)) if rank == 0 else (lambda *a: None)
    store = Store()
    if store.exists(f"{CKPT}/DONE.json"): log("training already DONE -> skip"); return
    seed = int(os.environ.get("FT_SEED", 1234)); torch.manual_seed(seed + rank); np.random.seed(seed + rank)
    df = pd.read_parquet(V2_LOCAL)
    ok = df["file"].map(lambda f: os.path.exists(os.path.join(IMG_DIR, f)))
    if (~ok).sum(): log(f"warning: {int((~ok).sum())} image local cache-e nei -> bad")
    df = df[ok]
    trm = df[df.role == "train"]; tre = df[df.role == "train_ext"]
    tr = pd.concat([trm, tre], ignore_index=True); sel = df[df.role.isin(["val", "calib"])].reset_index(drop=True)
    n_m, n_e = len(trm), len(tre); n_e_ep = int(round(EXT_FRAC / (1 - EXT_FRAC) * n_m)) if n_e and EXT_FRAC > 0 else 0
    pw_np, prior, sw_np = class_stats(tr)
    pw, sw = torch.tensor(pw_np, device=dev), torch.tensor(sw_np, device=dev)
    bxs, n_box = box_array(tr)
    tr_ds, sel_ds = CXRDataset(tr, bxs), CXRDataset(sel)
    steps = (n_m + n_e_ep) // GLOBAL_BATCH
    if MAX_STEPS: steps = min(steps, MAX_STEPS)
    EPOCHS = A["epochs"]; CYC = A["cycle"]; per = GLOBAL_BATCH // world
    PAT = int(round(PATIENCE_EPOCHS * EVALS_PER_EPOCH))
    log(f"[{MODEL}] ft2 | MIMIC train {n_m:,} (notun label) + external {n_e:,} unique {tre.dataset.value_counts().to_dict()} -> epoch-e {n_e_ep:,} "
        f"({EXT_FRAC:.0%}, x{n_e_ep / max(n_e, 1):.1f}) | box {n_box:,} (lambda {BOX_LAMBDA}) | ECM<-aorta {ECM_AORTA}")
    log(f"[{MODEL}] {A['timm']} @{RES} | train={len(tr_ds):,} sel(val+calib)={len(sel_ds):,} | {steps} step/epoch | cap {EPOCHS} epoch, patience {PATIENCE_EPOCHS:g} epoch, cosine cycle {CYC} epoch | world={world} per-GPU batch={per}")

    raw = Net(pretrained=PRETRAINED).to(dev)
    if MODEL != "vit":
        raw = raw.to(memory_format=torch.channels_last); raw.csra.conv.weight.data = raw.csra.conv.weight.data.contiguous()
    with torch.no_grad(): raw.csra.lat.bias.copy_(torch.tensor(np.log(prior / (1 - prior)) + np.log(pw_np), dtype=torch.float32))
    if world > 1:                                                       # shob rank same init
        with torch.no_grad():
            for p in raw.state_dict().values():
                t = p.contiguous(); dist.broadcast(t, 0); p.copy_(t)
    ck = None; ck_loc = f"{WORK}/resume_{MODEL}.pt"
    if rank == 0 and store.download(f"{CKPT}/resume.pt", ck_loc): log("resume checkpoint paoa gelo")
    barrier()
    if os.path.exists(ck_loc): ck = torch.load(ck_loc, map_location="cpu", weights_only=False)
    barrier()
    if rank == 0 and os.path.exists(ck_loc): os.remove(ck_loc)
    aug = GPUAug(dev, channels_last=MODEL != "vit")

    # ---- micro-batch probe (OOM na kore boro-ta), dorkar hole grad checkpointing. probe-er age BN buffer snapshot (dummy input stats dushito na kore) ----
    _buf0 = {k: v.detach().clone() for k, v in raw.named_buffers()}
    def _restore_buf():
        with torch.no_grad():
            for k, v in raw.named_buffers(): v.copy_(_buf0[k])                 # _buf0 = closure-er shesh snapshot
    def probe(mb, gc):
        raw.backbone.set_grad_checkpointing(gc)
        if cuda: torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
        try:
            raw.train()
            x = aug.eval(torch.randint(0, 255, (mb, 1, RES, RES), dtype=torch.uint8, device=dev)); lat = torch.zeros(mb, device=dev)
            with autocast(dev.type, enabled=cuda):
                dl, sl, a_, g_ = raw(x, lat); loss = dl.float().mean() + sl.float().mean() + a_.float().mean() + g_.float().mean()
            loss.backward(); raw.zero_grad(set_to_none=True)
            if not cuda: return True
            need = torch.cuda.max_memory_allocated(dev) + 3 * sum(p.numel() * 4 for p in raw.parameters()) + (1 << 30)   # + opt state + EMA + 1GB
            return need < torch.cuda.get_device_properties(dev).total_memory
        except (torch.cuda.OutOfMemoryError, RuntimeError) as _e:
            if "out of memory" not in str(_e).lower() and not isinstance(_e, torch.cuda.OutOfMemoryError): raise
            raw.zero_grad(set_to_none=True); return False
        finally:
            if cuda: torch.cuda.empty_cache()
    if ck is not None: micro, gc = ck["micro"], ck["gc"]
    elif os.environ.get("FT_FORCE_MICRO"): micro, gc = int(os.environ["FT_FORCE_MICRO"]), os.environ.get("FT_FORCE_GC") == "1"
    else:
        micro, gc = None, False
        for g_ in (False, True):
            for mb in (per, per // 2, per // 4, max(per // 8, 1)):
                if mb >= 1 and probe(mb, g_): micro, gc = mb, g_; break
            if micro: break
        micro = all_min(micro or 1, dev); gc = bool(all_min(int(gc), dev) or gc)
    _restore_buf(); raw.backbone.set_grad_checkpointing(gc); accum = max(per // micro, 1)
    log(f"micro-batch {micro} x accum {accum} (per-GPU {per}) | grad checkpointing {'ON' if gc else 'off'}")

    if world > 1 and cuda and SYNC_BN and MODEL == "effb4":                # probe-er PORE (probe rank-wise alada chole), compile-er AGE
        from timm.layers import convert_sync_batchnorm                       # timm BatchNormAct2d -> SyncBatchNormAct (act/drop shoho; torch-er converter act hariye fele)
        raw = convert_sync_batchnorm(raw); log("SyncBatchNorm ON (BN stat = global batch 32, v3 single-GPU batch 32-er moto)")
    if USE_COMPILE and cuda and not gc:                                  # compile warm-up (DDP-r age, fail hole eager)
        _buf0 = {k: v.detach().clone() for k, v in raw.named_buffers()}      # resume-er por-er BN state
        n_ip = 0
        for m_ in raw.modules():                                             # in-place activation (SiLU/ReLU inplace=True) + SyncBN + compile -> autograd version error; off kore dei
            if getattr(m_, "inplace", None) is True: m_.inplace = False; n_ip += 1
        if n_ip: log(f"in-place activation off: {n_ip} module (compile-er jonno)")
        raw._feat = torch.compile(raw.backbone.forward_features)
        try:
            t0c = time.time(); raw.train()
            x = aug.train(torch.randint(0, 255, (micro, 1, RES, RES), dtype=torch.uint8, device=dev)); lat0 = torch.zeros(micro, device=dev)
            with autocast(dev.type, enabled=cuda): o = raw(x, lat0)
            sum(t.float().mean() for t in o).backward(); raw.zero_grad(set_to_none=True)
            log(f"torch.compile OK ({time.time()-t0c:.0f}s)")
        except Exception as e:
            log(f"torch.compile fail -> eager: {repr(e)[:300]}"); raw._feat = None; raw.zero_grad(set_to_none=True)
        _restore_buf()
        if cuda: torch.cuda.empty_cache()
    compiled_ok = raw._feat is not None
    if world > 1:                                                        # compile shob rank-e eki (ek rank fail hole shob eager)
        flag = all_min(int(compiled_ok), dev)
        if not flag: raw._feat = None; compiled_ok = False
    ema = EMA(raw, A["ema"])
    try: opt = torch.optim.AdamW(param_groups(raw), lr=A["lr"], fused=cuda)
    except (TypeError, RuntimeError): opt = torch.optim.AdamW(param_groups(raw), lr=A["lr"])
    scaler = GradScaler(dev.type, enabled=cuda)
    start_epoch, start_step, hist, best = 0, 0, [], -1.0
    sched = dict(cyc=0, cyc_start=0, peak=1.0, ref=-1.0, since=0, cyc_improved=False, stopped=False)   # cosine-restart + patience state
    if ck is not None and ck.get("sched"): sched.update(ck["sched"])
    if ck is not None:
        raw.load_state_dict(ck["model"]); ema.module.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
        if ck.get("scaler"): scaler.load_state_dict(ck["scaler"])
        start_epoch, start_step, hist, best = ck["epoch"], ck["step"], ck["hist"], ck["best"]
        log(f"resume: epoch {start_epoch} step {start_step}/{steps} | best sel mAP {best:.4f} | cycle {sched['cyc']} peak x{sched['peak']:g} | "
            f"no-gain {sched['since']}/{PAT} eval"); del ck
    model = DDP(raw, device_ids=[local] if cuda else None, broadcast_buffers=True, gradient_as_bucket_view=True,
                static_graph=False) if world > 1 else raw

    sampler = EpochBatches(n_m, steps, seed, rank, world, n_ext=n_e, n_ext_ep=n_e_ep)
    loader = DataLoader(tr_ds, batch_sampler=sampler, num_workers=NUM_WORKERS, pin_memory=cuda, persistent_workers=NUM_WORKERS > 0,
                        **({"prefetch_factor": 4} if NUM_WORKERS else {}))
    def lr_at(g):
        """warmup (1st cycle 1500 step, restart-e 300) -> cosine (peak -> 1% peak) over CYC epoch"""
        loc = g - sched["cyc_start"]; L = CYC * steps; wu = WARMUP if sched["cyc"] == 0 else RESTART_WARMUP; wu = min(wu, max(L // 4, 1))
        if loc < wu: f = (loc + 1) / wu
        else: p = min(1.0, (loc - wu) / max(1, L - wu)); f = MIN_LR_FRAC + (1 - MIN_LR_FRAC) * 0.5 * (1 + math.cos(math.pi * p))
        return A["lr"] * sched["peak"] * f
    def restore_best():
        bl = f"{WORK}/best_{MODEL}.pt"
        if rank == 0 and not os.path.exists(bl): store.download(f"{CKPT}/best.pt", bl)
        barrier()
        if os.path.exists(bl):
            sd = torch.load(bl, map_location="cpu", weights_only=False)["model"]; raw.load_state_dict(sd); ema.module.load_state_dict(sd)
            log("  best weights restored (raw + EMA)")
        barrier()

    up_thread = [None]
    def push(files, msg, wait=False):
        """rank 0: background upload (training thame na)"""
        if up_thread[0] is not None: up_thread[0].join()
        def job():
            for loc, gpath, rm in files:
                for k in range(3):
                    try: store.upload(loc, gpath); break
                    except Exception as e: log(f"  upload fail {gpath}: {e}"); time.sleep(10 * (k + 1))
                if rm and os.path.exists(loc): os.remove(loc)
            log(f"  pushed: {msg}")
        up_thread[0] = threading.Thread(target=job, daemon=True); up_thread[0].start()
        if wait: up_thread[0].join()

    def save_resume(epoch, step):
        if rank != 0: return
        loc = f"{WORK}/resume_{MODEL}_w.pt"
        if up_thread[0] is not None: up_thread[0].join()
        torch.save(dict(model=raw.state_dict(), ema=ema.module.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(),
                        epoch=epoch, step=step, hist=hist, best=best, micro=micro, gc=gc, sched=sched), loc)
        pd.DataFrame(hist).to_csv(f"{WORK}/history_{MODEL}.csv", index=False)
        push([(f"{WORK}/history_{MODEL}.csv", f"{CKPT}/history.csv", False), (loc, f"{CKPT}/resume.pt", True)], f"resume ep {epoch} step {step}")

    def _scores(res):
        p = 1 / (1 + np.exp(-res["orig"])); st = sel_ds.state; isv = (sel["role"] == "val").to_numpy(); r = {}
        for k, m in (("sel", np.ones(len(st), bool)), ("val", isv), ("calib", ~isv)):
            ap, auc = ap_auc(st[m], p[m]); r[f"{k}_map"] = float(np.nanmean(ap)); r[f"{k}_auc"] = float(np.nanmean(auc))
            if k == "sel": r["sel_map5"] = float(np.nanmean(ap[[DISEASE_LABELS.index(d) for d in TARGET5]]))
        return r
    def evaluate(epoch_f, t_start, first_epoch_end=False):
        """v3-er moto: raw + EMA dui-tai (val + calib), je-tar selection mAP beshi sheta report + best-e"""
        nonlocal best
        te = time.time()
        res_r = predict_sharded(raw, sel_ds, aug, dev); res_e = predict_sharded(ema.module, sel_ds, aug, dev); raw.train()
        stop = 0
        if rank == 0:
            rr, re_ = _scores(res_r), _scores(res_e); use_ema = re_["sel_map"] >= rr["sel_map"]; r = re_ if use_ema else rr
            new_best = r["sel_map"] > best
            if new_best:
                best = float(r["sel_map"]); bl = f"{WORK}/best_{MODEL}.pt"
                torch.save({"model": (ema.module if use_ema else raw).state_dict(), "src": "ema" if use_ema else "raw", "epoch": epoch_f}, bl)
                push([(bl, f"{CKPT}/best.pt", False)], "best weights")
            if r["sel_map"] > sched["ref"] + MIN_DELTA: sched.update(ref=float(r["sel_map"]), since=0, cyc_improved=True)   # meaningful gain -> patience reset
            else: sched["since"] += 1
            hist.append(dict(epoch=round(epoch_f, 3), lr=lr_at(max(int(round(epoch_f * steps)) - 1, 0)), cyc=sched["cyc"], src="EMA" if use_ema else "raw",
                             **{k: round(v, 5) for k, v in r.items()}, sel_map_raw=round(rr["sel_map"], 5), sel_map_ema=round(re_["sel_map"], 5),
                             best=best, since=sched["since"], minutes=round((time.time() - t_start) / 60, 1)))
            log(f"EVAL ep {epoch_f:.2f} | raw {rr['sel_map']:.4f} ema {re_['sel_map']:.4f} -> {'EMA' if use_ema else 'raw'} | val mAP {r['val_map']:.4f} AUC {r['val_auc']:.4f} | "
                f"calib mAP {r['calib_map']:.4f} | sel mAP {r['sel_map']:.4f} AUC {r['sel_auc']:.4f} mAP5 {r['sel_map5']:.4f}{' *' if new_best else ''} | "
                f"best {best:.4f} | no-gain {sched['since']}/{PAT} eval | {(time.time()-te)/60:.1f} min")
            if sched["since"] >= PAT: log(f"EARLY STOP: {PATIENCE_EPOCHS:g} epoch meaningful gain (> {MIN_DELTA}) nei"); stop = 2
            if first_epoch_end and EPOCH1_GATE and (not np.isfinite(r["val_map"]) or r["val_map"] < EPOCH1_GATE["map"] or r["val_auc"] < EPOCH1_GATE["auc"]):
                log(f"EPOCH-1 GATE FAIL: val mAP={r['val_map']:.4f} AUC={r['val_auc']:.4f} (min {EPOCH1_GATE}) -- setup-e bhul? (v3 rule)"); stop = 1
        barrier()
        if world > 1:
            t = torch.tensor([stop, sched["since"], int(sched["cyc_improved"])], device=dev); dist.broadcast(t, 0)
            stop = int(t[0].item()); sched["since"] = int(t[1].item()); sched["cyc_improved"] = bool(t[2].item())   # rank-1-o same state (resume / restore)
        if stop == 1: raise RuntimeError("EPOCH-1 GATE FAIL (log dekho)")
        if stop == 2: sched["stopped"] = True
        return stop == 2

    t_start, t_ck = time.time(), time.time()
    for epoch in range(start_epoch, EPOCHS):
        if sched["stopped"]: break
        skip = start_step if epoch == start_epoch else 0
        if skip < steps:
            sampler.set_epoch(epoch, skip); model.train(); t0 = time.time(); seen = 0; lsum, ln = 0.0, 0; bsum, bn = 0.0, 0
            for step, b in enumerate(loader, start=skip):
                g = epoch * steps + step
                img, st, nbs, sev, age, agek, gen, genk, lat, _, bxb = [t.to(dev, non_blocking=True) for t in b]
                for pg in opt.param_groups: pg["lr"] = lr_at(g) * pg["scale"]
                for i in range(accum):
                    sl_ = slice(i * micro, (i + 1) * micro)
                    ctx = model.no_sync() if (world > 1 and i < accum - 1) else contextlib.nullcontext()
                    with ctx:
                        x, theta = aug.train(img[sl_], return_theta=True); use_s = BOX_LAMBDA > 0
                        try:
                            with autocast(dev.type, enabled=cuda):
                                out_ = model(x, lat[sl_], scores=use_s)
                        except Exception as e:
                            if raw._feat is None or not compiled_ok: raise
                            log(f"compile error -> eager: {repr(e)[:200]}"); raw._feat = None; compiled_ok = False
                            with autocast(dev.type, enabled=cuda): out_ = model(x, lat[sl_], scores=use_s)
                        dl, sv, ag, gn = out_[:4]
                        loss = disease_loss(dl, st[sl_], nbs[sl_], pw) + aux_loss(sv, ag, gn, sev[sl_], age[sl_], agek[sl_], gen[sl_], genk[sl_], sw)
                        if use_s:
                            bl = box_loss(out_[4], bxb[sl_], theta)
                            if bl is not None:
                                loss = loss + BOX_LAMBDA * bl
                                if step % 10 == 0: bsum += float(bl.detach()); bn += 1
                            else: loss = loss + 0.0 * out_[4].sum()
                        scaler.scale(loss / accum).backward()
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(raw.parameters(), GRAD_CLIP)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); ema.update(g)
                seen += per * world
                if step % 50 == 0 or ln == 0: lsum += float(loss.detach()); ln += 1
                if (step + 1) % 200 == 0 or step + 1 == steps:
                    rate = seen / (time.time() - t0); left = ((CYC * steps - (g + 1 - sched["cyc_start"])) * GLOBAL_BATCH / rate / 3600)
                    mem = f" | GPU peak {torch.cuda.max_memory_allocated(dev)/1e9:.1f} GB" if cuda else ""
                    log(f"ep {epoch+1} (cap {EPOCHS}) step {step+1}/{steps} | cycle {sched['cyc']} | loss {lsum/max(ln,1):.4f} | lr {lr_at(g):.2e} | {rate:.0f} img/s | "
                        f"epoch ~{steps*GLOBAL_BATCH/rate/3600:.2f} h | cycle-shesh ~{left:.1f} h | no-gain {sched['since']}/{PAT}{mem}"
                        + (f" | box {bsum/bn:.3f}" if bn else ""))
                    lsum, ln = 0.0, 0; bsum, bn = 0.0, 0
                if EVALS_PER_EPOCH > 1 and (step + 1) in {steps * k // EVALS_PER_EPOCH for k in range(1, EVALS_PER_EPOCH)}:
                    es = evaluate(epoch + (step + 1) / steps, t_start); model.train(); save_resume(epoch, step + 1); t_ck = time.time()
                    if es: break
                elif time.time() - t_ck > CKPT_MIN * 60 and step + 1 < steps:
                    save_resume(epoch, step + 1); t_ck = time.time()
        if sched["stopped"]: save_resume(epoch, steps); break
        es = evaluate(epoch + 1, t_start, first_epoch_end=(epoch == 0))
        if not es and (epoch + 1) * steps - sched["cyc_start"] >= CYC * steps and epoch + 1 < EPOCHS:     # cosine cycle shesh -> warm restart
            if not sched["cyc_improved"]: restore_best()
            sched.update(cyc=sched["cyc"] + 1, cyc_start=(epoch + 1) * steps, peak=max(sched["peak"] * RESTART_DECAY, MIN_PEAK), cyc_improved=False)
            log(f"WARM RESTART -> cycle {sched['cyc']} | peak LR {A['lr']*sched['peak']:.2e} ({'last cycle-e gain chhilo' if hist and hist[-1].get('since', 1) == 0 else 'best weights theke'})")
        save_resume(epoch + 1, 0); t_ck = time.time()
        if es: break
    if rank == 0:
        fl = f"{WORK}/final_{MODEL}.pt"; torch.save({"model": ema.module.state_dict()}, fl)
        push([(fl, f"{CKPT}/final.pt", True)], "final EMA weights", wait=True)
        store.write_json(f"{CKPT}/DONE.json", dict(model=MODEL, timm=A["timm"], res=RES, epochs_run=hist[-1]["epoch"] if hist else 0, cap=EPOCHS,
                                                   early_stopped=bool(sched["stopped"]), cycles=sched["cyc"] + 1, best_sel_map=best, hist=hist,
                                                   micro=micro, gc=gc, minutes=round((time.time() - t_start) / 60, 1)))
        log(f"TRAINING DONE | best sel mAP {best:.4f}")
    barrier()
    if world > 1: dist.destroy_process_group()

# ======================= inference (torchrun entry) =======================
EVAL_SETS = ("val", "calib", "test", "reflacx", "pe", "vindr_test")
def eval_frames(df):
    """set -> dataframe (gold set: REFLACX dicom + PE consensus dicom + expert study-r image)"""
    rfx = pd.read_parquet(f"{WORK}/gold_reflacx.parquet"); pe = pd.read_parquet(f"{WORK}/gold_pe.parquet")
    out = {r: df[df.role == r].reset_index(drop=True) for r in ("val", "calib", "test", "vindr_test")}
    df = df[df.dataset == "mimic"]
    out["reflacx"] = df[df.dicom_id.isin(set(rfx.dicom_id))].reset_index(drop=True)
    pe_d = set(pe.loc[pe.source == "consensus", "dicom_id"].dropna().astype(str)) if "dicom_id" in pe else set()
    pe_s = set(pe.loc[pe.source.isin(["expert", "consensus"]), "study_id"].dropna().astype(int)) if "study_id" in pe else set()
    out["pe"] = df[df.dicom_id.isin(pe_d) | df.study_id.isin(pe_s)].reset_index(drop=True)
    return out

def infer(weights="best"):
    import torch.distributed as dist
    world_env = int(os.environ.get("WORLD_SIZE", 1)); cuda = torch.cuda.is_available()
    from datetime import timedelta
    if world_env > 1:
        if cuda: torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
        dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(minutes=90))
    rank, world = dist_info(); local = int(os.environ.get("LOCAL_RANK", 0))
    dev = torch.device(f"cuda:{local}" if cuda else "cpu")
    if cuda: torch.cuda.set_device(dev); torch.backends.cudnn.benchmark = True
    log = (lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)) if rank == 0 else (lambda *a: None)
    store = Store(); wl = f"{WORK}/infer_w_{MODEL}.pt"
    if rank == 0: assert store.download(f"{CKPT}/{weights}.pt", wl), f"{CKPT}/{weights}.pt nei"
    barrier()
    m = Net(pretrained=False).to(dev)
    if MODEL != "vit": m = m.to(memory_format=torch.channels_last); m.csra.conv.weight.data = m.csra.conv.weight.data.contiguous()
    m.load_state_dict(torch.load(wl, map_location="cpu", weights_only=False)["model"]); m.eval()
    aug = GPUAug(dev, channels_last=MODEL != "vit")
    df = pd.read_parquet(V2_LOCAL); df = df[df["file"].map(lambda f: os.path.exists(os.path.join(IMG_DIR, f)))]
    frames = eval_frames(df); out = {}
    for s in EVAL_SETS:
        t0 = time.time(); r = predict_sharded(m, CXRDataset(frames[s]), aug, dev, views=tuple(TTA_VIEWS), aux=True)
        if rank == 0:
            out[s] = r; log(f"infer {s}: {len(frames[s]):,} img x {len(TTA_VIEWS)} view | {(time.time()-t0)/60:.1f} min")
    if rank == 0:
        save = {}
        for s in EVAL_SETS:
            f = frames[s]
            for k in ("dicom_id", "image_path", "study_id", "subject_id", "IsLateral", "role"): save[f"{s}__{k}"] = f[k].to_numpy().astype(str if k in ("dicom_id", "image_path", "role") else float)
            for v in TTA_VIEWS:
                save[f"{s}__logit_{v}"] = out[s][v].astype(np.float32)
                for k in ("sev", "age", "gen"): save[f"{s}__{k}_{v}"] = out[s]["_aux"][v][k].astype(np.float32)
        np.savez_compressed(f"{WORK}/infer_{MODEL}_{weights}.npz", weights=weights, **save)
        store.upload(f"{WORK}/infer_{MODEL}_{weights}.npz", f"{CKPT}/infer_{weights}.npz")
        log(f"inference saved -> {CKPT}/infer_{weights}.npz")
    barrier()
    if world > 1: dist.destroy_process_group()

# ======================= analysis (notebook, CPU) =======================
sig = lambda z: 1.0 / (1.0 + np.exp(-z))
def lg(p): p = np.clip(p, 1e-7, 1 - 1e-7); return np.log(p / (1 - p))

def load_infer(store, weights="best", model=None):
    model = model or MODEL; ck = f"checkpoints/{model}_512_ft2"
    loc = f"{WORK}/infer_{model}_{weights}.npz"
    if not os.path.exists(loc): assert store.download(f"{ck}/infer_{weights}.npz", loc), f"{ck}/infer_{weights}.npz nei (inference cell chalao)"
    z = np.load(loc); split = pd.read_parquet(V2_LOCAL).set_index("dicom_id")
    S = {}
    for s in EVAL_SETS:
        d = z[f"{s}__dicom_id"]; lab = split.loc[d]
        e = dict(dicom=d, path=z[f"{s}__image_path"], study=z[f"{s}__study_id"].astype(np.int64), subject=z[f"{s}__subject_id"].astype(np.int64),
                 lat=z[f"{s}__IsLateral"].astype(float), st=lab[ST_COLS].to_numpy(np.int8), nb=lab[NB_COLS].to_numpy(np.int8),
                 ost=lab[OST_COLS].to_numpy(np.int8), view=lab["ViewPosition"].astype(str).to_numpy(),
                 sev_gt=lab[SEV_COLS].to_numpy(np.int64), age=lab["Age"].to_numpy(float), gender=lab["Gender"].to_numpy(float),
                 L={v: z[f"{s}__logit_{v}"] for v in TTA_VIEWS}, sev={v: z[f"{s}__sev_{v}"] for v in TTA_VIEWS},
                 agep={v: z[f"{s}__age_{v}"] for v in TTA_VIEWS}, genl={v: z[f"{s}__gen_{v}"] for v in TTA_VIEWS})
        e["y"] = y_raw(e["st"]); e["y_old"] = y_raw(e["ost"]); S[s] = e
    S["sel"] = {k: (np.concatenate([S["val"][k], S["calib"][k]]) if isinstance(S["val"][k], np.ndarray) else
                    {v: np.concatenate([S["val"][k][v], S["calib"][k][v]]) for v in S["val"][k]}) for k in S["val"]}
    return S

def tta_logit(e, names): return np.mean([e["L"][v] for v in names], 0)
def tta_aux(e, names):
    return dict(sev=np.mean([e["sev"][v] for v in names], 0), age=np.mean([e["agep"][v] for v in names], 0),
                gen=sig(np.mean([e["genl"][v] for v in names], 0)))

def masked_map_auc(y, p):
    ap, auc = ap_auc(np.where(y < 0, -1, (y >= 0.5).astype(np.int8)).astype(np.int8), p); return float(np.nanmean(ap)), float(np.nanmean(auc))

def f1_opt_threshold(y, p, grid=401, plateau=0.99):
    lo, hi = np.percentile(p, 0.2), np.percentile(p, 99.8)
    ts = np.linspace(max(lo, 1e-4), min(hi, 1 - 1e-4), grid)
    hit = p[None, :] >= ts[:, None]
    tp = (hit & (y[None, :] == 1)).sum(1); pp = hit.sum(1); ap = int((y == 1).sum())
    f1 = 2 * tp / np.maximum(pp + ap, 1e-9); idx = np.where(f1 >= plateau * f1.max())[0]
    return float(ts[idx[len(idx) // 2]])

def calibrate(y, prob):
    t = np.full(NCLS, 0.5)
    for c in range(NCLS):
        m = y[:, c] >= 0; yy = (y[m, c] >= 0.5).astype(int)
        if 0 < yy.sum() < len(yy): t[c] = f1_opt_threshold(yy, prob[m, c])
    return np.clip(t, 1e-3, 1 - 1e-3)

def to_study(a, study):
    u, inv = np.unique(study, return_inverse=True); cnt = np.bincount(inv, minlength=len(u))[:, None]
    return np.stack([np.bincount(inv, weights=a[:, c], minlength=len(u)) for c in range(a.shape[1])], 1) / cnt, u

def masked_report(y, p, thr=0.5, label="", show=True):
    from sklearn.metrics import roc_auc_score, average_precision_score
    thr = np.broadcast_to(np.asarray(thr, dtype=float), (NCLS,)); rows, TP, FP, FN = [], 0, 0, 0
    for c, name in enumerate(DISEASE_LABELS):
        m = y[:, c] >= 0; t = (y[m, c] >= 0.5).astype(int); pr = (p[m, c] >= thr[c]).astype(int)
        tp, fp, fn = int((t * pr).sum()), int(((1 - t) * pr).sum()), int((t * (1 - pr)).sum())
        prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1); f1 = 2 * prec * rec / max(prec + rec, 1e-9); ok = 0 < t.sum() < len(t)
        rows.append(dict(disease=name, support=int(t.sum()), threshold=float(thr[c]), precision=prec, recall=rec, f1=f1,
                         auc=roc_auc_score(t, p[m, c]) if ok else np.nan, ap=average_precision_score(t, p[m, c]) if ok else np.nan))
        TP += tp; FP += fp; FN += fn
    r = pd.DataFrame(rows)
    if show:
        w = r.support / r.support.sum(); mp, mr = TP / max(TP + FP, 1), TP / max(TP + FN, 1)
        print(f"\n===== {label} =====")
        print(r.round(3).to_string(index=False))
        print(f"macro    P={r.precision.mean():.3f} R={r.recall.mean():.3f} F1={r.f1.mean():.3f} AUC={r.auc.mean():.3f} mAP={r.ap.mean():.3f}")
        print(f"micro    P={mp:.3f} R={mr:.3f} F1={2*mp*mr/max(mp+mr,1e-9):.3f}")
        print(f"weighted P={(r.precision*w).sum():.3f} R={(r.recall*w).sum():.3f} F1={(r.f1*w).sum():.3f} AUC={(r.auc*w).sum():.3f} mAP={(r.ap*w).sum():.3f}")
        t5 = r[r.disease.isin(TARGET5)]
        print(f"target-5 P={t5.precision.mean():.3f} R={t5.recall.mean():.3f} F1={t5.f1.mean():.3f} AUC={t5.auc.mean():.3f} mAP={t5.ap.mean():.3f}")
    return r

def select_tta(S):
    rows = {}
    for k, names in TTA_CANDIDATES.items():
        rows[k] = {f"{s}_{m}": v for s in ("val", "calib", "sel") for m, v in zip(("mAP", "AUC"), masked_map_auc(S[s]["y"], sig(tta_logit(S[s], names))))}
    t = pd.DataFrame(rows).T
    best = t["sel_mAP"].idxmax()
    if t.loc[best, "sel_mAP"] - t.loc["none", "sel_mAP"] < TTA_MIN_GAIN: best = "none"
    print("TTA candidate (selection = val+calib mAP):"); print(t.round(4).to_string())
    print(f"-> TTA = {best} {TTA_CANDIDATES[best]}")
    return TTA_CANDIDATES[best]

def thresholds(S, tta):
    """per-class F1-opt threshold: sel (val+calib) | calib-only (val-er nirpekkho report-er jonno) -- noTTA + TTA"""
    T = {}
    for nm, names in (("noTTA", ["orig"]), ("TTA", tta)):
        T[(nm, "sel")] = calibrate(S["sel"]["y"], sig(tta_logit(S["sel"], names)))
        T[(nm, "calib")] = calibrate(S["calib"]["y"], sig(tta_logit(S["calib"], names)))
    tab = pd.DataFrame({"disease": DISEASE_LABELS, **{f"t_{a}_{b}": T[(a, b)].round(3) for a, b in T}})
    print("per-class threshold (F1-opt):"); print(tab.to_string(index=False))
    return T

def full_reports(S, tta, T, show_val=True):
    """test: raw 0.5 + per-class (sel threshold), noTTA + TTA, image + study. val: raw 0.5 + calib-only threshold (fair) + sel threshold (in-sample)."""
    REP, rows = {}, []
    for nm, names in (("noTTA", ["orig"]), ("TTA", tta)):
        p = sig(tta_logit(S["test"], names)); ps, _ = to_study(p, S["test"]["study"]); ys, _ = to_study(S["test"]["y"], S["test"]["study"]); ys = np.round(ys, 3)
        for th_name, th in (("raw0.5", 0.5), ("per-class", T[(nm, "sel")])):
            for lvl, yy, pp in (("image", S["test"]["y"], p), ("study", ys, ps)):
                r = REP[("test", nm, th_name, lvl)] = masked_report(yy, pp, th, f"TEST {lvl}-level | {nm} | threshold {th_name}", show=True)
                rows.append(dict(set="test", level=lvl, tta=nm, threshold=th_name, P=r.precision.mean(), R=r.recall.mean(), F1=r.f1.mean(), AUC=r.auc.mean(), mAP=r.ap.mean(),
                                 F1_t5=r[r.disease.isin(TARGET5)].f1.mean(), mAP_t5=r[r.disease.isin(TARGET5)].ap.mean()))
        if show_val:
            pv = sig(tta_logit(S["val"], names))
            for th_name, th in (("raw0.5", 0.5), ("calib-only (fair)", T[(nm, "calib")]), ("val+calib (in-sample)", T[(nm, "sel")])):
                r = REP[("val", nm, th_name, "image")] = masked_report(S["val"]["y"], pv, th, f"VAL image-level | {nm} | threshold {th_name}", show=(th_name != "val+calib (in-sample)"))
                rows.append(dict(set="val", level="image", tta=nm, threshold=th_name, P=r.precision.mean(), R=r.recall.mean(), F1=r.f1.mean(), AUC=r.auc.mean(), mAP=r.ap.mean(),
                                 F1_t5=r[r.disease.isin(TARGET5)].f1.mean(), mAP_t5=r[r.disease.isin(TARGET5)].ap.mean()))
    summ = pd.DataFrame(rows)
    print("\n===== SUMMARY (macro) ====="); print(summ.round(4).to_string(index=False))
    return REP, summ

def tta_compare(S, tta):
    from sklearn.metrics import roc_auc_score, average_precision_score
    p0, p1 = sig(tta_logit(S["test"], ["orig"])), sig(tta_logit(S["test"], tta)); rows = []
    for c, nm in enumerate(DISEASE_LABELS):
        m = S["test"]["y"][:, c] >= 0; y = (S["test"]["y"][m, c] >= 0.5).astype(int)
        if 0 < y.sum() < len(y):
            rows.append(dict(disease=nm, support=int(y.sum()), AUC_noTTA=roc_auc_score(y, p0[m, c]), AUC_TTA=roc_auc_score(y, p1[m, c]),
                             AP_noTTA=average_precision_score(y, p0[m, c]), AP_TTA=average_precision_score(y, p1[m, c])))
    t = pd.DataFrame(rows); t["dAUC"] = t.AUC_TTA - t.AUC_noTTA; t["dAP"] = t.AP_TTA - t.AP_noTTA
    print("===== per-class AUC/AP test: no-TTA vs TTA ====="); print(t.round(4).to_string(index=False))
    print(f"mean AUC {t.AUC_noTTA.mean():.4f} -> {t.AUC_TTA.mean():.4f} | AP {t.AP_noTTA.mean():.4f} -> {t.AP_TTA.mean():.4f}")
    return t

def aux_report(S, tta):
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    e = S["test"]; A0, A1 = tta_aux(e, ["orig"]), tta_aux(e, tta)
    ak = ~np.isnan(e["age"]); gk = ~np.isnan(e["gender"])
    print(f"{'':14s}{'no-TTA':>10s}{'TTA':>10s}")
    for lab, fn in [("AGE MAE(yr)", lambda a: np.abs(a["age"][ak] - e["age"][ak]).mean()),
                    ("AGE ±10yr %", lambda a: (np.abs(a["age"][ak] - e["age"][ak]) <= 10).mean() * 100),
                    ("GEN acc", lambda a: accuracy_score(e["gender"][gk], (a["gen"][gk] >= 0.5).astype(int))),
                    ("GEN AUC", lambda a: roc_auc_score(e["gender"][gk], a["gen"][gk]))]:
        print(f"{lab:14s}{fn(A0):10.4f}{fn(A1):10.4f}")
    rows = []
    for j, d in enumerate(SEVERITY_GRADED):
        m = e["sev_gt"][:, j] > 0
        if m.sum() < 10: continue
        yt = e["sev_gt"][m, j]; r = dict(disease=d, n=int(m.sum()))
        for lab, a in (("noTTA", A0), ("TTA", A1)):
            yp = a["sev"][m, j].argmax(1) + 1
            r[f"acc_{lab}"] = accuracy_score(yt, yp); r[f"f1_{lab}"] = f1_score(yt, yp, average="macro", zero_division=0)
        rows.append(r)
    print("\nSEVERITY (mild/moderate/severe; label = report regex)"); print(pd.DataFrame(rows).round(3).to_string(index=False))

def plot_roc_confusion(S, tta, T):
    """v3 cell 18-19: ROC (no-TTA vs TTA) + micro/macro AUC ; confusion no-TTA + TTA (per-class threshold) + TTA raw 0.5 (notun)"""
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, roc_auc_score
    e = S["test"]; p0, p1 = sig(tta_logit(e, ["orig"])), sig(tta_logit(e, tta)); y = e["y"]
    valid = [c for c in range(NCLS) if 0 < (y[y[:, c] >= 0, c] >= 0.5).sum() < (y[:, c] >= 0).sum()]
    nc = 5; nr = int(np.ceil(len(valid) / nc)); fig, ax = plt.subplots(nr, nc, figsize=(4 * nc, 3.5 * nr)); ax = np.array(ax).reshape(-1)
    for i, c in enumerate(valid):
        m = y[:, c] >= 0; t = (y[m, c] >= 0.5).astype(int); aa = []
        for p, col, lab in ((p0, "#7f8c8d", "no-TTA"), (p1, "#c0392b", "TTA")):
            fpr, tpr, _ = roc_curve(t, p[m, c]); ax[i].plot(fpr, tpr, color=col, lw=1.8, label=lab); aa.append(roc_auc_score(t, p[m, c]))
        ax[i].plot([0, 1], [0, 1], "--", color="gray", lw=1); ax[i].set_title(f"{DISEASE_LABELS[c]}\nAUC {aa[0]:.3f} -> {aa[1]:.3f}", fontsize=9)
        if i == 0: ax[i].legend(fontsize=7, loc="lower right")
    for j in range(len(valid), len(ax)): ax[j].axis("off")
    plt.tight_layout(); plt.show()
    yt = (y >= 0.5).astype(int)
    for lab, p in (("no-TTA", p0), (f"TTA ({'+'.join(tta)})", p1)):
        print(f"{lab:26s} Micro-avg AUC: {roc_auc_score(yt[:, valid], p[:, valid], average='micro'):.4f}   Macro-avg AUC: {roc_auc_score(yt[:, valid], p[:, valid], average='macro'):.4f}")
    for lab, p, th in (("no-TTA | per-class threshold", p0, T[("noTTA", "sel")]), (f"TTA ({'+'.join(tta)}) | per-class threshold", p1, T[("TTA", "sel")]),
                       (f"TTA ({'+'.join(tta)}) | raw 0.5", p1, 0.5)):
        th = np.broadcast_to(np.asarray(th, float), (NCLS,))
        fig, ax = plt.subplots(nr, nc, figsize=(3.2 * nc, 3 * nr)); ax = np.array(ax).reshape(-1)
        for i, c in enumerate(valid):
            m = y[:, c] >= 0; t = (y[m, c] >= 0.5).astype(int); pr = (p[m, c] >= th[c]).astype(int)
            cm = np.array([[((t == 0) & (pr == 0)).sum(), ((t == 0) & (pr == 1)).sum()], [((t == 1) & (pr == 0)).sum(), ((t == 1) & (pr == 1)).sum()]])
            ax[i].imshow(cm, cmap="Blues")
            for r_ in range(2):
                for c_ in range(2): ax[i].text(c_, r_, str(cm[r_, c_]), ha="center", va="center")
            ax[i].set_title(DISEASE_LABELS[c], fontsize=9); ax[i].set_xticks([]); ax[i].set_yticks([])
        for j in range(len(valid), len(ax)): ax[j].axis("off")
        fig.suptitle(f"Confusion (test) | {lab}", fontsize=12); plt.tight_layout(); plt.show()

def plot_history(store):
    import matplotlib.pyplot as plt
    loc = f"{WORK}/history_{MODEL}.csv"
    if not store.download(f"{CKPT}/history.csv", loc): print("history nei"); return None
    h = pd.read_csv(loc); print(h.round(4).to_string(index=False))
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for k, col in (("val_map", "crimson"), ("calib_map", "navy"), ("sel_map", "black")): ax[0].plot(h.epoch, h[k], marker="o", ms=3, label=k, color=col)
    for k, col in (("val_auc", "crimson"), ("calib_auc", "navy"), ("sel_auc", "black")): ax[1].plot(h.epoch, h[k], marker="o", ms=3, label=k, color=col)
    ax[2].plot(h.epoch, h.sel_map5, marker="o", ms=3, color="darkgreen", label="sel mAP (target-5)")
    if "cyc" in h:
        for x in h.epoch[h.cyc.diff().fillna(0) > 0]:
            for a_ in ax: a_.axvline(x, color="gray", ls="--", lw=0.8)
    print(f"best sel mAP {h.sel_map.max():.4f} @ epoch {h.epoch[h.sel_map.idxmax()]:g} | eval {len(h)} | cycle {int(h.cyc.max()) + 1 if 'cyc' in h else 1} (dashed = warm restart)")
    for a_, t in zip(ax, ("mAP", "AUC", "target-5 mAP")): a_.set_title(t); a_.set_xlabel("epoch"); a_.grid(alpha=0.3); a_.legend(fontsize=8)
    plt.tight_layout(); plt.show(); return h

# ---- bootstrap CI ----
def boot_ci(y, s, groups, fn, B=1000, seed=0):
    """patient (group)-level bootstrap. fn(y, s) -> scalar. return (point, lo, hi)"""
    pt = fn(y, s); u, inv = np.unique(groups, return_inverse=True); idx = [np.where(inv == i)[0] for i in range(len(u))]
    rng = np.random.default_rng(seed); vals = []
    for _ in range(B):
        ii = np.concatenate([idx[j] for j in rng.integers(0, len(u), len(u))]); yy = y[ii]
        if 0 < yy.sum() < len(yy): vals.append(fn(yy, s[ii]))
    lo, hi = (np.percentile(vals, [2.5, 97.5]) if vals else (np.nan, np.nan))
    return pt, lo, hi
def _ap(y, s): from sklearn.metrics import average_precision_score; return average_precision_score(y, s)
def _auc(y, s): from sklearn.metrics import roc_auc_score; return roc_auc_score(y, s)
def fmt(t): return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"

# ---- gold 1: MIMIC-CXR-JPG radiologist test labels (report-based, 687 study) ----
RAD_FILE = "mimic-cxr-2.1.0-test-set-labeled.csv"
def load_rad(store):
    loc = f"{WORK}/{RAD_FILE}"
    if not (os.path.exists(loc) or store.download(f"derived/{RAD_FILE}", loc)):
        src_bucket().blob(RAD_FILE).download_to_filename(loc); store.upload(loc, f"derived/{RAD_FILE}")
    rad = pd.read_csv(loc).rename(columns={"Airspace Opacity": "Lung Opacity"})
    rad["study_id"] = pd.to_numeric(rad["study_id"].astype(str).str.lstrip("s"), errors="coerce").astype("Int64")
    return rad

def gold_radtest(store, P_test, test_meta, name="model", B=1000, show=True):
    """P_test: test image prob (N,14). study-level mean -> CheXpert vs radiologist label AP (+CI)"""
    rad = load_rad(store).set_index("study_id")
    ps, u = to_study(P_test, test_meta["study"]); yc, _ = to_study(test_meta["y"], test_meta["study"])
    keep = np.isin(u, rad.index.to_numpy()); u, ps, yc = u[keep], ps[keep], yc[keep]
    subj = pd.Series(test_meta["subject"], index=test_meta["study"]).groupby(level=0).first().loc[u].to_numpy()
    rows = []
    for c, d in enumerate(DISEASE_LABELS):
        if d not in rad.columns: continue
        r = np.nan_to_num(rad.loc[u, d].to_numpy(dtype=float), nan=0.0)   # CheXpert format: blank = not mentioned -> negative
        ok_r = r != -1; yr = (r == 1).astype(int)                          # uncertain (-1) excluded
        ok_c = yc[:, c] >= 0; ycc = (yc[:, c] >= 0.5).astype(int)
        row = dict(model=name, disease=d, target="*" if d in TARGET5 else "", n_study=int(ok_r.sum()), pos_rad=int(yr[ok_r].sum()), pos_chx=int(ycc[ok_c].sum()))
        if 0 < yr[ok_r].sum() < ok_r.sum():
            row["AP_rad [CI]"] = fmt(boot_ci(yr[ok_r], ps[ok_r, c], subj[ok_r], _ap, B)); row["AUC_rad [CI]"] = fmt(boot_ci(yr[ok_r], ps[ok_r, c], subj[ok_r], _auc, B))
            row["AP_rad"] = _ap(yr[ok_r], ps[ok_r, c])
        if 0 < ycc[ok_c].sum() < ok_c.sum(): row["AP_chx"] = _ap(ycc[ok_c], ps[ok_c, c]); row["AUC_chx"] = _auc(ycc[ok_c], ps[ok_c, c])
        rows.append(row)
    t = pd.DataFrame(rows)
    if "AP_rad" in t and "AP_chx" in t: t["dAP(rad-chx)"] = t["AP_rad"] - t["AP_chx"]
    if show:
        print(f"===== {name}: radiologist-labeled test ({keep.sum()} study, report-based gold) =====")
        print(t.round(3).to_string(index=False))
        print(f"mean AP: CheXpert {t['AP_chx'].mean():.4f} | radiologist {t['AP_rad'].mean():.4f} | target-5 radiologist {t.loc[t.target=='*','AP_rad'].mean():.4f}")
    return t

# ---- gold 2: REFLACX (image-based, 5 radiologist) ----
def gold_reflacx(P, meta, name="model", B=1000, cert=(4, 3), test_only=False, show=True, subset=None):
    """P: reflacx image prob (N,14) ; meta: S['reflacx']. CheXpert label (same image) vs REFLACX gold."""
    from sklearn.metrics import cohen_kappa_score
    rfx = pd.read_parquet(f"{WORK}/gold_reflacx.parquet").set_index("dicom_id")
    keep = np.isin(meta["dicom"], rfx.index.to_numpy())
    subset = subset or ("test" if test_only else "all")                  # all | test (patient kokhono dekha hoy ni) | nontest (study-mode-e patient-er onno exam train-e chilo)
    sp_ = rfx.reindex(meta["dicom"])["split"].to_numpy()
    if subset == "test": keep &= sp_ == "test"
    elif subset == "nontest": keep &= sp_ != "test"
    d_ = meta["dicom"][keep]; G = rfx.loc[d_]; Pk = P[keep]; st = meta["st"][keep]; subj = meta["subject"][keep]
    rows = []
    for cls in REFLACX_CLASSES:
        srcs = GOLD_SCORE.get(cls, [cls]); ci = [DISEASE_LABELS.index(s) for s in srcs]
        score = Pk[:, ci].max(1)
        row = dict(model=name, cls=cls, target="*" if cls in TARGET5 else "")
        for k in cert:
            g = G[f"g{k}_{cls}"].to_numpy(); ok = ~np.isnan(g); yy = g[ok].astype(int)
            row[f"n_lab"] = int(ok.sum()); row[f"pos_c{k}"] = int(yy.sum())
            if 0 < yy.sum() < len(yy):
                row[f"AP_c{k} [CI]"] = fmt(boot_ci(yy, score[ok], subj[ok], _ap, B)); row[f"AUC_c{k} [CI]"] = fmt(boot_ci(yy, score[ok], subj[ok], _auc, B))
                row[f"AP_c{k}"] = _ap(yy, score[ok]); row[f"prev_c{k}"] = yy.mean()
        if len(ci) == 1:                                                          # CheXpert label (same image) -- labeler vs gold
            c = ci[0]; g = G[f"g{cert[0]}_{cls}"].to_numpy(); ok = (~np.isnan(g)) & (st[:, c] != -1)
            ch = (st[ok, c] == 1).astype(int)
            if 0 < ch.sum() < ok.sum():
                row["AP_chxlabel"] = _ap(ch, score[ok]); row["pos_chx"] = int(ch.sum())
                row["kappa(chx,gold)"] = cohen_kappa_score(ch, g[ok].astype(int)) if len(np.unique(g[ok])) > 1 else np.nan
        rows.append(row)
    t = pd.DataFrame(rows)
    if show:
        print(f"===== {name}: REFLACX gold ({ {'all': 'all', 'test': 'test split only (unseen patient)', 'nontest': 'train/val split (study-mode: same patient-er onno exam train-e)'}[subset]}: {keep.sum()} image, {len(np.unique(subj))} patient) | "
              f"positive = radiologist certainty >= {cert[0]} (main), >= {cert[1]} (sensitivity) =====")
        cols = [c for c in t.columns if not (c.startswith("AP_c") and "[" not in c) and c != "prev_c3"]
        print(t[cols].round(3).to_string(index=False))
        m = t[f"AP_c{cert[0]}"]; print(f"mean AP (gold, cert>={cert[0]}): all {m.mean():.4f} | target-5 {t.loc[t.target=='*', f'AP_c{cert[0]}'].mean():.4f}")
    return t

# ---- gold 3: PE-severity (edema grade 0-3) ----
def gold_pe(store, P, sev, meta, split_df=None, name="model", B=1000, show=True, regex_check=True):
    """(a) regex severity label vs expert/consensus grade ; (b) model edema prob / expected severity vs grade"""
    from scipy.stats import spearmanr
    from sklearn.metrics import cohen_kappa_score
    pe = pd.read_parquet(f"{WORK}/gold_pe.parquet"); split_df = split_df if split_df is not None else pd.read_parquet(SPLIT_LOCAL)
    ei = DISEASE_LABELS.index("Edema"); si = SEVERITY_GRADED.index("Edema")
    p_ed = P[:, ei]; esev = p_ed * (sev[:, si, :] * np.array([1, 2, 3])).sum(1)
    out = {}
    if regex_check and show:
        print(f"===== PE-severity: report regex label quality (amader severity label vs gold grade 0=none 1=vascular congestion 2=interstitial 3=alveolar) =====")
        st = split_df.groupby("study_id").agg(st=("st_Edema", "first"), sv=("severity_Edema", "max"))
        for src in ("expert", "consensus"):
            g = pe[pe.source == src]
            if not len(g) or "study_id" not in g: continue
            j = g.dropna(subset=["study_id", "grade"]).drop_duplicates("study_id").join(st, on="study_id", how="inner")
            ours = np.where(j.st == 1, np.maximum(j.sv, 1), np.where(j.st == -1, np.nan, 0)); ok = ~np.isnan(ours)
            print(f"\n[{src}] study {len(j)} | CheXpert Edema label x gold grade:")
            print(pd.crosstab(j.st.map({1: "pos", 0: "neg", 2: "blank", -1: "uncertain"}), j.grade.astype(int)).to_string())
            print(f"regex severity (0 none,1 mild,2 moderate,3 severe) x gold grade:")
            print(pd.crosstab(ours[ok].astype(int), j.grade[ok].astype(int), rownames=["regex"], colnames=["gold"]).to_string())
            rho = spearmanr(ours[ok], j.grade[ok]).correlation
            kq = cohen_kappa_score(ours[ok].astype(int), j.grade[ok].astype(int), weights="quadratic")
            print(f"Spearman {rho:.3f} | weighted kappa (quadratic) {kq:.3f}  (scale alada -- kappa shudhu indication)")
            out[f"regex_{src}"] = dict(rho=rho, kappa_q=kq, n=int(ok.sum()))
    rows = []
    for src in ("consensus", "expert"):
        g = pe[pe.source == src].dropna(subset=["grade"])
        if not len(g): continue
        if src == "consensus" and "dicom_id" in g and g.dicom_id.notna().any():
            gm = g.drop_duplicates("dicom_id").set_index("dicom_id")["grade"]; k = np.isin(meta["dicom"], gm.index.to_numpy())
            gr = gm.loc[meta["dicom"][k]].to_numpy(float); a, b, grp = p_ed[k], esev[k], meta["subject"][k]; unit = "image"
        else:
            gm = g.drop_duplicates("study_id").set_index("study_id")["grade"]; k = np.isin(meta["study"], gm.index.to_numpy())
            ps_, u = to_study(np.stack([p_ed[k], esev[k]], 1), meta["study"][k]); a, b = ps_[:, 0], ps_[:, 1]
            gr = gm.loc[u].to_numpy(float); grp = pd.Series(meta["subject"][k], index=meta["study"][k]).groupby(level=0).first().loc[u].to_numpy(); unit = "study"
        r = dict(model=name, gold=src, unit=unit, n=len(gr), grades=str(pd.Series(gr).value_counts().sort_index().to_dict()),
                 spearman_p_edema=spearmanr(a, gr).correlation, spearman_E_sev=spearmanr(b, gr).correlation)
        for th in (1, 2, 3):
            yy = (gr >= th).astype(int)
            if 0 < yy.sum() < len(yy):
                r[f"AUC grade>={th} (p_edema) [CI]"] = fmt(boot_ci(yy, a, grp, _auc, B)); r[f"AUC grade>={th} (E_sev)"] = round(_auc(yy, b), 3)
        rows.append(r)
    t = pd.DataFrame(rows)
    if show:
        print(f"\n===== {name}: PE-severity gold -- model edema probability / expected severity (E_sev = p_edema x E[severity]) =====")
        print(t.round(3).to_string(index=False))
    out["model"] = t
    return out

# ---- Grad-CAM demo (v3-er moto) ----
def gradcam(m, img_u8, lat, cls, aug, dev):
    m.eval(); m.zero_grad(set_to_none=True)
    x = aug.eval(img_u8[None].to(dev)).requires_grad_(False)
    with torch.enable_grad():
        fmap, pooled = m.fmap_pooled(x); fmap.retain_grad()
        dl = m.csra(fmap, torch.tensor([lat], device=dev, dtype=torch.float32)); dl[0, cls].backward()
    w = fmap.grad.mean((2, 3), keepdim=True); cam = F.relu((w * fmap.detach()).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(RES, RES), mode="bilinear", align_corners=False).squeeze().cpu().numpy()
    return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

def plot_prediction(gray, e, i, pr, a, cam, target_idx, threshold=0.2, top_n=8):
    """v3 cell 15-er layout: X-ray | Grad-CAM | top-8 (correct/wrong) ; niche age bar, gender bar, severity"""
    import matplotlib.pyplot as plt, matplotlib.cm as cm, matplotlib.patches as mpatches
    age_yr = float(a["age"][i]); p_female = float(a["gen"][i]); view = "Lateral" if e["lat"][i] == 1.0 else "Frontal"
    real_age = f"{e['age'][i]:.0f}y" if not np.isnan(e["age"][i]) else "Unknown"
    real_gender = {1.0: "Female", 0.0: "Male"}.get(e["gender"][i], "Unknown")
    gt = [d for c, d in enumerate(DISEASE_LABELS) if d != "No Finding" and e["st"][i, c] == 1]
    fig = plt.figure(figsize=(19, 12)); gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 0.75], hspace=0.4, wspace=0.32)
    ax0, axc, ax1, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[1, :])
    fig.suptitle(f"{real_gender}, {real_age}  |  {view}  |  GT: {', '.join(gt) if gt else 'No Finding'}", fontsize=14, fontweight="bold", y=1.02)
    ax0.imshow(gray, cmap="gray"); ax0.set_title(f"X-ray ({RES})", fontsize=11, fontweight="bold"); ax0.axis("off")
    axc.imshow(np.clip(0.55 * np.stack([gray] * 3, -1) + 0.45 * cm.jet(cam)[..., :3], 0, 1))
    axc.set_title(f"Grad-CAM (CSRA): {DISEASE_LABELS[target_idx]} ({pr[target_idx]*100:.0f}%)", fontsize=11, fontweight="bold"); axc.axis("off")
    top = np.argsort(pr)[::-1][:top_n][::-1]; col = ["#2ecc71" if e["st"][i, c] == 1 else "#e74c3c" for c in top]
    bars = ax1.barh(np.arange(len(top)), pr[top], color=col, edgecolor="white", height=0.6); ax1.axvline(0.5, color="black", lw=1.2, ls="--", alpha=0.6)
    ax1.set_yticks(np.arange(len(top))); ax1.set_yticklabels([DISEASE_LABELS[c] for c in top], fontsize=9); ax1.set_xlim(0, 1.08)
    ax1.set_xlabel("Probability (calibrated, 0.5 = decision)", fontsize=10); ax1.set_title(f"Top-{top_n} Predictions", fontsize=11, fontweight="bold")
    for b, v in zip(bars, pr[top]): ax1.text(v + 0.02, b.get_y() + b.get_height() / 2, f"{v:.2f}", va="center", fontsize=9)
    ax1.legend(handles=[mpatches.Patch(color="#2ecc71", label="Correct"), mpatches.Patch(color="#e74c3c", label="Wrong")], loc="lower right", fontsize=8)
    ax2.axis("off"); an = float(np.clip(age_yr / 90, 0, 1))
    ax2.add_patch(mpatches.FancyBboxPatch((0.05, 0.74), 0.9, 0.09, boxstyle="round,pad=0.01", facecolor="#ecf0f1", edgecolor="#bdc3c7", transform=ax2.transAxes, clip_on=False))
    ax2.add_patch(mpatches.FancyBboxPatch((0.05, 0.74), 0.9 * an, 0.09, boxstyle="round,pad=0.01", facecolor="#f39c12", edgecolor="white", transform=ax2.transAxes, clip_on=False))
    ax2.text(0.5, 0.87, "Predicted Age", ha="center", transform=ax2.transAxes, fontsize=9, color="#666")
    ax2.text(0.5, 0.80, f"{age_yr:.1f} years", ha="center", transform=ax2.transAxes, fontsize=11, fontweight="bold")
    gpred = "Female" if p_female >= 0.5 else "Male"; gconf = p_female if p_female >= 0.5 else 1 - p_female; gcol = "#e91e8c" if gpred == "Female" else "#2980b9"
    ax2.add_patch(mpatches.FancyBboxPatch((0.05, 0.54), 0.9, 0.09, boxstyle="round,pad=0.01", facecolor="#ecf0f1", edgecolor="#bdc3c7", transform=ax2.transAxes, clip_on=False))
    ax2.add_patch(mpatches.FancyBboxPatch((0.05, 0.54), 0.9 * gconf, 0.09, boxstyle="round,pad=0.01", facecolor=gcol, edgecolor="white", alpha=0.85, transform=ax2.transAxes, clip_on=False))
    ax2.text(0.5, 0.67, "Predicted Gender", ha="center", transform=ax2.transAxes, fontsize=9, color="#666")
    ax2.text(0.5, 0.60, f"{gpred}  ({gconf*100:.1f}%)", ha="center", transform=ax2.transAxes, fontsize=12, fontweight="bold", color=gcol)
    sv = [f"{d}: {SEV_LABELS[int(a['sev'][i, j].argmax())]}" for j, d in enumerate(SEVERITY_GRADED) if pr[DISEASE_LABELS.index(d)] >= threshold]
    ax2.text(0.5, 0.42, "Predicted severity (graded diseases, if positive):", ha="center", transform=ax2.transAxes, fontsize=9, fontweight="bold", color="#555")
    ax2.text(0.5, 0.33, ", ".join(sv) if sv else "None positive", ha="center", transform=ax2.transAxes, fontsize=8, color="#555", wrap=True)
    ax2.set_title("Predicted Confidence Summary", fontsize=11, fontweight="bold")
    return fig

def demo_predictions(store, S, tta, T, n=6, weights="best"):
    """v3 cell 15: val-er >=2 finding-wala n-ta (alada patient) sample -> prediction + Grad-CAM"""
    import matplotlib.pyplot as plt
    from torchvision.io import decode_jpeg, read_file, ImageReadMode
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); wl = f"{WORK}/demo_w.pt"
    store.download(f"{CKPT}/{weights}.pt", wl); m = Net(pretrained=False).to(dev); m.load_state_dict(torch.load(wl, map_location="cpu", weights_only=False)["model"])
    aug = GPUAug(dev, channels_last=False); e = S["val"]
    multi = np.where((e["st"][:, [i for i in range(NCLS) if i != NF]] == 1).sum(1) >= 2)[0]
    rng = np.random.RandomState(42); seen, pick = set(), []
    for i in rng.permutation(multi):
        if e["subject"][i] in seen: continue
        seen.add(e["subject"][i]); pick.append(int(i))
        if len(pick) >= n: break
    p = sig(tta_logit(e, tta) - lg(T[("TTA", "sel")])); a = tta_aux(e, tta)
    os.makedirs(f"{WORK}/pred_samples", exist_ok=True)
    for k, i in enumerate(pick):
        img = decode_jpeg(read_file(os.path.join(IMG_DIR, f"{e['dicom'][i]}.jpg")), mode=ImageReadMode.GRAY)
        pr = p[i]; pn = pr.copy(); pn[NF] = -1; tgt = int(np.argmax(pn)) if pn.max() >= 0.5 else NF
        cam = gradcam(m, img, float(e["lat"][i]), tgt, aug, dev)
        print(f"Sample {k} (patient {e['subject'][i]}): {e['dicom'][i]}.jpg")
        fig = plot_prediction(img[0].numpy() / 255.0, e, i, pr, a, cam, tgt)
        plt.savefig(f"{WORK}/pred_samples/prediction_sample_{k}.png", dpi=120, bbox_inches="tight"); plt.show(); plt.close(fig)

def save_calibrated(store, T, tta, weights="best"):
    """v3-er mimic_best_calibrated.pt: per-class threshold bias-e bosano (0.5 = TTA calibrated decision)"""
    wl = f"{WORK}/cal_src.pt"; store.download(f"{CKPT}/{weights}.pt", wl)
    sd = torch.load(wl, map_location="cpu", weights_only=False)["model"]
    sd["csra.lat.bias"] = sd["csra.lat.bias"] - torch.tensor(lg(T[("TTA", "sel")]), dtype=sd["csra.lat.bias"].dtype)
    loc = f"{WORK}/best_calibrated_{MODEL}.pt"
    torch.save({"model": sd, "t_star": T[("TTA", "sel")], "t_star_tta": T[("TTA", "sel")], "t_star_none": T[("noTTA", "sel")],
                "t_calib_tta": T[("TTA", "calib")], "t_calib_none": T[("noTTA", "calib")], "tta_views": list(tta), "src_weights": weights}, loc)
    store.upload(loc, f"{CKPT}/best_calibrated.pt"); os.remove(loc); print(f"saved: {CKPT}/best_calibrated.pt (TTA {tta})")

# ---- ensemble input (v3 key format + calib / gold set) ----
def save_ens_inputs(store, S, tta, T):
    sv = {}
    for s in EVAL_SETS:
        e = S[s]; sv[f"{s}_y_raw"] = e["y"]; sv[f"{s}_y_old"] = e["y_old"]; sv[f"{s}_view"] = e["view"].astype(str); sv[f"{s}_image_path"] = e["path"].astype(str); sv[f"{s}_study_id"] = e["study"]
        sv[f"{s}_is_lateral"] = e["lat"]; sv[f"{s}_dicom_id"] = e["dicom"].astype(str); sv[f"{s}_subject_id"] = e["subject"]
        for v in TTA_VIEWS:
            sv[f"{s}_logit_{v}"] = e["L"][v]
            if s in ("test", "reflacx", "pe", "vindr_test"): sv[f"{s}_sev_{v}"] = e["sev"][v]
    loc = f"{WORK}/ens_inputs_{TAG}.npz"
    np.savez_compressed(loc, **sv, views=np.array(list(TTA_VIEWS)), tta_selected=np.array(tta), t_star_none=T[("noTTA", "sel")],
                        t_star_tta=T[("TTA", "sel")], t_calib_none=T[("noTTA", "calib")], t_calib_tta=T[("TTA", "calib")],
                        disease_labels=np.array(DISEASE_LABELS), model=MODEL, res=RES)
    store.upload(loc, f"{CKPT}/ens_inputs_{TAG}.npz")
    p = sig(tta_logit(S["test"], tta)); p0 = sig(tta_logit(S["test"], ["orig"]))
    tl = f"{WORK}/test_preds_{TAG}.npz"
    np.savez_compressed(tl, y_raw=S["test"]["y"], y_prob=sig(lg(p) - lg(T[("TTA", "sel")])), y_prob_noTTA=sig(lg(p0) - lg(T[("noTTA", "sel")])),
                        y_prob_raw=p, tta=np.array("+".join(tta)), image=S["test"]["dicom"].astype(str), study_id=S["test"]["study"])
    store.upload(tl, f"{CKPT}/test_preds_{TAG}.npz")
    print(f"saved: {CKPT}/ens_inputs_{TAG}.npz, test_preds_{TAG}.npz | sets: " + ", ".join(f"{s}={len(S[s]['y']):,}" for s in EVAL_SETS))


# ======================= ft2 reports: dual label (test) + VinDr external test =======================
def dual_label_report(S, tta, name=None, show=True):
    """test: notun label vs purono CheXpert label vs 'agree' (dui label same) -- image + study, AP/AUC per class"""
    name = name or A["name"]; e = S["test"]; p = sig(tta_logit(e, tta)); rows = []
    yn, yo = e["y"], e["y_old"]; agree = np.where((yn == yo), yn, -1.0)
    for lvl in ("image", "study"):
        if lvl == "study":
            P_, _ = to_study(p, e["study"]); Yn, _ = to_study(yn, e["study"]); Yo, _ = to_study(yo, e["study"]); Ya = np.where(np.round(Yn, 3) == np.round(Yo, 3), Yn, -1.0)
            Yn, Yo, Ya = np.round(Yn, 3), np.round(Yo, 3), np.round(Ya, 3)
        else: P_, Yn, Yo, Ya = p, yn, yo, agree
        for lab, Y in (("new (CheXbert/LLM)", Yn), ("old (CheXpert)", Yo), ("agree (dui label same)", Ya)):
            st_ = np.where(Y < 0, -1, (Y >= 0.5)).astype(np.int8); ap, auc = ap_auc(st_, P_)
            r = dict(model=name, level=lvl, label=lab, mAP=np.nanmean(ap), AUC=np.nanmean(auc),
                     mAP_t5=np.nanmean(ap[[DISEASE_LABELS.index(d) for d in TARGET5]]))
            r.update({f"AP {d[:12]}": ap[i] for i, d in enumerate(DISEASE_LABELS)}); rows.append(r)
    t = pd.DataFrame(rows)
    if show:
        print(f"===== {name}: TEST -- notun label vs purono label vs agree (TTA {tta}) =====")
        print(t[["level", "label", "mAP", "AUC", "mAP_t5"]].round(4).to_string(index=False))
        print(t[t.level == "image"].drop(columns=["model", "level", "mAP", "AUC", "mAP_t5"]).set_index("label").T.round(3).to_string())
    return t

def vindr_test_report(S, tta, T=None, name=None, B=1000, show=True):
    """VinDr-CXR test (3k, radiologist consensus, external hospital) -- AP/AUC (image bootstrap CI) + F1 raw 0.5 / per-class threshold"""
    name = name or A["name"]; e = S["vindr_test"]; p = sig(tta_logit(e, tta)); y = e["y"]; g = e["dicom"]; rows = []
    thr = T[("TTA", "sel")] if T is not None else np.full(NCLS, 0.5)
    for c, d in enumerate(DISEASE_LABELS):
        m = y[:, c] >= 0; yy = (y[m, c] >= 0.5).astype(int)
        if m.sum() == 0: continue
        r = dict(model=name, disease=d, target="*" if d in TARGET5 else "", n=int(m.sum()), pos=int(yy.sum()))
        if 0 < yy.sum() < len(yy):
            r["AP [CI]"] = fmt(boot_ci(yy, p[m, c], g[m], _ap, B)); r["AUC [CI]"] = fmt(boot_ci(yy, p[m, c], g[m], _auc, B))
            r["AP"] = _ap(yy, p[m, c]); r["AUC"] = _auc(yy, p[m, c]); r["prev"] = yy.mean()
            for tn, th in (("F1@0.5", 0.5), ("F1@thr", thr[c])):
                pr = p[m, c] >= th; tp = (pr & (yy == 1)).sum(); r[tn] = 2 * tp / max(pr.sum() + yy.sum(), 1)
        rows.append(r)
    t = pd.DataFrame(rows)
    if show and len(t):
        print(f"===== {name}: VinDr-CXR TEST (external, radiologist consensus; {len(y):,} image) =====")
        print(t.drop(columns=["model"]).round(3).to_string(index=False))
        print(f"mean AP {t.AP.mean():.4f} | AUC {t.AUC.mean():.4f} | target AP {t.loc[t.target == '*', 'AP'].mean():.4f}")
    return t
