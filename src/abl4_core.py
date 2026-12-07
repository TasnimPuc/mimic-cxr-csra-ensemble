"""MIMIC-CXR ablation round 4 (EffNet-B4, 512, CSRA, strongAug, NegBio/2nd-labeler down-weight 0.5, pos_weight<=15):
notun label (relabel_v1) + external data (VinDr-CXR, NODE21) + box-attention loss.
GCS job queue (je kono sonkhok account x 2 GPU). Selection: MIMIC calib+val (old/new label), REFLACX non-test (radiologist),
VinDr/NODE21 10% holdout. MIMIC test, radiologist test, REFLACX test, VinDr test -- ekhane kokhono load hoy na."""
import os, io, json, time, math, copy, random, fcntl, tarfile
from collections import OrderedDict
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler

# ======================= config =======================
GCS_PROJECT, CACHE_BUCKET = os.environ.get("CXR_GCS_PROJECT", "mimic-cxr-training"), os.environ.get("CXR_BUCKET", "mimic-384-backup-2026")
ABL      = os.environ.get("ABL_PREFIX", "ablation_v4")
FT_SPLIT = "fulltrain_v1/split"
RL_PATH  = "relabel_v1/labels_study.parquet"
EXT      = "ext512"
WORK     = os.environ.get("ABL_WORK", "/kaggle/working/abl4")
IMG_DIR  = os.environ.get("ABL_IMG_DIR", "/tmp/cache_512")
DATA_LOCAL, BOX_LOCAL = f"{WORK}/data.parquet", f"{WORK}/boxes.parquet"
MODEL_NAME = os.environ.get("ABL_MODEL", "tf_efficientnet_b4.ns_jft_in1k")
PRETRAINED = os.environ.get("ABL_PRETRAINED", "1") == "1"
RES        = int(os.environ.get("ABL_RES", 512))

PROXY_FRAC, SEED = float(os.environ.get("ABL_PROXY_FRAC", 0.15)), 2026      # train-role patient-er 15% (~52k image)
BATCH, LR, WD, LAYER_DECAY = 32, 2e-4, 0.05, 0.85
DROP_PATH, HEAD_DROP, GRAD_CLIP = 0.3, 0.2, 1.0
EPOCHS = int(os.environ.get("ABL_EPOCHS", 6))
WARMUP, MIN_LR_FRAC, EMA_DECAY = 500, 0.01, 0.999
EVAL_EPOCHS = tuple(sorted({min(3, EPOCHS), EPOCHS}))
CKPT_EVERY, HEARTBEAT_EVERY, STALE_MIN = int(os.environ.get("ABL_CKPT_EVERY", 1200)), 200, float(os.environ.get("ABL_STALE_MIN", 30))
NUM_WORKERS = int(os.environ.get("ABL_NUM_WORKERS", 3))
EVAL_BATCH, MAX_STEPS = 48, int(os.environ.get("ABL_MAX_STEPS", 0))
PW_MAX, NB_W = 15.0, 0.5
CSRA_LAM, CSRA_TEMPS = 0.1, (1, 99)
BOX_GRID, MAX_BOX = 64, 24
MIN_POS_EVAL = 5                                                           # eval-e class-er positive < 5 hole AP bad

DISEASE_LABELS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Enlarged Cardiomediastinum", "Fracture",
                  "Lung Lesion", "Lung Opacity", "No Finding", "Pleural Effusion", "Pleural Other", "Pneumonia",
                  "Pneumothorax", "Support Devices"]
K = len(DISEASE_LABELS); IDX = {d: i for i, d in enumerate(DISEASE_LABELS)}
TARGET5 = ["Enlarged Cardiomediastinum", "Fracture", "Lung Lesion", "Pleural Other", "Consolidation"]
OTHER9 = [d for d in DISEASE_LABELS if d not in TARGET5]
SEVERITY_GRADED = ["Atelectasis", "Cardiomegaly", "Pleural Effusion", "Consolidation", "Edema", "Pneumothorax", "Pneumonia"]
SEV_COLS = [f"severity_{d}" for d in SEVERITY_GRADED]
def cols(p): return [f"{p}_{d}" for d in DISEASE_LABELS]
REFLACX_EVAL = ["Fracture", "Lung Lesion", "Consolidation", "Enlarged Cardiomediastinum", "Pleural Other", "Pleural Effusion",
                "Cardiomegaly", "Atelectasis", "Pneumothorax", "Edema", "Lung Opacity", "Support Devices"]
# eval set : (role, label prefix list)
EVAL_SETS = OrderedDict([("mimic", ("sel", ["n", "o"])), ("reflacx", ("reflacx", ["g"])),
                         ("vindr", ("vindr_hold", ["n"])), ("node21", ("node21_hold", ["n"]))])
FORBIDDEN_ROLES = ("test", "ext_test")

# ======================= jobs =======================
BASE = dict(labels="new", po="llm", ext=False, box=0.0, ecm_aorta=False, seed=1)
def _spec(**kw): s = dict(BASE); s.update(kw); return s
JOBS = OrderedDict([                                                      # order = queue priority
    ("base",           _spec(labels="old")),                              # round-3 recipe, CheXpert/NegBio label
    ("relabel",        _spec()),                                          # notun label (CheXbert + LLM Pleural Other)
    ("rl_ext",         _spec(ext=True)),                                  # + VinDr + NODE21 (classification only)
    ("rl_ext_box",     _spec(ext=True, box=0.1)),                         # + box attention loss
    ("relabel_s2",     _spec(seed=2)),                                    # noise floor
    ("rl_po_cb",       _spec(po="cb")),                                   # Pleural Other: CheXbert (LLM-er bodole)
    ("rl_ext_box_l03", _spec(ext=True, box=0.3)),
    ("rl_ext_box_ecm", _spec(ext=True, box=0.1, ecm_aorta=True)),         # VinDr Aortic enlargement -> ECM (+box)
])
REF_OLD, REF_NEW = ["base"], ["relabel", "relabel_s2"]
def jpath(name, f): return f"{ABL}/jobs/{name}/{f}"
def spec_desc(s):
    p = ["newLabel" if s["labels"] == "new" else "oldLabel"]
    if s["po"] == "cb": p.append("PO=CheXbert")
    if s["ext"]: p.append("+VinDr+NODE21")
    if s["box"]: p.append(f"box{s['box']:g}")
    if s["ecm_aorta"]: p.append("ECM=aorta")
    return "+".join(p) + f" (seed {s['seed']})"

# ======================= storage =======================
class Conflict(Exception): pass
class LostClaim(Exception): pass

class Store:
    def __init__(self):
        self.local = os.environ.get("ABL_LOCAL_STORE")
        if not self.local:
            from google.cloud import storage
            from requests.adapters import HTTPAdapter
            self.client = storage.Client(project=GCS_PROJECT)
            ad = HTTPAdapter(pool_connections=64, pool_maxsize=64); self.client._http.mount("https://", ad)
            self.b = self.client.bucket(CACHE_BUCKET)
    def _p(self, path):
        p = os.path.join(self.local, path); os.makedirs(os.path.dirname(p), exist_ok=True); return p
    def exists(self, path): return os.path.exists(self._p(path)) if self.local else self.b.blob(path).exists()
    def list(self, prefix):
        if self.local:
            out = []
            for r, _, fs in os.walk(self.local):
                for f in fs:
                    rel = os.path.relpath(os.path.join(r, f), self.local)
                    if rel.startswith(prefix) and not rel.endswith((".tmp", ".lock")): out.append(rel)
            return sorted(out)
        return sorted(b.name for b in self.client.list_blobs(CACHE_BUCKET, prefix=prefix))
    def read_json(self, path):
        if self.local:
            try:
                with open(self._p(path)) as f: d = json.load(f)
            except FileNotFoundError: return None, None
            return d, d.get("_gen")
        from google.api_core.exceptions import PreconditionFailed, NotFound
        for _ in range(5):
            blob = self.b.get_blob(path)
            if blob is None: return None, None
            try: return json.loads(blob.download_as_bytes(if_generation_match=blob.generation)), blob.generation
            except (PreconditionFailed, NotFound): time.sleep(1)
        raise RuntimeError(f"read_json failed: {path}")
    def write_json(self, path, d, if_gen=None):
        if self.local:
            p = self._p(path)
            with open(p + ".lock", "w") as lk:
                fcntl.flock(lk, fcntl.LOCK_EX); cur = None
                if os.path.exists(p):
                    with open(p) as f: cur = json.load(f).get("_gen")
                if if_gen is not None and (cur or 0) != if_gen: raise Conflict(path)
                d = dict(d, _gen=(cur or 0) + 1)
                with open(p + ".tmp", "w") as f: json.dump(d, f)
                os.replace(p + ".tmp", p); return d["_gen"]
        from google.api_core.exceptions import PreconditionFailed
        blob = self.b.blob(path)
        try: blob.upload_from_string(json.dumps(d), content_type="application/json", if_generation_match=if_gen)
        except PreconditionFailed: raise Conflict(path)
        return blob.generation
    def upload(self, local, path, if_absent=False):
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
    def delete(self, path):
        try:
            if self.local: os.remove(self._p(path))
            else: self.b.blob(path).delete()
        except Exception: pass

class Claim:
    def __init__(self, store, name, me, gen):
        self.store, self.name, self.me, self.gen, self.path = store, name, me, gen, jpath(name, "claim.json")
    def beat(self, **extra):
        try: self.gen = self.store.write_json(self.path, dict(worker=self.me, heartbeat=time.time(), **extra), if_gen=self.gen)
        except Conflict: raise LostClaim(f"{self.name}: onno worker job-ta niye niyeche")

def finished(store, name): return store.exists(jpath(name, "DONE.json")) or store.exists(jpath(name, "FAILED.json"))
def try_claim(store, name, me):
    if finished(store, name): return None
    path = jpath(name, "claim.json"); d, gen = store.read_json(path); now = time.time()
    if d is not None and d.get("worker") != me and now - d.get("heartbeat", 0) < STALE_MIN * 60: return None
    try: g = store.write_json(path, dict(worker=me, heartbeat=now, claimed=now), if_gen=0 if d is None else gen)
    except Conflict: return None
    return Claim(store, name, me, g)

# ======================= data table =======================
def _get(store, path, local=None):
    local = local or f"{WORK}/{os.path.basename(path)}"
    if os.path.exists(local) or store.download(path, local): return local
    raise FileNotFoundError(f"GCS-e nei: {path}")

def build_tables(store, log=print):
    """ekta table (image row): file, dataset, role(train/sel/reflacx/vindr_hold/node21_hold), grp, aux,
    o_* (old CheXpert) / nbo_* (NegBio) / n_* (notun) / nbn_* (2nd-best labeler) / po_cb, nb_po_cb / ecma / g_* (REFLACX gold).
    GCS-e ekbar likha hoy (shob account same)."""
    os.makedirs(WORK, exist_ok=True)
    if store.download(f"{ABL}/data/data.parquet", DATA_LOCAL) and store.download(f"{ABL}/data/boxes.parquet", BOX_LOCAL):
        log("data.parquet + boxes.parquet GCS theke"); return pd.read_parquet(DATA_LOCAL), pd.read_parquet(BOX_LOCAL)
    sp = pd.read_parquet(_get(store, f"{FT_SPLIT}/split.parquet"))
    rl = pd.read_parquet(_get(store, RL_PATH)).drop_duplicates("study_id").set_index("study_id")
    rfx = pd.read_parquet(_get(store, f"{FT_SPLIT}/gold_reflacx.parquet"))
    ext = pd.read_parquet(_get(store, f"{EXT}/labels_all.parquet")); bx = pd.read_parquet(_get(store, f"{EXT}/boxes_all.parquet"))
    # ---- MIMIC ----
    tr_pat = np.sort(sp.loc[sp.role == "train", "subject_id"].unique())
    proxy = set(np.random.default_rng(SEED).permutation(tr_pat)[:int(round(PROXY_FRAC * len(tr_pat)))])
    rfx_nt = set(rfx.loc[rfx.split.astype(str) != "test", "dicom_id"].astype(str))
    role = np.select([(sp.role == "train") & sp.subject_id.isin(proxy), sp.role.isin(["calib", "val"]),
                      (sp.role == "gold") & sp.dicom_id.astype(str).isin(rfx_nt)], ["train", "sel", "reflacx"], "")
    m = sp.assign(role=role)[role != ""].reset_index(drop=True)
    out = pd.DataFrame(dict(file=m.file, dataset="mimic", role=m.role, grp="p" + m.subject_id.astype(str), study_id=m.study_id,
                            dicom_id=m.dicom_id.astype(str), Age=m.Age, Gender=m.Gender, IsLateral=m.IsLateral))
    for c in SEV_COLS: out[c] = m[c].fillna(0).astype(np.int64).to_numpy()
    R = rl.reindex(m.study_id); has = R["st_Atelectasis"].notna().to_numpy()
    if (~has).any(): log(f"  WARN: {int((~has).sum())} MIMIC image-er study relabel-e nei -> old label")
    for d in DISEASE_LABELS:
        out[f"o_{d}"] = m[f"st_{d}"].astype(np.int8).to_numpy(); out[f"nbo_{d}"] = m[f"nb_{d}"].astype(np.int8).to_numpy()
        out[f"n_{d}"] = np.where(has, R[f"st_{d}"].fillna(2), m[f"st_{d}"]).astype(np.int8)
        out[f"nbn_{d}"] = np.where(has, R[f"nb_{d}"].fillna(2), m[f"nb_{d}"]).astype(np.int8)
    po = "Pleural Other"
    out["po_cb"] = np.where(has, R[f"cbi_{po}"].fillna(2), m[f"st_{po}"]).astype(np.int8)
    out["nb_po_cb"] = np.where(has, R[f"chx_{po}"].fillna(2), m[f"nb_{po}"]).astype(np.int8)
    out["ecma"] = np.int8(-1)
    # REFLACX gold (certainty >= 4, reader majority)
    G = rfx.assign(dicom_id=rfx.dicom_id.astype(str)).set_index("dicom_id").reindex(out.dicom_id)
    for d in DISEASE_LABELS:
        c = f"g4_{d}"
        out[f"g_{d}"] = (np.where(G[c].isna(), -1, G[c]).astype(np.int8) if (d in REFLACX_EVAL and c in G) else np.int8(-1))
    out.loc[out.role != "reflacx", cols("g")] = -1
    # ---- external ----
    ext = ext[~ext.role.isin(FORBIDDEN_ROLES)].copy()
    er = np.where(ext.role == "ext_train", "train", ext.dataset + "_hold")
    e = pd.DataFrame(dict(file=ext.file, dataset=ext.dataset, role=er, grp=ext.file, study_id=-1, dicom_id=ext.file.str[:-4],
                          Age=ext.Age.astype(float), Gender=ext.Gender.astype(float), IsLateral=np.float32(0)))
    for c in SEV_COLS: e[c] = 0
    for d in DISEASE_LABELS:
        v = ext[f"st_{d}"].astype(np.int8).to_numpy()
        for p in ("o", "nbo", "n", "nbn"): e[f"{p}_{d}"] = v
        e[f"g_{d}"] = np.int8(-1)
    e["po_cb"] = e[f"n_{po}"]; e["nb_po_cb"] = e[f"n_{po}"]
    e["ecma"] = ext["st_ECM_aorta"].fillna(-1).astype(np.int8).to_numpy() if "st_ECM_aorta" in ext else np.int8(-1)
    df = pd.concat([out, e], ignore_index=True)
    df["Age"] = df.Age.astype(float).clip(0, 90)
    assert not df.role.isin(FORBIDDEN_ROLES).any()
    # ---- boxes: shudhu train image, 512 coordinate ----
    b = bx[bx.file.isin(set(df.loc[df.role == "train", "file"])) & bx.cls.isin(DISEASE_LABELS)].copy()
    b["aorta"] = b.class_name.astype(str).str.lower().str.contains("aortic")
    b = b[["file", "dataset", "cls", "aorta", "x0", "y0", "x1", "y1"]].reset_index(drop=True)
    df.to_parquet(DATA_LOCAL, index=False); b.to_parquet(BOX_LOCAL, index=False)
    for loc, key in ((DATA_LOCAL, "data.parquet"), (BOX_LOCAL, "boxes.parquet")):
        try: store.upload(loc, f"{ABL}/data/{key}", if_absent=True)
        except Conflict: store.download(f"{ABL}/data/{key}", loc)
    log("data.parquet + boxes.parquet banano holo -> GCS")
    return pd.read_parquet(DATA_LOCAL), pd.read_parquet(BOX_LOCAL)

def data_summary(df, box, log=print):
    rows = []
    for (ds, r), g in df.groupby(["dataset", "role"]):
        row = dict(dataset=ds, role=r, images=len(g), groups=g.grp.nunique())
        for d in TARGET5:
            p = "g" if r == "reflacx" else "n"
            row[d[:12] + "+"] = int((g[f"{p}_{d}"] == 1).sum())
        if ds == "mimic" and r != "reflacx":
            for d in TARGET5: row[d[:7] + "+old"] = int((g[f"o_{d}"] == 1).sum())
        rows.append(row)
    log(pd.DataFrame(rows).fillna("").to_string(index=False))
    log("box (train, class x dataset):\n" + box.groupby(["dataset", "cls"]).size().unstack(0).fillna(0).astype(int).to_string())

def arm_labels(df, spec):
    """arm-er training label (state, nb) -- shudhu train role"""
    p, q = ("n", "nbn") if spec["labels"] == "new" else ("o", "nbo")
    st = df[cols(p)].to_numpy(np.int8).copy(); nb = df[cols(q)].to_numpy(np.int8).copy()
    if spec["po"] == "cb":
        st[:, IDX["Pleural Other"]] = df.po_cb.to_numpy(); nb[:, IDX["Pleural Other"]] = df.nb_po_cb.to_numpy()
    if spec["ecm_aorta"]:
        v = (df.dataset == "vindr").to_numpy(); st[v, IDX["Enlarged Cardiomediastinum"]] = df.ecma.to_numpy()[v]
        nb[v, IDX["Enlarged Cardiomediastinum"]] = st[v, IDX["Enlarged Cardiomediastinum"]]
    return st, nb

def arm_boxes(tr, st, box, spec):
    """image -> (MAX_BOX, 5) [cls, x0, y0, x1, y1]; shudhu label==1 class-er box; ECM (aorta) box shudhu ecm arm-e"""
    out = np.full((len(tr), MAX_BOX, 5), -1, np.float32)
    if not spec["box"] or not spec["ext"] or len(box) == 0: return out, 0
    b = box if spec["ecm_aorta"] else box[~box.aorta]
    fi = pd.Series(np.arange(len(tr)), index=tr.file.to_numpy())
    b = b[b.file.isin(fi.index)]
    r = fi.loc[b.file].to_numpy(); c = b.cls.map(IDX).to_numpy()
    keep = st[r, c] == 1; b, r, c = b[keep], r[keep], c[keep]
    n = 0; cnt = np.zeros(len(tr), int)
    for ri, ci, x0, y0, x1, y1 in zip(r, c, b.x0, b.y0, b.x1, b.y1):
        if cnt[ri] >= MAX_BOX: continue
        out[ri, cnt[ri]] = (ci, x0, y0, x1, y1); cnt[ri] += 1; n += 1
    return out, n

# ======================= image cache =======================
def ensure_images(store, files, dest=IMG_DIR, threads=8, log=print):
    """MIMIC cache512 shard (dorkari gulo) + ext512 shard (test shard bade) -> dest. file-lock: ek machine-e ekbar."""
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(dest, exist_ok=True); files = set(files)
    with open(os.path.join(dest, ".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        man = pd.read_parquet(_get(store, "cache512/manifest.parquet", f"{WORK}/c512_manifest.parquet"))
        tars = [f"cache512/shards/{i:04d}.tar" for i in sorted(man.loc[man.file.isin(files), "shard"].unique())]
        vm_loc = f"{WORK}/vindr_shard_manifest.parquet"; vtest = set()
        try:
            vm = pd.read_parquet(_get(store, f"{EXT}/vindr/raw/shard_manifest.parquet", vm_loc))
            vtest = set(vm.loc[vm.split == "test", "shard"].astype(int))
        except Exception: pass
        for p in store.list(f"{EXT}/vindr/shards_v2/"):
            if p.endswith(".tar") and int(os.path.basename(p)[:4]) not in vtest: tars.append(p)
        tars += [p for p in store.list(f"{EXT}/node21/shards/") if p.endswith(".tar")]
        mark = lambda p: os.path.join(dest, "." + p.replace("/", "_"))
        todo = [p for p in tars if not os.path.exists(mark(p))]
        t0 = time.time()
        def one(p):
            loc = os.path.join(dest, "_dl_" + p.replace("/", "_"))
            store.download(p, loc)
            with tarfile.open(loc) as tf:
                try: tf.extractall(dest, filter="data")
                except TypeError: tf.extractall(dest)
            os.remove(loc); open(mark(p), "w").close()
        if todo:
            with ThreadPoolExecutor(threads) as ex: list(ex.map(one, todo))
            log(f"image cache: {len(todo)} shard namano holo | {(time.time()-t0)/60:.1f} min")
    miss = [f for f in files if not os.path.exists(os.path.join(dest, f))]
    if miss: log(f"  WARN: {len(miss)} image cache-e nei (bad dewa hobe), e.g. {miss[:3]}")
    return set(miss)

# ======================= dataset / aug =======================
def norm_stats():
    try:
        import timm; c = timm.models.get_pretrained_cfg(MODEL_NAME); return tuple(c.mean), tuple(c.std)
    except Exception: return (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

class CXRDataset(Dataset):
    def __init__(self, df, st, nb=None, boxes=None):
        self.files = df["file"].to_numpy().copy(); self.state = st.copy(); self.nb = (nb if nb is not None else st).copy()
        self.sev = df[SEV_COLS].fillna(0).to_numpy(np.int64).copy()
        age = df["Age"].to_numpy(np.float32); g = df["Gender"].to_numpy(np.float32)
        self.age_k, self.age = (~np.isnan(age)).astype(np.float32), np.nan_to_num(age / 90.0).astype(np.float32)
        self.gen_k, self.gen = (~np.isnan(g)).astype(np.float32), np.nan_to_num(g).astype(np.float32)
        self.lat = df["IsLateral"].to_numpy(np.float32).copy()
        self.boxes = boxes if boxes is not None else np.full((len(df), 1, 5), -1, np.float32)
    def __len__(self): return len(self.files)
    def __getitem__(self, i):
        from torchvision.io import decode_jpeg, read_file, ImageReadMode
        img = decode_jpeg(read_file(os.path.join(IMG_DIR, self.files[i])), mode=ImageReadMode.GRAY)
        if img.shape[-2:] != (RES, RES):
            img = F.interpolate(img[None].float(), size=(RES, RES), mode="bilinear", align_corners=False)[0].round().clamp(0, 255).to(torch.uint8)
        f = lambda a: torch.tensor(float(a[i]), dtype=torch.float32)
        return (img, torch.from_numpy(self.state[i].copy()), torch.from_numpy(self.sev[i].copy()), f(self.age), f(self.age_k),
                f(self.gen), f(self.gen_k), f(self.lat), torch.from_numpy(self.nb[i].copy()), torch.from_numpy(self.boxes[i].copy()))

STRONG = dict(area=(0.70, 1.0), ratio=(0.90, 1.10), rot=10.0, trans=0.05, shear=5.0, bc=0.25, gamma=(0.8, 1.25), blur_p=0.2, sharp_p=0.2, noise_p=0.2)

def _gauss_blur(x, sigma):
    B, _, H, W = x.shape; k = 5
    r = torch.arange(k, device=x.device, dtype=x.dtype) - k // 2
    g = torch.exp(-(r[None] ** 2) / (2 * sigma[:, None] ** 2)); g = g / g.sum(1, keepdim=True)
    y = x.reshape(1, B, H, W)
    y = F.conv2d(F.pad(y, (2, 2, 0, 0), mode="reflect"), g.view(B, 1, 1, k), groups=B)
    y = F.conv2d(F.pad(y, (0, 0, 2, 2), mode="reflect"), g.view(B, 1, k, 1), groups=B)
    return y.reshape(B, 1, H, W)

class GPUAug:
    def __init__(self, device):
        m, s = norm_stats()
        self.mean = torch.tensor(m, device=device).view(1, 3, 1, 1); self.std = torch.tensor(s, device=device).view(1, 3, 1, 1)
    def _norm(self, x): return ((x.expand(-1, 3, -1, -1) - self.mean) / self.std).contiguous(memory_format=torch.channels_last)
    def eval(self, u8): return self._norm(u8.float() / 255.0)
    @torch.no_grad()
    def train(self, u8):
        """-> (x, theta). theta = output->input affine (box mask-eo same transform)"""
        a = STRONG; x = u8.float() / 255.0; B, dev = x.size(0), x.device
        U = lambda lo, hi: torch.empty(B, device=dev).uniform_(lo, hi)
        area = U(*a["area"]); ratio = torch.exp(U(math.log(a["ratio"][0]), math.log(a["ratio"][1])))
        sx = torch.sqrt(area * ratio).clamp(max=1.0); sy = torch.sqrt(area / ratio).clamp(max=1.0)
        tx = (1 - sx) * U(-1, 1) + 2 * a["trans"] * U(-1, 1); ty = (1 - sy) * U(-1, 1) + 2 * a["trans"] * U(-1, 1)
        th = torch.deg2rad(U(-a["rot"], a["rot"])); sh = torch.tan(torch.deg2rad(U(-a["shear"], a["shear"])))
        c, s = torch.cos(th), torch.sin(th)
        theta = torch.stack([torch.stack([sx * c, sx * (c * sh - s), tx], 1), torch.stack([sy * s, sy * (s * sh + c), ty], 1)], 1)
        x = F.grid_sample(x, F.affine_grid(theta, list(x.shape), align_corners=False), mode="bilinear", padding_mode="zeros", align_corners=False)
        v = lambda t: t.view(B, 1, 1, 1)
        x = x * v(U(1 - a["bc"], 1 + a["bc"])); m = x.mean((2, 3), keepdim=True); x = (x - m) * v(U(1 - a["bc"], 1 + a["bc"])) + m
        x = x.clamp(0, 1).clamp_min(1e-6) ** v(torch.exp(U(math.log(a["gamma"][0]), math.log(a["gamma"][1]))))
        r = U(0, 1); bl = _gauss_blur(x, U(0.4, 1.0))
        x = torch.where(v(r < a["blur_p"]), bl, x)
        x = torch.where(v((r >= a["blur_p"]) & (r < a["blur_p"] + a["sharp_p"])), x + v(U(0.3, 1.0)) * (x - bl), x)
        x = x + torch.randn_like(x) * v(U(0.005, 0.02) * (U(0, 1) < a["noise_p"]).float())
        return self._norm(x.clamp(0, 1)), theta

# ======================= model =======================
class CSRAHead(nn.Module):
    def __init__(self, c_in, n_cls, lam=CSRA_LAM, temps=CSRA_TEMPS):
        super().__init__()
        self.conv = nn.Conv2d(c_in, n_cls, 1, bias=False); self.lam, self.temps = lam, temps; self.lat = nn.Linear(1, n_cls)
    def forward(self, fmap, is_lateral):
        s = (self.conv(fmap) / self.conv.weight.flatten(1).norm(dim=1).view(1, -1, 1, 1)).flatten(2).float()   # (B,K,HW)
        att = sum(s.max(2).values if T >= 99 else (torch.softmax(s * T, 2) * s).sum(2) for T in self.temps)
        return s.mean(2) + self.lam * att + self.lat(is_lateral.unsqueeze(1).float()), s

class MultiTaskModel(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        import timm
        self.backbone = timm.create_model(MODEL_NAME, pretrained=pretrained, num_classes=0, drop_rate=0.0, drop_path_rate=DROP_PATH)
        C_ = self.backbone.num_features; cat = C_ + 1
        self.disease_head = CSRAHead(C_, K)
        self.severity_head = nn.Sequential(nn.Linear(cat, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 21))
        self.age_head = nn.Linear(cat, 1); self.gender_head = nn.Linear(cat, 1); self.head_drop = nn.Dropout(HEAD_DROP)
    def forward(self, x, is_lateral):
        fmap = self.backbone.forward_features(x)
        f = torch.cat([self.head_drop(self.backbone.forward_head(fmap)), is_lateral.unsqueeze(1).to(fmap.dtype)], 1)
        dis, s = self.disease_head(fmap, is_lateral)
        return dis, self.severity_head(f).view(-1, 7, 3), self.age_head(f).squeeze(1), self.gender_head(f).squeeze(1), s

def param_groups(model):
    nl = len(model.backbone.blocks) + 1; scales = [LAYER_DECAY ** (nl - i) for i in range(nl + 1)]
    def lid(n):
        if not n.startswith("backbone."): return nl
        n = n[9:]
        if n.startswith(("conv_stem", "bn1")): return 0
        if n.startswith("blocks."): return int(n.split(".")[1]) + 1
        return nl
    G = {}
    for n, p in model.named_parameters():
        if not p.requires_grad: continue
        l = lid(n); d = 0.0 if (p.ndim <= 1 or n.endswith(".bias")) else WD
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

# ======================= losses =======================
def _bin(st): return torch.where(st == 1, 1, torch.where(st == -1, -1, 0))
def disease_loss(z, state, nb, pw):
    """BCE + pos_weight, -1 mask, blank = 0, labeler onmil -> weight NB_W (round-3 winner)"""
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

def box_masks(boxes, theta, h, w):
    """boxes (B,M,5) 512-coord -> aug-er por (B,K,h,w) feature-grid mask (box chhoto hole-o >= 1 cell)"""
    B, M, _ = boxes.shape; dev = boxes.device; G = BOX_GRID; cell = 512.0 / G          # box = ext512 coordinate
    cls = boxes[..., 0].long(); valid = cls >= 0
    ctr = (torch.arange(G, device=dev, dtype=torch.float32) + 0.5) * cell
    x0, y0, x1, y1 = [boxes[..., i] for i in range(1, 5)]
    half = cell / 2
    inx = (ctr.view(1, 1, G) >= (x0 - half)[..., None]) & (ctr.view(1, 1, G) <= (x1 + half)[..., None])
    iny = (ctr.view(1, 1, G) >= (y0 - half)[..., None]) & (ctr.view(1, 1, G) <= (y1 + half)[..., None])
    m = (iny[..., :, None] & inx[..., None, :] & valid[..., None, None]).float()            # (B,M,G,G)
    oh = F.one_hot(cls.clamp(min=0), K).float() * valid[..., None].float()                    # (B,M,K)
    mask = torch.einsum("bmk,bmhw->bkhw", oh, m).clamp(max=1.0)
    mask = F.grid_sample(mask, F.affine_grid(theta.float(), [B, K, G, G], align_corners=False), mode="bilinear", padding_mode="zeros", align_corners=False)
    return F.adaptive_max_pool2d((mask > 0.5).float(), (h, w))

def box_loss(s, boxes, theta):
    """s (B,K,HW) CSRA class score map. -log(softmax attention mass inside box), box-wala (image,class) pair-e gor"""
    if not (boxes[..., 0] >= 0).any(): return s.new_zeros(()), 0
    hw = s.shape[2]; h = w = int(round(math.sqrt(hw)))
    mask = box_masks(boxes, theta, h, w).flatten(2)                                         # (B,K,HW)
    has = mask.sum(2) > 0
    if not has.any(): return s.new_zeros(()), 0
    mass = (torch.softmax(s, 2) * mask).sum(2)
    return -torch.log(mass[has].clamp_min(1e-6)).mean(), int(has.sum())

# ======================= metrics =======================
def ap_table(L, P):
    """L (N,K) 1/0/-1(ignore) ; P prob. class-er positive < MIN_POS_EVAL hole bad"""
    from sklearn.metrics import average_precision_score, roc_auc_score
    ap, auc, npos = {}, {}, {}
    for c, d in enumerate(DISEASE_LABELS):
        m = L[:, c] != -1; y = (L[m, c] == 1).astype(int); npos[d] = int(y.sum())
        if MIN_POS_EVAL <= y.sum() < len(y):
            ap[d] = float(average_precision_score(y, P[m, c])); auc[d] = float(roc_auc_score(y, P[m, c]))
    mean = lambda D, names: float(np.mean([D[n] for n in names if n in D])) if any(n in D for n in names) else float("nan")
    return dict(map5=mean(ap, TARGET5), map9=mean(ap, OTHER9), map=mean(ap, DISEASE_LABELS), auc=mean(auc, DISEASE_LABELS), ap=ap, npos=npos)

def eval_labels(df_set, prefix):
    """eval label: blank(2) -> 0, uncertain -> -1 (bad)"""
    L = df_set[cols(prefix)].to_numpy(np.int8)
    return np.where(L == 1, 1, np.where(L == -1, -1, 0)).astype(np.int8)

# ======================= train one arm =======================
@torch.no_grad()
def predict(m, loader, aug, dev):
    m.eval(); out = []
    for b in loader:
        with autocast(dev.type, enabled=dev.type == "cuda"):
            out.append(m(aug.eval(b[0].to(dev, non_blocking=True)), b[7].to(dev, non_blocking=True))[0].float().cpu().numpy())
    return np.concatenate(out)

def run_arm(store, claim, name, spec, log=print):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.backends.cudnn.benchmark = True
    ck_local = f"{WORK}/ckpt_{name}.pt"; os.makedirs(WORK, exist_ok=True); ck = None
    if store.download(jpath(name, "ckpt.pt"), ck_local):
        ck = torch.load(ck_local, map_location="cpu", weights_only=False); os.remove(ck_local); spec = ck["spec"]
    seed = spec["seed"]; torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    df, box = build_tables(store, log=lambda *a: None)
    use = df.role.isin(["train"] + [r for r, _ in EVAL_SETS.values()]) & ((df.dataset == "mimic") | spec["ext"] | (df.role != "train"))
    miss = ensure_images(store, df.loc[use, "file"], log=log)
    df = df[~df.file.isin(miss)].reset_index(drop=True)
    tr = df[(df.role == "train") & ((df.dataset == "mimic") | spec["ext"])].reset_index(drop=True)
    st, nb = arm_labels(tr, spec)
    bxs, nbox = arm_boxes(tr, st, box, spec)
    pos = (st == 1).sum(0); neg = ((st == 0) | (st == 2)).sum(0)
    pw_np = np.clip(np.sqrt(neg / np.maximum(pos, 1)), 1.0, PW_MAX).astype(np.float32)
    prior = np.clip(pos / np.maximum(pos + neg, 1), 1e-4, 1 - 1e-4); pw = torch.tensor(pw_np, device=dev)
    sevc = np.array([(tr[SEV_COLS].to_numpy() == k).sum() for k in (1, 2, 3)], dtype=np.float64)
    sw = torch.tensor(sevc.sum() / (3 * np.maximum(sevc, 1)), dtype=torch.float32, device=dev)
    tr_ds = CXRDataset(tr, st, nb, bxs)
    ev = {}
    for sname, (role, prefs) in EVAL_SETS.items():
        d_ = df[df.role == role].reset_index(drop=True)
        if len(d_): ev[sname] = (d_, {p: eval_labels(d_, p) for p in prefs})
    steps = len(tr_ds) // BATCH
    if MAX_STEPS: steps = min(steps, MAX_STEPS)
    total = EPOCHS * steps
    comp = tr.dataset.value_counts().to_dict()
    log(f"[{name}] {spec_desc(spec)} | train {len(tr_ds):,} {comp} | box {nbox:,} | eval " + ", ".join(f"{k}={len(v[0]):,}" for k, v in ev.items())
        + f" | {steps} step/epoch x {EPOCHS} | pos_weight " + ", ".join(f"{d[:6]}={w:.1f}" for d, w in zip(DISEASE_LABELS, pw_np)))
    raw = MultiTaskModel(pretrained=PRETRAINED and ck is None).to(dev).to(memory_format=torch.channels_last)
    with torch.no_grad(): raw.disease_head.lat.bias.copy_(torch.tensor(np.log(prior / (1 - prior)) + np.log(pw_np), dtype=torch.float32))
    opt = torch.optim.AdamW(param_groups(raw), lr=LR); scaler = GradScaler(dev.type, enabled=dev.type == "cuda"); ema = EMA(raw, EMA_DECAY)
    if dev.type == "cuda" and RES >= 512: raw.backbone.set_grad_checkpointing(True)
    start_epoch, start_step, evals, hist = 0, 0, {}, []
    if ck is not None:
        raw.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); ema.module.load_state_dict(ck["ema"])
        if ck.get("scaler"): scaler.load_state_dict(ck["scaler"])
        start_epoch, start_step, evals, hist = ck["epoch"], ck["step"], ck["evals"], ck["hist"]
        log(f"  resume: epoch {start_epoch} step {start_step}"); del ck
    model = raw; aug = GPUAug(dev)
    ldr_kw = dict(num_workers=NUM_WORKERS, pin_memory=dev.type == "cuda", **({"prefetch_factor": 4} if NUM_WORKERS else {}))
    def lr_at(g):
        if g < WARMUP: return LR * (g + 1) / WARMUP
        p = min(1.0, (g - WARMUP) / max(1, total - WARMUP)); return LR * (MIN_LR_FRAC + (1 - MIN_LR_FRAC) * 0.5 * (1 + math.cos(math.pi * p)))
    def batches(epoch, skip):
        g = torch.Generator().manual_seed(seed * 1000 + epoch)
        idx = torch.randperm(len(tr_ds), generator=g)[:steps * BATCH].tolist()
        return [idx[i * BATCH:(i + 1) * BATCH] for i in range(skip, steps)]
    def save_ckpt(epoch, step):
        torch.save(dict(model=raw.state_dict(), opt=opt.state_dict(), ema=ema.module.state_dict(), scaler=scaler.state_dict(),
                        epoch=epoch, step=step, evals=evals, hist=hist, spec=spec), ck_local)
        for i in range(3):
            try: store.upload(ck_local, jpath(name, "ckpt.pt")); break
            except Exception as e: log(f"  ckpt upload fail ({e}), retry"); time.sleep(10 * (i + 1))
        os.remove(ck_local); claim.beat(job=name, epoch=epoch, step=step)
    t_arm = time.time()
    for epoch in range(start_epoch, EPOCHS):
        skip = start_step if epoch == start_epoch else 0
        if skip < steps:
            model.train(); loader = DataLoader(tr_ds, batch_sampler=batches(epoch, skip), **ldr_kw)
            acc = dict(dis=0.0, box=0.0, n=0, nb=0); t_ref = None
            for step, b in enumerate(loader, start=skip):
                g = epoch * steps + step
                img, state, sev, age, agek, gen, genk, lat, nbst, bx = [t.to(dev, non_blocking=True) for t in b]
                x, theta = aug.train(img)
                for pg in opt.param_groups: pg["lr"] = lr_at(g) * pg["scale"]
                with autocast(dev.type, enabled=dev.type == "cuda"):
                    dl, sl, ap_, gl, smap = model(x, lat)
                dis = disease_loss(dl, state, nbst, pw); loss = dis + aux_loss(sl, ap_, gl, sev, age, agek, gen, genk, sw)
                if spec["box"]:
                    bl, npair = box_loss(smap, bx, theta)
                    if npair: loss = loss + spec["box"] * bl; acc["box"] += float(bl.detach()); acc["nb"] += 1
                opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(raw.parameters(), GRAD_CLIP); scaler.step(opt); scaler.update(); ema.update(g)
                if step % 50 == 0: acc["dis"] += float(dis.detach()); acc["n"] += 1
                if step == skip + 50: t_ref = time.time()
                if (step + 1) % 500 == 0 or step + 1 == steps:
                    rate = (step - skip - 50) * BATCH / (time.time() - t_ref) if t_ref and step > skip + 60 else float("nan")
                    left = ((EPOCHS - epoch) * steps - step - 1) * BATCH / rate / 60 if rate == rate else float("nan")
                    log(f"  [{name}] ep {epoch+1}/{EPOCHS} step {step+1}/{steps} | dis {acc['dis']/max(acc['n'],1):.4f}"
                        + (f" | box {acc['box']/max(acc['nb'],1):.3f}" if spec["box"] else "") + f" | lr {lr_at(g):.2e} | {rate:.0f} img/s | arm ETA ~{left:.0f} min")
                    if not math.isfinite(float(loss.detach())): raise RuntimeError("loss NaN/inf")
                    acc = dict(dis=0.0, box=0.0, n=0, nb=0)
                if (step + 1) % HEARTBEAT_EVERY == 0: claim.beat(job=name, epoch=epoch, step=step + 1)
                if (step + 1) % CKPT_EVERY == 0 and step + 1 < steps: save_ckpt(epoch, step + 1)
            del loader
        if (epoch + 1) in EVAL_EPOCHS and (epoch + 1) not in evals:
            te = time.time(); res = {}
            for sname, (d_, labs) in ev.items():
                ds = CXRDataset(d_, next(iter(labs.values())))
                logit = predict(ema.module, DataLoader(ds, batch_size=EVAL_BATCH, shuffle=False, **ldr_kw), aug, dev)
                prob = 1 / (1 + np.exp(-logit))
                res[sname] = {p: {k: v for k, v in ap_table(L, prob).items()} for p, L in labs.items()}
                f = f"{WORK}/preds_{name}_{sname}_ep{epoch+1}.npz"
                np.savez_compressed(f, logit=logit.astype(np.float16), files=d_["file"].to_numpy().astype(str))
                store.upload(f, jpath(name, f"preds_{sname}_ep{epoch+1}.npz")); os.remove(f)
            evals[epoch + 1] = res
            hist.append(dict(epoch=epoch + 1, **{f"{s}:{p}": round(v["map5"], 4) for s, r in res.items() for p, v in r.items()}))
            log(f"  [{name}] EVAL ep{epoch+1} (EMA) " + " | ".join(f"{s}:{p} mAP5={v['map5']:.4f} mAP={v['map']:.4f}" for s, r in res.items() for p, v in r.items())
                + f" | {(time.time()-te)/60:.1f} min")
        save_ckpt(epoch + 1, 0)
    final = evals[EPOCHS]
    slim = lambda r: {s: {p: {k: v for k, v in m.items() if k not in ("ap", "npos")} for p, m in rr.items()} for s, rr in r.items()}
    store.write_json(jpath(name, "DONE.json"), dict(name=name, spec=spec, desc=spec_desc(spec), final=final,
                     evals={str(k): slim(e) for k, e in evals.items()}, worker=claim.me, minutes=round((time.time() - t_arm) / 60, 1),
                     n_train=len(tr_ds), n_box=nbox, pos_weight=pw_np.round(2).tolist()))
    store.delete(jpath(name, "ckpt.pt"))
    log(f"[{name}] DONE " + " | ".join(f"{s}:{p} mAP5={v['map5']:.4f}" for s, r in final.items() for p, v in r.items()))
    return final

# ======================= status / aggregate =======================
def job_status(store):
    rows = []
    for n, sp in JOBS.items():
        d, _ = store.read_json(jpath(n, "DONE.json"))
        if d:
            f = d["final"]; rows.append(dict(job=n, status="DONE", desc=d["desc"], min=d["minutes"], worker=d["worker"],
                **{f"{s}:{p}": round(f[s][p]["map5"], 4) for s in f for p in f[s]})); continue
        if store.exists(jpath(n, "FAILED.json")): rows.append(dict(job=n, status="FAILED", desc=spec_desc(sp))); continue
        c, _ = store.read_json(jpath(n, "claim.json"))
        if c:
            age = (time.time() - c["heartbeat"]) / 60
            rows.append(dict(job=n, status="running" if age < STALE_MIN else "stale (resume hobe)", worker=c["worker"],
                             desc=f"{spec_desc(sp)} | ep {c.get('epoch','?')} step {c.get('step','?')} | beat {age:.0f} min"))
        else: rows.append(dict(job=n, status="pending", desc=spec_desc(sp)))
    return pd.DataFrame(rows).fillna("")

def _wap(y_sorted, W):
    tp = np.cumsum(W * y_sorted, 1); allc = np.cumsum(W, 1)
    return (W * y_sorted * (tp / np.maximum(allc, 1e-9))).sum(1) / np.maximum((W * y_sorted).sum(1), 1e-9)

def aggregate(store, sname, prefix, ref, B=1000, epoch=None, seed=0, chunk=100, log=print):
    """paired group (patient / image) bootstrap: arm - mean(ref arm). AP class-e positive < MIN_POS_EVAL hole bad."""
    epoch = epoch or EPOCHS
    df = pd.read_parquet(DATA_LOCAL); role = EVAL_SETS[sname][0]; D = df[df.role == role].set_index("file")
    P, Dn = {}, {}
    for n in JOBS:
        d, _ = store.read_json(jpath(n, "DONE.json")); loc = f"{WORK}/agg_{n}_{sname}_ep{epoch}.npz"
        if d is None or not (os.path.exists(loc) or store.download(jpath(n, f"preds_{sname}_ep{epoch}.npz"), loc)): continue
        z = np.load(loc); P[n] = pd.DataFrame(1 / (1 + np.exp(-z["logit"].astype(np.float32))), index=z["files"]); Dn[n] = d
    ref = [r for r in ref if r in P]
    if not ref: log(f"[{sname}:{prefix}] reference arm ({ref}) shesh hoy ni"); return None
    files = sorted(set.intersection(*[set(p.index) for p in P.values()]))
    H = D.loc[files]; L = eval_labels(H, prefix); grp = pd.factorize(H["grp"])[0]; ng = grp.max() + 1
    rng = np.random.default_rng(seed)
    cnt = np.stack([np.bincount(rng.integers(0, ng, ng), minlength=ng) for _ in range(B)]).astype(np.float32)
    valid = [c for c in range(K) if MIN_POS_EVAL <= (L[:, c] == 1).sum() < (L[:, c] != -1).sum()]
    names = list(P); APb = {n: np.full((B, K), np.nan) for n in names}; AP0 = {n: np.full(K, np.nan) for n in names}
    for c in valid:
        m = L[:, c] != -1; y = L[m, c] == 1; gc = grp[m]
        for n in names:
            s = P[n].loc[files].to_numpy()[m, c]; o = np.argsort(-s, kind="stable"); ys = y[o]; go = gc[o]
            AP0[n][c] = _wap(ys, np.ones((1, len(ys)), np.float32))[0]
            for i in range(0, B, chunk): APb[n][i:i + chunk, c] = _wap(ys, cnt[i:i + chunk][:, go])
    i5 = [IDX[d] for d in TARGET5 if IDX[d] in valid]; i9 = [IDX[d] for d in OTHER9 if IDX[d] in valid]
    base_b = np.mean([APb[n] for n in ref], 0); base_0 = np.mean([AP0[n] for n in ref], 0)
    rows = []
    for n in names:
        r = dict(arm=n, desc=Dn[n]["desc"], mAP5=np.nanmean(AP0[n][i5]) if i5 else np.nan, mAP9=np.nanmean(AP0[n][i9]) if i9 else np.nan)
        for key, idx in (("5", i5), ("9", i9)):
            if not idx: continue
            dl = APb[n][:, idx].mean(1) - base_b[:, idx].mean(1)
            r[f"d_mAP{key}"] = AP0[n][idx].mean() - base_0[idx].mean(); r[f"CI{key}"] = f"[{np.percentile(dl, 2.5):+.4f},{np.percentile(dl, 97.5):+.4f}]"
            if key == "5": r["sig5"] = "YES" if np.percentile(dl, 2.5) > 0 else ("NEG" if np.percentile(dl, 97.5) < 0 else "")
        for c in i5: r[f"dAP {DISEASE_LABELS[c][:10]}"] = AP0[n][c] - base_0[c]
        rows.append(r)
    log(f"\n===== {sname}:{prefix} | images {len(files):,} groups {ng:,} | ref = mean{ref} | positive: "
        + ", ".join(f"{DISEASE_LABELS[c][:10]}={int((L[:, c] == 1).sum())}" for c in valid if DISEASE_LABELS[c] in TARGET5) + " =====")
    return pd.DataFrame(rows)

def decide(store, log=print):
    """arm-wise summary + recommendation. primary = REFLACX non-test (independent radiologist) + MIMIC new-label;
    VinDr/NODE21 holdout = ext arm-er jonno in-distribution (secondary)."""
    rows = []
    for n in JOBS:
        d, _ = store.read_json(jpath(n, "DONE.json"))
        if not d: continue
        f = d["final"]; g = lambda s, p, k: f.get(s, {}).get(p, {}).get(k, np.nan)
        rows.append(dict(arm=n, desc=d["desc"], rfx_mAP5=g("reflacx", "g", "map5"), rfx_mAP=g("reflacx", "g", "map"),
                         mimic_new_mAP5=g("mimic", "n", "map5"), mimic_new_mAP9=g("mimic", "n", "map9"),
                         mimic_old_mAP5=g("mimic", "o", "map5"), vindr_mAP=g("vindr", "n", "map"), node21_lesion_AP=f.get("node21", {}).get("n", {}).get("ap", {}).get("Lung Lesion", np.nan),
                         hours=round(d["minutes"] / 60, 1)))
    t = pd.DataFrame(rows)
    if t.empty: log("kono arm shesh hoy ni"); return t
    log(t.round(4).to_string(index=False))
    if "relabel" in set(t.arm):
        r0 = t[t.arm.isin(REF_NEW)].mean(numeric_only=True)
        sp = t[t.arm.isin(REF_NEW)][["rfx_mAP5", "mimic_new_mAP5"]]
        spread = (sp.max() - sp.min()).to_dict() if len(sp) > 1 else {}
        cand = t[~t.arm.isin(["base"] + REF_NEW)].copy()
        cand["score"] = (cand.rfx_mAP5 - r0.rfx_mAP5) + (cand.mimic_new_mAP5 - r0.mimic_new_mAP5)
        cand["ok_map9"] = cand.mimic_new_mAP9 >= r0.mimic_new_mAP9 - 0.005
        log(f"\nrelabel reference (seed mean): rfx_mAP5 {r0.rfx_mAP5:.4f} | mimic_new mAP5 {r0.mimic_new_mAP5:.4f} | seed spread {spread}")
        log(cand[["arm", "desc", "score", "ok_map9"]].round(4).to_string(index=False))
    return t
