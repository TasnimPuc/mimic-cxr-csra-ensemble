"""External data -> 512 cache (MIMIC-CXR-JPG-er moto preprocessing) + label/box parquet.
VinDr-CXR (PhysioNet, credential, DICOM stream) + NODE21 (Zenodo, open, zip).  GCS output: ext512/
MIMIC-JPG pipeline (PhysioNet doc): raw pixel -> MONOCHROME1 invert -> min-max 0..255 -> cv2.equalizeHist ; tarpor amader cache: 512x512 square resize (bicubic), JPEG q90."""
import os, io, re, json, time, tarfile, subprocess, hashlib, socket
import numpy as np, pandas as pd

GCS_PROJECT, CACHE_BUCKET = os.environ.get("CXR_GCS_PROJECT", "mimic-cxr-training"), os.environ.get("CXR_BUCKET", "mimic-384-backup-2026")
EXT   = os.environ.get("EXT_PREFIX", "ext512")
WORK  = os.environ.get("EXT_WORK", "/kaggle/working/ext")
TMP   = os.environ.get("EXT_TMP", "/tmp/ext")
VINDR_BASE = "https://physionet.org/files/vindr-cxr/1.0.0"
NODE21_URL = "https://zenodo.org/records/5548363/files/dataset_node21.zip?download=1"
NODE21_MD5 = "0bc7a2f16d6ad41b343bfb568964c6d8"
RES, SHARD, HOLD_FRAC, SEED, STALE_MIN = 512, 250, 0.10, 2026, 30
LOCKS, VSHARDS, VMETA = "locks_v2", "shards_v2", "meta_v2"   # v1 (1000/shard) folder bad -- purono session-er output mishe na
NODE21_VERSION = os.environ.get("NODE21_VERSION", "original")   # "original" (pura CXR, MIMIC-er moto) | "processed" (lung crop, NOT recommended)

DISEASE_LABELS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Enlarged Cardiomediastinum", "Fracture",
                  "Lung Lesion", "Lung Opacity", "No Finding", "Pleural Effusion", "Pleural Other", "Pneumonia",
                  "Pneumothorax", "Support Devices"]
SEVERITY_GRADED = ["Atelectasis", "Cardiomegaly", "Pleural Effusion", "Consolidation", "Edema", "Pneumothorax", "Pneumonia"]
MASK = -1   # loss-e ignore (amader convention: -1 = uncertain = mask)

def _n(s): return re.sub(r"[^a-z0-9]", "", str(s).lower())
# amader class -> VinDr label (normalized). VinDr-e Support Devices nei -> mask. ECM default mask; alt column st_ECM_aorta.
VINDR_MAP = {"Atelectasis": ["atelectasis"], "Cardiomegaly": ["cardiomegaly"], "Consolidation": ["consolidation"],
             "Edema": ["edema"], "Fracture": ["ribfracture", "claviclefracture"],
             "Lung Lesion": ["nodulemass", "lungtumor", "lungcavity"], "Lung Opacity": ["lungopacity", "infiltration"],
             "Pleural Effusion": ["pleuraleffusion"], "Pleural Other": ["pleuralthickening"], "Pneumonia": ["pneumonia"],
             "Pneumothorax": ["pneumothorax"]}
ECM_AORTA = ["aorticenlargement"]
LESION_UNCERTAIN = ["otherlesion"]                                     # lesion 0 kintu "Other lesion" -> uncertain
OPACITY_CHILD = ["consolidation", "atelectasis", "edema", "nodulemass", "pneumonia", "ild", "interstitiallungdisease",
                 "pulmonaryfibrosis", "lungtumor"]                     # LO negative kintu child positive -> uncertain
NOFINDING = ["nofinding"]
BOX_CLASS = {v: k for k, vs in VINDR_MAP.items() for v in vs if v not in ("lungtumor", "pneumonia")}   # global label-er box nei
BOX_CLASS.update({v: "Enlarged Cardiomediastinum" for v in ECM_AORTA})

def log_default(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

# ======================= storage =======================
class Conflict(Exception): pass
class Store:
    def __init__(self):
        self.local = os.environ.get("EXT_LOCAL_STORE")
        if not self.local:
            from google.cloud import storage
            from requests.adapters import HTTPAdapter
            self.client = storage.Client(project=GCS_PROJECT)
            ad = HTTPAdapter(pool_connections=64, pool_maxsize=64); self.client._http.mount("https://", ad)
            self.b = self.client.bucket(CACHE_BUCKET)
    def _p(self, path):
        p = os.path.join(self.local, path); os.makedirs(os.path.dirname(p), exist_ok=True); return p
    def exists(self, path): return os.path.exists(self._p(path)) if self.local else self.b.blob(path).exists()
    def upload(self, local, path, if_absent=False, if_gen=None):
        if self.local:
            p = self._p(path)
            if if_absent and os.path.exists(p): raise Conflict(path)
            import shutil; shutil.copyfile(local, p + ".tmp"); os.replace(p + ".tmp", p); return
        from google.api_core.exceptions import PreconditionFailed
        g = 0 if if_absent else if_gen
        try: self.b.blob(path).upload_from_filename(local, if_generation_match=g, timeout=900)
        except PreconditionFailed: raise Conflict(path)
    def download(self, path, local):
        os.makedirs(os.path.dirname(local) or ".", exist_ok=True)
        if self.local:
            if not os.path.exists(self._p(path)): return False
            import shutil; shutil.copyfile(self._p(path), local); return True
        blob = self.b.blob(path)
        if not blob.exists(): return False
        blob.download_to_filename(local, timeout=900); return True
    def gen(self, path):
        if self.local: return 1 if os.path.exists(self._p(path)) else None
        b = self.b.get_blob(path); return b.generation if b else None
    def list(self, prefix):
        if self.local:
            root = self._p(prefix); d = os.path.dirname(root) if not prefix.endswith("/") else root
            out = []
            for r, _, fs in os.walk(d):
                for f in fs:
                    rel = os.path.relpath(os.path.join(r, f), self.local)
                    if rel.startswith(prefix) and not rel.endswith(".tmp"): out.append(rel)
            return sorted(out)
        return sorted(b.name for b in self.client.list_blobs(CACHE_BUCKET, prefix=prefix))
    def write_json(self, path, d, **kw):
        loc = f"{WORK}/_tmp_{os.getpid()}_{time.time_ns()}.json"; os.makedirs(WORK, exist_ok=True)
        with open(loc, "w") as f: json.dump(d, f)
        try: self.upload(loc, path, **kw)
        finally: os.remove(loc)
    def read_json(self, path):
        loc = f"{WORK}/_tmpr_{os.getpid()}_{time.time_ns()}.json"
        if not self.download(path, loc): return None
        with open(loc) as f: d = json.load(f)
        os.remove(loc); return d
    def put_df(self, df, path):
        loc = f"{WORK}/_df_{os.getpid()}_{time.time_ns()}.parquet"; os.makedirs(WORK, exist_ok=True)
        df.to_parquet(loc, index=False); self.upload(loc, path); os.remove(loc)
    def get_df(self, path):
        loc = f"{WORK}/_dfr_{os.getpid()}_{time.time_ns()}.parquet"
        if not self.download(path, loc): return None
        df = pd.read_parquet(loc); os.remove(loc); return df

def gp(*a): return "/".join([EXT, *a])

def try_claim(store, lock_path, done_path, me):
    """atomic claim (GCS generation match). stale (STALE_MIN) lock takeover."""
    if store.exists(done_path): return False
    try: store.write_json(lock_path, dict(worker=me, t=time.time()), if_absent=True); return True
    except Conflict: pass
    d = store.read_json(lock_path) or {}; g = store.gen(lock_path)
    if time.time() - d.get("t", 0) > STALE_MIN * 60 and g is not None:
        try: store.write_json(lock_path, dict(worker=me, t=time.time(), takeover=d.get("worker")), if_gen=g); return True
        except Conflict: return False
    return False

# ======================= image (MIMIC-JPG-er moto) =======================
def to_u8_mimic(a, monochrome1=False):
    import cv2
    a = np.asarray(a).astype(np.float32)
    if a.ndim == 3: a = a[..., 0] if a.shape[-1] in (3, 4) else a[0]
    if monochrome1: a = a.max() - a
    a = a - a.min(); mx = a.max()
    u8 = (a / mx * 255.0).astype(np.uint8) if mx > 0 else np.zeros(a.shape, np.uint8)
    return cv2.equalizeHist(u8)

def u8_to_jpg512(u8):
    from PIL import Image
    out = io.BytesIO(); Image.fromarray(u8).resize((RES, RES), Image.BICUBIC).save(out, format="JPEG", quality=90)
    return out.getvalue()

def _age(s):
    m = re.match(r"^\s*(\d+)\s*([YMWD]?)", str(s or ""))
    if not m: return np.nan
    v = float(m.group(1)); u = m.group(2) or "Y"
    v = v if u == "Y" else v / 12 if u == "M" else v / 52 if u == "W" else v / 365
    return v if 0 < v <= 110 else np.nan

def dicom_to_jpg(data):
    import pydicom
    ds = pydicom.dcmread(io.BytesIO(data), force=True)
    a = ds.pixel_array
    u8 = to_u8_mimic(a, str(ds.get("PhotometricInterpretation", "")).upper() == "MONOCHROME1")
    meta = dict(H=int(u8.shape[0]), W=int(u8.shape[1]), photometric=str(ds.get("PhotometricInterpretation", "")),
                sex=str(ds.get("PatientSex", "") or ""), age=_age(ds.get("PatientAge", "")),
                tsuid=str(getattr(getattr(ds, "file_meta", None), "TransferSyntaxUID", "")))
    return u8_to_jpg512(u8), meta

# ======================= PhysioNet HTTP (wget-er same credential) =======================
import threading
_TL = threading.local()
def _session(user, pw):
    """thread-local session (thread-gulo socket share kore na)"""
    s = getattr(_TL, "s", None)
    if s is None:
        import requests
        from requests.adapters import HTTPAdapter
        s = requests.Session(); s.auth = (user, pw); s.headers["User-Agent"] = "Wget/1.21.2"
        s.mount("https://", HTTPAdapter(pool_connections=2, pool_maxsize=2, max_retries=0)); _TL.s = s
    return s

def phys_get(url, user, pw, tries=6, timeout=(20, 180)):
    """requests + basic auth (wget --user --password-er shoman). 401/403 -> credential / DUA problem."""
    last = None
    for k in range(tries):
        try:
            r = _session(user, pw).get(url, timeout=timeout)
            if r.status_code in (401, 403): raise PermissionError(f"{r.status_code} {url} -- PhysioNet username/password ba VinDr DUA sign dekho")
            if r.status_code == 404: raise FileNotFoundError(url)
            if r.status_code in (429, 500, 502, 503, 504): raise ConnectionError(f"HTTP {r.status_code}")
            r.raise_for_status()
            if r.content[:15].lower().startswith((b"<!doctype", b"<html")): raise PermissionError(f"HTML page elo (login redirect?) {url}")
            return r.content
        except (PermissionError, FileNotFoundError): raise
        except Exception as e:
            last = e; time.sleep(min(60, 5 * 2 ** k)); _TL.s = None
    raise RuntimeError(f"download fail {url}: {last!r}")

def wget_file(url, dest, user=None, pw=None):
    """notebook-e dekhano 'wget' path (reference + fallback)."""
    cmd = ["wget", "-q", "-c", "-O", dest, url]
    if user: cmd[1:1] = ["--user", user, "--password", pw]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0: raise RuntimeError(f"wget fail ({r.returncode}) {url}: {r.stderr[-300:]}")

# ======================= VinDr-CXR =======================
VINDR_CSV = ["annotations_train.csv", "annotations_test.csv", "image_labels_train.csv", "image_labels_test.csv"]

def vindr_index(store, user, pw, log=log_default):
    """SHA256SUMS.txt theke exact path (Train/train case) + 4 CSV -> GCS ext512/vindr/raw/"""
    os.makedirs(f"{WORK}/vindr", exist_ok=True)
    idx_loc = f"{WORK}/vindr/files.parquet"
    if store.download(gp("vindr", "raw", "files.parquet"), idx_loc): files = pd.read_parquet(idx_loc)
    else:
        assert user and pw, "PHYSIONET_USER / PHYSIONET_PASS secret nei"
        txt = phys_get(f"{VINDR_BASE}/SHA256SUMS.txt", user, pw).decode()
        rows = [l.split(None, 1) for l in txt.splitlines() if l.strip()]
        files = pd.DataFrame([(h, p.strip().lstrip("*")) for h, p in rows], columns=["sha256", "path"])
        files.to_parquet(idx_loc, index=False); store.upload(idx_loc, gp("vindr", "raw", "files.parquet"))
        log(f"VinDr SHA256SUMS: {len(files):,} file")
    csv = {}
    for name in VINDR_CSV:
        loc = f"{WORK}/vindr/{name}"
        if not (os.path.exists(loc) or store.download(gp("vindr", "raw", name), loc)):
            hit = files[files.path.str.lower().str.endswith("/" + name.lower()) | (files.path.str.lower() == name.lower())]
            assert len(hit), f"{name} SHA256SUMS-e nei"
            with open(loc, "wb") as f: f.write(phys_get(f"{VINDR_BASE}/{hit.path.iloc[0]}", user, pw))
            store.upload(loc, gp("vindr", "raw", name)); log(f"  {hit.path.iloc[0]} downloaded")
        csv[name] = pd.read_csv(loc)
    dic = files[files.path.str.lower().str.endswith(".dicom") | files.path.str.lower().str.endswith(".dcm")].copy()
    dic["image_id"] = dic.path.str.rsplit("/", n=1).str[-1].str.rsplit(".", n=1).str[0]
    dic["split"] = np.where(dic.path.str.lower().str.startswith("test"), "test", "train")
    return dic.sort_values(["split", "image_id"], ascending=[False, True]).reset_index(drop=True), csv

def vindr_shards(dic):
    """train 1000/shard (0..14), test 1000/shard (15..17)"""
    out, s = [], 0
    for sp in ("train", "test"):
        d = dic[dic.split == sp].sort_values("image_id")
        for i in range(0, len(d), SHARD):
            out.append(d.iloc[i:i + SHARD].assign(shard=s)); s += 1
    return pd.concat(out, ignore_index=True)

def find_kaggle_vindr(ids_train, root="/kaggle/input"):
    """Kaggle competition 'vinbigdata-chest-xray-abnormalities-detection' attach thakle sei DICOM (network lage na).
    image_id PhysioNet-er sathe >= 99% mille tobei use."""
    if not os.path.isdir(root): return None
    for r, ds, fs in os.walk(root):
        if r.count(os.sep) - root.count(os.sep) > 4: ds[:] = []; continue
        if os.path.basename(r).lower() == "train" and any(f.endswith(".dicom") for f in fs[:50]):
            base = os.path.dirname(r); have = {f.rsplit(".", 1)[0] for f in fs if f.endswith(".dicom")}
            ov = len(have & set(ids_train)) / max(len(ids_train), 1)
            print(f"Kaggle VinDr candidate {base}: {len(have):,} train dicom | PhysioNet id overlap {ov:.1%}")
            if ov >= 0.99: return base
    return None

def _fetch_one(path, image_id, split, user, pw, local):
    try:
        if local:
            f = os.path.join(local, split, f"{image_id}.dicom")
            if not os.path.exists(f): raise FileNotFoundError(f)
            data = open(f, "rb").read()
        else: data = phys_get(f"{VINDR_BASE}/{path}", user, pw)
        jpg, meta = dicom_to_jpg(data)
        return image_id, jpg, dict(meta, ok=True, nbytes=len(data), err="")
    except PermissionError: raise
    except Exception as e:
        return image_id, None, dict(ok=False, nbytes=0, err=repr(e)[:300])

def vindr_build_shard(store, man, i, user, pw, threads=16, log=log_default, local=None, me=""):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    rows = man[man.shard == i]; t0 = last = time.time(); res = []; nb = 0
    lock = gp("vindr", LOCKS, f"{i:04d}.json")
    with ThreadPoolExecutor(threads) as ex:
        futs = [ex.submit(_fetch_one, p, iid, sp, user, pw, local) for p, iid, sp in zip(rows.path, rows.image_id, rows.split)]
        for k, f in enumerate(as_completed(futs), 1):
            r = f.result(); res.append(r); nb += r[2]["nbytes"]
            if k == 16 and not any(x[2]["ok"] for x in res):
                for g in futs: g.cancel()
                raise RuntimeError(f"prothom 16-tai fail: {res[0][2]['err']}")
            if time.time() - last > 60 or k == len(futs):
                dt = time.time() - t0; nf = sum(not x[2]["ok"] for x in res)
                log(f"  shard {i:04d}: {k}/{len(futs)} | {nb/1e6/dt:.1f} MB/s | {k/dt:.2f} img/s | fail {nf}"); last = time.time()
                store.write_json(lock, dict(worker=me, t=time.time(), done=k))          # heartbeat
    loc = f"{TMP}/vd_{i:04d}.tar"; os.makedirs(TMP, exist_ok=True); metas = []
    with tarfile.open(loc, "w") as tf:
        for iid, jpg, m in res:
            metas.append(dict(m, image_id=iid, file=f"vd_{iid}.jpg"))
            if jpg is None: continue
            ti = tarfile.TarInfo(f"vd_{iid}.jpg"); ti.size = len(jpg); ti.mtime = int(time.time()); tf.addfile(ti, io.BytesIO(jpg))
    md = pd.DataFrame(metas); fail = int((~md.ok).sum())
    store.put_df(md, gp("vindr", VMETA, f"{i:04d}.parquet"))
    store.upload(loc, gp("vindr", VSHARDS, f"{i:04d}.tar")); os.remove(loc)
    dt = time.time() - t0
    log(f"vindr shard {i:04d} DONE: {len(md)-fail}/{len(md)} | {dt/60:.1f} min | {nb/1e6/dt:.1f} MB/s" + (f" | FAIL {fail}: {md[~md.ok].err.iloc[0]}" if fail else ""))
    return fail

def speed_test(dic, user, pw, n=8, log=log_default):
    """1 ta file + n ta parallel -> MB/s, pura VinDr-er ETA"""
    from concurrent.futures import ThreadPoolExecutor
    paths = dic.path.iloc[:n + 1].tolist()
    t = time.time(); d = phys_get(f"{VINDR_BASE}/{paths[0]}", user, pw); t1 = time.time() - t
    log(f"1 file: {len(d)/1e6:.1f} MB in {t1:.1f}s = {len(d)/1e6/t1:.1f} MB/s")
    t = time.time()
    with ThreadPoolExecutor(n) as ex: sz = sum(len(x) for x in ex.map(lambda p: phys_get(f"{VINDR_BASE}/{p}", user, pw), paths[1:]))
    sp = sz / 1e6 / (time.time() - t); per = sz / n
    log(f"{n} parallel: {sp:.1f} MB/s | avg {per/1e6:.1f} MB/file -> pura 18k image ~{18000*per/1e6/sp/3600:.1f} h (1 account), ~{18000*per/1e6/sp/7200:.1f} h (2 account)")
    return sp

def vindr_worker(store, user, pw, me, threads=16, log=log_default, local=None):
    dic, _ = vindr_index(store, user, pw, log); man = vindr_shards(dic); n = int(man.shard.max()) + 1
    store.put_df(man[["image_id", "path", "split", "shard"]], gp("vindr", "raw", "shard_manifest.parquet"))
    if not local: phys_get(f"{VINDR_BASE}/{man.path.iloc[0]}", user, pw)    # credential check
    log(f"VinDr {len(man):,} image, {n} shard ({SHARD}/shard) | source: {local or 'PhysioNet stream'} | {threads} thread")
    order = list(range(n)) if me.endswith("A") else list(range(n))[::-1]
    for _round in range(4):
        for i in order:
            if try_claim(store, gp("vindr", LOCKS, f"{i:04d}.json"), gp("vindr", VSHARDS, f"{i:04d}.tar"), me):
                vindr_build_shard(store, man, i, user, pw, threads, log, local, me)
        if not vindr_status(store, n, log): break
        log("baki shard onno account-e cholche -- 5 min opekkha"); time.sleep(300)
    return vindr_status(store, n, log)

def vindr_status(store, n=None, log=log_default):
    have = {int(os.path.basename(p)[:4]) for p in store.list(gp("vindr", VSHARDS) + "/") if p.endswith(".tar")}
    if n is None:
        m = store.get_df(gp("vindr", "raw", "shard_manifest.parquet")); n = int(m.shard.max()) + 1 if m is not None else 18
    log(f"VinDr shard: {len(have)}/{n}"); return sorted(set(range(n)) - have)

def _idcol(df, *names):
    for c in df.columns:
        if _n(c) in names: return c
    return None

def _vote_table(lab):
    """image_labels_*.csv -> long (image_id, rad, lab normalized) shudhu positive. wide 0/1 column ba 'labels' string -- dui format-i."""
    idc, rc = _idcol(lab, "imageid"), _idcol(lab, "radid", "rad")
    other = [c for c in lab.columns if c not in (idc, rc)]
    rad = lab[rc].astype(str).to_numpy() if rc else np.full(len(lab), "C", object)
    if len(other) == 1 and _n(other[0]) == "labels":
        rows = [(i, r, _n(t)) for i, r, txt in zip(lab[idc], rad, lab[other[0]].astype(str))
                for t in re.split(r"[;,|]", txt) if t.strip() and t.strip().lower() != "nan"]
        return pd.DataFrame(rows, columns=["image_id", "rad", "lab"])
    v = lab[other].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy() > 0
    r_, c_ = np.nonzero(v)
    return pd.DataFrame(dict(image_id=lab[idc].to_numpy()[r_], rad=rad[r_], lab=[_n(other[j]) for j in c_]))

def vindr_labels(csv, log=log_default):
    """per image amader 14 class. train: 3 radiologist vote (>=2 pos, 1 -> uncertain mask, 0 neg); test: consensus."""
    out = []
    for sp in ("train", "test"):
        lab = csv[f"image_labels_{sp}.csv"]; vt = _vote_table(lab); known = set(vt.lab) | {_n(c) for c in lab.columns}
        allmapped = {v for vs in VINDR_MAP.values() for v in vs} | set(ECM_AORTA) | set(NOFINDING) | set(LESION_UNCERTAIN)
        miss = sorted(v for v in allmapped if v not in known)
        if miss: log(f"  [{sp}] WARN: ei VinDr label naam csv-e mile ni (mapping check koro): {miss}")
        idc = _idcol(lab, "imageid"); ids = lab[idc].drop_duplicates().to_numpy()
        def votes(names):
            s = vt[vt.lab.isin(names)].groupby("image_id").rad.nunique()
            return s.reindex(ids).fillna(0).astype(int).to_numpy()
        df = pd.DataFrame(dict(image_id=ids)); df["n_rad"] = lab.groupby(idc).size().reindex(ids).fillna(1).astype(int).to_numpy()
        def to_st(v):
            if sp == "test": return np.where(v >= 1, 1, 0)
            return np.where(v >= 2, 1, np.where(v == 1, MASK, 0))
        for d in DISEASE_LABELS:
            if d in VINDR_MAP:
                v = votes(VINDR_MAP[d]); df[f"vt_{d}"] = v; df[f"st_{d}"] = to_st(v)
        v = votes(ECM_AORTA); df["vt_ECM_aorta"] = v; df["st_ECM_aorta"] = to_st(v)
        df["st_Enlarged Cardiomediastinum"] = MASK; df["st_Support Devices"] = MASK
        lu = votes(LESION_UNCERTAIN); df.loc[(df["st_Lung Lesion"] == 0) & (lu >= 1), "st_Lung Lesion"] = MASK
        ch = votes(OPACITY_CHILD); df.loc[(df["st_Lung Opacity"] == 0) & (ch >= (1 if sp == "test" else 2)), "st_Lung Opacity"] = MASK
        nf = votes(NOFINDING); dis = [f"st_{d}" for d in VINDR_MAP]
        anypos = (df[dis].to_numpy() == 1).any(1)
        nf_st = (np.where(nf >= 1, 1, 0) if sp == "test" else np.where(nf >= 2, 1, np.where(nf == 1, MASK, 0)))
        df["st_No Finding"] = np.where(anypos, 0, nf_st); df["vt_No Finding"] = nf
        df["split"] = sp; out.append(df)
    df = pd.concat(out, ignore_index=True)
    for d in DISEASE_LABELS: df[f"st_{d}"] = df[f"st_{d}"].astype(np.int8)
    return df

def vindr_boxes(csv, meta):
    """annotations -> 512 coordinate. amader class-e map hoy emon box shudhu."""
    out = []
    for sp in ("train", "test"):
        a = csv[f"annotations_{sp}.csv"].copy(); cols = {_n(c): c for c in a.columns}
        a = a.rename(columns={cols["imageid"]: "image_id", cols["classname"]: "class_name",
                              cols["xmin"]: "x_min", cols["ymin"]: "y_min", cols["xmax"]: "x_max", cols["ymax"]: "y_max"})
        a["rad"] = a[cols["radid"]] if "radid" in cols else "C"
        a["vlab"] = [_n(c) for c in a.class_name]; a = a[a.vlab.isin(BOX_CLASS)].dropna(subset=["x_min", "y_min", "x_max", "y_max"])
        a["cls"] = a.vlab.map(BOX_CLASS); a["split"] = sp; out.append(a)
    b = pd.concat(out, ignore_index=True).merge(meta[["image_id", "W", "H"]], on="image_id", how="inner")
    sx, sy = RES / b.W, RES / b.H
    b = b.assign(x0=(b.x_min * sx).clip(0, RES), y0=(b.y_min * sy).clip(0, RES), x1=(b.x_max * sx).clip(0, RES), y1=(b.y_max * sy).clip(0, RES))
    b = b[(b.x1 - b.x0 >= 1) & (b.y1 - b.y0 >= 1)]
    b["file"] = "vd_" + b.image_id.astype(str) + ".jpg"; b["dataset"] = "vindr"
    return b[["file", "dataset", "image_id", "split", "rad", "class_name", "cls", "x0", "y0", "x1", "y1"]].reset_index(drop=True)

def holdout_split(ids, strat, frac=HOLD_FRAC, seed=SEED):
    """stratified (any positive vs none) random image holdout"""
    rng = np.random.default_rng(seed); ids = np.asarray(ids); strat = np.asarray(strat)
    hold = np.zeros(len(ids), bool)
    for s in np.unique(strat):
        ix = np.where(strat == s)[0]; rng.shuffle(ix); hold[ix[:int(round(len(ix) * frac))]] = True
    return hold

def ext_common_cols(df, dataset):
    df["dataset"] = dataset; df["IsLateral"] = np.float32(0)
    for d in DISEASE_LABELS: df[f"nb_{d}"] = df[f"st_{d}"]          # NegBio nei -> disagreement nei
    for d in SEVERITY_GRADED: df[f"severity_{d}"] = 0                # severity mask
    df["subject_id"] = -1; df["study_id"] = -1; df["dicom_id"] = df["file"].str[:-4]
    return df

def vindr_finalize(store, log=log_default):
    miss = vindr_status(store, log=log)
    assert not miss, f"VinDr shard baki: {miss}"
    _, csv = vindr_index(store, None, None, log)
    meta = pd.concat([store.get_df(p) for p in store.list(gp("vindr", VMETA) + "/") if p.endswith(".parquet")], ignore_index=True)
    bad = meta[~meta.ok]; meta = meta[meta.ok]
    if len(bad): log(f"  WARN: {len(bad)} image decode/download fail (bad set) -- {bad.err.value_counts().head(3).to_dict()}")
    lab = vindr_labels(csv, log).merge(meta[["image_id", "file", "W", "H", "sex", "age", "photometric", "tsuid"]], on="image_id", how="inner")
    lab["Gender"] = lab.sex.map({"F": 1.0, "M": 0.0}); lab["Age"] = lab.age.astype(float).clip(0, 90)
    tr = lab.split == "train"
    strat = (lab.loc[tr, [f"st_{d}" for d in VINDR_MAP]].to_numpy() == 1).any(1)
    hold = holdout_split(lab.loc[tr, "image_id"], strat)
    lab["role"] = "ext_test"; lab.loc[tr, "role"] = np.where(hold, "ext_hold", "ext_train")
    lab = ext_common_cols(lab, "vindr")
    box = vindr_boxes(csv, meta)
    store.put_df(lab, gp("vindr", "labels.parquet")); store.put_df(box, gp("vindr", "boxes.parquet"))
    log(f"VinDr labels: {len(lab):,} image | role {lab.role.value_counts().to_dict()} | box {len(box):,}")
    return lab, box

# ======================= NODE21 =======================
def node21_download(log=log_default, min_free_gb=45):
    import shutil
    os.makedirs(f"{TMP}/node21", exist_ok=True); z = f"{TMP}/node21/dataset_node21.zip"
    free = shutil.disk_usage(TMP).free / 1e9
    if not os.path.exists(f"{z}.ok"):
        assert free > min_free_gb or os.path.exists(z), f"{TMP}-e jayga {free:.0f} GB (37.2 GB zip lagbe)"
        t0 = time.time(); log(f"NODE21 zip (37.2 GB) Zenodo theke download... (free {free:.0f} GB)")
        p = subprocess.Popen(["wget", "-q", "-c", "--tries=20", "--timeout=120", "-O", z, NODE21_URL])
        last, tl = (os.path.getsize(z) if os.path.exists(z) else 0), time.time()
        while p.poll() is None:
            time.sleep(120)
            sz = os.path.getsize(z) if os.path.exists(z) else 0; now = time.time()
            sp = (sz - last) / (now - tl) / 1e6; last, tl = sz, now
            log(f"  NODE21 {sz/1e9:.1f}/37.2 GB | {sp:.1f} MB/s | ETA {(37.2e9-sz)/max(sp*1e6,1)/60:.0f} min")
        assert p.returncode == 0, f"wget fail ({p.returncode}) -- cell abar chalao, -c diye jekhane thamche sekhan theke resume hobe"
        log(f"  download {(time.time()-t0)/60:.1f} min | md5 check...")
        h = hashlib.md5()
        with open(z, "rb") as f:
            for blk in iter(lambda: f.read(1 << 24), b""): h.update(blk)
        assert h.hexdigest() == NODE21_MD5, f"md5 mismatch {h.hexdigest()} (abar cell chalao: wget -c resume korbe)"
        open(f"{z}.ok", "w").close(); log(f"  md5 OK | {(time.time()-t0)/60:.1f} min")
    return z

def node21_layout(z, log=log_default):
    """zip-er vitore metadata.csv gulo + tader pashe images/ -> version select"""
    import zipfile
    with zipfile.ZipFile(z) as zf: names = zf.namelist()
    metas = [n for n in names if n.lower().endswith("metadata.csv")]
    info = []
    for m in metas:
        root = m[: -len("metadata.csv")]
        imgs = [n for n in names if n.startswith(root) and n.lower().endswith((".mha", ".mhd", ".png", ".jpg", ".dcm")) and "ct_patch" not in n.lower()]
        info.append(dict(meta=m, root=root, n_img=len(imgs)))
    info = pd.DataFrame(info); log("NODE21 zip-e metadata.csv:\n" + info.to_string(index=False))
    want = info[info.n_img > 1000]
    pick = want[want.meta.str.lower().str.contains("orig")] if NODE21_VERSION == "original" else want[~want.meta.str.lower().str.contains("orig")]
    assert len(pick) >= 1, f"NODE21 '{NODE21_VERSION}' version khuje pai ni -- upore table dekho, NODE21_VERSION/env ba path thik koro"
    m = pick.iloc[0].meta; root = pick.iloc[0].root
    imgs = sorted(n for n in names if n.startswith(root) and n.lower().endswith((".mha", ".mhd", ".png", ".jpg", ".dcm")))
    log(f"  using {m} | {len(imgs)} image")
    return m, imgs

def _node21_one(args):
    import zipfile, SimpleITK as sitk, tempfile
    z, member = args
    try:
        if getattr(_TL, "zf", None) is None: _TL.zf = zipfile.ZipFile(z)
        _ZF = _TL.zf
        ext = os.path.splitext(member)[1]
        with tempfile.NamedTemporaryFile(suffix=ext, dir=TMP) as tf:
            tf.write(_ZF.read(member)); tf.flush()
            a = sitk.GetArrayFromImage(sitk.ReadImage(tf.name))
        a = np.squeeze(a)
        if a.ndim == 3: a = a[0] if a.shape[0] < 5 else a[..., 0]
        u8 = to_u8_mimic(a, False)
        return os.path.basename(member), u8_to_jpg512(u8), dict(H=int(u8.shape[0]), W=int(u8.shape[1]), ok=True, err="")
    except Exception as e:
        return os.path.basename(member), None, dict(ok=False, err=repr(e)[:300])

def node21_build(store, procs=4, log=log_default, keep_zip=False):
    if store.exists(gp("node21", "labels.parquet")): log("NODE21 agei ready (ext512/node21/)"); return
    z = node21_download(log); mpath, imgs = node21_layout(z, log)
    import zipfile
    with zipfile.ZipFile(z) as zf: md = pd.read_csv(io.BytesIO(zf.read(mpath)))
    loc = f"{WORK}/node21_metadata_{NODE21_VERSION}.csv"; md.to_csv(loc, index=False)
    store.upload(loc, gp("node21", "raw", os.path.basename(loc)))
    t0 = time.time()
    from concurrent.futures import ThreadPoolExecutor, as_completed
    res, last = [], time.time()
    with ThreadPoolExecutor(procs) as ex:
        for k, f in enumerate(as_completed([ex.submit(_node21_one, (z, m)) for m in imgs]), 1):
            res.append(f.result())
            if time.time() - last > 60 or k == len(imgs):
                log(f"  NODE21 convert {k}/{len(imgs)} | fail {sum(not r[2]['ok'] for r in res)}"); last = time.time()
    tl = f"{TMP}/nd_0000.tar"; metas = []
    with tarfile.open(tl, "w") as tf:
        for name, jpg, m in res:
            f = "nd_" + os.path.splitext(name)[0] + ".jpg"; metas.append(dict(m, img_name=name, file=f))
            if jpg is None: continue
            ti = tarfile.TarInfo(f); ti.size = len(jpg); ti.mtime = int(time.time()); tf.addfile(ti, io.BytesIO(jpg))
    meta = pd.DataFrame(metas); fail = int((~meta.ok).sum())
    log(f"NODE21 image: {len(meta)-fail}/{len(meta)} | {(time.time()-t0)/60:.1f} min" + (f" | FAIL {fail}: {meta[~meta.ok].err.iloc[0]}" if fail else ""))
    store.upload(tl, gp("node21", "shards", "0000.tar")); os.remove(tl)
    lab, box = node21_labels(md, meta[meta.ok], log)
    store.put_df(box, gp("node21", "boxes.parquet")); store.put_df(lab, gp("node21", "labels.parquet"))
    if not keep_zip:
        for f in (z, z + ".ok"):
            if os.path.exists(f): os.remove(f)
    return lab, box

def node21_labels(md, meta, log=log_default):
    """Lung Lesion 1/0 (+box). baki 13 class, severity, age, gender -> mask."""
    c = {_n(k): k for k in md.columns}
    md = md.rename(columns={c["imgname"]: "img_name", c["x"]: "x", c["y"]: "y", c["width"]: "width", c["height"]: "height", c["label"]: "label"})
    g = md.groupby("img_name").label.max().rename("lesion").reset_index()
    lab = meta.merge(g, on="img_name", how="inner")
    if len(lab) < len(meta): log(f"  WARN: {len(meta)-len(lab)} image metadata-e nei (bad dewa holo)")
    for d in DISEASE_LABELS: lab[f"st_{d}"] = np.int8(MASK)
    lab["st_Lung Lesion"] = lab.lesion.astype(np.int8)
    lab["Age"] = np.nan; lab["Gender"] = np.nan
    lab["src_hint"] = lab.img_name.str.extract(r"^([A-Za-z_]+)", expand=False).fillna("")
    hold = holdout_split(lab.img_name, lab.lesion.to_numpy())
    lab["role"] = np.where(hold, "ext_hold", "ext_train"); lab["split"] = "train"; lab["image_id"] = lab.img_name
    lab = ext_common_cols(lab, "node21")
    b = md[md.label == 1].merge(meta[["img_name", "file", "W", "H"]], on="img_name", how="inner")
    sx, sy = RES / b.W, RES / b.H
    b = b.assign(x0=(b.x * sx).clip(0, RES), y0=(b.y * sy).clip(0, RES), x1=((b.x + b.width) * sx).clip(0, RES), y1=((b.y + b.height) * sy).clip(0, RES))
    b = b.assign(dataset="node21", image_id=b.img_name, split="train", rad="C", class_name="nodule", cls="Lung Lesion")
    box = b[["file", "dataset", "image_id", "split", "rad", "class_name", "cls", "x0", "y0", "x1", "y1"]].reset_index(drop=True)
    log(f"NODE21 labels: {len(lab):,} image | nodule {int(lab.lesion.sum())} | box {len(box)} | role {lab.role.value_counts().to_dict()}")
    if lab.src_hint.nunique() > 1:
        log("  source hint (img_name prefix) x nodule rate:\n" + lab.groupby("src_hint").lesion.agg(["size", "mean"]).round(3).to_string())
    return lab, box

# ======================= combined manifest + checks =======================
def finalize_all(store, log=log_default):
    parts, boxes = [], []
    for ds in ("vindr", "node21"):
        l = store.get_df(gp(ds, "labels.parquet")); b = store.get_df(gp(ds, "boxes.parquet"))
        if l is None: log(f"  {ds}: labels nei (ekhono build hoy ni)"); continue
        sh = [p for p in store.list(gp(ds, VSHARDS if ds == "vindr" else "shards") + "/") if p.endswith(".tar")]
        l["shard_set"] = ds; parts.append(l); boxes.append(b); log(f"  {ds}: {len(l):,} image, {len(sh)} shard")
    lab = pd.concat(parts, ignore_index=True); box = pd.concat(boxes, ignore_index=True)
    store.put_df(lab, gp("labels_all.parquet")); store.put_df(box, gp("boxes_all.parquet"))
    store.write_json(gp("meta.json"), dict(created=time.strftime("%Y-%m-%d %H:%M"), n_image=int(len(lab)), n_box=int(len(box)),
        roles=lab.groupby(["dataset", "role"]).size().astype(int).rename("n").reset_index().to_dict("records"),
        preprocessing="raw pixel -> MONOCHROME1 invert -> min-max -> cv2.equalizeHist -> 512 square bicubic -> JPEG q90 (MIMIC-CXR-JPG + cache512 er moto)",
        vindr_rule="train: >=2/3 radiologist pos=1, 1/3 = -1 (mask), 0 = 0 ; test: consensus. ECM mask (alt st_ECM_aorta), Support Devices mask",
        node21_rule="Lung Lesion only (1/0 + box); baki mask", node21_version=NODE21_VERSION,
        forbidden_in_ablation="role == ext_test (VinDr test 3000) -- shudhu final report"))
    return lab, box

def prevalence_table(lab):
    rows = []
    for (ds, role), g in lab.groupby(["dataset", "role"]):
        r = dict(dataset=ds, role=role, n=len(g))
        for d in DISEASE_LABELS:
            s = g[f"st_{d}"]; r[d[:12]] = "mask" if (s == MASK).all() else f"{int((s == 1).sum())}"
        rows.append(r)
    return pd.DataFrame(rows)

def ensure_ext512(store, dest="/tmp/cache_512", log=log_default):
    """ablation/full training: ext shard -> MIMIC cache-er same folder (file name vd_/nd_ prefix, collision nei)"""
    os.makedirs(dest, exist_ok=True)
    for ds in ("vindr", "node21"):
        for p in store.list(gp(ds, VSHARDS if ds == "vindr" else "shards") + "/"):
            if not p.endswith(".tar"): continue
            mark = os.path.join(dest, f".ext_{ds}_{os.path.basename(p)[:-4]}")
            if os.path.exists(mark): continue
            loc = os.path.join(dest, "_ext.tar"); store.download(p, loc)
            with tarfile.open(loc) as tf:
                try: tf.extractall(dest, filter="data")
                except TypeError: tf.extractall(dest)
            os.remove(loc); open(mark, "w").close()
    log(f"ext512 -> {dest} ready")

def preview_grid(store, out_png=f"{WORK}/preview.png", n=6, log=log_default):
    """MIMIC cache512 vs VinDr vs NODE21 pashapashi (domain/inversion check) + positive box."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.patches as pa
    from PIL import Image
    rng = np.random.default_rng(0); rows = []
    def from_tar(path, k, prefer=None):
        loc = f"{TMP}/_pv.tar"; os.makedirs(TMP, exist_ok=True)
        if not store.download(path, loc): return []
        with tarfile.open(loc) as tf:
            mem = [m for m in tf.getmembers() if m.isfile()]
            if prefer is not None:
                pm = [m for m in mem if m.name in prefer]; mem = pm[:k // 2] + list(rng.choice(mem, k - len(pm[:k // 2]), replace=False))
            else: mem = list(rng.choice(mem, min(k, len(mem)), replace=False))
            out = [(m.name, np.array(Image.open(io.BytesIO(tf.extractfile(m).read())))) for m in mem]
        os.remove(loc); return out
    boxes = {}
    for ds in ("vindr", "node21"):
        b = store.get_df(gp(ds, "boxes.parquet"))
        if b is not None: boxes.update({f: g for f, g in b.groupby("file")})
    rows.append(("MIMIC", from_tar("cache512/shards/0000.tar", n)))
    rows.append(("VinDr", from_tar(gp("vindr", VSHARDS, "0000.tar"), n, prefer=set(boxes))))
    rows.append(("NODE21", from_tar(gp("node21", "shards", "0000.tar"), n, prefer=set(boxes))))
    rows = [r for r in rows if r[1]]
    fig, ax = plt.subplots(len(rows), n, figsize=(2.6 * n, 2.8 * len(rows)))
    ax = np.atleast_2d(ax)
    for i, (nm, ims) in enumerate(rows):
        for j in range(n):
            a = ax[i, j]; a.axis("off")
            if j >= len(ims): continue
            f, im = ims[j]; a.imshow(im, cmap="gray", vmin=0, vmax=255); a.set_title(f"{nm}\n{f[:18]}", fontsize=7)
            if f in boxes:
                for r in boxes[f].itertuples():
                    a.add_patch(pa.Rectangle((r.x0, r.y0), r.x1 - r.x0, r.y1 - r.y0, fill=False, ec="r", lw=1))
                    a.text(r.x0, r.y0, r.cls[:10], color="r", fontsize=6)
    plt.tight_layout(); plt.savefig(out_png, dpi=90); plt.close(); log(f"preview -> {out_png}")
    return out_png
