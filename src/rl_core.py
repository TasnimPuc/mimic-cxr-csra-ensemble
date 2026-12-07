"""MIMIC-CXR relabel: CheXbert (impression / findings+impression) + local LLM (Qwen3-8B 4-bit, report kokhono bahire jay na).
Gate: 687 radiologist-labeled test study-te labeler-wise kappa -> class-wise labeler choice -> pura MIMIC relabel. GCS: relabel_v1/"""
import os, re, io, json, time, math
import numpy as np, pandas as pd
from ext_core import Store, Conflict, try_claim, DISEASE_LABELS, log_default

RL     = os.environ.get("RL_PREFIX", "relabel_v1")
WORK   = os.environ.get("RL_WORK", "/kaggle/working/rl")
SRC_BUCKET, GCS_PROJECT = "mimic-cxr-jpg-2.1.0.physionet.org", os.environ.get("CXR_GCS_PROJECT", "mimic-cxr-training")
RAD_FILE = "mimic-cxr-2.1.0-test-set-labeled.csv"
CSV_CHX, CSV_NB = "mimic-cxr-2.0.0-chexpert.csv.gz", "mimic-cxr-2.0.0-negbio.csv.gz"
LLM_ID = os.environ.get("RL_LLM", "Qwen/Qwen3-8B")
TARGET5 = ["Enlarged Cardiomediastinum", "Fracture", "Lung Lesion", "Pleural Other", "Consolidation"]
DIS13 = [d for d in DISEASE_LABELS if d != "No Finding"]
NF_BLOCK = [d for d in DIS13 if d != "Support Devices"]
LLM_MIN_GAIN = 0.02       # LLM-ke nite hole best non-LLM theke kappa >= +0.02
CHUNK = 2000
def rp(*a): return "/".join([RL, *a])
os.makedirs(WORK, exist_ok=True)

# ======================= data =======================
def _src():
    from google.cloud import storage
    return storage.Client(project=GCS_PROJECT).bucket(SRC_BUCKET, user_project=GCS_PROJECT)

def get_csv(store, name):
    loc = f"{WORK}/{name}"
    if os.path.exists(loc) or store.download(f"derived/{name}", loc): return loc
    _src().blob(name).download_to_filename(loc); store.upload(loc, f"derived/{name}"); return loc

def _study_codes(df):
    """CheXpert/NegBio csv -> study-level amader code (1 pos, 0 neg, -1 unc, 2 blank)"""
    df = df.drop_duplicates("study_id").set_index("study_id")
    return pd.DataFrame({d: np.where(df[d].isna(), 2, df[d]).astype(np.int8) for d in DISEASE_LABELS}, index=df.index)

def load_reports(store):
    loc = f"{WORK}/mimic_cxr_reports.parquet"
    assert os.path.exists(loc) or store.download("derived/mimic_cxr_reports.parquet", loc), "derived/mimic_cxr_reports.parquet nei"
    rep = pd.read_parquet(loc).drop_duplicates("study_id")
    chx = pd.read_csv(get_csv(store, CSV_CHX))
    sub = chx[["subject_id", "study_id"]].drop_duplicates("study_id")
    rep = rep.drop(columns=[c for c in ("subject_id",) if c in rep.columns]).merge(sub, on="study_id", how="left")
    rep["report_text"] = rep["report_text"].fillna("").astype(str)
    return rep[["subject_id", "study_id", "report_text"]].reset_index(drop=True), _study_codes(chx), _study_codes(pd.read_csv(get_csv(store, CSV_NB)))

def load_rad(store):
    loc = f"{WORK}/{RAD_FILE}"
    if not (os.path.exists(loc) or store.download(f"derived/{RAD_FILE}", loc)):
        _src().blob(RAD_FILE).download_to_filename(loc); store.upload(loc, f"derived/{RAD_FILE}")
    rad = pd.read_csv(loc).rename(columns={"Airspace Opacity": "Lung Opacity"})
    rad["study_id"] = pd.to_numeric(rad["study_id"].astype(str).str.lstrip("s"), errors="coerce").astype("int64")
    return rad.drop_duplicates("study_id").set_index("study_id")

# ======================= report section =======================
_HDR = re.compile(r"(?m)^[ \t]*([A-Z][A-Z /&()\-]{2,40}):")
def _clean(s): return re.sub(r"\s+", " ", s or "").strip()
def sections(text):
    ms = list(_HDR.finditer(text)); out = {}
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(text)
        k = m.group(1).strip().upper(); out[k] = out.get(k, "") + " " + text[m.end():end]
    return out
def impression(text):
    """CheXpert MIMIC rule: impression -> na thakle findings -> na thakle shesh paragraph"""
    s = sections(text)
    for k, v in s.items():
        if ("IMPRESSION" in k or "CONCLUSION" in k) and _clean(v): return _clean(v)
    for k, v in s.items():
        if "FINDING" in k and _clean(v): return _clean(v)
    paras = [p for p in re.split(r"\n\s*\n", text) if _clean(p)]
    return _clean(paras[-1]) if paras else ""
def findings_impression(text):
    s = sections(text)
    f = " ".join(_clean(v) for k, v in s.items() if "FINDING" in k and "IMPRESSION" not in k)
    i = " ".join(_clean(v) for k, v in s.items() if "IMPRESSION" in k or "CONCLUSION" in k)
    out = _clean(f + " " + i)
    return out if out else impression(text)

# ======================= CheXbert =======================
CHEXBERT_ORDER = ["Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion", "Edema", "Consolidation",
                  "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture",
                  "Support Devices", "No Finding"]
def load_chexbert(device):
    import torch, torch.nn as nn
    from transformers import BertConfig, BertModel, BertTokenizerFast
    from huggingface_hub import hf_hub_download
    class BertLabeler(nn.Module):
        def __init__(self):
            super().__init__()
            self.bert = BertModel(BertConfig.from_pretrained("bert-base-uncased"), add_pooling_layer=True)
            self.dropout = nn.Dropout(0.1)
            self.linear_heads = nn.ModuleList([nn.Linear(768, 4) for _ in range(13)] + [nn.Linear(768, 2)])
        def forward(self, ids, mask):
            h = self.bert(ids, attention_mask=mask)[0][:, 0]
            return [hd(h) for hd in self.linear_heads]
    path = hf_hub_download("StanfordAIMI/RRG_scorers", "chexbert.pth")
    try: ck = torch.load(path, map_location="cpu", weights_only=True)
    except Exception: ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck.get("model_state_dict", ck)
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    m = BertLabeler(); res = m.load_state_dict(sd, strict=False)
    miss = [k for k in res.missing_keys if "position_ids" not in k and "pooler" not in k]
    assert not miss, f"CheXbert checkpoint key mismatch: {miss[:5]} | sample keys {list(sd)[:5]}"
    tok = BertTokenizerFast.from_pretrained("bert-base-uncased")
    return tok, m.to(device).eval().half()

def chexbert_label(texts, tok, model, device, bs=96, log=log_default):
    """-> (N,14) amader DISEASE_LABELS order, code 1/0/-1/2"""
    import torch
    texts = [_clean(t) for t in texts]; N = len(texts)
    order = np.argsort([len(t) for t in texts]); out = np.full((N, 14), 2, np.int8); t0 = time.time()
    ci = [CHEXBERT_ORDER.index(d) for d in DISEASE_LABELS]
    with torch.inference_mode():
        for b in range(0, N, bs):
            idx = order[b:b + bs]; batch = [texts[i] if texts[i] else "." for i in idx]
            enc = tok(batch, truncation=True, max_length=512, padding=True, return_tensors="pt").to(device)
            heads = model(enc["input_ids"], enc["attention_mask"])
            pred = np.stack([h.argmax(1).cpu().numpy() for h in heads], 1)        # chexbert order
            code = np.where(pred == 1, 1, np.where(pred == 2, 0, np.where(pred == 3, -1, 2)))
            code[:, 13] = np.where(pred[:, 13] == 1, 1, 2)
            out[idx] = code[:, ci]
            empty = np.array([not texts[i] for i in idx]); out[idx[empty]] = 2
            if b // bs % 200 == 0 and b: log(f"  chexbert {b:,}/{N:,} | {(b)/(time.time()-t0):.0f} rep/s")
    return out

# ======================= LLM =======================
KEYS = {"Enlarged Cardiomediastinum": "enlarged_cardiomediastinum", "Cardiomegaly": "cardiomegaly", "Lung Opacity": "lung_opacity",
        "Lung Lesion": "lung_lesion", "Edema": "edema", "Consolidation": "consolidation", "Pneumonia": "pneumonia",
        "Atelectasis": "atelectasis", "Pneumothorax": "pneumothorax", "Pleural Effusion": "pleural_effusion",
        "Pleural Other": "pleural_other", "Fracture": "fracture", "Support Devices": "support_devices"}
DEFS = {"Enlarged Cardiomediastinum": "enlarged/widened mediastinum or enlarged cardiomediastinal silhouette (not heart size alone)",
        "Cardiomegaly": "enlarged heart / cardiac silhouette",
        "Lung Opacity": "any lung parenchymal opacity, density, infiltrate, airspace or interstitial opacity, haziness",
        "Lung Lesion": "lung nodule, mass, tumor, neoplasm, metastasis, cavitary lesion",
        "Edema": "pulmonary edema, vascular congestion with interstitial/alveolar edema, heart failure pattern",
        "Consolidation": "consolidation / airspace consolidation",
        "Pneumonia": "pneumonia or infection in the lung",
        "Atelectasis": "atelectasis or lung collapse (incl. subsegmental/plate-like)",
        "Pneumothorax": "pneumothorax",
        "Pleural Effusion": "pleural effusion (incl. blunting of costophrenic angle from fluid)",
        "Pleural Other": "pleural abnormality other than effusion: pleural thickening, plaque, pleural calcification, fibrothorax",
        "Fracture": "any bone fracture (rib, clavicle, spine, shoulder etc.), acute, old or healed",
        "Support Devices": "tubes, lines, catheters, pacemaker/ICD, stents, clips, surgical hardware or other devices"}
SYSTEM = ("You are a board-certified radiologist labeling chest X-ray reports. For each listed finding answer exactly one of: "
          "\"pos\" = stated present (including chronic, healed, stable, unchanged, small, or 'consistent with'), "
          "\"unc\" = uncertain/hedged (possible, may represent, cannot be excluded, questionable, versus), "
          "\"neg\" = explicitly stated absent or resolved, "
          "\"none\" = not mentioned. Use only the report text. Reply with one JSON object and nothing else.")
def llm_prompt(text, classes):
    lines = "\n".join(f"- {KEYS[c]}: {DEFS[c]}" for c in classes)
    keys = ", ".join(f'"{KEYS[c]}": "..."' for c in classes)
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Findings to label:\n{lines}\n\nReport:\n\"\"\"{text}\"\"\"\n\nJSON format: {{{keys}}}"}]
_VAL = {"pos": 1, "neg": 0, "unc": -1, "none": 2}
def llm_parse(s, classes):
    out, bad = [], 0
    for c in classes:
        m = re.search(r'"%s"\s*:\s*"?(pos|neg|unc|none)' % KEYS[c], s)
        if m: out.append(_VAL[m.group(1)])
        else: out.append(2); bad += 1
    return out, bad

def load_llm(device_index=0, model_id=LLM_ID):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(model_id); tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    m = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=q, device_map={"": device_index},
                                             torch_dtype=torch.float16, attn_implementation="sdpa").eval()
    return tok, m

def llm_label(texts, classes, tok, model, bs=16, log=log_default, max_chars=3000):
    """-> (N, len(classes)) code, parse-fail count. greedy, thinking off."""
    import torch
    texts = [_clean(t)[:max_chars] for t in texts]; N = len(texts)
    prompts = []
    for t in texts:
        msg = llm_prompt(t, classes)
        try: p = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError: p = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        prompts.append(p)
    order = np.argsort([len(p) for p in prompts]); out = np.full((N, len(classes)), 2, np.int8); bad = 0; t0 = time.time()
    max_new = 12 * len(classes) + 16
    with torch.inference_mode():
        for b in range(0, N, bs):
            idx = order[b:b + bs]
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None, top_k=None,
                                 pad_token_id=tok.pad_token_id)
            dec = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for i, s in zip(idx, dec):
                s = re.sub(r"(?s)<think>.*?</think>", "", s); v, k = llm_parse(s, classes); out[i] = v; bad += k
            if (b // bs) % 20 == 0:
                r = (b + len(idx)) / (time.time() - t0)
                log(f"  llm {b+len(idx):,}/{N:,} | {r:.2f} rep/s | ETA {(N-b-len(idx))/max(r,1e-6)/60:.0f} min | parse-fail {bad}")
    return out, bad

def nofinding_rule(codes):
    """codes: dict class->array. 12 disease-er kono pos/unc thakle NF blank(2), na hole 1"""
    any_ab = np.zeros(len(next(iter(codes.values()))), bool)
    for d in NF_BLOCK: any_ab |= np.isin(codes[d], (1, -1))
    return np.where(any_ab, 2, 1).astype(np.int8)

# ======================= gate (687 radiologist study) =======================
def _kappa(y, p):
    from sklearn.metrics import cohen_kappa_score
    if len(np.unique(y)) < 2 and len(np.unique(p)) < 2: return np.nan
    return cohen_kappa_score(y, p)
def _f1(y, p):
    tp = ((y == 1) & (p == 1)).sum(); fp = ((y == 0) & (p == 1)).sum(); fn = ((y == 1) & (p == 0)).sum()
    return 2 * tp / max(2 * tp + fp + fn, 1)

def gate_table(rad, cand, B=1000, seed=0):
    """cand: name -> DataFrame(index study, columns DISEASE_LABELS, code). binary pos vs rest, radiologist -1 bad."""
    rng = np.random.default_rng(seed); rows = []
    for d in DISEASE_LABELS:
        if d not in rad.columns: continue
        r = rad[d].to_numpy(float); ok = r != -1                       # blank = negative (radiologist file convention)
        y = (np.nan_to_num(r) == 1).astype(int)[ok]; n = len(y)
        preds = {k: (v.loc[rad.index, d].to_numpy() == 1).astype(int)[ok] for k, v in cand.items()}
        boots = rng.integers(0, n, (B, n))
        row = dict(disease=d, target="*" if d in TARGET5 else "", n=int(n), pos_rad=int(y.sum()))
        for k, p in preds.items():
            row[f"k_{k}"] = _kappa(y, p); row[f"f1_{k}"] = _f1(y, p); row[f"npos_{k}"] = int(p.sum())
            row[f"unc_{k}"] = int((cand[k].loc[rad.index, d].to_numpy() == -1)[ok].sum())
        base = preds["chexpert"]
        for k, p in preds.items():
            if k == "chexpert": continue
            diff = [ _kappa(y[i], p[i]) - _kappa(y[i], base[i]) for i in boots]
            diff = np.array(diff, float); diff = diff[~np.isnan(diff)]
            row[f"dk_{k}"] = row[f"k_{k}"] - row["k_chexpert"]
            row[f"dk_{k}_CI"] = f"[{np.percentile(diff, 2.5):+.3f},{np.percentile(diff, 97.5):+.3f}]" if len(diff) else ""
        rows.append(row)
    return pd.DataFrame(rows)

def choose(gt, names, llm_name="llm_full"):
    """class-wise best kappa; LLM-ke >= LLM_MIN_GAIN lagbe; No Finding = rule (mixed labeler hole)"""
    ch = {}
    for r in gt.itertuples():
        d = r.disease; ks = {k: getattr(r, f"k_{k}") for k in names}
        ks = {k: (-9 if (v is None or (isinstance(v, float) and math.isnan(v))) else v) for k, v in ks.items()}
        non = {k: v for k, v in ks.items() if k != llm_name}; best = max(non, key=non.get)
        if llm_name in ks and ks[llm_name] >= non[best] + LLM_MIN_GAIN: best = llm_name
        ch[d] = best
    return ch

# ======================= LLM full-relabel worker (GCS chunk claim) =======================
PREFILTER = {
    "Enlarged Cardiomediastinum": r"mediastin|aort|hilar|hila\b|hilum", "Fracture": r"fractur|\bfx\b|rib|clavic",
    "Lung Lesion": r"nodul|mass|lesion|tumor|tumour|neoplas|carcinom|malignan|metasta|cavit|granulom|cancer",
    "Pleural Other": r"pleura|plaque|thicken|fibrothorax|calcif", "Consolidation": r"consolidat|airspace|air-space|air space|opacit|infiltrat|pneumon",
    "Lung Opacity": r"opacit|infiltrat|densit|haz|airspace|air space|consolidat|marking|reticul|scar|fibros",
    "Pneumonia": r"pneumon|infect|aspiration|consolidat", "Atelectasis": r"atelecta|collapse", "Edema": r"edema|oedema|congest|vascular|interstitial",
    "Cardiomegaly": r"cardiomegal|heart size|cardiac silhouette|enlarged heart|cardiac enlargement|heart is",
    "Pneumothorax": r"pneumothora|\bptx\b", "Pleural Effusion": r"effusion|fluid|blunt",
    "Support Devices": r"tube|line|catheter|pacer|pacemaker|clip|stent|valve|wire|device|drain|port|hardware|picc|icd|sternotomy"}

def llm_todo(store, rep, classes, log=log_default):
    """prefilter (class keyword) hit report -> chunk list (GCS-e fix, sob worker same list)"""
    assert classes, "LLM class list khali -- LLM lagbe na"
    loc = f"{WORK}/llm_todo.parquet"
    if store.download(rp("llm", "todo.parquet"), loc):
        cfg = store.read_json(rp("llm", "classes.json")) or {}
        assert sorted(cfg.get("classes", [])) == sorted(classes), f"GCS-e ager LLM todo onno class-er jonno {cfg.get('classes')} -- {rp('llm')}/ muche abar chalao"
        return pd.read_parquet(loc)
    txt = rep.report_text.map(findings_impression)
    pat = re.compile("|".join(f"(?:{PREFILTER[c]})" for c in classes), re.I)
    hit = txt.map(lambda s: bool(pat.search(s)))
    t = pd.DataFrame(dict(study_id=rep.study_id[hit].to_numpy(), L=txt[hit].str.len().to_numpy())).sort_values("L").reset_index(drop=True)
    t["chunk"] = np.arange(len(t)) // CHUNK
    t.to_parquet(loc, index=False); store.upload(loc, rp("llm", "todo.parquet"))
    store.write_json(rp("llm", "classes.json"), dict(classes=classes, model=LLM_ID))
    log(f"LLM todo: {len(t):,}/{len(rep):,} report prefilter hit | {t.chunk.max()+1} chunk")
    return t

def llm_status(store, log=log_default):
    t = store.get_df(rp("llm", "todo.parquet"))
    if t is None: log("LLM todo nei"); return None
    n = int(t.chunk.max()) + 1; have = [p for p in store.list(rp("llm", "chunks") + "/") if p.endswith(".parquet")]
    log(f"LLM chunk: {len(have)}/{n}"); return n - len(have)

def llm_worker(store, me, device_index=0, parity=0, bs=16, log=log_default):
    rep, _, _ = load_reports(store); t = store.get_df(rp("llm", "todo.parquet")); cfg = store.read_json(rp("llm", "classes.json"))
    assert t is not None and cfg, "age gate + todo cell chalao"
    classes = cfg["classes"]; txt = rep.set_index("study_id").report_text
    tok, model = load_llm(device_index, cfg["model"]); n = int(t.chunk.max()) + 1
    order = list(range(n)) if parity % 2 == 0 else list(range(n))[::-1]
    for _ in range(3):
        for i in order:
            done = rp("llm", "chunks", f"{i:04d}.parquet")
            if not try_claim(store, rp("llm", "locks", f"{i:04d}.json"), done, me): continue
            sid = t[t.chunk == i].study_id.to_numpy(); t0 = time.time()
            codes, bad = llm_label([findings_impression(txt.get(s, "")) for s in sid], classes, tok, model, bs, log)
            df = pd.DataFrame(codes, columns=[f"llm_{c}" for c in classes]); df.insert(0, "study_id", sid)
            store.put_df(df, done); log(f"[{me}] chunk {i:04d}: {len(sid)} report | {(time.time()-t0)/60:.1f} min | parse-fail {bad}")
        if llm_status(store, log) == 0: break
        time.sleep(240)

# ======================= assemble =======================
def assemble(store, log=log_default):
    """shob labeler column + chosen st_ + nb_ (2nd-best labeler, disagreement down-weight-er jonno) -> labels_study.parquet"""
    ch = store.read_json(rp("choice.json")); assert ch, "gate age chalao"
    choice, rank = ch["choice"], ch["rank"]
    rep, chx, nb = load_reports(store); sids = rep.study_id.to_numpy()
    cols = {"chexpert": chx, "negbio": nb}
    for k in ("chexbert_imp", "chexbert_full"):
        d = store.get_df(rp(f"{k}.parquet")); assert d is not None, f"{k}.parquet nei (CheXbert full cell)"
        cols[k] = d.set_index("study_id")
    if "llm_full" in choice.values():
        parts = [store.get_df(p) for p in store.list(rp("llm", "chunks") + "/") if p.endswith(".parquet")]
        assert llm_status(store, log) == 0, "LLM chunk baki"
        l = pd.concat(parts).drop_duplicates("study_id").set_index("study_id"); l.columns = [c[4:] for c in l.columns]
        cols["llm_full"] = l
    out = pd.DataFrame(dict(subject_id=rep.subject_id.to_numpy(), study_id=sids))
    pref = {"chexpert": "chx", "negbio": "nbg", "chexbert_imp": "cbi", "chexbert_full": "cbf", "llm_full": "llm"}
    for k, df in cols.items():
        for d in DISEASE_LABELS:
            if d in df.columns: out[f"{pref[k]}_{d}"] = df[d].reindex(sids).fillna(2 if k != "llm_full" else -9).astype(np.int8).to_numpy()
    for d in DIS13:
        best = choice[d]
        assert f"{pref[best]}_{d}" in out.columns, f"{d}: chosen {best} kintu tar output nei (LLM todo class list ar choice mile na?)"
        v = out[f"{pref[best]}_{d}"].to_numpy().copy()
        if best == "llm_full":                                    # prefilter-e na pora report -> best non-LLM
            fb = [k for k in rank[d] if k != "llm_full"][0]; miss = v == -9; v[miss] = out.loc[miss, f"{pref[fb]}_{d}"].to_numpy()
        out[f"st_{d}"] = v.astype(np.int8)
        sec = [k for k in rank[d] if k != best and f"{pref[k]}_{d}" in out.columns][0]; s2 = out[f"{pref[sec]}_{d}"].to_numpy().copy()
        if sec == "llm_full": s2 = np.where(s2 == -9, out[f"st_{d}"], s2)
        out[f"nb_{d}"] = s2.astype(np.int8)
    nf_lab = choice.get("No Finding", "chexbert_imp")
    mixed = len({choice[d] for d in DIS13}) > 1 or nf_lab == "llm_full"
    out["st_No Finding"] = nofinding_rule({d: out[f"st_{d}"].to_numpy() for d in DIS13}) if mixed else out[f"{pref[nf_lab]}_No Finding"]
    out["nb_No Finding"] = nofinding_rule({d: out[f"nb_{d}"].to_numpy() for d in DIS13})
    store.put_df(out, rp("labels_study.parquet"))
    store.write_json(rp("meta.json"), dict(created=time.strftime("%Y-%m-%d %H:%M"), n_study=int(len(out)), choice=choice, rank=rank,
        llm=LLM_ID, no_finding="rule (12 disease-er kono pos/unc na thakle 1)" if mixed else nf_lab,
        columns="st_ = chosen labeler (training label) | nb_ = 2nd-best labeler (disagreement down-weight) | chx_/nbg_/cbi_/cbf_/llm_ = raw (1 pos,0 neg,-1 unc,2 blank,-9 LLM not run)"))
    log(f"labels_study.parquet: {len(out):,} study -> {rp('labels_study.parquet')}")
    return out

def change_table(out):
    rows = []
    for d in DISEASE_LABELS:
        o, n = out[f"chx_{d}"].to_numpy(), out[f"st_{d}"].to_numpy()
        rows.append(dict(disease=d, target="*" if d in TARGET5 else "", pos_old=int((o == 1).sum()), pos_new=int((n == 1).sum()),
                         unc_old=int((o == -1).sum()), unc_new=int((n == -1).sum()),
                         old_pos_to_not=int(((o == 1) & (n != 1)).sum()), new_pos_from_not=int(((o != 1) & (n == 1)).sum())))
    return pd.DataFrame(rows)
