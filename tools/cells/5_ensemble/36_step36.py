# ===== 9d) LEAKAGE check (REFLACX, study-mode split): unseen vs seen patient + train history -- member + ENSEMBLE =====
from sklearn.metrics import roc_auc_score
LCLS = ["Fracture", "Lung Lesion", "Consolidation", "Enlarged Cardiomediastinum", "Pneumothorax", "Edema", "Cardiomegaly", "Atelectasis", "Lung Opacity", "Support Devices"]
_sp = SPLIT.reset_index(); _trn = _sp[_sp.role == "train"]; _trs = set(_trn.subject_id.astype(np.int64))
print("== headline split: train-er shathe common patient ==", {r: len(_trs & set(_sp.loc[_sp.role == r, "subject_id"].astype(np.int64))) for r in ("val", "calib", "test")})
_hist = {c: set(_trn.loc[_trn[f"st_{c}"] == 1, "subject_id"].astype(np.int64)) for c in LCLS}
_rfx = pd.read_parquet(f"{FC.WORK}/gold_reflacx.parquet").set_index("dicom_id")
def _auc(y, s): return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan
def _dci(ya, sa, ga, yb, sb, gb, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    def idx(g):
        u, inv = np.unique(g, return_inverse=True); return [np.where(inv == i)[0] for i in range(len(u))]
    ia, ib = idx(ga), idx(gb); v = []
    for _ in range(B):
        a = np.concatenate([ia[j] for j in rng.integers(0, len(ia), len(ia))]); b = np.concatenate([ib[j] for j in rng.integers(0, len(ib), len(ib))])
        d = _auc(yb[b], sb[b]) - _auc(ya[a], sa[a])
        if np.isfinite(d): v.append(d)
    v = np.array(v); return np.percentile(v, 2.5), np.percentile(v, 97.5), (v <= 0).mean()
_k = np.isin(mr["dicom"], _rfx.index.to_numpy()); _G = _rfx.loc[mr["dicom"][_k]]
_subj = mr["subject"][_k].astype(np.int64); _seen = np.isin(_subj, list(_trs)); R1, R2 = [], []
for n, p in probs("reflacx").items():
    p = p[_k]
    for c in LCLS:
        g = _G[f"g4_{c}"].to_numpy(float); ok = ~np.isnan(g); y = np.nan_to_num(g).astype(int); s = p[:, FC.DISEASE_LABELS.index(c)]
        a, b = ok & ~_seen, ok & _seen; lo, hi, pb = _dci(y[a], s[a], _subj[a], y[b], s[b], _subj[b])
        R1.append(dict(model=n, cls=c, pos_unseen=int(y[a].sum()), pos_seen=int(y[b].sum()), AUC_unseen=_auc(y[a], s[a]), AUC_seen=_auc(y[b], s[b]),
                       dAUC=_auc(y[b], s[b]) - _auc(y[a], s[a]), CI=f"[{lo:+.3f}, {hi:+.3f}]", sig="*" if lo > 0 or hi < 0 else "", p_boot=pb))
        hp = b & np.isin(_subj, list(_hist[c])); hn = b & ~np.isin(_subj, list(_hist[c]))
        R2.append(dict(model=n, cls=c, n_hist_pos=int(hp.sum()), goldpos_hist_pos=y[hp].mean() if hp.any() else np.nan, goldpos_hist_neg=y[hn].mean() if hn.any() else np.nan,
                       score_goldNEG_hist_pos=s[hp & (y == 0)].mean() if (hp & (y == 0)).any() else np.nan,
                       score_goldNEG_hist_neg=s[hn & (y == 0)].mean() if (hn & (y == 0)).any() else np.nan))
GOLD["leak"] = L1 = pd.DataFrame(R1); GOLD["leak_hist"] = L2 = pd.DataFrame(R2)
print(f"\n===== REFLACX leakage (cert>=4) | unseen {int((~_seen).sum())} img / seen {int(_seen.sum())} img | dAUC = seen - unseen, patient bootstrap 95% CI, * = CI 0 cross kore na =====")
print(L1[L1.model == "ENSEMBLE"].round(3).to_string(index=False))
print("\n===== dAUC -- model x class =====")
print(L1.pivot_table(index="cls", columns="model", values="dAUC", sort=False).round(3).to_string())
print("\nmodel-wise mean dAUC:", L1.groupby("model", sort=False).dAUC.mean().round(3).to_dict())
print("\n===== AUC unseen-patient only (paper-e Fracture / Pneumothorax-er jonno) =====")
print(L1.pivot_table(index="cls", columns="model", values="AUC_unseen", sort=False).round(3).to_string())
print("\n===== seen patient: train-e oi class positive history (hist+) vs nei (hist-) | ENSEMBLE =====")
print(L2[L2.model == "ENSEMBLE"].round(3).to_string(index=False))
