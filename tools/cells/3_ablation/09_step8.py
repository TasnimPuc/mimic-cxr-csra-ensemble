# ==== ECM DIAGNOSTIC: AP vs PA vs LATERAL (training lage na; ablation_v4 prediction + label) ====
import numpy as np, pandas as pd, abl4_core as C
from sklearn.metrics import average_precision_score as _AP, roc_auc_score as _AUC
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
store = C.Store()
df, _ = C.build_tables(store, log=lambda *a: None)
sp = pd.read_parquet(C._get(store, f"{C.FT_SPLIT}/split.parquet"))[["dicom_id", "ViewPosition"]]
sp["dicom_id"] = sp.dicom_id.astype(str)
df = df.merge(sp, on="dicom_id", how="left")
df["view"] = np.select([df.ViewPosition.isin(["PA"]), df.ViewPosition.isin(["AP"]), df.ViewPosition.isin(["LATERAL", "LL"])], ["PA", "AP", "LAT"], "other")
E, CM = C.IDX["Enlarged Cardiomediastinum"], C.IDX["Cardiomegaly"]
ARMS = [a for a in ["base", "relabel", "relabel_s2", "rl_ext_box", "rl_ext_box_ecm"] if C.finished(store, a)]

def load_prob(arm, sname):
    loc = f"{C.WORK}/ecm_{arm}_{sname}.npz"
    if not (os.path.exists(loc) or store.download(C.jpath(arm, f"preds_{sname}_ep{C.EPOCHS}.npz"), loc)): return None
    z = np.load(loc); return pd.DataFrame(1 / (1 + np.exp(-z["logit"].astype(np.float32))), index=z["files"])

def ci(y, s, g, fn, B=500, seed=0):
    """patient-level bootstrap 95% CI"""
    if y.sum() < C.MIN_POS_EVAL or y.sum() == len(y): return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed); ug, inv = np.unique(g, return_inverse=True); idx = [np.where(inv == k)[0] for k in range(len(ug))]
    out = []
    for _ in range(B):
        ii = np.concatenate([idx[k] for k in rng.integers(0, len(ug), len(ug))])
        if 0 < y[ii].sum() < len(ii): out.append(fn(y[ii], s[ii]))
    return fn(y, s), np.percentile(out, 2.5), np.percentile(out, 97.5)
f3 = lambda t: "nan" if np.isnan(t[0]) else f"{t[0]:.3f} [{t[1]:.3f},{t[2]:.3f}]"

# ---------- 1. label: view onujayi ECM prevalence + Cardiomegaly overlap ----------
S = df[df.role == "sel"].reset_index(drop=True)
rows = []
for v, g in S.groupby("view"):
    r = dict(view=v, images=len(g))
    for p, nm in (("o", "old"), ("n", "new")):
        L = C.eval_labels(g, p); m = L[:, E] != -1; y = L[m, E] == 1
        r[f"ECM+ {nm}"] = int(y.sum()); r[f"prev {nm} %"] = round(100 * y.mean(), 2)
        r[f"ECM+ & CM+ {nm} %"] = round(100 * ((L[m, E] == 1) & (L[m, CM] == 1)).sum() / max(y.sum(), 1), 1)
        r[f"unc {nm}"] = int((~m).sum())
    rows.append(r)
print("===== 1. MIMIC calib+val: view onujayi ECM label (old = CheXpert, new = CheXbert) =====")
print(pd.DataFrame(rows).to_string(index=False))
y_all = C.eval_labels(S, "n")[:, E]; mm = y_all != -1
print(f"shudhu 'AP kina' diye ECM predict korle AUC (new label): {_AUC(y_all[mm] == 1, (S.view[mm] == 'AP').astype(int)):.3f}  (0.5 = view-er sathe label-er somporko nei)")

# ---------- 2. model: view-wise ECM AP / AUC (new + old label) ----------
rows = []
for arm in ARMS:
    P = load_prob(arm, "mimic")
    if P is None: continue
    for p, nm in (("n", "new"), ("o", "old")):
        for v in ["ALL", "PA", "AP", "LAT"]:
            g = S if v == "ALL" else S[S.view == v]
            if not len(g): continue
            L = C.eval_labels(g, p)[:, E]; m = L != -1; y = (L[m] == 1).astype(int)
            s = P.loc[g.file].to_numpy()[m, E]; grp = g.grp.to_numpy()[m]
            rows.append(dict(arm=arm, label=nm, view=v, n=int(m.sum()), pos=int(y.sum()), prev=round(y.mean(), 4),
                             AP=f3(ci(y, s, grp, _AP)), AUC=f3(ci(y, s, grp, _AUC)), lift=round(_AP(y, s) / max(y.mean(), 1e-9), 2) if y.sum() else np.nan,
                             mean_p_neg=round(float(s[y == 0].mean()), 4), mean_p_pos=round(float(s[y == 1].mean()), 4) if y.sum() else np.nan))
T2 = pd.DataFrame(rows)
print("\n===== 2. MIMIC calib+val: ECM AP / AUC view onujayi (95% patient CI) | lift = AP / prevalence | mean_p_neg = negative-e model-er gor prob =====")
print(T2.to_string(index=False))

# ---------- 3. Cardiomegaly theke alada korte pare? ----------
rows = []
for arm in ARMS:
    P = load_prob(arm, "mimic")
    if P is None: continue
    L = C.eval_labels(S, "n"); pe, pc = P.loc[S.file].to_numpy()[:, E], P.loc[S.file].to_numpy()[:, CM]
    for v in ["ALL", "PA", "AP"]:
        k = (S.view == v).to_numpy() if v != "ALL" else np.ones(len(S), bool)
        m = k & (L[:, E] != -1); y = L[m, E] == 1
        if y.sum() < C.MIN_POS_EVAL: continue
        cmn = m & (L[:, CM] != 1); ycn = L[cmn, E] == 1
        rows.append(dict(arm=arm, view=v, AP_ECM_score=round(_AP(y, pe[m]), 4), AP_using_CM_score=round(_AP(y, pc[m]), 4),
                         corr_pECM_pCM=round(float(np.corrcoef(pe[m], pc[m])[0, 1]), 3),
                         AP_ECM_when_CM_neg=round(_AP(ycn, pe[cmn]), 4) if ycn.sum() >= C.MIN_POS_EVAL else np.nan, pos_CM_neg=int(ycn.sum())))
print("\n===== 3. ECM vs Cardiomegaly (new label): AP_using_CM_score ~ AP_ECM_score hole model ECM-ke cardiomegaly theke alada korte pare na =====")
print(pd.DataFrame(rows).to_string(index=False))

# ---------- 4. REFLACX gold (wide mediastinum / abnormal contour), view onujayi ----------
R = df[df.role == "reflacx"].reset_index(drop=True); rows = []
for arm in ARMS:
    P = load_prob(arm, "reflacx")
    if P is None: continue
    for v in ["ALL", "PA", "AP"]:
        g = R if v == "ALL" else R[R.view == v]
        L = C.eval_labels(g, "g")[:, E]; m = L != -1; y = (L[m] == 1).astype(int)
        s = P.loc[g.file].to_numpy()[m, E]
        rows.append(dict(arm=arm, view=v, n=int(m.sum()), pos=int(y.sum()), AP=f3(ci(y, s, g.grp.to_numpy()[m], _AP)), AUC=f3(ci(y, s, g.grp.to_numpy()[m], _AUC))))
print("\n===== 4. REFLACX non-test (radiologist, image dekhe) ECM: view onujayi =====")
print(pd.DataFrame(rows).to_string(index=False))
# label vs gold: same REFLACX image-e CheXpert/CheXbert ECM label radiologist-er sathe kototuku mele
from sklearn.metrics import cohen_kappa_score
G = C.eval_labels(R, "g")[:, E]
for v in ["ALL", "PA", "AP"]:
    k = (R.view == v).to_numpy() if v != "ALL" else np.ones(len(R), bool)
    for p, nm in (("o", "CheXpert"), ("n", "CheXbert")):
        Lr = R[f"{p}_Enlarged Cardiomediastinum"].to_numpy(); m = k & (G != -1) & (Lr != -1)
        if m.sum() and len(np.unique(G[m])) > 1:
            print(f"  {v:3s} kappa({nm} label, REFLACX gold) = {cohen_kappa_score(G[m] == 1, Lr[m] == 1):.3f} | n {m.sum()} | gold+ {int((G[m]==1).sum())} | label+ {int((Lr[m]==1).sum())}")
T2.to_csv(f"{C.WORK}/ecm_view_diag.csv", index=False); store.upload(f"{C.WORK}/ecm_view_diag.csv", f"{C.ABL}/results/ecm_view_diag.csv")
