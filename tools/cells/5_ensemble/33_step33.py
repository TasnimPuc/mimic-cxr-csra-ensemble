# ===== 9) gold eval setup (ft2 table: st = notun label, ost = purono CheXpert) =====
SPLIT = V2.set_index("dicom_id")
from sklearn.metrics import cohen_kappa_score
def gmeta(sp):
    dic = np.array([os.path.basename(str(p))[:-4] for p in S[sp]["path"]]); lab = SPLIT.loc[dic]
    return dict(dicom=dic, study=np.asarray(S[sp]["study"]).astype(np.int64), subject=lab.subject_id.to_numpy(np.int64), y=S[sp]["y"],
                st=lab[FC.ST_COLS].to_numpy(np.int8), ost=lab[FC.OST_COLS].to_numpy(np.int8), view=lab.ViewPosition.astype(str).to_numpy())
def aux_aligned(n, sp, views):
    order = pd.Series(np.arange(len(D[n][f"{sp}_image_path"])), index=D[n][f"{sp}_image_path"]).loc[S[sp]["path"]].to_numpy()
    return np.mean([D[n][f"{sp}_sev_{v}"][order] for v in views], 0)
GST = "TTA"; Wg, modeg = FINAL[GST]["W"], FINAL[GST]["mode"]
def probs(sp):
    P = {n: sig(S[sp]["L"][GST][n]) for n in NAMES}; P["ENSEMBLE"] = sig(mix([S[sp]["L"][GST][n] for n in NAMES], Wg, modeg)); return P
THR = {n: R[(n, GST)]["t"] for n in NAMES}; THR["ENSEMBLE"] = FINAL[GST]["t"]           # per-class threshold (val+calib)
GOLD = {}
print(f"gold eval: {GST} logit | ensemble = {FINAL[GST]['variant']} | radiologist-test-er AP_chx column = notun label")
