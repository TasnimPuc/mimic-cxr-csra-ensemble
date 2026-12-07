# ===== 8) threshold variant -- final ensemble + prottek member =====
# test: (a) raw 0.5 (calibration chhara) (b) per-class threshold (val+calib theke, upore-r report) | val: raw 0.5 ar calib-only threshold (val nije tuning-e nei -> fair)
TH_ROWS = []
def _sumrow(who, st, setname, th, r):
    t5 = r[r.disease.isin(["Enlarged Cardiomediastinum", "Fracture", "Lung Lesion", "Pleural Other", "Consolidation"])]
    TH_ROWS.append(dict(model=who, tta=st, set=setname, threshold=th, P=r.precision.mean(), R=r.recall.mean(), F1=r.f1.mean(), AUC=r.auc.mean(), mAP=r.ap.mean(), F1_t5=t5.f1.mean()))
for st in ("noTTA", "TTA"):
    f = FINAL[st]; W, mode = f["W"], f["mode"]
    for who, Lt, Lvo, Lc in [(ENS_LAB[st], f["Lt"], mix([S["valonly"]["L"][st][n] for n in NAMES], W, mode), mix([S["calib"]["L"][st][n] for n in NAMES], W, mode))] + \
                            [(n, S["test"]["L"][st][n], S["valonly"]["L"][st][n], S["calib"]["L"][st][n]) for n in NAMES]:
        show = who.startswith("ENSEMBLE")
        pr = sig(Lt)
        _sumrow(who, st, "test image", "raw 0.5", masked_report(S["test"]["y"], pr, 0.5, f"{who} | TEST image | raw 0.5", show))
        _sumrow(who, st, "test study", "raw 0.5", masked_report(S["test"]["ys"], pool(pr, "test"), 0.5, f"{who} | TEST study | raw 0.5", show))
        tv = calibrate(S["val"]["y"], mix([S["val"]["L"][st][n] for n in NAMES], W, mode) if show else S["val"]["L"][st][who])
        pt = sig(shift(Lt, tv))
        _sumrow(who, st, "test image", "per-class (val+calib)", masked_report(S["test"]["y"], pt, 0.5, "", False))
        _sumrow(who, st, "test study", "per-class (val+calib)", masked_report(S["test"]["ys"], pool(pt, "test"), 0.5, "", False))
        _sumrow(who, st, "val image", "raw 0.5", masked_report(S["valonly"]["y"], sig(Lvo), 0.5, f"{who} | VAL image | raw 0.5", show))
        tc = calibrate(S["calib"]["y"], Lc)
        _sumrow(who, st, "val image", "calib-only (fair)", masked_report(S["valonly"]["y"], sig(shift(Lvo, tc)), 0.5, f"{who} | VAL image | calib-only threshold (fair)", show))
TH_TABLE = pd.DataFrame(TH_ROWS)
print("\n===== THRESHOLD SUMMARY (macro) ====="); print(TH_TABLE.round(4).to_string(index=False))
