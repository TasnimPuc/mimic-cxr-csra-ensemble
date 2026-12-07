# ===== 1) Prottek model-er nijer output (model notebook-er cell 16-er moto): val diye calibrate, test-e report =====
REPORTED = {}   # ft2: model notebook-er SUMMARY-r shathe milate chaile (image mAP, image AUC, study mAP, study AUC) bosao

def eval_logits(Lv, Lt, thr=THRESHOLD):
    """Lv/Lt = val/test logit. -> dict (val-calibrated prob, image + study metrics)"""
    t = calibrate(S["val"]["y"], Lv); pv, pt = sig(shift(Lv, t)), sig(shift(Lt, t))
    ym, ys = S["test"]["y"], S["test"]["ys"]
    ps = pool(pt, "test")
    r_img = masked_report(ym, pt, thr, show=False); r_std = masked_report(ys, ps, thr, show=False)
    vm, va = map_auc(S["val"]["y"], pv)
    return dict(t=t, pv=pv, pt=pt, ps=ps, val_map=vm, val_auc=va, r_img=r_img, r_std=r_std)

R = {}   # (naam, set) -> eval dict
rows, chk = [], []
for n in NAMES:
    for st in ("noTTA", "TTA"):
        R[(n, st)] = e = eval_logits(S["val"]["L"][st][n], S["test"]["L"][st][n])
        ri, rs = e["r_img"], e["r_std"]
        rows.append(dict(model=n, set=st, val_mAP=e["val_map"], val_AUC=e["val_auc"], img_mAP=ri.ap.mean(), img_AUC=ri.auc.mean(), img_F1=ri.f1.mean(),
                         std_mAP=rs.ap.mean(), std_AUC=rs.auc.mean(), std_F1=rs.f1.mean()))
        if (n, st) in REPORTED:
            ref = np.array(REPORTED[(n, st)]); got = np.array([ri.ap.mean(), ri.auc.mean(), rs.ap.mean(), rs.auc.mean()])
            chk.append((n, st, np.abs(ref - got).max()))
MEMBER_TABLE = pd.DataFrame(rows)
print("===== PER-MODEL (test; val = selection) =====")
print(MEMBER_TABLE.round(4).to_string(index=False))
bad = [c for c in chk if c[2] > 6e-4]
print("\nreproduction check vs model notebooks:", "OK (shob <= 6e-4)" if not bad else f"MISMATCH {bad}")
BEST_SINGLE = {st: max(NAMES, key=lambda n: R[(n, st)]["val_map"]) for st in ("noTTA", "TTA")}   # val mAP-te sera single (selection val-e)
print("best single (val mAP):", BEST_SINGLE)
