# ===== 12f) VinDr-CXR TEST (external hospital, radiologist consensus, training-e dekha hoy ni) -- member + ensemble =====
# ECM = VinDr Aortic enlargement (mapping), Support Devices nei. AP/AUC 95% CI (image bootstrap); F1 raw 0.5 + per-class threshold (val+calib)
def vindr_rows(name, p, thr, B=1000):
    y = S["vindr_test"]["y"]; g = S["vindr_test"]["path"]; rows = []
    for c, d in enumerate(LABELS):
        m = y[:, c] >= 0; yy = (y[m, c] >= 0.5).astype(int)
        if not (0 < yy.sum() < len(yy)): continue
        ap = FC.boot_ci(yy, p[m, c], g[m], FC._ap, B); auc = FC.boot_ci(yy, p[m, c], g[m], FC._auc, B)
        f1 = lambda t: 2 * ((p[m, c] >= t) & (yy == 1)).sum() / max((p[m, c] >= t).sum() + yy.sum(), 1)
        rows.append(dict(model=name, disease=d, target="*" if d in T5 else "", n=int(m.sum()), pos=int(yy.sum()), prev=yy.mean(),
                         AP=ap[0], **{"AP [CI]": FC.fmt(ap)}, AUC=auc[0], **{"AUC [CI]": FC.fmt(auc)}, F1_raw05=f1(0.5), F1_thr=f1(thr[c])))
    return rows
VINDR = pd.DataFrame([r for n, p in probs("vindr_test").items() for r in vindr_rows(n, p, THR[n])])
print(f"===== VinDr TEST: {len(S['vindr_test']['y']):,} image =====")
print(VINDR[VINDR.model == "ENSEMBLE"].drop(columns=["model", "AP", "AUC"]).round(3).to_string(index=False))
print("\nAP model x disease:"); print(VINDR.pivot_table(index="disease", columns="model", values="AP", sort=False).round(3).to_string())
print("\nmean:"); print(VINDR.groupby("model")[["AP", "AUC", "F1_raw05", "F1_thr"]].mean().round(4).to_string())
GOLD["vindr_test"] = VINDR
