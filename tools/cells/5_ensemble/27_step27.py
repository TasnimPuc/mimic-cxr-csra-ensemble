# ===== 6) Study-level view fusion (label study-level, tai study prediction-i asol unit). Selection: val out-of-fold study mAP =====
WGRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

def fusion_search(st):
    f = FINAL[st]; pv, pt = f["pv"], f["pt"]; ysv, sf = S["val"]["ys"], S["val"]["sfold"]
    FW = [fuse_views(pv, "val", w) for w in WGRID]                                  # w-wise val study prob
    def fit_w(rows):
        ap = np.array([per_class(ysv[rows], F[rows])[0] for F in FW]); sc = np.nanmean(ap, 1); wg = int(np.argmax(sc))
        npos = np.array([(ysv[rows][:, c] == 1).sum() for c in range(C)]); lam = npos / (npos + K_SHRINK)
        wc = np.array([lam[c] * WGRID[int(np.nanargmax(ap[:, c]))] + (1 - lam[c]) * WGRID[wg] for c in range(C)])
        return WGRID[wg], wc
    fit = {h: fit_w(sf != h) for h in (True, False)}; wg, wc = fit_w(np.ones(len(sf), bool))
    fns = {"mean-all (ager moto)": (lambda p, sp: pool(p, sp), 0, None), "max": (lambda p, sp: pool(p, sp, how="max"), 1, None),
           "frontal-only": (lambda p, sp: fuse_views(p, sp, 0.0), 2, None),
           f"view-weighted (lateral w={wg})": (lambda p, sp, w=wg: fuse_views(p, sp, w), 3, 0),
           "view-weighted per-class": (lambda p, sp, w=wc: fuse_views(p, sp, w), 4, 1)}
    rows = []
    for k, (fn, cx, fi) in fns.items():
        sel = []
        for h in (True, False):
            fh = fn if fi is None else (lambda p, sp, w=fit[h][fi]: fuse_views(p, sp, w))
            sel.append(map_auc(ysv[sf == h], fh(pv, "val")[sf == h])[0])
        vm, va = map_auc(ysv, fn(pv, "val")); tm, ta = map_auc(S["test"]["ys"], fn(pt, "test"))
        rows.append(dict(fusion=k, cx=cx, val_mAP=vm, sel_mAP=np.mean(sel), test_mAP=tm, test_AUC=ta))
    tab = pd.DataFrame(rows); top = tab.sel_mAP.max()
    pick = tab[tab.sel_mAP >= top - TOL_SEL].sort_values(["cx", "sel_mAP"], ascending=[True, False]).iloc[0]["fusion"]
    return fns, tab, pick, wc

FUSION = {}
for st in ("noTTA", "TTA"):
    fns, tab, pick, wc = fusion_search(st); FUSION[st] = (fns, tab, pick)
    print(f"\n===== study-level fusion | {ENS_LAB[st]} (study-level; sel_mAP = out-of-fold val) =====")
    print(tab.drop(columns="cx").round(4).to_string(index=False)); print(f"-> selected: {pick}")
    print("   per-class lateral weight:", {l: round(float(w), 2) for l, w in zip(LABELS, wc)})
