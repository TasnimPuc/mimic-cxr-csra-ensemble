# ===== 4) Diversity + har member-er contribution (leave-one-out) =====
def q_stat(a, b):          # a,b = bool "correct" vectors; Q ~ 1 mane ek-i bhul kore (kom diversity)
    n11, n00 = (a & b).sum(), (~a & ~b).sum(); n10, n01 = (a & ~b).sum(), (~a & b).sum()
    return (n11 * n00 - n10 * n01) / max(n11 * n00 + n10 * n01, 1)

for st in ("noTTA", "TTA"):
    pairs, rows = list(itertools.combinations(NAMES, 2)), []
    for a, b in pairs:
        la, lb = S["test"]["L"][st][a], S["test"]["L"][st][b]; pa, pb = R[(a, st)]["pt"] >= THRESHOLD, R[(b, st)]["pt"] >= THRESHOLD
        corr, qs = [], []
        for c in range(C):
            m = S["test"]["y"][:, c] >= 0; y = S["test"]["y"][m, c] >= 0.5
            corr.append(np.corrcoef(la[m, c], lb[m, c])[0, 1]); qs.append(q_stat(pa[m, c] == y, pb[m, c] == y))
        rows.append(dict(pair=f"{a} vs {b}", logit_corr=np.mean(corr), Q_stat=np.mean(qs)))
    print(f"\n===== diversity | {st} (corr/Q jototuku kom, ensemble-e tototuku beshi lav) =====")
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    rows = []
    for out in [None] + NAMES:
        keep = [i for i, n in enumerate(NAMES) if n != out]
        Lv = [S["val"]["L"][st][NAMES[i]] for i in keep]; Lt = [S["test"]["L"][st][NAMES[i]] for i in keep]
        w = np.ones(len(keep)) / len(keep); vm, _ = map_auc(S["val"]["y"], mix(Lv, w)); tm, ta = map_auc(S["test"]["y"], mix(Lt, w))
        rows.append(dict(ensemble="all 3" if out is None else f"without {out}", val_mAP=vm, test_mAP=tm, test_AUC=ta))
    print(f"\n===== leave-one-out (equal logit mean) | {st} =====")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
