# ===== 5b) Member subset: shob member vs ek member bad dile (2 member hole shudhu dutor ensemble) -- val (out-of-fold) + test, image + study =====
def simplex_k(m, step=0.1):
    k = int(round(1 / step)); return [np.array(c) / k for c in itertools.product(range(k + 1), repeat=m) if sum(c) == k]

def subset_row(st, keep, fitted):
    idx = [NAMES.index(n) for n in keep]; Lv = [S["val"]["L"][st][NAMES[i]] for i in idx]; Lt = [S["test"]["L"][st][NAMES[i]] for i in idx]
    yv, fold = S["val"]["y"], S["val"]["fold"]; grid = simplex_k(len(keep))
    fit_g = lambda Ls, y: grid[int(np.argmax([map_auc(y, mix(Ls, w))[0] for w in grid]))]
    if fitted and len(keep) > 1:
        sel = [map_auc(yv[fold == h], mix([L[fold == h] for L in Lv], fit_g([L[fold != h] for L in Lv], yv[fold != h])))[0] for h in (True, False)]
        W = fit_g(Lv, yv)
    else:
        W = np.ones(len(keep)) / len(keep); sel = [map_auc(yv[fold == h], mix([L[fold == h] for L in Lv], W))[0] for h in (True, False)]
    Ev, Et = mix(Lv, W), mix(Lt, W); e = eval_logits(Ev, Et)
    return dict(members="+".join(keep), weights="fitted " + str({k: round(float(v), 2) for k, v in zip(keep, W)}) if fitted and len(keep) > 1 else "equal",
                sel_val_mAP=np.mean(sel), test_img_mAP=e["r_img"].ap.mean(), test_img_AUC=e["r_img"].auc.mean(),
                test_study_mAP=e["r_std"].ap.mean(), test_study_AUC=e["r_std"].auc.mean()), e

SUBSETS = {}
if len(NAMES) > 1:
    for st in ("noTTA", "TTA"):
        rows, ev = [], {}
        subs = [list(NAMES)] + [[n for n in NAMES if n != out] for out in NAMES] if len(NAMES) > 2 else [list(NAMES)]
        for keep in subs:
            for fitted in (False, True):
                r, e = subset_row(st, keep, fitted); r["mode"] = "fitted-w" if fitted and len(keep) > 1 else "equal"; rows.append(r); ev[(tuple(keep), r["mode"])] = e
        tab = pd.DataFrame(rows).drop_duplicates(["members", "mode"])
        SUBSETS[st] = (tab, ev)
        print(f"\n===== member subsets | {st} (sel_val = out-of-fold val mAP; test = report) =====")
        print(tab.drop(columns=["mode"]).round(4).to_string(index=False))
    if len(NAMES) > 2:
        for st in ("noTTA", "TTA"):
            tab, ev = SUBSETS[st]
            for out in NAMES:
                keep = tuple(n for n in NAMES if n != out)
                for mode in ("equal", "fitted-w"):
                    a, b = ev[(tuple(NAMES), mode)], ev[(keep, mode)]
                    da = tab[(tab.members == "+".join(NAMES)) & (tab["mode"] == mode)].iloc[0]; db = tab[(tab.members == "+".join(keep)) & (tab["mode"] == mode)].iloc[0]
                    d = boot_delta(S["test"]["y"], b["pt"], a["pt"], S["test"]["patient"], BOOT_B)
                    print(f"{st:6s} {mode:8s} all {len(NAMES)} vs without {out:11s}: sel_val {da.sel_val_mAP - db.sel_val_mAP:+.4f} | test img mAP {da.test_img_mAP - db.test_img_mAP:+.4f} "
                          f"[boot {d['mAP'][1]:+.4f},{d['mAP'][2]:+.4f}] AUC {da.test_img_AUC - db.test_img_AUC:+.4f} | study mAP {da.test_study_mAP - db.test_study_mAP:+.4f}")
        print("\n(+ mane member rakhle bhalo; CI zero-ke chhule 'significant noy'. Selection val-er sel_val-te, test report-er jonno.)")
