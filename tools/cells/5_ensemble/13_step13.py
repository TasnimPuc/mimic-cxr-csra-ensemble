# ===== 2) Ensemble variant search -- shob selection VAL-e (fitted weight-er jonno out-of-fold score), test sudhu report =====
import itertools
M = len(NAMES)
def simplex(step=0.1):
    k = int(round(1 / step)); return [np.array(c) / k for c in itertools.product(range(k + 1), repeat=M) if sum(c) == k]
GRID = simplex(0.1)
K_SHRINK = 500       # per-class weight: n_pos/(n_pos+K) boro hole class-er nijer best weight, na hole global-er dike shrink
TOL_SEL  = 1e-3      # sel_mAP-te top theke eta-r moddhe thakle shobcheye shohoj variant

def mix(Ls, W, mode="logit"):
    W = np.asarray(W, float); W = W[:, None] * np.ones(C) if W.ndim == 1 else W
    if mode == "prob": return lgt(sum(W[i] * sig(Ls[i]) for i in range(len(Ls))))
    return sum(W[i] * Ls[i] for i in range(len(Ls)))

def fit_weights(Ls, y):
    """-> global W (M,), per-class W (M, C)"""
    wg = GRID[int(np.argmax([map_auc(y, mix(Ls, w))[0] for w in GRID]))]
    ap = np.array([per_class(y, mix(Ls, w))[0] for w in GRID])
    npos = np.array([(y[:, c] == 1).sum() for c in range(C)]); lam = npos / (npos + K_SHRINK)
    Wc = np.stack([lam[c] * GRID[int(np.nanargmax(ap[:, c]))] + (1 - lam[c]) * wg for c in range(C)], 1)
    return wg, Wc

def search(st):
    Lv = [S["val"]["L"][st][n] for n in NAMES]; Lt = [S["test"]["L"][st][n] for n in NAMES]; yv, fold = S["val"]["y"], S["val"]["fold"]
    fit = {h: fit_weights([L[fold != h] for L in Lv], yv[fold != h]) for h in (True, False)}          # fold h-e held-out, baki-te fit
    wg, Wc = fit_weights(Lv, yv)                                                                         # final: puro val-e fit
    V = {"equal-logit": (np.ones(M) / M, "logit", 0, None), "equal-prob": (np.ones(M) / M, "prob", 1, None)}
    for a, b in (itertools.combinations(range(M), 2) if M > 2 else []):
        w = np.zeros(M); w[[a, b]] = 0.5; V[f"pair {NAMES[a]}+{NAMES[b]}"] = (w, "logit", 2, None)
    V["global-w"], V["perclass-w"] = (wg, "logit", 3, 0), (Wc, "logit", 4, 1)
    rows = []
    for k, (W, mode, cx, fi) in V.items():
        sel = []
        for h in (True, False):
            Wh = W if fi is None else fit[h][fi]
            sel.append(map_auc(yv[fold == h], mix([L[fold == h] for L in Lv], Wh, mode))[0])
        vm, va = map_auc(yv, mix(Lv, W, mode)); tm, ta = map_auc(S["test"]["y"], mix(Lt, W, mode))
        rows.append(dict(variant=k, cx=cx, val_mAP=vm, sel_mAP=np.mean(sel), val_AUC=va, test_mAP=tm, test_AUC=ta))
    tab = pd.DataFrame(rows); top = tab.sel_mAP.max()
    pick = tab[tab.sel_mAP >= top - TOL_SEL].sort_values(["cx", "sel_mAP"], ascending=[True, False]).iloc[0]["variant"]
    return {k: v[:3] for k, v in V.items()}, tab, pick

SEARCH = {}
for st in ("noTTA", "TTA"):
    V, tab, pick = search(st); SEARCH[st] = (V, tab, pick)
    print(f"\n===== ENSEMBLE variants | {st} | best single val mAP {max(R[(n, st)]['val_map'] for n in NAMES):.4f} =====")
    print("(sel_mAP = out-of-fold val score, fitted weight-er in-sample bias bad; test = shudhu report)")
    print(tab.drop(columns="cx").round(4).to_string(index=False))
    print(f"-> selected (sel_mAP-te top theke {TOL_SEL}-er moddhe, shobcheye shohoj): {pick}")
    print("   global weights:", {n: round(float(w), 2) for n, w in zip(NAMES, V['global-w'][0])})
    print("   per-class weights (avg):", {n: round(float(w), 2) for n, w in zip(NAMES, V['perclass-w'][0].mean(1))})
