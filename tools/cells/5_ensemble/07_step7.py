sig = lambda z: 1.0 / (1.0 + np.exp(-z))
lgt = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
THRESHOLD = 0.5
BOOT_B = 200     # bootstrap round (kom korle druto, beshi korle CI sthir)

def per_class(y, p):
    ap, auc = np.full(C, np.nan), np.full(C, np.nan)
    for c in range(C):
        m = y[:, c] >= 0; t = (y[m, c] >= 0.5).astype(int)
        if 0 < t.sum() < len(t): ap[c], auc[c] = average_precision_score(t, p[m, c]), roc_auc_score(t, p[m, c])
    return ap, auc

def map_auc(y, p):
    ap, auc = per_class(y, p); return float(np.nanmean(ap)), float(np.nanmean(auc))

def f1_opt_threshold(y, p, grid=401, plateau=0.99):
    lo, hi = np.percentile(p, 0.2), np.percentile(p, 99.8)
    ts = np.linspace(max(lo, 1e-4), min(hi, 1 - 1e-4), grid)
    hit = p[None, :] >= ts[:, None]
    tp = (hit & (y[None, :] == 1)).sum(1); pp = hit.sum(1); ap = int((y == 1).sum())
    f1 = 2 * tp / np.maximum(pp + ap, 1e-9)
    idx = np.where(f1 >= plateau * f1.max())[0]
    return float(ts[idx[len(idx) // 2]])

def calibrate(y, logit):
    """per-class F1@0.5 logit shift (val theke) -- model notebook-er moto"""
    p = sig(logit); t = np.full(C, 0.5)
    for c in range(C):
        m = y[:, c] >= 0; yy = (y[m, c] >= 0.5).astype(int)
        if 0 < yy.sum() < len(yy): t[c] = f1_opt_threshold(yy, p[m, c])
    return np.clip(t, 1e-3, 1 - 1e-3)

shift = lambda logit, t: logit - np.log(t / (1 - t))

def masked_report(y, p, thr=0.5, label="", show=True):
    rows = []
    for c, name in enumerate(LABELS):
        m = y[:, c] >= 0; t = (y[m, c] >= 0.5).astype(int); pr = (p[m, c] >= thr).astype(int)
        tp, fp, fn = int((t * pr).sum()), int(((1 - t) * pr).sum()), int((t * (1 - pr)).sum())
        prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1); f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        ok = 0 < t.sum() < len(t)
        rows.append(dict(disease=name, support=int(t.sum()), precision=prec, recall=rec, f1=f1,
                         auc=roc_auc_score(t, p[m, c]) if ok else np.nan, ap=average_precision_score(t, p[m, c]) if ok else np.nan))
    r = pd.DataFrame(rows)
    if show:
        w = r["support"] / r["support"].sum()
        print(f"\n===== {label} (threshold {thr}) =====")
        print(r.round(3).to_string(index=False))
        print(f"\nmacro    P={r.precision.mean():.3f} R={r.recall.mean():.3f} F1={r.f1.mean():.3f} AUC={r.auc.mean():.3f} mAP={r.ap.mean():.3f}")
        print(f"weighted P={(r.precision*w).sum():.3f} R={(r.recall*w).sum():.3f} F1={(r.f1*w).sum():.3f} AUC={(r.auc*w).sum():.3f} mAP={(r.ap*w).sum():.3f}")
    return r

# ---- study-level pooling ----
for _sp in S:
    _u, _inv = np.unique(S[_sp]["study"], return_inverse=True); S[_sp]["u"], S[_sp]["inv"] = _u, _inv; S[_sp]["n"] = len(_u)

def pool(a, sp, mask=None, how="mean"):
    inv, n = S[sp]["inv"], S[sp]["n"]; m = np.ones(len(a), bool) if mask is None else mask
    if how == "max":
        o = np.full((n, a.shape[1]), -np.inf); np.maximum.at(o, inv[m], a[m]); return np.where(np.isfinite(o), o, np.nan)
    s = np.zeros((n, a.shape[1])); np.add.at(s, inv[m], a[m]); c = np.bincount(inv[m], minlength=n)[:, None]
    return np.where(c > 0, s / np.maximum(c, 1), np.nan)

def fuse_views(p, sp, w):
    """frontal-mean vs lateral-mean, w = lateral weight (scalar ya (C,)). Ek view na thakle onno view."""
    lat = S[sp]["lat"]; f = pool(p, sp, lat < 0.5); l = pool(p, sp, lat >= 0.5)
    a = np.where(np.isnan(f), l, f); b = np.where(np.isnan(l), f, l)
    return (1 - w) * a + w * b

for _sp in S: S[_sp]["ys"] = np.round(pool(S[_sp]["y"], _sp), 3)     # study label (notebook-er moto)

# ---- val-ke patient-level 2 fold-e bhag: fitted weight/fusion-er honest (out-of-fold) score-er jonno ----
_up, _pinv = np.unique(S["val"]["patient"], return_inverse=True)
S["val"]["fold"] = (np.random.RandomState(0).rand(len(_up)) < 0.5)[_pinv]            # image-level, True = fold B
_, _first = np.unique(S["val"]["inv"], return_index=True); S["val"]["sfold"] = S["val"]["fold"][_first]   # study-level

# ---- patient-level paired bootstrap ----
def boot_delta(y, pa, pb, patient, B=200, seed=0):
    up, inv = np.unique(patient, return_inverse=True)
    groups = [np.where(inv == i)[0] for i in range(len(up))]; rng = np.random.RandomState(seed); d = []
    for _ in range(B):
        ii = np.concatenate([groups[j] for j in rng.randint(0, len(up), len(up))])
        a1, u1 = map_auc(y[ii], pa[ii]); a2, u2 = map_auc(y[ii], pb[ii]); d.append((a2 - a1, u2 - u1))
    d = np.array(d); return {k: (d[:, i].mean(), *np.percentile(d[:, i], [2.5, 97.5]), (d[:, i] > 0).mean()) for i, k in enumerate(("mAP", "AUC"))}
