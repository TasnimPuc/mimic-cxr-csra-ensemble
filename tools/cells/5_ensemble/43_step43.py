# ===== 12g) v1 (ft512, purono label, external nei) vs v2 (ft2) ensemble -- same test image, patient-level paired bootstrap =====
# label: notun / purono / agree (test) + REFLACX gold (image-dekha radiologist, certainty >= 4). v1 ensemble = equal-logit TTA (v1-er selected variant)
def _load_v1():
    D1 = {}
    for n, (pre, tag) in MEMBERS_V1.items():
        if n not in NAMES: continue
        dst = f"{LOCAL_DIR}/ens_inputs_{tag}.npz"
        if not (os.path.exists(dst) or bucket_download(f"{pre}/ens_inputs_{tag}.npz", dst)): return None
        z = np.load(dst); D1[n] = {k: z[k] for k in z.files}
    return D1
D1 = _load_v1()
if D1 is None: print("v1 ens_inputs nei -> skip")
else:
    def v1_logit(sp):
        out = []
        for n in NAMES:
            d = D1[n]; idx = pd.Series(np.arange(len(d[f"{sp}_image_path"])), index=d[f"{sp}_image_path"])
            keep = np.isin(S[sp]["path"], idx.index)
            if not keep.all(): return None, keep
            sel = [str(v) for v in d["tta_selected"]]; ii = idx.loc[S[sp]["path"]].to_numpy()
            out.append(np.mean([d[f"{sp}_logit_{v}"][ii] for v in sel], 0))
        return np.mean(out, 0), None
    rfx_g = pd.read_parquet(f"{FC.WORK}/gold_reflacx.parquet").set_index("dicom_id")
    def gold_y(sp):
        G = rfx_g.reindex(gmeta(sp)["dicom"]); Y = np.full((len(G), C), -1.0)
        for c, d in enumerate(LABELS):
            if f"g4_{d}" in G: Y[:, c] = np.where(G[f"g4_{d}"].isna(), -1.0, G[f"g4_{d}"])
        return Y
    rows = []
    for sp, labs in (("test", {"new": S["test"]["y"], "old": S["test"]["y_old"], "agree": np.where(S["test"]["y"] == S["test"]["y_old"], S["test"]["y"], -1.0)}),
                     ("reflacx", {"REFLACX gold (c4)": None})):
        L1, _ = v1_logit(sp)
        if L1 is None: print(f"{sp}: v1-e shob image nei -> skip"); continue
        p1 = sig(L1); p2 = FINAL[GST]["pt"] if sp == "test" else probs(sp)["ENSEMBLE"]
        for lab, Y in labs.items():
            Y = gold_y(sp) if Y is None else Y
            d = boot_delta(Y, p1, p2, S[sp]["patient"], 1000); a1, u1 = map_auc(Y, p1); a2, u2 = map_auc(Y, p2)
            ap1, _ = per_class(Y, p1); ap2, _ = per_class(Y, p2); i5 = [LABELS.index(x) for x in T5]
            rows.append(dict(set=sp, label=lab, v1_mAP=a1, v2_mAP=a2, dmAP=d["mAP"][0], CI=f"[{d['mAP'][1]:+.4f},{d['mAP'][2]:+.4f}]", sig="YES" if d["mAP"][1] > 0 else ("NEG" if d["mAP"][2] < 0 else ""),
                             v1_AUC=u1, v2_AUC=u2, dAUC=d["AUC"][0], v1_t5=np.nanmean(ap1[i5]), v2_t5=np.nanmean(ap2[i5]),
                             **{f"dAP {x[:10]}": ap2[LABELS.index(x)] - ap1[LABELS.index(x)] for x in T5}))
    V1V2 = pd.DataFrame(rows); print("===== v1 -> v2 ensemble (TTA) ====="); print(V1V2.round(4).to_string(index=False))
    GOLD["v1_vs_v2"] = V1V2
