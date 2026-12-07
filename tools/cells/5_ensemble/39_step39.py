# ===== 12e) TEST: notun label vs purono CheXpert vs 'agree' (dui label same) -- member + ensemble, image + study =====
def dual_rows(name, p, sp="test"):
    e = S[sp]; rows = []; yn, yo = e["y"], e["y_old"]
    for lvl in ("image", "study"):
        if lvl == "image": P_, L_ = p, {"new": yn, "old": yo}
        else: P_, L_ = pool(p, sp), {"new": np.round(pool(yn, sp), 3), "old": np.round(pool(yo, sp), 3)}
        L_["agree"] = np.where(L_["new"] == L_["old"], L_["new"], -1.0)
        for k, Y in L_.items():
            ap, auc = per_class(Y, P_)
            r = dict(model=name, level=lvl, label=k, mAP=np.nanmean(ap), AUC=np.nanmean(auc), mAP_t5=np.nanmean(ap[[LABELS.index(d) for d in T5]]))
            r.update({LABELS[c]: ap[c] for c in range(C)}); rows.append(r)
    return rows
DUAL = pd.DataFrame([r for n, p in probs("test").items() for r in dual_rows(n, p)])
print("===== TEST mAP / AUC / target-5: notun vs purono vs agree label =====")
print(DUAL.pivot_table(index=["level", "label"], columns="model", values="mAP", sort=False).round(4).to_string())
print("\ntarget-5 mAP:"); print(DUAL.pivot_table(index=["level", "label"], columns="model", values="mAP_t5", sort=False).round(4).to_string())
print("\nENSEMBLE per-class AP (image):"); print(DUAL[(DUAL.model == "ENSEMBLE") & (DUAL.level == "image")].set_index("label")[LABELS].T.round(3).to_string())
yb = {"new": S["test"]["y"], "old": S["test"]["y_old"], "agree": np.where(S["test"]["y"] == S["test"]["y_old"], S["test"]["y"], -1.0)}
for lab, Y in yb.items():
    b = BEST_SINGLE[GST]; d = boot_delta(Y, R[(b, GST)]["pt"], FINAL[GST]["pt"], S["test"]["patient"], 1000)
    print(f"ensemble - best single ({b}) | {lab:5s} label: dmAP {d['mAP'][0]:+.4f} [{d['mAP'][1]:+.4f},{d['mAP'][2]:+.4f}] | dAUC {d['AUC'][0]:+.4f}")
GOLD["dual_label"] = DUAL
