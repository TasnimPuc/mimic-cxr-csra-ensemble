# ===== 9c) PE-severity: regex label quality + model (edema prob / expected severity) =====
mp = gmeta("pe"); P = probs("pe"); T_ = []
sev = {n: aux_aligned(n, "pe", [str(v) for v in D[n]["tta_selected"]]) for n in NAMES}; sev["ENSEMBLE"] = np.mean([sev[n] for n in NAMES], 0)
for k, (n, p) in enumerate(P.items()):
    o = FC.gold_pe(FSTORE, p, sev[n], mp, SPLIT.reset_index(), name=n, B=1000, show=True, regex_check=(k == 0)); T_.append(o["model"])
GOLD["pe"] = pd.concat(T_)
print("\n===== PE-severity summary ====="); print(GOLD["pe"].round(3).to_string(index=False))
