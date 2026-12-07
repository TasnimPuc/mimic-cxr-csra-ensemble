# ===== 9b) REFLACX (image-based, 5 radiologist) -- all + test-split only (v3 model-er shathe fair tulona shudhu test-only-te) =====
mr = gmeta("reflacx"); P = probs("reflacx")
for sub in ("all", "test", "nontest"):
    T_ = [FC.gold_reflacx(p, mr, n, B=1000, subset=sub, show=(n == "ENSEMBLE")) for n, p in P.items()]
    GOLD[f"reflacx_{sub}"] = t = pd.concat(T_)
    piv = t.pivot_table(index="cls", columns="model", values="AP_c4", sort=False)
    print(f"\n===== REFLACX AP (certainty>=4) -- model x class | {sub} ====="); print(piv.round(3).to_string())
