# ===== 9a) radiologist-labeled test (MIMIC-CXR-JPG 2.1.0, 687 study, report-based) =====
mt = gmeta("test"); T_ = []
for n, p in probs("test").items(): T_.append(FC.gold_radtest(FSTORE, p, mt, n, B=1000, show=(n == "ENSEMBLE")))
GOLD["radtest"] = pd.concat(T_)
piv = GOLD["radtest"].pivot_table(index="disease", columns="model", values="AP_rad", sort=False)
print("\n===== AP (radiologist label) -- model x disease ====="); print(piv.round(3).to_string())
print(GOLD["radtest"].groupby("model")[["AP_chx", "AP_rad"]].mean().round(4).to_string())
