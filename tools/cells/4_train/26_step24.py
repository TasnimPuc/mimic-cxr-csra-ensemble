# AP_chx column = model-er training label (ekhon notun label) diye; AP_rad = radiologist
P_test = C.sig(C.tta_logit(S["test"], TTA))
G_RAD = C.gold_radtest(store, P_test, S["test"], C.A["name"], B=1000)
